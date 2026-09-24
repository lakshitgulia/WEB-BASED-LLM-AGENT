import logging
import time
import uuid
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from app.core.cache import get_redis_client

# Google resets Gemini API daily quotas at midnight Pacific Time (their
# documented behavior for the "PerDay" quota metrics — not independently
# verified against this project's own key).
_QUOTA_TZ = ZoneInfo("America/Los_Angeles")

logger = logging.getLogger(__name__)


def acquire_slot(
    name: str,
    limit: int,
    window_seconds: int = 60,
    redis_client=None,
    now_fn=time.time,
    sleep_fn=time.sleep,
    cost: int = 1,
) -> None:
    """Block until `cost` slots are available under `limit` per
    `window_seconds`, throttling proactively instead of firing the call and
    reactively handling a 429. `cost` is how many units Google will charge
    the call, e.g. one per text in an embedding batch.

    Sliding-window log (a Redis sorted set of call timestamps), not a token
    bucket: Gemini's own 429 responses show a genuine rolling per-minute
    window — the retryDelay we've observed firsthand varies continuously
    (4s, 10s, 20s, 38s) rather than resetting on a fixed tick, which matches
    "wait until the oldest of my recent calls ages out of the window" — an
    exact sliding window, not a bucket refilling at a fixed rate. Storing
    the timestamps in Redis (rather than a per-process counter) makes this
    coordinate across concurrent requests and, per DPR §10's
    stateless-service design, across processes/instances too.
    """
    if cost > limit:
        raise ValueError(f"cost {cost} can never fit under a limit of {limit} per window")
    client = redis_client or get_redis_client()
    key = f"quota:{name}"

    while True:
        now = now_fn()
        window_start = now - window_seconds

        pipe = client.pipeline()
        pipe.zremrangebyscore(key, 0, window_start)
        pipe.zcard(key)
        _, count = pipe.execute()

        if count + cost <= limit:
            client.zadd(key, {uuid.uuid4().hex: now for _ in range(cost)})
            client.expire(key, window_seconds)
            return

        # Wait until enough of the oldest entries age out to make room for all of `cost`.
        must_expire = count + cost - limit
        blocking = client.zrange(key, must_expire - 1, must_expire - 1, withscores=True)
        if blocking:
            _, blocking_ts = blocking[0]
            wait_for = (blocking_ts + window_seconds) - now
        else:
            wait_for = 0.1
        sleep_fn(max(wait_for, 0.05))


# What the user is told when a daily budget is spent ({limit}, {wait} filled in).
GENERATION_LIMIT_MESSAGE = (
    "The daily limit for AI answers has been reached ({limit} per day on the free tier). "
    "It resets at midnight Pacific Time — about {wait} from now."
)
# Deliberately plain: key, quota ID and counts go to the server log only.
EMBEDDING_LIMIT_MESSAGE = "The search service has reached its daily limit. Please try again after it resets in about {wait}."


class DailyQuotaExceeded(Exception):
    """A per-day quota (e.g. Gemini free tier's 20 generateContent calls/day
    per project) is used up. Raised instead of blocking like acquire_slot:
    the wait is hours, not seconds, and the caller can't usefully sleep
    through it — the user needs to be told. Not a langchain ModelError, so
    core/retry.py never retries it.
    """

    def __init__(self, name: str, limit: int, resets_in_seconds: float, message_template: str = GENERATION_LIMIT_MESSAGE):
        self.name = name
        self.limit = limit
        self.resets_in_seconds = resets_in_seconds
        hours, minutes = divmod(int(resets_in_seconds // 60) + 1, 60)
        wait = f"{hours}h {minutes}m" if hours else f"{minutes}m"
        self.user_message = message_template.format(limit=limit, wait=wait)
        super().__init__(self.user_message)

    @classmethod
    def until_reset(cls, name: str, limit: int, message_template: str = GENERATION_LIMIT_MESSAGE) -> "DailyQuotaExceeded":
        """The error for a budget that is spent RIGHT NOW."""
        return cls(name, limit, seconds_until_daily_reset(), message_template)


def _daily_key(name: str, now: datetime) -> str:
    return f"quota:daily:{name}:{now.date().isoformat()}"


def _pacific_now(now_fn) -> datetime:
    return datetime.fromtimestamp(now_fn(), tz=_QUOTA_TZ)


def seconds_until_daily_reset(now_fn=time.time) -> float:
    now = _pacific_now(now_fn)
    next_midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return (next_midnight - now).total_seconds()


def daily_remaining(name: str, limit: int, redis_client=None, now_fn=time.time) -> int:
    client = redis_client or get_redis_client()
    used = int(client.get(_daily_key(name, _pacific_now(now_fn))) or 0)
    return max(limit - used, 0)


def consume_daily(name: str, limit: int, redis_client=None, now_fn=time.time, cost: int = 1) -> None:
    """Count `cost` units against today's (Pacific-time) budget, or raise
    DailyQuotaExceeded if they don't all fit. Generation counts one per
    REQUEST (a retried call costs another unit, matching what the provider
    bills); embeddings count one per embedded TEXT, as Google does.
    """
    client = redis_client or get_redis_client()
    now = _pacific_now(now_fn)
    key = _daily_key(name, now)
    if client.incr(key, cost) > limit:
        client.decr(key, cost)  # don't let refused calls push the counter past the limit
        raise DailyQuotaExceeded(name, limit, seconds_until_daily_reset(now_fn))
    client.expire(key, 2 * 24 * 3600)


def mark_daily_exhausted(name: str, limit: int, redis_client=None, now_fn=time.time) -> None:
    """The provider itself reported the daily quota is spent (a real 429)
    while our counter thought there was room — e.g. the same key is used
    elsewhere (the eval harness, another machine). Trust the provider.
    """
    client = redis_client or get_redis_client()
    now = _pacific_now(now_fn)
    key = _daily_key(name, now)
    logger.warning("Provider reports the daily %s quota spent; local counter said %s of %s used.", name, client.get(key) or 0, limit)
    client.set(key, limit)
    client.expire(key, 2 * 24 * 3600)

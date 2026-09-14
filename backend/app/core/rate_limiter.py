import time
import uuid

from app.core.cache import get_redis_client


def acquire_slot(
    name: str,
    limit: int,
    window_seconds: int = 60,
    redis_client=None,
    now_fn=time.time,
    sleep_fn=time.sleep,
) -> None:
    """Block until a slot is available under `limit` calls per
    `window_seconds`, throttling proactively instead of firing the call and
    reactively handling a 429.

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
    client = redis_client or get_redis_client()
    key = f"quota:{name}"

    while True:
        now = now_fn()
        window_start = now - window_seconds

        pipe = client.pipeline()
        pipe.zremrangebyscore(key, 0, window_start)
        pipe.zcard(key)
        _, count = pipe.execute()

        if count < limit:
            client.zadd(key, {uuid.uuid4().hex: now})
            client.expire(key, window_seconds)
            return

        oldest = client.zrange(key, 0, 0, withscores=True)
        if oldest:
            _, oldest_ts = oldest[0]
            wait_for = (oldest_ts + window_seconds) - now
        else:
            wait_for = 0.1
        sleep_fn(max(wait_for, 0.05))

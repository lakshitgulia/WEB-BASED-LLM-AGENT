"""Gemini key pool — the ONE place that decides which Gemini API key a call uses.

Why it exists: the free tier caps generateContent at 20 calls/day PER GOOGLE
CLOUD PROJECT (DPR §6). Keys from separate projects have separate caps, so a
pool of N such keys is N x 20 calls/day — but only if something spreads the
calls across them and keeps count. This module is that something. Nothing
else in the app reads a Gemini key from settings.

Interface (deliberately small — this is the seam Phase 8's gateway plugs into):

    pool = get_key_pool()
    served = pool.call(lambda api_key: build_client(api_key).invoke(prompt))
    served.value        # whatever the callable returned
    served.key_label    # which key served it: "key-1", "key-2" — never the key

    pool.remaining()         # calls left today, summed across every key
    pool.capacity            # per-key daily limit x number of keys
    pool.ensure_capacity()   # raises DailyQuotaExceeded when no key has budget left

Behaviour of `call`: keys are tried in order (primary first, no round-robin —
the primary is spent before the spare is touched). A key whose daily budget is
spent, by our own counter or by Google's own 429, is skipped and the next key
gets the call. Each key is tried AT MOST ONCE per call, so a call costs at
most len(keys) attempts — no retry storm — and when every key is spent it
raises DailyQuotaExceeded, exactly what a single exhausted key raised before.
Anything that is not a daily-quota 429 (a 503, a bug) is NOT a reason to
switch keys and propagates untouched to the caller's retry layer.

Accounting: one Redis counter per key ("generation:key-1", ...), counted per
request (a retry costs a unit) — INCLUDING attempts Google answered with a
503 "high demand": observed live on 2026-09-20, 11 served + 9 such 503s exhausted
a key's 20/day exactly. So retries are expensive when Gemini is overloaded.
Google's word overrides ours: a real per-day 429 sets that key's counter to
its limit. Counters are keyed by POSITION in the
list, so reordering keys in .env mixes their counts until a real 429 re-syncs
them. Two keys from the SAME project share one Google cap, which per-key
counters cannot know — the second one's first call 429s and self-corrects.

Two pools share this class, with separate counters: generation
(get_key_pool, "generation:key-N", one unit per request) and embeddings
(get_embedding_key_pool, "embedding:key-N", one unit per embedded TEXT —
`call(fn, cost=len(texts))` — since Google counts embed quota per text, and
caps it at its own 1,000/day per project). A key spent for one is not spent
for the other. Embeddings' separate per-minute limit is paced by
core/rate_limiter.acquire_slot, not here.

Scope: Gemini only, no other provider.
"""

import logging
from dataclasses import dataclass
from typing import Callable, Generic, Sequence, TypeVar

from app.config import get_settings
from app.core import rate_limiter
from app.core.retry import daily_quota_id
from app.core.rate_limiter import EMBEDDING_LIMIT_MESSAGE, GENERATION_LIMIT_MESSAGE, DailyQuotaExceeded

logger = logging.getLogger(__name__)

T = TypeVar("T")

_GENERATION_QUOTA = "generation"
_EMBEDDING_QUOTA = "embedding"


@dataclass(frozen=True)
class Served(Generic[T]):
    value: T
    key_label: str


class GeminiKeyPool:
    def __init__(
        self,
        keys: Sequence[str],
        per_key_daily_limit: int,
        quota_name: str = _GENERATION_QUOTA,
        message_template: str = GENERATION_LIMIT_MESSAGE,
    ):
        unique = list(dict.fromkeys(k for k in keys if k))  # drop blanks and accidental duplicates, keep order
        if not unique:
            raise RuntimeError("No Gemini API key configured: set GOOGLE_API_KEY (and optionally GEMINI_API_KEY_2, GEMINI_API_KEY_3, ...).")
        self._keys = [(f"key-{i}", key) for i, key in enumerate(unique, start=1)]
        self._limit = per_key_daily_limit
        self._quota_name = quota_name
        self._message_template = message_template  # what the user is told when every key is spent

    def __repr__(self) -> str:  # labels only — a repr must never carry key material into a log
        return f"GeminiKeyPool({self._quota_name}, keys={[label for label, _ in self._keys]}, per_key_daily_limit={self._limit})"

    @property
    def capacity(self) -> int:
        return self._limit * len(self._keys)

    def _counter(self, label: str) -> str:
        return f"{self._quota_name}:{label}"

    def _remaining(self, label: str) -> int:
        return rate_limiter.daily_remaining(self._counter(label), self._limit)

    def remaining(self) -> int:
        return sum(self._remaining(label) for label, _ in self._keys)

    def ensure_capacity(self) -> None:
        if self.remaining() <= 0:
            raise self._spent()

    def call(self, fn: Callable[[str], T], cost: int = 1) -> Served[T]:
        """`cost` units are charged to the key that takes the call; a key
        without room for all of them is skipped, not partly used.
        """
        for label, key in self._keys:
            counter = self._counter(label)
            try:
                rate_limiter.consume_daily(counter, self._limit, cost=cost)
            except DailyQuotaExceeded:
                continue  # known spent locally — skip without touching the API
            try:
                return Served(fn(key), label)
            except Exception as exc:
                quota_id = daily_quota_id(exc)
                if quota_id is None:
                    raise
                rate_limiter.mark_daily_exhausted(counter, self._limit)
                logger.warning(
                    "Gemini %s reports its daily %s quota spent (quotaId %s); trying the next key, if any.",
                    label, self._quota_name, quota_id,
                )
        raise self._spent()

    def _spent(self) -> DailyQuotaExceeded:
        logger.error(
            "Every key's daily %s budget is spent: %s keys x %s = %s per day; remaining by key: %s.",
            self._quota_name, len(self._keys), self._limit, self.capacity,
            {label: self._remaining(label) for label, _ in self._keys},
        )
        return DailyQuotaExceeded.until_reset(self._quota_name, self.capacity, self._message_template)


def get_key_pool() -> GeminiKeyPool:
    """Built per use from settings, not cached: the pool holds no state of its
    own (all counting is in Redis), so there is nothing to keep in sync.
    """
    settings = get_settings()
    return GeminiKeyPool(settings.gemini_api_keys, settings.GENERATION_QUOTA_PER_DAY)


def get_embedding_key_pool() -> GeminiKeyPool:
    """The same keys, with their own per-text daily embedding counters."""
    settings = get_settings()
    return GeminiKeyPool(
        settings.gemini_api_keys,
        settings.EMBED_QUOTA_PER_DAY,
        quota_name=_EMBEDDING_QUOTA,
        message_template=EMBEDDING_LIMIT_MESSAGE,
    )

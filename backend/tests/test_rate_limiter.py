import pytest

from app.core.rate_limiter import acquire_slot


class FakeClock:
    """A controllable clock: acquire_slot's sleep_fn advances it by however
    long it was told to sleep, so the algorithm's own real logic decides
    when a slot opens — no real time.sleep anywhere in this test.
    """

    def __init__(self, start: float = 1_000_000.0):
        self.now = start
        self.sleep_calls: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleep_calls.append(seconds)
        self.now += seconds


def test_acquire_slot_does_not_wait_when_under_the_limit(fake_redis):
    clock = FakeClock()

    for _ in range(5):
        acquire_slot("test-quota", limit=10, window_seconds=60, redis_client=fake_redis, now_fn=clock.time, sleep_fn=clock.sleep)

    assert clock.sleep_calls == []
    assert fake_redis.zcard("quota:test-quota") == 5


def test_acquire_slot_throttles_once_the_limit_is_reached_within_the_window(fake_redis):
    clock = FakeClock()

    for _ in range(3):
        acquire_slot("test-quota", limit=3, window_seconds=60, redis_client=fake_redis, now_fn=clock.time, sleep_fn=clock.sleep)

    assert clock.sleep_calls == []  # first 3 calls fit immediately

    # The 4th call must wait — no slot free until the oldest of the 3 ages
    # out of the 60s window.
    acquire_slot("test-quota", limit=3, window_seconds=60, redis_client=fake_redis, now_fn=clock.time, sleep_fn=clock.sleep)

    assert clock.sleep_calls, "expected the 4th call to have been throttled"
    assert sum(clock.sleep_calls) >= 60 - 1e-6  # waited (at least) out the window


def test_acquire_slot_lets_a_call_through_once_the_window_has_actually_elapsed(fake_redis):
    clock = FakeClock()

    acquire_slot("test-quota", limit=1, window_seconds=60, redis_client=fake_redis, now_fn=clock.time, sleep_fn=clock.sleep)
    assert clock.sleep_calls == []

    clock.now += 61  # window has elapsed without acquire_slot's own sleep
    acquire_slot("test-quota", limit=1, window_seconds=60, redis_client=fake_redis, now_fn=clock.time, sleep_fn=clock.sleep)

    assert clock.sleep_calls == []  # should NOT have needed to wait at all


def test_acquire_slot_tracks_different_names_independently(fake_redis):
    clock = FakeClock()

    for _ in range(3):
        acquire_slot("embedding", limit=3, window_seconds=60, redis_client=fake_redis, now_fn=clock.time, sleep_fn=clock.sleep)

    # A different quota name must have its own budget, unaffected by
    # "embedding" already being full.
    acquire_slot("generation", limit=3, window_seconds=60, redis_client=fake_redis, now_fn=clock.time, sleep_fn=clock.sleep)

    assert clock.sleep_calls == []


# --- cost: one call can consume several slots (e.g. one per text in an embedding batch) ---


def test_a_multi_slot_cost_that_fits_does_not_wait(fake_redis):
    clock = FakeClock()

    acquire_slot("test-quota", limit=5, window_seconds=60, redis_client=fake_redis, now_fn=clock.time, sleep_fn=clock.sleep, cost=3)
    acquire_slot("test-quota", limit=5, window_seconds=60, redis_client=fake_redis, now_fn=clock.time, sleep_fn=clock.sleep, cost=2)

    assert clock.sleep_calls == []
    assert fake_redis.zcard("quota:test-quota") == 5


def test_a_multi_slot_cost_waits_until_enough_of_the_oldest_entries_age_out(fake_redis):
    clock = FakeClock()
    start = clock.now
    acquire_slot("test-quota", limit=5, window_seconds=60, redis_client=fake_redis, now_fn=clock.time, sleep_fn=clock.sleep, cost=3)
    clock.now = start + 10
    acquire_slot("test-quota", limit=5, window_seconds=60, redis_client=fake_redis, now_fn=clock.time, sleep_fn=clock.sleep, cost=2)
    clock.now = start + 20

    # Full (5/5). Room for 3 more needs the 3 entries from `start` to expire,
    # at start + 60 -- 40s from now. The 2 from start + 10 can stay.
    acquire_slot("test-quota", limit=5, window_seconds=60, redis_client=fake_redis, now_fn=clock.time, sleep_fn=clock.sleep, cost=3)

    assert clock.sleep_calls == [40]
    assert fake_redis.zcard("quota:test-quota") == 5


def test_a_follow_up_turn_waits_instead_of_blowing_through_the_real_embed_limit(fake_redis):
    """The live failure: a 50-chunk turn (+1 query) then a quick follow-up of
    the same size is 102 texts against Google's 100/minute -- the second
    must now wait for the window rather than fire and 429."""
    clock = FakeClock()

    acquire_slot("embedding", limit=100, window_seconds=60, redis_client=fake_redis, now_fn=clock.time, sleep_fn=clock.sleep, cost=51)
    clock.now += 5
    acquire_slot("embedding", limit=100, window_seconds=60, redis_client=fake_redis, now_fn=clock.time, sleep_fn=clock.sleep, cost=51)

    assert clock.sleep_calls == [55]


def test_a_cost_larger_than_the_limit_raises_instead_of_waiting_forever(fake_redis):
    with pytest.raises(ValueError, match="can never fit"):
        acquire_slot("test-quota", limit=5, window_seconds=60, redis_client=fake_redis, cost=6)

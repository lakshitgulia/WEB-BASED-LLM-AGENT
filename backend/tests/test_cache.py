from app.core.cache import get_cached_search_results, set_cached_search_results


def test_cache_miss_returns_none(fake_redis):
    assert get_cached_search_results("nothing cached yet", redis_client=fake_redis) is None


def test_cache_round_trips_results(fake_redis):
    results = [{"title": "A", "url": "https://a.example", "content": "full a"}]

    set_cached_search_results("quantum computing", results, redis_client=fake_redis)

    assert get_cached_search_results("quantum computing", redis_client=fake_redis) == results


def test_cache_key_is_case_and_whitespace_insensitive(fake_redis):
    set_cached_search_results("Quantum Computing", [{"title": "A", "url": "u", "content": "c"}], redis_client=fake_redis)

    assert get_cached_search_results("  quantum computing  ", redis_client=fake_redis) is not None


def test_cache_uses_configured_default_ttl(fake_redis, mocker):
    setex = mocker.spy(fake_redis, "setex")

    set_cached_search_results("q", [{"title": "A", "url": "u", "content": "c"}], redis_client=fake_redis)

    from app.config import get_settings

    setex.assert_called_once()
    assert setex.call_args.args[1] == get_settings().SEARCH_CACHE_TTL_SECONDS


def test_cache_ttl_override_is_respected(fake_redis, mocker):
    setex = mocker.spy(fake_redis, "setex")

    set_cached_search_results("q", [{"title": "A", "url": "u", "content": "c"}], redis_client=fake_redis, ttl_seconds=42)

    assert setex.call_args.args[1] == 42

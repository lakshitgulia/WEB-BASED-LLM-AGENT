"""Not a live test: no key required, no API call. Runs in the default
(non-live) suite, because it protects that default suite's isolation.
"""

import os


def test_importing_litellm_does_not_leak_dotenv_keys_into_the_real_environment():
    """Regression for the 2026-09-22 pollution bug: litellm's own import-time
    dotenv.load_dotenv() call dumps the whole repo-root .env into the real
    process environment. conftest.py forces this to happen once, at session
    start (before this test file, or any other, is even collected), and
    strips it immediately — proving that guard actually holds, since (unlike
    most tests here) this one legitimately needs to inspect the real
    os.environ rather than a constructed Settings object. Without the guard,
    every "isolated" Settings(_env_file=None, ...) in the whole suite would
    silently pick up all 5 real Gemini keys and any other real secret from
    .env instead of the 1-2 a test explicitly constructed.
    """
    assert "GEMINI_API_KEY_2" not in os.environ
    assert "GROQ_API_KEY" not in os.environ
    assert "OPENROUTER_API_KEY" not in os.environ

from app.llm_gateway.tier_selector import score_complexity, select_tier


def test_a_short_plain_lookup_scores_as_not_complex():
    assert score_complexity("What is the capital of France?") is False


def test_a_long_multi_clause_question_scores_as_complex():
    text = "Explain how the new tax policy affects small businesses, but also consider how it interacts with existing state-level incentives and whether the net effect is positive for most owners."
    assert score_complexity(text) is True


def test_more_than_two_question_marks_scores_as_complex():
    assert score_complexity("What is X? What is Y? What is Z?") is True


def test_a_connective_word_alone_scores_as_complex_even_if_short():
    assert score_complexity("It works, but why?") is True


def test_empty_or_blank_prompt_is_not_complex():
    assert score_complexity("") is False
    assert score_complexity("   ") is False


def test_comparison_language_selects_smart_even_for_a_short_prompt():
    assert select_tier("Python vs Rust?") == "smart"


def test_simple_lookup_phrasing_selects_fast_even_for_a_long_prompt():
    text = "What is " + "photosynthesis " * 40 + "?"
    assert select_tier(text) == "fast"


def test_keyword_map_is_checked_before_the_complexity_heuristic():
    # Long enough to score complex on length alone, but opens with "what is" (fast phrase, checked first).
    text = "What is " + "the exact boiling point of water at standard atmospheric pressure, in careful detail, " * 3 + "?"
    assert score_complexity(text) is True  # sanity: it would be "smart" on complexity alone
    assert select_tier(text) == "fast"  # but the keyword map wins


def test_no_keyword_match_falls_back_to_the_complexity_heuristic():
    assert select_tier("Tell me about dogs.") == "fast"
    long_text = "Tell me about dogs, but also cats, and how their domestication history differs across regions and eras."
    assert select_tier(long_text) == "smart"


def test_citation_and_analysis_language_selects_smart():
    assert select_tier("Can you cite your sources for that claim?") == "smart"
    assert select_tier("Please analyze the trend in this data.") == "smart"

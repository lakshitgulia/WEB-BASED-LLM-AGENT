from app.services.keyword_extraction import extract


def test_extract_returns_empty_list_for_blank_input():
    assert extract("") == []
    assert extract("   ") == []


def test_extract_surfaces_dominant_terms():
    text = (
        "Tesla's Q3 earnings report showed strong revenue growth driven by "
        "increased vehicle deliveries in China."
    )
    keywords = extract(text)

    assert keywords, "expected at least one keyword"
    joined = " ".join(keywords).lower()
    assert "tesla" in joined or "revenue" in joined or "vehicle deliveries" in joined


def test_extract_is_deterministic_for_the_same_input():
    text = "Quantum computing applications in cryptography and drug discovery."
    assert extract(text) == extract(text)

from app.graph.nodes import _dedupe_citations_and_remap_markers
from app.schemas import Citation

# Exact case from the Phase 2 closing capture: 6 cited chunks, 3 distinct
# URLs (index 1&6 = IBM, 2&3 = bluequbit, 4&5 = SpinQ).
ANSWER = (
    "Quantum computing has applications across a wide range of fields, "
    "particularly in simulation, optimization, and cryptography [3]. "
    "Major applications include: quantum simulation of physical systems [4] "
    "for chemistry and material science [6]; drug discovery, healthcare, "
    "and biology, such as simulating molecular interactions, chemical "
    "reactions, and protein folding to understand diseases and identify "
    "pharmaceutical candidates [1, 5, 6]; finance, where quantum algorithms "
    "can analyze data to uncover patterns [1, 2, 3]; artificial "
    "intelligence and machine learning [2]; and other sectors such as "
    "manufacturing, energy [2], engineering [6], and space exploration [3]."
)

CITATIONS = [
    Citation(index=1, url="https://www.ibm.com/think/topics/quantum-computing", title="What Is Quantum Computing? | IBM"),
    Citation(index=2, url="https://www.bluequbit.io/blog/quantum-computing-use-cases", title="14 Quantum Computing Use Cases Reshaping the Future"),
    Citation(index=3, url="https://www.bluequbit.io/blog/quantum-computing-use-cases", title="14 Quantum Computing Use Cases Reshaping the Future"),
    Citation(index=4, url="https://www.spinquanta.com/news-detail/what-is-a-quantum-computer-used-for", title="What is a Quantum Computer Used For? 13 Real-World Use Cases | SpinQ"),
    Citation(index=5, url="https://www.spinquanta.com/news-detail/what-is-a-quantum-computer-used-for", title="What is a Quantum Computer Used For? 13 Real-World Use Cases | SpinQ"),
    Citation(index=6, url="https://www.ibm.com/think/topics/quantum-computing", title="What Is Quantum Computing? | IBM"),
]


def test_dedupe_collapses_same_url_citations_to_one_entry_each():
    remapped_answer, deduped = _dedupe_citations_and_remap_markers(ANSWER, CITATIONS)

    assert len(deduped) == 3
    assert {c.url for c in deduped} == {
        "https://www.ibm.com/think/topics/quantum-computing",
        "https://www.bluequbit.io/blog/quantum-computing-use-cases",
        "https://www.spinquanta.com/news-detail/what-is-a-quantum-computer-used-for",
    }
    # indices are dense and 1-based
    assert sorted(c.index for c in deduped) == [1, 2, 3]


def test_dedupe_remaps_every_marker_in_the_answer_to_a_valid_entry():
    import re

    remapped_answer, deduped = _dedupe_citations_and_remap_markers(ANSWER, CITATIONS)
    valid_indices = {c.index for c in deduped}

    markers = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", remapped_answer)
    assert markers, "expected citation markers to survive remapping"
    for marker in markers:
        numbers = [int(n.strip()) for n in marker.split(",")]
        for n in numbers:
            assert n in valid_indices, f"marker {n} does not resolve to a deduped citation"


def test_dedupe_is_a_noop_when_all_citations_already_have_distinct_urls():
    distinct = [
        Citation(index=1, url="https://a.example", title="A"),
        Citation(index=2, url="https://b.example", title="B"),
    ]
    answer = "First claim [1]. Second claim [2]."

    remapped_answer, deduped = _dedupe_citations_and_remap_markers(answer, distinct)

    assert deduped == distinct
    assert remapped_answer == answer


def test_dedupe_handles_no_citations():
    remapped_answer, deduped = _dedupe_citations_and_remap_markers("No citations here.", [])
    assert deduped == []
    assert remapped_answer == "No citations here."


def test_dedupe_preserves_snippet_on_the_surviving_entry():
    """Phase 9 gap closure: citation_assembly_node sets `snippet` before
    calling this function -- deduping by url must not drop it.
    """
    citations = [
        Citation(index=1, url="attachment://report.pdf", title="report.pdf", snippet="The real chunk text."),
    ]
    answer = "Notice is 30 days [1]."

    _remapped_answer, deduped = _dedupe_citations_and_remap_markers(answer, citations)

    assert deduped[0].snippet == "The real chunk text."


# --- adjacent duplicate markers, e.g. "...Core Stage [1][1]." (live, 2026-09-25) ---
# Two originally-DIFFERENT indices citing the same URL (two chunks of one
# article) both remap to the same deduped index and land next to each other.


def test_two_different_indices_from_the_same_url_landing_adjacent_collapse_to_one_marker():
    citations = [
        Citation(index=1, url="https://nasa.gov/artemis", title="Artemis"),
        Citation(index=2, url="https://nasa.gov/artemis", title="Artemis"),  # same URL as [1]
    ]
    answer = "The RS-25 engines have been installed on the SLS Core Stage [1][2]."

    remapped_answer, deduped = _dedupe_citations_and_remap_markers(answer, citations)

    assert len(deduped) == 1
    assert remapped_answer == "The RS-25 engines have been installed on the SLS Core Stage [1]."


def test_adjacent_duplicates_collapse_even_with_a_space_between_them():
    citations = [
        Citation(index=1, url="https://nasa.gov/artemis", title="Artemis"),
        Citation(index=2, url="https://nasa.gov/artemis", title="Artemis"),
    ]
    answer = "Training is underway [1] [2]."

    remapped_answer, _deduped = _dedupe_citations_and_remap_markers(answer, citations)

    assert remapped_answer == "Training is underway [1]."


def test_three_adjacent_duplicates_collapse_to_one():
    citations = [
        Citation(index=1, url="https://a.example", title="A"),
        Citation(index=2, url="https://a.example", title="A"),
        Citation(index=3, url="https://a.example", title="A"),
    ]
    answer = "Fact stated three times [1][2][3]."

    remapped_answer, _deduped = _dedupe_citations_and_remap_markers(answer, citations)

    assert remapped_answer == "Fact stated three times [1]."


def test_adjacent_but_genuinely_different_citations_are_not_collapsed():
    """The bug is specifically same-index duplication after remap -- two
    DIFFERENT sources cited back to back is normal and must survive."""
    citations = [
        Citation(index=1, url="https://a.example", title="A"),
        Citation(index=2, url="https://b.example", title="B"),
    ]
    answer = "Two sources agree [1][2]."

    remapped_answer, deduped = _dedupe_citations_and_remap_markers(answer, citations)

    assert len(deduped) == 2
    assert remapped_answer == "Two sources agree [1][2]."


def test_the_same_index_reused_in_a_later_separate_sentence_is_not_collapsed():
    """Every sentence carries its own marker by design (llm_service.py rule
    4) -- [1] appearing again after real text between must NOT be merged
    away, only truly adjacent repeats."""
    citations = [Citation(index=1, url="https://a.example", title="A")]
    answer = "First claim [1]. A second, separate claim from the same source [1]."

    remapped_answer, _deduped = _dedupe_citations_and_remap_markers(answer, citations)

    assert remapped_answer == answer


def test_normal_single_citation_answers_render_unchanged():
    citations = [
        Citation(index=1, url="https://a.example", title="A"),
        Citation(index=2, url="https://b.example", title="B"),
    ]
    answer = "One fact [1]. Another fact [2]."

    remapped_answer, deduped = _dedupe_citations_and_remap_markers(answer, citations)

    assert remapped_answer == answer
    assert [c.index for c in deduped] == [1, 2]

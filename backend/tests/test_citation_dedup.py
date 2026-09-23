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

from app.schemas import Citation
from app.services.embedding_service import RetrievedChunk
from eval.run_eval import BatchJudgment, SentenceVerdict, cited_sentences, judge_sentences, keyword_coverage

CITATIONS = [
    Citation(index=1, url="https://a.example", title="A"),
    Citation(index=2, url="https://b.example", title="B"),
]
CHUNKS = [
    RetrievedChunk(text="a chunk one", url="https://a.example", title="A"),
    RetrievedChunk(text="a chunk two", url="https://a.example", title="A"),
    RetrievedChunk(text="b chunk", url="https://b.example", title="B"),
    RetrievedChunk(text="never cited", url="https://c.example", title="C"),
]


def test_keyword_coverage_counts_a_keyword_covered_when_half_its_tokens_appear():
    score, detail = keyword_coverage(["intermittent fasting", "quantum computing", "zebra"], "Intermittent methods; fasting helps.")
    assert [d["covered"] for d in detail] == [True, False, False]
    assert score == 1 / 3


def test_cited_sentences_use_every_chunk_of_every_cited_source_not_just_the_first():
    """The 2026-09-17 harness judged each marker against ONE chunk (the first
    for its URL), so an answer drawing on a source's second chunk — or one
    sentence citing two sources — was scored unsupported by construction.
    """
    answer = "Fact from both [1][2]. Uncited aside. Another from a only [1]."
    sentences = cited_sentences(answer, CITATIONS, CHUNKS)

    assert [s["claim"] for s in sentences] == ["Fact from both [1][2].", "Another from a only [1]."]  # uncited sentence skipped
    assert sentences[0]["excerpts"] == ["a chunk one", "a chunk two", "b chunk"]
    assert sentences[1]["excerpts"] == ["a chunk one", "a chunk two"]
    assert all(s["structural_problem"] is None for s in sentences)


def test_grouped_markers_and_a_marker_with_no_citation_are_handled():
    sentences = cited_sentences("Grouped [1, 2]. Dangling [7].", CITATIONS, CHUNKS)

    assert sentences[0]["cited_indexes"] == [1, 2]
    assert sentences[1]["structural_problem"] == "marker points at a citation that doesn't exist"


def test_a_cited_source_with_no_retrieved_chunk_is_a_structural_problem():
    sentences = cited_sentences("Claim [1].", [Citation(index=1, url="https://ghost.example", title="G")], CHUNKS)
    assert sentences[0]["structural_problem"] == "cited source has no retrieved chunk"


class _FakeJudge:
    def __init__(self, verdicts):
        self.verdicts = verdicts
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return BatchJudgment(verdicts=self.verdicts)


def test_judging_is_one_batched_call_and_structural_problems_skip_the_judge():
    sentences = cited_sentences("Good claim [1]. Dangling [7]. Bad claim [2].", CITATIONS, CHUNKS)
    judge = _FakeJudge([SentenceVerdict(id=1, supported=True, reason="ok"), SentenceVerdict(id=2, supported=False, reason="no")])

    judge_sentences(sentences, judge)

    assert len(judge.prompts) == 1  # the whole prompt's claims cost ONE generateContent call
    assert "Dangling" not in judge.prompts[0]  # a structurally-unsupported claim is never sent
    assert [s["supported"] for s in sentences] == [True, False, False]
    assert sentences[1]["reason"] == "marker points at a citation that doesn't exist"


def test_a_claim_the_judge_returned_no_verdict_for_counts_as_unsupported():
    sentences = cited_sentences("One [1]. Two [2].", CITATIONS, CHUNKS)
    judge_sentences(sentences, _FakeJudge([SentenceVerdict(id=1, supported=True, reason="ok")]))
    assert [s["supported"] for s in sentences] == [True, False]


def test_abbreviations_do_not_split_a_sentence_into_judged_fragments():
    """'U.S. shores [3, 5].' and '10 a.m. to 7 p.m.) and fasting ... [2].' were each
    split at the abbreviation and judged as meaningless fragments.
    """
    answer = "Ships neared U.S. shores [1]. Eat from 10 a.m. to 7 p.m. and fast the rest [2]. Then it ended [1]."
    claims = [s["claim"] for s in cited_sentences(answer, CITATIONS, CHUNKS)]
    assert claims == ["Ships neared U.S. shores [1].", "Eat from 10 a.m. to 7 p.m. and fast the rest [2].", "Then it ended [1]."]

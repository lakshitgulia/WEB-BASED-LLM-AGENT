import asyncio

import pytest

from app.schemas import Citation
from app.services.embedding_service import RetrievedChunk
from eval import run_eval
from eval.run_eval import TEST_PROMPTS, BatchJudgment, SentenceVerdict, cited_sentences, judge_sentences, keyword_coverage, pending_prompts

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


def test_pending_prompts_orders_judged_first_and_reruns_only_what_needs_it():
    done_judged = {"answer": "a", "citation_sentences": []}
    done_kw_only = {"answer": "a"}
    results = {TEST_PROMPTS[0]: done_judged, TEST_PROMPTS[1]: done_kw_only, TEST_PROMPTS[2]: {"error": "503"}}

    sample = pending_prompts(results, judged={0, 5})
    assert sample[:1] == [5]  # judged-but-never-run first
    assert 0 not in sample and 1 not in sample  # finished (judged / not required to be judged): skipped
    assert 2 in sample  # failed: retried

    everything = pending_prompts(results, judged=set(range(len(TEST_PROMPTS))))
    assert 1 in everything  # finished without the citation check, and every prompt must now have it
    assert 0 not in everything


@pytest.fixture
def harness(mocker, tmp_path):
    from app.services.gemini_key_pool import GeminiKeyPool

    mocker.patch.object(run_eval, "RESULTS_PATH", tmp_path / "results.json")
    mocker.patch.object(run_eval, "get_key_pool", return_value=GeminiKeyPool(["k"], per_key_daily_limit=1000))
    mocker.patch.object(run_eval, "close_checkpointer")
    mocker.patch.object(run_eval.asyncio, "sleep")  # no real cooldowns
    return run_eval


def test_the_harness_stops_after_three_failures_in_a_row_instead_of_burning_the_quota(harness, mocker):
    evaluate = mocker.patch.object(harness, "evaluate_prompt", side_effect=RuntimeError("503 UNAVAILABLE"))

    asyncio.run(harness.main(reserve=0, fresh=True, judge="all"))

    assert evaluate.call_count == harness.MAX_CONSECUTIVE_FAILURES == 3  # not all 14


def test_a_success_resets_the_failure_streak(harness, mocker):
    ok = {"keyword_coverage_score": 1.0, "answer_words": 1, "citation_validity_score": 1.0, "citation_sentences": [{"supported": True}]}
    outcomes = [RuntimeError("503"), RuntimeError("503"), ok, RuntimeError("503"), RuntimeError("503"), ok, RuntimeError("503"), RuntimeError("503"), RuntimeError("503")]
    evaluate = mocker.patch.object(harness, "evaluate_prompt", side_effect=outcomes)

    asyncio.run(harness.main(reserve=0, fresh=True, judge="all"))

    assert evaluate.call_count == len(outcomes)  # only the final 3 in a row tripped it


def test_a_failed_rerun_never_replaces_an_earlier_good_result(harness, mocker):
    good = {"prompt": TEST_PROMPTS[2], "keyword_coverage_score": 0.9, "answer_words": 200}  # finished earlier, without judging
    harness._save({TEST_PROMPTS[2]: good})
    mocker.patch.object(harness, "evaluate_prompt", side_effect=RuntimeError("503"))

    asyncio.run(harness.main(reserve=0, fresh=False, judge="all"))

    assert harness._load(fresh=False)[TEST_PROMPTS[2]] == good

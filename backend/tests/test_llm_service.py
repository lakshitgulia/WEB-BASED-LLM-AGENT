from app.schemas import AnswerWithCitations, Citation
from app.services.embedding_service import RetrievedChunk
from app.services.llm_service import build_prompt, format_sources, generate_answer


class FakeStructuredLLM:
    def __init__(self, response):
        self._response = response
        self.received_prompts = []

    def invoke(self, prompt):
        self.received_prompts.append(prompt)
        return self._response


def test_format_sources_numbers_chunks_with_url_and_title():
    chunks = [
        RetrievedChunk(text="chunk one text", url="https://a.example", title="A"),
        RetrievedChunk(text="chunk two text", url="https://b.example", title="B"),
    ]

    formatted = format_sources(chunks)

    assert "[1] (url: https://a.example, title: A, published: unknown)\nchunk one text" in formatted
    assert "[2] (url: https://b.example, title: B, published: unknown)\nchunk two text" in formatted


def test_generate_answer_passes_question_and_sources_into_the_prompt():
    chunks = [RetrievedChunk(text="Paris is the capital of France.", url="https://geo.example", title="Geo")]
    fake_response = AnswerWithCitations(
        answer="Paris is the capital of France [1].",
        citations=[Citation(index=1, url="https://geo.example", title="Geo")],
    )
    llm = FakeStructuredLLM(fake_response)

    result = generate_answer("What is the capital of France?", chunks, llm=llm)

    assert result is fake_response
    assert len(llm.received_prompts) == 1
    prompt = llm.received_prompts[0]
    assert "What is the capital of France?" in prompt
    assert "Paris is the capital of France." in prompt
    assert "https://geo.example" in prompt


def test_generate_answer_returns_the_exact_structured_schema_fields():
    chunks = [RetrievedChunk(text="text", url="https://x.example", title="X")]
    fake_response = AnswerWithCitations(answer="answer [1]", citations=[Citation(index=1, url="https://x.example", title="X")])
    llm = FakeStructuredLLM(fake_response)

    result = generate_answer("question", chunks, llm=llm)

    assert set(AnswerWithCitations.model_fields.keys()) == {"answer", "citations"}
    # `snippet` (Phase 9 gap closure) has a default, so it's never required
    # of the LLM, and citation_assembly_node always overwrites it with the
    # real retrieved-chunk text anyway -- exactly the same trust boundary
    # this schema already has for `url`/`title` (also LLM-supplied here,
    # also always overwritten downstream, never taken at face value).
    assert set(Citation.model_fields.keys()) == {"index", "url", "title", "snippet"}
    assert result.answer == "answer [1]"
    assert result.citations[0].index == 1


def test_generate_answer_puts_the_extracted_keywords_and_the_detail_requirement_in_the_prompt():
    chunks = [RetrievedChunk(text="text", url="https://x.example", title="X")]
    llm = FakeStructuredLLM(AnswerWithCitations(answer="a [1]", citations=[Citation(index=1, url="https://x.example", title="X")]))

    generate_answer("q", chunks, keywords=["intermittent fasting", "health benefits"], llm=llm)

    prompt = llm.received_prompts[0]
    assert "intermittent fasting, health benefits" in prompt
    # Web-sourced chunks (https://) get the fuller depth bar, not the
    # doc_only one -- see the depth-target tests below.
    assert "roughly two solid paragraphs" in prompt
    # Detail must not loosen grounding: the per-claim citation rule stays.
    assert "citation marker" in prompt


def test_generate_answer_without_keywords_says_none_extracted_rather_than_an_empty_list():
    chunks = [RetrievedChunk(text="text", url="https://x.example", title="X")]
    llm = FakeStructuredLLM(AnswerWithCitations(answer="a", citations=[]))

    generate_answer("q", chunks, llm=llm)

    assert "(none extracted)" in llm.received_prompts[0]


def test_the_prompt_forbids_filling_in_background_knowledge_and_unstated_connections():
    """The grounding rules exist because the first eval run's unsupported
    sentences were all inferred glue (causes, purposes, roles, comparisons)
    rather than invented facts. Pin the rules, not the exact wording.
    """
    llm = FakeStructuredLLM(AnswerWithCitations(answer="x [1].", citations=[Citation(index=1, url="https://a.example", title="A")]))
    generate_answer("q", [RetrievedChunk(text="t", url="https://a.example", title="A")], llm=llm)
    prompt = llm.received_prompts[0]

    assert "EXPLICITLY states" in prompt
    assert "Do not infer" in prompt
    assert "Grounding and real content always come before length" in prompt
    assert "at the end of EVERY sentence" in prompt


# --- adaptive depth target: web vs. document-only vs. mixed ("both") -----------------------


def test_web_sourced_chunks_get_the_fuller_two_paragraph_depth_target():
    chunks = [RetrievedChunk(text="t", url="https://example.com/a", title="A")]

    prompt = build_prompt("q", chunks)

    assert "roughly two solid paragraphs" in prompt
    assert "half a paragraph to one paragraph" not in prompt


def test_document_only_chunks_get_the_shorter_half_to_one_paragraph_target():
    chunks = [RetrievedChunk(text="t", url="attachment://report.pdf", title="report.pdf")]

    prompt = build_prompt("q", chunks)

    assert "half a paragraph to one paragraph" in prompt
    assert "roughly two solid paragraphs" not in prompt


def test_mixed_document_and_web_chunks_lean_toward_the_web_depth_target():
    """The "both" intent: even one real web chunk alongside document chunks
    is enough to get the fuller bar, per DPR §20.6 -- "both" synthesizes
    across more material than doc_only, so it should read that way.
    """
    chunks = [
        RetrievedChunk(text="doc", url="attachment://report.pdf", title="report.pdf"),
        RetrievedChunk(text="web", url="https://example.com/a", title="A"),
    ]

    prompt = build_prompt("q", chunks)

    assert "roughly two solid paragraphs" in prompt
    assert "half a paragraph to one paragraph" not in prompt


def test_no_chunks_at_all_defaults_to_the_web_depth_target_not_an_empty_check_crash():
    prompt = build_prompt("q", [])

    assert "roughly two solid paragraphs" in prompt


def test_depth_rule_explicitly_defers_to_a_users_request_for_brevity():
    """Not exercised through a live LLM call here (that's the live
    verification round) -- this pins that the instruction text itself
    tells the model to honor an explicit brevity request, unconditionally.
    """
    prompt = build_prompt("q", [RetrievedChunk(text="t", url="https://example.com/a", title="A")])

    assert "give me the short version" in prompt
    assert "regardless of how much the excerpts would otherwise support" in prompt


def test_depth_rule_still_forbids_padding_a_thin_answer():
    prompt = build_prompt("q", [RetrievedChunk(text="t", url="https://example.com/a", title="A")])

    assert "do not stretch it to reach a length target" in prompt


# --- recency: today's date, each source's publish date, and the rule to use them ---


def test_each_web_excerpt_shows_its_publish_date():
    formatted = format_sources([RetrievedChunk(text="t", url="https://a.example", title="A", published_date="2026-09-24T06:00:00Z")])

    assert "[1] (url: https://a.example, title: A, published: 2026-09-24T06:00:00Z)\nt" in formatted


def test_an_uploaded_document_excerpt_gets_no_publish_date_label():
    formatted = format_sources([RetrievedChunk(text="t", url="attachment://report.pdf", title="report.pdf")])

    assert "[1] (url: attachment://report.pdf, title: report.pdf)\nt" in formatted
    assert "published" not in formatted


def test_the_prompt_states_todays_date(mocker):
    from datetime import date

    from app.services import llm_service

    mocker.patch.object(llm_service, "_today_utc", return_value=date(2026, 9, 25))

    assert "Today's date is 2026-09-25 (UTC)." in build_prompt("q", [])


def test_the_prompt_tells_the_model_to_prefer_recent_sources_and_flag_dated_or_conflicting_ones():
    prompt = build_prompt("q", [])

    assert "prefer the most recently published ones and say what date" in prompt
    assert "If excerpts conflict, say so plainly" in prompt
    assert "say what date the latest available source is from" in prompt
    assert "Only state a date that an excerpt's published date or its text actually gives" in prompt  # stays grounded

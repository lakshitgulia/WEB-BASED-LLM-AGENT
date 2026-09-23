from app.schemas import AnswerWithCitations, Citation
from app.services.embedding_service import RetrievedChunk
from app.services.llm_service import format_sources, generate_answer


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

    assert "[1] (url: https://a.example, title: A)\nchunk one text" in formatted
    assert "[2] (url: https://b.example, title: B)\nchunk two text" in formatted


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
    assert "comprehensive, detailed answer" in prompt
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
    assert "Grounding always beats length" in prompt
    assert "at the end of EVERY sentence" in prompt

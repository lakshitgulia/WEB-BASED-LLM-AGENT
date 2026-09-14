from langchain_core.messages import AIMessage, HumanMessage

from app.schemas import StandaloneQuery
from app.services.contextualization_service import contextualize, format_history


class FakeStructuredLLM:
    def __init__(self, response):
        self._response = response
        self.received_prompts = []

    def invoke(self, prompt):
        self.received_prompts.append(prompt)
        return self._response


def test_contextualize_skips_the_llm_call_when_there_is_no_history():
    llm = FakeStructuredLLM(StandaloneQuery(standalone_query="should never be returned"))

    result = contextualize("What are the main applications of quantum computing?", [], llm=llm)

    assert result == "What are the main applications of quantum computing?"
    assert llm.received_prompts == []


def test_contextualize_rewrites_a_followup_using_history():
    history = [
        HumanMessage(content="Tell me about Tesla."),
        AIMessage(content="Tesla is an electric vehicle and clean energy company founded by Elon Musk."),
    ]
    llm = FakeStructuredLLM(StandaloneQuery(standalone_query="Who is Tesla's main rival in the EV market?"))

    result = contextualize("what about its main rival?", history, llm=llm)

    assert result == "Who is Tesla's main rival in the EV market?"
    assert len(llm.received_prompts) == 1
    rendered = llm.received_prompts[0]
    assert "Tell me about Tesla." in rendered
    assert "Elon Musk" in rendered
    assert "what about its main rival?" in rendered


def test_contextualize_passes_through_a_self_contained_prompt_unchanged():
    history = [HumanMessage(content="Tell me about Tesla."), AIMessage(content="Tesla is an EV company.")]
    prompt = "What is the capital of France?"
    llm = FakeStructuredLLM(StandaloneQuery(standalone_query=prompt))

    result = contextualize(prompt, history, llm=llm)

    assert result == prompt


def test_format_history_labels_roles_and_handles_empty():
    assert format_history([]) == "(no prior turns)"

    formatted = format_history([HumanMessage(content="hi"), AIMessage(content="hello")])
    assert formatted == "User: hi\nAssistant: hello"

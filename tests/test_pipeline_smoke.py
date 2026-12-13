"""
End-to-end smoke test of one question, with no network calls:
fake embeddings, a fake reranker and a fake chat model.
"""
import pytest
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from generation.chain import create_rag_chain
from generation.pipeline import answer_question
from retrieval.retriever import create_retriever
from tests.helpers import doc


class KeepOrderReranker:
    """Stands in for FlashRank (which needs a downloaded model)."""
    def rerank(self, query, documents):
        return documents[:4]


def fake_chat_model(seen_prompts):
    def respond(prompt_value):
        seen_prompts.append(prompt_value.to_string())
        return AIMessage(
            content="The module reached about 92% accuracy.",
            usage_metadata={"input_tokens": 1200, "output_tokens": 30, "total_tokens": 1230},
        )
    return RunnableLambda(respond)


@pytest.fixture
def retriever():
    chunks = [
        doc("The plant health detection module achieved about 92% accuracy.", page=22),
        doc("The Raspberry Pi is powered by a solar panel in remote fields.", page=15),
        doc("Chili ripeness is judged from colour and size changes.", page=23),
    ]
    store = FAISS.from_documents(chunks, DeterministicFakeEmbedding(size=16))
    return create_retriever(store, chunks, reranker=KeepOrderReranker())


def test_one_question_end_to_end(retriever):
    seen_prompts = []
    chain = create_rag_chain(model=fake_chat_model(seen_prompts))

    result = answer_question(chain, retriever, "What accuracy did plant health detection reach?")

    assert result.answer == "The module reached about 92% accuracy."
    assert 1 <= len(result.documents) <= 4
    assert result.usage.input_tokens == 1200
    # Cost = answer model tokens + embedding the search query.
    from utils.cost import estimate_cost, query_embedding_cost
    from config import CHAT_MODEL
    expected = estimate_cost(CHAT_MODEL, 1200, 30) + query_embedding_cost(
        "What accuracy did plant health detection reach?"
    )
    assert result.usage.cost == pytest.approx(expected)

    prompt = seen_prompts[0]
    assert "What accuracy did plant health detection reach?" in prompt
    assert "92% accuracy" in prompt          # BM25 found the right chunk for the context
    assert "Chat history:\nNone" in prompt   # first question: no memory yet


def test_follow_up_question_includes_chat_history(retriever):
    seen_prompts = []
    chain = create_rag_chain(model=fake_chat_model(seen_prompts))
    history = [
        {"role": "user", "content": "How is the Raspberry Pi powered?"},
        {"role": "assistant", "content": "By a solar panel."},
    ]

    answer_question(chain, retriever, "Why is that needed?", history)

    assert "User: How is the Raspberry Pi powered?" in seen_prompts[0]
    assert "Assistant: By a solar panel." in seen_prompts[0]


def test_errors_are_raised_to_the_caller(retriever):
    def broken_model(_):
        raise TimeoutError("model timed out")

    chain = create_rag_chain(model=RunnableLambda(broken_model))
    with pytest.raises(TimeoutError):
        answer_question(chain, retriever, "anything")

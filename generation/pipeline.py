import logging
import time
from dataclasses import dataclass, field

from config import MEMORY_TURNS, MAX_HISTORY_CHARS_PER_MSG
from utils.cost import Usage, message_text, usage_from_message, query_embedding_cost

logger = logging.getLogger(__name__)


@dataclass
class AnswerResult:
    answer: str
    documents: list = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


def format_history(messages, turns=MEMORY_TURNS, max_chars=MAX_HISTORY_CHARS_PER_MSG):
    """
    Turn the last `turns` question/answer pairs into plain text.
    Returns "None" when there is no history yet.
    """
    recent = messages[-(turns * 2):] if messages else []

    lines = []
    for message in recent:
        role = "User" if message["role"] == "user" else "Assistant"
        text = message["content"]
        if len(text) > max_chars:
            text = text[:max_chars] + "..."
        lines.append(f"{role}: {text}")

    return "\n".join(lines) if lines else "None"


def build_search_query(question, messages):
    """
    Searching is text-only, so "what voltage does it need?" alone can miss
    the right pages. Join it with the previous user question for retrieval.
    """
    for message in reversed(messages or []):
        if message["role"] == "user":
            return f"{message['content']} {question}"
    return question


def answer_question(rag_chain, retriever, question, history=None):
    """
    Retrieve documents and generate an answer, using chat history if given.
    `history` is a list of {"role": "user"|"assistant", "content": str}.
    """
    history = history or []
    start = time.perf_counter()

    search_query = build_search_query(question, history)
    try:
        documents = retriever.invoke(search_query)

        message = rag_chain.invoke(
            {
                "question": question,
                "context": documents,
                "chat_history": format_history(history),
            }
        )
    except Exception:
        logger.exception(
            "Question failed after %.2fs: %r", time.perf_counter() - start, question[:200]
        )
        raise

    # Full cost of this question: the answer model's tokens plus embedding
    # the search query for vector search (tiny, but part of the real bill).
    usage = usage_from_message(message)
    usage.cost += query_embedding_cost(search_query)

    result = AnswerResult(
        answer=message_text(message),
        documents=documents,
        usage=usage,
    )
    logger.info(
        "Answered in %.2fs | %d docs | %d in / %d out tokens | $%.5f | question=%r",
        time.perf_counter() - start,
        len(documents),
        result.usage.input_tokens,
        result.usage.output_tokens,
        result.usage.cost,
        question[:200],
    )
    return result

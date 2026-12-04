from dataclasses import dataclass, field

from config import MEMORY_TURNS, MAX_HISTORY_CHARS_PER_MSG
from utils.cost import Usage, message_text, usage_from_message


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

    documents = retriever.invoke(build_search_query(question, history))

    message = rag_chain.invoke(
        {
            "question": question,
            "context": documents,
            "chat_history": format_history(history),
        }
    )

    return AnswerResult(
        answer=message_text(message),
        documents=documents,
        usage=usage_from_message(message),
    )

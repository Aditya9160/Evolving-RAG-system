from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough ,RunnableLambda
from operator import itemgetter
from config import CHAT_MODEL, OPENAI_TIMEOUT, OPENAI_MAX_RETRIES
from generation.prompt import create_prompt


def format_docs(docs):
    """
    Create retrieved Documents into plain text.
    """

    return "\n\n".join(
        doc.page_content
        for doc in docs
    )

def create_rag_chain():
    """
    Create the basic RAG chain
    """

    prompt= create_prompt()

    # Reasoning models (gpt-5.x, gpt-6, o-series) only accept the default
    # temperature, so don't send one for them.
    is_reasoning_model = CHAT_MODEL.startswith(("gpt-5", "gpt-6", "o"))

    model =ChatOpenAI(
        model=CHAT_MODEL,
        temperature=None if is_reasoning_model else 0,
        # Give up after OPENAI_TIMEOUT seconds; retry timeouts and rate limits
        # with backoff before the error reaches the user.
        timeout=OPENAI_TIMEOUT,
        max_retries=OPENAI_MAX_RETRIES,
    )


    rag_chain = (
        {
            "context": itemgetter("context") | RunnableLambda(format_docs),
            "question":itemgetter("question"),
            # optional: callers without memory (e.g. eval) can omit it
            "chat_history": RunnableLambda(
                lambda x: x.get("chat_history") or "None"
            ),
        }
        |prompt
        |model  # returns the AIMessage: callers read .content and .usage_metadata
    )

    return rag_chain
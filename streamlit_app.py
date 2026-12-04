import time

import streamlit as st

from app import build_rag
from config import SHOW_COST
from generation.pipeline import answer_question
from utils.cost import Usage, format_usage

MAX_QUESTIONS = 5
COOLDOWN_SECONDS = 15

st.set_page_config(
    page_title="Evolving RAG System",
    page_icon="📚",
    layout="wide",
)


# ---------------------------------------------------------------- setup

@st.cache_resource
def load_rag():
    """Build the RAG pipeline once and reuse it across sessions."""
    return build_rag()


def init_state():
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("question_count", 0)
    st.session_state.setdefault("last_request_time", 0)
    st.session_state.setdefault("session_usage", Usage())


# ---------------------------------------------------------------- rendering

def render_header():
    st.title("📚 Evolving RAG System")
    st.caption(
        "Hybrid BM25 + vector retrieval with FlashRank reranking. "
        "Answers are generated only from the provided document."
    )


def render_sidebar():
    with st.sidebar:
        st.header("Session")

        remaining = MAX_QUESTIONS - st.session_state.question_count
        st.progress(
            remaining / MAX_QUESTIONS,
            text=f"Questions remaining: {remaining}/{MAX_QUESTIONS}",
        )
        st.caption(f"Cooldown between questions: {COOLDOWN_SECONDS} seconds")

        # Clearing chat resets memory only; the question limit stays.
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        if SHOW_COST:  # developer-only, set SHOW_COST=1 in .env
            st.divider()
            st.subheader("Developer")
            st.metric("Session cost", f"${st.session_state.session_usage.cost:.5f}")
            st.caption(format_usage(st.session_state.session_usage))

        st.divider()
        st.caption("This is a demo, limited to 5 questions per session.")


def render_sources(documents):
    if not documents:
        return
    with st.expander(f"Sources ({len(documents)} retrieved passages)"):
        for i, doc in enumerate(documents, start=1):
            page = doc.metadata.get("page", "N/A")
            st.markdown(f"**Passage {i} · page {page}**")
            st.write(doc.page_content)
            if i < len(documents):
                st.divider()


def render_message(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] != "assistant":
            return
        render_sources(message.get("documents", []))
        if SHOW_COST and message.get("usage"):
            st.caption(f"Cost: {format_usage(message['usage'])}")


def render_history():
    if not st.session_state.messages:
        st.info("Ask a question about the document to get started.")
    for message in st.session_state.messages:
        render_message(message)


# ---------------------------------------------------------------- chat flow

def limit_error():
    """Return a reason the question can't be asked right now, or None."""
    if st.session_state.question_count >= MAX_QUESTIONS:
        return f"You have reached the demo limit of {MAX_QUESTIONS} questions for this session."

    elapsed = time.time() - st.session_state.last_request_time
    if elapsed < COOLDOWN_SECONDS:
        wait = int(COOLDOWN_SECONDS - elapsed) + 1
        return f"Please wait {wait} seconds before asking another question."

    return None


def handle_question(question, rag_chain, retriever):
    error = limit_error()
    if error:
        st.warning(error)
        return

    st.session_state.last_request_time = time.time()

    with st.chat_message("user"):
        st.markdown(question)

    # Memory: everything said before this question.
    history = list(st.session_state.messages)

    with st.chat_message("assistant"):
        with st.spinner("Searching and generating answer..."):
            try:
                result = answer_question(rag_chain, retriever, question, history)
            except Exception as e:
                # Nothing is saved, so history stays in question/answer pairs.
                st.error(f"Error while answering: {e}")
                return

    st.session_state.question_count += 1
    st.session_state.session_usage += result.usage
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "documents": result.documents,
            "usage": result.usage,
        }
    )
    # Redraw so the answer, sources and sidebar counters all show fresh values.
    st.rerun()


# ---------------------------------------------------------------- app

def main():
    init_state()
    render_header()
    render_sidebar()

    try:
        rag_chain, retriever = load_rag()
    except Exception as e:
        st.error(f"Failed to initiate RAG system: {e}")
        st.stop()

    render_history()

    question = st.chat_input("Ask a question about the document...")
    if question:
        handle_question(question, rag_chain, retriever)


if __name__ == "__main__":
    main()

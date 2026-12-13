import logging
import time

import streamlit as st

from app import build_retriever_for_documents
from config import (
    SHOW_COST,
    QUESTIONS_PER_IP_PER_DAY,
    QUESTIONS_PER_DAY_TOTAL,
    MAX_UPLOAD_MB,
    MAX_UPLOAD_PAGES,
    UPLOADS_PER_IP_PER_DAY,
    UPLOADS_PER_DAY_TOTAL,
)
from generation.chain import create_rag_chain
from generation.pipeline import answer_question
from ingestion.upload import PDFRejected, check_pdf, check_text, load_pdf_bytes
from retrieval.reranker import get_reranker
from utils.cost import Usage, format_cost
from utils.errors import friendly_error
from utils.limits import shared_limiter
from utils.logging_setup import setup_logging

MAX_QUESTIONS = 5
COOLDOWN_SECONDS = 15

setup_logging()
logger = logging.getLogger("streamlit_app")

st.set_page_config(
    page_title="Evolving RAG System",
    page_icon="📚",
    layout="wide",
)


# ---------------------------------------------------------------- setup

@st.cache_resource
def load_chain():
    """
    The answer chain is the same for every document, so build it once.
    Loading the reranker here too makes the first upload faster.
    """
    get_reranker()
    return create_rag_chain()


def question_limiter():
    """Shared by every session, so a page refresh can't reset it."""
    return shared_limiter("questions", QUESTIONS_PER_IP_PER_DAY, QUESTIONS_PER_DAY_TOTAL)


def upload_limiter():
    return shared_limiter("PDF uploads", UPLOADS_PER_IP_PER_DAY, UPLOADS_PER_DAY_TOTAL)


def visitor_id():
    """
    The visitor's IP address. Behind a hosting proxy the real IP is the first
    entry of X-Forwarded-For; running locally there is no IP, so all local
    sessions share one "local" bucket.
    """
    forwarded = st.context.headers.get("X-Forwarded-For", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    ip = st.context.ip_address
    return ip if isinstance(ip, str) and ip else "local"


def init_state():
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("question_count", 0)
    st.session_state.setdefault("last_request_time", 0)
    # Running totals shown to the user: answers and PDF indexing, kept apart.
    st.session_state.setdefault("session_usage", Usage())
    st.session_state.setdefault("indexing_cost", 0.0)
    # Set once the user has uploaded their own PDF (kept for this session only).
    st.session_state.setdefault("user_retriever", None)
    st.session_state.setdefault("user_doc", None)  # {"name", "pages"}
    # Changing the uploader's key empties it after a successful upload.
    st.session_state.setdefault("uploader_key", 0)


# ---------------------------------------------------------------- rendering

def render_header():
    st.title("📚 Evolving RAG System")
    st.caption(
        "Hybrid BM25 + vector retrieval with FlashRank reranking. "
        "Upload a PDF and ask questions about it; answers come only from your document."
    )


def render_document_section():
    st.header("Document")
    user_doc = st.session_state.user_doc
    uploads_left = upload_limiter().remaining(visitor_id())

    if user_doc:
        pages = user_doc["pages"]
        st.success(f"Answering from **{user_doc['name']}** ({pages} page{'s' if pages != 1 else ''}).")
        if SHOW_COST:
            st.caption(f"Indexing this PDF cost {format_cost(user_doc['index_cost'])}.")
    else:
        st.caption("No document yet. Upload a PDF to start asking questions.")

    if uploads_left == 0:
        st.caption("You have used today's PDF uploads. You can upload more tomorrow.")
        return

    label = "Upload a different PDF" if user_doc else "Upload a PDF"
    file = st.file_uploader(
        f"{label} (max {MAX_UPLOAD_MB} MB, {MAX_UPLOAD_PAGES} pages)",
        type=["pdf"],
        key=f"uploader_{st.session_state.uploader_key}",
    )
    st.caption(f"Uploads left today: {uploads_left} of {UPLOADS_PER_IP_PER_DAY}")
    if file is None:
        return

    if user_doc:
        st.caption("This replaces your current PDF and starts a new chat.")
    if st.button("Use this PDF", type="primary", use_container_width=True):
        process_upload(file)


def render_sidebar():
    with st.sidebar:
        render_document_section()
        st.divider()

        st.header("Session")
        # Whichever limit runs out first: this session's, or today's for this visitor.
        remaining = min(
            MAX_QUESTIONS - st.session_state.question_count,
            question_limiter().remaining(visitor_id()),
        )
        st.progress(
            remaining / MAX_QUESTIONS,
            text=f"Questions remaining: {remaining}",
        )
        st.caption(f"Cooldown between questions: {COOLDOWN_SECONDS} seconds")

        # Clearing chat resets memory only; the question limit stays.
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        if SHOW_COST:  # on by default; SHOW_COST=0 in .env hides it
            render_cost_summary()

        st.divider()
        st.caption(
            f"This is a demo, limited to {MAX_QUESTIONS} questions per session "
            f"and {QUESTIONS_PER_IP_PER_DAY} per day."
        )


def render_cost_summary():
    st.divider()
    st.header("Cost")
    answers = st.session_state.session_usage
    indexing = st.session_state.indexing_cost
    st.metric("This session", format_cost(answers.cost + indexing))
    st.caption(
        f"Questions: {format_cost(answers.cost)} "
        f"({answers.input_tokens:,} input + {answers.output_tokens:,} output tokens)"
    )
    st.caption(f"PDF indexing: {format_cost(indexing)}")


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
        usage = message.get("usage")
        if SHOW_COST and usage:
            st.caption(
                f"💲 Cost of this question: {format_cost(usage.cost)} · "
                f"{usage.input_tokens:,} input + {usage.output_tokens:,} output tokens"
            )


def render_history():
    if not st.session_state.user_doc:
        st.info("👈 Upload a PDF in the sidebar to get started.")
    elif not st.session_state.messages:
        st.info(f"Ask a question about {st.session_state.user_doc['name']}.")
    for message in st.session_state.messages:
        render_message(message)


# ---------------------------------------------------------------- upload flow

def process_upload(file):
    """
    Check the PDF (free), then count the upload and embed it (costs money).
    An upload is only counted once the file has passed every free check.
    """
    data = file.getvalue()
    visitor = visitor_id()

    with st.status("Preparing your PDF...", expanded=True) as status:
        try:
            st.write("Checking the file...")
            pages = check_pdf(data)
            st.write(f"Reading {pages} pages...")
            documents = load_pdf_bytes(data, file.name)
            check_text(documents)
        except PDFRejected as rejected:
            logger.info("Upload rejected (%s): %s", file.name, rejected)
            status.update(label="This PDF can't be used", state="error")
            st.error(str(rejected))
            return

        error = upload_limiter().try_consume(visitor)
        if error:
            status.update(label="Upload limit reached", state="error")
            st.warning(error)
            return

        start = time.perf_counter()
        try:
            st.write("Building the search index (this can take a minute for large PDFs)...")
            retriever, chunk_count, index_usage = build_retriever_for_documents(documents)
        except Exception as error:
            # Not the user's fault (e.g. OpenAI timeout), so give the upload back.
            upload_limiter().refund(visitor)
            logger.exception("Indexing failed for upload %s", file.name)
            status.update(label="Something went wrong", state="error")
            st.error(friendly_error(error))
            return

        logger.info(
            "Upload indexed: %s | %.1f MB | %d pages | %d chunks | ~%d tokens | $%.5f | %.1fs",
            file.name, len(data) / (1024 * 1024), pages, chunk_count,
            index_usage.input_tokens, index_usage.cost, time.perf_counter() - start,
        )
        status.update(label="Your PDF is ready", state="complete")

    st.session_state.user_retriever = retriever
    st.session_state.user_doc = {"name": file.name, "pages": pages, "index_cost": index_usage.cost}
    st.session_state.indexing_cost += index_usage.cost
    st.session_state.uploader_key += 1
    # Earlier answers (if any) were about another document; start a fresh chat.
    st.session_state.messages = []
    st.rerun()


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
    error = limit_error() or question_limiter().try_consume(visitor_id())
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
                # Details are logged by answer_question; the user gets a short message.
                # Nothing is saved, so history stays in question/answer pairs.
                st.error(friendly_error(e))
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

    try:
        rag_chain = load_chain()
    except Exception:
        logger.exception("RAG pipeline failed to start")
        st.error("The app could not start. Please try again in a few minutes.")
        st.stop()

    render_sidebar()
    render_history()

    retriever = st.session_state.user_retriever
    question = st.chat_input(
        "Ask a question about your PDF..." if retriever else "Upload a PDF to start",
        disabled=retriever is None,
    )
    if question and retriever:
        handle_question(question, rag_chain, retriever)


if __name__ == "__main__":
    main()

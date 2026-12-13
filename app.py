import argparse

from ingestion.loader import load_pdf
from ingestion.splitter import spilt_documents
from ingestion.indexer import load_or_create_vector_store, create_vector_store
from retrieval.retriever import create_retriever
from generation.chain import create_rag_chain
from generation.pipeline import answer_question
from utils.cost import Usage, format_usage, estimate_embedding_cost
from utils.errors import friendly_error
from utils.logging_setup import setup_logging


def build_retriever_for_documents(documents):
    """
    Retriever for a user's uploaded PDF. The index is kept in memory only
    (never saved to disk), so it disappears when the browser session ends.
    Returns (retriever, chunk count, indexing Usage).
    """
    chunks = spilt_documents(documents)
    vector_store = create_vector_store(chunks)
    tokens, cost = estimate_embedding_cost(chunks)
    return create_retriever(vector_store, chunks), len(chunks), Usage(tokens, 0, cost)


def build_rag(pdf_path, index_dir=None):
    """
    Build the complete RAG pipeline for one PDF on disk.
    With `index_dir`, the FAISS index is saved there and reused until the PDF
    changes (used by the evaluation); without it, the index is in memory only.
    """
    documents = load_pdf(pdf_path)
    chunks = spilt_documents(documents)
    if index_dir:
        vector_store = load_or_create_vector_store(chunks, pdf_path, index_dir)
    else:
        vector_store = create_vector_store(chunks)
    retriever = create_retriever(vector_store, chunks)
    rag_chain = create_rag_chain()

    return rag_chain, retriever


def main():
    parser = argparse.ArgumentParser(description="Ask questions about a PDF from the command line.")
    parser.add_argument("pdf", help="path to the PDF to ask questions about")
    args = parser.parse_args()

    setup_logging()

    rag_chain, retriever = build_rag(args.pdf)

    print("\n  RAG is ready.")
    print("Type 'exit' to quit.")

    history = []
    session_usage = Usage()

    while True:
        question = input("Question: ")

        if question.lower() == "exit":
            break

        try:
            result = answer_question(rag_chain, retriever, question, history)
        except Exception as error:
            print(f"\n{friendly_error(error)} ({type(error).__name__})\n")
            continue

        session_usage += result.usage
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": result.answer})

        print("\nAnswer:")
        print(result.answer)

        print(f"\nRetrieved Documents:{len(result.documents)}")
        print(f"Cost: {format_usage(result.usage)} | session: ${session_usage.cost:.5f}")
        print("\n" + "-" * 80 + "\n")


if __name__ == "__main__":
    main()

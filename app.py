from ingestion.loader import load_pdf
from ingestion.splitter import spilt_documents
from ingestion.indexer import load_or_create_vector_store
from retrieval.retriever import create_retriever
from generation.chain import create_rag_chain
from generation.pipeline import answer_question
from utils.cost import Usage, format_usage
from utils.errors import friendly_error


PDF_PATH ="data/documents/blackbook.pdf"


def build_rag():
    """
    Build the complete RAG Pipeline.
    """
    # 1. load documents
    documents = load_pdf(PDF_PATH)
    # 2. split documents
    chunks =spilt_documents(documents)
    # 3.load the saved vector store, or embed and save it (only when the PDF changes)
    vector_store = load_or_create_vector_store(chunks, PDF_PATH)
    # 4.create retriever 
    retriever = create_retriever(vector_store,chunks)
    # 5.create rag chain 
    rag_chain = create_rag_chain()

    return rag_chain ,retriever



def main():

    rag_chain , retriever =build_rag()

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


if __name__ =="__main__":

    main()

    

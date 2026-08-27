from ingestion.loader import load_pdf
from ingestion.splitter import spilt_documents
from ingestion.indexer import create_vector_store
from retrieval.retriever import create_retriever
from generation.chain import create_rag_chain


PDF_PATH ="data/documents/blackbook.pdf"


def build_rag():
    """
    Build the complete RAG Pipeline.
    """
    # 1. load documents
    documents = load_pdf(PDF_PATH)
    # 2. split documents
    chunks =spilt_documents(documents)
    # 3.create vector store
    vector_store = create_vector_store(chunks)
    # 4.create retriever 
    retriever = create_retriever(vector_store,chunks)
    # 5.create rag chain 
    rag_chain = create_rag_chain()

    return rag_chain ,retriever



def main():

    rag_chain , retriever =build_rag()

    print("\n  RAG is ready.")
    print("Type 'exit' to quit.")

    while True:
        question = input("Question: ")

        if question.lower() == "exit":
            break

        retrieved_docs = retriever.invoke(question)

        answer = rag_chain.invoke({
            "question": question,
            "context": retrieved_docs
        })

        print("\nAnswer:")
        print(answer)

        print(f"\nRetrieved Documents:{len(retrieved_docs)}")
        print("\n" + "-" * 80 + "\n")


if __name__ =="__main__":

    main()

    

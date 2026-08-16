from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from config import EMBEDDING_MODEL

def create_vector_store(chunks):
    """
    Create embeddings for chunks and store them in FAISS
    """

    embeddings=OpenAIEmbeddings(
        model=EMBEDDING_MODEL
    )

    vector_store =FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    print("FAISS vector store created")

    return vector_store
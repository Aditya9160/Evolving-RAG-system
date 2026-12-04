from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from config import EMBEDDING_MODEL
from utils.cost import estimate_embedding_cost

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

    tokens, cost = estimate_embedding_cost(chunks)
    print(f"FAISS vector store created (indexing ~{tokens:,} tokens, ~${cost:.5f})")

    return vector_store
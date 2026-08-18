from langchain_core.runnables import RunnableLambda
from retrieval.reranker import FlashRankReranker

from config import RETRIEVAL_K ,MMR_LAMBDA

def create_retriever(vector_store):
    """
    Create a similarity-based retriever from the vector store. 
    """

    base_retriever =vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k":RETRIEVAL_K,
            "lambda_mult":MMR_LAMBDA
        }
    )

    reranker =FlashRankReranker()

    def retrieve_and_rerank(question):

        documents =base_retriever.invoke(question)

        print(
            f"Retrieved candidates :{len(documents)}"
        )

        ranked_documents =reranker.rerank(
            question,
            documents
        )

        print(
            f"Final documents:{len(ranked_documents)}"
        )
        return ranked_documents
    return RunnableLambda(retrieve_and_rerank)
import logging

from langchain_core.runnables import RunnableLambda
from retrieval.reranker import get_reranker
from langchain_community.retrievers import BM25Retriever

from config import RETRIEVAL_K ,MMR_LAMBDA ,BM25_K ,VECTOR_WEIGHT ,BM25_WEIGHT ,RRF_K

logger = logging.getLogger(__name__)

def reciprocal_rank_fusion(vector_docs,bm25_docs,vector_weight=VECTOR_WEIGHT,bm25_weight=BM25_WEIGHT,rrf_k=RRF_K):
    """
    Combine vector-search and BM25 results using Reciprocal Rank Fusion (RRF).
    Documents appearing high in both rankings recieve higher combined scores.
    """

    scores={}
    documents={}

    #vector retrieval contribution

    for rank ,doc in enumerate(vector_docs,start=1):
        doc_id =doc.page_content

        if doc_id not in documents:
            documents[doc_id] = doc

        scores[doc_id] = scores.get(doc_id, 0.0)

        scores[doc_id] += (vector_weight /(rrf_k+rank))


    #bm25 contribution

    for rank ,doc in enumerate(bm25_docs ,start=1):

        doc_id =doc.page_content

        if doc_id not in documents:
            documents[doc_id] = doc
        
        scores[doc_id] = scores.get(doc_id, 0.0)
        
        scores[doc_id] += (bm25_weight /(rrf_k+rank))

    #sort by fused score

    ranked_ids = sorted(
        scores.keys(),
        key= lambda doc_id: scores[doc_id],
        reverse= True,
    )

    return [documents[doc_id] for doc_id in ranked_ids]


def create_retriever(vector_store, chunks, reranker=None):
    """
    Create a hybrid retriever from the vector store.
            MMR vector search
                    +
                  BM25
                    ↓
                   RRF
                    ↓
                FlashRank
                    ↓
              final documents
    """
    # vector retriever
    vector_retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": RETRIEVAL_K,
            "lambda_mult": MMR_LAMBDA,
        },
    )

    # BM25 retriever
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = BM25_K

    # FlashRank reranker (shared across retrievers unless one is passed in)
    reranker = reranker or get_reranker()

    def pages(docs):
        return [doc.metadata.get("page", "N/A") for doc in docs]

    def retrieve_and_rerank(question):
        vector_docs = vector_retriever.invoke(question)
        bm25_docs = bm25_retriever.invoke(question)
        hybrid_docs = reciprocal_rank_fusion(vector_docs, bm25_docs)
        ranked_documents = reranker.rerank(question, hybrid_docs)

        logger.debug(
            "Retrieval: vector pages %s | BM25 pages %s | %d unique after RRF | final pages %s",
            pages(vector_docs), pages(bm25_docs), len(hybrid_docs), pages(ranked_documents),
        )
        return ranked_documents

    return RunnableLambda(retrieve_and_rerank)

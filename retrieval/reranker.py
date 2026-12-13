import logging
import threading

from flashrank import Ranker, RerankRequest

from config import RERANKER_MODEL, TOP_K

logger = logging.getLogger(__name__)


class FlashRankReranker:
    def __init__(self):
        logger.info("Loading reranker: %s", RERANKER_MODEL)

        self.ranker = Ranker(
            model_name=RERANKER_MODEL
        )

    def rerank(self, query, documents):
        """
        Rerank retrieved LangChain Documents using FlashRank.
        Returns the TOP_K documents.
        """

        if not documents:
            return []

        passages = [
            {
                "id": index,
                "text": doc.page_content,
            }
            for index, doc in enumerate(documents)
        ]

        rerank_request = RerankRequest(
            query=query,
            passages=passages
        )

        results = self.ranker.rerank(rerank_request)

        # FlashRank returns passages sorted by relevance.
        top_results = results[:TOP_K]

        # Convert the ranked passages back to the original LangChain Documents.
        ranked_documents = [
            documents[result["id"]]
            for result in top_results
        ]

        return ranked_documents


_shared_reranker = None
_shared_lock = threading.Lock()


def get_reranker():
    """
    One reranker for the whole process. Loading the model takes a few
    seconds, so every retriever (default PDF and each upload) shares it.
    """
    global _shared_reranker
    with _shared_lock:
        if _shared_reranker is None:
            _shared_reranker = FlashRankReranker()
        return _shared_reranker

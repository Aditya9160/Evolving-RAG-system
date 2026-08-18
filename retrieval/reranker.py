from flashrank import Ranker ,RerankRequest

from config import RERANKER_MODEL ,TOP_K

class FlashRankReranker:
    def __init__(self):
        print(f"Loading reranker:{RERANKER_MODEL}")

        self.ranker =Ranker(
            model_name=RERANKER_MODEL
        )

    def rerank(self, query, documents):
        """
        Rerank retrieved LangChain Documents using FlashRank.
        Returns the TOP_K documents.
        """

        if not documents:
            return []

        passages =[
            {
                "id" : index,
                "text": doc.page_content,
            }
            for index , doc in enumerate(documents)
        ]

        rerank_request =RerankRequest(
            query=query,
            passages=passages
        )

        results= self.ranker.rerank(rerank_request)

        #FlashRank returns passages sorted by relevance.
        top_results =results[:TOP_K]

        #Convert the ranked passages back to 
        #the original LangChain Documents.
        ranked_documents=[
            documents[result["id"]]
            for result in top_results
        ]

        return ranked_documents
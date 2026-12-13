from retrieval.retriever import reciprocal_rank_fusion
from tests.helpers import doc


def test_doc_found_by_both_retrievers_ranks_first():
    shared = "chunk found by both"
    vector = [doc("vector only"), doc(shared)]
    bm25 = [doc("bm25 only"), doc(shared)]

    fused = reciprocal_rank_fusion(vector, bm25, vector_weight=0.5, bm25_weight=0.5, rrf_k=60)

    assert fused[0].page_content == shared


def test_same_text_from_both_lists_is_merged_once():
    # Different Document objects with the same text must count as one chunk.
    fused = reciprocal_rank_fusion([doc("same text")], [doc("same text")])
    assert [d.page_content for d in fused] == ["same text"]


def test_scores_follow_rrf_formula():
    # A doc at rank 1 in one list (0.5/61) beats a doc at rank 2 in one list (0.5/62).
    fused = reciprocal_rank_fusion([doc("a"), doc("b")], [], rrf_k=60)
    assert [d.page_content for d in fused] == ["a", "b"]


def test_empty_inputs():
    assert reciprocal_rank_fusion([], []) == []

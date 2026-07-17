from retrieve import reciprocal_rank_fusion


def test_reciprocal_rank_fusion_merges_by_combined_rank():
    bm25_ranked = ["a", "b", "c"]
    vector_ranked = ["b", "a", "c"]
    result = reciprocal_rank_fusion([bm25_ranked, vector_ranked])
    assert result[0] in ("a", "b")  # 두 랭킹 모두에서 상위인 문서가 1등
    assert set(result) == {"a", "b", "c"}


def test_reciprocal_rank_fusion_only_in_one_ranking_ranks_lower():
    result = reciprocal_rank_fusion([["a", "b"], ["a"]])
    assert result == ["a", "b"]


def test_reciprocal_rank_fusion_empty_input():
    assert reciprocal_rank_fusion([]) == []

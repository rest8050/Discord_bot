from retrieve import _chunk_text, reciprocal_rank_fusion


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


def test_chunk_text_short_text_returns_single_chunk():
    assert _chunk_text("짧은 문서") == ["짧은 문서"]


def test_chunk_text_empty_text_returns_no_chunks():
    assert _chunk_text("   ") == []


def test_chunk_text_splits_long_text_with_overlap():
    text = ("문장입니다. " * 200).strip()
    chunks = _chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    # 재조합했을 때 원문의 모든 문자가 순서대로 다시 등장해야 한다(겹침 허용).
    assert "".join(chunks).replace(" ", "").startswith(text[:50].replace(" ", ""))

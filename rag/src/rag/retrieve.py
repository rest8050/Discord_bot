"""검색: 벡터 전용 search()와 BM25+벡터 하이브리드 hybrid_search()(RRF 병합)."""

from qdrant_client.models import Filter, FieldCondition, MatchValue, Range

from . import index


def search(query, k=5, source=None, min_page=None):
    conds = []
    if source is not None:
        conds.append(FieldCondition(key="source", match=MatchValue(value=source)))
    if min_page is not None:
        conds.append(FieldCondition(key="page_start", range=Range(gte=min_page)))
    flt = Filter(must=conds) if conds else None

    query_vec = index.embedder.encode([query], normalize_embeddings=True)[0]
    pts = index.qc.query_points("kb", query=query_vec.tolist(), limit=k, query_filter=flt).points
    return [(p.payload["source"], p.payload["page_start"], p.payload["text"]) for p in pts]


# ---------- 하이브리드 검색 (BM25 + 벡터, RRF 병합) ----------

def reciprocal_rank_fusion(rankings: list[list[int]], rrf_k: int = 60) -> list[int]:
    """여러 랭킹(문서 id 순위 리스트)을 RRF로 병합해 점수 내림차순 id 리스트를 반환한다."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def _passes_filter(chunk: dict, source: str | None, min_page: int | None) -> bool:
    if source is not None and chunk["source"] != source:
        return False
    if min_page is not None and chunk["page_start"] < min_page:
        return False
    return True


def hybrid_search(query, k=5, candidate_k=20, source=None, min_page=None, rrf_k=60):
    """BM25 top-N과 벡터 top-N을 각각 뽑아 RRF로 병합하는 하이브리드 검색."""
    if index.qc is None or index.bm25 is None:
        raise RuntimeError("vectorize_chunks()를 먼저 호출해서 인덱스를 만들어야 합니다.")

    bm25_scores = index.bm25.get_scores(index._tokenize(query))
    bm25_ranked = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)

    query_vec = index.embedder.encode([query], normalize_embeddings=True)[0]
    # source/min_page 필터를 BM25 쪽에도 동일하게 적용하려고 후보를 넉넉히 뽑은 뒤 파이썬에서 같이 필터링
    vector_ranked = [
        p.id for p in index.qc.query_points("kb", query=query_vec.tolist(), limit=candidate_k * 3).points
    ]

    def keep(doc_id: int) -> bool:
        return _passes_filter(index.chunks_store[doc_id], source, min_page)

    bm25_filtered = [i for i in bm25_ranked if keep(i)][:candidate_k]
    vector_filtered = [i for i in vector_ranked if keep(i)][:candidate_k]

    fused_ids = reciprocal_rank_fusion([bm25_filtered, vector_filtered], rrf_k=rrf_k)[:k]
    return [
        (index.chunks_store[i]["source"], index.chunks_store[i]["page_start"], index.chunks_store[i]["text"])
        for i in fused_ids
    ]

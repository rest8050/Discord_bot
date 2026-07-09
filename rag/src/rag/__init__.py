"""RAG 파이프라인 공개 API.

- 인덱스 구축: build_index(pdf_path, output_path)
- 검색: search(query, ...), hybrid_search(query, ...)
"""

from . import index
from .ingest import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    load_jsonl,
    run as build_chunks,
    save_jsonl,
)
from .index import create_vectordb, vectorize_chunks
from .retrieve import hybrid_search, reciprocal_rank_fusion, search

__all__ = [
    "index",
    "build_chunks",
    "build_index",
    "load_jsonl",
    "save_jsonl",
    "create_vectordb",
    "vectorize_chunks",
    "search",
    "hybrid_search",
    "reciprocal_rank_fusion",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_OVERLAP",
]


def build_index(
    pdf_path: str,
    output_path: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """PDF -> 청크 생성 -> 벡터+BM25 인덱스 구축까지 한 번에 처리한다."""
    chunks = build_chunks(pdf_path, output_path, chunk_size, chunk_overlap)
    vectorize_chunks(chunks)
    return chunks

"""RAG 수집(ingest) 파이프라인 공개 API.

- 인덱스 구축: build_index(pdf_path, output_path)

검색(서빙)은 이 패키지가 담당하지 않는다. 하이브리드 검색은
mcp/server.py(MCP 서버)가 단일 진입점으로 서빙한다.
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

__all__ = [
    "index",
    "build_chunks",
    "build_index",
    "load_jsonl",
    "save_jsonl",
    "create_vectordb",
    "vectorize_chunks",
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

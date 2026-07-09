"""rag 패키지의 하이브리드 검색을 LangChain 도구로 노출한다."""

from pathlib import Path

import rag
from langchain_core.tools import tool

# rag 패키지 설치 위치 기준 data/ 경로 (실행 위치 cwd에 의존하지 않음)
_RAG_DATA = Path(rag.__file__).resolve().parents[2] / "data"
_PDF_PATH = _RAG_DATA / "react.pdf"
_CHUNKS_PATH = _RAG_DATA / "chunks.jsonl"


def _ensure_index_built() -> None:
    """인덱스(임베딩 모델 로드 포함)는 무거우니 툴이 처음 호출될 때만 만든다."""
    if rag.index.qc is None:
        rag.build_index(str(_PDF_PATH), str(_CHUNKS_PATH))


@tool
def search_project_docs(query: str) -> list[dict]:
    """프로젝트 문서(논문/스펙/회의록 등)에서 질의와 관련된 내용을 하이브리드 검색(BM25+벡터)으로 찾는다."""
    _ensure_index_built()
    return [
        {"source": s, "page": p, "text": t}
        for s, p, t in rag.hybrid_search(query, k=5)
    ]

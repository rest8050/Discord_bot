"""
LangChain Retriever -> MCP Tool 서버 (단일 파일)

구성:
- 벡터스토어: Chroma (로컬, 디스크에 영구 저장)
- 임베딩: HuggingFace BAAI/bge-m3 (다국어, 로컬 실행, API 키 불필요)
- 어휘 검색: BM25 (rank_bm25) - Chroma 컬렉션 전체 문서로 매 색인 변경 시 재구축
- 하이브리드 검색: BM25 top-N과 벡터 top-N을 RRF(Reciprocal Rank Fusion)로 병합
- MCP: 공식 Python MCP SDK의 FastMCP

설치:
    pip install mcp langchain langchain-chroma langchain-huggingface sentence-transformers rank_bm25 --break-system-packages

실행 (stdio, Claude Desktop 등에 연결):
    python retrieve.py

주의:
- 최초 실행 시 BAAI/bge-m3 모델(약 2GB)을 허깅페이스에서 다운로드합니다.
- CHROMA_DIR 안에 데이터가 없으면 SAMPLE_DOCS를 넣어 데모용으로 초기화합니다.
  실제 사용 시에는 add_document()로 원하는 문서를 넣거나, 별도 스크립트로 미리 인덱싱하세요.
- BM25 인덱스는 디스크에 저장되지 않고, 서버 시작 시와 add_document() 호출 후 Chroma
  컬렉션 전체를 다시 읽어 메모리에서 재구축합니다. 문서 수가 아주 많아지면 add_document()
  호출마다 재구축 비용이 커질 수 있습니다.
"""

import os
import re

from mcp.server.fastmcp import FastMCP
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------------------
# 1. 임베딩 + 벡터스토어(Chroma) 준비
# ---------------------------------------------------------------------------

CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
COLLECTION_NAME = "rag_collection"

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},          # GPU 있으면 "cuda"로 변경
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR,
)
_collection = vectorstore._collection

# 데모용 초기 문서 (컬렉션이 비어있을 때만 삽입)
SAMPLE_DOCS = [
    Document(page_content="랭그래프는 LLM 워크플로우를 노드와 엣지로 이루어진 그래프로 표현하는 오케스트레이션 프레임워크다.",
              metadata={"source": "sample", "topic": "langgraph"}),
    Document(page_content="RAG는 검색(retrieval)으로 얻은 문서를 컨텍스트로 주입해 LLM 생성 품질을 높이는 기법이다.",
              metadata={"source": "sample", "topic": "rag"}),
    Document(page_content="MCP(Model Context Protocol)는 모델이 외부 도구나 데이터 소스와 표준화된 방식으로 통신하게 해주는 프로토콜이다.",
              metadata={"source": "sample", "topic": "mcp"}),
]

if _collection.count() == 0:
    vectorstore.add_documents(SAMPLE_DOCS)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# ---------------------------------------------------------------------------
# 2. BM25 인덱스 (Chroma 컬렉션 전체로부터 구축) + 하이브리드 검색
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "on", "in", "at", "of", "to", "for",
    "and", "or", "but", "with", "as", "by", "from", "what", "which", "who",
    "how", "when", "where", "why", "it", "its", "do", "does", "did",
}


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


_bm25: BM25Okapi | None = None
_bm25_ids: list[str] = []
_id_to_doc: dict[str, dict] = {}  # chroma id -> {"text": ..., "metadata": ...}


def _rebuild_bm25_index() -> None:
    """Chroma 컬렉션 전체 문서를 다시 읽어 BM25 인덱스를 재구축한다."""
    global _bm25, _bm25_ids, _id_to_doc

    data = _collection.get(include=["documents", "metadatas"])
    _bm25_ids = data["ids"]
    _id_to_doc = {
        doc_id: {"text": text, "metadata": meta or {}}
        for doc_id, text, meta in zip(_bm25_ids, data["documents"], data["metadatas"])
    }
    _bm25 = BM25Okapi([_tokenize(text) for text in data["documents"]]) if _bm25_ids else None


_rebuild_bm25_index()


def reciprocal_rank_fusion(rankings: list[list[str]], rrf_k: int = 60) -> list[str]:
    """여러 랭킹(문서 id 순위 리스트)을 RRF로 병합해 점수 내림차순 id 리스트를 반환한다."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def hybrid_search(query: str, k: int = 4, candidate_k: int = 20, rrf_k: int = 60) -> list[tuple[str, str, dict]]:
    """BM25 top-N과 벡터 top-N을 각각 뽑아 RRF로 병합하는 하이브리드 검색.

    Returns: [(doc_id, text, metadata), ...]
    """
    if _bm25 is None or not _bm25_ids:
        return []

    bm25_scores = _bm25.get_scores(_tokenize(query))
    bm25_ranked_idx = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:candidate_k]
    bm25_ranked_ids = [_bm25_ids[i] for i in bm25_ranked_idx]

    query_vec = embeddings.embed_query(query)
    vector_result = _collection.query(query_embeddings=[query_vec], n_results=min(candidate_k, len(_bm25_ids)))
    vector_ranked_ids = vector_result["ids"][0]

    fused_ids = reciprocal_rank_fusion([bm25_ranked_ids, vector_ranked_ids], rrf_k=rrf_k)[:k]
    return [(doc_id, _id_to_doc[doc_id]["text"], _id_to_doc[doc_id]["metadata"]) for doc_id in fused_ids]


# ---------------------------------------------------------------------------
# 3. MCP 서버 + 도구 정의
# ---------------------------------------------------------------------------

mcp = FastMCP(name="rag-retriever")


@mcp.tool()
def search_documents(query: str, k: int = 4) -> str:
    """벡터스토어에서 질의와 관련된 문서를 검색해서 반환한다 (벡터 검색 전용).

    Args:
        query: 검색할 질문 또는 키워드
        k: 반환할 문서 개수 (기본 4)
    """
    docs = vectorstore.as_retriever(search_kwargs={"k": k}).invoke(query)
    if not docs:
        return "관련 문서를 찾지 못했습니다."

    results = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        results.append(f"[{i}] (source: {source})\n{doc.page_content}")
    return "\n\n".join(results)


@mcp.tool()
def hybrid_search_documents(query: str, k: int = 4, candidate_k: int = 20) -> str:
    """BM25(어휘)와 벡터 검색을 RRF로 병합한 하이브리드 검색 결과를 반환한다.

    키워드가 그대로 포함된 문서(BM25가 강함)와 의미가 비슷한 문서(벡터가 강함)를
    모두 잡아내고 싶을 때 search_documents 대신 사용한다.

    Args:
        query: 검색할 질문 또는 키워드
        k: 반환할 문서 개수 (기본 4)
        candidate_k: BM25/벡터 각각에서 뽑을 후보 개수 (기본 20)
    """
    results = hybrid_search(query, k=k, candidate_k=candidate_k)
    if not results:
        return "관련 문서를 찾지 못했습니다."

    formatted = []
    for i, (_doc_id, text, metadata) in enumerate(results, 1):
        source = metadata.get("source", "unknown")
        formatted.append(f"[{i}] (source: {source})\n{text}")
    return "\n\n".join(formatted)


@mcp.tool()
def add_document(text: str, source: str = "manual") -> str:
    """새 문서를 벡터스토어에 추가한다 (색인). 추가 후 BM25 인덱스도 함께 재구축된다.

    Args:
        text: 추가할 문서 본문
        source: 출처 라벨 (메타데이터)
    """
    doc = Document(page_content=text, metadata={"source": source})
    vectorstore.add_documents([doc])
    _rebuild_bm25_index()
    return f"문서 1건을 추가했습니다. (source: {source})"


@mcp.tool()
def collection_stats() -> str:
    """현재 벡터스토어에 저장된 문서 개수를 반환한다."""
    count = _collection.count()
    return f"컬렉션 '{COLLECTION_NAME}'에 총 {count}개 문서가 저장되어 있습니다."


# ---------------------------------------------------------------------------
# 4. 실행 (stdio transport)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run(transport="stdio")

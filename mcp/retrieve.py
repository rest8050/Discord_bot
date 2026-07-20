"""
RAG 검색 엔진 (로직 모듈)

이 파일은 MCP 서버가 아니라 순수 로직 모듈입니다. MCP tool 등록/서버 구동은
server.py가 담당하고, 여기서는 검색·색인 함수만 제공합니다.

무거운 초기화(bge-m3 모델 로딩 ~15초, Chroma/BM25 구축)는 import 시점이 아니라
initialize()를 호출할 때 수행됩니다. server.py가 서버 startup 시 이 initialize()를
백그라운드 스레드로 돌려서, MCP initialize 핸드셰이크를 막지 않도록 합니다.
준비 여부는 is_ready()로 확인합니다.

구성:
- 벡터스토어: Chroma (로컬, 디스크에 영구 저장)
- 임베딩: HuggingFace BAAI/bge-m3 (다국어, 로컬 실행, API 키 불필요)
- 어휘 검색: BM25 (rank_bm25) - Chroma 컬렉션 전체 문서로 매 색인 변경 시 재구축
- 하이브리드 검색: BM25 top-N과 벡터 top-N을 RRF(Reciprocal Rank Fusion)로 병합

공개 API:
- initialize()                               : 무거운 초기화 (블로킹, 멱등). 스레드에서 호출.
- is_ready()                                 : 초기화 완료 여부 (bool)
- hybrid_search_documents(query, k, ...)     : BM25+벡터 하이브리드 (포맷된 문자열 반환)
- add_document(text, source)                 : 문서를 청크 단위로 나눠 색인 + BM25 재구축
- collection_stats()                         : 저장 문서 개수
- hybrid_search(query, k, ...)               : 하이브리드 검색 (구조화 결과 반환)

주의:
- 검색/색인 함수는 initialize()가 끝난(is_ready()==True) 상태를 전제로 합니다.
  준비 여부 판단(로딩 중이면 안내 메시지 반환 등)은 호출자(server.py)가 담당합니다.
- 최초 initialize() 시 BAAI/bge-m3 모델(약 2GB)을 허깅페이스에서 다운로드/로딩합니다.
- CHROMA_DIR 안에 데이터가 없으면 SAMPLE_DOCS를 넣어 데모용으로 초기화합니다.
- BM25 인덱스는 디스크에 저장되지 않고, initialize() 시와 add_document() 호출 후 Chroma
  컬렉션 전체를 다시 읽어 메모리에서 재구축합니다.
"""

from __future__ import annotations  # 타입 힌트를 문자열로 지연 평가 -> 무거운 클래스 import 불필요

import os
import re
import threading

# 주의: torch/langchain/chromadb 등 무거운 라이브러리는 여기서 import하지 않는다.
# import retrieve 자체를 가볍게 유지해서 MCP initialize 핸드셰이크를 막지 않기 위함.
# 실제 import는 initialize()(백그라운드 스레드) 안에서 이뤄진다. 아래 타입 힌트의
# HuggingFaceEmbeddings/Chroma/BM25Okapi 이름은 from __future__ annotations 덕에
# 문자열로만 남고 평가되지 않으므로, 모듈 최상단에 import가 없어도 안전하다.

# ---------------------------------------------------------------------------
# 0. 설정 + 지연 초기화되는 전역 상태
# ---------------------------------------------------------------------------

CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
COLLECTION_NAME = "rag_collection"

# 아래 전역들은 import 시점에는 None/빈 값이고, initialize()에서 실제로 채워진다.
embeddings: HuggingFaceEmbeddings | None = None
vectorstore: Chroma | None = None
_collection = None

_bm25: BM25Okapi | None = None
_bm25_ids: list[str] = []
_id_to_doc: dict[str, dict] = {}  # chroma id -> {"text": ..., "metadata": ...}

_ready = False
_init_lock = threading.Lock()

# 데모용 초기 문서 (컬렉션이 비어있을 때만 삽입). Document import이 무거우므로
# 실제 객체 생성은 initialize() 안에서 하고, 여기서는 원문/메타데이터만 보관한다.
_SAMPLE_DOCS_RAW = [
    ("랭그래프는 LLM 워크플로우를 노드와 엣지로 이루어진 그래프로 표현하는 오케스트레이션 프레임워크다.",
     {"source": "sample", "topic": "langgraph"}),
    ("RAG는 검색(retrieval)으로 얻은 문서를 컨텍스트로 주입해 LLM 생성 품질을 높이는 기법이다.",
     {"source": "sample", "topic": "rag"}),
    ("MCP(Model Context Protocol)는 모델이 외부 도구나 데이터 소스와 표준화된 방식으로 통신하게 해주는 프로토콜이다.",
     {"source": "sample", "topic": "mcp"}),
]


# ---------------------------------------------------------------------------
# 1. 초기화 (무거운 로딩) + 준비 상태
# ---------------------------------------------------------------------------

def is_ready() -> bool:
    """무거운 초기화가 끝났는지 여부."""
    return _ready


def initialize() -> None:
    """임베딩 모델 로딩 + Chroma/BM25 구축. 블로킹 함수이며 멱등하다.

    server.py가 startup 시 별도 스레드(asyncio.to_thread)에서 호출한다.
    _init_lock으로 중복 초기화를 막고, 이미 준비됐으면 즉시 반환한다.
    """
    global embeddings, vectorstore, _collection, _ready

    if _ready:
        return
    with _init_lock:
        if _ready:  # 락 획득 사이에 다른 스레드가 끝냈을 수 있으니 재확인
            return

        # 무거운 import는 이 스레드 안에서 (import retrieve를 가볍게 유지)
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_chroma import Chroma
        from langchain_core.documents import Document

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

        if _collection.count() == 0:
            sample_docs = [Document(page_content=text, metadata=meta) for text, meta in _SAMPLE_DOCS_RAW]
            vectorstore.add_documents(sample_docs)

        _rebuild_bm25_index()
        _ready = True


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


def _rebuild_bm25_index() -> None:
    """Chroma 컬렉션 전체 문서를 다시 읽어 BM25 인덱스를 재구축한다."""
    global _bm25, _bm25_ids, _id_to_doc

    from rank_bm25 import BM25Okapi  # 이미 로드된 뒤엔 재import 비용 사실상 0

    data = _collection.get(include=["documents", "metadatas"])
    _bm25_ids = data["ids"]
    _id_to_doc = {
        doc_id: {"text": text, "metadata": meta or {}}
        for doc_id, text, meta in zip(_bm25_ids, data["documents"], data["metadatas"])
    }
    _bm25 = BM25Okapi([_tokenize(text) for text in data["documents"]]) if _bm25_ids else None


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
# 3. 검색 / 색인 공개 함수 (server.py가 MCP tool로 감싼다)
#    ※ is_ready()==True 를 전제로 한다. 준비 여부 판단은 호출자가 담당.
# ---------------------------------------------------------------------------

def hybrid_search_documents(query: str, k: int = 4, candidate_k: int = 20) -> str:
    """BM25(어휘)+벡터 검색을 RRF로 병합한 하이브리드 검색 결과를 포맷된 문자열로 반환한다."""
    results = hybrid_search(query, k=k, candidate_k=candidate_k)
    if not results:
        return "관련 문서를 찾지 못했습니다."

    formatted = []
    for i, (_doc_id, text, metadata) in enumerate(results, 1):
        source = metadata.get("source", "unknown")
        formatted.append(f"[{i}] (source: {source})\n{text}")
    return "\n\n".join(formatted)


_CHUNK_SIZE = 800  # 문자 수. bge-m3는 훨씬 긴 입력도 받지만, 짧게 쪼갤수록 검색 정밀도가 좋다.
_CHUNK_OVERLAP = 100  # 청크 경계에서 문맥이 끊기지 않도록 앞 청크와 겹치는 문자 수.


def _chunk_text(text: str, chunk_size: int = _CHUNK_SIZE, overlap: int = _CHUNK_OVERLAP) -> list[str]:
    """긴 텍스트를 chunk_size 문자 단위로 나눈다.

    가능하면 문단(\\n\\n) > 줄바꿈 > 공백 경계에서 자르고, 단어 중간에서 끊기는 걸 피한다.
    """
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            boundary = text.rfind("\n\n", start, end)
            if boundary <= start:
                boundary = text.rfind("\n", start, end)
            if boundary <= start:
                boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap if end - overlap > start else end
    return chunks


def add_document(text: str, source: str = "manual") -> str:
    """새 문서를 청크 단위로 나눠 벡터스토어에 추가한다 (색인). 추가 후 BM25 인덱스도 함께 재구축된다."""
    from langchain_core.documents import Document

    chunks = _chunk_text(text)
    if not chunks:
        return "빈 문서는 추가하지 않았습니다."

    docs = [
        Document(page_content=chunk, metadata={"source": source, "chunk": i, "chunk_count": len(chunks)})
        for i, chunk in enumerate(chunks)
    ]
    vectorstore.add_documents(docs)
    _rebuild_bm25_index()
    return f"문서를 {len(chunks)}개 청크로 나눠 추가했습니다. (source: {source})"


def collection_stats() -> str:
    """현재 벡터스토어에 저장된 문서 개수를 반환한다."""
    count = _collection.count()
    return f"컬렉션 '{COLLECTION_NAME}'에 총 {count}개 문서가 저장되어 있습니다."

"""Qdrant(벡터) + BM25(어휘) 인덱스 구축.

이 모듈의 전역 상태(qc/embedder/bm25/chunks_store)가 인덱스의 단일 소스다.
다른 모듈에서는 `from . import index` 후 `index.qc`처럼 속성으로 참조해야
vectorize_chunks()가 나중에 채운 값이 라이브로 반영된다.
"""

import re

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

qc: QdrantClient | None = None
embedder: SentenceTransformer | None = None
bm25: BM25Okapi | None = None
chunks_store: list[dict] | None = None  # bm25/qdrant point id(=리스트 인덱스) -> 청크 매핑


def create_vectordb():
    global qc, embedder
    qc = QdrantClient(":memory:")  # 전역 QdrantClient 객체
    embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")  # 전역 SentenceTransformer 객체


_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "on", "in", "at", "of", "to", "for",
    "and", "or", "but", "with", "as", "by", "from", "what", "which", "who",
    "how", "when", "where", "why", "it", "its", "do", "does", "did",
    "paper", "we", "our", "can", "could", "will", "would",
}


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


def vectorize_chunks(chunks: list[dict]) -> None:
    global qc, embedder, bm25, chunks_store

    if qc is None:
        create_vectordb()

    vecs = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)

    qc.recreate_collection("kb", vectors_config=VectorParams(size=vecs.shape[1], distance=Distance.COSINE))
    qc.upsert("kb", points=[PointStruct(id=i, vector=vecs[i].tolist(), payload=chunks[i]) for i in range(len(chunks))])

    # BM25도 같은 청크 리스트, 같은 id(=인덱스) 체계로 인덱싱해서 나중에 RRF에서 바로 병합 가능하게 함
    chunks_store = chunks
    bm25 = BM25Okapi([_tokenize(c["text"]) for c in chunks])

    print("저장 완료:", qc.count("kb").count, "청크 (벡터 + BM25 인덱스)")

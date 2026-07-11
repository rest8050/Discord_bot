"""

RAG MCP 서버 (단일 진입점)

retrieve.py의 검색/색인 로직을 MCP tool로 감싸서 노출한다.
로직은 retrieve.py, MCP 배선(tool 등록 + 서버 구동)은 이 파일이 담당한다.

핵심: bge-m3 모델 로딩(~15초)을 startup에서 백그라운드 스레드로 돌린다.
- MCP initialize 핸드셰이크는 즉시 응답 -> Inspector/Claude Desktop이 붙자마자 tool 목록이 뜬다.
- 로딩이 끝나기 전에 tool을 호출하면 블로킹하지 않고 "로딩 중" 안내를 즉시 반환한다(타임아웃 방지).
- 로딩 완료 후에는 검색을 asyncio.to_thread로 오프로드해 이벤트 루프를 막지 않는다.

실행 (stdio, Claude Desktop 등에 연결):
    python server.py

mcp 세션은 자동으로 꺼지지 않으므로 수동 종료가 필요함:
Get-NetTCPConnection -LocalPort 8010 -State Listen | Select-Object -Expand OwningProcess | ForEach-Object { Stop-Process -Id $_ -Force }

"""

import asyncio
import sys
from contextlib import asynccontextmanager

from mcp.server.fastmcp import FastMCP

import retrieve

_LOADING_MSG = (
    "임베딩 모델을 로딩하는 중입니다(최초 1회, 약 15~20초). "
    "잠시 후 같은 요청을 다시 시도해 주세요."
)

@asynccontextmanager
async def lifespan(server: FastMCP):
    """서버 startup 시 무거운 초기화를 백그라운드 스레드에서 시작한다(비블로킹)."""
    warmup_task = asyncio.create_task(asyncio.to_thread(retrieve.initialize))

    def _on_done(task: asyncio.Task) -> None:
        exc = task.exception()
        if exc is not None:
            print(f"[warmup] 초기화 실패: {exc!r}", file=sys.stderr)
        else:
            print("[warmup] 초기화 완료 (검색 준비됨)", file=sys.stderr)

    warmup_task.add_done_callback(_on_done)
    try:
        yield
    finally:
        if not warmup_task.done():
            warmup_task.cancel()


mcp = FastMCP(name="rag-retriever", lifespan=lifespan)


@mcp.tool()
async def hybrid_search_documents(query: str, k: int = 4, candidate_k: int = 20) -> str:
    """BM25(어휘)와 벡터 검색을 RRF로 병합한 하이브리드 검색 결과를 반환한다.

    키워드가 그대로 포함된 문서(BM25가 강함)와 의미가 비슷한 문서(벡터가 강함)를
    모두 잡아낸다. 이 서버의 유일한 검색 tool이다.

    Args:
        query: 검색할 질문 또는 키워드
        k: 반환할 문서 개수 (기본 4)
        candidate_k: BM25/벡터 각각에서 뽑을 후보 개수 (기본 20)
    """
    if not retrieve.is_ready():
        return _LOADING_MSG
    return await asyncio.to_thread(retrieve.hybrid_search_documents, query, k, candidate_k)


@mcp.tool()
async def add_document(text: str, source: str = "manual") -> str:
    """새 문서를 벡터스토어에 추가한다 (색인). 추가 후 BM25 인덱스도 함께 재구축된다.

    Args:
        text: 추가할 문서 본문
        source: 출처 라벨 (메타데이터)
    """
    if not retrieve.is_ready():
        return _LOADING_MSG
    return await asyncio.to_thread(retrieve.add_document, text, source)


@mcp.tool()
async def collection_stats() -> str:
    """현재 벡터스토어에 저장된 문서 개수를 반환한다."""
    if not retrieve.is_ready():
        return _LOADING_MSG
    return await asyncio.to_thread(retrieve.collection_stats)


if __name__ == "__main__":
    mcp.run(transport="stdio")

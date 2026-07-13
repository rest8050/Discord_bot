import os
import asyncio
import contextlib
import logging
from pathlib import Path
from typing import List
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.tools import load_mcp_tools

logger = logging.getLogger("mcp_manager")

# 이 파일: <root>/my-agent-app/src/agent/mcp_manager.py
_FILE = Path(__file__).resolve()
_ROOT = _FILE.parents[3]      # 프로젝트 루트
_APP_DIR = _FILE.parents[2]   # my-agent-app
_MCP_DIR = _ROOT / "mcp"

# PLUGINS_CONFIG(아래)가 만들어지기 전에 .env를 로드해야 NOTION_TOKEN 등이 env에 들어온다.
# mcp_manager는 bot.main()의 load_dotenv()보다 먼저 import되므로 여기서 직접 로드한다.
load_dotenv(_APP_DIR / ".env")

# rag MCP 서버는 자기 전용 환경(mcp/.venv)에서 실행한다.
# 봇(my-agent-app) 환경엔 langchain-chroma/huggingface 등 서버 의존성이 없어서
# 봇 파이썬으로 띄우면 서버가 백그라운드 초기화에서 조용히 실패한다.
_MCP_PYTHON = _MCP_DIR / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
# Windows에서 npx는 npx.cmd로 실행해야 subprocess가 찾는다.
_NPX = "npx.cmd" if os.name == "nt" else "npx"
# GitHub 공식 MCP 서버 바이너리(다운로드 설치). tools/github-mcp/에 위치.
_GH_SERVER = _ROOT / "tools" / "github-mcp" / ("github-mcp-server.exe" if os.name == "nt" else "github-mcp-server")

# 플러그인 설정 — 여기에 항목 하나 추가 = 능력(소켓) 하나 추가.
PLUGINS_CONFIG = {
    "rag": StdioServerParameters(
        command=str(_MCP_PYTHON),
        args=[str(_MCP_DIR / "server.py")],
        env=os.environ.copy(),
    ),
    "notion": StdioServerParameters(
        command=_NPX,
        args=["-y", "@notionhq/notion-mcp-server"],
        env=os.environ.copy(),  # NOTION_TOKEN 포함 (위 load_dotenv로 로드됨)
    ),
    "github": StdioServerParameters(
        command=str(_GH_SERVER),
        args=["stdio", "--read-only"],  # 쓰기는 승인 게이트 생긴 뒤에 개방
        # 서버는 GITHUB_PERSONAL_ACCESS_TOKEN을 기대하는데 .env엔 GITHUB_TOKEN으로 저장돼 있어 매핑.
        env={**os.environ, "GITHUB_PERSONAL_ACCESS_TOKEN": os.environ.get("GITHUB_TOKEN", "")},
    ),
}


class MCPPluginManager:
    """MCP 플러그인 세션들을 '단일 전용 태스크(_run)' 안에서 열고 닫는다.

    stdio_client/ClientSession은 내부적으로 anyio 태스크 그룹을 쓴다. 세션을 연
    태스크와 '다른 태스크'에서 닫으면 "cancel scope in a different task" 에러가 난다
    (예: discord의 setup_hook에서 열고 close()에서 닫을 때). 그래서 열기·유지·닫기를
    모두 _run() 한 태스크 안에서 처리하고, initialize()는 '준비 완료'만 기다리며
    close()는 '종료 신호'만 보낸다. 세션은 종료 신호 전까지 계속 살아있으므로
    rag의 무거운 warmup(bge-m3)은 최초 1회만 일어난다.
    """

    def __init__(self) -> None:
        self.tools: List[BaseTool] = []
        self._task = None
        self._ready = asyncio.Event()  # 세션 오픈 + 툴 로드 완료
        self._stop = asyncio.Event()   # 종료 신호

    async def _run(self) -> None:
        """세션을 열고(같은 태스크에서) 종료 신호까지 유지한 뒤 닫는다."""
        try:
            async with contextlib.AsyncExitStack() as stack:
                for name, params in PLUGINS_CONFIG.items():
                    try:
                        logger.info("Connecting to MCP Plugin [%s]...", name)
                        read, write = await stack.enter_async_context(stdio_client(params))
                        session = await stack.enter_async_context(ClientSession(read, write))
                        await session.initialize()
                        plugin_tools = await load_mcp_tools(session)
                        self.tools.extend(plugin_tools)
                        logger.info(
                            "MCP Plugin [%s] connected. Loaded %d tools.", name, len(plugin_tools)
                        )
                    except Exception as e:
                        logger.error("Failed to connect to MCP Plugin [%s]: %s", name, e)
                self._ready.set()
                await self._stop.wait()  # close()가 신호할 때까지 세션 유지
            # async with 탈출 = 세션 정리가 '이 태스크 안'에서 일어난다
        finally:
            self._ready.set()  # 초기화 중 예외로 못 set 한 경우 대비 (멱등)

    async def initialize(self) -> None:
        """세션 관리 태스크를 띄우고, 툴 로드가 끝날 때까지 기다린다."""
        self._task = asyncio.create_task(self._run())
        await self._ready.wait()
        logger.info("MCP plugins ready. Total tools: %d", len(self.tools))

    async def close(self) -> None:
        """종료 신호를 보내고, 세션 관리 태스크가 정리를 마칠 때까지 기다린다."""
        self._stop.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=10)
            except asyncio.TimeoutError:
                logger.warning("MCP plugin shutdown timed out; cancelling.")
                self._task.cancel()


plugin_manager = MCPPluginManager()

import os
import contextlib
import logging
from pathlib import Path
from typing import List
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.tools import load_mcp_tools

logger = logging.getLogger("mcp_manager")

# 이 파일: <root>/my-agent-app/src/agent/mcp_manager.py -> parents[3] = 프로젝트 루트
_ROOT = Path(__file__).resolve().parents[3]
_MCP_DIR = _ROOT / "mcp"
# rag MCP 서버는 자기 전용 환경(mcp/.venv)에서 실행한다.
# 봇(my-agent-app) 환경엔 langchain-chroma/huggingface 등 서버 의존성이 없어서
# 봇 파이썬(sys.executable)으로 띄우면 서버가 백그라운드 초기화에서 조용히 실패한다.
_MCP_PYTHON = _MCP_DIR / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

PLUGINS_CONFIG = {
    "rag": StdioServerParameters(
        command=str(_MCP_PYTHON),
        args=[str(_MCP_DIR / "server.py")],
        env=os.environ.copy(),
    ),
}

class MCPPluginManager:
    def __init__(self):
        self.exit_stack = contextlib.AsyncExitStack()
        self.sessions: dict[str, ClientSession] = {}
        self.tools: List[BaseTool] = []

    async def initialize(self):
        """서버 시작 시 등록된 모든 MCP 플러그인 세션을 한 번에 엽니다."""
        for name, params in PLUGINS_CONFIG.items():
            try:
                logger.info(f"Connecting to MCP Plugin [{name}]...")
                # stdio 연결을 맺고 세션을 exit_stack에 등록해 둡니다.
                read, write = await self.exit_stack.enter_async_context(stdio_client(params))
                session = await self.exit_stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                self.sessions[name] = session
                
                # 해당 플러그인의 도구들을 LangChain 도구 형태로 가져와 누적합니다.
                plugin_tools = await load_mcp_tools(session)
                self.tools.extend(plugin_tools)
                logger.info(f"MCP Plugin [{name}] connected successfully. Loaded {len(plugin_tools)} tools.")
            except Exception as e:
                logger.error(f"Failed to connect to MCP Plugin [{name}]: {e}")

    async def close(self):
        """연결된 모든 플러그인 세션을 일괄 종료합니다."""
        await self.exit_stack.aclose()

plugin_manager = MCPPluginManager()

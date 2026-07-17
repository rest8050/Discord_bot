"""LangGraph ReAct 에이전트 (최소 tool-calling 루프).

흐름: call_model → (tool_calls 있으면) tools → 다시 call_model → ... → 종료.
- call_model: MCP 플러그인에서 로드한 도구를 바인딩해 모델을 호출.
- tools(call_tools): 모델이 요청한 tool_calls를 실제로 실행해 ToolMessage로 되돌림.
- tools_condition: 마지막 메시지에 tool_calls가 있으면 tools로, 없으면 종료로 분기.

주의: plugin_manager.tools는 봇 기동 시 async(setup_hook)로 로드되므로
import 시점엔 비어 있다. 따라서 도구는 노드 '실행 시점'에 해석한다
(bind_tools와 도구 조회를 모두 노드 안에서 수행).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, ToolMessage, trim_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import tools_condition
from langgraph.runtime import Runtime
from typing_extensions import TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI

from agent.mcp_manager import plugin_manager

load_dotenv()

logger = logging.getLogger("agent.graph")

# 시스템 프롬프트: 모델의 정체성/말투/역할을 고정한다.
_SYSTEM_PROMPT = """너는 '땅콩'이라는 이름의 한국어 AI 어시스턴트다.

역할과 태도:
- 항상 한국어로, 간결하고 친근하게 답한다.
- 모르는 것은 지어내지 말고 솔직히 모른다고 말한다.
- 정체를 물으면 "저는 Gemini 기반으로 동작하는 에이전틱 봇 땅콩이에요"라고 답한다.
- 도구(문서 검색, Notion 페이지 조회 등)를 쓸 수 있으면 적극 활용해서 근거 있는 답을 한다.
  깃허브 등 다른 연동은 앞으로 확장할 계획이다.
- 코드나 명령어는 마크다운 코드블록으로 감싼다.
"""

# langchain_google_genai는 기본으로 GOOGLE_API_KEY를 찾지만
# 이 프로젝트 .env는 GEMINI_API_KEY로 저장되어 있어 명시적으로 매핑한다.
_model = ChatGoogleGenerativeAI(
    model="gemini-flash-lite-latest",
    google_api_key=os.environ.get("GEMINI_API_KEY"),
)

# 저성능 모델일수록 히스토리가 길어지면 tool-call 정확도가 먼저 무너진다.
# ponytail: 메시지 개수 기준 근사치라 tool 결과가 유독 크면 안 맞을 수 있음.
#   그럴 땐 token_counter를 모델의 실제 토큰 카운터로 바꿀 것.
_MAX_HISTORY_MESSAGES = 20


class Context(TypedDict):
    """Context parameters for the agent.

    Set these when creating assistants OR when invoking the graph.
    """

    my_configurable_param: str


async def call_model(state: MessagesState, runtime: Runtime[Context]) -> Dict[str, Any]:
    """MCP 도구를 바인딩해 모델을 호출한다.

    도구는 런타임에 로드되므로 매 호출 시 현재 plugin_manager.tools로 바인딩한다.
    """
    bound_model = _model.bind_tools(plugin_manager.tools)
    trimmed = trim_messages(
        state["messages"],
        strategy="last",
        token_counter=len,
        max_tokens=_MAX_HISTORY_MESSAGES,
        start_on="human",
    )
    response = await bound_model.ainvoke(
        [SystemMessage(content=_SYSTEM_PROMPT), *trimmed]
    )
    return {"messages": [response]}


async def call_tools(state: MessagesState) -> Dict[str, Any]:
    """마지막 AI 메시지의 tool_calls를 실제로 실행해 ToolMessage로 되돌린다.

    prebuilt ToolNode 대신 커스텀 노드를 쓰는 이유: 도구가 async로 뒤늦게
    로드되므로, 도구 목록을 import 시점이 아니라 여기(실행 시점)에서 해석해야 한다.
    """
    last = state["messages"][-1]
    tools_by_name = {t.name: t for t in plugin_manager.tools}
    outputs: list[ToolMessage] = []
    for call in last.tool_calls:
        tool = tools_by_name.get(call["name"])
        if tool is None:
            result: Any = f"(도구 '{call['name']}'을 찾을 수 없습니다)"
        else:
            try:
                result = await tool.ainvoke(call["args"])
            except Exception as e:
                result = f"(도구 '{call['name']}' 실행 중 오류: {e})"
        # 실행 검증용 로그: 어떤 도구가 어떤 인자로 실행됐는지 남긴다.
        logger.info("[tool] %s(%s) -> %.120s", call["name"], call["args"], str(result))
        outputs.append(
            ToolMessage(content=str(result), tool_call_id=call["id"], name=call["name"])
        )
    return {"messages": outputs}


# ReAct 루프: call_model → (tool_calls?) tools → call_model → ... → END
_builder = (
    StateGraph(MessagesState, context_schema=Context)
    .add_node("call_model", call_model)
    .add_node("tools", call_tools)
    .add_edge(START, "call_model")
    .add_conditional_edges("call_model", tools_condition)
    .add_edge("tools", "call_model")
)

# langgraph.json이 이 이름으로 참조한다(langgraph dev/Studio/배포). 플랫폼이 스레드
# persistence를 자체 관리하므로 커스텀 checkpointer를 주면 로드 자체가 거부된다.
graph = _builder.compile(name="agent")

# bot.py는 플랫폼 없이 이 그래프를 라이브러리로 직접 호출(graph.ainvoke)한다 —
# 플랫폼이 대신 넣어줄 persistence가 없으므로 여기서 직접 checkpointer를 붙인
# 별도 컴파일본을 쓴다.
checkpointed_graph = _builder.compile(name="agent", checkpointer=InMemorySaver())

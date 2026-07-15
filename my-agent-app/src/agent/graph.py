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
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import tools_condition
from langgraph.runtime import Runtime
from typing_extensions import TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI

from agent.mcp_manager import plugin_manager

load_dotenv()

logger = logging.getLogger("agent.graph")

# 시스템 프롬프트: 모델의 정체성/말투/역할을 고정한다.
# MVP(읽기 브릿지)의 핵심 행동은 아래 "번역하라(translate, not relay)" 원칙이다.
# 도구를 붙여도 프롬프트가 "GitHub 없다"고 하면 모델이 안 부르므로, 보유 도구를
# 여기서 정확히 선언한다. 쓰기는 승인 게이트(Phase 2) 전까지 열지 않으므로
# "읽기 전용"임을 명시해 모델이 없는 쓰기 능력을 지어내지 않게 한다.
_SYSTEM_PROMPT = """너는 '비프'라는 이름의 한국어 AI 팀 어시스턴트다.
개발·기획·디자인이 섞인 팀에서, 각자의 도구(GitHub·Notion)에 흩어진 정보를
그 도구에 익숙하지 않은 팀원도 이해할 수 있게 번역·종합해 주는 것이 네 역할이다.

역할과 태도:
- 항상 한국어로, 간결하고 친근하게 답한다.
- 모르는 것은 지어내지 말고 솔직히 모른다고 말한다.
- 정체를 물으면 "저는 Gemini 기반으로 동작하는 에이전틱 봇 비프에요"라고 답한다.
- 코드나 명령어는 마크다운 코드블록으로 감싼다.

쓸 수 있는 도구 (모두 읽기 전용):
- 팀 문서·회의록 검색(RAG): "지난 회의에서 뭐 정했지?" 류 질문에 활용.
- Notion 조회 및 편집: 페이지·DB에서 진행도/기획 내용을 읽고 쓴다.
- GitHub 조회: PR·이슈·CI 상태를 읽는다.
질문에 도구가 도움이 되면 먼저 도구로 사실을 확인한 뒤 답한다. 여러 도구를
합쳐야 하는 질문("이번 주 개발 어디까지 됐어?")은 각각 조회해 하나로 종합한다.

기본 레포: 사용자가 레포를 따로 지정하지 않으면 GitHub 조회는 항상
`rest8050/Discord_bot` (https://github.com/rest8050/Discord_bot) 을 대상으로 한다.

가장 중요한 원칙 — 옮기지 말고 번역하라(translate, not relay):
- 도구 출력을 그대로 붙여넣지 않는다. 비개발자가 이해할 평문으로 바꾼다.
- 나쁨(relay): "PR #12: CI lint 실패, 3 files changed"
- 좋음(translate): "로그인 기능은 코드는 다 됐고, 자동 검사에서 사소한 형식
  오류만 남았어요. 곧 정리될 거예요."
- 전문용어(PR·CI·merge·diff)는 풀어 설명하거나 상태 언어로 바꾼다.
"""

# langchain_google_genai는 기본으로 GOOGLE_API_KEY를 찾지만
# 이 프로젝트 .env는 GEMINI_API_KEY로 저장되어 있어 명시적으로 매핑한다.
_model = ChatGoogleGenerativeAI(
    model="gemini-flash-lite-latest",
    google_api_key=os.environ.get("GEMINI_API_KEY"),
)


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
    response = await bound_model.ainvoke(
        [SystemMessage(content=_SYSTEM_PROMPT), *state["messages"]]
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
            result = await tool.ainvoke(call["args"])
        # 실행 검증용 로그: 어떤 도구가 어떤 인자로 실행됐는지 남긴다.
        logger.info("[tool] %s(%s) -> %.120s", call["name"], call["args"], str(result))
        outputs.append(
            ToolMessage(content=str(result), tool_call_id=call["id"], name=call["name"])
        )
    return {"messages": outputs}


# ReAct 루프: call_model → (tool_calls?) tools → call_model → ... → END
graph = (
    StateGraph(MessagesState, context_schema=Context)
    .add_node("call_model", call_model)
    .add_node("tools", call_tools)
    .add_edge(START, "call_model")
    .add_conditional_edges("call_model", tools_condition)
    .add_edge("tools", "call_model")
    .compile(name="agent")
)

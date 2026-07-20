"""LangGraph ReAct 에이전트 (supervisor 라우팅 루프 + tool-calling 루프).

흐름: supervisor(도메인 선택) → call_model → (tool_calls 있으면) tools → 다시
call_model → (tool_calls 다 끝나면) 다시 supervisor → ... → FINISH면 종료.
- supervisor: 지금까지의 대화/도구 결과를 보고 다음에 필요한 MCP 도메인
  (rag/notion/github) 하나를 고르거나, 더 필요 없으면 FINISH를 고른다.
  단, 첫 방문(아직 아무 도메인도 안 골랐을 때)엔 FINISH를 고를 수 없다 —
  안 그러면 응답 한 번 못 만든 채 그래프가 끝나버린다. 연결된 도메인 자체가
  없으면(테스트, MCP 미연결) 라우팅콜 없이 폴백해서 예전처럼 한 번만 돈다.
- call_model: supervisor가 고른 도메인의 도구만 바인딩해 모델을 호출.
  skills/{domain}.md가 있으면 그 절차/포맷 지시문을 시스템 프롬프트에 덧붙인다
  (없는 도메인은 기본 프롬프트만 사용).
- tools(call_tools): 모델이 요청한 tool_calls를 실제로 실행해 ToolMessage로 되돌림.

주의: plugin_manager.tools/tools_by_domain은 봇 기동 시 async(setup_hook)로
로드되므로 import 시점엔 비어 있다. 따라서 도구는 노드 '실행 시점'에 해석한다
(with_structured_output/bind_tools와 도구 조회를 모두 노드 안에서 수행).

ponytail: supervisor가 계속 FINISH를 안 고르면(도메인을 왔다갔다) 루프가 안
끝날 수 있는데, 별도 방문 횟수 가드 없이 LangGraph의 recursion_limit(호출 시
config로 지정, 기본 25)에 기댄다. 실제로 자주 걸리면 그때 방문 도메인 집합을
state에 쌓아 방문 횟수를 명시적으로 제한할 것.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, ToolMessage, trim_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from typing_extensions import TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI

from agent.mcp_manager import plugin_manager

load_dotenv()

logger = logging.getLogger("agent.graph")

# 시스템 프롬프트: 모델의 정체성/말투/역할을 고정한다.
_SYSTEM_PROMPT = """너는 '비프'라는 이름의 한국어 AI 어시스턴트다.

역할과 태도:
- 항상 한국어로, 간결하고 친근하게 답한다.
- 모르는 것은 지어내지 말고 솔직히 모른다고 말한다.
- 정체를 물으면 "저는 Gemini 기반으로 동작하는 에이전틱 봇 비프에요"라고 답한다.
- 도구(문서 검색, Notion 페이지 조회 등)를 쓸 수 있으면 적극 활용해서 근거 있는 답을 한다.
- 코드나 명령어는 마크다운 코드블록으로 감싼다.
"""

# 도메인별 절차/포맷 지시문. skills/{domain}.md가 있으면 시스템 프롬프트에 덧붙인다.
# 없는 도메인은 그냥 기본 프롬프트만 쓴다 — 파일을 안 만든 도메인 취급.
_SKILLS_DIR = Path(__file__).resolve().parent / "skills"


def _load_skill(domain: str | None) -> str:
    if not domain:
        return ""
    path = _SKILLS_DIR / f"{domain}.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""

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


class AgentState(MessagesState):
    """supervisor가 고른 도메인 이름을 얹은 상태. 없으면(폴백) 전체 tool을 쓴다.

    forced_domain: 슬래시 커맨드처럼 domain을 호출부가 미리 못박은 경우 True.
    이땐 supervisor를 아예 건너뛰고, 끝난 뒤에도 다시 돌아가지 않는다(한 도메인만).
    """

    domain: str
    forced_domain: bool


_SUPERVISOR_PROMPT = """다음 도메인 중 이 요청을 처리하는 데 가장 알맞은 것 하나를 고른다: {domains}
확신이 안 서면 그냥 가장 그럴듯한 도메인을 골라라 — 도구가 안 맞으면 그 단계에서 드러난다.
"""

_SUPERVISOR_REVISIT_PROMPT = """지금까지의 대화와 도구 실행 결과를 보고 다음 중 하나를 고른다.
- 요청을 마저 처리하는 데 더 필요한 도메인이 있으면 그 이름: {domains}
- 이미 충분히 답할 수 있으면: FINISH
"""


async def supervisor(state: AgentState, runtime: Runtime[Context]) -> Dict[str, Any]:
    """다음에 필요한 MCP 도메인을 고르거나(FINISH면 종료) 이후 call_model이 그 tool만 bind하게 한다.

    첫 방문(domain 미정)엔 FINISH를 선택지에서 뺀다 — 허용하면 응답 한 번 못 만든 채
    그래프가 끝나버릴 수 있다.
    """
    domains = list(plugin_manager.tools_by_domain.keys())
    if not domains:
        return {"domain": None}

    is_first_visit = state.get("domain") is None
    choices = domains if is_first_visit else [*domains, "FINISH"]
    prompt = _SUPERVISOR_PROMPT if is_first_visit else _SUPERVISOR_REVISIT_PROMPT

    router = _model.with_structured_output(
        {
            "title": "Route",
            "type": "object",
            "properties": {"domain": {"type": "string", "enum": choices}},
            "required": ["domain"],
        }
    )
    trimmed = trim_messages(
        state["messages"],
        strategy="last",
        token_counter=len,
        max_tokens=_MAX_HISTORY_MESSAGES,
        start_on="human",
    )
    result = await router.ainvoke(
        [SystemMessage(content=prompt.format(domains=domains)), *trimmed]
    )
    return {"domain": result["domain"]}


def _route_after_supervisor(state: AgentState) -> str:
    return END if state.get("domain") == "FINISH" else "call_model"


def _route_from_start(state: AgentState) -> str:
    """domain이 이미 정해져 있으면(슬래시 커맨드 등) supervisor 라우팅콜 자체를 건너뛴다."""
    return "call_model" if state.get("domain") else "supervisor"


async def call_model(state: AgentState, runtime: Runtime[Context]) -> Dict[str, Any]:
    """supervisor가 고른 도메인의 도구만 바인딩해 모델을 호출한다.

    도메인이 없거나(폴백) tools_by_domain에 없는 값이면 전체 tool 목록을 쓴다.
    """
    tools = plugin_manager.tools_by_domain.get(state.get("domain"), plugin_manager.tools)
    bound_model = _model.bind_tools(tools)
    trimmed = trim_messages(
        state["messages"],
        strategy="last",
        token_counter=len,
        max_tokens=_MAX_HISTORY_MESSAGES,
        start_on="human",
    )
    skill = _load_skill(state.get("domain"))
    system_prompt = f"{_SYSTEM_PROMPT}\n\n{skill}" if skill else _SYSTEM_PROMPT
    response = await bound_model.ainvoke(
        [SystemMessage(content=system_prompt), *trimmed]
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


def _after_call_model(state: AgentState) -> str:
    """tool_calls가 있으면 tools로, 없으면 도메인이 있을 때만 supervisor로 되돌아간다.

    domain이 강제 지정됐으면(forced_domain) 그 도메인 하나로 끝 — supervisor로
    돌아가지 않는다. 도메인 자체가 없는 폴백(테스트, MCP 미연결)에선 되돌아가 봐야
    supervisor가 항상 같은 폴백만 반복하므로, 그때도 바로 END로 끝낸다(예전 단발 동작).
    """
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    if state.get("forced_domain"):
        return END
    return "supervisor" if plugin_manager.tools_by_domain else END


# supervisor(도메인 or FINISH) → call_model → (tool_calls?) tools → call_model
# → (더 필요하면) supervisor → ... → FINISH면 END.
_builder = (
    StateGraph(AgentState, context_schema=Context)
    .add_node("supervisor", supervisor)
    .add_node("call_model", call_model)
    .add_node("tools", call_tools)
    .add_conditional_edges(
        START, _route_from_start, {"supervisor": "supervisor", "call_model": "call_model"}
    )
    .add_conditional_edges(
        "supervisor", _route_after_supervisor, {"call_model": "call_model", END: END}
    )
    .add_conditional_edges(
        "call_model", _after_call_model, {"tools": "tools", "supervisor": "supervisor", END: END}
    )
    .add_edge("tools", "call_model")
)

# langgraph.json이 이 이름으로 참조한다(langgraph dev/Studio/배포). 플랫폼이 스레드
# persistence를 자체 관리하므로 커스텀 checkpointer를 주면 로드 자체가 거부된다.
graph = _builder.compile(name="agent")

# bot.py는 플랫폼 없이 이 그래프를 라이브러리로 직접 호출(graph.ainvoke)한다 —
# 플랫폼이 대신 넣어줄 persistence가 없으므로 여기서 직접 checkpointer를 붙인
# 별도 컴파일본을 쓴다.
checkpointed_graph = _builder.compile(name="agent", checkpointer=InMemorySaver())

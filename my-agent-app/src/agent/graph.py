"""LangGraph ReAct 에이전트 (plan-and-execute: supervisor 1회 계획 + tool-calling 루프).

흐름: supervisor(필요한 도메인 전부를 순서대로 한 번에 계획) → call_model →
(tool_calls 있으면) tools → 다시 call_model → (그 도메인이 끝나면) 계획에
남은 도메인이 있으면 advance_domain(LLM 호출 없음)으로 다음 도메인으로 →
없으면 종료.
- supervisor: 대화를 보고 이 요청 처리에 필요한 MCP 도메인(rag/notion/github)을
  필요한 만큼 순서대로 배열로 한 번에 고른다. 도메인이 끝날 때마다 다시 LLM을
  불러 "더 필요한가"를 묻던 이전 설계는 도메인 N개당 supervisor 호출이 N+1번
  들었다 — 그 비용을 없애는 게 이 구조의 목적. 연결된 도메인 자체가 없으면
  (테스트, MCP 미연결) 라우팅콜 없이 폴백해서 예전처럼 한 번만 돈다.
- advance_domain: 계획된 도메인 큐에서 다음 도메인을 꺼내 state에 반영만
  하는 순수 함수(LLM 호출 없음).
- call_model: 현재 도메인의 도구만 바인딩해 모델을 호출.
  skills/{domain}.md가 있으면 그 절차/포맷 지시문을 시스템 프롬프트에 덧붙인다
  (없는 도메인은 기본 프롬프트만 사용).
- tools(call_tools): 모델이 요청한 tool_calls를 실제로 실행해 ToolMessage로 되돌림.

주의: plugin_manager.tools/tools_by_domain은 봇 기동 시 async(setup_hook)로
로드되므로 import 시점엔 비어 있다. 따라서 도구는 노드 '실행 시점'에 해석한다
(with_structured_output/bind_tools와 도구 조회를 모두 노드 안에서 수행).

ponytail: 도메인 개수만큼 그래프 스텝이 느는 건 여전하다(합친 건 supervisor
재호출뿐, 도메인별 call_model/tools 왕복은 그대로다). recursion_limit(bot.py에서
지정)이 실질 상한이니, 도메인 3개 이상이 얽힌 요청을 자주 받게 되면 그 값을
올리거나 call_model이 도메인 큐를 내부에서 직접 소비하도록(그래프 스텝 자체를
합치는) 더 큰 리팩터를 검토할 것.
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
    """supervisor가 계획한 도메인 큐를 얹은 상태.

    domain: 지금 처리 중인 도메인. 없으면(폴백) 전체 tool을 쓴다.
    domain_queue: 아직 처리 안 한 나머지 도메인들(처리할 순서대로).
    forced_domain: 슬래시 커맨드처럼 domain을 호출부가 미리 못박은 경우 True.
    이땐 supervisor를 아예 건너뛰고, 끝난 뒤에도 큐를 보지 않는다(한 도메인만).
    """

    domain: str
    domain_queue: list[str]
    forced_domain: bool


_SUPERVISOR_PROMPT = """다음 도메인 중 이 요청을 처리하는 데 필요한 것을 전부, 처리할 순서대로 고른다: {domains}
확신이 안 서면 가장 그럴듯한 도메인 하나만 골라라 — 도구가 안 맞으면 그 단계에서 드러난다.
"""


async def supervisor(state: AgentState, runtime: Runtime[Context]) -> Dict[str, Any]:
    """이 요청 처리에 필요한 MCP 도메인을 순서대로 한 번에 계획한다(LLM 호출 1회).

    이전엔 도메인 하나 끝날 때마다 supervisor를 다시 불러 "더 필요한가"를 물었다
    (도메인 N개 = 호출 N+1회). 그 대신 처음에 필요한 도메인 전부를 배열로 받아
    domain_queue에 쌓아두고, advance_domain(LLM 호출 없음)으로 순서대로 소비한다.
    """
    domains = list(plugin_manager.tools_by_domain.keys())
    if not domains:
        return {"domain": None, "domain_queue": []}

    router = _model.with_structured_output(
        {
            "title": "Route",
            "type": "object",
            "properties": {
                "domains": {
                    "type": "array",
                    "items": {"type": "string", "enum": domains},
                    "minItems": 1,
                }
            },
            "required": ["domains"],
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
        [SystemMessage(content=_SUPERVISOR_PROMPT.format(domains=domains)), *trimmed]
    )
    picked = result["domains"] or [domains[0]]
    return {"domain": picked[0], "domain_queue": picked[1:]}


def advance_domain(state: AgentState) -> Dict[str, Any]:
    """계획된 도메인 큐에서 다음 도메인을 꺼내 state에 반영한다(LLM 호출 없음)."""
    queue = state["domain_queue"]
    return {"domain": queue[0], "domain_queue": queue[1:]}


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
    """tool_calls가 있으면 tools로, 없으면 큐에 남은 도메인이 있을 때만 advance_domain으로 간다.

    domain이 강제 지정됐으면(forced_domain) 그 도메인 하나로 끝 — 큐를 보지 않는다.
    도메인 자체가 없는 폴백(테스트, MCP 미연결)도 큐 없이 바로 끝(예전 단발 동작).
    """
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    if state.get("forced_domain") or not plugin_manager.tools_by_domain:
        return END
    return "advance_domain" if state.get("domain_queue") else END


# supervisor(도메인 전부 계획, LLM 1회) → call_model → (tool_calls?) tools → call_model
# → (큐에 남은 도메인 있으면) advance_domain(LLM 없음) → call_model → ... → END.
_builder = (
    StateGraph(AgentState, context_schema=Context)
    .add_node("supervisor", supervisor)
    .add_node("call_model", call_model)
    .add_node("tools", call_tools)
    .add_node("advance_domain", advance_domain)
    .add_conditional_edges(
        START, _route_from_start, {"supervisor": "supervisor", "call_model": "call_model"}
    )
    .add_edge("supervisor", "call_model")
    .add_conditional_edges(
        "call_model",
        _after_call_model,
        {"tools": "tools", "advance_domain": "advance_domain", END: END},
    )
    .add_edge("tools", "call_model")
    .add_edge("advance_domain", "call_model")
)

# langgraph.json이 이 이름으로 참조한다(langgraph dev/Studio/배포). 플랫폼이 스레드
# persistence를 자체 관리하므로 커스텀 checkpointer를 주면 로드 자체가 거부된다.
graph = _builder.compile(name="agent")

# bot.py는 플랫폼 없이 이 그래프를 라이브러리로 직접 호출(graph.ainvoke)한다 —
# 플랫폼이 대신 넣어줄 persistence가 없으므로 여기서 직접 checkpointer를 붙인
# 별도 컴파일본을 쓴다.
checkpointed_graph = _builder.compile(name="agent", checkpointer=InMemorySaver())

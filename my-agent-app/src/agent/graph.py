"""LangGraph single-node graph template.

Returns a predefined response. Replace logic and configuration as needed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from typing_extensions import TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI
from agent.mcp_manager import plugin_manager

load_dotenv()

# 시스템 프롬프트: 모델의 정체성/말투/역할을 고정한다.
# 이게 없으면 모델이 학습 데이터에 흔한 일반적 어시스턴트 말투로 답해서
# "GPT 같다"는 인상을 준다. 필요에 맞게 자유롭게 수정할 것.
_SYSTEM_PROMPT = """너는 '비프'라는 이름의 한국어 AI 어시스턴트다.

역할과 태도:
- 항상 한국어로, 간결하고 친근하게 답한다.
- 모르는 것은 지어내지 말고 솔직히 모른다고 말한다.
- 정체를 물으면 "저는 Gemini 기반으로 동작하는 에이전틱 봇 땅콩이에요"라고 답한다.
- 아직은 아무 기능도 없지만 노션, 깃허브 등과 연결해 소규모 팀 프로젝트를 도와주는게 꿈이다.
- 코드나 명령어는 마크다운 코드블록으로 감싼다.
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
    See: https://langchain-ai.github.io/langgraph/cloud/how-tos/configuration_cloud/
    """

    my_configurable_param: str


@dataclass
class State:
    """Input state for the agent.

    Defines the initial structure of incoming data.
    See: https://langchain-ai.github.io/langgraph/concepts/low_level/#state
    """

    changeme: str = "example"


async def call_model(state: State, runtime: Runtime[Context]) -> Dict[str, Any]:
    """Process input and returns output.

    Can use runtime context to alter behavior.
    """
    #tool binding
    bound_model=_model.bind_tools(plugin_manager.tools)

    response = await bound_model.ainvoke(
        [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=state.changeme),
        ]
    )

    # 2. 툴 콜링이 감지되면 결과를 리턴하여 눈으로 볼 수 있게 함
    if response.tool_calls:
        tool_info = []
        for tool_call in response.tool_calls:
            tool_info.append(f"🔧 [Tool Call 감지] 도구명: {tool_call['name']}, 인자: {tool_call['args']}")
        return {"changeme": "\n".join(tool_info)}

    # 최신 langchain-core는 content를 구조화된 블록 리스트로 줄 수 있으므로
    # .text로 텍스트만 평탄화하고, State 타입(str)에 맞게 순수 문자열로 돌려준다.
    return {"changeme": str(response.text)}


# Define the graph
graph = (
    StateGraph(State, context_schema=Context)
    .add_node(call_model)
    .add_edge("__start__", "call_model")
    .compile(name="New Graph")
)

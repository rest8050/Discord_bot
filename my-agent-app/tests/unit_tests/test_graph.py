import importlib

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agent.graph import _MAX_HISTORY_MESSAGES, checkpointed_graph, graph

# agent/__init__.py의 `from agent.graph import graph`가 agent.graph 속성을 컴파일된
# graph 객체로 덮어써서, `import agent.graph as graph_module`은 모듈이 아니라 그 객체를
# 반환한다. importlib로 sys.modules에서 실제 서브모듈을 직접 가져온다.
graph_module = importlib.import_module("agent.graph")

pytestmark = pytest.mark.anyio


class _StubModel:
    """bind_tools/ainvoke만 흉내내는 가짜 모델. 실제 Gemini 호출 없이 배선만 검증."""

    def __init__(self) -> None:
        self.received_lengths: list[int] = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        non_system = messages[1:]  # SystemMessage 제외
        self.received_lengths.append(len(non_system))
        human_count = sum(1 for m in non_system if isinstance(m, HumanMessage))
        return AIMessage(content=str(human_count))


@pytest.fixture
def stub_model(monkeypatch):
    stub = _StubModel()
    monkeypatch.setattr(graph_module, "_model", stub)
    return stub


def test_langgraph_json_export_has_no_checkpointer():
    """langgraph.json이 참조하는 `graph`엔 checkpointer가 없어야 한다.

    있으면 `langgraph dev`/Studio/배포가 GraphLoadError로 부팅 자체를 거부한다
    (플랫폼이 persistence를 자체 관리하기 때문). 체크포인터가 필요한 쪽(bot.py)은
    `checkpointed_graph`를 따로 쓴다.
    """
    assert graph.checkpointer is None
    assert checkpointed_graph.checkpointer is not None


async def test_same_thread_accumulates_history(stub_model):
    config = {"configurable": {"thread_id": "discord:1"}}

    first = await checkpointed_graph.ainvoke({"messages": [HumanMessage("hi")]}, config=config)
    second = await checkpointed_graph.ainvoke({"messages": [HumanMessage("again")]}, config=config)

    assert first["messages"][-1].content == "1"
    assert second["messages"][-1].content == "2"


async def test_different_thread_is_isolated(stub_model):
    await checkpointed_graph.ainvoke(
        {"messages": [HumanMessage("hi")]}, config={"configurable": {"thread_id": "discord:1"}}
    )
    other = await checkpointed_graph.ainvoke(
        {"messages": [HumanMessage("hi")]}, config={"configurable": {"thread_id": "discord:2"}}
    )

    assert other["messages"][-1].content == "1"


async def test_history_is_trimmed_to_max(stub_model):
    config = {"configurable": {"thread_id": "discord:trim"}}

    turns = _MAX_HISTORY_MESSAGES + 5
    for i in range(turns):
        await checkpointed_graph.ainvoke({"messages": [HumanMessage(f"msg {i}")]}, config=config)

    # start_on="human"이 dangling AIMessage를 안 남기려고 한 칸 더 자를 수 있어
    # 정확히 max가 아니라 max/max-1을 오갈 수 있다 (턴 홀짝에 따른 경계 정렬 차이).
    assert all(n <= _MAX_HISTORY_MESSAGES for n in stub_model.received_lengths)
    assert stub_model.received_lengths[-1] >= _MAX_HISTORY_MESSAGES - 1
    # 트리밍 없이 누적됐다면 마지막 호출 시점엔 훨씬 더 길었을 것 (2*turns-1개)
    assert stub_model.received_lengths[-1] < 2 * turns - 1

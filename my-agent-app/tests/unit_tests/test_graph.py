import importlib
from types import SimpleNamespace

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


class _RouterStub:
    """with_structured_output()이 반환하는 러너 흉내. 고정된 도메인 리스트를 한 번에 돌려준다."""

    def __init__(self, domains: list) -> None:
        self._domains = domains

    async def ainvoke(self, messages):
        return {"domains": self._domains}


class _SupervisorModelStub:
    """supervisor(with_structured_output)와 call_model(bind_tools)을 함께 흉내내는 스텁.

    supervisor는 LLM 호출 1회로 고정된 도메인 리스트를 한 번에 돌려준다(재방문 없음).
    """

    def __init__(self, domains: list) -> None:
        self.domains = domains
        self.bound_tools = None

    def with_structured_output(self, schema):
        return _RouterStub(self.domains)

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    async def ainvoke(self, messages):
        return AIMessage(content="ok")


class _MultiDomainStub:
    """정해진 도메인 계획(1회)과 도메인별 call_model 응답을 순서대로 재생하는 스텁."""

    def __init__(self, domains, response_sequence) -> None:
        self._domains = domains
        self._responses = list(response_sequence)
        self.bound_tools_calls: list = []
        self.route_calls = 0
        self.schema_captured: list = []

    def with_structured_output(self, schema):
        self.route_calls += 1
        self.schema_captured = schema["properties"]["domains"]["items"]["enum"]
        return _RouterStub(self._domains)

    def bind_tools(self, tools):
        self.bound_tools_calls.append(tools)
        return self

    async def ainvoke(self, messages):
        return self._responses.pop(0)


async def test_supervisor_narrows_tools_to_chosen_domain(monkeypatch):
    """supervisor가 고른 도메인의 tool만 call_model에 bind돼야 한다."""
    tool_a = SimpleNamespace(name="tool_a")
    tool_b = SimpleNamespace(name="tool_b")
    monkeypatch.setattr(
        graph_module.plugin_manager,
        "tools_by_domain",
        {"alpha": [tool_a], "beta": [tool_b]},
    )
    stub = _SupervisorModelStub(domains=["alpha"])
    monkeypatch.setattr(graph_module, "_model", stub)

    await graph.ainvoke({"messages": [HumanMessage("hi")]})

    assert stub.bound_tools == [tool_a]


async def test_call_model_appends_notion_skill_to_system_prompt(monkeypatch):
    """domain='notion'이면 skills/notion.md 내용이 시스템 프롬프트에 실려야 한다."""
    captured: dict = {}

    class _CaptureStub:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            captured["system"] = messages[0].content
            return AIMessage(content="ok")

    monkeypatch.setattr(graph_module, "_model", _CaptureStub())

    await graph_module.call_model(
        {"messages": [HumanMessage("노션 요약해줘")], "domain": "notion"}, None
    )

    assert "요약" in captured["system"]


async def test_call_model_skips_skill_for_unknown_domain(monkeypatch):
    """skill 파일이 없는 도메인이면 기본 시스템 프롬프트만 실려야 한다(에러 없이)."""
    captured: dict = {}

    class _CaptureStub:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            captured["system"] = messages[0].content
            return AIMessage(content="ok")

    monkeypatch.setattr(graph_module, "_model", _CaptureStub())
    monkeypatch.setattr(graph_module.plugin_manager, "tools", [])

    await graph_module.call_model(
        {"messages": [HumanMessage("hi")], "domain": "rag"}, None
    )

    assert captured["system"] == graph_module._SYSTEM_PROMPT


class _NoRoutingCallModelStub:
    """with_structured_output이 호출되면 바로 실패하는 스텁 (supervisor 콜 자체가 없어야 함을 증명)."""

    def __init__(self) -> None:
        self.bound_tools = None

    def with_structured_output(self, schema):
        raise AssertionError("domain이 이미 정해져 있는데 supervisor 라우팅 콜이 호출됐다")

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    async def ainvoke(self, messages):
        return AIMessage(content="ok")


async def test_forced_domain_skips_supervisor_entirely(monkeypatch):
    """domain+forced_domain을 미리 넣으면 supervisor를 아예 안 거치고 call_model로 직행해야 한다."""
    tool_a = SimpleNamespace(name="tool_a")
    monkeypatch.setattr(graph_module.plugin_manager, "tools_by_domain", {"alpha": [tool_a]})
    stub = _NoRoutingCallModelStub()
    monkeypatch.setattr(graph_module, "_model", stub)

    result = await graph.ainvoke(
        {"messages": [HumanMessage("hi")], "domain": "alpha", "forced_domain": True}
    )

    assert stub.bound_tools == [tool_a]
    assert result["messages"][-1].content == "ok"


async def test_new_turn_resets_stale_domain_from_previous_turn(monkeypatch):
    """이전 턴이 domain='alpha'로 끝나도, 새 턴이 domain=None을 명시하면 supervisor를 다시 거쳐야 한다.

    체크포인터는 입력에 없는 키는 이전 값을 그대로 들고 있으므로, 호출부(run_agent)가
    매 턴 domain/forced_domain을 명시적으로 리셋해줘야 한다는 계약을 검증한다.
    """
    tool_a = SimpleNamespace(name="tool_a")
    monkeypatch.setattr(graph_module.plugin_manager, "tools_by_domain", {"alpha": [tool_a]})
    stub = _MultiDomainStub(
        domains=["alpha"],
        response_sequence=[AIMessage(content="a1"), AIMessage(content="a2")],
    )
    monkeypatch.setattr(graph_module, "_model", stub)
    config = {"configurable": {"thread_id": "discord:domain-reset"}}

    first = await checkpointed_graph.ainvoke(
        {"messages": [HumanMessage("hi")], "domain": None, "forced_domain": False}, config=config
    )
    second = await checkpointed_graph.ainvoke(
        {"messages": [HumanMessage("again")], "domain": None, "forced_domain": False}, config=config
    )

    assert stub.route_calls == 2  # 턴마다 domain=None을 명시했으니 supervisor도 턴마다 1회씩
    assert first["messages"][-1].content == "a1"
    assert second["messages"][-1].content == "a2"


async def test_plan_covers_multiple_domains_without_revisiting_supervisor(monkeypatch):
    """supervisor가 필요한 도메인을 한 번에 계획하면, 그 뒤론 supervisor를 다시 안 부르고
    advance_domain(LLM 호출 없음)만으로 도메인을 순서대로 넘어가야 한다.
    """
    tool_a = SimpleNamespace(name="tool_a")
    tool_b = SimpleNamespace(name="tool_b")
    monkeypatch.setattr(
        graph_module.plugin_manager,
        "tools_by_domain",
        {"alpha": [tool_a], "beta": [tool_b]},
    )
    stub = _MultiDomainStub(
        domains=["alpha", "beta"],
        response_sequence=[AIMessage(content="a"), AIMessage(content="b")],
    )
    monkeypatch.setattr(graph_module, "_model", stub)

    result = await graph.ainvoke({"messages": [HumanMessage("hi")]})

    assert stub.bound_tools_calls == [[tool_a], [tool_b]]
    assert stub.route_calls == 1  # 도메인 2개인데 supervisor는 한 번만 불려야 한다
    assert stub.schema_captured == ["alpha", "beta"]
    assert result["messages"][-1].content == "b"


async def test_supervisor_skips_routing_when_no_domains(monkeypatch, stub_model):
    """도메인이 하나도 안 붙어있으면(테스트/미연결) 라우팅콜 없이 기존 동작 그대로 폴백해야 한다.

    stub_model엔 with_structured_output이 없으므로, 폴백에 실패해 supervisor가
    그 메서드를 호출하려 들면 AttributeError로 바로 드러난다.
    """
    monkeypatch.setattr(graph_module.plugin_manager, "tools_by_domain", {})
    monkeypatch.setattr(graph_module.plugin_manager, "tools", [])

    result = await graph.ainvoke({"messages": [HumanMessage("hi")]})

    assert result["messages"][-1].content == "1"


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

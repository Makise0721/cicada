import asyncio
from collections.abc import AsyncIterator

import pytest

from cicada.core.agent import Agent
from cicada.core.cancel import CancelToken
from cicada.core.events import (
    AssistantCompleted,
    AssistantTextDelta,
    ModelCallCompleted,
    RunFinished,
    RunStarted,
    ToolCompleted,
    ToolStarted,
    TurnStarted,
)
from cicada.core.messages import AssistantMessage, ToolResultMessage, UserMessage
from cicada.core.ports import (
    ModelMetrics,
    ModelRequest,
    StreamDone,
    StreamEvent,
    TextDelta,
    ToolCallEvent,
)
from cicada.plugins.fake_model import FakeModel
from cicada.plugins.fake_tools import EchoTool, FailTool, SlowTool


def make_agent(script, tools=None, max_turns=50):
    model = FakeModel(script)
    tool_list = tools if tools is not None else [EchoTool()]
    tool_map = {t.spec.name: t for t in tool_list}
    return model, Agent(model=model, tools=tool_map, max_turns=max_turns)


async def test_text_only_run_completes():
    model, agent = make_agent([[TextDelta("你"), TextDelta("好"), StreamDone("stop")]])
    events = []
    agent.subscribe(events.append)
    result = await agent.run("打招呼")
    assert result.stop_reason == "stop"
    assert [type(e) for e in events] == [
        RunStarted,
        TurnStarted,
        AssistantTextDelta,
        AssistantTextDelta,
        AssistantCompleted,
        ModelCallCompleted,
        RunFinished,
    ]
    deltas = [e for e in events if isinstance(e, AssistantTextDelta)]
    assert deltas[0].run_id == result.run_id and deltas[0].turn_index == 0
    assert [d.text for d in deltas] == ["你", "好"]
    user, assistant = result.messages
    assert isinstance(user, UserMessage) and user.text == "打招呼"
    assert isinstance(assistant, AssistantMessage) and assistant.text == "你好"
    assert len(model.requests) == 1


async def test_tool_call_executed_and_paired():
    echo = EchoTool()
    model, agent = make_agent(
        [
            [ToolCallEvent("c1", "echo", '{"text": "hi"}'), StreamDone("tool_use")],
            [TextDelta("done"), StreamDone("stop")],
        ],
        tools=[echo],
    )
    result = await agent.run("调用工具")
    assert result.stop_reason == "stop"
    assert echo.invocations == [{"text": "hi"}]
    assert [m.role for m in result.messages] == ["user", "assistant", "tool", "assistant"]
    tool_msg = result.messages[2]
    assert isinstance(tool_msg, ToolResultMessage)
    assert tool_msg.result.call_id == "c1"
    assert tool_msg.result.content == "hi"
    assert not tool_msg.result.is_error
    second_request = model.requests[1]
    assert any(isinstance(m, ToolResultMessage) for m in second_request.messages)


async def test_unknown_tool_returns_error_result_and_continues():
    model, agent = make_agent(
        [
            [ToolCallEvent("c1", "nope", "{}"), StreamDone("tool_use")],
            [StreamDone("stop")],
        ]
    )
    result = await agent.run("x")
    tool_msg = result.messages[2]
    assert tool_msg.result.is_error
    assert "unknown tool" in tool_msg.result.content
    assert result.stop_reason == "stop"


async def test_invalid_arguments_json_returns_error_result():
    echo = EchoTool()
    model, agent = make_agent(
        [
            [ToolCallEvent("c1", "echo", "{oops"), StreamDone("tool_use")],
            [StreamDone("stop")],
        ],
        tools=[echo],
    )
    result = await agent.run("x")
    assert echo.invocations == []
    assert result.messages[2].result.is_error


async def test_schema_violation_returns_error_result():
    echo = EchoTool()
    model, agent = make_agent(
        [
            [ToolCallEvent("c1", "echo", '{"text": 123}'), StreamDone("tool_use")],
            [StreamDone("stop")],
        ],
        tools=[echo],
    )
    result = await agent.run("x")
    assert echo.invocations == []
    assert result.messages[2].result.is_error
    assert "validation" in result.messages[2].result.content


async def test_tool_exception_becomes_error_result():
    model, agent = make_agent(
        [
            [ToolCallEvent("c1", "fail", "{}"), StreamDone("tool_use")],
            [TextDelta("recovered"), StreamDone("stop")],
        ],
        tools=[FailTool()],
    )
    result = await agent.run("x")
    assert result.messages[2].result.is_error
    assert "fail tool always raises" in result.messages[2].result.content
    assert result.stop_reason == "stop"


async def test_length_stop_reason_never_executes_tool_calls():
    echo = EchoTool()
    model, agent = make_agent(
        [[ToolCallEvent("c1", "echo", '{"text": "hi"}'), StreamDone("length")]],
        tools=[echo],
    )
    result = await agent.run("x")
    assert echo.invocations == []
    assert result.stop_reason == "length"
    tool_msg = result.messages[2]
    assert tool_msg.result.is_error
    assert "truncated" in tool_msg.result.content


async def test_cancel_during_tool_execution():
    slow = SlowTool()
    echo = EchoTool()
    model, agent = make_agent(
        [
            [
                ToolCallEvent("c1", "slow", "{}"),
                ToolCallEvent("c2", "echo", '{"text": "never"}'),
                StreamDone("tool_use"),
            ],
        ],
        tools=[slow, echo],
    )
    cancel = CancelToken()
    task = asyncio.create_task(agent.run("x", cancel))
    await slow.started.wait()
    cancel.cancel()
    result = await task
    assert result.stop_reason == "aborted"
    assert echo.invocations == []
    results = [m.result for m in result.messages if isinstance(m, ToolResultMessage)]
    assert [r.call_id for r in results] == ["c1", "c2"]
    assert all(r.is_error for r in results)
    # 被中断的 tool_use 轮仍留有一条 model-call 记录 (取消不抹掉记账)
    assert len(result.model_calls) == 1
    assert result.model_calls[0].stop_reason == "tool_use"
    assert result.model_calls[0].elapsed_s >= 0


async def test_max_turns_exceeded():
    entry = [ToolCallEvent("c1", "echo", '{"text": "x"}'), StreamDone("tool_use")]
    model, agent = make_agent([list(entry) for _ in range(5)], max_turns=3)
    result = await agent.run("x")
    assert result.stop_reason == "error"
    assert "max turns" in (result.error or "")


async def test_second_run_rejected_while_active():
    slow = SlowTool()
    model, agent = make_agent(
        [
            [ToolCallEvent("c1", "slow", '{"timeout": 0.2}'), StreamDone("tool_use")],
            [StreamDone("stop")],
        ],
        tools=[slow],
    )
    task = asyncio.create_task(agent.run("first"))
    await slow.started.wait()
    with pytest.raises(RuntimeError, match="active run"):
        await agent.run("second")
    result = await task
    assert result.stop_reason == "stop"


async def test_system_prompt_forwarded_to_model_request():
    model, agent = make_agent(
        [[TextDelta("ok"), StreamDone("stop")], [TextDelta("ok"), StreamDone("stop")]]
    )
    result = await agent.run("x")
    assert result.stop_reason == "stop"
    assert model.requests[0].system_prompt == ""
    prompted = Agent(model=model, tools={"echo": EchoTool()}, system_prompt="be terse")
    await prompted.run("x")
    assert model.requests[1].system_prompt == "be terse"


async def test_system_prompt_carried_in_every_turn_request():
    model = FakeModel(
        [
            [ToolCallEvent("c1", "echo", '{"text": "hi"}'), StreamDone("tool_use")],
            [TextDelta("done"), StreamDone("stop")],
        ]
    )
    agent = Agent(model=model, tools={"echo": EchoTool()}, system_prompt="be terse")
    result = await agent.run("调用工具")
    assert result.stop_reason == "stop"
    assert len(model.requests) == 2
    assert all(request.system_prompt == "be terse" for request in model.requests)


async def test_system_prompt_not_in_session_history():
    model = FakeModel([[TextDelta("ok"), StreamDone("stop")]])
    agent = Agent(model=model, tools={"echo": EchoTool()}, system_prompt="be terse")
    result = await agent.run("x")
    for message in result.messages:
        if isinstance(message, (UserMessage, AssistantMessage)):
            assert "be terse" not in message.text


async def test_system_prompt_rejects_non_str():
    model = FakeModel([[StreamDone("stop")]])
    with pytest.raises(TypeError, match="system_prompt"):
        Agent(model=model, tools={}, system_prompt=123)  # type: ignore[arg-type]


class _TerminalThenCancelModel:
    """终结数据已消费、取消随后抢先的竞速模型: 产出带 metrics 的终结行."""

    def __init__(self, cancel: CancelToken) -> None:
        self._cancel = cancel
        self.requests: list[ModelRequest] = []

    async def stream(self, request: ModelRequest, cancel: CancelToken) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        yield TextDelta("partial")
        self._cancel.cancel()
        yield StreamDone("stop", metrics=ModelMetrics(input_tokens=7, output_tokens=3, provider_duration_s=0.5))


class _HangUntilCancelledModel:
    """等待取消后回 aborted 终结行的模型 (取消赢得竞速, 无终结数据)."""

    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    async def stream(self, request: ModelRequest, cancel: CancelToken) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        yield TextDelta("partial")
        await cancel.wait()
        yield StreamDone("aborted")


async def test_model_call_recorded_per_turn_in_event_order():
    model, agent = make_agent(
        [
            [ToolCallEvent("c1", "echo", '{"text": "hi"}'), StreamDone("tool_use")],
            [TextDelta("done"), StreamDone("stop")],
        ]
    )
    events = []
    agent.subscribe(events.append)
    result = await agent.run("x")
    assert result.stop_reason == "stop"
    assert [type(e) for e in events] == [
        RunStarted,
        TurnStarted,
        AssistantCompleted,
        ModelCallCompleted,
        ToolStarted,
        ToolCompleted,
        TurnStarted,
        AssistantTextDelta,
        AssistantCompleted,
        ModelCallCompleted,
        RunFinished,
    ]
    assert len(result.model_calls) == 2
    first, second = result.model_calls
    assert first.run_id == result.run_id
    assert (first.turn_index, first.stop_reason) == (0, "tool_use")
    assert first.metrics is None
    assert isinstance(first.elapsed_s, float) and first.elapsed_s >= 0
    assert (second.turn_index, second.stop_reason) == (1, "stop")
    assert second.metrics is None


async def test_precancelled_run_has_zero_model_calls():
    model, agent = make_agent([[TextDelta("ok"), StreamDone("stop")]])
    cancel = CancelToken()
    cancel.cancel()
    events = []
    agent.subscribe(events.append)
    result = await agent.run("x", cancel)
    assert result.stop_reason == "aborted"
    assert result.model_calls == ()
    assert model.requests == []
    assert [type(e) for e in events] == [RunStarted, RunFinished]


async def test_stream_error_produces_one_record():
    model, agent = make_agent([[StreamDone("error", "provider boom")]])
    result = await agent.run("x")
    assert result.stop_reason == "error"
    assert result.error == "provider boom"
    assert len(result.model_calls) == 1
    record = result.model_calls[0]
    assert record.stop_reason == "error"
    assert record.metrics is None
    assert record.elapsed_s >= 0


async def test_raising_stream_produces_one_error_record():
    model, agent = make_agent([RuntimeError("adapter exploded")])
    result = await agent.run("x")
    assert result.stop_reason == "error"
    assert "adapter exploded" in (result.error or "")
    assert len(result.model_calls) == 1
    assert result.model_calls[0].stop_reason == "error"
    assert result.model_calls[0].metrics is None


async def test_stream_without_terminal_produces_one_error_record():
    model, agent = make_agent([[TextDelta("hanging")]])
    result = await agent.run("x")
    assert result.stop_reason == "error"
    assert "terminal" in (result.error or "")
    assert len(result.model_calls) == 1
    assert result.model_calls[0].stop_reason == "error"


async def test_terminal_then_cancel_keeps_known_metrics():
    cancel = CancelToken()
    model = _TerminalThenCancelModel(cancel)
    agent = Agent(model=model, tools={"echo": EchoTool()})
    events = []
    agent.subscribe(events.append)
    result = await agent.run("x", cancel)
    assert result.stop_reason == "aborted"
    assert len(result.model_calls) == 1
    record = result.model_calls[0]
    assert record.stop_reason == "aborted"
    assert record.metrics == ModelMetrics(input_tokens=7, output_tokens=3, provider_duration_s=0.5)
    # 应用取消优先级后的助手消息同样是 aborted, 且事件序列含 ModelCallCompleted
    assistant = result.messages[1]
    assert isinstance(assistant, AssistantMessage)
    assert assistant.stop_reason == "aborted"
    assert [type(e) for e in events] == [
        RunStarted,
        TurnStarted,
        AssistantTextDelta,
        AssistantCompleted,
        ModelCallCompleted,
        RunFinished,
    ]


async def test_cancel_winning_race_has_unknown_metrics():
    model = _HangUntilCancelledModel()
    agent = Agent(model=model, tools={"echo": EchoTool()})
    cancel = CancelToken()
    task = asyncio.create_task(agent.run("x", cancel))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    cancel.cancel()
    result = await task
    assert result.stop_reason == "aborted"
    assert len(result.model_calls) == 1
    record = result.model_calls[0]
    assert record.stop_reason == "aborted"
    assert record.metrics is None


async def test_subscriber_error_does_not_lose_model_call_records():
    model, agent = make_agent([[TextDelta("ok"), StreamDone("stop")]])

    def bad_handler(event):
        raise RuntimeError("ui boom")

    seen = []
    agent.subscribe(bad_handler)
    agent.subscribe(seen.append)
    result = await agent.run("x")
    assert result.stop_reason == "stop"
    assert len(result.model_calls) == 1
    assert len(agent.subscriber_errors) > 0
    assert sum(isinstance(e, ModelCallCompleted) for e in seen) == 1


class _BarrierTool:
    """并发探针工具: 统计峰值并发、按指定延迟完成、记录起止顺序."""

    def __init__(self, name: str, *, gate: asyncio.Event | None = None, expected_parallel: int = 0) -> None:
        from cicada.core.ports import ToolSpec

        self._spec = ToolSpec(
            name=name,
            description="probe",
            parameters={
                "type": "object",
                "properties": {"id": {"type": "string"}, "delay": {"type": "number"}},
                "required": ["id"],
                "additionalProperties": False,
            },
        )
        self.gate = gate
        self.expected_parallel = expected_parallel
        self.active = 0
        self.peak = 0
        self.order: list[str] = []
        self.entered = asyncio.Event()

    @property
    def spec(self):
        return self._spec

    async def execute(self, arguments, ctx):
        from cicada.core.messages import ToolResult

        label = arguments["id"]
        self.order.append(f"start:{label}")
        self.active += 1
        self.peak = max(self.peak, self.active)
        if self.expected_parallel and self.active >= self.expected_parallel:
            self.entered.set()
        try:
            if self.gate is not None:
                wait_gate = asyncio.create_task(self.gate.wait())
                wait_cancel = asyncio.create_task(ctx.cancel.wait())
                done, pending = await asyncio.wait(
                    {wait_gate, wait_cancel}, return_when=asyncio.FIRST_COMPLETED
                )
                for p in pending:
                    p.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                if ctx.cancel.cancelled:
                    raise asyncio.CancelledError()
            delay = arguments.get("delay", 0.0)
            if delay > 0:
                await asyncio.sleep(delay)
            self.order.append(f"end:{label}")
            return ToolResult(call_id=ctx.call_id, name=self._spec.name, content=f"ok:{label}")
        finally:
            self.active -= 1


async def test_concurrent_tools_overlap_and_preserve_declared_order():
    ro = _BarrierTool("ro", expected_parallel=2)
    mut = _BarrierTool("mut")
    model = FakeModel([
        [
            ToolCallEvent("c1", "ro", '{"id": "a", "delay": 0.06}'),
            ToolCallEvent("c2", "ro", '{"id": "b", "delay": 0.01}'),
            ToolCallEvent("c3", "mut", '{"id": "m", "delay": 0.01}'),
            ToolCallEvent("c4", "ro", '{"id": "c", "delay": 0.04}'),
            ToolCallEvent("c5", "ro", '{"id": "d", "delay": 0.01}'),
            StreamDone("tool_use"),
        ],
        [TextDelta("done"), StreamDone("stop")],
    ])
    agent = Agent(
        model=model,
        tools={"ro": ro, "mut": mut},
        concurrent_tools=("ro",),
    )
    events = []
    agent.subscribe(events.append)
    result = await agent.run("parallel")
    assert result.stop_reason == "stop"
    # 真正重叠并发, 且 mut 作为串行屏障夹在两段 ro 之间
    assert ro.peak == 2
    assert mut.peak == 1
    assert ro.order.index("end:a") < ro.order.index("start:c")
    assert ro.order.index("end:b") < ro.order.index("start:c")
    # 规范历史与 ToolCompleted 严格保持声明顺序 (即使 b 比 a 先完成)
    tool_results = [m.result for m in result.messages if isinstance(m, ToolResultMessage)]
    assert [r.call_id for r in tool_results] == ["c1", "c2", "c3", "c4", "c5"]
    assert [r.content for r in tool_results] == ["ok:a", "ok:b", "ok:m", "ok:c", "ok:d"]
    completed_ids = [e.result.call_id for e in events if isinstance(e, ToolCompleted)]
    assert completed_ids == ["c1", "c2", "c3", "c4", "c5"]


async def test_concurrent_tools_respect_max_concurrency_and_validation():
    ro = _BarrierTool("ro")
    model = FakeModel([
        [
            ToolCallEvent("c1", "ro", '{"id": "1", "delay": 0.03}'),
            ToolCallEvent("c2", "ro", '{"bad": true}'),  # schema failure: no ToolStarted
            ToolCallEvent("c3", "ro", '{"id": "2", "delay": 0.03}'),
            ToolCallEvent("c4", "ro", '{"id": "3", "delay": 0.03}'),
            StreamDone("tool_use"),
        ],
        [StreamDone("stop")],
    ])
    agent = Agent(
        model=model,
        tools={"ro": ro},
        concurrent_tools=("ro",),
        max_tool_concurrency=2,
    )
    events = []
    agent.subscribe(events.append)
    result = await agent.run("bounded")
    assert result.stop_reason == "stop"
    assert ro.peak == 2
    started_ids = [e.call_id for e in events if isinstance(e, ToolStarted)]
    assert "c2" not in started_ids and set(started_ids) == {"c1", "c3", "c4"}
    tool_results = [m.result for m in result.messages if isinstance(m, ToolResultMessage)]
    assert [r.call_id for r in tool_results] == ["c1", "c2", "c3", "c4"]
    assert tool_results[1].is_error and "validation" in tool_results[1].content


async def test_concurrent_batch_outer_cancel_closes_history_without_orphan_tasks():
    gate = asyncio.Event()
    ro = _BarrierTool("ro", gate=gate, expected_parallel=2)
    mut = _BarrierTool("mut")
    model = FakeModel([
        [
            ToolCallEvent("c1", "ro", '{"id": "a"}'),
            ToolCallEvent("c2", "ro", '{"id": "b"}'),
            ToolCallEvent("c3", "mut", '{"id": "never"}'),
            StreamDone("tool_use"),
        ],
    ])
    agent = Agent(model=model, tools={"ro": ro, "mut": mut}, concurrent_tools=("ro",))
    task = asyncio.create_task(agent.run("cancel me"))
    await asyncio.wait_for(ro.entered.wait(), timeout=2.0)
    task.cancel()
    result = await asyncio.wait_for(task, timeout=2.0)
    assert result.stop_reason == "aborted"
    assert ro.active == 0  # 所有并发子任务已被彻底回收
    assert mut.order == []  # 后续屏障未执行
    tool_results = [m.result for m in result.messages if isinstance(m, ToolResultMessage)]
    assert [r.call_id for r in tool_results] == ["c1", "c2", "c3"]
    assert all(r.is_error for r in tool_results)
    assert tool_results[2].content == "cancelled before execution"


async def test_concurrent_child_cancelled_before_first_step_does_not_spin():
    """复现审查 P1: 子任务尚未进入 _dispatch_concurrent 即被取消时, 不得在 shield 循环自旋."""
    ro = _BarrierTool("ro")
    model = FakeModel([
        [
            ToolCallEvent("c1", "ro", '{"id": "a"}'),
            ToolCallEvent("c2", "ro", '{"id": "b"}'),
            StreamDone("tool_use"),
        ],
    ])
    agent = Agent(model=model, tools={"ro": ro}, concurrent_tools=("ro",))
    loop = asyncio.get_running_loop()
    orig_create_task = asyncio.create_task
    spawned: list[asyncio.Task] = []

    def intercept_create_task(coro, *args, **kwargs):
        t = orig_create_task(coro, *args, **kwargs)
        if getattr(coro, "__qualname__", "").endswith("_dispatch_concurrent"):
            spawned.append(t)
            # 在子任务首步执行前立即取消 (模拟 asyncio.run 关闭时的 _cancel_all_tasks)
            t.cancel()
        return t

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(asyncio, "create_task", intercept_create_task)
    try:
        result = await asyncio.wait_for(agent.run("shutdown race"), timeout=1.0)
    finally:
        monkeypatch.undo()
    assert len(spawned) == 2
    assert result.stop_reason == "aborted"
    tool_results = [m.result for m in result.messages if isinstance(m, ToolResultMessage)]
    assert [r.call_id for r in tool_results] == ["c1", "c2"]
    assert all(r.is_error and r.content == "cancelled before execution" for r in tool_results)


async def test_on_stop_error_cancel_and_max_turns_bounds():
    # 1. on_stop 抛普通异常: 闭合 RunFinished(error) 且保留已累计的 model_calls
    model, agent = make_agent([[TextDelta("done"), StreamDone("stop")]])
    events = []
    agent.subscribe(events.append)

    async def exploding_stop(_messages, _cancel):
        raise RuntimeError("stop hook exploded")

    result = await agent.run("x", on_stop=exploding_stop)
    assert result.stop_reason == "error"
    assert "stop hook exploded" in (result.error or "")
    assert len(result.model_calls) == 1
    assert isinstance(events[-1], RunFinished) and events[-1].stop_reason == "error"

    # 2. on_stop 期间外部取消 / 抛 CancelledError: 闭合 RunFinished(aborted)
    model2, agent2 = make_agent([[TextDelta("done"), StreamDone("stop")]])
    events2 = []
    agent2.subscribe(events2.append)
    token = CancelToken()

    async def cancelling_stop(_messages, cancel):
        cancel.cancel()
        return "should not continue"

    result2 = await agent2.run("x", token, on_stop=cancelling_stop)
    assert result2.stop_reason == "aborted"
    assert len(model2.requests) == 1
    assert isinstance(events2[-1], RunFinished) and events2[-1].stop_reason == "aborted"

    # 3. 达到 max_turns 边界时不触发 on_stop
    model3, agent3 = make_agent([[TextDelta("done"), StreamDone("stop")]], max_turns=1)
    called = False

    async def should_not_run(_messages, _cancel):
        nonlocal called
        called = True
        return "continue"

    result3 = await agent3.run("x", on_stop=should_not_run)
    assert result3.stop_reason == "stop"
    assert called is False

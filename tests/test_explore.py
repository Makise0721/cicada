"""有界只读 explore 子 Agent 测试: 边界、ADR 0010、计量回流、只读档、取消与串行化."""

from __future__ import annotations

import asyncio
import json
import subprocess

import pytest

from cicada.application import ApplicationConfig, open_application
from cicada.prompting import compose_system_prompt
from cicada.core.cancel import CancelToken
from cicada.core.events import ModelCallCompleted
from cicada.core.messages import ToolResultMessage
from cicada.core.ports import (
    ModelMetrics,
    ModelRequest,
    StreamDone,
    TextDelta,
    ToolCallEvent,
)
from cicada.explore import EXPLORE_MAX_OUTPUT_BYTES, ExploreCoordinator, ExploreTool
from cicada.plugins.coding.inventory import GitInventory
from cicada.plugins.coding.workspace import Workspace
from cicada.plugins.fake_model import FakeModel, fake_model_plugin


def _init_git_repo(root) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)


async def test_explore_isolates_tools_preserves_read_before_edit_and_reports_metrics(tmp_path):
    """explore 仅持 4 个只读工具、不写主会话 read 版本依据 (ADR 0010), 且计量回流主会话."""
    ws_root = tmp_path / "repo"
    ws_root.mkdir()
    _init_git_repo(ws_root)
    (ws_root / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")

    # 脚本按真实请求顺序交错:
    # 1. 父 T1 -> 调用 explore
    # 2. 子 T1 -> read(app.py) + grep('greet')
    # 3. 子 T2 -> 返回摘要
    # 4. 父 T2 -> 试图不先 read 就直接 edit(app.py) -> 必须被 ADR 0010 拒绝
    # 5. 父 T3 -> 正常收尾
    model = FakeModel([
        [
            ToolCallEvent("p1", "explore", json.dumps({"question": "Where is greet defined?", "path": "."})),
            StreamDone("tool_use", metrics=ModelMetrics(input_tokens=100, output_tokens=20)),
        ],
        [
            ToolCallEvent("c1", "read", json.dumps({"path": "app.py"})),
            ToolCallEvent("c2", "grep", json.dumps({"pattern": "def greet"})),
            StreamDone("tool_use", metrics=ModelMetrics(input_tokens=50, output_tokens=15)),
        ],
        [
            TextDelta("greet is defined in app.py:1-2."),
            StreamDone("stop", metrics=ModelMetrics(input_tokens=80, output_tokens=12)),
        ],
        [
            ToolCallEvent(
                "p2",
                "edit",
                json.dumps({
                    "path": "app.py",
                    "edits": [{"old_text": "hello", "new_text": "world"}],
                }),
            ),
            StreamDone("tool_use", metrics=ModelMetrics(input_tokens=120, output_tokens=25)),
        ],
        [
            TextDelta("Observed read_required as expected."),
            StreamDone("stop", metrics=ModelMetrics(input_tokens=140, output_tokens=10)),
        ],
    ])

    prompt, prompt_info = compose_system_prompt(ws_root)
    session = await open_application(
        ApplicationConfig(
            workspace=ws_root,
            model_plugin=fake_model_plugin(model),
            system_prompt=prompt,
            prompt_info=prompt_info,
            runtime_dir=tmp_path / "state",
        )
    )
    seen_calls: list[ModelCallCompleted] = []
    session.subscribe(
        lambda u: seen_calls.append(u.event)
        if getattr(u, "event", None).__class__ is ModelCallCompleted
        else None
    )
    try:
        outcome = await session.execute("investigate greet")
        assert outcome.result.stop_reason == "stop"

        # 子 Agent 仅收到 4 个只读工具 (无 edit/write/powershell/check/explore)
        child_request: ModelRequest = model.requests[1]
        assert sorted(t.name for t in child_request.tools) == ["glob", "grep", "outline", "read"]

        # 主会话 tool 结果: explore 成功返回摘要; 未经主 read 直接 edit 被 ADR 0010 拒绝
        tool_results = [m.result for m in outcome.result.messages if isinstance(m, ToolResultMessage)]
        assert [r.name for r in tool_results] == ["explore", "edit"]
        assert tool_results[0].is_error is False
        assert "[explore turns=2/8 stop_reason=stop tool_calls=2]" in tool_results[0].content
        assert "app.py:1-2" in tool_results[0].content
        assert tool_results[1].is_error is True
        assert "must be read" in tool_results[1].content
        assert (ws_root / "app.py").read_text(encoding="utf-8") == "def greet():\n    return 'hello'\n"

        # 计量回流: 父 3 次 + 子 2 次 = 5 次 ModelCallCompleted, 子调用 run_id 含单调序号防跨轮冲突
        assert len(outcome.result.model_calls) == 5
        assert len(session.process_model_calls) == 5
        assert len(seen_calls) == 5
        child_metrics = [c for c in outcome.result.model_calls if c.run_id.startswith("explore:") and c.run_id.endswith(":p1")]
        assert len(child_metrics) == 2
        assert sum(c.metrics.input_tokens for c in child_metrics if c.metrics) == 130
    finally:
        await session.aclose()


async def test_explore_allowed_in_read_only_mode_and_serialized_when_batched(tmp_path):
    """read-only 档放行 explore; 同轮两个 explore 串行执行, 不并发冲突单在途账本."""
    ws_root = tmp_path / "repo"
    ws_root.mkdir()
    _init_git_repo(ws_root)

    active = 0
    peak = 0

    class _TrackingModel:
        def __init__(self) -> None:
            self.calls = 0
            self.order: list[str] = []

        async def stream(self, request: ModelRequest, cancel: CancelToken):
            nonlocal active, peak
            self.calls += 1
            call_no = self.calls
            self.order.append(f"start:{call_no}")
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            self.order.append(f"end:{call_no}")
            if call_no == 1:
                yield ToolCallEvent("e1", "explore", json.dumps({"question": "q1"}))
                yield ToolCallEvent("e2", "explore", json.dumps({"question": "q2"}))
                yield StreamDone("tool_use")
            elif call_no in (2, 3):
                yield TextDelta(f"answer-{call_no}")
                yield StreamDone("stop")
            else:
                yield TextDelta("all done")
                yield StreamDone("stop")

    from cicada.runtime.plugin import PluginDefinition

    tracker = _TrackingModel()
    model_plugin = PluginDefinition(
        name="model-tracking",
        setup=lambda ctx: ctx.provide("model", tracker),
        provides=frozenset({"model"}),
    )
    prompt, prompt_info = compose_system_prompt(ws_root)
    session = await open_application(
        ApplicationConfig(
            workspace=ws_root,
            model_plugin=model_plugin,
            system_prompt=prompt,
            prompt_info=prompt_info,
            read_only=True,
            runtime_dir=tmp_path / "state",
        )
    )
    try:
        outcome = await session.execute("check both")
        assert outcome.result.stop_reason == "stop"
        assert peak == 1  # 同轮两次 explore 严格串行
        assert tracker.order == [
            "start:1", "end:1", "start:2", "end:2", "start:3", "end:3", "start:4", "end:4"
        ]
        results = [m.result for m in outcome.result.messages if isinstance(m, ToolResultMessage)]
        assert [r.call_id for r in results] == ["e1", "e2"]
        assert all(not r.is_error for r in results)
        assert "answer-2" in results[0].content
        assert "answer-3" in results[1].content
    finally:
        await session.aclose()


async def test_explore_bounds_path_max_turns_truncation_and_cancel(tmp_path):
    """覆盖越界 path 零调用拒绝、16 KiB 输出截断、max_turns 收口与取消传播."""
    ws_root = tmp_path / "repo"
    ws_root.mkdir()
    _init_git_repo(ws_root)
    ws = Workspace.create(ws_root, data_dir=tmp_path / "state")
    inv = GitInventory(ws)

    # 1. 越界路径零模型调用直接拒绝
    model = FakeModel([[TextDelta("should not run"), StreamDone("stop")]])
    coord = ExploreCoordinator()
    coord.bind_model_factory(lambda: model)
    tool = ExploreTool(ws, inv, coord, max_turns=2)
    from cicada.core.ports import ToolContext

    bad = await tool.execute({"question": "hi", "path": "../outside"}, ToolContext("c0", CancelToken()))
    assert bad.is_error is True
    assert len(model.requests) == 0

    bad_nul = await tool.execute({"question": "hi", "path": "a\x00b"}, ToolContext("c0b", CancelToken()))
    assert bad_nul.is_error is True
    assert len(model.requests) == 0

    # 1b. 同 call_id 跨调用产生不同 namespaced run_id, 不触发 TUI 计量去重丢数
    recorded_ids: list[str] = []
    coord.bind_metrics_sink(lambda ev: recorded_ids.append(ev.run_id))
    coord.bind_model_factory(lambda: FakeModel([[TextDelta("ok"), StreamDone("stop")]]))
    r1 = await tool.execute({"question": "first"}, ToolContext("dup-id", CancelToken()))
    r2 = await tool.execute({"question": "second"}, ToolContext("dup-id", CancelToken()))
    assert not r1.is_error and not r2.is_error
    assert len(recorded_ids) == 2 and len(set(recorded_ids)) == 2
    coord.bind_metrics_sink(lambda _ev: None)

    # 2. 超长回答按 16 KiB UTF-8 有界截断
    big_model = FakeModel([[TextDelta("x" * 25000), StreamDone("stop")]])
    coord.bind_model_factory(lambda: big_model)
    big = await tool.execute({"question": "summarize"}, ToolContext("c1", CancelToken()))
    assert big.is_error is False
    assert big.details["truncated"] is True
    assert len(big.content.encode("utf-8")) <= EXPLORE_MAX_OUTPUT_BYTES
    assert "[explore output truncated at 16 KiB]" in big.content

    # 3. 到达 max_turns 无最终文本时返回可读兜底摘要
    loop_model = FakeModel([
        [ToolCallEvent("t1", "glob", json.dumps({"pattern": "*"})), StreamDone("tool_use")],
        [ToolCallEvent("t2", "glob", json.dumps({"pattern": "*"})), StreamDone("tool_use")],
    ])
    coord.bind_model_factory(lambda: loop_model)
    capped = await tool.execute({"question": "loop"}, ToolContext("c2", CancelToken()))
    assert capped.is_error is True
    assert "stop_reason=max_turns" in capped.content
    assert capped.details["turns"] == 2

    # 4. 取消立即传播并返回 cancelled 前缀哨兵
    cancel = CancelToken()

    class _WaitCancelModel:
        async def stream(self, request: ModelRequest, tok: CancelToken):
            await tok.wait()
            yield StreamDone("aborted")

    coord.bind_model_factory(lambda: _WaitCancelModel())
    task = asyncio.create_task(tool.execute({"question": "wait"}, ToolContext("c3", cancel)))
    await asyncio.sleep(0.02)
    cancel.cancel()
    aborted = await asyncio.wait_for(task, timeout=2.0)
    assert aborted.is_error is True
    assert aborted.content == "cancelled during execution"


async def test_explore_deepseek_clone_isolated_does_not_pollute_parent_cache_observation(tmp_path):
    """复现审查 P2: DeepSeek 子实例独立观察, 不污染主路由 cache_observation."""
    import httpx
    from cicada.plugins.deepseek import DeepSeekConfig, deepseek_plugin

    def _sse(text="", calls=(), in_tok=50, out_tok=10):
        delta = {"content": text}
        if calls:
            delta["tool_calls"] = [
                {
                    "index": i,
                    "id": cid,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
                for i, (cid, name, args) in enumerate(calls)
            ]
        payload = {
            "choices": [
                {"index": 0, "delta": delta, "finish_reason": "tool_calls" if calls else "stop"}
            ],
            "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok},
        }
        return ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\ndata: [DONE]\n\n").encode()

    sse_calls = [
        _sse(calls=[("p1", "explore", {"question": "hi"})], in_tok=50, out_tok=10),
        _sse(text="found it", in_tok=30, out_tok=5),
        _sse(text="done", in_tok=70, out_tok=5),
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        body = sse_calls[idx]
        idx += 1
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    ws_root = tmp_path / "repo"
    ws_root.mkdir()
    _init_git_repo(ws_root)
    prompt, prompt_info = compose_system_prompt(ws_root)
    session = await open_application(
        ApplicationConfig(
            workspace=ws_root,
            model_plugin=deepseek_plugin(
                DeepSeekConfig(think=False),
                api_key="offline-test-key",
                transport=httpx.MockTransport(handler),
            ),
            system_prompt=prompt,
            prompt_info=prompt_info,
            runtime_dir=tmp_path / "state",
        )
    )
    try:
        outcome = await session.execute("check cache")
        assert outcome.result.stop_reason == "stop", outcome.result.error
        obs = session.cache_observation
        assert obs is not None
        assert obs.sequence == 2  # 仅计主路由 2 次, 不含子 Agent 的 1 次
        assert obs.changes == ("messages_extended",)
        assert obs.preserved_messages == 1
    finally:
        await session.aclose()

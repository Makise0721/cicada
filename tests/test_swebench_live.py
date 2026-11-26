"""live 父子进程边界的关键回归; inner 全部为 MockTransport。"""
import asyncio
import hashlib
import json
import time
import threading
from pathlib import Path

import httpx
import pytest

from cicada.costs import CostProfile
from tests.support import swebench_lifecycle as lifecycle
from tests.support.swebench_budget import AttemptBudget, AttemptBudgetError, PROCESS_1
from tests.support.swebench_live import (
    WATCH_MAX_FAILURES,
    Broker,
    RemoteGate,
    _supervise_child,
    check_gate,
    watch_parent,
)


def test_experimental_prompt_replaces_only_base_and_updates_identity(tmp_path):
    from cicada.prompting import DEFAULT_TOOLS, build_builtin_prompt
    from tests.support.swebench_batch import compose_batch_prompt, prompt_profile

    baseline, base_info = compose_batch_prompt(tmp_path, "frozen-check-command")
    template = "Candidate for {workspace}\n{tool_lines}\nTest explanations before stopping.\n"
    profile = prompt_profile(template)
    candidate, info = compose_batch_prompt(tmp_path, "frozen-check-command", profile)
    suffix = baseline[len(build_builtin_prompt(tmp_path, DEFAULT_TOOLS + ("check",))):]
    assert candidate.endswith(suffix)
    assert "frozen-check-command" in suffix and "How checks work:" in suffix
    assert candidate.startswith("Candidate for ") and "How to work:" not in candidate
    assert info.version != base_info.version
    assert info.prompt_sha256 == hashlib.sha256(candidate.encode()).hexdigest()
    assert profile["sha256"] == hashlib.sha256(template.encode()).hexdigest()
    for invalid in ("{workspace}", "{workspace}{tool_lines}{other}",
                    "{workspace!r}{tool_lines}", "{workspace}{tool_lines:>20}"):
        with pytest.raises(ValueError):
            prompt_profile(invalid)


def test_evaluation_scope_is_frozen_even_if_manifest_lock_is_recomputed(tmp_path, monkeypatch):
    from tests.support import swebench_batch as batch
    from tests.support.swebench_tasks import sha256_file, write_json

    monkeypatch.setattr(batch, "runtime_identity", lambda: {})
    manifest = {"model": batch.MODEL, "limits": batch.LIMITS,
                "tasks": [{"key": "qutebrowser", "source_root": "qutebrowser/"}],
                "check_feedback": "required-tests-v2", "trace_policy": "private-request-sse-v1",
                "source_runtime": {}, "input_hashes": {},
                "evaluation_scope": dict(batch.EVALUATION_SCOPE)}

    def freeze():
        write_json(tmp_path / "manifest.json", manifest)
        write_json(tmp_path / "lock.json", {"manifest_sha256": sha256_file(tmp_path / "manifest.json")})

    freeze()
    assert batch.verify(tmp_path)["evaluation_scope"] == batch.EVALUATION_SCOPE
    manifest["evaluation_scope"]["selected_file_execution"] = "passed"
    freeze()
    with pytest.raises(ValueError, match="execution profile"):
        batch.verify(tmp_path)


def test_only_latest_check_can_establish_current_passing_score():
    from tests.support.swebench_batch import current_check_passes

    snapshot = {"content_sha256": "one"}
    passed = {"result": "passed", "snapshot": snapshot}
    failed = {"result": "failed", "snapshot": snapshot}
    assert current_check_passes([passed], snapshot)
    assert not current_check_passes([passed, failed], snapshot)
    assert not current_check_passes([passed], {"content_sha256": "changed"})
    assert not current_check_passes([], snapshot)


def test_go_broker_uses_frozen_route_and_stops_at_physical_send_limit(tmp_path):
    from cicada.core.ports import ModelMetrics, StreamDone
    from tests.support.swebench_batch import CallBudget, MODEL, classify_go

    seen = []

    def respond(request):
        seen.append((str(request.url), request.headers["x-opencode-session"], request.headers["Authorization"]))
        return lifecycle._sse([lifecycle._text_frame(0, "fixture")])

    async def run():
        budget = CallBudget(tmp_path / "calls.json", 1)
        gate = lifecycle.AttemptGateTransport(httpx.MockTransport(respond), budget,
            phase=PROCESS_1, request_classifier=classify_go)
        broker = Broker(gate=gate, check=lambda: None, deadline=time.monotonic() + 10,
            credential="parent-only-key", model_url=MODEL["base_url"] + "/chat/completions",
            model_headers={"x-opencode-session": "frozen-session"}, trace_dir=tmp_path / "model-trace")
        body = json.dumps({"model": MODEL["model"], "stream": True,
            "stream_options": {"include_usage": True}, "max_tokens": MODEL["max_tokens"],
            "thinking": {"type": "disabled"}, "messages": []}).encode()
        try:
            _, headers, _ = await broker.dispatch("/model", body)
            assert budget.calls[0]["state"] == "pending"
            gate.confirm(headers["X-Call-Id"], StreamDone("stop", metrics=ModelMetrics(100, 10)))
            with pytest.raises(AttemptBudgetError, match="physical call budget"):
                await broker.dispatch("/model", body)
            assert broker.budget_exhausted
            assert not json.loads((await broker.dispatch("/state", b""))[2])["stopped"]
            # 拒发没有产生关联 ID，子端会随即通知父端封口。
            await broker.dispatch("/seal", b'{"reason":"ambiguous call correlation"}')
            with pytest.raises(AttemptBudgetError, match="budget exhausted"):
                await broker.dispatch("/model", body)
            assert not broker.stopped
            assert gate.handoffs == 1
            assert budget.calls[0]["state"] == "complete"
            assert seen == [(MODEL["base_url"] + "/chat/completions", "frozen-session", "Bearer parent-only-key")]
            assert json.loads((tmp_path / "calls.json").read_text())["cost_cny"] is None
            assert json.loads((tmp_path / "model-trace/turn-0001.request.json").read_text())["model"] == MODEL["model"]
            assert "fixture" in (tmp_path / "model-trace/turn-0001.response.sse").read_text()
            assert all("parent-only-key" not in p.read_text() for p in (tmp_path / "model-trace").iterdir())
        finally:
            await broker.close()
    asyncio.run(run())


def test_broker_distinguishes_local_refusal_from_transport_failure(tmp_path):
    async def run():
        gate = _gate(tmp_path / "amount", httpx.MockTransport(lambda r: lifecycle._sse([])))
        gate.budget.limit_cent = 0
        broker = Broker(gate=gate, check=lambda: None, deadline=time.monotonic() + 10)
        try:
            with pytest.raises(AttemptBudgetError, match="remaining allowance"):
                await broker.dispatch("/model", _body())
            assert broker.budget_exhausted and not broker.stopped
            assert gate.handoffs == 0
        finally:
            await broker.close()
            gate.budget.release()

        gate = _gate(tmp_path / "refused", httpx.MockTransport(lambda r: lifecycle._sse([])))
        broker = Broker(gate=gate, check=lambda: None, deadline=time.monotonic() + 10)
        try:
            with pytest.raises(AttemptBudgetError, match="request identity"):
                await broker.dispatch("/model", b"{}")
            assert broker.stop_reason == "model-request-refused"
            assert gate.handoffs == 0
        finally:
            await broker.close()
            gate.budget.release()

        def fail(request):
            raise httpx.ConnectError("offline fixture", request=request)

        gate = _gate(tmp_path / "transport", httpx.MockTransport(fail))
        broker = Broker(gate=gate, check=lambda: None, deadline=time.monotonic() + 10)
        try:
            with pytest.raises(httpx.ConnectError):
                await broker.dispatch("/model", _body())
            assert broker.stop_reason == "model-transport-failed"
            assert gate.handoffs == 1
        finally:
            await broker.close()
            gate.budget.release()

    for name in ("amount", "refused", "transport"):
        (tmp_path / name).mkdir()
    asyncio.run(run())


def test_repo_tests_section_and_script_stay_outside_workspace(tmp_path):
    from tests.support.swebench_batch import (
        REPO_TESTS_SCRIPT,
        compose_batch_prompt,
        repo_tests_profile,
        write_repo_tests_script,
    )

    child_root = tmp_path / "child"
    workspace = child_root / "workspace"
    workspace.mkdir(parents=True)
    profile = repo_tests_profile(["ansible"])
    plain, _ = compose_batch_prompt(workspace, "frozen-check-command")
    prompt, info = compose_batch_prompt(
        workspace, "frozen-check-command", repo_tests=profile)
    assert "Local repository tests" not in plain
    assert "Local repository tests" in prompt
    assert "regression you introduced" not in prompt
    assert "base commit" in prompt and "check-1 as authoritative" in prompt
    assert "--tb=short" in profile["commands"]["ansible"]
    assert str((child_root / REPO_TESTS_SCRIPT).resolve()) in prompt
    assert info.version.endswith("+repo-tests-v1")

    script = write_repo_tests_script(child_root, "py.exe", "http://127.0.0.1:9", "tok")
    text = script.read_text(encoding="utf-8")
    assert "--endpoint 'http://127.0.0.1:9' --token 'tok'" in text
    assert "__PYTHON__" not in text and "__ENDPOINT__" not in text
    assert "docker" not in text
    assert not (workspace / REPO_TESTS_SCRIPT).exists()


def test_repo_test_route_is_opt_in_and_runs_the_parent_callback(tmp_path):
    async def run():
        gate = _gate(tmp_path, httpx.MockTransport(lambda r: lifecycle._sse([])))
        plain = Broker(gate=gate, check=lambda: None, deadline=time.monotonic() + 10)
        enabled = Broker(gate=gate, check=lambda: None, deadline=time.monotonic() + 10,
                         repo_test=lambda paths: {"exit_code": 0, "output": f"ran {paths}"})
        try:
            with pytest.raises(AttemptBudgetError):
                await plain.dispatch("/repo-test", b'{"paths": ["t.py"]}')
            _, _, body = await enabled.dispatch("/repo-test", b'{"paths": ["t.py"]}')
            assert json.loads(body) == {"exit_code": 0, "output": "ran ['t.py']"}
        finally:
            await plain.close()
            await enabled.close()
            gate.budget.release()
    asyncio.run(run())


def test_check_feedback_is_opt_in_bounded_and_keeps_private_results_parent_side(tmp_path):
    names = ["long-test-" + "x" * 600, *(f"test-{i}" for i in range(6))]
    summary = {"result": "failed", "required_passed": 3, "required_total": 10,
               "patch_empty": False, "grade_id": "2", "cleanup": "confirmed",
               "not_passed_tests": names, "raw_logs": "PRIVATE_ASSERTION_AND_SOURCE",
               "suite_execution": {"status": "unverified", "selected_files": ["PRIVATE_TEST"]},
               "snapshot": {"private": "PRIVATE_SNAPSHOT"}}

    async def run():
        gate = _gate(tmp_path, httpx.MockTransport(lambda r: lifecycle._sse([])))
        baseline = Broker(gate=gate, check=lambda: (1, summary), deadline=time.monotonic() + 10)
        candidate = Broker(gate=gate, check=lambda: (1, summary), deadline=time.monotonic() + 10,
                           check_feedback="required-tests-v1")
        try:
            _, _, old_bytes = await baseline.dispatch("/check", b"")
            assert set(json.loads(old_bytes)["summary"]) == {
                "result", "required_passed", "required_total", "patch_empty", "grade_id", "cleanup"}
            _, _, new_bytes = await candidate.dispatch("/check", b"")
            visible = json.loads(new_bytes)["summary"]
            assert visible["not_passed_tests"] == [name[:512] for name in names[:5]]
            assert visible["not_passed_tests_total"] == 7
            assert visible["not_passed_tests_truncated"] is True
            assert b"PRIVATE_" not in new_bytes
            assert candidate.checks[0]["not_passed_tests"] == names
        finally:
            await baseline.close()
            await candidate.close()
            gate.budget.release()
    asyncio.run(run())


def test_failure_excerpt_keeps_only_missing_assertion_lines():
    from tests.support import swebench_bridge as bridge

    stdout = (
        "test/units/x.py::test_a PASSED\n"
        "FAILED test/units/x.py::test_a - AssertionError: assert b'AAA' == b'BBB'\n"
        "FAILED test/units/x.py::test_b - ValueError: unsupported\n"
        "FAILED test/units/x.py::test_c - AssertionError: not required\n"
    )
    excerpt = bridge.extract_failure_excerpt(
        stdout, ["test/units/x.py::test_a", "test/units/x.py::test_b"])
    assert excerpt == [
        {"test": "test/units/x.py::test_a", "reason": "AssertionError: assert b'AAA' == b'BBB'"},
        {"test": "test/units/x.py::test_b", "reason": "ValueError: unsupported"},
    ]

    traceback_only = (
        "tests/unit/x.py::test_q[6.4] FAILED [ 51%]\n"
        "________________ test_q[6.4] _________________\n"
        "tests/unit/x.py:145: in test_q\n"
        "    config_stub.set_obj('x', v)\n"
        "E   NoOptionError: No option 'threshold.foreground'\n"
        "FAILED tests/unit/x.py::test_q[6.4]\n"
    )
    assert bridge.extract_failure_excerpt(traceback_only, ["tests/unit/x.py::test_q[6.4]"]) == [
        {"test": "tests/unit/x.py::test_q[6.4]",
         "reason": "NoOptionError: No option 'threshold.foreground'"}]

    # 类内用例: nodeid 用 "::", 段标题用 "."。
    class_section = (
        "FAILED tests/unit/x.py::TestCls::test_m\n"
        "________ TestCls.test_m ________\n"
        "E   AssertionError: assert 'a' == 'b'\n"
    )
    assert bridge.extract_failure_excerpt(
        class_section, ["tests/unit/x.py::TestCls::test_m"]) == [
        {"test": "tests/unit/x.py::TestCls::test_m", "reason": "AssertionError: assert 'a' == 'b'"}]

    # xdist 会给失败行加 worker 与进度前缀。
    xdist = "[gw0] [ 86%] FAILED tests/unit/x.py::TestCls::test_m - AssertionError: boom\n"
    assert bridge.extract_failure_excerpt(
        xdist, ["tests/unit/x.py::TestCls::test_m"]) == [
        {"test": "tests/unit/x.py::TestCls::test_m", "reason": "AssertionError: boom"}]

    # 长测试名占满宽度时段标题两侧只剩一个下划线。
    long_name = (
        "FAILED tests/unit/x.py::TestCls::test_long[SIP_VERSION_STR-expected_modules1]\n"
        "_ TestCls.test_long[SIP_VERSION_STR-expected_modules1] _\n"
        "E   AssertionError: assert equals failed\n"
    )
    long_node = "tests/unit/x.py::TestCls::test_long[SIP_VERSION_STR-expected_modules1]"
    assert bridge.extract_failure_excerpt(long_name, [long_node]) == [
        {"test": long_node, "reason": "AssertionError: assert equals failed"}]

    # stdout 混入 NUL 字节时清理后再提取, 不破坏行首匹配且不泄露 \x00。
    with_nul = (
        "\x00FAILED tests/unit/x.py::TestCls::test_nul - AssertionError: bad\x00value\n"
    )
    assert bridge.extract_failure_excerpt(with_nul, ["tests/unit/x.py::TestCls::test_nul"]) == [
        {"test": "tests/unit/x.py::TestCls::test_nul", "reason": "AssertionError: badvalue"}]


def test_required_tests_v2_excerpt_is_bounded_and_keeps_raw_logs_private(tmp_path):
    names = ["test/units/x.py::test_a"]
    summary = {"result": "failed", "required_passed": 8, "required_total": 9,
               "patch_empty": False, "grade_id": "2", "cleanup": "confirmed",
               "not_passed_tests": names,
               "failure_excerpt": [{"test": "test/units/x.py::test_a", "reason": "A" * 900}],
               "raw_logs": "PRIVATE_ASSERTION_AND_SOURCE"}

    async def run():
        gate = _gate(tmp_path, httpx.MockTransport(lambda r: lifecycle._sse([])))
        broker = Broker(gate=gate, check=lambda: (1, summary), deadline=time.monotonic() + 10,
                        check_feedback="required-tests-v2",
                        repo_test_hint="run existing tests with repo-tests.ps1")
        try:
            _, _, body = await broker.dispatch("/check", b"")
            visible = json.loads(body)["summary"]
            assert visible["failure_excerpt"] == [
                {"test": "test/units/x.py::test_a", "reason": "A" * 400}]
            assert visible["hint"] == "run existing tests with repo-tests.ps1"
            assert b"PRIVATE_" not in body
        finally:
            await broker.close()
            gate.budget.release()
    asyncio.run(run())


def test_response_trace_write_failure_closes_response_and_seals_pending_call(tmp_path, monkeypatch):
    original = Path.write_bytes

    def write(path, data):
        if path.suffix == ".sse":
            raise OSError("trace disk failure")
        return original(path, data)

    monkeypatch.setattr(Path, "write_bytes", write)

    async def run():
        gate = _gate(tmp_path, httpx.MockTransport(
            lambda r: lifecycle._sse([lifecycle._text_frame(0, "fixture")])))
        broker = Broker(gate=gate, check=lambda: None, deadline=time.monotonic() + 10,
                        trace_dir=tmp_path / "model-trace")
        try:
            with pytest.raises(OSError, match="trace disk failure"):
                await broker.dispatch("/model", _body())
            assert broker.stop_reason == "model-request-failed"
            assert gate.handoffs == 1
            assert next(iter(gate.observations.values())).closed
            assert gate.budget.sealed_reason
            assert gate.budget.totals()["pending_cent"] > 0
        finally:
            await broker.close()
            gate.budget.release()
    asyncio.run(run())


def test_response_wire_limit_stops_after_send_and_preserves_pending(tmp_path):
    from tests.support.swebench_live import WIRE_LIMIT

    class OversizedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"x" * (WIRE_LIMIT + 1)

    async def run():
        gate = _gate(tmp_path, httpx.MockTransport(
            lambda request: httpx.Response(200, stream=OversizedStream())))
        broker = Broker(gate=gate, check=lambda: None, deadline=time.monotonic() + 10)
        try:
            with pytest.raises(AttemptBudgetError, match="wire cap"):
                await broker.dispatch("/model", _body())
            assert broker.stop_reason == "model-response-limit-exceeded"
            assert gate.handoffs == 1
            assert next(iter(gate.observations.values())).closed
            assert gate.network_sealed_reason == "model-response-limit-exceeded"
            assert gate.budget.sealed_reason
            assert gate.budget.totals()["pending_cent"] > 0
        finally:
            await broker.close()
            gate.budget.release()
    asyncio.run(run())


def test_go_missing_usage_remains_unknown_and_cannot_send_again(tmp_path):
    from tests.support.swebench_batch import CallBudget, MODEL, classify_go

    async def run():
        frame = lifecycle._text_frame(0, "fixture")
        frame.pop("usage")
        budget = CallBudget(tmp_path / "calls.json", 2)
        gate = lifecycle.AttemptGateTransport(httpx.MockTransport(lambda r: lifecycle._sse([frame])),
            budget, phase=PROCESS_1, request_classifier=classify_go)
        body = json.dumps({"model": MODEL["model"], "stream": True,
            "stream_options": {"include_usage": True}, "max_tokens": 8192,
            "thinking": {"type": "disabled"}}).encode()
        response = await gate.handle_async_request(httpx.Request("POST", MODEL["base_url"], content=body))
        await response.aread()
        await response.aclose()
        with pytest.raises(AttemptBudgetError):
            await gate.handle_async_request(httpx.Request("POST", MODEL["base_url"], content=body))
        assert gate.handoffs == 1
        assert budget.calls[0]["state"] == "pending"
        assert budget.calls[0]["input_tokens"] is None
    asyncio.run(run())


def _gate(tmp_path, inner):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"schema_version": 1, "source": "https://example.org/pricing",
        "checked_at": "2026-10-16", "models": {"deepseek-flash": {
            "input_cny_per_million": "2", "output_cny_per_million": "8"}}}))
    profile = CostProfile.load(path)
    budget = AttemptBudget(tmp_path / "budget", attempt_id="test", manifest_hash="m",
        prepared_lock_hash="p", profile=profile,
        model_identity={"model": "deepseek-flash"})
    budget.acquire(PROCESS_1)
    return lifecycle.AttemptGateTransport(inner, budget, phase=PROCESS_1)


def _body():
    return json.dumps({"model": "deepseek-flash", "stream": True,
        "stream_options": {"include_usage": True}, "max_tokens": 2048,
        "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "x"}]}).encode()


async def test_deepseek_child_cost_refusal_seals_sends_and_finishes_locally(tmp_path):
    from cicada.costs import CostLedger
    from cicada.plugins.coding.verification_contracts import CheckDefinition
    from cicada.prompting import compose_system_prompt
    from tests.support.app import repo

    workspace = repo(tmp_path)
    gate = _gate(tmp_path, httpx.MockTransport(lambda request: lifecycle._sse([
        lifecycle._call_frame(0, [("read", {"path": "sample.py"})], finish="tool_calls"),
    ])))
    broker = Broker(gate=gate, check=lambda: None, deadline=time.monotonic() + 20)
    endpoint = broker.start()
    diagnostics = {}
    ledger = CostLedger(tmp_path / "child-cost", max_calls=1)
    spec = lifecycle.LifecycleSpec(workspace, "read a file",
        checks=(CheckDefinition("check-1", "Write-Output check", 5),),
        model_doc={"normal": {"model": "deepseek-flash", "thinking": "enabled",
                              "reasoning_effort": "low", "num_ctx": 32768, "max_tokens": 8192}},
        cost_control=ledger)
    prompt, info = compose_system_prompt(workspace)

    async def child_run():
        remote = RemoteGate(endpoint, broker.token)
        try:
            return await lifecycle.run_process_coding(spec, remote, system_prompt=prompt,
                prompt_info=info, diagnostics=diagnostics)
        finally:
            await remote.aclose()

    try:
        facts = await asyncio.to_thread(lambda: asyncio.run(child_run()))
        assert gate.handoffs == ledger.snapshot.calls == 1
        refused = diagnostics["streams"][-1]
        assert refused["new_correlations"] == 0
        assert refused["terminal_error"].startswith("model call limit reached; not sent")
        assert not broker.stopped
        assert facts["completed_events"] == 1 and facts["closed_ok"]
        assert facts["requests"][0]["delivery"]["can_deliver"] is False
        with pytest.raises(AttemptBudgetError, match="budget exhausted"):
            await broker.dispatch("/model", _body())
        assert gate.handoffs == 1
    finally:
        await broker.close()
        gate.budget.release()


async def test_batch_keeps_delivery_when_cancelled_during_watch_cleanup(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from cicada.application import ApplicationClosed
    from cicada.reporting import DeliveryDecision
    from tests.support import swebench_batch as batch

    watching, cleanup_started = asyncio.Event(), asyncio.Event()

    class CompletedSession:
        def subscribe(self, observer):
            self.observer = observer

        async def execute(self, prompt):
            await watching.wait()
            return SimpleNamespace(exit_code=0, decision=DeliveryDecision(True, True, ()),
                                   result=SimpleNamespace(stop_reason="stop", model_calls=()))

        async def aclose(self):
            self.observer(ApplicationClosed())

    async def open_completed(config):
        return CompletedSession()

    async def watch(*args):
        watching.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cleanup_started.set()
            await asyncio.Future()

    monkeypatch.setattr("cicada.application.open_application", open_completed)
    monkeypatch.setattr(batch, "watch_parent", watch)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"workspace": str(tmp_path), "child_root": str(tmp_path),
        "endpoint": "http://127.0.0.1:1", "token": "fixture", "routing_session": "fixture",
        "check_command": "Write-Output check", "instruction": "task", "source_root": "src/"}),
        encoding="utf-8")
    run = asyncio.create_task(batch.child(config))
    await asyncio.wait_for(cleanup_started.wait(), timeout=5)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    facts = json.loads((tmp_path / "process-1-facts.json").read_text(encoding="utf-8"))
    assert facts["finalization_state"] == "completed"
    assert facts["delivery"]["can_deliver"] is True
    assert facts["cancelled"] and facts["cancel_source"] == "unattributed"
    assert facts["closed_ok"] is True


def test_deepseek_child_keeps_delivery_when_transport_close_fails(tmp_path, monkeypatch):
    import sys
    from tests.support import swebench_live as live

    workspace = tmp_path / "ws"
    workspace.mkdir()
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"schema_version": 1, "source": "https://example.org/pricing",
        "checked_at": "2026-10-16", "models": {"deepseek-flash": {
            "input_cny_per_million": "2", "output_cny_per_million": "8"}}}), encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "workspace": str(workspace), "child_root": str(tmp_path), "phase": PROCESS_1,
        "scenario": "coding", "endpoint": "http://127.0.0.1:1", "token": "tok",
        "check_command": "Write-Output ok", "check_timeout_s": 5, "profile": str(profile),
        "model": {"normal": {"model": "deepseek-flash", "thinking": "enabled",
                             "reasoning_effort": "low", "num_ctx": 32768, "max_tokens": 8192}},
        "instruction": "solve task",
    }), encoding="utf-8")

    async def completed_coding(*args, **kwargs):
        return {
            "requests": [{"name": "coding", "exit_code": 0, "stop_reason": "stop",
                          "delivery": {"model_stopped": True, "can_deliver": True,
                                       "blocking_reasons": []}}],
            "completed_events": 1, "closed_ok": True, "close_problem": None,
        }

    async def quiet_watch(*args, **kwargs):
        await asyncio.Future()

    async def broken_aclose(self):
        raise RuntimeError("transport close failed")

    monkeypatch.setattr(lifecycle, "run_process_coding", completed_coding)
    monkeypatch.setattr(live, "watch_parent", quiet_watch)
    monkeypatch.setattr(RemoteGate, "aclose", broken_aclose)
    monkeypatch.setattr(sys, "argv", ["swebench_live", "child", "--config", str(config)])

    code = live.main()
    assert code == 2
    facts = json.loads((tmp_path / f"{PROCESS_1}-facts.json").read_text(encoding="utf-8"))
    assert facts["finalization_state"] == "completed"
    assert facts["closed_ok"] is True
    assert facts["requests"][0]["delivery"]["can_deliver"] is True
    assert "transport close failed" in facts["transport_close_error"]
    assert facts["error_type"] == "RuntimeError"

    # 若 task 先因取消退出且已有已完成请求、close_process 干净收尾，即使传输关闭再抛错也不得掩盖原取消和请求事实。
    from cicada.application import ApplicationClosed

    class CleanSession:
        def __init__(self, log):
            self.log = log

        async def aclose(self):
            self.log(ApplicationClosed())

    async def cancelled_after_request(*args, diagnostics=None, **kwargs):
        log = lifecycle._EventLog()
        session = CleanSession(log)
        local_facts = {
            "requests": [{"name": "coding", "exit_code": 0, "stop_reason": "stop",
                          "delivery": {"model_stopped": True, "can_deliver": True,
                                       "blocking_reasons": []}}],
        }
        try:
            diagnostics["watch"]["cancel_source"] = "parent-stop"
            raise asyncio.CancelledError()
        finally:
            await lifecycle.close_process(session, log, local_facts, diagnostics=diagnostics)

    monkeypatch.setattr(lifecycle, "run_process_coding", cancelled_after_request)
    code = live.main()
    assert code == 2
    facts = json.loads((tmp_path / f"{PROCESS_1}-facts.json").read_text(encoding="utf-8"))
    assert facts["finalization_state"] == "cancelled"
    assert facts["cancelled"] is True
    assert facts["cancel_source"] == "parent-stop"
    assert facts["error_type"] == "CancelledError"
    assert facts["closed_ok"] is True
    assert facts["requests"][0]["delivery"]["can_deliver"] is True
    assert "transport close failed" in facts["transport_close_error"]


def test_broker_stops_on_child_budget_exhausted_after_unsettled_send(tmp_path):
    async def run():
        frame = lifecycle._text_frame(0, "missing usage")
        frame.pop("usage")
        gate = _gate(tmp_path, httpx.MockTransport(lambda request: lifecycle._sse([frame])))
        broker = Broker(gate=gate, check=lambda: None, deadline=time.monotonic() + 10)
        try:
            await broker.dispatch("/model", _body())
            obs = next(iter(gate.observations.values()))
            assert obs.resolved is True and obs.settled is False
            assert gate.budget.totals()["pending_cent"] > 0
            with pytest.raises(AttemptBudgetError, match="confirmation"):
                await broker.dispatch("/seal", json.dumps({"reason": lifecycle.CHILD_BUDGET_EXHAUSTED}).encode())
            assert broker.stopped is True
            assert broker.stop_reason == "unconfirmed-previous-send"
            assert not broker.budget_exhausted
            assert gate.budget.totals()["pending_cent"] > 0
        finally:
            await broker.close()
            gate.budget.release()
    asyncio.run(run())


def test_broker_remote_transport_requires_production_confirmation_and_keeps_key_parent_side(tmp_path):
    seen = []

    def respond(request):
        seen.append(request.headers["Authorization"])
        return lifecycle._sse([lifecycle._text_frame(0, "fixture")])

    async def run():
        gate = _gate(tmp_path, httpx.MockTransport(respond))
        broker = Broker(gate=gate, check=lambda: None, deadline=time.monotonic() + 10,
                        credential="parent-only-secret")
        endpoint = broker.start()
        remote = RemoteGate(endpoint, broker.token)
        try:
            response = await remote.handle_async_request(httpx.Request("POST",
                "https://api.deepseek.com/chat/completions", content=_body(),
                headers={"Authorization": "Bearer child-placeholder"}))
            await response.aread()
            await response.aclose()
            assert seen == ["Bearer parent-only-secret"]
            assert gate.budget.totals()["pending_cent"] > 0
            call_id = next(iter(remote.observations))
            from cicada.core.ports import ModelMetrics, StreamDone
            await asyncio.to_thread(remote.confirm, call_id,
                StreamDone("stop", metrics=ModelMetrics(input_tokens=100, output_tokens=10)))
            assert gate.budget.totals()["pending_cent"] == 0
            assert gate.budget.totals()["settled_cent"] == 1
        finally:
            await remote.aclose()
            await broker.close()
            gate.budget.release()
    asyncio.run(run())


def test_broker_does_not_send_again_without_confirmation_or_after_deadline(tmp_path):
    async def run():
        gate = _gate(tmp_path, httpx.MockTransport(
            lambda request: lifecycle._sse([lifecycle._text_frame(0, "fixture")])))
        broker = Broker(gate=gate, check=lambda: None, deadline=time.monotonic() + 10)
        try:
            await broker.dispatch("/model", _body())
            with pytest.raises(AttemptBudgetError, match="confirmation"):
                await broker.dispatch("/model", _body())
            assert gate.handoffs == 1
            assert gate.budget.totals()["pending_cent"] > 0
            broker.deadline = time.monotonic() - 1
            with pytest.raises(AttemptBudgetError, match="deadline"):
                await broker.dispatch("/model", _body())
            assert gate.handoffs == 1
        finally:
            gate.budget.release()
    asyncio.run(run())


def test_supervisor_seals_before_cancel_and_confirms_os_exit(tmp_path, monkeypatch):
    from tests.support import swebench_live as live

    events = []

    class Child:
        pid = 123
        def __init__(self, *args):
            self.n = 0
        def poll(self):
            self.n += 1
            return None if self.n < 4 else 2
        def terminate_tree(self):
            events.append("terminate")
        def close(self):
            events.append("close")

    monkeypatch.setattr(live.isolation, "LowProcess", Child)

    async def run():
        gate = _gate(tmp_path, httpx.MockTransport(lambda req: None))
        broker = Broker(gate=gate, check=lambda: None, deadline=time.monotonic() - 1)
        original = broker.stop
        def stop(reason):
            events.append("sealed")
            original(reason)
        broker.stop = stop
        try:
            facts = await _supervise_child({"child_root": str(tmp_path), "phase": PROCESS_1},
                tmp_path / "config.json", broker, time.monotonic() - 1)
            assert facts["timed_out"] and facts["os_exit_confirmed"]
            assert facts["finalization_state"] == "unconfirmed"
            assert events[0] == "sealed" and events[-1] == "close"
            assert gate.handoffs == 0 and gate.budget.sealed_reason
        finally:
            gate.budget.release()
    asyncio.run(run())


def test_close_records_production_runtime_failure_even_when_aclose_returns(tmp_path, monkeypatch):
    """真实 ApplicationClosed 诊断不能被正常 aclose 返回/OS exit 掩盖。"""
    from cicada.prompting import compose_system_prompt

    async def run():
        spec = lifecycle.LifecycleSpec(workspace=tmp_path, instruction="fixture",
            model_doc={"normal": {"model": "deepseek-flash", "thinking": "enabled",
                "reasoning_effort": "low", "num_ctx": 262144, "max_tokens": 8192}})
        prompt, info = compose_system_prompt(tmp_path, None)
        session, log = await lifecycle.open_process(spec, httpx.MockTransport(lambda r: None),
            session_id=None, system_prompt=prompt, prompt_info=info)
        stop = session._app.runtime.stop
        async def failed_stop():
            await stop()
            raise RuntimeError("injected stop failure")
        monkeypatch.setattr(session._app.runtime, "stop", failed_stop)
        facts = {}
        await lifecycle.close_process(session, log, facts)
        assert facts["closed_ok"] is False
        assert "runtime stop failed" in facts["close_problem"]
    asyncio.run(run())


def test_broker_close_waits_for_evaluator_thread_to_finish(tmp_path):
    async def run():
        entered = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        def check():
            loop.call_soon_threadsafe(entered.set)
            release.wait(5)
            return 1, {"result": "failed"}
        gate = _gate(tmp_path, httpx.MockTransport(lambda req: None))
        broker = Broker(gate=gate, check=check, deadline=time.monotonic() + 10)
        checking = asyncio.create_task(broker.dispatch("/check", b"{}"))
        await entered.wait()
        closing = asyncio.create_task(broker.close())
        await asyncio.sleep(0)
        try:
            assert not closing.done()
        finally:
            release.set()
            await asyncio.gather(checking, closing)
            gate.budget.release()
        assert not broker.checking and len(broker.checks) == 1
    asyncio.run(run())


async def _until(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return False


def test_watch_tolerates_transient_state_failures_and_obeys_stop(tmp_path):
    """子进程轮询失败是存活抖动, 不是父进程失联。

    首次 live 就是因为**单次**轮询失败即 task.cancel() 而整轮中止, 生产账本留下未决
    预留, 父进程只看到 "child-sealed"。这里锁定: 连续失败到阈值才取消, 明确 stopped
    立刻取消。
    """
    async def run():
        gate = _gate(tmp_path, httpx.MockTransport(lambda request: None))
        broker = Broker(gate=gate, check=lambda: None, deadline=time.monotonic() + 30)
        endpoint = broker.start()
        original = broker.dispatch
        state = {"fail": 0}

        async def dispatch(route, body):
            if route == "/state" and state["fail"]:
                state["fail"] -= 1
                raise AttemptBudgetError("injected transient state failure")
            return await original(route, body)

        broker.dispatch = dispatch  # type: ignore[method-assign]
        try:
            external = asyncio.create_task(asyncio.sleep(30))
            external_diagnostics: dict = {}
            state["fail"] = 1
            watcher = asyncio.create_task(
                watch_parent(endpoint, broker.token, external, external_diagnostics))
            assert await _until(lambda: external_diagnostics.get("watch", {}).get("failures") == 1)
            external.cancel()
            await asyncio.gather(watcher, external, return_exceptions=True)
            assert external.cancelled()
            assert "cancel_source" not in external_diagnostics["watch"]

            task = asyncio.create_task(asyncio.sleep(30))
            diagnostics: dict = {}
            state["fail"] = WATCH_MAX_FAILURES - 1
            watcher = asyncio.create_task(
                watch_parent(endpoint, broker.token, task, diagnostics))
            assert await _until(
                lambda: diagnostics.get("watch", {}).get("failures") == WATCH_MAX_FAILURES - 1)
            assert not task.cancelled() and not task.done()
            state["fail"] = 1
            assert await _until(lambda: task.cancelled() or task.done(), timeout=5)
            await asyncio.gather(watcher, task, return_exceptions=True)
            assert task.cancelled()
            assert diagnostics["watch"]["failures"] == WATCH_MAX_FAILURES
            assert diagnostics["watch"]["stop_seen"] is False
            assert diagnostics["watch"]["cancel_source"] == "watch-unreachable"
            # 失败形态必须可读 (首题"不知道是超时还是别的 httpx 错误"的盲点)。
            assert diagnostics["watch"]["last_failure"].startswith("KeyError")

            stopped_task = asyncio.create_task(asyncio.sleep(30))
            stopped_diagnostics: dict = {}
            broker.stopped = True
            await asyncio.gather(watch_parent(endpoint, broker.token, stopped_task,
                                              stopped_diagnostics), return_exceptions=True)
            await asyncio.gather(stopped_task, return_exceptions=True)
            assert stopped_task.cancelled()
            # 新的 watcher 实例从零起算: total_failures 不跨实例累计。
            assert stopped_diagnostics["watch"] == {"stop_seen": True, "failures": 0,
                                                    "total_failures": 0, "cancel_source": "parent-stop"}
        finally:
            await broker.close()
            gate.budget.release()
    asyncio.run(run())


def test_check_gate_separates_offline_ordering_from_live_outcome():
    """离线要求首次检查是空补丁失败(我们的契约); live 只要求存在通过检查(模型行为自由)。"""
    edited_first = {"code": 0, "result": "passed", "patch_empty": False,
                    "required_passed": 11, "required_total": 11}
    empty_failure = {"code": 1, "result": "failed", "patch_empty": True,
                     "required_passed": 0, "required_total": 11}
    assert check_gate([empty_failure], offline=True) is None
    assert check_gate([empty_failure], offline=False) is not None      # 还没有通过检查
    assert check_gate([], offline=True) is not None
    # live 首题实测形态: 模型先改后检, 唯一一次检查是 11/11 通过 -> 必须放行
    assert check_gate([edited_first], offline=False) is None
    # 生命周期题实测形态: 首次是空补丁失败(p1), 通过检查出现在 p2 的 R3 -> 必须放行
    # (这一条正是审查抓到的 P1: live 判若放在 p1 之后, 这个序列会被误拒)
    assert check_gate([empty_failure, edited_first], offline=False) is None
    assert check_gate([empty_failure, edited_first], offline=True) is None
    # 离线同样的"先改后检"序列必须拒绝(证明检查落在未修改的工作区上)
    assert "empty failing patch" in check_gate([edited_first], offline=True)
    # 部分通过(未达全覆盖)不算达标
    partial = {**edited_first, "required_passed": 9}
    assert check_gate([partial], offline=False) is not None


def test_broker_audit_trail_records_route_decisions(tmp_path):
    """每个路由的决策与原因必须落盘: 首题 live 没有这份轨迹, 根因无法判定。"""
    async def run():
        gate = _gate(tmp_path, httpx.MockTransport(
            lambda request: lifecycle._sse([lifecycle._text_frame(0, "fixture")])))
        audit = tmp_path / "broker-audit.jsonl"
        broker = Broker(gate=gate, check=lambda: (1, {"result": "failed"}),
                        deadline=time.monotonic() + 10, credential="parent-only-secret",
                        audit=audit)
        try:
            code, headers, _body_bytes = await broker.dispatch("/model", _body())
            assert code == 200 and headers["X-Call-Id"]
            await broker.dispatch("/check", b"{}")
            await broker.dispatch("/seal", b"{}")
            with pytest.raises(AttemptBudgetError, match="deadline"):
                await broker.dispatch("/model", _body())
            # 只经真实 HTTP 才会走到 handler 两级拒绝: 这一行是"为什么没成"的唯一落痕。
            endpoint = broker.start()
            # 必须用 async client: 同步 post 会阻塞 loop, 而 Handler 线程正等 loop 跑 dispatch。
            async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
                rejected = await client.post(endpoint + "/model",
                                             headers={"X-PV-Token": "wrong"})
                assert rejected.status_code == 403
                refused = await client.post(endpoint + "/model",
                                            headers={"X-PV-Token": broker.token})
                assert refused.status_code == 503
        finally:
            gate.budget.release()
        raw = audit.read_text(encoding="utf-8")
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
        events = [record["event"] for record in records]
        assert "model-ok" in events and "check-ok" in events
        assert "seal" in events and "stop" in events
        assert "handler-rejected" in events and "handler-refused" in events
        # 首个封口原因只记一次, 后续 stop 不再重复写行 (首因优先)。
        assert events.count("stop") == 1
        refused_record = next(r for r in records if r["event"] == "handler-refused")
        assert refused_record["path"] == "/model" and "detail" in refused_record
        model_ok = next(record for record in records if record["event"] == "model-ok")
        assert model_ok["status"] == 200 and model_ok["call_id"] == headers["X-Call-Id"]
        stop = next(record for record in records if record["event"] == "stop")
        assert stop["reason"] == "child-sealed"
        # 审计只记事实, 不把父进程凭据写进去。
        assert "parent-only-secret" not in raw
    asyncio.run(run())


@pytest.mark.parametrize("failure", [None, "confirm", "seal"])
def test_ambiguous_correlation_seal_is_recorded_in_diagnostics(failure):
    """封口语义不变, 但"为什么封口"必须留痕 (新预订数/终局/错误分类)。"""
    class FakeBudget:
        sealed_reason = None

        def seal(self, reason):
            self.sealed_reason = self.sealed_reason or reason
            if failure == "seal":
                raise ConnectionError("parent unavailable")

    class FakeGate:
        def __init__(self):
            self.observations = {}
            self.network_sealed_reason = None
            self.budget = FakeBudget()

        def seal_network(self, reason):
            self.network_sealed_reason = self.network_sealed_reason or reason

        def confirm(self, call_id, terminal):
            assert failure == "confirm"
            raise ConnectionError("parent unavailable")

    from cicada.core.ports import StreamDone

    gate = FakeGate()
    diagnostics: dict = {}

    async def original(model, request, cancel):
        if failure == "confirm":
            gate.observations["call-1"] = True
        yield StreamDone("stop")

    async def run():
        observed = lifecycle.observe_model_stream(original, gate, diagnostics)
        if failure is None:
            events = [event async for event in observed(None, None, None)]
            assert [event.stop_reason for event in events] == ["stop"]
        else:
            with pytest.raises(ConnectionError, match="parent unavailable"):
                _ = [event async for event in observed(None, None, None)]

    asyncio.run(run())
    network_reason = None if failure == "confirm" else "ambiguous-call-correlation"
    attempt_reason = None if failure == "confirm" else "ambiguous call correlation"
    assert gate.network_sealed_reason == network_reason
    assert gate.budget.sealed_reason == attempt_reason
    expected = {
        "new_correlations": int(failure == "confirm"), "terminal": "stop", "terminal_error": None,
        "completed": True, "network_sealed": network_reason,
        "attempt_sealed": attempt_reason}
    if failure is not None:
        expected["decision_error"] = "ConnectionError"
    assert diagnostics["streams"] == [expected]


@pytest.mark.parametrize("export_error", ["scope", "runtime"])
async def test_batch_run_task_preserves_metering_on_patch_scope_violation_and_exceptions(
    tmp_path, monkeypatch, export_error,
):
    from cicada.core.ports import ModelMetrics, StreamDone
    from tests.support import swebench_batch as batch
    from tests.support import swebench_bridge as bridge

    calibration = tmp_path / "calibration"
    (calibration / "public/qutebrowser").mkdir(parents=True)
    (calibration / "public/qutebrowser/instruction.md").write_text("fix bug", encoding="utf-8")
    (calibration / "private/qutebrowser/tests").mkdir(parents=True)
    (calibration / "private/qutebrowser/tests/config.json").write_text(
        json.dumps({"FAIL_TO_PASS": ["t::f"], "PASS_TO_PASS": ["t::p"]}), encoding="utf-8")
    (calibration / "private/qutebrowser/solution").mkdir(parents=True)
    (calibration / "private/qutebrowser/solution/gold_patch.diff").write_text("", encoding="utf-8")

    monkeypatch.setattr(batch.isolation, "seal_private", lambda p: {})
    monkeypatch.setattr(batch.isolation, "allow_low_write", lambda p: None)
    monkeypatch.setattr(batch.isolation, "isolation_problems", lambda p, prot: [])
    monkeypatch.setattr(batch.preview, "build_workspace",
                        lambda src, commit, dst, *a, **kw: dst.mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(batch.lifecycle, "learned_solution",
                        lambda *a, **kw: {"qutebrowser/a.py": "x = 1\n"})
    monkeypatch.setattr(batch.subprocess, "check_output",
                        lambda *a, **kw: "1\t0\tqutebrowser/a.py\n")

    async def fake_supervise(config, config_path, broker, deadline):
        body = json.dumps({"model": batch.MODEL["model"], "stream": True,
                           "stream_options": {"include_usage": True},
                           "max_tokens": batch.MODEL["max_tokens"],
                           "thinking": {"type": "disabled"}, "messages": []}).encode()
        _, headers, _ = await broker.dispatch("/model", body)
        broker.gate.confirm(headers["X-Call-Id"],
                            StreamDone("stop", metrics=ModelMetrics(100, 10)))
        return {"os_exit_code": 0, "os_exit_confirmed": True, "closed_ok": True,
                "exit_code": 1, "finalization_state": "completed", "timed_out": False,
                "delivery": {"can_deliver": False, "model_stopped": True, "blocking_reasons": []}}

    def broken_export(workspace, task, temp):
        if export_error == "scope":
            raise bridge.PatchScopeError(["tests/tmp_debug.py"], ["qutebrowser/__pycache__/a.pyc"])
        raise RuntimeError("unexpected export failure")

    monkeypatch.setattr(batch, "_supervise_child", fake_supervise)
    monkeypatch.setattr(batch, "export", broken_export)
    monkeypatch.setattr(batch.bridge.ContainerSupervisor, "cleanup_registered", lambda self: [])

    manifest = {"calibration_root": str(calibration), "check_feedback": "required-tests-v2"}
    task = {"key": "qutebrowser", "base_commit": "0" * 40, "image_digest": "img@sha256:0",
            "source_root": "qutebrowser/", "network_mode": "none"}
    run_dir = tmp_path / f"run-{export_error}"
    facts = await batch.run_task(manifest, task, run_dir, offline=True, credential=None,
                                 admission=None, max_calls=24, batch_deadline=time.monotonic() + 30)
    persisted = json.loads((run_dir / "private/result.json").read_text(encoding="utf-8"))
    assert persisted == facts
    assert facts["status"] == "failed"
    assert facts["token_usage_complete"] is True
    assert facts["physical_sends"] == 1
    assert facts["engineering_delivered"] is False
    if export_error == "scope":
        assert facts["failure_type"] == "PatchScopeError"
        assert facts["scope_violation"] == {
            "offending": ["tests/tmp_debug.py"],
            "exempted": ["qutebrowser/__pycache__/a.pyc"],
        }
        assert facts["official_patch_passed"] is False
        assert facts["stop_reason"] is None
        assert facts["sealed_reason"] is None
        assert facts["network_sealed_reason"] is None
    else:
        assert facts["failure_type"] == "RuntimeError"
        assert facts["stop_reason"] == "attempt-exception"
        assert facts["sealed_reason"] == "attempt-exception"
        assert facts["network_sealed_reason"] == "attempt-exception"

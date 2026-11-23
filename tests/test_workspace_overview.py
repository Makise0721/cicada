"""静态工作区画像与投影契约验证: 非 Git 降级、预算口径一致、前缀稳定与恢复零污染."""

from __future__ import annotations

from pathlib import Path

import pytest

from cicada.application import ApplicationConfig, PersistenceConfig, open_application
from cicada.budget import BudgetConfig
from cicada.core.ports import StreamDone, TextDelta
from cicada.persistence.contracts import LaunchIdentity
from cicada.plugins.coding.verification import generate_verification_run_id
from cicada.plugins.coding.verification_contracts import CheckDefinition, VerificationPlan
from cicada.plugins.fake_model import FakeModel, fake_model_plugin
from cicada.prompting import DEFAULT_TOOLS, compose_system_prompt
from cicada.workspace_overview import (
    MAX_OVERVIEW_BYTES,
    OVERVIEW_CLOSE_TAG,
    OVERVIEW_OPEN_TAG,
    append_workspace_overview,
    collect_workspace_overview,
)
from tests.support.plugins import git


def test_collect_workspace_overview_git_and_exclusions(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    root = tmp_path / "repo"
    (root / "src" / "pkg").mkdir(parents=True)
    (root / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (root / "tests").mkdir()
    (root / "tests" / "test_app.py").write_text("pass\n", encoding="utf-8")
    (root / ".venv" / "Scripts").mkdir(parents=True)
    (root / "__pycache__").mkdir()
    (root / f".cicada-mutation-{'a' * 32}").mkdir()
    (root / "README.md").write_text("# hi\n", encoding="utf-8")
    git(root, "init", "-q", "-b", "feature/demo")

    overview = collect_workspace_overview(root)
    assert overview.startswith(OVERVIEW_OPEN_TAG)
    assert overview.endswith(OVERVIEW_CLOSE_TAG)
    assert len(overview.encode("utf-8")) <= MAX_OVERVIEW_BYTES
    assert "initial_git_branch: feature/demo" in overview
    assert "src/" in overview
    assert "app.py" in overview
    assert "README.md" in overview
    assert ".venv" not in overview
    assert "__pycache__" not in overview
    assert ".cicada-mutation-" not in overview


def test_collect_workspace_overview_non_git_and_oversized_bounded(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    for i in range(90):
        (plain / f"file_{i:03d}_{'n' * 40}.txt").write_text("x\n", encoding="utf-8")

    overview = collect_workspace_overview(plain)
    assert overview.startswith(OVERVIEW_OPEN_TAG)
    assert overview.endswith(OVERVIEW_CLOSE_TAG)
    assert "initial_git_branch:" not in overview
    assert "more top-level entries" in overview
    assert len(overview.encode("utf-8")) <= MAX_OVERVIEW_BYTES

    # 缺失目录降级不抛异常
    missing_overview = collect_workspace_overview(tmp_path / "does-not-exist")
    assert missing_overview.startswith(OVERVIEW_OPEN_TAG)
    assert missing_overview.endswith(OVERVIEW_CLOSE_TAG)


async def test_workspace_overview_does_not_break_resume_and_keeps_prefix_stable(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "a.py").write_text("a = 1\n", encoding="utf-8")
    runtime_dir = tmp_path / "state"
    prompt, info = compose_system_prompt(workspace, None, tools=DEFAULT_TOOLS)
    identity = LaunchIdentity(
        provider="fake",
        model="fake",
        base_url=None,
        think=None,
        options={},
        max_request_bytes=None,
        prompt_version=info.version,
        prompt_sha256=info.prompt_sha256,
        instructions_sha256=info.instructions_sha256,
        checks_signature=None,
        sources={"model": "test"},
    )

    model1 = FakeModel([
        [TextDelta("r1"), StreamDone("stop")],
        [TextDelta("r2"), StreamDone("stop")],
    ])
    overview1 = collect_workspace_overview(workspace)
    session1 = await open_application(
        ApplicationConfig(
            workspace=workspace,
            system_prompt=prompt,
            prompt_info=info,
            model_plugin=fake_model_plugin(model1),
            persistence=PersistenceConfig(session_id=None, identity=identity),
            runtime_dir=runtime_dir,
            workspace_overview=overview1,
        )
    )
    try:
        session_id = session1.persistence.session_id
        await session1.execute("first")
        await session1.execute("second")
        assert len(model1.requests) == 2
        # 同进程内每轮逐字节不变 (保护前缀缓存)
        assert model1.requests[0].system_prompt == model1.requests[1].system_prompt
        assert OVERVIEW_OPEN_TAG in model1.requests[0].system_prompt
        assert model1.requests[0].request_context == ""
        assert "a.py" in model1.requests[0].system_prompt
    finally:
        await session1.aclose()

    # 工作区新增文件导致新启动采集的 overview 改变, 但普通恢复 (adopt=False) 仍正常通过
    (workspace / "b.py").write_text("b = 2\n", encoding="utf-8")
    overview2 = collect_workspace_overview(workspace)
    assert overview2 != overview1

    model2 = FakeModel([[TextDelta("resumed"), StreamDone("stop")]])
    session2 = await open_application(
        ApplicationConfig(
            workspace=workspace,
            system_prompt=prompt,
            prompt_info=info,
            model_plugin=fake_model_plugin(model2),
            persistence=PersistenceConfig(session_id=session_id, identity=identity),
            runtime_dir=runtime_dir,
            workspace_overview=overview2,
        )
    )
    try:
        outcome = await session2.execute("third")
        assert outcome.result.stop_reason == "stop"
        assert "b.py" in model2.requests[0].system_prompt
    finally:
        await session2.aclose()


async def test_workspace_overview_coexists_with_run_policy_and_budget_preflight(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "hello.py").write_text("print('hi')\n", encoding="utf-8")
    git(workspace, "init", "-q")
    git(workspace, "add", ".")

    plan = VerificationPlan(
        verification_run_id=generate_verification_run_id(),
        root=workspace,
        checks=(CheckDefinition("c1", "Write-Output ok", 30.0),),
    )
    prompt, info = compose_system_prompt(workspace, None, tools=DEFAULT_TOOLS + ("check",))
    overview = collect_workspace_overview(workspace)
    model = FakeModel([[TextDelta("ok"), StreamDone("stop")]])
    session = await open_application(
        ApplicationConfig(
            workspace=workspace,
            system_prompt=prompt,
            prompt_info=info,
            model_plugin=fake_model_plugin(model),
            plan=plan,
            budget=BudgetConfig(32768, 2048),
            workspace_overview=overview,
        )
    )
    try:
        outcome = await session.execute("check coexistence")
        assert outcome.result.stop_reason == "stop"
        sent = model.requests[0]
        assert OVERVIEW_OPEN_TAG in sent.system_prompt
        assert "<cicada-verification-context" in sent.request_context
        assert OVERVIEW_OPEN_TAG not in sent.request_context
    finally:
        await session.aclose()

    # 预算前预估把 workspace_overview 纳入计量: 足够紧的预算在 begin 前拒绝、零模型调用
    tight_model = FakeModel([[TextDelta("never"), StreamDone("stop")]])
    big_overview = f"{OVERVIEW_OPEN_TAG}\n" + ("x " * 1200) + f"\n{OVERVIEW_CLOSE_TAG}"
    tight_session = await open_application(
        ApplicationConfig(
            workspace=workspace,
            system_prompt="short",
            prompt_info=info,
            model_plugin=fake_model_plugin(tight_model),
            budget=BudgetConfig(1500, 512),
            workspace_overview=big_overview,
        )
    )
    try:
        with pytest.raises(RuntimeError, match="request refused before start"):
            await tight_session.execute("hi")
        assert tight_model.requests == []
    finally:
        await tight_session.aclose()


def test_append_workspace_overview_is_idempotent():
    base = "base prompt"
    ov = f"{OVERVIEW_OPEN_TAG}\nenv\n{OVERVIEW_CLOSE_TAG}"
    once = append_workspace_overview(base, ov)
    assert append_workspace_overview(once, ov) == once
    assert append_workspace_overview(base, "") == base

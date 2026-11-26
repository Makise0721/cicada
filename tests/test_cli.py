"""CLI 配置与接线聚焦测试: num_ctx 解析/互斥/校验时序、启动显示、摘要输出.

经子进程核对 `_run` 接线 (P3 §9: 不能只测 helper). API 路径用 MockTransport，参数与存档错误必须先于模型请求。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from cicada.state_paths import workspace_state_dir

SRC = Path(__file__).resolve().parents[1] / "src"

_NO_UI_DEPENDENCIES = """
import importlib.abc
import sys
class NoUiDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('rich', 'prompt_toolkit'):
            raise ImportError('UI dependency unavailable in CLI probe: ' + fullname)
        return None
sys.meta_path.insert(0, NoUiDependencies())
"""


def _runtime(workspace: Path, *, home: Path | None = None) -> Path:
    user_home = home if home is not None else workspace / "test-user-home"
    return workspace_state_dir(workspace, user_dir=user_home / ".cicada")


def _use_workspace_home(monkeypatch, workspace: Path) -> Path:
    """进程内 main()/cli.main() 的主目录固定在工作区内, 与 _runtime 同一口径。"""
    home = workspace / "test-user-home"
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    return home


# 04: 与应用级测试共享存档身份读取 helper (避免同段 SQL 复制)
from test_persistence_application import _latest_epoch_identity as _latest_epoch_launch


def run_cli(*args: str, home: Path | None = None) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "PYTHONPATH": str(SRC),
        "PYTHONIOENCODING": "utf-8",
    }
    if home is None and "--workspace" in args:
        home = Path(args[args.index("--workspace") + 1]) / "test-user-home"
    if home is not None:
        env["USERPROFILE"] = str(home)
        env["HOME"] = str(home)
    return subprocess.run(
        [sys.executable, "-m", "cicada", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=60,
    )


def test_cost_flags_refuse_missing_profile_and_fake_before_execution(tmp_path):
    result = run_cli('--workspace', str(tmp_path), '--cost-limit-cny', '1', 'task')
    assert result.returncode == 2 and '--cost-profile' in result.stderr
    result = run_cli('--workspace', str(tmp_path), '--script', 'missing.json', '--max-model-calls', '2', 'task')
    assert result.returncode == 2 and 'cost controls' in result.stderr
    assert not (tmp_path / '.cicada').exists()


def test_cli_diagnostic_export_uses_settled_outcome_and_refuses_overwrite(tmp_path):
    script = tmp_path / 'script.json'
    script.write_text(json.dumps([{'text': 'private answer', 'stop': True}]), encoding='utf-8')
    result = run_cli('--workspace', str(tmp_path), '--script', str(script), '--export-report', 'result.json', 'private prompt')
    assert result.returncode == 0
    report = json.loads((tmp_path / 'result.json').read_text(encoding='utf-8'))
    assert report['schema_version'] == 1
    assert report['runtime']['python_version'] == '.'.join(str(part) for part in sys.version_info[:3])
    assert 'cicada_version' in report['runtime']
    assert report['latest_request']['stop_reason'] == 'stop'
    assert report['latest_request']['model_at_request'] == 'fake'
    assert report['latest_request']['change_evidence_failure_kind'] is None
    assert 'private prompt' not in json.dumps(report) and 'private answer' not in json.dumps(report)
    original = (tmp_path / 'result.json').read_bytes()
    result = run_cli('--workspace', str(tmp_path), '--script', str(script), '--export-report', 'result.json', 'second')
    assert result.returncode == 2 and 'already exists' in result.stderr
    assert (tmp_path / 'result.json').read_bytes() == original


def test_cost_profile_and_actual_cli_model_share_persisted_allowance(tmp_path, monkeypatch):
    profile = tmp_path / 'prices.json'
    profile.write_text(json.dumps({'schema_version': 1, 'source': 'https://example.invalid/prices',
        'checked_at': '2026-10-15', 'models': {'deepseek-flash': {
            'input_cny_per_million': '1', 'output_cny_per_million': '1'}}}), encoding='utf-8')
    api = _ApiMock(monkeypatch)
    result = api.run('--workspace', str(tmp_path), '--cost-limit-cny', '2', '--cost-profile', 'prices.json',
                     '--max-model-calls', '1', 'task')
    assert result.returncode == 0 and len(api.requests) == 1
    ledger = json.loads(next((_runtime(tmp_path) / 'cost').glob('*.json')).read_text(encoding='utf-8'))
    assert ledger['calls'] == 1 and ledger['settled_upper_cny'] == '0.01' and ledger['pending_upper_cny'] == '0.00'
    assert ledger['checked_at'] == '2026-10-15' and 'cli-mock-key' not in json.dumps(ledger)
    assert 'example.invalid/prices' in result.stdout


class _ApiMock:
    """通过 MockTransport 运行实际 API 插件，不启动服务。"""

    def __init__(self, monkeypatch):
        import httpx
        from cicada import __main__ as cli
        from cicada.plugins.deepseek import deepseek_plugin
        from test_deepseek_application import response

        self.monkeypatch = monkeypatch
        self.requests = []
        monkeypatch.setenv("DEEPSEEK_API_KEY", "cli-mock-key")

        def handle(request):
            body = json.loads(request.content)
            self.requests.append(body)
            reasoning = "思考" if body["thinking"]["type"] == "enabled" else None
            return httpx.Response(200, content=response(reasoning, "stub answer"))

        monkeypatch.setattr(cli, "deepseek_plugin", lambda config, *, api_key: deepseek_plugin(
            config, api_key=api_key, transport=httpx.MockTransport(handle)))

    def run(self, *args):
        from cicada import __main__ as cli
        from cicada.plugins.user_config import FileUserConfigStore

        out, err = _CaptureStream(), _CaptureStream()
        self.monkeypatch.setattr(cli.sys, "argv", ["cicada", *args])
        self.monkeypatch.setattr(cli.sys, "stdout", out)
        self.monkeypatch.setattr(cli.sys, "stderr", err)
        workspace = Path(args[args.index("--workspace") + 1])
        _use_workspace_home(self.monkeypatch, workspace)
        code = cli.main(user_config_store=FileUserConfigStore(workspace / "test-user"))
        return subprocess.CompletedProcess(args, code, out.value, err.value)


def _script(tmp_path: Path) -> Path:
    script = tmp_path / "script.json"
    script.write_text(json.dumps([{"text": "done", "stop": True}]), encoding="utf-8")
    return script


def test_cli_keeps_runtime_state_outside_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "home"
    script = tmp_path / "write.json"
    script.write_text(json.dumps([
        {"tool_calls": [{"id": "w1", "name": "write", "arguments": {
            "path": "note.txt", "content": "created by fake model"}}]},
        {"text": "done", "stop": True},
    ]), encoding="utf-8")
    result = run_cli("--workspace", str(workspace), "--script", str(script),
                     "--save-session", "create file", home=home)
    assert result.returncode == 0, result.stderr
    assert (workspace / "note.txt").read_text(encoding="utf-8") == "created by fake model"
    assert not (workspace / ".cicada").exists()
    state = _runtime(workspace, home=home)
    assert list((state / "sessions").glob("*.sqlite3"))
    assert (state / "outputs").is_dir()
    assert list((state / "restore" / "points").glob("*.jsonl"))


def test_resume_copies_legacy_session_before_continuing(tmp_path):
    import shutil
    import sqlite3

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    old_home = tmp_path / "old-home"
    home = tmp_path / "home"
    first_script = tmp_path / "first-write.json"
    first_script.write_text(json.dumps([
        {"tool_calls": [{"id": "w1", "name": "write", "arguments": {
            "path": "old.txt", "content": "old"}}]},
        {"text": "done", "stop": True},
    ]), encoding="utf-8")
    script = _script(tmp_path)
    saved = run_cli("--workspace", str(workspace), "--script", str(first_script),
                    "--save-session", "first", home=old_home)
    assert saved.returncode == 0, saved.stderr
    session_id = saved.stdout.split("[session id=")[1].split(" ")[0]
    source_state = _runtime(workspace, home=old_home)
    with sqlite3.connect(source_state / "sessions" / f"{session_id}.sqlite3") as connection:
        row = connection.execute("SELECT identity_json FROM epoch ORDER BY opened_at DESC LIMIT 1").fetchone()
        payload = json.loads(row[0])
        payload["tool_fingerprint"] = "legacy-pre-wave1-fingerprint"
        connection.execute("UPDATE epoch SET identity_json = ? WHERE identity_json = ?",
                           (json.dumps(payload), row[0]))
    current = _runtime(workspace, home=home) / "sessions"
    legacy = workspace / ".cicada" / "sessions"
    legacy.mkdir(parents=True)
    for suffix in (".sqlite3", ".lock"):
        shutil.copy2(source_state / "sessions" / f"{session_id}{suffix}",
                     legacy / f"{session_id}{suffix}")
    shutil.copytree(source_state / "restore", workspace / ".cicada" / "restore")
    old_bytes = (legacy / f"{session_id}.sqlite3").read_bytes()
    listing = run_cli("--workspace", str(workspace), "--list-sessions", home=home)
    assert listing.returncode == 0 and session_id in listing.stdout
    # 工具声明指纹不同的旧档: 普通 --resume 拒绝, 不把旧声明伪装成兼容
    refused = run_cli("--workspace", str(workspace), "--script", str(script),
                      "--resume", session_id, "second", home=home)
    assert refused.returncode == 2
    assert "tool_fingerprint" in refused.stderr
    # 显式 --resume-with-current-config 才采用当前配置继续, 且旧档原字节保持不变
    resumed = run_cli("--workspace", str(workspace), "--script", str(script),
                      "--resume", session_id, "--resume-with-current-config", "second", home=home)
    assert resumed.returncode == 0, resumed.stderr
    assert (current / f"{session_id}.sqlite3").is_file()
    assert list((_runtime(workspace, home=home) / "restore" / "points").glob("*.jsonl"))
    assert (legacy / f"{session_id}.sqlite3").read_bytes() == old_bytes
    adopted = _latest_epoch_launch(workspace, session_id, directory=current)
    assert adopted.launch.sources["resume_config"] == "current"
    listing = run_cli("--workspace", str(workspace), "--list-sessions", home=home)
    assert listing.stdout.count(session_id) == 1


def test_num_ctx_non_integer_rejected(tmp_path):
    proc = run_cli("--workspace", str(tmp_path), "--num-ctx", "abc", "任务")
    assert proc.returncode == 2


def test_num_ctx_non_positive_rejected_before_preflight(tmp_path):
    for value in ("0", "-5"):
        proc = run_cli("--workspace", str(tmp_path), "--provider", "deepseek", "--num-ctx", value, "任务")
        assert proc.returncode == 2, value
        assert "--num-ctx 必须是正整数" in proc.stderr


def test_script_and_num_ctx_are_mutually_exclusive(tmp_path):
    proc = run_cli(
        "--workspace", str(tmp_path), "--script", str(_script(tmp_path)), "--num-ctx", "8192", "任务"
    )
    assert proc.returncode == 2
    assert "互斥" in proc.stderr


def test_real_mode_displays_default_and_cli_num_ctx(tmp_path, monkeypatch):
    mock = _ApiMock(monkeypatch)
    proc = mock.run("--workspace", str(tmp_path), "任务")
    assert proc.returncode == 0, proc.stderr
    assert "context_requested=131072 source=user" in proc.stdout
    proc = mock.run("--workspace", str(tmp_path), "--num-ctx", "65536", "任务")
    assert proc.returncode == 0, proc.stderr
    assert "context_requested=65536 source=cli" in proc.stdout


def test_instructions_file_error_precedes_preflight(tmp_path):
    proc = run_cli(
        "--workspace", str(tmp_path), "--provider", "deepseek",
        "--instructions-file", "missing.md", "任务",
    )
    assert proc.returncode == 2
    assert "invalid instructions file" in proc.stderr


def test_instructions_file_in_real_mode_displayed(tmp_path, monkeypatch):
    (tmp_path / "RULES.md").write_text("先跑测试再汇报。", encoding="utf-8")
    mock = _ApiMock(monkeypatch)
    proc = mock.run("--workspace", str(tmp_path), "--instructions-file", "RULES.md", "任务")
    assert proc.returncode == 0, proc.stderr
    assert "[prompt version=builtin:p4-v4" in proc.stdout
    assert "instructions=" in proc.stdout and "RULES.md" in proc.stdout
    assert "instructions_sha256=" in proc.stdout and "prompt_sha256=" in proc.stdout
    assert "先跑测试再汇报" not in proc.stdout
    assert "先跑测试再汇报" in mock.requests[0]["messages"][0]["content"]


def test_script_mode_uses_builtin_prompt_and_prints_summary(tmp_path):
    (tmp_path / "NOTE.md").write_text("项目约定", encoding="utf-8")
    proc = run_cli(
        "--workspace", str(tmp_path), "--script", str(_script(tmp_path)),
        "--instructions-file", "NOTE.md", "任务",
    )
    assert proc.returncode == 0, proc.stderr
    assert "[prompt version=builtin:p4-v4" in proc.stdout
    assert "instructions=" in proc.stdout
    assert "=== finished: stop" in proc.stdout
    assert "[run_summary run_id=run-1 stop_reason=stop model_calls=1 tools=0 tool_errors=0]" in proc.stdout
    # fake model 无计量: unknown 而非 0
    assert "input_tokens_known=unknown input_reported_calls=0/1" in proc.stdout
    assert "model_time_s=" in proc.stdout and "model_time_s=unknown" not in proc.stdout


# --- project-context-v1 票 01: 根目录指令自动加载 (C1/C2) ---------------------------------


def test_auto_instructions_loaded_explicit_overrides_and_can_disable(tmp_path, monkeypatch):
    """自动选择根目录 AGENTS.md; 显式文件优先; --no-auto-instructions 关闭。"""
    (tmp_path / "AGENTS.md").write_text("仓库约定：自动来源", encoding="utf-8")
    mock = _ApiMock(monkeypatch)
    proc = mock.run("--workspace", str(tmp_path), "任务")
    assert proc.returncode == 0, proc.stderr
    assert "instructions=" in proc.stdout and "AGENTS.md" in proc.stdout
    # 实际指令进系统提示 (原组装链), 零额外读取
    assert "仓库约定：自动来源" in mock.requests[0]["messages"][0]["content"]

    mock2 = _ApiMock(monkeypatch)
    proc = mock2.run("--workspace", str(tmp_path), "--no-auto-instructions", "任务")
    assert proc.returncode == 0, proc.stderr
    assert "instructions=" not in proc.stdout
    assert "仓库约定：自动来源" not in mock2.requests[0]["messages"][0]["content"]

    (tmp_path / "RULES.md").write_text("显式来源优先", encoding="utf-8")
    mock3 = _ApiMock(monkeypatch)
    proc = mock3.run(
        "--workspace", str(tmp_path), "--instructions-file", "RULES.md", "任务"
    )
    assert proc.returncode == 0, proc.stderr
    assert "instructions=" in proc.stdout and "RULES.md" in proc.stdout
    assert "显式来源优先" in mock3.requests[0]["messages"][0]["content"]
    assert "仓库约定：自动来源" not in mock3.requests[0]["messages"][0]["content"]


def test_cli_user_and_project_instructions_and_explicit_replacement(tmp_path):
    home = tmp_path / "home"
    user_dir = home / ".cicada"
    user_dir.mkdir(parents=True)
    (user_dir / "AGENTS.md").write_text("通用规则", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "AGENTS.md").write_text("项目规则", encoding="utf-8")
    script = _script(tmp_path)
    auto = run_cli("--workspace", str(workspace), "--script", str(script), "任务", home=home)
    assert auto.returncode == 0, auto.stderr
    assert "instruction_sources=user:" in auto.stdout
    assert ",project:" in auto.stdout
    explicit = run_cli(
        "--workspace", str(workspace), "--script", str(script),
        "--instructions-file", "AGENTS.md", "任务", home=home,
    )
    assert explicit.returncode == 0, explicit.stderr
    assert "instruction_sources=" not in explicit.stdout
    disabled = run_cli(
        "--workspace", str(workspace), "--script", str(script),
        "--no-auto-instructions", "任务", home=home,
    )
    assert disabled.returncode == 0, disabled.stderr
    assert "instructions=" not in disabled.stdout


def test_auto_instructions_error_precedes_preflight_and_model_request(tmp_path):
    """自动候选不可用 (目录) 与显式旧规则一样先于 preflight/凭据, 退出码 2。"""
    (tmp_path / "AGENTS.md").mkdir()
    proc = run_cli("--workspace", str(tmp_path), "--provider", "deepseek", "任务")
    assert proc.returncode == 2
    assert "invalid instructions file" in proc.stderr
    assert "is a directory" in proc.stderr
    # 关闭自动后同一工作区不报指令错误 (disabled 不查候选, 离线 fake 走完启动)
    proc = run_cli(
        "--workspace", str(tmp_path), "--script", str(_script(tmp_path)),
        "--no-auto-instructions", "任务",
    )
    assert proc.returncode == 0, proc.stderr
    assert "invalid instructions file" not in proc.stderr
    assert "instructions=" not in proc.stdout


def test_resume_instructions_identity_with_auto_source(tmp_path):
    """恢复身份: 自动来源变化拒绝; 关闭自动/采用当前配置/显式同文件可恢复。"""
    work = tmp_path / "ws"
    work.mkdir()
    script = tmp_path / "s.json"
    script.write_text(json.dumps([{"text": "答", "stop": True}]), encoding="utf-8")
    first = run_cli("--workspace", str(work), "--script", str(script),
                    "--save-session", "问")
    assert first.returncode == 0, first.stderr
    session_id = first.stdout.split("[session id=")[1].split(" ")[0]

    # 保存后根目录出现 AGENTS.md: 普通恢复因规则变化拒绝, 点名冲突字段
    (work / "AGENTS.md").write_text("新增的项目规则", encoding="utf-8")
    proc = run_cli("--workspace", str(work), "--script", str(script),
                   "--resume", session_id, "再问")
    assert proc.returncode == 2
    assert "config conflicts" in proc.stderr
    assert "instructions_sha256" in proc.stderr

    # 关闭自动: 身份回到无指令, 可恢复旧无指令会话
    proc = run_cli("--workspace", str(work), "--script", str(script),
                   "--no-auto-instructions", "--resume", session_id, "再问")
    assert proc.returncode == 0, proc.stderr
    assert f"[session id={session_id} mode=resume restored_requests=1]" in proc.stdout

    # 采用当前配置: 显式接受新的自动指令, 记入新启动代次
    proc = run_cli("--workspace", str(work), "--script", str(script),
                   "--resume-with-current-config", "--resume", session_id, "再问")
    assert proc.returncode == 0, proc.stderr
    assert "mode=resume" in proc.stdout

    # 显式文件与保存时同路径同内容: 正常恢复 (自动候选存在也不影响)
    (work / "RULES.md").write_text("显式规则", encoding="utf-8")
    rules_first = run_cli("--workspace", str(work), "--script", str(script),
                          "--instructions-file", "RULES.md", "--save-session", "问")
    assert rules_first.returncode == 0, rules_first.stderr
    rules_id = rules_first.stdout.split("[session id=")[1].split(" ")[0]
    proc = run_cli("--workspace", str(work), "--script", str(script),
                   "--instructions-file", "RULES.md", "--resume", rules_id, "再问")
    assert proc.returncode == 0, proc.stderr
    assert "mode=resume" in proc.stdout


# --- P4 §5 检查模式输入边界: 全部 exit 2 -------------------------------------------------


def test_check_timeout_without_check_command_rejected(tmp_path):
    proc = run_cli(
        "--workspace", str(tmp_path), "--script", str(_script(tmp_path)),
        "--check-timeout", "30", "任务",
    )
    assert proc.returncode == 2
    assert "--check-timeout 只能与 --check-command 一起使用" in proc.stderr


def test_read_only_rejects_check_command(tmp_path):
    proc = run_cli(
        "--workspace", str(tmp_path), "--script", str(_script(tmp_path)),
        "--read-only", "--check-command", "exit 0", "任务",
    )
    assert proc.returncode == 2
    assert "--read-only 不能与 --check-command 组合" in proc.stderr


def test_read_only_hides_write_and_keeps_workspace_unchanged(tmp_path):
    script = tmp_path / "ro-script.json"
    script.write_text(
        json.dumps([
            {"tool_calls": [{"id": "c1", "name": "write",
                             "arguments": {"path": "new.txt", "content": "x"}}]},
            {"text": "没有写入能力", "stop": True},
        ], ensure_ascii=False),
        encoding="utf-8",
    )
    proc = run_cli(
        "--workspace", str(tmp_path), "--script", str(script), "--read-only", "写文件"
    )
    assert proc.returncode == 0, proc.stderr
    assert not (tmp_path / "new.txt").exists()
    assert "read-only mode: tool 'write' is unavailable" in proc.stdout
    assert "[execution_mode=read-only]" in proc.stdout


def test_read_only_rejects_approval_mode(tmp_path):
    proc = run_cli(
        "--workspace", str(tmp_path), "--script", str(_script(tmp_path)),
        "--read-only", "--approval", "任务",
    )
    assert proc.returncode == 2
    assert "--read-only 不能与 --approval 组合" in proc.stderr


def test_approval_mode_denies_shell_in_single_shot(tmp_path):
    script = tmp_path / "approval-script.json"
    script.write_text(
        json.dumps([
            {"tool_calls": [{"id": "c1", "name": "powershell",
                             "arguments": {"command": "New-Item -ItemType File marker.txt"}}]},
            {"text": "无法执行", "stop": True},
        ], ensure_ascii=False),
        encoding="utf-8",
    )
    proc = run_cli(
        "--workspace", str(tmp_path), "--script", str(script), "--approval", "执行命令"
    )
    assert proc.returncode == 0, proc.stderr
    assert not (tmp_path / "marker.txt").exists()
    assert "denied by user" in proc.stdout
    assert "[execution_mode=approval]" in proc.stdout


def test_check_command_count_limit_rejected(tmp_path):
    commands = [part for i in range(9) for part in ("--check-command", f"exit {i}")]
    proc = run_cli("--workspace", str(tmp_path), "--script", str(_script(tmp_path)), *commands, "任务")
    assert proc.returncode == 2
    assert "最多 8 条" in proc.stderr


def test_check_command_empty_rejected(tmp_path):
    proc = run_cli(
        "--workspace", str(tmp_path), "--script", str(_script(tmp_path)),
        "--check-command", "   ", "任务",
    )
    assert proc.returncode == 2
    assert "空命令" in proc.stderr


def test_check_command_byte_limit_rejected(tmp_path):
    oversized = "Write-Output '" + "x" * 4200 + "'"
    proc = run_cli(
        "--workspace", str(tmp_path), "--script", str(_script(tmp_path)),
        "--check-command", oversized, "任务",
    )
    assert proc.returncode == 2
    assert "超过 4096 UTF-8 bytes" in proc.stderr


def test_check_timeout_range_rejected(tmp_path):
    for value in ("0", "-1", "300.5"):
        proc = run_cli(
            "--workspace", str(tmp_path), "--script", str(_script(tmp_path)),
            "--check-command", "exit 0", "--check-timeout", value, "任务",
        )
        assert proc.returncode == 2, value
        assert "--check-timeout 必须在" in proc.stderr


def test_check_mode_small_num_ctx_rejected_before_preflight(tmp_path):
    proc = run_cli(
        "--workspace", str(tmp_path), "--provider", "deepseek",
        "--check-command", "exit 0", "--num-ctx", "8192", "任务",
    )
    assert proc.returncode == 2
    assert "检查模式要求 --num-ctx >= 32768" in proc.stderr


def test_check_mode_real_model_profile_displayed(tmp_path, monkeypatch):
    work = _git_worktree(tmp_path)
    mock = _ApiMock(monkeypatch)
    proc = mock.run("--workspace", str(work), "--check-command", "exit 0", "任务")
    assert proc.returncode == 3, proc.stderr
    assert "[check_mode checks=1 ids=check-1" in proc.stdout
    assert "max_turns=25" in proc.stdout
    assert mock.requests[0]["max_tokens"] == 32768


def test_normal_mode_uses_api_request_profile(tmp_path, monkeypatch):
    mock = _ApiMock(monkeypatch)
    proc = mock.run("--workspace", str(tmp_path), "任务")
    assert proc.returncode == 0, proc.stderr
    assert "[check_mode" not in proc.stdout
    assert mock.requests[0]["max_tokens"] == 32768


# --- T14: --tui 接线 (非 TTY / 缺 UI 依赖 / prompt 语义 / 零 UI 导入) ---------------------------


def test_tui_non_tty_rejected_with_clear_exit(tmp_path):
    # 子进程 stdin/stdout 均为管道: --tui 必须给出明确退出码 2;
    # 无 prompt 时也先于「缺少 prompt」拒绝
    for args in (["--tui", "--workspace", str(tmp_path)],
                 ["--tui", "--workspace", str(tmp_path), "首问"]):
        proc = run_cli(*args)
        assert proc.returncode == 2
        assert "交互式终端" in proc.stderr


def test_single_mode_requires_prompt(tmp_path):
    proc = run_cli("--workspace", str(tmp_path))
    assert proc.returncode == 2
    assert "缺少 prompt" in proc.stderr


def test_tui_missing_ui_dependency_exits_cleanly(tmp_path):
    # 用一个 raise ImportError 的假 prompt_toolkit 模块模拟未安装 UI 可选组
    blocker = tmp_path / "blocker"
    blocker.mkdir()
    (blocker / "prompt_toolkit.py").write_text(
        "raise ImportError('simulated missing prompt_toolkit')", encoding="utf-8"
    )
    home = tmp_path / "test-user-home"
    env = {
        **os.environ,
        "PYTHONPATH": f"{blocker}{os.pathsep}{SRC}",
        "PYTHONIOENCODING": "utf-8",
        "USERPROFILE": str(home),
        "HOME": str(home),
    }
    proc = subprocess.run(
        [sys.executable, "-m", "cicada", "--tui", "--workspace", str(tmp_path), "首问"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=60,
    )
    assert proc.returncode == 2
    assert "TUI 依赖未安装" in proc.stderr
    assert "simulated missing prompt_toolkit" in proc.stderr


def test_plain_mode_has_zero_ui_imports(tmp_path):
    # T14: 缺少 UI 可选依赖时仍可完整运行；httpx 的可选 CLI 可能尝试导入 rich。
    # 运行完整 main() (fake 剧本, 零网络) 而非仅模块导入, 覆盖 _run 共享段。
    script = tmp_path / "script.json"
    script.write_text(json.dumps([{"text": "hi", "stop": True}]), encoding="utf-8")
    code = _NO_UI_DEPENDENCIES + (
        "import sys; "
        f"sys.argv = ['cicada', '--workspace', r'{tmp_path}', '--script', r'{script}', '任务']; "
        "import cicada.__main__ as m; "
        "rc = m.main(); "
        "assert rc == 0, f'exit {rc}'; "
        "assert 'prompt_toolkit' not in sys.modules, 'UI 依赖被普通模式导入'; "
        "assert 'rich' not in sys.modules, 'rich 被普通模式导入'"
    )
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONIOENCODING": "utf-8",
           "USERPROFILE": str(tmp_path / "test-user-home"),
           "HOME": str(tmp_path / "test-user-home")}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


def test_tui_startup_is_quiet_no_prompt_or_config_lines(tmp_path, monkeypatch, capsys):
    """P12: --tui 启动不打印 prompt/config 诊断行 (身份进 /status); 单次模式保持打印。"""
    import asyncio

    import cicada.__main__ as m

    script = tmp_path / "script.json"
    script.write_text(json.dumps([{"text": "答", "stop": True}]), encoding="utf-8")

    class FakeTTY:
        def isatty(self) -> bool:
            return True

        def reconfigure(self, **kwargs) -> None:  # main() 入口的编码设置
            return None

    monkeypatch.setattr(sys, "stdin", FakeTTY())
    monkeypatch.setattr(sys, "stdout", FakeTTY())

    captured: dict = {}

    async def fake_run_tui_session(session, **kwargs):
        # /status 与诊断注入已删除 (2026-10-19): 入口只传 session 与首问
        captured["kwargs"] = dict(kwargs)
        return 0

    monkeypatch.setattr("cicada.ui.run_tui_session", fake_run_tui_session)
    _use_workspace_home(monkeypatch, tmp_path)
    monkeypatch.setattr(
        sys, "argv",
        ["cicada", "--tui", "--workspace", str(tmp_path), "--script", str(script)],
    )
    code = m.main()
    out = capsys.readouterr().out
    assert code == 0
    assert "diagnostics" not in captured["kwargs"], "诊断注入链路已删除"
    assert "prompt version=" not in out, "TUI 启动不打印 prompt 身份行"
    assert "[config model=" not in out, "TUI 启动不打印 config 行"
    assert "[check_mode" not in out


# --- 会话保存恢复 v1 (01): --save-session / --resume 全子进程路径 -----------------------------


def test_save_and_resume_roundtrip_via_separate_processes(tmp_path):
    """A01 的 CLI 级证明: 保存->关闭->新进程恢复->新请求, 旧工具不重放。"""
    work = tmp_path / "ws"
    work.mkdir()
    first_script = tmp_path / "first.json"
    first_script.write_text(json.dumps([
        {"tool_calls": [{"id": "c1", "name": "glob", "arguments": {"pattern": "**/*.py"}}],
         "tool_use": True},
        {"text": "第一轮回答", "stop": True},
    ]), encoding="utf-8")
    second_script = tmp_path / "second.json"
    second_script.write_text(json.dumps([{"text": "恢复后的回答", "stop": True}]), encoding="utf-8")

    first = run_cli("--workspace", str(work), "--script", str(first_script),
                    "--save-session", "第一问")
    assert first.returncode == 0, first.stderr
    assert "[session id=" in first.stdout and "mode=save restored_requests=0" in first.stdout
    assert "[session saved request_id=" in first.stdout and "seq=" in first.stdout
    session_id = first.stdout.split("[session id=")[1].split(" ")[0]
    assert len(session_id) == 36

    second = run_cli("--workspace", str(work), "--script", str(second_script),
                     "--resume", session_id, "第二问")
    assert second.returncode == 0, second.stderr
    assert f"[session id={session_id} mode=resume restored_requests=1]" in second.stdout
    assert "[session saved request_id=" in second.stdout
    # 旧工具只在第一次进程执行: 恢复进程不重放
    assert first.stdout.count(">> glob") == 1
    assert second.stdout.count(">> glob") == 0
    assert "<< glob" in first.stdout and "<< glob" not in second.stdout


def test_resume_unknown_id_reports_not_found_before_preflight(tmp_path):
    proc = run_cli("--workspace", str(tmp_path), "--provider", "deepseek",
                   "--resume", "123e4567-e89b-42d3-a456-426614174000", "任务")
    assert proc.returncode == 2
    assert "session store open failed" in proc.stderr
    assert "no session archive" in proc.stderr


def test_resume_malformed_id_rejected(tmp_path):
    script = _script(tmp_path)
    proc = run_cli("--workspace", str(tmp_path), "--script", str(script),
                   "--resume", "not-a-uuid", "任务")
    assert proc.returncode == 2
    assert "UUIDv4" in proc.stderr


def test_save_session_and_resume_are_mutually_exclusive(tmp_path):
    script = _script(tmp_path)
    proc = run_cli("--workspace", str(tmp_path), "--script", str(script),
                   "--save-session", "--resume", "123e4567-e89b-42d3-a456-426614174000", "任务")
    assert proc.returncode == 2
    assert "互斥" in proc.stderr


def test_resume_with_current_config_requires_resume(tmp_path):
    proc = run_cli("--workspace", str(tmp_path), "--script", str(_script(tmp_path)),
                   "--resume-with-current-config", "任务")
    assert proc.returncode == 2
    assert "--resume-with-current-config 只能与 --resume" in proc.stderr


def test_resume_zero_epoch_archive_reports_missing_identity(tmp_path):
    """零 epoch 存档 (如保存进程在 bootstrap 前崩溃遗留) 恢复时点名拒绝, 不静默退出。"""
    import asyncio

    from cicada.plugins.session_store import open_session_store

    work = tmp_path / "ws"
    work.mkdir()

    async def _seed() -> str:
        store = open_session_store(
            directory=_runtime(work) / "sessions", session_id=None, workspace=work
        )
        session_id = store.session_id
        await store.aclose()
        return session_id

    session_id = asyncio.run(_seed())
    proc = run_cli("--workspace", str(work), "--script", str(_script(tmp_path)),
                   "--resume", session_id, "问")
    assert proc.returncode == 2
    assert "no saved launch identity" in proc.stderr


def test_resume_with_current_config_adopts_check_mode_and_records_epoch(tmp_path):
    """04: 显式采用当前配置恢复——检查模式差异不拒绝, 新 epoch 记录采用与差异."""
    work = _git_worktree(tmp_path)
    script = _script(tmp_path)
    first = run_cli("--workspace", str(work), "--script", str(script), "--save-session", "第一问")
    assert first.returncode == 0, first.stderr
    session_id = first.stdout.split("[session id=")[1].split(" ")[0]

    # 默认恢复时切换检查模式是冲突; 显式采用当前配置则放行并记录
    adopted = run_cli("--workspace", str(work), "--script", str(script),
                      "--resume", session_id, "--resume-with-current-config",
                      "--check-command", "exit 0", "第二问")
    assert adopted.returncode == 3, (adopted.stdout, adopted.stderr)  # 检查模式: stop 但检查未运行
    assert f"[session id={session_id} mode=resume restored_requests=1]" in adopted.stdout
    assert "[session saved request_id=" in adopted.stdout

    stored = _latest_epoch_launch(work, session_id, directory=_runtime(work) / "sessions")
    assert stored.launch.checks_signature is not None, "新 epoch 记录采用的检查模式"
    assert stored.launch.sources.get("resume_config") == "current"
    assert "checks_signature" in stored.launch.sources.get("changed_fields", "")


def test_resume_with_current_config_does_not_lift_view_only(tmp_path):
    """A15: 未证终结活动的恢复不因显式配置覆盖解除; CLI 新 prompt 零执行退出码 3."""
    work = tmp_path / "ws"
    work.mkdir()
    save = run_cli("--workspace", str(work), "--script", str(_script(tmp_path)), "--save-session", "第一问")
    assert save.returncode == 0, save.stderr
    session_id = save.stdout.split("[session id=")[1].split(" ")[0]
    _seed_archive(work, session_id, open_activity=True)
    proc = run_cli("--workspace", str(work), "--script", str(_script(tmp_path)),
                   "--resume", session_id, "--resume-with-current-config", "不应执行的问")
    assert proc.returncode == 3, (proc.stdout, proc.stderr)
    assert "[session view-only:" in proc.stderr
    assert ">> " not in proc.stdout, "view-only 会话零工具执行"
    assert "[session saved" not in proc.stdout


def _git_worktree(tmp_path):
    """检查模式需要 Git 工作树根 (验证基线); 建最小仓库."""
    import subprocess as _sp

    work = tmp_path / "ws"
    work.mkdir()
    _sp.run(["git", "init", "-q"], cwd=work, check=True, capture_output=True)
    (work / "sample.py").write_text("VALUE = 1" + chr(10), encoding="utf-8")
    _sp.run(["git", "add", "."], cwd=work, check=True, capture_output=True)
    _sp.run(["git", "-c", "user.email=t@t", "-c", "user.name=t",
             "commit", "-q", "-m", "baseline"], cwd=work, check=True, capture_output=True)
    return work


def test_save_session_with_check_mode_persists(tmp_path):
    """03: 检查模式 + 持久保存放开 —— 真实子进程保存成功."""
    work = _git_worktree(tmp_path)
    script = _script(tmp_path)
    proc = run_cli("--workspace", str(work), "--script", str(script),
                   "--save-session", "--check-command", "exit 0", "任务")
    # 检查模式语义: 模型 stop 但检查未运行 -> 3; 保存照常完成
    assert proc.returncode == 3, (proc.stdout, proc.stderr)
    assert "[session id=" in proc.stdout
    assert "[session saved request_id=" in proc.stdout


def test_resume_check_mode_same_checks_continues_and_different_conflicts(tmp_path):
    work = _git_worktree(tmp_path)
    script = _script(tmp_path)
    first = run_cli("--workspace", str(work), "--script", str(script),
                    "--save-session", "--check-command", "exit 0", "第一问")
    assert first.returncode == 3, first.stderr
    session_id = first.stdout.split("[session id=")[1].split(" ")[0]

    same = run_cli("--workspace", str(work), "--script", str(script),
                   "--resume", session_id, "--check-command", "exit 0", "第二问")
    assert same.returncode == 3, (same.stdout, same.stderr)
    assert f"[session id={session_id} mode=resume restored_requests=1]" in same.stdout
    assert "[session saved request_id=" in same.stdout

    conflict = run_cli("--workspace", str(work), "--script", str(script),
                       "--resume", session_id, "--check-command", "exit 1", "第三问")
    assert conflict.returncode == 2
    assert "checks_signature" in conflict.stderr


def test_resume_without_id_rejected_outside_tui(tmp_path):
    """05: 无 ID 的 --resume 仅 TUI 可用; 单次模式明确拒绝 (退出码 2)."""
    proc = run_cli("--workspace", str(tmp_path), "--script", str(_script(tmp_path)),
                   "任务", "--resume")
    assert proc.returncode == 2
    assert "仅在 --tui 下可用" in proc.stderr
    # nargs="?" 吃词: 紧随 --resume 的词按 UUIDv4 提前校验, 不延迟到开库
    proc = run_cli("--workspace", str(tmp_path), "--script", str(_script(tmp_path)),
                   "--resume", "任务")
    assert proc.returncode == 2
    assert "UUIDv4" in proc.stderr


def test_resume_config_conflict_names_field(tmp_path, monkeypatch):
    """用自有测试凭据进入恢复校验，配置变化在模型请求前拒绝。

    存档由 fake 会话写入 (provider=fake); 恢复时改用真实模型旗标 ->
    provider 冲突先于网络操作报出，不依赖宿主是否配置凭据。
    """
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-config-conflict-sentinel")
    work = tmp_path / "ws2"
    work.mkdir()
    script = tmp_path / "s.json"
    script.write_text(json.dumps([{"text": "答", "stop": True}]), encoding="utf-8")
    first = run_cli("--workspace", str(work), "--script", str(script),
                    "--save-session", "问")
    assert first.returncode == 0, first.stderr
    session_id = first.stdout.split("[session id=")[1].split(" ")[0]
    proc = run_cli("--workspace", str(work), "--provider", "deepseek",
                   "--resume", session_id, "任务")
    assert proc.returncode == 2
    assert "config conflicts" in proc.stderr
    assert "provider" in proc.stderr


def test_resume_after_workspace_move_rejected(tmp_path):
    """工作区路径变化后不能在新命名空间误恢复旧会话。"""
    import shutil

    work = tmp_path / "ws3"
    work.mkdir()
    script = tmp_path / "s.json"
    script.write_text(json.dumps([{"text": "答", "stop": True}]), encoding="utf-8")
    first = run_cli("--workspace", str(work), "--script", str(script), "--save-session", "问")
    assert first.returncode == 0, first.stderr
    session_id = first.stdout.split("[session id=")[1].split(" ")[0]
    moved = tmp_path / "moved-workspace"
    shutil.move(str(work), str(moved))
    moved_script = moved.parent / "s2.json"
    moved_script.write_text(json.dumps([{"text": "答", "stop": True}]), encoding="utf-8")
    proc = run_cli("--workspace", str(moved), "--script", str(moved_script),
                   "--resume", session_id, "问")
    assert proc.returncode == 2
    assert "session store open failed" in proc.stderr
    assert "no session archive" in proc.stderr


class _CaptureStream:
    """main() 会调用 reconfigure; 捕获文本供断言."""

    def __init__(self) -> None:
        self.value = ""

    def write(self, text: str) -> int:
        self.value += text
        return len(text)

    def flush(self) -> None:
        return None

    def reconfigure(self, **kwargs) -> None:  # main() 入口的编码设置
        return None


def _run_main_with_storage_failure(tmp_path, monkeypatch, method: str):
    """经 in-process main() 钉住「执行期间保存失败退出码 1」的 CLI 接线 (契约 §6)."""
    import cicada.__main__ as m
    from cicada.persistence.contracts import StorageWriteError
    from cicada.plugins.session_store.store import SQLiteSessionStore

    script = tmp_path / "s.json"
    script.write_text(json.dumps([{"text": "答", "stop": True}]), encoding="utf-8")

    async def failing(self, *args, **kwargs):
        # 真实落盘故障类; 裸 PersistenceError 在 02 后按关系冲突分类, 不再锁存
        raise StorageWriteError("disk gone")

    original = getattr(SQLiteSessionStore, method)
    setattr(SQLiteSessionStore, method, failing)
    out, err = _CaptureStream(), _CaptureStream()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    _use_workspace_home(monkeypatch, tmp_path)
    monkeypatch.setattr(
        sys, "argv",
        ["cicada", "--workspace", str(tmp_path), "--script", str(script),
         "--save-session", "任务"],
    )
    try:
        code = m.main()
    finally:
        setattr(SQLiteSessionStore, method, original)
    return code, err.value


def test_close_failure_is_reported_and_keeps_request_result(tmp_path, monkeypatch):
    """评估 M7: runtime 关闭失败不得被单次 CLI 吞成 0; 请求结果仍完整输出."""
    import cicada.__main__ as m
    from cicada.application import open_application as real_open

    report = tmp_path / "report.json"
    collide = False

    async def open_with_broken_stop(config, **kwargs):
        session = await real_open(config, **kwargs)

        async def boom():
            if collide:
                report.write_text("keep", encoding="utf-8")
            raise RuntimeError("runtime stop failed")

        session._app.runtime.stop = boom
        return session

    script = tmp_path / "s.json"
    script.write_text(json.dumps([{"text": "done", "stop": True}]), encoding="utf-8")
    monkeypatch.setattr(m, "open_application", open_with_broken_stop)
    out, err = _CaptureStream(), _CaptureStream()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    _use_workspace_home(monkeypatch, tmp_path)
    monkeypatch.setattr(
        sys, "argv",
        ["cicada", "--workspace", str(tmp_path), "--script", str(script), "任务"],
    )
    code = m.main()
    assert code == 1
    assert "[run_summary" in out.value  # 请求事实先完整输出, 不被关闭失败吞掉
    assert "session close failed" in err.value
    assert "runtime stop failed" in err.value

    # 报告在预检后出现；已有报告和两项错误都应保留。
    collide = True
    sys.argv[1:1] = ["--export-report", report.name]
    monkeypatch.setattr(sys, "stdout", out := _CaptureStream())
    monkeypatch.setattr(sys, "stderr", err := _CaptureStream())
    assert m.main() == 1
    assert "[run_summary" in out.value
    assert "already exists" in err.value and "runtime stop failed" in err.value
    assert report.read_text(encoding="utf-8") == "keep"


def test_save_failure_exits_one(tmp_path, monkeypatch):
    """begin/commit 两处保存故障注入: 执行期间保存失败退出码 1 (契约 §6)."""
    for method, marker in (
        ("begin_request", "session save failed before the request started"),
        ("commit_request", "[session save failed:"),
    ):
        code, err = _run_main_with_storage_failure(tmp_path, monkeypatch, method)
        assert code == 1, err
        assert marker in err


# --- 02: view-only 恢复退出码与中断显示 --------------------------------------------------


def _seed_archive(work: Path, session_id: str, *, open_activity: bool) -> None:
    """向真实 CLI 保存的存档注入 pending intent (+可选未闭合活动), 继承合法身份/指纹."""
    import hashlib
    import sqlite3

    from cicada.persistence.codec import dumps_strict

    db = _runtime(work) / "sessions" / f"{session_id}.sqlite3"
    prompt_payload = dumps_strict({"prompt": "被中断的问"})
    request_id = "11111111-2222-4333-8444-555555555555"
    arguments = {"command": "Start-Sleep -Seconds 30"}
    canonical = dumps_strict(arguments)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    begin_json = dumps_strict({
        "description": canonical[:512], "arguments_digest": digest, "started_at": 1.0,
    })
    connection = sqlite3.connect(str(db))
    epoch = connection.execute(
        "SELECT epoch_id FROM epoch ORDER BY opened_at DESC LIMIT 1"
    ).fetchone()[0]
    generation = connection.execute(
        "SELECT context_generation FROM records ORDER BY seq DESC LIMIT 1"
    ).fetchone()[0]
    seq = connection.execute("SELECT MAX(seq) FROM records").fetchone()[0] + 1
    connection.execute(
        "INSERT INTO records (seq, epoch_id, context_generation, kind, request_id,"
        " created_at, payload_json, payload_sha256) VALUES (?, ?, ?, 'request_begin', ?, 0, ?, NULL)",
        (seq, epoch, generation, request_id, prompt_payload),
    )
    connection.execute(
        "INSERT INTO request_intents (request_id, epoch_id, begin_seq, status)"
        " VALUES (?, ?, ?, 'pending')",
        (request_id, epoch, seq),
    )
    if open_activity:
        connection.execute(
            "INSERT INTO process_activity (activity_id, request_id, tool_name, call_id,"
            " arguments_digest, begin_json, end_json) VALUES ('activity-1', ?, 'powershell',"
            " 'c-pending', ?, ?, NULL)",
            (request_id, digest, begin_json),
        )
    connection.commit()
    connection.close()


def test_resume_view_only_exits_three_without_execution(tmp_path):
    """A15: 未证终结活动的恢复, CLI 新 prompt 零执行并退出码 3."""
    work = tmp_path / "ws"
    work.mkdir()
    save = run_cli("--workspace", str(work), "--script", str(_script(tmp_path)), "--save-session", "第一问")
    assert save.returncode == 0, save.stderr
    session_id = save.stdout.split("[session id=")[1].split(" ")[0]
    _seed_archive(work, session_id, open_activity=True)
    script = _script(tmp_path)
    proc = run_cli("--workspace", str(work), "--script", str(script),
                   "--resume", session_id, "不应执行的问")
    assert proc.returncode == 3, (proc.stdout, proc.stderr)
    assert f"[session id={session_id} mode=resume restored_requests=1]" in proc.stdout
    assert "[session interrupted_requests=1]" in proc.stdout
    assert "[session view-only:" in proc.stderr
    assert "powershell" in proc.stderr
    assert ">> " not in proc.stdout, "view-only 会话零工具执行"
    assert "[session saved" not in proc.stdout


def test_resume_with_pending_intent_prints_interrupted_and_continues(tmp_path):
    """A15: 无未证终结活动的中断可继续; 中断计数进入显示."""
    work = tmp_path / "ws"
    work.mkdir()
    save = run_cli("--workspace", str(work), "--script", str(_script(tmp_path)), "--save-session", "第一问")
    assert save.returncode == 0, save.stderr
    session_id = save.stdout.split("[session id=")[1].split(" ")[0]
    _seed_archive(work, session_id, open_activity=False)
    script = _script(tmp_path)
    proc = run_cli("--workspace", str(work), "--script", str(script),
                   "--resume", session_id, "中断后的新问题")
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "[session interrupted_requests=1]" in proc.stdout
    assert "mode=resume restored_requests=1" in proc.stdout
    assert "[session saved request_id=" in proc.stdout


# --- 04: 默认恢复的配置继承 (A11; API 配置组合 + MockTransport) ------------------------------


def test_real_mode_resume_inherits_omitted_config_and_names_conflicts(tmp_path, monkeypatch):
    mock = _ApiMock(monkeypatch)
    first = mock.run("--workspace", str(tmp_path), "--model", "deepseek-v4-pro", "--think",
                     "--num-ctx", "65536", "--save-session", "第一问")
    assert first.returncode == 0, first.stderr
    session_id = first.stdout.split("[session id=")[1].split(" ")[0]
    for flags, source in (([], "archive"), (["--model", "deepseek-v4-pro", "--think", "--num-ctx", "65536"], "cli")):
        proc = mock.run("--workspace", str(tmp_path), "--resume", session_id, *flags, "续问")
        assert proc.returncode == 0, proc.stderr
        assert f"model=deepseek-v4-pro context_requested=65536 source={source} think=true" in proc.stdout
        assert mock.requests[-1]["model"] == "deepseek-v4-pro"
    count = len(mock.requests)
    proc = mock.run("--workspace", str(tmp_path), "--resume", session_id, "--num-ctx", "98304", "冲突")
    assert proc.returncode == 2 and "config conflicts" in proc.stderr and "options" in proc.stderr
    assert len(mock.requests) == count


def test_resume_unknown_saved_option_key_rejected(tmp_path, monkeypatch):
    import sqlite3

    mock = _ApiMock(monkeypatch)
    first = mock.run("--workspace", str(tmp_path), "--save-session", "问")
    assert first.returncode == 0, first.stderr
    session_id = first.stdout.split("[session id=")[1].split(" ")[0]
    db = _runtime(tmp_path) / "sessions" / f"{session_id}.sqlite3"
    with sqlite3.connect(db) as connection:
        row = connection.execute("SELECT identity_json FROM epoch ORDER BY opened_at DESC, rowid DESC LIMIT 1").fetchone()
        payload = json.loads(row[0])
        payload["options"]["bogus_threads"] = 4
        connection.execute("UPDATE epoch SET identity_json = ? WHERE identity_json = ?", (json.dumps(payload), row[0]))
    count = len(mock.requests)
    proc = mock.run("--workspace", str(tmp_path), "--resume", session_id, "问")
    assert proc.returncode == 2 and "options" in proc.stderr
    assert len(mock.requests) == count


def test_resume_omitted_checks_on_check_mode_archive_rejected(tmp_path):
    """检查定义只存签名: 检查模式存档省略 --check-command 恢复时给出明确指引."""
    work = _git_worktree(tmp_path)
    script = _script(tmp_path)
    first = run_cli("--workspace", str(work), "--script", str(script),
                    "--save-session", "--check-command", "exit 0", "第一问")
    assert first.returncode == 3, first.stderr  # 检查模式: stop 但检查未运行
    session_id = first.stdout.split("[session id=")[1].split(" ")[0]
    proc = run_cli("--workspace", str(work), "--script", str(script),
                   "--resume", session_id, "第二问")
    assert proc.returncode == 2
    assert "--check-command" in proc.stderr
    assert "--resume-with-current-config" in proc.stderr


def test_real_mode_resume_with_current_config_overrides_inheritance(tmp_path, monkeypatch):
    """旧 provider 只读身份保留，显式采用当前 API 配置写入新 epoch。"""
    import sqlite3

    mock = _ApiMock(monkeypatch)
    first = mock.run("--workspace", str(tmp_path), "--num-ctx", "65536", "--save-session", "第一问")
    assert first.returncode == 0, first.stderr
    session_id = first.stdout.split("[session id=")[1].split(" ")[0]
    db = _runtime(tmp_path) / "sessions" / f"{session_id}.sqlite3"
    with sqlite3.connect(db) as connection:
        row = connection.execute("SELECT identity_json FROM epoch ORDER BY opened_at DESC, rowid DESC LIMIT 1").fetchone()
        payload = json.loads(row[0])
        payload["provider"] = "unsupported-provider"
        connection.execute("UPDATE epoch SET identity_json = ? WHERE identity_json = ?", (json.dumps(payload), row[0]))
    count = len(mock.requests)
    rejected = mock.run("--workspace", str(tmp_path), "--resume", session_id, "第二问")
    assert rejected.returncode == 2 and "--resume-with-current-config" in rejected.stderr
    assert len(mock.requests) == count
    adopted = mock.run("--workspace", str(tmp_path), "--resume", session_id, "--resume-with-current-config", "第二问")
    assert adopted.returncode == 0, adopted.stderr
    assert "context_requested=131072 source=user" in adopted.stdout
    stored = _latest_epoch_launch(tmp_path, session_id, directory=_runtime(tmp_path) / "sessions")
    assert stored.launch.provider == "deepseek"
    assert stored.launch.options["num_ctx"] == 131072
    assert stored.launch.sources["resume_config"] == "current"
    assert "provider" in stored.launch.sources["changed_fields"]
    with sqlite3.connect(db) as connection:
        identities = [json.loads(row[0]) for row in connection.execute("SELECT identity_json FROM epoch")]
    assert any(identity["provider"] == "unsupported-provider" for identity in identities)


def test_fake_resume_records_new_script_source_per_epoch(tmp_path):
    """AC5 复核: fake 恢复显式提供后继剧本, 新来源记入新 epoch; 旧剧本不重放、
    剧本内容不参与身份比对 (01 宽进点维持, 来源可追溯)."""
    work = tmp_path / "ws"
    work.mkdir()
    first_script = tmp_path / "first.json"
    first_script.write_text(json.dumps([
        {"tool_calls": [{"id": "c1", "name": "glob", "arguments": {"pattern": "**/*.py"}}],
         "tool_use": True},
        {"text": "第一轮", "stop": True},
    ]), encoding="utf-8")
    second_script = tmp_path / "second.json"
    second_script.write_text(json.dumps([{"text": "恢复后回答", "stop": True}]), encoding="utf-8")

    first = run_cli("--workspace", str(work), "--script", str(first_script),
                    "--save-session", "第一问")
    assert first.returncode == 0, first.stderr
    session_id = first.stdout.split("[session id=")[1].split(" ")[0]

    second = run_cli("--workspace", str(work), "--script", str(second_script),
                     "--resume", session_id, "第二问")
    assert second.returncode == 0, second.stderr
    assert ">> glob" not in second.stdout, "后继剧本只服务新调用, 旧剧本不重放"

    stored = _latest_epoch_launch(work, session_id, directory=_runtime(work) / "sessions")
    assert stored.launch.sources.get("script") == str(second_script), "新剧本来源记入新 epoch"


def test_resume_normal_archive_with_checks_conflicts_on_signature(tmp_path):
    """普通存档 + 显式 --check-command 恢复: checks_signature 冲突点名拒绝 (AC2 组合钉)."""
    work = tmp_path / "ws"
    work.mkdir()
    script = _script(tmp_path)
    first = run_cli("--workspace", str(work), "--script", str(script), "--save-session", "第一问")
    assert first.returncode == 0, first.stderr
    session_id = first.stdout.split("[session id=")[1].split(" ")[0]
    proc = run_cli("--workspace", str(work), "--script", str(script),
                   "--resume", session_id, "--check-command", "exit 0", "第二问")
    assert proc.returncode == 2
    assert "config conflicts" in proc.stderr
    assert "checks_signature" in proc.stderr


# --- 05: --list-sessions 只读分页列表 (A12) ----------------------------------------------------


def test_list_sessions_reports_saved_sessions_and_rejects_execution_flags(tmp_path):
    work = tmp_path / "ws"
    work.mkdir()
    script = _script(tmp_path)
    first = run_cli("--workspace", str(work), "--script", str(script),
                    "--save-session", "修复登录页的问题")
    assert first.returncode == 0, first.stderr
    id_one = first.stdout.split("[session id=")[1].split(" ")[0]

    proc = run_cli("--workspace", str(work), "--list-sessions")
    assert proc.returncode == 0, proc.stderr
    assert "会话列表" in proc.stdout
    assert id_one in proc.stdout and "修复登录页的问题" in proc.stdout
    assert "请求=1" in proc.stdout

    for extra in (["任务"], ["--save-session"], ["--resume", id_one],
                  ["--resume-with-current-config"], ["--tui"]):
        combo = run_cli("--workspace", str(work), "--list-sessions", *extra)
        assert combo.returncode == 2, extra


def test_list_sessions_marks_bad_archive_and_occupied(tmp_path):
    work = tmp_path / "ws"
    work.mkdir()
    script = _script(tmp_path)
    proc = run_cli("--workspace", str(work), "--script", str(script), "--save-session", "问")
    assert proc.returncode == 0, proc.stderr
    session_id = proc.stdout.split("[session id=")[1].split(" ")[0]
    (_runtime(work) / "sessions" / "00000000-1111-4222-8333-444444444444.sqlite3").write_bytes(
        b"not a database"
    )
    # 同进程持有 lease: 子进程列表看到占用标注
    from cicada.plugins.session_store import open_session_store

    holder = open_session_store(directory=_runtime(work) / "sessions",
                                session_id=session_id, workspace=work)
    try:
        listing = run_cli("--workspace", str(work), "--list-sessions")
        assert listing.returncode == 0, listing.stderr
        assert session_id in listing.stdout and "占用" in listing.stdout
        assert "00000000-1111-4222-8333-444444444444" in listing.stdout
        assert "坏档" in listing.stdout, "坏文件是明确错误项, 不是缺失"
    finally:
        import asyncio as _asyncio

        _asyncio.run(holder.aclose())


def test_render_session_page_bounded_and_paged():
    """翻页提示与有界渲染的纯函数单测 (子进程只覆盖扁平列表)."""
    import cicada.__main__ as m
    from cicada.persistence.contracts import SessionPage, SessionSummary

    entries = tuple(
        SessionSummary(
            session_id=f"id-{index}", short_title=f"标题 {index}", created_at=1.0,
            updated_at=100.0 + index, committed_requests=index, interrupted_requests=0,
            occupied=index == 1, unproven_activities=2 if index == 1 else 0,
            untrusted_receipts=0,
        )
        for index in range(2)
    )
    lines = m.render_session_page(SessionPage(directory="d", entries=entries, next_cursor="25"))
    text = "\n".join(lines)
    assert "id-0" in text and "标题 1" in text and "请求=1" in text
    assert "占用" in text and "未证终结活动×2" in text
    assert "--list-cursor 25" in text
    empty = m.render_session_page(SessionPage(directory="d", entries=(), next_cursor=None))
    assert any("暂无会话" in line for line in empty)


def test_render_session_page_query_empty_state_and_cursor_hint():
    """--list-query 只影响空态文案与翻页提示: 无关键词输出与旧文案完全一致."""
    import cicada.__main__ as m
    from cicada.persistence.contracts import SessionPage, SessionSummary

    def render(**kwargs):
        return "\n".join(m.render_session_page(
            SessionPage(directory="d", entries=kwargs.pop("entries", ()),
                        next_cursor=kwargs.pop("next_cursor", None)), **kwargs))

    assert render() == render(query="") == render(query="   "), "空/空白关键词不算查询"
    assert "暂无会话存档" in render()
    no_match = render(query="no-such-keyword-xyz")
    assert "无匹配" in no_match and "暂无会话存档" not in no_match

    entry = SessionSummary(
        session_id="id-1", short_title="标题 1", created_at=1.0, updated_at=2.0,
        committed_requests=1, interrupted_requests=0, occupied=False,
        unproven_activities=0, untrusted_receipts=0,
    )
    assert "--list-query" not in render(entries=(entry,), next_cursor="25")
    hint = render(entries=(entry,), next_cursor="25", query="beta TAG")
    assert "--list-cursor 25" in hint and '--list-query "beta TAG"' in hint


def test_list_query_filters_after_dedupe_and_pages(monkeypatch):
    """关键词过滤落在去重排序之后: 被用户级副本覆盖的旧标题不再命中, 游标基于过滤后集合."""
    import cicada.__main__ as m
    from cicada.persistence.contracts import LIST_SESSIONS_PAGE_SIZE, SessionSummary

    def entry(session_id, user_name, short_title, updated_at):
        return SessionSummary(
            session_id=session_id, short_title=short_title, created_at=1.0,
            updated_at=updated_at, committed_requests=1, interrupted_requests=0,
            occupied=False, unproven_activities=0, untrusted_receipts=0,
            user_name=user_name,
        )

    def listing(current, legacy):
        from types import SimpleNamespace

        monkeypatch.setattr(m, "session_directory", lambda workspace: "current")
        monkeypatch.setattr(m, "legacy_session_directory", lambda workspace: "legacy")
        monkeypatch.setattr(m, "list_sessions", lambda directory, limit: SimpleNamespace(
            entries=current if directory == "current" else legacy))

    listing(
        current=(entry("id-alpha", "AlphaUser", "Fresh Cache", 5.0),
                 entry("id-beta", "BetaUsr", "tAgItem 1", 1.0)),
        legacy=(entry("id-alpha", "LegacyOldName", "StaleLegacy", 9.0),
                entry("id-legacy", None, "beta tag legacy", 2.0)),
    )
    ids = lambda page: [row.session_id for row in page.entries]
    assert ids(m._list_workspace_sessions(Path("."), None, "alpha CACHE")) == ["id-alpha"]
    assert ids(m._list_workspace_sessions(Path("."), None, "CACHE alpha")) == ["id-alpha"]
    assert m._list_workspace_sessions(Path("."), None, "alpha CACHE").entries[0].user_name == "AlphaUser"
    assert ids(m._list_workspace_sessions(Path("."), None, "StaleLegacy")) == []
    assert ids(m._list_workspace_sessions(Path("."), None, "beta TAG")) == ["id-legacy", "id-beta"]
    plain = ids(m._list_workspace_sessions(Path("."), None))
    assert plain == ids(m._list_workspace_sessions(Path("."), None, "")) == [
        "id-alpha", "id-legacy", "id-beta"
    ]

    listing(current=tuple(entry(f"id-{index:02d}", None, f"beta tag {index:02d}", 100.0 + index)
                          for index in range(30)), legacy=())
    first = m._list_workspace_sessions(Path("."), None, "beta tag")
    assert len(first.entries) == LIST_SESSIONS_PAGE_SIZE and first.next_cursor == "25"
    second = m._list_workspace_sessions(Path("."), first.next_cursor, "beta tag")
    assert len(second.entries) == 5 and second.next_cursor is None
    assert [row.session_id for row in first.entries + second.entries] == [
        f"id-{index:02d}" for index in range(29, -1, -1)
    ]


# --- 05: TUI 恢复入口 (按 ID / 选择器 / view-only 退出码) --------------------------------------


class _CaptureTTY:
    """进程内 TUI 驱动: TTY 语义 + 输出捕获 (失败时 stderr 可断言)。"""

    def __init__(self) -> None:
        self.value = ""

    def isatty(self) -> bool:
        return True

    def reconfigure(self, **kwargs) -> None:
        return None

    def write(self, data: str) -> int:
        self.value += data
        return len(data)

    def flush(self) -> None:
        return None


def _run_main(monkeypatch, argv, *, tui_code: int = 0):
    """进程内 main(): TTY 替身 + run_tui_session 替身; 返回 (退出码, stderr 捕获)。"""
    import cicada.__main__ as m

    if "--workspace" in argv:
        _use_workspace_home(monkeypatch, Path(argv[argv.index("--workspace") + 1]))

    async def fake_run_tui_session(session, **kwargs):
        return tui_code

    monkeypatch.setattr("cicada.ui.run_tui_session", fake_run_tui_session)
    err = _CaptureTTY()
    monkeypatch.setattr(sys, "stdin", _CaptureTTY())
    monkeypatch.setattr(sys, "stdout", _CaptureTTY())
    monkeypatch.setattr(sys, "stderr", err)
    monkeypatch.setattr(sys, "argv", ["cicada", *argv])
    return m.main(), err


def test_tui_persistent_save_allowed_and_default(tmp_path, monkeypatch):
    """05: --tui 默认持久; --save-session 允许组合 (不改变行为); 每次启动自动保存新会话."""
    for extra in ([], ["--save-session"]):
        code, err = _run_main(monkeypatch, ["--tui", "--workspace", str(tmp_path),
                                            "--script", str(_script(tmp_path)), *extra])
        assert code == 0, err.value
    archives = list((_runtime(tmp_path) / "sessions").glob("*.sqlite3"))
    assert len(archives) == 2, "两次 TUI 启动各自动保存一个新会话"


def test_tui_resume_by_id_exit_zero(tmp_path, monkeypatch):
    """05: TUI 按 ID 恢复打开; 正常关闭退出码 0。"""
    work = tmp_path / "ws"
    work.mkdir()
    save = run_cli("--workspace", str(work), "--script", str(_script(tmp_path)),
                   "--save-session", "第一问")
    assert save.returncode == 0, save.stderr
    session_id = save.stdout.split("[session id=")[1].split(" ")[0]

    code, err = _run_main(monkeypatch, ["--tui", "--workspace", str(work),
                                        "--script", str(_script(tmp_path)), "--resume", session_id])
    assert code == 0, err.value


def test_tui_resume_selector_cancel_exits_zero(tmp_path, monkeypatch):
    """05: --tui --resume 无 ID 启动选择器; Esc 取消退出码 0; 未打开任何会话。"""
    import cicada.__main__ as m

    async def fake_selector(workspace: Path):
        return None

    monkeypatch.setattr(m, "_launch_session_selector", fake_selector)
    code, err = _run_main(monkeypatch, ["--tui", "--workspace", str(tmp_path),
                                        "--script", str(_script(tmp_path)), "--resume"])
    assert code == 0, err.value


def test_tui_resume_selector_pick_opens_session(tmp_path, monkeypatch):
    """05: 选择器选定 ID 后走共享恢复路径打开该会话。"""
    import cicada.__main__ as m

    work = tmp_path / "ws"
    work.mkdir()
    save = run_cli("--workspace", str(work), "--script", str(_script(tmp_path)),
                   "--save-session", "第一问")
    assert save.returncode == 0, save.stderr
    session_id = save.stdout.split("[session id=")[1].split(" ")[0]

    async def fake_selector(workspace: Path):
        assert (_runtime(workspace) / "sessions").is_dir()
        return session_id

    monkeypatch.setattr(m, "_launch_session_selector", fake_selector)
    code, err = _run_main(monkeypatch, ["--tui", "--workspace", str(work),
                                        "--script", str(_script(tmp_path)), "--resume"])
    assert code == 0, err.value


def test_tui_view_only_restore_exits_three(tmp_path, monkeypatch):
    """05/A15: view-only 恢复的 TUI 可查看; 无新请求关闭后退出码 3。"""
    work = tmp_path / "ws"
    work.mkdir()
    save = run_cli("--workspace", str(work), "--script", str(_script(tmp_path)),
                   "--save-session", "第一问")
    assert save.returncode == 0, save.stderr
    session_id = save.stdout.split("[session id=")[1].split(" ")[0]
    _seed_archive(work, session_id, open_activity=True)

    code, err = _run_main(monkeypatch, ["--tui", "--workspace", str(work),
                                        "--script", str(_script(tmp_path)), "--resume", session_id])
    assert code == 3, err.value


def test_tui_resume_with_initial_prompt_executes_once(tmp_path, monkeypatch):
    """审查 05-M2: 恢复 + 选择后初始 prompt——新请求恰执行一次, 历史不重发."""
    import asyncio

    import cicada.__main__ as m

    work = tmp_path / "ws"
    work.mkdir()
    first_script = tmp_path / "first.json"
    first_script.write_text(json.dumps([{"text": "第一轮回答", "stop": True}]), encoding="utf-8")
    save = run_cli("--workspace", str(work), "--script", str(first_script), "--save-session", "第一问")
    assert save.returncode == 0, save.stderr
    session_id = save.stdout.split("[session id=")[1].split(" ")[0]

    second_script = tmp_path / "second.json"
    second_script.write_text(json.dumps([{"text": "恢复后回答", "stop": True}]), encoding="utf-8")

    captured: dict = {}

    async def fake_run_tui_session(session, *, initial_prompt=None, **kwargs):
        captured["initial_prompt"] = initial_prompt
        model = session._app.runtime.capability("model")
        if initial_prompt:
            await session.execute(initial_prompt)
        captured["requests"] = list(model.requests)
        return 0

    monkeypatch.setattr("cicada.ui.run_tui_session", fake_run_tui_session)
    _use_workspace_home(monkeypatch, work)
    err = _CaptureTTY()
    monkeypatch.setattr(sys, "stdin", _CaptureTTY())
    monkeypatch.setattr(sys, "stdout", _CaptureTTY())
    monkeypatch.setattr(sys, "stderr", err)
    monkeypatch.setattr(
        sys, "argv",
        ["cicada", "--tui", "--workspace", str(work), "--script", str(second_script),
         "--resume", session_id, "恢复后首问"],
    )
    code = m.main()
    assert code == 0, err.value
    assert captured["initial_prompt"] == "恢复后首问"
    assert len(captured["requests"]) == 1, "初始 prompt 只执行一次"
    messages = captured["requests"][0].messages
    assert "第一问" in "".join(getattr(msg, "text", "") for msg in messages), "恢复历史进入请求"
    from cicada.core.messages import UserMessage

    user_texts = [msg.text for msg in messages if isinstance(msg, UserMessage)]
    assert user_texts[-1] == "恢复后首问", "新 prompt 是最后一条用户消息"


def test_list_sessions_no_model_probes_and_no_ui_imports(tmp_path):
    """审查 05-F10: 列表入口零模型探测 (A12) 且零 UI 依赖导入."""
    (_runtime(tmp_path) / "sessions").mkdir(parents=True)
    proc = run_cli("--workspace", str(tmp_path), "--list-sessions")
    assert proc.returncode == 0, proc.stderr

    code = _NO_UI_DEPENDENCIES + (
        "import sys; "
        f"sys.argv = ['cicada', '--workspace', r'{tmp_path}', '--list-sessions']; "
        "import cicada.__main__ as m; "
        "rc = m.main(); "
        "assert rc == 0, f'exit {rc}'; "
        "assert 'prompt_toolkit' not in sys.modules, 'UI 依赖被列表入口导入'; "
        "assert 'rich' not in sys.modules, 'rich 被列表入口导入'"
    )
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONIOENCODING": "utf-8",
           "USERPROFILE": str(tmp_path / "test-user-home"),
           "HOME": str(tmp_path / "test-user-home")}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, encoding="utf-8", env=env, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


def test_resume_error_history_new_request_exits_zero(tmp_path):
    """审查 05-F11: 历史失败不当本进程最后请求——error 结局存档恢复后新请求 rc 0."""
    work = tmp_path / "ws"
    work.mkdir()
    error_script = tmp_path / "error.json"
    error_script.write_text(json.dumps([{"error": "boom"}]), encoding="utf-8")
    first = run_cli("--workspace", str(work), "--script", str(error_script), "--save-session", "第一问")
    assert first.returncode == 1, (first.stdout, first.stderr)  # error 结局
    assert "[session saved request_id=" in first.stdout, "错误结局仍保存真实终结 (A03)"
    session_id = first.stdout.split("[session id=")[1].split(" ")[0]

    second = run_cli("--workspace", str(work), "--script", str(_script(tmp_path)),
                     "--resume", session_id, "第二问")
    assert second.returncode == 0, (second.stdout, second.stderr)
    assert "[session saved request_id=" in second.stdout


def test_list_cursor_without_list_sessions_rejected(tmp_path):
    """审查 05-F6: 游标只属于列表入口; 误用拒绝而非静默执行请求."""
    proc = run_cli("--workspace", str(tmp_path), "--script", str(_script(tmp_path)),
                   "--list-cursor", "3", "任务")
    assert proc.returncode == 2
    assert "--list-cursor 只能与 --list-sessions" in proc.stderr


def test_list_query_without_list_sessions_rejected(tmp_path):
    """--list-query 同样只属于列表入口: 误用在 TUI/请求之前拒绝."""
    for extra in ([], ["--tui"], ["--save-session"], ["任务"]):
        proc = run_cli("--workspace", str(tmp_path), "--script", str(_script(tmp_path)),
                       "--list-query", "alpha", *extra)
        assert proc.returncode == 2, extra
        assert "--list-query 只能与 --list-sessions" in proc.stderr, extra


# --- 01: 预算启用条件的 CLI 叉 (D9/C-F1): API 路径实填预算, fake 默认不装 ---


def test_budget_rejects_oversized_prompt_with_zero_model_post(tmp_path, monkeypatch):
    mock = _ApiMock(monkeypatch)
    proc = mock.run("--workspace", str(tmp_path), "--num-ctx", "4096", "--max-output-tokens", "1024", "任务" * 5000)
    assert proc.returncode == 1, (proc.stdout, proc.stderr)
    assert "context budget exceeded" in proc.stderr
    assert mock.requests == []


def test_cli_fills_budget_from_archive_num_ctx(tmp_path, monkeypatch):
    """预算使用存档有效上下文和输出预留。"""
    import cicada.__main__ as m
    from cicada.application import ApplicationOpenError

    mock = _ApiMock(monkeypatch)
    saved = mock.run("--workspace", str(tmp_path), "--save-session", "--num-ctx", "100000", "保存一轮")
    assert saved.returncode == 0, saved.stderr
    session_id = saved.stdout.split("[session id=")[1].split(" ")[0]
    captured = {}
    async def spy_open(config, *, preflight=None):
        captured["budget"] = config.budget
        raise ApplicationOpenError("captured")
    monkeypatch.setattr(m, "open_application", spy_open)
    proc = mock.run("--workspace", str(tmp_path), "--resume", session_id, "恢复一问")
    assert proc.returncode == 2, proc.stderr
    budget = captured["budget"]
    assert budget is not None
    assert budget.num_ctx == 100000
    assert budget.num_predict == 32768


async def test_cli_export_report_still_writes_on_cancellation_after_clean_close(tmp_path, monkeypatch):
    """请求取消且会话可靠关闭后，--export-report 仍写出诊断报告并保留取消结果。"""
    import asyncio
    from types import SimpleNamespace
    import pytest
    import cicada.__main__ as m
    from test_application import SlowRefreshService
    from tests.support.app import repo

    workspace = repo(tmp_path)
    script = tmp_path / "s.json"
    script.write_text(json.dumps([{"text": "done", "stop": True}]), encoding="utf-8")
    real_open = m.open_application
    entered = asyncio.Event()

    async def open_with_broken_cleanup(config, **kwargs):
        session = await real_open(config, **kwargs)

        class BrokenCleanup(SlowRefreshService):
            async def finalize_current(self, cancel):
                entered.set()
                try:
                    await asyncio.Future()
                finally:
                    raise RuntimeError("injected cli cleanup error")

        session._service = BrokenCleanup(session._service, delay=0.0)
        return session

    monkeypatch.setattr(m, "open_application", open_with_broken_cleanup)
    _use_workspace_home(monkeypatch, tmp_path)
    out, err = _CaptureStream(), _CaptureStream()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    args = SimpleNamespace(
        workspace=str(workspace), script=str(script), provider=None, model=None,
        base_url=None, think=None, reasoning_effort=None, num_ctx=None,
        max_output_tokens=None, max_request_bytes=None, max_turns=None,
        instructions_file=None, no_auto_instructions=True, skills_dir=None,
        no_auto_skills=True, skill=None,
        check_command=["Write-Output ok"], check_timeout=5.0,
        no_restore_capture=False, read_only=False, approval=False, tui=False,
        save_session=False, resume=None, resume_with_current_config=False,
        list_sessions=False, list_cursor=None, cost_limit_cny=None,
        max_model_calls=None, cost_profile=None, export_report="cancel-report.json",
        prompt="取消任务",
    )
    run_task = asyncio.create_task(m._run(args))
    wait_entered = asyncio.create_task(entered.wait())
    done, _ = await asyncio.wait({run_task, wait_entered}, timeout=5, return_when=asyncio.FIRST_COMPLETED)
    if run_task in done:
        wait_entered.cancel()
        raise AssertionError(f"CLI exited before finalization: rc={run_task.result()!r} stderr={err.value!r}")
    assert wait_entered in done
    run_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run_task
    report_path = workspace / "cancel-report.json"
    assert report_path.is_file(), err.value
    report = json.loads(report_path.read_text(encoding="utf-8"))
    (fault,) = report["finalization_cleanup_errors"]
    assert fault["error_type"] == "RuntimeError"
    assert fault["function"] == "finalize_current"
    assert "injected cli cleanup error" not in report_path.read_text(encoding="utf-8")
    assert "[report exported:" in out.value

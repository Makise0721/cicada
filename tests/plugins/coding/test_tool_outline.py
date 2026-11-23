"""outline 工具验证: Python AST、语法错与多语言回退、边界安全、不豁免 read-before-edit 及只读档放行."""

from __future__ import annotations

import jsonschema
import pytest

from cicada.core.cancel import CancelToken
from cicada.core.ports import ToolContext
from cicada.execution_mode import ExecutionModeController, ExecutionModeTool
from cicada.plugins.coding.tool_edit import EditTool
from cicada.plugins.coding.tool_outline import (
    MAX_CONTENT_BYTES,
    MAX_FILE_BYTES,
    OutlineTool,
    outline_plugin,
)
from cicada.plugins.coding.workspace import Workspace


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "sample.py").write_text(
        "class Base:\n"
        "    pass\n\n"
        "class Service(Base):\n"
        "    def start(self, host: str, port: int = 80) -> None:\n"
        "        pass\n\n"
        "    async def fetch(self, url: str) -> bytes:\n"
        "        def helper(x):\n"
        "            return x\n"
        "        return b''\n\n"
        "def top_level(flag: bool = False) -> int:\n"
        "    return 1\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        "# Title\n\n```python\n# not a heading\n```\n\n## Usage\n\n### Details\n",
        encoding="utf-8",
    )
    (root / "src" / "app.ts").write_text(
        "export interface Config {\n  host: string;\n}\n"
        "export class Runner {\n}\n"
        "export const run = async (x: number) => x;\n",
        encoding="utf-8",
    )
    return Workspace.create(root)


async def run(tool, cancel=None, **arguments):
    return await tool.execute(
        dict(arguments), ToolContext(call_id="c1", cancel=cancel or CancelToken())
    )


def test_spec_schema_validation(workspace):
    spec = OutlineTool(workspace).spec
    assert spec.name == "outline"
    assert spec.parameters["required"] == ["path"]
    assert spec.parameters["additionalProperties"] is False
    jsonschema.validate({"path": "src/sample.py"}, spec.parameters)
    jsonschema.validate({"path": "src/sample.py", "max_items": 50}, spec.parameters)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"path": "src/sample.py", "max_items": 0}, spec.parameters)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"path": "src/sample.py", "extra": 1}, spec.parameters)


async def test_python_ast_outline_extracts_hierarchy_and_line_ranges(workspace):
    result = await run(OutlineTool(workspace), path="src/sample.py")
    assert result.is_error is False
    assert result.details["parser"] == "ast"
    assert result.details["path"] == "src/sample.py"
    assert result.details["complete"] is True
    assert "class Base  [L1-L2]" in result.content
    assert "class Service(Base)  [L4-L11]" in result.content
    assert "  def start(self, host: str, port: int=80) -> None  [L5-L6]" in result.content
    assert "  async def fetch(self, url: str) -> bytes  [L8-L11]" in result.content
    assert "    def helper(x)  [L9-L10]" in result.content
    assert "def top_level(flag: bool=False) -> int  [L13-L14]" in result.content


async def test_python_syntax_error_falls_back_to_heuristic(workspace):
    (workspace.root / "src" / "broken.py").write_text(
        "class Broken:\n    def ok(self):\n        return (\n", encoding="utf-8"
    )
    result = await run(OutlineTool(workspace), path="src/broken.py")
    assert result.is_error is False
    assert result.details["parser"] == "heuristic"
    assert "fallback=syntax_error" in result.content
    assert "class Broken:" in result.content
    assert "def ok(self):" in result.content


async def test_markdown_and_typescript_heuristic_outline(workspace):
    md = await run(OutlineTool(workspace), path="README.md")
    assert md.is_error is False
    assert md.details["parser"] == "heuristic"
    assert "# Title  [L1]" in md.content
    assert "## Usage  [L7]" in md.content
    assert "not a heading" not in md.content

    ts = await run(OutlineTool(workspace), path="src/app.ts")
    assert ts.is_error is False
    assert ts.details["parser"] == "heuristic"
    assert "export interface Config" in ts.content
    assert "export class Runner" in ts.content
    assert "export const run" in ts.content


async def test_markdown_adversarial_line_is_linear_and_spaces_in_filename_preserved(workspace):
    import time

    # 审查 P1: 5000 空格对抗行不得触发正则回溯卡死事件循环
    adversarial = "# a" + (" " * 5000) + "!\n## Section ##\n### ###\n#### C# Guide\n"
    (workspace.root / "my  spaced.md").write_text(adversarial, encoding="utf-8")
    started = time.monotonic()
    result = await run(OutlineTool(workspace), path="my  spaced.md")
    elapsed = time.monotonic() - started
    assert elapsed < 0.5
    assert result.is_error is False
    # 审查 P3: 含连续空格的合法文件名在 header 不被折叠
    assert 'file="my  spaced.md"' in result.content
    assert "## Section  [L2]" in result.content
    assert "### ###" not in result.content
    assert "#### C# Guide  [L4]" in result.content


async def test_outline_does_not_register_edit_version_basis(workspace):
    """关键契约: outline 仅用于定位, 不能绕过 edit 的 read-before-edit 要求."""
    outlined = await run(OutlineTool(workspace), path="src/sample.py")
    assert outlined.is_error is False
    edited = await run(
        EditTool(workspace),
        path="src/sample.py",
        edits=[{"old_text": "return 1", "new_text": "return 2"}],
    )
    assert edited.is_error is True
    assert edited.details["mutation"]["reason"] == "read_required"


async def test_outline_allowed_in_read_only_execution_mode(workspace):
    mode = ExecutionModeController("read-only")
    wrapped = ExecutionModeTool(OutlineTool(workspace), mode)
    result = await run(wrapped, path="src/sample.py")
    assert result.is_error is False
    assert result.details["parser"] == "ast"


async def test_outline_rejects_outside_binary_directory_and_oversize(workspace):
    outside = workspace.root.parent / "outside.py"
    outside.write_text("def x(): pass\n", encoding="utf-8")
    (workspace.root / "bin.dat").write_bytes(b"\x00\x01binary")
    (workspace.root / "huge.py").write_bytes(b"x" * (MAX_FILE_BYTES + 1))

    for bad_path in ("../outside.py", "src", "bin.dat", "huge.py", "missing.py"):
        result = await run(OutlineTool(workspace), path=bad_path)
        assert result.is_error is True, bad_path


async def test_outline_limit_and_byte_cap_are_explicit(workspace):
    (workspace.root / "many.py").write_text(
        "".join(f"def func_{i:03d}_{'x' * 50}(alpha, beta):\n    return {i}\n" for i in range(260)),
        encoding="utf-8",
    )
    limited = await run(OutlineTool(workspace), path="many.py", max_items=10)
    assert limited.details["shown"] == 10
    assert limited.details["total_symbols"] == 260
    assert limited.details["truncated"] is True
    assert limited.details["truncation_reason"] == "limit"

    capped = await run(OutlineTool(workspace), path="many.py", max_items=300)
    assert len(capped.content.encode("utf-8")) <= MAX_CONTENT_BYTES
    assert capped.details["truncated"] is True
    assert capped.details["truncation_reason"] == "bytes"
    assert "complete=false" in capped.content


async def test_outline_plugin_bootstraps_and_runs(workspace):
    from cicada.boot import bootstrap
    from cicada.core.ports import StreamDone, ToolCallEvent
    from cicada.plugins.coding.workspace import workspace_plugin
    from cicada.plugins.fake_model import FakeModel, fake_model_plugin

    model = FakeModel(
        [
            [ToolCallEvent("c1", "outline", '{"path": "src/sample.py"}'), StreamDone("tool_use")],
            [StreamDone("stop")],
        ]
    )
    app = await bootstrap(
        [workspace_plugin(workspace.root), outline_plugin(), fake_model_plugin(model)],
        tool_capabilities=("tool.outline",),
    )
    try:
        outcome = await app.agent.run("inspect structure")
        assert outcome.stop_reason == "stop"
        results = [m.result for m in outcome.messages if getattr(m, "result", None) is not None]
        assert len(results) == 1
        assert results[0].name == "outline"
        assert results[0].is_error is False
        assert "class Service(Base)" in results[0].content
    finally:
        await app.aclose()

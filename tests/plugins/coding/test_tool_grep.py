"""grep 工具验证: schema、字面量/大小写/context 语义、有界 content 与 bootstrap 多轮读取."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path

import jsonschema
import pytest

from cicada.core.cancel import CancelToken
from cicada.core.ports import ToolContext
from cicada.plugins.coding.inventory import GitInventory
from cicada.plugins.coding import search
from cicada.plugins.coding.search import MAX_CONTENT_BYTES
from cicada.plugins.coding.tool_grep import GrepTool, grep_plugin
from cicada.plugins.coding.workspace import Workspace
from tests.support.plugins import git


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "alpha.py").write_text(
        "def target_function():\n    return 'needle value'\n\n\nother = 1\n",
        encoding="utf-8",
    )
    (root / "src" / "beta.txt").write_text("NEEDLE upper\n", encoding="utf-8")
    (root / "notes.md").write_text("no hits here\n", encoding="utf-8")
    git(root, "init", "-q")
    git(root, "add", ".")
    return Workspace.create(root)


def tool_for(workspace: Workspace) -> GrepTool:
    return GrepTool(workspace, GitInventory(workspace))


async def run(tool: GrepTool, cancel=None, **arguments):
    return await tool.execute(
        dict(arguments), ToolContext(call_id="c1", cancel=cancel or CancelToken())
    )


def rows_of(result) -> list[dict]:
    return [
        json.loads(line)
        for line in result.content.splitlines()
        if line.startswith("{")
    ]


def test_spec_schema_matches_declared_parameters(workspace):
    spec = tool_for(workspace).spec
    assert spec.name == "grep"
    assert spec.parameters["required"] == ["pattern"]
    assert spec.parameters["additionalProperties"] is False
    assert "maximum" not in spec.parameters["properties"]["context"]
    assert spec.parameters["properties"]["context"]["minimum"] == 0
    assert spec.parameters["properties"]["limit"]["maximum"] == 500
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"pattern": "x", "offset": 1}, spec.parameters)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"pattern": "x", "context": -1}, spec.parameters)
    jsonschema.validate({"pattern": "x"}, spec.parameters)
    jsonschema.validate({"pattern": "x", "context": 40}, spec.parameters)
    jsonschema.validate(
        {"pattern": "x", "path": "src", "include": "**/*.py", "ignore_case": True, "regex": False,
         "context": 6, "limit": 10},
        spec.parameters,
    )


async def test_grep_default_regex_path_and_line(workspace):
    result = await run(tool_for(workspace), pattern="target_function|needle")
    assert result.is_error is False
    assert result.details["shown"] == 2
    rows = rows_of(result)
    assert [row["path"] for row in rows] == ["src/alpha.py", "src/alpha.py"]
    assert all((workspace.root / row["path"]).is_file() for row in rows)
    assert [(row["line"], row["text"]) for row in rows] == [
        (1, "def target_function():"),
        (2, "    return 'needle value'"),
    ]
    # 显式 regex=False 做字面量搜索
    literal = await run(tool_for(workspace), pattern="target_function|needle", regex=False)
    assert literal.is_error is False
    assert literal.details["shown"] == 0


async def test_grep_casefold_and_include(workspace):
    result = await run(
        tool_for(workspace), pattern="needle", include="**/*.txt", ignore_case=True
    )
    rows = rows_of(result)
    assert [Path(row["path"]).name for row in rows] == ["beta.txt"]
    assert rows[0]["text"] == "NEEDLE upper"
    # 同一 pattern 区分大小写时不命中
    strict = await run(tool_for(workspace), pattern="needle", include="**/*.txt")
    assert strict.details["shown"] == 0


async def test_grep_single_file_path_and_context_merge(workspace):
    result = await run(
        tool_for(workspace), pattern="needle", path="src/alpha.py", context=2
    )
    blocks = rows_of(result)
    assert len(blocks) == 1
    assert blocks[0]["lines"] == "1-4"
    assert blocks[0]["text"][1] == ">2:    return 'needle value'"
    assert blocks[0]["text"][3] == " 4:"
    assert result.details["shown"] == 1


async def test_grep_zero_matches_is_not_an_error(workspace):
    result = await run(tool_for(workspace), pattern="absent-token")
    assert result.is_error is False
    assert result.details["shown"] == 0
    assert result.details["complete"] is True
    assert "No matches found" in result.content


async def test_grep_context_clamped_to_max(workspace):
    big = workspace.root / "src" / "many.txt"
    big.write_text("\n".join(f"line-{i}" for i in range(1, 31)) + "\n", encoding="utf-8")
    git(workspace.root, "add", "src/many.txt")

    result = await run(tool_for(workspace), pattern="line-15", path="src/many.txt", context=40)
    assert result.is_error is False
    assert "context=8 context_clamped_from=40" in result.content.splitlines()[0]
    blocks = rows_of(result)
    assert len(blocks) == 1
    assert blocks[0]["lines"] == "7-23"

    workspace.output_dir.mkdir(parents=True, exist_ok=True)
    artifact = workspace.output_dir / "cmd-out.txt"
    artifact.write_text("\n".join(f"out-{i}" for i in range(1, 31)) + "\n", encoding="utf-8")
    art_result = await run(tool_for(workspace), pattern="out-15", path=str(artifact), context=12)
    assert art_result.is_error is False
    assert "context=8 context_clamped_from=12" in art_result.content.splitlines()[0]
    assert rows_of(art_result)[0]["lines"] == "7-23"

    huge = await run(tool_for(workspace), pattern="line-15", path="src/many.txt", context=10**5000)
    assert huge.is_error is False
    assert "context=8 context_clamped_from=>999999" in huge.content.splitlines()[0]

    with pytest.raises(search.SearchError):
        await search.run_grep(
            workspace, GitInventory(workspace), pattern="line-15", raw_path="src/many.txt",
            include="**/*", ignore_case=False, context=True, limit=10, cancel=CancelToken(),
        )
    with pytest.raises(search.SearchError):
        await search.run_grep(
            workspace, GitInventory(workspace), pattern="line-15", raw_path="src/many.txt",
            include="**/*", ignore_case=False, context=-1, limit=10, cancel=CancelToken(),
        )


async def test_grep_truncation_reports_incomplete(workspace):
    (workspace.root / "many.txt").write_text(
        "".join(f"needle {index}\n" for index in range(50)), encoding="utf-8"
    )
    git(workspace.root, "add", "many.txt")
    result = await run(tool_for(workspace), pattern="needle", include="many.txt", limit=5)
    assert result.is_error is False
    assert result.details["shown"] == 5
    assert result.details["truncated"] is True
    assert result.details["complete"] is False
    assert "complete=false" in result.content


async def test_grep_binary_and_encoding_skips_are_disclosed(workspace):
    (workspace.root / "binary.bin").write_bytes(b"\x00needle\x01")
    (workspace.root / "latin.txt").write_bytes(b"needle \xe9\xe8\n")
    git(workspace.root, "add", ".")
    result = await run(tool_for(workspace), pattern="needle")
    assert result.details["skipped"]["non_text"] == 2
    assert "skipped: non_text=2" in result.content


async def test_grep_long_line_is_bounded_and_partial(workspace):
    (workspace.root / "long.txt").write_text(f"needle {'z' * 30000}\n", encoding="utf-8")
    git(workspace.root, "add", "long.txt")
    result = await run(tool_for(workspace), pattern="needle", include="long.txt")
    assert len(result.content.encode("utf-8")) <= MAX_CONTENT_BYTES
    row = rows_of(result)[0]
    assert row["partial_text"] is True
    assert row["line"] == 1
    assert len(row["text"].encode("utf-8")) <= 1024


async def test_grep_many_matches_stay_within_budget(workspace):
    (workspace.root / "many.txt").write_text(
        "".join(f"needle {index} {'q' * 80}\n" for index in range(400)), encoding="utf-8"
    )
    git(workspace.root, "add", "many.txt")
    result = await run(tool_for(workspace), pattern="needle", include="many.txt", limit=500)
    assert len(result.content.encode("utf-8")) <= MAX_CONTENT_BYTES
    assert result.details["truncated"] is True


async def test_grep_long_filenames_keep_footer_and_narrowing_hint(workspace):
    """F08: 大量长文件名时公共 GrepTool 结果不裁断 footer 字段与合法 JSON 行."""
    count, padding = 200, 120
    for index in range(count):
        (workspace.root / f"f{index:03d}-{'x' * padding}.txt").write_text(
            "needle\n", encoding="utf-8"
        )
    git(workspace.root, "add", "-A", ".")
    result = await run(tool_for(workspace), pattern="needle", limit=200)
    content = result.content
    assert len(content.encode("utf-8")) <= MAX_CONTENT_BYTES
    assert result.details["shown"] > 0
    assert result.details["truncated"] is True
    assert result.details["complete"] is False
    lines = content.splitlines()
    assert re.fullmatch(
        r"\[shown=\d+ truncated=true complete=false reason=(bytes|limit)\]", lines[-2]
    )
    assert lines[-1] == "[results truncated; narrow path, include or pattern and query again]"
    for line in lines:
        if line.startswith("{"):
            json.loads(line)  # 整条合法 JSON: 字段与转义不被按字节裁断


@pytest.mark.parametrize(
    "arguments",
    [
        {"pattern": "a\nb"},
        {"pattern": "x" * 1200},
        {"pattern": "(?V0)a", "regex": True},
        {"pattern": "(" * 450 + "a" + ")" * 450, "regex": True},
        {"pattern": "needle", "include": "a**b"},
        {"pattern": "needle", "path": "../../outside"},
        {"pattern": "needle", "path": "missing"},
    ],
)
async def test_grep_errors_are_explicit(workspace, arguments):
    result = await run(tool_for(workspace), **arguments)
    assert result.is_error is True
    assert result.details is None


async def test_grep_then_read_through_bootstrap_multiturn(tmp_path, monkeypatch):
    """最高公开 seam: 真实 Git fixture + bootstrap + FakeModel 多轮 search → read."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    from cicada.boot import bootstrap
    from cicada.core.ports import StreamDone, ToolCallEvent
    from cicada.plugins.coding.inventory import inventory_plugin
    from cicada.plugins.coding.tool_grep import grep_plugin
    from cicada.plugins.coding.tool_read import read_plugin
    from cicada.plugins.coding.workspace import workspace_plugin
    from cicada.plugins.fake_model import FakeModel, fake_model_plugin

    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "alpha.py").write_text(
        "line one\nneedle here\nline three\n", encoding="utf-8"
    )
    git(root, "init", "-q")
    git(root, "add", ".")

    model = FakeModel(
        [
            [
                ToolCallEvent("call_1", "grep", json.dumps(
                    {"pattern": r"^needle\s+here$", "regex": True})),
                StreamDone("tool_use"),
            ],
            [
                ToolCallEvent(
                    "call_2", "read", json.dumps({"path": "src/alpha.py", "offset": 2, "limit": 1})
                ),
                StreamDone("tool_use"),
            ],
            [StreamDone("stop")],
        ]
    )
    app = await bootstrap(
        [
            workspace_plugin(root),
            inventory_plugin(),
            grep_plugin(),
            read_plugin(),
            fake_model_plugin(model),
        ],
        tool_capabilities=("tool.grep", "tool.read"),
    )
    try:
        outcome = await app.agent.run("locate the needle and read it")
        assert outcome.stop_reason == "stop"
        results = [
            message.result
            for message in outcome.messages
            if getattr(message, "result", None) is not None
        ]
        assert [result.name for result in results] == ["grep", "read"]
        grep_row = json.loads(
            next(
                line
                for line in results[0].content.splitlines()
                if line.startswith("{")
            )
        )
        assert grep_row["line"] == 2
        assert grep_row["path"] == "src/alpha.py"
        assert (root / grep_row["path"]).is_file()
        # grep 给出的路径+行号能直接续读同一行
        assert "needle here" in results[1].content
        assert "2\tneedle here" in results[1].content
        assert results[1].is_error is False
    finally:
        await app.aclose()


async def test_regex_matching_respects_the_query_deadline(workspace, monkeypatch):
    """真实匹配必须可中断, 不能等回溯结束后才检查超时并报告错误。"""
    (workspace.root / "slow.txt").write_text("a" * 50000 + "!", encoding="utf-8")
    monkeypatch.setattr(search, "QUERY_TIMEOUT_S", 0.2)
    started = time.monotonic()
    result = await run(tool_for(workspace), pattern="(a+)+$", regex=True, path="slow.txt")
    elapsed = time.monotonic() - started
    assert result.is_error is True
    assert "deadline exceeded" in result.content
    assert result.details is None
    assert elapsed < 1.5


async def test_grep_searches_saved_output_artifact_outside_workspace_and_blocks_escape(tmp_path):
    """允许直接搜索 runtime outputs 目录直属工件 (无需 Git), 但严格禁止越界或扫目录."""
    ws_root = tmp_path / "plain_ws"
    ws_root.mkdir()
    state_dir = tmp_path / "external_state"
    ws = Workspace.create(ws_root, data_dir=state_dir)
    artifact = ws.new_output_file("powershell-output")
    artifact.write_text(
        "line1 ok\nFAILED tests/test_a.py::test_one\nE   AssertionError: boom\nline4 ok\n",
        encoding="utf-8",
    )
    sibling = state_dir / "secret.txt"
    sibling.write_text("FAILED secret\n", encoding="utf-8")
    nested_dir = ws.output_dir / "sub"
    nested_dir.mkdir()
    nested = nested_dir / "nested.txt"
    nested.write_text("FAILED nested\n", encoding="utf-8")

    tool = tool_for(ws)
    ok = await run(tool, pattern="FAILED|AssertionError", path=str(artifact), context=1)
    assert ok.is_error is False
    assert "policy=cicada-output-artifact-v1" in ok.content
    assert ok.details["shown"] == 2
    row = json.loads(next(line for line in ok.content.splitlines() if line.startswith("{")))
    assert row["path"] == str(artifact)
    assert row["lines"] == "1-4"

    # output_dir 本身、兄弟路径、子目录文件均拒绝
    for bad in (str(ws.output_dir), str(sibling), str(nested), str(ws.output_dir / ".." / "secret.txt")):
        denied = await run(tool, pattern="FAILED", path=bad)
        assert denied.is_error is True


async def test_grep_oversized_output_artifact_reports_incomplete_and_guides_read(tmp_path, monkeypatch):
    """超过 4 MiB 上限的输出工件不得假报 complete=true / No matches."""
    ws_root = tmp_path / "plain_ws"
    ws_root.mkdir()
    ws = Workspace.create(ws_root, data_dir=tmp_path / "state")
    artifact = ws.new_output_file("big-output")
    artifact.write_text("x" * 2048, encoding="utf-8")
    monkeypatch.setattr(search, "ARTIFACT_MAX_FILE_BYTES", 512)

    res = await run(tool_for(ws), pattern="x", path=str(artifact))
    assert res.is_error is False
    assert res.details["truncated"] is True
    assert res.details["complete"] is False
    assert res.details["truncation_reason"] == "too_large"
    assert "4 MiB grep limit" in res.content
    assert "use read with offset/limit" in res.content

"""grep 工具: 在 Git 可见清单内做逐行正则 (默认) 或字面量搜索."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cicada.core.messages import ToolResult
from cicada.core.ports import ToolContext, ToolSpec
from cicada.plugins.coding.inventory import GitInventory
from cicada.plugins.coding.search import (
    GREP_DEFAULT_LIMIT,
    GREP_MAX_CONTEXT,
    GREP_MAX_LIMIT,
    SearchError,
    run_grep,
)
from cicada.plugins.coding.workspace import Workspace
from cicada.runtime.plugin import PluginDefinition

if TYPE_CHECKING:
    from cicada.runtime.plugin import PluginContext

TOOL_NAME = "grep"


class GrepTool:
    def __init__(self, workspace: Workspace, inventory: GitInventory) -> None:
        self._workspace = workspace
        self._inventory = inventory

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=TOOL_NAME,
            description=(
                "Search text files in the Git-visible inventory (or a single saved output artifact "
                "file up to 4 MiB in the runtime outputs directory). Matches line-based regular "
                "expressions (regex VERSION1, single-line) by default; pass regex=false for "
                "literal substring matching. Results return workspace-relative POSIX paths "
                "with 1-based line numbers that can be passed directly to read. "
                "include filters by glob: without '/' it matches filenames at any depth "
                "(e.g. '*.py'), with '/' it matches relative to path. "
                "context adds up to 8 surrounding lines; ignore_case uses Unicode casefold. "
                "Output is capped at 24 KiB UTF-8; narrow path, include, or pattern if truncated."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "minLength": 1},
                    "path": {"type": "string", "minLength": 1},
                    "include": {"type": "string", "minLength": 1},
                    "ignore_case": {"type": "boolean"},
                    "regex": {"type": "boolean"},
                    "context": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": GREP_MAX_CONTEXT,
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": GREP_MAX_LIMIT,
                    },
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
        )

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            rendered, skipped = await run_grep(
                self._workspace,
                self._inventory,
                pattern=arguments["pattern"],
                raw_path=arguments.get("path", "."),
                include=arguments.get("include", "**/*"),
                ignore_case=arguments.get("ignore_case", False),
                regex=arguments.get("regex", True),
                context=arguments.get("context", 0),
                limit=arguments.get("limit", GREP_DEFAULT_LIMIT),
                cancel=ctx.cancel,
            )
        except SearchError as exc:
            return ToolResult(
                call_id=ctx.call_id, name=TOOL_NAME, content=str(exc), is_error=True
            )
        return ToolResult(
            call_id=ctx.call_id,
            name=TOOL_NAME,
            content=rendered.content,
            details={
                "shown": rendered.shown,
                "truncated": rendered.truncated,
                "complete": not rendered.truncated,
                "truncation_reason": rendered.reason,
                "skipped": {name: count for name, count in skipped.items() if count},
            },
        )


def grep_plugin() -> PluginDefinition:
    """tool-grep 插件: 依赖 coding.workspace 与 coding.inventory, 提供 tool.grep."""

    def setup(ctx: PluginContext) -> None:
        workspace: Workspace = ctx.require("coding.workspace")
        inventory: GitInventory = ctx.require("coding.inventory")
        ctx.provide("tool.grep", GrepTool(workspace, inventory))

    return PluginDefinition(
        name="tool-grep",
        setup=setup,
        provides=frozenset({"tool.grep"}),
        requires=frozenset({"coding.workspace", "coding.inventory"}),
    )

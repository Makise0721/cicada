"""有界只读 explore 子 Agent 工具: 隔离大范围代码侦察上下文, 保留主会话精简历史.

职责与边界:
- 归属应用编排层 (不进 core/ 或 plugins/), 遵守三层导入边界;
- 子 Agent 仅持有 read(register_read_basis=False) / glob / grep / outline 四个只读工具,
  绝不写文件、不跑命令、不触碰检查回执、不写入主会话 FileAccess 版本登记 (保留 ADR 0010);
- 经 ExploreCoordinator 延迟绑定当前活动模型工厂与计量汇: 共享底层 CostLedger 与 /model 路由,
  子 Agent 每次模型调用通过 namespaced run_id 回流主会话计量与持久化;
- 外层父 Agent 串行派发 explore (不在 CONCURRENT_READ_ONLY_TOOLS 中), 避免并发争抢单在途
  CostLedger/Broker 预留; 子 Agent 内部对 4 个本地只读工具开启并发。
"""

from __future__ import annotations

from collections.abc import Callable
import itertools
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from cicada.core.agent import Agent
from cicada.core.events import Event, ModelCallCompleted
from cicada.core.messages import AssistantMessage, ToolResult, ToolResultMessage
from cicada.core.ports import ModelPort, Tool, ToolContext, ToolSpec
from cicada.plugins.coding.inventory import GitInventory
from cicada.plugins.coding.tool_glob import GlobTool
from cicada.plugins.coding.tool_grep import GrepTool
from cicada.plugins.coding.tool_outline import OutlineTool
from cicada.plugins.coding.tool_read import ReadTool
from cicada.plugins.coding.workspace import PathNotAllowedError, Workspace
from cicada.runtime.plugin import PluginDefinition

if TYPE_CHECKING:
    from cicada.runtime.plugin import PluginContext

TOOL_NAME = "explore"
EXPLORE_MAX_TURNS = 8
EXPLORE_MAX_OUTPUT_BYTES = 16 * 1024
_TRUNCATED_NOTE = "[explore output truncated at 16 KiB]"
_EXPLORE_CONCURRENT_TOOLS = frozenset({"read", "glob", "grep", "outline"})

_EXPLORE_SYSTEM_PROMPT = (
    "You are Cicada's read-only codebase exploration subagent.\n"
    "Your job is to answer the parent agent's question about the repository accurately and concisely, "
    "citing exact workspace-relative file paths and 1-based line numbers.\n\n"
    "Rules:\n"
    "- You have only read-only tools (outline, glob, grep, read); you cannot edit files or run commands.\n"
    "- Batch independent read-only tool calls in the same turn to finish in as few turns as possible "
    "(you have a strict 8-turn budget).\n"
    "- Use glob/grep/outline to narrow down targets before calling read with offset/limit.\n"
    "- Report only what you directly observed in files; never guess or invent paths, symbols, or line numbers.\n"
    "- Keep your final answer structured, dense, and directly actionable (key files, symbols, line ranges, "
    "and control/data flow relevant to the question).\n"
)


class ExploreCoordinator:
    """bootstrap 前创建; _model_policy 绑定当前模型工厂, 会话构造后绑定计量汇."""

    def __init__(self) -> None:
        self._model_factory: Callable[[], ModelPort] | None = None
        self._metrics_sink: Callable[[ModelCallCompleted], None] | None = None

    def bind_model_factory(self, factory: Callable[[], ModelPort]) -> None:
        self._model_factory = factory

    def bind_metrics_sink(self, sink: Callable[[ModelCallCompleted], None]) -> None:
        self._metrics_sink = sink

    def make_model(self) -> ModelPort | None:
        return self._model_factory() if self._model_factory is not None else None

    def record_model_call(self, event: ModelCallCompleted) -> None:
        if self._metrics_sink is not None:
            self._metrics_sink(event)


def _clip_utf8(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False
    return encoded[:max_bytes].decode("utf-8", errors="ignore"), True


def _extract_body(messages: tuple[object, ...]) -> tuple[str, int]:
    """提取子 Agent 最终可见回答与工具调用总数."""
    last_text = ""
    tool_calls = 0
    for message in messages:
        if isinstance(message, AssistantMessage):
            tool_calls += len(message.tool_calls)
            if message.text.strip():
                last_text = message.text.strip()
    return last_text, tool_calls


def _fallback_summary(messages: tuple[object, ...]) -> str:
    """子 Agent 耗尽轮次且未留下总结文本时, 汇总已执行的只读工具轨迹供父 Agent 续查."""
    steps: list[str] = []
    for message in messages:
        if isinstance(message, ToolResultMessage):
            first_line = (message.result.content or "").splitlines()[0] if message.result.content else ""
            steps.append(f"- {message.result.name}: {first_line[:140]}")
    if not steps:
        return "Exploration produced no summary text."
    return "Exploration did not produce a final summary; observed tool outputs:\n" + "\n".join(steps[:20])


def _assemble_output(header: str, body: str) -> tuple[str, bool]:
    full = f"{header}\n{body}" if body else header
    if len(full.encode("utf-8")) <= EXPLORE_MAX_OUTPUT_BYTES:
        return full, False
    overhead = len(header.encode("utf-8")) + 1 + 1 + len(_TRUNCATED_NOTE.encode("utf-8"))
    budget = max(0, EXPLORE_MAX_OUTPUT_BYTES - overhead)
    clipped_body, _ = _clip_utf8(body, budget)
    parts = [header]
    if clipped_body:
        parts.append(clipped_body)
    parts.append(_TRUNCATED_NOTE)
    return "\n".join(parts), True


class ExploreTool:
    def __init__(
        self,
        workspace: Workspace,
        inventory: GitInventory,
        coordinator: ExploreCoordinator,
        *,
        max_turns: int = EXPLORE_MAX_TURNS,
    ) -> None:
        self._workspace = workspace
        self._inventory = inventory
        self._coordinator = coordinator
        self._max_turns = max_turns
        self._run_seq = itertools.count(1)

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=TOOL_NAME,
            description=(
                "Run a bounded read-only subagent (up to 8 turns; read, glob, grep, outline only) "
                "to explore unfamiliar parts of the codebase and return a concise summary with "
                "workspace-relative paths and line numbers without bloating the main context. "
                "Use ONLY for broad multi-file reconnaissance when you do not yet know which files "
                "are relevant; when you already know the target file or symbol, call outline, glob, "
                "grep, or read directly. Does not register read versions for edit."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "minLength": 1},
                    "path": {"type": "string", "minLength": 1},
                },
                "required": ["question"],
                "additionalProperties": False,
            },
        )

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if ctx.cancel.cancelled:
            return ToolResult(
                call_id=ctx.call_id, name=TOOL_NAME, content="cancelled before execution", is_error=True
            )
        model = self._coordinator.make_model()
        if model is None:
            return ToolResult(
                call_id=ctx.call_id,
                name=TOOL_NAME,
                content="explore is unavailable: model is not bound",
                is_error=True,
            )

        question = arguments["question"].strip()
        if not question:
            return ToolResult(
                call_id=ctx.call_id, name=TOOL_NAME, content="question must not be blank", is_error=True
            )

        scope_prefix = ""
        raw_path = arguments.get("path")
        if raw_path is not None:
            try:
                target = self._workspace.resolve_within_root(raw_path)
                exists = target.exists()
            except (PathNotAllowedError, ValueError, OSError) as exc:
                return ToolResult(call_id=ctx.call_id, name=TOOL_NAME, content=str(exc), is_error=True)
            if not exists:
                return ToolResult(
                    call_id=ctx.call_id, name=TOOL_NAME, content=f"path does not exist: {target}", is_error=True
                )
            rel_parts = target.parts[len(self._workspace.root.parts):]
            rel_display = PurePosixPath(*rel_parts).as_posix() if rel_parts else "."
            scope_prefix = f"Scope hint: start exploring under `{rel_display}` first, expanding only if needed.\n\n"

        child_tools: dict[str, Tool] = {
            "read": ReadTool(self._workspace, register_read_basis=False),
            "glob": GlobTool(self._workspace, self._inventory),
            "grep": GrepTool(self._workspace, self._inventory),
            "outline": OutlineTool(self._workspace),
        }
        child_agent = Agent(
            model=model,
            tools=child_tools,
            max_turns=self._max_turns,
            system_prompt=_EXPLORE_SYSTEM_PROMPT,
            concurrent_tools=_EXPLORE_CONCURRENT_TOOLS,
        )

        namespaced_run_id = f"explore:{next(self._run_seq)}:{ctx.call_id}"

        def forward_metrics(event: Event) -> None:
            if isinstance(event, ModelCallCompleted):
                self._coordinator.record_model_call(
                    ModelCallCompleted(
                        run_id=namespaced_run_id,
                        turn_index=event.turn_index,
                        stop_reason=event.stop_reason,
                        metrics=event.metrics,
                        elapsed_s=event.elapsed_s,
                    )
                )

        child_agent.subscribe(forward_metrics)
        child_prompt = f"{scope_prefix}Question:\n{question}"
        child_result = await child_agent.run(child_prompt, cancel=ctx.cancel)

        turns = len(child_result.model_calls)
        body, tool_calls = _extract_body(child_result.messages)

        if child_result.stop_reason == "aborted" or ctx.cancel.cancelled:
            return ToolResult(
                call_id=ctx.call_id,
                name=TOOL_NAME,
                content="cancelled during execution",
                is_error=True,
                details={
                    "turns": turns,
                    "tool_calls": tool_calls,
                    "stop_reason": "aborted",
                    "truncated": False,
                },
            )

        hit_max_turns = (
            child_result.stop_reason == "error"
            and (child_result.error or "").startswith("max turns")
        )
        effective_stop = "max_turns" if hit_max_turns else child_result.stop_reason
        header = (
            f"[explore turns={turns}/{self._max_turns} "
            f"stop_reason={effective_stop} tool_calls={tool_calls}]"
        )

        if hit_max_turns:
            if body:
                body = f"{body}\n\n[explore reached max turns ({self._max_turns}); summary may be incomplete]"
                is_error = False
            else:
                body = _fallback_summary(child_result.messages)
                is_error = True
        elif child_result.stop_reason == "error":
            detail = child_result.error or "unknown error"
            body = f"explore failed: {detail}" + (f"\n\nPartial findings:\n{body}" if body else "")
            is_error = True
        else:
            if not body:
                body = _fallback_summary(child_result.messages)
            is_error = False

        content, truncated = _assemble_output(header, body)
        return ToolResult(
            call_id=ctx.call_id,
            name=TOOL_NAME,
            content=content,
            is_error=is_error,
            details={
                "turns": turns,
                "tool_calls": tool_calls,
                "stop_reason": effective_stop,
                "truncated": truncated,
            },
        )


def explore_plugin(coordinator: ExploreCoordinator) -> PluginDefinition:
    """tool-explore 插件: 依赖 coding.workspace 与 coding.inventory, 提供 tool.explore."""

    def setup(ctx: PluginContext) -> None:
        workspace: Workspace = ctx.require("coding.workspace")
        inventory: GitInventory = ctx.require("coding.inventory")
        ctx.provide("tool.explore", ExploreTool(workspace, inventory, coordinator))

    return PluginDefinition(
        name="tool-explore",
        setup=setup,
        provides=frozenset({"tool.explore"}),
        requires=frozenset({"coding.workspace", "coding.inventory"}),
    )

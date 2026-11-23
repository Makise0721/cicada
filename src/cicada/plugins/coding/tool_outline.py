"""outline 工具: 零依赖只读代码结构大纲 (Python AST + 多语言启发式回退).

只返回符号层级、精简签名与精确行号范围, 供后续 read(path, offset, limit) 精准定位;
绝不调用 FileAccess.remember_read, 保持 read-before-edit 版本前置边界不变.
"""

from __future__ import annotations

import ast
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from cicada.core.messages import ToolResult
from cicada.core.ports import ToolContext, ToolSpec
from cicada.plugins.coding.workspace import PathNotAllowedError, Workspace
from cicada.runtime.plugin import PluginDefinition

if TYPE_CHECKING:
    from cicada.runtime.plugin import PluginContext

TOOL_NAME = "outline"
MAX_FILE_BYTES = 1024 * 1024  # 与 search 同口径的只读单文件硬上限 (1 MiB)
MAX_CONTENT_BYTES = 16 * 1024
OUTLINE_DEFAULT_ITEMS = 120
OUTLINE_MAX_ITEMS = 300
_MAX_AST_DEPTH = 3
_MAX_SIG_CHARS = 80
_MAX_BASE_CHARS = 60
_MAX_HEURISTIC_LINE_CHARS = 120

_BINARY_MAGIC = (
    b"\x89PNG",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"%PDF",
    b"PK\x03\x04",
    b"RIFF",
)

_PYTHON_SUFFIXES = frozenset({".py", ".pyi"})
_MARKDOWN_SUFFIXES = frozenset({".md", ".markdown"})
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_MD_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+)$")
_CODE_SYMBOL_RE = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?:export\s+(?:default\s+)?)?"
    r"(?:public\s+|private\s+|protected\s+|internal\s+|pub(?:\([^)]*\))?\s+)?"
    r"(?:static\s+|abstract\s+|final\s+|declare\s+)?"
    r"(?:async\s+)?"
    r"(?P<kw>class|def|function|interface|type|struct|enum|trait|impl|fn|func|namespace|module)\s+"
    r"(?P<rest>\S.*)$"
)
_JS_CONST_FN_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?:export\s+)?(?:const|let|var)\s+"
    r"(?P<name>[A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>"
)
_NO_SYMBOLS_TEXT = "No structural symbols found; use read to inspect the file."


@dataclass(frozen=True)
class OutlineItem:
    depth: int
    label: str
    start_line: int
    end_line: int | None = None

    def format(self) -> str:
        indent = "  " * self.depth
        span = (
            f"L{self.start_line}-L{self.end_line}"
            if self.end_line is not None and self.end_line >= self.start_line
            else f"L{self.start_line}"
        )
        return f"{indent}{self.label}  [{span}]"


def _clip_inline(text: str, limit: int) -> str:
    single = " ".join(text.split())
    if len(single) <= limit:
        return single
    return single[: max(1, limit - 1)].rstrip() + "…"


def _clip_utf8_bytes(text: str, limit: int) -> str:
    """按 UTF-8 字节上限安全裁剪且保留内部空格 (不扭曲含连续空格的文件路径)."""
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text
    suffix = "…".encode("utf-8")
    head = encoded[: max(0, limit - len(suffix))].decode("utf-8", errors="ignore")
    return head + "…"


def _format_function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    try:
        args_text = ast.unparse(node.args)
    except Exception:
        args_text = "..."
    sig = f"({args_text})"
    if node.returns is not None:
        try:
            sig += f" -> {ast.unparse(node.returns)}"
        except Exception:
            pass
    return _clip_inline(sig, _MAX_SIG_CHARS)


def _format_class_bases(node: ast.ClassDef) -> str:
    if not node.bases:
        return ""
    parts: list[str] = []
    for base in node.bases:
        try:
            parts.append(ast.unparse(base))
        except Exception:
            parts.append("...")
    return f"({_clip_inline(', '.join(parts), _MAX_BASE_CHARS)})"


def _extract_python_ast(text: str) -> list[OutlineItem]:
    tree = ast.parse(text)
    items: list[OutlineItem] = []

    def visit(body: list[ast.stmt], depth: int) -> None:
        if depth > _MAX_AST_DEPTH:
            return
        for node in body:
            if isinstance(node, ast.ClassDef):
                end_line = getattr(node, "end_lineno", None)
                label = f"class {node.name}{_format_class_bases(node)}"
                items.append(OutlineItem(depth, label, node.lineno, end_line))
                visit(node.body, depth + 1)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                end_line = getattr(node, "end_lineno", None)
                label = f"{prefix} {node.name}{_format_function_signature(node)}"
                items.append(OutlineItem(depth, label, node.lineno, end_line))
                # 仅在顶层函数或方法内再看一层嵌套定义, 避免深层闭包刷屏
                if depth < _MAX_AST_DEPTH:
                    visit(node.body, depth + 1)

    visit(tree.body, 0)
    return items


def _extract_markdown(lines: list[str]) -> list[OutlineItem]:
    items: list[OutlineItem] = []
    in_fence: str | None = None
    for number, line in enumerate(lines, 1):
        fence = _FENCE_RE.match(line)
        if fence:
            marker = fence.group(1)[0]
            if in_fence is None:
                in_fence = marker
            elif in_fence == marker:
                in_fence = None
            continue
        if in_fence is not None:
            continue
        matched = _MD_HEADING_RE.match(line)
        if matched:
            level = len(matched.group(1))
            raw_title = matched.group(2).rstrip(" \t")
            stripped_hashes = raw_title.rstrip("#")
            # ATX 关闭 `#` 仅在整段为 `#` 或其前有空白时剥离 (线性时间, 无正则回溯)
            if not stripped_hashes:
                continue
            if len(stripped_hashes) < len(raw_title) and stripped_hashes[-1] in (" ", "\t"):
                raw_title = stripped_hashes.rstrip(" \t")
            if not raw_title:
                continue
            title = _clip_inline(raw_title, _MAX_HEURISTIC_LINE_CHARS)
            items.append(OutlineItem(level - 1, f"{matched.group(1)} {title}", number))
    return items


def _extract_heuristic(lines: list[str]) -> list[OutlineItem]:
    items: list[OutlineItem] = []
    for number, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "//", "/*", "*", "--")):
            continue
        matched = _CODE_SYMBOL_RE.match(line)
        if matched:
            indent_cols = len(matched.group("indent").expandtabs(4))
            if indent_cols > 12:
                continue
            depth = min(indent_cols // 4, _MAX_AST_DEPTH)
            items.append(
                OutlineItem(depth, _clip_inline(stripped, _MAX_HEURISTIC_LINE_CHARS), number)
            )
            continue
        arrow = _JS_CONST_FN_RE.match(line)
        if arrow:
            indent_cols = len(arrow.group("indent").expandtabs(4))
            if indent_cols > 8:
                continue
            depth = min(indent_cols // 4, _MAX_AST_DEPTH)
            items.append(
                OutlineItem(depth, _clip_inline(stripped, _MAX_HEURISTIC_LINE_CHARS), number)
            )
    return items


def _render_outline(
    *,
    header: str,
    lines: list[str],
    total_symbols: int,
    truncated_by_limit: bool,
) -> tuple[str, int, bool, str | None]:
    def make_footer(shown: int, truncated: bool, reason: str | None) -> str:
        tail = (
            f"[shown={shown} total_symbols={total_symbols} "
            f"truncated={str(truncated).lower()} complete={str(not truncated).lower()}"
        )
        if truncated and reason:
            tail += f" reason={reason}"
        return tail + "]"

    if not lines:
        footer = make_footer(0, False, None)
        content = "\n".join([header, _NO_SYMBOLS_TEXT, footer])
        if len(content.encode("utf-8")) > MAX_CONTENT_BYTES:
            return "\n".join([header, footer]), 0, False, None
        return content, 0, False, None

    def pack(footer: str) -> tuple[list[str], int]:
        overhead = len(header.encode("utf-8")) + 1 + len(footer.encode("utf-8")) + 1
        budget = MAX_CONTENT_BYTES - overhead
        if budget <= 0:
            return [], len(lines)
        kept: list[str] = []
        used = 0
        for row in lines:
            need = len(row.encode("utf-8")) + 1
            if used + need > budget:
                return kept, len(lines) - len(kept)
            kept.append(row)
            used += need
        return kept, 0

    if not truncated_by_limit:
        footer = make_footer(len(lines), False, None)
        kept, dropped = pack(footer)
        if dropped == 0:
            return "\n".join([header, *kept, footer]), len(kept), False, None

    worst_footer = make_footer(len(lines), True, "bytes")
    kept, dropped = pack(worst_footer)
    reason = "bytes" if dropped > 0 else "limit"
    footer = make_footer(len(kept), True, reason)
    if kept:
        content = "\n".join([header, *kept, footer])
    else:
        note = "[outline truncated by byte budget; use read with offset/limit]"
        content = "\n".join([header, note, footer])
    return content, len(kept), True, reason


class OutlineTool:
    def __init__(self, workspace: Workspace) -> None:
        self._workspace = workspace

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=TOOL_NAME,
            description=(
                "Return a compact structural outline (classes, methods, functions, or headings "
                "with 1-based line ranges) of a UTF-8 text file inside the workspace. "
                "Uses Python's AST for .py/.pyi files and line heuristics for other languages. "
                "Use this before reading large files so you can jump straight to relevant line "
                "ranges with read. Does not register a read version for edit; always read before editing."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1},
                    "max_items": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": OUTLINE_MAX_ITEMS,
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        )

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        ctx.cancel.throw_if_cancelled()
        raw = arguments["path"]
        max_items = min(arguments.get("max_items", OUTLINE_DEFAULT_ITEMS), OUTLINE_MAX_ITEMS)
        try:
            target = self._workspace.resolve_within_root(raw)
        except PathNotAllowedError as exc:
            return self._error(ctx, str(exc))

        try:
            info = os.stat(target)
        except FileNotFoundError:
            return self._error(ctx, f"file not found: {target}")
        except OSError as exc:
            return self._error(ctx, f"cannot stat {target}: {exc}")
        if stat.S_ISDIR(info.st_mode):
            return self._error(ctx, f"path is a directory: {target}")
        if not stat.S_ISREG(info.st_mode):
            return self._error(ctx, f"path is not a regular file: {target}")
        if info.st_size > MAX_FILE_BYTES:
            return self._error(
                ctx,
                f"file exceeds {MAX_FILE_BYTES} byte outline limit ({info.st_size} bytes): {target}",
            )

        try:
            with open(target, "rb") as handle:
                data = handle.read(MAX_FILE_BYTES + 1)
        except OSError as exc:
            return self._error(ctx, f"cannot read {target}: {exc}")
        ctx.cancel.throw_if_cancelled()
        if len(data) > MAX_FILE_BYTES:
            return self._error(ctx, f"file exceeds {MAX_FILE_BYTES} byte outline limit: {target}")
        if b"\x00" in data or any(data.startswith(magic) for magic in _BINARY_MAGIC):
            return self._error(ctx, f"binary content is not readable: {target}")
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            return self._error(ctx, f"file is not valid UTF-8 text: {target}")

        lines = text.splitlines()
        total_lines = len(lines)
        suffix = target.suffix.casefold()
        fallback: str | None = None
        if suffix in _PYTHON_SUFFIXES:
            try:
                items = _extract_python_ast(text)
                parser = "ast"
            except (SyntaxError, RecursionError, ValueError):
                items = _extract_heuristic(lines)
                parser = "heuristic"
                fallback = "syntax_error"
        elif suffix in _MARKDOWN_SUFFIXES:
            items = _extract_markdown(lines)
            parser = "heuristic"
        else:
            items = _extract_heuristic(lines)
            parser = "heuristic"

        total_symbols = len(items)
        truncated_by_limit = total_symbols > max_items
        formatted = [item.format() for item in items[:max_items]]
        rel_parts = target.parts[len(self._workspace.root.parts):]
        display = PurePosixPath(*rel_parts).as_posix() if rel_parts else target.name
        display_header = _clip_utf8_bytes(display, 512)
        header = (
            f"[outline file={json.dumps(display_header, ensure_ascii=False)} "
            f"total_lines={total_lines} parser={parser}"
            + (f" fallback={fallback}" if fallback else "")
            + "]"
        )
        content, shown, truncated, reason = _render_outline(
            header=header,
            lines=formatted,
            total_symbols=total_symbols,
            truncated_by_limit=truncated_by_limit,
        )
        return ToolResult(
            call_id=ctx.call_id,
            name=TOOL_NAME,
            content=content,
            details={
                "path": display,
                "total_lines": total_lines,
                "parser": parser,
                "shown": shown,
                "total_symbols": total_symbols,
                "truncated": truncated,
                "complete": not truncated,
                "truncation_reason": reason,
            },
        )

    @staticmethod
    def _error(ctx: ToolContext, message: str) -> ToolResult:
        return ToolResult(call_id=ctx.call_id, name=TOOL_NAME, content=message, is_error=True)


def outline_plugin() -> PluginDefinition:
    """tool-outline 插件: 依赖 coding.workspace, 提供 tool.outline."""

    def setup(ctx: PluginContext) -> None:
        workspace: Workspace = ctx.require("coding.workspace")
        ctx.provide("tool.outline", OutlineTool(workspace))

    return PluginDefinition(
        name="tool-outline",
        setup=setup,
        provides=frozenset({"tool.outline"}),
        requires=frozenset({"coding.workspace"}),
    )

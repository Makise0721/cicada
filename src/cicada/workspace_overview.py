"""进程级静态工作区画像与 ModelPort 投影装饰器.

启动时只做一次有界只读采样并冻结为不可变文本, 经 ModelPort 投影附到
request.system_prompt 末尾:
- 不进入 PromptInfo / LaunchIdentity.prompt_sha256: 工作区增删文件或切换分支
  不会导致旧会话普通恢复失败;
- 同进程内每轮逐字节不变: 保持 DeepSeek / OpenAI 前缀缓存稳定, 并由下游
  BudgetPolicy 完整纳入 token 估算与实测锚;
- 不触碰 ModelRequest.request_context: 保持 RunPolicy 独占尾部验证上下文的契约;
- 零子进程、非 Git 安全降级: 直读 .git/HEAD 与浅层 os.scandir, 永不阻断启动.
"""

from __future__ import annotations

import os
import platform
import stat
import sys
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

from cicada.core.cancel import CancelToken
from cicada.core.ports import ModelPort, ModelRequest, StreamEvent

OVERVIEW_OPEN_TAG = '<cicada-workspace-overview version="1">'
OVERVIEW_CLOSE_TAG = "</cicada-workspace-overview>"
MAX_OVERVIEW_BYTES = 4096
MAX_TREE_ENTRIES = 60
MAX_PER_DIR_ENTRIES = 12
SAMPLING_TIMEOUT_S = 1.5

_EXCLUDED_NAMES = frozenset({
    ".git",
    ".cicada",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".pytest-tmp",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "dist",
    "build",
})
_STAGING_PREFIX = ".cicada-mutation-"


def _is_excluded(name: str) -> bool:
    folded = name.casefold()
    if folded in _EXCLUDED_NAMES:
        return True
    if folded.startswith(_STAGING_PREFIX):
        suffix = folded[len(_STAGING_PREFIX):]
        return len(suffix) == 32 and all(ch in "0123456789abcdef" for ch in suffix)
    return False


def _is_reparse(entry: os.DirEntry[str]) -> bool:
    try:
        info = entry.stat(follow_symlinks=False)
    except OSError:
        return True
    attrs = getattr(info, "st_file_attributes", 0)
    if attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        return True
    return stat.S_ISLNK(info.st_mode)


def _sanitize_single_line(text: str) -> str:
    """去除控制字符与尖括号, 防止目录名或 HEAD 内容破坏外层标签边界."""
    cleaned = "".join(ch for ch in text if ord(ch) >= 0x20 and ch not in "<>")
    return cleaned.strip()


def _read_git_branch(workspace: Path) -> str | None:
    """零子进程读取 .git/HEAD; 非 Git、reparse、非普通文件或非法多行内容返回 None."""
    git_entry = workspace / ".git"
    try:
        st = os.lstat(git_entry)
    except OSError:
        return None
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    if (getattr(st, "st_file_attributes", 0) & reparse_flag) or stat.S_ISLNK(st.st_mode):
        return None
    if not stat.S_ISDIR(st.st_mode):
        return None
    head_path = git_entry / "HEAD"
    try:
        head_st = os.lstat(head_path)
    except OSError:
        return None
    if (getattr(head_st, "st_file_attributes", 0) & reparse_flag) or stat.S_ISLNK(head_st.st_mode):
        return None
    if not stat.S_ISREG(head_st.st_mode):
        return None
    try:
        with open(head_path, "rb") as handle:
            raw = handle.read(256)
    except OSError:
        return None
    decoded = raw.decode("utf-8", errors="replace")
    # 拒绝含多行或内嵌控制字符/尖括号的异常 HEAD, 避免标签逃逸注入
    if "\n" in decoded.rstrip("\r\n") or "\r" in decoded.rstrip("\r\n"):
        return None
    text = decoded.strip()
    if not text or any(ord(ch) < 0x20 or ch in "<>" for ch in text):
        return None
    if text.startswith("ref:"):
        ref = text[4:].strip()
        if not ref:
            return None
        if ref.startswith("refs/heads/"):
            branch = ref[len("refs/heads/"):]
            return branch or None
        return ref
    if len(text) >= 12 and all(ch in "0123456789abcdefABCDEF" for ch in text[:12]):
        return f"detached@{text[:12].lower()}"
    return None


def _list_level(directory: Path, deadline: float) -> tuple[list[tuple[str, bool, bool]], bool]:
    """扫描单层目录: 返回 ([(name, is_dir, is_reparse), ...], timed_out)."""
    if time.monotonic() >= deadline:
        return [], True
    items: list[tuple[str, bool, bool]] = []
    try:
        with os.scandir(directory) as it:
            for entry in it:
                if time.monotonic() >= deadline:
                    return items, True
                name = entry.name
                if _is_excluded(name):
                    continue
                reparse = _is_reparse(entry)
                try:
                    is_dir = (not reparse) and entry.is_dir(follow_symlinks=False)
                except OSError:
                    is_dir = False
                items.append((name, is_dir, reparse))
    except OSError:
        return [], False
    items.sort(key=lambda item: (0 if item[1] else 1, item[0].casefold(), item[0]))
    return items, False


def collect_workspace_overview(
    workspace: Path, *, timeout_s: float = SAMPLING_TIMEOUT_S
) -> str:
    """一次性有界采集环境与顶层两层目录概览; 永不抛 I/O 异常阻断启动."""
    workspace = Path(workspace).expanduser()
    deadline = time.monotonic() + max(0.05, timeout_s)
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    env_line = (
        f"environment: platform={sys.platform} "
        f"os={platform.system()} {platform.release()} "
        f"python={py_ver} shell=pwsh"
    )
    lines: list[str] = [OVERVIEW_OPEN_TAG, env_line]
    branch = _read_git_branch(workspace)
    if branch:
        lines.append(f"initial_git_branch: {branch}")

    top_items, timed_out = _list_level(workspace, deadline)
    if top_items:
        lines.append("workspace_tree (top 2 levels, static at startup):")
        shown = 0
        omitted_top = 0
        for index, (name, is_dir, reparse) in enumerate(top_items):
            if shown >= MAX_TREE_ENTRIES:
                omitted_top = len(top_items) - index
                break
            safe_name = _sanitize_single_line(name) or "?"
            label = f"{safe_name}/" if is_dir else (f"{safe_name}@" if reparse else safe_name)
            lines.append(f"  {label}")
            shown += 1
            if is_dir and shown < MAX_TREE_ENTRIES:
                children, child_timeout = _list_level(workspace / name, deadline)
                if child_timeout:
                    timed_out = True
                room = min(MAX_PER_DIR_ENTRIES, MAX_TREE_ENTRIES - shown)
                for child_name, child_dir, child_reparse in children[:room]:
                    safe_child = _sanitize_single_line(child_name) or "?"
                    child_label = (
                        f"{safe_child}/"
                        if child_dir
                        else (f"{safe_child}@" if child_reparse else safe_child)
                    )
                    lines.append(f"    {child_label}")
                    shown += 1
                if len(children) > room:
                    lines.append(f"    ... (+{len(children) - room} more)")
        if omitted_top > 0:
            lines.append(f"  ... (+{omitted_top} more top-level entries)")
    if timed_out:
        lines.append("note: workspace tree sampling truncated by startup time budget")

    # 严格受控在 MAX_OVERVIEW_BYTES UTF-8 内, 绝不截断闭合标签
    close_bytes = len(OVERVIEW_CLOSE_TAG.encode("utf-8")) + 1
    trunc_note = "  ... (truncated)"
    reserve = close_bytes + len(trunc_note.encode("utf-8")) + 1
    kept: list[str] = []
    used = 0
    clipped = False
    for line in lines:
        need = len(line.encode("utf-8")) + 1
        if used + need > MAX_OVERVIEW_BYTES - reserve:
            clipped = True
            break
        kept.append(line)
        used += need
    if clipped:
        kept.append(trunc_note)
    kept.append(OVERVIEW_CLOSE_TAG)
    return "\n".join(kept)


def append_workspace_overview(system_prompt: str, overview: str) -> str:
    """将静态工作区画像拼到 system_prompt 末尾; 空字符串时逐字节不变."""
    if not overview:
        return system_prompt
    if overview in system_prompt:
        return system_prompt
    if not system_prompt:
        return overview + "\n"
    return system_prompt.rstrip("\n") + "\n\n" + overview + "\n"


class WorkspaceOverviewPolicy:
    """同构 ModelPort 装饰器: 固定附加启动期静态工作区画像, 不改历史与尾部."""

    def __init__(self, inner: ModelPort, overview: str) -> None:
        self._inner = inner
        self._overview = overview

    @property
    def overview(self) -> str:
        return self._overview

    async def stream(
        self, request: ModelRequest, cancel: CancelToken
    ) -> AsyncIterator[StreamEvent]:
        updated = (
            replace(
                request,
                system_prompt=append_workspace_overview(request.system_prompt, self._overview),
            )
            if self._overview
            else request
        )
        async for event in self._inner.stream(updated, cancel):
            yield event

"""有界 Git 文件清单；保留原始路径上的 reparse/gitlink 事实，不读取内容."""

from __future__ import annotations

import asyncio
import os
import stat
import threading
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from cicada.core.cancel import CancelToken
from cicada.plugins.coding.workspace import Workspace, WorkspaceError
from cicada.plugins.coding.git_io import GitIOError, read_git
from cicada.runtime.plugin import PluginContext, PluginDefinition

INVENTORY_CAPABILITY = "coding.inventory"
POLICY_ID = "cicada-git-files-v1"
DEFAULT_EXCLUSIONS = (
    ".git", ".cicada", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".pytest-tmp",
)
MAX_GIT_OUTPUT_BYTES = 2 * 1024 * 1024
MAX_PATHS = 10_000
QUERY_TIMEOUT_S = 10.0
_INSPECT_WORKERS = 8
_INSPECT_MIN_PER_WORKER = 64

_STAGING_PREFIX = ".cicada-mutation-"


def is_internal_staging_part(part: str) -> bool:
    """跨卷发布的单次暂存目录名 (`.cicada-mutation-<32 hex>`)。

    发布异常保留材料时它可能留在用户项目里; 它是 Cicada 自有材料, 不属于用户
    源码清单 (快照身份、搜索候选与变更证据都不得包含)。
    """
    folded = part.casefold()
    if not folded.startswith(_STAGING_PREFIX):
        return False
    marker = folded[len(_STAGING_PREFIX):]
    return len(marker) == 32 and all(char in "0123456789abcdef" for char in marker)


class InventoryError(WorkspaceError):
    """整个清单失败；不得把部分候选解释为完整搜索范围."""

    def __init__(self, kind: str, message: str, *, output_bytes: int = 0) -> None:
        self.kind = kind
        self.output_bytes = output_bytes
        super().__init__(message)


@dataclass(frozen=True)
class InventoryEntry:
    relative_path: str
    git_modes: tuple[str, ...]  # 空表示 untracked；合并冲突可能有多个 mode。
    exists: bool | None  # reparse 祖先后的候选存在性未知，不继续 lstat。
    reparse_paths: tuple[str, ...]  # 第一个遇到的 reparse 祖先/候选，不继续解引用。
    is_submodule: bool = False

    @property
    def tracked(self) -> bool:
        return bool(self.git_modes)

    @property
    def is_reparse(self) -> bool:
        return bool(self.reparse_paths) or "120000" in self.git_modes


@dataclass(frozen=True)
class FileInventory:
    root: Path
    files: tuple[InventoryEntry, ...]
    excluded_count: int
    policy_id: str = POLICY_ID
    exclusions: tuple[str, ...] = DEFAULT_EXCLUSIONS

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(entry.relative_path for entry in self.files)


class GitInventory:
    """同一 deadline 覆盖 root 检查、两类 Git 清单和路径元信息检查.

    可降低限额以适配更小工作区；不能超过本阶段公布的硬上限。
    只在 list_files 时检查 Git/root，普通非 Git 工作区仍能启动原工具。
    """

    def __init__(self, workspace: Workspace, *, max_output_bytes: int = MAX_GIT_OUTPUT_BYTES,
                 max_paths: int = MAX_PATHS, timeout_s: float = QUERY_TIMEOUT_S,
                 cleanup_timeout_s: float | None = 1.0,
                 classify_not_git: bool = False) -> None:
        for name, value, ceiling in (("max_output_bytes", max_output_bytes, MAX_GIT_OUTPUT_BYTES),
                                     ("max_paths", max_paths, MAX_PATHS)):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= ceiling:
                raise ValueError(f"{name} must be an integer in [1, {ceiling}]")
        if isinstance(timeout_s, bool) or not 0 < timeout_s <= QUERY_TIMEOUT_S:
            raise ValueError(f"timeout_s must be in (0, {QUERY_TIMEOUT_S}]")
        if cleanup_timeout_s is not None and (
            isinstance(cleanup_timeout_s, bool) or not cleanup_timeout_s > 0
        ):
            raise ValueError("cleanup_timeout_s must be a positive float or None")
        self.workspace = workspace
        self.max_output_bytes = max_output_bytes
        self.max_paths = max_paths
        self.timeout_s = timeout_s
        # 1.0 是既有监督上限 (不能据此宣称进程已回收); None 让共享 read_git 走
        # 实际等待回收分支，归需要真实所有权的需求 (如文件补全) 使用。
        self.cleanup_timeout_s = cleanup_timeout_s
        self.classify_not_git = classify_not_git

    async def list_files(self, cancel: CancelToken) -> FileInventory:
        cancel.throw_if_cancelled()
        deadline = time.monotonic() + self.timeout_s
        try:
            async with asyncio.timeout(self.timeout_s):
                return await self._list_files(cancel, deadline)
        except TimeoutError as exc:
            raise InventoryError("timeout", "Git inventory query deadline exceeded") from exc
        except OSError as exc:
            raise InventoryError("path_unreadable", f"inventory path inspection failed: {exc}") from exc

    async def _list_files(self, cancel: CancelToken, deadline: float) -> FileInventory:
        root = self.workspace.root
        remaining = self.max_output_bytes
        root_bytes = await self._git(("rev-parse", "--show-toplevel"), cancel, remaining)
        remaining -= len(root_bytes)
        try:
            root_text = root_bytes.decode("utf-8").rstrip("\r\n")
            if self.classify_not_git and (
                not root_text or any(ch in root_text for ch in "\r\n\0")
                or not Path(root_text).is_absolute()
            ):
                raise InventoryError("invalid_inventory", "invalid Git root response")
            git_root = Path(os.path.realpath(root_text))
        except UnicodeError as exc:
            raise InventoryError("invalid_path", "Git root is not UTF-8") from exc
        if git_root != root:
            raise InventoryError("root_mismatch", f"workspace must be the Git worktree root: {git_root}",
                                 output_bytes=len(root_bytes))
        tracked_task = asyncio.create_task(
            self._git(("ls-files", "--cached", "--stage", "-z"), cancel, remaining)
        )
        untracked_task = asyncio.create_task(
            self._git(("ls-files", "--others", "--exclude-standard", "-z"), cancel, remaining)
        )
        try:
            tracked, untracked = await asyncio.gather(tracked_task, untracked_task)
        except BaseException:
            for task in (tracked_task, untracked_task):
                if not task.done():
                    task.cancel()
            drain = asyncio.gather(tracked_task, untracked_task, return_exceptions=True)
            cancelled_during_drain = False
            while True:
                try:
                    await asyncio.shield(drain)
                    break
                except asyncio.CancelledError:
                    cancelled_during_drain = True
            if cancelled_during_drain:
                raise asyncio.CancelledError
            raise
        if len(tracked) + len(untracked) > remaining:
            raise InventoryError("output_limit", f"Git stdout exceeds {self.max_output_bytes} bytes")
        modes: dict[str, set[str]] = {}
        nested_repos: set[str] = set()
        aliases: dict[str, str] = {}
        for data, staged in ((tracked, True), (untracked, False)):
            if data and not data.endswith(b"\0"):
                raise InventoryError("invalid_inventory", "Git inventory lacks a terminating NUL")
            for index, record in enumerate(data.split(b"\0")[:-1]):
                if index % 128 == 0:
                    await asyncio.sleep(0)
                    self._checkpoint(cancel, deadline)
                mode = None
                if staged:
                    header, sep, record = record.partition(b"\t")
                    fields = header.split(b" ")
                    if not sep or len(fields) != 3 or fields[0] not in (b"100644", b"100755", b"120000", b"160000"):
                        raise InventoryError("invalid_inventory", "invalid Git stage record")
                    mode = fields[0].decode("ascii")
                try:
                    path = record.decode("utf-8")
                except UnicodeError as exc:
                    raise InventoryError("invalid_path", "Git path is not UTF-8") from exc
                nested = not staged and path.endswith("/")
                if nested:
                    path = path[:-1]
                    nested_repos.add(path)
                parts = path.split("/")
                if not path or PurePosixPath(path).is_absolute() or any(p in ("", ".", "..") for p in parts) or "\\" in path or ":" in path:
                    raise InventoryError("invalid_path", f"invalid Git relative path: {path!r}")
                folded = path.casefold()
                if folded in aliases and aliases[folded] != path:
                    raise InventoryError("alias_conflict", f"case-insensitive path aliases: {aliases[folded]!r}, {path!r}")
                aliases[folded] = path
                modes.setdefault(path, set())
                if mode is not None:
                    modes[path].add(mode)
                if len(modes) > self.max_paths:
                    raise InventoryError("path_limit", f"Git inventory exceeds {self.max_paths} paths")
        candidates: list[tuple[str, list[str], tuple[str, ...], bool]] = []
        excluded = 0
        for path in sorted(modes, key=lambda p: (p.casefold(), p)):
            parts = path.split("/")
            path_modes = modes[path]
            if any(p.casefold() in DEFAULT_EXCLUSIONS for p in parts[:-1]):
                excluded += 1
                continue
            if not path_modes and any(is_internal_staging_part(p) for p in parts[:-1]):
                excluded += 1
                continue
            candidates.append((
                path,
                parts,
                tuple(sorted(path_modes)),
                "160000" in path_modes or path in nested_repos,
            ))
        self._checkpoint(cancel, deadline)
        if not candidates:
            return FileInventory(root, (), excluded)
        entries, extra_excluded = await self._inspect_candidates(candidates, cancel, deadline)
        excluded += extra_excluded
        self._checkpoint(cancel, deadline)
        return FileInventory(root, tuple(entries), excluded)

    async def _inspect_candidates(
        self,
        candidates: list[tuple[str, list[str], tuple[str, ...], bool]],
        cancel: CancelToken,
        deadline: float,
    ) -> tuple[list[InventoryEntry], int]:
        """按排序连续切片在有归属 worker 线程中执行逐段 lstat，同切片复用祖先目录状态."""
        worker_count = min(
            _INSPECT_WORKERS,
            max(1, (len(candidates) + _INSPECT_MIN_PER_WORKER - 1) // _INSPECT_MIN_PER_WORKER),
        )
        base, extra = divmod(len(candidates), worker_count)
        partitions: list[list[tuple[str, list[str], tuple[str, ...], bool]]] = []
        offset = 0
        for index in range(worker_count):
            size = base + (1 if index < extra else 0)
            partitions.append(candidates[offset : offset + size])
            offset += size
        stop = threading.Event()

        def inspect_slice(
            partition: list[tuple[str, list[str], tuple[str, ...], bool]],
        ) -> tuple[list[InventoryEntry], int]:
            dir_cache: dict[str, tuple[str, str, bool]] = {}
            slice_entries: list[InventoryEntry] = []
            slice_excluded = 0
            try:
                for path, parts, path_modes, is_submodule in partition:
                    if stop.is_set() or cancel.cancelled:
                        raise asyncio.CancelledError
                    if time.monotonic() >= deadline:
                        raise InventoryError("timeout", "Git inventory query deadline exceeded")
                    exists, reparse, directory = self._inspect_path(parts, dir_cache=dir_cache)
                    if directory and (
                        parts[-1].casefold() in DEFAULT_EXCLUSIONS
                        or (not path_modes and is_internal_staging_part(parts[-1]))
                    ):
                        slice_excluded += 1
                        continue
                    slice_entries.append(
                        InventoryEntry(path, path_modes, exists, reparse, is_submodule)
                    )
                return slice_entries, slice_excluded
            except BaseException:
                stop.set()
                raise

        async def watch_cancel() -> None:
            await cancel.wait()
            stop.set()

        workers = [
            asyncio.create_task(asyncio.to_thread(inspect_slice, partition))
            for partition in partitions
        ]
        completed = asyncio.gather(*workers, return_exceptions=True)
        cancellation = asyncio.create_task(watch_cancel())
        try:
            results = await asyncio.shield(completed)
        finally:
            stop.set()
            cancellation.cancel()
            cleanup = asyncio.gather(completed, cancellation, return_exceptions=True)
            cancelled_during_cleanup = False
            while True:
                try:
                    await asyncio.shield(cleanup)
                    break
                except asyncio.CancelledError:
                    cancelled_during_cleanup = True
                    continue
            if cancelled_during_cleanup:
                raise asyncio.CancelledError
        cancel.throw_if_cancelled()
        errors = [result for result in results if isinstance(result, BaseException)]
        for error in errors:
            if not isinstance(error, asyncio.CancelledError):
                raise error
        if errors:
            raise errors[0]
        entries: list[InventoryEntry] = []
        excluded = 0
        for slice_entries, slice_excluded in results:
            entries.extend(slice_entries)
            excluded += slice_excluded
        return entries, excluded

    @staticmethod
    def _checkpoint(cancel: CancelToken, deadline: float) -> None:
        cancel.throw_if_cancelled()
        if time.monotonic() >= deadline:
            raise InventoryError("timeout", "Git inventory query deadline exceeded")

    def _inspect_path(
        self,
        parts: list[str],
        *,
        dir_cache: dict[str, tuple[str, str, bool]] | None = None,
    ) -> tuple[bool | None, tuple[str, ...], bool]:
        current = str(self.workspace.root)
        last = len(parts) - 1
        directory = False
        for index, part in enumerate(parts):
            current = current + os.sep + part
            if dir_cache is not None and index < last:
                cached = dir_cache.get(current)
                if cached is None:
                    try:
                        info = os.lstat(current)
                    except FileNotFoundError:
                        cached = ("missing", "", False)
                    else:
                        is_dir = stat.S_ISDIR(info.st_mode)
                        if (
                            stat.S_ISLNK(info.st_mode)
                            or getattr(info, "st_file_attributes", 0)
                            & stat.FILE_ATTRIBUTE_REPARSE_POINT
                        ):
                            cached = ("reparse", "/".join(parts[: index + 1]), is_dir)
                        elif not is_dir:
                            cached = ("not_dir", current, False)
                        else:
                            cached = ("dir", "", True)
                    dir_cache[current] = cached
                kind, detail, is_dir = cached
                if kind == "missing":
                    return False, (), False
                if kind == "reparse":
                    return None, (detail,), is_dir
                if kind == "not_dir":
                    raise InventoryError(
                        "path_unreadable", f"inventory ancestor is not a directory: {detail}"
                    )
                directory = True
                continue
            try:
                info = os.lstat(current)
            except FileNotFoundError:
                return False, (), False
            directory = stat.S_ISDIR(info.st_mode)
            if (
                stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                return (True if index == last else None), ("/".join(parts[: index + 1]),), directory
            if index < last and not directory:
                raise InventoryError(
                    "path_unreadable", f"inventory ancestor is not a directory: {current}"
                )
        return True, (), directory

    async def _git(self, arguments: tuple[str, ...], cancel: CancelToken, budget: int) -> bytes:
        try:
            output, _, _ = await read_git(self.workspace.root, arguments, cancel, budget,
                                          cleanup_timeout_s=self.cleanup_timeout_s,
                                          include_error_detail=True,
                                          classify_not_git=self.classify_not_git)
            return output
        except GitIOError as exc:
            if exc.kind == "not_git":
                # 损坏/空 .git 也可能给出标准 not_git 诊断；必须确认 Git
                # 实际发现范围内没有仓库元信息，不能据此绕过损坏仓库。
                ceilings = {
                    Path(os.path.realpath(value)) for value in
                    os.environ.get("GIT_CEILING_DIRECTORIES", "").split(os.pathsep) if value
                }
                for current in (self.workspace.root, *self.workspace.root.parents):
                    cancel.throw_if_cancelled()
                    if current != self.workspace.root and current in ceilings:
                        break
                    try:
                        (current / ".git").lstat()
                    except FileNotFoundError:
                        continue
                    raise InventoryError("git_failed", "Git root probe failed with repository metadata present") from exc
            message = (f"Git stdout exceeds {self.max_output_bytes} bytes"
                       if exc.kind == "output_limit" else str(exc))
            raise InventoryError(exc.kind, message) from exc


def inventory_plugin() -> PluginDefinition:
    def setup(ctx: PluginContext) -> None:
        ctx.provide(INVENTORY_CAPABILITY, GitInventory(ctx.require("coding.workspace")))

    return PluginDefinition("coding-inventory", setup, provides=frozenset({INVENTORY_CAPABILITY}),
                            requires=frozenset({"coding.workspace"}))

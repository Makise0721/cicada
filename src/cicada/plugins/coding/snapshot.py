"""P4 §4 有界代码快照: 单调累计路径账本、两次独立全量扫描、内容 SHA-256 身份.

账本记录**本 run 曾观察到**的全部 Git 可见路径: 已见路径后来被删除或改为 ignored
仍留在账本并按 tombstone/missing 比较, 所以路径不能靠改 ignore 规则消失。清单一旦
可靠返回, 已验证路径立即进入账本; 后续内容读取失败不回滚这一观察, 与"本次捕获是否
产生可用快照"分开记录。
一次捕获做两次独立全量扫描并用同一账本比较: 只有两次观察到的路径集合相同、
候选原始路径上没有 reparse 祖先/gitlink、每个文件的存在状态与内容前后一致、且
总预算未超, 才给出不可变 `Snapshot`; 否则 `available=False`, 不回退到半份快照。

这是 checkpoint 一致性检查, 不是操作系统原子快照, 也不能证明检查期间没有发生
"短暂修改后还原"; 它面向单 Agent、无并发修改的验收工作区。

内容观察由固定数量的有归属 worker 重叠文件 I/O；取消和截止后等全部 worker 真实退出，
再返回失败，不能把已取消的等待任务当成已停止线程。每轮独立预留字节预算，可靠清单与
账本仍只在主协程更新；两次扫描都重新打开并读取全部路径。主协程的清单处理与结果比较
按时间让出，单个阻塞 OS 调用仍不能被硬抢占。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import stat
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cicada.core.cancel import CancelToken
from cicada.plugins.coding.inventory import (
    DEFAULT_EXCLUSIONS,
    POLICY_ID,
    FileInventory,
    GitInventory,
    InventoryEntry,
)
from cicada.plugins.coding.verification_contracts import (
    SNAPSHOT_SCHEMA_VERSION,
    Snapshot,
    SnapshotCapture,
    SnapshotEntry,
)
from cicada.plugins.coding.workspace import Workspace
from cicada.runtime.plugin import PluginContext, PluginDefinition

SNAPSHOT_CAPABILITY = "coding.snapshot"
SCOPE_SCHEMA_VERSION = 1
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_TOTAL_BYTES = 128 * 1024 * 1024
MAX_PATHS = 10_000
CAPTURE_DEADLINE_S = 60.0  # 两次扫描合计；大工作区在实时扫描/容器 I/O 下 10 秒不足
READ_CHUNK_BYTES = 256 * 1024
_CHECKPOINT_EVERY = 128
_CONTENT_WORKERS = 8
# 让出控制权的时间间隔: 读取/哈希/比对都是同步工作, 且单条开销随文件系统与杀毒扫描而变,
# 所以按**时间**让出而不是按条数 —— 单次连续占用 ≈ 本值 + 一条路径, 不随机器快慢漂移。
_YIELD_AFTER_S = 0.01


@dataclass(frozen=True)
class _LedgerScan:
    """一次扫描的观察结果, 尚未提交到账本."""

    observations: dict[str, SnapshotEntry]
    observed_paths: frozenset[str]
    root: Path


class PathScopeLedger:
    """本 run 的路径账本; 单调累计, 只增不减."""

    def __init__(self, *, policy_id: str = POLICY_ID,
                 exclusions: tuple[str, ...] = DEFAULT_EXCLUSIONS) -> None:
        if not isinstance(policy_id, str) or not policy_id:
            raise ValueError("policy_id must be nonempty")
        if not isinstance(exclusions, tuple) or not all(isinstance(item, str) for item in exclusions):
            raise ValueError("exclusions must be a tuple of strings")
        self.policy_id = policy_id
        self.exclusions = exclusions
        self._paths: set[str] = set()
        self._cached_paths: tuple[str, ...] | None = None
        self._cached_scope_id: str | None = None

    @property
    def paths(self) -> tuple[str, ...]:
        """稳定排序的账本路径; 排序键与清单一致 (casefold, 原串)."""
        if self._cached_paths is None:
            self._cached_paths = tuple(sorted(self._paths, key=lambda path: (path.casefold(), path)))
        return self._cached_paths

    def observe(self, observed: frozenset[str]) -> None:
        before = len(self._paths)
        self._paths |= observed
        if len(self._paths) != before:
            self._cached_paths = None
            self._cached_scope_id = None

    @property
    def scope_id(self) -> str:
        """策略 + 排除名单 + 账本路径集合的稳定身份; 内容变化不改变范围身份."""
        if self._cached_scope_id is None:
            digest = hashlib.sha256()
            _feed(digest, "cicada-scope", SCOPE_SCHEMA_VERSION, self.policy_id, self.exclusions)
            for path in self.paths:
                _feed(digest, path)
            self._cached_scope_id = f"scope-{digest.hexdigest()}"
        return self._cached_scope_id


class Snapshotter:
    """两次独立全量扫描 + 内容 SHA-256; 任何不稳定/超限/读错/reparse 都 unavailable."""

    def __init__(
        self,
        workspace: Workspace,
        inventory: GitInventory,
        *,
        ledger: PathScopeLedger | None = None,
        max_file_bytes: int = MAX_FILE_BYTES,
        max_total_bytes: int = MAX_TOTAL_BYTES,
        max_paths: int = MAX_PATHS,
        deadline_s: float = CAPTURE_DEADLINE_S,
    ) -> None:
        for name, value, ceiling in (
            ("max_file_bytes", max_file_bytes, MAX_FILE_BYTES),
            ("max_total_bytes", max_total_bytes, MAX_TOTAL_BYTES),
            ("max_paths", max_paths, MAX_PATHS),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= ceiling:
                raise ValueError(f"{name} must be an integer in [1, {ceiling}]")
        if isinstance(deadline_s, bool) or not 0 < deadline_s <= CAPTURE_DEADLINE_S:
            raise ValueError(f"deadline_s must be in (0, {CAPTURE_DEADLINE_S}]")
        self.workspace = workspace
        self.inventory = inventory
        self.ledger = ledger if ledger is not None else PathScopeLedger()
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes
        self.max_paths = max_paths
        self.deadline_s = deadline_s

    async def capture(self, cancel: CancelToken) -> SnapshotCapture:
        """两次扫描合计在同一 deadline 内; 协作取消与 Task.cancel 都传播."""
        return await self._capture_materialized(cancel, None)

    async def _capture_materialized(
        self, cancel: CancelToken,
        materialize: Callable[[Snapshot, float], None] | None,
    ) -> SnapshotCapture:
        """验证实现内部使用：候选只供物化，复核成功前不产生可用捕获."""
        try:
            async with asyncio.timeout(self.deadline_s):
                return await self._capture(cancel, materialize)
        except TimeoutError:
            return _unavailable("timeout", "snapshot capture deadline exceeded")

    async def _capture(
        self, cancel: CancelToken,
        materialize: Callable[[Snapshot, float], None] | None = None,
    ) -> SnapshotCapture:
        cancel.throw_if_cancelled()
        deadline = time.monotonic() + self.deadline_s
        try:
            first = await self._scan(cancel, deadline)
            if materialize is not None:
                self._checkpoint(cancel, deadline)
                materialize(self._snapshot(first), deadline)
                self._checkpoint(cancel, deadline)
        except _CaptureError as exc:
            return _unavailable(exc.kind, exc.message)
        try:
            second = await self._scan(cancel, deadline)
            self._checkpoint(cancel, deadline)
        except _CaptureError as exc:
            return _unavailable(exc.kind, exc.message)
        if first.root != second.root:
            return _unavailable("unstable", "workspace root changed between snapshot scans")
        if first.observed_paths != second.observed_paths:
            # 两次独立全量扫描的候选集合必须相同; 扫描期间出现新候选即不稳定。
            return _unavailable(
                "unstable", "the two full scans observed different path sets")
        if len(first.observed_paths) > self.max_paths:
            return _unavailable(
                "path_limit", f"snapshot exceeds {self.max_paths} ledger paths")
        yielded_at = time.monotonic()
        for path in sorted(first.observed_paths):
            if time.monotonic() - yielded_at >= _YIELD_AFTER_S:
                # 逐条比对同样是 O(路径数) 的同步循环: 不给让出点, 两次扫描的让出
                # 都会在这一段被抹平。用 sorted 让不一致时报出的路径可复现。
                await asyncio.sleep(0)
                yielded_at = time.monotonic()
            # 存在状态、长度、内容 hash 任意一项不一致都说明本次捕获不稳定:
            # 不接受"以第二次为准"的半份替代, 也不回退到其中一次扫描。
            if first.observations[path] != second.observations[path]:
                return _unavailable(
                    "unstable",
                    "the two full scans disagree on the existence, length or content "
                    f"of {path}")
        snapshot = self._snapshot(second)
        self._checkpoint(cancel, deadline)
        return SnapshotCapture(snapshot=snapshot)

    def _snapshot(self, scan: _LedgerScan) -> Snapshot:
        entries = tuple(
            scan.observations[path]
            for path in sorted(scan.observations, key=lambda path: (path.casefold(), path))
        )
        scope_id = self.ledger.scope_id
        return Snapshot(
            snapshot_ref=snapshot_ref(
                entries, policy_id=self.ledger.policy_id,
                exclusions=self.ledger.exclusions, scope_id=scope_id,
            ),
            scope_id=scope_id, root=scan.root, entries=entries,
            policy_id=self.ledger.policy_id, exclusions=self.ledger.exclusions,
        )

    async def _scan(self, cancel: CancelToken, deadline: float) -> _LedgerScan:
        self._checkpoint(cancel, deadline)
        inventory = await self._inventory(cancel)
        observed: set[str] = set()
        modes: dict[str, str | None] = {}
        try:
            for index, entry in enumerate(inventory.files):
                if index % _CHECKPOINT_EVERY == 0:
                    await asyncio.sleep(0)
                    self._checkpoint(cancel, deadline)
                if entry.is_submodule:
                    raise _CaptureError("submodule", f"scope contains a submodule: {entry.relative_path}")
                if len(entry.git_modes) > 1:
                    raise _CaptureError("conflict", f"scope has conflicting Git modes: {entry.relative_path}")
                if entry.reparse_paths:
                    raise _CaptureError(
                        "reparse",
                        f"scope path crosses a reparse point: {entry.reparse_paths[0] if entry.reparse_paths else entry.relative_path}",
                    )
                _validate_relative_path(entry.relative_path)
                observed.add(entry.relative_path)
                modes[entry.relative_path] = entry.git_modes[0] if entry.git_modes else None
        finally:
            # 清单一旦可靠返回, 已验证路径立即单调进入账本: 后续内容读取失败或被改
            # ignored 都不能让"本 run 曾观察到"的路径退出范围。账本累计与"本次捕获
            # 是否产生可用证据"是两件事, 失败捕获不再回滚范围观察。
            self.ledger.observe(frozenset(observed))
        paths = list(self.ledger.paths)
        observed = frozenset(paths)
        self._checkpoint(cancel, deadline)
        if not paths:
            return _LedgerScan({}, observed, inventory.root)
        stop = threading.Event()
        budget_lock = threading.Lock()
        total_bytes = 0

        def reserve(size: int) -> None:
            nonlocal total_bytes
            with budget_lock:
                if total_bytes + size > self.max_total_bytes:
                    raise _CaptureError(
                        "total_limit", f"snapshot exceeds {self.max_total_bytes} total bytes")
                total_bytes += size

        def checkpoint() -> None:
            if stop.is_set() or cancel.cancelled:
                raise asyncio.CancelledError
            if time.monotonic() >= deadline:
                raise TimeoutError("snapshot capture deadline exceeded")

        def read_paths(partition: list[str]) -> dict[str, SnapshotEntry]:
            result = {}
            dir_cache: dict[str, str] = {}
            try:
                for path in partition:
                    checkpoint()
                    exists, sha256, size = self._read_content(
                        path, checkpoint, reserve, dir_cache=dir_cache
                    )
                    result[path] = SnapshotEntry(path, exists, size, sha256, modes.get(path))
                return result
            except BaseException:
                stop.set()
                raise

        async def watch_cancel() -> None:
            await cancel.wait()
            stop.set()

        # 按排序后的连续切片分派，保持同目录局部性以复用单轮祖先目录 lstat；两轮各自重建缓存。
        worker_count = min(_CONTENT_WORKERS, len(paths))
        base, extra = divmod(len(paths), worker_count)
        partitions: list[list[str]] = []
        offset = 0
        for index in range(worker_count):
            size = base + (1 if index < extra else 0)
            partitions.append(paths[offset : offset + size])
            offset += size
        workers = [
            asyncio.create_task(asyncio.to_thread(read_paths, partition))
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
                    # 不取消 to_thread 的等待者：其终结必须代表线程真实退出。
                    cancelled_during_cleanup = True
                    continue
            if cancelled_during_cleanup:
                raise asyncio.CancelledError
        cancel.throw_if_cancelled()
        errors = [result for result in results if isinstance(result, BaseException)]
        # 兄弟停止哨兵不能掩盖触发停止的真实读取/预算故障。
        for error in errors:
            if not isinstance(error, asyncio.CancelledError):
                raise error
        if errors:
            raise errors[0]
        self._checkpoint(cancel, deadline)
        observations = {}
        for result in results:
            observations.update(result)
        return _LedgerScan(observations, frozenset(observed), inventory.root)

    async def _inventory(self, cancel: CancelToken) -> FileInventory:
        try:
            return await self.inventory.list_files(cancel)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # 清单失败即范围不可用, 不能只比较半份范围
            raise _CaptureError("inventory", f"file inventory failed: {exc}") from exc

    def _read_content(
        self,
        path: str,
        checkpoint: Callable[[], None],
        reserve: Callable[[int], None],
        dir_cache: dict[str, str] | None = None,
    ) -> tuple[bool, str | None, int | None]:
        """读取一个账本路径; 返回 (exists, sha256, size_bytes).

        读取前后 stat 不一致、超单文件/累计上限、reparse 祖先或读取故障都抛
        `_CaptureError`, 调用方整次捕获 unavailable。
        """
        target = str(self.workspace.root)
        parts = path.split("/")
        last = len(parts) - 1
        before = None
        for index, part in enumerate(parts):
            target = target + os.sep + part
            if dir_cache is not None and index < last:
                cached = dir_cache.get(target)
                if cached is None:
                    info = self._lstat(target, path)
                    if info is None:
                        cached = "missing"
                    elif _is_reparse(info):
                        cached = "reparse"
                    elif not stat.S_ISDIR(info.st_mode):
                        cached = "not_dir"
                    else:
                        cached = "dir"
                    dir_cache[target] = cached
                if cached == "missing":
                    return False, None, None
                if cached == "reparse":
                    raise _CaptureError("reparse", f"reparse point in the scope: {path}")
                if cached == "not_dir":
                    raise _CaptureError("unreadable", f"scope ancestor is not a directory: {path}")
                continue
            info = self._lstat(target, path)
            if info is None:
                return False, None, None
            if _is_reparse(info):
                raise _CaptureError("reparse", f"reparse point in the scope: {path}")
            if index < last and not stat.S_ISDIR(info.st_mode):
                raise _CaptureError("unreadable", f"scope ancestor is not a directory: {path}")
            before = info
        assert before is not None
        if not stat.S_ISREG(before.st_mode):
            raise _CaptureError("unreadable", f"scope path is not a regular file: {path}")
        if before.st_size > self.max_file_bytes:
            raise _CaptureError(
                "file_limit",
                f"{path} is {before.st_size} bytes, over the {self.max_file_bytes} byte limit",
            )
        reserve(before.st_size)
        digest = hashlib.sha256()
        read_bytes = 0
        growth = 0
        try:
            with open(target, "rb", buffering=0) as handle:
                while True:
                    checkpoint()
                    chunk = handle.read(READ_CHUNK_BYTES)
                    if not chunk:
                        break
                    read_bytes += len(chunk)
                    if read_bytes > self.max_file_bytes:
                        raise _CaptureError(
                            "file_limit",
                            f"{path} grew past the {self.max_file_bytes} byte limit while reading",
                        )
                    added = max(0, read_bytes - before.st_size) - growth
                    if added:
                        reserve(added)
                        growth += added
                    digest.update(chunk)
        except _CaptureError:
            raise
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            raise
        except OSError as exc:
            raise _CaptureError("unreadable", f"cannot read {path}: {exc}") from exc
        after = self._lstat(target, path)
        if after is None:
            raise _CaptureError("unstable", f"{path} disappeared while being read")
        if _identity(before) != _identity(after) or read_bytes != before.st_size:
            raise _CaptureError("unstable", f"{path} changed while being snapshot")
        return True, digest.hexdigest(), read_bytes

    @staticmethod
    def _lstat(target: str, path: str):
        try:
            return os.lstat(target)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise _CaptureError("unreadable", f"cannot stat {path}: {exc}") from exc

    @staticmethod
    def _checkpoint(cancel: CancelToken, deadline: float) -> None:
        cancel.throw_if_cancelled()
        if time.monotonic() >= deadline:
            raise TimeoutError("snapshot capture deadline exceeded")


class _CaptureError(Exception):
    """一次捕获的明确故障; 转成 unavailable 结果, 不外泄半份快照."""

    def __init__(self, kind: str, message: str) -> None:
        self.kind = kind
        self.message = message
        super().__init__(message)


def _unavailable(kind: str, message: str) -> SnapshotCapture:
    return SnapshotCapture(snapshot=None, failure_kind=kind, error=message)


def _is_reparse(info) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _identity(info) -> tuple[int, int, int, int]:
    """读取前后的稳定身份: 设备/inode + 大小 + mtime 纳秒."""
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _validate_relative_path(path: str) -> None:
    parts = path.split("/")
    if (
        not path
        or path.startswith("/")
        or "\\" in path
        or ":" in path
        or any(part in ("", ".", "..") for part in parts)
    ):
        raise _CaptureError("invalid_path", f"invalid scope path: {path!r}")


def _feed(digest: "hashlib._Hash", *fields: object) -> None:
    """长度前缀的字段编码: 边界明确, 不同字段组合不会拼出同一串."""
    for field_value in fields:
        if isinstance(field_value, tuple):
            payload = json.dumps(list(field_value), ensure_ascii=False).encode("utf-8")
        else:
            payload = str(field_value).encode("utf-8")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)


def snapshot_ref(
    entries: tuple[SnapshotEntry, ...],
    *,
    policy_id: str,
    exclusions: tuple[str, ...],
    scope_id: str,
) -> str:
    """schema 版本分隔后的记录序列 SHA-256; 稳定排序, 与扫描顺序无关.

    身份同时绑定策略、排除名单与累计范围 (scope_id): 同一份文件内容在不同范围政策
    或不同累计路径集合下不是同一个快照, 所以 `snapshot_ref` 不能只由 entries 决定。
    """
    digest = hashlib.sha256()
    _feed(digest, "cicada-snapshot", SNAPSHOT_SCHEMA_VERSION, policy_id, exclusions, scope_id)
    for entry in entries:
        _feed(
            digest,
            entry.relative_path,
            "1" if entry.exists else "0",
            "" if entry.size_bytes is None else entry.size_bytes,
            entry.sha256 or "",
            entry.git_mode or "",
        )
    return f"snap-{digest.hexdigest()}"


def snapshot_plugin() -> PluginDefinition:
    """coding-snapshot 插件: 依赖 workspace+inventory, 提供 coding.snapshot."""

    def setup(ctx: PluginContext) -> None:
        workspace: Workspace = ctx.require("coding.workspace")
        inventory: GitInventory = ctx.require("coding.inventory")
        ctx.provide(SNAPSHOT_CAPABILITY, Snapshotter(workspace, inventory))

    return PluginDefinition(
        name="coding-snapshot",
        setup=setup,
        provides=frozenset({SNAPSHOT_CAPABILITY}),
        requires=frozenset({"coding.workspace", "coding.inventory"}),
    )

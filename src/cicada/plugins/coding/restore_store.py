"""请求还原点的捕获与存储引擎 (契约 C2-C4): 内容寻址 blob + 每会话追加索引.

职责与边界:
- 只作为 FileAccess 的可选捕获汇被调用: 发布前落预行 (commit_state=unknown),
  发布在同一队列内落定后追加结算行; 捕获 IO 失败向上抛, 由发布路径映射为
  not_written + reason=restore_capture_failed, 不静默降级;
- 只写组合层指定的运行状态目录下 `restore/` 的材料、索引和锁；
  不改会话 SQLite schema，不依赖 git;
- 保留: 每会话最近 100 点、工作区 blob 总量 ≤512 MiB 逐出最旧点、启动机会式清理
  30 天前点; 逐出/缺失标 expired, 不伪装可还原; 清理拒绝 reparse/symlink;
- 本模块不做 UI、不定义中立 DTO (C5 属查看票)、不自动应用还原点.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import stat
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import cache
from pathlib import Path
from typing import BinaryIO

from cicada.plugins.coding.file_access import CaptureTicket
from cicada.plugins.coding.workspace import Workspace
from cicada.runtime.plugin import PluginContext, PluginDefinition

RESTORE_CAPABILITY = "coding.restore"

INDEX_VERSION = 1
ROW_ENTRY = "entry"
ROW_SETTLE = "settle"
COMMIT_STATES = ("committed", "unknown", "not_written")
SOURCE_STATES = ("committed", "interrupted", "unknown")
OP_CREATE = "create"
OP_MODIFY = "modify"
KIND_REQUEST = "request"
KIND_PRE_RESTORE = "pre_restore"  # 还原备份点 (C3 词表; 由还原执行票写入)

# C3 保留限额 (数值进合同, 不随实现漂移)
POINT_LIMIT_PER_SESSION = 100
BLOB_TOTAL_LIMIT_BYTES = 512 * 1024 * 1024
POINT_MAX_AGE_DAYS = 30
# C2 限额: 每点条目上限; 超出标 incomplete, 已捕获部分仍可用
MAX_ENTRIES_PER_POINT = 10_000
# 跨实例互斥: 捕获 (blob -> 索引行) 与清理 (读引用 -> 删 blob) 不得交错。
WORKSPACE_LOCK_TIMEOUT_S = 10.0

AVAILABLE = "available"
EXPIRED = "expired"
INCOMPLETE = "incomplete"

_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_ROW_KEYS = (
    "version", "row", "point_id", "kind", "request_id", "seq", "epoch_id",
    "session_id", "created_at", "source", "commit_state", "entries", "links",
)
_SETTLE_KEYS = _ROW_KEYS + ("winerror", "availability", "restore_results")
_ENTRY_KEYS = ("path", "op", "before_sha256", "after_sha256", "size_bytes")


class RestoreStoreError(RuntimeError):
    """捕获汇/存储层错误; 捕获路径上的任何异常都由发布路径映射为 not_written."""


@dataclass(frozen=True)
class StoredEntry:
    """聚合后的单文件条目: op/before 取该(点,路径)首份捕获, after/size 取最后一次."""

    path: str
    op: str
    before_sha256: str | None
    after_sha256: str | None
    size_bytes: int


@dataclass(frozen=True)
class StoredPoint:
    """索引聚合后的还原点事实; C5 中立 DTO 由查看票在此之上投影."""

    point_id: str
    kind: str
    request_id: str | None
    seq: int | None
    epoch_id: str | None
    session_id: str
    created_at: str
    source: str
    commit_state: str
    availability: str
    entries: tuple[StoredEntry, ...]
    total_bytes: int
    winerror: int | None
    links: tuple[str, ...]


@dataclass
class _RequestContext:
    """一个请求内的捕获上下文 (应用在 begin 成功后建立, 请求收尾后清除)."""

    request_id: str | None
    epoch_id: str | None
    session_id: str
    point_id: str | None = None
    pin: BinaryIO | None = None
    noted_seq: int | None = None
    # path -> 该(点,路径)首份 (op, before_sha256); 同请求重复改同一路径只留首份 before
    captured: dict[str, tuple[str, str | None]] = field(default_factory=dict)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _checked_session_id(session_id: str) -> str:
    if not isinstance(session_id, str) or not _SESSION_ID.match(session_id):
        raise RestoreStoreError(f"invalid session id for the restore index: {session_id!r}")
    return session_id


def _is_reparse(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def _reparse_in_chain(root: Path, path: Path) -> str | None:
    """从 root 自身到 path 逐段 lstat; 缺失即安全停下, 返回第一个 reparse/symlink."""
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        return str(path)
    current = root
    for part in (None, *parts):
        if part is not None:
            current = current / part
        try:
            info = current.lstat()
        except OSError:
            return None
        if _is_reparse(info):
            return str(current)
    return None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        c in "0123456789abcdef" for c in value)


def _decode_row(raw: bytes) -> dict | None:
    """严格解析一行索引; 结构不符/截断行返回 None (调用方如实降级, 不猜内容)."""
    try:
        row = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError):
        return None
    if not isinstance(row, dict) or row.get("version") != INDEX_VERSION:
        return None
    if not set(_ROW_KEYS) <= set(row):
        return None
    row_kind = row.get("row")
    allowed = _SETTLE_KEYS if row_kind == ROW_SETTLE else _ROW_KEYS
    if row_kind not in (ROW_ENTRY, ROW_SETTLE) or set(row) - set(allowed):
        return None
    if not isinstance(row.get("point_id"), str) or not row["point_id"]:
        return None
    if row.get("kind") not in (KIND_REQUEST, KIND_PRE_RESTORE):
        return None
    if row.get("request_id") is not None and not isinstance(row["request_id"], str):
        return None
    if row.get("epoch_id") is not None and not isinstance(row["epoch_id"], str):
        return None
    if not isinstance(row.get("session_id"), str):
        return None
    if row.get("commit_state") not in COMMIT_STATES or row.get("source") not in SOURCE_STATES:
        return None
    if row.get("seq") is not None and not isinstance(row["seq"], int):
        return None
    if not isinstance(row.get("created_at"), str) or _row_created_at(row) is None:
        return None
    if row.get("links") is not None and not isinstance(row["links"], (list, tuple)):
        return None
    if row_kind == ROW_SETTLE:
        if row.get("winerror") is not None and not isinstance(row["winerror"], int):
            return None
        if row.get("availability") not in (None, EXPIRED, INCOMPLETE):
            return None
    entries = row.get("entries")
    if not isinstance(entries, list):
        return None
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != set(_ENTRY_KEYS):
            return None
        if entry.get("op") not in (OP_CREATE, OP_MODIFY):
            return None
        if not isinstance(entry.get("path"), str) or not entry["path"]:
            return None
        if entry.get("before_sha256") is not None and not _is_sha256(entry["before_sha256"]):
            return None
        if entry.get("after_sha256") is not None and not _is_sha256(entry["after_sha256"]):
            return None
        size = entry.get("size_bytes")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            return None
    return row


def _row_created_at(row: dict) -> datetime | None:
    try:
        value = datetime.fromisoformat(row.get("created_at", ""))
    except (TypeError, ValueError):
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value


def _new_point_id() -> str:
    return f"rp-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"


class _WorkspaceLock:
    """还原存储的跨实例/跨进程互斥锁 (锁定 restore 自有目录内的 `.lock`).

    同一工作区可由多个会话进程打开: 进程内 threading 锁盖不住另一个实例的清理。
    捕获必须把"blob 落盘 -> 索引行落盘"作为一个互斥区间, 清理读引用与删 blob
    同理; 否则另一方会在两者之间把刚写入的材料当无引用删掉。同一实例内的嵌套
    调用 (捕获中触发保留维护) 按深度重入。
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._fd: int | None = None
        self._depth = 0

    @contextlib.contextmanager
    def hold(self):
        self._acquire()
        try:
            yield
        finally:
            self._release()

    def _acquire(self) -> None:
        if self._depth:
            self._depth += 1
            return
        self._fd = _lock_file(self._path)
        self._depth = 1

    def _release(self) -> None:
        self._depth -= 1
        if self._depth:
            return
        fd, self._fd = self._fd, None
        if fd is not None:
            _unlock_file(fd)


def _lock_file(path: Path, *, wait: bool = True) -> int:
    """独占打开并加锁; 超时报明确忙碌错误 (调用方决定拒绝捕获或跳过清理)."""
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o600)
    deadline = time.monotonic() + (WORKSPACE_LOCK_TIMEOUT_S if wait else 0.0)
    while True:
        try:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError:
            if time.monotonic() >= deadline:
                os.close(fd)
                raise RestoreStoreError(
                    "another session is using the workspace restore store; "
                    "capture and cleanup must not overlap") from None
            time.sleep(0.05)


def _unlock_file(fd: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


class RestoreStore:
    """单一工作区的还原点引擎: 捕获汇 + 存储 + 保留是同一实例 (线程安全)."""

    def __init__(self, root: Path, *, data_dir: Path | None = None) -> None:
        self._root = Path(root)
        self._data_dir = Path(data_dir) if data_dir is not None else self._root / ".cicada"
        self._lock = threading.RLock()
        self._workspace_lock = _WorkspaceLock(self._restore_root() / ".lock")
        self._context: _RequestContext | None = None
        # 收尾来源标记写失败时按会话挂起 (见 end_request): 待本会话下一次成功追加时
        # 一并落盘, 期间读取方也按挂起集合如实标注, 不把中断伪称成已完成。
        self._pending_markers: dict[str, list[dict]] = {}
        self._warnings: list[str] = []
        # 已识别尾部中断的会话: 恢复读取照常进行, 但在索引修复前不回收 blob
        # (无法确认该次捕获引用的材料), 也不重复告警。
        self._torn_tails: set[str] = set()

    # ---- 捕获汇 (FileAccess 调用; 均在 FileAccess 队列内, 同步阻塞) ----

    def begin_request(self, request_id: str, epoch_id: str, session_id: str) -> None:
        """请求开始后建立捕获上下文; 请求内缺失上下文属编程错误 (fail-closed)."""
        with self._lock:
            if self._context is not None:
                raise RestoreStoreError(
                    "a restore capture context is already open; overlapping requests "
                    "cannot share one restore point"
                )
            self._context = _RequestContext(
                request_id=str(request_id), epoch_id=str(epoch_id),
                session_id=_checked_session_id(session_id),
            )

    def end_request(self, *, interrupted: bool = False) -> None:
        """清除捕获上下文; 幂等, 可在任何收尾路径重复调用.

        interrupted 为真时先追加一条来源标记行 (无条目): 请求未正常提交即收尾,
        已捕获部分的 before 仍真实可还原, 但该点来源如实标为 interrupted (裁决 4),
        不因部分改动已提交就伪称请求完整完成。

        标记行写失败时不抛出 (收尾路径无从处理), 而是按会话挂起到下次成功写入时补记,
        期间同进程读取仍如实标 interrupted。挂起只在本进程内; 若索引持续不可写直到
        进程结束, 该点的中断标注会随挂起一起丢失 (索引是唯一落盘事实, 写失败时没有
        第二处可记), 这是本设计的已知残留。
        """
        with self._lock:
            context = self._context
            self._context = None
            marker = None
            if context is not None and context.point_id is not None and (
                interrupted or context.noted_seq is None
            ):
                marker = _index_row(
                    context, row=ROW_SETTLE, point_id=context.point_id, kind=KIND_REQUEST,
                    commit_state="unknown", source="interrupted" if interrupted else "unknown",
                    entries=(), seq=None,
                    winerror=None,
                )
            try:
                if context is not None and context.pin is not None:
                    context.pin.close()
                if marker is not None or self._restore_root().is_dir():
                    self._ensure_own_dirs()
                    with self._workspace_lock.hold():
                        if marker is not None:
                            try:
                                self._append_row(marker)
                            except (OSError, RestoreStoreError):
                                # 标记写失败不能抛 (收尾路径无从处理), 但也不能就此伪称
                                # 该点已提交: 挂起待本会话下次成功追加时补记, 期间读取
                                # 方按挂起集合如实标注 (裁决 4)。
                                self._pending_markers.setdefault(
                                    context.session_id, []).append(marker)
                        self._maintain_retention()
            except (OSError, RestoreStoreError) as exc:
                # 另一个会话正在使用存储: 收尾不阻断请求, 标记保持挂起语义。
                if marker is not None:
                    self._pending_markers.setdefault(context.session_id, []).append(marker)
                self._warnings.append(f"restore close deferred: {exc}")

    def _maintain_retention(self) -> None:
        try:
            self._enforce_retention(self._warnings)
        except (OSError, RestoreStoreError) as exc:
            self._warnings.append(f"restore retention failed; materials retained: {exc}")

    def take_warnings(self) -> tuple[str, ...]:
        with self._lock:
            warnings = tuple(self._warnings)
            self._warnings.clear()
            return warnings

    @property
    def active_point_id(self) -> str | None:
        with self._lock:
            return self._context.point_id if self._context is not None else None

    @contextlib.contextmanager
    def _storage_guard(self):
        """写入互斥区间: 先建自有目录 (锁文件在 restore 根内), 再取工作区锁."""
        self._ensure_own_dirs()
        self._check_own(self._restore_root() / ".lock")
        with self._workspace_lock.hold():
            yield

    def capture(self, *, path: str, op: str, before: bytes | None,
                after: bytes) -> CaptureTicket:
        """发布前落盘: before/after blob -> fsync -> 预行 append -> fsync (C2).

        同 (点, 路径) 只保留首份 before 与首份 op; 后续修改重复该 before/op 并更新 after.
        """
        with self._lock, self._storage_guard():
            context = self._context
            if context is None:
                raise RestoreStoreError(
                    "restore capture context is not set; a request must be open before "
                    "edit/write can capture restore points"
                )
            if op not in (OP_CREATE, OP_MODIFY):
                raise RestoreStoreError(f"unknown capture op {op!r}")
            # Windows 路径大小写不产生第二份 before。
            path = path.replace("/", "\\")
            path_key = path.casefold()
            previous = context.captured.get(path_key)
            pending: dict[str, bytes] = {}
            if previous is None:
                if len(context.captured) >= MAX_ENTRIES_PER_POINT:
                    self._mark_availability(context.session_id, context.point_id, INCOMPLETE)
                    raise RestoreStoreError("restore point entry limit reached; file not modified")
                first_before = None if before is None else _sha256(before)
                previous = (op, first_before)
                if before is not None:
                    pending[first_before] = before
            after_sha = _sha256(after)
            pending[after_sha] = after
            if not self._fits_material_quota({sha: len(data) for sha, data in pending.items()},
                                             session_id=context.session_id):
                self._mark_availability(context.session_id, context.point_id, INCOMPLETE)
                raise RestoreStoreError("restore point blob limit reached; file not modified")
            for data in pending.values():
                self._store_blob(data)
            if context.point_id is None:
                point_id = _new_point_id()
                context.pin = self._pin_point(context.session_id, point_id)
                context.point_id = point_id
            entry = StoredEntry(path=path, op=previous[0], before_sha256=previous[1],
                                after_sha256=after_sha, size_bytes=len(after))
            self._append_row(_index_row(
                context, row=ROW_ENTRY, point_id=context.point_id, kind=KIND_REQUEST,
                commit_state="unknown", source="unknown", entries=(entry,), seq=None,
                winerror=None,
            ))
            context.captured[path_key] = previous
            self._maintain_retention()
            return CaptureTicket(
                point_id=context.point_id, relative_path=path, op=previous[0],
                before_sha256=previous[1], after_sha256=after_sha, size_bytes=len(after),
            )

    def settle(self, ticket: CaptureTicket, *, commit_state: str,
               winerror: int | None = None) -> None:
        """发布在同一队列内落定后追加结算行; 失败时预行保持 unknown (不假报)."""
        if commit_state not in COMMIT_STATES:
            raise RestoreStoreError(f"unknown commit state {commit_state!r}")
        with self._lock, self._storage_guard():
            context = self._context
            if context is None:
                raise RestoreStoreError(
                    "cannot settle a restore point without an open request"
                )
            entry = StoredEntry(
                path=ticket.relative_path, op=ticket.op, before_sha256=ticket.before_sha256,
                after_sha256=ticket.after_sha256, size_bytes=ticket.size_bytes,
            )
            self._append_row(_index_row(
                context, row=ROW_SETTLE, point_id=ticket.point_id, kind=KIND_REQUEST,
                commit_state=commit_state,
                source="unknown",
                entries=(entry,), seq=None, winerror=winerror,
            ))

    def note_commit(self, seq: int | None) -> None:
        """请求 commit 取得真实 seq 后补记 (幂等; 不重写 entries, 崩溃遗留点保持 null).

        索引行的 seq 在补记前一律为 null; 补记追加一条无条目的结算行携带真实 seq,
        读取方按点取最后非空 seq。
        """
        with self._lock, self._storage_guard():
            context = self._context
            if context is None or context.point_id is None or seq is None:
                return
            if context.noted_seq == int(seq):
                return
            self._append_row(_index_row(
                context, row=ROW_SETTLE, point_id=context.point_id, kind=KIND_REQUEST,
                commit_state="committed", source="committed", entries=(), seq=int(seq),
                winerror=None,
            ))
            context.noted_seq = int(seq)

    # ---- 读取 (存储事实; 中立 DTO 由查看票投影) ----

    @contextlib.contextmanager
    def backup_restore(self, session_id: str, epoch_id: str | None,
                       source_point: str,
                       paths: tuple[tuple[str, bytes | None, bytes | None], ...]):
        """备份先于发布，并保护材料到还原执行和结算退出。"""
        with contextlib.ExitStack() as lifetime:
            with self._lock, self._storage_guard():
                if self._context is not None:
                    raise RestoreStoreError("request capture is still active")
                context = _RequestContext(None, epoch_id, _checked_session_id(session_id))
                point_id = _new_point_id()
                blobs: dict[str, bytes] = {}
                entries = []
                for path, current, desired in paths:
                    before = _sha256(current) if current is not None else None
                    after = _sha256(desired) if desired is not None else None
                    if current is not None:
                        blobs[before] = current
                    if desired is not None:
                        blobs[after] = desired
                    entries.append(StoredEntry(path, OP_CREATE if before is None else OP_MODIFY,
                                               before, after, len(desired) if desired is not None else 0))
                if not self._fits_material_quota({sha: len(data) for sha, data in blobs.items()},
                                                 session_id=context.session_id):
                    raise RestoreStoreError("restore backup exceeds blob quota")
                for data in blobs.values():
                    self._store_blob(data)
                lifetime.enter_context(self._pin_point(context.session_id, point_id))
                row = _index_row(context, row=ROW_ENTRY, point_id=point_id,
                                 kind=KIND_PRE_RESTORE, commit_state="unknown", source="committed",
                                 entries=tuple(entries), seq=None, winerror=None)
                row["links"] = [source_point]
                self._append_row(row)
                self._maintain_retention()
            yield point_id

    def finish_restore(self, session_id: str, backup_point_id: str, results: tuple) -> None:
        """追加执行事实；不把备份的候选 after 冒称为已经全部发布。"""
        with self._lock, self._storage_guard():
            context = _RequestContext(None, None, _checked_session_id(session_id))
            row = _index_row(context, row=ROW_SETTLE, point_id=backup_point_id,
                             kind=KIND_PRE_RESTORE, commit_state="unknown", source="committed",
                             entries=(), seq=None, winerror=None)
            row["restore_results"] = [
                {"path": r.relative_path, "state": r.state, "winerror": r.winerror}
                for r in results]
            self._append_row(row)
            self._maintain_retention()

    @contextlib.contextmanager
    def import_legacy_material(self, source: RestoreStore, session_id: str, *, repair: bool = False):
        """复制还原材料和索引，与调用方的数据库发布共享目标存储锁。"""
        source_index = source._index_path(session_id)
        source._check_own(source_index)
        target_index = self._index_path(session_id)
        if not source_index.is_file() or (repair and not target_index.is_file()):
            yield
            return
        with self._lock, self._storage_guard():
            self._check_own(target_index)
            raw = source_index.read_bytes()
            source_size = cache(source._blob_size)
            target_size = cache(self._blob_size)
            if repair:
                # 按目标已有索引修补。即使源点另缺一份材料，它仍能提供完好的单个 blob。
                digests = (_legacy_references(raw, lambda _: 0)
                           & _legacy_references(target_index.read_bytes(), lambda _: 0))
            else:
                def combined_size(digest: str) -> int | None:
                    size = target_size(digest)
                    return size if size is not None else source_size(digest)

                digests = _legacy_references(raw, combined_size)
            missing: dict[str, int] = {}
            for digest in digests:
                path = self._blobs_dir() / digest
                self._check_own(path)
                if target_size(digest) is not None:
                    continue
                size = source_size(digest)
                if size is None:
                    if repair:
                        continue
                    raise RestoreStoreError(f"legacy restore material disappeared: {digest}")
                missing[digest] = size
            if missing:
                # 导入尚未发布数据库，不能预先逐出其他目标会话来腾空间。
                if sum((self._stored_blob_sizes() | missing).values()) > BLOB_TOTAL_LIMIT_BYTES:
                    raise RestoreStoreError("legacy restore material exceeds workspace blob quota")
                for digest in sorted(missing):
                    self._store_blob(source.read_blob(digest))
            if not repair:
                staged = target_index.with_name(f".migrate-{uuid.uuid4().hex}")
                try:
                    with staged.open("xb") as handle:
                        handle.write(raw)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(staged, target_index)
                finally:
                    staged.unlink(missing_ok=True)
            yield

    def read_points(self, session_id: str) -> tuple[StoredPoint, ...]:
        """本会话全部还原点, 新→旧; availability 按 blob 核验与条目上限如实标注."""
        with self._lock:
            session = _checked_session_id(session_id)
            rows = self._read_index(session)
            # 补记尚未落盘的来源标记也在本次读取生效: 索引缺行不等于该点已完成,
            # 否则读出的来源会与收尾事实相反 (裁决 4 要求中断如实标注)。
            pending = frozenset(
                marker["point_id"] for marker in self._pending_markers.get(session, ())
                if marker["source"] == "interrupted"
            )
            points = _points_from_rows(rows, self._blob_size, interrupted=pending)
        points.sort(key=lambda point: (point.created_at, point.point_id), reverse=True)
        return tuple(points)

    def read_blob(self, sha256: str) -> bytes:
        """按内容地址读取 blob; 缺失/越界/reparse 一律拒绝 (查看票的只读取数面)."""
        if not _is_sha256(sha256):
            raise RestoreStoreError(f"not a content address: {sha256!r}")
        target = self._blobs_dir() / sha256
        self._check_own(target)
        with target.open("rb") as stream:
            data = stream.read(16 * 1024 * 1024 + 1)
        if len(data) > 16 * 1024 * 1024:
            raise RestoreStoreError("blob exceeds the 16 MiB file limit")
        if _sha256(data) != sha256:
            raise RestoreStoreError(f"blob content does not match its name: {target}")
        return data

    # ---- 保留与清理 (C3) ----

    def maintenance(self) -> tuple[str, ...]:
        """启动机会式清理: 30 天前点 -> 保留限额逐出 -> 回收无引用 blob/临时件.

        只动 restore 根自有文件, 拒绝 reparse/symlink; 单个路径失败保留并告警,
        不换方式绕过. 清理失败不阻断启动, 故本方法不抛出。
        """
        warnings: list[str] = []
        with self._lock:
            if not self._restore_root().is_dir():
                return ()
            try:
                self._check_own(self._restore_root() / ".lock")
                with self._workspace_lock.hold():
                    self._drop_stale_points(warnings)
                    self._enforce_retention(warnings)
            except Exception as exc:  # 清理永不阻断启动; 事实以告警呈现
                warnings.append(f"{self._restore_root()}: maintenance aborted: {exc}")
        return tuple(warnings)

    def _drop_stale_points(self, warnings: list[str]) -> None:
        self._check_own(self._points_dir())
        active = self._active_points()
        cutoff = datetime.now(timezone.utc) - timedelta(days=POINT_MAX_AGE_DAYS)
        for path in sorted(self._points_dir().glob("*.jsonl")):
            try:
                self._check_own(path)
                rows = self._read_index(path.stem)
                if path.stem in self._torn_tails:
                    continue
            except (OSError, RestoreStoreError) as exc:
                warnings.append(f"{path}: {exc}")
                continue
            for point in _points_from_rows(rows, self._blob_size):
                if point.point_id in active:
                    continue
                if datetime.fromisoformat(point.created_at) < cutoff and point.availability != EXPIRED:
                    try:
                        self._mark_availability(path.stem, point.point_id, EXPIRED)
                    except (OSError, RestoreStoreError) as exc:
                        warnings.append(f"{path}: {exc}")

    def _enforce_retention(self, warnings: list[str]) -> None:
        """每会话最近 100 点 + 工作区 blob 总量 ≤512 MiB; 逐出点保留索引行 (标 expired)."""
        retained: list[StoredPoint] = []
        fallback_blobs: dict[str, set[str]] = {}
        self._check_own(self._points_dir())
        self._check_own(self._blobs_dir())
        active = set(self._active_points(warnings))
        active_blobs: set[str] = set()
        unwritable: set[str] = set()
        complete = True
        for path in sorted(self._points_dir().glob("*.jsonl")):
            try:
                rows = self._read_index(path.stem)
                if path.stem in self._torn_tails:
                    # 未登记完整的捕获可能仍引用材料，等索引修复后再回收。
                    complete = False
                    continue
                if active:
                    active_blobs.update(_indexed_blobs(rows, active))
                available = sorted(
                    (point for point in _points_from_rows(
                        rows, self._blob_size, fallback_blobs=fallback_blobs)
                     if point.availability != EXPIRED),
                    key=lambda point: (point.created_at, point.point_id), reverse=True,
                )
                pinned = [point for point in available if point.point_id in active]
                others = [point for point in available if point.point_id not in active]
                slots = max(0, POINT_LIMIT_PER_SESSION - len(pinned))
                retained.extend(pinned)
                retained.extend(others[:slots])
                for index, point in enumerate(others[slots:]):
                    try:
                        self._mark_availability(path.stem, point.point_id, EXPIRED)
                    except (OSError, RestoreStoreError) as exc:
                        warnings.append(f"{point.point_id}: {exc}")
                        retained.extend(others[slots + index:])
                        unwritable.add(path.stem)
                        break  # 标记失败保留该会话剩余点引用计数，继续处理其余可写会话
            except (OSError, RestoreStoreError) as exc:
                # 读不出的索引不等于没有引用: 此时回收 blob 会把仍被引用的内容删掉,
                # 故放弃本次回收, 只如实告警 (逐出判定也不完整, 一并放弃)。
                complete = False
                warnings.append(f"{path}: {exc}")
        if not complete:
            for stale in sorted(self._points_dir().glob(".tmp-*")):
                self._delete_own_file(stale, warnings)
            return
        # 超限从最旧点逐出: 用量按"保留集中 distinct blob"计, 共享 blob 只算一次。
        # C3 约束的是工作区 blob 总量, 而按各点 total_bytes 累加会把被 N 个点共享的
        # blob 重复计费, 于是远未到限额就逐出 (全共享时逐出更不释放任何字节)。
        retained.sort(key=lambda point: (point.created_at, point.point_id))
        counts = dict.fromkeys(active_blobs, 1)
        sizes = {sha: self._blob_size(sha) or 0 for sha in active_blobs}
        point_blobs = {
            point.point_id: _point_blobs(point).union(fallback_blobs.get(point.point_id, ()))
            for point in retained
        }
        for point in retained:
            for sha in point_blobs[point.point_id]:
                counts[sha] = counts.get(sha, 0) + 1
                if sha not in sizes:
                    sizes[sha] = self._blob_size(sha) or 0
        total = sum(sizes.values())
        for point in retained:
            if total <= BLOB_TOTAL_LIMIT_BYTES:
                break
            if point.point_id in active or point.session_id in unwritable:
                continue
            try:
                self._mark_availability(point.session_id, point.point_id, EXPIRED)
            except (OSError, RestoreStoreError) as exc:
                warnings.append(f"{point.point_id}: {exc}")
                unwritable.add(point.session_id)
                continue  # 标记失败保留该点引用计数，不得回收仍可能可用的材料
            for sha in point_blobs[point.point_id]:
                counts[sha] -= 1
                if counts[sha] == 0:
                    total -= sizes[sha]
        referenced = {sha for sha, count in counts.items() if count > 0}
        self._delete_unreferenced_blobs(referenced, warnings)
        for stale in sorted(self._points_dir().glob(".tmp-*")):
            self._delete_own_file(stale, warnings)

    def _delete_unreferenced_blobs(self, referenced: set[str], warnings: list[str]) -> None:
        for target in sorted(self._blobs_dir().glob("*")):
            if not _is_sha256(target.name) and not target.name.startswith(".tmp-"):
                continue
            if target.name in referenced:
                continue
            self._delete_own_file(target, warnings)

    def _index_writable(self, session_id: str) -> bool:
        path = self._index_path(session_id)
        try:
            self._check_own(path)
            with open(path, "r+b"):
                return True
        except (OSError, RestoreStoreError):
            return False

    def _mark_availability(self, session_id: str, point_id: str | None, state: str) -> None:
        if point_id is None:
            return
        rows = self._read_index(session_id)
        head = next((row for row in rows if row["point_id"] == point_id), None)
        if head is None:
            raise RestoreStoreError("cannot mark a missing restore point")
        marker = {**head, "row": ROW_SETTLE, "entries": [], "seq": None,
                  "commit_state": "unknown", "source": "unknown", "winerror": None,
                  "availability": state}
        self._append_row(marker)

    def _active_points(self, warnings: list[str] | None = None) -> dict[str, str]:
        """工作区锁内探测请求期点锁；进程退出后 OS 自动解除点锁。"""
        active: dict[str, str] = {}
        for path in self._points_dir().glob(".active-*"):
            session_id, _, point_id = path.name.removeprefix(".active-").partition(".")
            if not point_id or not _SESSION_ID.fullmatch(session_id):
                continue
            self._check_own(path)
            try:
                fd = _lock_file(path, wait=False)
            except RestoreStoreError:
                active[point_id] = session_id
            else:
                _unlock_file(fd)
                if warnings is not None:
                    self._delete_own_file(path, warnings)
        return active

    def _pin_point(self, session_id: str, point_id: str) -> BinaryIO:
        pin = self._points_dir() / f".active-{session_id}.{point_id}"
        self._check_own(pin)
        return os.fdopen(_lock_file(pin), "rb", buffering=0)

    def _fits_material_quota(self, sizes: dict[str, int], *,
                             session_id: str | None = None) -> bool:
        """写入前计入在用材料；超额时先实际完成可回收逐出，按真实磁盘占用准入。"""
        active = self._active_points()
        point_ids = set(active)
        pinned = set()
        for active_session in set(active.values()):
            pinned.update(_indexed_blobs(self._read_index(active_session), point_ids))
        pinned_bytes = sum(self._blob_size(sha) or 0 for sha in pinned - sizes.keys())
        if sum(sizes.values()) + pinned_bytes > BLOB_TOTAL_LIMIT_BYTES:
            return False
        if sum((self._stored_blob_sizes() | sizes).values()) <= BLOB_TOTAL_LIMIT_BYTES:
            return True
        if session_id is not None:
            target_index = self._index_path(session_id)
            self._check_own(target_index)
            if target_index.exists() and not self._index_writable(session_id):
                raise RestoreStoreError(f"cannot append the restore index {target_index}")
        return self._reclaim_for_quota(sizes, active)

    def _reclaim_for_quota(self, sizes: dict[str, int], active: dict[str, str]) -> bool:
        """超额写入前实际回收空间；无法完成逐出时保留既有材料并返回 False。"""
        retained: list[StoredPoint] = []
        fallback_blobs: dict[str, set[str]] = {}
        self._check_own(self._points_dir())
        self._check_own(self._blobs_dir())
        active_ids = set(active)
        active_blobs: set[str] = set()
        for path in sorted(self._points_dir().glob("*.jsonl")):
            try:
                rows = self._read_index(path.stem)
            except (OSError, RestoreStoreError):
                return False  # 回收也会保留这些材料，不能预支可回收空间。
            if path.stem in self._torn_tails:
                return False
            if active_ids:
                active_blobs.update(_indexed_blobs(rows, active_ids))
            retained.extend(
                point for point in _points_from_rows(
                    rows, self._blob_size, fallback_blobs=fallback_blobs)
                if point.availability != EXPIRED
            )
        retained.sort(key=lambda point: (point.created_at, point.point_id))
        counts = dict.fromkeys(active_blobs | sizes.keys(), 1)
        point_blobs = {
            point.point_id: _point_blobs(point).union(fallback_blobs.get(point.point_id, ()))
            for point in retained
        }
        for point in retained:
            for sha in point_blobs[point.point_id]:
                counts[sha] = counts.get(sha, 0) + 1
        # 先清理已无引用的材料；若空间已足够则不动任何有效还原点。
        self._delete_unreferenced_blobs({sha for sha, count in counts.items() if count > 0},
                                        self._warnings)
        disk_and_new = self._stored_blob_sizes() | sizes
        total = sum(disk_and_new.values())
        if total <= BLOB_TOTAL_LIMIT_BYTES:
            return True
        # 逐出前先核对可写会话足以腾出空间，避免部分逐出后仍超额拒绝。
        writable = cache(self._index_writable)
        sim_counts = dict(counts)
        sim_total = total
        to_evict: list[StoredPoint] = []
        for point in retained:
            if sim_total <= BLOB_TOTAL_LIMIT_BYTES:
                break
            if point.point_id in active_ids or not writable(point.session_id):
                continue
            to_evict.append(point)
            for sha in point_blobs[point.point_id]:
                sim_counts[sha] -= 1
                if sim_counts[sha] == 0:
                    sim_total -= disk_and_new.get(sha, 0)
        if sim_total > BLOB_TOTAL_LIMIT_BYTES:
            return False
        for point in to_evict:
            try:
                self._mark_availability(point.session_id, point.point_id, EXPIRED)
            except (OSError, RestoreStoreError) as exc:
                self._warnings.append(f"{point.point_id}: {exc}")
                break  # 标记失败保留该点材料，改按实际磁盘占用重判。
            for sha in point_blobs[point.point_id]:
                counts[sha] -= 1
        self._delete_unreferenced_blobs({sha for sha, count in counts.items() if count > 0},
                                        self._warnings)
        return sum((self._stored_blob_sizes() | sizes).values()) <= BLOB_TOTAL_LIMIT_BYTES

    def _stored_blob_sizes(self) -> dict[str, int]:
        with os.scandir(self._blobs_dir()) as blobs:
            return {entry.name: entry.stat(follow_symlinks=False).st_size for entry in blobs
                    if (_is_sha256(entry.name) or entry.name.startswith(".tmp-"))
                    and entry.is_file(follow_symlinks=False)}

    # ---- 存储细节 ----

    def _restore_root(self) -> Path:
        return self._data_dir / "restore"

    def _blobs_dir(self) -> Path:
        return self._restore_root() / "blobs"

    def _points_dir(self) -> Path:
        return self._restore_root() / "points"

    def _index_path(self, session_id: str) -> Path:
        return self._points_dir() / f"{_checked_session_id(session_id)}.jsonl"

    def _check_own(self, path: Path) -> None:
        """只接受 restore 根内、且链上无 reparse/symlink 的路径."""
        root = self._restore_root()
        if path != root and root not in path.parents:
            raise RestoreStoreError(f"path is outside the restore root: {path}")
        reparse = _reparse_in_chain(self._data_dir, path)
        if reparse is not None:
            raise RestoreStoreError(f"refusing to follow a reparse point: {reparse}")

    def _ensure_own_dirs(self) -> None:
        for path in (self._restore_root(), self._blobs_dir(), self._points_dir()):
            self._check_own(path)
            try:
                path.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise RestoreStoreError(f"cannot create {path}: {exc}") from exc
            self._check_own(path)

        # 自有数据根内的忽略文件避免改用户 Git 配置/索引，也适用于全新工作区。
        ignore = self._restore_root() / ".gitignore"
        self._check_own(ignore)
        if ignore.exists():
            if ignore.read_bytes() != b"*\n":
                raise RestoreStoreError("restore data ignore file has unexpected content")
        else:
            with open(ignore, "xb") as handle:
                handle.write(b"*\n")
                handle.flush()
                os.fsync(handle.fileno())

    def _store_blob(self, data: bytes) -> str:
        """内容寻址落盘: 临时名 + 同卷原子 rename; 同名先核验内容再复用 (幂等)."""
        digest = _sha256(data)
        self._ensure_own_dirs()
        target = self._blobs_dir() / digest
        self._check_own(target)
        if target.is_file():
            try:
                if target.stat().st_size == len(data) and _sha256(target.read_bytes()) == digest:
                    return digest
            except OSError:
                pass
        temporary = self._blobs_dir() / f".tmp-{uuid.uuid4().hex}"
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
            fd = os.open(temporary, flags)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        except BaseException:
            try:
                temporary.unlink()
            except OSError:
                pass
            raise
        return digest

    def _append_row(self, row: dict) -> None:
        """追加一行严格 JSON 并 fsync; 失败向上抛, 由捕获路径映射为 not_written."""
        path = self._index_path(row["session_id"])
        self._ensure_own_dirs()
        self._check_own(path)
        self._write_line(path, row)
        # 本会话此前挂起的收尾来源标记借这次成功写入一并补记 (裁决 4 的如实标注);
        # 补记失败不影响本次追加的结果, 挂起保留到下次。
        self._flush_pending_markers(row["session_id"])

    def _write_line(self, path: Path, row: dict) -> None:
        line = json.dumps(row, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
        try:
            try:
                handle = open(path, "r+b")
            except FileNotFoundError:
                handle = open(path, "w+b")
            with handle:
                self._repair_tail(handle, path)
                handle.seek(0, os.SEEK_END)
                handle.write((line + "\n").encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            raise RestoreStoreError(f"cannot append the restore index {path}: {exc}") from exc

    def _repair_tail(self, handle, path: Path) -> None:
        """写入前修复文件尾: 未写完的半行截掉, 完整记录只缺换行时补回行边界.

        崩溃可能留下缺尾换行的完整记录, 也可能留下写到一半的行。前者补换行即可;
        后者若只补换行, 它会变成读取方无法解析的内部行, 整个会话再次被阻断——
        故先按最后行边界截断, 并结束该会话的"尾部中断"标记 (索引已修复)。
        """
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            return
        handle.seek(0)
        data = handle.read()
        cut = data.rfind(b"\n") + 1
        tail = data[cut:]
        if not tail:
            return
        if _decode_row(tail) is not None:
            handle.seek(0, os.SEEK_END)
            handle.write(b"\n")
            return
        handle.seek(cut)
        handle.truncate()
        handle.flush()
        os.fsync(handle.fileno())
        self._torn_tails.discard(path.stem)
        self._warnings.append(
            f"{path}: discarded an interrupted trailing restore index row before appending; "
            "earlier restore points are intact")

    def _flush_pending_markers(self, session_id: str) -> None:
        """把挂起的来源标记补写进索引; 失败保留挂起 (读取方仍按挂起集合标注)."""
        pending = self._pending_markers.get(session_id)
        if not pending:
            return
        try:
            path = self._index_path(session_id)
            self._ensure_own_dirs()
            self._check_own(path)
            for marker in list(pending):
                self._write_line(path, marker)
        except (OSError, RestoreStoreError):
            # 可能已部分写入, 故保留全部挂起: 重写属幂等 (空条目结算行只携带来源)。
            return
        self._pending_markers.pop(session_id, None)

    def _read_index(self, session_id: str) -> list[dict]:
        path = self._index_path(session_id)
        self._check_own(path)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            self._torn_tails.discard(session_id)
            return []
        except OSError as exc:
            raise RestoreStoreError(f"cannot read the restore index {path}: {exc}") from exc
        rows: list[dict] = []
        segments = raw.split(b"\n")
        torn = False
        for index, line in enumerate(segments):
            if not line.strip():
                continue
            row = _decode_row(line)
            if row is not None:
                rows.append(row)
                continue
            # 崩溃可能留下写到一半的末行 (没有行边界)。可识别的尾部中断不阻断会话:
            # 之前完整记录照常返回, 该段留待下一次写入前截掉; 内部坏行仍整体报错。
            if index == len(segments) - 1 and not raw.endswith(b"\n"):
                torn = True
                continue
            raise RestoreStoreError(f"unreadable restore index row: {path}; materials retained")
        if torn:
            self._note_torn_tail(session_id, path)
        else:
            self._torn_tails.discard(session_id)
        return rows

    def _note_torn_tail(self, session_id: str, path: Path) -> None:
        """记录一次尾部中断恢复; 同一会话只告警一次 (读取路径会被反复调用)."""
        if session_id in self._torn_tails:
            return
        self._torn_tails.add(session_id)
        self._warnings.append(
            f"{path}: ignored an interrupted trailing restore index row; earlier restore "
            "points are intact and their materials are retained")

    def _delete_own_file(self, path: Path, warnings: list[str]) -> None:
        try:
            self._check_own(path)
            if path.parent not in (self._blobs_dir(), self._points_dir()):
                raise RestoreStoreError(f"refusing to delete outside the restore files: {path}")
            path.unlink(missing_ok=True)
        except (OSError, RestoreStoreError) as exc:
            warnings.append(f"{path}: {exc}")

    def _blob_size(self, sha256: str) -> int | None:
        """blob 实际字节数; 缺失/不可读返回 None (调用方标 expired, 不伪装可还原)."""
        try:
            path = self._blobs_dir() / sha256
            self._check_own(path)
            info = path.stat()
            if not stat.S_ISREG(info.st_mode) or info.st_size > 16 * 1024 * 1024:
                return None
            return len(self.read_blob(sha256))
        except (OSError, RestoreStoreError):
            return None


def _index_row(context: _RequestContext, *, row: str, point_id: str, kind: str,
               commit_state: str, source: str, entries: tuple[StoredEntry, ...],
               seq: int | None, winerror: int | None) -> dict:
    record = {
        "version": INDEX_VERSION, "row": row, "point_id": point_id, "kind": kind,
        "request_id": context.request_id, "seq": seq, "epoch_id": context.epoch_id,
        "session_id": context.session_id, "created_at": _now_iso(), "source": source,
        "commit_state": commit_state,
        "entries": [
            {"path": entry.path, "op": entry.op, "before_sha256": entry.before_sha256,
             "after_sha256": entry.after_sha256, "size_bytes": entry.size_bytes}
            for entry in entries
        ],
        "links": None,
    }
    # winerror 只属结算行 (C3 行字段): 预行在发布前落盘, 此时尚无发布结果
    if row == ROW_SETTLE:
        record["winerror"] = winerror
    return record


def _points_from_rows(rows: list[dict], blob_size,
                      interrupted: frozenset[str] = frozenset(), *,
                      fallback_blobs: dict[str, set[str]] | None = None) -> list[StoredPoint]:
    """按 point_id 聚合: 同(点,路径)取最后一行, not_written 结算行的条目不出现.

    interrupted 是尚未补记落盘的收尾来源标记所在点: 这些点的来源强制标 interrupted,
    否则索引缺行会让中断请求被读成已完成 (标记写失败属收尾期 IO 故障, 不得 fail-open)。
    """
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["point_id"], []).append(row)
    points: list[StoredPoint] = []
    for point_id, group in grouped.items():
        head = group[0]
        entries: dict[str, StoredEntry] = {}
        # 每条存活条目的来源行状态: 点级 commit_state 由最终暴露的条目决定, 否则会出现
        # "点标 not_written 却仍列出已提交条目"的自相矛盾 (多个改动同一请求内成败混合时)。
        entry_state: dict[str, str] = {}
        # 已确认生效的条目 (committed 结算行给出): not_written 结算行表示该次改动没有
        # 发生, 故撤掉它自己的条目——若同一路径此前已有确认生效的改动, 回退到那一份,
        # 不能连先前真实发生的修改一起丢掉 (否则请求确实改过的文件反而不可还原)。
        confirmed: dict[str, StoredEntry] = {}
        seq: int | None = None
        # source: interrupted 一旦出现即吸收 (中断是点的事实, 不得被此前的 committed
        # 结算行掩盖, 裁决 4); 否则出现 committed 即为 committed; 只有预行时为 unknown。
        source = "unknown"
        # winerror 分两个口: 只有"点的可还原条目"来源行 (或点内无条目时) 的失败码才写进
        # 点级 DTO——否则会出现"点标 committed 却带 183"这种与自身条目相反的画面;
        # 被撤掉的 not_written 条目其失败码仍留在索引行供取证, 只是不进点级标签。
        winerror: int | None = None
        winerror_any: int | None = None
        availability_marker: str | None = None
        for row in group:
            if row.get("availability") == EXPIRED:
                availability_marker = EXPIRED
            elif row.get("availability") == INCOMPLETE and availability_marker != EXPIRED:
                availability_marker = INCOMPLETE
            if row["seq"] is not None:
                seq = row["seq"]
            if row["source"] == "interrupted":
                source = "interrupted"
            elif row["source"] == "committed" and source != "interrupted":
                source = "committed"
            if row["row"] == ROW_SETTLE and row.get("winerror") is not None:
                # 补记行不带 winerror: 只被真实携带值的行覆盖, 不把已有失败码抹成 None。
                winerror_any = row["winerror"]
            not_written = row["commit_state"] == "not_written"
            for item in row["entries"]:
                path = item["path"].replace("/", "\\")
                key = path.casefold()
                if key in entries:
                    path = entries[key].path
                if not_written:
                    previous = confirmed.get(key)
                    if previous is None:
                        entries.pop(key, None)
                        entry_state.pop(key, None)
                    else:
                        entries[key] = previous
                        entry_state[key] = "committed"
                    continue
                entry = StoredEntry(
                    path=path, op=item["op"], before_sha256=item["before_sha256"],
                    after_sha256=item["after_sha256"], size_bytes=item["size_bytes"],
                )
                entries[key] = entry
                entry_state[key] = row["commit_state"]
                if row["row"] == ROW_SETTLE and row.get("winerror") is not None:
                    winerror = row["winerror"]
                if row["row"] == ROW_SETTLE and row["commit_state"] == "committed":
                    confirmed[key] = entry
        if fallback_blobs is not None:
            # 另一实例也能从索引看出尚未确定的发布。若它结算为 not_written，
            # 可见条目将回到最近一次已提交版本；回收时须计入这份材料。
            fallback_blobs[point_id] = {
                entry.after_sha256 for key, entry in confirmed.items()
                if entry_state[key] == "unknown" and entry.after_sha256 is not None
            }
        ordered = tuple(entries.values())[:MAX_ENTRIES_PER_POINT]
        # 尚未补记落盘的收尾标记 (标记写失败): 索引缺行不得让中断读成已完成。
        if point_id in interrupted:
            source = "interrupted"
        # 条目全部来自已提交结算行才算 committed; 有仅预行 (unknown) 的条目则为 unknown;
        # 无条目时退回行序判定 (如只有 not_written 行或被中断的空点)。
        states = {entry_state[entry.path.casefold()] for entry in ordered}
        if ordered:
            commit_state = "committed" if states == {"committed"} else "unknown"
        else:
            commit_state = _point_commit_state(group)
            winerror = winerror_any
        total = 0
        expired = False
        for sha in {sha for entry in ordered for sha in (entry.before_sha256, entry.after_sha256)
                    if sha is not None}:
            size = blob_size(sha)
            if size is None:
                expired = True
            else:
                total += size
        if expired or availability_marker == EXPIRED:
            availability = EXPIRED
        elif len(entries) > MAX_ENTRIES_PER_POINT or availability_marker == INCOMPLETE:
            availability = INCOMPLETE
        else:
            availability = AVAILABLE
        points.append(StoredPoint(
            point_id=point_id, kind=head["kind"], request_id=head["request_id"], seq=seq,
            epoch_id=head["epoch_id"], session_id=head["session_id"],
            created_at=head["created_at"], source=source,
            commit_state=commit_state, availability=availability,
            entries=ordered, total_bytes=total, winerror=winerror,
            links=tuple(head["links"] or ()),
        ))
    return points


def _legacy_references(raw: bytes, blob_size) -> set[str]:
    # 保留原索引字节供恢复诊断。只复制有效记录所引用的材料。
    rows = [row for line in raw.split(b"\n") if (row := _decode_row(line)) is not None]
    fallback_blobs: dict[str, set[str]] = {}
    points = _points_from_rows(rows, blob_size, fallback_blobs=fallback_blobs)
    return {sha for point in points if point.availability != EXPIRED
            for sha in _point_blobs(point) | fallback_blobs[point.point_id]
            if blob_size(sha) is not None}


def _indexed_blobs(rows: list[dict], point_ids: set[str]) -> set[str]:
    # 一个请求可在未写入后用同一份 before 重试；请求期保留索引行中的材料。
    return {
        sha for row in rows if row["point_id"] in point_ids for entry in row["entries"]
        for sha in (entry["before_sha256"], entry["after_sha256"]) if sha is not None
    }


def _point_blobs(point: StoredPoint) -> set[str]:
    """该点引用的 distinct blob (before/after 去重), 供保留用量与回收判定."""
    return {
        sha for entry in point.entries
        for sha in (entry.before_sha256, entry.after_sha256) if sha is not None
    }


def _point_commit_state(group: list[dict]) -> str:
    """点级提交状态取最后一个带条目的结算行; 只有预行时为 unknown."""
    state = "unknown"
    for row in group:
        if row["entries"] and row["commit_state"] != "unknown":
            state = row["commit_state"]
    return state


def restore_plugin() -> PluginDefinition:
    """coding-restore 插件: 依赖 coding.workspace, 提供 coding.restore 捕获汇.

    只有持久会话 + restore_capture 开启的组合才装配; 非持久/关闭捕获时不安装
    捕获汇, edit/write 行为与既有完全一致 (C2)。
    """

    def setup(ctx: PluginContext) -> None:
        workspace: Workspace = ctx.require("coding.workspace")
        store = RestoreStore(workspace.root, data_dir=workspace.data_dir)
        workspace.install_restore_capture(store)
        ctx.provide(RESTORE_CAPABILITY, store)

    return PluginDefinition(
        name="coding-restore",
        setup=setup,
        provides=frozenset({RESTORE_CAPABILITY}),
        requires=frozenset({"coding.workspace"}),
    )

"""进程内文件访问 Module: 稳定读取、版本依据、队列化可靠修改与真实提交结果.

职责 (ADR 0010 / 契约 C1-C4):
- read: 句柄稳定读取 + 成功结果的进程内版本登记 (4096 LRU, 不存正文);
- mutate(edit/write): 同路径队列内核对依据 -> 纯字节 transform -> 独占暂存 -> 单次原生发布,
  区分 not_written / committed / unknown; 协程取消不掩盖已写事实;
  write 对不存在的目标以 MoveFileExW flags=0 创建, 同名竞争不覆盖;
- 版本依据只在当前进程内有效, 不接受模型/ToolResult/存储输入, 不持久化.

请求还原点触点 (request-snapshot-revert C1/C2, 只增两处):
- 可选捕获汇 (Workspace.capture_sink, 默认 None): 发布前捕获 before/after 字节并落盘,
  失败即拒绝本次修改 (not_written/restore_capture_failed), 不静默产生不可还原改动;
- 按路径失效读取依据入口 (invalidate_read_basis): 还原写回后由应用显式失效, 不绕过版本防御.
两处都不改本模块的公开语义: 无捕获汇时行为与既有逐位一致.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import os
import stat
import threading
import uuid
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Protocol, runtime_checkable

from cicada.plugins.coding import file_commit_windows as native
from cicada.plugins.coding.workspace import PathNotAllowedError, Workspace

if TYPE_CHECKING:
    from cicada.core.cancel import CancelToken

MAX_FILE_BYTES = 16 * 1024 * 1024  # 原文件与 UTF-8 结果各自的硬上限
REGISTRY_LIMIT = 4096

STATE_NOT_WRITTEN = "not_written"
STATE_COMMITTED = "committed"
STATE_UNKNOWN = "unknown"

# C4: 捕获失败是本次修改的原因, 不伪装成版本冲突/发布失败
REASON_RESTORE_CAPTURE_FAILED = "restore_capture_failed"


@dataclass(frozen=True)
class CaptureTicket:
    """一次捕获的回执: 判据是内容哈希与聚合身份, 不携带正文."""

    point_id: str
    relative_path: str
    op: str  # create | modify
    before_sha256: str | None
    after_sha256: str | None
    size_bytes: int


@runtime_checkable
class CaptureSink(Protocol):
    """可选捕获汇 (Workspace.capture_sink, 默认 None); 声明发布路径实际调用的两个方法.

    两个方法都是同步阻塞调用, 在 FileAccess 队列内、发布前/发布后执行。
    capture 异常拒绝发布；settle 异常保留预行 unknown，不改写已发生的发布事实。
    """

    def capture(self, *, path: str, op: str, before: bytes | None,
                after: bytes) -> CaptureTicket: ...

    def settle(self, ticket: CaptureTicket, *, commit_state: str,
               winerror: int | None = None) -> None: ...


# 登记失效 (需重读) 的结果; not_written 的可预期拒绝不动登记
_INVALIDATING_REASONS = frozenset({"version_conflict", "conflict_at_commit", "current_unverified"})
_INVALIDATING_STATES = frozenset({STATE_UNKNOWN})


class FileAccessError(Exception):
    """读取失败: 不存在/目录/权限/读取过程不稳定."""


class MutationRejected(Exception):
    """发布前的可预期拒绝 (非法编辑/非 UTF-8), 由 transform 抛出, 映射为未提交."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


@dataclass(frozen=True)
class FileStamp:
    """版本依据小记录: 身份 (dev/ino) 与字节 (sha256) 同时一致才算相符."""

    key: str  # canonical casefold 路径
    st_dev: int
    st_ino: int
    st_size: int
    st_mtime_ns: int
    sha256: str

    def identity(self) -> tuple[int, int]:
        return (self.st_dev, self.st_ino)


@dataclass(frozen=True)
class ReadSnapshot:
    canonical_path: str
    data: bytes  # 完整原始字节; 只在本次处理期间保留, 不进入登记
    stamp: FileStamp


@dataclass(frozen=True)
class MutationOutcome:
    """真实提交结果: committed 是历史事实, current_matches 是当前核对."""

    state: str
    reason: str
    canonical_path: str
    current_matches: bool | None
    caller_cancelled: bool
    winerror: int | None
    retained_paths: tuple[str, ...] = ()
    cleanup_warning: str | None = None
    message: str = ""
    before_stamp: FileStamp | None = None
    after_stamp: FileStamp | None = None


def _outcome(
    state: str, reason: str, canonical_path: str, message: str, *,
    current_matches: bool | None = None, caller_cancelled: bool = False,
    winerror: int | None = None, retained_paths: tuple[str, ...] = (),
    cleanup_warning: str | None = None,
    before_stamp: FileStamp | None = None, after_stamp: FileStamp | None = None,
) -> MutationOutcome:
    return MutationOutcome(
        state=state, reason=reason, canonical_path=canonical_path, message=message,
        current_matches=current_matches, caller_cancelled=caller_cancelled,
        winerror=winerror, retained_paths=retained_paths, cleanup_warning=cleanup_warning,
        before_stamp=before_stamp, after_stamp=after_stamp,
    )


def _read_all(path: Path) -> bytes:
    chunks = []
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            chunks.append(chunk)
    return b"".join(chunks)


class FileAccess:
    """由 Workspace 持有的单一实例; 登记仅进程内, 队列复用 Workspace 同路径锁."""

    def __init__(self, workspace: Workspace) -> None:
        self._workspace = workspace
        self._registry: OrderedDict[str, FileStamp] = OrderedDict()

    # ---- 读取 ----

    async def read(self, raw_path: str, cancel: CancelToken) -> ReadSnapshot:
        """稳定读取: 句柄 fstat 前后与路径核对一致才返回完整字节快照 (线程执行不阻塞事件循环)."""
        cancel.throw_if_cancelled()
        path = self._workspace.resolve(raw_path).resolve()
        snapshot = await asyncio.to_thread(self._stable_read, path)
        cancel.throw_if_cancelled()
        return snapshot

    def remember_read(self, snapshot: ReadSnapshot) -> None:
        """成功生成 read 结果后登记版本依据 (调用前后不得插入 await)."""
        self._remember(snapshot.stamp)

    def invalidate_read_basis(self, raw_paths: Iterable[str]) -> tuple[str, ...]:
        """按路径失效读取版本依据 (还原写回后调用); 返回实际失效的 canonical 路径.

        下次编辑必须重新 read, 不绕过既有版本防御; 只有登记项被移除, 不影响其他路径.
        路径按 canonical 小写 key 归一, 与本模块写路径同一口径。
        """
        invalidated: list[str] = []
        for raw in raw_paths:
            try:
                key = str(self._workspace.resolve_for_write(raw)).casefold()
            except PathNotAllowedError:
                key = str(self._workspace.resolve(raw)).casefold()
            if self._registry.pop(key, None) is not None:
                invalidated.append(key)
        return tuple(invalidated)

    def _remember(self, stamp: FileStamp) -> None:
        self._registry[stamp.key] = stamp
        self._registry.move_to_end(stamp.key)
        while len(self._registry) > REGISTRY_LIMIT:
            self._registry.popitem(last=False)

    def _stable_read(self, path: Path) -> ReadSnapshot:
        try:
            before = os.stat(path)
            if stat.S_ISDIR(before.st_mode):
                raise FileAccessError(f"path is a directory: {path}")
            if not stat.S_ISREG(before.st_mode):
                raise FileAccessError(f"path is not a regular file: {path}")
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        except FileAccessError:
            raise
        except FileNotFoundError:
            raise FileAccessError(f"file not found: {path}") from None
        except OSError as exc:
            raise FileAccessError(f"cannot read {path}: {exc}") from exc
        try:
            opened = os.fstat(fd)
            chunks: list[bytes] = []
            while chunk := os.read(fd, 1 << 20):
                chunks.append(chunk)
            closed = os.fstat(fd)
        except OSError as exc:
            raise FileAccessError(f"cannot read {path}: {exc}") from exc
        finally:
            os.close(fd)
        try:
            after = os.stat(path)
        except OSError as exc:
            raise FileAccessError(f"cannot re-check {path}: {exc}") from exc
        identity = (opened.st_dev, opened.st_ino)
        stable = (
            (before.st_dev, before.st_ino) == identity
            and (closed.st_dev, closed.st_ino) == identity
            and (after.st_dev, after.st_ino) == identity
        )
        data = b"".join(chunks)
        stable = stable and all(
            (info.st_size, info.st_mtime_ns) == (opened.st_size, opened.st_mtime_ns)
            for info in (before, closed, after)
        ) and len(data) == opened.st_size
        if not stable:
            raise FileAccessError(f"file changed while being read: {path}; read it again")
        stamp = FileStamp(
            key=str(path).casefold(),
            st_dev=opened.st_dev, st_ino=opened.st_ino,
            st_size=opened.st_size, st_mtime_ns=opened.st_mtime_ns,
            sha256=hashlib.sha256(data).hexdigest(),
        )
        return ReadSnapshot(canonical_path=str(path), data=data, stamp=stamp)

    # ---- 修改 ----

    async def mutate(
        self,
        raw_path: str,
        transform: Callable[[bytes | None], bytes],
        cancel: CancelToken,
        *,
        mode: Literal["edit", "write"],
    ) -> MutationOutcome:
        """队列化可靠修改; 外层协程取消不泛化真实结果 (契约 C2)."""
        if mode not in ("edit", "write"):
            raise ValueError(f"unknown mutation mode {mode!r}")
        stop = threading.Event()
        cancelled = threading.Event()  # caller_cancelled 记录, loop 线程读写

        def note_cancelled() -> None:
            cancelled.set()
            stop.set()

        def on_caller_cancel() -> None:
            note_cancelled()
            cancel.cancel()

        watcher = asyncio.create_task(self._watch_cancel_token(cancel, note_cancelled))
        try:
            outcome = await self._workspace.mutate(
                self._workspace.resolve(raw_path),
                lambda: self._mutation_worker(raw_path, transform, stop, mode=mode),
                preserve_result_on_cancel=True,
                on_caller_cancel=on_caller_cancel,
            )
        finally:
            # 已取得真实结果后回收 watcher: 二次取消不得让结果被泛化取消吞掉
            watcher.cancel()
            while True:
                try:
                    await asyncio.shield(asyncio.gather(watcher, return_exceptions=True))
                    break
                except asyncio.CancelledError:
                    on_caller_cancel()
                    current = asyncio.current_task()
                    if current is not None and current.cancelling():
                        current.uncancel()
        if outcome is None:
            # 排队中取消: op 未启动, 令牌已设置
            return _outcome(
                STATE_NOT_WRITTEN, "cancelled_before_commit",
                str(self._workspace.resolve(raw_path)),
                "cancelled while waiting for the per-file queue; file not modified",
                caller_cancelled=True,
            )
        if cancelled.is_set():
            outcome = dataclasses.replace(outcome, caller_cancelled=True)
        return outcome

    @staticmethod
    async def _watch_cancel_token(cancel: CancelToken, on_cancelled: Callable[[], None]) -> None:
        if cancel.cancelled:
            on_cancelled()
            return
        await cancel.wait()
        on_cancelled()

    async def _mutation_worker(
        self,
        raw_path: str,
        transform: Callable[[bytes | None], bytes],
        stop: threading.Event,
        *,
        mode: Literal["edit", "write"],
    ) -> MutationOutcome:
        """持有同路径队列: 核对依据 -> transform -> 线程内暂存与发布."""
        verb = "writing" if mode == "write" else "editing"
        if stop.is_set():
            return _outcome(
                STATE_NOT_WRITTEN, "cancelled_before_commit",
                str(self._workspace.resolve(raw_path)),
                "cancelled before verification; file not modified", caller_cancelled=True,
            )
        try:
            target = self._workspace.resolve_for_write(raw_path)
        except PathNotAllowedError as exc:
            return _outcome(STATE_NOT_WRITTEN, "unsupported_target",
                            str(self._workspace.resolve(raw_path)), str(exc))
        original = self._workspace.resolve(raw_path)
        key = str(target).casefold()
        # reserved staging 不允许 edit/write (C3): unknown 保留材料是证据
        reserved_staging = self._workspace.data_dir / "mutations"
        if target == reserved_staging or reserved_staging in target.parents:
            return _outcome(
                STATE_NOT_WRITTEN, "unsupported_target", str(target),
                f"target is inside the reserved mutation staging area: {target}",
            )

        try:
            target_stat = target.stat()
        except FileNotFoundError:
            entry = self._registry.pop(key, None)
            if entry is not None:
                # 读到的原件已删除: 本次意图不能转创建 (C1); 失效后独立 write 可新建
                return _outcome(
                    STATE_NOT_WRITTEN, "version_conflict", str(target),
                    f"file was deleted after it was last read: {target}; "
                    f"read it again before {verb}",
                    before_stamp=entry,
                )
            if mode == "write":
                # 创建分支: 目标不存在且无有效依据, 允许新建 (C1)
                try:
                    native.check_mutation_target(original, target, creating=True)
                except native.UnsupportedTargetError as exc:
                    return _outcome(STATE_NOT_WRITTEN, "unsupported_target",
                                    str(target), str(exc))
                try:
                    new_bytes = transform(None)
                except MutationRejected as exc:
                    return _outcome(STATE_NOT_WRITTEN, exc.reason, str(target), str(exc))
                if len(new_bytes) > MAX_FILE_BYTES:
                    return _outcome(
                        STATE_NOT_WRITTEN, "size_limit", str(target),
                        f"write result exceeds the {MAX_FILE_BYTES} byte limit "
                        f"({len(new_bytes)} bytes)",
                    )
                if stop.is_set():
                    return _outcome(
                        STATE_NOT_WRITTEN, "cancelled_before_commit", str(target),
                        "cancelled before publication; file not modified",
                        caller_cancelled=True,
                    )
                staging = self._staging_path(target)
                ticket, refusal = await asyncio.to_thread(
                    self._capture_before, target, "create", None, new_bytes)
                if refusal is not None:
                    return refusal
                outcome = await asyncio.to_thread(
                    self._publish_creation, staging, target, original, new_bytes, stop
                )
                return await self._settle(outcome, key, ticket)
            return _outcome(STATE_NOT_WRITTEN, "not_found", str(target),
                            f"file not found: {target}")
        except OSError as exc:
            return _outcome(STATE_NOT_WRITTEN, "unsupported_target", str(target),
                            f"cannot inspect target {target}: {exc}")
        if not stat.S_ISREG(target_stat.st_mode):
            return _outcome(STATE_NOT_WRITTEN, "unsupported_target", str(target),
                            f"target is not a regular file: {target}")

        entry = self._registry.get(key)
        if entry is None:
            return _outcome(
                STATE_NOT_WRITTEN, "read_required", str(target),
                f"existing file must be read with the read tool before {verb}: {target}",
            )
        try:
            native.check_mutation_target(original, target)
        except native.UnsupportedTargetError as exc:
            return _outcome(STATE_NOT_WRITTEN, "unsupported_target", str(target), str(exc))
        if target_stat.st_size > MAX_FILE_BYTES:
            return _outcome(
                STATE_NOT_WRITTEN, "size_limit", str(target),
                f"file exceeds the {MAX_FILE_BYTES} byte edit limit "
                f"({target_stat.st_size} bytes)",
                before_stamp=entry,
            )
        try:
            snapshot = self._stable_read(target)
        except FileAccessError as exc:
            self._registry.pop(key, None)
            return _outcome(STATE_NOT_WRITTEN, "version_conflict", str(target),
                            f"{exc}; read the file again before {verb}",
                            before_stamp=entry)
        current = snapshot.stamp
        if current.identity() != entry.identity() or current.sha256 != entry.sha256:
            self._registry.pop(key, None)
            return _outcome(
                STATE_NOT_WRITTEN, "version_conflict", str(target),
                f"file changed since it was last read: {target}; read it again before {verb}",
                before_stamp=entry,
            )
        try:
            new_bytes = transform(snapshot.data)
        except MutationRejected as exc:
            return _outcome(STATE_NOT_WRITTEN, exc.reason, str(target), str(exc),
                            before_stamp=entry)
        if len(new_bytes) > MAX_FILE_BYTES:
            return _outcome(
                STATE_NOT_WRITTEN, "size_limit", str(target),
                f"{mode} result exceeds the {MAX_FILE_BYTES} byte limit ({len(new_bytes)} bytes)",
                before_stamp=entry,
            )
        if stop.is_set():
            return _outcome(
                STATE_NOT_WRITTEN, "cancelled_before_commit", str(target),
                "cancelled before publication; file not modified",
                caller_cancelled=True, before_stamp=entry,
            )

        staging = self._staging_path(target)
        ticket, refusal = await asyncio.to_thread(
            self._capture_before, target, "modify", snapshot.data, new_bytes)
        if refusal is not None:
            return refusal
        outcome = await asyncio.to_thread(
            self._publish_replacement, staging, target, original, current, new_bytes, stop
        )
        return await self._settle(outcome, key, ticket)

    # ---- 还原点捕获 (C2: 队列内、发布前; 无捕获汇时零行为差异) ----

    def _capture_before(
        self, target: Path, op: str, before: bytes | None, after: bytes
    ) -> tuple[CaptureTicket | None, MutationOutcome | None]:
        """发布前把 before/after 字节交给捕获汇; 失败拒绝本次修改 (fail-closed).

        失败原因只记 restore_capture_failed, 不伪装版本冲突或发布失败; 发布尚未
        开始, 因此本次 not_written 是事实而非推断 (目标文件未被触碰)。
        """
        sink = self._workspace.capture_sink
        if sink is None:
            return None, None
        try:
            try:
                relative = str(target.relative_to(self._workspace.root))
            except ValueError:
                relative = str(target)
            ticket = sink.capture(path=relative, op=op, before=before, after=after)
        except Exception as exc:
            # 捕获汇缺失/上下文未建立/任何 IO 失败: 一律 fail-closed, 不静默降级
            return None, _outcome(
                STATE_NOT_WRITTEN, REASON_RESTORE_CAPTURE_FAILED, str(target),
                f"restore capture failed before publication; the file was not modified: {exc}",
                before_stamp=None,
            )
        return ticket, None

    async def _settle(self, outcome: MutationOutcome, key: str,
                      ticket: CaptureTicket | None = None) -> MutationOutcome:
        """登记策略: 完整核对相符才更新; 冲突/未知/当前不符失效.

        捕获汇存在时先追加结算行 (发布已落定); 结算本身失败不改写提交事实——
        提交是否发生不取决于索引写入, 故只保留预行 (unknown), 不假报其它状态。
        """
        if ticket is not None:
            sink = self._workspace.capture_sink
            if sink is not None:
                try:
                    await asyncio.to_thread(
                        sink.settle, ticket, commit_state=outcome.state,
                        winerror=outcome.winerror)
                except Exception:
                    pass  # 预行已如实记录 unknown; 提交事实由 mutation 结果单独承担
        verified = (
            outcome.state == STATE_COMMITTED
            and outcome.reason == "applied"
            and outcome.current_matches is True
            and outcome.after_stamp is not None
        )
        if verified:
            self._remember(outcome.after_stamp)
        elif outcome.state == STATE_COMMITTED or outcome.state == STATE_UNKNOWN \
                or outcome.reason in _INVALIDATING_REASONS:
            self._registry.pop(key, None)
        return outcome

    # ---- 原生发布 (工作线程内执行, 不触碰登记) ----

    def _publish_replacement(
        self, staging: Path, target: Path, original: Path,
        before: FileStamp, new_bytes: bytes, stop: threading.Event,
    ) -> MutationOutcome:
        staged = staging / "new.tmp"
        backup = staging / "old.bak"
        owned = False
        try:
            self._check_staging(staging)
            staging.mkdir(parents=True, exist_ok=False)
            owned = True
            self._check_staging(staging)
            if os.stat(staging).st_dev != os.stat(target).st_dev:
                warning = self._cleanup_staging(staging, [staged])
                return _outcome(
                    STATE_NOT_WRITTEN, "unsupported_target", str(target),
                    f"staging directory is not on the target volume: {target}",
                    cleanup_warning=warning, before_stamp=before,
                )
            native.write_staged_file(staged, new_bytes)
        except native.UnsupportedTargetError as exc:
            return _outcome(STATE_NOT_WRITTEN, "unsupported_target", str(target), str(exc))
        except OSError as exc:
            warning = self._cleanup_staging(staging, [staged]) if owned else None
            return _outcome(
                STATE_NOT_WRITTEN, "publish_failed", str(target),
                f"cannot prepare staged file in {staging}: {exc}",
                winerror=getattr(exc, "winerror", None), cleanup_warning=warning,
                before_stamp=before,
            )
        if stop.is_set():
            warning = self._cleanup_staging(staging, [staged])
            return _outcome(
                STATE_NOT_WRITTEN, "cancelled_before_commit", str(target),
                "cancelled before publication; file not modified",
                caller_cancelled=True, cleanup_warning=warning, before_stamp=before,
            )
        # 发布前重新核对: 原路径绑定、祖先 reparse、目标身份仍未变化
        try:
            self._check_staging(staging)
            if native.reparse_ancestor(original) is not None \
                    or Path(os.path.realpath(original)) != target:
                warning = self._cleanup_staging(staging, [staged])
                return _outcome(
                    STATE_NOT_WRITTEN, "version_conflict", str(target),
                    f"target path changed during the operation: {original} no longer "
                    f"resolves to {target}; read it again before editing",
                    cleanup_warning=warning, before_stamp=before,
                )
            target_stat_now = target.stat()
            if (target_stat_now.st_dev, target_stat_now.st_ino) != before.identity():
                warning = self._cleanup_staging(staging, [staged])
                return _outcome(
                    STATE_NOT_WRITTEN, "version_conflict", str(target),
                    f"target identity changed during the operation: {target}; "
                    "read it again before editing",
                    cleanup_warning=warning, before_stamp=before,
                )
            native.replace_file(target, staged, backup)
        except native.UnsupportedTargetError as exc:
            warning = self._cleanup_staging(staging, [staged])
            return _outcome(STATE_NOT_WRITTEN, "unsupported_target", str(target), str(exc),
                            cleanup_warning=warning, before_stamp=before)
        except native.NativePublishError as exc:
            return self._classify_replace_failure(target, staged, backup, staging, before, exc)
        except OSError as exc:
            warning = self._cleanup_staging(staging, [staged])
            return _outcome(
                STATE_NOT_WRITTEN, "publish_failed", str(target),
                f"pre-publication recheck failed: {exc}",
                winerror=getattr(exc, "winerror", None), cleanup_warning=warning,
                before_stamp=before,
            )
        return self._verify_commit(target, staging, staged, backup, before, new_bytes)

    def _classify_replace_failure(
        self, target: Path, staged: Path, backup: Path, staging: Path,
        before: FileStamp, exc: native.NativePublishError,
    ) -> MutationOutcome:
        backup_exists = backup.exists()
        staged_exists = staged.exists()
        # 目标稳定等于原件: 身份一致; 可读时进一步核对字节, 被锁等不可读时
        # 以 size+mtime 相等作为可达证据 (锁定的目标本身即未被改写的旁证)
        target_unchanged = False
        try:
            info = target.stat()
            if (info.st_dev, info.st_ino) == before.identity():
                try:
                    target_unchanged = (
                        hashlib.sha256(_read_all(target)).hexdigest() == before.sha256
                    )
                except OSError:
                    target_unchanged = (
                        info.st_size == before.st_size and info.st_mtime_ns == before.st_mtime_ns
                    )
        except OSError:
            target_unchanged = False
        provable = (
            exc.winerror in native.NOT_COMMITTED_WINERRORS
            and not backup_exists
            and staged_exists
            and target_unchanged
        )
        if provable:
            warning = self._cleanup_staging(staging, [staged, backup])
            return _outcome(
                STATE_NOT_WRITTEN, "publish_failed", str(target),
                f"publication failed and the target is verified unchanged: {exc}",
                winerror=exc.winerror, cleanup_warning=warning, before_stamp=before,
            )
        retained = tuple(str(p) for p in (staged, backup, staging) if p.exists())
        return _outcome(
            STATE_UNKNOWN, "publish_failed", str(target),
            f"publication failed after entering the native call; "
            f"commit state cannot be proven: {exc}",
            winerror=exc.winerror, retained_paths=retained, before_stamp=before,
        )

    def _verify_commit(
        self, target: Path, staging: Path, staged: Path, backup: Path,
        before: FileStamp, new_bytes: bytes,
    ) -> MutationOutcome:
        expected_sha = hashlib.sha256(new_bytes).hexdigest()
        readback: bytes | None = None
        readback_error: str | None = None
        try:
            readback = _read_all(target)
            after_stat = target.stat()
        except OSError as exc:
            readback_error = f"{type(exc).__name__}: {exc}"
        if readback is not None and readback != new_bytes:
            # 提交成功, 但当前目标已被外部改写: 已写事实保留, 不假报未写
            retained = tuple(str(p) for p in (backup, staging) if p.exists())
            return _outcome(
                STATE_COMMITTED, "applied", str(target),
                f"edit was committed, but the target no longer matches the committed "
                f"content (changed externally after commit): {target}",
                current_matches=False, retained_paths=retained, before_stamp=before,
            )
        backup_ok = False
        backup_error: str | None = None
        try:
            backup_stat = backup.stat()
            backup_ok = (
                (backup_stat.st_dev, backup_stat.st_ino) == before.identity()
                and hashlib.sha256(_read_all(backup)).hexdigest() == before.sha256
            )
        except OSError as exc:
            backup_error = f"{type(exc).__name__}: {exc}"
        if readback_error is not None:
            retained = tuple(str(p) for p in (backup, staging) if p.exists())
            return _outcome(
                STATE_COMMITTED, "current_unverified", str(target),
                f"edit was committed, but the target readback failed ({readback_error}); "
                f"re-read {target} to verify",
                current_matches=None, retained_paths=retained, before_stamp=before,
            )
        if not backup_ok:
            retained = tuple(str(p) for p in (backup, staging) if p.exists())
            detail = backup_error or "backup does not match the verified original"
            return _outcome(
                STATE_COMMITTED, "conflict_at_commit", str(target),
                f"edit was committed, but the replaced original does not match the "
                f"verified version ({detail}); the file may have changed in the commit window",
                current_matches=True, retained_paths=retained, before_stamp=before,
            )
        after_stamp = FileStamp(
            key=before.key, st_dev=after_stat.st_dev, st_ino=after_stat.st_ino,
            st_size=after_stat.st_size, st_mtime_ns=after_stat.st_mtime_ns,
            sha256=expected_sha,
        )
        warning = self._cleanup_staging(staging, [staged, backup])
        message = "edit applied"
        if warning:
            message = f"edit applied; cleanup warning: {warning}"
        return _outcome(
            STATE_COMMITTED, "applied", str(target), message,
            current_matches=True, cleanup_warning=warning,
            before_stamp=before, after_stamp=after_stamp,
        )

    # ---- 创建发布 (write 目标不存在; 工作线程内执行, 不触碰登记) ----

    def _publish_creation(
        self, staging: Path, target: Path, original: Path,
        new_bytes: bytes, stop: threading.Event,
    ) -> MutationOutcome:
        staged = staging / "new.tmp"
        # old.bak 是保留名且创建分支从不生成; "无 backup" 是 create_conflict 证据条件之一
        backup = staging / "old.bak"
        owned = False
        try:
            self._check_staging(staging)
            target.parent.mkdir(parents=True, exist_ok=True)
            staging.mkdir(parents=True, exist_ok=False)
            owned = True
            self._check_staging(staging)
            if os.stat(staging).st_dev != os.stat(target.parent).st_dev:
                warning = self._cleanup_staging(staging, [staged])
                return _outcome(
                    STATE_NOT_WRITTEN, "unsupported_target", str(target),
                    f"staging directory is not on the target volume: {target}",
                    cleanup_warning=warning,
                )
            native.write_staged_file(staged, new_bytes)
        except native.UnsupportedTargetError as exc:
            return _outcome(STATE_NOT_WRITTEN, "unsupported_target", str(target), str(exc))
        except OSError as exc:
            warning = self._cleanup_staging(staging, [staged]) if owned else None
            return _outcome(
                STATE_NOT_WRITTEN, "publish_failed", str(target),
                f"cannot prepare staged file in {staging}: {exc}",
                winerror=getattr(exc, "winerror", None), cleanup_warning=warning,
            )
        if stop.is_set():
            warning = self._cleanup_staging(staging, [staged])
            return _outcome(
                STATE_NOT_WRITTEN, "cancelled_before_commit", str(target),
                "cancelled before publication; file not modified",
                caller_cancelled=True, cleanup_warning=warning,
            )
        # 发布前重新核对原路径绑定与祖先 reparse; 同名竞争交由 MoveFileExW flags=0 裁决
        try:
            self._check_staging(staging)
            if native.reparse_ancestor(original) is not None \
                    or Path(os.path.realpath(original)) != target:
                warning = self._cleanup_staging(staging, [staged])
                return _outcome(
                    STATE_NOT_WRITTEN, "version_conflict", str(target),
                    f"target path changed during the operation: {original} no longer "
                    f"resolves to {target}; read it again before writing",
                    cleanup_warning=warning,
                )
            native.create_file(target, staged)
        except native.UnsupportedTargetError as exc:
            warning = self._cleanup_staging(staging, [staged])
            return _outcome(STATE_NOT_WRITTEN, "unsupported_target", str(target), str(exc),
                            cleanup_warning=warning)
        except native.NativePublishError as exc:
            return self._classify_create_failure(target, staged, backup, staging, new_bytes, exc)
        except OSError as exc:
            warning = self._cleanup_staging(staging, [staged])
            return _outcome(
                STATE_NOT_WRITTEN, "publish_failed", str(target),
                f"pre-publication recheck failed: {exc}",
                winerror=getattr(exc, "winerror", None), cleanup_warning=warning,
            )
        return self._verify_creation(target, staging, staged, new_bytes)

    def _classify_create_failure(
        self, target: Path, staged: Path, backup: Path, staging: Path,
        new_bytes: bytes, exc: native.NativePublishError,
    ) -> MutationOutcome:
        """创建失败分类 (C3): 明确同名错误 + 完整新件仍在 + 无 backup 才可判未提交."""
        try:
            staged_ok = staged.stat().st_size == len(new_bytes)
        except OSError:
            staged_ok = False
        provable = (
            exc.winerror in native.CREATE_EXISTS_WINERRORS
            and staged_ok
            and not backup.exists()
        )
        if provable:
            warning = self._cleanup_staging(staging, [staged, backup])
            return _outcome(
                STATE_NOT_WRITTEN, "create_conflict", str(target),
                f"a target with the same name already exists; the new file was not "
                f"created and the existing target was not overwritten: {exc}",
                winerror=exc.winerror, cleanup_warning=warning,
            )
        retained = tuple(str(p) for p in (staged, backup, staging) if p.exists())
        return _outcome(
            STATE_UNKNOWN, "publish_failed", str(target),
            f"creation failed after entering the native call; "
            f"commit state cannot be proven: {exc}",
            winerror=exc.winerror, retained_paths=retained,
        )

    def _verify_creation(
        self, target: Path, staging: Path, staged: Path, new_bytes: bytes,
    ) -> MutationOutcome:
        """创建成功核对: 回读目标; 创建无 backup 可核, after stamp 取自实际 replacement."""
        expected_sha = hashlib.sha256(new_bytes).hexdigest()
        try:
            readback = _read_all(target)
            after_stat = target.stat()
        except OSError as exc:
            retained = tuple(str(p) for p in (staging,) if p.exists())
            return _outcome(
                STATE_COMMITTED, "current_unverified", str(target),
                f"file was created, but the target readback failed "
                f"({type(exc).__name__}: {exc}); re-read {target} to verify",
                current_matches=None, retained_paths=retained,
            )
        if readback != new_bytes:
            # 创建已提交, 但当前目标已被外部改写: 已写事实保留, 不假报未写
            retained = tuple(str(p) for p in (staging,) if p.exists())
            return _outcome(
                STATE_COMMITTED, "applied", str(target),
                f"file was created, but the target no longer matches the committed "
                f"content (changed externally after commit): {target}",
                current_matches=False, retained_paths=retained,
            )
        after_stamp = FileStamp(
            key=str(target).casefold(),
            st_dev=after_stat.st_dev, st_ino=after_stat.st_ino,
            st_size=after_stat.st_size, st_mtime_ns=after_stat.st_mtime_ns,
            sha256=expected_sha,
        )
        # 成功的 MoveFileExW 已把 new.tmp 移走: staging 只剩空目录
        warning = self._cleanup_staging(staging, [staged])
        message = "file created"
        if warning:
            message = f"file created; cleanup warning: {warning}"
        return _outcome(
            STATE_COMMITTED, "applied", str(target), message,
            current_matches=True, cleanup_warning=warning, after_stamp=after_stamp,
        )

    def _staging_path(self, target: Path) -> Path:
        """原子发布需同卷；跨卷时仅在目标旁短暂放置单次暂存目录。"""
        marker = uuid.uuid4().hex
        if self._user_state_same_volume():
            return self._workspace.data_dir / "mutations" / marker
        return target.parent / f".cicada-mutation-{marker}"

    def _user_state_same_volume(self) -> bool:
        return self._workspace.data_dir.stat().st_dev == self._workspace.root.stat().st_dev

    def _check_staging(self, staging: Path) -> None:
        """只接受程序分配的同卷目录; 路径别名不能成为暂存或清理授权."""
        assigned_root = self._workspace.data_dir / "mutations"
        marker = staging.name
        user_staging = staging.parent == assigned_root and len(marker) == 32
        sibling_staging = marker.startswith(".cicada-mutation-") \
            and len(marker) == len(".cicada-mutation-") + 32
        if not (user_staging or sibling_staging) \
                or any(c not in "0123456789abcdef" for c in marker[-32:]):
            raise native.UnsupportedTargetError(f"unassigned staging path: {staging}")
        if sibling_staging:
            try:
                if self._workspace.resolve_within_root(str(staging.parent)) != staging.parent:
                    raise native.UnsupportedTargetError(f"staging is outside workspace: {staging}")
            except PathNotAllowedError as exc:
                raise native.UnsupportedTargetError(f"staging is outside workspace: {staging}") from exc
        if native.reparse_ancestor(staging) is not None \
                or Path(os.path.realpath(staging)) != staging:
            raise native.UnsupportedTargetError(f"staging crosses a reparse point: {staging}")
        ancestor = staging
        while not ancestor.exists():
            ancestor = ancestor.parent
        if ancestor.stat().st_dev != self._workspace.root.stat().st_dev:
            raise native.UnsupportedTargetError(f"staging is not on the workspace volume: {staging}")

    def _cleanup_staging(self, staging: Path, known_files: list[Path]) -> str | None:
        """只删本次记录的确切材料与空 staging 目录; 不递归、不删父目录."""
        warnings: list[str] = []
        for path in known_files:
            try:
                self._check_staging(staging)
                if path.parent != staging or path.name not in ("new.tmp", "old.bak") \
                        or native.reparse_ancestor(path) is not None \
                        or Path(os.path.realpath(path)) != path:
                    raise native.UnsupportedTargetError(f"unassigned cleanup path: {path}")
                if path.exists():
                    path.unlink()
            except (OSError, native.UnsupportedTargetError) as exc:
                warnings.append(f"{path}: {exc}")
        try:
            self._check_staging(staging)
            if staging.is_dir() and not any(staging.iterdir()):
                staging.rmdir()
        except (OSError, native.UnsupportedTargetError) as exc:
            warnings.append(f"{staging}: {exc}")
        return "; ".join(warnings) or None

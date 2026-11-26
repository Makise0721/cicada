"""文件发现与内容搜索: 限定 glob、Git 清单、reparse 事实、有界结果.

范围口径: 只用 Git 清单给候选 (tracked + nonignored untracked), 匹配与读取都在 Python
内完成; 解引用前先看清单原始路径上的 lstat/reparse 事实, 不先 realpath 再猜。
"""

from __future__ import annotations

import asyncio
import codecs
import json
import os
import re
import stat
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import regex as regex_engine

from cicada.core.cancel import CancelToken
from cicada.plugins.coding.inventory import FileInventory, GitInventory, InventoryError
from cicada.plugins.coding.workspace import PathNotAllowedError, Workspace

MAX_CONTENT_BYTES = 24 * 1024  # 头/JSON 转义/正文/footer 与下一步提示全部计入
QUERY_TIMEOUT_S = 10.0  # 整个查询 (清单 + 匹配 + 内容扫描)
MAX_FILE_BYTES = 1024 * 1024
ARTIFACT_MAX_FILE_BYTES = 4 * 1024 * 1024  # 单个命令输出工件搜索上限 (4 MiB)
ARTIFACT_POLICY_ID = "cicada-output-artifact-v1"
READ_CHUNK_BYTES = 65536
MAX_GLOB_BYTES = 512
MAX_PATH_BYTES = 4096
GREP_MAX_PATTERN_BYTES = 1024
MAX_MATCH_TEXT_BYTES = 1024  # 单条文本元信息占比上限
MAX_HEADER_FIELD_BYTES = 512  # 头字段预算: 路径/模式本身也可能很长
GLOB_DEFAULT_LIMIT = 200
GLOB_MAX_LIMIT = 1000
GREP_DEFAULT_LIMIT = 100
GREP_MAX_LIMIT = 500
GREP_MAX_CONTEXT = 8
NO_MATCHES_TEXT = "No matches found in the searched files."
_TRUNCATED_NOTE = "[results truncated; narrow path, include or pattern and query again]"
_WHOLE_TEXT_UNSAFE = (
    "^", "$", "(?", "(*", "*+", "++", "?+", "}+",
    r"\A", r"\Z", r"\z", r"\G", r"\b", r"\B", r"\m", r"\M", r"\y", r"\Y",
)
# 整文本预筛单次上限：防止跨行回溯制造假超时或拖慢取消排空，超时即回退逐行匹配。
_PRECHECK_TIMEOUT_S = 0.05


def _can_whole_text_precheck(pattern: str) -> bool:
    """不含行首尾/边界/占有量词/回溯控制动词/内联修饰符的正则可先整文本预筛，零假阴性."""
    return not any(token in pattern for token in _WHOLE_TEXT_UNSAFE)


class SearchError(Exception):
    """整个查询失败; 部分扫描不得解释成完整零命中."""

    def __init__(self, kind: str, message: str) -> None:
        self.kind = kind
        super().__init__(message)


@dataclass(frozen=True)
class SearchScope:
    """一次查询的已解析范围.

    base: 匹配基准目录 (单文件 path 时是其父目录)
    root_prefix: 把基准相对路径还原为 root 相对路径的前缀 ('' 或 '<base>/')
    files: 候选的基准相对 POSIX 路径; pattern/include 都以此匹配
    """

    base: Path
    root_prefix: str
    files: tuple[str, ...]


@dataclass(frozen=True)
class Rendered:
    """渲染结果; shown/truncated 描述 content 实际展示的内容."""

    content: str
    shown: int
    truncated: bool
    reason: str | None = None


# --- 限定 glob 语法 ---


def parse_glob(pattern: str, *, field: str = "pattern") -> tuple[re.Pattern[str], ...]:
    """逐段 `*`/`?` 与独立段 `**`; 比较用 Unicode casefold.

    每个独立 `**` 匹配零个或多个完整路径段: `src/**/**/*.py` 与 `src/**/*.py` 一样
    包含 `src/alpha.py`; 末段 `**` 覆盖其后的全部剩余文件路径。
    """
    if not isinstance(pattern, str) or not pattern:
        raise SearchError("invalid_pattern", f"{field} must be a nonempty string")
    if len(pattern.encode("utf-8")) > MAX_GLOB_BYTES:
        raise SearchError("invalid_pattern", f"{field} exceeds {MAX_GLOB_BYTES} UTF-8 bytes")
    if any(character in pattern for character in "[]{}"):
        raise SearchError(
            "invalid_pattern", f"{field} does not support bracket or brace expansion"
        )
    if "\x00" in pattern or "\n" in pattern or "\r" in pattern:
        raise SearchError("invalid_pattern", f"{field} must not contain control characters")
    normalized = pattern.replace("\\", "/")
    if normalized.startswith("/"):
        raise SearchError("invalid_pattern", f"{field} must not be absolute")
    parts = normalized.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise SearchError(
            "invalid_pattern",
            f"{field} must not contain empty, '.' or '..' path segments",
        )
    return (re.compile("^" + _glob_regex(parts, field) + "$", re.IGNORECASE),)


def _glob_regex(parts: list[str], field: str) -> str:
    """把已验证的段列表编译成整串正则; `**` 段按零/多段语义拼接.

    段间分隔符按前一段决定: 前一段是 `**` 时它已经包含每个被吃掉段的 `/`,
    零段时后缀直接接在前一个 `/` 之后, 因此不再另写分隔符。
    """
    pieces: list[str] = []
    for index, part in enumerate(parts):
        if part == "**":
            # 非末段: 吃掉零个或多个完整段 (每个段自带其后分隔符)
            # 末段: 剩余文件路径, 至少要有一个文件名段
            pieces.append(
                "[^/]+(?:/[^/]+)*" if index == len(parts) - 1 else "(?:[^/]+/)*"
            )
            continue
        if "**" in part:
            raise SearchError(
                "invalid_pattern",
                f"{field} allows '**' only as a standalone path segment",
            )
        pieces.append(_segment_regex(part.casefold()))
    regex = pieces[0]
    for index in range(1, len(pieces)):
        separator = "" if parts[index - 1] == "**" else "/"
        regex += separator + pieces[index]
    return regex


def _segment_regex(part: str) -> str:
    # 段内 token 放进非捕获组, 段首的 * / ? 才有可重复目标
    body = []
    for character in part:
        if character == "*":
            body.append("[^/]*")
        elif character == "?":
            body.append("[^/]")
        else:
            body.append(re.escape(character))
    return "(?:" + "".join(body) + ")"


def glob_matches(matchers: Sequence[re.Pattern[str]], relative: str) -> bool:
    """整串匹配 (含路径段), 用 casefold 比较; 不改写真实路径."""
    folded = relative.casefold()
    return any(matcher.match(folded) is not None for matcher in matchers)


def matches_any(globs: Sequence[Sequence[re.Pattern[str]]], relative: str) -> bool:
    return any(glob_matches(matchers, relative) for matchers in globs)


def parse_include_glob(pattern: str) -> tuple[re.Pattern[str], ...]:
    """grep 的 include: 无 `/` 的模式按文件名匹配任意深度 (`*.py` = `**/*.py`).

    与本模块给 glob 工具用的 parse_glob 语义不同: 那里 `*.py` 只匹配 `path` 的直接
    子层, 对 grep 的 `include` 会造成"文件明明在, 却报 No matches 且 complete=true"
    的假阴性 (用户按习惯把 include 当文件名过滤器). 含 `/` 的模式仍按原逐段语义整体
    匹配, 由调用方写清相对哪一层.
    """
    if isinstance(pattern, str) and pattern:
        normalized = pattern.replace("\\", "/")
        if "/" not in normalized and normalized not in (".", ".."):
            return parse_glob(f"**/{normalized}", field="include")
    return parse_glob(pattern, field="include")


# --- 文件系统事实 ---


def is_reparse(info) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def clipped(text: str, max_bytes: int) -> str:
    """按 UTF-8 边界从右侧裁剪, 保留前缀."""
    data = text.encode("utf-8")
    if len(data) <= max_bytes:
        return text
    return data[:max_bytes].decode("utf-8", "ignore")


_T = TypeVar("_T")


def _lstat_str(path: str) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise SearchError("path_unreadable", f"cannot inspect {path}: {exc}") from exc


def _lstat(path: Path):
    return _lstat_str(str(path))


def first_reparse(root: Path, relative: str, *, prefix: str = "") -> str | None:
    """返回 relative (或 prefix 子路径) 上第一个 reparse 路径, 不继续解引用."""
    current = root
    parts = relative.split("/")
    limit = len(prefix.split("/")) if prefix else len(parts)
    for index, part in enumerate(parts[:limit], 1):
        current = current / part
        info = _lstat(current)
        if info is None:
            return None
        if is_reparse(info):
            return "/".join(parts[:index])
    return None


def _classify_candidate_cached(
    root_str: str,
    relative: str,
    dir_cache: dict[str, str] | None,
) -> tuple[str, os.stat_result | None]:
    """可读性判定并附带常规文件 leaf lstat; 同查询内复用祖先目录状态."""
    current = root_str
    parts = relative.split("/")
    last = len(parts) - 1
    for index, part in enumerate(parts):
        current = current + os.sep + part
        if index < last:
            if dir_cache is not None:
                status = dir_cache.get(current)
                if status is None:
                    info = _lstat_str(current)
                    if info is None:
                        status = "missing"
                    elif is_reparse(info):
                        status = "reparse"
                    elif not stat.S_ISDIR(info.st_mode):
                        status = "not_regular"
                    else:
                        status = "dir"
                    dir_cache[current] = status
                if status != "dir":
                    return status, None
                continue
            info = _lstat_str(current)
            if info is None:
                return "missing", None
            if is_reparse(info):
                return "reparse", None
            if not stat.S_ISDIR(info.st_mode):
                return "not_regular", None
            continue
        info = _lstat_str(current)
        if info is None:
            return "missing", None
        if is_reparse(info):
            return "reparse", None
        if stat.S_ISREG(info.st_mode):
            return "ok", info
        return "not_regular", None
    return "not_regular", None


def classify_candidate(root: Path, relative: str) -> str:
    """可读性判定: 'ok' / 'reparse' / 'missing' / 'not_regular'."""
    verdict, _ = _classify_candidate_cached(str(root), relative, None)
    return verdict


class FileTooLarge(Exception):
    """读取途中确认超过单文件字节上限 (预 stat 之后文件仍可能增长)."""


def _thread_checkpoint(cancel: CancelToken, stop: threading.Event, deadline: float) -> None:
    if stop.is_set() or cancel.cancelled:
        raise asyncio.CancelledError
    if time.monotonic() >= deadline:
        raise SearchError("timeout", "search query deadline exceeded")


def _read_text_file_chunked_sync(
    path: Path,
    *,
    cancel: CancelToken,
    stop: threading.Event,
    deadline: float,
    max_bytes: int = MAX_FILE_BYTES,
) -> str | None:
    """工作线程内分块读取并校验 UTF-8/NUL; 实际读取不超过 max_bytes+1 字节."""
    try:
        with open(path, "rb", buffering=0) as handle:
            _thread_checkpoint(cancel, stop, deadline)
            first = handle.read(min(READ_CHUNK_BYTES, max_bytes + 1))
            if not first:
                return ""
            total = len(first)
            if total > max_bytes:
                raise FileTooLarge(f"{path} exceeds {max_bytes} bytes while reading")
            if first.startswith(codecs.BOM_UTF8):
                first = first[len(codecs.BOM_UTF8) :]
            if b"\x00" in first:
                return None
            # 绝大多数源码文件一次读完，再探一次 EOF 即可直接 C 级 UTF-8 解码。
            _thread_checkpoint(cancel, stop, deadline)
            second = handle.read(min(READ_CHUNK_BYTES, max_bytes + 1 - total))
            if not second:
                return first.decode("utf-8")
            total += len(second)
            if total > max_bytes:
                raise FileTooLarge(f"{path} exceeds {max_bytes} bytes while reading")
            if b"\x00" in second:
                return None
            decoder = codecs.getincrementaldecoder("utf-8")()
            chunks = [decoder.decode(first), decoder.decode(second)]
            while True:
                _thread_checkpoint(cancel, stop, deadline)
                chunk = handle.read(min(READ_CHUNK_BYTES, max_bytes + 1 - total))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise FileTooLarge(f"{path} exceeds {max_bytes} bytes while reading")
                if b"\x00" in chunk:
                    return None
                chunks.append(decoder.decode(chunk))
            chunks.append(decoder.decode(b"", True))
    except UnicodeDecodeError:
        return None
    return "".join(chunks)


def _match_regex_lines_sync(
    lines: list[str],
    expression,
    *,
    cancel: CancelToken,
    stop: threading.Event | None,
    deadline: float,
) -> list[int]:
    hits: list[int] = []
    search = expression.search
    monotonic = time.monotonic
    stop_is_set = stop.is_set if stop is not None else None
    for number, line in enumerate(lines, 1):
        if (stop_is_set is not None and stop_is_set()) or cancel.cancelled:
            raise asyncio.CancelledError
        remaining = deadline - monotonic()
        if remaining <= 0.0:
            raise SearchError("timeout", "search query deadline exceeded")
        try:
            if search(line, timeout=remaining) is not None:
                hits.append(number)
        except TimeoutError as exc:
            raise SearchError("timeout", "search query deadline exceeded") from exc
    return hits


async def _run_in_thread(
    func: Callable[[threading.Event], _T],
    cancel: CancelToken,
) -> _T:
    """在有归属 worker 线程中执行阻塞扫描; 取消/异常时等线程退出再返回."""
    stop = threading.Event()
    worker = asyncio.create_task(asyncio.to_thread(func, stop))

    async def watch_cancel() -> None:
        await cancel.wait()
        stop.set()

    cancellation = asyncio.create_task(watch_cancel())
    try:
        return await asyncio.shield(worker)
    finally:
        stop.set()
        cancellation.cancel()
        cleanup = asyncio.gather(worker, cancellation, return_exceptions=True)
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


async def read_text_file_chunked(
    path: Path, *, cancel: CancelToken, started: float, max_bytes: int = MAX_FILE_BYTES
) -> str | None:
    """分块读取并整文件校验编码; 实际读取不超过 max_bytes+1 字节.

    预 stat 只是廉价预筛: 读取时文件仍可能增长, 因此这里按实际消耗的字节收口,
    超限抛 FileTooLarge 而不是把部分内容当完整文件。每块先协作让出 event loop
    再核对取消与原查询 deadline: 同步 checks 只能看见已设置的 flag, 让出后同 loop
    已排队的取消回调才真正执行; 增长/超大文件既不能无界累积也不能拖过整查询预算。
    """
    decoder = codecs.getincrementaldecoder("utf-8")()
    chunks: list[str] = []
    total = 0
    try:
        with open(path, "rb") as handle:
            first = True
            while True:
                await _yield_and_check(cancel, started)
                chunk = handle.read(min(READ_CHUNK_BYTES, max_bytes + 1 - total))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise FileTooLarge(f"{path} exceeds {max_bytes} bytes while reading")
                if first:
                    first = False
                    if chunk.startswith(codecs.BOM_UTF8):
                        chunk = chunk[len(codecs.BOM_UTF8) :]
                if b"\x00" in chunk:
                    return None
                chunks.append(decoder.decode(chunk))
            chunks.append(decoder.decode(b"", True))
    except UnicodeDecodeError:
        return None
    return "".join(chunks)


_DEFAULT_READ_TEXT_FILE_CHUNKED = read_text_file_chunked


# --- 范围解析 ---


def _resolve_output_artifact(workspace: Workspace, raw_path: str) -> Path | None:
    """若 raw_path 直指 workspace.output_dir 内的单个普通非 reparse 工件文件则返回其规范路径.

    只放行 output_dir 直属常规文件 (不含目录、子目录或任何符号链接/junction),
    用于直接检索 powershell/check 落盘的大输出日志而不放宽工作区外搜索边界。
    """
    if not isinstance(raw_path, str) or not raw_path:
        raise SearchError("invalid_path", "path must be a nonempty string")
    if len(raw_path.encode("utf-8")) > MAX_PATH_BYTES:
        raise SearchError("invalid_path", f"path exceeds {MAX_PATH_BYTES} UTF-8 bytes")
    if "\x00" in raw_path or "\n" in raw_path or "\r" in raw_path:
        raise SearchError("invalid_path", "path must not contain control characters")
    candidate = workspace.resolve(raw_path)
    output_dir = workspace.output_dir
    if str(candidate.parent).casefold() != str(output_dir).casefold():
        return None
    dir_stat = _lstat(output_dir)
    if dir_stat is None:
        raise SearchError("not_found", f"output artifact directory does not exist: {output_dir}")
    if not stat.S_ISDIR(dir_stat.st_mode) or is_reparse(dir_stat):
        raise SearchError("reparse_path", "output artifact directory is unavailable or redirected")
    if Path(os.path.realpath(output_dir)) != output_dir:
        raise SearchError("reparse_path", "output artifact directory traverses a reparse point")
    file_stat = _lstat(candidate)
    if file_stat is None:
        raise SearchError("not_found", f"path does not exist: {candidate}")
    if is_reparse(file_stat):
        raise SearchError(
            "reparse_path",
            f"path traverses a reparse point ({candidate.name!r}); search does not follow it",
        )
    if not stat.S_ISREG(file_stat.st_mode):
        raise SearchError("invalid_path", f"output artifact path is not a regular file: {candidate}")
    resolved = Path(os.path.realpath(candidate))
    if str(resolved.parent).casefold() != str(output_dir).casefold():
        raise SearchError("reparse_path", "output artifact resolves outside the output directory")
    return resolved


def resolve_scope(
    workspace: Workspace,
    record: FileInventory,
    raw_path: str,
) -> SearchScope:
    """把 path 解析为基准目录 + 候选文件; 基准祖先的 reparse 先看事实再解引用."""
    if not isinstance(raw_path, str) or not raw_path:
        raise SearchError("invalid_path", "path must be a nonempty string")
    if len(raw_path.encode("utf-8")) > MAX_PATH_BYTES:
        raise SearchError("invalid_path", f"path exceeds {MAX_PATH_BYTES} UTF-8 bytes")
    try:
        resolved = workspace.resolve_within_root(raw_path)
    except PathNotAllowedError as exc:
        raise SearchError("invalid_path", str(exc)) from exc
    root = workspace.root
    if resolved == root:
        base_relative = ""
    else:
        try:
            base_relative = resolved.relative_to(root).as_posix()
        except ValueError as exc:  # pragma: no cover - resolve_within_root 已保证
            raise SearchError("invalid_path", f"path is outside the workspace: {resolved}") from exc
        ancestor = first_reparse(root, base_relative)
        if ancestor is not None:
            raise SearchError(
                "reparse_path",
                f"path traverses a reparse point ({ancestor!r}); search does not follow it",
            )
    if not resolved.exists():
        raise SearchError("not_found", f"path does not exist: {resolved}")
    if resolved.is_dir():
        scope_prefix = f"{base_relative}/" if base_relative else ""
        root_prefix = scope_prefix
        selected = [path for path in record.paths if path.startswith(scope_prefix)]
        base = resolved
    else:
        if base_relative not in record.paths:
            raise SearchError(
                "not_in_inventory",
                f"file is not part of the Git-visible search scope: {base_relative}",
            )
        # 单文件 path: 以父目录为基准, 匹配路径就是文件名
        scope_prefix = f"{Path(base_relative).parent.as_posix()}/"
        if scope_prefix == "./":
            scope_prefix = ""
        root_prefix = scope_prefix
        selected = [base_relative]
        base = resolved.parent
    files = tuple(path[len(scope_prefix) :] for path in selected)
    return SearchScope(base=base, root_prefix=root_prefix, files=files)


def scope_files(scope: SearchScope) -> Iterator[tuple[str, str]]:
    """候选 (基准相对匹配路径, root 相对路径)."""
    for relative in scope.files:
        yield relative, f"{scope.root_prefix}{relative}"


# --- 查询入口 ---


async def run_glob(
    workspace: Workspace,
    inventory: GitInventory,
    *,
    pattern: str,
    raw_path: str,
    limit: int,
    cancel: CancelToken,
) -> tuple[Rendered, dict[str, int]]:
    started = time.monotonic()
    matchers = parse_glob(pattern)
    record = await _list_inventory(inventory, cancel, started)
    scope = resolve_scope(workspace, record, raw_path)
    # 清单返回后先让出一次 event loop，确保同 loop call_soon 排队的取消在扫描前生效。
    await _yield_and_check(cancel, started)
    deadline = started + QUERY_TIMEOUT_S

    def scan_glob(stop: threading.Event) -> tuple[list[str], int, dict[str, int]]:
        rows: list[str] = []
        total = 0
        skipped = {"missing": 0, "reparse": 0, "not_regular": 0}
        dir_cache: dict[str, str] = {}
        root_str = str(workspace.root)
        for match_path, relative in scope_files(scope):
            _thread_checkpoint(cancel, stop, deadline)
            verdict, _ = _classify_candidate_cached(root_str, relative, dir_cache)
            if verdict != "ok":
                skipped[verdict] = skipped.get(verdict, 0) + 1
                continue
            if not glob_matches(matchers, match_path):
                continue
            total += 1
            if total > limit:
                break
            rows.append(json.dumps(_display_path(workspace, relative), ensure_ascii=False))
        return rows, total, skipped

    rows, total, skipped = await _run_in_thread(scan_glob, cancel)
    truncated = total > limit
    _checkpoint(cancel, started)  # 渲染前仍验证截止, 不把超时扫描当完整结果
    header = (
        f"[glob pattern={_json(pattern)} path={_json(raw_path)} limit={limit} "
        f"root={_json(str(workspace.root))} files={len(scope.files)} "
        f"policy={record.policy_id} excluded={record.excluded_count}]"
    )
    rendered = _render(
        header=header,
        rows=rows,
        shown=len(rows),
        truncated=truncated,
        reason="limit" if truncated else None,
        skipped=skipped,
        no_match_text=NO_MATCHES_TEXT,
    )
    return rendered, skipped


async def run_grep(
    workspace: Workspace,
    inventory: GitInventory,
    *,
    pattern: str,
    raw_path: str,
    include: str,
    ignore_case: bool,
    context: int,
    limit: int,
    cancel: CancelToken,
    regex: bool = True,
) -> tuple[Rendered, dict[str, int]]:
    started = time.monotonic()
    if isinstance(context, bool) or not isinstance(context, int) or context < 0:
        raise SearchError("invalid_context", "context must be a non-negative integer")
    clamped_from: int | None = None
    if context > GREP_MAX_CONTEXT:
        clamped_from = context
        context = GREP_MAX_CONTEXT
    needle = _prepare_needle(pattern, ignore_case and not regex)
    expression = None
    if regex:
        try:
            expression = regex_engine.compile(
                needle, regex_engine.VERSION1 | (regex_engine.IGNORECASE if ignore_case else 0)
            )
        except (regex_engine.error, KeyError, RecursionError) as exc:
            raise SearchError("invalid_pattern", f"invalid regular expression: {exc}") from exc
    include_glob = (parse_include_glob(include),)
    artifact = _resolve_output_artifact(workspace, raw_path)
    if artifact is not None:
        return await _run_grep_artifact(
            workspace,
            artifact,
            pattern=pattern,
            raw_path=raw_path,
            include=include,
            include_glob=include_glob,
            needle=needle,
            expression=expression,
            ignore_case=ignore_case,
            regex=regex,
            context=context,
            context_clamped_from=clamped_from,
            limit=limit,
            cancel=cancel,
            started=started,
        )
    record = await _list_inventory(inventory, cancel, started)
    scope = resolve_scope(workspace, record, raw_path)
    await _yield_and_check(cancel, started)
    deadline = started + QUERY_TIMEOUT_S
    max_file_bytes = MAX_FILE_BYTES
    precheck_whole_text = expression is not None and _can_whole_text_precheck(needle)
    if read_text_file_chunked is _DEFAULT_READ_TEXT_FILE_CHUNKED:
        def scan_grep(
            stop: threading.Event,
        ) -> tuple[list[str], int, bool, str | None, dict[str, int]]:
            skipped = {
                "missing": 0,
                "reparse": 0,
                "not_regular": 0,
                "too_large": 0,
                "non_text": 0,
            }
            rows: list[str] = []
            shown = 0
            truncated = False
            reason: str | None = None
            dir_cache: dict[str, str] = {}
            root_str = str(workspace.root)
            use_precheck = precheck_whole_text
            for match_path, relative in scope_files(scope):
                _thread_checkpoint(cancel, stop, deadline)
                if not matches_any(include_glob, match_path):
                    continue
                verdict, leaf_info = _classify_candidate_cached(root_str, relative, dir_cache)
                if verdict != "ok" or leaf_info is None:
                    skipped[verdict] = skipped.get(verdict, 0) + 1
                    continue
                if leaf_info.st_size > max_file_bytes:
                    skipped["too_large"] += 1
                    continue
                absolute = workspace.root / relative
                try:
                    text = _read_text_file_chunked_sync(
                        absolute,
                        cancel=cancel,
                        stop=stop,
                        deadline=deadline,
                        max_bytes=max_file_bytes,
                    )
                except FileTooLarge:
                    # 预 stat 之后文件增长: 事实上限以实际读取字节为准
                    skipped["too_large"] += 1
                    continue
                except OSError as exc:
                    raise SearchError("path_unreadable", f"cannot read {relative!r}: {exc}") from exc
                if text is None:
                    skipped["non_text"] += 1
                    continue
                if expression is None:
                    hits = _match_lines(text, needle, ignore_case)
                    lines = text.splitlines() if hits else []
                else:
                    if use_precheck:
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            raise SearchError("timeout", "search query deadline exceeded")
                        try:
                            if expression.search(text, timeout=min(rem, _PRECHECK_TIMEOUT_S)) is None:
                                continue
                        except TimeoutError:
                            # 跨行回溯可能远慢于逐行匹配：禁用本次查询后续预筛并回退逐行。
                            _thread_checkpoint(cancel, stop, deadline)
                            use_precheck = False
                    lines = text.splitlines()
                    hits = _match_regex_lines_sync(
                        lines, expression, cancel=cancel, stop=stop, deadline=deadline
                    )
                if not hits:
                    continue
                remaining = limit - shown
                for block in _group_hits(relative, lines, hits, context):
                    if remaining <= 0:
                        truncated = True
                        reason = reason or "limit"
                        break
                    matched_before = len(block.matched)
                    block, taken = _cap_block(block, remaining, context)
                    rows.append(_render_block(workspace, block))
                    shown += taken
                    remaining -= taken
                    if taken < matched_before:
                        # 单块内被裁掉的命中同样是省略: 不得在最后一个块上静默报 complete
                        truncated = True
                        reason = reason or "limit"
                        break
                if truncated:
                    break
            return rows, shown, truncated, reason, skipped

        rows, shown, truncated, reason, skipped = await _run_in_thread(scan_grep, cancel)
    else:
        # 兼容外部/测试替换 read_text_file_chunked 的异步路径。
        skipped = {
            "missing": 0,
            "reparse": 0,
            "not_regular": 0,
            "too_large": 0,
            "non_text": 0,
        }
        rows = []
        shown = 0
        truncated = False
        reason = None
        dir_cache: dict[str, str] = {}
        root_str = str(workspace.root)
        for match_path, relative in scope_files(scope):
            await _yield_and_check(cancel, started)
            if not matches_any(include_glob, match_path):
                continue
            verdict, leaf_info = _classify_candidate_cached(root_str, relative, dir_cache)
            if verdict != "ok" or leaf_info is None:
                skipped[verdict] = skipped.get(verdict, 0) + 1
                continue
            if leaf_info.st_size > max_file_bytes:
                skipped["too_large"] += 1
                continue
            absolute = workspace.root / relative
            try:
                text = await read_text_file_chunked(absolute, cancel=cancel, started=started)
            except FileTooLarge:
                skipped["too_large"] += 1
                continue
            except OSError as exc:
                raise SearchError("path_unreadable", f"cannot read {relative!r}: {exc}") from exc
            if text is None:
                skipped["non_text"] += 1
                continue
            if expression is None:
                hits = _match_lines(text, needle, ignore_case)
                lines = text.splitlines() if hits else []
            else:
                lines = text.splitlines()
                hits = await _run_in_thread(
                    lambda stop, _lines=lines: _match_regex_lines_sync(
                        _lines, expression, cancel=cancel, stop=stop, deadline=deadline
                    ),
                    cancel,
                )
            if not hits:
                continue
            remaining = limit - shown
            for block in _group_hits(relative, lines, hits, context):
                if remaining <= 0:
                    truncated = True
                    reason = reason or "limit"
                    break
                matched_before = len(block.matched)
                block, taken = _cap_block(block, remaining, context)
                rows.append(_render_block(workspace, block))
                shown += taken
                remaining -= taken
                if taken < matched_before:
                    truncated = True
                    reason = reason or "limit"
                    break
            if truncated:
                break
    _checkpoint(cancel, started)  # 渲染前仍验证截止, 不把超时扫描当完整结果
    clamped_note = (
        f" context_clamped_from={clamped_from if clamped_from <= 999_999 else '>999999'}"
        if clamped_from is not None
        else ""
    )
    header = (
        f"[grep pattern={_json(pattern)} path={_json(raw_path)} include={_json(include)} "
        f"regex={str(regex).lower()} "
        f"ignore_case={str(ignore_case).lower()} context={context}{clamped_note} limit={limit} "
        f"root={_json(str(workspace.root))} files={len(scope.files)} "
        f"policy={record.policy_id} excluded={record.excluded_count}]"
    )
    rendered = _render(
        header=header,
        rows=rows,
        shown=shown,
        truncated=truncated,
        reason=reason,
        skipped=skipped,
        no_match_text=NO_MATCHES_TEXT,
    )
    return rendered, skipped


async def _run_grep_artifact(
    workspace: Workspace,
    artifact: Path,
    *,
    pattern: str,
    raw_path: str,
    include: str,
    include_glob: tuple[re.Pattern[str], ...],
    needle: str,
    expression,
    ignore_case: bool,
    regex: bool,
    context: int,
    context_clamped_from: int | None = None,
    limit: int,
    cancel: CancelToken,
    started: float,
) -> tuple[Rendered, dict[str, int]]:
    display_path = str(artifact)
    await _yield_and_check(cancel, started)
    deadline = started + QUERY_TIMEOUT_S
    max_bytes = ARTIFACT_MAX_FILE_BYTES
    if read_text_file_chunked is _DEFAULT_READ_TEXT_FILE_CHUNKED:
        def scan_artifact(
            stop: threading.Event,
        ) -> tuple[list[str], int, bool, str | None, dict[str, int]]:
            skipped = {
                "missing": 0,
                "reparse": 0,
                "not_regular": 0,
                "too_large": 0,
                "non_text": 0,
            }
            rows: list[str] = []
            shown = 0
            truncated = False
            reason: str | None = None
            _thread_checkpoint(cancel, stop, deadline)
            if not matches_any(include_glob, artifact.name):
                return rows, shown, truncated, reason, skipped
            try:
                size = artifact.stat().st_size
            except OSError as exc:
                raise SearchError("path_unreadable", f"cannot stat {artifact}: {exc}") from exc
            if size > max_bytes:
                skipped["too_large"] += 1
                return rows, shown, True, "too_large", skipped
            try:
                text = _read_text_file_chunked_sync(
                    artifact, cancel=cancel, stop=stop, deadline=deadline, max_bytes=max_bytes
                )
            except FileTooLarge:
                skipped["too_large"] += 1
                return rows, shown, True, "too_large", skipped
            except OSError as exc:
                raise SearchError("path_unreadable", f"cannot read {artifact}: {exc}") from exc
            if text is None:
                skipped["non_text"] += 1
                return rows, shown, truncated, reason, skipped
            if expression is None:
                hits = _match_lines(text, needle, ignore_case)
                lines = text.splitlines() if hits else []
            else:
                lines = text.splitlines()
                hits = _match_regex_lines_sync(
                    lines, expression, cancel=cancel, stop=stop, deadline=deadline
                )
            if hits:
                remaining = limit
                for block in _group_hits(display_path, lines, hits, context):
                    if remaining <= 0:
                        truncated = True
                        reason = reason or "limit"
                        break
                    matched_before = len(block.matched)
                    block, taken = _cap_block(block, remaining, context)
                    rows.append(_render_block(workspace, block, display_path=display_path))
                    shown += taken
                    remaining -= taken
                    if taken < matched_before:
                        truncated = True
                        reason = reason or "limit"
                        break
            return rows, shown, truncated, reason, skipped

        rows, shown, truncated, reason, skipped = await _run_in_thread(scan_artifact, cancel)
    else:
        skipped = {
            "missing": 0,
            "reparse": 0,
            "not_regular": 0,
            "too_large": 0,
            "non_text": 0,
        }
        rows = []
        shown = 0
        truncated = False
        reason = None
        if matches_any(include_glob, artifact.name):
            try:
                size = artifact.stat().st_size
            except OSError as exc:
                raise SearchError("path_unreadable", f"cannot stat {artifact}: {exc}") from exc
            if size > max_bytes:
                skipped["too_large"] += 1
                truncated = True
                reason = "too_large"
            else:
                try:
                    text = await read_text_file_chunked(
                        artifact, cancel=cancel, started=started, max_bytes=max_bytes
                    )
                except FileTooLarge:
                    skipped["too_large"] += 1
                    truncated = True
                    reason = "too_large"
                    text = None
                except OSError as exc:
                    raise SearchError("path_unreadable", f"cannot read {artifact}: {exc}") from exc
                if text is None and skipped["too_large"] == 0:
                    skipped["non_text"] += 1
                elif text is not None:
                    if expression is None:
                        hits = _match_lines(text, needle, ignore_case)
                        lines = text.splitlines() if hits else []
                    else:
                        lines = text.splitlines()
                        hits = await _run_in_thread(
                            lambda stop, _lines=lines: _match_regex_lines_sync(
                                _lines, expression, cancel=cancel, stop=stop, deadline=deadline
                            ),
                            cancel,
                        )
                    if hits:
                        remaining = limit
                        for block in _group_hits(display_path, lines, hits, context):
                            if remaining <= 0:
                                truncated = True
                                reason = reason or "limit"
                                break
                            matched_before = len(block.matched)
                            block, taken = _cap_block(block, remaining, context)
                            rows.append(_render_block(workspace, block, display_path=display_path))
                            shown += taken
                            remaining -= taken
                            if taken < matched_before:
                                truncated = True
                                reason = reason or "limit"
                                break
    _checkpoint(cancel, started)
    clamped_note = (
        f" context_clamped_from={context_clamped_from if context_clamped_from <= 999_999 else '>999999'}"
        if context_clamped_from is not None
        else ""
    )
    header = (
        f"[grep pattern={_json(pattern)} path={_json(raw_path)} include={_json(include)} "
        f"regex={str(regex).lower()} "
        f"ignore_case={str(ignore_case).lower()} context={context}{clamped_note} limit={limit} "
        f"root={_json(str(workspace.output_dir))} files=1 "
        f"policy={ARTIFACT_POLICY_ID} excluded=0]"
    )
    no_match_text = (
        "Output artifact exceeds the 4 MiB grep limit; use read with offset/limit to inspect it."
        if skipped["too_large"]
        else NO_MATCHES_TEXT
    )
    rendered = _render(
        header=header,
        rows=rows,
        shown=shown,
        truncated=truncated,
        reason=reason,
        skipped=skipped,
        no_match_text=no_match_text,
    )
    return rendered, skipped


async def _list_inventory(
    inventory: GitInventory, cancel: CancelToken, started: float
) -> FileInventory:
    if time.monotonic() - started >= QUERY_TIMEOUT_S:
        raise SearchError("timeout", "search query deadline exceeded")
    try:
        return await inventory.list_files(cancel)
    except InventoryError as exc:
        kind = "timeout" if exc.kind == "timeout" else exc.kind
        raise SearchError(kind, str(exc)) from exc


def _checkpoint(cancel: CancelToken, started: float) -> None:
    """检查取消与原查询 deadline; 清单、扫描与读取都共用同一截止时间."""
    cancel.throw_if_cancelled()
    if time.monotonic() - started >= QUERY_TIMEOUT_S:
        raise SearchError("timeout", "search query deadline exceeded")


async def _yield_and_check(cancel: CancelToken, started: float) -> None:
    """协作点: 先让出 event loop, 再核对同一 token 与原查询 deadline.

    同步 `_checkpoint` 只能看见已经设置的 flag; 同 event loop 里 `call_soon` 排队的
    取消回调必须有机会运行, 因此在逐文件、每块读取前都先 `await asyncio.sleep(0)`。
    """
    await asyncio.sleep(0)
    _checkpoint(cancel, started)


def _json(value: str) -> str:
    """有界 JSON 转义值; 超长时按 UTF-8 边界裁剪并标记, 不产生半个转义序列."""
    if len(value.encode("utf-8")) <= MAX_HEADER_FIELD_BYTES:
        return json.dumps(value, ensure_ascii=False)
    return json.dumps(clipped(value, MAX_HEADER_FIELD_BYTES) + "…[clipped]", ensure_ascii=False)


# --- 命中分组与渲染 ---


def _prepare_needle(pattern: str, ignore_case: bool) -> str:
    if not isinstance(pattern, str) or not pattern:
        raise SearchError("invalid_pattern", "pattern must be a nonempty string")
    if len(pattern.encode("utf-8")) > GREP_MAX_PATTERN_BYTES:
        raise SearchError(
            "invalid_pattern", f"pattern exceeds {GREP_MAX_PATTERN_BYTES} UTF-8 bytes"
        )
    if pattern.splitlines() != [pattern] or "\x00" in pattern:
        raise SearchError(
            "invalid_pattern", "pattern must not contain line separators or NUL"
        )
    return pattern.casefold() if ignore_case else pattern


def _match_lines(text: str, needle: str, ignore_case: bool) -> list[int]:
    """行号与 read 同口径: BOM 剥离后的 splitlines, 从 1 开始."""
    haystack = text.casefold() if ignore_case else text
    if needle not in haystack:
        return []
    return [number for number, line in enumerate(haystack.splitlines(), 1) if needle in line]


@dataclass(frozen=True)
class Block:
    """一段合并后的上下文窗口: 匹配行号 + 窗口内全部 (行号, 文本)."""

    relative_path: str
    matched: tuple[int, ...]
    lines: tuple[tuple[int, str], ...]


def _group_hits(relative: str, lines: list[str], hits: list[int], context: int) -> list[Block]:
    if not hits:
        return []
    if context == 0:
        return [
            Block(relative, (number,), ((number, lines[number - 1]),)) for number in hits
        ]
    blocks: list[Block] = []
    start = max(hits[0] - context, 1)
    matched: list[int] = [hits[0]]
    previous = hits[0]
    for number in hits[1:]:
        if number - previous <= 2 * context:
            matched.append(number)
            previous = number
            continue
        blocks.append(_make_block(relative, lines, start, previous + context, matched))
        start = max(number - context, 1)
        matched = [number]
        previous = number
    blocks.append(_make_block(relative, lines, start, previous + context, matched))
    return blocks


def _make_block(
    relative: str, lines: list[str], start: int, end: int, matched: list[int]
) -> Block:
    end = min(end, len(lines))
    return Block(
        relative,
        tuple(matched),
        tuple((number, lines[number - 1]) for number in range(start, end + 1)),
    )


def _cap_block(block: Block, room: int, context: int) -> tuple[Block, int]:
    """把块裁到 room 条命中; 保留的命中带原有上下文, 被裁掉的命中行不混作上下文."""
    if len(block.matched) <= room:
        return block, len(block.matched)
    allowed = set(block.matched[:room])
    last_kept = block.matched[room - 1]
    next_dropped = block.matched[room]
    end = min(last_kept + context, next_dropped - 1)
    keep = [item for item in block.lines if item[0] <= end]
    return Block(block.relative_path, tuple(sorted(allowed)), tuple(keep)), room


def _display_path(workspace: Workspace, relative: str) -> str:
    """workspace 相对 POSIX 路径; header 给一次 root, 相对路径可直接继续 read."""
    return relative


def _render_block(workspace: Workspace, block: Block, *, display_path: str | None = None) -> str:
    path_text = display_path if display_path is not None else _display_path(workspace, block.relative_path)
    if len(block.lines) == 1 and len(block.matched) == 1:
        number, line = block.lines[0]
        text, clipped_flag = _clip_match_text(line)
        return _json_row(path_text, text, number, clipped_flag)
    text, clipped_lines = _clip_block_lines(block)
    return _json_block(
        path_text, block.lines[0][0], block.lines[-1][0], text, clipped_lines
    )


def _clip_match_text(text: str) -> tuple[str, bool]:
    if len(text.encode("utf-8")) <= MAX_MATCH_TEXT_BYTES:
        return text, False
    return clipped(text, MAX_MATCH_TEXT_BYTES), True


def _clip_block_lines(block: Block) -> tuple[list[str], list[int]]:
    text: list[str] = []
    clipped_lines: list[int] = []
    matched = set(block.matched)
    for number, line in block.lines:
        prefix = ">" if number in matched else " "
        body, was_clipped = _clip_match_text(line)
        if was_clipped:
            clipped_lines.append(number)
        text.append(f"{prefix}{number}:{body}")
    return text, clipped_lines


def _json_row(path_text: str, text: str, line: int, partial: bool) -> str:
    payload: dict[str, object] = {"path": path_text, "line": line, "text": text}
    if partial:
        payload["partial_text"] = True
    return json.dumps(payload, ensure_ascii=False)


def _json_block(
    path_text: str, start: int, end: int, lines: list[str], partial_lines: list[int]
) -> str:
    payload: dict[str, object] = {
        "path": path_text,
        "lines": f"{start}-{end}",
        "text": lines,
    }
    if partial_lines:
        payload["partial_text_lines"] = partial_lines
    return json.dumps(payload, ensure_ascii=False)


def _lines_bytes(lines: list[str]) -> int:
    """`"\\n".join(lines)` 的 UTF-8 字节数."""
    if not lines:
        return 0
    return sum(len(line.encode("utf-8")) for line in lines) + len(lines) - 1


def _render(
    *,
    header: str,
    rows: list[str],
    shown: int,
    truncated: bool,
    reason: str | None,
    skipped: dict[str, int],
    no_match_text: str,
) -> Rendered:
    """先为完整 footer/收窄提示预留预算, 再把整条合法 JSON 行装进剩余空间.

    行放不下时整条丢弃 (不裁 JSON 字段), 状态行始终保持
    `truncated=true complete=false` 并给出原因与收窄提示; 命中放不下时不得复用
    零命中文案。元信息本身放不下时返回有界 error。
    """
    fixed: list[str] = [header]
    skipped_note = ", ".join(
        f"{name}={value}" for name, value in sorted(skipped.items()) if value
    )
    if skipped_note:
        fixed.append(f"[skipped: {clipped(skipped_note, 256)}]")
    if not rows:
        fixed.append(no_match_text)

    def tail(shown_value: int, is_truncated: bool, cause: str | None) -> list[str]:
        lines = [
            f"[shown={shown_value} truncated={str(is_truncated).lower()} "
            f"complete={str(not is_truncated).lower()}"
            + (f" reason={cause}" if is_truncated and cause else "")
            + "]"
        ]
        if is_truncated:
            lines.append(_TRUNCATED_NOTE)
        return lines

    def fit(reserve: list[str]) -> tuple[list[str], int]:
        room = MAX_CONTENT_BYTES - _lines_bytes(fixed + reserve)
        kept: list[str] = []
        used = 0
        for row in rows:
            size = len(row.encode("utf-8")) + 1
            if size > room - used:
                return kept, len(rows) - len(kept)
            kept.append(row)
            used += size
        return kept, 0

    # 元信息本身放不下就是有界 error, 不用裁字段或丢掉状态行来硬塞
    if _lines_bytes(fixed + tail(shown, True, "bytes")) > MAX_CONTENT_BYTES:
        raise SearchError(
            "metadata_too_large",
            "search header metadata does not fit the content budget; narrow path or pattern",
        )
    if not truncated:
        # 未截断 footer 更短: 行全部容纳时就不必截断, 也不虚报 complete
        kept, dropped = fit(tail(shown, False, None))
        if not dropped:
            content = "\n".join(fixed + kept + tail(shown, False, None))
            return Rendered(content, shown, False, None)
    # 预留最坏形态 (带 reason 的截断状态行 + 收窄提示) 再装行: shown 位数只会变少
    cause = reason if truncated and reason else "bytes"
    reserved = tail(shown, True, "bytes")
    kept, dropped = fit(reserved)
    if dropped:
        cause = "bytes"
    kept_shown = _shown_of(kept, shown, len(rows))
    keep_tail = tail(kept_shown, True, cause)
    if kept:
        content = "\n".join(fixed + kept + keep_tail)
    elif rows:
        # 命中存在但一行也放不下: 用收窄提示做正文, 绝不输出零命中文案
        content = "\n".join(fixed + [_TRUNCATED_NOTE, keep_tail[0]])
    else:
        content = "\n".join(fixed + keep_tail)
    if len(content.encode("utf-8")) > MAX_CONTENT_BYTES:  # pragma: no cover - 预留已覆盖
        raise SearchError(
            "metadata_too_large", "rendered search result exceeds the content budget"
        )
    return Rendered(content, kept_shown, True, cause)


def _shown_of(kept: list[str], shown: int, total_rows: int) -> int:
    """content 里实际展示的条目数 (glob 一行 = 一个路径, grep 一行 = 匹配行数)."""
    if len(kept) == total_rows:
        return shown
    if not kept:
        return 0
    matched = 0
    for row in kept:
        try:
            payload = json.loads(row)
        except json.JSONDecodeError:  # pragma: no cover - 行由本模块生成
            continue
        if isinstance(payload, str):
            matched += 1
        elif "line" in payload:
            matched += 1
        else:
            matched += sum(1 for line in payload.get("text", []) if line.startswith(">"))
    return matched

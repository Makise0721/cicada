import asyncio
import subprocess
import sys

import pytest

from cicada.core.cancel import CancelToken
from cicada.plugins.coding.inventory import GitInventory, InventoryError, inventory_plugin
from cicada.plugins.coding.workspace import Workspace
from tests.support.plugins import git


async def test_git_inventory_lists_tracked_deleted_and_nonignored_files(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "deleted.py").write_text("old", encoding="utf-8")
    (tmp_path / "a file 中文.py").write_text("x", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    git(tmp_path, "add", ".")
    (tmp_path / "deleted.py").unlink()
    (tmp_path / "new.py").write_text("new", encoding="utf-8")
    (tmp_path / "ignored.txt").write_text("excluded", encoding="utf-8")
    inventory = await GitInventory(Workspace.create(tmp_path)).list_files(CancelToken())
    assert inventory.paths == (".gitignore", "a file 中文.py", "deleted.py", "new.py")
    by_path = {entry.relative_path: entry for entry in inventory.files}
    assert by_path["deleted.py"].exists is False
    assert by_path["a file 中文.py"].git_modes == ("100644",)
    assert by_path["new.py"].git_modes == ()


async def test_inventory_rejects_non_git_and_nested_root(tmp_path, monkeypatch):
    # fixture 位于主仓库内，显式禁止向父目录发现 Git，才是真正的非 Git 情形。
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    with pytest.raises(InventoryError, match="Git failed"):
        await GitInventory(Workspace.create(tmp_path)).list_files(CancelToken())
    git(tmp_path, "init", "-q")
    sub = tmp_path / "sub"
    sub.mkdir()
    with pytest.raises(InventoryError) as caught:
        await GitInventory(Workspace.create(sub)).list_files(CancelToken())
    assert caught.value.kind == "root_mismatch"


async def test_inventory_excludes_tracked_subtrees_but_not_same_named_file(tmp_path):
    git(tmp_path, "init", "-q")
    for name in ("src/A.py", "src/b.py", ".venv/hidden.py", "src/node_modules/hidden.py", "venv"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    git(tmp_path, "add", ".")
    inventory = await GitInventory(Workspace.create(tmp_path)).list_files(CancelToken())
    assert inventory.paths == ("src/A.py", "src/b.py", "venv")
    assert inventory.excluded_count == 2
    assert ".venv" in inventory.exclusions


async def test_inventory_excludes_internal_staging_material(tmp_path):
    """评估 M6: 跨卷发布保留的 `.cicada-mutation-<32hex>` 暂存材料不入用户清单."""
    git(tmp_path, "init", "-q")
    staging = tmp_path / (".cicada-mutation-" + "a" * 32)
    staging.mkdir()
    (staging / "old.bak").write_text("internal", encoding="utf-8")
    lookalike = tmp_path / ".cicada-mutation-not-a-marker"
    lookalike.mkdir()
    (lookalike / "notes.txt").write_text("user", encoding="utf-8")
    (tmp_path / "src.py").write_text("x", encoding="utf-8")
    # 模拟发布后遗留的未跟踪材料，同时让正常用户文件进入 Git 索引。
    git(tmp_path, "add", lookalike.name, "src.py")
    inventory = await GitInventory(Workspace.create(tmp_path)).list_files(CancelToken())
    assert inventory.paths == (".cicada-mutation-not-a-marker/notes.txt", "src.py")
    assert inventory.excluded_count == 1


async def test_inventory_preserves_gitlink_symlink_modes_and_merge_duplicates(tmp_path):
    git(tmp_path, "init", "-q")
    oid = git(tmp_path, "hash-object", "-w", "--stdin", input=b"object").strip()
    # 只操作本 fixture index，含三个未合并 stage；不 checkout 外部仓库或链接。
    records = b"".join(mode + b" " + oid + b" " + stage + b"\t" + path + b"\n" for mode, stage, path in (
        (b"160000", b"0", b"module"), (b"120000", b"0", b"link"),
        (b"100644", b"1", b"conflict.py"), (b"100644", b"2", b"conflict.py"),
        (b"100755", b"3", b"conflict.py")))
    git(tmp_path, "update-index", "--index-info", input=records)
    inventory = await GitInventory(Workspace.create(tmp_path)).list_files(CancelToken())
    assert inventory.paths == ("conflict.py", "link", "module")
    by_path = {e.relative_path: e for e in inventory.files}
    assert by_path["module"].is_submodule
    assert by_path["link"].is_reparse
    assert by_path["conflict.py"].git_modes == ("100644", "100755")


async def test_inventory_rejects_case_aliases_in_git_index(tmp_path):
    git(tmp_path, "init", "-q")
    oid = git(tmp_path, "hash-object", "-w", "--stdin", input=b"x").strip()
    git(tmp_path, "update-index", "--index-info", input=b"100644 " + oid + b"\tA.py\n100644 " + oid + b"\ta.py\n")
    with pytest.raises(InventoryError) as caught:
        await GitInventory(Workspace.create(tmp_path)).list_files(CancelToken())
    assert caught.value.kind == "alias_conflict"


@pytest.mark.parametrize("limit,kind", [({"max_paths": 1}, "path_limit"), ({"max_output_bytes": 400}, "output_limit")])
async def test_inventory_limits_fail_without_returning_partial_files(tmp_path, limit, kind):
    git(tmp_path, "init", "-q")
    for i in range(12):
        (tmp_path / f"file-{i:02}.py").write_text("x", encoding="utf-8")
    git(tmp_path, "add", ".")
    with pytest.raises(InventoryError) as caught:
        await GitInventory(Workspace.create(tmp_path), **limit).list_files(CancelToken())
    assert caught.value.kind == kind


async def test_inventory_records_junction_ancestor_before_following_it(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    target = tmp_path / "target"
    target.mkdir()
    (target / "outside.py").write_text("x", encoding="utf-8")
    link = root / "jump"
    result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
    if result.returncode:
        pytest.skip("junction creation unavailable on this host")
    oid = git(root, "hash-object", "-w", "--stdin", input=b"old").strip()
    git(root, "update-index", "--index-info", input=b"100644 " + oid + b"\tjump/outside.py\n")
    inventory = await GitInventory(Workspace.create(root)).list_files(CancelToken())
    entry = next(e for e in inventory.files if e.relative_path == "jump/outside.py")
    assert entry.reparse_paths == ("jump",)
    assert entry.is_reparse


@pytest.mark.parametrize("stop", ["deadline", "token", "task"])
async def test_inventory_cleans_spawned_process_on_deadline_or_cancellation(tmp_path, monkeypatch, stop):
    # OS adapter seam：真实 Python 子进程模拟不结束的 Git；不模拟清单/快照逻辑。
    create_process = asyncio.create_subprocess_exec
    started = asyncio.Event()
    processes = []

    async def launch(*args, **kwargs):
        process = await create_process(sys.executable, "-c", "import time; time.sleep(30)", **kwargs)
        processes.append(process)
        started.set()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    token = CancelToken()
    task = asyncio.create_task(GitInventory(Workspace.create(tmp_path), timeout_s=0.1 if stop == "deadline" else 5).list_files(token))
    await asyncio.wait_for(started.wait(), timeout=3)
    if stop == "token":
        token.cancel()
    elif stop == "task":
        task.cancel()
    with pytest.raises(InventoryError if stop == "deadline" else asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=3)
    assert processes[0].returncode is not None


async def test_inventory_plugin_is_resolved_at_real_bootstrap(tmp_path):
    from cicada.boot import bootstrap
    from cicada.core.ports import StreamDone
    from cicada.plugins.fake_model import FakeModel, fake_model_plugin
    from cicada.plugins.coding.workspace import workspace_plugin
    from cicada.runtime.runtime import CapabilityError

    git(tmp_path, "init", "-q")
    (tmp_path / "new.py").write_text("x", encoding="utf-8")
    app = await bootstrap([inventory_plugin(), workspace_plugin(tmp_path), fake_model_plugin(FakeModel([[StreamDone("stop")]]))], tool_capabilities=())
    inventory = await app.runtime.capability("coding.inventory").list_files(CancelToken())
    assert inventory.paths == ("new.py",)
    assert (await app.agent.run("ordinary task")).stop_reason == "stop"
    await app.aclose()
    with pytest.raises(CapabilityError):
        app.runtime.capability("coding.inventory")


async def test_inventory_missing_git_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    with pytest.raises(InventoryError) as caught:
        await GitInventory(Workspace.create(tmp_path)).list_files(CancelToken())
    assert caught.value.kind == "git_unavailable"


async def test_inventory_concurrent_ls_files_enforces_combined_output_limit(tmp_path):
    """并发 ls-files --cached 与 --others 时，总字节预算仍按两路之和强制执行."""
    git(tmp_path, "init", "-q")
    for i in range(6):
        (tmp_path / f"tracked-{i:02d}-{'a' * 30}.py").write_text("x", encoding="utf-8")
    git(tmp_path, "add", ".")
    for i in range(6):
        (tmp_path / f"untracked-{i:02d}-{'b' * 30}.py").write_text("x", encoding="utf-8")
    ws = Workspace.create(tmp_path)
    root_out = subprocess.check_output(["git", "-C", str(tmp_path), "rev-parse", "--show-toplevel"])
    cached_out = subprocess.check_output(["git", "-C", str(tmp_path), "ls-files", "--cached", "--stage", "-z"])
    others_out = subprocess.check_output(["git", "-C", str(tmp_path), "ls-files", "--others", "--exclude-standard", "-z"])
    # 单路均不超预算，但两路之和超过预算。
    limit = len(root_out) + max(len(cached_out), len(others_out)) + 1
    assert len(root_out) + len(cached_out) + len(others_out) > limit
    with pytest.raises(InventoryError) as caught:
        await GitInventory(ws, max_output_bytes=limit).list_files(CancelToken())
    assert caught.value.kind == "output_limit"


async def test_inventory_ancestor_cache_preserves_reparse_and_missing_siblings(tmp_path):
    """同切片祖先目录缓存对同目录下多个缺失/junction 兄弟路径返回一致事实."""
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    gone = root / "gone"
    gone.mkdir()
    (gone / "a.py").write_text("a", encoding="utf-8")
    (gone / "b.py").write_text("b", encoding="utf-8")
    git(root, "add", ".")
    (gone / "a.py").unlink()
    (gone / "b.py").unlink()
    gone.rmdir()
    target = tmp_path / "target"
    target.mkdir()
    (target / "x.py").write_text("x", encoding="utf-8")
    (target / "y.py").write_text("y", encoding="utf-8")
    link = root / "jump"
    result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
    if result.returncode != 0:
        inventory = await GitInventory(Workspace.create(root)).list_files(CancelToken())
        by_path = {entry.relative_path: entry for entry in inventory.files}
        assert by_path["gone/a.py"].exists is False
        assert by_path["gone/b.py"].exists is False
        pytest.skip("junction creation unavailable on this host")
    oid = git(root, "hash-object", "-w", "--stdin", input=b"old").strip()
    git(
        root,
        "update-index",
        "--index-info",
        input=b"100644 " + oid + b" 0\tjump/x.py\n100644 " + oid + b" 0\tjump/y.py\n",
    )
    inventory = await GitInventory(Workspace.create(root)).list_files(CancelToken())
    by_path = {entry.relative_path: entry for entry in inventory.files}
    assert by_path["gone/a.py"].exists is False
    assert by_path["gone/b.py"].exists is False
    assert by_path["jump/x.py"].reparse_paths == ("jump",)
    assert by_path["jump/y.py"].reparse_paths == ("jump",)
    assert by_path["jump/x.py"].exists is None
    assert by_path["jump/y.py"].exists is None


@pytest.mark.parametrize("stop", ["sibling_error", "token", "task"])
async def test_inventory_concurrent_ls_files_cleans_sibling_subprocess(tmp_path, monkeypatch, stop):
    """rev-parse 通过后并发 ls-files 任一路失败或取消时，兄弟 git 子进程必须真实退出."""
    git(tmp_path, "init", "-q")
    (tmp_path / "a.py").write_text("x", encoding="utf-8")
    git(tmp_path, "add", "a.py")

    create_process = asyncio.create_subprocess_exec
    hanging_started = asyncio.Event()
    cached_started = asyncio.Event()
    hanging_procs = []

    async def launch(*args, **kwargs):
        if "--others" in args:
            proc = await create_process(sys.executable, "-c", "import time; time.sleep(30)", **kwargs)
            hanging_procs.append(proc)
            hanging_started.set()
            return proc
        if "--cached" in args:
            if stop == "sibling_error":
                await hanging_started.wait()
                return await create_process(
                    sys.executable, "-c", "import sys; sys.stderr.write('boom\\n'); sys.exit(2)", **kwargs
                )
            proc = await create_process(sys.executable, "-c", "import time; time.sleep(30)", **kwargs)
            hanging_procs.append(proc)
            cached_started.set()
            return proc
        return await create_process(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    token = CancelToken()
    task = asyncio.create_task(GitInventory(Workspace.create(tmp_path)).list_files(token))
    await asyncio.wait_for(hanging_started.wait(), timeout=5)
    if stop != "sibling_error":
        await asyncio.wait_for(cached_started.wait(), timeout=5)
    if stop == "token":
        token.cancel()
    elif stop == "task":
        task.cancel()
    with pytest.raises(InventoryError if stop == "sibling_error" else asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    expected_procs = 1 if stop == "sibling_error" else 2
    assert len(hanging_procs) == expected_procs
    assert all(proc.returncode is not None for proc in hanging_procs)


async def test_inventory_multi_worker_inspect_preserves_order_and_drains_on_cancel(tmp_path, monkeypatch):
    """超过单切片阈值时，多 worker 保持排序输出并在取消时等全部线程退出."""
    import threading
    from cicada.plugins.coding import inventory as inventory_module

    git(tmp_path, "init", "-q")
    expected = []
    for d in range(4):
        sub = tmp_path / f"dir{d}"
        sub.mkdir()
        for f in range(20):
            rel = f"dir{d}/f{f:02d}.py"
            (tmp_path / rel).write_text("x", encoding="utf-8")
            expected.append(rel)
    git(tmp_path, "add", ".")
    ws = Workspace.create(tmp_path)
    inv = GitInventory(ws)
    record = await inv.list_files(CancelToken())
    assert list(record.paths) == sorted(expected, key=lambda p: (p.casefold(), p))

    # 取消时必须等正在阻塞 lstat 的 worker 线程完全退出后再返回。
    entered = threading.Event()
    release = threading.Event()
    in_flight = 0
    lock = threading.Lock()
    real_inspect = GitInventory._inspect_path

    def slow_inspect(self, parts, *, dir_cache=None):
        nonlocal in_flight
        with lock:
            in_flight += 1
        try:
            if parts == ["dir0", "f00.py"]:
                entered.set()
                release.wait(5)
            return real_inspect(self, parts, dir_cache=dir_cache)
        finally:
            with lock:
                in_flight -= 1

    monkeypatch.setattr(inventory_module.GitInventory, "_inspect_path", slow_inspect)
    token = CancelToken()
    task = asyncio.create_task(inv.list_files(token))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert in_flight == 0

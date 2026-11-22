"""票据 05 组合检查: 持久会话的恢复显示、异步清空屏障、保存失败显示与状态页.

真实共享应用 + fake 模型 (与 test_conversation_view 同构的 Harness 驱动);
存档经真实 open_application 保存/恢复。失败路径用 port seam 注入。
"""

from __future__ import annotations

import asyncio

import pytest
from dataclasses import replace as dc_replace
from pathlib import Path

from test_conversation_view import (
    Harness,
    _config,
    _prompt_info,
    _repo,
    _script,
    _wait_until,
    session_idle,
)

from cicada.application import PersistenceConfig, open_application
from cicada.budget import BudgetConfig
from cicada.ui.main_screen import strip_terminal_sequences
from cicada.persistence.contracts import LaunchIdentity


async def test_new_command_publish_resets_display_but_waits_for_real_retirement(tmp_path, monkeypatch):
    from prompt_toolkit.key_binding.key_processor import KeyPress
    from prompt_toolkit.keys import Keys
    from cicada.ui.commands import SlashCommandMenu
    from cicada.ui.frontend import MainScreenFrontend
    from cicada.ui.terminal_io import FakeTerminal

    root = _repo(tmp_path)
    session = await open_application(_persistence_config(root, _script(
        {"text": "旧会话回答", "stop": True}, {"text": "新回答", "stop": True}), session_id=None))
    harness = Harness(session)
    view = harness.view
    frontend = MainScreenFrontend(FakeTerminal(), document_lines=view.document_lines,
        layout_document=view.layout_document, editor=view.editor, on_submit=view.on_submit,
        command_menu=SlashCommandMenu())
    view.on_session_prepare = frontend.prepare_session_change
    view.on_session_changed = frontend.reset_session_display
    source = session._store.capture()
    close_entered, close_release = asyncio.Event(), asyncio.Event()
    original = source.aclose

    async def gated_close():
        close_entered.set()
        await close_release.wait()
        await original()

    monkeypatch.setattr(source, "aclose", gated_close)
    enter = KeyPress(Keys.ControlM, "\r")
    try:
        harness.submit("旧会话问题")
        assert await _wait_until(lambda: session_idle(session) and not view.enter_barrier())
        totals = view.transcript.metrics_fact()
        view.editor.set_text("/new")
        frontend._on_input_batch([enter, KeyPress("x", "x"), enter])
        assert session.session_management_active and view.enter_barrier()
        assert view.editor.get_text() == "/newx", "准备中保留草稿且同批Enter不能编码"
        await close_entered.wait()
        assert session.session_generation == 1 and view.editor.is_empty()
        assert session.session_management_active and view.enter_barrier()
        assert "旧会话" not in "\n".join(harness.lines(80))
        assert view.transcript.metrics_fact() == totals
        view.handle_ctrl_c()  # 发布后取消不能伪装没有切换。
        close_release.set()
        await view._new_task
        assert not view.enter_barrier()
        assert harness.submit("新问题")
        assert await _wait_until(lambda: session_idle(session) and not view.enter_barrier())
        assert session.persistence.saved_request_count == 1
        for width in (24, 80):
            assert "旧会话" not in "\n".join(harness.lines(width))
    finally:
        close_release.set()
        frontend._stopped = True
        await session.aclose()
        harness.close()


async def test_new_prepare_rejection_preserves_full_draft_and_old_session(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    session = await open_application(_persistence_config(root, _script(), session_id=None))
    harness = Harness(session)
    view = harness.view
    source = session.persistence.session_id

    def failed_open():
        raise OSError("prepare injected failure")

    monkeypatch.setattr(session, "_new_store_factory", failed_open)
    view.editor.set_text("/new")
    before = (view.editor.state, tuple(view.editor.state.lines), view.editor.state.cursor_line,
              view.editor.state.cursor_col, view.editor._undo.__dict__.copy())
    try:
        assert not view.on_submit("/new")
        await view._new_task
        assert (view.editor.state, tuple(view.editor.state.lines), view.editor.state.cursor_line,
              view.editor.state.cursor_col, view.editor._undo.__dict__.copy()) == before
        assert session.persistence.session_id == source and session.session_generation == 0
        assert not view.enter_barrier() and "prepare injected failure" in "\n".join(harness.lines(80))
    finally:
        await session.aclose()
        harness.close()


async def test_name_command_same_batch_barrier_query_clear_and_list(tmp_path):
    from cicada.core.cancel import CancelToken
    from prompt_toolkit.key_binding.key_processor import KeyPress
    from prompt_toolkit.keys import Keys
    from cicada.__main__ import render_session_page
    from cicada.plugins.session_store import list_sessions
    from cicada.ui.commands import SlashCommandMenu
    from cicada.ui.frontend import MainScreenFrontend
    from cicada.ui.terminal_io import FakeTerminal
    from cicada.ui.session_selector import SessionSelectorState

    root = _repo(tmp_path)
    session = await open_application(_persistence_config(root, _script(), session_id=None))
    harness = Harness(session)
    view = harness.view
    frontend = MainScreenFrontend(
        FakeTerminal(80, 24), document_lines=view.document_lines, layout_document=view.layout_document,
        editor=view.editor, on_submit=view.on_submit, command_menu=SlashCommandMenu(),
    )
    enter = KeyPress(Keys.ControlM, '\r')
    try:
        view.editor.set_text('/name 中文 空档')
        frontend._on_input_batch([enter, KeyPress('x', 'x'), enter])
        assert view._gate.session_managing and session.session_management_active
        assert view.editor.get_text() == 'x'
        assert session.history == ()
        await view._name_task
        assert not view.enter_barrier() and view.editor.get_text() == 'x'
        assert session.persistence.user_name == '中文 空档'
        assert harness.submit('/name')
        assert '中文 空档' in '\n'.join(harness.lines(80))
        directory = root / '.cicada' / 'sessions'
        page = list_sessions(directory=directory)
        assert '中文 空档' in '\n'.join(render_session_page(page))
        selector = SessionSelectorState()
        selector.accept_observation(await session.observe_session_catalog(CancelToken()))
        assert '中文 空档' in '\n'.join(selector.render_lines(80))
        assert harness.submit('/name --clear extra')
        await view._name_task
        assert session.persistence.user_name == '--clear extra', '保留参数只精确匹配'
        assert harness.submit('/name --clear')
        await view._name_task
        assert session.persistence.user_name is None
        assert '未命名' in '\n'.join(render_session_page(list_sessions(directory=directory)))
        assert harness.submit('/name bad\n')
        assert session.persistence.user_name is None and session.history == ()
        assert not view._gate.session_managing
        await asyncio.sleep(0)
        view.editor.set_text('/name ' + 'x' * 81)
        frontend._on_input_batch([enter, KeyPress('x', 'x'), enter])
        assert not session.session_management_active and not view._gate.session_managing
        assert view.editor.get_text() == 'x' and session.history == ()
        await asyncio.sleep(0)
        assert not view.enter_barrier(), '拒绝批结束后没有遗留管理预约'
        for width in (24, 80):
            harness.lines(width)
    finally:
        frontend._stopped = True
        await session.aclose()
        harness.close()
    ephemeral = await open_application(_config(root, _script()))
    harness = Harness(ephemeral)
    view = harness.view
    frontend = MainScreenFrontend(
        FakeTerminal(80, 24), document_lines=view.document_lines, layout_document=view.layout_document,
        editor=view.editor, on_submit=view.on_submit, command_menu=SlashCommandMenu(),
    )
    try:
        view.editor.set_text('/name unavailable')
        frontend._on_input_batch([enter, KeyPress('x', 'x'), enter])
        await asyncio.sleep(0)
        assert not view._gate.busy() and ephemeral.history == ()
        assert view.editor.get_text() == 'x' and not view.enter_barrier()
    finally:
        frontend._stopped = True
        await ephemeral.aclose()
        harness.close()


def _persistence_config(root: Path, script: list, *, session_id: str | None):
    from cicada.application import PersistenceConfig as _PC

    info = _prompt_info(root)
    identity = LaunchIdentity(
        provider="fake", model="fake", base_url=None, think=None, options={},
        max_turns=6, prompt_version=info.version, prompt_sha256=info.prompt_sha256,
        instructions_sha256=None, checks_signature=None, sources={},
    )
    return dc_replace(
        _config(root, script),
        persistence=_PC(session_id=session_id, identity=identity),
    )


async def test_restored_display_projected_before_live_requests(tmp_path):
    """A13: 订阅前注入只读恢复显示; 新请求追加, 旧回答不重放。"""
    root = _repo(tmp_path)
    session = await open_application(
        _persistence_config(root, _script({"text": "第一轮回答", "stop": True}), session_id=None)
    )
    first = Harness(session)
    assert first.submit("第一问")
    await first.wait_request_done()
    session_id = session.persistence.session_id
    await session.aclose()
    first.close()

    resumed_session = await open_application(
        _persistence_config(root, _script({"text": "恢复后的回答", "stop": True}), session_id=session_id)
    )
    resumed = Harness(resumed_session)
    try:
        rendered = chr(10).join(resumed.lines(80))
        assert "已恢复历史：1 条请求" in rendered
        assert "第一问" in rendered and "第一轮回答" in rendered
        assert "恢复为查看状态" not in rendered
        assert resumed_session.persistence.restored_request_count == 1
        assert resumed.submit("第二问")
        await resumed.wait_request_done()
        assert "恢复后的回答" in chr(10).join(resumed.lines(80))
        assert resumed_session.persistence.saved_request_count == 1
    finally:
        await resumed_session.aclose()
        resumed.close()


async def test_view_only_restore_shows_reason_and_refuses_requests(tmp_path):
    root = _repo(tmp_path)
    script = _script(
        {"tool_calls": [{"id": "c1", "name": "powershell",
                         "arguments": {"command": "Start-Sleep -Seconds 30", "timeout": 30}}],
         "tool_use": True},
        {"text": "done", "stop": True},
    )
    session = await open_application(_persistence_config(root, script, session_id=None))
    task = asyncio.create_task(session.execute("会留下未证终结的请求"))
    await asyncio.sleep(0.3)
    session.cancel()
    await asyncio.wait_for(task, timeout=15)
    session_id = session.persistence.session_id
    await session.aclose()

    resumed_session = await open_application(
        _persistence_config(root, _script(), session_id=session_id)
    )
    resumed = Harness(resumed_session)
    try:
        assert resumed_session.view_only_reason is not None
        rendered = chr(10).join(resumed.lines(80))
        assert "恢复为查看状态" in rendered and "powershell" in rendered
        assert resumed.submit("新请求")
        assert await _wait_until(
            lambda: "view-only" in chr(10).join(resumed.lines(80))
        ), "查看状态的拒绝事实如实成条"
    finally:
        await resumed_session.aclose()
        resumed.close()


async def test_persistent_clear_barriers_input_until_settled(tmp_path):
    """A14/A10: /clear 经共享 async 入口; 提交期间 Enter 拒绝草稿保留; 落定后释放。"""
    root = _repo(tmp_path)
    session = await open_application(
        _persistence_config(root, _script({"text": "答", "stop": True}), session_id=None)
    )
    harness = Harness(session)
    try:
        assert harness.submit("第一问")
        await harness.wait_request_done()

        assert harness.submit("/clear")
        assert harness.view._gate.clearing, "命令处置时屏障已同步置位"
        harness.bundle["editor"].set_text("清空中的新请求")
        assert not harness.submit("清空中的新请求"), "屏障内 Enter 不提交"
        assert "清空中的新请求" in harness.bundle["editor"].get_text(), "草稿保留"
        assert await _wait_until(lambda: not harness.view._gate.clearing), "清空落定后释放屏障"
        rendered = chr(10).join(harness.lines(80))
        assert "已清空模型历史" in rendered
        assert harness.submit("清空后的新请求")
        await harness.wait_request_done()
        assert session.persistence.context_generation == 1
    finally:
        await session.aclose()
        harness.close()


async def test_save_failure_shown_and_followups_refused(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    session = await open_application(
        _persistence_config(root, _script({"text": "答", "stop": True}), session_id=None)
    )
    from cicada.persistence.contracts import StorageWriteError

    async def failing(*args, **kwargs):
        raise StorageWriteError("disk gone")

    session._store.capture().commit_request = failing  # type: ignore[method-assign]
    harness = Harness(session)
    try:
        assert harness.submit("第一问")
        assert await _wait_until(lambda: session_idle(session))
        assert await _wait_until(
            lambda: "[session save failed:" in chr(10).join(harness.lines(80))
        ), "保存失败如实显示"
        await harness.wait_request_done()
        before = (session.history, session.persistence.saved_request_count,
                  len(session.process_model_calls))
        assert harness.submit("第二问")
        await harness.wait_request_done()
        assert await _wait_until(
            lambda: "storage_failed" in chr(10).join(harness.lines(80))
        ), "锁存拒绝后继编码"
        assert (session.history, session.persistence.saved_request_count,
                len(session.process_model_calls)) == before, "拒绝不新增模型或保存事实"
    finally:
        await session.aclose()
        harness.close()


async def test_persistence_facts_survive_save(tmp_path):
    """原 /status 的会话 ID/模式/代次/计数段随命令删除; 应用侧事实仍可读。"""
    root = _repo(tmp_path)
    session = await open_application(
        _persistence_config(root, _script({"text": "答", "stop": True}), session_id=None)
    )
    harness = Harness(session)
    try:
        assert harness.submit("第一问")
        await harness.wait_request_done()
        state = session.persistence
        assert state is not None
        assert state.session_id
        assert state.mode == "save"
        assert state.context_generation == 0
        assert state.saved_request_count == 1
        assert harness.submit("/status") is False, "命令已删除, 按未知处理"
    finally:
        await session.aclose()
        harness.close()


async def test_compacted_session_restore_shows_boundary_and_rebuilds_summary_facts(tmp_path):
    """04/A12: 压缩后保存→恢复: 原始消息仍成条 + 压缩边界程序条目 +
    摘要计量/压缩事实从摘要记录一次重建 (不随显示重复累计)."""
    root = _repo(tmp_path)
    script = _script(
        {"text": "答一", "stop": True},
        {"text": "答二", "stop": True},
        {"text": "较早请求的摘要正文", "stop": True},  # 摘要通道复用同一 fake 适配器
    )
    from cicada.core.ports import ModelMetrics
    for entry in script:
        entry[-1] = dc_replace(entry[-1], metrics=ModelMetrics(10, 2, cache_hit_input_tokens=7, cache_miss_input_tokens=3))
    session = await open_application(dc_replace(
        _persistence_config(root, script, session_id=None),
        budget=BudgetConfig(num_ctx=1_000_000, num_predict=2048),
    ))
    harness = Harness(session)
    try:
        session_id = session.persistence.session_id
        assert harness.submit("第一问")
        await harness.wait_request_done()
        assert harness.submit("第二问")
        await harness.wait_request_done()
        assert harness.submit("/compact")
        assert await _wait_until(lambda: not harness.view._gate.compacting)
        assert len(session.summary_records) == 1
        coverage = (
            session.summary_records[0].first_request_seq,
            session.summary_records[0].last_request_seq,
        )
    finally:
        await session.aclose()
        harness.close()

    resumed_session = await open_application(dc_replace(
        _persistence_config(root, _script(), session_id=session_id),
        budget=BudgetConfig(num_ctx=1_000_000, num_predict=2048),
    ))
    resumed = Harness(resumed_session)
    try:
        rendered = strip_terminal_sequences(chr(10).join(resumed.lines(90)))
        assert f"覆盖 seq {coverage[0]}..{coverage[1]}" in rendered
        assert "压缩边界" in rendered
        assert "模型所见为该摘要而非本段原文" in rendered
        for text in ("第一问", "答一", "第二问", "答二"):
            assert text in rendered, "原始消息全部仍成条, 不清空不隐藏"
        records = resumed_session.summary_records
        assert len(records) == 1, "恢复重建摘要事实"
        assert records[0].last_request_seq == resumed_session.restored_requests[0].seq
        # /status 已删除: 摘要计量从应用侧只读出口核对 (原显示行不再存在)
        assert records[0].metrics is not None
        assert records[0].metrics.input_tokens == 10
        assert records[0].metrics.cache_hit_input_tokens == 7
        assert resumed.view.transcript.cache_summary().endswith("尚无调用"), "恢复普通计量不导入本进程"
        assert resumed_session.budget.anchor is None, "恢复计量不恢复锚"
    finally:
        await resumed_session.aclose()
        resumed.close()


async def test_clear_failure_shows_error_and_releases_barrier(tmp_path, monkeypatch):
    """审查 05-F9: 清空提交失败 → 屏障释放 + 错误如实成条 (内存历史由应用保证不变)."""
    from cicada.persistence.contracts import StorageWriteError

    root = _repo(tmp_path)
    session = await open_application(
        _persistence_config(root, _script({"text": "答", "stop": True}), session_id=None)
    )
    harness = Harness(session)
    try:
        assert harness.submit("第一问")
        await harness.wait_request_done()

        async def failing(epoch_id):
            raise StorageWriteError("disk gone")

        session._store.commit_clear = failing  # type: ignore[method-assign]
        assert harness.submit("/clear")
        assert await _wait_until(lambda: not harness.view._gate.clearing), "失败后屏障释放"
        rendered = strip_terminal_sequences(chr(10).join(harness.lines(80)))
        assert "清空提交失败" in rendered
        assert "disk gone" in rendered
    finally:
        await session.aclose()
        harness.close()


async def test_resume_modal_search_cancel_conflict_adopt_and_aba_display(tmp_path):
    from prompt_toolkit.key_binding.key_processor import KeyPress
    from prompt_toolkit.keys import Keys
    from cicada.ui.frontend import MainScreenFrontend
    from cicada.ui.commands import SlashCommandMenu
    from cicada.ui.terminal_io import FakeTerminal
    from test_persistence_application import _check_config, _CHECK_RUN

    root = _repo(tmp_path)
    session = await open_application(_check_config(root, (_CHECK_RUN, {"text": "A原文", "stop": True},)))
    harness = Harness(session)
    view = harness.view
    frontend = MainScreenFrontend(FakeTerminal(40, 12), document_lines=view.document_lines,
        layout_document=view.layout_document, editor=view.editor, on_submit=view.on_submit,
        command_menu=SlashCommandMenu(), session_modal=view.session_modal)
    view.on_session_prepare = frontend.prepare_session_change
    view.on_session_changed = frontend.reset_session_display
    enter, escape = KeyPress(Keys.ControlM, "\r"), KeyPress(Keys.Escape, "\x1b")

    def search_select(session_id):
        frontend._on_input_batch([KeyPress(Keys.BracketedPaste, session_id), enter, enter])

    try:
        await session.execute("A问题")
        a_id = session.persistence.session_id
        assert not view.on_submit("/new")
        await view._new_task
        b_id = session.persistence.session_id
        view.editor.set_text("旧草稿 中文")
        view.editor.move_cursor(0, -1)
        before = (view.editor.state, view.editor.state.cursor_col, tuple(view.editor._undo._items))
        assert not view.on_submit("/resume")
        assert await _wait_until(lambda: not view.session_modal.state.loading)
        for columns, rows in ((24, 4), (80, 12)):
            lines = view.session_modal.render(columns, rows)
            assert len(lines) <= rows
        frontend._on_input_batch([KeyPress("中", "中"), escape, enter, KeyPress("x", "x")])
        assert not view.session_modal.active and not view.enter_barrier()
        assert before == (view.editor.state, view.editor.state.cursor_col, tuple(view.editor._undo._items))
        assert session.persistence.session_id == b_id
        assert not view.on_submit("/resume")
        assert await _wait_until(lambda: not view.session_modal.state.loading)
        search_select(b_id)
        assert await _wait_until(lambda: not view.session_modal.active)
        assert session.session_generation == 1 and before[0] is view.editor.state
        # 新目标冲突时释放lease，用户显式按 C 才采用当前配置。
        archive = session._resume_store_factory(a_id)
        identity = archive.recovery_snapshot().identity
        await archive.start_epoch(dc_replace(identity, launch=dc_replace(identity.launch, think=True)))
        await archive.aclose()
        assert not view.on_submit("/resume")
        assert await _wait_until(lambda: not view.session_modal.state.loading)
        search_select(a_id)
        assert await _wait_until(lambda: view.session_modal._conflict is not None)
        assert "think" in "\n".join(view.session_modal.render(100, 12))
        assert session.persistence.session_id == b_id and before[0] is view.editor.state
        frontend._on_input_batch([KeyPress("c", "c"), enter])
        assert await _wait_until(lambda: not view.session_modal.active)
        assert session.persistence.session_id == a_id and view.editor.is_empty()
        assert "A原文" in "\n".join(harness.lines(80))
        restored_action = view.layout_document(80).hits[0].action
        totals = view.transcript.metrics_fact()
        await session.submit_resume_session(b_id).wait()
        await session.submit_resume_session(a_id).wait()
        assert session.session_generation == 4 and view.transcript.metrics_fact() == totals
        assert view.layout_document(80).hits[0].action != restored_action
        current_lines = harness.lines(80)
        view.execute_display_action(restored_action)
        assert harness.lines(80) == current_lines, "旧A工具显示动作不能复活到新A"
    finally:
        await view.session_modal.close()
        frontend._stopped = True
        await session.aclose()
        harness.close()


async def test_resume_query_cancel_refresh_and_frontend_close_wait_real_worker(tmp_path, monkeypatch):
    import threading
    from prompt_toolkit.key_binding.key_processor import KeyPress
    from prompt_toolkit.keys import Keys
    from cicada.ui.frontend import MainScreenFrontend
    from cicada.ui.terminal_io import FakeTerminal

    session = await open_application(_persistence_config(_repo(tmp_path), _script(), session_id=None))
    harness = Harness(session)
    view = harness.view
    terminal = FakeTerminal(40, 12)
    frontend = MainScreenFrontend(terminal, document_lines=view.document_lines, editor=view.editor,
                                 on_submit=view.on_submit, session_modal=view.session_modal)
    view.on_session_prepare = frontend.prepare_session_change
    entered, release = threading.Event(), threading.Event()
    reader = session._catalog_reader
    original = reader._observe
    calls = []

    def gated(stop):
        calls.append(stop)
        entered.set()
        assert release.wait(5)
        return original(stop)

    monkeypatch.setattr(reader, "_observe", gated)
    view.editor.set_text("/resume")
    runner = asyncio.create_task(frontend.run_async())
    try:
        await asyncio.sleep(0)
        assert not view.on_submit("/resume")
        assert await asyncio.to_thread(entered.wait, 5)
        frontend._on_input_batch([KeyPress(Keys.ControlR, "\x12")])
        frontend._on_input_batch([KeyPress(Keys.ControlC, "\x03"), KeyPress(Keys.ControlM, "\r")])
        assert view.session_modal.active and view.enter_barrier() and len(calls) == 1
        frontend._on_input_batch([KeyPress(Keys.ControlM, "\r"), KeyPress("x", "x")])
        assert view.editor.get_text() == "/resume"
        frontend.request_exit()
        await asyncio.sleep(0)
        runner.cancel()
        await asyncio.sleep(0)
        assert not runner.done() and not terminal.stopped
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await runner
        assert not view.session_modal.active and len(calls) == 1 and terminal.stopped
    finally:
        release.set()
        if not runner.done():
            frontend.request_exit()
            await runner
        await session.aclose()
        harness.close()


async def test_tui_resume_surfaces_deferred_legacy_restore_repair_warning(tmp_path, monkeypatch):
    from dataclasses import replace as dc_replace
    from cicada.application import SessionChanged
    from cicada.plugins.coding import restore_store
    from cicada.plugins.session_store import open_session_store
    from cicada.plugins.session_store.migration import migrate_legacy_session

    root = _repo(tmp_path)
    runtime = tmp_path / "runtime"
    session = await open_application(
        dc_replace(_persistence_config(root, _script(), session_id=None), runtime_dir=runtime)
    )
    identity = session._store.recovery_snapshot().identity
    # 构造旧档：已发布到目标目录，但缺失 before 材料；同时占满配额使修补延后。
    legacy_store = open_session_store(directory=root / ".cicada" / "sessions", session_id=None, workspace=root)
    await legacy_store.start_epoch(identity)
    legacy_id = legacy_store.session_id
    await legacy_store.aclose()
    old_points = restore_store.RestoreStore(root)
    old_points.begin_request("legacy", "epoch", legacy_id)
    saved = old_points.capture(path="a.txt", op="modify", before=b"base", after=b"changed")
    old_points.settle(saved, commit_state="committed")
    old_points.end_request()
    assert migrate_legacy_session(root, legacy_id, runtime_dir=runtime) is None
    (runtime / "restore" / "blobs" / saved.before_sha256).unlink()
    peer_points = restore_store.RestoreStore(root, data_dir=runtime)
    peer_points.begin_request("peer", "epoch", "peer-session")
    peer = peer_points.capture(path="other.txt", op="create", before=None, after=b"existing")
    peer_points.settle(peer, commit_state="committed")
    peer_points.end_request()

    harness = Harness(session)
    updates = []
    unsubscribe = session.subscribe(updates.append)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(restore_store, "BLOB_TOTAL_LIMIT_BYTES", len(b"existingchanged"))
            result = await session.submit_resume_session(legacy_id).wait()
        assert result.changed and result.session_id == legacy_id
        assert any("workspace blob quota" in warning for warning in result.restore_warnings)
        changed = next(u for u in updates if isinstance(u, SessionChanged))
        assert changed.restore_warnings == result.restore_warnings
        assert any("workspace blob quota" in warning for warning in session.restore_warnings)
        rendered = "\n".join(harness.lines(120))
        assert "还原材料维护提示" in rendered and "workspace blob quota" in rendered
    finally:
        unsubscribe()
        await session.aclose()
        harness.close()

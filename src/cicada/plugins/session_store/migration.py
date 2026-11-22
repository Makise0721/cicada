"""按需复制旧工作区会话到用户级状态目录，旧材料留作只读历史。"""

from __future__ import annotations

import os
import sqlite3
import sys
import uuid
from contextlib import closing
from pathlib import Path

from cicada.persistence.contracts import StorageUnavailableError
from cicada.plugins.coding.restore_store import RestoreStore, RestoreStoreError
from cicada.plugins.session_store.store import (
    _acquire_lease, _release_lease, read_session_identity, validate_session_id,
)
from cicada.state_paths import session_directory, workspace_state_dir


def migrate_legacy_session(
    workspace: Path, session_id: str, *, runtime_dir: Path | None = None,
) -> str | None:
    """显式恢复时迁移旧档；已发布档的材料修补失败可单独告警。"""
    session_id = validate_session_id(session_id)
    old = Path(workspace) / ".cicada"
    source = old / "sessions" / f"{session_id}.sqlite3"
    destination_dir = runtime_dir / "sessions" if runtime_dir is not None else session_directory(workspace)
    destination = destination_dir / source.name
    if not source.is_file() or destination == source:
        return
    destination_root = runtime_dir if runtime_dir is not None else workspace_state_dir(workspace)
    legacy_material = RestoreStore(workspace, data_dir=old)
    target_material = RestoreStore(workspace, data_dir=destination_root)
    lease = None
    temp_dir: Path | None = None
    try:
        if not destination.is_file():
            lock_path = source.with_suffix(".lock")
            if not lock_path.is_file():
                raise StorageUnavailableError("legacy session has no lock file; migration requires an intact archive")
            lease = _acquire_lease(lock_path)
        if destination.is_file():
            try:
                with target_material.import_legacy_material(legacy_material, session_id, repair=True):
                    pass
            except (OSError, RestoreStoreError) as exc:
                # 已发布的数据库仍是恢复入口；还原页会按实际材料显示可用性。
                return f"legacy restore material repair deferred: {exc}"
            return
        read_session_identity(directory=source.parent, session_id=session_id, workspace=workspace)
        destination_dir.mkdir(parents=True, exist_ok=True)
        temp_dir = destination_dir / f".migrate-{uuid.uuid4().hex}"
        temp_dir.mkdir()
        temp_db = temp_dir / source.name
        with closing(sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)) as reader:
            with closing(sqlite3.connect(temp_db)) as writer:
                reader.backup(writer)
        read_session_identity(directory=temp_dir, session_id=session_id, workspace=workspace)
        with target_material.import_legacy_material(legacy_material, session_id):
            os.replace(temp_db, destination)
    except (OSError, RestoreStoreError, sqlite3.Error, ValueError, TypeError) as exc:
        raise StorageUnavailableError(f"legacy session migration failed: {exc}") from exc
    finally:
        failure = sys.exception()
        try:
            if temp_dir is not None:
                temp_db = temp_dir / source.name
                temp_db.unlink(missing_ok=True)
                temp_dir.rmdir()
        except OSError as exc:
            if failure is not None:
                failure.add_note(f"legacy session migration cleanup failed: {exc}")
            else:
                raise StorageUnavailableError(f"legacy session migration cleanup failed: {exc}") from exc
        finally:
            if lease is not None:
                _release_lease(lease)

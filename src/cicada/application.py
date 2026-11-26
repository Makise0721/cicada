"""共享应用编排的兼容入口；实现位于私有 _application 包。"""

from ._application.contracts import (
    ApplicationPhase,
    SessionStateName,
    MAX_BLOCKED_CONTINUATIONS,
    ApplicationConfig,
    PersistenceConfig,
    RequestOutcome,
    AgentEventReceived,
    RequestPhaseChanged,
    RequestCompleted,
    HistoryCleared,
    OperationBusy,
    SessionNameChanged,
    SessionChanged,
    SessionManagementResult,
    SessionManagementError,
    SessionManagementSubmission,
    LoginCompleted,
    ModelChanged,
    ConfigurationChanged,
    ReasoningEffortChanged,
    ModelSelectionError,
    ContextCompacted,
    RewindRestoreCompleted,
    ApprovalRequested,
    ExecutionModeChanged,
    ApplicationClosed,
    ApplicationUpdate,
    ApplicationOpenError,
    CompactionSealedError,
    _runtime_dir,
)

from ._application.recovery import (
    _tool_fingerprint,
    verification_checks_signature,
    _receipt_fingerprint,
    _receipt_facts_mismatch,
    _build_prefix_proof,
    _rebuild_context_projection,
    _admit_persistent_resume,
)

from ._application.compaction import CompactionPlan as _CompactionPlan

from ._application.session import (
    REQUEST_FINALIZE_SUPERVISION_S,
    CLOSE_SUPERVISION_S,
    _UNDEAD_GRACE_S,
    _sha256_file,
    verify_receipt_artifacts,
    _isolate_event,
    _isolate_outcome,
    _isolate_update,
    _outcome_exit_code,
    _ARTIFACT_NOTICES,
    _ReviewTarget,
    _evidence_label,
    ApplicationSession,
    _unavailable_view,
    _incomplete_evidence,
)

from ._application.startup import (
    TOOL_CAPABILITIES,
    CHECK_TOOL_CAPABILITIES,
    make_session_catalog_reader,
    default_definitions,
    _validate_skills_prompt_identity,
    _verify_skills_assembly,
    _bind_store_last_cleanup,
    _open_restore_store,
    _open_switch_store,
    _open_persistent_store,
    _run_preflight,
    open_application,
)

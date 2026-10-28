"""Fail-closed admission for the frozen offline request comparison."""
import copy
import asyncio
import json
from pathlib import Path
import sys

import pytest

from cicada.prompting import DEFAULT_TOOLS, build_builtin_prompt
from cicada.run_policy import VERIFICATION_RULES
from tests.support import swebench_batch as batch
from tests.support import swebench_bridge as bridge
from tests.support import swebench_comparison as comparison
from tests.support.swebench_tasks import load_json, sha256_file, write_json


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "runtime_identity", lambda: {})
    calibration = tmp_path / "calibration"
    public = calibration / "public/qutebrowser"
    tests = calibration / "private/qutebrowser/tests"
    public.mkdir(parents=True)
    tests.mkdir(parents=True)
    (public / "instruction.md").write_text("fixture task", encoding="utf-8")
    config_bytes = json.dumps({"fail_to_pass": ["test_fix"], "pass_to_pass": ["test_keep"],
                               "selected_test_files_to_run": ["tests/example.py"]}).encode()
    (tests / "config.json").write_bytes(config_bytes)
    tools = DEFAULT_TOOLS + ("check",)
    template_workspace = tmp_path / "template"
    base = build_builtin_prompt(template_workspace, tools)
    needle = "- Report what you actually did and observed; do not claim success without evidence.\n"
    template = (base.replace(str(template_workspace.resolve()), "{workspace}")
                .replace("\n".join(f"- {name}" for name in tools), "{tool_lines}")
                .replace(needle, comparison.CANDIDATE_LINE + needle))
    profile = batch.prompt_profile(template)
    common = {"model": batch.MODEL, "limits": batch.LIMITS,
              "tasks": [{"key": "qutebrowser", "source_root": "qutebrowser/",
                         "allowed_extra_paths": []}],
              "check_feedback": "required-tests-v2", "trace_policy": "private-request-sse-v1",
              "source_runtime": {}, "input_hashes": {}, "evaluation_scope": batch.EVALUATION_SCOPE,
              "repo_tests": batch.repo_tests_profile(["qutebrowser"]),
              "calibration_root": str(calibration)}
    groups = {}
    for variant in ("baseline", "candidate"):
        package, run = tmp_path / f"pkg-{variant}", tmp_path / f"run-{variant}"
        package.mkdir()
        child, private = run / "qutebrowser/child", run / "qutebrowser/private"
        child.mkdir(parents=True)
        private.mkdir(parents=True)
        manifest = copy.deepcopy(common)
        manifest["request_comparison"] = {"policy": comparison.POLICY, "variant": variant}
        if variant == "candidate":
            manifest["system_prompt"] = profile
        write_json(package / "manifest.json", manifest)
        write_json(package / "lock.json", {"manifest_sha256": sha256_file(package / "manifest.json")})
        config = {"child_root": str(child), "workspace": str(child / "workspace"),
                  "child_module": "tests.support.swebench_batch", "source_root": "qutebrowser/",
                  "allowed_extra_paths": [], "repo_tests": manifest["repo_tests"],
                  "instruction": "fixture task", "endpoint": f"http://127.0.0.1/{variant}",
                  "token": f"token-{variant}", "routing_session": f"session-{variant}"}
        config["check_command"] = (f"& '{sys.executable}' -m tests.support.swebench_batch check "
                                   f"--endpoint '{config['endpoint']}' --token '{config['token']}'")
        if variant == "candidate":
            config["system_prompt"] = profile
        write_json(child / "config.json", config)
        suite = {"status": "unverified", "reason": "runner-exit-not-recorded",
                 "selected_files": ["tests/example.py"]}
        checks = []
        for number in (1, 2):
            logs = private / f"grade-{number}/verifier-logs"
            logs.mkdir(parents=True)
            status = "FAILED" if number == 1 else "PASSED"
            output = json.dumps({"tests": [{"name": "test_fix", "status": status},
                                           {"name": "test_keep", "status": "PASSED"}]}).encode()
            reward = b"0" if number == 1 else b"1"
            (logs / "output.json").write_bytes(output)
            (logs / "reward.txt").write_bytes(reward)
            (logs / "run-script-stdout.txt").write_text("fixture", encoding="utf-8")
            (logs / "run-script-stderr.txt").write_text("", encoding="utf-8")
            computed = bridge.grade_from_artifacts(1 if number == 1 else 0, reward, output,
                                                   ["test_fix"], ["test_keep"])
            grade = {"verifier_exit_code": 1 if number == 1 else 0,
                     "output_json": {**computed, "artifacts_complete": True},
                     "required_passed": computed["required_passed"], "required_total": 2,
                     "cleanup": "confirmed", "suite_execution": suite,
                     "timed_out": False, "apply_failed": False, "patch_empty": number == 1,
                     "applied_patch": number == 2}
            write_json(private / f"grade-{number}.json", grade)
            checks.append({"result": "failed" if number == 1 else "passed", "patch_empty": number == 1,
                           "required_passed": computed["required_passed"], "required_total": 2,
                           "suite_execution": suite})
        calls = [{"call_id": f"call-{i}", "state": "complete", "input_tokens": 100 + i,
                  "output_tokens": 10} for i in range(3)]
        observations = [{"call_id": call["call_id"], "transport_complete": True,
                         "production_ok": True, "resolved": True, "closed": True,
                         "done_seen": True, "eof_seen": True,
                         "usage": {"prompt_tokens": call["input_tokens"],
                                   "completion_tokens": call["output_tokens"]}} for call in calls]
        facts = {"live": False, "status": "passed", "official_patch_passed": True,
                 "engineering_delivered": True, "token_usage_complete": True,
                 "sealed_reason": None, "stop_reason": None, "physical_sends": 3,
                 "calls": calls, "transport_observations": observations, "checks": checks,
                 "child": {"closed_ok": True, "os_exit_confirmed": True, "os_exit_code": 0,
                           "exit_code": 0, "delivery": {"can_deliver": True}},
                 "container_cleanup": [{"outcome": "already-gone"}]}
        patch = private / "grade-2/model.patch"
        patch.write_text("fixture patch", encoding="utf-8")
        facts["patch_sha256"] = sha256_file(patch)
        write_json(private / "calls.json", {"calls": facts["calls"],
                   "max_calls": batch.LIMITS["calls_per_task"], "sealed_reason": None, "cost_cny": None})
        write_json(private / "result.json", facts)
        summary = {"status": "offline-passed", "live": False, "model_requests": 0,
                   "manifest_sha256": sha256_file(package / "manifest.json"),
                   "evaluation_scope": batch.EVALUATION_SCOPE["policy"],
                   "selected_file_execution": "unverified"}
        write_json(run / "summary.json", summary)
        prompt, _ = batch.compose_batch_prompt(Path(config["workspace"]), config["check_command"],
                                                config.get("system_prompt"), config["repo_tests"])
        body = {"model": batch.MODEL["model"], "stream": True, "max_tokens": batch.MODEL["max_tokens"],
                "stream_options": {"include_usage": True}, "thinking": {"type": "disabled"},
                "messages": [{"role": "system", "content": prompt + "\n" + VERIFICATION_RULES},
                             {"role": "user", "content": batch.batch_task_message(config)}], "tools": []}
        trace = private / "model-trace"
        trace.mkdir()
        for number in (1, 2, 3):
            write_json(trace / f"turn-{number:04}.request.json", body)
            (trace / f"turn-{number:04}.response.sse").write_text("fixture", encoding="utf-8")
        groups[variant] = (package, run)
    return groups


def _authorization(tmp_path, pair, variant="baseline"):
    record = comparison.compute_pair(*pair["baseline"], *pair["candidate"])
    audit = tmp_path / "pair-audit.json"
    write_json(audit, record)
    package, run = pair[variant]
    review = tmp_path / "review.json"
    write_json(review, {"status": "passed", "manifest_sha256": sha256_file(package / "manifest.json"),
                        "request_audit_sha256": sha256_file(audit)})
    live_root = tmp_path / "never-run-live"
    auth = tmp_path / "synthetic-authorization.json"
    write_json(auth, {"authorized": True, "scope": comparison.POLICY,
                      "binding": {"manifest_sha256": sha256_file(package / "manifest.json"),
                                  "run_root": str(live_root), "admission_sha256": sha256_file(run / "summary.json"),
                                  "review_sha256": sha256_file(review),
                                  "request_audit_sha256": sha256_file(audit)}})
    return package, live_root, auth, run / "summary.json", review, audit


def test_pair_admission_requires_bound_audit_and_review(pair, tmp_path):
    args = _authorization(tmp_path, pair)
    assert batch.live_admission(*args)["request_comparison"]["variant"] == "baseline"
    with pytest.raises(ValueError, match="requires request audit"):
        batch.live_admission(*args[:-1])
    wrong_summary = pair["candidate"][1] / "summary.json"
    with pytest.raises(ValueError, match="does not bind"):
        batch.live_admission(args[0], args[1], args[2], wrong_summary, args[4], args[5])
    auth = load_json(args[2])
    auth["authorized"] = False
    write_json(args[2], auth)
    with pytest.raises(ValueError, match="authorization or offline evidence"):
        batch.live_admission(*args)
    auth["authorized"] = True
    write_json(args[2], auth)
    review = load_json(args[4])
    review["request_audit_sha256"] = "wrong"
    write_json(args[4], review)
    with pytest.raises(ValueError, match="does not bind"):
        batch.live_admission(*args)


def test_pair_admission_refuses_changed_captured_request(pair, tmp_path):
    args = _authorization(tmp_path, pair)
    request = pair["candidate"][1] / "qutebrowser/private/model-trace/turn-0002.request.json"
    body = load_json(request)
    body["tools"] = [{"unexpected": "schema"}]
    write_json(request, body)
    with pytest.raises(ValueError, match="captured request"):
        batch.live_admission(*args)


def test_missing_audit_is_refused_before_credential_lookup(pair, tmp_path, monkeypatch):
    args = _authorization(tmp_path, pair)
    original = batch.os.environ

    class NoCredentialRead(dict):
        def get(self, key, default=None):
            if key == "CICADA_SWEBENCH_GO_KEY":
                raise AssertionError("credential read before admission")
            return super().get(key, default)

    monkeypatch.setattr(batch.os, "environ", NoCredentialRead(original))
    with pytest.raises(ValueError, match="requires request audit"):
        asyncio.run(batch.run(args[0], args[1], live=True, authorization=args[2],
                              admission=args[3], review=args[4]))
    assert not args[1].exists()


def test_pair_audit_refuses_child_config_drift_even_if_both_groups_drift(pair):
    for _, run in pair.values():
        path = run / "qutebrowser/child/config.json"
        config = load_json(path)
        config["instruction"] = "changed in both groups"
        write_json(path, config)
    with pytest.raises(ValueError, match="task instruction"):
        comparison.compute_pair(*pair["baseline"], *pair["candidate"])


def test_pair_audit_refuses_same_wrong_task_in_both_captured_requests(pair):
    for _, run in pair.values():
        path = run / "qutebrowser/private/model-trace/turn-0001.request.json"
        body = load_json(path)
        body["messages"][1]["content"] = "unrelated task"
        write_json(path, body)
    with pytest.raises(ValueError, match="captured task message"):
        comparison.compute_pair(*pair["baseline"], *pair["candidate"])


def test_pair_audit_requires_initial_required_tests_to_be_observed(pair):
    _, run = pair["baseline"]
    private = run / "qutebrowser/private"
    path = private / "grade-1/verifier-logs/output.json"
    output = json.dumps({"tests": []}).encode()
    path.write_bytes(output)
    computed = bridge.grade_from_artifacts(1, b"0", output, ["test_fix"], ["test_keep"])
    grade_path, facts_path = private / "grade-1.json", private / "result.json"
    grade, facts = load_json(grade_path), load_json(facts_path)
    grade["output_json"] = {**computed, "artifacts_complete": True}
    grade["required_passed"] = facts["checks"][0]["required_passed"] = computed["required_passed"]
    write_json(grade_path, grade)
    write_json(facts_path, facts)
    with pytest.raises(ValueError, match="not observed"):
        comparison.compute_pair(*pair["baseline"], *pair["candidate"])


def test_pair_admission_refuses_mutated_persisted_ledger(pair, tmp_path):
    args = _authorization(tmp_path, pair)
    ledger_path = pair["candidate"][1] / "qutebrowser/private/calls.json"
    ledger = load_json(ledger_path)
    ledger["sealed_reason"] = "incomplete-call-evidence"
    write_json(ledger_path, ledger)
    with pytest.raises(ValueError, match="ledger incomplete or changed"):
        batch.live_admission(*args)


def test_pair_audit_refuses_when_final_patch_was_not_applied(pair):
    _, run = pair["candidate"]
    grade_path = run / "qutebrowser/private/grade-2.json"
    grade = load_json(grade_path)
    grade["applied_patch"] = False
    write_json(grade_path, grade)
    with pytest.raises(ValueError, match="grade evidence mismatch"):
        comparison.compute_pair(*pair["baseline"], *pair["candidate"])


def test_pair_audit_refuses_inconsistent_initial_reward(pair):
    _, run = pair["baseline"]
    private = run / "qutebrowser/private"
    logs = private / "grade-1/verifier-logs"
    (logs / "reward.txt").write_bytes(b"1")
    computed = bridge.grade_from_artifacts(1, b"1", (logs / "output.json").read_bytes(),
                                            ["test_fix"], ["test_keep"])
    grade_path = private / "grade-1.json"
    grade = load_json(grade_path)
    grade["output_json"] = {**computed, "artifacts_complete": True}
    write_json(grade_path, grade)
    with pytest.raises(ValueError, match="result and reward disagree"):
        comparison.compute_pair(*pair["baseline"], *pair["candidate"])


def test_pair_audit_refuses_duplicate_initial_test_output(pair):
    _, run = pair["baseline"]
    private = run / "qutebrowser/private"
    logs = private / "grade-1/verifier-logs"
    output = json.dumps({"tests": [{"name": "test_fix", "status": "FAILED"},
                                   {"name": "test_fix", "status": "FAILED"},
                                   {"name": "test_keep", "status": "PASSED"}]}).encode()
    (logs / "output.json").write_bytes(output)
    computed = bridge.grade_from_artifacts(1, b"0", output, ["test_fix"], ["test_keep"])
    grade_path = private / "grade-1.json"
    grade = load_json(grade_path)
    grade["output_json"] = {**computed, "artifacts_complete": True}
    write_json(grade_path, grade)
    with pytest.raises(ValueError, match="duplicate test output"):
        comparison.compute_pair(*pair["baseline"], *pair["candidate"])

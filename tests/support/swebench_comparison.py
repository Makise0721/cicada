"""Offline request comparison evidence used by the optional live admission gate."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re
import sys

from cicada.run_policy import VERIFICATION_RULES
from tests.support import swebench_bridge as bridge
from tests.support.swebench_tasks import load_json, sha256_file, write_json

POLICY = "qutebrowser-prompt-comparison-v1"
CANDIDATE_LINE = (
    "- After the first coherent set of edits, run the required check before further "
    "exploratory repository-test reruns; use its failures to prioritize the next fix.\n"
)


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _normalize(value, config):
    if isinstance(value, str):
        replacements = ((config["check_command"], "<CHECK_COMMAND>"),
                        (config["child_root"], "<CHILD_ROOT>"),
                        (config["workspace"], "<WORKSPACE>"),
                        (config["endpoint"], "<ENDPOINT>"),
                        (config["token"], "<TOKEN>"),
                        (config["routing_session"], "<SESSION>"))
        for original, replacement in replacements:
            value = value.replace(original, replacement)
        return re.sub(r'("verification_run_id"\s*:\s*")vrun-[0-9a-f]{32}(")',
                      r'\1vrun-<RUN_ID>\2', value)
    if isinstance(value, list):
        return [_normalize(item, config) for item in value]
    if isinstance(value, dict):
        return {key: _normalize(item, config) for key, item in value.items()}
    return value


def _inspect_group(package: Path, run: Path, variant: str):
    # Imported lazily so swebench_batch can use this module without a cycle.
    from tests.support import swebench_batch as batch

    package, run = package.resolve(), run.resolve()
    manifest = batch.verify(package)
    _require(manifest.get("request_comparison") == {"policy": POLICY, "variant": variant},
             "comparison variant mismatch")
    manifest_hash = sha256_file(package / "manifest.json")
    private = run / "qutebrowser" / "private"
    child = run / "qutebrowser" / "child"
    summary_path, facts_path, config_path = run / "summary.json", private / "result.json", child / "config.json"
    ledger_path = private / "calls.json"
    summary, facts, config, ledger = map(load_json, (summary_path, facts_path, config_path, ledger_path))
    _require(summary["status"] == "offline-passed" and summary["live"] is False
             and summary["model_requests"] == 0 and summary["manifest_sha256"] == manifest_hash
             and summary["evaluation_scope"] == batch.EVALUATION_SCOPE["policy"]
             and summary["selected_file_execution"] == "unverified", "offline summary mismatch")
    _require(facts["live"] is False and facts["status"] == "passed"
             and facts["official_patch_passed"] is True and facts["engineering_delivered"] is True
             and facts["token_usage_complete"] is True and facts["sealed_reason"] is None
             and facts["stop_reason"] is None, "offline attempt did not finish cleanly")
    process = facts["child"]
    _require(process["closed_ok"] is True and process["os_exit_confirmed"] is True
             and process["os_exit_code"] == 0 and process["exit_code"] == 0
             and process["delivery"]["can_deliver"] is True, "offline child not delivered and closed")
    _require(facts["physical_sends"] == 3 and len(facts["calls"]) == 3
             and all(call["state"] == "complete" for call in facts["calls"])
             and ledger["calls"] == facts["calls"] and ledger["sealed_reason"] is None
             and ledger["max_calls"] == manifest["limits"]["calls_per_task"]
             and ledger["cost_cny"] is None, "mock ledger incomplete or changed")
    observations = facts["transport_observations"]
    _require(len(observations) == len(facts["calls"]) and all(
        obs["call_id"] == call["call_id"] and obs["transport_complete"] is True
        and obs["production_ok"] is True and obs["resolved"] is True
        and obs["closed"] is True and obs["done_seen"] is True and obs["eof_seen"] is True
        and obs["usage"]["prompt_tokens"] == call["input_tokens"]
        and obs["usage"]["completion_tokens"] == call["output_tokens"]
        for obs, call in zip(observations, facts["calls"])), "mock transport evidence incomplete")
    _require(bool(facts["container_cleanup"]) and all(
        item["outcome"] in ("confirmed", "already-gone") for item in facts["container_cleanup"]),
        "container cleanup not confirmed")

    task = manifest["tasks"][0]
    _require(config["child_root"] == str(child.resolve())
             and config["workspace"] == str((child / "workspace").resolve())
             and config["child_module"] == "tests.support.swebench_batch"
             and config["source_root"] == task["source_root"]
             and config["allowed_extra_paths"] == task["allowed_extra_paths"]
             and config["repo_tests"] == manifest["repo_tests"]
             and config.get("system_prompt") == manifest.get("system_prompt"), "child configuration mismatch")
    calibration = Path(manifest["calibration_root"])
    instruction = calibration / "public" / "qutebrowser" / "instruction.md"
    _require(config["instruction"] == instruction.read_text(encoding="utf-8"), "task instruction mismatch")
    command = (f"& '{sys.executable}' -m tests.support.swebench_batch check "
               f"--endpoint '{config['endpoint']}' --token '{config['token']}'")
    _require(config["check_command"] == command, "check command mismatch")

    verifier_config = (calibration / "private" / "qutebrowser" / "tests" / "config.json").read_bytes()
    f2p, p2p = bridge.parse_required_tests(verifier_config)
    selected = json.loads(verifier_config).get("selected_test_files_to_run", [])
    if isinstance(selected, str):
        selected = json.loads(selected)
    suite = {"status": "unverified", "reason": "runner-exit-not-recorded", "selected_files": selected}
    checks = facts["checks"]
    _require(len(checks) == 2 and checks[0]["result"] == "failed" and checks[0]["patch_empty"] is True
             and checks[1]["result"] == "passed" and checks[1]["patch_empty"] is False,
             "offline checks do not demonstrate the expected ordering")
    evidence = [summary_path, facts_path, config_path, ledger_path]
    for number, check in enumerate(checks, 1):
        grade_path = private / f"grade-{number}.json"
        grade = load_json(grade_path)
        logs = private / f"grade-{number}" / "verifier-logs"
        artifacts = [logs / filename for filename in bridge.VERIFIER_ARTIFACTS]
        _require(all(path.is_file() for path in artifacts), "verifier artifacts incomplete")
        computed = bridge.grade_from_artifacts(grade["verifier_exit_code"],
            (logs / "reward.txt").read_bytes(), (logs / "output.json").read_bytes(), f2p, p2p)
        _require(all(grade["output_json"].get(k) == v for k, v in computed.items())
                 and grade["output_json"]["artifacts_complete"] is True
                 and grade["cleanup"] == "confirmed" and grade["timed_out"] is False
                 and grade["apply_failed"] is False and grade["patch_empty"] is check["patch_empty"]
                 and grade["applied_patch"] is (number == 2)
                 and grade["suite_execution"] == suite
                 and check["suite_execution"] == suite
                 and grade["required_passed"] == check["required_passed"]
                 and grade["required_total"] == check["required_total"], "grade evidence mismatch")
        _require(not computed["parse_failed"] and computed["grader_pass"] is (number == 2),
                 "required score mismatch or duplicate test output")
        _require(number != 1 or (grade["verifier_exit_code"] == 1 and computed["reward"] == 0),
                 "initial verifier result and reward disagree")
        _require(computed["required_observed"] == computed["required_total"]
                 and (number == 2 or (computed["f2p_failed"] and computed["p2p_passed"])),
                 "required tests were not observed with the expected initial outcomes")
        evidence.extend([grade_path, *artifacts])
    patch = private / "grade-2" / "model.patch"
    _require(patch.is_file() and sha256_file(patch) == facts["patch_sha256"], "final patch mismatch")
    evidence.append(patch)

    prompt, _ = batch.compose_batch_prompt(Path(config["workspace"]), config["check_command"],
                                            config.get("system_prompt"), config.get("repo_tests"))
    expected_system = prompt + "\n" + VERIFICATION_RULES
    traces = sorted((private / "model-trace").glob("*.request.json"))
    _require(len(traces) == 3, "missing captured model request")
    requests = [load_json(path) for path in traces]
    _require(requests[0]["messages"][1] == {"role": "user", "content": batch.batch_task_message(config)},
             "captured task message differs from frozen task")
    fixed = {k: v for k, v in requests[0].items() if k != "messages"}
    for request in requests:
        _require(request["messages"][0]["role"] == "system"
                 and request["messages"][0]["content"] == expected_system
                 and {k: v for k, v in request.items() if k != "messages"} == fixed,
                 "captured request differs from frozen configuration")
        batch.classify_go(json.dumps(request).encode("utf-8"))
    responses = [path.with_name(path.name.replace(".request.json", ".response.sse")) for path in traces]
    _require(all(path.is_file() for path in responses), "missing captured model response")
    evidence.extend([*traces, *responses])
    record = {"package": str(package), "run": str(run), "manifest_sha256": manifest_hash,
              "summary_sha256": sha256_file(summary_path),
              "evidence_sha256": {str(path.relative_to(run)): sha256_file(path) for path in evidence}}
    return manifest, _normalize(requests[0], config), record


def compute_pair(baseline_package: Path, baseline_run: Path,
                 candidate_package: Path, candidate_run: Path) -> dict:
    """Recompute the complete evidence; never trust a pre-existing passed flag."""
    try:
        baseline, first_baseline, baseline_record = _inspect_group(baseline_package, baseline_run, "baseline")
        candidate, first_candidate, candidate_record = _inspect_group(candidate_package, candidate_run, "candidate")
        before, after = copy.deepcopy(baseline), copy.deepcopy(candidate)
        before.pop("request_comparison")
        after.pop("request_comparison")
        after.pop("system_prompt")
        _require(before == after, "comparison manifests differ beyond the prompt")
        system = first_candidate["messages"][0]["content"]
        _require(system.count(CANDIDATE_LINE) == 1, "candidate line missing or duplicated")
        first_candidate["messages"][0]["content"] = system.replace(CANDIDATE_LINE, "")
        _require(first_baseline == first_candidate, "first requests differ beyond the candidate line")
        return {"policy": POLICY, "status": "passed", "selected_file_execution": "unverified",
                "groups": {"baseline": baseline_record, "candidate": candidate_record}}
    except (KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
        raise ValueError("invalid or missing comparison evidence") from exc


def verify_pair_audit(path: Path) -> dict:
    try:
        receipt = load_json(path)
        groups = receipt["groups"]
        actual = compute_pair(Path(groups["baseline"]["package"]), Path(groups["baseline"]["run"]),
                              Path(groups["candidate"]["package"]), Path(groups["candidate"]["run"]))
    except (KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
        raise ValueError("invalid or missing comparison audit") from exc
    _require(receipt == actual, "comparison audit changed or evidence drifted")
    return actual


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline-package", "baseline-run", "candidate-package", "candidate-run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("comparison audit output already exists")
    result = compute_pair(args.baseline_package, args.baseline_run,
                          args.candidate_package, args.candidate_run)
    write_json(args.output, result)
    print(json.dumps({"status": result["status"], "sha256": sha256_file(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

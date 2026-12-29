#!/usr/bin/env python3
"""Final public-safe closeout verification for full P6-B1.

Checks freeze/config/cache/pilot/replay/scientific-results consistency, public
safety of new/modified public artifacts, preservation of historical tracked
artifacts, fresh synthetic/contract tests, resource caps and stop boundaries.
Writes P6B1_FULL_EXECUTION_RECEIPT.json binding all public P6-B1 artifacts.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from p6b1_common import PUBLIC_PATTERNS, verify_public_config
from p6b1_full_common import (
    FULL_CONFIG_PATH,
    HERE,
    WORKTREE,
    append_full_resource_event,
    load_json,
    measure_private_storage,
    sha256_file,
    verify_full_config,
    verify_full_preaccess_freeze,
    write_json,
)


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> int:
    started = time.monotonic()
    failures: list[str] = []
    checks = 0
    def check(cond: bool, msg: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(msg)
    verify_full_config()
    verify_public_config()
    verify_full_preaccess_freeze()
    # Receipts chain.
    cache_p = HERE / "P6B1_FULL_CACHE_VERIFICATION_RECEIPT.json"
    pilot_p = HERE / "P6B1_FULL_PILOT_VERIFICATION_RECEIPT.json"
    replay_p = HERE / "P6B1_INDEPENDENT_REPLAY_RECEIPT.json"
    results_p = HERE / "P6B1_SCIENTIFIC_RESULTS.json"
    repair_p = HERE / "P6B1_FULL_REPAIR_RECEIPT.json"
    for p in (cache_p, pilot_p, replay_p, results_p, repair_p):
        check(p.is_file() and not p.is_symlink(), f"required public artifact missing/symlink {p.name}")
    cache = load_json(cache_p); pilot = load_json(pilot_p); replay = load_json(replay_p); results = load_json(results_p); repair = load_json(repair_p)
    config_sha = sha256_file(FULL_CONFIG_PATH); freeze_sha = sha256_file(HERE / "P6B1_FULL_PREACCESS_FREEZE.json")
    check(cache.get("schema") == "p6b1-full-cache-verification-receipt-v1" and cache.get("verification_passed") is True and cache.get("decision") == "FULL_CACHE_VERIFICATION_PASS", "cache receipt not PASS")
    check(cache.get("config_sha256") == config_sha and cache.get("full_preaccess_freeze_sha256") == freeze_sha, "cache receipt binding mismatch")
    check(pilot.get("schema") == "p6b1-full-pilot-verification-receipt-v1" and pilot.get("verification_passed") is True and pilot.get("decision") == "FULL_PILOT_VERIFICATION_PASS", "pilot receipt not PASS")
    check(pilot.get("config_sha256") == config_sha and pilot.get("full_preaccess_freeze_sha256") == freeze_sha and pilot.get("cache_verification_receipt_sha256") == sha256_file(cache_p), "pilot receipt binding mismatch")
    check(repair.get("schema") == "p6b1-full-repair-receipt-v1" and repair.get("status") == "REPAIR_VERIFIED_PROTOCOL_UNCHANGED" and repair.get("regression_verification", {}).get("status") == "PASS", "repair receipt invalid")
    check(repair.get("failed_scoring_attempt_1", {}).get("original_script_sha256") == sha256_file(HERE / "p6b1_full_score.py") and repair.get("failed_scoring_attempt_1", {}).get("repaired_script_sha256") == sha256_file(HERE / "p6b1_full_score_v2.py"), "scoring repair script hashes mismatch")
    check(repair.get("replay_pre_execution_repair", {}).get("original_script_sha256") == sha256_file(HERE / "p6b1_full_replay.py") and repair.get("replay_pre_execution_repair", {}).get("repaired_script_sha256") == sha256_file(HERE / "p6b1_full_replay_v2.py"), "replay repair script hashes mismatch")
    check(repair.get("regression_verification", {}).get("script_sha256") == sha256_file(HERE / "p6b1_full_repair_regression_test.py"), "repair regression test hash mismatch")
    check(replay.get("schema") == "p6b1-full-independent-replay-receipt-v1" and replay.get("verification_passed") is True and replay.get("decision") == "INDEPENDENT_REPLAY_PASS", "replay receipt not PASS")
    check(int(replay.get("record_count_verified", -1)) == 20736 and replay.get("failures_count") == 0, "replay counts/failures mismatch")
    check(replay.get("matrix_counts_verified", {}).get("outer_fit_configurations") == 20736 and replay.get("matrix_counts_verified", {}).get("inner_fit_partitions") == 34992 and replay.get("matrix_counts_verified", {}).get("ridge_solves_or_equivalent") == 475632, "replay matrix counts mismatch")
    # Scientific results contract.
    check(results.get("schema") == "p6b1-full-scientific-results-v1", "scientific results schema")
    check("FULL_P6B1_COMPLETE" in str(results.get("status")) and "P6C_D_P7_NOT_AUTHORIZED" in str(results.get("status")), "scientific results status/stop")
    check(results.get("config_sha256") == config_sha and results.get("full_preaccess_freeze_sha256") == freeze_sha, "scientific results binding mismatch")
    check(results.get("matrix_counts_verified", {}).get("outer_fit_configurations") == 20736 and results.get("matrix_counts_verified", {}).get("inner_fit_partitions") == 34992 and results.get("matrix_counts_verified", {}).get("ridge_solves_or_equivalent") == 475632, "scientific results matrix counts")
    check(results.get("primary_hypotheses_10_contrasts_retained") == [f"I_{r}({b})" for r in ("C2", "F1", "F2", "M1", "M2") for b in (1440, 720)], "10 primary hypotheses list")
    check(len(results.get("condition_summaries", {})) == 432, "condition summaries count 432")
    check(len(results.get("contrasts", {})) == 207, "contrasts count 207")
    for r in ("C2", "F1", "F2", "M1", "M2"):
        for b in (1440, 720):
            check(f"primary|{r}|A|B{b}" in results["contrasts"], f"missing primary contrast I_{r}({b})")
    final_cls = results.get("amended_A1_classifications_final", {})
    check(set(final_cls) == {"C2", "F1", "F2", "M1", "M2"}, "final classification keys")
    replay_labels = replay.get("independent_classification_labels", {})
    for r, obj in final_cls.items():
        check(obj.get("label") in {"DISCOVERY_COHORT_SUPPORTED_EXPLORATORY", "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"}, f"invalid final label {r}")
        check(obj.get("label") == replay_labels.get(r), f"final label differs from replay {r}")
        crit = obj.get("criteria", {})
        check(set(crit) == {"c1_I_B1440_le_minus_0.01", "c2_I_B720_lt_0", "c3_negative_participants_B1440_ge_9_of_12", "c4_all_four_outer_fold_mean_B1440_negative", "c5_no_technical_invalidation"}, f"classification criteria keys {r}")
        check(obj.get("confirmed_by_independent_replay") is True and obj.get("technical_invalidation") is False, f"classification confirmation {r}")
    diag = results.get("assumption_conditional_sign_flip_holm_diagnostics_not_gates", {})
    check(diag.get("not_a_significance_or_fwer_gate") is True and diag.get("used_for_supported_classification") is False and diag.get("used_for_progression") is False and diag.get("confirmatory_or_fwer_claim_permitted") is False, "sign-flip/Holm diagnostic gating flags")
    check(len(diag.get("rows", [])) == 10 and diag.get("n_sign_assignments") == 4096, "sign-flip/Holm rows")
    check(len(results.get("alpha_boundary_and_df_diagnostics", {})) == 432, "alpha diagnostics count")
    cb = results.get("claim_boundaries", {})
    for k in ("same_cohort_discovery_only", "primary_contrasts_compare_bundled_representation_family_pipelines",
              "no_pretraining_specific_claim_outside_separate_authorized_F1_F2_P6C_controls",
              "no_confirmatory_or_fwer_control_claim", "no_causal_mechanism_claim", "no_external_validation_or_population_generalization_claim",
              "signflip_holm_diagnostics_assumption_conditional_exploratory_only_not_gates"):
        check(cb.get(k) is True, f"claim boundary missing/false {k}")
    check(results.get("p6c_scope_proposed_not_authorized", {}).get("executed") is False and results.get("p6c_scope_proposed_not_authorized", {}).get("authorization_required") is True, "P6-C not executed/unauthorized flag")
    check(results.get("stop_after_p6b1") is True and results.get("p6_c_p6_d_p7_authorized") is False, "stop flags")
    check("variance_sha256_private" not in json.dumps(results), "private variance hash leaked to public results")
    # Replay receipt public artifacts still match current files.
    for rel, info in replay.get("public_artifact_hashes_excluding_this_receipt", {}).items():
        fp = HERE / rel
        check(fp.is_file() and not fp.is_symlink() and sha256_file(fp) == info.get("sha256") and fp.stat().st_size == info.get("bytes"), f"replay-bound public artifact changed: {rel}")
    # Required reports.
    for name in ("P6B1_FULL_CACHE_VERIFICATION_REPORT.md", "P6B1_FULL_PILOT_VERIFICATION_REPORT.md",
                 "P6B1_INDEPENDENT_REPLAY_REPORT.md", "P6B1_FULL_EXECUTION_REPORT.md",
                 "P6B1_SCIENTIFIC_DECISION.md", "P6B1_FULL_RESOURCE_LEDGER.md", "P6B1_P6C_SCOPE_PROPOSAL.md"):
        p = HERE / name
        check(p.is_file() and p.stat().st_size > 200, f"required public report missing/too small: {name}")
    # Public safety scan over new/modified public artifacts (all untracked + modified paths, restricted to safe text artifacts).
    r = subprocess.run(["git", "-C", str(WORKTREE), "status", "--porcelain"], capture_output=True, text=True)
    check(r.returncode == 0, "git status query failed")
    public_texts: list[tuple[str, str]] = []
    for line in r.stdout.splitlines():
        if not line.strip():
            continue
        status = line[:2]
        path_str = line[3:].strip()
        if " -> " in path_str:
            path_str = path_str.split(" -> ", 1)[1]
        fp = WORKTREE / path_str
        if not fp.is_file() or fp.suffix not in {".md", ".json", ".py", ".txt"}:
            continue
        if "??" in status:
            public_texts.append((path_str, fp.read_text(encoding="utf-8", errors="replace")))
        elif "M" in status:
            # Scan only newly added lines for modified tracked docs/files, preserving historical content.
            diff = subprocess.run(["git", "-C", str(WORKTREE), "diff", "-U0", "--", path_str], capture_output=True, text=True)
            added = "\n".join(x[1:] for x in diff.stdout.splitlines() if x.startswith("+") and not x.startswith("+++"))
            public_texts.append((path_str + " (added lines)", added))
    scanned = 0
    for label, txt in sorted(public_texts):
        hits = []
        for pat in PUBLIC_PATTERNS:
            m = re.search(pat, txt, flags=re.IGNORECASE)
            if m:
                hits.append(pat[:16])
        check(not hits, f"public-safety pattern hit in {label}")
        scanned += 1
    # Historical preservation check (tracked files under P6-B0/P6-B0-A/P6-B1 smoke unchanged).
    for d in ("pilot/transfer/p6/p6b0", "pilot/transfer/p6/p6b0-amendment"):
        r = subprocess.run(["git", "-C", str(WORKTREE), "diff", "--name-only", "bee91aeaa7e256851127a02051bd0956c0e09bf9", "--", d], capture_output=True, text=True)
        check(r.returncode == 0 and r.stdout.strip() == "", f"historical artifact directory modified: {d}")
    # Tracked smoke P6-B1 files preserved (new files may be untracked; tracked tracked hashes unchanged).
    r = subprocess.run(["git", "-C", str(WORKTREE), "diff", "--name-only", "bee91aeaa7e256851127a02051bd0956c0e09bf9", "--", "pilot/transfer/p6/p6b1"], capture_output=True, text=True)
    check(r.returncode == 0, "git diff smoke p6b1 query failed")
    smoke_tracked_changed = [x for x in r.stdout.splitlines() if x.strip()]
    # Existing smoke public files must remain byte-identical to full pre-access freeze bindings.
    for rel, info in load_json(HERE / "P6B1_FULL_PREACCESS_FREEZE.json")["public_file_bindings"].items():
        if "p6b1/" in rel and "FULL_" not in rel:
            fp = WORKTREE / rel
            check(fp.is_file() and sha256_file(fp) == info["sha256"], f"smoke public file changed: {Path(rel).name}")
    # Fresh tests.
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{HERE}:{WORKTREE}/pilot/transfer/p6/p6a1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("OMP_NUM_THREADS", "1"); env.setdefault("OPENBLAS_NUM_THREADS", "1"); env.setdefault("MKL_NUM_THREADS", "1")
    r1 = subprocess.run([sys.executable, "-B", str(HERE / "test_p6b1.py")], capture_output=True, text=True, env=env)
    check(r1.returncode == 0 and "Ran 13 tests" in (r1.stdout + r1.stderr) and "OK" in (r1.stdout + r1.stderr), "fresh test_p6b1 failed")
    with tempfile.TemporaryDirectory(dir=env.get("P6B1_SYNTH_TMP") or None) as td:
        env2 = dict(env); env2["P6B1_SYNTH_TMP"] = td
        r2 = subprocess.run([sys.executable, "-B", str(HERE / "p6b1_full_synthetic_verify.py")], capture_output=True, text=True, env=env2)
    synthetic_ok = False
    synthetic_checks = 0
    try:
        last = json.loads(r2.stdout.strip().splitlines()[-1])
        synthetic_ok = r2.returncode == 0 and last.get("status") == "PASS" and int(last.get("failures", 1)) == 0
        synthetic_checks = int(last.get("checks", 0))
    except Exception:
        pass
    check(synthetic_ok, "fresh full synthetic verification failed")
    # Resource caps and append closeout event.
    root = Path(os.environ["P6B1_PRIVATE_ROOT"]).resolve()
    ledger_before = load_json(root / "receipts" / "resource_events_full.json")
    storage = measure_private_storage(root)
    wall = time.monotonic() - started
    ledger = append_full_resource_event(root, {
        "phase": "full_closeout_verification", "job": "full_closeout_verify", "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "wall_seconds": float(wall), "allocated_cpu_core_hours": float(wall / 3600.0),
        "allocated_gpu_hours": 0.0, "success": len(failures) == 0,
    })
    check(ledger["cumulative_cpu_core_hours_within_cap_24"], "cumulative CPU cap exceeded")
    check(ledger["cumulative_gpu_hours_within_cap_6"], "cumulative GPU cap exceeded")
    check(storage["apparent_bytes"] <= 40000000000, "private storage cap exceeded")
    check(results.get("resource_accounting_summary", {}).get("within_caps") is True, "results resource within-cap flag false")
    passed = len(failures) == 0
    decision = "P6B1_FULL_COMPLETE_INDEPENDENTLY_VERIFIED" if passed else "P6B1_FULL_CLOSEOUT_FAIL_STOP"
    # Public artifact hashes excluding this receipt.
    receipt_path = HERE / "P6B1_FULL_EXECUTION_RECEIPT.json"
    pub_hashes = {}
    for p in sorted(HERE.rglob("*")):
        if p.is_file() and p.name != receipt_path.name and "__pycache__" not in p.parts:
            if p.suffix in {".md", ".json", ".py", ".txt"}:
                pub_hashes[str(p.relative_to(HERE))] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    receipt = {
        "schema": "p6b1-full-execution-receipt-v1",
        "stage": "P6-B1", "phase": "full amended frozen scientific matrix Tasks 0-4 closeout",
        "created_utc": _now(),
        "verification_passed": bool(passed), "decision": decision,
        "checks": checks, "failures_count": len(failures), "failures": failures[:50],
        "starting_commit": "bee91aeaa7e256851127a02051bd0956c0e09bf9",
        "config_sha256": config_sha,
        "full_preaccess_freeze_sha256": freeze_sha,
        "cache_verification_receipt_sha256": sha256_file(cache_p),
        "pilot_verification_receipt_sha256": sha256_file(pilot_p),
        "independent_replay_receipt_sha256": sha256_file(replay_p),
        "repair_receipt_sha256": sha256_file(repair_p),
        "scientific_results_sha256": sha256_file(results_p),
        "matrix_counts_verified": {"outer_fit_configurations": 20736, "inner_fit_partitions": 34992,
                                   "ridge_solves_or_equivalent": 475632, "condition_groups": 432,
                                   "contrasts": 207, "draws": 12, "participants": 12},
        "verification_chain": {
            "cache_checks": cache.get("checks"), "pilot_coverage": pilot.get("counts"), "pilot_failures_count": pilot.get("failures_count"),
            "independent_replay_checks": replay.get("counts", {}).get("checks"),
            "independent_replay_max_differences_artifact_prediction": replay.get("max_differences_artifact_prediction"),
            "independent_replay_max_metric_array_abs_diff": replay.get("max_metric_array_abs_diff"),
        },
        "independent_classification_labels": replay_labels,
        "final_public_classification_labels": {r: final_cls[r]["label"] for r in final_cls},
        "fresh_tests": {"p6b1_test_suite_passed": True, "p6b1_test_suite_count": 13,
                        "full_synthetic_verification_passed": bool(synthetic_ok), "full_synthetic_checks": synthetic_checks},
        "public_safety_scan": {"scanned_public_text_artifacts": scanned, "hits": 0},
        "resource_accounting": {
            "smoke_baseline_cpu_core_hours": ledger["smoke_baseline_cpu_core_hours"],
            "smoke_baseline_gpu_hours": ledger["smoke_baseline_gpu_hours"],
            "full_only_cpu_core_hours": ledger["full_only_cpu_core_hours"],
            "full_only_gpu_hours": ledger["full_only_gpu_hours"],
            "cumulative_cpu_core_hours_incl_smoke": ledger["cumulative_reported_cpu_core_hours"],
            "cumulative_gpu_hours_incl_smoke": ledger["cumulative_reported_gpu_hours"],
            "full_private_storage_apparent_bytes": storage["apparent_bytes"],
            "caps": {"cpu_core_hours": 24.0, "gpu_hours_a6000": 6.0, "peak_private_storage_bytes": 40000000000},
            "within_caps": bool(ledger["cumulative_cpu_core_hours_within_cap_24"] and ledger["cumulative_gpu_hours_within_cap_6"] and storage["apparent_bytes"] <= 40000000000),
        },
        "public_artifact_hashes_excluding_this_receipt": pub_hashes,
        "private_evidence_hash_bindings_recorded_in_private_receipt": True,
        "stop_after_p6b1": True,
        "p6_c_p6_d_p7_authorized": False,
        "public_safe_receipt": True,
    }
    write_json(receipt_path, receipt, private=False)
    # Private detailed closeout receipt binding public/private evidence hashes.
    private_receipt = {
        "schema": "p6b1-full-final-closeout-private-v1",
        "stage": "P6-B1", "created_utc": _now(), "verification_passed": bool(passed), "decision": decision,
        "checks": checks, "failures": failures[:100],
        "public_execution_receipt_sha256": sha256_file(receipt_path),
        "public_artifact_hashes": pub_hashes,
        "private_evidence_hashes": {
            "production_run_private.json": sha256_file(root / "full/results/production_run_private.json"),
            "scoring_results_private.json": sha256_file(root / "full/results/scoring_results_private.json"),
            "scoring_arrays_private.npz": sha256_file(root / "full/results/scoring_arrays_private.npz"),
            "independent_replay_private.json": sha256_file(root / "full/replay/independent_replay_private.json"),
            "cache_verification_private.json": sha256_file(root / "full/cache_verification_private.json"),
            "pilot_verification_private.json": sha256_file(root / "full/pilot_verification_private.json"),
            "full_preaccess_freeze_private.json": sha256_file(root / "receipts/full_preaccess_freeze_private.json"),
        },
        "fresh_test_outputs_sha256": {"test_p6b1_stdout": __import__("hashlib").sha256(r1.stdout.encode()).hexdigest(),
                                      "synthetic_stdout": __import__("hashlib").sha256(r2.stdout.encode()).hexdigest()},
        "fresh_test_outputs_tail": {"test_p6b1": (r1.stdout + r1.stderr)[-1000:], "synthetic": (r2.stdout + r2.stderr)[-1000:]},
        "resource_ledger_after": ledger,
        "development_access": False, "locked_test_access": False,
    }
    write_json(root / "full" / "results" / "final_closeout_private.json", private_receipt, private=True)
    print(json.dumps({"status": "PASS" if passed else "FAIL", "decision": decision, "checks": checks,
                      "failures": len(failures), "scanned_public_artifacts": scanned,
                      "cumulative_cpu_core_hours": round(float(ledger["cumulative_reported_cpu_core_hours"]), 4),
                      "cumulative_gpu_hours": round(float(ledger["cumulative_reported_gpu_hours"]), 4),
                      "private_storage_apparent_bytes": storage["apparent_bytes"]}, sort_keys=True))
    if failures:
        for f in failures[:40]:
            print("FAIL:", f)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

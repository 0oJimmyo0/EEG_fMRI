#!/usr/bin/env python3
"""P6-D-A Task-1 independent diagnostics replay (runs before Task-2 production scaling).

Recomputes all Task-1 geometry, standardization, alpha/df/boundary/near-tie
(with arm-specific denominators), cross-participant covariance/subspace,
MSE-decomposition/contrast/sign-audit, prediction-target covariance and
autocorrelation/ESS diagnostics from verified P6-B1/P6-C caches/artifacts and
compares them to public P6DA_GEOMETRY_RESULTS.json without using production
Task-1 diagnostic code.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
for _d in (str(HERE), str(WORKTREE / "pilot/transfer/p6/p6b1"), str(WORKTREE / "pilot/transfer/p6/p6c"), str(WORKTREE / "pilot/transfer/p6/p6a1")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6da_common import (P6DA_CONFIG_PATH, P6DAError, append_p6da_resource_event, assert_public_safe_text,
                         load_json, load_p6da_predeclaration, now, sha256_file, verify_p6da_config,
                         verify_p6da_preaccess_freeze, verify_p6da_role_binding, write_json)
import p6da_independent_replay_v3 as rp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ.get("P6DA_PRIVATE_ROOT") or os.environ["P6D_PRIVATE_ROOT"]).resolve()
    success = False; err_msg = None
    try:
        cfg = verify_p6da_config(); verify_p6da_preaccess_freeze()
        pre = load_p6da_predeclaration(root); rb = verify_p6da_role_binding(pre, verify_reuse_hashes=False)
        cfg_sha = sha256_file(P6DA_CONFIG_PATH); freeze_sha = sha256_file(HERE / "P6DA_PREACCESS_FREEZE.json")
        pub_path = HERE / "P6DA_GEOMETRY_RESULTS.json"
        if not pub_path.is_file() or pub_path.is_symlink():
            raise P6DAError("Task-1 public geometry results missing before replay")
        public_t1 = load_json(pub_path)
        if public_t1.get("schema") != "p6da-geometry-and-readout-diagnostics-v1" or public_t1.get("config_sha256") != cfg_sha:
            raise P6DAError("Task-1 public geometry results binding invalid")
        manifest = load_json(WORKTREE / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json")
        # Own independent loaders (through replay module) for all 16 representations.
        primary_features = rp.rp_load_p6b1_features(pre, rb)
        random_features = rp.rp_load_p6c_features(pre, rb)
        all_features: dict[str, dict[str, Any]] = {a: {} for a in rb["all_scan_aliases"]}
        for v in rp.PRIMARY_VARIANTS:
            for a in rb["all_scan_aliases"]:
                all_features[a][v] = primary_features[v][a]
        for eid in rp.RANDOM_IDS:
            for a in rb["all_scan_aliases"]:
                all_features[a][eid] = random_features[eid][a]
        targets = rp.rp_load_targets(pre, rb)
        if len(targets) != 15:
            raise P6DAError("Task-1 replay target scan count !=15")
        p_index = {pa: i for i, pa in enumerate(sorted(rb["participant_alias_to_id"].keys()))}
        participant_universe: dict[int, int] = {}
        for u in range(4):
            for pa in rb["folds_by_universe"][str(u)]["held_participants"]:
                participant_universe[p_index[pa]] = u
        cmp = rp._Compare()
        fitgeom = rp.rp_verify_task1_fit_geometry(cmp, pre, public_t1, manifest)
        alpha_records = rp.rp_verify_task1_alpha(cmp, pre, public_t1)
        std_fits = rp.rp_verify_task1_standardization(cmp, public_t1, manifest, all_features, pre, rb)
        cross_pairs = rp.rp_verify_task1_cross_geometry(cmp, public_t1, all_features, rb)
        sign_audit = rp.rp_verify_task1_decomposition(cmp, pre, public_t1, participant_universe)
        cov_contrib = rp.rp_verify_task1_prediction_covariance(cmp, pre, rb, targets, public_t1)
        ess_series = rp.rp_verify_task1_ess(cmp, pre, rb, targets, public_t1)
        # Verify public self-consistency guards for boundary/interior and arm denominators.
        recon = public_t1["alpha_df_boundary_near_tie"].get("denominator_reconciliation", {})
        if len(recon) != 16 or not all(v.get("all_arm_denominators_match_expected") and v.get("overall_boundary_plus_interior_equals_n_fits")
                                       and v.get("all_cells_boundary_plus_interior_equal_n_fits") for v in recon.values()):
            cmp.failures.append("Task-1 boundary/interior/arm denominator reconciliation guard failed")
        failures = cmp.failures[:30]
        passed = len(cmp.failures) == 0
        wall = time.monotonic() - started
        usage = resource.getrusage(resource.RUSAGE_SELF)
        storage = rp.measure_storage(root)
        counts = {
            "numeric_checks": int(cmp.checks),
            "fit_geometry_records": int(fitgeom),
            "alpha_df_records": int(alpha_records),
            "standardization_fits": int(std_fits),
            "cross_geometry_pairs": int(cross_pairs),
            "prediction_covariance_scan_contributions": int(cov_contrib),
            "ess_scan_series": int(ess_series),
        }
        private = {
            "schema": "p6da-task1-independent-replay-private-v1", "stage": "P6-D-A",
            "phase": "independent_task1_geometry_readout_decomposition_ess_replay",
            "created_utc": now(), "verification_passed": bool(passed),
            "decision": "TASK1_INDEPENDENT_REPLAY_PASS" if passed else "TASK1_INDEPENDENT_REPLAY_FAIL",
            "failures": cmp.failures, "failures_count": len(cmp.failures),
            "config_sha256": cfg_sha, "preaccess_freeze_sha256": freeze_sha,
            "public_geometry_results_sha256": sha256_file(pub_path),
            "counts": counts, "max_differences": {"max_abs": float(cmp.max_abs), "max_rel": float(cmp.max_rel)},
            "condition_number_numeric_tolerance_note": "near-singular raw/std scan condition summaries (~1e14-1e16) compared with rtol=0.05/atol=1e6; formula verified exactly on synthetic fixtures",
            "metric_sign_audit": sign_audit,
            "alpha_boundary_interior_arm_reconciliation": recon,
            "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                        "max_rss_kb": int(usage.ru_maxrss), "allocated_cpu_core_hours": float(wall / 3600.0),
                        "allocated_gpu_hours": 0.0, "private_storage_current_p6da_root": storage},
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "development_access": False, "locked_test_access": False,
        }
        priv_path = root / "replay" / "task1_independent_replay_private.json"
        if priv_path.exists() or priv_path.is_symlink():
            raise P6DAError("Task-1 independent replay private receipt already exists")
        write_json(priv_path, private, private=True)
        if not passed:
            raise P6DAError(f"Task-1 independent replay failed: {failures[:8]}")
        pub_receipt = HERE / "P6DA_TASK1_INDEPENDENT_REPLAY_RECEIPT.json"
        pub_report = HERE / "P6DA_TASK1_INDEPENDENT_REPLAY_REPORT.md"
        for p in (pub_receipt, pub_report):
            if p.exists() or p.is_symlink():
                raise P6DAError(f"public Task-1 replay artifact already exists: {p.name}")
        public = {
            "schema": "p6da-task1-independent-replay-receipt-v1", "stage": "P6-D-A",
            "created_utc": now(), "verification_passed": True, "decision": "TASK1_INDEPENDENT_REPLAY_PASS",
            "failures_count": 0, "config_sha256": cfg_sha, "preaccess_freeze_sha256": freeze_sha,
            "private_evidence_hash_bindings_recorded_in_private_receipt": True,
            "counts": counts, "max_differences": private["max_differences"],
            "condition_number_numeric_tolerance_note": private["condition_number_numeric_tolerance_note"],
            "metric_sign_audit": sign_audit,
            "boundary_interior_arm_reconciliation_verified": True,
            "independently_verified": {
                "fit_geometry_all_16_representations": True, "alpha_df_boundary_near_tie_arm_denominators_reconciled": True,
                "standardization_scan_level_and_representative_allocations": True,
                "cross_participant_covariance_and_canonical_subspace_all_pairs": True,
                "mse_decomposition_closure_primary_random_universe_draw": True,
                "prediction_target_covariance_and_calibration": True,
                "temporal_autocorrelation_ess_all_targets_and_16_reps": True,
                "own_replay_code_no_production_task1_oracle": True,
            },
            "runtime": private["runtime"], "public_safe_receipt": True,
            "development_access": False, "locked_test_access": False,
        }
        assert_public_safe_text(json.dumps(public, sort_keys=True))
        write_json(pub_receipt, public, private=False); os.chmod(pub_receipt, 0o644)
        report = [
            "# P6-D-A — Task-1 Independent Replay Report\n",
            f"Status: **PASS — decision `TASK1_INDEPENDENT_REPLAY_PASS`**. Independent recomputation of all Task-1 definitions from verified P6-B1/P6-C caches/artifacts/prediction shards/scoring arrays before Task-2 production scaling. Created `{now()}`. Config SHA-256 `{cfg_sha}`; freeze SHA-256 `{freeze_sha}`.\n",
            f"- **Coverage:** {fitgeom:,} fit-geometry records; {alpha_records:,} α/df/boundary/near-tie records with arm-specific denominators reconciled (primary 432 per arm × A/H/C; random 192 per arm × A/C; boundary_any+interior=n_fits in every cell); {std_fits:,} standardization-sensitivity fits; {cross_pairs:,} cross-participant geometry pairs; full MSE decomposition closure/contrasts/universe-draw checks; {cov_contrib:,} prediction-target covariance scan contributions; {ess_series:,} ESS scan series; total numeric checks `{cmp.checks:,}`, max abs `{cmp.max_abs:.3e}` / rel `{cmp.max_rel:.3e}`.\n",
            "- **Metric-sign orientation audit:** NMSE/raw MSE/decomposition errors are lower-is-better; Pearson r/R² are higher-is-better (error-oriented interaction = −I). Across the 30 primary and 40 random contrast cells: `" + json.dumps(sign_audit, sort_keys=True) + "`. Expected opposite raw signs for higher-is-better metrics are not mislabelled as genuine disagreement; only oriented sign conflicts are listed in `genuine_disagreements`.\n",
            "- **Boundary/interior/near-tie definitions:** interior excludes all four boundary grid values {1e-7, 1e3, 1e4, 1e5}; near-tie relative gap and ≤0.005 counts use predeclared extended-grid and n_fits denominators; exact-tie multiplicity definition recorded in public geometry results.\n",
            "- **Failures:** 0. Task-2 production scaling may proceed only after this PASS and the completed smoke qualification gate, within revised caps. STOP after P6-D; P7 remains NOT AUTHORIZED.\n",
        ]
        text = "\n".join(report); assert_public_safe_text(text)
        pub_report.write_text(text, encoding="utf-8"); os.chmod(pub_report, 0o644)
        ledger = append_p6da_resource_event(root, {"phase": "p6da_task1_independent_replay", "job": "p6da_task1_independent_replay",
                                                     "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                     "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                     "success": True, "error": None})
        if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
            raise P6DAError("P6-D-A cap exceeded after Task-1 independent replay")
        success = True
        print(json.dumps({"status": "PASS", "decision": "TASK1_INDEPENDENT_REPLAY_PASS", "checks": int(cmp.checks),
                          "max_abs": float(cmp.max_abs), "max_rel": float(cmp.max_rel),
                          "wall_seconds": round(float(wall), 3),
                          "cumulative_cpu_core_hours": ledger["cumulative_allocated_cpu_core_hours"],
                          "cumulative_gpu_hours": ledger["cumulative_allocated_gpu_hours"]}, sort_keys=True))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"; raise
    finally:
        if not success:
            try:
                wall = time.monotonic() - started
                append_p6da_resource_event(root, {"phase": "p6da_task1_independent_replay_failed", "job": "p6da_task1_independent_replay",
                                                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                    "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                    "success": False, "error": err_msg})
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())

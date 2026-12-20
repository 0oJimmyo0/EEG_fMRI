"""CMST-0V frozen runner: Task A exact binary-support bounds, Task B frozen
constructive non-identifiability search, Task C checks/receipts.

Private artifacts are written only under the separate designated root
/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0v/.
Historical CMST-0 private artifacts are read-only inputs.
"""

from __future__ import annotations

import hashlib
import json
import resource
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.cmst import cmst0v_core as core

WORKTREE = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = WORKTREE / "acmmm/paper_b/cmstv/CMST_0V_PROTOCOL_FREEZE.md"
PRIVATE_ROOT = core.CMST0V_PRIVATE_ROOT
FREEZE_RECEIPT = PRIVATE_ROOT / "cmst0v_freeze_receipt_v1.json"
RESULTS_JSON = PRIVATE_ROOT / "cmst0v_private_results_v1.json"
PUBLIC_SUMMARY = PRIVATE_ROOT / "cmst0v_public_summary_v1.json"
WITNESS_NPZ = PRIVATE_ROOT / "cmst0v_witnesses_v1.npz"
RESOURCE_RECEIPT = PRIVATE_ROOT / "cmst0v_resource_receipt_v1.json"
FAILED_RECEIPT = PRIVATE_ROOT / "cmst0v_failed_receipt_v1.json"
CPU_CAP_CORE_HOURS = 1.0
STORAGE_CAP_BYTES = 100_000_000


def _git(args: list[str]) -> str:
    return subprocess.check_output(["git", "-C", str(WORKTREE)] + args, text=True).strip()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_or_validate_freeze_receipt() -> dict[str, Any]:
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError(PROTOCOL_PATH)
    protocol_sha = core.sha256_file(PROTOCOL_PATH)
    toplevel = Path(_git(["rev-parse", "--show-toplevel"])).resolve()
    if toplevel != WORKTREE.resolve():
        raise RuntimeError(f"worktree mismatch {toplevel}")
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    if branch != "codex/acmmm-robust-fusion":
        raise RuntimeError(f"unexpected branch {branch}")
    head = _git(["rev-parse", "HEAD"])
    protocol_commit = _git([
        "log", "-1", "--format=%H", "--", str(PROTOCOL_PATH.relative_to(WORKTREE))
    ])
    source_hashes = {
        "core": core.sha256_file(Path(core.__file__)),
        "runner": core.sha256_file(Path(__file__)),
    }
    PRIVATE_ROOT.mkdir(parents=True, exist_ok=True)
    if FREEZE_RECEIPT.exists():
        receipt = json.loads(FREEZE_RECEIPT.read_text(encoding="utf-8"))
        if receipt.get("protocol_sha256") != protocol_sha:
            raise RuntimeError("protocol hash changed after CMST-0V freeze receipt creation")
        if receipt.get("protocol_commit") != protocol_commit:
            raise RuntimeError("protocol commit changed after CMST-0V freeze receipt creation")
        if receipt.get("source_sha256_at_receipt_creation") != source_hashes:
            raise RuntimeError("CMST-0V source changed after freeze receipt creation")
        return receipt
    receipt = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_path": str(PROTOCOL_PATH),
        "protocol_sha256": protocol_sha,
        "protocol_commit": protocol_commit,
        "current_head_at_receipt_creation": head,
        "branch": branch,
        "worktree": str(WORKTREE),
        "source_sha256_at_receipt_creation": source_hashes,
        "historical_inputs_sha256": dict(core.EXPECTED_HIST_SHA256),
        "historical_private_root": str(core.HIST_PRIVATE_ROOT),
        "cmst0_frozen_decision_preserved": core.CMST0_FROZEN_DECISION,
        "resource_caps": {
            "cpu_core_hours_max": CPU_CAP_CORE_HOURS,
            "new_private_storage_bytes_max": STORAGE_CAP_BYTES,
            "gpu_hours": 0,
            "new_dataset_checkpoint_downloads": 0,
        },
        "statement": (
            "CMST-0V freeze receipt created before any Task A exact-support or "
            "Task B constructive-search execution; search uses only stored historical "
            "H1/H2 and observed c, never hidden fine labels."
        ),
    }
    FREEZE_RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def _stats(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr)),
    }


def _aggregate_task_a_subset(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    categories = [r["exact_category"] for r in records]
    exact_cert_signs = [int(r["exact_cert_sign"]) for r in records]
    exact_pos = int(sum(1 for s in exact_cert_signs if s > 0))
    exact_neg = int(sum(1 for s in exact_cert_signs if s < 0))
    exact_cert = int(sum(1 for s in exact_cert_signs if s != 0))
    gen_opp = int(sum(1 for c in categories if c == "genuine_opposite_sign_ambiguity"))
    ties = int(sum(1 for c in categories if c == "numerical_tie_or_zero_touch"))
    raw_opp = int(sum(1 for r in records if bool(r["strict_raw_opposite_sign"])))
    endpoint_ties = int(sum(1 for r in records if bool(r["endpoint_tie"])))
    zero_width = int(sum(1 for r in records if float(r["exact_width"]) == 0.0))
    methods_out: dict[str, Any] = {}
    for method in (
        "conservative_direct_contrast_bound",
        "separate_individual_energy_ball_bounds",
        "dense_joint_trust_region",
        "lowrank_joint_trust_region",
    ):
        h = [r["historical"][method] for r in records]
        hist_signs = [int(x["sign"]) for x in h]
        hist_cert = int(sum(1 for s in hist_signs if s != 0))
        hist_pos = int(sum(1 for s in hist_signs if s > 0))
        hist_neg = int(sum(1 for s in hist_signs if s < 0))
        recovered = int(sum(1 for x in h if bool(x["recovered"])))
        contain_viol = int(sum(1 for x in h if not bool(x["contains_exact"])))
        methods_out[method] = {
            "historical_certified_count": hist_cert,
            "historical_certification_rate": float(hist_cert / n) if n else None,
            "historical_positive_count": hist_pos,
            "historical_negative_count": hist_neg,
            "historical_abstain_count": int(n - hist_cert),
            "recovered_certificate_count": recovered,
            "recovered_certificate_rate": float(recovered / n) if n else None,
            "containment_violations": contain_viol,
            "historical_width_stats": _stats([float(x["historical_width"]) for x in h]),
            "width_gap_stats": _stats([float(x["width_gap"]) for x in h]),
            "lower_gap_stats": _stats([float(x["lower_gap"]) for x in h]),
            "upper_gap_stats": _stats([float(x["upper_gap"]) for x in h]),
            "min_lower_gap": float(min(float(x["lower_gap"]) for x in h)) if h else None,
            "min_upper_gap": float(min(float(x["upper_gap"]) for x in h)) if h else None,
            "min_width_gap": float(min(float(x["width_gap"]) for x in h)) if h else None,
        }
    return {
        "n_cells": n,
        "exact_positive_certificate_count": exact_pos,
        "exact_negative_certificate_count": exact_neg,
        "exact_certified_count": exact_cert,
        "exact_certification_rate": float(exact_cert / n) if n else None,
        "exact_positive_rate": float(exact_pos / n) if n else None,
        "exact_negative_rate": float(exact_neg / n) if n else None,
        "genuine_opposite_sign_ambiguity_count": gen_opp,
        "genuine_opposite_sign_ambiguity_rate": float(gen_opp / n) if n else None,
        "numerical_tie_or_zero_touch_count": ties,
        "numerical_tie_or_zero_touch_rate": float(ties / n) if n else None,
        "strict_raw_opposite_sign_count": raw_opp,
        "endpoint_tie_count": endpoint_ties,
        "zero_width_count": zero_width,
        "exact_width_stats": _stats([float(r["exact_width"]) for r in records]),
        "exact_min_stats": _stats([float(r["exact_min"]) for r in records]),
        "exact_max_stats": _stats([float(r["exact_max"]) for r in records]),
        "min_abs_endpoint_margin_stats": _stats([float(r["min_abs_endpoint_margin"]) for r in records]),
        "block_patterns_checked_total": int(sum(int(r["block_patterns_checked"]) for r in records)),
        "block_coefficient_tie_blocks_total": int(sum(int(r["block_coefficient_tie_blocks"]) for r in records)),
        "max_observed_parity_abs": float(max(float(r["observed_parity_max_abs"]) for r in records)) if records else 0.0,
        "max_formula_parity_abs": float(max(float(r["formula_parity_max_abs"]) for r in records)) if records else 0.0,
        "max_linear_direct_abs": float(max(float(r["linear_direct_max_abs"]) for r in records)) if records else 0.0,
        "methods": methods_out,
    }


def _aggregate_task_a(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "overall": _aggregate_task_a_subset(records),
        "by_block": {},
        "by_scenario": {},
        "by_scenario_block": {},
    }
    for b in (2, 4, 8):
        subset = [r for r in records if int(r["block_size"]) == b]
        summary["by_block"][f"b{b}"] = _aggregate_task_a_subset(subset)
    for scenario in core.SCENARIOS:
        subset = [r for r in records if r["scenario"] == scenario]
        summary["by_scenario"][scenario] = _aggregate_task_a_subset(subset)
        for b in (2, 4, 8):
            sub2 = [r for r in subset if int(r["block_size"]) == b]
            summary["by_scenario_block"][f"{scenario}|b{b}"] = _aggregate_task_a_subset(sub2)
    return summary


def _evaluate_small_fixtures(hist: dict[str, Any]) -> dict[str, Any]:
    """Verify all 16 applicable historical full-train small exhaustive fixtures.

    Historical original fixture generator is used only to instantiate observed c for
    the frozen small fixture; these fixtures are not used to guide Task B search.
    """
    from acmmm.cmst import cmst0_core as old_core

    stored_records = hist["results"]["small_exhaustive_cases"]["records"]
    stored_by_key = {
        (int(r["small_seed"]), str(r["condition"]), int(r["block_size"])): r
        for r in stored_records
    }
    records = []
    total_completions = 0
    total_containment_checks = 0
    violations = 0
    for seed in core.SMALL_SEEDS:
        case = old_core.build_small_case_operators_and_labels(seed)
        H1, H2, hidden = case["H1"], case["H2"], case["Y_hidden"]
        for b in (2, 4):
            obs = old_core.make_observed_block_supervision_for_split(
                hidden, 2, b, "full_train_partial_test"
            )
            exact = core.exact_support_bounds_test_only(
                H1, H2, obs.c, b, n_train_obs=2, n_test_obs=1, target_len=8,
                condition="full_train_partial_test", verify_block_exhaustive=True,
            )
            ref = old_core.exhaustive_support_reference(
                H1, H2, obs.A, obs.c, 8, 2, max_completions=200000
            )
            stored = stored_by_key[(int(seed), "full_train_partial_test", int(b))]
            vals = np.asarray(ref["values"], dtype=np.float64)
            contain_viol = int(
                np.sum((vals < exact["min"] - core.ENUM_TOL) | (vals > exact["max"] + core.ENUM_TOL))
            )
            violations += contain_viol
            checks = {
                "exact_vs_exhaustive_min_abs": abs(exact["min"] - float(ref["min"])),
                "exact_vs_exhaustive_max_abs": abs(exact["max"] - float(ref["max"])),
                "exact_vs_stored_min_abs": abs(exact["min"] - float(stored["support_min"])),
                "exact_vs_stored_max_abs": abs(exact["max"] - float(stored["support_max"])),
                "exact_vs_stored_width_abs": abs(exact["width"] - float(stored["support_width"])),
                "n_completions_equal": bool(int(ref["n_completions"]) == int(stored["n_completions"])),
                "all_completions_contained": bool(contain_viol == 0),
            }
            passed = bool(
                checks["exact_vs_exhaustive_min_abs"] <= core.ENUM_TOL
                and checks["exact_vs_exhaustive_max_abs"] <= core.ENUM_TOL
                and checks["exact_vs_stored_min_abs"] <= core.ENUM_TOL
                and checks["exact_vs_stored_max_abs"] <= core.ENUM_TOL
                and checks["exact_vs_stored_width_abs"] <= core.ENUM_TOL
                and checks["n_completions_equal"]
                and checks["all_completions_contained"]
            )
            if not passed:
                raise RuntimeError(f"small fixture verification failed seed={seed} b={b}: {checks}")
            total_completions += int(ref["n_completions"])
            total_containment_checks += int(ref["n_completions"])
            records.append({
                "small_seed": int(seed),
                "block_size": int(b),
                "condition": "full_train_partial_test",
                "exact_min": float(exact["min"]),
                "exact_max": float(exact["max"]),
                "stored_support_min": float(stored["support_min"]),
                "stored_support_max": float(stored["support_max"]),
                "exhaustive_min": float(ref["min"]),
                "exhaustive_max": float(ref["max"]),
                "n_completions": int(ref["n_completions"]),
                "block_patterns_checked": int(exact["block_patterns_checked"]),
                "checks": checks,
                "passed": passed,
            })
    return {
        "n_applicable_small_cells": len(records),
        "expected_applicable_small_cells": 16,
        "all_passed": bool(len(records) == 16 and violations == 0),
        "containment_violations": int(violations),
        "total_completions_checked": int(total_completions),
        "total_completion_containment_checks": int(total_containment_checks),
        "records": records,
    }


def _evaluate_erratum_math_check() -> dict[str, Any]:
    rng = np.random.default_rng(20261223)
    checks = []
    for target_len in (2, 3):
        n_tr, n_te = 4, 3
        H1 = rng.normal(scale=0.25, size=(n_te, n_tr))
        H2 = rng.normal(scale=0.25, size=(n_te, n_tr))
        Ytr = rng.integers(0, 2, size=(n_tr, target_len)).astype(float)
        Yte = rng.integers(0, 2, size=(n_te, target_len)).astype(float)
        chk = core.verify_literal_kronecker_ordering(H1, H2, Ytr, Yte)
        checks.append({"target_len": target_len, **chk})
    return {
        "passed": bool(all(c["passed"] for c in checks)),
        "checks": checks,
        "note": "Mathematical ordering check; historical production/replay behavior verified in new unit tests.",
    }


def run_cmst0v() -> dict[str, Any]:
    t0 = time.perf_counter()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    freeze_receipt = write_or_validate_freeze_receipt()
    hist = core.load_historical_inputs()
    search_guard = core.hidden_label_search_guard()
    if not search_guard["passed"]:
        raise RuntimeError(f"hidden-label search guard failed: {search_guard}")

    print("CMST-0V Task A/B execution starting; freeze receipt bound.", flush=True)
    # ------------------------------------------------------------------
    # Task A: exact binary-support bounds on 270 full-train b>=2 cells
    # ------------------------------------------------------------------
    task_a_records: list[dict[str, Any]] = []
    for seed in core.CMST_SEEDS:
        for scenario in core.SCENARIOS:
            for b in (2, 4, 8):
                inp = core.historical_cell_inputs(
                    hist, int(seed), str(scenario), "full_train_partial_test", int(b)
                )
                exact = core.exact_support_bounds_test_only(
                    inp["H1"], inp["H2"], inp["c"], int(b),
                    n_train_obs=core.N_TRAIN_OBS, n_test_obs=core.N_TEST_OBS,
                    target_len=core.T, condition="full_train_partial_test",
                    verify_block_exhaustive=True,
                )
                L = float(exact["min"])
                U = float(exact["max"])
                sign = int(core.certificate_sign_interval(L, U))
                category = core.support_category(L, U)
                historical: dict[str, Any] = {}
                for method in (
                    "conservative_direct_contrast_bound",
                    "separate_individual_energy_ball_bounds",
                    "dense_joint_trust_region",
                    "lowrank_joint_trust_region",
                ):
                    md = inp["record"]["methods"][method]
                    Lh = float(md["min"])
                    Uh = float(md["max"])
                    hist_sign = int(core.certificate_sign_interval(Lh, Uh))
                    lower_gap = float(L - Lh)
                    upper_gap = float(Uh - U)
                    width_gap = float((Uh - Lh) - (U - L))
                    contains = bool(
                        Lh <= L + core.ENUM_TOL and Uh >= U - core.ENUM_TOL
                    )
                    historical[method] = {
                        "min": Lh,
                        "max": Uh,
                        "width": float(Uh - Lh),
                        "sign": hist_sign,
                        "lower_gap": lower_gap,
                        "upper_gap": upper_gap,
                        "width_gap": width_gap,
                        "contains_exact": contains,
                        "recovered": bool(sign != 0 and hist_sign == 0),
                    }
                strict_raw_opposite = bool(L < -core.SIGN_EPS and U > core.SIGN_EPS)
                endpoint_tie = bool(abs(L) <= core.CERT_EPS or abs(U) <= core.CERT_EPS)
                task_a_records.append({
                    "seed": int(seed),
                    "scenario": str(scenario),
                    "condition": "full_train_partial_test",
                    "block_size": int(b),
                    "exact_min": L,
                    "exact_max": U,
                    "exact_width": float(U - L),
                    "exact_cert_sign": sign,
                    "exact_category": category,
                    "strict_raw_opposite_sign": strict_raw_opposite,
                    "endpoint_tie": endpoint_tie,
                    "min_abs_endpoint_margin": float(min(abs(L), abs(U))),
                    "n_blocks": int(exact["n_blocks"]),
                    "block_patterns_checked": int(exact["block_patterns_checked"]),
                    "block_coefficient_tie_blocks": int(exact["block_coefficient_tie_blocks"]),
                    "observed_parity_max_abs": float(exact["observed_parity_max_abs"]),
                    "formula_parity_max_abs": float(exact["formula_parity_max_abs"]),
                    "linear_direct_max_abs": float(exact["linear_direct_max_abs"]),
                    "historical": historical,
                })
    if len(task_a_records) != 270:
        raise RuntimeError(f"Task A cell count {len(task_a_records)} != 270")
    task_a_summary = _aggregate_task_a(task_a_records)
    small_summary = _evaluate_small_fixtures(hist)
    print(f"Task A completed: {len(task_a_records)} cells; small fixtures passed={small_summary['all_passed']}", flush=True)

    # ------------------------------------------------------------------
    # Task B: frozen constructive search on 30 primary cells
    # ------------------------------------------------------------------
    task_b_records: list[dict[str, Any]] = []
    witness_arrays: dict[str, np.ndarray] = {}
    witness_verifications: dict[str, Any] = {
        "witnesses_verified": 0,
        "binary_support_violations": 0,
        "observed_parity_violations": 0,
        "direct_formula_parity_violations": 0,
        "reported_delta_mismatches": 0,
        "classification_opposite_sign_violations": 0,
        "max_observed_parity_abs": 0.0,
        "max_witness_pair_measurement_parity_abs": 0.0,
        "max_formula_parity_abs": 0.0,
        "max_reported_delta_abs": 0.0,
    }
    for seed in core.CMST_SEEDS:
        inp = core.historical_cell_inputs(
            hist, int(seed), core.PRIMARY_SCENARIO, core.PRIMARY_CONDITION, core.PRIMARY_BLOCK_SIZE
        )
        res = core.search_constructive_ambiguity(
            inp["H1"], inp["H2"], inp["c"], int(seed),
            n_train_obs=core.N_TRAIN_OBS, n_test_obs=core.N_TEST_OBS,
            target_len=core.T, block_size=core.PRIMARY_BLOCK_SIZE,
        )
        Ytr_neg = res.pop("Y_train_neg")
        Yte_neg = res.pop("Y_test_neg")
        Ytr_pos = res.pop("Y_train_pos")
        Yte_pos = res.pop("Y_test_pos")
        arr_neg = np.concatenate([Ytr_neg.reshape(-1), Yte_neg.reshape(-1)]).astype(np.uint8)
        arr_pos = np.concatenate([Ytr_pos.reshape(-1), Yte_pos.reshape(-1)]).astype(np.uint8)
        witness_arrays[f"seed_{int(seed)}_Y_train_neg"] = Ytr_neg.astype(np.uint8)
        witness_arrays[f"seed_{int(seed)}_Y_test_neg"] = Yte_neg.astype(np.uint8)
        witness_arrays[f"seed_{int(seed)}_Y_train_pos"] = Ytr_pos.astype(np.uint8)
        witness_arrays[f"seed_{int(seed)}_Y_test_pos"] = Yte_pos.astype(np.uint8)
        problem = core.prepare_primary_problem(inp["c"])
        ver_neg = core.verify_binary_completion(problem, inp["H1"], inp["H2"], Ytr_neg, Yte_neg)
        ver_pos = core.verify_binary_completion(problem, inp["H1"], inp["H2"], Ytr_pos, Yte_pos)
        for ver, stored_delta in ((ver_neg, res["best_min_delta"]), (ver_pos, res["best_max_delta"])):
            witness_verifications["witnesses_verified"] += 1
            if not bool(ver["binary_ok"]):
                witness_verifications["binary_support_violations"] += 1
            if float(ver["observed_parity_max_abs"]) > core.CONSTRAINT_TOL:
                witness_verifications["observed_parity_violations"] += 1
            if float(ver["formula_parity_abs"]) > core.ALG_TOL:
                witness_verifications["direct_formula_parity_violations"] += 1
            if abs(float(ver["delta_direct"]) - float(stored_delta)) > core.ALG_TOL:
                witness_verifications["reported_delta_mismatches"] += 1
            witness_verifications["max_observed_parity_abs"] = max(
                witness_verifications["max_observed_parity_abs"], float(ver["observed_parity_max_abs"])
            )
            witness_verifications["max_formula_parity_abs"] = max(
                witness_verifications["max_formula_parity_abs"], float(ver["formula_parity_abs"])
            )
            witness_verifications["max_reported_delta_abs"] = max(
                witness_verifications["max_reported_delta_abs"],
                abs(float(ver["delta_direct"]) - float(stored_delta)),
            )
        pair_parity = float(np.max(np.abs(ver_neg["z"] @ problem["A"].T - ver_pos["z"] @ problem["A"].T)))
        witness_verifications["max_witness_pair_measurement_parity_abs"] = max(
            witness_verifications["max_witness_pair_measurement_parity_abs"], pair_parity
        )
        if pair_parity > core.CONSTRAINT_TOL:
            witness_verifications["observed_parity_violations"] += 1
        opposite = bool(
            float(ver_neg["delta_direct"]) < -core.CERT_EPS
            and float(ver_pos["delta_direct"]) > core.CERT_EPS
        )
        if res["classification"] == "PROVABLY AMBIGUOUS" and not opposite:
            witness_verifications["classification_opposite_sign_violations"] += 1
        if res["classification"] != "PROVABLY AMBIGUOUS" and opposite:
            witness_verifications["classification_opposite_sign_violations"] += 1
        if res["witness_neg_sha256"] != hashlib.sha256(arr_neg.tobytes()).hexdigest():
            raise RuntimeError(f"witness negative hash mismatch seed {seed}")
        if res["witness_pos_sha256"] != hashlib.sha256(arr_pos.tobytes()).hexdigest():
            raise RuntimeError(f"witness positive hash mismatch seed {seed}")
        record = {
            "seed": int(seed),
            "scenario": core.PRIMARY_SCENARIO,
            "condition": core.PRIMARY_CONDITION,
            "block_size": core.PRIMARY_BLOCK_SIZE,
            "observed_c_sha256": inp["observed_c_sha256"],
            "witness_pair_measurement_parity_abs": pair_parity,
            **res,
        }
        task_b_records.append(record)
    valid_checks = bool(
        witness_verifications["witnesses_verified"] == 60
        and witness_verifications["binary_support_violations"] == 0
        and witness_verifications["observed_parity_violations"] == 0
        and witness_verifications["direct_formula_parity_violations"] == 0
        and witness_verifications["reported_delta_mismatches"] == 0
        and witness_verifications["classification_opposite_sign_violations"] == 0
    )
    if not valid_checks:
        raise RuntimeError(f"Task B witness verification failed: {witness_verifications}")
    provisional_seeds = [r for r in task_b_records if r["classification"] == "PROVABLY AMBIGUOUS"]
    unresolved_seeds = [r for r in task_b_records if r["classification"] == "UNRESOLVED"]
    n_rate_amb = len(provisional_seeds)
    g1_unattainable = bool(n_rate_amb >= 25)
    max_possible_certified = int(30 - n_rate_amb)
    max_possible_rate = float(max_possible_certified / 30.0)
    g1_statement = (
        f"{n_rate_amb}/30 primary cells PROVABLY AMBIGUOUS: at most {max_possible_certified}/30 "
        f"= {max_possible_rate:.6f} ({100.0 * max_possible_rate:.2f}%) could certify; "
        "the frozen 20% G1 certificate-rate gate is mathematically unattainable on these cohorts."
        if g1_unattainable else
        f"Only {n_rate_amb}/30 primary cells provably ambiguous (<25/30); 25/30 criterion not met."
    )
    task_b_summary = {
        "n_primary_seeds": int(len(task_b_records)),
        "n_provably_ambiguous": int(n_rate_amb),
        "n_unresolved": int(len(unresolved_seeds)),
        "provably_ambiguous_rate": float(n_rate_amb / len(task_b_records)),
        "criterion_25_of_30_passed": bool(g1_unattainable),
        "raw_opposite_sign_seed_count": int(sum(1 for r in task_b_records if bool(r["raw_opposite_sign"]))),
        "numerical_tie_endpoint_seed_count": int(sum(1 for r in task_b_records if bool(r["numerical_tie_endpoint"]))),
        "unresolved_seeds": [int(r["seed"]) for r in unresolved_seeds],
        "provably_ambiguous_seeds": [int(r["seed"]) for r in provisional_seeds],
        "max_possible_certified_cells_if_ambiguous": int(max_possible_certified),
        "max_possible_certification_rate_if_ambiguous": float(max_possible_rate),
        "frozen_g1_threshold": 0.20,
        "g1_unattainability_statement": g1_statement,
        "search_parameters_frozen": {
            "num_initializations": int(core.CMST0V_NUM_INITIALIZATIONS),
            "max_swap_sweeps_per_initialization": int(core.CMST0V_MAX_SWEEPS),
            "init_seed": int(core.CMST0V_INIT_SEED),
            "swap_tol": float(core.SWAP_TOL),
            "cert_eps": float(core.CERT_EPS),
            "sign_eps": float(core.SIGN_EPS),
        },
        "search_totals": {
            "candidates_evaluated": int(sum(int(r["candidates_evaluated"]) for r in task_b_records)),
            "accepted_swaps": int(sum(int(ir["accepted_swaps"]) for r in task_b_records for ir in r["init_records"])),
            "sweeps_run": int(sum(int(ir["sweeps_run"]) for r in task_b_records for ir in r["init_records"])),
            "initializations": int(sum(int(r["n_initializations"]) for r in task_b_records)),
            "max_incremental_direct_parity": float(max(float(r["max_incremental_direct_parity"]) for r in task_b_records)),
            "max_tracked_witness_parity": float(max(
                max(float(r["tracked_witness_min_parity"]), float(r["tracked_witness_max_parity"]))
                for r in task_b_records
            )),
        },
        "witness_verification_summary": witness_verifications,
        "all_witness_checks_passed": bool(valid_checks),
        "per_seed_scalar_summary": [
            {
                "seed": int(r["seed"]),
                "classification": r["classification"],
                "best_min_delta": float(r["best_min_delta"]),
                "best_max_delta": float(r["best_max_delta"]),
                "margin_min": float(r["margin_min"]),
                "margin_max": float(r["margin_max"]),
                "candidates_evaluated": int(r["candidates_evaluated"]),
                "raw_opposite_sign": bool(r["raw_opposite_sign"]),
                "numerical_tie_endpoint": bool(r["numerical_tie_endpoint"]),
            }
            for r in task_b_records
        ],
    }
    print(
        f"Task B completed: ambiguous={n_rate_amb}/30 unresolved={len(unresolved_seeds)} "
        f"criterion25={g1_unattainable}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Task C checks + exact decision mapping
    # ------------------------------------------------------------------
    erratum_check = _evaluate_erratum_math_check()
    if not erratum_check["passed"]:
        raise RuntimeError(f"Kronecker ordering math check failed: {erratum_check}")
    recovered_joint = int(task_a_summary["overall"]["methods"]["dense_joint_trust_region"]["recovered_certificate_count"])
    recovered_lowrank = int(task_a_summary["overall"]["methods"]["lowrank_joint_trust_region"]["recovered_certificate_count"])
    recovered_direct = int(task_a_summary["overall"]["methods"]["conservative_direct_contrast_bound"]["recovered_certificate_count"])
    recovered_separate = int(task_a_summary["overall"]["methods"]["separate_individual_energy_ball_bounds"]["recovered_certificate_count"])
    relaxation_failure = bool(recovered_joint > 0)
    if g1_unattainable:
        decision = core.FINAL_DECISIONS[0]
    elif relaxation_failure:
        decision = core.FINAL_DECISIONS[1]
    else:
        decision = core.FINAL_DECISIONS[2]
    any_containment_viol = int(sum(
        int(task_a_summary["overall"]["methods"][m]["containment_violations"])
        for m in task_a_summary["overall"]["methods"]
    ))
    if any_containment_viol != 0:
        raise RuntimeError(f"historical containment violations in Task A: {any_containment_viol}")

    # Write witness arrays privately (constructed feasible completions; no hidden labels).
    np.savez(WITNESS_NPZ, **witness_arrays)
    # Verify historical artifacts still unmodified.
    historical_unmodified = bool(all(
        core.sha256_file(path) == core.EXPECTED_HIST_SHA256[name]
        for name, path in (
            ("cmst0_private_results_v1.json", core.HIST_RESULTS_PATH),
            ("cmst0_private_arrays_v1.npz", core.HIST_NPZ_PATH),
            ("cmst0_public_summary_v1.json", core.HIST_PUBLIC_SUMMARY_PATH),
            ("cmst0_resource_receipt_v1.json", core.HIST_RESOURCE_RECEIPT_PATH),
        )
    ))
    if not historical_unmodified:
        raise RuntimeError("historical CMST-0 artifacts were modified")
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    wall = float(time.perf_counter() - t0)
    cpu_user = float(ru1.ru_utime - ru0.ru_utime)
    cpu_sys = float(ru1.ru_stime - ru0.ru_stime)
    cpu_total = cpu_user + cpu_sys
    if cpu_total / 3600.0 > CPU_CAP_CORE_HOURS:
        raise RuntimeError("CMST-0V CPU cap exceeded")
    new_private_bytes = sum(
        f.stat().st_size for f in PRIVATE_ROOT.rglob("*") if f.is_file()
    ) if PRIVATE_ROOT.exists() else 0
    results = {
        "protocol_freeze_receipt": freeze_receipt,
        "historical_artifacts_sha256_expected": dict(core.EXPECTED_HIST_SHA256),
        "historical_artifacts_unmodified": historical_unmodified,
        "preserved_cmst0_decision": core.CMST0_FROZEN_DECISION,
        "hidden_label_search_guard": search_guard,
        "task_a_summary": task_a_summary,
        "task_a_records": task_a_records,
        "task_a_small_fixture_verification": small_summary,
        "task_b_summary": task_b_summary,
        "task_b_records": task_b_records,
        "task_c_erratum_math_check": erratum_check,
        "recovered_certificate_counts": {
            "dense_joint_trust_region": recovered_joint,
            "lowrank_joint_trust_region": recovered_lowrank,
            "conservative_direct_contrast_bound": recovered_direct,
            "separate_individual_energy_ball_bounds": recovered_separate,
        },
        "decision_interpretation": {
            "fundamental_ambiguity_criterion_25_of_30": bool(g1_unattainable),
            "relaxation_failure_criterion_recovered_joint_certificates": bool(relaxation_failure),
            "exact_decision_precedence": list(core.FINAL_DECISIONS),
            "final_conclusion": decision,
        },
        "resources": {
            "gpu_hours": 0,
            "wall_seconds": wall,
            "cpu_user_seconds": cpu_user,
            "cpu_system_seconds": cpu_sys,
            "cpu_total_seconds": cpu_total,
            "cpu_core_hours_estimate": cpu_total / 3600.0,
            "peak_rss_kb": int(ru1.ru_maxrss),
            "new_private_storage_bytes_before_receipts": int(new_private_bytes),
            "resource_caps": {
                "cpu_core_hours_max": CPU_CAP_CORE_HOURS,
                "new_private_storage_bytes_max": STORAGE_CAP_BYTES,
                "gpu_hours": 0,
                "new_dataset_checkpoint_downloads": 0,
            },
        },
        "private_artifacts_written": {
            "private_root": str(PRIVATE_ROOT),
            "freeze_receipt": str(FREEZE_RECEIPT),
            "results_json": str(RESULTS_JSON),
            "public_summary": str(PUBLIC_SUMMARY),
            "witnesses_npz": str(WITNESS_NPZ),
            "resource_receipt": str(RESOURCE_RECEIPT),
        },
        "storage_notes": (
            "No hidden fine labels are read or stored by CMST-0V Task A/B. Witness arrays are "
            "constructed feasible binary completions from the frozen search, stored privately only."
        ),
    }
    results_json_safe = _json_safe(results)
    RESULTS_JSON.write_text(json.dumps(results_json_safe, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    public_summary = {
        "protocol_freeze_receipt": freeze_receipt,
        "preserved_cmst0_decision": core.CMST0_FROZEN_DECISION,
        "hidden_label_search_guard": search_guard,
        "task_a_summary": task_a_summary,
        "task_a_small_fixture_verification": {
            k: v for k, v in small_summary.items() if k != "records"
        },
        "task_b_summary": task_b_summary,
        "task_c_erratum_math_check": erratum_check,
        "recovered_certificate_counts": results["recovered_certificate_counts"],
        "decision_interpretation": results["decision_interpretation"],
        "resources": results["resources"],
        "storage_notes": results["storage_notes"],
    }
    PUBLIC_SUMMARY.write_text(
        json.dumps(_json_safe(public_summary), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    resource_receipt = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_freeze": freeze_receipt,
        "resources": results["resources"],
        "artifact_sizes_bytes": {
            "freeze_receipt": FREEZE_RECEIPT.stat().st_size,
            "results_json": RESULTS_JSON.stat().st_size,
            "public_summary": PUBLIC_SUMMARY.stat().st_size,
            "witnesses_npz": WITNESS_NPZ.stat().st_size,
        },
        "artifact_sha256": {
            "freeze_receipt": core.sha256_file(FREEZE_RECEIPT),
            "results_json": core.sha256_file(RESULTS_JSON),
            "public_summary": core.sha256_file(PUBLIC_SUMMARY),
            "witnesses_npz": core.sha256_file(WITNESS_NPZ),
        },
    }
    RESOURCE_RECEIPT.write_text(
        json.dumps(resource_receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    after_bytes = sum(f.stat().st_size for f in PRIVATE_ROOT.rglob("*") if f.is_file())
    if after_bytes > STORAGE_CAP_BYTES:
        raise RuntimeError(f"CMST-0V new private storage {after_bytes} exceeds cap")
    print(
        json.dumps(
            {
                "decision": decision,
                "task_a_overall": task_a_summary["overall"],
                "task_a_small_fixtures": {
                    k: v for k, v in small_summary.items() if k != "records"
                },
                "task_b_summary": task_b_summary,
                "resources": results["resources"],
                "new_private_storage_bytes_after": int(after_bytes),
                "erratum_check_passed": erratum_check["passed"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return results


if __name__ == "__main__":
    try:
        run_cmst0v()
    except Exception as exc:
        PRIVATE_ROOT.mkdir(parents=True, exist_ok=True)
        payload = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "FAILED",
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        FAILED_RECEIPT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        raise

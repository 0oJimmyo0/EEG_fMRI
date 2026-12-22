"""A2-S4D Task 1 independent recovery-parity verifier.

Zero production-module imports: independently recomputes NLL, Brier, accuracy
and balanced accuracy from private recovered evaluation logits, compares every
recovered seed-condition-model row with the pinned original A2-S4 result rows
and compares 10-seed aggregate means/SDs with the public A2-S4 receipt.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit, logsumexp, softmax

STAGE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4d")
SOURCE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4")
WORKTREE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-audit")
PUBLIC_RECEIPTS = WORKTREE / "acmmm/paper_a/receipts"
CONFIG = WORKTREE / "acmmm/paper_a/A2S4D_DIAGNOSTIC_CONFIG.json"
EXPECTED_HEAD = "3e3f9970fe017c6893fcb17b175f780e3b831994"
RECOVERED_MODELS = ("U1", "U2", "A", "B", "C", "D", "F", "A_matched", "B_matched", "F_matched")
SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
TASKS = ("synergy", "share")
DIMS = (8, 32)
BUDGETS = (256, 1024)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arr_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def independent_metrics(eta: np.ndarray, y: np.ndarray, K: int) -> dict[str, float]:
    if K == 2:
        eta = np.asarray(eta, dtype=np.float64)
        nll_obs = np.logaddexp(0.0, eta) - y.astype(np.float64) * eta
        p1 = expit(eta)
        probs = np.stack([1.0 - p1, p1], axis=1)
    else:
        eta = np.asarray(eta, dtype=np.float64)
        nll_obs = logsumexp(eta, axis=1) - eta[np.arange(y.size), y]
        probs = softmax(eta, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = float(np.mean(pred == y))
    recalls = [float(np.mean(pred[y == k] == k)) for k in range(K) if np.any(y == k)]
    bacc = float(np.mean(recalls)) if recalls else float("nan")
    if K == 2:
        brier = float(np.mean((probs[:, 1] - y.astype(np.float64)) ** 2))
    else:
        onehot = np.eye(K)[y]
        brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    return {"nll_mean": float(np.mean(nll_obs)), "brier": brier, "accuracy": acc, "balanced_accuracy": bacc}


def main() -> None:
    cfg = json.loads(CONFIG.read_text())
    freeze_path = PUBLIC_RECEIPTS / "A2S4D_PROTOCOL_FREEZE_RECEIPT.json"
    freeze = json.loads(freeze_path.read_text())
    exp_receipt_path = PUBLIC_RECEIPTS / "A2S4_EXPERIMENT_RESULTS_RECEIPT.json"
    exp_receipt = json.loads(exp_receipt_path.read_text())
    meta_path = STAGE / "predictions_v1/predictions_metadata_private_v1.json"
    meta = json.loads(meta_path.read_text())
    npz_path = STAGE / meta["npz_path_relative"]
    src_results_path = SOURCE / "experiment_v1/prospective_results_private_v1.json"
    src_results = json.loads(src_results_path.read_text())

    checks: list[dict[str, Any]] = []
    def check(name: str, cond: bool, detail: Any = None) -> None:
        checks.append({"check": name, "passed": bool(cond), "detail": detail})

    check("config_schema", cfg.get("schema_version") == "paper_a_a2s4d_frozen_diagnostic_config_v1")
    check("freeze_verified", freeze.get("status") == "A2S4D_PROTOCOL_FROZEN_BEFORE_DIAGNOSTIC_METRICS" and bool(freeze.get("all_checks_passed")))
    check("source_experiment_receipt_hash_pinned", sha_file(exp_receipt_path) == cfg["input_pins"]["source_experiment_results_receipt_sha256"])
    check("source_private_results_hash_matches_public_receipt", sha_file(src_results_path) == exp_receipt["private_results_json_sha256"])
    check("recovered_npz_hash_matches_metadata", sha_file(npz_path) == meta["npz_sha256"])
    check("recovered_npz_size_matches_metadata", npz_path.stat().st_size == int(meta["npz_bytes"]))
    check("metadata_freeze_hash_matches", meta["protocol_freeze_receipt_sha256"] == sha_file(freeze_path))
    check("metadata_config_hash_matches", meta["diagnostic_config_sha256"] == sha_file(CONFIG))
    check("all_split_hash_checks_passed", all(r["all_passed"] for r in meta["split_hash_checks"]) and len(meta["split_hash_checks"]) == 10)
    check("all_pca_hash_checks_passed", bool(meta["pca_checks_all_passed"]) and meta["pca_checks_count"] == 80)
    check("exact_selected_configs_copied", all(r["selected"] == next(
        cr["selection"][r["model"]] for cr in src_results["condition_selection_records"]
        if int(cr["seed"]) == r["seed"] and cr["task"] == r["task"] and int(cr["dim"]) == r["dim"] and int(cr["budget"]) == r["budget"]
    ) for r in meta["model_meta"]))
    check("no_reselection_models", set(r["model"] for r in meta["model_meta"]) == set(RECOVERED_MODELS))
    check("only_selected_final_fits", meta["n_models_total"] == 800 and len(meta["model_meta"]) == 800)

    with np.load(npz_path, allow_pickle=False) as z:
        keys = set(z.keys())
        # Verify stored eval pairs/labels against pinned source split manifest.
        split_records = {int(r["seed"]): r for r in src_results["seed_split_label_hashes"]}
        split_ok = True
        for seed in SEEDS:
            if arr_sha(np.asarray(z[f"pairs_seed{seed}"], dtype=np.int64)) != split_records[seed]["eval_pairs_sha256"]:
                split_ok = False
            if arr_sha(np.asarray(z[f"outer_pairs_seed{seed}"], dtype=np.int64)) != split_records[seed]["outer_pairs_sha256"]:
                split_ok = False
            for task in TASKS:
                if arr_sha(np.asarray(z[f"y_eval_seed{seed}_{task}"], dtype=np.int64)) != split_records[seed]["labels_sha256"][task]["eval"]:
                    split_ok = False
                if arr_sha(np.asarray(z[f"y_outer_seed{seed}_{task}"], dtype=np.int64)) != split_records[seed]["labels_sha256"][task]["outer"]:
                    split_ok = False
        check("stored_split_and_label_arrays_match_source_hashes", split_ok)

        orig_rows = {
            (int(r["seed"]), str(r["task"]), int(r["dim"]), int(r["budget"]), str(r["model"])): r
            for r in src_results["condition_rows"]
        }
        max_diff = {k: 0.0 for k in ("nll_mean", "brier", "accuracy", "balanced_accuracy")}
        row_count = 0
        for seed in SEEDS:
            for task in TASKS:
                K = 10 if task == "share" else 2
                y_eval = np.asarray(z[f"y_eval_seed{seed}_{task}"], dtype=np.int64)
                for d in DIMS:
                    for budget in BUDGETS:
                        cond = f"{task}_d{d}_n{budget}"
                        for model in RECOVERED_MODELS:
                            eta = np.asarray(z[f"eta__{seed}__{cond}__{model}"], dtype=np.float64)
                            check_shape = eta.shape == ((y_eval.size,) if K == 2 else (y_eval.size, K))
                            if not check_shape:
                                raise RuntimeError(f"shape mismatch {seed} {cond} {model} {eta.shape}")
                            met = independent_metrics(eta, y_eval, K)
                            orig = orig_rows[(seed, task, d, budget, model)]
                            for mk in max_diff:
                                max_diff[mk] = max(max_diff[mk], abs(met[mk] - float(orig[mk])))
                            row_count += 1
        check("recovered_800_model_rows_present", row_count == 800)
        for mk, v in max_diff.items():
            check(f"per_seed_metric_parity_{mk}", v <= 1e-9, {"max_abs_diff": v, "tolerance": 1e-9})

        # 10-seed aggregate parity against the public A2-S4 receipt aggregate table.
        public_agg = {(r["task"], int(r["dim"]), int(r["budget"]), r["model"]): r
                      for r in exp_receipt["condition_model_aggregate_table"]}
        agg_max_diff = 0.0
        agg_checked = 0
        for task in TASKS:
            K = 10 if task == "share" else 2
            for d in DIMS:
                for budget in BUDGETS:
                    cond = f"{task}_d{d}_n{budget}"
                    for model in RECOVERED_MODELS:
                        vals = {mk: [] for mk in max_diff}
                        for seed in SEEDS:
                            y_eval = np.asarray(z[f"y_eval_seed{seed}_{task}"], dtype=np.int64)
                            eta = np.asarray(z[f"eta__{seed}__{cond}__{model}"], dtype=np.float64)
                            met = independent_metrics(eta, y_eval, K)
                            for mk in vals:
                                vals[mk].append(met[mk])
                        pub = public_agg[(task, d, budget, model)]
                        for mk in vals:
                            m = float(np.mean(vals[mk]))
                            sd = float(np.std(vals[mk], ddof=1))
                            agg_max_diff = max(agg_max_diff, abs(m - float(pub[f"{mk}_mean"])), abs(sd - float(pub[f"{mk}_sd"])))
                        agg_checked += 1
        check("public_aggregate_96_table_rows_checked_for_recovered_models", agg_checked == 80, {"rows": agg_checked})
        check("public_aggregate_metric_parity", agg_max_diff <= 1e-9, {"max_abs_diff": agg_max_diff, "tolerance": 1e-9})

    all_passed = all(c["passed"] for c in checks)
    receipt: dict[str, Any] = {
        "schema_version": "paper_a_a2s4d_task1_recovery_receipt_v1",
        "status": "A2S4D_TASK1_RECOVERY_PARITY_VERIFIED" if all_passed else "A2S4D_TASK1_RECOVERY_PARITY_FAILED",
        "all_checks_passed": bool(all_passed),
        "date": "2026-12-22",
        "starting_head": EXPECTED_HEAD,
        "official_synthetic_benchmark_only": True,
        "retrospective_exploratory": True,
        "independent_production_imports": 0,
        "recovered_models": list(RECOVERED_MODELS),
        "recovered_model_rows": 800,
        "recovered_unique_final_fits": int(meta["n_fits_executed_sum"]),
        "recovered_seed_condition_runs": 80,
        "private_prediction_arrays_retained_externally": True,
        "recovered_prediction_arrays_sha256": meta["npz_sha256"],
        "recovered_prediction_arrays_bytes": int(meta["npz_bytes"]),
        "diagnostic_config_sha256": sha_file(CONFIG),
        "protocol_freeze_receipt_sha256": sha_file(freeze_path),
        "source_experiment_receipt_sha256": sha_file(exp_receipt_path),
        "source_private_results_sha256": sha_file(src_results_path),
        "max_abs_diff_per_seed_vs_original_results": max_diff,
        "max_abs_diff_public_aggregate_vs_original_receipt": agg_max_diff,
        "parity_tolerance": 1e-9,
        "checks_total": len(checks),
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks": checks,
        "no_reselection_no_new_splits": True,
        "stop_boundary": cfg["stop_boundary"],
    }
    out = PUBLIC_RECEIPTS / "A2S4D_TASK1_RECOVERY_RECEIPT.json"
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": receipt["status"], "checks_passed": receipt["checks_passed"], "checks_total": receipt["checks_total"],
        "max_abs_diff_per_seed": max_diff, "max_abs_diff_public_aggregate": agg_max_diff,
        "receipt_sha256": sha_file(out),
    }, indent=2))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

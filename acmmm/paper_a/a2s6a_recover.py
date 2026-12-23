"""A2-S6A Task 3: deterministically recover frozen A2-S5 A/B models and verify parity."""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s6a_common as c
from acmmm.paper_a import a2s6a_proj as proj
from acmmm.paper_a import a2s5_data as data_mod
from acmmm.paper_a import a2s5_experiment as ex5
from acmmm.paper_a import a2s4_models as m4

TOL_ETA = 5e-5
TOL_GROUP_LOSS = 2e-5
TOL_METRIC = 1e-7


def _metrics_diff(a: np.ndarray, b: np.ndarray, y: np.ndarray, K: int) -> float:
    ma = proj.obs_metrics(a, y, K); mb = proj.obs_metrics(b, y, K)
    return max(abs(float(ma[k]) - float(mb[k])) for k in ("nll_mean_obs", "accuracy", "brier") if ma.get(k) is not None)


def main() -> None:
    cfg = c.read_json(c.config_path())
    freeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6A_PROTOCOL_FREEZE_RECEIPT.json")
    if freeze.get("status") != "A2S6A_PROTOCOL_FROZEN_BEFORE_DIAGNOSTIC_OUTCOMES" or not freeze.get("all_checks_passed"):
        raise RuntimeError("A2-S6A protocol freeze not verified")
    if c.sha_file(c.config_path()) != freeze["frozen_config_sha256"]:
        raise RuntimeError("A2-S6A config hash mismatch")
    st5 = c.SOURCE_A2S5_STAGE
    split_path = st5 / "prepared/splits_private_v1.json"
    if c.sha_file(split_path) != cfg["input_pins"]["a2s5_split_manifest_private_sha256"]:
        raise RuntimeError("Frozen A2S5 split manifest hash mismatch")
    splits = c.read_json(split_path)
    jobs_dir = st5 / "experiments_v1/jobs"
    data_cache: dict[str, dict[str, Any]] = {}
    for task in c.DATASET_TASKS:
        d = data_mod.load_task(task, st5 / "prepared")
        d["K"] = len(d["class_names"])
        data_cache[task] = d

    out_dir = c.stage() / "experiments_v1"; out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    entries: list[dict[str, Any]] = []
    cell_records: dict[tuple[str, int], dict[str, Any]] = {}
    global_max = {"eta_A": 0.0, "eta_B": 0.0, "noint_B": 0.0, "param_eta_B": 0.0,
                  "group_loss_A": 0.0, "group_loss_B": 0.0, "group_loss_noint_B": 0.0,
                  "metric_A": 0.0, "metric_B": 0.0, "metric_noint_B": 0.0}
    train_mean_max = 0.0
    failures: list[str] = []

    for task in c.DATASET_TASKS:
        data = data_cache[task]; y_all = data["y"]; groups_all = data["groups"].astype(str); K = int(data["K"])
        g_to_idx: dict[str, np.ndarray] = {}
        tmp: dict[str, list[int]] = {}
        for i, g in enumerate(groups_all.tolist()):
            tmp.setdefault(str(g), []).append(i)
        for g, ids in tmp.items():
            g_to_idx[g] = np.asarray(ids, dtype=np.int64)
        for dim in c.DIMS:
            ck = f"{task}__d{dim}"
            crec = {"task": task, "dim": int(dim), "K": K, "folds": 0, "selected_lambdas_A": [],
                    "selected_lambdas_B": [], "max_eta_A_diff": 0.0, "max_eta_B_diff": 0.0,
                    "max_noint_B_diff": 0.0, "max_param_eta_B_diff": 0.0,
                    "max_group_loss_A_diff": 0.0, "max_group_loss_B_diff": 0.0,
                    "max_group_loss_noint_B_diff": 0.0, "max_metric_diff": 0.0,
                    "solvers_A": [], "solvers_B": []}
            for fold in range(c.OUTER_FOLDS):
                jk = f"{task}__fold{fold}__d{dim}__n100__raw"
                js = jobs_dir / f"{jk}.json"; npz_p = jobs_dir / f"{jk}.npz"
                meta = c.read_json(js)
                if meta.get("status") != "complete" or meta.get("job_key") != jk or meta.get("npz_sha256") != c.sha_file(npz_p):
                    failures.append(f"invalid frozen job {jk}"); continue
                if meta.get("variant") != "raw_centered_pca" or int(meta.get("budget_pct", -1)) != 100:
                    failures.append(f"wrong frozen cell {jk}"); continue
                fold_splits = splits["datasets"][task]["outer_folds"][fold]
                bud = fold_splits["budgets"]["100"]
                ev_groups = list(fold_splits["eval_groups"])
                tr_groups = list(bud["selected_train_groups"])
                if set(tr_groups) != set(fold_splits["all_outer_train_groups"]):
                    failures.append(f"budget100 train group mismatch {jk}")
                if set(tr_groups) & set(ev_groups):
                    failures.append(f"split overlap {jk}")
                tr_idx = np.sort(np.concatenate([g_to_idx[g] for g in tr_groups]).astype(np.int64))
                ev_idx = np.sort(np.concatenate([g_to_idx[g] for g in ev_groups]).astype(np.int64))
                z = np.load(npz_p, allow_pickle=False)
                stored_eval = np.asarray(z["eval_indices"], dtype=np.int64)
                order = np.argsort(stored_eval)
                if not np.array_equal(stored_eval[order], ev_idx):
                    failures.append(f"eval index mismatch {jk}")
                def stored(name: str) -> np.ndarray:
                    a = np.asarray(z[name], dtype=np.float64)
                    return a[order]
                eta_A_st = stored("eta__A"); eta_B_st = stored("eta__B"); noint_B_st = stored("noint_eta__B")
                y_tr = y_all[tr_idx]; y_ev = y_all[ev_idx]
                if np.unique(y_tr).size != K:
                    failures.append(f"missing train class {jk}")
                Z1tr, Z1ev, Z2tr, Z2ev, _ = ex5._preprocess(
                    data["X1"][tr_idx], data["X2"][tr_idx], data["X1"][ev_idx], data["X2"][ev_idx],
                    int(dim), "raw_centered_pca")
                train_mean_max = max(train_mean_max,
                                     float(np.max(np.abs(np.mean(Z1tr, axis=0)))),
                                     float(np.max(np.abs(np.mean(Z2tr, axis=0)))))
                dtr = ex5._designs(Z1tr, Z2tr); dev = ex5._designs(Z1ev, Z2ev)
                lamA = float(meta["selected"]["A"]["lambda"]); lamB = float(meta["selected"]["B"]["lambda"])
                fitA = ex5.robust_fit_shared(dtr["XA"], y_tr, lamA, K)
                fitB = ex5.robust_fit_shared(dtr["XB"], y_tr, lamB, K)
                etaA = np.asarray(m4.predict_eta(fitA, X=dev["XA"]), dtype=np.float64)
                etaB = np.asarray(m4.predict_eta(fitB, X=dev["XB"]), dtype=np.float64)
                if K == 2:
                    etaA = etaA.reshape(-1); etaB = etaB.reshape(-1)
                comp = ex5._fit_components(fitB, int(dim), K, dev["XA"], dev["Xint"])
                nointB = np.asarray(comp["eta_no_int"], dtype=np.float64)
                if K == 2:
                    nointB = nointB.reshape(-1)
                params = proj.extract_params_from_shared_fit(fitB, int(dim), K)
                etaB_p = proj.bilinear_eta(params, Z1ev, Z2ev)
                nointB_p = proj.coefdel_eta(params, Z1ev, Z2ev)
                # group losses for metric parity
                ev_groups_arr = groups_all[ev_idx]
                gu = sorted(set(ev_groups_arr.tolist())); gm = {g: i for i, g in enumerate(gu)}
                codes = np.asarray([gm[str(g)] for g in ev_groups_arr.tolist()], dtype=np.int64)
                counts = np.bincount(codes, minlength=len(gu)).astype(np.float64)
                ga_st = proj.group_mean_loss(eta_A_st, y_ev, K, codes, counts)
                gr_st = proj.group_mean_loss(etaA, y_ev, K, codes, counts)
                gb_st = proj.group_mean_loss(eta_B_st, y_ev, K, codes, counts)
                gb_r = proj.group_mean_loss(etaB, y_ev, K, codes, counts)
                gn_st = proj.group_mean_loss(noint_B_st, y_ev, K, codes, counts)
                gn_r = proj.group_mean_loss(nointB, y_ev, K, codes, counts)
                diffs = {
                    "eta_A": float(np.max(np.abs(etaA - eta_A_st))),
                    "eta_B": float(np.max(np.abs(etaB - eta_B_st))),
                    "noint_B": float(np.max(np.abs(nointB - noint_B_st))),
                    "param_eta_B": float(np.max(np.abs(etaB_p - eta_B_st))),
                    "group_loss_A": float(np.max(np.abs(gr_st - ga_st))),
                    "group_loss_B": float(np.max(np.abs(gb_r - gb_st))),
                    "group_loss_noint_B": float(np.max(np.abs(gn_r - gn_st))),
                    "metric_A": float(abs(proj.obs_metrics(etaA, y_ev, K)["nll_mean_obs"] - proj.obs_metrics(eta_A_st, y_ev, K)["nll_mean_obs"])),
                    "metric_B": float(abs(proj.obs_metrics(etaB, y_ev, K)["nll_mean_obs"] - proj.obs_metrics(eta_B_st, y_ev, K)["nll_mean_obs"])),
                    "metric_noint_B": float(abs(proj.obs_metrics(nointB, y_ev, K)["nll_mean_obs"] - proj.obs_metrics(noint_B_st, y_ev, K)["nll_mean_obs"])),
                }
                for k, v in diffs.items():
                    global_max[k] = max(global_max[k], v)
                if diffs["eta_A"] > TOL_ETA or diffs["eta_B"] > TOL_ETA or diffs["noint_B"] > TOL_ETA or diffs["param_eta_B"] > TOL_ETA:
                    failures.append(f"eta parity failed {jk}: {diffs}")
                if max(diffs["group_loss_A"], diffs["group_loss_B"], diffs["group_loss_noint_B"]) > TOL_GROUP_LOSS:
                    failures.append(f"group loss parity failed {jk}: {diffs}")
                if max(diffs["metric_A"], diffs["metric_B"], diffs["metric_noint_B"]) > TOL_METRIC:
                    failures.append(f"metric parity failed {jk}: {diffs}")
                crec["folds"] += 1
                crec["selected_lambdas_A"].append(lamA); crec["selected_lambdas_B"].append(lamB)
                crec["max_eta_A_diff"] = max(crec["max_eta_A_diff"], diffs["eta_A"])
                crec["max_eta_B_diff"] = max(crec["max_eta_B_diff"], diffs["eta_B"])
                crec["max_noint_B_diff"] = max(crec["max_noint_B_diff"], diffs["noint_B"])
                crec["max_param_eta_B_diff"] = max(crec["max_param_eta_B_diff"], diffs["param_eta_B"])
                crec["max_group_loss_A_diff"] = max(crec["max_group_loss_A_diff"], diffs["group_loss_A"])
                crec["max_group_loss_B_diff"] = max(crec["max_group_loss_B_diff"], diffs["group_loss_B"])
                crec["max_group_loss_noint_B_diff"] = max(crec["max_group_loss_noint_B_diff"], diffs["group_loss_noint_B"])
                crec["max_metric_diff"] = max(crec["max_metric_diff"], diffs["metric_A"], diffs["metric_B"], diffs["metric_noint_B"])
                crec["solvers_A"].append(str(fitA.get("solver_used"))); crec["solvers_B"].append(str(fitB.get("solver_used")))
                # store recovered parameters
                key = f"{task}__d{dim}__f{fold}"
                for name, val in (("b", params["b"]), ("a1", params["a1"]), ("a2", params["a2"]), ("W", params["W"])):
                    arrays[f"{name}__{key}"] = np.asarray(val)
                entries.append({"key": key, "task": task, "dim": int(dim), "fold": int(fold), "K": K,
                                "kind": params["kind"], "lambda_A": lamA, "lambda_B": lamB,
                                "solver_A": str(fitA.get("solver_used")), "solver_B": str(fitB.get("solver_used")),
                                "n_train": int(tr_idx.size), "n_eval": int(ev_idx.size),
                                "max_abs_diffs": diffs})
                z.close()
            cell_records[(task, int(dim))] = crec

    param_path = out_dir / "recovered_models_private_v1.npz"
    np.savez(param_path, **arrays)
    param_sha = c.sha_file(param_path)
    meta_path = out_dir / "recovered_models_metadata_private_v1.json"
    c.write_json(meta_path, {"schema_version": "paper_a_a2s6a_recovered_models_private_v1",
                             "config_sha256": freeze["frozen_config_sha256"],
                             "archive_sha256": param_sha, "entries": entries,
                             "public_receipt_sha256_note": "Public receipt contains aggregate parity only."})
    checks = {
        "all_40_fold_cells_recovered": len(entries) == len(c.DATASET_TASKS) * len(c.DIMS) * c.OUTER_FOLDS and len(cell_records) == len(c.DATASET_TASKS) * len(c.DIMS),
        "no_parity_failures": len(failures) == 0,
        "binary_and_multiclass_present": any(e["K"] == 2 for e in entries) and any(e["K"] > 2 for e in entries),
        "training_means_zero_within_tolerance": train_mean_max <= 1e-10,
    }
    ok = all(checks.values())
    pub_cells = []
    for (task, dim), rec in sorted(cell_records.items()):
        pub_cells.append({"task": task, "dim": dim, "K": rec["K"], "folds": rec["folds"],
                          "selected_lambdas_A": rec["selected_lambdas_A"], "selected_lambdas_B": rec["selected_lambdas_B"],
                          "max_eta_A_diff": rec["max_eta_A_diff"], "max_eta_B_diff": rec["max_eta_B_diff"],
                          "max_noint_B_diff": rec["max_noint_B_diff"], "max_param_eta_B_diff": rec["max_param_eta_B_diff"],
                          "max_group_loss_A_diff": rec["max_group_loss_A_diff"],
                          "max_group_loss_B_diff": rec["max_group_loss_B_diff"],
                          "max_group_loss_noint_B_diff": rec["max_group_loss_noint_B_diff"],
                          "max_metric_diff": rec["max_metric_diff"],
                          "solvers_A": rec["solvers_A"], "solvers_B": rec["solvers_B"]})
    receipt = {
        "schema_version": "paper_a_a2s6a_recovery_receipt_v1",
        "status": "A2S6A_FROZEN_RECOVERY_VERIFIED" if ok else "A2S6A_FROZEN_RECOVERY_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": freeze["frozen_config_sha256"],
        "protocol_freeze_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S6A_PROTOCOL_FREEZE_RECEIPT.json"),
        "folds_recovered": len(entries), "cells": len(cell_records),
        "tolerance_eta": TOL_ETA, "tolerance_group_loss": TOL_GROUP_LOSS, "tolerance_metric": TOL_METRIC,
        "parity_tolerance_justification": "Deterministic refits use the frozen selected penalties and frozen solver paths, but A2-S5 preserved cached v5 outer fits from an earlier equivalent-objective solver implementation (stored gradient_inf <= 2e-4) alongside v7 fits. Recovered predictions therefore match historical frozen predictions to tightly bounded numerical convergence tolerance (max absolute logit difference <= 5e-5, group-mean NLL <= 2e-5, observation metrics <= 1e-7), far below the 0.005-nat practical margin; no penalty reselection, objective change, or label use occurs.",
        "global_max_abs_diffs": global_max,
        "max_abs_training_feature_mean_across_all_centers": train_mean_max,
        "private_recovered_parameter_archive_sha256": param_sha,
        "private_recovered_parameter_archive_bytes": int(param_path.stat().st_size),
        "per_cell": pub_cells,
        "checks_total": len(checks), "checks_passed": sum(1 for v in checks.values() if v),
        "all_checks_passed": ok, "checks": checks,
        "failures": failures[:10],
        "historical_predictions_and_metrics_verified_before_diagnostics": ok,
        "stop_boundary": cfg["stop_boundary"],
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S6A_RECOVERY_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "folds": len(entries), "global_max": global_max,
                      "max_train_mean": train_mean_max, "checks": checks, "failures": failures[:3],
                      "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""A2-S6A Tasks 4-5: compute four interaction diagnostics on frozen A2S5 models."""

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

PRACTICAL = 0.005
DIAG_ORDER = ("D0", "D1", "D2", "D3")
DIAG_LABEL = {
    "D0": "historical coefficient deletion",
    "D1": "official product-marginal EMAP (evaluation marginals)",
    "D2": "training-reference product-marginal projection (alias of D0)",
    "D3": "joint-distribution least-squares additive projection (outer-training fit)",
}
DISTINCT = ("D0", "D1", "D3")
PAIRS = (("D1", "D0"), ("D3", "D0"), ("D3", "D1"))


def _load_params(npz: np.lib.npyio.NpzFile, task: str, dim: int, fold: int) -> dict[str, Any]:
    key = f"{task}__d{dim}__f{fold}"
    # metadata JSON supplies kind/K/d per entry; caller fills kind/K after lookup
    return {
        "key": key,
        "b": np.asarray(npz[f"b__{key}"], dtype=np.float64),
        "a1": np.asarray(npz[f"a1__{key}"], dtype=np.float64),
        "a2": np.asarray(npz[f"a2__{key}"], dtype=np.float64),
        "W": np.asarray(npz[f"W__{key}"], dtype=np.float64),
    }


def _status_from_flags(sim: bool, prac: bool) -> str:
    if sim and prac:
        return "SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT"
    if sim:
        return "SIMULTANEOUS_STATISTICAL_SUPPORT_ONLY_PRACTICAL_NOT_BOTH"
    return "NOT_SUPPORTED_SIMULTANEOUS"


def main() -> None:
    t0 = time.time()
    cfg = c.read_json(c.config_path())
    freeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6A_PROTOCOL_FREEZE_RECEIPT.json")
    recovery = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6A_RECOVERY_RECEIPT.json")
    if freeze.get("status") != "A2S6A_PROTOCOL_FROZEN_BEFORE_DIAGNOSTIC_OUTCOMES" or not freeze.get("all_checks_passed"):
        raise RuntimeError("Protocol freeze missing/invalid")
    if c.sha_file(c.config_path()) != freeze["frozen_config_sha256"]:
        raise RuntimeError("Config changed after freeze")
    if recovery.get("status") != "A2S6A_FROZEN_RECOVERY_VERIFIED" or not recovery.get("all_checks_passed"):
        raise RuntimeError("Recovery parity not verified")
    st5 = c.SOURCE_A2S5_STAGE
    parity_tol = float(recovery.get("tolerance_eta", 5e-5))
    splits = c.read_json(st5 / "prepared/splits_private_v1.json")
    jobs_dir = st5 / "experiments_v1/jobs"
    param_npz = np.load(c.stage() / "experiments_v1/recovered_models_private_v1.npz", allow_pickle=False)
    meta_entries = {e["key"]: e for e in c.read_json(c.stage() / "experiments_v1/recovered_models_metadata_private_v1.json")["entries"]}
    data_cache: dict[str, dict[str, Any]] = {}
    for task in c.DATASET_TASKS:
        d = data_mod.load_task(task, st5 / "prepared")
        d["K"] = len(d["class_names"])
        data_cache[task] = d

    pooled_arrays: dict[str, np.ndarray] = {}
    private_group_losses: dict[str, dict[str, list[float]]] = {}
    condition_rows: list[dict[str, Any]] = []
    cells_meta: dict[tuple[str, int], dict[str, Any]] = {}
    max_alias_diff = 0.0

    for task in c.DATASET_TASKS:
        data = data_cache[task]; K = int(data["K"]); y_all = data["y"]; groups_all = data["groups"].astype(str)
        g_to_idx: dict[str, np.ndarray] = {}
        tmp: dict[str, list[int]] = {}
        for i, g in enumerate(groups_all.tolist()):
            tmp.setdefault(str(g), []).append(i)
        for g, ids in tmp.items():
            g_to_idx[g] = np.asarray(ids, dtype=np.int64)
        for dim in c.DIMS:
            pooled: dict[str, np.ndarray] = {}
            fold_meta: list[dict[str, Any]] = []
            # accumulate per fold and place into development-order arrays
            n_dev = int(y_all.size)
            keys_needed = ["eval_indices", "y", "groups", "eta_A", "eta_B", "eta_D0", "eta_D1", "eta_D2", "eta_D3"]
            accum = {k: None for k in keys_needed}
            per_fold_logit_diff = []
            for fold in range(c.OUTER_FOLDS):
                rec_key = f"{task}__d{dim}__f{fold}"
                erec = meta_entries[rec_key]
                pr = _load_params(param_npz, task, int(dim), fold)
                pr.update({"d": int(dim), "K": K, "kind": erec["kind"]})
                outer = splits["datasets"][task]["outer_folds"][fold]
                bud = outer["budgets"]["100"]
                tr_groups = list(bud["selected_train_groups"]); ev_groups = list(outer["eval_groups"])
                tr_idx = np.sort(np.concatenate([g_to_idx[g] for g in tr_groups]).astype(np.int64))
                ev_idx = np.sort(np.concatenate([g_to_idx[g] for g in ev_groups]).astype(np.int64))
                Z1tr, Z1ev, Z2tr, Z2ev, _ = ex5._preprocess(
                    data["X1"][tr_idx], data["X2"][tr_idx], data["X1"][ev_idx], data["X2"][ev_idx],
                    int(dim), "raw_centered_pca")
                jk = f"{task}__fold{fold}__d{dim}__n100__raw"
                z = np.load(jobs_dir / f"{jk}.npz", allow_pickle=False)
                stored_eval = np.asarray(z["eval_indices"], dtype=np.int64)
                order = np.argsort(stored_eval)
                if not np.array_equal(stored_eval[order], ev_idx):
                    raise RuntimeError(f"Frozen eval index mismatch {jk}")
                eta_A = np.asarray(z["eta__A"], dtype=np.float64)[order]
                eta_B = np.asarray(z["eta__B"], dtype=np.float64)[order]
                noint_B_stored = np.asarray(z["noint_eta__B"], dtype=np.float64)[order]
                z.close()
                # Diagnostics from recovered frozen B parameters.
                eta_D0 = proj.coefdel_eta(pr, Z1ev, Z2ev)
                m1_ev = np.mean(Z1ev, axis=0); m2_ev = np.mean(Z2ev, axis=0)
                eta_D1 = proj.product_marginal_eta(pr, Z1ev, Z2ev, m1_ev, m2_ev)
                m1_tr = np.mean(Z1tr, axis=0); m2_tr = np.mean(Z2tr, axis=0)
                eta_D2 = proj.product_marginal_eta(pr, Z1ev, Z2ev, m1_tr, m2_tr)
                eta_D3, coef_ls = proj.joint_ls_eta(pr, Z1tr, Z2tr, Z1ev, Z2ev)
                eta_B_par = proj.bilinear_eta(pr, Z1ev, Z2ev)
                if K == 2:
                    eta_A = eta_A.reshape(-1); eta_B = eta_B.reshape(-1)
                    eta_D0 = eta_D0.reshape(-1); eta_D1 = eta_D1.reshape(-1)
                    eta_D2 = eta_D2.reshape(-1); eta_D3 = eta_D3.reshape(-1)
                    eta_B_par = eta_B_par.reshape(-1); noint_B_stored = noint_B_stored.reshape(-1)
                if float(np.max(np.abs(eta_B_par - eta_B))) > parity_tol:
                    raise RuntimeError(f"Recovered parameter B eta mismatch {jk}")
                if float(np.max(np.abs(eta_D0 - noint_B_stored))) > parity_tol:
                    raise RuntimeError(f"Historical noint mismatch {jk}")
                d_alias = float(np.max(np.abs(eta_D2 - eta_D0)))
                max_alias_diff = max(max_alias_diff, d_alias)
                if d_alias > 1e-8:
                    raise RuntimeError(f"D2/D0 algebraic identity violated {jk}: {d_alias}")
                if float(np.max(np.abs(eta_D1 - proj.coefdel_centered_eta(pr, Z1ev, Z2ev, m1_ev, m2_ev)))) > 1e-9:
                    raise RuntimeError(f"Centered deletion/EMAP identity failed {jk}")
                fold_dict = {
                    "fold": fold, "eval_indices": ev_idx.astype(np.int64), "y": y_all[ev_idx].astype(np.int64),
                    "groups": groups_all[ev_idx], "eta_A": eta_A, "eta_B": eta_B,
                    "eta_D0": eta_D0, "eta_D1": eta_D1, "eta_D2": eta_D2, "eta_D3": eta_D3,
                }
                for k in keys_needed:
                    fold_dict[k] = fold_dict[k]
                if accum["eval_indices"] is None:
                    accum = {k: [] for k in keys_needed}  # type: ignore
                for k in keys_needed:
                    accum[k].append(fold_dict[k])
                fold_meta.append({
                    "fold": fold, "n_eval": int(ev_idx.size), "n_train": int(tr_idx.size),
                    "lambda_A": float(erec["lambda_A"]), "lambda_B": float(erec["lambda_B"]),
                    "m1_eval_norm": float(np.linalg.norm(m1_ev)), "m2_eval_norm": float(np.linalg.norm(m2_ev)),
                    "m1_train_norm": float(np.linalg.norm(m1_tr)), "m2_train_norm": float(np.linalg.norm(m2_tr)),
                    "max_abs_D2_minus_D0": d_alias,
                    "max_abs_D1_minus_D0": float(np.max(np.abs(eta_D1 - eta_D0))),
                    "rms_D1_minus_D0": float(np.sqrt(np.mean(np.square(eta_D1 - eta_D0)))),
                    "max_abs_D3_minus_D0": float(np.max(np.abs(eta_D3 - eta_D0))),
                    "rms_D3_minus_D0": float(np.sqrt(np.mean(np.square(eta_D3 - eta_D0)))),
                    "max_abs_D3_minus_D1": float(np.max(np.abs(eta_D3 - eta_D1))),
                    "rms_D3_minus_D1": float(np.sqrt(np.mean(np.square(eta_D3 - eta_D1)))),
                    "max_abs_theta_D3": float(np.max(np.abs(coef_ls))),
                })
                per_fold_logit_diff.append(fold_meta[-1])
            # combine folds and sort by global development index
            comb = {k: (np.concatenate(v, axis=0) if isinstance(v[0], np.ndarray) else v)
                    for k, v in accum.items()}
            idx = np.asarray(comb["eval_indices"], dtype=np.int64)
            order = np.argsort(idx)
            if not np.array_equal(idx[order], np.arange(n_dev)):
                raise RuntimeError(f"Out-of-fold coverage failure {task} d{dim}")
            for k in keys_needed:
                arr = np.asarray(comb[k])[order]
                pooled[k] = arr
                pooled_arrays[f"{k}__{task}__d{dim}"] = arr
            y = pooled["y"].astype(np.int64); groups = pooled["groups"].astype(str)
            gu = sorted(set(groups.tolist())); gm = {g: i for i, g in enumerate(gu)}
            codes = np.asarray([gm[g] for g in groups.tolist()], dtype=np.int64)
            counts = np.bincount(codes, minlength=len(gu)).astype(np.float64)
            eta_map = {"A": pooled["eta_A"], "B": pooled["eta_B"],
                       "D0": pooled["eta_D0"], "D1": pooled["eta_D1"], "D2": pooled["eta_D2"], "D3": pooled["eta_D3"]}
            gl = {name: proj.group_mean_loss(eta, y, K, codes, counts) for name, eta in eta_map.items()}
            private_group_losses[f"{task}__d{dim}"] = {name: [float(v) for v in vals.tolist()] for name, vals in gl.items()}
            for name in ("A", "B", "D0", "D1", "D2", "D3"):
                met = proj.obs_metrics(eta_map[name], y, K)
                met["nll_mean_group"] = float(np.mean(gl[name]))
                row = {"task": task, "dataset": data["dataset"], "dim": int(dim), "budget_pct": 100,
                       "variant": "raw_centered_pca", "model": name, "n_samples": int(y.size),
                       "n_groups": int(len(gu))}
                row.update(met); condition_rows.append(row)
            # pairwise logit disagreement over pooled rows
            logit_diff = {
                "D2_minus_D0": {"max_abs": float(np.max(np.abs(pooled["eta_D2"] - pooled["eta_D0"]))),
                                "rms": float(np.sqrt(np.mean(np.square(pooled["eta_D2"] - pooled["eta_D0"]))))},
                "D1_minus_D0": {"max_abs": float(np.max(np.abs(pooled["eta_D1"] - pooled["eta_D0"]))),
                                "rms": float(np.sqrt(np.mean(np.square(pooled["eta_D1"] - pooled["eta_D0"]))))},
                "D3_minus_D0": {"max_abs": float(np.max(np.abs(pooled["eta_D3"] - pooled["eta_D0"]))),
                                "rms": float(np.sqrt(np.mean(np.square(pooled["eta_D3"] - pooled["eta_D0"]))))},
                "D3_minus_D1": {"max_abs": float(np.max(np.abs(pooled["eta_D3"] - pooled["eta_D1"]))),
                                "rms": float(np.sqrt(np.mean(np.square(pooled["eta_D3"] - pooled["eta_D1"]))))},
            }
            cells_meta[(task, int(dim))] = {
                "task": task, "dataset": data["dataset"], "dim": int(dim), "K": K,
                "n_samples": int(y.size), "n_groups": int(len(gu)), "groups": gu,
                "group_losses": gl, "fold_meta": fold_meta, "logit_diff": logit_diff,
            }

    # ---------- Group-level inference ----------
    cells = sorted(cells_meta)
    diag_rows: list[dict[str, Any]] = []
    for key in cells:
        cm = cells_meta[key]; gl = cm["group_losses"]; task, dim = key
        U_vec = gl["A"] - gl["B"]
        Urow = proj.paired_row(U_vec, 16, practical=True, margin=PRACTICAL)
        Urow.update({"estimand": "U", "metric": "NLL(A) - NLL(B)", "sign_interpretation": "U>0 favors B; U<0 favors A (retrained additive A better)"})
        for diag in DIAG_ORDER:
            Lvec = gl[diag] - gl["B"]
            Lrow = proj.paired_row(Lvec, 16, practical=True, margin=PRACTICAL)
            Lrow.update({"estimand": f"L_{diag}", "diagnostic": diag, "diagnostic_label": DIAG_LABEL[diag],
                         "metric": f"NLL({diag}) - NLL(B)",
                         "is_alias_of_D0": bool(diag == "D2"), "independent_evidence": bool(diag != "D2")})
            Ucopy = dict(Urow); Ucopy.update({"diagnostic": diag, "diagnostic_label": DIAG_LABEL[diag],
                                              "is_alias_of_D0": bool(diag == "D2"), "independent_evidence": bool(diag != "D2")})
            simultaneous = bool(Lrow["ci95_adjusted"][0] > 0 and Ucopy["ci95_adjusted"][1] < 0)
            practical_both = bool(Lrow["practical_positive"] and Ucopy["practical_negative"])
            dec = _status_from_flags(simultaneous, practical_both)
            for row in (Lrow, Ucopy):
                row.update({"family": f"diagnostic_{diag}_B", "task": task, "dim": int(dim), "budget_pct": 100,
                            "variant": "raw_centered_pca", "n_samples": cm["n_samples"], "n_groups": cm["n_groups"],
                            "practical_both_flags": practical_both, "simultaneous_statistical_support": simultaneous,
                            "decision": dec})
            diag_rows.extend([Lrow, Ucopy])

    diag_inf = {(r["task"], int(r["dim"]), r["diagnostic"], r["estimand"]): r
                for r in diag_rows if r["estimand"].startswith("L_") or r["estimand"] == "U"
                for diag in [r["diagnostic"]]}
    # pairwise diagnostic disagreement family M=24
    pair_rows: list[dict[str, Any]] = []
    for key in cells:
        cm = cells_meta[key]; gl = cm["group_losses"]; task, dim = key
        for da, db in PAIRS:
            diffs = gl[da] - gl[db]
            r = proj.paired_row(diffs, 24, practical=True, margin=PRACTICAL)
            lo, hi = r["ci95_adjusted"]
            if r["mean"] >= PRACTICAL and lo > 0:
                dec = "PRACTICAL_DISAGREEMENT_FIRST_WORSE_HIGHER_NLL"
            elif r["mean"] <= -PRACTICAL and hi < 0:
                dec = "PRACTICAL_DISAGREEMENT_SECOND_WORSE_HIGHER_NLL"
            else:
                dec = "INCONCLUSIVE"
            r.update({"family": "projection_disagreement_pairwise", "task": task, "dim": int(dim),
                      "budget_pct": 100, "variant": "raw_centered_pca",
                      "diagnostic_first": da, "diagnostic_second": db,
                      "metric": f"NLL({da}) - NLL({db}) = L_{da} - L_{db}",
                      "decision": dec, "practical_disagreement": bool(dec.startswith("PRACTICAL_DISAGREEMENT")),
                      "is_centering_sensitivity_pair": bool((da, db) == ("D1", "D0"))})
            pair_rows.append(r)
    pair_map = {(r["task"], int(r["dim"]), r["diagnostic_first"], r["diagnostic_second"]): r for r in pair_rows}

    # cell classification / cross-diagnostic survival
    cell_class_rows: list[dict[str, Any]] = []
    for key in cells:
        task, dim = key; cm = cells_meta[key]
        flags = {}; prac = {}
        for diag in DIAG_ORDER:
            lr = diag_inf[(task, dim, diag, f"L_{diag}")]; ur = diag_inf[(task, dim, diag, "U")]
            flags[diag] = bool(lr["simultaneous_statistical_support"])
            prac[diag] = bool(lr["practical_both_flags"])
        n_dist = int(sum(1 for d in DISTINCT if flags[d]))
        if n_dist == 3:
            surv = "SURVIVES_ALL_THREE_DISTINCT_DIAGNOSTICS"
        elif flags["D0"] and flags["D1"]:
            surv = "SURVIVES_COEFFICIENT_DELETION_AND_OFFICIAL_EMAP_ONLY"
        elif flags["D1"] and flags["D3"]:
            surv = "SURVIVES_OFFICIAL_EMAP_AND_JOINT_LS_ONLY"
        elif flags["D0"] and flags["D3"]:
            surv = "SURVIVES_COEFFICIENT_DELETION_AND_JOINT_LS_ONLY"
        elif n_dist == 1:
            which = next(d for d in DISTINCT if flags[d])
            surv = f"SURVIVES_{which}_ONLY"
        else:
            surv = "NOT_SUPPORTED_BY_ANY_DISTINCT_DIAGNOSTIC"
        cell_class_rows.append({
            "task": task, "dim": int(dim), "budget_pct": 100,
            "support_D0": flags["D0"], "support_D1": flags["D1"], "support_D2_alias": flags["D2"],
            "support_D3": flags["D3"],
            "practical_both_D0": prac["D0"], "practical_both_D1": prac["D1"],
            "practical_both_D2_alias": prac["D2"], "practical_both_D3": prac["D3"],
            "n_distinct_diagnostic_support": n_dist,
            "survival_classification": surv,
            "logit_projection_disagreement": cm["logit_diff"],
            "centering_sensitivity_D1_minus_D0_max_abs_logit": cm["logit_diff"]["D1_minus_D0"]["max_abs"],
            "centering_alias_D2_minus_D0_max_abs_logit": cm["logit_diff"]["D2_minus_D0"]["max_abs"],
            "folds": cm["fold_meta"],
        })

    # per diagnostic per task counts / classification
    task_diag_counts: dict[str, dict[str, Any]] = {}
    across_by_diag: dict[str, str] = {}
    for diag in DIAG_ORDER:
        by_task = {}
        for task in c.DATASET_TASKS:
            sub = [r for r in cell_class_rows if r["task"] == task]
            key_sup = {"D0": "support_D0", "D1": "support_D1", "D2": "support_D2_alias", "D3": "support_D3"}[diag]
            key_prac = {"D0": "practical_both_D0", "D1": "practical_both_D1", "D2": "practical_both_D2_alias", "D3": "practical_both_D3"}[diag]
            nsup = sum(1 for r in sub if r[key_sup]); nprac = sum(1 for r in sub if r[key_prac])
            by_task[task] = {"cells": len(sub), "simultaneous_statistical_support_cells": int(nsup),
                             "practical_both_cells": int(nprac),
                             "classification": "DIRECTIONAL_DISAGREEMENT_SUPPORTED_AT_LEAST_ONE_CELL" if nsup >= 1 else "NOT_SUPPORTED"}
        inc_tasks = sum(1 for v in by_task.values() if v["simultaneous_statistical_support_cells"] >= 1)
        if inc_tasks == 4:
            across = "SUPPORTED_IN_ALL_FOUR_DATASET_TASKS"
        elif inc_tasks >= 2:
            across = "SUPPORTED_IN_MULTIPLE_DATASET_TASKS"
        elif inc_tasks == 1:
            across = "SUPPORTED_IN_ONE_DATASET_TASK"
        else:
            across = "NOT_SUPPORTED"
        task_diag_counts[diag] = by_task; across_by_diag[diag] = across

    # save private diagnostics arrays/logits and group losses
    out_dir = c.stage() / "experiments_v1"
    logit_path = out_dir / "diagnostic_logits_private_v1.npz"
    np.savez(logit_path, **pooled_arrays)
    private_results = {
        "schema_version": "paper_a_a2s6a_diagnostic_results_private_v1",
        "date": "2026-12-23", "frozen_config_sha256": freeze["frozen_config_sha256"],
        "group_losses": private_group_losses,
        "cells_meta": {f"{t}__d{d}": {"logit_diff": v["logit_diff"], "fold_meta": v["fold_meta"]}
                       for (t, d), v in cells_meta.items()},
        "diagnostic_inference_rows": diag_rows,
        "pairwise_projection_disagreement": pair_rows,
        "cell_classification": cell_class_rows,
        "per_task_diagnostic_counts": task_diag_counts,
        "across_dataset_classification_by_diagnostic": across_by_diag,
    }
    priv_path = out_dir / "diagnostic_results_private_v1.json"
    c.write_json(priv_path, private_results)

    # public results receipt
    public = {
        "schema_version": "paper_a_a2s6a_diagnostics_results_receipt_v1",
        "status": "A2S6A_DIAGNOSTICS_COMPLETED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": freeze["frozen_config_sha256"],
        "protocol_freeze_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S6A_PROTOCOL_FREEZE_RECEIPT.json"),
        "recovery_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S6A_RECOVERY_RECEIPT.json"),
        "private_diagnostic_logits_sha256": c.sha_file(logit_path),
        "private_diagnostic_results_sha256": c.sha_file(priv_path),
        "max_abs_D2_minus_D0_logit_across_all_folds": max_alias_diff,
        "design": {"tasks": list(c.DATASET_TASKS), "dims": list(c.DIMS), "budget_pct": 100,
                   "variant": "raw_centered_pca", "folds": c.OUTER_FOLDS,
                   "diagnostics": {k: DIAG_LABEL[k] for k in DIAG_ORDER},
                   "distinct_diagnostics": ["D0", "D1", "D3"],
                   "alias_note": "D2 training-reference product-marginal is algebraically equal to D0 historical coefficient deletion under zero training-mean PCA scores and is not counted as independent evidence."},
        "condition_model_metrics": condition_rows,
        "diagnostic_inference_rows": diag_rows,
        "pairwise_projection_disagreement": pair_rows,
        "centering_sensitivity": {
            "identity_D2_equals_D0_max_abs_logit": max_alias_diff,
            "alias_explanation": "Product-marginal EMAP equals coefficient deletion in centered coordinates; with outer-training PCA-score standardization training means are zero, making D2 algebraically identical to D0.",
            "D1_minus_D0_pairwise_rows": [r for r in pair_rows if r["is_centering_sensitivity_pair"]],
            "per_cell_logit_disagreement": {f"{t}__d{d}": v["logit_diff"] for (t, d), v in cells_meta.items()},
        },
        "cell_diagnostic_classification": cell_class_rows,
        "per_task_diagnostic_counts": task_diag_counts,
        "across_dataset_classification_by_diagnostic": across_by_diag,
        "primary_diagnostic": "D1",
        "primary_across_dataset_classification": across_by_diag["D1"],
        "timing": {"diagnostics_script_cpu_s": c.process_cpu_seconds(), "wall_s": float(time.time() - t0)},
        "definitions": cfg["estimands_and_inference"],
        "stop_boundary": cfg["stop_boundary"],
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S6A_DIAGNOSTICS_RESULTS_RECEIPT.json"
    c.write_json(out, public)
    print(json.dumps({
        "status": public["status"], "cells": len(cells), "rows": len(diag_rows),
        "primary_across": across_by_diag["D1"], "across_by_diagnostic": across_by_diag,
        "per_task_counts": task_diag_counts["D1"],
        "max_D2_D0": max_alias_diff,
        "support_cells": {d: [f"{r['task']} d{r['dim']}" for r in cell_class_rows if r[{'D0':'support_D0','D1':'support_D1','D2':'support_D2_alias','D3':'support_D3'}[d]]] for d in DIAG_ORDER},
        "receipt_sha256": c.sha_file(out)}, indent=2))


if __name__ == "__main__":
    main()

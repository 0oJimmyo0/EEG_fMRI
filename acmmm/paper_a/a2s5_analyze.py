"""A2-S5 Task 3/4: aggregate real-data outer predictions, metrics, and group-level inference."""

from __future__ import annotations

import collections
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as tdist

from acmmm.paper_a import a2s4_models as m
from acmmm.paper_a import a2s4d_metrics as dm
from acmmm.paper_a import a2s5_common as c
from acmmm.paper_a import a2s5_data as data_mod

PRACTICAL = 0.005


def _group_codes(groups: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
    uniq = sorted(set(str(x) for x in groups.tolist()))
    mp = {g: i for i, g in enumerate(uniq)}
    codes = np.asarray([mp[str(x)] for x in groups.tolist()], dtype=np.int64)
    counts = np.bincount(codes, minlength=len(uniq)).astype(np.float64)
    return uniq, codes, counts


def _group_mean_loss(eta: np.ndarray, y: np.ndarray, K: int, codes: np.ndarray, counts: np.ndarray) -> np.ndarray:
    loss = m.nll_obs_from_eta(eta, y, K)
    sums = np.bincount(codes, weights=loss, minlength=counts.size)
    return sums / counts


def _obs_metrics(eta: np.ndarray, y: np.ndarray, K: int) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    eta = np.asarray(eta, dtype=np.float64)
    loss = m.nll_obs_from_eta(eta, y, K)
    probs = m.probs_from_eta(eta, K)
    pred = np.argmax(probs, axis=1)
    recalls = [float(np.mean(pred[y == k] == k)) for k in range(K) if np.any(y == k)]
    out: dict[str, Any] = {
        "n_samples": int(y.size),
        "nll_mean_obs": float(np.mean(loss)),
        "accuracy": float(np.mean(pred == y)),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
    }
    if K == 2:
        p1 = probs[:, 1]
        out["brier"] = float(np.mean((p1 - y.astype(np.float64)) ** 2))
        bins = np.linspace(0.0, 1.0, 11); ece = 0.0
        for b in range(10):
            mask = (p1 >= bins[b]) & ((p1 < bins[b + 1]) if b < 9 else (p1 <= bins[b + 1]))
            if np.any(mask):
                ece += float(np.mean(mask) * abs(np.mean(p1[mask]) - np.mean(y[mask])))
        out["ece_10bin"] = float(ece)
        out["auroc"] = dm.as_json_float(dm.auroc(p1, y))
        out["average_precision"] = dm.as_json_float(dm.average_precision(p1, y))
        cal = dm.calibration_logistic(p1, y)
        out["calibration_intercept"] = cal["calibration_intercept"]
        out["calibration_slope"] = cal["calibration_slope"]
        out["calibration_converged"] = cal["calibration_converged"]
        out["calibration_iterations"] = cal["calibration_iterations"]
    else:
        onehot = np.eye(K)[y]
        out["brier"] = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
        conf = np.max(probs, axis=1); predp = probs[np.arange(y.size), pred]
        bins = np.linspace(0.0, 1.0, 11); ece = 0.0
        for b in range(10):
            mask = (conf >= bins[b]) & ((conf < bins[b + 1]) if b < 9 else (conf <= bins[b + 1]))
            if np.any(mask):
                ece += float(np.mean(mask) * abs(np.mean(predp[mask]) - np.mean(pred[mask] == y[mask])))
        out["ece_10bin"] = float(ece)
        out["auroc"] = None; out["average_precision"] = None
        out["calibration_intercept"] = None; out["calibration_slope"] = None
        out["calibration_converged"] = None; out["calibration_iterations"] = None
    return out


def _paired_row(diffs: np.ndarray, M: int | None, *, practical: bool = False) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=np.float64); n = d.size; df = n - 1
    mean = float(np.mean(d)); sd = float(np.std(d, ddof=1)); se = sd / math.sqrt(n)
    tu = float(tdist.ppf(0.975, df)); ciu = [mean - tu * se, mean + tu * se]
    row: dict[str, Any] = {
        "n_groups": int(n), "df": int(df), "mean": mean, "sd": sd, "se": se,
        "ci95_unadjusted": ciu,
    }
    if M is not None:
        ta = float(tdist.ppf(1.0 - 0.05 / (2.0 * M), df))
        row["M"] = int(M); row["t_critical_adjusted"] = ta
        row["ci95_adjusted"] = [mean - ta * se, mean + ta * se]
        lo, hi = row["ci95_adjusted"]
    else:
        lo, hi = ciu
    row["ci_sign_support"] = "POSITIVE" if lo > 0 else ("NEGATIVE" if hi < 0 else "INCONCLUSIVE")
    if practical:
        row["practical_margin_nats"] = PRACTICAL
        row["practical_positive"] = bool(mean >= PRACTICAL)
        row["practical_negative"] = bool(mean <= -PRACTICAL)
        row["practical_advantage_first"] = bool(mean >= PRACTICAL and lo > 0)
        row["practical_advantage_second"] = bool(mean <= -PRACTICAL and hi < 0)
    return row


def _combine_cell(task: str, dim: int, budget: int, variant: str, matched: bool,
                  job_metas: list[dict[str, Any]], job_npzs: list[Path], data: dict[str, Any]) -> dict[str, Any]:
    records = []
    for meta, npz in zip(job_metas, job_npzs):
        records.append((meta, np.load(npz, allow_pickle=False)))
    # Verify fold prediction rows align/disjoint and cover complete development arrays.
    all_idx = np.concatenate([np.asarray(r[1]["eval_indices"], dtype=np.int64) for r in records])
    if len(all_idx) != data["y"].size or len(set(all_idx.tolist())) != all_idx.size:
        raise RuntimeError(f"Outer development rows not covered exactly once: {task} d{dim} n{budget} {variant}")
    if set(all_idx.tolist()) != set(range(data["y"].size)):
        raise RuntimeError("Outer development index mismatch")
    records.sort(key=lambda r: int(r[0]["fold"]))
    order_parts = []
    for meta, z in records:
        order_parts.append(np.argsort(np.asarray(z["eval_indices"], dtype=np.int64)))
    idx_parts = [np.asarray(z["eval_indices"], dtype=np.int64)[o] for (meta, z), o in zip(records, order_parts)]
    full_idx = np.concatenate(idx_parts)
    # combine by sorting full_idx
    sort_order = np.argsort(full_idx)
    full_idx = full_idx[sort_order]
    if not np.array_equal(full_idx, np.arange(data["y"].size)):
        raise RuntimeError("Combined index not sorted development order")
    y = data["y"].astype(np.int64); groups = data["groups"].astype(str); K = int(data["K"])
    gnames, codes, counts = _group_codes(groups)
    model_names = ["U1", "U2", "A", "B", "C", "D", "F"] + (["A_matched", "B_matched", "F_matched"] if matched else [])
    eta_full: dict[str, np.ndarray] = {}
    eta_noint: dict[str, np.ndarray] = {}
    # Build offsets per fold and concatenate arrays in sorted sample order.
    offsets = []; pos = 0; local_orders = []
    for meta, z in records:
        n = int(z["eval_indices"].size); offsets.append((pos, pos + n, z, meta)); pos += n
        local_orders.append(np.argsort(np.asarray(z["eval_indices"], dtype=np.int64)))
    # Easier: concatenate all then reorder by global development index.
    global_pos = []
    for (pos0, pos1, z, meta), lo in zip(offsets, local_orders):
        gi = np.asarray(z["eval_indices"], dtype=np.int64)[lo]
        global_pos.append(gi)
    sample_index = np.concatenate(global_pos)
    perm = np.argsort(sample_index)
    if not np.array_equal(sample_index[perm], np.arange(data["y"].size)):
        raise RuntimeError("Bad global sample coverage")
    arrays_cat: dict[str, np.ndarray] = {}
    for (pos0, pos1, z, meta), lo in zip(offsets, local_orders):
        for k in z.files:
            if k == "eval_indices":
                continue
            arr = np.asarray(z[k])[lo]
            arrays_cat.setdefault(k, []).append(arr)
    for k, parts in arrays_cat.items():
        arrays_cat[k] = np.concatenate(parts, axis=0)[perm]
    if not (np.array_equal(np.asarray(arrays_cat["y"], dtype=np.int64), np.asarray(data["y"], dtype=np.int64)) and
            np.array_equal(np.asarray(arrays_cat["groups"]).astype(str), np.asarray(data["groups"]).astype(str))):
        raise RuntimeError("Stored job labels/groups do not match development arrays")
    for model in model_names:
        key = f"eta__{model}"
        if key not in arrays_cat:
            raise RuntimeError(f"Missing {key}")
        eta_full[model] = arrays_cat[key]
        if model in ("B", "C", "D") or model == "B_matched":
            nk = f"noint_eta__{model}"
            if nk not in arrays_cat:
                raise RuntimeError(f"Missing {nk}")
            eta_noint[model] = arrays_cat[nk]
    # Primary model matrices and group losses.
    group_loss: dict[str, np.ndarray] = {}
    metrics_table: dict[str, dict[str, Any]] = {}
    for model in model_names:
        group_loss[model] = _group_mean_loss(eta_full[model], y, K, codes, counts)
        met = _obs_metrics(eta_full[model], y, K)
        met["nll_mean_group"] = float(np.mean(group_loss[model]))
        metrics_table[model] = met
    noint_models = ["B", "C", "D"] + (["B_matched"] if matched else [])
    for model in noint_models:
        gm = _group_mean_loss(eta_noint[model], y, K, codes, counts)
        group_loss[f"{model}_noint"] = gm
        met = _obs_metrics(eta_noint[model], y, K)
        met["nll_mean_group"] = float(np.mean(gm))
        metrics_table[f"{model}_noint"] = met
    # Selection and complexity summary per model across folds.
    selection_summary: dict[str, Any] = {}
    for model in model_names:
        lam_counts = collections.Counter()
        edfs = []; add_norms = []; int_norms = []; params = []; solvers = collections.Counter()
        fallbacks = 0; selected_full = []
        for meta, z in records:
            fa = meta["fit_assembled"].get(model) or {}
            sel = meta["selected"].get(model) or {}
            if model in ("A", "B", "U1", "U2", "A_matched", "B_matched"):
                lam_counts[f"{float(sel.get('lambda')):g}"] += 1
            elif model == "F":
                lam_counts[f"family={sel.get('family')},lambda={float(sel.get('lambda')):g}"] += 1
            elif model == "F_matched":
                lam_counts[f"family={sel.get('family')},lambda={float(sel.get('lambda')):g}"] += 1
            elif model in ("C", "D"):
                lam_counts[f"add={float(sel.get('lambda_add')):g},int={sel.get('lambda_int')}"] += 1
            selected_full.append(sel)
            if fa:
                edfs.append(float(fa["effective_df"]))
                add_norms.append(float(fa["coefficient_norms"]["additive_l2_norm"]))
                int_norms.append(float(fa["coefficient_norms"]["interaction_l2_norm"]))
                params.append(int(fa["parameter_count"]))
                solvers[str(fa["solver_used"])] += 1
                fallbacks += int(bool(fa.get("fallback_single_class", False)))
        def ms(vals):
            return {"mean": float(np.mean(vals)) if vals else None, "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if vals else None), "n": len(vals)}
        selection_summary[model] = {
            "selected_counts_across_folds": dict(lam_counts),
            "effective_df": ms(edfs), "additive_l2_norm": ms(add_norms),
            "interaction_l2_norm": ms(int_norms), "parameter_count": ms([float(x) for x in params]),
            "solver_used_counts": dict(solvers), "fallback_single_class_count": int(fallbacks),
        }
    for (_, _, z, _), _lo in zip(offsets, local_orders):
        if hasattr(z, "close"):
            z.close()
    return {
        "task": task, "dataset": data["dataset"], "dim": int(dim), "budget_pct": int(budget),
        "variant": variant, "matched": bool(matched), "K": K, "n_samples": int(y.size), "n_groups": len(gnames),
        "groups": gnames, "group_losses": group_loss, "metrics": metrics_table,
        "selection_summary": selection_summary,
        "fold_job_keys": [r[0]["job_key"] for r in records],
    }


def main() -> None:
    stage = c.stage(); cfg = c.read_json(c.config_path()); freeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S5_PROTOCOL_FREEZE_RECEIPT.json")
    if freeze["status"] != "A2S5_PROTOCOL_FROZEN_BEFORE_REAL_OUTCOME_SCORING" or c.sha_file(c.config_path()) != freeze["frozen_config_sha256"]:
        raise RuntimeError("Freeze/config hash mismatch")
    if c.sha_file(stage / "prepared/splits_private_v1.json") != freeze["split_manifest_private_sha256"]:
        raise RuntimeError("Split manifest hash mismatch")
    splits = c.read_json(stage / "prepared/splits_private_v1.json")
    data_all = {}
    for task in c.DATASET_TASKS:
        d = data_mod.load_task(task, stage / "prepared")
        d["K"] = len(d["class_names"])
        data_all[task] = d
    jobs_dir = stage / "experiments_v1/jobs"
    cells: dict[tuple[str, int, int, str], dict[str, Any]] = {}
    job_validation = {"jobs": 0, "cells": 0, "bad": [], "total": 0, "valid": 0, "failed": []}
    for task in c.DATASET_TASKS:
        for dim in cfg["design"]["dims"]:
            for budget in cfg["design"]["budget_pcts"]:
                for variant in ("raw_centered_pca", "block_zscore_pca"):
                    if variant == "block_zscore_pca" and int(budget) != 100:
                        continue
                    matched = bool(variant == "raw_centered_pca" and int(budget) == 100)
                    metas = []; npzs = []
                    for fold in range(c.OUTER_FOLDS):
                        variant_short = "raw" if variant == "raw_centered_pca" else "zscore"
                        jk = f"{task}__fold{fold}__d{dim}__n{budget}__{variant_short}"
                        js = jobs_dir / f"{jk}.json"; npz = jobs_dir / f"{jk}.npz"
                        job_validation["total"] += 1
                        if not (js.is_file() and npz.is_file()):
                            job_validation["failed"].append(jk); continue
                        meta = c.read_json(js)
                        ok = (meta.get("status") == "complete" and meta.get("job_key") == jk and
                              meta.get("npz_sha256") == c.sha_file(npz) and
                              int(meta.get("dim")) == int(dim) and int(meta.get("budget_pct")) == int(budget) and
                              meta.get("variant") == variant and bool(meta.get("matched_enabled")) == matched)
                        if not ok:
                            job_validation["failed"].append(jk); continue
                        job_validation["valid"] += 1
                        metas.append(meta); npzs.append(npz)
                    if len(metas) != c.OUTER_FOLDS:
                        continue
                    cell = _combine_cell(task, int(dim), int(budget), variant, matched, metas, npzs, data_all[task])
                    cells[(task, int(dim), int(budget), variant)] = cell
                    job_validation["cells"] += 1
    job_validation["jobs"] = job_validation["total"]
    job_validation["bad"] = job_validation["failed"]
    expected_cells = len(c.DATASET_TASKS) * len(cfg["design"]["dims"]) * len(cfg["design"]["budget_pcts"]) + len(c.DATASET_TASKS) * len(cfg["design"]["dims"])
    if job_validation["failed"] or len(cells) != expected_cells:
        raise RuntimeError(f"Experiment jobs incomplete: {job_validation['failed'][:10]} cells={len(cells)} expected={expected_cells}")
    FAMS = cfg["statistics"]["families"]
    M_PRIMARY = int(FAMS["primary_B_reliance_utility"]["M"])
    M_CD = int(FAMS["secondary_C_D_reliance_utility"]["M"])
    M_CC = int(FAMS["secondary_C_model_contrasts"]["M"])
    M_NORM = int(FAMS["sensitivity_block_zscore_primary"]["M"])
    M_MATCH = int(FAMS["sensitivity_matched"]["M"])
    # ---------------- Primary and secondary inference ----------------
    primary_rows = []; secondary_cd_rows = []; c_contrast_rows = []
    norm_rows = []; matched_rows = []
    group_loss_arrays = {}
    for (task, dim, budget, variant), cell in sorted(cells.items()):
        gl = cell["group_losses"]
        base_key = (task, dim, budget, variant)
        group_loss_arrays[str(base_key)] = {k: [float(x) for x in v.tolist()] for k, v in gl.items()}
    def add_primary_rows(task: str, dim: int, budget: int, variant: str) -> None:
        cell = cells[(task, dim, budget, variant)]; gl = cell["group_losses"]
        L = gl["B_noint"] - gl["B"]
        U = gl["A"] - gl["B"]
        Lrow = _paired_row(L, M_PRIMARY, practical=True); Urow = _paired_row(U, M_PRIMARY, practical=True)
        Lrow["estimand"] = "L_B"; Urow["estimand"] = "U_B"
        Lrow["metric"] = "NLL(interaction_removed B) - NLL(B)"
        Urow["metric"] = "NLL(A) - NLL(B)"
        for row, vec in ((Lrow, L), (Urow, U)):
            row.update({"family": "primary_B_reliance_utility", "task": task, "dim": dim, "budget_pct": budget,
                        "variant": variant, "n_samples": cell["n_samples"], "n_groups": cell["n_groups"],
                        "practical_both_required": None})
        practical_both = bool(Lrow["practical_positive"] and Urow["practical_negative"])
        simultaneous = bool(Lrow["ci95_adjusted"][0] > 0 and Urow["ci95_adjusted"][1] < 0)
        if simultaneous and practical_both:
            decision = "SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT"
        elif simultaneous:
            decision = "SIMULTANEOUS_STATISTICAL_SUPPORT_ONLY_PRACTICAL_NOT_BOTH"
        else:
            decision = "NOT_SUPPORTED_SIMULTANEOUS"
        for row in (Lrow, Urow):
            row["practical_both_flags"] = practical_both
            row["simultaneous_statistical_support"] = simultaneous
            row["decision"] = decision
        primary_rows.append({"row_role": "L_B", **Lrow}); primary_rows.append({"row_role": "U_B", **Urow})
    for task in c.DATASET_TASKS:
        for dim in cfg["design"]["dims"]:
            for budget in cfg["design"]["budget_pcts"]:
                add_primary_rows(task, int(dim), int(budget), "raw_centered_pca")
                if int(budget) == 100:
                    add_primary_rows(task, int(dim), 100, "block_zscore_pca")
    # secondary C/D reliance-utility M=192 over primary raw cells
    for task in c.DATASET_TASKS:
        for dim in cfg["design"]["dims"]:
            for budget in cfg["design"]["budget_pcts"]:
                cell = cells[(task, int(dim), int(budget), "raw_centered_pca")]; gl = cell["group_losses"]
                for model in ("C", "D"):
                    L = gl[f"{model}_noint"] - gl[model]
                    U = gl["A"] - gl[model]
                    Lr = _paired_row(L, M_CD, practical=True); Ur = _paired_row(U, M_CD, practical=True)
                    Lr.update({"family": "secondary_C_D_reliance_utility", "task": task, "dim": int(dim),
                               "budget_pct": int(budget), "model": model, "estimand": f"L_{model}"}); Ur.update({"family": "secondary_C_D_reliance_utility", "task": task, "dim": int(dim), "budget_pct": int(budget), "model": model, "estimand": f"U_{model}"})
                    Lr["simultaneous_statistical_support"] = bool(Lr["ci95_adjusted"][0] > 0 and Ur["ci95_adjusted"][1] < 0)
                    Lr["practical_both_flags"] = bool(Lr["practical_positive"] and Ur["practical_negative"])
                    Ur["simultaneous_statistical_support"] = Lr["simultaneous_statistical_support"]
                    Ur["practical_both_flags"] = Lr["practical_both_flags"]
                    secondary_cd_rows.extend([Lr, Ur])
    # secondary C vs A/B/D/F contrasts M=192
    for task in c.DATASET_TASKS:
        for dim in cfg["design"]["dims"]:
            for budget in cfg["design"]["budget_pcts"]:
                cell = cells[(task, int(dim), int(budget), "raw_centered_pca")]; gl = cell["group_losses"]
                for comp in ("A", "B", "D", "F"):
                    diffs = gl[comp] - gl["C"]
                    r = _paired_row(diffs, M_CC, practical=True)
                    lo, hi = r["ci95_adjusted"]
                    if r["mean"] >= PRACTICAL and lo > 0:
                        status = "C_PRACTICAL_ADVANTAGE"
                    elif r["mean"] <= -PRACTICAL and hi < 0:
                        status = "C_PRACTICAL_DISADVANTAGE"
                    else:
                        status = "INCONCLUSIVE"
                    r.update({"family": "secondary_C_model_contrasts", "task": task, "dim": int(dim),
                              "budget_pct": int(budget), "comparator": comp,
                              "contrast": "NLL(comparator) - NLL(C); positive favors C", "decision": status})
                    c_contrast_rows.append(r)
    # normalization sensitivity family: zscore primary at budget100 M=32
    for task in c.DATASET_TASKS:
        for dim in cfg["design"]["dims"]:
            cell = cells[(task, int(dim), 100, "block_zscore_pca")]; gl = cell["group_losses"]
            L = gl["B_noint"] - gl["B"]; U = gl["A"] - gl["B"]
            Lr = _paired_row(L, M_NORM, practical=True); Ur = _paired_row(U, M_NORM, practical=True)
            Lr.update({"family": "sensitivity_block_zscore_primary", "task": task, "dim": int(dim),
                       "budget_pct": 100, "variant": "block_zscore_pca", "estimand": "L_B"})
            Ur.update({"family": "sensitivity_block_zscore_primary", "task": task, "dim": int(dim),
                       "budget_pct": 100, "variant": "block_zscore_pca", "estimand": "U_B"})
            supp = bool(Lr["ci95_adjusted"][0] > 0 and Ur["ci95_adjusted"][1] < 0)
            practical = bool(Lr["practical_positive"] and Ur["practical_negative"])
            Lr.update({"simultaneous_statistical_support": supp, "practical_both_flags": practical})
            Ur.update({"simultaneous_statistical_support": supp, "practical_both_flags": practical})
            norm_rows.extend([Lr, Ur])
    # matched sensitivity family M=80: Bmatched L/U + C contrasts vs matched A/B/F
    for task in c.DATASET_TASKS:
        for dim in cfg["design"]["dims"]:
            cell = cells[(task, int(dim), 100, "raw_centered_pca")]; gl = cell["group_losses"]
            L = gl["B_matched_noint"] - gl["B_matched"]; U = gl["A_matched"] - gl["B_matched"]
            Lr = _paired_row(L, M_MATCH, practical=True); Ur = _paired_row(U, M_MATCH, practical=True)
            for r, est, metric in ((Lr, "L_Bmatched", "NLL(interaction_removed B_matched) - NLL(B_matched)"),
                                   (Ur, "U_Bmatched", "NLL(A_matched) - NLL(B_matched)")):
                r.update({"family": "sensitivity_matched", "task": task, "dim": int(dim), "budget_pct": 100,
                          "variant": "raw_centered_pca", "estimand": est, "metric": metric})
            supp = bool(Lr["ci95_adjusted"][0] > 0 and Ur["ci95_adjusted"][1] < 0)
            practical = bool(Lr["practical_positive"] and Ur["practical_negative"])
            Lr.update({"simultaneous_statistical_support": supp, "practical_both_flags": practical})
            Ur.update({"simultaneous_statistical_support": supp, "practical_both_flags": practical})
            matched_rows.extend([Lr, Ur])
            for comp in ("A_matched", "B_matched", "F_matched"):
                diffs = gl[comp] - gl["C"]
                r = _paired_row(diffs, M_MATCH, practical=True)
                r.update({"family": "sensitivity_matched", "task": task, "dim": int(dim), "budget_pct": 100,
                          "variant": "raw_centered_pca", "estimand": f"C_vs_{comp}", "comparator": comp,
                          "metric": "NLL(comparator) - NLL(C); positive favors C"})
                matched_rows.append(r)
    # Counts / classifications.
    def primary_counts(rows):
        out = {}
        for task in c.DATASET_TASKS:
            subL = [r for r in rows if r["task"] == task and r["row_role"] == "L_B"]
            supp = sum(1 for r in subL if r["simultaneous_statistical_support"])
            practical = sum(1 for r in subL if r["practical_both_flags"])
            out[task] = {"cells": len(subL), "simultaneous_statistical_support_cells": int(supp),
                         "practical_both_cells": int(practical),
                         "classification": "DIRECTIONAL_DISAGREEMENT_SUPPORTED_AT_LEAST_ONE_CELL" if supp >= 1 else "NOT_SUPPORTED"}
        return out
    primary_raw_rows = [r for r in primary_rows if r["variant"] == "raw_centered_pca"]
    task_counts = primary_counts(primary_raw_rows)
    n_tasks_supported = sum(1 for v in task_counts.values() if v["simultaneous_statistical_support_cells"] > 0)
    if n_tasks_supported == 4:
        across = "SUPPORTED_IN_ALL_FOUR_DATASET_TASKS"
    elif n_tasks_supported >= 2:
        across = "SUPPORTED_IN_MULTIPLE_DATASET_TASKS"
    elif n_tasks_supported == 1:
        across = "SUPPORTED_IN_ONE_DATASET_TASK"
    else:
        across = "NOT_SUPPORTED"
    # Per-cell metric tables and selected penalty summary.
    condition_model_rows = []
    for key in sorted(cells):
        cell = cells[key]
        for model, met in cell["metrics"].items():
            row = {"task": cell["task"], "dataset": cell["dataset"], "dim": cell["dim"],
                   "budget_pct": cell["budget_pct"], "variant": cell["variant"], "model": model,
                   "n_samples": cell["n_samples"], "n_groups": cell["n_groups"]}
            row.update(met); condition_model_rows.append(row)
    selection_summary_all = {f"{k[0]}|d{k[1]}|n{k[2]}|{k[3]}": cells[k]["selection_summary"] for k in sorted(cells)}
    # Timing/cost summary from all jobs.
    timing_totals = collections.defaultdict(float); fit_count_inner = 0; outer_models = 0
    solver_counts = collections.Counter(); fallback_types = collections.Counter()
    for task in c.DATASET_TASKS:
        for dim in cfg["design"]["dims"]:
            for budget in cfg["design"]["budget_pcts"]:
                for variant, short in (("raw_centered_pca", "raw"), ("block_zscore_pca", "zscore")):
                    if variant == "block_zscore_pca" and int(budget) != 100:
                        continue
                    for fold in range(c.OUTER_FOLDS):
                        jk = f"{task}__fold{fold}__d{dim}__n{budget}__{short}"
                        meta = c.read_json(jobs_dir / f"{jk}.json")
                        for k, v in meta["timing"].items():
                            timing_totals[k] += float(v)
                        fit_count_inner += int(meta["fit_count_inner"])
                        outer_models += len(meta["fit_assembled"])
                        for fa in meta["fit_assembled"].values():
                            solver_counts[str(fa["solver_used"])] += 1
                        for k, v in meta.get("fallback_record_counts_by_type", {}).items():
                            fallback_types[str(k)] += int(v)
    timing_summary = dict(timing_totals)
    timing_summary.update({"inner_selection_fits_total": int(fit_count_inner),
                           "outer_fitted_models_total": int(outer_models),
                           "outer_solver_counts": dict(solver_counts),
                           "fallback_record_counts_by_type": dict(fallback_types),
                           "inference_rows_scored_total": int(sum(cells[k]["n_samples"] for k in cells)),
                           "inference_cpu_s_per_1000_rows": float(1000.0 * timing_totals.get("prediction_cpu_s", 0.0) /
                                                                    max(1.0, sum(cells[k]["n_samples"] for k in cells)))})
    # Save private detailed outputs.
    priv = {
        "schema_version": "paper_a_a2s5_experiment_results_private_v1",
        "date": "2026-12-22", "frozen_config_sha256": freeze["frozen_config_sha256"],
        "job_validation": job_validation,
        "condition_model_metrics": condition_model_rows,
        "primary_inference_rows": primary_rows,
        "secondary_cd_inference_rows": secondary_cd_rows,
        "c_model_contrast_rows": c_contrast_rows,
        "norm_sensitivity_rows": norm_rows,
        "matched_sensitivity_rows": matched_rows,
        "selection_summary_all": selection_summary_all,
        "group_loss_arrays_private": group_loss_arrays,
        "timing_summary": timing_summary,
        "task_primary_counts": task_counts,
        "across_dataset_classification": across,
    }
    priv_path = stage / "experiments_v1/results_private_v1.json"
    c.write_json(priv_path, priv)
    public = {
        "schema_version": "paper_a_a2s5_experiment_results_receipt_v1",
        "status": "A2S5_EXPERIMENT_RESULTS_COMPUTED",
        "date": "2026-12-22", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": freeze["frozen_config_sha256"],
        "protocol_freeze_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S5_PROTOCOL_FREEZE_RECEIPT.json"),
        "split_manifest_private_sha256": freeze["split_manifest_private_sha256"],
        "job_validation": job_validation,
        "private_results_sha256": c.sha_file(priv_path),
        "private_results_bytes": priv_path.stat().st_size,
        "condition_model_metrics": condition_model_rows,
        "primary_inference_B_L": [r for r in primary_rows if r["row_role"] == "L_B"],
        "primary_inference_B_U": [r for r in primary_rows if r["row_role"] == "U_B"],
        "primary_task_counts": task_counts,
        "across_dataset_classification": across,
        "secondary_C_D_L": [r for r in secondary_cd_rows if str(r["estimand"]).startswith("L_")],
        "secondary_C_D_U": [r for r in secondary_cd_rows if str(r["estimand"]).startswith("U_")],
        "secondary_C_model_contrasts": c_contrast_rows,
        "sensitivity_block_zscore_primary": norm_rows,
        "sensitivity_matched": matched_rows,
        "selected_penalty_and_complexity_by_cell": selection_summary_all,
        "timing_and_cost_summary": timing_summary,
        "definitions": cfg["statistics"],
        "stop_boundary": cfg["stop_boundary"],
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json"
    c.write_json(out, public)
    # concise stdout
    summary = {
        "status": public["status"], "cells": len(cells), "condition_model_rows": len(condition_model_rows),
        "primary_task_counts": task_counts, "across_dataset_classification": across,
        "primary_supported_rows": [r for r in primary_rows if r["row_role"] == "L_B" and r["simultaneous_statistical_support"]],
        "private_results_sha256": public["private_results_sha256"], "receipt_sha256": c.sha_file(out),
        "timing_summary": timing_summary,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

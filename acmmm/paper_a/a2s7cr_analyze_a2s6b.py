"""A2-S7C-R corrected A2-S6B downstream analysis (D4 v2 cases only; D1-D3/FULL unchanged)."""

from __future__ import annotations

import collections
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s6b_common as c
from acmmm.paper_a import a2s6b_core as core
from acmmm.paper_a import a2s7cr_common as cr

TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
DIMS = (32, 8)
FULL_MODELS = ("ADD", "CONCAT", "LRTF", "MIF")
INTERACTION_MODELS = ("CONCAT", "LRTF", "MIF")
UNIS = ("U1", "U2")
PROJECTIONS = ("D1", "D2", "D3", "D4")
CONDS_FULL = ("FULL",) + PROJECTIONS
PRACTICAL = 0.005


def _num_mean(vals: list[Any]) -> Any:
    if not vals:
        return None
    if any(v is None for v in vals):
        return None
    if all(isinstance(v, (bool, np.bool_)) for v in vals):
        return bool(all(vals))
    try:
        return float(np.mean([float(v) for v in vals]))
    except Exception:
        return None


def _num_sd(vals: list[Any]) -> Any:
    if not vals or any(v is None for v in vals):
        return None
    try:
        return float(np.std([float(v) for v in vals], ddof=1)) if len(vals) > 1 else 0.0
    except Exception:
        return None


def _metric_row(task: str, dim: int, arch: str, cond: str, seed_metrics: list[dict[str, Any]],
                group_loss_seed_means: list[float], param_count: int) -> dict[str, Any]:
    keys = ["nll_mean_obs", "accuracy", "balanced_accuracy", "brier", "ece_10bin", "auroc",
            "average_precision", "auroc_ovr_macro", "average_precision_ovr_macro",
            "calibration_intercept", "calibration_slope", "calibration_converged", "calibration_iterations"]
    row: dict[str, Any] = {"task": task, "dim": int(dim), "arch": arch, "condition": cond,
                           "projection": None if cond == "FULL" else cond,
                           "is_full_predictor": bool(cond == "FULL"),
                           "param_count": int(param_count), "n_seeds": len(seed_metrics)}
    for k in keys:
        vals = [m.get(k) for m in seed_metrics]
        row[k] = _num_mean(vals)
        if k in ("nll_mean_obs", "accuracy", "balanced_accuracy", "brier", "ece_10bin"):
            row[f"{k}_seed_sd"] = _num_sd(vals)
    row["nll_mean_group"] = float(np.mean(group_loss_seed_means))
    row["nll_mean_group_seed_sd"] = float(np.std(group_loss_seed_means, ddof=1)) if len(group_loss_seed_means) > 1 else 0.0
    row["seed_nll_mean_group_values"] = [float(x) for x in group_loss_seed_means]
    return row


def main() -> None:
    t0 = time.time()
    cfg = c.read_json(c.config_path())
    freeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_PROTOCOL_FREEZE_RECEIPT.json")
    train_rec = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_ARCHITECTURE_TRAINING_RECEIPT.json")
    proj_rec = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_PROJECTION_COMPUTATION_RECEIPT.json")
    controls_rec = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_SYNTHETIC_CONTROLS_RECEIPT.json")
    if freeze.get("status") != "A2S6B_PROTOCOL_FROZEN_BEFORE_TRAINING_OR_PROJECTION_OUTCOMES" or not freeze.get("all_checks_passed"):
        raise RuntimeError("freeze invalid")
    if c.sha_file(c.config_path()) != freeze["frozen_config_sha256"]:
        raise RuntimeError("config mismatch")
    if train_rec.get("status") != "A2S6B_ARCHITECTURES_TRAINED" or proj_rec.get("status") != "A2S6B_PROJECTIONS_COMPUTED":
        raise RuntimeError("training/projection incomplete")
    if controls_rec.get("status") != "A2S6B_SYNTHETIC_CONTROLS_PASSED":
        raise RuntimeError("synthetic controls not passed")
    splits = c.read_json(c.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
    init_seeds = [int(x) for x in cfg["design"]["init_seeds"]]
    stage = c.stage()
    corr_stage = cr.stage()
    case_dir = corr_stage / "a2s6b_v2/projection_cases_v2"
    meta_dir = corr_stage / "a2s6b_v2/projection_meta_v2"
    sup_logit_dir = stage / "experiments_v1/supervised_logits"

    condition_metrics: list[dict[str, Any]] = []
    vectors: dict[tuple[str, int, str, str], dict[str, np.ndarray]] = {}
    reconstruction_lists: dict[tuple[str, int, str, str], dict[str, list[float]]] = collections.defaultdict(dict)
    cross_lists: dict[tuple[str, int, str, str], dict[str, list[float]]] = collections.defaultdict(dict)
    modality_dependence: list[dict[str, Any]] = []
    g_identity_max = 0.0
    private_group_losses: dict[str, Any] = {}
    private_group_vectors: dict[str, Any] = {}
    all_finite = True

    for task in TASKS:
        d = core.load_task_data(task); K = int(d["K"]); y_all = d["y"]; gs_all = d["groups"].astype(str); n_dev = int(y_all.size)
        gnames = sorted(set(gs_all.tolist())); g_to_global = {g: i for i, g in enumerate(gnames)}; n_groups = len(gnames)
        for dim in DIMS:
            losses = {(arch, cond, seed): np.full(n_groups, np.nan)
                      for arch in UNIS for cond in ("FULL",) for seed in init_seeds}
            losses.update({(arch, cond, seed): np.full(n_groups, np.nan)
                           for arch in FULL_MODELS for cond in CONDS_FULL for seed in init_seeds})
            oof = {k: np.full((n_dev, K), np.nan) for k in losses}
            for fold in range(5):
                sf = splits["datasets"][task]["outer_folds"][fold]
                tr_idx, ev_idx, _ = core.fold_indices(d, sf)
                yev = y_all[ev_idx]; gev = gs_all[ev_idx]
                ev_gnames, ev_codes, ev_counts = core.group_codes_from_names(gev)
                global_idx = np.asarray([g_to_global[g] for g in ev_gnames], dtype=np.int64)
                for seed in init_seeds:
                    for arch in FULL_MODELS:
                        key = f"{task}__d{dim}__f{fold}__s{seed}__{arch}"
                        zp = case_dir / f"{key}.npz"; mp = meta_dir / f"{key}.json"
                        meta = c.read_json(mp)
                        z = np.load(zp, allow_pickle=False)
                        full = np.asarray(z["FULL"], dtype=np.float64)
                        for cond in CONDS_FULL:
                            eta = full if cond == "FULL" else np.asarray(z[cond], dtype=np.float64)
                            gl = core.group_mean_nll_np(eta, yev, K, ev_codes, ev_counts)
                            losses[(arch, cond, seed)][global_idx] = gl
                            oof[(arch, cond, seed)][ev_idx] = eta
                            if cond != "FULL":
                                rk = (task, dim, arch, cond)
                                rms = float(np.sqrt(np.mean((eta - full) ** 2)))
                                mabs = float(np.max(np.abs(eta - full)))
                                rel = float(rms / max(1e-12, float(np.sqrt(np.mean(full ** 2)))))
                                reconstruction_lists[rk].setdefault("rms", []).append(rms)
                                reconstruction_lists[rk].setdefault("max_abs", []).append(mabs)
                                reconstruction_lists[rk].setdefault("relative_rms", []).append(rel)
                            cs = meta["cross_support"][cond]
                            ck = (task, dim, arch, cond)
                            for field, val in cs.items():
                                cross_lists[ck].setdefault(field, []).append(float(val))
                        z.close()
                    for arch in UNIS:
                        train_key = f"{task}__d{dim}__f{fold}__{arch}__s{seed}"
                        eta = np.load(sup_logit_dir / f"{train_key}.npy").astype(np.float64)
                        gl = core.group_mean_nll_np(eta, yev, K, ev_codes, ev_counts)
                        losses[(arch, "FULL", seed)][global_idx] = gl
                        oof[(arch, "FULL", seed)][ev_idx] = eta
                # training-only modality dependence CCA on outer-training preprocessed features
                Z1tr, _, Z2tr, _, _ = core.preprocess_outer(d["X1"], d["X2"], tr_idx, ev_idx, int(dim))
                S = (Z1tr.T @ Z2tr) / float(tr_idx.size)
                sv = np.linalg.svd(S, compute_uv=False)
                modality_dependence.append({"task": task, "dim": int(dim), "fold": int(fold),
                                            "top_canonical_correlation": float(sv[0]) if sv.size else 0.0,
                                            "mean_squared_canonical_correlation": float(np.mean(sv ** 2)) if sv.size else 0.0})
            # verify no nan group losses / OOF and build seed-averaged group losses
            gl_avg: dict[tuple[str, str], np.ndarray] = {}
            for arch in UNIS:
                gl_avg[(arch, "FULL")] = np.mean([losses[(arch, "FULL", s)] for s in init_seeds], axis=0)
            for arch in FULL_MODELS:
                for cond in CONDS_FULL:
                    gl_avg[(arch, cond)] = np.mean([losses[(arch, cond, s)] for s in init_seeds], axis=0)
            for k, v in losses.items():
                if not np.all(np.isfinite(v)):
                    all_finite = False; raise RuntimeError(f"nonfinite group loss {task} {dim} {k}")
            for k, v in oof.items():
                if not np.all(np.isfinite(v)):
                    all_finite = False; raise RuntimeError(f"nonfinite OOF logits {task} {dim} {k}")
            # condition metrics rows
            param_counts = cfg["architectures"]["architecture_specs"][f"d{dim}_K{K}"]["widths"]
            for arch in UNIS:
                sm = []; sgm = []
                for seed in init_seeds:
                    met = core.obs_metrics(oof[(arch, "FULL", seed)], y_all, K); sm.append(met)
                    sgm.append(float(np.mean(losses[(arch, "FULL", seed)])))
                condition_metrics.append(_metric_row(task, dim, arch, "FULL", sm, sgm, int(param_counts[arch]["params"])))
            for arch in FULL_MODELS:
                for cond in CONDS_FULL:
                    sm = []; sgm = []
                    for seed in init_seeds:
                        met = core.obs_metrics(oof[(arch, cond, seed)], y_all, K); sm.append(met)
                        sgm.append(float(np.mean(losses[(arch, cond, seed)])))
                    condition_metrics.append(_metric_row(task, dim, arch, cond, sm, sgm, int(param_counts[arch]["params"])))
            # group-level L/U/G vectors
            add_full = gl_avg[("ADD", "FULL")]
            for arch in FULL_MODELS:
                f_full = gl_avg[(arch, "FULL")]
                U_vec = add_full - f_full
                for P in PROJECTIONS:
                    L_vec = gl_avg[(arch, P)] - f_full
                    G_vec = gl_avg[(arch, P)] - add_full
                    err = float(np.max(np.abs(G_vec - (L_vec - U_vec))))
                    g_identity_max = max(g_identity_max, err)
                    vectors[(task, int(dim), arch, P)] = {"L": L_vec, "U": U_vec, "G": G_vec}
                    private_group_vectors[f"{task}__d{dim}__{arch}__{P}"] = {
                        "L": L_vec.tolist(), "U": U_vec.tolist(), "G": G_vec.tolist()}
            private_group_losses[f"{task}__d{dim}"] = {
                f"{arch}__{cond}": gl_avg[(arch, cond)].tolist() for arch in FULL_MODELS for cond in CONDS_FULL}
            print(json.dumps({"analyzed": f"{task}__d{dim}", "condition_rows": len(condition_metrics)}), flush=True)

    # ---------------- Inference families ----------------
    def status_decision(sim: bool, prac: bool) -> str:
        if sim and prac:
            return "SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT"
        if sim:
            return "SIMULTANEOUS_STATISTICAL_SUPPORT_ONLY_PRACTICAL_NOT_BOTH"
        return "NOT_SUPPORTED_SIMULTANEOUS"

    primary_rows_all: dict[int, list[dict[str, Any]]] = {32: [], 8: []}
    g_rows_all: dict[int, list[dict[str, Any]]] = {32: [], 8: []}
    d4_rows_all: dict[int, list[dict[str, Any]]] = {32: [], 8: []}
    add_control_rows: list[dict[str, Any]] = []
    for dim in DIMS:
        M_prim = 96 if int(dim) == 32 else 96
        M_g = 48 if int(dim) == 32 else 48
        M_d4 = 24 if int(dim) == 32 else 24
        family_suffix = "" if int(dim) == 32 else "_d8_sensitivity"
        for task in TASKS:
            for arch in INTERACTION_MODELS:
                for P in PROJECTIONS:
                    vec = vectors[(task, int(dim), arch, P)]
                    Lr = core.paired_row(vec["L"], M_prim, practical=True, margin=PRACTICAL)
                    Ur = core.paired_row(vec["U"], M_prim, practical=True, margin=PRACTICAL)
                    for rr, est, metric in ((Lr, f"L_{arch}_{P}", f"NLL({P}) - NLL({arch})"),
                                            (Ur, "U", f"NLL(ADD) - NLL({arch})")):
                        rr.update({"family": f"primary_simultaneous_neural_d{dim}{family_suffix}",
                                   "task": task, "dim": int(dim), "arch": arch, "projection": P,
                                   "estimand": est, "metric": metric})
                    sim = bool(Lr["ci95_adjusted"][0] > 0 and Ur["ci95_adjusted"][1] < 0)
                    prac = bool(Lr["practical_positive"] and Ur["practical_negative"])
                    dec = status_decision(sim, prac)
                    for rr in (Lr, Ur):
                        rr.update({"simultaneous_statistical_support": sim, "practical_both_flags": prac,
                                   "decision": dec})
                    primary_rows_all[int(dim)].extend([Lr, Ur])
                    Gr = core.paired_row(vec["G"], M_g, practical=True, margin=PRACTICAL)
                    if Gr["mean"] >= PRACTICAL and Gr["ci95_adjusted"][0] > 0:
                        gdec = "PRACTICAL_PROJECTION_GAP_POSITIVE"
                    elif Gr["mean"] <= -PRACTICAL and Gr["ci95_adjusted"][1] < 0:
                        gdec = "PRACTICAL_PROJECTION_GAP_NEGATIVE"
                    else:
                        gdec = "INCONCLUSIVE"
                    Gr.update({"family": f"G_positive_neural_d{dim}{family_suffix}", "task": task, "dim": int(dim),
                               "arch": arch, "projection": P, "estimand": f"G_{arch}_{P}",
                               "metric": f"NLL({P}) - NLL(ADD)", "decision": gdec,
                               "statistically_positive": bool(Gr["ci95_adjusted"][0] > 0),
                               "practical_positive_gap": bool(gdec == "PRACTICAL_PROJECTION_GAP_POSITIVE"),
                               "practical_negative_gap": bool(gdec == "PRACTICAL_PROJECTION_GAP_NEGATIVE")})
                    g_rows_all[int(dim)].append(Gr)
                for P in ("D1", "D3"):
                    vec_diff = vectors[(task, int(dim), arch, "D4")]["G"] - vectors[(task, int(dim), arch, P)]["G"]
                    Dr = core.paired_row(vec_diff, M_d4, practical=True, margin=PRACTICAL)
                    if Dr["mean"] <= -PRACTICAL and Dr["ci95_adjusted"][1] < 0:
                        ddec = "D4_PRACTICAL_GAP_REDUCTION"
                    elif Dr["mean"] >= PRACTICAL and Dr["ci95_adjusted"][0] > 0:
                        ddec = "D4_PRACTICAL_GAP_INCREASE"
                    else:
                        ddec = "INCONCLUSIVE"
                    Dr.update({"family": f"projection_D4_gap_contrast_d{dim}{family_suffix}", "task": task,
                               "dim": int(dim), "arch": arch, "projection_first": "D4", "projection_second": P,
                               "estimand": f"G_D4_minus_G_{P}", "metric": f"NLL(D4) - NLL({P})",
                               "decision": ddec, "practical_gap_reduction": bool(ddec == "D4_PRACTICAL_GAP_REDUCTION"),
                               "practical_gap_increase": bool(ddec == "D4_PRACTICAL_GAP_INCREASE")})
                    d4_rows_all[int(dim)].append(Dr)
        # ADD additive control family (descriptive, M=16)
        for task in TASKS:
            for P in PROJECTIONS:
                vec = vectors[(task, int(dim), "ADD", P)]
                for key, est, metric in (("L", f"L_ADD_{P}", f"NLL({P}) - NLL(ADD)"),
                                         ("G", f"G_ADD_{P}", f"NLL({P}) - NLL(ADD)")):
                    r = core.paired_row(vec[key], 16, practical=True, margin=PRACTICAL)
                    r.update({"family": "supplemental_ADD_control", "task": task, "dim": int(dim), "arch": "ADD",
                              "projection": P, "estimand": est, "metric": metric,
                              "note": "ADD is the additive control; U=0 exactly; G=L."})
                    add_control_rows.append(r)

    # ---------------- Classifications ----------------
    def classify_rows(primary_rows: list[dict[str, Any]], g_rows: list[dict[str, Any]],
                      d4_rows: list[dict[str, Any]], dim: int) -> dict[str, Any]:
        Lrows = [r for r in primary_rows if str(r["estimand"]).startswith("L_")]
        Umap = {(r["task"], r["arch"], r["projection"]): r for r in primary_rows if r["estimand"] == "U"}
        supported_cells = []
        practical_cells = []
        for r in Lrows:
            if r["simultaneous_statistical_support"]:
                supported_cells.append({"task": r["task"], "arch": r["arch"], "projection": r["projection"]})
            if r["practical_both_flags"]:
                practical_cells.append({"task": r["task"], "arch": r["arch"], "projection": r["projection"]})
        arch_counts = {}
        for arch in INTERACTION_MODELS:
            sub = [r for r in Lrows if r["arch"] == arch]
            sup = [r for r in sub if r["simultaneous_statistical_support"]]
            arch_counts[arch] = {"cells": len(sub), "supported_cells": len(sup),
                                 "tasks_supported": sorted(set(r["task"] for r in sup)),
                                 "projections_supported": sorted(set(r["projection"] for r in sup))}
        task_counts = {}
        for task in TASKS:
            sub = [r for r in Lrows if r["task"] == task]
            sup = [r for r in sub if r["simultaneous_statistical_support"]]
            task_counts[task] = {"cells": len(sub), "supported_cells": len(sup),
                                 "practical_both_cells": sum(1 for r in sub if r["practical_both_flags"]),
                                 "architectures_supported": sorted(set(r["arch"] for r in sup)),
                                 "projections_supported": sorted(set(r["projection"] for r in sup))}
        proj_counts = {}
        for P in PROJECTIONS:
            sub = [r for r in Lrows if r["projection"] == P]
            sup = [r for r in sub if r["simultaneous_statistical_support"]]
            proj_counts[P] = {"cells": len(sub), "supported_cells": len(sup),
                              "tasks_supported": sorted(set(r["task"] for r in sup)),
                              "architectures_supported": sorted(set(r["arch"] for r in sup))}
        n_arch = sum(1 for v in arch_counts.values() if v["supported_cells"] > 0)
        n_task = sum(1 for v in task_counts.values() if v["supported_cells"] > 0)
        n_proj = sum(1 for v in proj_counts.values() if v["supported_cells"] > 0)
        arch_label = {3: "SURVIVES_IN_ALL_THREE_NEURAL_ARCHITECTURES",
                      2: "SURVIVES_IN_TWO_OF_THREE_NEURAL_ARCHITECTURES",
                      1: "SURVIVES_IN_ONE_NEURAL_ARCHITECTURE",
                      0: "NOT_SUPPORTED_IN_ANY_NEURAL_ARCHITECTURE"}[n_arch]
        task_label = ("SUPPORTED_IN_ALL_FOUR_DATASET_TASKS" if n_task == 4 else
                      "SUPPORTED_IN_MULTIPLE_DATASET_TASKS" if n_task >= 2 else
                      "SUPPORTED_IN_ONE_DATASET_TASK" if n_task == 1 else "NOT_SUPPORTED")
        proj_label = {4: "SURVIVES_ALL_FOUR_PROJECTIONS", 3: "MULTIPLE_PROJECTIONS", 2: "MULTIPLE_PROJECTIONS",
                      1: "ONE_PROJECTION", 0: "NOT_SUPPORTED"}[n_proj]
        g_counts = collections.Counter(r["decision"] for r in g_rows)
        d4_counts_by_pair = {}
        for P in ("D1", "D3"):
            sub = [r for r in d4_rows if r["projection_second"] == P]
            d4_counts_by_pair[P] = {"cells": len(sub),
                                    "practical_gap_reduction": sum(1 for r in sub if r["practical_gap_reduction"]),
                                    "practical_gap_increase": sum(1 for r in sub if r["practical_gap_increase"]),
                                    "inconclusive": sum(1 for r in sub if r["decision"] == "INCONCLUSIVE")}
        return {
            "dim": int(dim), "supported_cells": supported_cells, "practical_both_cells": practical_cells,
            "by_architecture": arch_counts, "by_task": task_counts, "by_projection": proj_counts,
            "n_architectures_with_support": n_arch, "architecture_survival_classification": arch_label,
            "n_tasks_with_support": n_task, "dataset_transfer_classification": task_label,
            "n_projections_with_support": n_proj, "projection_survival_classification": proj_label,
            "G_decision_counts": dict(g_counts),
            "G_positive_cells": [{"task": r["task"], "arch": r["arch"], "projection": r["projection"]}
                                 for r in g_rows if r["practical_positive_gap"]],
            "G_negative_cells": [{"task": r["task"], "arch": r["arch"], "projection": r["projection"]}
                                 for r in g_rows if r["practical_negative_gap"]],
            "D4_contrast_counts": d4_counts_by_pair,
            "D4_reduction_cells_vs_D1": [{"task": r["task"], "arch": r["arch"]} for r in d4_rows
                                         if r["projection_second"] == "D1" and r["practical_gap_reduction"]],
            "D4_reduction_cells_vs_D3": [{"task": r["task"], "arch": r["arch"]} for r in d4_rows
                                         if r["projection_second"] == "D3" and r["practical_gap_reduction"]],
        }
    classifications = {f"d{dim}": classify_rows(primary_rows_all[dim], g_rows_all[dim], d4_rows_all[dim], int(dim))
                       for dim in DIMS}

    # descriptive summaries
    reconstruction_rows = []
    for (task, dim, arch, cond), vals in sorted(reconstruction_lists.items()):
        reconstruction_rows.append({
            "task": task, "dim": int(dim), "arch": arch, "projection": cond,
            "n_fold_seed_cases": len(vals.get("rms", [])),
            "rms_mean": float(np.mean(vals["rms"])), "rms_sd": float(np.std(vals["rms"], ddof=1)),
            "max_abs_mean": float(np.mean(vals["max_abs"])), "relative_rms_mean": float(np.mean(vals["relative_rms"])),
        })
    cross_rows = []
    for (task, dim, arch, cond), vals in sorted(cross_lists.items()):
        row = {"task": task, "dim": int(dim), "arch": arch, "condition": cond,
               "n_fold_seed_cases": len(vals.get("crossed_minus_observed_nll", []))}
        for k, v in vals.items():
            row[f"{k}_mean"] = float(np.mean(v)); row[f"{k}_sd"] = float(np.std(v, ddof=1))
        cross_rows.append(row)
    cca_rows = []
    for task in TASKS:
        for dim in DIMS:
            sub = [x for x in modality_dependence if x["task"] == task and x["dim"] == int(dim)]
            cca_rows.append({"task": task, "dim": int(dim), "n_folds": len(sub),
                             "top_canonical_correlation_mean": float(np.mean([x["top_canonical_correlation"] for x in sub])),
                             "top_canonical_correlation_sd": float(np.std([x["top_canonical_correlation"] for x in sub], ddof=1)),
                             "mean_squared_canonical_correlation_mean": float(np.mean([x["mean_squared_canonical_correlation"] for x in sub])),
                             "mean_squared_canonical_correlation_sd": float(np.std([x["mean_squared_canonical_correlation"] for x in sub], ddof=1))})
    # historical A2S5 references
    a2s5 = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json")
    historical = []
    for r in a2s5.get("condition_model_metrics", []):
        if int(r.get("budget_pct", -1)) == 100 and r.get("variant") == "raw_centered_pca" and r.get("model") in ("A", "B", "C"):
            keep = {k: r.get(k) for k in ("task", "dim", "budget_pct", "variant", "model", "n_samples", "n_groups",
                                          "nll_mean_obs", "nll_mean_group", "accuracy", "balanced_accuracy", "brier",
                                          "ece_10bin", "auroc", "average_precision", "calibration_slope", "calibration_intercept")}
            keep["reference_note"] = "Frozen A2-S5 linear-logistic A/B/C reference at budget100 raw_centered_pca; deterministic per-fold selected classifiers (no neural initialization seeds); sign erratum applies to U prose only."
            historical.append(keep)

    # seed variation summary
    seed_summary = collections.defaultdict(list)
    for r in condition_metrics:
        if r.get("nll_mean_group_seed_sd") is not None:
            seed_summary[(r["arch"], r["condition"])].append(float(r["nll_mean_group_seed_sd"]))
    seed_variation = [{"arch": k[0], "condition": k[1], "cells": len(v),
                       "mean_seed_nll_group_sd": float(np.mean(v)), "max_seed_nll_group_sd": float(np.max(v))}
                      for k, v in sorted(seed_summary.items())]

    private = {
        "schema_version": "paper_a_a2s6b_statistical_results_private_v1",
        "date": "2026-12-23", "frozen_config_sha256": freeze["frozen_config_sha256"],
        "group_losses": private_group_losses, "group_vectors": private_group_vectors,
        "primary_rows_d32": primary_rows_all[32], "primary_rows_d8": primary_rows_all[8],
        "G_rows_d32": g_rows_all[32], "G_rows_d8": g_rows_all[8],
        "D4_rows_d32": d4_rows_all[32], "D4_rows_d8": d4_rows_all[8],
        "ADD_control_rows": add_control_rows,
        "classifications": classifications,
    }
    priv_dir = corr_stage / "a2s6b_v2"; priv_dir.mkdir(parents=True, exist_ok=True)
    priv_path = priv_dir / "statistical_results_v2_private.json"; c.write_json(priv_path, private)
    all_ok = bool(all_finite and g_identity_max <= 1e-12)
    public = {
        "schema_version": "paper_a_a2s6b_statistical_results_receipt_v1",
        "status": "A2S6B_STATISTICAL_RESULTS_COMPUTED" if all_ok else "A2S6B_STATISTICAL_RESULTS_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": freeze["frozen_config_sha256"],
        "protocol_freeze_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S6B_PROTOCOL_FREEZE_RECEIPT.json"),
        "training_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S6B_ARCHITECTURE_TRAINING_RECEIPT.json"),
        "projection_computation_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S6B_PROJECTION_COMPUTATION_RECEIPT.json"),
        "synthetic_controls_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S6B_SYNTHETIC_CONTROLS_RECEIPT.json"),
        "private_statistical_results_sha256": c.sha_file(priv_path),
        "condition_metrics": condition_metrics,
        "primary_family_rows_d32": primary_rows_all[32],
        "G_family_rows_d32": g_rows_all[32],
        "D4_gap_contrast_rows_d32": d4_rows_all[32],
        "sensitivity_d8": {"primary_rows": primary_rows_all[8], "G_rows": g_rows_all[8], "D4_contrast_rows": d4_rows_all[8],
                           "classification": classifications["d8"]},
        "ADD_control_rows": add_control_rows,
        "classifications": classifications,
        "primary_classification_d32": classifications["d32"],
        "G_identity_max_abs_error": g_identity_max,
        "projection_reconstruction_rows": reconstruction_rows,
        "cross_pair_support_rows": cross_rows,
        "training_modality_dependence_rows": cca_rows,
        "historical_A2S5_reference_rows": historical,
        "seed_variation_summary": seed_variation,
        "definitions": cfg["estimands_and_inference"],
        "all_checks": {"all_finite": all_finite, "G_equals_L_minus_U_max_abs_error": g_identity_max},
        "all_checks_passed": all_ok,
        "timing": {"analysis_wall_s": float(time.time() - t0)},
        "stop_boundary": cfg["stop_boundary"],
    }
    public["schema_version"] = "paper_a_a2s7cr_corrected_a2s6b_statistical_results_receipt_v2"
    public["correction_version"] = "a2s7cr_d4_v2"
    public["historical_receipt_sha256"] = c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S6B_STATISTICAL_RESULTS_RECEIPT.json")
    out = c.PUBLIC_RECEIPT_DIR / "A2S7CR_CORRECTED_A2S6B_STATISTICAL_RESULTS_RECEIPT.json"; c.write_json(out, public)
    print(json.dumps({"status": public["status"], "condition_rows": len(condition_metrics),
                      "primary_cells_d32_supported": len(classifications["d32"]["supported_cells"]),
                      "architecture_survival": classifications["d32"]["architecture_survival_classification"],
                      "dataset_transfer": classifications["d32"]["dataset_transfer_classification"],
                      "projection_survival": classifications["d32"]["projection_survival_classification"],
                      "G_counts": classifications["d32"]["G_decision_counts"],
                      "D4_contrast_counts": classifications["d32"]["D4_contrast_counts"],
                      "G_identity_max": g_identity_max, "receipt_sha256": c.sha_file(out)}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

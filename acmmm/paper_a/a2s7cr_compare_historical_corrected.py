"""Task 2: historical-versus-corrected D4 comparison, erratum tables and preservation checks."""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s7c_common as c7
from acmmm.paper_a import a2s7cr_common as r
from acmmm.paper_a import a2s7cr_core as core

A2S6B_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
A2S6B_DIMS = (32, 8)
A2S6B_ARCHS = ("ADD", "CONCAT", "LRTF", "MIF")
A2S7C_ARCHS = ("U1", "U2", "ADD", "CONCAT", "RES", "LRTF", "MIF")
A2S5_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
COMM_TASKS = ("comm_share", "comm_synergy")
COMM_SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
INIT_SEEDS = (42, 1042, 2042)
CONDS = ("FULL", "D1", "D2", "D3", "D4")


def arr_close(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b))


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    stage = r.stage()
    out_dir = stage / "task2_comparison_v1"; out_dir.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {"schema_version": "paper_a_a2s7cr_historical_vs_corrected_v1",
                               "status": "TASK2_COMPARISON_COMPUTED",
                               "starting_head": r.AUDIT_START_HEAD}

    # ---- selection config changes and logit differences ----
    sel_changes = {"a2s6b": Counter(), "a2s7c": Counter()}
    val_mse_diffs = {"a2s6b": [], "a2s7c": []}
    logit_diffs = {"a2s6b": [], "a2s7c": []}
    unchanged_counts = {"a2s6b": {"cases": 0, "unchanged_other_conditions": 0},
                        "a2s7c": {"cases": 0, "unchanged_other_conditions": 0}}
    missing = []
    all_keys6 = [f"{t}__d{d}__f{f}__s{se}__{a}" for t in A2S6B_TASKS for d in A2S6B_DIMS
                 for f in range(5) for a in A2S6B_ARCHS for se in INIT_SEEDS]
    all_keys7 = ([f"s5__{t}__f{f}__{a}__s{se}" for t in A2S5_TASKS for f in range(5)
                  for a in A2S7C_ARCHS for se in INIT_SEEDS] +
                 [f"cm__{t}__seed{gs}__{a}__s{se}" for gs in COMM_SEEDS for t in COMM_TASKS
                  for a in A2S7C_ARCHS for se in INIT_SEEDS])
    for key in all_keys6:
        hm = r.read_json(r.SOURCE_A2S6B_STAGE / "experiments_v1/projection_meta" / f"{key}__d4.json")
        cp_meta = stage / "a2s6b_v2/d4_meta_v2" / f"{key}__d4.json"
        if not cp_meta.is_file():
            missing.append(f"a2s6b:{key}"); continue
        cm = r.read_json(cp_meta)
        sel_changes["a2s6b"]["total"] += 1
        sel_changes["a2s6b"]["lr_changed"] += int(float(hm["selected_lr"]) != float(cm["selected_lr"]))
        sel_changes["a2s6b"]["wd_changed"] += int(float(hm["selected_weight_decay"]) != float(cm["selected_weight_decay"]))
        sel_changes["a2s6b"]["epochs_changed"] += int(int(hm["selected_epochs"]) != int(cm["selected_epochs"]))
        sel_changes["a2s6b"]["any_changed"] += int(
            float(hm["selected_lr"]) != float(cm["selected_lr"]) or
            float(hm["selected_weight_decay"]) != float(cm["selected_weight_decay"]) or
            int(hm["selected_epochs"]) != int(cm["selected_epochs"]))
        sel_changes["a2s6b"]["epochs_abs_diff_sum"] += abs(int(hm["selected_epochs"]) - int(cm["selected_epochs"]))
        val_mse_diffs["a2s6b"].append({"key": key,
                                       "hist": float(hm["mean_inner_val_mse"]),
                                       "corr": float(cm["mean_inner_val_mse"]),
                                       "diff": float(cm["mean_inner_val_mse"] - hm["mean_inner_val_mse"])})
        hp = r.SOURCE_A2S6B_STAGE / "experiments_v1/projection_cases" / f"{key}.npz"
        cp = stage / "a2s6b_v2/projection_cases_v2" / f"{key}.npz"
        if not cp.is_file():
            missing.append(f"a2s6b-case:{key}"); continue
        zh = np.load(hp, allow_pickle=False); zc = np.load(cp, allow_pickle=False)
        other_ok = all(arr_close(zh[c], zc[c]) for c in ("FULL", "D1", "D2", "D3", "coef_D3"))
        unchanged_counts["a2s6b"]["cases"] += 1
        unchanged_counts["a2s6b"]["unchanged_other_conditions"] += int(other_ok)
        d = np.abs(zh["D4"].astype(np.float64) - zc["D4"].astype(np.float64))
        logit_diffs["a2s6b"].append({"key": key, "max_abs": float(d.max()), "mean_abs": float(d.mean()),
                                     "row_changed_frac": float(np.mean(d.max(axis=1) > 1e-7))})
    for key in all_keys7:
        hm = r.read_json(r.SOURCE_A2S7C_STAGE / "projection_meta_v1" / f"{key}__d4.json")
        cm_path = stage / "a2s7c_v2/d4_meta_v2" / f"{key}__d4.json"
        if not cm_path.is_file():
            missing.append(f"a2s7c:{key}"); continue
        cm = r.read_json(cm_path)
        sel_changes["a2s7c"]["total"] += 1
        sel_changes["a2s7c"]["lr_changed"] += int(float(hm["selected_lr"]) != float(cm["selected_lr"]))
        sel_changes["a2s7c"]["wd_changed"] += int(float(hm["selected_weight_decay"]) != float(cm["selected_weight_decay"]))
        sel_changes["a2s7c"]["epochs_changed"] += int(int(hm["selected_epochs"]) != int(cm["selected_epochs"]))
        sel_changes["a2s7c"]["any_changed"] += int(
            float(hm["selected_lr"]) != float(cm["selected_lr"]) or
            float(hm["selected_weight_decay"]) != float(cm["selected_weight_decay"]) or
            int(hm["selected_epochs"]) != int(cm["selected_epochs"]))
        sel_changes["a2s7c"]["epochs_abs_diff_sum"] += abs(int(hm["selected_epochs"]) - int(cm["selected_epochs"]))
        val_mse_diffs["a2s7c"].append({"key": key,
                                       "hist": float(hm["mean_inner_val_mse"]),
                                       "corr": float(cm["mean_inner_val_mse"]),
                                       "diff": float(cm["mean_inner_val_mse"] - hm["mean_inner_val_mse"])})
        hp = r.SOURCE_A2S7C_STAGE / "experiments_v1/projection_cases" / f"{key}.npz"
        cp = stage / "a2s7c_v2/projection_cases_v2" / f"{key}.npz"
        if not cp.is_file():
            missing.append(f"a2s7c-case:{key}"); continue
        zh = np.load(hp, allow_pickle=False); zc = np.load(cp, allow_pickle=False)
        other_ok = all(arr_close(zh[c], zc[c]) for c in ("FULL", "D1", "D2", "D3"))
        unchanged_counts["a2s7c"]["cases"] += 1
        unchanged_counts["a2s7c"]["unchanged_other_conditions"] += int(other_ok)
        d = np.abs(zh["D4"].astype(np.float64) - zc["D4"].astype(np.float64))
        logit_diffs["a2s7c"].append({"key": key, "max_abs": float(d.max()), "mean_abs": float(d.mean()),
                                     "row_changed_frac": float(np.mean(d.max(axis=1) > 1e-7))})
    sel_summary = {}
    for part in ("a2s6b", "a2s7c"):
        c = sel_changes[part]
        vd = val_mse_diffs[part]
        ld = logit_diffs[part]
        sel_summary[part] = {
            "n_cases_expected": len(all_keys6) if part == "a2s6b" else len(all_keys7),
            "n_cases_compared": int(c["total"]),
            "lr_changed": int(c["lr_changed"]), "wd_changed": int(c["wd_changed"]),
            "epochs_changed": int(c["epochs_changed"]), "any_config_changed": int(c["any_changed"]),
            "epochs_abs_diff_sum": int(c["epochs_abs_diff_sum"]),
            "epochs_abs_diff_mean_over_changed": (float(c["epochs_abs_diff_sum"] / max(1, c["epochs_changed"]))),
            "mean_inner_val_mse_hist_mean": float(np.mean([x["hist"] for x in vd])) if vd else None,
            "mean_inner_val_mse_corr_mean": float(np.mean([x["corr"] for x in vd])) if vd else None,
            "mean_inner_val_mse_diff_mean": float(np.mean([x["diff"] for x in vd])) if vd else None,
            "max_abs_d4_logit_diff": float(max(x["max_abs"] for x in ld)) if ld else None,
            "mean_case_max_abs_d4_logit_diff": float(np.mean([x["max_abs"] for x in ld])) if ld else None,
            "median_case_max_abs_d4_logit_diff": float(np.median([x["max_abs"] for x in ld])) if ld else None,
            "n_cases_d4_logit_changed": int(sum(x["max_abs"] > 1e-6 for x in ld)),
            "unchanged_other_conditions": unchanged_counts[part],
            "missing": missing[:20], "n_missing": len(missing),
        }
    receipt["selection_and_logit_changes"] = sel_summary
    # by task/arch summary
    by_arch = {}
    for part, keys in (("a2s6b", all_keys6), ("a2s7c", all_keys7)):
        d = defaultdict(lambda: {"n": 0, "changed": 0, "max_logit": 0.0})
        ldmap = {x["key"]: x for x in logit_diffs[part]}
        for key in keys:
            if key not in ldmap:
                continue
            if part == "a2s6b":
                arch = key.split("__")[4]
            else:
                arch = key.split("__")[-2]
            d[arch]["n"] += 1
            d[arch]["changed"] += int(ldmap[key]["max_abs"] > 1e-6)
            d[arch]["max_logit"] = max(d[arch]["max_logit"], ldmap[key]["max_abs"])
        by_arch[part] = {k: dict(v) for k, v in d.items()}
    receipt["logit_changes_by_architecture"] = by_arch

    # ---- stats comparison A2-S7C ----
    hist7 = r.read_json(c7.PUBLIC_RECEIPT_DIR / "A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    corr7 = r.read_json(c7.PUBLIC_RECEIPT_DIR / "A2S7CR_CORRECTED_A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    hist6 = r.read_json(c7.PUBLIC_RECEIPT_DIR / "A2S6B_STATISTICAL_RESULTS_RECEIPT.json")
    corr6 = r.read_json(c7.PUBLIC_RECEIPT_DIR / "A2S7CR_CORRECTED_A2S6B_STATISTICAL_RESULTS_RECEIPT.json")

    def key_idx7(stats):
        return {(x["task"], x["arch"], x["projection"]): x for x in stats["cell_rows"]}
    h7 = key_idx7(hist7); c7i = key_idx7(corr7)
    changed_cells = []
    non_d4_diff = 0.0
    for k, h in h7.items():
        c = c7i[k]
        if k[2] != "D4":
            for field in ("L", "U", "G"):
                if h[field]["mean"] is not None and c[field]["mean"] is not None:
                    non_d4_diff = max(non_d4_diff, abs(float(h[field]["mean"]) - float(c[field]["mean"])))
        elif k[1] in ("CONCAT", "RES", "LRTF", "MIF"):
            changed_cells.append({
                "task": k[0], "arch": k[1],
                "L_hist": h["L"]["mean"], "L_corr": c["L"]["mean"],
                "L_ci_hist": h["L"].get("ci95_adjusted"), "L_ci_corr": c["L"].get("ci95_adjusted"),
                "U_hist": h["U"]["mean"], "U_corr": c["U"]["mean"],
                "G_hist": h["G"]["mean"], "G_corr": c["G"]["mean"],
                "G_ci_hist": h["G"].get("ci95_adjusted"), "G_ci_corr": c["G"].get("ci95_adjusted"),
                "cls_hist": h["classification"], "cls_corr": c["classification"],
                "Gcls_hist": h["G_classification"], "Gcls_corr": c["G_classification"],
            })
    # D4 contrast rows comparison
    def d4_map(stats):
        return {(x["task"], x["arch"], x["contrast"]): x for x in stats["d4_contrast_rows"]
                if x["inference_tier"].startswith("primary")}
    hd4 = d4_map(hist7); cd4 = d4_map(corr7)
    d4_changed = []
    for k in sorted(hd4):
        h = hd4[k]; c = cd4[k]
        if h["classification"] != c["classification"] or abs(h["delta_nll"]["mean"] - c["delta_nll"]["mean"]) > 1e-12:
            d4_changed.append({"task": k[0], "arch": k[1], "contrast": k[2],
                               "delta_mean_hist": h["delta_nll"]["mean"],
                               "delta_mean_corr": c["delta_nll"]["mean"],
                               "cls_hist": h["classification"], "cls_corr": c["classification"]})
    # metrics rows compare D4 and non-D4
    def metric_map(stats):
        return {(x["task"], x["arch"], x["condition"]): x for x in stats["metrics_rows"]}
    hm7 = metric_map(hist7); cm7 = metric_map(corr7)
    metric_changes = []
    non_d4_metric_diff = 0.0
    for k in sorted(hm7):
        h = hm7[k]; c = cm7[k]
        for field in ("nll_mean_obs", "accuracy", "balanced_accuracy", "brier", "ece_10bin"):
            hv = h.get(field); cv = c.get(field)
            if hv is not None and cv is not None and math.isfinite(float(hv)) and math.isfinite(float(cv)):
                if k[2] != "D4":
                    non_d4_metric_diff = max(non_d4_metric_diff, abs(float(hv) - float(cv)))
                elif abs(float(hv) - float(cv)) > 1e-12:
                    metric_changes.append({"task": k[0], "arch": k[1], "field": field,
                                           "hist": float(hv), "corr": float(cv)})
    # KL rows for D4
    def kl_map(stats):
        return {(x["task"], x["arch"], x["projection"]): x for x in stats["kl_decomposition_rows"]}
    hkl = kl_map(hist7); ckl = kl_map(corr7)
    kl_changes = []
    non_d4_kl_diff = 0.0
    for k in sorted(hkl):
        h = hkl[k]; c = ckl[k]
        if k[2] != "D4":
            for sub in ("KL_distortion", "teacher_error_alignment"):
                if h[sub]["mean"] is not None and c[sub]["mean"] is not None:
                    non_d4_kl_diff = max(non_d4_kl_diff, abs(float(h[sub]["mean"]) - float(c[sub]["mean"])))
        else:
            kl_changes.append({"task": k[0], "arch": k[1],
                               "KL_hist": h["KL_distortion"]["mean"], "KL_corr": c["KL_distortion"]["mean"],
                               "align_hist": h["teacher_error_alignment"]["mean"],
                               "align_corr": c["teacher_error_alignment"]["mean"]})
    # strata changes
    def strata_map(stats):
        return {(x["task"], x["arch"], x["projection"], x["stratum"]): x
                for x in stats["teacher_quality_strata_LG_rows"]}
    hs = strata_map(hist7); cs = strata_map(corr7)
    strata_changes = []
    for k in sorted(hs):
        if k[2] != "D4":
            continue
        h = hs[k]; c = cs[k]
        if (h["classification"] != c["classification"] or
                (h["L"]["mean"] is not None and abs(h["L"]["mean"] - c["L"]["mean"]) > 1e-12)):
            strata_changes.append({"task": k[0], "arch": k[1], "stratum": k[3],
                                   "L_hist": h["L"]["mean"], "L_corr": c["L"]["mean"],
                                   "G_hist": h["G"]["mean"], "G_corr": c["G"]["mean"],
                                   "cls_hist": h["classification"], "cls_corr": c["classification"]})
    receipt["a2s7c_stats_comparison"] = {
        "historical_global": {k: hist7["global"].get(k) for k in
                              ("primary_cells_total", "strict_simultaneous_disagreement_cells",
                               "practical_both_cells", "opposite_direction_cells",
                               "practical_positive_gap_cells", "practical_negative_gap_cells",
                               "D4_practical_gap_reduction_cells", "D4_practical_gap_increase_cells")},
        "corrected_global": {k: corr7["global"].get(k) for k in
                             ("primary_cells_total", "strict_simultaneous_disagreement_cells",
                              "practical_both_cells", "opposite_direction_cells",
                              "practical_positive_gap_cells", "practical_negative_gap_cells",
                              "D4_practical_gap_reduction_cells", "D4_practical_gap_increase_cells")},
        "non_D4_cell_mean_max_abs_change": non_d4_diff,
        "non_D4_metric_max_abs_change": non_d4_metric_diff,
        "non_D4_kl_max_abs_change": non_d4_kl_diff,
        "n_D4_cells_changed": len(changed_cells),
        "D4_cells": changed_cells,
        "n_D4_contrasts_changed": len(d4_changed),
        "D4_contrast_changes": d4_changed,
        "metric_changes_D4": metric_changes[:100],
        "KL_changes_D4": kl_changes,
        "strata_changes_D4": strata_changes,
        "teacher_quality_summary_unchanged": hist7["teacher_quality_summary"] == corr7["teacher_quality_summary"],
    }

    # ---- stats comparison A2-S6B ----
    def cmp6(hist, corr, dim):
        hrows = hist["primary_family_rows_d32"] if dim == 32 else hist["sensitivity_d8"]["primary_rows"]
        crows = corr["primary_family_rows_d32"] if dim == 32 else corr["sensitivity_d8"]["primary_rows"]
        hm = {(x["task"], x["arch"], x["projection"], x["estimand"]): x for x in hrows}
        cm = {(x["task"], x["arch"], x["projection"], x["estimand"]): x for x in crows}
        max_non = 0.0; d4rows = []
        for k, h in hm.items():
            c = cm[k]
            if k[2] != "D4":
                if h.get("mean") is not None and c.get("mean") is not None:
                    max_non = max(max_non, abs(float(h["mean"]) - float(c["mean"])))
            else:
                d4rows.append({"task": k[0], "arch": k[1], "estimand": k[3],
                               "mean_hist": h.get("mean"), "mean_corr": c.get("mean"),
                               "ci_hist": h.get("ci95_adjusted"), "ci_corr": c.get("ci95_adjusted"),
                               "support_hist": h.get("simultaneous_statistical_support"),
                               "support_corr": c.get("simultaneous_statistical_support"),
                               "practical_both_hist": h.get("practical_both_flags"),
                               "practical_both_corr": c.get("practical_both_flags")})
        hd = hist["D4_gap_contrast_rows_d32"] if dim == 32 else hist["sensitivity_d8"]["D4_contrast_rows"]
        cd = corr["D4_gap_contrast_rows_d32"] if dim == 32 else corr["sensitivity_d8"]["D4_contrast_rows"]
        hdm = {(x["task"], x["arch"], x["projection_second"]): x for x in hd}
        cdm = {(x["task"], x["arch"], x["projection_second"]): x for x in cd}
        d4c = []
        for k in sorted(hdm):
            h = hdm[k]; c = cdm[k]
            if h["decision"] != c["decision"] or abs(h["mean"] - c["mean"]) > 1e-12:
                d4c.append({"task": k[0], "arch": k[1], "projection_second": k[2],
                            "mean_hist": h["mean"], "mean_corr": c["mean"],
                            "decision_hist": h["decision"], "decision_corr": c["decision"],
                            "ci_hist": h["ci95_adjusted"], "ci_corr": c["ci95_adjusted"]})
        # metrics rows
        hmtr = {(x["task"], x["arch"], x["condition"]): x for x in hist["condition_metrics"]}
        cmtr = {(x["task"], x["arch"], x["condition"]): x for x in corr["condition_metrics"]}
        metric_diff_non = 0.0; metric_diff_d4 = []
        for k, h in hmtr.items():
            c = cmtr[k]
            for field in ("nll_mean_obs", "accuracy", "balanced_accuracy"):
                if h.get(field) is not None and c.get(field) is not None:
                    dif = abs(float(h[field]) - float(c[field]))
                    if k[2] == "D4":
                        if dif > 1e-12:
                            metric_diff_d4.append({"task": k[0], "arch": k[1], "field": field,
                                                   "hist": h[field], "corr": c[field]})
                    else:
                        metric_diff_non = max(metric_diff_non, dif)
        return {"dim": dim, "non_D4_primary_max_abs_change": max_non,
                "non_D4_metric_max_abs_change": metric_diff_non,
                "D4_primary_rows": d4rows,
                "D4_contrast_changed": d4c,
                "D4_metric_changes": metric_diff_d4[:100]}
    receipt["a2s6b_stats_comparison"] = {
        "d32": cmp6(hist6, corr6, 32), "d8": cmp6(hist6, corr6, 8),
        "historical_D4_contrast_classification_d32": hist6["classifications"]["d32"]["D4_contrast_counts"],
        "corrected_D4_contrast_classification_d32": corr6["classifications"]["d32"]["D4_contrast_counts"],
        "historical_D4_contrast_classification_d8": hist6["classifications"]["d8"]["D4_contrast_counts"],
        "corrected_D4_contrast_classification_d8": corr6["classifications"]["d8"]["D4_contrast_counts"],
        "historical_classification_d32": hist6["projections"] if "projections" in hist6 else None,
    }
    receipt["preservation_other_conditions"] = unchanged_counts

    # ---- markdown aggregate tables ----
    lines = []
    lines.append("# A2-S7C-R Historical vs Corrected D4 Aggregate Tables\n")
    lines.append("All values are development-only exploratory estimates. Corrected D4 uses frozen outer teachers "
                 "evaluated on the outer-fold preprocessing coordinate system of the same inner source observations/pairs; "
                 "all other conditions, teachers, grids, splits, seeds, budgets, estimands and multiplicity families are unchanged.\n")
    lines.append("## 1. D4 selection/refit changes and D4 logit changes\n")
    lines.append("| Part | Cases | LR changed | WD changed | Epochs changed | Any config changed | Mean inner-val MSE hist | Mean inner-val MSE corr | Max abs D4 logit diff | Cases with logit change | FULL/D1/D2/D3 unchanged |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for part in ("a2s6b", "a2s7c"):
        s = sel_summary[part]
        lines.append(f"| {part} | {s['n_cases_compared']} | {s['lr_changed']} | {s['wd_changed']} | "
                     f"{s['epochs_changed']} | {s['any_config_changed']} | {s['mean_inner_val_mse_hist_mean']:.6f} | "
                     f"{s['mean_inner_val_mse_corr_mean']:.6f} | {s['max_abs_d4_logit_diff']:.6g} | "
                     f"{s['n_cases_d4_logit_changed']} | {s['unchanged_other_conditions']['unchanged_other_conditions']}/"
                     f"{s['unchanged_other_conditions']['cases']} |")
    lines.append("\n## 2. A2-S7C primary cell global counts (historical vs corrected D4)\n")
    lines.append("| Metric | Historical | Corrected |")
    lines.append("|---|---:|---:|")
    for k in ("strict_simultaneous_disagreement_cells", "practical_both_cells", "opposite_direction_cells",
              "practical_positive_gap_cells", "practical_negative_gap_cells",
              "D4_practical_gap_reduction_cells", "D4_practical_gap_increase_cells"):
        lines.append(f"| {k} | {hist7['global'].get(k)} | {corr7['global'].get(k)} |")
    lines.append("\n## 3. A2-S7C D4 primary cells (historical vs corrected)\n")
    lines.append("| Task | Arch | L hist | L corr | G hist | G corr | G class hist | G class corr | L/U class hist | L/U class corr |")
    lines.append("|---|---|---:|---:|---:|---:|---|---|---|---|")
    for x in changed_cells:
        lines.append(f"| {x['task']} | {x['arch']} | {x['L_hist']:.5f} | {x['L_corr']:.5f} | "
                     f"{x['G_hist']:.5f} | {x['G_corr']:.5f} | {x['Gcls_hist']} | {x['Gcls_corr']} | "
                     f"{x['cls_hist']['strict_simultaneous_disagreement_supported']}/{x['cls_hist']['practical_both_supported']} | "
                     f"{x['cls_corr']['strict_simultaneous_disagreement_supported']}/{x['cls_corr']['practical_both_supported']} |")
    lines.append("\n## 4. A2-S7C D4 contrast rows changed\n")
    lines.append("| Task | Arch | Contrast | Delta NLL hist | Delta NLL corr | Decision hist | Decision corr |")
    lines.append("|---|---|---|---:|---:|---|---|")
    for x in d4_changed:
        lines.append(f"| {x['task']} | {x['arch']} | {x['contrast']} | {x['delta_mean_hist']:.5f} | "
                     f"{x['delta_mean_corr']:.5f} | {x['cls_hist']} | {x['cls_corr']} |")
    lines.append("\n## 5. A2-S6B D4 contrast classification counts\n")
    lines.append("| Dimension | Historical | Corrected |")
    lines.append("|---|---|---|")
    lines.append(f"| d32 | {receipt['a2s6b_stats_comparison']['historical_D4_contrast_classification_d32']} | "
                 f"{receipt['a2s6b_stats_comparison']['corrected_D4_contrast_classification_d32']} |")
    lines.append(f"| d8 | {receipt['a2s6b_stats_comparison']['historical_D4_contrast_classification_d8']} | "
                 f"{receipt['a2s6b_stats_comparison']['corrected_D4_contrast_classification_d8']} |")
    lines.append("\n### A2-S6B d32 D4 contrast changes\n")
    lines.append("| Task | Arch | P | Delta hist | Delta corr | Decision hist | Decision corr |")
    lines.append("|---|---|---|---:|---:|---|---|")
    for x in receipt["a2s6b_stats_comparison"]["d32"]["D4_contrast_changed"]:
        lines.append(f"| {x['task']} | {x['arch']} | {x['projection_second']} | {x['mean_hist']:.5f} | "
                     f"{x['mean_corr']:.5f} | {x['decision_hist']} | {x['decision_corr']} |")
    lines.append("\n### A2-S6B d8 D4 contrast changes\n")
    lines.append("| Task | Arch | P | Delta hist | Delta corr | Decision hist | Decision corr |")
    lines.append("|---|---|---|---:|---:|---|---|")
    for x in receipt["a2s6b_stats_comparison"]["d8"]["D4_contrast_changed"]:
        lines.append(f"| {x['task']} | {x['arch']} | {x['projection_second']} | {x['mean_hist']:.5f} | "
                     f"{x['mean_corr']:.5f} | {x['decision_hist']} | {x['decision_corr']} |")
    md_path = r.WORKTREE / "acmmm/paper_a/A2S7CR_HISTORICAL_VS_CORRECTED_TABLES.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    receipt["aggregate_tables_sha256"] = r.sha_file(md_path)
    priv = out_dir / "historical_vs_corrected.json"
    r.write_json(priv, receipt)
    pub = r.PUBLIC_RECEIPT_DIR / "A2S7CR_HISTORICAL_VS_CORRECTED_RECEIPT.json"
    pub_out = dict(receipt); pub_out["private_summary_sha256"] = r.sha_file(priv)
    r.write_json(pub, pub_out)
    print(json.dumps({"status": receipt["status"],
                      "selection_summary": sel_summary,
                      "a2s7c_global_hist": receipt["a2s7c_stats_comparison"]["historical_global"],
                      "a2s7c_global_corr": receipt["a2s7c_stats_comparison"]["corrected_global"],
                      "n_D4_cells_changed": len(changed_cells),
                      "n_D4_contrasts_changed": len(d4_changed),
                      "a2s6b_d4_contrast_counts": [receipt["a2s6b_stats_comparison"]["historical_D4_contrast_classification_d32"],
                                                    receipt["a2s6b_stats_comparison"]["corrected_D4_contrast_classification_d32"],
                                                    receipt["a2s6b_stats_comparison"]["historical_D4_contrast_classification_d8"],
                                                    receipt["a2s6b_stats_comparison"]["corrected_D4_contrast_classification_d8"]],
                      "receipt_sha256": r.sha_file(pub),
                      "wall_s": float(time.time() - t0)}, indent=2))


if __name__ == "__main__":
    main()

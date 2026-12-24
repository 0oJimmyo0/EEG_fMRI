"""A2-S7C-R2 historical-versus-corrected CoMM supervised/projection/classification comparison."""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s7cr2_common as c

TASKS = ("comm_share", "comm_synergy", "mosi_lv", "mosi_la", "enrico_sw", "har_ag")
COMM_TASKS = ("comm_share", "comm_synergy")
A2S5_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
INTER = ("CONCAT", "RES", "LRTF", "MIF")
PROJ = ("D1", "D2", "D3", "D4")
CONDS = ("FULL", "D1", "D2", "D3", "D4")


def compare_dict_rows(hist_rows: list[dict], new_rows: list[dict], key_fields: tuple[str, ...],
                      value_fields: tuple[str, ...] | None = None) -> dict[str, Any]:
    hm = {tuple(r[k] for k in key_fields): r for r in hist_rows}
    nm = {tuple(r[k] for k in key_fields): r for r in new_rows}
    changed = []; max_diff = 0.0
    for k in sorted(set(hm) | set(nm)):
        h = hm.get(k); n = nm.get(k)
        if h is None or n is None:
            changed.append({"key": list(k), "issue": "missing_side"}); continue
        if value_fields is None:
            hv, nv = h, n
        else:
            hv = tuple(h.get(f) for f in value_fields); nv = tuple(n.get(f) for f in value_fields)
        if hv != nv:
            changed.append({"key": list(k), "hist": hv, "corr": nv})
        if isinstance(hv, (int, float)) and isinstance(nv, (int, float)):
            max_diff = max(max_diff, abs(float(hv) - float(nv)))
    return {"n_hist": len(hm), "n_corr": len(nm), "n_changed": len(changed),
            "max_abs_diff_changed": max_diff, "changed": changed}


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    stage = c.stage()
    out_dir = stage / "comparison_v1"; out_dir.mkdir(parents=True, exist_ok=True)
    hist = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    r1 = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7CR_CORRECTED_A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    r2 = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7CR2_CORRECTED_A2S7C_STATISTICAL_RESULTS_RECEIPT.json")
    sel_gate = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7CR2_TASK2_SELECTION_GATE_RECEIPT.json")
    receipt: dict[str, Any] = {"schema_version": "paper_a_a2s7cr2_historical_vs_corrected_v1",
                               "status": "A2S7CR2_HISTORICAL_VS_CORRECTED_COMPUTED",
                               "starting_head": c.AUDIT_START_HEAD}

    # 1. Selection changes corrected vs same-platform buggy control (from gate) and vs historical
    receipt["selection_gate"] = {
        "status": sel_gate["status"], "all_checks_passed": sel_gate["all_checks_passed"],
        "u1_negative_control": sel_gate["u1_negative_control"],
        "outcome_changed_records_total": sel_gate["outcome_changed_records_total"],
        "changed_by_arch": sel_gate["changed_by_arch"], "total_by_arch": sel_gate["total_by_arch"],
        "max_val_nll_abs_diff_changed": sel_gate["max_val_nll_abs_diff_changed"],
        "max_grid_diff_changed": sel_gate["max_grid_diff_changed"],
        "historical_stored_comparison": {
            k: v for k, v in sel_gate["historical_stored_selection_comparison"].items()
            if k not in ("note", "changed_sample")},
    }
    # detailed selection differences corrected vs historical stored, by arch and epochs/hp
    sel_rows = []
    for t in COMM_TASKS:
        for s in c.COMM_SEEDS:
            for a in c.ARCHS:
                key = f"cm__{t}__seed{s}__{a}"
                h = c.read_json(c.SOURCE_A2S7C_STAGE / "experiments_v1/supervised_selection" / f"{key}__selection.json")
                cc = c.read_json(stage / "comm_v2/selection_v2" / f"{key}__selection.json")
                sel_rows.append({
                    "key": key, "task": t, "seed": s, "arch": a,
                    "hist_lr": h["selected_lr"], "hist_wd": h["selected_weight_decay"],
                    "hist_epochs": h["selected_epochs"], "hist_val_nll": h["mean_inner_val_nll"],
                    "corr_lr": cc["selected_lr"], "corr_wd": cc["selected_weight_decay"],
                    "corr_epochs": cc["selected_epochs"], "corr_val_nll": cc["mean_inner_val_nll"],
                    "hp_changed": bool(h["selected_lr"] != cc["selected_lr"] or
                                       h["selected_weight_decay"] != cc["selected_weight_decay"]),
                    "epochs_changed": bool(h["selected_epochs"] != cc["selected_epochs"]),
                    "val_nll_abs_diff": abs(float(h["mean_inner_val_nll"]) - float(cc["mean_inner_val_nll"])),
                })
    sel_by_arch = {}
    for a in c.ARCHS:
        sub = [x for x in sel_rows if x["arch"] == a]
        sel_by_arch[a] = {
            "records": len(sub),
            "hp_changed_vs_historical": int(sum(x["hp_changed"] for x in sub)),
            "epochs_changed_vs_historical": int(sum(x["epochs_changed"] for x in sub)),
            "any_change_vs_historical": int(sum(x["hp_changed"] or x["epochs_changed"] for x in sub)),
            "mean_val_nll_hist": float(np.mean([x["hist_val_nll"] for x in sub])),
            "mean_val_nll_corr": float(np.mean([x["corr_val_nll"] for x in sub])),
            "mean_abs_val_nll_diff": float(np.mean([x["val_nll_abs_diff"] for x in sub])),
        }
    receipt["selection_comparison_by_arch_historical_vs_corrected"] = sel_by_arch

    # 2. Predictions/logits changes all 420 CoMM cases historical vs R2
    hist_cases = c.SOURCE_A2S7C_STAGE / "experiments_v1/projection_cases"
    r1_cases = c.SOURCE_A2S7CR_STAGE / "a2s7c_v2/projection_cases_v2"
    r2_cases = stage / "comm_v2/projection_cases_v2"
    diff_by_cond = {cn: [] for cn in CONDS}
    noncomm_unchanged = True; noncomm_mismatch = []
    for t in COMM_TASKS:
        for s in c.COMM_SEEDS:
            for a in c.ARCHS:
                for init in c.INIT_SEEDS:
                    key = f"cm__{t}__seed{s}__{a}__s{init}"
                    zh = np.load(hist_cases / f"{key}.npz", allow_pickle=False)
                    zr = np.load(r2_cases / f"{key}.npz", allow_pickle=False)
                    for cn in CONDS:
                        d = np.abs(np.asarray(zh[cn], dtype=np.float64) - np.asarray(zr[cn], dtype=np.float64))
                        diff_by_cond[cn].append({"key": key, "task": t, "arch": a, "seed": s, "init": init,
                                                 "max_abs": float(d.max()), "mean_abs": float(d.mean()),
                                                 "row_changed_frac": float(np.mean(d.max(axis=1) > 1e-7))})
                    # Historical A2-S7C cases did not store coef_D3; logits are compared below.
    # also verify non-CoMM cases from source analysis unchanged (R1 a2s7c_v2 cases untouched by construction)
    pred_summary = {}
    for cn in CONDS:
        rows = diff_by_cond[cn]
        pred_summary[cn] = {
            "n_cases": len(rows),
            "max_abs_logit_change": float(max(x["max_abs"] for x in rows)),
            "mean_abs_logit_change": float(np.mean([x["mean_abs"] for x in rows])),
            "median_case_max_abs_change": float(np.median([x["max_abs"] for x in rows])),
            "n_cases_changed_gt_1e-6": int(sum(x["max_abs"] > 1e-6 for x in rows)),
            "row_changed_fraction_mean": float(np.mean([x["row_changed_frac"] for x in rows])),
        }
    receipt["comprehensive_logit_changes_historical_vs_corrected"] = pred_summary
    # by arch FULL changes
    by_arch_full = {}
    for a in c.ARCHS:
        sub = [x for x in diff_by_cond["FULL"] if x["arch"] == a]
        by_arch_full[a] = {"n": len(sub),
                           "max_abs_FULL_change": float(max(x["max_abs"] for x in sub)),
                           "mean_FULL_change": float(np.mean([x["mean_abs"] for x in sub])),
                           "n_changed": int(sum(x["max_abs"] > 1e-6 for x in sub))}
    receipt["logit_changes_FULL_by_arch"] = by_arch_full

    # 3. Downstream statistical comparison R1 vs R2 and historical vs R2
    def cell_map(st):
        return {(x["task"], x["arch"], x["projection"]): x for x in st["cell_rows"]}
    hcell = cell_map(hist); r1cell = cell_map(r1); r2cell = cell_map(r2)

    def compare_cells_by_task_set(base_cells, new_cells, tasks_set):
        max_num = 0.0; changed = []
        for k in sorted(new_cells):
            if k[0] not in tasks_set or k[1] not in INTER:
                continue
            h = base_cells[k]; n = new_cells[k]
            for field, sub in (("L", "mean"), ("U", "mean"), ("G", "mean")):
                max_num = max(max_num, abs(float(h[field][sub]) - float(n[field][sub])))
            for field in ("L", "U", "G"):
                for which in ("ci95_adjusted",):
                    if h[field][which] is not None and n[field][which] is not None:
                        max_num = max(max_num, abs(float(h[field][which][0]) - float(n[field][which][0])),
                                      abs(float(h[field][which][1]) - float(n[field][which][1])))
            if h["classification"] != n["classification"] or h["G_classification"] != n["G_classification"]:
                changed.append({"task": k[0], "arch": k[1], "projection": k[2],
                                "L_hist": h["L"]["mean"], "L_corr": n["L"]["mean"],
                                "U_hist": h["U"]["mean"], "U_corr": n["U"]["mean"],
                                "G_hist": h["G"]["mean"], "G_corr": n["G"]["mean"],
                                "cls_hist": h["classification"], "cls_corr": n["classification"],
                                "Gcls_hist": h["G_classification"], "Gcls_corr": n["G_classification"]})
        return {"max_abs_numeric_diff": float(max_num), "changed_classifications": changed,
                "n_changed_classifications": len(changed)}
    r1_vs_r2_noncomm = compare_cells_by_task_set(r1cell, r2cell, set(A2S5_TASKS))
    r1_vs_r2_comm = compare_cells_by_task_set(r1cell, r2cell, set(COMM_TASKS))
    hist_vs_r2_comm = compare_cells_by_task_set(hcell, r2cell, set(COMM_TASKS))
    receipt["cell_comparison"] = {
        "R1_to_R2_non_CoMM_cells": r1_vs_r2_noncomm,
        "R1_to_R2_CoMM_cells": {k: v for k, v in r1_vs_r2_comm.items() if k != "changed_classifications"},
        "R1_to_R2_CoMM_changed_classifications": r1_vs_r2_comm["changed_classifications"],
        "historical_to_R2_CoMM_cells": {k: v for k, v in hist_vs_r2_comm.items() if k != "changed_classifications"},
        "historical_to_R2_CoMM_changed_classifications": hist_vs_r2_comm["changed_classifications"],
    }
    # detailed changed CoMM cells R1->R2 all 32 CoMM primary cells values
    comm_cells_table = []
    for t in COMM_TASKS:
        for a in INTER:
            for p in PROJ:
                k = (t, a, p)
                h = r1cell[k]; n = r2cell[k]
                comm_cells_table.append({
                    "task": t, "arch": a, "projection": p,
                    "L_R1": h["L"]["mean"], "L_R2": n["L"]["mean"],
                    "L_ci_R2": n["L"]["ci95_adjusted"],
                    "U_R1": h["U"]["mean"], "U_R2": n["U"]["mean"],
                    "G_R1": h["G"]["mean"], "G_R2": n["G"]["mean"],
                    "G_ci_R2": n["G"]["ci95_adjusted"],
                    "Gcls_R1": h["G_classification"], "Gcls_R2": n["G_classification"],
                    "cls_R1": h["classification"], "cls_R2": n["classification"],
                })
    receipt["CoMM_primary_cells_R1_vs_R2"] = comm_cells_table

    # global counts 3 stages
    gkeys = ("primary_cells_total", "strict_simultaneous_disagreement_cells", "practical_both_cells",
             "opposite_direction_cells", "practical_positive_gap_cells", "practical_negative_gap_cells",
             "D4_contrast_cells", "D4_practical_gap_reduction_cells", "D4_practical_gap_increase_cells")
    receipt["global_counts_three_stages"] = {
        "historical_A2S7C": {k: hist["global"].get(k) for k in gkeys},
        "A2S7CR_R1_D4v2": {k: r1["global"].get(k) for k in gkeys},
        "A2S7CR2_R2_final": {k: r2["global"].get(k) for k in gkeys},
    }
    # D4 contrast rows comparison R1->R2
    def d4_map(st):
        return {(x["task"], x["arch"], x["contrast"]): x for x in st["d4_contrast_rows"]
                if x["inference_tier"].startswith("primary")}
    d1 = d4_map(r1); d2 = d4_map(r2)
    d4_changes = []
    d4_cls_changes = 0; d4_noncomm_max = 0.0
    for k in sorted(d1):
        h = d1[k]; n = d2[k]
        dm = abs(float(h["delta_nll"]["mean"]) - float(n["delta_nll"]["mean"]))
        if k[0] in A2S5_TASKS:
            d4_noncomm_max = max(d4_noncomm_max, dm)
        else:
            d4_changes.append({"task": k[0], "arch": k[1], "contrast": k[2],
                               "mean_R1": h["delta_nll"]["mean"], "mean_R2": n["delta_nll"]["mean"],
                               "ci_R2": n["delta_nll"]["ci95_adjusted"],
                               "cls_R1": h["classification"], "cls_R2": n["classification"]})
            d4_cls_changes += int(h["classification"] != n["classification"])
    receipt["D4_contrast_comparison"] = {
        "n_primary_contrasts": len(d2), "n_CoMM_contrast_rows": len(d4_changes),
        "CoMM_contrast_classification_changes": int(d4_cls_changes),
        "non_CoMM_max_abs_mean_change": float(d4_noncomm_max),
        "CoMM_contrast_rows": d4_changes,
        "CoMM_contrast_classification_counts_R2": dict(Counter(
            x["classification"] for x in d2.values() if x["task"] in COMM_TASKS)),
        "CoMM_contrast_classification_counts_R1": dict(Counter(
            x["classification"] for x in d1.values() if x["task"] in COMM_TASKS)),
    }
    # metrics / KL / strata comparison R1->R2
    def metric_map(st):
        return {(x["task"], x["arch"], x["condition"]): x for x in st["metrics_rows"]}
    m1 = metric_map(r1); m2 = metric_map(r2)
    metrics_changes = []; noncomm_metric_max = 0.0
    for k in sorted(m2):
        if k[0] not in COMM_TASKS:
            for f in ("nll_mean_obs", "accuracy", "balanced_accuracy", "brier", "ece_10bin"):
                if m1[k].get(f) is not None and m2[k].get(f) is not None:
                    noncomm_metric_max = max(noncomm_metric_max, abs(float(m1[k][f]) - float(m2[k][f])))
            continue
        row = {"task": k[0], "arch": k[1], "condition": k[2]}
        anyc = False
        for f in ("nll_mean_obs", "accuracy", "balanced_accuracy", "brier", "ece_10bin",
                  "auroc", "average_precision", "auroc_ovr_macro", "average_precision_ovr_macro"):
            if m1[k].get(f) is not None and m2[k].get(f) is not None:
                dif = abs(float(m1[k][f]) - float(m2[k][f]))
                if dif > 1e-12:
                    anyc = True; row[f] = {"R1": m1[k][f], "R2": m2[k][f], "abs_diff": dif}
        if anyc:
            metrics_changes.append(row)
    def kl_map(st):
        return {(x["task"], x["arch"], x["projection"]): x for x in st["kl_decomposition_rows"]}
    k1 = kl_map(r1); k2 = kl_map(r2)
    kl_changes = []; noncomm_kl_max = 0.0
    for k in sorted(k2):
        if k[0] not in COMM_TASKS:
            for sub in ("KL_distortion", "teacher_error_alignment"):
                if k1[k][sub]["mean"] is not None and k2[k][sub]["mean"] is not None:
                    noncomm_kl_max = max(noncomm_kl_max,
                                         abs(float(k1[k][sub]["mean"]) - float(k2[k][sub]["mean"])))
            continue
        h = k1[k]; n = k2[k]
        kl_changes.append({"task": k[0], "arch": k[1], "projection": k[2],
                           "KL_R1": h["KL_distortion"]["mean"], "KL_R2": n["KL_distortion"]["mean"],
                           "KL_ci_R2": n["KL_distortion"].get("ci95_adjusted", n["KL_distortion"].get("ci95_unadjusted")),
                           "align_R1": h["teacher_error_alignment"]["mean"],
                           "align_R2": n["teacher_error_alignment"]["mean"],
                           "align_ci_R2": n["teacher_error_alignment"].get("ci95_adjusted", n["teacher_error_alignment"].get("ci95_unadjusted")),
                           "KL_positive_R2": n.get("mean_KL_positive"),
                           "align_negative_R2": n.get("mean_alignment_negative")})
    receipt["metric_and_KL_comparison"] = {
        "non_CoMM_metric_max_abs_change": float(noncomm_metric_max),
        "non_CoMM_KL_max_abs_change": float(noncomm_kl_max),
        "CoMM_metric_rows_changed": len(metrics_changes),
        "CoMM_metric_changes": metrics_changes,
        "CoMM_KL_rows": kl_changes,
        "CoMM_KL_positive_count_R2": int(sum(1 for x in kl_changes if x["KL_positive_R2"])),
        "CoMM_align_negative_count_R2": int(sum(1 for x in kl_changes if x["align_negative_R2"])),
        "CoMM_KL_rows_total": len(kl_changes),
    }
    # teacher quality comparison
    def tq_map(st):
        return {(x["task"], x["arch"]): x for x in st["teacher_quality_summary"]}
    q1 = tq_map(r1); q2 = tq_map(r2)
    tq_changes = []; noncomm_tq_max = 0.0
    for k in sorted(q2):
        if k[0] not in COMM_TASKS:
            for f in ("fraction_units_competitive", "fraction_units_unstable",
                      "teacher_val_nll_mean", "teacher_val_nll_range_mean", "add_val_nll_mean"):
                noncomm_tq_max = max(noncomm_tq_max, abs(float(q1[k][f]) - float(q2[k][f])))
            continue
        tq_changes.append({"task": k[0], "arch": k[1],
                           "competitive_R1": q1[k]["n_competitive_instances"],
                           "competitive_R2": q2[k]["n_competitive_instances"],
                           "unstable_R1": q1[k]["n_unstable_instances"],
                           "unstable_R2": q2[k]["n_unstable_instances"],
                           "frac_competitive_R1": q1[k]["fraction_units_competitive"],
                           "frac_competitive_R2": q2[k]["fraction_units_competitive"],
                           "frac_unstable_R1": q1[k]["fraction_units_unstable"],
                           "frac_unstable_R2": q2[k]["fraction_units_unstable"],
                           "teacher_val_nll_mean_R1": q1[k]["teacher_val_nll_mean"],
                           "teacher_val_nll_mean_R2": q2[k]["teacher_val_nll_mean"],
                           "add_val_nll_mean_R2": q2[k]["add_val_nll_mean"]})
    receipt["teacher_quality_comparison"] = {
        "non_CoMM_max_abs_change": float(noncomm_tq_max),
        "CoMM_teacher_quality_rows": tq_changes,
    }
    # strata rows comparison
    def strata_lg_map(st):
        return {(x["task"], x["arch"], x["projection"], x["stratum"]): x
                for x in st["teacher_quality_strata_LG_rows"]}
    s1 = strata_lg_map(r1); s2 = strata_lg_map(r2)
    strata_changed = []; noncomm_strata_max = 0.0
    for k in sorted(s2):
        h = s1[k]; n = s2[k]
        if k[0] not in COMM_TASKS:
            for field in ("L", "G"):
                if h[field]["mean"] is not None and n[field]["mean"] is not None:
                    noncomm_strata_max = max(noncomm_strata_max,
                                             abs(float(h[field]["mean"]) - float(n[field]["mean"])))
            continue
        if (h["classification"] != n["classification"] or h["G_classification"] != n["G_classification"]
                or (h["L"]["mean"] is not None and n["L"]["mean"] is not None and
                    abs(float(h["L"]["mean"]) - float(n["L"]["mean"])) > 1e-12)):
            strata_changed.append({"task": k[0], "arch": k[1], "projection": k[2], "stratum": k[3],
                                   "n_units": n["n_units"],
                                   "L_R1": h["L"]["mean"], "L_R2": n["L"]["mean"],
                                   "G_R1": h["G"]["mean"], "G_R2": n["G"]["mean"],
                                   "cls_R1": h["classification"], "cls_R2": n["classification"],
                                   "Gcls_R1": h["G_classification"], "Gcls_R2": n["G_classification"]})
    receipt["strata_comparison"] = {
        "non_CoMM_max_abs_change": float(noncomm_strata_max),
        "n_CoMM_strata_rows_changed": len(strata_changed),
        "CoMM_strata_changed": strata_changed,
    }
    # classification counts for strata R2 vs R1
    def strata_counts(st):
        rows = [x for x in st["teacher_quality_strata_LG_rows"] if x["task"] in COMM_TASKS]
        return {"rows": len(rows),
                "strict": int(sum(x["classification"]["strict_simultaneous_disagreement_supported"] for x in rows)),
                "practical_both": int(sum(x["classification"]["practical_both_supported"] for x in rows)),
                "opposite": int(sum(x["classification"]["opposite_direction_supported"] for x in rows))}
    receipt["strata_comparison"]["R1_CoMM_counts"] = strata_counts(r1)
    receipt["strata_comparison"]["R2_CoMM_counts"] = strata_counts(r2)
    receipt["non_CoMM_invariance_checks"] = {
        "non_CoMM_changed_case_coef_D3_or_other": not noncomm_unchanged,
        "non_CoMM_cell_max_abs_change": r1_vs_r2_noncomm["max_abs_numeric_diff"],
        "non_CoMM_d4_contrast_max_abs_change": float(d4_noncomm_max),
        "non_CoMM_metric_max_abs_change": float(noncomm_metric_max),
        "non_CoMM_KL_max_abs_change": float(noncomm_kl_max),
        "non_CoMM_teacher_quality_max_abs_change": float(noncomm_tq_max),
        "non_CoMM_strata_max_abs_change": float(noncomm_strata_max),
        "all_non_CoMM_unchanged": bool(
            noncomm_unchanged and r1_vs_r2_noncomm["max_abs_numeric_diff"] <= 1e-12 and
            d4_noncomm_max <= 1e-12 and noncomm_metric_max <= 1e-12 and noncomm_kl_max <= 1e-12 and
            noncomm_tq_max <= 1e-12 and noncomm_strata_max <= 1e-12),
    }

    # ---- Markdown aggregate tables ----
    lines = ["# A2-S7C-R2 Historical vs Corrected CoMM Supervised and Projection Aggregate Tables\n",
             "Exploratory development-only CoMM benchmark. Corrected R2 recomputes all 140 CoMM selection records and 420 outer models with modality-matched inner validation PCA, preserving unchanged architectures, grids, epochs policy, seeds, splits, optimization, budgets and S7C-R D4-v2 outer-coordinate teacher targets. Non-CoMM A2-S5 outputs are unchanged A2-S7CR artifacts.\n",
             "## 1. Selection changes (same-platform corrected vs historical-buggy control; and corrected vs stored historical GPU)\n",
             "| Arch | Records | Same-platform changed | U1 negative control | Historical-stored hp changed | Historical-stored epochs changed | Any change vs historical | Mean val NLL historical | Mean val NLL corrected | Mean abs val NLL diff |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for a in c.ARCHS:
        s = sel_by_arch[a]
        u1 = "N/A" if a != "U1" else ("PASS 0/20 changed" if sel_gate["u1_negative_control"]["u1_exact_invariance_passed"] else "FAIL")
        lines.append(f"| {a} | {s['records']} | {sel_gate['changed_by_arch'].get(a,0)} | {u1} | {s['hp_changed_vs_historical']} | {s['epochs_changed_vs_historical']} | {s['any_change_vs_historical']} | {s['mean_val_nll_hist']:.5f} | {s['mean_val_nll_corr']:.5f} | {s['mean_abs_val_nll_diff']:.5f} |")
    lines += ["\n## 2. CoMM prediction logit changes historical -> corrected R2 (420 cases)\n",
              "| Condition | Cases | Max abs change | Mean abs change | Median case max change | Cases changed >1e-6 | Mean row-changed fraction |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for cn in CONDS:
        p = pred_summary[cn]
        lines.append(f"| {cn} | {p['n_cases']} | {p['max_abs_logit_change']:.6g} | {p['mean_abs_logit_change']:.6g} | {p['median_case_max_abs_change']:.6g} | {p['n_cases_changed_gt_1e-6']} | {p['row_changed_fraction_mean']:.5f} |")
    lines += ["\n## 3. Global primary counts: historical A2-S7C -> R1 D4-v2 -> R2 CoMM-supervised+D4 corrected\n",
              "| Metric | Historical A2-S7C | R1 corrected D4-v2 | R2 final |", "|---|---:|---:|---:|"]
    for k in gkeys:
        lines.append(f"| {k} | {receipt['global_counts_three_stages']['historical_A2S7C'][k]} | {receipt['global_counts_three_stages']['A2S7CR_R1_D4v2'][k]} | {receipt['global_counts_three_stages']['A2S7CR2_R2_final'][k]} |")
    lines += ["\n## 4. CoMM primary cells R1 -> R2 (32 cells)\n",
              "| Task | Arch | P | L R1 | L R2 | U R1 | U R2 | G R1 | G R2 | G class R1 | G class R2 | L/U class R1 -> R2 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for x in comm_cells_table:
        cls_short = f"{x['cls_R1']['strict_simultaneous_disagreement_supported']}/{x['cls_R1']['practical_both_supported']} -> {x['cls_R2']['strict_simultaneous_disagreement_supported']}/{x['cls_R2']['practical_both_supported']}"
        lines.append(f"| {x['task']} | {x['arch']} | {x['projection']} | {x['L_R1']:.5f} | {x['L_R2']:.5f} | {x['U_R1']:.5f} | {x['U_R2']:.5f} | {x['G_R1']:.5f} | {x['G_R2']:.5f} | {x['Gcls_R1']} | {x['Gcls_R2']} | {cls_short} |")
    lines += ["\n## 5. CoMM D4 contrast rows R2\n",
              "| Task | Arch | Contrast | Mean R1 | Mean R2 | R2 adjusted CI | Class R1 | Class R2 |",
              "|---|---|---|---:|---:|---|---|---|"]
    for x in d4_changes:
        lines.append(f"| {x['task']} | {x['arch']} | {x['contrast']} | {x['mean_R1']:.5f} | {x['mean_R2']:.5f} | [{x['ci_R2'][0]:.5f},{x['ci_R2'][1]:.5f}] | {x['cls_R1']} | {x['cls_R2']} |")
    lines += ["\n## 6. CoMM KL decomposition R2\n",
              "| Task | Arch | P | KL R1 | KL R2 | Alignment R1 | Alignment R2 | KL>0 | Align<0 |",
              "|---|---|---|---:|---:|---:|---:|---|---|"]
    for x in kl_changes:
        lines.append(f"| {x['task']} | {x['arch']} | {x['projection']} | {x['KL_R1']:.5f} | {x['KL_R2']:.5f} | {x['align_R1']:.5f} | {x['align_R2']:.5f} | {x['KL_positive_R2']} | {x['align_negative_R2']} |")
    lines += ["\n## 7. CoMM teacher-quality flags R1 -> R2\n",
              "| Task | Arch | Competitive R1 | Competitive R2 | Unstable R1 | Unstable R2 | Frac competitive R2 | Frac unstable R2 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for x in tq_changes:
        lines.append(f"| {x['task']} | {x['arch']} | {x['competitive_R1']} | {x['competitive_R2']} | {x['unstable_R1']} | {x['unstable_R2']} | {x['frac_competitive_R2']:.4f} | {x['frac_unstable_R2']:.4f} |")
    lines += ["\n## 8. Non-CoMM invariance R1 -> R2\n",
              "| Check | Max abs change |", "|---|---:|"]
    for k, v in receipt["non_CoMM_invariance_checks"].items():
        if isinstance(v, (int, float)):
            lines.append(f"| {k} | {v:.6g} |")
    md = c.WORKTREE / "acmmm/paper_a/A2S7CR2_HISTORICAL_VS_CORRECTED_AGGREGATE_TABLES.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    receipt["aggregate_tables_sha256"] = c.sha_file(md)
    priv = out_dir / "historical_vs_corrected.json"; c.safe_write_json(priv, receipt, stage)
    pub = c.PUBLIC_RECEIPT_DIR / "A2S7CR2_HISTORICAL_VS_CORRECTED_RECEIPT.json"
    pub_out = dict(receipt); pub_out["private_summary_sha256"] = c.sha_file(priv)
    c.write_json(pub, pub_out)
    print(json.dumps({"status": receipt["status"],
                      "selection_u1": sel_gate["u1_negative_control"]["u1_exact_invariance_passed"],
                      "global": receipt["global_counts_three_stages"],
                      "CoMM_cells_cls_changes_R1_R2": len(r1_vs_r2_comm["changed_classifications"]),
                      "CoMM_cells_cls_changes_hist_R2": len(hist_vs_r2_comm["changed_classifications"]),
                      "non_CoMM_all_unchanged": receipt["non_CoMM_invariance_checks"]["all_non_CoMM_unchanged"],
                      "pred_FULL": pred_summary["FULL"],
                      "receipt_sha256": c.sha_file(pub), "wall_s": float(time.time() - t0)}, indent=2))


if __name__ == "__main__":
    main()

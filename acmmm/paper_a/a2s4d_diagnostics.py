"""A2-S4D Tasks 2-4: synergy diagnostics, interaction mechanism, paired inference.

Consumes only frozen A2-S4 source selections and externally stored recovered
predictions. No model refitting, selection, tuning, or label recalibration is
performed here. Public receipts contain aggregate tables and diagnostics;
per-seed detailed diagnostic rows remain in the external private stage.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s4d_common as dc
from acmmm.paper_a import a2s4d_metrics as dm


def _aggregate_rows(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    fields: list[str] = []
    if rows:
        for k, v in rows[0].items():
            if k in keys:
                continue
            if isinstance(v, (bool, int, float, np.integer, np.floating)):
                if k not in fields:
                    fields.append(k)
    out: list[dict[str, Any]] = []
    for gk in sorted(groups, key=lambda x: tuple(str(v) for v in x)):
        g = groups[gk]
        rec = {k: gk[i] for i, k in enumerate(keys)}
        rec["n_seeds"] = len(g)
        for f in fields:
            vals = []
            for r in g:
                v = r.get(f)
                if v is None:
                    continue
                if isinstance(v, bool):
                    v = 1.0 if v else 0.0
                v = float(v)
                if math.isfinite(v):
                    vals.append(v)
            if vals:
                rec[f"{f}_mean"] = float(np.mean(vals))
                rec[f"{f}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            else:
                rec[f"{f}_mean"] = None
                rec[f"{f}_sd"] = None
        out.append(rec)
    return out


def _lambda_label(v: Any) -> str:
    if isinstance(v, str):
        return v
    fv = float(v)
    if math.isinf(fv):
        return "inf"
    return f"{fv:g}"


def _mean_sd(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(a.size), "mean": float(np.mean(a)), "sd": float(np.std(a, ddof=1)) if a.size > 1 else 0.0,
            "min": float(np.min(a)), "max": float(np.max(a))}


def main() -> None:
    t0 = time.time()
    tc0 = time.process_time()
    stage = dc.STAGE_DEFAULT
    diag_dir = stage / "diagnostics_v1"
    diag_dir.mkdir(parents=True, exist_ok=True)
    cfg = dc.read_json(dc.diagnostic_config_path())
    cfg_sha = dc.sha_file(dc.diagnostic_config_path())
    freeze_path = dc.diagnostic_freeze_receipt_path()
    freeze = dc.read_json(freeze_path)
    task1_path = dc.PUBLIC_RECEIPT_DIR / "A2S4D_TASK1_RECOVERY_RECEIPT.json"
    task1 = dc.read_json(task1_path)
    if freeze.get("status") != "A2S4D_PROTOCOL_FROZEN_BEFORE_DIAGNOSTIC_METRICS" or not freeze.get("all_checks_passed"):
        raise RuntimeError("Protocol freeze not verified")
    if task1.get("status") != "A2S4D_TASK1_RECOVERY_PARITY_VERIFIED" or not task1.get("all_checks_passed"):
        raise RuntimeError("Task 1 recovery parity not verified")
    source_hashes = dc.verify_source_inputs()
    exp_receipt_path = dc.source_receipt_path("A2S4_EXPERIMENT_RESULTS_RECEIPT.json")
    exp_receipt = dc.read_json(exp_receipt_path)
    src_results_path = dc.SOURCE_STAGE_DEFAULT / "experiment_v1/prospective_results_private_v1.json"
    if dc.sha_file(src_results_path) != exp_receipt["private_results_json_sha256"]:
        raise RuntimeError("Source private results hash mismatch")
    src_results = dc.read_json(src_results_path)
    meta = dc.read_json(stage / "predictions_v1/predictions_metadata_private_v1.json")
    pred_path = stage / meta["npz_path_relative"]
    if dc.sha_file(pred_path) != meta["npz_sha256"]:
        raise RuntimeError("Recovered predictions hash mismatch")
    if meta["diagnostic_config_sha256"] != cfg_sha:
        raise RuntimeError("Recovered predictions config hash mismatch")
    cond_records = {(int(r["seed"]), str(r["task"]), int(r["dim"]), int(r["budget"])): r
                    for r in src_results["condition_selection_records"]}
    orig_rows = {(int(r["seed"]), str(r["task"]), int(r["dim"]), int(r["budget"]), str(r["model"])): r
                 for r in src_results["condition_rows"]}
    meta_by_key = {(int(r["seed"]), str(r["task"]), int(r["dim"]), int(r["budget"]), str(r["model"])): r
                   for r in meta["model_meta"]}
    comparators = ["A", "B", "D", "F", "A_matched", "B_matched", "F_matched"]
    primary_synergy_comparators = ["A", "B", "D", "F"]

    base_rows: list[dict[str, Any]] = []
    task2_rows: list[dict[str, Any]] = []
    task2_bins_rows: list[dict[str, Any]] = []
    mechanism_rows: list[dict[str, Any]] = []
    reproduction_rows: list[dict[str, Any]] = []
    base_map: dict[tuple[int, str, int, int, str], dict[str, float]] = {}
    task2_map: dict[tuple[int, str, int, int, str], dict[str, Any]] = {}
    mech_map: dict[tuple[int, str, int, int, str], dict[str, Any]] = {}

    with np.load(pred_path, allow_pickle=False) as z:
        for seed in dc.SEEDS:
            pairs = np.asarray(z[f"pairs_seed{seed}"], dtype=np.int64)
            for task in dc.TASKS:
                K = 10 if task == "share" else 2
                y_eval = np.asarray(z[f"y_eval_seed{seed}_{task}"], dtype=np.int64)
                y_outer_full = np.asarray(z[f"y_outer_seed{seed}_{task}"], dtype=np.int64)
                for d in dc.DIMS:
                    for budget in dc.BUDGETS:
                        cond = f"{task}_d{d}_n{budget}"
                        y_outer = y_outer_full[:int(budget)]
                        # Compute all model predictions for this seed/condition.
                        etas: dict[str, np.ndarray] = {}
                        for model in dc.RECOVERED_MODELS:
                            eta = np.asarray(z[f"eta__{seed}__{cond}__{model}"], dtype=np.float64)
                            etas[model] = eta
                            core = dm.core_metrics(eta, y_eval, K)
                            base_row = {"seed": seed, "task": task, "dim": d, "budget": budget, "condition": cond,
                                        "model": model, **{k: float(v) for k, v in core.items()}}
                            base_rows.append(base_row)
                            base_map[(seed, task, d, budget, model)] = {k: float(v) for k, v in core.items()}
                        # Task 2 per-seed synergy diagnostic rows.
                        if task == "synergy":
                            for model in dc.RECOVERED_MODELS:
                                syn = dm.synergy_diagnostic_row(etas[model], y_eval, y_outer, pairs)
                                row = {"seed": seed, "task": task, "dim": d, "budget": budget,
                                       "condition": cond, "model": model, **syn["scalar"]}
                                task2_rows.append(row)
                                task2_map[(seed, task, d, budget, model)] = syn["scalar"]
                                for b in syn["reliability_bins"]:
                                    task2_bins_rows.append({
                                        "seed": seed, "task": task, "dim": d, "budget": budget,
                                        "condition": cond, "model": model, **b,
                                    })
                        # Task 3 mechanism rows for B/C/D and reproduction for C.
                        for model in dc.MECHANISM_MODELS:
                            noint = np.asarray(z[f"noint_eta__{seed}__{cond}__{model}"], dtype=np.float64)
                            add = np.asarray(z[f"add_cent__{seed}__{cond}__{model}"], dtype=np.float64)
                            inter = np.asarray(z[f"int_cent__{seed}__{cond}__{model}"], dtype=np.float64)
                            intc = np.asarray(z[f"intercept_cent__{seed}__{cond}__{model}"], dtype=np.float64)
                            mm = dm.mechanism_metric_row(etas[model], noint, add, inter, intc, y_eval, K)
                            mmeta = meta_by_key[(seed, task, d, budget, model)]
                            sel = mmeta["selected"]
                            la = sel.get("lambda_add", sel.get("lambda"))
                            li = sel.get("lambda_int")
                            nllA = base_map[(seed, task, d, budget, "A")]["nll_mean"]
                            row = {
                                "seed": seed, "task": task, "dim": d, "budget": budget, "condition": cond,
                                "model": model, **{k: mm[k] for k in mm},
                                "nll_A_same_seed_condition": float(nllA),
                                "gap_noint_vs_A": float(mm["noint_nll_mean"] - nllA),
                                "gap_full_vs_A": float(mm["full_nll_mean"] - nllA),
                                "selected_lambda_add": (None if la is None else float(la)),
                                "selected_lambda_int_finite": (None if (li is None or (isinstance(li, str) and li == "inf") or (isinstance(li, (int, float)) and math.isinf(float(li)))) else float(li)),
                                "selected_lambda_int_is_inf": bool(sel.get("is_infinity_fallback", False)),
                                "selected_is_diagonal_equal_penalty": bool(sel.get("is_diagonal_equal_penalty", False)),
                                "effective_df": (None if mmeta.get("effective_df") is None else float(mmeta["effective_df"])),
                                "parameter_count": int(mmeta["parameter_count"]),
                                "fallback_single_class": bool(mmeta["fallback_single_class"]),
                                "n_iter": int(mmeta["n_iter"]),
                                "grad_inf": float(mmeta["grad_inf"]),
                                "solver_used": str(mmeta["solver_used"]),
                                "fit_kind": str(mmeta["fit_kind"]),
                            }
                            mechanism_rows.append(row)
                            mech_map[(seed, task, d, budget, model)] = mm
                        # C prediction-reproduction categories vs A, B, F.
                        pC = dm.probs_from_eta(etas["C"], K)
                        diffs = {}
                        for ref in ("A", "B", "F"):
                            pref = dm.probs_from_eta(etas[ref], K)
                            diffs[ref] = float(np.max(np.abs(pC - pref)))
                        exact_A = diffs["A"] <= 1e-10
                        exact_B = diffs["B"] <= 1e-10
                        exact_F = diffs["F"] <= 1e-10
                        exact_both = exact_A and exact_B
                        near = (not exact_A and not exact_B) and min(diffs["A"], diffs["B"]) <= 1e-4
                        material = diffs["A"] > 1e-4 and diffs["B"] > 1e-4
                        other = not (exact_A or exact_B or near or material)
                        csel = cond_records[(seed, task, d, budget)]["selection"]["C"]
                        if csel.get("is_infinity_fallback"):
                            ccat = "C_infinity_additive_fallback"
                        elif csel.get("is_diagonal_equal_penalty"):
                            ccat = "C_equal_penalty_diagonal"
                        else:
                            ccat = "C_separate_finite_nondiagonal"
                        reproduction_rows.append({
                            "seed": seed, "task": task, "dim": d, "budget": budget, "condition": cond,
                            "diff_C_A": diffs["A"], "diff_C_B": diffs["B"], "diff_C_F": diffs["F"],
                            "exact_additive_A": bool(exact_A), "exact_shared_bilinear_B": bool(exact_B),
                            "exact_F": bool(exact_F), "exact_both_A_B": bool(exact_both),
                            "near_not_exact": bool(near), "materially_distinct": bool(material),
                            "other_distinct": bool(other), "C_selected_config_category": ccat,
                        })
            print(f"seed {seed} diagnostics computed", flush=True)

    # ---------------- Task 2 public receipt ----------------
    task2_metrics_table = _aggregate_rows(task2_rows, ("task", "dim", "budget", "condition", "model"))
    reliability_table = _aggregate_rows(
        [r for r in task2_bins_rows if int(r["count"]) > 0],
        ("task", "dim", "budget", "condition", "model", "bin", "lower", "upper"),
    )
    # Secondary paired contrasts C - comparator for predeclared descriptive metrics.
    task2_contrast_metrics = [
        "nll_mean", "brier", "accuracy", "balanced_accuracy", "ece_10bin",
        "auroc", "average_precision", "ap_gain_over_prevalence",
        "positive_class_recall", "specificity", "precision", "f1",
        "within_anchor_modality1_auroc", "within_anchor_modality2_auroc",
        "calibration_intercept", "calibration_slope",
    ]
    task2_secondary_contrasts = []
    for d in dc.DIMS:
        for budget in dc.BUDGETS:
            cond = f"synergy_d{d}_n{budget}"
            for comp in comparators:
                for metric in task2_contrast_metrics:
                    diffs = []
                    for seed in dc.SEEDS:
                        vC = task2_map[(seed, "synergy", d, budget, "C")].get(metric)
                        vX = task2_map[(seed, "synergy", d, budget, comp)].get(metric)
                        if vC is None or vX is None:
                            continue
                        diffs.append(float(vC) - float(vX))
                    if len(diffs) == 10:
                        ps = dm.paired_summary(np.asarray(diffs), M=None, practical=None)
                    else:
                        ps = {"n": len(diffs), "mean": None, "sd": None, "se": None,
                              "ci95_unadjusted": [None, None]}
                    task2_secondary_contrasts.append({
                        "task": "synergy", "dim": d, "budget": budget, "condition": cond,
                        "comparator": comp, "metric": metric,
                        "delta_definition": "C minus comparator; positive means C larger (for error metrics larger is worse)",
                        **ps,
                    })
    task2_receipt = {
        "schema_version": "paper_a_a2s4d_task2_synergy_diagnostics_receipt_v1",
        "status": "A2S4D_TASK2_SYNERGY_DIAGNOSTICS_COMPUTED",
        "date": "2026-12-22",
        "starting_head": dc.EXPECTED_HEAD,
        "official_synthetic_benchmark_only": True,
        "retrospective_exploratory": True,
        "diagnostic_config_sha256": cfg_sha,
        "protocol_freeze_receipt_sha256": dc.sha_file(freeze_path),
        "task1_recovery_receipt_sha256": dc.sha_file(task1_path),
        "source_experiment_receipt_sha256": source_hashes["A2S4_EXPERIMENT_RESULTS_RECEIPT.json"],
        "source_private_results_sha256": dc.sha_file(src_results_path),
        "recovered_prediction_arrays_sha256": meta["npz_sha256"],
        "conditions": ["synergy_d8_n256", "synergy_d8_n1024", "synergy_d32_n256", "synergy_d32_n1024"],
        "models": list(dc.RECOVERED_MODELS),
        "seeds": list(dc.SEEDS),
        "definitions_section": "task2_synergy_diagnostics of frozen diagnostic config",
        "per_seed_rows_retained_privately": True,
        "metrics_table": task2_metrics_table,
        "reliability_table_nonempty_bins": reliability_table,
        "secondary_contrasts_C_minus_comparator_unadjusted": task2_secondary_contrasts,
        "notes": [
            "No threshold optimization or evaluation-label recalibration.",
            "Positive prevalence is the held-out positive rate; training-prevalence baseline uses outer training prefix prevalence.",
            "AUROC/AP/within-anchor measures use probabilities P(y=1) from frozen full logits.",
            "Reliability bins use equal-width 0.1 bins with last bin upper-inclusive.",
        ],
        "stop_boundary": cfg["stop_boundary"],
    }
    task2_path = dc.PUBLIC_RECEIPT_DIR / "A2S4D_TASK2_SYNERGY_DIAGNOSTICS_RECEIPT.json"
    dc.write_json(task2_path, task2_receipt)

    # ---------------- Task 3 public receipt ----------------
    mechanism_table = _aggregate_rows(
        mechanism_rows,
        ("task", "dim", "budget", "condition", "model"),
    )
    # Selected penalty / fallback summary from frozen source selections and recovered metadata.
    lam_counts: dict[str, dict[str, int]] = {m: collections.Counter() for m in (
        "U1", "U2", "A", "B", "A_matched", "B_matched"
    )}
    c_pair_counts: collections.Counter[str] = collections.Counter()
    d_pair_counts: collections.Counter[str] = collections.Counter()
    f_family_counts: collections.Counter[str] = collections.Counter()
    f_matched_family_counts: collections.Counter[str] = collections.Counter()
    c_config_counts = collections.Counter()
    d_config_counts = collections.Counter()
    for rec in src_results["condition_selection_records"]:
        sel = rec["selection"]
        for m in lam_counts:
            lam_counts[m][_lambda_label(sel[m]["lambda"])] += 1
        c = sel["C"]
        c_pair_counts[f"add={_lambda_label(c['lambda_add'])},int={_lambda_label(c['lambda_int'])}"] += 1
        d = sel["D"]
        d_pair_counts[f"add={_lambda_label(d['lambda_add'])},int={_lambda_label(d['lambda_int'])}"] += 1
        f_family_counts[str(sel["F"]["family"])] += 1
        f_matched_family_counts[str(sel["F_matched"]["family"])] += 1
        c_config_counts["infinity_additive_fallback" if c["is_infinity_fallback"] else
                         ("equal_penalty_diagonal" if c["is_diagonal_equal_penalty"] else
                          "separate_finite_nondiagonal")] += 1
        d_config_counts["equal_penalty_diagonal" if d["is_diagonal_equal_penalty"] else
                        "separate_finite_nondiagonal"] += 1
    edf_by_model_task: dict[str, dict[str, Any]] = {}
    for task in dc.TASKS:
        edf_by_model_task[task] = {}
        for model in ("U1", "U2", "A", "B", "C", "D", "F", "A_matched", "B_matched", "F_matched"):
            vals = [float(r["effective_df"]) for r in meta["model_meta"]
                    if r["task"] == task and r["model"] == model and r["effective_df"] is not None]
            edf_by_model_task[task][model] = _mean_sd(vals)
    solver_counts: dict[str, dict[str, int]] = {}
    fallback_counts: dict[str, int] = {}
    for model in dc.RECOVERED_MODELS:
        sub = [r for r in meta["model_meta"] if r["model"] == model]
        solver_counts[model] = dict(collections.Counter(r["solver_used"] for r in sub))
        fallback_counts[model] = int(sum(1 for r in sub if r["fallback_single_class"]))
    reproduction_summary = {
        "total_condition_seed_cells": len(reproduction_rows),
        "categories_overall": {
            "exact_additive_A": int(sum(r["exact_additive_A"] for r in reproduction_rows)),
            "exact_shared_bilinear_B": int(sum(r["exact_shared_bilinear_B"] for r in reproduction_rows)),
            "exact_F": int(sum(r["exact_F"] for r in reproduction_rows)),
            "exact_both_A_B": int(sum(r["exact_both_A_B"] for r in reproduction_rows)),
            "near_not_exact": int(sum(r["near_not_exact"] for r in reproduction_rows)),
            "materially_distinct": int(sum(r["materially_distinct"] for r in reproduction_rows)),
            "other_distinct": int(sum(r["other_distinct"] for r in reproduction_rows)),
        },
        "categories_by_task": {},
        "C_selected_config_counts_overall": dict(c_config_counts),
        "C_selected_config_counts_by_task": {},
        "prediction_difference_summary_by_task": {},
        "categories_by_condition": [],
        "thresholds": {"exact_max_abs_prob_diff": 1e-10, "near_max_abs_prob_diff": 1e-4,
                       "materially_distinct_requires_diff_C_A_and_C_B_gt": 1e-4},
    }
    for task in dc.TASKS:
        sub = [r for r in reproduction_rows if r["task"] == task]
        reproduction_summary["categories_by_task"][task] = {
            "n": len(sub),
            "exact_additive_A": int(sum(r["exact_additive_A"] for r in sub)),
            "exact_shared_bilinear_B": int(sum(r["exact_shared_bilinear_B"] for r in sub)),
            "exact_F": int(sum(r["exact_F"] for r in sub)),
            "exact_both_A_B": int(sum(r["exact_both_A_B"] for r in sub)),
            "near_not_exact": int(sum(r["near_not_exact"] for r in sub)),
            "materially_distinct": int(sum(r["materially_distinct"] for r in sub)),
            "other_distinct": int(sum(r["other_distinct"] for r in sub)),
        }
        ccounts = collections.Counter(r["C_selected_config_category"] for r in sub)
        reproduction_summary["C_selected_config_counts_by_task"][task] = dict(ccounts)
        reproduction_summary["prediction_difference_summary_by_task"][task] = {
            "diff_C_A": _mean_sd([float(r["diff_C_A"]) for r in sub]),
            "diff_C_B": _mean_sd([float(r["diff_C_B"]) for r in sub]),
            "diff_C_F": _mean_sd([float(r["diff_C_F"]) for r in sub]),
        }
    for cond in [f"synergy_d{d}_n{b}" for d in dc.DIMS for b in dc.BUDGETS] + \
                [f"share_d{d}_n{b}" for d in dc.DIMS for b in dc.BUDGETS]:
        sub = [r for r in reproduction_rows if r["condition"] == cond]
        reproduction_summary["categories_by_condition"].append({
            "condition": cond, "n": len(sub),
            "exact_additive_A": int(sum(r["exact_additive_A"] for r in sub)),
            "exact_shared_bilinear_B": int(sum(r["exact_shared_bilinear_B"] for r in sub)),
            "exact_F": int(sum(r["exact_F"] for r in sub)),
            "near_not_exact": int(sum(r["near_not_exact"] for r in sub)),
            "materially_distinct": int(sum(r["materially_distinct"] for r in sub)),
            "other_distinct": int(sum(r["other_distinct"] for r in sub)),
            "C_config_categories": dict(collections.Counter(r["C_selected_config_category"] for r in sub)),
        })
    task3_receipt = {
        "schema_version": "paper_a_a2s4d_task3_mechanism_receipt_v1",
        "status": "A2S4D_TASK3_MECHANISM_COMPUTED",
        "date": "2026-12-22",
        "starting_head": dc.EXPECTED_HEAD,
        "official_synthetic_benchmark_only": True,
        "retrospective_exploratory": True,
        "diagnostic_config_sha256": cfg_sha,
        "protocol_freeze_receipt_sha256": dc.sha_file(freeze_path),
        "task1_recovery_receipt_sha256": dc.sha_file(task1_path),
        "source_experiment_receipt_sha256": source_hashes["A2S4_EXPERIMENT_RESULTS_RECEIPT.json"],
        "source_private_results_sha256": dc.sha_file(src_results_path),
        "recovered_prediction_arrays_sha256": meta["npz_sha256"],
        "decomposed_models": list(dc.MECHANISM_MODELS),
        "conditions": list(dc.CONDITION_ORDER),
        "seeds": list(dc.SEEDS),
        "definitions_section": "task3_interaction_mechanism of frozen diagnostic config",
        "per_seed_rows_retained_privately": True,
        "mechanism_condition_model_table": mechanism_table,
        "reproduction_summary": reproduction_summary,
        "selected_penalty_and_fallback_summary": {
            "n_seed_conditions": 80,
            "selected_lambda_frequencies": {m: dict(c) for m, c in lam_counts.items()},
            "C_selected_lambda_pair_frequencies": dict(c_pair_counts),
            "D_selected_lambda_pair_frequencies": dict(d_pair_counts),
            "F_selected_family_frequencies": dict(f_family_counts),
            "F_matched_selected_family_frequencies": dict(f_matched_family_counts),
            "C_config_counts": dict(c_config_counts),
            "D_config_counts": dict(d_config_counts),
            "effective_df_by_task_model": edf_by_model_task,
            "effective_df_share_note": "null because frozen A2-S4 defined effective df only for binary K=2; multiclass effective df not invented.",
            "recovered_solver_used_counts_by_model": solver_counts,
            "recovered_single_class_fallback_counts_by_model": fallback_counts,
            "source_experiment_selected_penalty_and_fallback_summary": exp_receipt.get("selected_penalty_and_fallback_summary"),
            "source_experiment_optimization_diagnostics": exp_receipt.get("optimization_diagnostics"),
        },
        "computational_cost_comparison": {
            "source_A2S4_experiment_timing_summary": exp_receipt.get("timing_summary"),
            "A2S4D_recovery_cpu_s": float(meta["recovery_cpu_s"]),
            "A2S4D_recovery_wall_s": float(meta["recovery_wall_s"]),
            "A2S4D_recovery_unique_final_fits": int(meta["n_fits_executed_sum"]),
            "A2S4D_recovered_model_rows": 800,
            "shared_fit_reuse_note": "A2-S4 receipts contain comparison cost including all model fits; recoveries reuse identical selected fits (F, F_matched, additive fallback and equal-penalty wrappers) and A2-S4D diagnostic CPU is tracked separately to avoid double counting.",
            "source_experiment_condition_cpu_total_s": float(sum(float(r["condition_cpu_s"]) for r in src_results["condition_selection_records"])),
        },
        "stop_boundary": cfg["stop_boundary"],
    }
    task3_path = dc.PUBLIC_RECEIPT_DIR / "A2S4D_TASK3_MECHANISM_RECEIPT.json"
    dc.write_json(task3_path, task3_receipt)

    # ---------------- Task 4 public receipt ----------------
    primary_model_contrasts = []
    primary_status_map: dict[tuple[str, str, int, int], str] = {}
    for task in dc.TASKS:
        for d in dc.DIMS:
            for budget in dc.BUDGETS:
                cond = f"{task}_d{d}_n{budget}"
                for comp in comparators:
                    diffs = np.asarray([
                        base_map[(seed, task, d, budget, comp)]["nll_mean"] -
                        base_map[(seed, task, d, budget, "C")]["nll_mean"]
                        for seed in dc.SEEDS
                    ], dtype=np.float64)
                    ps = dm.paired_summary(diffs, M=56, practical=0.005)
                    if ps.get("status") == "PRACTICAL_ADVANTAGE_FIRST":
                        status = "C_PRACTICAL_ADVANTAGE"
                    elif ps.get("status") == "PRACTICAL_ADVANTAGE_SECOND":
                        status = "C_PRACTICAL_DISADVANTAGE"
                    else:
                        status = "INCONCLUSIVE"
                    primary_status_map[(comp, task, d, budget)] = status
                    primary_model_contrasts.append({
                        "family": "model_nll_contrasts", "task": task, "dim": d, "budget": budget,
                        "condition": cond, "comparator": comp,
                        "contrast": "NLL(comparator) - NLL(C); positive favors C",
                        **ps, "decision": status,
                    })
    primary_model_contrasts_counts: dict[str, dict[str, int]] = {}
    for comp in comparators:
        sub = [r for r in primary_model_contrasts if r["comparator"] == comp]
        primary_model_contrasts_counts[comp] = {
            "n_conditions": len(sub),
            "C_practical_advantage": sum(1 for r in sub if r["decision"] == "C_PRACTICAL_ADVANTAGE"),
            "C_practical_disadvantage": sum(1 for r in sub if r["decision"] == "C_PRACTICAL_DISADVANTAGE"),
            "inconclusive": sum(1 for r in sub if r["decision"] == "INCONCLUSIVE"),
        }

    primary_reliance = []
    for task in dc.TASKS:
        for d in dc.DIMS:
            for budget in dc.BUDGETS:
                cond = f"{task}_d{d}_n{budget}"
                for model in dc.MECHANISM_MODELS:
                    diffs = np.asarray([
                        mech_map[(seed, task, d, budget, model)]["interaction_benefit_nll"]
                        for seed in dc.SEEDS
                    ], dtype=np.float64)
                    ps = dm.paired_summary(diffs, M=24, practical=0.005)
                    if ps.get("status") == "PRACTICAL_ADVANTAGE_FIRST":
                        status = "INTERACTION_RELIANCE_PRACTICAL"
                    elif ps.get("status") == "PRACTICAL_ADVANTAGE_SECOND":
                        status = "INTERACTION_REMOVAL_IMPROVES_PRACTICAL"
                    else:
                        status = "INCONCLUSIVE"
                    primary_reliance.append({
                        "family": "mechanism_interaction_reliance", "task": task, "dim": d, "budget": budget,
                        "condition": cond, "model": model,
                        "contrast": "NLL(interaction_removed) - NLL(full); positive means reliance on fitted interaction",
                        **ps, "decision": status,
                    })
    reliance_counts = {}
    for model in dc.MECHANISM_MODELS:
        sub = [r for r in primary_reliance if r["model"] == model]
        reliance_counts[model] = {
            "n_conditions": len(sub),
            "interaction_reliance_practical": sum(1 for r in sub if r["decision"] == "INTERACTION_RELIANCE_PRACTICAL"),
            "interaction_removal_improves_practical": sum(1 for r in sub if r["decision"] == "INTERACTION_REMOVAL_IMPROVES_PRACTICAL"),
            "inconclusive": sum(1 for r in sub if r["decision"] == "INCONCLUSIVE"),
        }

    primary_synergy_disc = []
    for d in dc.DIMS:
        for budget in dc.BUDGETS:
            cond = f"synergy_d{d}_n{budget}"
            for comp in primary_synergy_comparators:
                for metric in ("auroc", "average_precision"):
                    diffs = np.asarray([
                        task2_map[(seed, "synergy", d, budget, "C")][metric] -
                        task2_map[(seed, "synergy", d, budget, comp)][metric]
                        for seed in dc.SEEDS
                    ], dtype=np.float64)
                    ps = dm.paired_summary(diffs, M=32, practical=None)
                    if ps.get("ci_sign_support") == "POSITIVE":
                        status = "C_ADJUSTED_ADVANTAGE"
                    elif ps.get("ci_sign_support") == "NEGATIVE":
                        status = "COMPARATOR_ADJUSTED_ADVANTAGE"
                    else:
                        status = "INCONCLUSIVE"
                    primary_synergy_disc.append({
                        "family": "synergy_discrimination_contrasts", "task": "synergy",
                        "dim": d, "budget": budget, "condition": cond, "comparator": comp,
                        "metric": metric,
                        "contrast": f"{metric}(C) - {metric}(comparator); positive favors C",
                        **ps, "decision": status,
                    })
    synergy_disc_counts: dict[str, dict[str, dict[str, int]]] = {}
    for comp in primary_synergy_comparators:
        synergy_disc_counts[comp] = {}
        for metric in ("auroc", "average_precision"):
            sub = [r for r in primary_synergy_disc if r["comparator"] == comp and r["metric"] == metric]
            synergy_disc_counts[comp][metric] = {
                "n_conditions": len(sub),
                "C_adjusted_advantage": sum(1 for r in sub if r["decision"] == "C_ADJUSTED_ADVANTAGE"),
                "comparator_adjusted_advantage": sum(1 for r in sub if r["decision"] == "COMPARATOR_ADJUSTED_ADVANTAGE"),
                "inconclusive": sum(1 for r in sub if r["decision"] == "INCONCLUSIVE"),
            }

    equivalence_rows = []
    for comp, comp_name in (("F", "C_vs_F"), ("D", "C_vs_D")):
        for task in dc.TASKS:
            for d in dc.DIMS:
                for budget in dc.BUDGETS:
                    cond = f"{task}_d{d}_n{budget}"
                    diffs = np.asarray([
                        base_map[(seed, task, d, budget, comp)]["nll_mean"] -
                        base_map[(seed, task, d, budget, "C")]["nll_mean"]
                        for seed in dc.SEEDS
                    ], dtype=np.float64)
                    eq = dm.equivalence_tost(diffs, margin=0.005, M=16)
                    sup_status = primary_status_map[(comp, task, d, budget)]
                    if sup_status == "C_PRACTICAL_ADVANTAGE":
                        decision = "C_SUPERIOR"
                    elif sup_status == "C_PRACTICAL_DISADVANTAGE":
                        decision = "COMPARATOR_SUPERIOR"
                    elif eq["equivalent_adjusted"]:
                        decision = "EQUIVALENT"
                    else:
                        decision = "INCONCLUSIVE"
                    equivalence_rows.append({
                        "comparison": comp_name, "comparator": comp,
                        "task": task, "dim": d, "budget": budget, "condition": cond,
                        "contrast": "NLL(comparator) - NLL(C)",
                        "primary_superiority_decision": sup_status,
                        **eq, "decision": decision,
                    })
    equivalence_summary = {}
    for comp_name in ("C_vs_F", "C_vs_D"):
        sub = [r for r in equivalence_rows if r["comparison"] == comp_name]
        equivalence_summary[comp_name] = {
            "n_conditions": len(sub),
            "equivalent_adjusted": sum(1 for r in sub if r["decision"] == "EQUIVALENT"),
            "C_superior": sum(1 for r in sub if r["decision"] == "C_SUPERIOR"),
            "comparator_superior": sum(1 for r in sub if r["decision"] == "COMPARATOR_SUPERIOR"),
            "inconclusive": sum(1 for r in sub if r["decision"] == "INCONCLUSIVE"),
            "equivalent_unadjusted_auxiliary": sum(1 for r in sub if r["equivalent_unadjusted"]),
            "conditions": [{"condition": r["condition"], "decision": r["decision"],
                            "mean": r["mean"], "ci_equivalence_adjusted": r["ci_equivalence_adjusted"],
                            "equivalent_adjusted": r["equivalent_adjusted"],
                            "equivalent_unadjusted_auxiliary": r["equivalent_unadjusted"]}
                           for r in sub],
        }
    task4_receipt = {
        "schema_version": "paper_a_a2s4d_task4_statistical_interpretation_receipt_v1",
        "status": "A2S4D_TASK4_STATISTICAL_INTERPRETATION_COMPUTED",
        "date": "2026-12-22",
        "starting_head": dc.EXPECTED_HEAD,
        "official_synthetic_benchmark_only": True,
        "retrospective_exploratory": True,
        "diagnostic_config_sha256": cfg_sha,
        "protocol_freeze_receipt_sha256": dc.sha_file(freeze_path),
        "task1_recovery_receipt_sha256": dc.sha_file(task1_path),
        "task2_receipt_sha256": dc.sha_file(task2_path),
        "task3_receipt_sha256": dc.sha_file(task3_path),
        "source_experiment_receipt_sha256": source_hashes["A2S4_EXPERIMENT_RESULTS_RECEIPT.json"],
        "recovered_prediction_arrays_sha256": meta["npz_sha256"],
        "definition_of_paired_delta": "seed-level paired differences; df=9; no pair-level independence assumption",
        "practical_margin_nats": 0.005,
        "primary_family_sizes": {"model_nll_contrasts": 56, "mechanism_interaction_reliance": 24,
                                 "synergy_discrimination_contrasts": 32},
        "equivalence_family": {"contrasts": ["C_vs_F", "C_vs_D"], "conditions_per_contrast": 8,
                               "M_equivalence_family": 16, "alpha_two_sided_for_superiority": 0.05,
                               "alpha_one_sided_equivalence_per_test": 0.05 / 16,
                               "margin_nats": 0.005},
        "primary_model_nll_contrasts": primary_model_contrasts,
        "primary_model_nll_contrast_counts": primary_model_contrasts_counts,
        "primary_mechanism_interaction_reliance": primary_reliance,
        "primary_mechanism_reliance_counts": reliance_counts,
        "primary_synergy_discrimination_contrasts": primary_synergy_disc,
        "primary_synergy_discrimination_counts": synergy_disc_counts,
        "equivalence_tost": equivalence_rows,
        "equivalence_summary": equivalence_summary,
        "stop_boundary": cfg["stop_boundary"],
    }
    task4_path = dc.PUBLIC_RECEIPT_DIR / "A2S4D_TASK4_STATISTICAL_INTERPRETATION_RECEIPT.json"
    dc.write_json(task4_path, task4_receipt)

    # Private detailed diagnostic outputs for independent replay.
    private = {
        "schema_version": "paper_a_a2s4d_private_diagnostics_v1",
        "date": "2026-12-22",
        "diagnostic_config_sha256": cfg_sha,
        "recovered_prediction_arrays_sha256": meta["npz_sha256"],
        "base_rows": base_rows,
        "task2_rows": task2_rows,
        "task2_reliability_bin_rows": task2_bins_rows,
        "mechanism_rows": mechanism_rows,
        "reproduction_rows": reproduction_rows,
        "receipt_hashes": {
            "task2": dc.sha_file(task2_path),
            "task3": dc.sha_file(task3_path),
            "task4": dc.sha_file(task4_path),
        },
        "diagnostics_compute_wall_s": float(time.time() - t0),
        "diagnostics_compute_cpu_s": float(time.process_time() - tc0),
    }
    private_path = diag_dir / "diagnostics_private_v1.json"
    dc.write_json(private_path, private)
    print(json.dumps({
        "task2_receipt_sha256": dc.sha_file(task2_path),
        "task3_receipt_sha256": dc.sha_file(task3_path),
        "task4_receipt_sha256": dc.sha_file(task4_path),
        "private_diagnostics_sha256": dc.sha_file(private_path),
        "task2_rows": len(task2_rows), "mechanism_rows": len(mechanism_rows),
        "reproduction_cells": len(reproduction_rows),
        "primary_model_contrasts": len(primary_model_contrasts),
        "primary_reliance": len(primary_reliance),
        "primary_synergy_disc": len(primary_synergy_disc),
        "equivalence_rows": len(equivalence_rows),
        "wall_s": private["diagnostics_compute_wall_s"],
        "cpu_s": private["diagnostics_compute_cpu_s"],
    }, indent=2))


if __name__ == "__main__":
    main()

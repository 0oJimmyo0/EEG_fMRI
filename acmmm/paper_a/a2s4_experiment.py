"""A2-S4 Task 3 prospective adapted CoMM Trifeatures experiment.

Executes the frozen FULL or pilot-selected REDUCED design with 10 independent
generation seeds, nested source-disjoint inner folds, training-only PCA,
all six fusion comparisons plus unimodal probes and matched-search sensitivity,
common held-out evaluation pairs, paired seed-level contrasts, t intervals,
multiplicity adjustment and structured verdicts. No evaluation-informed tuning.
"""

from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import collections
import hashlib
import json
import math
import platform
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s4_common as c  # noqa: E402
from acmmm.paper_a import a2s4_models as m  # noqa: E402
from acmmm.paper_a import a2s4_pipeline as p  # noqa: E402

MODEL_ORDER = ["U1", "U2", "A", "B", "C", "D", "E1", "E4", "F", "A_matched", "B_matched", "F_matched"]
PRIMARY_CONTRASTS = [
    ("C_vs_B_separate_regularization_benefit", "B"),
    ("C_vs_A_incremental_interaction_utility", "A"),
    ("C_vs_D_exact_additive_fallback_contribution", "D"),
    ("C_vs_E1_rank1_capacity_competitiveness", "E1"),
    ("C_vs_E4_rank4_capacity_competitiveness", "E4"),
    ("C_vs_F_conventional_selection_competitiveness", "F"),
]
SENSITIVITY_CONTRASTS = [
    ("C_vs_A_matched36", "A_matched"),
    ("C_vs_B_matched36", "B_matched"),
    ("C_vs_F_matched72_same_total_search_as_C", "F_matched"),
]


def _paired_summary(diffs: np.ndarray, tcrit: float, practical: float = 0.005) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=np.float64)
    n = int(d.size)
    mean = float(np.mean(d)); sd = float(np.std(d, ddof=1)); se = float(sd / math.sqrt(n))
    ci_lo = mean - tcrit * se; ci_hi = mean + tcrit * se
    if mean >= practical and ci_lo > 0.0:
        status = "C_PRACTICAL_ADVANTAGE"
    elif mean <= -practical and ci_hi < 0.0:
        status = "C_PRACTICAL_DISADVANTAGE"
    else:
        status = "INCONCLUSIVE"
    return {"n_seeds": n, "mean_improvement_nats": mean, "sd": sd, "se": se,
            "ci_low": ci_lo, "ci_high": ci_hi, "t_crit": float(tcrit),
            "practical_threshold_nats": practical, "status": status, "per_seed_improvement_nats": d.tolist()}


def _verdict(statuses: list[str]) -> str:
    adv = sum(1 for s in statuses if s == "C_PRACTICAL_ADVANTAGE")
    dis = sum(1 for s in statuses if s == "C_PRACTICAL_DISADVANTAGE")
    n = len(statuses)
    if n > 0 and adv == n:
        return "CONSISTENTLY_BETTER"
    if adv > 0 and dis == 0 and adv >= math.ceil(n / 2):
        return "BROADLY_BETTER"
    if adv == 0 and dis == 0:
        return "NO_PRACTICAL_DIFFERENCE"
    if adv == 0 and dis > 0:
        return "WORSE"
    return "MIXED"


def _process_one_seed(task_args: tuple[int, str, dict[str, Any], str, str, bool]) -> dict[str, Any]:
    seed, stage_str, design, cfg_sha, selected_design, write_partial = task_args
    stage = Path(stage_str)
    tasks = list(design["tasks"]); dims = [int(d) for d in design["dims"]]; budgets = [int(b) for b in design["budgets"]]
    max_budget = max(budgets)
    ts0 = time.time(); tc0 = time.process_time()
    sd = p.SeedData(seed, stage, max_budget)
    seed_stats = m._new_stats(); seed_fb: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []; seed_conditions: list[dict[str, Any]] = []
    seed_nll_map: dict[str, dict[str, Any]] = {}
    cond_cpu_s = 0.0; prep_cpu_s = 0.0
    def _arr_sha(a: Any) -> str:
        h = hashlib.sha256(); h.update(np.ascontiguousarray(np.asarray(a)).tobytes()); return h.hexdigest()
    split_label_record = {
        "record_type": "seed_split_label_hashes", "seed": int(seed),
        "eval_pairs_sha256": _arr_sha(sd.eval_pairs), "outer_pairs_sha256": _arr_sha(sd.outer_pairs),
        "fold_train_pairs_sha256": [_arr_sha(sd.fold_train_pairs[f]) for f in range(c.CV_FOLDS)],
        "fold_val_pairs_sha256": [_arr_sha(sd.fold_val_pairs[f]) for f in range(c.CV_FOLDS)],
        "labels_sha256": {tname: {
            "eval": _arr_sha(sd.labels_for(tname, "eval", None)),
            "outer": _arr_sha(sd.labels_for(tname, "outer", None)),
            "fold_train": [_arr_sha(sd.labels_for(tname, f"fold{f}_train", None)) for f in range(c.CV_FOLDS)],
            "fold_val": [_arr_sha(sd.labels_for(tname, f"fold{f}_val", None)) for f in range(c.CV_FOLDS)],
        } for tname in tasks},
    }
    seed_conditions.append(split_label_record)
    for d in dims:
        for budget in budgets:
            tp0 = time.process_time()
            data_prep = p.prepare_fold_and_outer_designs(sd, d, budget)
            prep_cpu_s += (time.process_time() - tp0)
            for task in tasks:
                y_outer = sd.labels_for(task, "outer", budget)
                y_eval = sd.labels_for(task, "eval", None)
                y_fold_train = [sd.labels_for(task, f"fold{f}_train", budget) for f in range(c.CV_FOLDS)]
                y_fold_val = [sd.labels_for(task, f"fold{f}_val", None) for f in range(c.CV_FOLDS)]
                base_ctx = {"generation_seed": seed, "task": task, "dim": d, "budget": budget}
                out = p.evaluate_condition(data_prep, task, y_outer, y_eval, y_fold_train, y_fold_val,
                                           base_context=base_ctx, stats=seed_stats, fallback_records=seed_fb,
                                           include_matched_search=True)
                cond_cpu_s += float(out["condition_cpu_s"])
                cond_rec = {"seed": seed, "task": task, "dim": int(d), "budget": int(budget),
                            "selection": out["selection"], "condition_cpu_s": float(out["condition_cpu_s"]),
                            "pca_unique_m1_outer": int(data_prep["outer"]["pca_unique_m1"]),
                            "pca_unique_m2_outer": int(data_prep["outer"]["pca_unique_m2"]),
                            "pca_hashes": data_prep["pca_hashes"],
                            "cv_totals": out["selected_cv_totals"]}
                seed_conditions.append(cond_rec)
                nll_models = {}
                for mname in MODEL_ORDER:
                    if mname in out["models"]:
                        row = dict(out["models"][mname]); row["seed"] = int(seed)
                        seed_rows.append(row); nll_models[mname] = float(row["nll_mean"])
                seed_nll_map.setdefault(f"{task}|d{d}|n{budget}", {}).update({str(seed): nll_models})
    cpu_seed = float(time.process_time() - tc0)
    timing = {"wall_s": float(time.time() - ts0), "cpu_s": cpu_seed,
              "condition_cpu_s": float(cond_cpu_s), "data_prep_cpu_s": float(prep_cpu_s)}
    result = {"seed": int(seed), "rows": seed_rows, "conditions": seed_conditions,
              "seed_nll": seed_nll_map, "stats": seed_stats, "fallback_records": seed_fb, "timing": timing}
    if write_partial:
        c.write_json(Path(stage) / "experiment_v1/partial_seeds" / f"seed_{seed}_partial_v1.json", {
            "schema_version": "paper_a_a2s4_experiment_partial_seed_v1", "complete": True,
            "config_sha256": cfg_sha, "selected_design": selected_design, "seed": int(seed),
            "rows": seed_rows, "conditions": seed_conditions, "seed_nll": seed_nll_map,
            "stats": seed_stats, "fallback_records": seed_fb, "timing": timing,
        })
    return result


def run(stage: Path, public_receipt: Path, *, debug_max_seeds: int | None = None, workers: int = 4) -> dict[str, Any]:
    t_start = time.time()
    c.require_scope(stage)
    historical = c.verify_historical()
    cfg_path = WORKTREE / "acmmm/paper_a/A2S4_FROZEN_EXPERIMENT_CONFIG.json"
    freeze_path = c.PUBLIC_RECEIPT_DIR / "A2S4_PROTOCOL_FREEZE_RECEIPT.json"
    t1_path = c.PUBLIC_RECEIPT_DIR / "A2S4_TASK1_FIDELITY_RECEIPT.json"
    t2_path = c.PUBLIC_RECEIPT_DIR / "A2S4_TASK2_VERIFICATION_RECEIPT.json"
    pilot_path = c.PUBLIC_RECEIPT_DIR / "A2S4_RUNTIME_PILOT_RECEIPT.json"
    for pth in (cfg_path, freeze_path, t1_path, t2_path, pilot_path):
        if not pth.is_file():
            raise FileNotFoundError(f"Required frozen/verification artifact missing: {pth.name}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    t1 = json.loads(t1_path.read_text(encoding="utf-8")); t2 = json.loads(t2_path.read_text(encoding="utf-8"))
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "A2S4_TASK2_PROTOCOL_FROZEN_BEFORE_PILOT_AND_EVALUATION" or not freeze.get("all_validation_checks_passed"):
        raise ValueError("Freeze receipt invalid")
    if freeze.get("public_config_sha256") != c.sha256_file(cfg_path) or c.canonical_sha(cfg) != freeze.get("config_canonical_sha256"):
        raise ValueError("Frozen config hash mismatch")
    if t1.get("status") != "A2S4_TASK1_OFFICIAL_BENCHMARK_FIDELITY_VERIFIED" or not t1.get("all_checks_passed"):
        raise ValueError("Task1 fidelity not passed")
    if t2.get("status") != "A2S4_TASK2_MODELS_SELECTION_VERIFIED_BEFORE_FREEZE" or not t2.get("all_checks_passed"):
        raise ValueError("Task2 verification not passed")
    if pilot.get("status") != "A2S4_TASK3_RUNTIME_PILOT_COMPLETED":
        raise ValueError("Runtime pilot not completed")
    if cfg.get("task1_fidelity_receipt_sha256") != c.sha256_file(t1_path) or cfg.get("task2_verification_receipt_sha256") != c.sha256_file(t2_path):
        raise ValueError("Verification receipt links mismatch")
    if pilot.get("frozen_config_sha256") != c.sha256_file(cfg_path):
        raise ValueError("Pilot config link mismatch")
    selected_design = str(pilot["selected_design"])
    if selected_design not in ("FULL", "REDUCED"):
        raise ValueError("Unknown pilot-selected design")
    t3 = cfg["task3_prospective_experiment"]
    design = t3["full_design"] if selected_design == "FULL" else t3["reduced_design"]
    if debug_max_seeds is not None:
        design = dict(design); design["generation_seeds"] = list(design["generation_seeds"])[:int(debug_max_seeds)]
    seeds = [int(s) for s in design["generation_seeds"]]
    tasks = list(design["tasks"]); dims = [int(d) for d in design["dims"]]; budgets = [int(b) for b in design["budgets"]]
    max_budget = max(budgets)
    tcrit_primary = float(t3["statistical_procedure"]["t_critical_adjusted"])
    tcrit_sens = float(t3["statistical_procedure"]["t_critical_adjusted_sensitivity"])
    tcrit_unadj = float(t3["statistical_procedure"]["t_critical_unadjusted_95"])
    practical = float(t3["statistical_procedure"]["practical_superiority_threshold_nats"])
    stats_all = m._new_stats()
    fallback_records: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    all_conditions: list[dict[str, Any]] = []
    seed_nll: dict[str, Any] = {}
    stage_exp = Path(stage) / "experiment_v1"
    stage_exp.mkdir(parents=True, exist_ok=True)
    partial_dir = stage_exp / "partial_seeds"
    partial_dir.mkdir(parents=True, exist_ok=True)
    cfg_sha = c.sha256_file(cfg_path)
    timing_by_seed = {}
    total_condition_cpu = 0.0
    total_data_prep_cpu = 0.0
    pending_seeds: list[int] = []
    for seed in seeds:
        partial_path = partial_dir / f"seed_{seed}_partial_v1.json"
        part = None
        if partial_path.is_file() and debug_max_seeds is None:
            cand = json.loads(partial_path.read_text(encoding="utf-8"))
            if cand.get("config_sha256") == cfg_sha and cand.get("selected_design") == selected_design and cand.get("complete") is True:
                for _cr in cand.get("conditions", []):
                    _sel = _cr.get("selection", {}) if isinstance(_cr, dict) else {}
                    for _mn in ("C", "D"):
                        _sv = _sel.get(_mn) if isinstance(_sel, dict) else None
                        if isinstance(_sv, dict) and _sv.get("lambda_int") == "inf":
                            _sv["lambda_int"] = float("inf")
                part = cand
        if part is not None:
            all_rows.extend(part["rows"]); all_conditions.extend(part["conditions"])
            seed_nll[str(seed)] = part["seed_nll"]
            for k, v in part["stats"].items():
                if k == "max_iterations": stats_all[k] = max(int(stats_all.get(k, 0)), int(v))
                elif k == "max_grad_inf": stats_all[k] = max(float(stats_all.get(k, 0.0)), float(v))
                else: stats_all[k] = int(stats_all.get(k, 0)) + int(v)
            fallback_records.extend(part.get("fallback_records", []))
            timing_by_seed[str(seed)] = part.get("timing", {})
            total_condition_cpu += float(part.get("timing", {}).get("condition_cpu_s", 0.0))
            total_data_prep_cpu += float(part.get("timing", {}).get("data_prep_cpu_s", 0.0))
        else:
            pending_seeds.append(seed)
    if pending_seeds:
        tasks_args = [(seed, str(stage), design, cfg_sha, selected_design, debug_max_seeds is None) for seed in pending_seeds]
        if workers > 1 and len(pending_seeds) > 1:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            results_by_seed: dict[int, dict[str, Any]] = {}
            with ProcessPoolExecutor(max_workers=int(workers)) as ex:
                futs = {ex.submit(_process_one_seed, arg): arg[0] for arg in tasks_args}
                for fut in as_completed(futs):
                    res = fut.result(); results_by_seed[int(res["seed"])] = res
            ordered = [results_by_seed[int(s)] for s in pending_seeds]
        else:
            ordered = [_process_one_seed(arg) for arg in tasks_args]
        for res in ordered:
            seed = int(res["seed"])
            all_rows.extend(res["rows"]); all_conditions.extend(res["conditions"])
            seed_nll[str(seed)] = res["seed_nll"]
            for k, v in res["stats"].items():
                if k == "max_iterations": stats_all[k] = max(int(stats_all.get(k, 0)), int(v))
                elif k == "max_grad_inf": stats_all[k] = max(float(stats_all.get(k, 0.0)), float(v))
                else: stats_all[k] = int(stats_all.get(k, 0)) + int(v)
            fallback_records.extend(res["fallback_records"])
            timing_by_seed[str(seed)] = res["timing"]
            total_condition_cpu += float(res["timing"]["condition_cpu_s"])
            total_data_prep_cpu += float(res["timing"]["data_prep_cpu_s"])
    # Verify full coverage.
    condition_records_only = [r for r in all_conditions if r.get("record_type") != "seed_split_label_hashes"]
    expected_conditions = len(seeds) * len(tasks) * len(dims) * len(budgets)
    if len(condition_records_only) != expected_conditions:
        raise RuntimeError(f"Condition coverage mismatch: {len(condition_records_only)} != {expected_conditions}")
    expected_rows = expected_conditions * len(MODEL_ORDER)
    if len(all_rows) != expected_rows:
        raise RuntimeError(f"Model row coverage mismatch: {len(all_rows)} != {expected_rows}")
    condition_records_only = [r for r in all_conditions if r.get("record_type") != "seed_split_label_hashes"]
    split_label_records = [r for r in all_conditions if r.get("record_type") == "seed_split_label_hashes"]
    # Build condition-level model aggregate summaries.
    row_index = {(int(r["seed"]), r["task"], int(r["dim"]), int(r["budget"]), r["model"]): r for r in all_rows}
    condition_keys = [(int(s), t, int(d), int(b)) for s in seeds for t in tasks for d in dims for b in budgets]
    model_summary_rows = []
    for task in tasks:
        for d in dims:
            for budget in budgets:
                for mname in MODEL_ORDER:
                    vals = [row_index[(s, task, d, budget, mname)] for s in seeds]
                    rec = {"task": task, "dim": int(d), "budget": int(budget), "model": mname, "n_seeds": len(vals)}
                    for metric in ("nll_mean", "balanced_accuracy", "accuracy", "brier", "ece_10bin",
                                   "additive_l2_norm", "interaction_l2_norm", "parameter_count"):
                        arr = np.array([v[metric] for v in vals if v.get(metric) is not None], dtype=np.float64)
                        if arr.size:
                            rec[f"{metric}_mean"] = float(np.mean(arr)); rec[f"{metric}_sd"] = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
                    edf = [v["effective_df"] for v in vals if v.get("effective_df") is not None]
                    rec["effective_df_mean"] = float(np.mean(edf)) if edf else None
                    rec["solver_used_counts"] = dict(collections.Counter(str(v.get("solver_used")) for v in vals))
                    rec["fallback_single_class_count"] = int(sum(int(v.get("fallback_single_class", False)) for v in vals))
                    # selected penalty summary from condition selection records
                    concl = [cond for cond in condition_records_only if cond["seed"] in seeds and cond["task"] == task and int(cond["dim"]) == d and int(cond["budget"]) == budget]
                    if mname in ("A", "B", "U1", "U2", "E1", "E4", "F"):
                        sels = []
                        for con in concl:
                            sel = con["selection"][mname]
                            if mname == "F":
                                sel = {"family": sel["family"], "lambda": sel["lambda"]}
                            sels.append(sel)
                        rec["selected_summary"] = {"lambda_counts": dict(collections.Counter(str(x["lambda"]) for x in sels))}
                        if mname == "F":
                            rec["selected_summary"]["family_counts"] = dict(collections.Counter(x["family"] for x in sels))
                    elif mname in ("C", "D"):
                        sels = [con["selection"][mname] for con in concl]
                        rec["selected_summary"] = {
                            "lambda_add_counts": dict(collections.Counter(str(x["lambda_add"]) for x in sels)),
                            "lambda_int_counts": dict(collections.Counter("inf" if math.isinf(x["lambda_int"]) else str(x["lambda_int"]) for x in sels)),
                            "infinity_count": int(sum(1 for x in sels if math.isinf(x["lambda_int"]))),
                            "diagonal_equal_penalty_count": int(sum(1 for x in sels if x.get("is_diagonal_equal_penalty", False))),
                            "lower_boundary_count_add": int(sum(1 for x in sels if x["lambda_add"] == 0.01)),
                            "upper_boundary_count_add": int(sum(1 for x in sels if x["lambda_add"] == 100000.0)),
                        }
                    elif mname in ("A_matched", "B_matched", "F_matched"):
                        sels = []
                        for con in concl:
                            sel = con["selection"][mname]
                            if mname == "F_matched":
                                sel = {"family": sel["family"], "lambda": sel["lambda"]}
                            sels.append(sel)
                        rec["selected_summary"] = {"lambda_counts": dict(collections.Counter(str(x["lambda"]) for x in sels))}
                        if mname == "F_matched":
                            rec["selected_summary"]["family_counts"] = dict(collections.Counter(x["family"] for x in sels))
                    model_summary_rows.append(rec)
    # Paired seed-level contrasts.
    contrast_rows = []
    for task in tasks:
        for d in dims:
            for budget in budgets:
                for cname, comp in PRIMARY_CONTRASTS:
                    diffs = np.array([row_index[(s, task, d, budget, comp)]["nll_mean"] - row_index[(s, task, d, budget, "C")]["nll_mean"] for s in seeds], dtype=np.float64)
                    s_un = _paired_summary(diffs, tcrit_unadj, practical)
                    s_adj = _paired_summary(diffs, tcrit_primary, practical)
                    contrast_rows.append({"task": task, "dim": int(d), "budget": int(budget), "family": "primary",
                                          "contrast": cname, "comparator": comp,
                                          "unadjusted": s_un, "multiplicity_adjusted": s_adj,
                                          "status": s_adj["status"], "verdict_direction": s_adj["status"]})
                for cname, comp in SENSITIVITY_CONTRASTS:
                    diffs = np.array([row_index[(s, task, d, budget, comp)]["nll_mean"] - row_index[(s, task, d, budget, "C")]["nll_mean"] for s in seeds], dtype=np.float64)
                    s_un = _paired_summary(diffs, tcrit_unadj, practical)
                    s_adj = _paired_summary(diffs, tcrit_sens, practical)
                    contrast_rows.append({"task": task, "dim": int(d), "budget": int(budget), "family": "matched_search_sensitivity",
                                          "contrast": cname, "comparator": comp,
                                          "unadjusted": s_un, "multiplicity_adjusted": s_adj,
                                          "status": s_adj["status"], "verdict_direction": s_adj["status"]})
    # Structured verdicts.
    def _entry(contrast_name: str, family: str) -> dict[str, Any]:
        rows_c = [r for r in contrast_rows if r["family"] == family and r["contrast"] == contrast_name]
        statuses = [r["status"] for r in rows_c]
        by_task = {}
        for t in tasks:
            st = [r["status"] for r in rows_c if r["task"] == t]
            by_task[t] = {"counts": dict(collections.Counter(st)), "verdict": _verdict(st) if st else None}
        return {"n_conditions": len(rows_c), "counts": dict(collections.Counter(statuses)),
                "verdict": _verdict(statuses), "by_task": by_task,
                "conditions": [{"task": r["task"], "dim": r["dim"], "budget": r["budget"],
                                "mean_improvement_nats": r["multiplicity_adjusted"]["mean_improvement_nats"],
                                "ci_adjusted": [r["multiplicity_adjusted"]["ci_low"], r["multiplicity_adjusted"]["ci_high"]],
                                "status": r["status"]} for r in rows_c]}
    verdicts = {
        "1_generalization_separate_regularization_benefit_C_vs_B": _entry("C_vs_B_separate_regularization_benefit", "primary"),
        "2_genuine_predictive_interaction_utility_C_vs_A": _entry("C_vs_A_incremental_interaction_utility", "primary"),
        "3_dependence_exact_additive_fallback_C_vs_D": _entry("C_vs_D_exact_additive_fallback_contribution", "primary"),
        "4_competitiveness_restricted_rank_and_CV_selection": {
            "C_vs_E1_rank1": _entry("C_vs_E1_rank1_capacity_competitiveness", "primary"),
            "C_vs_E4_rank4": _entry("C_vs_E4_rank4_capacity_competitiveness", "primary"),
            "C_vs_F_conventional_selection": _entry("C_vs_F_conventional_selection_competitiveness", "primary"),
        },
        "matched_search_budget_sensitivity": {cn: _entry(cn, "matched_search_sensitivity") for cn, _ in SENSITIVITY_CONTRASTS},
    }
    # Selected penalty/fallback/norm diagnostics summary across all conditions.
    selection_summary = {
        "C": {"infinity_count": int(sum(1 for con in condition_records_only if con["selection"]["C"]["is_infinity_fallback"])),
              "diagonal_count": int(sum(1 for con in condition_records_only if con["selection"]["C"]["is_diagonal_equal_penalty"])),
              "lambda_add_counts": dict(collections.Counter(str(con["selection"]["C"]["lambda_add"]) for con in condition_records_only)),
              "lambda_int_counts": dict(collections.Counter("inf" if math.isinf(con["selection"]["C"]["lambda_int"]) else str(con["selection"]["C"]["lambda_int"]) for con in condition_records_only)),
              "total_conditions": len(condition_records_only)},
        "D": {"diagonal_count": int(sum(1 for con in condition_records_only if con["selection"]["D"]["is_diagonal_equal_penalty"])),
              "lambda_add_counts": dict(collections.Counter(str(con["selection"]["D"]["lambda_add"]) for con in condition_records_only)),
              "lambda_int_counts": dict(collections.Counter(str(con["selection"]["D"]["lambda_int"]) for con in condition_records_only)),
              "total_conditions": len(condition_records_only)},
        "F": {"family_counts": dict(collections.Counter(con["selection"]["F"]["family"] for con in condition_records_only))},
        "A": {"lambda_counts": dict(collections.Counter(str(con["selection"]["A"]["lambda"]) for con in condition_records_only))},
        "B": {"lambda_counts": dict(collections.Counter(str(con["selection"]["B"]["lambda"]) for con in condition_records_only))},
        "C_infinity_fraction": float(sum(1 for con in condition_records_only if con["selection"]["C"]["is_infinity_fallback"]) / len(condition_records_only)),
    }
    fb_by_type = dict(collections.Counter(str(r.get("type")) for r in fallback_records))
    process_self_cpu = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    worker_cpu_s = float(sum(float(v.get("cpu_s", 0.0)) for v in timing_by_seed.values()))
    total_process_cpu = process_self_cpu + worker_cpu_s
    wall_total = float(time.time() - t_start)
    if debug_max_seeds is not None:
        return {"debug": True, "selected_design": selected_design, "n_seeds": len(seeds), "rows": len(all_rows),
                "conditions": len(all_conditions), "wall_s": wall_total, "cpu_s": process_self_cpu,
                "stats": stats_all, "fallback_by_type": fb_by_type, "verdicts": verdicts,
                "sample_rows": all_rows[:3], "sample_conditions": all_conditions[:2]}
    # Save private arrays + JSON/fallback records and public receipt.
    npz_path = stage_exp / "prospective_arrays_private_v1.npz"
    json_path = stage_exp / "prospective_results_private_v1.json"
    fb_path = stage_exp / "solver_fallback_records_private_v1.json"
    for pth in (npz_path, json_path, fb_path, public_receipt):
        if Path(pth).exists():
            raise FileExistsError(f"Refusing to overwrite existing experiment output {pth}")
    # Build arrays for replay/verification: NLL/metrics by seed|task|dim|budget|model.
    arrs: dict[str, np.ndarray] = {}
    seed_list = seeds; task_list = tasks; dim_list = dims; budget_list = budgets
    for metric in ("nll_mean", "balanced_accuracy", "accuracy", "brier", "ece_10bin", "additive_l2_norm", "interaction_l2_norm", "parameter_count"):
        a = np.full((len(seeds), len(tasks), len(dims), len(budgets), len(MODEL_ORDER)), np.nan, dtype=np.float64)
        for si, s in enumerate(seeds):
            for ti, t in enumerate(tasks):
                for di, d in enumerate(dims):
                    for bi, b in enumerate(budgets):
                        for mi, mn in enumerate(MODEL_ORDER):
                            row = row_index[(s, t, d, b, mn)]
                            val = row.get(metric)
                            if val is not None:
                                a[si, ti, di, bi, mi] = float(val)
        arrs[f"metric_{metric}"] = a
    # Selected penalties C/D/A/B/F arrays
    def _selection_array(model_name: str, key: str) -> np.ndarray:
        out = np.empty((len(seeds), len(tasks), len(dims), len(budgets)), dtype=np.float64)
        for si, s in enumerate(seeds):
            for ti, t in enumerate(tasks):
                for di, d in enumerate(dims):
                    for bi, b in enumerate(budgets):
                        con = [cond for cond in condition_records_only if cond["seed"] == s and cond["task"] == t and int(cond["dim"]) == d and int(cond["budget"]) == b]
                        if len(con) != 1:
                            raise RuntimeError("Condition lookup failure for selection array")
                        out[si, ti, di, bi] = float(con[0]["selection"][model_name][key])
        return out
    arrs["selected_C_lambda_add"] = _selection_array("C", "lambda_add")
    arrs["selected_C_lambda_int"] = _selection_array("C", "lambda_int")
    arrs["selected_D_lambda_add"] = _selection_array("D", "lambda_add")
    arrs["selected_D_lambda_int"] = _selection_array("D", "lambda_int")
    np.savez_compressed(npz_path, **arrs)
    npz_sha = c.sha256_file(npz_path)
    c.write_json(fb_path, {"schema_version": "paper_a_a2s4_solver_fallback_records_private_v1", "records": fallback_records})
    fb_sha = c.sha256_file(fb_path)
    results = {
        "schema_version": "paper_a_a2s4_experiment_results_v1",
        "status": "A2S4_TASK3_EXPERIMENT_COMPLETED_PENDING_INDEPENDENT_REPLAY",
        "date": "2026-12-22",
        "official_synthetic_benchmark_only": True,
        "starting_head": c.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c.EXPECTED_SCOPE_SHA,
        "frozen_config_sha256": c.sha256_file(cfg_path),
        "frozen_config_canonical_sha256": freeze["config_canonical_sha256"],
        "protocol_freeze_receipt_sha256": c.sha256_file(freeze_path),
        "task1_fidelity_receipt_sha256": c.sha256_file(t1_path),
        "task2_verification_receipt_sha256": c.sha256_file(t2_path),
        "runtime_pilot_receipt_sha256": c.sha256_file(pilot_path),
        "executed_design": selected_design,
        "design_summary": {
            "tasks": tasks, "dims": dims, "budgets": budgets, "generation_seeds": seeds,
            "n_conditions_total": expected_conditions, "models": MODEL_ORDER,
            "pilot_selected_design": selected_design,
            "full_design": t3["full_design"], "reduced_design": t3["reduced_design"],
            "statistical_procedure": t3["statistical_procedure"],
            "practical_superiority_threshold_nats": practical,
            "outer_eval_pairs_per_seed": 4094,
            "source_dependence_note": "Inference uses 10 independent generation seeds as paired units; evaluation pairs sharing source images are averaged within seed and never treated as independent.",
        },
        "historical_status_preserved": {
            "gate_i": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET", "gate_d_scientifically_established": False,
            "a2l_final_classification": "NOT_QUALIFIED", "a2m_classification": "PARTIALLY_READY",
            "a2h_classification": "PARTIALLY_READY", "a2s1_status": "A2_S1_COMPLETE_VERIFIED_STOP_AFTER_A2S1",
            "a2s2_status": "A2_S2_COMPLETE_VERIFIED_STOP_AFTER_A2S2", "a2s2_decision": "SCREENING_DOES_NOT_PROGRESS",
            "a2s3_status": "A2_S3_COMPLETE_VERIFIED_STOP_AFTER_A2S3", "a2s3_recommendation": "INFORMATION_PRESERVING_REPRESENTATION_REVERSAL_ESTABLISHED",
            "a2s3r_status": "A2_S3R_COMPLETE_VERIFIED_STOP_AFTER_A2S3R", "a2s3r_classification": "REGULARIZATION_DEPENDENT",
            "preserved_receipt_hashes": {k: v for k, v in historical.items() if "A2S3" in k},
        },
        "condition_model_aggregate_table": model_summary_rows,
        "condition_rows": all_rows,
        "condition_selection_records": condition_records_only,
        "seed_split_label_hashes": split_label_records,
        "contrast_rows": contrast_rows,
        "structured_conclusions": verdicts,
        "selected_penalty_and_fallback_summary": selection_summary,
        "optimization_diagnostics": {
            "n_fits_total": int(stats_all["n_fits"]), "sum_iterations": int(stats_all["sum_iterations"]),
            "max_iterations": int(stats_all["max_iterations"]), "max_grad_inf": float(stats_all["max_grad_inf"]),
            "single_class_fallbacks": int(stats_all["single_class_fallbacks"]),
            "solver_fallbacks": int(stats_all["solver_fallbacks"]),
            "warm_start_fits": int(stats_all["warm_start_fits"]), "cold_start_fits": int(stats_all["cold_start_fits"]),
            "rank_fits": int(stats_all.get("rank_fits", 0)),
            "rank_init_svd_chosen": int(stats_all.get("rank_init_svd_chosen", 0)),
            "rank_init_random_chosen": int(stats_all.get("rank_init_random_chosen", 0)),
            "fallback_record_counts_by_type": fb_by_type,
            "fallback_records_total": len(fallback_records),
            "full_records_private_relative_name": "experiment_v1/solver_fallback_records_private_v1.json",
        },
        "timing_summary": {
            "condition_cpu_s": float(total_condition_cpu), "data_prep_cpu_s": float(total_data_prep_cpu),
            "by_seed": timing_by_seed, "parent_process_cpu_s": process_self_cpu,
            "worker_process_cpu_s": worker_cpu_s, "total_process_cpu_s": total_process_cpu,
            "process_self_cpu_s": total_process_cpu, "workers": int(workers),
            "wall_s": wall_total, "gpu_hours": 0.0,
        },
        "private_results_arrays_sha256": npz_sha,
        "private_solver_fallback_records_sha256": fb_sha,
        "private_results_arrays_relative_name": "experiment_v1/prospective_arrays_private_v1.npz",
        "stop_boundary": cfg["stop_boundary"],
    }
    c.write_json(json_path, results)
    json_sha = c.sha256_file(json_path)
    public = dict(results)
    public["schema_version"] = "paper_a_a2s4_experiment_results_receipt_v1"
    public["private_results_json_sha256"] = json_sha
    public.pop("private_results_arrays_relative_name", None)
    public.pop("condition_rows", None)
    public.pop("condition_selection_records", None)
    public.pop("seed_split_label_hashes", None)
    public["public_safe_omission_note"] = "Per-seed condition rows, detailed CV matrices/selection records and split/label hash records are retained in the external private results JSON; public receipt carries aggregate tables, contrasts/verdicts, hashes and diagnostics."
    public["optimization_diagnostics"] = dict(results["optimization_diagnostics"])
    public["optimization_diagnostics"].pop("full_records_private_relative_name", None)
    c.write_json(public_receipt, public)
    c.write_versioned_log(Path(stage) / "logs_v1", "a2s4_experiment_formal_run", json.dumps({
        "status": public["status"], "executed_design": selected_design,
        "verdicts": {k: (v.get("verdict") if isinstance(v, dict) and "verdict" in v else None) for k, v in verdicts.items() if k != "4_competitiveness_restricted_rank_and_CV_selection"},
        "n_rows": len(all_rows), "n_conditions": len(condition_records_only),
        "cpu_seconds": process_self_cpu, "wall_seconds": wall_total,
        "receipt_sha256": c.sha256_file(public_receipt), "private_npz_sha256": npz_sha,
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=c.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=c.PUBLIC_RECEIPT_DIR / "A2S4_EXPERIMENT_RESULTS_RECEIPT.json")
    parser.add_argument("--debug-max-seeds", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        out = run(args.stage_root, args.public_receipt, debug_max_seeds=args.debug_max_seeds, workers=(1 if args.debug_max_seeds is not None else args.workers))
        if args.debug_max_seeds is not None:
            print(json.dumps({k: (v if k not in ("rows", "conditions", "sample_rows", "sample_conditions") else len(v) if isinstance(v, list) else v) for k, v in out.items() if k != "verdicts"}, indent=2))
            print("VERDICTS", json.dumps({k: (v.get("verdict") if isinstance(v, dict) and "verdict" in v else "nested") for k, v in out["verdicts"].items()}, indent=2))
        else:
            print(json.dumps({"status": out["status"], "executed_design": out["executed_design"],
                              "verdicts": {k: (v.get("verdict") if isinstance(v, dict) and "verdict" in v else "nested") for k, v in out["structured_conclusions"].items() if k != "4_competitiveness_restricted_rank_and_CV_selection"},
                              "receipt_sha256": c.sha256_file(args.public_receipt)}, indent=2))
    except Exception:
        log = c.write_versioned_log(Path(args.stage_root) / "logs_v1", "a2s4_experiment_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": log.name}))
        raise


if __name__ == "__main__":
    main()

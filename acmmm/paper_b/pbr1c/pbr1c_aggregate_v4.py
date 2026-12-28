#!/usr/bin/env python3
"""PB-R1C v4 aggregation (deterministic Haswell OpenBLAS + NumPy AVX2/X86_V3 feature limit; corrected diagnostic metric names): teacher audit reference, teacher representation grid,
teacher probability variants, teacher/student probability metrics, residual
teacher advantages, interactions, participant-paired bootstrap CIs, JSON/CSV.

Reads cached rotation/teacher artifacts only; no model fitting/scoring here.
"""
from __future__ import annotations

import collections
import csv
import json
import math
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"
os.environ["FLEXIBLAS"] = "openblas"
os.environ["NPY_DISABLE_CPU_FEATURES"] = "X86_V4,AVX512_ICL,AVX512_SPR"

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr1c_common_v2 as B  # noqa: E402

CORE_METRICS = B.CORE_METRICS
BOOT_METRICS = B.BOOT_METRICS


def numerical_environment():
    return {
        "OPENBLAS_CORETYPE": os.environ.get("OPENBLAS_CORETYPE"),
        "FLEXIBLAS": os.environ.get("FLEXIBLAS"),
        "NPY_DISABLE_CPU_FEATURES": os.environ.get("NPY_DISABLE_CPU_FEATURES"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
    }


def main():
    t0 = time.perf_counter()
    if (os.environ.get("OPENBLAS_CORETYPE") != "Haswell" or
            os.environ.get("FLEXIBLAS") != "openblas" or
            os.environ.get("NPY_DISABLE_CPU_FEATURES") != "X86_V4,AVX512_ICL,AVX512_SPR"):
        raise RuntimeError("deterministic BLAS/NumPy-CPU environment not set")
    proto = B.load_json(B.PROTOCOL_PATH)
    proto_sha = B.sha256_file(B.PROTOCOL_PATH)
    teacher_audit = B.load_json(B.TEACHER_AUDIT_PATH)
    rotations = {}
    for r in range(B.N_ROTATIONS):
        rd = B.load_json(os.path.join(B.PRIVATE_ROOT, "rotations", f"rot{r}.json"))
        if rd.get("rotation") != r or rd.get("protocol_sha256") != proto_sha:
            raise RuntimeError(f"rotation metadata mismatch {r}")
        rotations[r] = rd

    # ---- Student cell units ----
    stu_units = collections.defaultdict(lambda: collections.defaultdict(list))
    for r, rd in rotations.items():
        eval_ps = A_eval_ps = rd["roles"]["eval"]
        for c in rd.get("new_cells", []) + rd.get("reused_cells", []):
            cond = c["condition_key"]
            trep = B.TEACHER_REP_ALIASES.get(c["teacher_representation"], c["teacher_representation"])
            variant = c.get("teacher_variant", "original")
            srep = c["student_representation"]
            method = c["method"]
            key = (cond, trep, variant, srep, method)
            for seed in c["seeds"]:
                for p, met in c["metrics_by_participant"].items():
                    stu_units[key][p].append(met)

    # ---- Teacher eval-video units ----
    tea_units = collections.defaultdict(lambda: collections.defaultdict(list))
    tea_target_units = collections.defaultdict(list)
    for r, rd in rotations.items():
        for cond, d1 in rd["teacher_eval_metrics_by_condition"].items():
            for trep, d2 in d1.items():
                for variant, d3 in d2.items():
                    key = (cond, trep, variant)
                    for p, met in d3.items():
                        tea_units[key][p].append(met)
        for key_str, diag in rd["teacher_target_diagnostics"].items():
            cond, trep, variant = key_str.split("|")
            tea_target_units[(cond, trep, variant)].append(diag)

    def build_pmeans(units, expected_units, source_name):
        out = {}
        for key, pmap in sorted(units.items()):
            if set(pmap.keys()) != set(B.PARTICIPANTS):
                raise RuntimeError(f"missing participants {source_name} {key}")
            counts = {p: len(v) for p, v in pmap.items()}
            if any(v != expected_units for v in counts.values()):
                raise RuntimeError(f"unit count mismatch {source_name} {key}: {set(counts.values())}")
            pm = {}
            for p in B.PARTICIPANTS:
                recs = pmap[p]
                rec = {m: float(np.mean([x[m] for x in recs])) for m in CORE_METRICS}
                rec["per_class"] = {
                    str(c): {sub: float(np.mean([x["per_class"][str(c)][sub] for x in recs]))
                             for sub in ("precision", "recall", "f1", "support")}
                    for c in range(B.NUM_CLASSES)
                }
                for f in B.DIAG_FIELDS:
                    if f in recs[0]:
                        rec[f] = float(np.mean([x[f] for x in recs]))
                pm[p] = rec
            out[key] = pm
        return out

    stu_pm = build_pmeans(stu_units, 20, "student")
    tea_pm = build_pmeans(tea_units, 4, "teacher")

    def summarize_pm(pm):
        out = {
            "metrics": {m: B.summary_stats([pm[p][m] for p in B.PARTICIPANTS]) for m in CORE_METRICS},
            "per_class": {
                str(c): {sub: B.summary_stats([pm[p]["per_class"][str(c)][sub] for p in B.PARTICIPANTS])
                         for sub in ("precision", "recall", "f1", "support")}
                for c in range(B.NUM_CLASSES)
            },
            "n_participants": len(B.PARTICIPANTS),
        }
        for f in B.DIAG_FIELDS:
            if f in pm[B.PARTICIPANTS[0]]:
                out["diagnostics"] = out.get("diagnostics", {})
                out["diagnostics"][f] = B.summary_stats([pm[p][f] for p in B.PARTICIPANTS])
        return out

    student_agg = {}
    for key, pm in stu_pm.items():
        cond, trep, variant, srep, method = key
        student_agg.setdefault(cond, {}).setdefault(trep, {}).setdefault(variant, {}).setdefault(srep, {})[method] = summarize_pm(pm)
    teacher_agg = {}
    for key, pm in tea_pm.items():
        cond, trep, variant = key
        teacher_agg.setdefault(cond, {}).setdefault(trep, {})[variant] = summarize_pm(pm)

    # teacher target diagnostics aggregate
    teacher_target_summary = {}
    for (cond, trep, variant), recs in sorted(tea_target_units.items()):
        fields = [k for k in recs[0].keys() if k != "n_rows"]
        if len(recs) != 17:
            raise RuntimeError(f"teacher diag rotation count mismatch {cond}|{trep}|{variant}: {len(recs)}")
        teacher_target_summary.setdefault(cond, {}).setdefault(trep, {})[variant] = {
            "n_rotations": len(recs),
            "n_rows_total": int(sum(int(x["n_rows"]) for x in recs)),
            **{f: {"mean": float(np.mean([float(x[f]) for x in recs])),
                   "min": float(np.min([float(x[f]) for x in recs])),
                   "max": float(np.max([float(x[f]) for x in recs])),
                   "std": float(np.std([float(x[f]) for x in recs], ddof=1))}
               for f in fields},
        }

    # ---- Contrast definitions ----
    contrasts_def = []

    def add(name, category, terms):
        contrasts_def.append({"name": name, "category": category,
                              "terms": [{"source": s, "key": list(k), "coef": float(c)} for s, k, c in terms]})

    all_teachers = B.TEACHERS_TASK2
    ref_teacher = "pca16_standardized"
    # 1 paired vs shuffled
    for cond in B.CONDITIONS:
        for trep in all_teachers:
            for srep in B.STUDENT_REPS:
                add(f"paired_minus_shuffled_{cond}_T{trep}_S{srep}", "paired_shuffled",
                    [("student", (cond, trep, "original", srep, "soft_distill_converged"), 1.0),
                     ("student", (cond, trep, "original", srep, "soft_distill_converged_shuffled"), -1.0)])
    # 2 teacher representation pairs
    for cond in B.CONDITIONS:
        for srep in B.STUDENT_REPS:
            for i in range(len(all_teachers)):
                for j in range(i + 1, len(all_teachers)):
                    ta, tb = all_teachers[i], all_teachers[j]
                    add(f"teacher_{ta}_minus_{tb}_{cond}_S{srep}", "teacher_representation",
                        [("student", (cond, ta, "original", srep, "soft_distill_converged"), 1.0),
                         ("student", (cond, tb, "original", srep, "soft_distill_converged"), -1.0)])
    # 3 student representation effects
    for cond in B.CONDITIONS:
        for trep in all_teachers:
            add(f"student_native_minus_pca16_{cond}_T{trep}", "student_representation",
                [("student", (cond, trep, "original", "native", "soft_distill_converged"), 1.0),
                 ("student", (cond, trep, "original", "pca16", "soft_distill_converged"), -1.0)])
    # 4 teacher x student interactions vs reference teacher
    for cond in B.CONDITIONS:
        for ta in ("native", "pca16_unscaled", "pca32_standardized"):
            add(f"interaction_teacher_{ta}_vs_{ref_teacher}_x_student_{cond}", "teacher_student_interaction",
                [("student", (cond, ta, "original", "native", "soft_distill_converged"), 1.0),
                 ("student", (cond, ref_teacher, "original", "native", "soft_distill_converged"), -1.0),
                 ("student", (cond, ta, "original", "pca16", "soft_distill_converged"), -1.0),
                 ("student", (cond, ref_teacher, "original", "pca16", "soft_distill_converged"), 1.0)])
    # 5 teacher variant effects vs original (native/PCA16 teachers)
    for cond in B.CONDITIONS:
        for trep in B.TEACHERS_TASK3:
            for variant in B.TEACHER_VARIANTS_TASK3:
                for srep in B.STUDENT_REPS:
                    add(f"teacher_variant_{variant}_minus_original_{cond}_T{trep}_S{srep}", "teacher_variant",
                        [("student", (cond, trep, variant, srep, "soft_distill_converged"), 1.0),
                         ("student", (cond, trep, "original", srep, "soft_distill_converged"), -1.0)])
    # 6 variant x teacher interaction
    for cond in B.CONDITIONS:
        for variant in B.TEACHER_VARIANTS_TASK3:
            for srep in B.STUDENT_REPS:
                add(f"interaction_variant_{variant}_x_teacher_{cond}_S{srep}", "variant_teacher_interaction",
                    [("student", (cond, "pca16_standardized", variant, srep, "soft_distill_converged"), 1.0),
                     ("student", (cond, "pca16_standardized", "original", srep, "soft_distill_converged"), -1.0),
                     ("student", (cond, "native", variant, srep, "soft_distill_converged"), -1.0),
                     ("student", (cond, "native", "original", srep, "soft_distill_converged"), 1.0)])
    # 7 variant x student interaction
    for cond in B.CONDITIONS:
        for trep in B.TEACHERS_TASK3:
            for variant in B.TEACHER_VARIANTS_TASK3:
                add(f"interaction_variant_{variant}_x_student_{cond}_T{trep}", "variant_student_interaction",
                    [("student", (cond, trep, variant, "native", "soft_distill_converged"), 1.0),
                     ("student", (cond, trep, "original", "native", "soft_distill_converged"), -1.0),
                     ("student", (cond, trep, variant, "pca16", "soft_distill_converged"), -1.0),
                     ("student", (cond, trep, "original", "pca16", "soft_distill_converged"), 1.0)])
    # 8 residual teacher advantages (teacher eval video - student eval IMU paired metrics)
    for cond in B.CONDITIONS:
        for trep in all_teachers:
            ident_variants = ["original"]
            add(f"residual_teacher_advantage_{cond}_T{trep}_original_Snative", "residual_teacher_advantage",
                [("teacher", (cond, trep, "original"), 1.0),
                 ("student", (cond, trep, "original", "native", "soft_distill_converged"), -1.0)])
            add(f"residual_teacher_advantage_{cond}_T{trep}_original_Spca16", "residual_teacher_advantage",
                [("teacher", (cond, trep, "original"), 1.0),
                 ("student", (cond, trep, "original", "pca16", "soft_distill_converged"), -1.0)])
        for trep in B.TEACHERS_TASK3:
            for variant in B.TEACHER_VARIANTS_TASK3:
                for srep in B.STUDENT_REPS:
                    add(f"residual_teacher_advantage_{cond}_T{trep}_{variant}_S{srep}", "residual_teacher_advantage",
                        [("teacher", (cond, trep, variant), 1.0),
                         ("student", (cond, trep, variant, srep, "soft_distill_converged"), -1.0)])

    def get_vec(source, key, metric):
        if source == "student":
            pm = stu_pm[tuple(key)]
        elif source == "teacher":
            pm = tea_pm[tuple(key)]
        else:
            raise KeyError(source)
        return np.asarray([pm[p][metric] for p in B.PARTICIPANTS], dtype=np.float64)

    boot_idx = {m: i + 1 for i, m in enumerate(BOOT_METRICS)}
    paired = {}
    for idx, cdef in enumerate(contrasts_def, start=1):
        out_m = {}
        for metric in BOOT_METRICS:
            vec = np.zeros(len(B.PARTICIPANTS), dtype=np.float64)
            for t in cdef["terms"]:
                vec = vec + float(t["coef"]) * get_vec(t["source"], t["key"], metric)
            key_rng = [B.BOOTSTRAP_RNG_BASE, idx, boot_idx[metric]]
            res = B.bootstrap_paired(vec, np.zeros_like(vec), key_rng)
            if len(cdef["terms"]) == 2 and cdef["terms"][0]["coef"] == 1.0 and cdef["terms"][1]["coef"] == -1.0:
                va = get_vec(cdef["terms"][0]["source"], cdef["terms"][0]["key"], metric)
                vb = get_vec(cdef["terms"][1]["source"], cdef["terms"][1]["key"], metric)
                res["a_mean"] = float(np.mean(va)); res["b_mean"] = float(np.mean(vb))
            out_m[metric] = res
        paired[cdef["name"]] = {
            "category": cdef["category"], "terms": cdef["terms"],
            "comparison_index": idx,
            "bootstrap_keys": {m: [B.BOOTSTRAP_RNG_BASE, idx, boot_idx[m]] for m in BOOT_METRICS},
            "metrics": out_m,
        }

    # ---- Solver diagnostics over new fits ----
    solver_recs = []
    for r, rd in rotations.items():
        for fid, meta in rd["fit_metadata"].items():
            solver_recs.append({
                "rotation": r, "fit_id": fid,
                "converged": bool(meta["converged"]),
                "grad_inf_norm": float(meta["grad_inf_norm"]),
                "objective": float(meta["objective"]),
                "gtol": float(meta["gtol"]),
                "lbfgs_nit": int(meta["lbfgs"]["nit"]),
                "newton_iters": int(meta["newton"]["iterations"]),
                "newton_cg_iters": int(meta["newton"]["cg_iterations_total"]),
                "solver_cpu_s": float(meta["solver_cpu_s"]),
                "method": meta["method"], "teacher": meta["teacher_representation"],
                "variant": meta["teacher_variant"], "student": meta["student_representation"],
                "condition": meta["condition_key"],
                "silent": bool(meta.get("silent_iteration_limit_acceptance", False)),
            })

    def stat_list(vals):
        v = np.asarray(vals, dtype=np.float64)
        return {"min": float(np.min(v)), "median": float(np.median(v)),
                "max": float(np.max(v)), "mean": float(np.mean(v)), "sum": float(np.sum(v))}

    solver_groups = collections.defaultdict(list)
    for x in solver_recs:
        gk = f"{x['condition']}|{x['teacher']}|{x['variant']}|{x['student']}|{x['method']}"
        solver_groups[gk].append(x)
    solver_summary = {
        "n_new_fits": len(solver_recs),
        "n_converged": int(sum(1 for x in solver_recs if x["converged"])),
        "all_converged": bool(all(x["converged"] for x in solver_recs)),
        "any_silent_iteration_limit_acceptance": bool(any(x["silent"] for x in solver_recs)),
        "gtol": B.SOLVER_GTOL,
        "max_grad_inf_norm": float(max(x["grad_inf_norm"] for x in solver_recs)),
        "grad_inf_norm_stats": stat_list([x["grad_inf_norm"] for x in solver_recs]),
        "objective_stats": stat_list([x["objective"] for x in solver_recs]),
        "lbfgs_nit_stats": stat_list([x["lbfgs_nit"] for x in solver_recs]),
        "newton_iters_stats": stat_list([x["newton_iters"] for x in solver_recs]),
        "newton_cg_iters_stats": stat_list([x["newton_cg_iters"] for x in solver_recs]),
        "solver_cpu_s_total": float(sum(x["solver_cpu_s"] for x in solver_recs)),
        "groups": {},
    }
    for gk, recs in sorted(solver_groups.items()):
        solver_summary["groups"][gk] = {
            "n_fits": len(recs), "all_converged": bool(all(x["converged"] for x in recs)),
            "max_grad_inf_norm": float(max(x["grad_inf_norm"] for x in recs)),
            "lbfgs_nit_max": int(max(x["lbfgs_nit"] for x in recs)),
            "lbfgs_nit_mean": float(np.mean([x["lbfgs_nit"] for x in recs])),
            "newton_iters_max": int(max(x["newton_iters"] for x in recs)),
            "newton_iters_mean": float(np.mean([x["newton_iters"] for x in recs])),
            "newton_cg_iters_total": int(sum(x["newton_cg_iters"] for x in recs)),
            "cpu_s_sum": float(sum(x["solver_cpu_s"] for x in recs)),
        }
    self_checks = [rd["solver_self_check"] for rd in rotations.values()]
    solver_summary["objective_gradient_self_check"] = {
        "n_rotations": len(self_checks),
        "all_passed": bool(all(x["passed"] for x in self_checks)),
        "max_gradient_fd_diff": float(max(x["gradient_max_abs_diff_central_fd"] for x in self_checks)),
        "max_directional_diff": float(max(x["directional_abs_diff"] for x in self_checks)),
        "max_objective_diff": float(max(x["objective_max_abs_diff_formula"] for x in self_checks)),
    }
    # Reuse parity summary
    rps = [rd["reused_pbr1br_parity"] for rd in rotations.values()]
    reuse_summary = {
        "all_rotations_predictions_exact": bool(all(x["predictions_all_exact"] for x in rps)),
        "all_rotations_core_metrics_close": bool(all(x["core_metrics_all_close"] for x in rps)),
        "reused_cells_checked_total": int(sum(x["n_reused_cells_checked"] for x in rps)),
        "reused_fits_checked_total": int(sum(x["n_reused_fits_checked"] for x in rps)),
        "max_core_metric_diff": float(max(x["max_core_metric_diff"] for x in rps)),
    }
    rt = [rd["runtime"] for rd in rotations.values()]
    runtime_summary = {
        "rotation_wall_s_sum": float(sum(x["wall_s"] for x in rt)),
        "rotation_cpu_s_sum": float(sum(x["cpu_s"] for x in rt)),
        "rotation_wall_s_mean_max": [float(np.mean([x["wall_s"] for x in rt])),
                                     float(np.max([x["wall_s"] for x in rt]))],
        "rotation_cpu_s_mean_max": [float(np.mean([x["cpu_s"] for x in rt])),
                                    float(np.max([x["cpu_s"] for x in rt]))],
        "peak_rss_bytes_max": int(max(x["peak_rss_bytes"] for x in rt)),
        "total_new_fits": int(sum(rd["counts"]["n_new_fits"] for rd in rotations.values())),
        "total_new_cells": int(sum(rd["counts"]["n_new_cells"] for rd in rotations.values())),
        "total_reused_cells": int(sum(rd["counts"]["n_reused_cells"] for rd in rotations.values())),
    }

    results = {
        "schema": "pbr1c-public-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": proto_sha,
        "numerical_environment": numerical_environment(),
        "pbr1a_protocol_sha256": B.PBR1A_PROTOCOL_SHA,
        "pbr1b_protocol_sha256": B.PBR1B_PROTOCOL_SHA,
        "pbr1br_protocol_sha256": B.PBR1BR_PROTOCOL_SHA,
        "base_head": proto.get("base_head"),
        "stage": "PB-R1C teacher transferability diagnostics",
        "teacher_audit_reference": {
            "path": os.path.relpath(B.TEACHER_AUDIT_PATH, B.REPO_ROOT),
            "sha256": B.sha256_file(B.TEACHER_AUDIT_PATH),
            "status": teacher_audit.get("status"),
            "passed": teacher_audit.get("passed"),
        },
        "definitions": {
            "primary_metric": "participant-averaged macro-F1 over fixed 19 classes zero_division=0",
            "probability_metrics": {
                "nll": "-mean log(max(Q[y],1e-12))",
                "brier": "mean sum_k (Q_k - 1[y=k])^2",
                "entropy": "mean normalized Shannon entropy H(Q_i)/log(19)",
                "background_mass": "mean softmax probability of background class 0 on evaluation modality rows",
                "ece_10bin": "10 equal-width top-label confidence-bin expected calibration error",
            },
            "hierarchy": "student participant mean over 4 eval rotations x 5 seeds =20 units; teacher eval-video participant mean over 4 eval rotations; equal-participant aggregate across17",
            "bootstrap": {"draws": 10000, "paired": True,
                          "rng": "numpy PCG64 SeedSequence([20261229, comparison_index, metric_index])",
                          "metric_order": BOOT_METRICS,
                          "resample": "17 participant indices with replacement; paired difference of participant means; linear 2.5/97.5 percentiles descriptive CI"},
            "teacher_grid": "native, PCA16 unscaled, PCA16 standardized, PCA32 standardized; uniform 3/10/30 min + all_pair; students native/PCA16; matched shuffled controls for all four teacher representations (original native/PCA16 standardized controls reused from PB-R1B-R)",
            "teacher_variants": "native/PCA16-standardized teachers: original; hard pseudo-labels = one-hot teacher argmax on selected anchor videos; source-only participant-cross-fitted temperature calibration = leave-one-source-participant-out temperature fit on 4 labeled video-only participants, target T = arithmetic mean of 5 fold temperatures, logits/T applied; bidirectional background-logit mean matching = class-0 logit shift on selected anchor videos matching each teacher's mean class-0 logit to the other teacher's mean in both directions (native->PCA16 and PCA16->native); no anchor/eval target labels used",
            "residual_teacher_advantage": "teacher eval-video metric minus paired student eval-IMU metric for same teacher representation/variant and condition, participant-paired",
            "interactions": "teacher-representation x student-representation; teacher-variant x teacher; teacher-variant x student; participant-paired difference-in-differences",
            "solver": "inherited PB-R1B-R gauge-fixed block-preconditioned Newton-CG solver v2; unchanged soft-distillation objective and C=1; strict grad_inf<=1e-8 on every new student fit",
        },
        "student_aggregate": student_agg,
        "teacher_eval_video_aggregate": teacher_agg,
        "teacher_target_diagnostics_selected_anchor": teacher_target_summary,
        "contrasts": paired,
        "solver_diagnostics": solver_summary,
        "reused_pbr1br_parity": reuse_summary,
        "runtime_summary": runtime_summary,
        "limitations": [
            "Development-cohort processed WEAR features sbj_1..17 only; no sbj_0/sealed/test data.",
            "Exploratory diagnostics only; no confirmatory gates, no target-label tuning or retrospective gate changes.",
            "Processed I3D features used as given; upstream receptive-field/flow/normalization remains UNVERIFIED.",
            "Teacher logistic training inherits PB-R1A sklearn lbfgs tol=1e-4; Task-1 audit reports raw and sklearn-scaled teacher gradients explicitly; strict grad<=1e-8 is enforced on every new soft-distillation student fit.",
            "Student participant bootstrap treats 17 participant means as units; repeated rotations/seeds reuse participants and overlapping pools.",
            "Teacher eval-video metrics are privileged references, not label-free transfer; anchor/eval target labels are never used for teacher fitting, scaling, calibration or variant construction.",
        ],
    }
    out_json = os.path.join(B.PUBLIC_ROOT, "PB_R1C_RESULTS.json")
    B.save_json_atomic(out_json, results)
    priv = {
        "schema": "pbr1c-participant-means-private-v1",
        "protocol_sha256": proto_sha,
        "participant_means": {
            "student": {"|".join(k): v for k, v in stu_pm.items()},
            "teacher": {"|".join(k): v for k, v in tea_pm.items()},
        },
    }
    B.save_json_atomic(os.path.join(B.PRIVATE_ROOT, "aggregated", "participant_means_private.json"), priv)

    # ---- CSV ----
    csv_path = os.path.join(B.PUBLIC_ROOT, "CMJ_PBR1C_COMPARISON_TABLE.csv")
    cols = ["record_type", "category", "condition", "teacher_representation", "teacher_variant",
            "student_representation", "method", "comparator", "metric", "class_id", "field",
            "mean", "std", "sem", "median", "min", "max", "n_participants", "diff_mean",
            "ci95_low", "ci95_high", "positive", "negative", "zero", "comparison_index", "notes"]
    rows = []

    def add_agg_rows(record_type, section, agg_struct):
        if section == "student":
            for cond, d1 in agg_struct.items():
                for trep, d2 in d1.items():
                    for variant, d3 in d2.items():
                        for srep, d4 in d3.items():
                            for method, obj in d4.items():
                                for metric in CORE_METRICS:
                                    st = obj["metrics"][metric]
                                    rows.append({
                                        "record_type": record_type, "category": "student", "condition": cond,
                                        "teacher_representation": trep, "teacher_variant": variant,
                                        "student_representation": srep, "method": method, "comparator": "",
                                        "metric": metric, "class_id": "", "field": "",
                                        "mean": st["mean"], "std": st["std"], "sem": st["sem"],
                                        "median": st["median"], "min": st["min"], "max": st["max"],
                                        "n_participants": st["n_participants"], "diff_mean": "",
                                        "ci95_low": "", "ci95_high": "", "positive": "", "negative": "",
                                        "zero": "", "comparison_index": "", "notes": "",
                                    })
                                if "diagnostics" in obj:
                                    for f, st in obj["diagnostics"].items():
                                        rows.append({
                                            "record_type": "diagnostic", "category": "student",
                                            "condition": cond, "teacher_representation": trep,
                                            "teacher_variant": variant, "student_representation": srep,
                                            "method": method, "comparator": "", "metric": f, "class_id": "",
                                            "field": f, "mean": st["mean"], "std": st["std"], "sem": st["sem"],
                                            "median": st["median"], "min": st["min"], "max": st["max"],
                                            "n_participants": st["n_participants"], "diff_mean": "",
                                            "ci95_low": "", "ci95_high": "", "positive": "", "negative": "",
                                            "zero": "", "comparison_index": "", "notes": "",
                                        })
                                if method == "soft_distill_converged":
                                    for c in range(B.NUM_CLASSES):
                                        cs = str(c)
                                        for sub in ("precision", "recall", "f1"):
                                            st = obj["per_class"][cs][sub]
                                            rows.append({
                                                "record_type": "per_class", "category": "student",
                                                "condition": cond, "teacher_representation": trep,
                                                "teacher_variant": variant, "student_representation": srep,
                                                "method": method, "comparator": "", "metric": sub,
                                                "class_id": c, "field": "", "mean": st["mean"],
                                                "std": st["std"], "sem": st["sem"], "median": st["median"],
                                                "min": st["min"], "max": st["max"],
                                                "n_participants": st["n_participants"], "diff_mean": "",
                                                "ci95_low": "", "ci95_high": "", "positive": "", "negative": "",
                                                "zero": "", "comparison_index": "",
                                                "notes": f"support_mean={obj['per_class'][cs]['support']['mean']:.4f}" if sub == "f1" else "",
                                            })
        else:
            for cond, d1 in agg_struct.items():
                for trep, d2 in d1.items():
                    for variant, obj in d2.items():
                        for metric in CORE_METRICS:
                            st = obj["metrics"][metric]
                            rows.append({
                                "record_type": record_type, "category": "teacher", "condition": cond,
                                "teacher_representation": trep, "teacher_variant": variant,
                                "student_representation": "", "method": "teacher_eval_video",
                                "comparator": "", "metric": metric, "class_id": "", "field": "",
                                "mean": st["mean"], "std": st["std"], "sem": st["sem"],
                                "median": st["median"], "min": st["min"], "max": st["max"],
                                "n_participants": st["n_participants"], "diff_mean": "", "ci95_low": "",
                                "ci95_high": "", "positive": "", "negative": "", "zero": "",
                                "comparison_index": "", "notes": "",
                            })
                        if "diagnostics" in obj:
                            for f, st in obj["diagnostics"].items():
                                rows.append({
                                    "record_type": "diagnostic", "category": "teacher", "condition": cond,
                                    "teacher_representation": trep, "teacher_variant": variant,
                                    "student_representation": "", "method": "teacher_eval_video",
                                    "comparator": "", "metric": f, "class_id": "", "field": f,
                                    "mean": st["mean"], "std": st["std"], "sem": st["sem"],
                                    "median": st["median"], "min": st["min"], "max": st["max"],
                                    "n_participants": st["n_participants"], "diff_mean": "",
                                    "ci95_low": "", "ci95_high": "", "positive": "", "negative": "",
                                    "zero": "", "comparison_index": "", "notes": "",
                                })

    add_agg_rows("summary", "student", student_agg)
    add_agg_rows("summary", "teacher", teacher_agg)
    # teacher target diagnostics rows
    for cond, d1 in teacher_target_summary.items():
        for trep, d2 in d1.items():
            for variant, obj in d2.items():
                for f, st in obj.items():
                    if isinstance(st, dict) and "mean" in st:
                        rows.append({
                            "record_type": "teacher_target_diagnostic", "category": "teacher",
                            "condition": cond, "teacher_representation": trep,
                            "teacher_variant": variant, "student_representation": "",
                            "method": "teacher_selected_anchor", "comparator": "", "metric": f,
                            "class_id": "", "field": f, "mean": st["mean"], "std": st.get("std", ""),
                            "sem": "", "median": "", "min": st["min"], "max": st["max"],
                            "n_participants": "", "diff_mean": "", "ci95_low": "", "ci95_high": "",
                            "positive": "", "negative": "", "zero": "", "comparison_index": "",
                            "notes": f"n_rotations={obj['n_rotations']}",
                        })
    # contrast rows
    for name, obj in paired.items():
        terms = obj["terms"]
        first = terms[0]["key"]
        if terms[0]["source"] == "student":
            cond, trep, variant, srep, method = first
        elif terms[0]["source"] == "teacher":
            cond, trep, variant = first
            srep = ""; method = "teacher_minus_student"
        else:
            cond = trep = variant = srep = method = ""
        # derive simple a/b labels
        comp = ""
        if len(terms) == 2 and terms[0]["coef"] == 1.0 and terms[1]["coef"] == -1.0:
            k1 = terms[1]["key"]
            comp = k1[-1] if terms[1]["source"] == "student" else str(k1)
        for metric, st in obj["metrics"].items():
            rows.append({
                "record_type": "contrast", "category": obj["category"], "condition": cond,
                "teacher_representation": trep, "teacher_variant": variant,
                "student_representation": srep, "method": method, "comparator": comp,
                "metric": metric, "class_id": "", "field": "",
                "mean": st.get("a_mean", ""), "std": "", "sem": "", "median": "",
                "min": "", "max": "", "n_participants": len(B.PARTICIPANTS),
                "diff_mean": st["diff_mean"], "ci95_low": st["ci95_low"],
                "ci95_high": st["ci95_high"], "positive": st["positive"],
                "negative": st["negative"], "zero": st["zero"],
                "comparison_index": obj["comparison_index"], "notes": name,
            })
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(json.dumps({
        "public_json": out_json, "public_json_bytes": os.path.getsize(out_json),
        "csv": csv_path, "csv_bytes": os.path.getsize(csv_path), "csv_rows": len(rows),
        "n_student_cells": len(stu_pm), "n_teacher_cells": len(tea_pm),
        "n_contrasts": len(paired), "solver_all_converged": solver_summary["all_converged"],
        "solver_max_grad": solver_summary["max_grad_inf_norm"],
        "elapsed_s": time.perf_counter() - t0,
    }, indent=2))


if __name__ == "__main__":
    main()

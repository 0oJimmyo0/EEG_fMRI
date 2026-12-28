#!/usr/bin/env python3
"""PB-R1C-R aggregation: probability-matched corrected cells, reused original
and historical raw-logit cells, participant-paired bootstrap contrasts,
teacher x student interactions under equal BG means, and separately named
teacher-video minus student-IMU gaps. Reads cached artifacts only.
"""
from __future__ import annotations

import collections
import csv
import json
import math
import os
import sys
import time

import pbr1cr_common as C

import numpy as np


def main():
    t0 = time.perf_counter()
    proto = C.verify_protocol()
    proto_sha = C.sha256_file(C.PROTOCOL_PATH)
    erratum = C.load_json(C.ERRATUM_PATH)
    rotations = {}
    for r in range(C.N_ROTATIONS):
        rd = C.load_json(os.path.join(C.PBR1CR_PRIVATE, "rotations", f"rot{r}.json"))
        if rd.get("rotation") != r or rd.get("protocol_sha256") != proto_sha:
            raise RuntimeError(f"rotation metadata mismatch {r}")
        rotations[r] = rd

    # ---- Student participant means from all three variant cell families ----
    stu_units = collections.defaultdict(lambda: collections.defaultdict(list))
    tea_units = collections.defaultdict(lambda: collections.defaultdict(list))
    match_records = collections.defaultdict(list)
    probe_records = collections.defaultdict(list)
    for r, rd in rotations.items():
        for c in rd["new_cells"] + rd["reused_original_cells"] + rd["reused_historical_rawlogit_cells"]:
            trep = C.B.TEACHER_REP_ALIASES.get(c["teacher_representation"], c["teacher_representation"])
            key = (c["condition_key"], trep, c["teacher_variant"], c["student_representation"], c["method"])
            for seed in c["seeds"]:
                for p, met in c["metrics_by_participant"].items():
                    stu_units[key][p].append(met)
        for cond, d1 in rd["teacher_eval_metrics_by_condition"].items():
            for trep, d2 in d1.items():
                for variant, d3 in d2.items():
                    for p, met in d3.items():
                        tea_units[(cond, trep, variant)][p].append(met)
        for key_str, rec in rd["matching_metadata"].items():
            cond, trep = key_str.split("|")
            match_records[(cond, trep)].append(rec)
        for cond, rec in rd["historical_rawlogit_reconstruction"].items():
            probe_records[cond].append(rec)

    def build_pmeans(units, expected_units, source_name):
        out = {}
        for key, pmap in sorted(units.items()):
            if set(pmap.keys()) != set(C.PARTICIPANTS):
                raise RuntimeError(f"missing participants {source_name} {key}")
            if any(len(v) != expected_units for v in pmap.values()):
                raise RuntimeError(f"unit count mismatch {source_name} {key}")
            pm = {}
            for p in C.PARTICIPANTS:
                recs = pmap[p]
                rec = {m: float(np.mean([x[m] for x in recs])) for m in C.CORE_METRICS}
                rec["per_class"] = {
                    str(c): {sub: float(np.mean([x["per_class"][str(c)][sub] for x in recs]))
                             for sub in ("precision", "recall", "f1", "support")}
                    for c in range(C.NUM_CLASSES)
                }
                for f in C.DIAG_FIELDS:
                    if f in recs[0]:
                        rec[f] = float(np.mean([x[f] for x in recs]))
                pm[p] = rec
            out[key] = pm
        return out

    stu_pm = build_pmeans(stu_units, 20, "student")
    tea_pm = build_pmeans(tea_units, 4, "teacher")

    def summarize_pm(pm):
        out = {
            "metrics": {m: C.B.summary_stats([pm[p][m] for p in C.PARTICIPANTS]) for m in C.CORE_METRICS},
            "per_class": {
                str(c): {sub: {
                    "mean": float(np.mean([pm[p]["per_class"][str(c)][sub] for p in C.PARTICIPANTS])),
                    "std": float(np.std([pm[p]["per_class"][str(c)][sub] for p in C.PARTICIPANTS], ddof=1)),
                } for sub in ("precision", "recall", "f1", "support")}
                for c in range(C.NUM_CLASSES)
            },
            "n_participants": len(C.PARTICIPANTS),
        }
        diag = {f: C.B.summary_stats([pm[p][f] for p in C.PARTICIPANTS])
                for f in C.DIAG_FIELDS if f in pm[C.PARTICIPANTS[0]]}
        if diag:
            out["diagnostics"] = diag
        return out

    student_agg = {}
    for key, pm in stu_pm.items():
        cond, trep, variant, srep, method = key
        student_agg.setdefault(cond, {}).setdefault(trep, {}).setdefault(variant, {}).setdefault(srep, {})[method] = summarize_pm(pm)
    teacher_agg = {}
    for key, pm in tea_pm.items():
        cond, trep, variant = key
        teacher_agg.setdefault(cond, {}).setdefault(trep, {})[variant] = summarize_pm(pm)

    # ---- Matching metadata aggregate ----
    matching_agg = {}
    for (cond, trep), recs in sorted(match_records.items()):
        if len(recs) != 17:
            raise RuntimeError(f"matching metadata rotation count {cond}|{trep}: {len(recs)}")
        matching_agg.setdefault(cond, {})[trep] = {
            "n_rotations": 17,
            "source_teacher": trep,
            "reference_teacher": recs[0]["reference_teacher"],
            "target_reference_mean_bg_prob": C.B.summary_stats([x["target_reference_mean_bg_prob"] for x in recs]),
            "source_mean_bg_prob_before": C.B.summary_stats([x["source_mean_bg_prob_before"] for x in recs]),
            "delta": C.B.summary_stats([x["delta"] for x in recs]),
            "adjusted_mean_bg_prob": C.B.summary_stats([x["adjusted_mean_bg_prob"] for x in recs]),
            "residual_abs_max": float(max(x["residual_abs"] for x in recs)),
            "residual_abs_mean": float(np.mean([x["residual_abs"] for x in recs])),
            "iterations_max": int(max(x["iterations"] for x in recs)),
            "all_checks_passed": bool(all(x["checks"] and all(x["checks"].values()) for x in recs)),
            "offset_delta_diff_max": float(max(x["check_details"]["offset_delta_diff"] for x in recs)),
            "offset_prob_max_abs_diff_max": float(max(x["check_details"]["offset_prob_max_abs_diff"] for x in recs)),
            "identity_delta_abs_max": float(max(abs(x["check_details"]["identity_delta"]) for x in recs)),
            "identity_residual_max": float(max(x["check_details"]["identity_residual"] for x in recs)),
            "monotonicity_min_step": float(min(x["check_details"]["monotonicity_min_step"] for x in recs)),
            "derivative_at_root_min": float(min(x["check_details"]["derivative_at_root"] for x in recs)),
            "foreground_pairwise_max_abs_diff_max": float(max(
                x["check_details"]["foreground_pairwise_max_abs_diff"] for x in recs)),
        }
    probe_agg = {}
    for cond, recs in sorted(probe_records.items()):
        if len(recs) != 17:
            raise RuntimeError(f"probe rotation count {cond}")
        raw_nat_err = [abs(x["rawlogit_matched_mean_bg_prob_native"] - x["original_mean_bg_prob_pca16_standardized"])
                       for x in recs]
        raw_pca_err = [abs(x["rawlogit_matched_mean_bg_prob_pca16_standardized"] - x["original_mean_bg_prob_native"])
                       for x in recs]
        shift_parity = [max(abs(x["rawlogit_shift_native"] - x["pb_r1c_stored_rawlogit_shift_native"]),
                            abs(x["rawlogit_shift_pca16_standardized"] - x["pb_r1c_stored_rawlogit_shift_pca16_standardized"]))
                        for x in recs]
        probe_agg[cond] = {
            "n_rotations": 17,
            "original_mean_bg_prob_native": C.B.summary_stats([x["original_mean_bg_prob_native"] for x in recs]),
            "original_mean_bg_prob_pca16_standardized": C.B.summary_stats([x["original_mean_bg_prob_pca16_standardized"] for x in recs]),
            "rawlogit_matched_mean_bg_prob_native": C.B.summary_stats([x["rawlogit_matched_mean_bg_prob_native"] for x in recs]),
            "rawlogit_matched_mean_bg_prob_pca16_standardized": C.B.summary_stats([x["rawlogit_matched_mean_bg_prob_pca16_standardized"] for x in recs]),
            "rawlogit_shift_native": C.B.summary_stats([x["rawlogit_shift_native"] for x in recs]),
            "rawlogit_shift_pca16_standardized": C.B.summary_stats([x["rawlogit_shift_pca16_standardized"] for x in recs]),
            "rawlogit_native_mean_prob_abs_error_vs_pca16_target": C.B.summary_stats(raw_nat_err),
            "rawlogit_pca16_mean_prob_abs_error_vs_native_target": C.B.summary_stats(raw_pca_err),
            "rawlogit_vs_new_probability_matching_shift_abs_difference_note": "raw logit shifts are compared to probability-matching deltas in matching metadata / report",
            "pb_r1c_stored_shift_parity_max_abs_diff": float(max(shift_parity)),
        }

    # ---- Contrast definitions ----
    contrasts_def = []

    def add(name, category, terms):
        contrasts_def.append({"name": name, "category": category,
                              "terms": [{"source": s, "key": list(k), "coef": float(co)} for s, k, co in terms]})

    def skey(cond, trep, variant, srep):
        return (cond, trep, variant, srep, C.METHOD)

    for cond in C.CONDITIONS:
        for srep in C.STUDENT_REPS:
            add(f"native_corrected_minus_native_original_{cond}_S{srep}", "corrected_vs_original",
                [("student", skey(cond, "native", C.PROB_MATCH_VARIANT, srep), 1.0),
                 ("student", skey(cond, "native", C.ORIGINAL_VARIANT, srep), -1.0)])
            add(f"pca16_corrected_minus_pca16_original_{cond}_S{srep}", "corrected_vs_original",
                [("student", skey(cond, "pca16_standardized", C.PROB_MATCH_VARIANT, srep), 1.0),
                 ("student", skey(cond, "pca16_standardized", C.ORIGINAL_VARIANT, srep), -1.0)])
            add(f"native_corrected_minus_pca16_original_{cond}_S{srep}", "equal_pca16_bg_mean_comparison",
                [("student", skey(cond, "native", C.PROB_MATCH_VARIANT, srep), 1.0),
                 ("student", skey(cond, "pca16_standardized", C.ORIGINAL_VARIANT, srep), -1.0)])
            add(f"native_original_minus_pca16_corrected_{cond}_S{srep}", "equal_native_bg_mean_comparison",
                [("student", skey(cond, "native", C.ORIGINAL_VARIANT, srep), 1.0),
                 ("student", skey(cond, "pca16_standardized", C.PROB_MATCH_VARIANT, srep), -1.0)])
            add(f"native_corrected_minus_historical_rawlogit_{cond}_S{srep}", "corrected_vs_historical_rawlogit",
                [("student", skey(cond, "native", C.PROB_MATCH_VARIANT, srep), 1.0),
                 ("student", skey(cond, "native", C.HIST_RAWLOGIT_VARIANT, srep), -1.0)])
            add(f"pca16_corrected_minus_historical_rawlogit_{cond}_S{srep}", "corrected_vs_historical_rawlogit",
                [("student", skey(cond, "pca16_standardized", C.PROB_MATCH_VARIANT, srep), 1.0),
                 ("student", skey(cond, "pca16_standardized", C.HIST_RAWLOGIT_VARIANT, srep), -1.0)])
        # Equal-BG-mean teacher x student interactions and correction effect interactions
        add(f"interaction_equal_pca16_bg_mean_teacher_x_student_{cond}", "teacher_student_interaction_equal_bg_mean",
            [("student", skey(cond, "native", C.PROB_MATCH_VARIANT, "pca16"), 1.0),
             ("student", skey(cond, "pca16_standardized", C.ORIGINAL_VARIANT, "pca16"), -1.0),
             ("student", skey(cond, "native", C.PROB_MATCH_VARIANT, "native"), -1.0),
             ("student", skey(cond, "pca16_standardized", C.ORIGINAL_VARIANT, "native"), 1.0)])
        add(f"interaction_equal_native_bg_mean_teacher_x_student_{cond}", "teacher_student_interaction_equal_bg_mean",
            [("student", skey(cond, "native", C.ORIGINAL_VARIANT, "pca16"), 1.0),
             ("student", skey(cond, "pca16_standardized", C.PROB_MATCH_VARIANT, "pca16"), -1.0),
             ("student", skey(cond, "native", C.ORIGINAL_VARIANT, "native"), -1.0),
             ("student", skey(cond, "pca16_standardized", C.PROB_MATCH_VARIANT, "native"), 1.0)])
        add(f"interaction_native_correction_x_student_{cond}", "correction_x_student_interaction",
            [("student", skey(cond, "native", C.PROB_MATCH_VARIANT, "pca16"), 1.0),
             ("student", skey(cond, "native", C.ORIGINAL_VARIANT, "pca16"), -1.0),
             ("student", skey(cond, "native", C.PROB_MATCH_VARIANT, "native"), -1.0),
             ("student", skey(cond, "native", C.ORIGINAL_VARIANT, "native"), 1.0)])
        add(f"interaction_pca16_correction_x_student_{cond}", "correction_x_student_interaction",
            [("student", skey(cond, "pca16_standardized", C.PROB_MATCH_VARIANT, "pca16"), 1.0),
             ("student", skey(cond, "pca16_standardized", C.ORIGINAL_VARIANT, "pca16"), -1.0),
             ("student", skey(cond, "pca16_standardized", C.PROB_MATCH_VARIANT, "native"), -1.0),
             ("student", skey(cond, "pca16_standardized", C.ORIGINAL_VARIANT, "native"), 1.0)])
        # Teacher-video minus student-IMU gaps, separately named for all variants.
        for trep in C.TEACHER_REPS:
            for variant in C.ALL_VARIANTS:
                for srep in C.STUDENT_REPS:
                    add(f"teacher_video_minus_student_imu_{cond}_T{trep}_{variant}_S{srep}",
                        "teacher_video_minus_student_imu_gap",
                        [("teacher", (cond, trep, variant), 1.0),
                         ("student", skey(cond, trep, variant, srep), -1.0)])

    def get_pm(source, key):
        return stu_pm[tuple(key)] if source == "student" else tea_pm[tuple(key)]

    def get_vec(source, key, metric):
        pm = get_pm(source, key)
        return np.asarray([pm[p][metric] for p in C.PARTICIPANTS], dtype=np.float64)

    def get_pc_vec(source, key, class_id, sub):
        pm = get_pm(source, key)
        return np.asarray([pm[p]["per_class"][str(class_id)][sub] for p in C.PARTICIPANTS], dtype=np.float64)

    boot_idx = {m: i + 1 for i, m in enumerate(C.BOOT_METRICS)}
    paired = {}
    for idx, cdef in enumerate(contrasts_def, start=1):
        out_m = {}
        for metric in C.BOOT_METRICS:
            vec = np.zeros(len(C.PARTICIPANTS), dtype=np.float64)
            for t in cdef["terms"]:
                vec = vec + float(t["coef"]) * get_vec(t["source"], t["key"], metric)
            res = C.B.bootstrap_paired(vec, np.zeros_like(vec), [C.BOOTSTRAP_RNG_BASE, idx, boot_idx[metric]])
            if len(cdef["terms"]) == 2 and cdef["terms"][0]["coef"] == 1.0 and cdef["terms"][1]["coef"] == -1.0:
                res["a_mean"] = float(np.mean(get_vec(cdef["terms"][0]["source"], cdef["terms"][0]["key"], metric)))
                res["b_mean"] = float(np.mean(get_vec(cdef["terms"][1]["source"], cdef["terms"][1]["key"], metric)))
            out_m[metric] = res
        obj = {
            "category": cdef["category"], "terms": cdef["terms"], "comparison_index": idx,
            "bootstrap_keys": {m: [C.BOOTSTRAP_RNG_BASE, idx, boot_idx[m]] for m in C.BOOT_METRICS},
            "metrics": out_m,
        }
        if cdef["category"] in ("corrected_vs_original", "equal_pca16_bg_mean_comparison",
                                "equal_native_bg_mean_comparison", "corrected_vs_historical_rawlogit",
                                "teacher_video_minus_student_imu_gap"):
            pc = {}
            for c in range(C.NUM_CLASSES):
                entry = {}
                for sub in ("precision", "recall", "f1"):
                    vec = np.zeros(len(C.PARTICIPANTS), dtype=np.float64)
                    for t in cdef["terms"]:
                        vec = vec + float(t["coef"]) * get_pc_vec(t["source"], t["key"], c, sub)
                    entry[f"{sub}_diff_mean"] = float(np.mean(vec))
                    if sub == "f1":
                        entry["f1_positive"] = int(np.sum(vec > 0))
                        entry["f1_negative"] = int(np.sum(vec < 0))
                        entry["f1_zero"] = int(np.sum(vec == 0))
                pc[str(c)] = entry
            obj["per_class_changes"] = pc
        paired[cdef["name"]] = obj

    # ---- Solver / parity / runtime summaries ----
    solver_recs = []
    for r, rd in rotations.items():
        for fid, meta in rd["fit_metadata"].items():
            solver_recs.append({
                "rotation": r, "fit_id": fid, "converged": bool(meta["converged"]),
                "grad_inf_norm": float(meta["grad_inf_norm"]), "objective": float(meta["objective"]),
                "gtol": float(meta["gtol"]), "lbfgs_nit": int(meta["lbfgs"]["nit"]),
                "newton_iters": int(meta["newton"]["iterations"]),
                "newton_cg_iters": int(meta["newton"]["cg_iterations_total"]),
                "solver_cpu_s": float(meta["solver_cpu_s"]),
                "condition": meta["condition_key"], "teacher": meta["teacher_representation"],
                "variant": meta["teacher_variant"], "student": meta["student_representation"],
                "silent": bool(meta.get("silent_iteration_limit_acceptance", False)),
            })

    def stat_list(vals):
        v = np.asarray(vals, dtype=np.float64)
        return {"min": float(np.min(v)), "median": float(np.median(v)),
                "max": float(np.max(v)), "mean": float(np.mean(v)), "sum": float(np.sum(v))}

    solver_groups = collections.defaultdict(list)
    for x in solver_recs:
        solver_groups[f"{x['condition']}|{x['teacher']}|{x['variant']}|{x['student']}"].append(x)
    self_checks = [rd["solver_self_check"] for rd in rotations.values()]
    solver_summary = {
        "n_new_fits": len(solver_recs),
        "n_converged": int(sum(1 for x in solver_recs if x["converged"])),
        "all_converged": bool(all(x["converged"] for x in solver_recs)),
        "any_silent_iteration_limit_acceptance": bool(any(x["silent"] for x in solver_recs)),
        "gtol": C.SOLVER_GTOL,
        "max_grad_inf_norm": float(max(x["grad_inf_norm"] for x in solver_recs)),
        "grad_inf_norm_stats": stat_list([x["grad_inf_norm"] for x in solver_recs]),
        "objective_stats": stat_list([x["objective"] for x in solver_recs]),
        "lbfgs_nit_stats": stat_list([x["lbfgs_nit"] for x in solver_recs]),
        "newton_iters_stats": stat_list([x["newton_iters"] for x in solver_recs]),
        "newton_cg_iters_stats": stat_list([x["newton_cg_iters"] for x in solver_recs]),
        "solver_cpu_s_total": float(sum(x["solver_cpu_s"] for x in solver_recs)),
        "groups": {gk: {
            "n_fits": len(recs),
            "all_converged": bool(all(x["converged"] for x in recs)),
            "max_grad_inf_norm": float(max(x["grad_inf_norm"] for x in recs)),
            "lbfgs_nit_mean": float(np.mean([x["lbfgs_nit"] for x in recs])),
            "newton_iters_mean": float(np.mean([x["newton_iters"] for x in recs])),
            "cpu_s_sum": float(sum(x["solver_cpu_s"] for x in recs)),
        } for gk, recs in sorted(solver_groups.items())},
        "objective_gradient_self_check": {
            "n_rotations": len(self_checks),
            "all_passed": bool(all(x["passed"] for x in self_checks)),
            "max_gradient_fd_diff": float(max(x["gradient_max_abs_diff_central_fd"] for x in self_checks)),
            "max_directional_diff": float(max(x["directional_abs_diff"] for x in self_checks)),
            "max_objective_diff": float(max(x["objective_max_abs_diff_formula"] for x in self_checks)),
        },
    }
    orig_pars = [rd["reused_original_parity"] for rd in rotations.values()]
    hist_pars = [rd["reused_historical_rawlogit_parity"] for rd in rotations.values()]
    reuse_summary = {
        "original_cells_checked_total": int(sum(x["n_cells_checked"] for x in orig_pars)),
        "original_fits_checked_total": int(sum(x["n_fits_checked"] for x in orig_pars)),
        "original_predictions_all_exact": bool(all(x["predictions_all_exact"] for x in orig_pars)),
        "original_metrics_all_close": bool(all(x["metrics_all_close"] for x in orig_pars)),
        "original_max_metric_diff": float(max(x["max_metric_abs_diff"] for x in orig_pars)),
        "historical_rawlogit_cells_checked_total": int(sum(x["n_cells_checked"] for x in hist_pars)),
        "historical_rawlogit_fits_checked_total": int(sum(x["n_fits_checked"] for x in hist_pars)),
        "historical_predictions_all_exact": bool(all(x["predictions_all_exact"] for x in hist_pars)),
        "historical_metrics_all_close": bool(all(x["metrics_all_close"] for x in hist_pars)),
        "historical_max_metric_diff": float(max(x["max_metric_abs_diff"] for x in hist_pars)),
        "matching_self_test_all_rotations_passed": bool(all(rd["matching_self_test"]["passed"] for rd in rotations.values())),
        "matching_actual_checks_all_passed": bool(all(
            all(x["checks"].values()) for rd in rotations.values() for x in rd["matching_metadata"].values())),
    }
    rt = [rd["runtime"] for rd in rotations.values()]
    runtime_summary = {
        "rotation_wall_s_sum": float(sum(x["wall_s"] for x in rt)),
        "rotation_cpu_s_sum": float(sum(x["cpu_s"] for x in rt)),
        "rotation_wall_s_mean_max": [float(np.mean([x["wall_s"] for x in rt])), float(np.max([x["wall_s"] for x in rt]))],
        "rotation_cpu_s_mean_max": [float(np.mean([x["cpu_s"] for x in rt])), float(np.max([x["cpu_s"] for x in rt]))],
        "peak_rss_bytes_max": int(max(x["peak_rss_bytes"] for x in rt)),
        "total_new_fits": int(sum(rd["counts"]["n_new_fits"] for rd in rotations.values())),
        "total_new_cells": int(sum(rd["counts"]["n_new_cells"] for rd in rotations.values())),
        "total_reused_original_cells": int(sum(rd["counts"]["n_reused_original_cells"] for rd in rotations.values())),
        "total_reused_historical_rawlogit_cells": int(sum(rd["counts"]["n_reused_historical_rawlogit_cells"] for rd in rotations.values())),
    }

    results = {
        "schema": "pbr1cr-public-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": proto_sha,
        "background_match_erratum_sha256": C.sha256_file(C.ERRATUM_PATH),
        "pbr1c_protocol_sha256": C.PBR1C_PROTOCOL_SHA,
        "base_head": proto.get("base_head"),
        "stage": "PB-R1C-R background probability matching correction",
        "numerical_environment": C.numerical_environment(),
        "definitions": {
            "primary_metric": "participant-averaged macro-F1 over fixed 19 classes zero_division=0",
            "corrected_variant": C.PROB_MATCH_VARIANT,
            "historical_rawlogit_variant": C.HIST_RAWLOGIT_VARIANT,
            "matching": "For selected anchor logits z and reference original teacher mean BG probability q=mean(softmax(z_ref)[:,0]), solve scalar delta by stable bracketed root of mean(softmax(z+delta*e0)[:,0])=q; apply independently native->PCA16 q and PCA16->native q; preserve all foreground logits; no labels used; absolute residual<=1e-10.",
            "hierarchy": "student: participant mean over 4 eval rotations x5 seeds =20 units; teacher eval-video: 4 units; equal-participant aggregate over 17",
            "bootstrap": {"draws": 10000, "paired": True,
                          "rng": "numpy PCG64 SeedSequence([20261229, comparison_index, metric_index])",
                          "metric_order": C.BOOT_METRICS,
                          "resample": "17 participant indices with replacement; paired difference of participant means; linear 2.5/97.5 percentiles descriptive CI"},
            "interaction_conventions": {
                "equal_pca16_bg_mean": "(native corrected - pca16 original)|student=pca16 minus same|student=native",
                "equal_native_bg_mean": "(native original - pca16 corrected)|student=pca16 minus same|student=native",
                "native_correction_x_student": "(native corrected - native original)|student=pca16 minus same|student=native",
                "pca16_correction_x_student": "(pca16 corrected - pca16 original)|student=pca16 minus same|student=native",
            },
            "teacher_video_minus_student_imu_gap": "privileged teacher eval-video metric minus paired student eval-IMU metric; separately named and never used as label-free transfer",
            "probability_metrics": {"nll": "-mean log(max(Q[y],1e-12))", "brier": "mean sum_k (Q_k-1[y=k])^2",
                                    "entropy": "mean normalized Shannon entropy H(Q_i)/log(19)",
                                    "background_mass": "mean class-0 softmax probability on evaluation modality rows"},
        },
        "spec_audit": {
            "discrepancy_confirmed": True,
            "summary": "PB-R1C v6 bidirectional_bg_logit_match matched means of raw class-0 logits, not mean background probabilities; historical raw-logit outputs preserved unchanged as intervention evidence.",
            "erratum_path": "acmmm/paper_b/pbr1cr/CMJ_PBR1CR_BACKGROUND_MATCH_ERRATUM.json",
            "erratum_sha256": C.sha256_file(C.ERRATUM_PATH),
            "historical_pb_r1c_public_outputs_preserved": True,
        },
        "student_aggregate": student_agg,
        "teacher_eval_video_aggregate": teacher_agg,
        "matching_metadata_aggregate": matching_agg,
        "historical_rawlogit_probe_aggregate": probe_agg,
        "contrasts": paired,
        "solver_diagnostics": solver_summary,
        "reuse_parity": reuse_summary,
        "runtime_summary": runtime_summary,
        "limitations": [
            "Development-cohort processed WEAR features sbj_1..17 only; no sbj_0/sealed/test data.",
            "Exploratory correction diagnostics only; no confirmatory gates, no target-label tuning or retrospective gate changes.",
            "Processed I3D features used as given; upstream receptive-field/flow/normalization remains UNVERIFIED.",
            "Historical PB-R1C raw-logit intervention outputs are preserved unchanged and used only as historical evidence; corrected probability matching uses new variant bidirectional_bg_prob_match.",
            "Teacher eval-video metrics are privileged references; anchor/eval target labels are never used for matching, scaling or student fitting.",
            "Student bootstrap treats 17 participant means as paired units despite repeated rotations/seeds and overlapping modality pools; CIs are descriptive.",
        ],
    }
    out_json = os.path.join(C.PUBLIC_ROOT, "PB_R1C_R_RESULTS.json")
    C.save_json_atomic(out_json, results)
    C.save_json_atomic(os.path.join(C.PBR1CR_PRIVATE, "aggregated", "participant_means_private.json"), {
        "schema": "pbr1cr-participant-means-private-v1",
        "protocol_sha256": proto_sha,
        "participant_means": {
            "student": {"|".join(k): v for k, v in stu_pm.items()},
            "teacher": {"|".join(k): v for k, v in tea_pm.items()},
        },
    })

    # ---- CSV ----
    csv_path = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR1CR_COMPARISON_TABLE.csv")
    cols = ["record_type", "category", "condition", "teacher_representation", "teacher_variant",
            "student_representation", "method", "comparator", "metric", "class_id", "field",
            "mean", "std", "sem", "median", "min", "max", "n_participants", "diff_mean",
            "ci95_low", "ci95_high", "positive", "negative", "zero", "comparison_index", "notes"]
    rows = []

    def base_row(**kw):
        r = {c: "" for c in cols}
        r.update(kw)
        return r

    for cond, d1 in student_agg.items():
        for trep, d2 in d1.items():
            for variant, d3 in d2.items():
                for srep, d4 in d3.items():
                    for method, obj in d4.items():
                        for metric in C.CORE_METRICS:
                            st = obj["metrics"][metric]
                            rows.append(base_row(record_type="summary", category="student", condition=cond,
                                                 teacher_representation=trep, teacher_variant=variant,
                                                 student_representation=srep, method=method, metric=metric,
                                                 mean=st["mean"], std=st["std"], sem=st["sem"], median=st["median"],
                                                 min=st["min"], max=st["max"], n_participants=st["n_participants"]))
                        if "diagnostics" in obj:
                            for f, st in obj["diagnostics"].items():
                                rows.append(base_row(record_type="diagnostic", category="student", condition=cond,
                                                     teacher_representation=trep, teacher_variant=variant,
                                                     student_representation=srep, method=method, metric=f, field=f,
                                                     mean=st["mean"], std=st["std"], sem=st["sem"], median=st["median"],
                                                     min=st["min"], max=st["max"], n_participants=st["n_participants"]))
                        for c in range(C.NUM_CLASSES):
                            for sub in ("precision", "recall", "f1"):
                                st = obj["per_class"][str(c)][sub]
                                rows.append(base_row(record_type="per_class", category="student", condition=cond,
                                                     teacher_representation=trep, teacher_variant=variant,
                                                     student_representation=srep, method=method, metric=sub,
                                                     class_id=c, mean=st["mean"], std=st["std"],
                                                     n_participants=len(C.PARTICIPANTS)))
    for cond, d1 in teacher_agg.items():
        for trep, d2 in d1.items():
            for variant, obj in d2.items():
                for metric in C.CORE_METRICS:
                    st = obj["metrics"][metric]
                    rows.append(base_row(record_type="summary", category="teacher", condition=cond,
                                         teacher_representation=trep, teacher_variant=variant,
                                         method="teacher_eval_video", metric=metric,
                                         mean=st["mean"], std=st["std"], sem=st["sem"], median=st["median"],
                                         min=st["min"], max=st["max"], n_participants=st["n_participants"]))
                if "diagnostics" in obj:
                    for f, st in obj["diagnostics"].items():
                        rows.append(base_row(record_type="diagnostic", category="teacher", condition=cond,
                                             teacher_representation=trep, teacher_variant=variant,
                                             method="teacher_eval_video", metric=f, field=f,
                                             mean=st["mean"], std=st["std"], sem=st["sem"], median=st["median"],
                                             min=st["min"], max=st["max"], n_participants=st["n_participants"]))
    # Matching metadata rows
    for cond, d1 in matching_agg.items():
        for trep, obj in d1.items():
            for field in ("delta", "target_reference_mean_bg_prob", "source_mean_bg_prob_before",
                          "adjusted_mean_bg_prob"):
                st = obj[field]
                rows.append(base_row(record_type="matching_metadata", category="probability_matching", condition=cond,
                                     teacher_representation=trep, teacher_variant=C.PROB_MATCH_VARIANT,
                                     method="selected_anchor", metric=field, field=field,
                                     mean=st["mean"], std=st["std"], sem=st["sem"], median=st["median"],
                                     min=st["min"], max=st["max"], n_participants=obj["n_rotations"]))
            for field in ("residual_abs_max", "residual_abs_mean", "offset_delta_diff_max",
                          "offset_prob_max_abs_diff_max", "identity_delta_abs_max",
                          "foreground_pairwise_max_abs_diff_max"):
                rows.append(base_row(record_type="matching_metadata", category="probability_matching", condition=cond,
                                     teacher_representation=trep, teacher_variant=C.PROB_MATCH_VARIANT,
                                     method="selected_anchor", metric=field, field=field, max=obj[field],
                                     n_participants=obj["n_rotations"]))
    # Historical raw-logit probe rows
    for cond, obj in probe_agg.items():
        for field in ("original_mean_bg_prob_native", "original_mean_bg_prob_pca16_standardized",
                      "rawlogit_matched_mean_bg_prob_native", "rawlogit_matched_mean_bg_prob_pca16_standardized",
                      "rawlogit_shift_native", "rawlogit_shift_pca16_standardized",
                      "rawlogit_native_mean_prob_abs_error_vs_pca16_target",
                      "rawlogit_pca16_mean_prob_abs_error_vs_native_target"):
            st = obj[field]
            rows.append(base_row(record_type="historical_rawlogit_probe", category="spec_audit", condition=cond,
                                 teacher_variant=C.HIST_RAWLOGIT_VARIANT, method="selected_anchor",
                                 metric=field, field=field, mean=st["mean"], std=st["std"], sem=st["sem"],
                                 median=st["median"], min=st["min"], max=st["max"],
                                 n_participants=obj["n_rotations"]))
    # Contrast rows
    for name, obj in paired.items():
        terms = obj["terms"]
        first = terms[0]["key"]
        if len(first) == 5:
            cond, trep, variant, srep, method = first
        else:
            cond, trep, variant = first
            srep = ""
            method = "teacher_rep"
        comp = ""
        if len(terms) == 2 and terms[0]["coef"] == 1.0 and terms[1]["coef"] == -1.0:
            comp = str(terms[1]["key"][-1]) if terms[1]["source"] == "student" else str(terms[1]["key"])
        for metric, st in obj["metrics"].items():
            rows.append(base_row(record_type="contrast", category=obj["category"], condition=cond,
                                 teacher_representation=trep, teacher_variant=variant,
                                 student_representation=srep, method=method, comparator=comp, metric=metric,
                                 mean=st.get("a_mean", ""), n_participants=len(C.PARTICIPANTS),
                                 diff_mean=st["diff_mean"], ci95_low=st["ci95_low"], ci95_high=st["ci95_high"],
                                 positive=st["positive"], negative=st["negative"], zero=st["zero"],
                                 comparison_index=obj["comparison_index"], notes=name))
        if "per_class_changes" in obj:
            for c, pc in obj["per_class_changes"].items():
                rows.append(base_row(record_type="contrast_per_class_change", category=obj["category"],
                                     condition=cond, teacher_representation=trep, teacher_variant=variant,
                                     student_representation=srep, method=method, comparator=comp,
                                     metric="f1", class_id=c, diff_mean=pc["f1_diff_mean"],
                                     positive=pc["f1_positive"], negative=pc["f1_negative"], zero=pc["f1_zero"],
                                     n_participants=len(C.PARTICIPANTS), comparison_index=obj["comparison_index"],
                                     notes=name))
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
        "matching_all_passed": reuse_summary["matching_actual_checks_all_passed"],
        "elapsed_s": time.perf_counter() - t0,
    }, indent=2))


if __name__ == "__main__":
    main()

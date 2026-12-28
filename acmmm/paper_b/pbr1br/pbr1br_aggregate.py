#!/usr/bin/env python3
"""PB-R1B-R aggregation: converged 2x2 teacher x student matrix, matched shuffled
controls, supervised references, optimization-effect comparisons, participant
bootstrap CIs, solver/teacher/background diagnostics, JSON/CSV.

Reads cached rotation artifacts only; no model fitting/scoring here.
"""
from __future__ import annotations

import collections
import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr1br_common as B  # noqa: E402

CORE = B.CORE_METRICS
BOOT = B.BOOT_METRICS
DIAG_FIELDS = [
    "pred_background_fraction", "true_background_fraction", "pred_foreground_fraction",
    "predicted_classes_present", "predicted_foreground_classes_present",
    "predicted_effective_classes", "predicted_max_class_share",
    "predicted_entropy_normalized", "mean_student_soft_background_prob",
    "mean_student_soft_foreground_mass", "mean_student_soft_entropy_normalized",
    "mean_student_soft_effective_classes", "mean_student_soft_max_prob",
]


def cond_from_cell(c):
    if c["budget"] == "all":
        return "all_pair"
    return f"{c['budget']}_{c['strategy']}"


def main():
    t0 = time.perf_counter()
    proto = B.load_json(B.PROTOCOL_PATH)
    proto_sha = B.sha256_file(B.PROTOCOL_PATH)
    p1a_sha = B.sha256_file(B.PBR1A_PROTOCOL_PATH)
    p1b_sha = B.sha256_file(B.PBR1B_PROTOCOL_PATH)
    if p1a_sha != B.PBR1A_PROTOCOL_SHA or p1b_sha != B.PBR1B_PROTOCOL_SHA:
        raise RuntimeError("PB-R1A/B protocol hashes changed")
    new_rots = {}
    old1a = {}
    old1b = {}
    for r in range(B.N_ROTATIONS):
        dn = B.load_json(os.path.join(B.PRIVATE_ROOT, "rotations", f"rot{r}.json"))
        if dn.get("rotation") != r or dn.get("protocol_sha256") != proto_sha:
            raise RuntimeError(f"new rotation metadata mismatch {r}")
        new_rots[r] = dn
        old1a[r] = B.load_json(os.path.join(B.PBR1A_PRIVATE, "rotations", f"rot{r}.json"))
        old1b[r] = B.load_json(os.path.join(B.PBR1B_PRIVATE, "rotations", f"rot{r}.json"))

    def add_metric_units(store, key, cell, r):
        for seed in cell["seeds"]:
            for p, met in cell["metrics_by_participant"].items():
                store[key][p].append(met)

    # ---- New 2x2 converged cells ----
    new_units = collections.defaultdict(lambda: collections.defaultdict(list))
    for r, d in new_rots.items():
        for cell in d["new_cells"]:
            cond = cond_from_cell(cell)
            method = cell["method"]
            key = (cond, cell["teacher_representation"], cell["student_representation"], method)
            add_metric_units(new_units, key, cell, r)

    def compute_pmeans(units, require_units=20):
        out = {}
        for key, pmap in sorted(units.items()):
            if set(pmap.keys()) != set(B.PARTICIPANTS):
                raise RuntimeError(f"missing participants {key}")
            counts = {p: len(v) for p, v in pmap.items()}
            if any(v != require_units for v in counts.values()):
                raise RuntimeError(f"unit count mismatch {key}: {set(counts.values())}")
            pm = {}
            for p in B.PARTICIPANTS:
                recs = pmap[p]
                rec = {m: float(np.mean([x[m] for x in recs])) for m in CORE}
                rec["per_class"] = {
                    str(c): {sub: float(np.mean([x["per_class"][str(c)][sub] for x in recs]))
                             for sub in ("precision", "recall", "f1", "support")}
                    for c in range(B.NUM_CLASSES)
                }
                if all(f in recs[0] for f in DIAG_FIELDS):
                    rec["diagnostics"] = {f: float(np.mean([x[f] for x in recs])) for f in DIAG_FIELDS}
                pm[p] = rec
            out[key] = pm
        return out

    new_pmeans = compute_pmeans(new_units)
    new_agg = {}
    for (cond, trep, srep, method), pm in new_pmeans.items():
        entry = new_agg.setdefault(cond, {}).setdefault(trep, {}).setdefault(srep, {})
        summary = {
            "metrics": {m: B.summary_stats([pm[p][m] for p in B.PARTICIPANTS]) for m in CORE},
            "per_class": {
                str(c): {sub: B.summary_stats([pm[p]["per_class"][str(c)][sub] for p in B.PARTICIPANTS])
                         for sub in ("precision", "recall", "f1", "support")}
                for c in range(B.NUM_CLASSES)
            },
            "n_participant_units": 20,
        }
        if "diagnostics" in pm[B.PARTICIPANTS[0]]:
            summary["diagnostics"] = {
                f: B.summary_stats([pm[p]["diagnostics"][f] for p in B.PARTICIPANTS]) for f in DIAG_FIELDS
            }
        entry[method] = summary

    # ---- Reused supervised references from verified PB-R1A cells ----
    sup_units = collections.defaultdict(lambda: collections.defaultdict(list))
    for r, d in old1a.items():
        for cell in d["cells"]:
            m = cell["method"]
            rep = cell["representation"]
            if m == "supervised_video" and cell["budget"] == "all" and cell["strategy"] == "all":
                add_metric_units(sup_units, ("supervised_video", "all_pair", rep), cell, r)
            elif m == "matched_labeled_imu":
                if cell["budget"] == "all" and cell["strategy"] == "all":
                    cond = "all_pair"
                elif cell["budget"] in ("3m", "10m", "30m") and cell["strategy"] == "uniform":
                    cond = f"{cell['budget']}_uniform"
                else:
                    continue
                add_metric_units(sup_units, ("matched_labeled_imu", cond, rep), cell, r)
            elif m == "supervised_imu" and cell["budget"] == "all" and cell["strategy"] == "all":
                add_metric_units(sup_units, ("supervised_imu", "all_pair", rep), cell, r)
            elif m == "supervised_fusion" and cell["budget"] == "all" and cell["strategy"] == "all":
                add_metric_units(sup_units, ("supervised_fusion", "all_pair", rep), cell, r)
    sup_pmeans = compute_pmeans(sup_units)
    sup_agg = {}
    for (method, cond, rep), pm in sup_pmeans.items():
        sup_agg.setdefault(method, {}).setdefault(cond, {})[rep] = {
            "metrics": {m: B.summary_stats([pm[p][m] for p in B.PARTICIPANTS]) for m in CORE},
            "per_class": {
                str(c): {sub: B.summary_stats([pm[p]["per_class"][str(c)][sub] for p in B.PARTICIPANTS])
                         for sub in ("precision", "recall", "f1", "support")}
                for c in range(B.NUM_CLASSES)
            },
            "n_participant_units": 20,
        }

    # ---- Reused old iteration-limited diagonal soft cells (PB-R1A/B) ----
    old_units = collections.defaultdict(lambda: collections.defaultdict(list))
    for r, d in old1a.items():
        for cell in d["cells"]:
            m = cell["method"]; rep = cell["representation"]
            if m not in ("soft_distill", "soft_distill_shuffled") or rep not in B.REPS:
                continue
            if m == "soft_distill" and cell["budget"] == "all" and cell["strategy"] == "all":
                add_metric_units(old_units, ("soft_distill_iteration_limited", "all_pair", rep), cell, r)
            elif m == "soft_distill" and cell["budget"] == "3m" and cell["strategy"] == "uniform":
                add_metric_units(old_units, ("soft_distill_iteration_limited", "3m_uniform", rep), cell, r)
            elif m == "soft_distill_shuffled" and cell["budget"] == "all" and cell["strategy"] == "all":
                add_metric_units(old_units, ("soft_distill_shuffled_iteration_limited", "all_pair", rep), cell, r)
    for r, d in old1b.items():
        for cell in d["new_cells"]:
            m = cell["method"]; rep = cell["representation"]
            if m not in ("soft_distill", "soft_distill_shuffled") or rep not in B.REPS:
                continue
            if cell["strategy"] != "uniform" or cell["budget"] not in ("3m", "10m", "30m"):
                continue
            if cell["budget"] == "3m" and m == "soft_distill":
                continue  # 3m paired old reused PB-R1A
            add_metric_units(old_units, (m + "_iteration_limited", f"{cell['budget']}_uniform", rep), cell, r)
    old_pmeans = compute_pmeans(old_units)
    old_agg = {}
    for (method, cond, rep), pm in old_pmeans.items():
        old_agg.setdefault(method, {}).setdefault(cond, {})[rep] = {
            "metrics": {m: B.summary_stats([pm[p][m] for p in B.PARTICIPANTS]) for m in CORE},
            "per_class": {
                str(c): {sub: B.summary_stats([pm[p]["per_class"][str(c)][sub] for p in B.PARTICIPANTS])
                         for sub in ("precision", "recall", "f1", "support")}
                for c in range(B.NUM_CLASSES)
            },
            "n_participant_units": 20,
        }

    # Participant vector accessor
    def pvec(pm, metric):
        return np.asarray([pm[p][metric] for p in B.PARTICIPANTS], dtype=np.float64)

    new_vec = {key: {m: pvec(pm, m) for m in BOOT} for key, pm in new_pmeans.items()}
    sup_vec = {key: {m: pvec(pm, m) for m in BOOT} for key, pm in sup_pmeans.items()}
    old_vec = {key: {m: pvec(pm, m) for m in BOOT} for key, pm in old_pmeans.items()}

    # Ordered contrast definitions: each term is (source,key_multiplier).
    contrasts_def = []

    def add_contrast(name, category, terms):
        contrasts_def.append({"name": name, "category": category, "terms": terms})

    # paired vs matched shuffled
    for cond in B.CONDITIONS:
        for trep in B.REPS:
            for srep in B.REPS:
                add_contrast(
                    f"paired_minus_shuffled_{cond}_T{trep}_S{srep}", "paired_shuffled",
                    [("new", (cond, trep, srep, "soft_distill_converged"), 1.0),
                     ("new", (cond, trep, srep, "soft_distill_converged_shuffled"), -1.0)],
                )
    # teacher main effects within student
    for cond in B.CONDITIONS:
        for srep in B.REPS:
            add_contrast(
                f"teacher_native_minus_pca16_{cond}_S{srep}", "teacher_effect",
                [("new", (cond, "native", srep, "soft_distill_converged"), 1.0),
                 ("new", (cond, "pca16", srep, "soft_distill_converged"), -1.0)],
            )
    # student main effects within teacher
    for cond in B.CONDITIONS:
        for trep in B.REPS:
            add_contrast(
                f"student_native_minus_pca16_{cond}_T{trep}", "student_effect",
                [("new", (cond, trep, "native", "soft_distill_converged"), 1.0),
                 ("new", (cond, trep, "pca16", "soft_distill_converged"), -1.0)],
            )
    # interaction (difference of teacher effects across student representations)
    for cond in B.CONDITIONS:
        add_contrast(
            f"interaction_teacher_x_student_{cond}", "interaction",
            [("new", (cond, "native", "native", "soft_distill_converged"), 1.0),
             ("new", (cond, "pca16", "native", "soft_distill_converged"), -1.0),
             ("new", (cond, "native", "pca16", "soft_distill_converged"), -1.0),
             ("new", (cond, "pca16", "pca16", "soft_distill_converged"), 1.0)],
        )
    # budget gains
    for trep in B.REPS:
        for srep in B.REPS:
            for c_hi, c_lo in (("10m_uniform", "3m_uniform"),
                               ("30m_uniform", "10m_uniform"),
                               ("all_pair", "30m_uniform"),
                               ("all_pair", "3m_uniform")):
                add_contrast(
                    f"budget_gain_{c_hi}_minus_{c_lo}_T{trep}_S{srep}", "budget_gain",
                    [("new", (c_hi, trep, srep, "soft_distill_converged"), 1.0),
                     ("new", (c_lo, trep, srep, "soft_distill_converged"), -1.0)],
                )
    # supervised gaps versus matched supervised IMU (depends on student rep only)
    for cond in B.CONDITIONS:
        for srep in B.REPS:
            for trep in B.REPS:
                add_contrast(
                    f"soft_minus_matched_supervised_imu_{cond}_T{trep}_S{srep}", "supervised_gap",
                    [("new", (cond, trep, srep, "soft_distill_converged"), 1.0),
                     ("sup", ("matched_labeled_imu", cond, srep), -1.0)],
                )
    # optimization effects: converged diagonal - old iteration-limited diagonal
    for cond in B.CONDITIONS:
        for rep in B.REPS:
            add_contrast(
                f"optimization_converged_minus_old_{cond}_rep{rep}", "optimization_effect_paired",
                [("new", (cond, rep, rep, "soft_distill_converged"), 1.0),
                 ("old", ("soft_distill_iteration_limited", cond, rep), -1.0)],
            )
            add_contrast(
                f"optimization_converged_minus_old_shuffled_{cond}_rep{rep}", "optimization_effect_shuffled",
                [("new", (cond, rep, rep, "soft_distill_converged_shuffled"), 1.0),
                 ("old", ("soft_distill_shuffled_iteration_limited", cond, rep), -1.0)],
            )
    # teacher quality supervised video native - pca16 (all pair eval video)
    add_contrast(
        "teacher_quality_supervised_video_native_minus_pca16", "teacher_quality",
        [("sup", ("supervised_video", "all_pair", "native"), 1.0),
         ("sup", ("supervised_video", "all_pair", "pca16"), -1.0)],
    )

    def get_vec(source, key, metric):
        if source == "new":
            return new_vec[key][metric]
        if source == "sup":
            return sup_vec[key][metric]
        if source == "old":
            return old_vec[key][metric]
        raise KeyError(source)

    metric_index = {m: i + 1 for i, m in enumerate(BOOT)}
    paired = {}
    for idx, cdef in enumerate(contrasts_def, start=1):
        out_m = {}
        for metric in BOOT:
            vec = np.zeros(len(B.PARTICIPANTS), dtype=np.float64)
            for source, key, coef in cdef["terms"]:
                vec = vec + float(coef) * get_vec(source, key, metric)
            key_rng = [B.BOOTSTRAP_RNG_BASE, idx, metric_index[metric]]
            res = B.bootstrap_paired(vec, np.zeros_like(vec), key_rng)
            if len(cdef["terms"]) == 2 and cdef["terms"][0][2] == 1.0 and cdef["terms"][1][2] == -1.0:
                va = get_vec(cdef["terms"][0][0], cdef["terms"][0][1], metric)
                vb = get_vec(cdef["terms"][1][0], cdef["terms"][1][1], metric)
                res["a_mean"] = float(np.mean(va))
                res["b_mean"] = float(np.mean(vb))
            out_m[metric] = res
        paired[cdef["name"]] = {
            "category": cdef["category"],
            "terms": [{"source": s, "key": list(k) if isinstance(k, tuple) else k, "coef": c}
                      for s, k, c in cdef["terms"]],
            "comparison_index": idx,
            "bootstrap_keys": {m: [B.BOOTSTRAP_RNG_BASE, idx, metric_index[m]] for m in BOOT},
            "metrics": out_m,
        }

    # Teacher target diagnostics aggregated across rotations.
    td_units = collections.defaultdict(list)
    for r, d in new_rots.items():
        for key, rec in d["teacher_target_diagnostics"].items():
            cond, trep = key.split("|", 1)
            td_units[(cond, trep)].append(rec)
    teacher_target_summary = {}
    for (cond, trep), recs in sorted(td_units.items()):
        fields = [k for k in recs[0].keys() if k != "n_rows"]
        teacher_target_summary.setdefault(cond, {})[trep] = {
            "n_rotations": len(recs),
            "n_rows_total": int(sum(int(x["n_rows"]) for x in recs)),
            **{f: {"mean": float(np.mean([float(x[f]) for x in recs])),
                   "min": float(np.min([float(x[f]) for x in recs])),
                   "max": float(np.max([float(x[f]) for x in recs]))}
               for f in fields},
        }

    # Solver diagnostics aggregation over new fits.
    solver_groups = collections.defaultdict(list)
    all_solver = []
    for r, d in new_rots.items():
        for fid, meta in d["fit_metadata"].items():
            rec = {
                "rotation": r, "fit_id": fid, "converged": bool(meta["converged"]),
                "grad_inf_norm": float(meta["grad_inf_norm"]), "objective": float(meta["objective"]),
                "gtol": float(meta["gtol"]),
                "lbfgs_nit": int(meta["lbfgs"]["nit"]),
                "newton_iters": int(meta["newton"]["iterations"]),
                "newton_cg_iters": int(meta["newton"]["cg_iterations_total"]),
                "solver_cpu_s": float(meta["solver_cpu_s"]),
                "teacher": meta["teacher_representation"], "student": meta["student_representation"],
                "condition": meta["condition_key"], "method": meta["method"],
                "n_rows": int(meta["n_rows"]), "n_features": int(meta["n_features"]),
            }
            all_solver.append(rec)
            gk = (meta["condition_key"], meta["teacher_representation"],
                  meta["student_representation"], meta["method"])
            solver_groups[gk].append(rec)

    def stat_list(vals):
        vals = np.asarray(vals, dtype=np.float64)
        return {"min": float(np.min(vals)), "median": float(np.median(vals)),
                "max": float(np.max(vals)), "mean": float(np.mean(vals)),
                "sum": float(np.sum(vals))}

    solver_summary = {
        "n_new_fits": len(all_solver),
        "n_converged": int(sum(1 for x in all_solver if x["converged"])),
        "all_converged": bool(all(x["converged"] for x in all_solver)),
        "gtol": float(B.SOLVER_GTOL),
        "max_grad_inf_norm": float(max(x["grad_inf_norm"] for x in all_solver)),
        "grad_inf_norm_stats": stat_list([x["grad_inf_norm"] for x in all_solver]),
        "objective_stats": stat_list([x["objective"] for x in all_solver]),
        "lbfgs_nit_stats": stat_list([x["lbfgs_nit"] for x in all_solver]),
        "newton_iters_stats": stat_list([x["newton_iters"] for x in all_solver]),
        "newton_cg_iters_stats": stat_list([x["newton_cg_iters"] for x in all_solver]),
        "solver_cpu_s_total": float(sum(x["solver_cpu_s"] for x in all_solver)),
        "n_iteration_limit_failures_accepted": 0,
        "groups": {},
    }
    for gk, recs in sorted(solver_groups.items()):
        solver_summary["groups"]["|".join(gk)] = {
            "n_fits": len(recs), "all_converged": bool(all(x["converged"] for x in recs)),
            "max_grad_inf_norm": float(max(x["grad_inf_norm"] for x in recs)),
            "lbfgs_nit_max": int(max(x["lbfgs_nit"] for x in recs)),
            "lbfgs_nit_mean": float(np.mean([x["lbfgs_nit"] for x in recs])),
            "newton_iters_max": int(max(x["newton_iters"] for x in recs)),
            "newton_iters_mean": float(np.mean([x["newton_iters"] for x in recs])),
            "newton_cg_iters_total": int(sum(x["newton_cg_iters"] for x in recs)),
            "cpu_s_sum": float(sum(x["solver_cpu_s"] for x in recs)),
            "cpu_s_mean": float(np.mean([x["solver_cpu_s"] for x in recs])),
        }
    # Solver self-check across rotations
    self_checks = [d["solver_self_check"] for d in new_rots.values()]
    solver_summary["objective_gradient_self_check"] = {
        "n_rotations": len(self_checks),
        "all_passed": bool(all(x["passed"] for x in self_checks)),
        "max_gradient_fd_diff": float(max(x["gradient_max_abs_diff_central_fd"] for x in self_checks)),
        "max_directional_diff": float(max(x["directional_abs_diff"] for x in self_checks)),
        "max_objective_diff": float(max(x["objective_max_abs_diff_formula"] for x in self_checks)),
    }

    # Reuse parity summary across rotations
    rep_parity = [d["reused_parity"] for d in new_rots.values()]
    reuse_summary = {
        "all_rotations_predictions_exact": bool(all(x["predictions_all_exact"] for x in rep_parity)),
        "all_rotations_metrics_close": bool(all(x["metrics_all_close"] for x in rep_parity)),
        "old_diagonal_cells_checked_total": int(sum(x["n_old_diagonal_cells_checked"] for x in rep_parity)),
        "old_diagonal_unique_fits_checked_total": int(sum(x["n_old_diagonal_unique_fits_checked"] for x in rep_parity)),
        "supervised_cells_checked_total": int(sum(x["n_supervised_cells_checked"] for x in rep_parity)),
        "supervised_unique_fits_checked_total": int(sum(x["n_supervised_unique_fits_checked"] for x in rep_parity)),
        "max_abs_metric_diff": float(max(x["max_abs_metric_diff"] for x in rep_parity)),
    }

    # Negative transfer/failure fractions for primary paired cells
    negative = {}
    for cond in B.CONDITIONS:
        for trep in B.REPS:
            for srep in B.REPS:
                a = new_vec[(cond, trep, srep, "soft_distill_converged")]
                b = new_vec[(cond, trep, srep, "soft_distill_converged_shuffled")]
                c = sup_vec[("matched_labeled_imu", cond, srep)]
                negative[f"{cond}_T{trep}_S{srep}"] = {
                    "vs_shuffled": {"fraction_negative": float(np.mean(a["macro_f1"] < b["macro_f1"])),
                                    "n_negative": int(np.sum(a["macro_f1"] < b["macro_f1"]))},
                    "vs_matched_supervised_imu": {"fraction_negative": float(np.mean(a["macro_f1"] < c["macro_f1"])),
                                                  "n_negative": int(np.sum(a["macro_f1"] < c["macro_f1"]))},
                }

    # Conditioning inherited from PB-R1B task1 audit (unaffected by dedup bug).
    pbr1b_t1 = B.load_json(os.path.join(B.PBR1B_STAGE, "CMJ_PBR1B_TASK1_AUDIT.json"))
    conditioning = {
        "source": "acmmm/paper_b/pbr1b/CMJ_PBR1B_TASK1_AUDIT.json",
        "source_sha256": B.sha256_file(os.path.join(B.PBR1B_STAGE, "CMJ_PBR1B_TASK1_AUDIT.json")),
        "summary": pbr1b_t1["representation_conditioning"]["summary"],
    }
    task1_ref = None
    if os.path.isfile(B.TASK1_AUDIT_PATH):
        task1_ref = {"path": os.path.relpath(B.TASK1_AUDIT_PATH, B.REPO_ROOT),
                     "sha256": B.sha256_file(B.TASK1_AUDIT_PATH)}
    erratum_ref = None
    if os.path.isfile(B.TASK1_ERRATUM_PATH):
        erratum_ref = {"path": os.path.relpath(B.TASK1_ERRATUM_PATH, B.REPO_ROOT),
                       "sha256": B.sha256_file(B.TASK1_ERRATUM_PATH)}

    # Runtime summary
    rt = [d["runtime"] for d in new_rots.values()]
    runtime_summary = {
        "rotation_wall_s_sum": float(sum(x["wall_s"] for x in rt)),
        "rotation_cpu_s_sum": float(sum(x["cpu_s"] for x in rt)),
        "rotation_wall_s_mean_max": [float(np.mean([x["wall_s"] for x in rt])),
                                     float(np.max([x["wall_s"] for x in rt]))],
        "rotation_cpu_s_mean_max": [float(np.mean([x["cpu_s"] for x in rt])),
                                    float(np.max([x["cpu_s"] for x in rt]))],
        "peak_rss_bytes_max": int(max(x["peak_rss_bytes"] for x in rt)),
        "total_new_fits": int(sum(d["counts"]["n_new_fits"] for d in new_rots.values())),
        "total_new_cells": int(sum(d["counts"]["n_new_cells"] for d in new_rots.values())),
    }

    results = {
        "schema": "pbr1br-public-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": proto_sha,
        "pbr1a_protocol_sha256": p1a_sha,
        "pbr1b_protocol_sha256": p1b_sha,
        "base_head": proto.get("base_head"),
        "stage": "PB-R1B-R convergence correction and 2x2 teacher x student transfer saturation diagnostics",
        "task1_convergence_audit_reference": task1_ref,
        "task1_erratum_reference": erratum_ref,
        "definitions": {
            "primary_metric": "participant-averaged macro-F1 over fixed 19 classes (zero_division=0)",
            "hierarchy": "participant mean over 4 evaluation rotations x 5 seed units =20 units first; equal-participant aggregate",
            "bootstrap": "10000 paired participant draws PCG64 SeedSequence([20261229, comparison_index, metric_index]); metric_index macro_f1=1, balanced_accuracy=2, foreground_macro_f1=3; linear 2.5/97.5 percentiles descriptive CI",
            "grid": "2 video teacher representations (native/PCA16) x 2 IMU student representations (native/PCA16) x uniform 3/10/30 min + all pairs; T=1; matched shuffled controls 5 seeds",
            "solver": "objective unchanged 0.5||W||_F^2 + C*sum_rows_cross_entropy(P,softmax(XW+b)), C=1.0; L-BFGS-B stage + preconditioned Newton-CG polish; acceptance strictly grad_inf_norm <=1e-8; no silent iteration-limit acceptance",
            "supervised_gap": "converged soft_distill minus matched_labeled_imu at identical selected IMU rows (privileged reference)",
            "optimization_effect": "converged diagonal teacher=student representation minus old PB-R1A/B iteration-limited diagonal cell at same budget/rows; isolates optimization correction",
            "representation_effect": "2x2 teacher/student effects and interaction at converged optimum; separates representation from optimization",
        },
        "new_scoring": {
            "conditions": B.CONDITIONS,
            "teacher_representations": B.REPS,
            "student_representations": B.REPS,
            "methods": ["soft_distill_converged", "soft_distill_converged_shuffled"],
            "aggregate": new_agg,
            "contrasts": paired,
        },
        "supervised_references": sup_agg,
        "iteration_limited_reuse": old_agg,
        "optimization_effects_contrasts": {
            k: v for k, v in paired.items() if v["category"].startswith("optimization_effect")
        },
        "teacher_target_diagnostics_selected": teacher_target_summary,
        "solver_diagnostics": solver_summary,
        "reuse_parity": reuse_summary,
        "negative_transfer_fractions": negative,
        "representation_conditioning": conditioning,
        "runtime_summary": runtime_summary,
        "limitations": [
            "Development-cohort processed WEAR features sbj_1..17 only; no sbj_0/sealed/test data.",
            "Exploratory diagnostics only; no confirmatory gates, no retrospective gate changes, no target-label tuning.",
            "Processed I3D features used as given; upstream receptive-field/flow/normalization remains UNVERIFIED.",
            "Participant bootstrap treats 17 participant means as units; rotations/seeds reuse participants and overlapping pools.",
            "All converged fits solved the unchanged PB-R1A soft-distillation objective; old PB-R1A/B iteration-limited outputs preserved as historical evidence, not overwritten.",
            "Supervised references are privileged and reported separately from label-free transfer.",
            "PB-R1B task1 audit convergence denominators were affected by cross-rotation fit_id deduplication; corrected audit/erratum supplied separately without altering historical outputs.",
        ],
    }
    out_json = os.path.join(B.PUBLIC_ROOT, "PB_R1B_R_RESULTS.json")
    B.save_json_atomic(out_json, results)

    priv = {
        "schema": "pbr1br-participant-means-private-v1",
        "protocol_sha256": proto_sha,
        "participant_means": {
            "new": {"|".join(k): v for k, v in new_pmeans.items()},
            "supervised": {"|".join(k): v for k, v in sup_pmeans.items()},
            "old": {"|".join(k): v for k, v in old_pmeans.items()},
        },
    }
    B.save_json_atomic(os.path.join(B.PRIVATE_ROOT, "aggregated", "participant_means_private.json"), priv)

    # CSV
    csv_path = os.path.join(B.PUBLIC_ROOT, "CMJ_PBR1BR_COMPARISON_TABLE.csv")
    cols = ["record_type", "category", "condition", "teacher_representation", "student_representation",
            "method", "comparator", "metric", "class_id", "field", "mean", "std", "sem", "median",
            "min", "max", "n_participants", "diff_mean", "ci95_low", "ci95_high", "positive",
            "negative", "zero", "comparison_index", "notes"]
    rows = []

    def add_summary_cells(section, agg_struct, include_extended=False):
        if section == "new":
            iterator = []
            for cond, d1 in agg_struct.items():
                for trep, d2 in d1.items():
                    for srep, d3 in d2.items():
                        for method, obj in d3.items():
                            iterator.append((cond, trep, srep, method, obj))
        else:
            raise ValueError(section)
        for cond, trep, srep, method, obj in iterator:
            for metric in CORE:
                st = obj["metrics"][metric]
                rows.append({
                    "record_type": "summary", "category": "new_scoring", "condition": cond,
                    "teacher_representation": trep, "student_representation": srep,
                    "method": method, "comparator": "", "metric": metric, "class_id": "",
                    "field": "", "mean": st["mean"], "std": st["std"], "sem": st["sem"],
                    "median": st["median"], "min": st["min"], "max": st["max"],
                    "n_participants": st["n_participants"], "diff_mean": "", "ci95_low": "",
                    "ci95_high": "", "positive": "", "negative": "", "zero": "",
                    "comparison_index": "", "notes": "",
                })
            if method == "soft_distill_converged" and include_extended and "diagnostics" in obj:
                for f, st in obj["diagnostics"].items():
                    rows.append({
                        "record_type": "diagnostic", "category": "new_scoring", "condition": cond,
                        "teacher_representation": trep, "student_representation": srep,
                        "method": method, "comparator": "", "metric": f, "class_id": "",
                        "field": f, "mean": st["mean"], "std": st["std"], "sem": st["sem"],
                        "median": st["median"], "min": st["min"], "max": st["max"],
                        "n_participants": st["n_participants"], "diff_mean": "", "ci95_low": "",
                        "ci95_high": "", "positive": "", "negative": "", "zero": "",
                        "comparison_index": "", "notes": "",
                    })
            if method == "soft_distill_converged":
                for c in range(B.NUM_CLASSES):
                    cs = str(c)
                    for sub in ("precision", "recall", "f1"):
                        st = obj["per_class"][cs][sub]
                        rows.append({
                            "record_type": "per_class", "category": "new_scoring", "condition": cond,
                            "teacher_representation": trep, "student_representation": srep,
                            "method": method, "comparator": "", "metric": sub, "class_id": c,
                            "field": "", "mean": st["mean"], "std": st["std"], "sem": st["sem"],
                            "median": st["median"], "min": st["min"], "max": st["max"],
                            "n_participants": st["n_participants"], "diff_mean": "", "ci95_low": "",
                            "ci95_high": "", "positive": "", "negative": "", "zero": "",
                            "comparison_index": "",
                            "notes": f"support_mean={obj['per_class'][cs]['support']['mean']:.4f}" if sub == "f1" else "",
                        })

    add_summary_cells("new", new_agg, include_extended=True)
    # supervised summary
    for method, dc in sup_agg.items():
        for cond, dr in dc.items():
            for rep, obj in dr.items():
                for metric in CORE:
                    st = obj["metrics"][metric]
                    rows.append({
                        "record_type": "summary", "category": "supervised_reference",
                        "condition": cond, "teacher_representation": "", "student_representation": rep,
                        "method": method, "comparator": "", "metric": metric, "class_id": "",
                        "field": "", "mean": st["mean"], "std": st["std"], "sem": st["sem"],
                        "median": st["median"], "min": st["min"], "max": st["max"],
                        "n_participants": st["n_participants"], "diff_mean": "", "ci95_low": "",
                        "ci95_high": "", "positive": "", "negative": "", "zero": "",
                        "comparison_index": "", "notes": "",
                    })
                if method == "supervised_video" and cond == "all_pair":
                    for c in range(B.NUM_CLASSES):
                        cs = str(c)
                        for sub in ("precision", "recall", "f1"):
                            st = obj["per_class"][cs][sub]
                            rows.append({
                                "record_type": "per_class", "category": "supervised_reference",
                                "condition": cond, "teacher_representation": rep,
                                "student_representation": "", "method": method, "comparator": "",
                                "metric": sub, "class_id": c, "field": "", "mean": st["mean"],
                                "std": st["std"], "sem": st["sem"], "median": st["median"],
                                "min": st["min"], "max": st["max"],
                                "n_participants": st["n_participants"], "diff_mean": "",
                                "ci95_low": "", "ci95_high": "", "positive": "", "negative": "",
                                "zero": "", "comparison_index": "", "notes": "",
                            })
    # iteration limited old summary
    for method, dc in old_agg.items():
        for cond, dr in dc.items():
            for rep, obj in dr.items():
                for metric in CORE:
                    st = obj["metrics"][metric]
                    rows.append({
                        "record_type": "summary", "category": "iteration_limited_reused",
                        "condition": cond, "teacher_representation": rep,
                        "student_representation": rep, "method": method, "comparator": "",
                        "metric": metric, "class_id": "", "field": "", "mean": st["mean"],
                        "std": st["std"], "sem": st["sem"], "median": st["median"],
                        "min": st["min"], "max": st["max"],
                        "n_participants": st["n_participants"], "diff_mean": "", "ci95_low": "",
                        "ci95_high": "", "positive": "", "negative": "", "zero": "",
                        "comparison_index": "", "notes": "",
                    })
    # teacher target diagnostics rows
    for cond, dd in teacher_target_summary.items():
        for trep, obj in dd.items():
            for field, st in obj.items():
                if isinstance(st, dict) and "mean" in st:
                    rows.append({
                        "record_type": "teacher_target_diagnostic", "category": "new_scoring",
                        "condition": cond, "teacher_representation": trep,
                        "student_representation": "", "method": "teacher_soft_targets",
                        "comparator": "", "metric": field, "class_id": "", "field": field,
                        "mean": st["mean"], "std": "", "sem": "", "median": "",
                        "min": st["min"], "max": st["max"], "n_participants": "",
                        "diff_mean": "", "ci95_low": "", "ci95_high": "", "positive": "",
                        "negative": "", "zero": "", "comparison_index": "", "notes": "",
                    })
    # contrast rows
    for name, obj in paired.items():
        terms = obj["terms"]
        simple = len(terms) == 2 and terms[0]["coef"] == 1.0 and terms[1]["coef"] == -1.0
        if simple:
            def fmt_term(t):
                k = t["key"]
                if t["source"] == "new":
                    return f"T{k[1]}_S{k[2]}:{k[3]}@{k[0]}"
                if t["source"] == "sup":
                    return f"{k[0]}:{k[2]}@{k[1]}"
                return f"{k[0]}:{k[2]}@{k[1]}"
            cond = terms[0]["key"][0] if terms[0]["source"] == "new" else terms[0]["key"][1]
            trep = terms[0]["key"][1] if terms[0]["source"] == "new" else ""
            srep = terms[0]["key"][2] if terms[0]["source"] == "new" else ""
            method = terms[0]["key"][3] if terms[0]["source"] == "new" else terms[0]["key"][0]
            comp = fmt_term(terms[1]) if terms[1]["source"] != "new" else terms[1]["key"][3]
        else:
            cond = terms[0]["key"][0] if isinstance(terms[0]["key"], tuple) else ""
            trep = ""; srep = ""; method = ",".join(f"{t['source']}:{t['coef']}" for t in terms)
            comp = ""
        for metric, st in obj["metrics"].items():
            rows.append({
                "record_type": "contrast", "category": obj["category"], "condition": cond,
                "teacher_representation": trep, "student_representation": srep,
                "method": method, "comparator": comp, "metric": metric, "class_id": "",
                "field": "", "mean": st.get("a_mean", ""), "std": "", "sem": "", "median": "",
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
        "n_contrasts": len(paired), "n_new_cells_groups": len(new_pmeans),
        "solver_all_converged": solver_summary["all_converged"],
        "solver_max_grad": solver_summary["max_grad_inf_norm"],
        "elapsed_s": time.perf_counter() - t0,
    }, indent=2))


if __name__ == "__main__":
    main()

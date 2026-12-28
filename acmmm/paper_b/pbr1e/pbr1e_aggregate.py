#!/usr/bin/env python3
"""PB-R1E aggregation: moment audit, F offsets, A/C/E/F metrics,
feature-dependent contrasts and inherited 10,000-draw paired bootstrap CIs.
Reads cached rotation artifacts only; no model or offset fitting.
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

import pbr1e_common as C


def _parse_transition_key(key):
    parts = key.split("|")
    if len(parts) == 4 and "minus" in parts[3]:
        return (parts[0], parts[1], parts[2], parts[3])
    if len(parts) == 3 and "minus" in parts[2]:
        return (parts[0], "", parts[1], parts[2])
    raise RuntimeError(f"bad transition key {key}")


def main():
    t0 = time.perf_counter()
    proto = C.verify_protocol()
    proto_sha = C.sha256_file(C.PROTOCOL_PATH)
    worker_proto_sha = proto.get("worker_protocol_sha256") or proto_sha
    rotations = {}
    for r in range(C.N_ROTATIONS):
        rd = C.load_json(os.path.join(C.PBR1E_PRIVATE, "rotations", f"rot{r}.json"))
        if rd.get("rotation") != r or rd.get("protocol_sha256") != worker_proto_sha:
            raise RuntimeError(f"rotation metadata mismatch {r}")
        if not rd["f_summary"]["all_accepted"]:
            raise RuntimeError(f"F offset failure in rotation {r}: {rd['f_failures']}")
        rotations[r] = rd

    cell_units = collections.defaultdict(lambda: collections.defaultdict(list))
    trans_units = collections.defaultdict(lambda: collections.defaultdict(list))
    moment_records = collections.defaultdict(list)
    cd_records = collections.defaultdict(list)
    f_records = collections.defaultdict(list)
    teacher_records = collections.defaultdict(list)
    for r, rd in rotations.items():
        for cell in rd["cells"]:
            key = (cell["condition_key"], cell["teacher_representation"],
                   cell["student_representation"], cell["arm"])
            for p, met in cell["metrics_by_participant"].items():
                cell_units[key][p].append(met)
        for tk, pmap in rd["foreground_transitions"].items():
            parsed = _parse_transition_key(tk)
            for p, met in pmap.items():
                trans_units[parsed][p].append(met)
        for rec in rd["moment_identity_records"]:
            mk = f"{rec['condition_key']}|{rec['teacher_representation']}|{rec['student_representation']}|{rec['variant']}"
            moment_records[mk].append(rec)
        for ck, rec in rd["cd_reconciliation"].items():
            cd_records[ck].append(rec)
        for ok, rec in rd["offset_metadata"].items():
            f_records[ok].append(rec)
        for tk, rec in rd["teacher_delta_checks"].items():
            teacher_records[tk].append(rec)

    def build_cell_pm(units, expected, label):
        out = {}
        for key, pmap in sorted(units.items()):
            if set(pmap.keys()) != set(C.PARTICIPANTS) or any(len(v) != expected for v in pmap.values()):
                raise RuntimeError(f"bad cell units {label} {key}")
            out[key] = {}
            for p in C.PARTICIPANTS:
                recs = pmap[p]
                rec = {m: float(np.mean([x[m] for x in recs])) for m in C.CELL_SCALAR_METRICS}
                rec["restricted_per_class_recall"] = [
                    float(np.mean([x["restricted_per_class_recall"][j] for x in recs]))
                    for j in range(18)
                ]
                out[key][p] = rec
        return out

    def build_trans_pm(units, expected, label):
        out = {}
        for key, pmap in sorted(units.items()):
            if set(pmap.keys()) != set(C.PARTICIPANTS) or any(len(v) != expected for v in pmap.values()):
                raise RuntimeError(f"bad transition units {label} {key}")
            out[key] = {}
            for p in C.PARTICIPANTS:
                recs = pmap[p]
                out[key][p] = {m: float(np.mean([x[m] for x in recs])) for m in C.TRANSITION_METRICS}
        return out

    cell_pm = build_cell_pm(cell_units, 4, "cell")
    trans_pm = build_trans_pm(trans_units, 4, "transition")
    if len(cell_pm) != 64 or len(trans_pm) != 64:
        raise RuntimeError(f"unexpected aggregate key counts {len(cell_pm)} {len(trans_pm)}")

    def summarize_pm_list(pm, metrics):
        return {m: C.D.B.summary_stats([pm[p][m] for p in C.PARTICIPANTS]) for m in metrics}

    cell_agg = {}
    for key, pm in cell_pm.items():
        cond, trep, srep, arm = key
        obj = {"metrics": summarize_pm_list(pm, C.CELL_SCALAR_METRICS), "n_participants": 17}
        obj["restricted_per_class_recall"] = {
            str(cls): {
                "mean": float(np.mean([pm[p]["restricted_per_class_recall"][cls - 1] for p in C.PARTICIPANTS])),
                "std": float(np.std([pm[p]["restricted_per_class_recall"][cls - 1] for p in C.PARTICIPANTS], ddof=1)),
            } for cls in range(1, 19)
        }
        cell_agg.setdefault(cond, {}).setdefault(trep, {}).setdefault(srep, {})[arm] = obj

    # ---- F offset metadata aggregate ----
    f_offset_agg = {}
    for ok, recs in sorted(f_records.items()):
        cond, trep, srep, arm = ok.split("|")
        if arm != "F" or len(recs) != 17:
            raise RuntimeError(f"offset metadata count/key {ok}")
        by_class = {}
        for cls in range(19):
            vals = [float(x["offset_vector"][cls]) for x in recs]
            by_class[str(cls)] = C.D.B.summary_stats(vals)
        out = {
            "n_rotations": 17,
            "control_arm": "F",
            "arm_label": C.ARM_LABELS["F"],
            "fit_data": recs[0]["fit_data"],
            "used_evaluation_observations_for_fit": False,
            "used_target_labels": False,
            "all_accepted": bool(all(x["solver"]["accepted"] for x in recs)),
            "feature_weights_unchanged_all": bool(all(x["feature_weights_unchanged"] for x in recs)),
            "F_equals_A_plus_offset_all": bool(all(x["F_equals_A_plus_offset_exact"] for x in recs)),
            "residual_abs_max": float(max(x["solver"]["max_abs_residual"] for x in recs)),
            "residual_abs_mean": float(np.mean([x["solver"]["max_abs_residual"] for x in recs])),
            "iterations_max": int(max(x["solver"]["iterations"] for x in recs)),
            "n_anchor_rows": C.D.B.summary_stats([x["n_anchor_rows"] for x in recs]),
            "offset_by_class": by_class,
            "target_definition": recs[0]["target_definition"],
        }
        f_offset_agg.setdefault(cond, {}).setdefault(trep, {}).setdefault(srep, {})["F"] = out

    # ---- Moment identity aggregate ----
    moment_detail = {}
    moment_global_max = 0.0
    moment_global_max_by_class = [0.0] * 19
    moment_n = 0
    for mk, recs in sorted(moment_records.items()):
        cond, trep, srep, variant = mk.split("|")
        if len(recs) != 17:
            raise RuntimeError(f"moment record count {mk}")
        max_abs = [max(abs(float(x["residuals"][cls])) for x in recs) for cls in range(19)]
        max_all = float(max(x["max_abs_residual"] for x in recs))
        moment_detail.setdefault(cond, {}).setdefault(trep, {}).setdefault(srep, {})[variant] = {
            "n_rotations": 17,
            "max_abs_residual_over_rotations": max_all,
            "max_abs_residual_by_class": {str(cls): float(max_abs[cls]) for cls in range(19)},
            "mean_abs_residual_by_class": {
                str(cls): float(np.mean([abs(float(x["residuals"][cls])) for x in recs]))
                for cls in range(19)
            },
            "target_mean_prob_mean_by_class": {
                str(cls): float(np.mean([float(x["target_mean_prob"][cls]) for x in recs]))
                for cls in range(19)
            },
        }
        for cls in range(19):
            moment_global_max_by_class[cls] = max(moment_global_max_by_class[cls], max_abs[cls])
        moment_global_max = max(moment_global_max, max_all)
        moment_n += len(recs)

    cd_summary = {
        "n_cell_instances": int(sum(len(v) for v in cd_records.values())),
        "max_abs_target_C_minus_D": float(max(x["target_abs_diff"] for recs in cd_records.values() for x in recs)),
        "max_abs_delta_C_minus_D": float(max(x["delta_abs_diff"] for recs in cd_records.values() for x in recs)),
        "max_abs_target_diff_vs_abs_corrected_moment_bg_residual": float(max(
            x["target_C_minus_D_vs_abs_corrected_moment_bg_residual_abs_diff"]
            for recs in cd_records.values() for x in recs)),
        "max_abs_recomputed_vs_stored_C_delta": float(max(
            x["recomputed_vs_stored_C_abs_diff"] for recs in cd_records.values() for x in recs)),
        "max_abs_recomputed_vs_stored_D_delta": float(max(
            x["recomputed_vs_stored_D_abs_diff"] for recs in cd_records.values() for x in recs)),
    }
    cd_detail = {}
    for ck, recs in sorted(cd_records.items()):
        cond, trep, srep = ck.split("|")
        cd_detail.setdefault(cond, {}).setdefault(trep, {})[srep] = {
            "n_rotations": 17,
            "max_abs_target_C_minus_D": float(max(x["target_abs_diff"] for x in recs)),
            "max_abs_delta_C_minus_D": float(max(x["delta_abs_diff"] for x in recs)),
            "mean_target_C": float(np.mean([x["target_C_corrected_teacher_anchor_mean_bg_prob"] for x in recs])),
            "mean_target_D": float(np.mean([x["target_D_corrected_student_anchor_mean_bg_prob"] for x in recs])),
            "max_abs_corrected_moment_bg_residual": float(max(abs(x["corrected_moment_bg_residual"]) for x in recs)),
        }

    # ---- Contrast specs (64) ----
    contrast_specs = []
    for cond in C.CONDITIONS:
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                for target, baseline in C.PAIR_CONTRASTS:
                    contrast_specs.append({
                        "name": f"{target}_minus_{baseline}_{cond}_T{trep}_S{srep}",
                        "category": "feature_dependent_or_intercept_control",
                        "interpretation": {
                            ("E", "F"): "feature_weight_effect_beyond_full_class_intercept_F",
                            ("F", "C"): "full_class_intercept_vs_background_only_intercept_C",
                            ("F", "A"): "full_class_intercept_only_effect_vs_original_A",
                        }[(target, baseline)],
                        "condition_key": cond, "teacher_representation": trep,
                        "student_representation": srep, "contrast": f"{target}_minus_{baseline}",
                        "terms": [
                            {"arm": target, "teacher_representation": trep, "coef": 1.0},
                            {"arm": baseline, "teacher_representation": trep, "coef": -1.0},
                        ],
                        "key_target": (cond, trep, srep, target),
                        "key_baseline": (cond, trep, srep, baseline),
                        "transition_key": f"{cond}|{trep}|{srep}|{target}_minus_{baseline}",
                    })
    for cond in C.CONDITIONS:
        for srep in C.STUDENTS:
            for arm in ("E", "F"):
                contrast_specs.append({
                    "name": f"{arm}_native_minus_A_pca16_original_{cond}_S{srep}",
                    "category": "direct_original_pca16_teacher_comparison",
                    "interpretation": f"{arm}_native_corrected_vs_original_pca16_teacher_A_direct",
                    "condition_key": cond, "teacher_representation": "native",
                    "student_representation": srep,
                    "contrast": f"{arm}_native_minus_A_pca16_original",
                    "terms": [
                        {"arm": arm, "teacher_representation": "native", "coef": 1.0},
                        {"arm": "A", "teacher_representation": "pca16_standardized", "coef": -1.0},
                    ],
                    "key_target": (cond, "native", srep, arm),
                    "key_baseline": (cond, "pca16_standardized", srep, "A"),
                    "transition_key": f"{cond}|{srep}|{arm}_native_minus_A_pca16_original",
                })
    if len(contrast_specs) != 64:
        raise RuntimeError("unexpected contrast spec count")

    bootstrap_idx = {m: i + 1 for i, m in enumerate(C.CONTRAST_METRICS)}
    contrasts = {}
    for cidx, spec in enumerate(contrast_specs, start=1):
        keyT = spec["key_target"]; keyB = spec["key_baseline"]
        if keyT not in cell_pm or keyB not in cell_pm:
            raise RuntimeError(f"missing arm key {keyT} or {keyB}")
        out_m = {}
        for metric in C.CONTRAST_METRICS:
            vecT = np.asarray([cell_pm[keyT][p][metric] for p in C.PARTICIPANTS], dtype=np.float64)
            vecB = np.asarray([cell_pm[keyB][p][metric] for p in C.PARTICIPANTS], dtype=np.float64)
            vec = vecT - vecB
            b = C.D.B.bootstrap_paired(vec, np.zeros_like(vec),
                                       [C.BOOTSTRAP_RNG_BASE, cidx, bootstrap_idx[metric]])
            b["a_mean"] = float(np.mean(vecT))
            b["b_mean"] = float(np.mean(vecB))
            out_m[metric] = b
        pc = {}
        for cls in range(1, 19):
            vT = np.asarray([cell_pm[keyT][p]["restricted_per_class_recall"][cls - 1] for p in C.PARTICIPANTS], dtype=np.float64)
            vB = np.asarray([cell_pm[keyB][p]["restricted_per_class_recall"][cls - 1] for p in C.PARTICIPANTS], dtype=np.float64)
            vec = vT - vB
            b = C.D.B.bootstrap_paired(vec, np.zeros_like(vec),
                                       [C.BOOTSTRAP_RNG_BASE, 1000 + cidx, cls])
            pc[str(cls)] = b
        contrasts[spec["name"]] = {
            "category": spec["category"],
            "interpretation": spec["interpretation"],
            "condition_key": spec["condition_key"],
            "teacher_representation": spec["teacher_representation"],
            "student_representation": spec["student_representation"],
            "contrast": spec["contrast"],
            "terms": spec["terms"],
            "comparison_index": cidx,
            "transition_key": spec["transition_key"],
            "bootstrap_keys": {m: [C.BOOTSTRAP_RNG_BASE, cidx, bootstrap_idx[m]] for m in C.CONTRAST_METRICS},
            "metrics": out_m,
            "restricted_per_class_recall_changes": pc,
        }

    # ---- Transition aggregate + CIs ----
    trans_agg = {}
    for tidx, spec in enumerate(contrast_specs, start=1):
        tk = spec["transition_key"]
        parsed = _parse_transition_key(tk)
        if parsed not in trans_pm:
            raise RuntimeError(f"missing transition key {tk}")
        metrics = {}
        bkeys = {}
        for midx, metric in enumerate(C.TRANSITION_METRICS, start=1):
            vals = np.asarray([trans_pm[parsed][p][metric] for p in C.PARTICIPANTS], dtype=np.float64)
            st = C.D.B.summary_stats(vals)
            bk = [C.BOOTSTRAP_RNG_BASE, 2000 + tidx, midx]
            b = C.D.B.bootstrap_paired(vals, np.zeros_like(vals), bk)
            st.update({"ci95_low": b["ci95_low"], "ci95_high": b["ci95_high"]})
            metrics[metric] = st
            bkeys[metric] = bk
        trans_agg[tk] = {
            "condition_key": spec["condition_key"],
            "teacher_representation": spec["teacher_representation"],
            "student_representation": spec["student_representation"],
            "category": spec["category"],
            "interpretation": spec["interpretation"],
            "terms": spec["terms"],
            "comparison_index": tidx,
            "metrics": metrics,
            "bootstrap_keys": bkeys,
        }

    # ---- Summaries ----
    hist = [rd["historical_parity"] for rd in rotations.values()]
    fsum = [rd["f_summary"] for rd in rotations.values()]
    self_f = [rd["full_class_offset_self_test"] for rd in rotations.values()]
    self_d = [rd["background_offset_self_test"] for rd in rotations.values()]
    self_m = [rd["matching_self_test"] for rd in rotations.values()]
    rt = [rd["runtime"] for rd in rotations.values()]
    counts_sum = collections.Counter()
    for rd in rotations.values():
        for k, v in rd["counts"].items():
            counts_sum[k] += int(v)
    teacher_max = 0.0
    for tk, recs in teacher_records.items():
        for x in recs:
            teacher_max = max(teacher_max, abs(x["target_reference_abs_diff"]),
                              abs(x["stored_adjusted_prob_abs_diff"]),
                              x["recomputed_residual_abs"], x["stored_residual_abs_diff"])
    summary = {
        "moment_identity": {
            "n_fit_records": int(moment_n),
            "n_fits_expected": 17 * 4 * 2 * 2 * 2,
            "max_abs_residual_all_fits_all_classes": float(moment_global_max),
            "max_abs_residual_by_class": {str(i): float(x) for i, x in enumerate(moment_global_max_by_class)},
            "c_d_reconciliation": cd_summary,
        },
        "full_class_F": {
            "n_attempted": int(sum(x["n_attempted"] for x in fsum)),
            "n_accepted": int(sum(x["n_accepted"] for x in fsum)),
            "n_failed": int(sum(x["n_failed"] for x in fsum)),
            "all_accepted": bool(all(x["all_accepted"] for x in fsum)),
            "max_abs_residual_all19": float(max(x["max_abs_residual_all19"] for x in fsum)),
            "all_feature_weights_unchanged": bool(all(
                all(rec["feature_weights_unchanged"] for rec in v) for v in f_records.values())),
            "all_F_equals_A_plus_offset": bool(all(
                all(rec["F_equals_A_plus_offset_exact"] for rec in v) for v in f_records.values())),
        },
        "teacher_delta_parity": {
            "n_checks": int(sum(len(v) for v in teacher_records.values())),
            "max_abs_difference": float(teacher_max),
        },
        "historical_parity": {
            "r1d_metric_checks_total": int(sum(x["r1d_metric_checks"] for x in hist)),
            "r1d_metric_all_close": bool(all(x["r1d_metric_all_close"] for x in hist)),
            "r1d_metric_max_abs_diff": float(max(x["r1d_metric_max_abs_diff"] for x in hist)),
            "r1d_C_D_offset_and_target_checks_total": int(sum(x["r1d_C_D_offset_and_target_checks"] for x in hist)),
            "r1d_C_D_offset_and_target_all_close": bool(all(x["r1d_C_D_offset_and_target_all_close"] for x in hist)),
            "r1d_C_D_offset_and_target_max_abs_diff": float(max(x["r1d_C_D_offset_and_target_max_abs_diff"] for x in hist)),
            "pb1br_prediction_parity_all_rotations": bool(all(x["pb1br_prediction_parity"] for x in hist)),
            "pb1cr_prediction_parity_all_rotations": bool(all(x["pb1cr_prediction_parity"] for x in hist)),
        },
        "self_tests": {
            "full_class_offset_self_tests_all_passed": bool(all(x["passed"] for x in self_f)),
            "background_offset_self_tests_all_passed": bool(all(x["passed"] for x in self_d)),
            "matching_self_tests_all_passed": bool(all(x["passed"] for x in self_m)),
        },
        "runtime_summary": {
            "rotation_wall_s_sum": float(sum(x["wall_s"] for x in rt)),
            "rotation_cpu_s_sum": float(sum(x["cpu_s"] for x in rt)),
            "rotation_wall_s_mean_max": [float(np.mean([x["wall_s"] for x in rt])), float(np.max([x["wall_s"] for x in rt]))],
            "rotation_cpu_s_mean_max": [float(np.mean([x["cpu_s"] for x in rt])), float(np.max([x["cpu_s"] for x in rt]))],
            "peak_rss_bytes_max": int(max(x["peak_rss_bytes"] for x in rt)),
            **{f"total_{k}": int(v) for k, v in sorted(counts_sum.items())},
        },
    }

    results = {
        "schema": "pbr1e-public-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": proto_sha,
        "worker_protocol_sha256": worker_proto_sha,
        "pbr1d_protocol_sha256": C.PBR1D_PROTOCOL_SHA,
        "pbr1cr_protocol_sha256": C.PBR1CR_PROTOCOL_SHA,
        "base_head": proto["base_head"],
        "stage": "PB-R1E intercept moment identity, full-class control F and feature-dependent transfer",
        "numerical_environment": C.numerical_environment(),
        "definitions": {
            "arms": C.ARM_LABELS,
            "continuous_19class_metrics": C.CONTINUOUS_METRICS,
            "restricted_foreground_metrics": C.RESTRICTED_METRICS,
            "transition_metrics": C.TRANSITION_METRICS,
            "restricted_foreground_domain": "only evaluation rows y_true>0; classes 1..18 renormalized by softmax of logits[:,1:]",
            "ordinary_foreground_macro_f1": "19-class model macro-F1 over foreground classes, not restricted renormalized classification",
            "F_control": "original student weights/intercepts frozen; 18 free additive class offsets d with d[18]=0 minimizing anchored CE to corrected teacher full 19-class targets; no labels; no evaluation observations; F foreground ordering intentionally not assumed preserved",
            "contrast_categories": {
                "E_minus_F": "feature-weight dependent effect beyond full-class intercept-only control F",
                "F_minus_C": "full-class intercept adjustment minus R1D background-only offset C",
                "F_minus_A": "full-class intercept-only effect vs unmodified original A",
                "direct_original_pca16": "native teacher E/F minus original PCA16 teacher A (same student representation/budget)",
            },
            "primary_diagnostic": {
                "condition": C.PRIMARY_CONDITION, "teacher": C.PRIMARY_TEACHER, "student": C.PRIMARY_STUDENT,
                "contrasts": [
                    f"E_minus_F_{C.PRIMARY_CONDITION}_T{C.PRIMARY_TEACHER}_S{C.PRIMARY_STUDENT}",
                    f"F_minus_C_{C.PRIMARY_CONDITION}_T{C.PRIMARY_TEACHER}_S{C.PRIMARY_STUDENT}",
                    f"F_minus_A_{C.PRIMARY_CONDITION}_T{C.PRIMARY_TEACHER}_S{C.PRIMARY_STUDENT}",
                    f"E_native_minus_A_pca16_original_{C.PRIMARY_CONDITION}_S{C.PRIMARY_STUDENT}",
                    f"F_native_minus_A_pca16_original_{C.PRIMARY_CONDITION}_S{C.PRIMARY_STUDENT}",
                ],
            },
            "all_pair_reported_separately": True,
            "bootstrap": {
                "draws": C.BOOTSTRAP_DRAWS, "paired": True, "rng_base": C.BOOTSTRAP_RNG_BASE,
                "resample": "17 participant indices with replacement; participant-mean paired difference; linear 2.5/97.5 percentiles",
            },
        },
        "cell_aggregate": cell_agg,
        "f_offset_metadata_aggregate": f_offset_agg,
        "moment_identity_aggregate": moment_detail,
        "cd_reconciliation_aggregate": cd_detail,
        "contrasts": contrasts,
        "foreground_transition_aggregate": trans_agg,
        "summaries": summary,
        "limitations": [
            "Development-cohort processed WEAR sbj_1..17 only; no sealed/sbj_0/test data.",
            "PB-R1E reuses existing PB-R1B-R/PB-R1C-R maps and PB-R1C-R corrected teacher targets; no new model training.",
            "F is an intercept-only full-class post-hoc control; it may change foreground ordering and is not assumed foreground-invariant.",
            "Restricted foreground metrics use true-foreground-only renormalization and are reported separately from continuous 19-class metrics.",
            "All effects are descriptive participant-paired bootstrap contrasts, not confirmatory gates or target-label-tuned results.",
            "External OpenPack/MM-Fit qualification is documentation/repository inspection only; no datasets downloaded, installed or executed.",
        ],
    }
    os.makedirs(os.path.join(C.PBR1E_PRIVATE, "aggregated"), exist_ok=True)
    res_path = os.path.join(C.PUBLIC_ROOT, "PB_R1E_RESULTS.json")
    C.save_json_atomic(res_path, results)
    C.save_json_atomic(os.path.join(C.PBR1E_PRIVATE, "aggregated", "participant_means_private.json"), {
        "cell_participant_means": {
            "|".join(k): v for k, v in cell_pm.items()
        },
        "transition_participant_means": {
            "|".join([str(x) if x is not None else "" for x in k]): v for k, v in trans_pm.items()
        },
    })

    # ---- Comparison CSV ----
    csv_path = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR1E_COMPARISON_TABLE.csv")
    cols = ["record_type", "category", "condition_key", "teacher_representation",
            "student_representation", "arm", "baseline_arm", "metric", "class_id", "field",
            "mean", "std", "sem", "median", "min", "max", "n_participants", "diff_mean",
            "ci95_low", "ci95_high", "positive", "negative", "zero", "comparison_index", "notes"]
    rows = []
    def row(**kw):
        r = {c: "" for c in cols}; r.update(kw); return r
    for cond in C.CONDITIONS:
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                for arm in C.ARMS:
                    obj = cell_agg[cond][trep][srep][arm]
                    for metric in C.CELL_SCALAR_METRICS:
                        st = obj["metrics"][metric]
                        rows.append(row(record_type="cell_metric",
                                        category="continuous_19class" if metric in C.CONTINUOUS_METRICS else "restricted_foreground",
                                        condition_key=cond, teacher_representation=trep, student_representation=srep,
                                        arm=arm, metric=metric, mean=st["mean"], std=st["std"], sem=st["sem"],
                                        median=st["median"], min=st["min"], max=st["max"],
                                        n_participants=17))
                    for cls, st in obj["restricted_per_class_recall"].items():
                        rows.append(row(record_type="cell_per_class_recall", category="restricted_foreground",
                                        condition_key=cond, teacher_representation=trep, student_representation=srep,
                                        arm=arm, metric="restricted_per_class_recall", class_id=cls,
                                        mean=st["mean"], std=st["std"], n_participants=17))
    for name, obj in contrasts.items():
        for metric in C.CONTRAST_METRICS:
            st = obj["metrics"][metric]
            rows.append(row(record_type="contrast", category=obj["category"],
                            condition_key=obj["condition_key"], teacher_representation=obj["teacher_representation"],
                            student_representation=obj["student_representation"], arm="", baseline_arm="",
                            metric=metric, mean=st.get("a_mean", ""), diff_mean=st["diff_mean"],
                            ci95_low=st["ci95_low"], ci95_high=st["ci95_high"],
                            positive=st["positive"], negative=st["negative"], zero=st["zero"],
                            n_participants=17, comparison_index=obj["comparison_index"],
                            notes=name))
        for cls, st in obj["restricted_per_class_recall_changes"].items():
            rows.append(row(record_type="contrast_per_class_recall", category=obj["category"],
                            condition_key=obj["condition_key"], teacher_representation=obj["teacher_representation"],
                            student_representation=obj["student_representation"],
                            metric="restricted_per_class_recall", class_id=cls,
                            diff_mean=st["diff_mean"], ci95_low=st["ci95_low"], ci95_high=st["ci95_high"],
                            positive=st["positive"], negative=st["negative"], zero=st["zero"],
                            n_participants=17, comparison_index=obj["comparison_index"], notes=name))
    for name, obj in trans_agg.items():
        for metric in C.TRANSITION_METRICS:
            st = obj["metrics"][metric]
            rows.append(row(record_type="foreground_transition", category=obj["category"],
                            condition_key=obj["condition_key"], teacher_representation=obj["teacher_representation"],
                            student_representation=obj["student_representation"],
                            metric=metric, mean=st["mean"], std=st["std"], sem=st["sem"],
                            median=st["median"], min=st["min"], max=st["max"],
                            ci95_low=st["ci95_low"], ci95_high=st["ci95_high"],
                            n_participants=17, comparison_index=obj["comparison_index"], notes=name))
    for cond, d1 in f_offset_agg.items():
        for trep, d2 in d1.items():
            for srep, d3 in d2.items():
                obj = d3["F"]
                for cls, st in obj["offset_by_class"].items():
                    rows.append(row(record_type="f_offset_by_class", category="full_class_control_F",
                                    condition_key=cond, teacher_representation=trep,
                                    student_representation=srep, arm="F", metric="offset_vector",
                                    class_id=cls, mean=st["mean"], std=st["std"], sem=st["sem"],
                                    median=st["median"], min=st["min"], max=st["max"],
                                    n_participants=17, field="offset",
                                    notes=f"residual_abs_max={obj['residual_abs_max']:.3e}"))
    for cond, d1 in moment_detail.items():
        for trep, d2 in d1.items():
            for srep, d3 in d2.items():
                for variant, obj in d3.items():
                    rows.append(row(record_type="moment_identity", category="intercept_moment_identity",
                                    condition_key=cond, teacher_representation=trep,
                                    student_representation=srep, arm=variant,
                                    metric="max_abs_residual", field="all_19_classes",
                                    max=obj["max_abs_residual_over_rotations"], n_participants=17,
                                    notes="all_classes"))
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(json.dumps({
        "results": res_path, "results_bytes": os.path.getsize(res_path),
        "csv": csv_path, "csv_bytes": os.path.getsize(csv_path), "csv_rows": len(rows),
        "cells": len(cell_pm), "contrasts": len(contrasts), "transitions": len(trans_agg),
        "moment_n": moment_n, "max_moment_residual": moment_global_max,
        "f_max_residual": summary["full_class_F"]["max_abs_residual_all19"],
    }, indent=2))


if __name__ == "__main__":
    main()

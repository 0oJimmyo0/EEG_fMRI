#!/usr/bin/env python3
"""PB-R1D aggregation: matched post-hoc controls A-E, restricted foreground
metrics, transitions, participant-paired bootstrap effects E-A/B/C/D.
Reads cached rotation artifacts only; no model fitting or scoring.
"""
from __future__ import annotations

import collections
import csv
import json
import math
import os
import sys
import time

import pbr1d_common as C

import numpy as np


def main():
    t0 = time.perf_counter()
    proto = C.verify_protocol()
    proto_sha = C.sha256_file(C.PROTOCOL_PATH)
    rotations = {}
    for r in range(C.N_ROTATIONS):
        rd = C.load_json(os.path.join(C.PBR1D_PRIVATE, "rotations", f"rot{r}.json"))
        if rd.get("rotation") != r or rd.get("protocol_sha256") != proto_sha:
            raise RuntimeError(f"rotation metadata mismatch {r}")
        rotations[r] = rd

    # ---- Participant mean units for arms ----
    cell_units = collections.defaultdict(lambda: collections.defaultdict(list))
    trans_units = collections.defaultdict(lambda: collections.defaultdict(list))
    offset_records = collections.defaultdict(list)
    teacher_records = collections.defaultdict(list)
    for r, rd in rotations.items():
        for cell in rd["cells"]:
            key = (cell["condition_key"], cell["teacher_representation"],
                   cell["student_representation"], cell["arm"])
            for p, met in cell["metrics_by_participant"].items():
                cell_units[key][p].append(met)
        for tk, pmap in rd["foreground_transitions"].items():
            parts = tk.split("|")
            # cond|teacher|student|E_vs_<control>
            control = parts[3].split("E_vs_")[1]
            key = (parts[0], parts[1], parts[2], control)
            for p, met in pmap.items():
                trans_units[key][p].append(met)
        for ok, rec in rd["offset_metadata"].items():
            offset_records[ok].append(rec)
        for tk, rec in rd["teacher_delta_checks"].items():
            teacher_records[tk].append(rec)

    def build_cell_pm(units, expected, label):
        out = {}
        for key, pmap in sorted(units.items()):
            if set(pmap.keys()) != set(C.PARTICIPANTS) or any(len(v) != expected for v in pmap.values()):
                raise RuntimeError(f"bad cell units {label} {key}: {set(len(v) for v in pmap.values())}")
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
    if len(cell_pm) != 80 or len(trans_pm) != 64:
        raise RuntimeError(f"unexpected aggregate key counts {len(cell_pm)} {len(trans_pm)}")

    def summarize_pm_list(pm, metrics):
        return {m: C.B.summary_stats([pm[p][m] for p in C.PARTICIPANTS]) for m in metrics}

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

    # ---- Offset metadata aggregate ----
    offset_agg = {}
    for ok, recs in sorted(offset_records.items()):
        parts = ok.split("|")
        cond, trep, srep, arm = parts
        if len(recs) != 17:
            raise RuntimeError(f"offset metadata rotation count {ok}")
        out = {
            "n_rotations": 17, "control_arm": arm, "arm_label": recs[0]["arm_label"],
            "fit_data": recs[0]["fit_data"],
            "foreground_invariance_all_passed": bool(all(x["foreground_invariance_all_passed"] for x in recs)),
            "foreground_max_abs_diff_max": float(max(x["foreground_max_abs_diff"] for x in recs)),
            "foreground_pairwise_max_abs_diff_max": float(max(x["foreground_pairwise_max_abs_diff"] for x in recs)),
            "foreground_only_argmax_disagreements_max": int(max(x["foreground_only_argmax_disagreements"] for x in recs)),
            "offset_delta": C.B.summary_stats([x["offset_delta"] for x in recs]),
        }
        if arm in ("C", "D"):
            out.update({
                "target_q": C.B.summary_stats([x["target_q"] for x in recs]),
                "residual_abs_max": float(max(x["residual_abs"] for x in recs)),
                "residual_abs_mean": float(np.mean([x["residual_abs"] for x in recs])),
                "anchor_rows_summary": C.B.summary_stats([x["n_anchor_rows"] for x in recs]),
                "target_definition": recs[0]["target_definition"],
            })
        else:
            out["teacher_delta_implied_residual_abs_max"] = float(max(x["teacher_delta_implied_residual_abs"] for x in recs))
            out["teacher_delta_source"] = recs[0]["teacher_delta_source"]
        offset_agg.setdefault(cond, {}).setdefault(trep, {}).setdefault(srep, {})[arm] = out

    teacher_delta_agg = {}
    for tk, recs in sorted(teacher_records.items()):
        if len(recs) != 17:
            raise RuntimeError(f"teacher delta rotation count {tk}")
        teacher_delta_agg[tk] = {
            "n_rotations": 17, "source_teacher": recs[0]["source_teacher"],
            "reference_teacher": recs[0]["reference_teacher"],
            "delta_abs_diff_max": float(max(x["delta_abs_diff"] for x in recs)),
            "stored_adjusted_prob_abs_diff_max": float(max(x["stored_adjusted_prob_abs_diff"] for x in recs)),
            "stored_residual_abs_diff_max": float(max(x["stored_residual_abs_diff"] for x in recs)),
            "recomputed_teacher_delta_residual_abs_max": float(max(x["recomputed_teacher_delta_residual_abs"] for x in recs)),
            "stored_teacher_delta_implied_residual_abs_max": float(max(x["stored_teacher_delta_implied_residual_abs"] for x in recs)),
            "all_checks_passed": bool(all(x["checks_passed"] for x in recs)),
        }

    # ---- Contrasts E - control (A/B/C/D) ----
    bootstrap_idx = {m: i + 1 for i, m in enumerate(C.CONTRAST_METRICS)}
    contrast_specs = []
    for cond in C.CONDITIONS:
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                for control in ("A", "B", "C", "D"):
                    contrast_specs.append((cond, trep, srep, control))
    contrasts = {}
    for cidx, (cond, trep, srep, control) in enumerate(contrast_specs, start=1):
        keyE = (cond, trep, srep, "E")
        keyC = (cond, trep, srep, control)
        if keyE not in cell_pm or keyC not in cell_pm:
            raise RuntimeError(f"missing arm key {keyE} or {keyC}")
        name = f"E_minus_{control}_{cond}_T{trep}_S{srep}"
        out_m = {}
        for metric in C.CONTRAST_METRICS:
            vecE = np.asarray([cell_pm[keyE][p][metric] for p in C.PARTICIPANTS], dtype=np.float64)
            vecC = np.asarray([cell_pm[keyC][p][metric] for p in C.PARTICIPANTS], dtype=np.float64)
            vec = vecE - vecC
            b = C.B.bootstrap_paired(vec, np.zeros_like(vec),
                                     [C.BOOTSTRAP_RNG_BASE, cidx, bootstrap_idx[metric]])
            b["a_mean"] = float(np.mean(vecE))
            b["b_mean"] = float(np.mean(vecC))
            out_m[metric] = b
        pc = {}
        for cls in range(1, 19):
            vE = np.asarray([cell_pm[keyE][p]["restricted_per_class_recall"][cls - 1] for p in C.PARTICIPANTS], dtype=np.float64)
            vC = np.asarray([cell_pm[keyC][p]["restricted_per_class_recall"][cls - 1] for p in C.PARTICIPANTS], dtype=np.float64)
            vec = vE - vC
            b = C.B.bootstrap_paired(vec, np.zeros_like(vec),
                                     [C.BOOTSTRAP_RNG_BASE, 1000 + cidx, cls])
            pc[str(cls)] = b
        contrasts[name] = {
            "category": "posthoc_control_contrast",
            "condition_key": cond, "teacher_representation": trep, "student_representation": srep,
            "contrast": f"E_minus_{control}", "control_arm": control,
            "terms": [{"arm": "E", "coef": 1.0}, {"arm": control, "coef": -1.0}],
            "comparison_index": cidx,
            "bootstrap_keys": {m: [C.BOOTSTRAP_RNG_BASE, cidx, bootstrap_idx[m]] for m in C.CONTRAST_METRICS},
            "metrics": out_m,
            "restricted_per_class_recall_changes": pc,
        }

    # ---- Transition aggregate + bootstrap CIs ----
    trans_agg = {}
    tidx = 0
    for cond in C.CONDITIONS:
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                for control in ("A", "B", "C", "D"):
                    tidx += 1
                    key = (cond, trep, srep, control)
                    pm = trans_pm[key]
                    metrics = {}
                    bkeys = {}
                    for midx, metric in enumerate(C.TRANSITION_METRICS, start=1):
                        vals = np.asarray([pm[p][metric] for p in C.PARTICIPANTS], dtype=np.float64)
                        st = C.B.summary_stats(vals)
                        bk = [C.BOOTSTRAP_RNG_BASE, 2000 + tidx, midx]
                        b = C.B.bootstrap_paired(vals, np.zeros_like(vals), bk)
                        st.update({"ci95_low": b["ci95_low"], "ci95_high": b["ci95_high"]})
                        metrics[metric] = st
                        bkeys[metric] = bk
                    trans_agg[f"E_vs_{control}_{cond}_T{trep}_S{srep}"] = {
                        "condition_key": cond, "teacher_representation": trep,
                        "student_representation": srep, "control_arm": control,
                        "comparison_index": tidx, "metrics": metrics,
                        "bootstrap_keys": bkeys,
                    }

    # ---- Solver/parity/control/runtime summaries ----
    hist = [rd["historical_parity"] for rd in rotations.values()]
    ctrl = [rd["control_checks"] for rd in rotations.values()]
    offself = [rd["offset_self_test"] for rd in rotations.values()]
    matchself = [rd["matching_self_test"] for rd in rotations.values()]
    rt = [rd["runtime"] for rd in rotations.values()]
    counts_sum = collections.Counter()
    for rd in rotations.values():
        for k, v in rd["counts"].items():
            counts_sum[k] += int(v)
    summary = {
        "historical_parity": {
            "original_predictions_checked_total": int(sum(x["original_predictions_checked"] for x in hist)),
            "corrected_predictions_checked_total": int(sum(x["corrected_predictions_checked"] for x in hist)),
            "original_predictions_all_exact": bool(all(x["original_predictions_all_exact"] for x in hist)),
            "corrected_predictions_all_exact": bool(all(x["corrected_predictions_all_exact"] for x in hist)),
            "original_metrics_all_close": bool(all(x["original_metrics_all_close"] for x in hist)),
            "corrected_metrics_all_close": bool(all(x["corrected_metrics_all_close"] for x in hist)),
            "max_original_metric_abs_diff": float(max(x["max_original_metric_abs_diff"] for x in hist)),
            "max_corrected_metric_abs_diff": float(max(x["max_corrected_metric_abs_diff"] for x in hist)),
        },
        "control_checks": {
            "all_passed": bool(all(x["all_passed"] for x in ctrl)),
            "max_foreground_abs_diff": float(max(x["max_foreground_abs_diff"] for x in ctrl)),
            "max_foreground_pairwise_abs_diff": float(max(x["max_foreground_pairwise_abs_diff"] for x in ctrl)),
            "max_foreground_only_argmax_disagreements": int(max(x["max_foreground_only_argmax_disagreements"] for x in ctrl)),
            "max_offset_fit_residual_abs": float(max(x["max_offset_fit_residual_abs"] for x in ctrl)),
            "max_teacher_delta_abs_diff": float(max(x["max_teacher_delta_abs_diff"] for x in ctrl)),
            "max_teacher_delta_residual_abs": float(max(x["max_teacher_delta_residual_abs"] for x in ctrl)),
        },
        "self_tests": {
            "offset_self_tests_all_passed": bool(all(x["passed"] for x in offself)),
            "matching_self_tests_all_passed": bool(all(x["passed"] for x in matchself)),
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
        "schema": "pbr1d-public-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": proto_sha,
        "pbr1cr_protocol_sha256": C.PBR1CR_PROTOCOL_SHA,
        "base_head": proto.get("base_head"),
        "stage": "PB-R1D teacher-side versus post-hoc adjustment mechanism identification",
        "numerical_environment": C.numerical_environment(),
        "definitions": {
            "rotations_manifests_solver_metrics_environment": "inherited verified PB-R1C-R/PB-R1C/PB-R1B-R/PB-R1A artifacts and deterministic CPU environment; no retraining performed in PB-R1D",
            "arms": C.ARM_LABELS,
            "B_teacher_delta": "corresponding teacher-side scalar delta from PB-R1C-R selected-anchor probability matching added directly to original student class-0 logits; teacher delta reconstructed/verified from PB-R1C teacher maps and selected anchor videos; no student refit",
            "C_student_offset_matching_corrected_teacher": "solve scalar class-0 offset on original student selected-anchor IMU logits so mean softmax background prob equals corrected teacher selected-anchor mean background prob; apply to original student evaluation logits; no evaluation observations for fitting",
            "D_student_offset_matching_corrected_student": "solve scalar class-0 offset on original student selected-anchor IMU logits so mean softmax background prob equals corrected student E selected-anchor IMU mean background prob; apply to original student evaluation logits; no evaluation observations for fitting",
            "E_teacher_corrected_retrained_student": "PB-R1C-R bidirectional_bg_prob_match retrained student maps reused; no new training",
            "continuous_19class_metrics": "ordinary 19-class softmax evaluation on all observations; macro_f1 is 19-class macro-F1; foreground_macro_f1 is 19-class model macro-F1 over classes 1-18 (background predictions remain errors and is NOT restricted foreground classification)",
            "foreground_vs_background_auroc_auprc": "binary foreground (y>0) vs background (y=0) using foreground probability 1-Q[:,0] as continuous score; AUROC orientation-invariant; AUPRC foreground-positive average precision; foreground_prevalence reported for base-rate context",
            "foreground_coverage": "predicted_foreground_classes_present = number of 18 foreground classes predicted at least once; foreground_coverage_fraction = count/18; separate from restricted macro-F1",
            "restricted_foreground_metrics": "computed ONLY on true foreground evaluation observations (y>0), excluding background output and renormalizing classes 1-18: restricted_macro_f1 fixed 18-class macro-F1 zero_division=0; restricted_balanced_accuracy sklearn balanced_accuracy_score on true foreground rows with restricted predictions; restricted_top1_accuracy mean restricted argmax equals true class; restricted_nll mean -log max(renormalized foreground prob true class,1e-12); restricted_per_class_recall fixed 18 classes zero_division=0; mean/median true-class rank = 1 + number of foreground classes with strictly greater logit; top3/top5 rank fractions",
            "transitions": "true foreground rows: E restricted top-1 vs control A/B/C/D; correct-to-incorrect = control correct and E incorrect; incorrect-to-correct = control incorrect and E correct; rank improvement/worsening/unchanged relativeto control; rates and counts",
            "offset_verification": "C/D solved by stable bracketed root finding; absolute probability residual<=1e-10; B/C/D preserve all foreground logits, every foreground pairwise difference, foreground-only argmax and restricted foreground probabilities exactly",
            "hierarchy": "student/cell participant mean over 4 evaluation rotations (one evaluation per rotation per participant); equal-participant aggregate across 17; bootstrap resamples 17 participant means",
            "bootstrap": {"draws": 10000, "paired": True,
                          "rng": "numpy PCG64 SeedSequence([20261229, comparison_index, metric_index])",
                          "contrast_order": "conditions 3m_uniform,10m_uniform,30m_uniform,all_pair x teachers native,pca16_standardized x students native,pca16 x controls A,B,C,D; comparison_index 1..64",
                          "metric_order": C.CONTRAST_METRICS,
                          "per_class_recall_key": "[20261229, 1000+comparison_index, class_index 1..18]",
                          "transition_key": "[20261229, 2000+transition_index, metric_index]; transition order same condition x teacher x student x control A..D",
                          "transition_metric_order": C.TRANSITION_METRICS},
            "primary_diagnostic": {"condition": C.PRIMARY_CONDITION, "teacher": C.PRIMARY_TEACHER, "student": C.PRIMARY_STUDENT,
                                   "contrasts": [f"E_minus_{a}_{C.PRIMARY_CONDITION}_T{C.PRIMARY_TEACHER}_S{C.PRIMARY_STUDENT}" for a in ("A", "B", "C", "D")]},
            "all_pair_view": "all_pair reported separately; no outcome selection",
        },
        "cell_aggregate": cell_agg,
        "offset_metadata_aggregate": offset_agg,
        "teacher_delta_parity_aggregate": teacher_delta_agg,
        "contrasts": contrasts,
        "foreground_transition_aggregate": trans_agg,
        "summaries": summary,
        "limitations": [
            "Development-cohort processed WEAR sbj_1..17 only; no sealed/sbj_0/test data.",
            "Exploratory mechanism diagnostics only; no confirmatory gates, no target-label tuning or retrospective gate changes.",
            "Processed I3D features upstream receptive-field/flow/normalization remains UNVERIFIED.",
            "No retraining or architecture change; A-D post-hoc controls evaluate existing original/corrected model maps.",
            "B/C/D preserve foreground-only ordering exactly by construction; restricted foreground classification is distinct from ordinary 19-class foreground_macro_f1.",
            "Bootstrap treats 17 participant means as paired units despite repeated rotations; descriptive CIs.",
        ],
    }
    out_json = os.path.join(C.PUBLIC_ROOT, "PB_R1D_RESULTS.json")
    C.save_json_atomic(out_json, results)
    C.save_json_atomic(os.path.join(C.PBR1D_PRIVATE, "aggregated", "participant_means_private.json"), {
        "schema": "pbr1d-participant-means-private-v1",
        "protocol_sha256": proto_sha,
        "participant_means": {
            "cells": {"|".join(k): v for k, v in cell_pm.items()},
            "transitions": {"|".join(k): v for k, v in trans_pm.items()},
        },
    })

    # ---- CSV ----
    csv_path = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR1D_COMPARISON_TABLE.csv")
    cols = ["record_type", "category", "condition_key", "teacher_representation",
            "student_representation", "arm", "control_arm", "metric", "class_id", "field",
            "mean", "std", "sem", "median", "min", "max", "n_participants", "diff_mean",
            "ci95_low", "ci95_high", "positive", "negative", "zero", "comparison_index", "notes"]
    rows = []
    def row(**kw):
        r = {c: "" for c in cols}; r.update(kw); return r

    for key, obj in sorted(cell_agg.items()):
        cond, trep, srep, arm = key
        for metric in C.CELL_SCALAR_METRICS:
            st = obj["metrics"][metric]
            rows.append(row(record_type="cell_metric", category="continuous_19class" if metric in C.CONTINUOUS_METRICS else "restricted_foreground",
                            condition_key=cond, teacher_representation=trep, student_representation=srep, arm=arm,
                            metric=metric, mean=st["mean"], std=st["std"], sem=st["sem"], median=st["median"],
                            min=st["min"], max=st["max"], n_participants=st["n_participants"]))
        for cls, st in obj["restricted_per_class_recall"].items():
            rows.append(row(record_type="cell_per_class_recall", category="restricted_foreground",
                            condition_key=cond, teacher_representation=trep, student_representation=srep, arm=arm,
                            metric="restricted_per_class_recall", class_id=cls, mean=st["mean"], std=st["std"],
                            n_participants=17))
    for name, obj in contrasts.items():
        for metric in C.CONTRAST_METRICS:
            st = obj["metrics"][metric]
            rows.append(row(record_type="contrast", category="posthoc_control_contrast",
                            condition_key=obj["condition_key"], teacher_representation=obj["teacher_representation"],
                            student_representation=obj["student_representation"], arm="E", control_arm=obj["control_arm"],
                            metric=metric, mean=st.get("a_mean", ""), diff_mean=st["diff_mean"],
                            ci95_low=st["ci95_low"], ci95_high=st["ci95_high"], positive=st["positive"],
                            negative=st["negative"], zero=st["zero"], n_participants=17,
                            comparison_index=obj["comparison_index"], notes=name))
        for cls, st in obj["restricted_per_class_recall_changes"].items():
            rows.append(row(record_type="contrast_per_class_recall", category="restricted_foreground",
                            condition_key=obj["condition_key"], teacher_representation=obj["teacher_representation"],
                            student_representation=obj["student_representation"], arm="E", control_arm=obj["control_arm"],
                            metric="restricted_per_class_recall", class_id=cls, diff_mean=st["diff_mean"],
                            ci95_low=st["ci95_low"], ci95_high=st["ci95_high"], positive=st["positive"],
                            negative=st["negative"], zero=st["zero"], n_participants=17,
                            comparison_index=obj["comparison_index"], notes=name))
    for name, obj in trans_agg.items():
        for metric in C.TRANSITION_METRICS:
            st = obj["metrics"][metric]
            rows.append(row(record_type="foreground_transition", category="foreground_transition_or_ranking",
                            condition_key=obj["condition_key"], teacher_representation=obj["teacher_representation"],
                            student_representation=obj["student_representation"], arm="E", control_arm=obj["control_arm"],
                            metric=metric, mean=st["mean"], std=st["std"], sem=st["sem"], median=st["median"],
                            min=st["min"], max=st["max"], ci95_low=st["ci95_low"], ci95_high=st["ci95_high"],
                            n_participants=17, comparison_index=obj["comparison_index"], notes=name))
    for cond, d1 in offset_agg.items():
        for trep, d2 in d1.items():
            for srep, d3 in d2.items():
                for arm, obj in d3.items():
                    for field in ("offset_delta", "target_q", "residual_abs_max", "residual_abs_mean",
                                  "foreground_max_abs_diff_max", "foreground_pairwise_max_abs_diff_max",
                                  "foreground_only_argmax_disagreements_max"):
                        if field in obj:
                            val = obj[field]
                            if isinstance(val, dict):
                                rows.append(row(record_type="offset_metadata", category="control_offset",
                                                condition_key=cond, teacher_representation=trep, student_representation=srep,
                                                arm=arm, metric=field, mean=val.get("mean", ""), std=val.get("std", ""),
                                                min=val.get("min", ""), max=val.get("max", ""), n_participants=17))
                            else:
                                rows.append(row(record_type="offset_metadata", category="control_offset",
                                                condition_key=cond, teacher_representation=trep, student_representation=srep,
                                                arm=arm, metric=field, max=val, n_participants=17))
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(json.dumps({
        "public_json": out_json, "public_json_bytes": os.path.getsize(out_json),
        "csv": csv_path, "csv_bytes": os.path.getsize(csv_path), "csv_rows": len(rows),
        "n_cell_keys": len(cell_pm), "n_transition_keys": len(trans_pm), "n_contrasts": len(contrasts),
        "elapsed_s": time.perf_counter() - t0,
    }, indent=2))


if __name__ == "__main__":
    main()

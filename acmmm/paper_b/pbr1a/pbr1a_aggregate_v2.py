#!/usr/bin/env python3
"""PB-R1A aggregation v2 (corrected nested defaultdict initialization; no score change): participant-first means, 10,000 paired bootstrap CIs,
per-class outcomes, negative transfer, label-free ridge sensitivity, gates,
selection coverage/redundancy summaries, and public JSON/CSV.

Participant-level means are written only to the authorized private root.
"""
from __future__ import annotations

import argparse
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
import pbr1a_common as P

PROTOCOL_PATH = os.path.join(P.STAGE_PUBLIC, "CMJ_PBR1A_PROTOCOL_FROZEN.json")
AUDIT_PATH = os.path.join(P.STAGE_PUBLIC, "CMJ_PBR1A_AUDIT_RECEIPT.json")
CORE_METRICS = ["macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy"]
BOOT_METRICS = ["macro_f1", "balanced_accuracy", "foreground_macro_f1"]
TRANSFER_METHODS = ["lightalign_ridge", "direct_logit_ridge", "procrustes", "soft_distill", "historical_alignment"]
SHUFFLED_METHODS = [m + "_shuffled" for m in TRANSFER_METHODS]
CELL_ORDER = ["all_pair"] + [f"{b}_{s}" for b in P.BUDGET_ORDER for s in P.STRATEGIES]


def cell_id(budget, strategy):
    return "all_pair" if (budget == "all" and strategy == "all") else f"{budget}_{strategy}"


def summary_stats(vals):
    v = np.asarray([float(x) for x in vals], dtype=np.float64)
    n = int(v.size)
    std = float(np.std(v, ddof=1)) if n > 1 else 0.0
    return {
        "n_participants": n,
        "mean": float(np.mean(v)),
        "std": std,
        "sem": float(std / math.sqrt(n)) if n > 0 else 0.0,
        "median": float(np.median(v)),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
    }


def bootstrap_paired(a, b, key):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.shape[0] != len(P.PARTICIPANTS):
        raise ValueError("bootstrap participant vector mismatch")
    diff = a - b
    rng = P.rng_for(key)
    idx = rng.integers(0, len(P.PARTICIPANTS), size=(10000, len(P.PARTICIPANTS)))
    draws = np.mean(diff[idx], axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975], method="linear")
    return {
        "diff_mean": float(np.mean(diff)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "positive": int(np.sum(diff > 0)),
        "negative": int(np.sum(diff < 0)),
        "zero": int(np.sum(diff == 0)),
        "draws": 10000,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotations-dir", default=os.path.join(P.PRIVATE_ROOT, "rotations"))
    args = ap.parse_args()
    t0 = time.perf_counter()
    proto = P.load_json(PROTOCOL_PATH)
    proto_sha = P.sha256_file(PROTOCOL_PATH)
    audit_sha = P.sha256_file(AUDIT_PATH)

    rotations = {}
    for r in range(P.N_ROTATIONS):
        path = os.path.join(args.rotations_dir, f"rot{r}.json")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        d = P.load_json(path)
        if d.get("rotation") != r or d.get("protocol_sha256") != proto_sha:
            raise RuntimeError("rotation result metadata mismatch")
        rotations[r] = d

    # Collect participant units (each participant appears in 4 eval rotations x 5 seeds = 20 units).
    units = collections.defaultdict(lambda: collections.defaultdict(list))
    cell_units = collections.defaultdict(lambda: collections.defaultdict(list))
    for r, d in rotations.items():
        for cell in d["cells"]:
            cid = cell_id(cell["budget"], cell["strategy"])
            key = (cid, cell["representation"], cell["method"])
            for seed in cell["seeds"]:
                for p, met in cell["metrics_by_participant"].items():
                    units[key][p].append(met)
                    cell_units[(cid, cell["representation"], cell["method"])][p].append((r, int(seed)))

    # Verify 20 units per participant for every cell.
    for key, pmap in units.items():
        if set(pmap.keys()) != set(P.PARTICIPANTS):
            raise RuntimeError(f"missing participants for {key}")
        counts = {p: len(v) for p, v in pmap.items()}
        if any(v != 20 for v in counts.values()):
            raise RuntimeError(f"expected 20 units per participant for {key}, got {set(counts.values())}")

    # Participant-level means and aggregate summaries.
    participant_means = {}
    aggregate = collections.defaultdict(lambda: collections.defaultdict(dict))
    for key, pmap in units.items():
        cid, rep, method = key
        pmeans = {}
        for p in P.PARTICIPANTS:
            mets = pmap[p]
            rec = {}
            for m in CORE_METRICS:
                rec[m] = float(np.mean([x[m] for x in mets]))
            # per-class participant means
            pc = {}
            for c in range(P.NUM_CLASSES):
                cs = str(c)
                pc[cs] = {
                    "precision": float(np.mean([x["per_class"][cs]["precision"] for x in mets])),
                    "recall": float(np.mean([x["per_class"][cs]["recall"] for x in mets])),
                    "f1": float(np.mean([x["per_class"][cs]["f1"] for x in mets])),
                    "support": float(np.mean([x["per_class"][cs]["support"] for x in mets])),
                }
            rec["per_class"] = pc
            pmeans[p] = rec
        participant_means.setdefault(cid, {}).setdefault(rep, {})[method] = pmeans
        summ = {}
        for m in CORE_METRICS:
            summ[m] = summary_stats([pmeans[p][m] for p in P.PARTICIPANTS])
        pc_summ = {}
        for c in range(P.NUM_CLASSES):
            cs = str(c)
            pc_summ[cs] = {}
            for sub in ("precision", "recall", "f1", "support"):
                pc_summ[cs][sub] = summary_stats([pmeans[p]["per_class"][cs][sub] for p in P.PARTICIPANTS])
        aggregate[cid][rep][method] = {
            "metrics": summ,
            "per_class": pc_summ,
            "n_participant_units": 20,
        }

    # Ordered comparison list (frozen deterministic ordering).
    comparisons_def = []

    def add_comp(name, cid_a, rep_a, meth_a, cid_b, rep_b, meth_b, category, metric=None):
        comparisons_def.append({
            "name": name, "a": (cid_a, rep_a, meth_a), "b": (cid_b, rep_b, meth_b),
            "category": category, "metric_filter": metric,
        })

    # All-pair primary vs every comparator, both representations.
    for rep in P.REPRESENTATIONS:
        methods_avail = sorted(aggregate["all_pair"][rep].keys())
        for meth in methods_avail:
            if meth == "lightalign_ridge":
                continue
            add_comp(f"all_pair_{rep}_lightalign_ridge_vs_{meth}",
                     "all_pair", rep, "lightalign_ridge", "all_pair", rep, meth, "all_pair")
        # each transfer vs its own shuffled control
        for m in TRANSFER_METHODS:
            sm = m + "_shuffled"
            if sm in aggregate["all_pair"][rep] and m in aggregate["all_pair"][rep]:
                add_comp(f"all_pair_{rep}_{m}_vs_{sm}", "all_pair", rep, m,
                         "all_pair", rep, sm, "shuffled_control")
    # 3-minute baseline comparisons: all-pair primary vs every 3m method x strategy.
    for rep in P.REPRESENTATIONS:
        for b in ("3m",):
            for s in P.STRATEGIES:
                cid = f"{b}_{s}"
                if rep not in aggregate.get(cid, {}):
                    continue
                for meth in sorted(aggregate.get(cid, {}).get(rep, {}).keys()):
                    add_comp(f"all_pair_{rep}_lightalign_ridge_vs_{cid}_{meth}",
                             "all_pair", rep, "lightalign_ridge", cid, rep, meth, "three_minute_baseline")
    # Temporal allocation comparisons at each budget for primary ridge.
    for rep in P.REPRESENTATIONS:
        for b in P.BUDGET_ORDER:
            for a_s, b_s, tag in (("random", "contiguous", "random_vs_contiguous"),
                                  ("uniform", "contiguous", "uniform_vs_contiguous"),
                                  ("random", "uniform", "random_vs_uniform")):
                ca, cb = f"{b}_{a_s}", f"{b}_{b_s}"
                add_comp(f"{tag}_{b}_{rep}", ca, rep, "lightalign_ridge", cb, rep,
                         "lightalign_ridge", "temporal_allocation")
    # Deduplicate while preserving order.
    seen = set()
    comparisons = []
    for c in comparisons_def:
        if c["name"] in seen:
            continue
        seen.add(c["name"])
        comparisons.append(c)

    def get_metric_vec(cid, rep, method, metric):
        if cid not in participant_means or rep not in participant_means[cid] or method not in participant_means[cid][rep]:
            return None
        pm = participant_means[cid][rep][method]
        return np.asarray([pm[p][metric] for p in P.PARTICIPANTS], dtype=np.float64)

    paired = {}
    for comp_idx, comp in enumerate(comparisons):
        ca, ra, ma = comp["a"]
        cb, rb, mb = comp["b"]
        out_metrics = {}
        for metric_idx, metric in enumerate(BOOT_METRICS):
            va = get_metric_vec(ca, ra, ma, metric)
            vb = get_metric_vec(cb, rb, mb, metric)
            if va is None or vb is None:
                continue
            res = bootstrap_paired(va, vb, [P.BOOTSTRAP_RNG_BASE, comp_idx + 1, metric_idx + 1])
            res["a_mean"] = float(np.mean(va))
            res["b_mean"] = float(np.mean(vb))
            out_metrics[metric] = res
        paired[comp["name"]] = {
            "category": comp["category"],
            "a": {"cell": ca, "representation": ra, "method": ma},
            "b": {"cell": cb, "representation": rb, "method": mb},
            "metrics": out_metrics,
        }

    # Gates (native primary; frozen thresholds; no outcome changes).
    def mean_of(cid, rep, method, metric="macro_f1"):
        return float(aggregate[cid][rep][method]["metrics"][metric]["mean"])

    gates = {}
    sv = mean_of("all_pair", "native", "supervised_video")
    si = mean_of("all_pair", "native", "supervised_imu")
    gates["G1"] = {
        "definition": "supervised video >40% macro-F1 AND supervised IMU >40% macro-F1 (native, all available anchor rows, participant-averaged)",
        "supervised_video_macro_f1": sv, "supervised_imu_macro_f1": si,
        "threshold_strict": 0.40,
        "passed": bool(sv > 0.40 and si > 0.40),
    }
    g2_a = mean_of("all_pair", "native", "lightalign_ridge")
    g2_b = mean_of("all_pair", "native", "lightalign_ridge_shuffled")
    g2_comp = paired.get("all_pair_native_lightalign_ridge_vs_lightalign_ridge_shuffled")
    gates["G2"] = {
        "definition": "all-pair primary transfer (LightAlign-style ridge, native) exceeds its shuffled-pair control by >=5 pp macro-F1",
        "all_pair_transfer_macro_f1": g2_a,
        "shuffled_control_macro_f1": g2_b,
        "difference_pp": 100.0 * (g2_a - g2_b),
        "threshold_pp": 5.0,
        "passed": bool(g2_a - g2_b >= 0.05),
        "ci95_macro_f1": g2_comp["metrics"]["macro_f1"] if g2_comp else None,
    }
    # Strongest 3-minute baseline among non-privileged transfer methods, native.
    three_cands = []
    for m in TRANSFER_METHODS:
        for s in P.STRATEGIES:
            cid = f"3m_{s}"
            if cid in aggregate and "native" in aggregate[cid] and m in aggregate[cid]["native"]:
                three_cands.append((mean_of(cid, "native", m), m, s, cid))
    three_cands.sort(key=lambda x: (-x[0], x[1], x[2]))
    best_val, best_m, best_s, best_cid = three_cands[0]
    g3_comp_name = f"all_pair_native_lightalign_ridge_vs_{best_cid}_{best_m}"
    g3_comp = paired.get(g3_comp_name)
    gates["G3"] = {
        "definition": "all-pair primary transfer (LightAlign-style ridge, native) exceeds strongest 3-minute transfer baseline by >=5 pp macro-F1",
        "all_pair_transfer_macro_f1": g2_a,
        "strongest_3m_baseline": {
            "method": best_m, "strategy": best_s, "cell": best_cid, "macro_f1": best_val,
            "selection_rule": "max participant-averaged macro-F1 over four other transfer methods + primary ridge at 3m across contiguous/uniform/random; lexicographic tie-break",
        },
        "difference_pp": 100.0 * (g2_a - best_val),
        "threshold_pp": 5.0,
        "passed": bool(g2_a - best_val >= 0.05),
        "ci95_macro_f1": g3_comp["metrics"]["macro_f1"] if g3_comp else None,
    }
    g4_a = mean_of("3m_random", "native", "lightalign_ridge")
    g4_b = mean_of("3m_contiguous", "native", "lightalign_ridge")
    g4_comp = paired.get("random_vs_contiguous_3m_native")
    gates["G4"] = {
        "definition": "at 3 minutes, random dispersed > contiguous by >=3 pp macro-F1 using identical prespecified LightAlign-style ridge transfer (native)",
        "random_dispersed_macro_f1": g4_a,
        "contiguous_macro_f1": g4_b,
        "difference_pp": 100.0 * (g4_a - g4_b),
        "threshold_pp": 3.0,
        "passed": bool(g4_a - g4_b >= 0.03),
        "ci95_macro_f1": g4_comp["metrics"]["macro_f1"] if g4_comp else None,
    }
    uniform_comparison = {
        "note": "uniform comparison reported separately; not a gate",
        "uniform_minus_contiguous_3m_native": paired.get("uniform_vs_contiguous_3m_native"),
        "random_minus_uniform_3m_native": paired.get("random_vs_uniform_3m_native"),
        "uniform_macro_f1_3m_native": mean_of("3m_uniform", "native", "lightalign_ridge"),
    }

    # Negative transfer summary.
    negative = {"definition": "fraction of 17 participants with method participant-mean macro-F1 strictly below comparator participant-mean macro-F1"}
    def neg_rate(cid, rep, method, comparator):
        a = get_metric_vec(cid, rep, method, "macro_f1")
        b = get_metric_vec(cid, rep, comparator, "macro_f1")
        if a is None or b is None:
            return None
        return {"fraction_participants_negative": float(np.mean(a < b)),
                "n_participants_negative": int(np.sum(a < b)),
                "n_participants": len(P.PARTICIPANTS)}
    for rep in P.REPRESENTATIONS:
        block = {}
        for m in sorted(aggregate["all_pair"][rep].keys()):
            rec = {}
            rec["vs_majority"] = neg_rate("all_pair", rep, m, "majority")
            rec["vs_supervised_imu"] = neg_rate("all_pair", rep, m, "supervised_imu")
            if m in TRANSFER_METHODS:
                rec["vs_own_shuffled"] = neg_rate("all_pair", rep, m, m + "_shuffled")
            block[m] = rec
        negative[rep] = block

    # Ridge regularization sensitivity aggregation (label-free GCV alpha selection).
    sens_units = collections.defaultdict(lambda: collections.defaultdict(list))
    gcv_vals = collections.defaultdict(list)
    alpha_selected = collections.defaultdict(collections.Counter)
    for r, d in rotations.items():
        for rec in d["ridge_sensitivity"]:
            cid = cell_id(rec["budget"], rec["strategy"])
            for seed in rec["seeds"]:
                for p, val in rec["macro_f1_by_participant"].items():
                    sens_units[(cid, rec["representation"], float(rec["alpha"]))][p].append(float(val))
            gcv_vals[(cid, rec["representation"], float(rec["alpha"]))].append(float(rec["gcv"]))
        for fid, meta in d["fit_metadata"].items():
            if meta.get("method") == "lightalign_ridge":
                # derive cell from fit id is awkward; metadata lacks budget; skip here and count from cells
                pass
        for cell in d["cells"]:
            if cell["method"] == "lightalign_ridge":
                cid = cell_id(cell["budget"], cell["strategy"])
                fid = cell["fit_id"]
                meta = d["fit_metadata"][fid]
                for seed in cell["seeds"]:
                    alpha_selected[(cid, cell["representation"])][float(meta["alpha"])] += 1
    sensitivity = {}
    for (cid, rep, alpha), pmap in sorted(sens_units.items()):
        if set(pmap.keys()) != set(P.PARTICIPANTS):
            raise RuntimeError("sensitivity participant coverage incomplete")
        if any(len(v) != 20 for v in pmap.values()):
            raise RuntimeError("sensitivity units per participant != 20")
        pmeans = {p: float(np.mean(pmap[p])) for p in P.PARTICIPANTS}
        sensitivity.setdefault(cid, {}).setdefault(rep, {})[str(alpha)] = {
            "macro_f1": summary_stats([pmeans[p] for p in P.PARTICIPANTS]),
            "mean_gcv": float(np.mean(gcv_vals[(cid, rep, alpha)])),
        }
    reg_selection = {}
    for (cid, rep), counter in sorted(alpha_selected.items()):
        total = int(sum(counter.values()))
        reg_selection.setdefault(cid, {})[rep] = {
            "n_fits_with_seed_expansion": total,
            "selected_alpha_counts": {str(k): int(v) for k, v in sorted(counter.items())},
            "selected_alpha_fraction": {str(k): float(v / total) for k, v in sorted(counter.items())},
        }

    # Selection diagnostics aggregation over rotation x seed (deterministic selections repeated per seed).
    sel_units = collections.defaultdict(list)
    for r, d in rotations.items():
        diags = d["selection_diagnostics"]
        for seed in P.SEEDS:
            for cid in CELL_ORDER:
                if cid == "all_pair":
                    key = "all_pair"
                else:
                    budget, strategy = cid.split("_", 1)
                    key = cid if strategy in ("contiguous", "uniform") else f"{budget}_random_seed{seed}"
                if key not in diags:
                    raise RuntimeError(f"missing selection diagnostics {key}")
                sel_units[cid].append(diags[key])
    selection_summary = {}
    for cid in CELL_ORDER:
        recs = sel_units[cid]
        if not recs:
            continue
        def stat(field):
            vals = [float(x[field]) for x in recs]
            return {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        cc = np.zeros(P.NUM_CLASSES, dtype=np.float64)
        for x in recs:
            for c in range(P.NUM_CLASSES):
                cc[c] += float(x["class_counts_19"][str(c)])
        cc /= len(recs)
        selection_summary[cid] = {
            "n_rotation_seed_manifests": len(recs),
            "actual_duration_s": stat("actual_duration_s"),
            "n_rows": stat("n_rows"),
            "classes_present_19": stat("classes_present_19"),
            "foreground_classes_present_18": stat("foreground_classes_present_18"),
            "class_coverage_19_fraction": stat("class_coverage_19_fraction"),
            "foreground_class_coverage_18_fraction": stat("foreground_class_coverage_18_fraction"),
            "normalized_class_entropy": stat("normalized_class_entropy"),
            "class_redundancy": stat("class_redundancy"),
            "temporal_block_redundancy": stat("temporal_block_redundancy"),
            "feature_redundancy_imu_native": stat("feature_redundancy_imu_native"),
            "feature_redundancy_video_native": stat("feature_redundancy_video_native"),
            "mean_class_counts_19": {str(c): float(cc[c]) for c in range(P.NUM_CLASSES)},
        }

    # Linear ridge/logit equivalence summary.
    eq_recs = []
    for r, d in rotations.items():
        eq_recs.extend(d.get("linear_ridge_logit_equivalence", []))
    eq_summary = {
        "n_checks": len(eq_recs),
        "all_pass_atol_1e-8": bool(all(x["pass_atol_1e-8"] for x in eq_recs)) if eq_recs else False,
        "max_abs_logit_diff_over_checks": float(max((x["max_abs_logit_diff"] for x in eq_recs), default=float("nan"))),
        "all_predictions_equal": bool(all(x["predictions_equal"] for x in eq_recs)) if eq_recs else False,
        "by_representation": {
            rep: {
                "n": len([x for x in eq_recs if x["representation"] == rep]),
                "max_abs_logit_diff": float(max([x["max_abs_logit_diff"] for x in eq_recs if x["representation"] == rep], default=float("nan"))),
            } for rep in P.REPRESENTATIONS
        },
    }

    # Runtime/memory summary.
    runtime_rows = [d["runtime"] for d in rotations.values()]
    runtime_summary = {
        "rotation_wall_s_sum": float(sum(x["wall_s"] for x in runtime_rows)),
        "rotation_cpu_s_sum": float(sum(x["cpu_s"] for x in runtime_rows)),
        "rotation_wall_s_mean_max": [float(np.mean([x["wall_s"] for x in runtime_rows])),
                                     float(np.max([x["wall_s"] for x in runtime_rows]))],
        "rotation_cpu_s_mean_max": [float(np.mean([x["cpu_s"] for x in runtime_rows])),
                                    float(np.max([x["cpu_s"] for x in runtime_rows]))],
        "peak_rss_bytes_max": int(max(x["peak_rss_bytes"] for x in runtime_rows)),
        "total_cells": int(sum(x["n_cells"] for x in runtime_rows)),
        "total_unique_fits": int(sum(x["n_fits"] for x in runtime_rows)),
    }

    # Build public aggregate JSON.
    results = {
        "schema": "pbr1a-public-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": proto_sha,
        "audit_receipt_sha256": audit_sha,
        "base_head": proto.get("base_head"),
        "protocol_freeze_commit": proto.get("freeze_commit"),
        "stage": "PB-R1A ACM MM 2027 Paper B real-data recognition, few-pair transfer and temporal allocation feasibility",
        "primary_definition": {
            "deployment": "IMU-only",
            "transfer": "LightAlign-style full-feature ridge (label-free GCV alpha) mapped through frozen video teacher linear logits",
            "metric": "participant-averaged macro-F1 over fixed 19 classes (0 background + 1..18 activities)",
            "aggregation": "participant mean over 4 rotations x 5 seeds =20 units first; unweighted mean across 17 participants",
            "primary_cell": "all_pair, native features",
            "pca16": "diagnostic only",
        },
        "authorized_participants": P.PARTICIPANTS,
        "seeds": P.SEEDS,
        "rotations": P.N_ROTATIONS,
        "representations": P.REPRESENTATIONS,
        "cells": CELL_ORDER,
        "core_metrics": CORE_METRICS,
        "bootstrap_metrics": BOOT_METRICS,
        "aggregate": aggregate,
        "paired_differences": paired,
        "gates": gates,
        "uniform_comparison_reported_separately": uniform_comparison,
        "negative_transfer": negative,
        "ridge_regularization": {
            "alpha_grid": P.RIDGE_ALPHAS.tolist(),
            "selection_rule": "closed-form GCV (label-free) on paired anchors; no evaluation labels used",
            "selected_alpha_distribution": reg_selection,
            "sensitivity_macro_f1_by_alpha": sensitivity,
        },
        "linear_ridge_logit_equivalence": eq_summary,
        "selection_diagnostics_post_hoc": selection_summary,
        "runtime_summary": runtime_summary,
        "limitations": [
            "Development-cohort processed WEAR features sbj_1..17 only; no sbj_0/sealed/test data.",
            "I3D internal receptive field, optical-flow support and upstream normalization fit remain UNVERIFIED; processed features used as given.",
            "One-second nonoverlapping frame classification protocol with PB-N3B midpoint labels; not an official WEAR temporal-detection reproduction.",
            "Offline pair-selection simulation only; no wearable energy, real-time, causal-sensing or deployment claim.",
            "Repeated rotations/seeds reuse participants and overlapping training pools; participant bootstrap treats 17 participant means as units.",
            "Privileged references are reported separately and not treated as transfer methods.",
            "Historical predictive alignment native solver is iterative preconditioned CG on the same objective; convergence records are preserved.",
        ],
    }
    public_json = os.path.join(P.PUBLIC_ROOT, "PB_R1A_RESULTS.json")
    P.save_json_atomic(public_json, results)

    # Private participant-level means only.
    priv = {
        "schema": "pbr1a-participant-means-private-v1",
        "protocol_sha256": proto_sha,
        "participant_means": participant_means,
    }
    P.save_json_atomic(os.path.join(P.PRIVATE_ROOT, "aggregated", "participant_means_private.json"), priv)

    # CSV comparison table.
    csv_path = os.path.join(P.PUBLIC_ROOT, "CMJ_PBR1A_COMPARISON_TABLE.csv")
    cols = [
        "record_type", "representation", "cell", "method", "comparator", "metric", "class_id",
        "budget", "strategy", "mean", "std", "sem", "median", "min", "max", "n_participants",
        "diff_mean", "ci95_low", "ci95_high", "positive", "negative", "zero",
        "threshold", "passed", "notes",
    ]
    rows = []
    # Summary rows for every aggregate cell/method/rep, plus per-class rows.
    for cid in CELL_ORDER:
        if cid not in aggregate:
            continue
        for rep in P.REPRESENTATIONS:
            if rep not in aggregate[cid]:
                continue
            for method in sorted(aggregate[cid][rep].keys()):
                obj = aggregate[cid][rep][method]
                for metric in CORE_METRICS:
                    st = obj["metrics"][metric]
                    rows.append({
                        "record_type": "summary", "representation": rep, "cell": cid,
                        "method": method, "comparator": "", "metric": metric, "class_id": "",
                        "budget": "all" if cid == "all_pair" else cid.split("_")[0],
                        "strategy": "all" if cid == "all_pair" else cid.split("_", 1)[1],
                        "mean": st["mean"], "std": st["std"], "sem": st["sem"], "median": st["median"],
                        "min": st["min"], "max": st["max"], "n_participants": st["n_participants"],
                        "diff_mean": "", "ci95_low": "", "ci95_high": "", "positive": "",
                        "negative": "", "zero": "", "threshold": "", "passed": "",
                        "notes": "",
                    })
                # per-class rows for all_pair and native primary 3m temporal cells
                if cid == "all_pair" or (rep == "native" and cid.startswith("3m_")):
                    for c in range(P.NUM_CLASSES):
                        cs = str(c)
                        for sub in ("precision", "recall", "f1"):
                            st = obj["per_class"][cs][sub]
                            rows.append({
                                "record_type": "per_class", "representation": rep, "cell": cid,
                                "method": method, "comparator": "", "metric": sub, "class_id": c,
                                "budget": "all" if cid == "all_pair" else cid.split("_")[0],
                                "strategy": "all" if cid == "all_pair" else cid.split("_", 1)[1],
                                "mean": st["mean"], "std": st["std"], "sem": st["sem"],
                                "median": st["median"], "min": st["min"], "max": st["max"],
                                "n_participants": st["n_participants"],
                                "diff_mean": "", "ci95_low": "", "ci95_high": "", "positive": "",
                                "negative": "", "zero": "", "threshold": "", "passed": "",
                                "notes": f"{obj['per_class'][cs]['support']['mean']:.4f}" if sub == "f1" else "",
                            })
    # Comparison rows.
    for name, obj in paired.items():
        a = obj["a"]; b = obj["b"]
        for metric, st in obj["metrics"].items():
            rows.append({
                "record_type": "comparison", "representation": a["representation"] if a["representation"] == b["representation"] else "mixed",
                "cell": a["cell"] if a["cell"] == b["cell"] else f"{a['cell']}->{b['cell']}",
                "method": a["method"], "comparator": b["method"], "metric": metric, "class_id": "",
                "budget": "", "strategy": "",
                "mean": st["a_mean"], "std": "", "sem": "", "median": "", "min": "", "max": "",
                "n_participants": len(P.PARTICIPANTS),
                "diff_mean": st["diff_mean"], "ci95_low": st["ci95_low"], "ci95_high": st["ci95_high"],
                "positive": st["positive"], "negative": st["negative"], "zero": st["zero"],
                "threshold": "", "passed": "", "notes": name,
            })
    # Gate rows.
    for gname, g in gates.items():
        rows.append({
            "record_type": "gate", "representation": "native", "cell": "gate",
            "method": "lightalign_ridge" if gname in ("G2", "G3", "G4") else "supervised",
            "comparator": "", "metric": "macro_f1", "class_id": "", "budget": "", "strategy": "",
            "mean": g.get("difference_pp", ""), "std": "", "sem": "", "median": "", "min": "", "max": "",
            "n_participants": len(P.PARTICIPANTS), "diff_mean": "", "ci95_low": "", "ci95_high": "",
            "positive": "", "negative": "", "zero": "", "threshold": g.get("threshold_pp", 40.0 if gname == "G1" else ""),
            "passed": g["passed"], "notes": g["definition"],
        })
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    print(json.dumps({
        "public_json": public_json,
        "public_json_bytes": os.path.getsize(public_json),
        "csv": csv_path,
        "csv_bytes": os.path.getsize(csv_path),
        "csv_rows": len(rows),
        "gates": {k: v["passed"] for k, v in gates.items()},
        "gate_diffs_pp": {k: v.get("difference_pp") for k, v in gates.items() if "difference_pp" in v},
        "elapsed_s": time.perf_counter() - t0,
    }, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""PB-R1B aggregation v3 (corrected nested aggregate dict initialization + PB-R1B new 10m uniform soft cell inclusion in selection comparison; no score/metric/CI change): learning curves, sensitivity, selection comparison,
post-hoc coverage, matched supervised IMU gaps, participant bootstrap CIs,
public JSON/CSV and private participant means.

Reads cached private rotation artifacts only; never fits models.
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
import pbr1b_common as B  # noqa: E402

CORE_METRICS = ["macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy"]
BOOT_METRICS = ["macro_f1", "balanced_accuracy", "foreground_macro_f1"]
LEARNING_STRATEGIES = ["contiguous", "uniform", "random"]
LEARNING_CELL_ORDER = ["all_pair"] + [f"{b}_{s}" for b in B.LEARNING_BUDGETS for s in LEARNING_STRATEGIES]
SEL_METHODS = ["uniform", "kcenter_imu", "doptimal_imu"]
SEL_BUDGETS = ["3m", "10m"]


def metric_mean(agg, cell, rep, method, metric="macro_f1"):
    return float(agg[cell][rep][method]["metrics"][metric]["mean"])


def main():
    t0 = time.perf_counter()
    proto = B.load_json(B.PROTOCOL_PATH)
    proto_sha = B.sha256_file(B.PROTOCOL_PATH)
    pbr1a_sha = B.sha256_file(B.PBR1A_PROTOCOL_PATH)
    if pbr1a_sha != B.PBR1A_PROTOCOL_SHA:
        raise RuntimeError("PB-R1A protocol hash mismatch")

    rotations_new = {}
    rotations_old = {}
    for r in range(B.N_ROTATIONS):
        pn = os.path.join(B.PRIVATE_ROOT, "rotations", f"rot{r}.json")
        po = os.path.join(B.PBR1A_PRIVATE, "rotations", f"rot{r}.json")
        dn = B.load_json(pn)
        do = B.load_json(po)
        if dn.get("rotation") != r or dn.get("protocol_sha256") != proto_sha:
            raise RuntimeError(f"PB-R1B rotation metadata mismatch {r}")
        if do.get("rotation") != r or do.get("protocol_sha256") != B.PBR1A_PROTOCOL_SHA:
            raise RuntimeError(f"PB-R1A rotation metadata mismatch {r}")
        rotations_new[r] = dn
        rotations_old[r] = do

    # Collect canonical cell units for learning curves and selection comparison.
    units = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))

    def add_cell(section, cid, cell, source):
        method = cell["method"]
        rep = cell["representation"]
        if method not in ("soft_distill", "soft_distill_shuffled", "matched_labeled_imu"):
            return
        for seed in cell["seeds"]:
            for p, met in cell["metrics_by_participant"].items():
                units[section][(cid, rep, method)][p].append({
                    "metrics": met,
                    "rotation": int(cell.get("rotation", -1)),
                    "seed": int(seed),
                    "source": source,
                    "fit_id": cell["fit_id"],
                })

    # PB-R1A reused cells
    for r, d in rotations_old.items():
        for cell in d["cells"]:
            c2 = dict(cell)
            c2["rotation"] = r
            method = cell["method"]
            budget = cell["budget"]
            strategy = cell["strategy"]
            rep = cell["representation"]
            cid = B.learning_cell_key(budget, strategy)
            if method in ("soft_distill", "soft_distill_shuffled", "matched_labeled_imu"):
                if cid in LEARNING_CELL_ORDER:
                    add_cell("learning", cid, c2, "pbr1a_reused")
            if (method in ("soft_distill", "matched_labeled_imu") and budget in SEL_BUDGETS
                    and strategy == "uniform" and rep == "pca16"):
                add_cell("selection", f"{budget}_uniform", c2, "pbr1a_reused")
    # PB-R1B new cells
    for r, d in rotations_new.items():
        for cell in d["new_cells"]:
            c2 = dict(cell)
            c2["rotation"] = r
            method = cell["method"]
            budget = cell["budget"]
            strategy = cell["strategy"]
            cid = B.learning_cell_key(budget, strategy)
            if cid in LEARNING_CELL_ORDER:
                add_cell("learning", cid, c2, "pbr1b_new")
            if budget in SEL_BUDGETS and strategy in B.SELECTION_METHODS:
                add_cell("selection", f"{budget}_{strategy}", c2, "pbr1b_new")
            if budget in SEL_BUDGETS and strategy == "uniform" and rep == "pca16" and \
                    method == "soft_distill":
                add_cell("selection", f"{budget}_uniform", c2, "pbr1b_new")
    # Add new selection cells also under canonical 3m/10m keys only in selection section.
    # Validate unit counts and compute participant means/aggregate.
    participant_means = {"learning": {}, "selection": {}}
    aggregate = {"learning": collections.defaultdict(lambda: collections.defaultdict(dict)),
                 "selection": collections.defaultdict(lambda: collections.defaultdict(dict))}

    def summarize_units(section):
        for (cid, rep, method), pmap in sorted(units[section].items()):
            if set(pmap.keys()) != set(B.PARTICIPANTS):
                raise RuntimeError(f"missing participants {section} {cid} {rep} {method}")
            counts = {p: len(v) for p, v in pmap.items()}
            if any(v != 20 for v in counts.values()):
                raise RuntimeError(f"expected 20 units/participant {section} {cid} {rep} {method}: {set(counts.values())}")
            pmeans = {}
            for p in B.PARTICIPANTS:
                recs = [x["metrics"] for x in pmap[p]]
                rec = {}
                for m in CORE_METRICS:
                    rec[m] = float(np.mean([x[m] for x in recs]))
                pc = {}
                for c in range(B.NUM_CLASSES):
                    cs = str(c)
                    pc[cs] = {
                        "precision": float(np.mean([x["per_class"][cs]["precision"] for x in recs])),
                        "recall": float(np.mean([x["per_class"][cs]["recall"] for x in recs])),
                        "f1": float(np.mean([x["per_class"][cs]["f1"] for x in recs])),
                        "support": float(np.mean([x["per_class"][cs]["support"] for x in recs])),
                    }
                rec["per_class"] = pc
                rec["n_units"] = int(len(recs))
                rec["seeds_seen"] = sorted({int(x["seed"]) for x in pmap[p]})
                rec["rotations_seen"] = sorted({int(x["rotation"]) for x in pmap[p]})
                pmeans[p] = rec
            participant_means[section].setdefault(cid, {}).setdefault(rep, {})[method] = {
                p: pmeans[p] for p in B.PARTICIPANTS
            }
            summ = {}
            for m in CORE_METRICS:
                summ[m] = B.summary_stats([pmeans[p][m] for p in B.PARTICIPANTS])
            pc_summ = {}
            for c in range(B.NUM_CLASSES):
                cs = str(c)
                pc_summ[cs] = {}
                for sub in ("precision", "recall", "f1", "support"):
                    pc_summ[cs][sub] = B.summary_stats([pmeans[p]["per_class"][cs][sub] for p in B.PARTICIPANTS])
            aggregate[section][cid][rep][method] = {
                "metrics": summ,
                "per_class": pc_summ,
                "n_participant_units": 20,
                "sources": sorted({x["source"] for v in pmap.values() for x in v}),
            }

    summarize_units("learning")
    summarize_units("selection")

    def get_vec(section, cid, rep, method, metric):
        pm = participant_means[section].get(cid, {}).get(rep, {}).get(method)
        if pm is None:
            return None
        return np.asarray([pm[p][metric] for p in B.PARTICIPANTS], dtype=np.float64)

    comparisons = []

    def add_comp(name, section, cid_a, rep_a, meth_a, cid_b, rep_b, meth_b, category, metric_filter=None):
        comparisons.append({
            "name": name, "section": section,
            "a": {"cell": cid_a, "representation": rep_a, "method": meth_a},
            "b": {"cell": cid_b, "representation": rep_b, "method": meth_b},
            "category": category,
        })

    # Learning-curve contrasts.
    for rep in ("native", "pca16"):
        add_comp(f"all_pair_{rep}_soft_vs_shuffled", "learning",
                 "all_pair", rep, "soft_distill", "all_pair", rep, "soft_distill_shuffled",
                 "paired_shuffled")
        add_comp(f"all_pair_{rep}_soft_vs_matched_imu", "learning",
                 "all_pair", rep, "soft_distill", "all_pair", rep, "matched_labeled_imu",
                 "matched_supervised_gap")
        for budget in B.LEARNING_BUDGETS:
            for s in LEARNING_STRATEGIES:
                cid = f"{budget}_{s}"
                add_comp(f"{cid}_{rep}_soft_vs_shuffled", "learning",
                         cid, rep, "soft_distill", cid, rep, "soft_distill_shuffled",
                         "paired_shuffled")
                add_comp(f"{cid}_{rep}_soft_vs_matched_imu", "learning",
                         cid, rep, "soft_distill", cid, rep, "matched_labeled_imu",
                         "matched_supervised_gap")
            add_comp(f"{budget}_{rep}_uniform_minus_contiguous", "learning",
                     f"{budget}_uniform", rep, "soft_distill",
                     f"{budget}_contiguous", rep, "soft_distill", "allocation")
            add_comp(f"{budget}_{rep}_random_minus_contiguous", "learning",
                     f"{budget}_random", rep, "soft_distill",
                     f"{budget}_contiguous", rep, "soft_distill", "allocation")
            add_comp(f"{budget}_{rep}_random_minus_uniform", "learning",
                     f"{budget}_random", rep, "soft_distill",
                     f"{budget}_uniform", rep, "soft_distill", "allocation")
        for s in LEARNING_STRATEGIES:
            for b1, b2 in (("1m", "3m"), ("3m", "10m"), ("10m", "30m")):
                add_comp(f"learning_increment_{b2}_minus_{b1}_{s}_{rep}", "learning",
                         f"{b2}_{s}", rep, "soft_distill",
                         f"{b1}_{s}", rep, "soft_distill", "learning_increment")
    # Selection comparison contrasts (PCA16 T=1).
    for budget in SEL_BUDGETS:
        for meth in ("kcenter_imu", "doptimal_imu"):
            add_comp(f"selection_{budget}_{meth}_minus_uniform_soft", "selection",
                     f"{budget}_{meth}", "pca16", "soft_distill",
                     f"{budget}_uniform", "pca16", "soft_distill", "selection_soft")
            add_comp(f"selection_{budget}_{meth}_minus_uniform_matched", "selection",
                     f"{budget}_{meth}", "pca16", "matched_labeled_imu",
                     f"{budget}_uniform", "pca16", "matched_labeled_imu", "selection_matched")
        add_comp(f"selection_{budget}_kcenter_minus_doptimal_soft", "selection",
                 f"{budget}_kcenter_imu", "pca16", "soft_distill",
                 f"{budget}_doptimal_imu", "pca16", "soft_distill", "selection_soft")
        for meth in SEL_METHODS:
            add_comp(f"selection_{budget}_{meth}_soft_vs_matched_imu", "selection",
                     f"{budget}_{meth}", "pca16", "soft_distill",
                     f"{budget}_{meth}", "pca16", "matched_labeled_imu", "matched_supervised_gap")

    # Sensitivity aggregation and contrasts.
    sens_units = collections.defaultdict(lambda: collections.defaultdict(list))
    for r, d in rotations_new.items():
        for sc in d["sensitivity_cells"]:
            skey = (sc["budget"], sc["dim_label"], float(sc["temperature"]))
            for seed in sc["seeds"]:
                for p, met in sc["metrics_by_participant"].items():
                    sens_units[skey][p].append({
                        "metrics": met, "rotation": r, "seed": int(seed), "source": sc["source"],
                        "fit_id": sc["fit_id"],
                    })
    sens_pmeans = {}
    sens_agg = {}
    for skey, pmap in sorted(sens_units.items()):
        if set(pmap.keys()) != set(B.PARTICIPANTS):
            raise RuntimeError(f"sensitivity missing participants {skey}")
        if any(len(v) != 20 for v in pmap.values()):
            raise RuntimeError(f"sensitivity participant units !=20 {skey}: {set(len(v) for v in pmap.values())}")
        pmeans = {}
        for p in B.PARTICIPANTS:
            recs = [x["metrics"] for x in pmap[p]]
            rec = {}
            for m in CORE_METRICS:
                rec[m] = float(np.mean([x[m] for x in recs]))
            pc = {}
            for c in range(B.NUM_CLASSES):
                cs = str(c)
                pc[cs] = {
                    "precision": float(np.mean([x["per_class"][cs]["precision"] for x in recs])),
                    "recall": float(np.mean([x["per_class"][cs]["recall"] for x in recs])),
                    "f1": float(np.mean([x["per_class"][cs]["f1"] for x in recs])),
                    "support": float(np.mean([x["per_class"][cs]["support"] for x in recs])),
                }
            rec["per_class"] = pc
            pmeans[p] = rec
        b_label, dim_label, temp = skey
        sens_pmeans[(b_label, dim_label, temp)] = pmeans
        cfg = {
            "budget": b_label, "dim_label": dim_label, "pca_dim": B.DIM_VALUES[dim_label],
            "temperature": temp, "representation": dim_label,
            "selection_strategy": "uniform", "metric": "macro_f1",
            "metrics": {m: B.summary_stats([pmeans[p][m] for p in B.PARTICIPANTS]) for m in CORE_METRICS},
            "per_class": {str(c): {sub: B.summary_stats([pmeans[p]["per_class"][str(c)][sub] for p in B.PARTICIPANTS])
                                   for sub in ("precision", "recall", "f1", "support")}
                          for c in range(B.NUM_CLASSES)},
            "n_participant_units": 20,
            "sources": sorted({x["source"] for v in pmap.values() for x in v}),
        }
        sens_agg.setdefault(b_label, []).append(cfg)
    # Add sensitivity contrasts versus PCA16 T=1 at same budget.
    for budget in B.SENSITIVITY_BUDGETS:
        ref = sens_pmeans.get((budget, "pca16", 1.0))
        for dim_label in B.DIM_LABELS:
            for temp in B.TEMPERATURES:
                if dim_label == "pca16" and float(temp) == 1.0:
                    continue
                cur = sens_pmeans.get((budget, dim_label, float(temp)))
                if ref is None or cur is None:
                    raise RuntimeError("missing sensitivity contrast participant means")
                comparisons.append({
                    "name": f"sensitivity_{budget}_{dim_label}_T{int(temp)}_minus_pca16_T1",
                    "section": "sensitivity",
                    "a": {"cell": f"{budget}_uniform", "representation": dim_label, "method": "soft_distill",
                          "temperature": float(temp)},
                    "b": {"cell": f"{budget}_uniform", "representation": "pca16", "method": "soft_distill",
                          "temperature": 1.0},
                    "category": "sensitivity",
                    "_pmeans_a": cur, "_pmeans_b": ref,
                })

    # Selection coverage summary (post-hoc) for uniform/kcenter/doptimal at 3m/10m.
    sel_diag_units = collections.defaultdict(list)
    for r in range(B.N_ROTATIONS):
        dn = rotations_new[r]
        do = rotations_old[r]
        for budget in SEL_BUDGETS:
            for method in SEL_METHODS:
                diag_key = f"{budget}_{method}"
                if method == "uniform":
                    if diag_key not in do["selection_diagnostics"]:
                        raise RuntimeError(f"missing PB-R1A selection diagnostics {diag_key}")
                    diag = do["selection_diagnostics"][diag_key]
                    # PB-R1A uniform diagnostics are deterministic per rotation; repeat 5 seeds.
                    for _seed in B.SEEDS:
                        sel_diag_units[(budget, method)].append(diag)
                else:
                    if diag_key not in dn["selection_diagnostics"]:
                        raise RuntimeError(f"missing PB-R1B selection diagnostics {diag_key}")
                    diag = dn["selection_diagnostics"][diag_key]
                    for _seed in B.SEEDS:
                        sel_diag_units[(budget, method)].append(diag)
    selection_coverage = {}
    for (budget, method), recs in sorted(sel_diag_units.items()):
        def stat(field):
            vals = [float(x[field]) for x in recs]
            return {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        cc = np.zeros(B.NUM_CLASSES, dtype=np.float64)
        for x in recs:
            for c in range(B.NUM_CLASSES):
                cc[c] += float(x["class_counts_19"][str(c)])
        cc /= len(recs)
        selection_coverage.setdefault(budget, {})[method] = {
            "n_rotation_seed_manifests": len(recs),
            "actual_duration_s": stat("actual_duration_s"),
            "n_rows": stat("n_rows"),
            "classes_present_19": stat("classes_present_19"),
            "foreground_classes_present_18": stat("foreground_classes_present_18"),
            "class_coverage_19_fraction": stat("class_coverage_19_fraction"),
            "foreground_class_coverage_18_fraction": stat("foreground_class_coverage_18_fraction"),
            "normalized_class_entropy": stat("normalized_class_entropy"),
            "class_redundancy": stat("class_redundancy"),
            "effective_classes": stat("effective_classes"),
            "temporal_block_redundancy": stat("temporal_block_redundancy"),
            "feature_redundancy_imu_native": stat("feature_redundancy_imu_native"),
            "feature_redundancy_video_native": stat("feature_redundancy_video_native"),
            "mean_class_counts_19": {str(c): float(cc[c]) for c in range(B.NUM_CLASSES)},
        }
    # Learning-curve coverage summary from PB-R1A diagnostics (all budgets/strategies).
    learning_coverage = {}
    lc_units = collections.defaultdict(list)
    for r in range(B.N_ROTATIONS):
        do = rotations_old[r]
        for seed in B.SEEDS:
            for cid in LEARNING_CELL_ORDER:
                if cid == "all_pair":
                    key = "all_pair"
                else:
                    budget, strategy = cid.split("_", 1)
                    key = cid if strategy in ("contiguous", "uniform") else f"{budget}_random_seed{seed}"
                if key not in do["selection_diagnostics"]:
                    raise RuntimeError(f"missing PB-R1A learning diagnostics {key}")
                lc_units[cid].append(do["selection_diagnostics"][key])
    for cid in LEARNING_CELL_ORDER:
        recs = lc_units[cid]
        def stat(field):
            vals = [float(x[field]) for x in recs]
            return {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        cc = np.zeros(B.NUM_CLASSES, dtype=np.float64)
        for x in recs:
            for c in range(B.NUM_CLASSES):
                cc[c] += float(x["class_counts_19"][str(c)])
        cc /= len(recs)
        learning_coverage[cid] = {
            "n_rotation_seed_manifests": len(recs),
            "actual_duration_s": stat("actual_duration_s"),
            "n_rows": stat("n_rows"),
            "classes_present_19": stat("classes_present_19"),
            "foreground_classes_present_18": stat("foreground_classes_present_18"),
            "class_coverage_19_fraction": stat("class_coverage_19_fraction"),
            "foreground_class_coverage_18_fraction": stat("foreground_class_coverage_18_fraction"),
            "normalized_class_entropy": stat("normalized_class_entropy"),
            "class_redundancy": stat("class_redundancy"),
            "effective_classes": stat("effective_classes"),
            "temporal_block_redundancy": stat("temporal_block_redundancy"),
            "feature_redundancy_imu_native": stat("feature_redundancy_imu_native"),
            "feature_redundancy_video_native": stat("feature_redundancy_video_native"),
            "mean_class_counts_19": {str(c): float(cc[c]) for c in range(B.NUM_CLASSES)},
        }

    # Evaluate all comparisons with frozen bootstrap keys.
    paired = {}
    metric_index_map = {m: i + 1 for i, m in enumerate(BOOT_METRICS)}
    comparison_index = 0
    for comp in comparisons:
        out_metrics = {}
        for metric in BOOT_METRICS:
            if comp["section"] == "sensitivity":
                va = np.asarray([comp["_pmeans_a"][p][metric] for p in B.PARTICIPANTS], dtype=np.float64)
                vb = np.asarray([comp["_pmeans_b"][p][metric] for p in B.PARTICIPANTS], dtype=np.float64)
            else:
                cid_a = comp["a"]["cell"]; rep_a = comp["a"]["representation"]; meth_a = comp["a"]["method"]
                cid_b = comp["b"]["cell"]; rep_b = comp["b"]["representation"]; meth_b = comp["b"]["method"]
                va = get_vec(comp["section"], cid_a, rep_a, meth_a, metric)
                vb = get_vec(comp["section"], cid_b, rep_b, meth_b, metric)
            if va is None or vb is None:
                raise RuntimeError(f"missing comparison data {comp['name']} {metric}")
            key = [B.BOOTSTRAP_RNG_BASE, comparison_index + 1, metric_index_map[metric]]
            res = B.bootstrap_paired(va, vb, key)
            res["a_mean"] = float(np.mean(va))
            res["b_mean"] = float(np.mean(vb))
            out_metrics[metric] = res
        paired[comp["name"]] = {
            "section": comp["section"], "category": comp["category"],
            "a": comp["a"], "b": comp["b"],
            "comparison_index": comparison_index + 1,
            "bootstrap_keys": {m: [B.BOOTSTRAP_RNG_BASE, comparison_index + 1, metric_index_map[m]]
                               for m in BOOT_METRICS},
            "metrics": out_metrics,
        }
        comparison_index += 1

    # Negative transfer / failure summary.
    def neg_rate(section, cid, rep, method, comparator):
        a = get_vec(section, cid, rep, method, "macro_f1")
        b = get_vec(section, cid, rep, comparator, "macro_f1")
        if a is None or b is None:
            return None
        return {
            "fraction_participants_negative": float(np.mean(a < b)),
            "n_participants_negative": int(np.sum(a < b)),
            "n_participants": len(B.PARTICIPANTS),
        }

    negative = {}
    for rep in ("native", "pca16"):
        block = {}
        for cid in LEARNING_CELL_ORDER:
            method_rec = {}
            for meth, comp in (("soft_distill", "soft_distill_shuffled"),
                               ("soft_distill_vs_matched", "matched_labeled_imu")):
                if (cid, rep, "soft_distill") in units["learning"] and \
                        (cid, rep, comp) in units["learning"]:
                    method_rec[meth] = neg_rate("learning", cid, rep, "soft_distill", comp)
            block[cid] = method_rec
        negative[rep] = block
    for budget in SEL_BUDGETS:
        block = {}
        for meth in SEL_METHODS:
            cid = f"{budget}_{meth}"
            block[meth] = {
                "vs_shuffled_not_available_for_new_selection": "no new shuffled control required for task4",
                "vs_matched_imu": neg_rate("selection", cid, "pca16", "soft_distill", "matched_labeled_imu"),
            }
        negative[f"selection_{budget}_pca16"] = block

    # Coverage vs transfer-efficiency descriptive summary.
    coverage_efficiency = {}
    for rep in ("native", "pca16"):
        rows = []
        for cid in LEARNING_CELL_ORDER:
            if not (cid in aggregate["learning"] and rep in aggregate["learning"][cid] and
                    "soft_distill" in aggregate["learning"][cid][rep]):
                continue
            cov = learning_coverage[cid]
            row = {
                "cell": cid,
                "soft_macro_f1": metric_mean(aggregate["learning"], cid, rep, "soft_distill"),
                "shuffled_macro_f1": metric_mean(aggregate["learning"], cid, rep, "soft_distill_shuffled")
                if "soft_distill_shuffled" in aggregate["learning"][cid][rep] else None,
                "matched_imu_macro_f1": metric_mean(aggregate["learning"], cid, rep, "matched_labeled_imu")
                if "matched_labeled_imu" in aggregate["learning"][cid][rep] else None,
                "soft_foreground_mf1": metric_mean(aggregate["learning"], cid, rep, "soft_distill", "foreground_macro_f1"),
                "foreground_classes_present_mean": cov["foreground_classes_present_18"]["mean"],
                "class_entropy_mean": cov["normalized_class_entropy"]["mean"],
                "class_redundancy_mean": cov["class_redundancy"]["mean"],
            }
            if row["shuffled_macro_f1"] is not None:
                row["transfer_signal_soft_minus_shuffled"] = row["soft_macro_f1"] - row["shuffled_macro_f1"]
            if row["matched_imu_macro_f1"] is not None:
                row["matched_gap_soft_minus_matched"] = row["soft_macro_f1"] - row["matched_imu_macro_f1"]
            rows.append(row)
        def pearson(xs, ys):
            x = np.asarray(xs, dtype=np.float64); y = np.asarray(ys, dtype=np.float64)
            if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
                return None
            return float(np.corrcoef(x, y)[0, 1])
        if rows:
            cov_vals = [r["foreground_classes_present_mean"] for r in rows]
            coverage_efficiency[rep] = {
                "rows": rows,
                "pearson_coverage_vs_soft_macro_f1": pearson(cov_vals, [r["soft_macro_f1"] for r in rows]),
                "pearson_coverage_vs_matched_macro_f1": pearson(
                    cov_vals, [r["matched_imu_macro_f1"] for r in rows]
                ) if all(r["matched_imu_macro_f1"] is not None for r in rows) else None,
                "pearson_coverage_vs_soft_minus_shuffled": pearson(
                    cov_vals, [r["transfer_signal_soft_minus_shuffled"] for r in rows]
                ) if all(r.get("transfer_signal_soft_minus_shuffled") is not None for r in rows) else None,
            }
    selection_eff = {}
    for budget in SEL_BUDGETS:
        rows = []
        for meth in SEL_METHODS:
            cid = f"{budget}_{meth}"
            cov = selection_coverage[budget][meth]
            row = {
                "method": meth,
                "soft_macro_f1": metric_mean(aggregate["selection"], cid, "pca16", "soft_distill"),
                "matched_imu_macro_f1": metric_mean(aggregate["selection"], cid, "pca16", "matched_labeled_imu"),
                "soft_foreground_mf1": metric_mean(aggregate["selection"], cid, "pca16", "soft_distill",
                                                   "foreground_macro_f1"),
                "foreground_classes_present_mean": cov["foreground_classes_present_18"]["mean"],
                "class_entropy_mean": cov["normalized_class_entropy"]["mean"],
                "class_redundancy_mean": cov["class_redundancy"]["mean"],
            }
            row["matched_gap_soft_minus_matched"] = row["soft_macro_f1"] - row["matched_imu_macro_f1"]
            rows.append(row)
        sel_cov_vals = [r["foreground_classes_present_mean"] for r in rows]
        sel_soft = [r["soft_macro_f1"] for r in rows]
        selection_eff[budget] = {
            "rows": rows,
            "pearson_coverage_vs_soft_macro_f1_descriptive": (
                float(np.corrcoef(sel_cov_vals, sel_soft)[0, 1]) if np.std(sel_soft) > 0 else None
            ),
        }

    # Assemble sensitivity result with all configs.
    sensitivity_out = {
        "definition": "Both budgets (3m/10m) x uniform selection x PCA dims 8/16/32/64/128/native x softmax temperatures 1/2/4; descriptive sensitivity only, no evaluation-label selection or tuning.",
        "configs": sens_agg,
        "reference_for_contrasts": {"dim_label": "pca16", "temperature": 1.0},
    }

    # Runtime summary across new rotations.
    rt = [d["runtime"] for d in rotations_new.values()]
    runtime_summary = {
        "rotation_wall_s_sum": float(sum(x["wall_s"] for x in rt)),
        "rotation_cpu_s_sum": float(sum(x["cpu_s"] for x in rt)),
        "rotation_wall_s_mean_max": [float(np.mean([x["wall_s"] for x in rt])), float(np.max([x["wall_s"] for x in rt]))],
        "rotation_cpu_s_mean_max": [float(np.mean([x["cpu_s"] for x in rt])), float(np.max([x["cpu_s"] for x in rt]))],
        "peak_rss_bytes_max": int(max(x["peak_rss_bytes"] for x in rt)),
        "total_new_fits": int(sum(d["counts"]["n_new_fits"] for d in rotations_new.values())),
        "total_new_cells": int(sum(d["counts"]["n_new_cells"] for d in rotations_new.values())),
        "total_sensitivity_cells": int(sum(d["counts"]["n_sensitivity_cells"] for d in rotations_new.values())),
    }

    task1_path = B.AUDIT_TASK1_PATH
    task1_ref = None
    if os.path.isfile(task1_path):
        task1_ref = {
            "path": os.path.relpath(task1_path, B.REPO_ROOT),
            "sha256": B.sha256_file(task1_path),
        }

    results = {
        "schema": "pbr1b-public-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": proto_sha,
        "pbr1a_protocol_sha256": pbr1a_sha,
        "base_head": proto.get("base_head"),
        "stage": "PB-R1B ACM MM 2027 Paper B soft-distillation opportunity diagnostics (exploratory; no gates)",
        "authorized_participants": B.PARTICIPANTS,
        "seeds": B.SEEDS,
        "rotations": B.N_ROTATIONS,
        "definitions": {
            "primary_metric": "participant-averaged macro-F1 over fixed 19 classes (zero_division=0)",
            "hierarchy": "participant mean over 4 evaluation rotations x 5 seeds = 20 units first; equal-participant aggregate",
            "bootstrap": "10000 paired participant draws PCG64 SeedSequence([20261229, comparison_index, metric_index]); metric_index macro_f1=1, balanced_accuracy=2, foreground_macro_f1=3; linear 2.5/97.5 percentiles descriptive CI",
            "learning_curve_representation": "native/PCA16; T=1; existing verified PB-R1A cells reused where present after parity checks; matched shuffled controls at every budget/strategy with 5 seed-level fits per cell",
            "sensitivity": "descriptive only; no evaluation-label selection; T=1 native/PCA16 cells reuse learning-curve/PB-R1A cells",
            "selection_comparison": "PCA16 soft-distillation T=1 at 3m/10m; uniform vs IMU-only k-center and regularized D-optimal block selection; equal k=6/20 10s blocks per anchor; identical full-block candidate pools; no unselected video or annotation access; post-hoc coverage",
            "matched_supervised_gap": "soft_distill minus matched_labeled_imu at identical selected rows; negative values mean fewer macro-F1 points than matched supervised IMU",
            "coverage_effects_vs_transfer_efficiency": "descriptive comparison of post-hoc coverage with soft, shuffled and matched-supervised performance; soft-minus-shuffled isolates paired transfer signal at identical coverage; matched gap measures transfer efficiency shortfall",
        },
        "learning_curve": {
            "cells": LEARNING_CELL_ORDER,
            "strategies": LEARNING_STRATEGIES,
            "representations": ["native", "pca16"],
            "aggregate": aggregate["learning"],
            "contrasts": {k: v for k, v in paired.items() if v["section"] == "learning"},
            "coverage_post_hoc": learning_coverage,
        },
        "selection_comparison": {
            "budgets": SEL_BUDGETS,
            "methods": SEL_METHODS,
            "representation": "pca16",
            "temperature": 1.0,
            "aggregate": aggregate["selection"],
            "contrasts": {k: v for k, v in paired.items() if v["section"] == "selection"},
            "coverage_post_hoc": selection_coverage,
        },
        "sensitivity": sensitivity_out,
        "sensitivity_contrasts": {k: v for k, v in paired.items() if v["section"] == "sensitivity"},
        "negative_transfer_and_failure_fractions": negative,
        "coverage_vs_efficiency": {
            "learning_curve": coverage_efficiency,
            "selection_comparison": selection_eff,
        },
        "task1_audit_reference": task1_ref,
        "runtime_summary": runtime_summary,
        "limitations": [
            "Development-cohort processed WEAR features sbj_1..17 only; no sbj_0/sealed/test data.",
            "Exploratory soft-distillation opportunity diagnostics; no confirmatory gates, no new algorithm, no evaluation-label tuning/selection.",
            "Soft-distillation native fits use the unchanged PB-R1A L-BFGS-B maxiter=400 configuration; convergence is audited rather than tuned.",
            "Repeated rotations/seeds reuse participants and overlapping pools; participant bootstrap treats 17 participant means as units.",
            "Processed I3D features used as given; upstream receptive-field/flow/normalization scope remains UNVERIFIED.",
            "Matched supervised IMU references are privileged and excluded from transfer claims.",
        ],
    }
    public_json = os.path.join(B.PUBLIC_ROOT, "PB_R1B_RESULTS.json")
    B.save_json_atomic(public_json, results)

    # Private participant means.
    priv = {
        "schema": "pbr1b-participant-means-private-v1",
        "protocol_sha256": proto_sha,
        "participant_means": {
            "learning": participant_means["learning"],
            "selection": participant_means["selection"],
            "sensitivity": {f"{k[0]}|{k[1]}|T{k[2]}": v for k, v in sens_pmeans.items()},
        },
    }
    B.save_json_atomic(os.path.join(B.PRIVATE_ROOT, "aggregated", "participant_means_private.json"), priv)

    # CSV.
    csv_path = os.path.join(B.PUBLIC_ROOT, "CMJ_PBR1B_COMPARISON_TABLE.csv")
    cols = [
        "record_type", "section", "representation", "temperature", "cell", "method",
        "comparator", "metric", "class_id", "budget", "strategy", "mean", "std", "sem",
        "median", "min", "max", "n_participants", "diff_mean", "ci95_low", "ci95_high",
        "positive", "negative", "zero", "comparison_index", "notes",
    ]
    rows = []

    def add_summary_rows(section, agg):
        for cid in sorted(agg.keys()):
            for rep in sorted(agg[cid].keys()):
                for method in sorted(agg[cid][rep].keys()):
                    obj = agg[cid][rep][method]
                    if cid == "all_pair":
                        budget, strategy = "all", "all"
                    else:
                        budget, strategy = cid.split("_", 1)
                    for metric in CORE_METRICS:
                        st = obj["metrics"][metric]
                        rows.append({
                            "record_type": "summary", "section": section, "representation": rep,
                            "temperature": 1.0 if section == "learning" else "",
                            "cell": cid, "method": method, "comparator": "", "metric": metric,
                            "class_id": "", "budget": budget, "strategy": strategy,
                            "mean": st["mean"], "std": st["std"], "sem": st["sem"],
                            "median": st["median"], "min": st["min"], "max": st["max"],
                            "n_participants": st["n_participants"],
                            "diff_mean": "", "ci95_low": "", "ci95_high": "", "positive": "",
                            "negative": "", "zero": "", "comparison_index": "", "notes": "",
                        })
                    # per-class rows for key cells (main learning + selection).
                    include_pc = (cid == "all_pair" or cid in ("3m_uniform", "10m_uniform", "30m_uniform",
                                                               "3m_kcenter_imu", "10m_kcenter_imu",
                                                               "3m_doptimal_imu", "10m_doptimal_imu")
                                  or cid.startswith("3m_") or cid.startswith("10m_"))
                    if include_pc and (section == "selection" or rep in ("native", "pca16")):
                        for c in range(B.NUM_CLASSES):
                            cs = str(c)
                            for sub in ("precision", "recall", "f1"):
                                st = obj["per_class"][cs][sub]
                                rows.append({
                                    "record_type": "per_class", "section": section,
                                    "representation": rep, "temperature": 1.0 if section == "learning" else "",
                                    "cell": cid, "method": method, "comparator": "", "metric": sub,
                                    "class_id": c, "budget": budget, "strategy": strategy,
                                    "mean": st["mean"], "std": st["std"], "sem": st["sem"],
                                    "median": st["median"], "min": st["min"], "max": st["max"],
                                    "n_participants": st["n_participants"],
                                    "diff_mean": "", "ci95_low": "", "ci95_high": "", "positive": "",
                                    "negative": "", "zero": "", "comparison_index": "",
                                    "notes": f"support_mean={obj['per_class'][cs]['support']['mean']:.4f}" if sub == "f1" else "",
                                })
    add_summary_rows("learning", aggregate["learning"])
    add_summary_rows("selection", aggregate["selection"])

    # Sensitivity summary rows.
    for budget in B.SENSITIVITY_BUDGETS:
        for cfg in sens_agg.get(budget, []):
            for metric in CORE_METRICS:
                st = cfg["metrics"][metric]
                rows.append({
                    "record_type": "sensitivity", "section": "sensitivity",
                    "representation": cfg["dim_label"], "temperature": cfg["temperature"],
                    "cell": f"{budget}_uniform", "method": "soft_distill", "comparator": "",
                    "metric": metric, "class_id": "", "budget": budget, "strategy": "uniform",
                    "mean": st["mean"], "std": st["std"], "sem": st["sem"],
                    "median": st["median"], "min": st["min"], "max": st["max"],
                    "n_participants": st["n_participants"],
                    "diff_mean": "", "ci95_low": "", "ci95_high": "", "positive": "",
                    "negative": "", "zero": "", "comparison_index": "", "notes": "sensitivity only; no selection",
                })
    # Coverage rows.
    for cid in LEARNING_CELL_ORDER:
        cov = learning_coverage[cid]
        for field in ("classes_present_19", "foreground_classes_present_18", "class_coverage_19_fraction",
                      "foreground_class_coverage_18_fraction", "normalized_class_entropy",
                      "class_redundancy", "effective_classes", "temporal_block_redundancy",
                      "feature_redundancy_imu_native", "feature_redundancy_video_native"):
            st = cov[field]
            rows.append({
                "record_type": "coverage", "section": "learning", "representation": "all",
                "temperature": 1.0, "cell": cid, "method": "selection", "comparator": "",
                "metric": field, "class_id": "", "budget": "all" if cid == "all_pair" else cid.split("_")[0],
                "strategy": "all" if cid == "all_pair" else cid.split("_", 1)[1],
                "mean": st["mean"], "std": st["std"], "sem": "", "median": "", "min": st["min"],
                "max": st["max"], "n_participants": "", "diff_mean": "", "ci95_low": "",
                "ci95_high": "", "positive": "", "negative": "", "zero": "",
                "comparison_index": "", "notes": "post-hoc selection diagnostics",
            })
    for budget in SEL_BUDGETS:
        for method in SEL_METHODS:
            cov = selection_coverage[budget][method]
            for field in ("classes_present_19", "foreground_classes_present_18", "class_coverage_19_fraction",
                          "foreground_class_coverage_18_fraction", "normalized_class_entropy",
                          "class_redundancy", "effective_classes", "temporal_block_redundancy",
                          "feature_redundancy_imu_native", "feature_redundancy_video_native"):
                st = cov[field]
                rows.append({
                    "record_type": "coverage", "section": "selection", "representation": "pca16",
                    "temperature": 1.0, "cell": f"{budget}_{method}", "method": "selection",
                    "comparator": "", "metric": field, "class_id": "", "budget": budget,
                    "strategy": method, "mean": st["mean"], "std": st["std"], "sem": "",
                    "median": "", "min": st["min"], "max": st["max"], "n_participants": "",
                    "diff_mean": "", "ci95_low": "", "ci95_high": "", "positive": "",
                    "negative": "", "zero": "", "comparison_index": "",
                    "notes": "post-hoc selection diagnostics",
                })
    # Contrast rows.
    for name, obj in paired.items():
        a = obj["a"]; b = obj["b"]
        for metric, st in obj["metrics"].items():
            rows.append({
                "record_type": "contrast", "section": obj["section"],
                "representation": a["representation"],
                "temperature": a.get("temperature", 1.0) if obj["section"] == "sensitivity" else 1.0,
                "cell": a["cell"] if a["cell"] == b["cell"] else f"{a['cell']}->{b['cell']}",
                "method": a["method"], "comparator": b["method"], "metric": metric,
                "class_id": "", "budget": "", "strategy": "",
                "mean": st["a_mean"], "std": "", "sem": "", "median": "", "min": "", "max": "",
                "n_participants": len(B.PARTICIPANTS),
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
        "public_json": public_json,
        "public_json_bytes": os.path.getsize(public_json),
        "csv": csv_path,
        "csv_bytes": os.path.getsize(csv_path),
        "csv_rows": len(rows),
        "learning_contrasts": len([k for k, v in paired.items() if v["section"] == "learning"]),
        "selection_contrasts": len([k for k, v in paired.items() if v["section"] == "selection"]),
        "sensitivity_contrasts": len([k for k, v in paired.items() if v["section"] == "sensitivity"]),
        "elapsed_s": time.perf_counter() - t0,
    }, indent=2))


if __name__ == "__main__":
    main()

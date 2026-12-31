#!/usr/bin/env python3
"""PB-S1A — Aggregation, Contrasts, Correctly-Ordered Bootstrap & Historical Parity."""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PB = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(PB, "pbasy"))

from pbasy_common import (  # noqa: E402
    REGIME_NAMES, ROTATIONS, SEEDS, bootstrap_ci, bootstrap_indices, pnum, rotation_splits,
)

PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbs1a"
EVAL_DIR = os.path.join(PRIV_OUT, "eval")
ARMS = ["A", "B", "C", "D", "E", "F", "G"]
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=pnum)
METRICS = [
    "macro_f1_19", "foreground_macro_f1_18", "accuracy", "ce",
    "transition_f1", "transition_accuracy", "transition_ce", "post_change_0_3_accuracy",
]
PRIMARY_CONTRASTS = [("B", "A"), ("C", "B"), ("D", "B"), ("E", "C"), ("F", "B"), ("G", "C")]
SECONDARY_CONTRASTS = [("E", "D"), ("G", "F")]
NONZERO_REGIMES = [r for r in REGIME_NAMES if r != "fixed0"]


def _paired_boot(vals_a, vals_b, idx):
    diffs = np.asarray([float(a) - float(b) for a, b in zip(vals_a, vals_b)], dtype=np.float64)
    lo, hi = bootstrap_ci(diffs, idx)
    if lo > hi:
        lo, hi = hi, lo
    assert lo <= hi, f"CI reversal detected: {lo} > {hi}"
    w = int(np.sum(diffs > 0.0))
    t = int(np.sum(diffs == 0.0))
    l = int(np.sum(diffs < 0.0))
    return {
        "n_pairs": int(len(diffs)),
        "mean_difference": float(np.mean(diffs)),
        "median_difference": float(np.median(diffs)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "win_tie_loss": [w, t, l],
    }


def main():
    # Load all 140 eval JSONs
    per_part_seed = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    arr_agg = {a: {"delay_hist": np.zeros(9, np.int64), "n_rows": 0, "n_empty_arrivals": 0, "n_multi_arrivals": 0,
                   "n_sync_singleton": 0, "n_dropped_tail": 0, "n_sequences": 0, "n_zero_delay_sequences": 0} for a in ARMS}
    ep_curves = {a: [] for a in ARMS}
    n_loaded = 0
    for a in ARMS:
        for r in ROTATIONS:
            for s in SEEDS:
                p = os.path.join(EVAL_DIR, f"{a}_rot{r}_seed{s}.json")
                d = json.load(open(p))
                n_loaded += 1
                ep_curves[a].append(d["epoch_losses"])
                ast = d["arrival_stats"]
                for k in arr_agg[a]:
                    if k == "delay_hist":
                        arr_agg[a][k] += np.asarray(ast[k], np.int64)
                    else:
                        arr_agg[a][k] += int(ast[k])
                for reg, pdict in d["metrics_by_regime_participant"].items():
                    for part, md in pdict.items():
                        per_part_seed[reg][a][part][s] = md
    assert n_loaded == 140, f"Expected 140 eval JSONs, got {n_loaded}"

    # Average seed metrics within participant FIRST
    part_mean = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for reg in REGIME_NAMES:
        for a in ARMS:
            for p in ALL_PARTS:
                sds = list(per_part_seed[reg][a][p].values())
                assert len(sds) == len(SEEDS), f"Missing seeds for {reg}/{a}/{p}"
                for m in METRICS:
                    vs = [x[m] for x in sds if x[m] is not None]
                    part_mean[reg][a][m][p] = float(np.mean(vs)) if len(vs) == len(SEEDS) else None
                for cnt_k in ("transition_n_rows", "post_change_0_3_n_rows", "n_rows"):
                    part_mean[reg][a][cnt_k][p] = int(sds[0][cnt_k])

    idx = bootstrap_indices(n=17, draws=10000, seed=42)
    summary = {}
    contrasts = {}
    csv_rows = []
    for reg in REGIME_NAMES:
        summary[reg] = {}
        contrasts[reg] = {}
        for a in ARMS:
            summary[reg][a] = {}
            for m in METRICS:
                vs = [part_mean[reg][a][m][p] for p in ALL_PARTS]
                if all(v is not None for v in vs):
                    arr = np.asarray(vs, np.float64)
                    lo, hi = bootstrap_ci(arr, idx)
                    assert lo <= hi
                    summary[reg][a][m] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi}
                    csv_rows.append({"regime": reg, "arm": a, "metric": m, "mean": round(float(arr.mean()), 6), "ci95_low": round(lo, 6), "ci95_high": round(hi, 6)})
        for c_a, c_b in PRIMARY_CONTRASTS + SECONDARY_CONTRASTS:
            ck = f"{c_a}-{c_b}"
            contrasts[reg][ck] = {}
            for m in METRICS:
                va = [part_mean[reg][c_a][m][p] for p in ALL_PARTS]
                vb = [part_mean[reg][c_b][m][p] for p in ALL_PARTS]
                if all(v is not None for v in va) and all(v is not None for v in vb):
                    contrasts[reg][ck][m] = _paired_boot(va, vb, idx)

    # Nonzero/mixed regime summary (equal-weight mean across 6 regimes) & worst-regime macro-F1 + sync->delayed drop
    robust_summary = {}
    for a in ARMS:
        f1_nz = [summary[r][a]["macro_f1_19"]["mean"] for r in NONZERO_REGIMES]
        f1_0 = summary["fixed0"][a]["macro_f1_19"]["mean"]
        worst_r = min(NONZERO_REGIMES, key=lambda r: summary[r][a]["macro_f1_19"]["mean"])
        robust_summary[a] = {
            "fixed0_macro_f1_19": f1_0,
            "mean_6_nonzero_macro_f1_19": float(np.mean(f1_nz)),
            "worst_regime": worst_r,
            "worst_macro_f1_19": float(summary[worst_r][a]["macro_f1_19"]["mean"]),
            "sync_to_mean_nonzero_drop": float(f1_0 - np.mean(f1_nz)),
            "sync_to_worst_drop": float(f1_0 - summary[worst_r][a]["macro_f1_19"]["mean"]),
        }

    # Historical parity check: new A vs historical R6, new B vs historical M4
    hist = json.load(open(os.path.join(PB, "PB_ASY1R_RESULTS.json")))
    parity = {}
    for new_a, old_a in [("A", "R6"), ("B", "M4")]:
        parity[f"{new_a}_vs_{old_a}"] = {}
        for reg in REGIME_NAMES:
            if old_a not in hist["regime_results"][reg]["arms"]:
                continue
            nv = summary[reg][new_a]["macro_f1_19"]["mean"]
            ov = hist["regime_results"][reg]["arms"][old_a]["metrics"]["macro_f1_19"]["mean"]
            parity[f"{new_a}_vs_{old_a}"][reg] = {"new": nv, "historical": ov, "diff": nv - ov}

    # Save counts
    counts_summary = {
        "total_eval_rows": int(sum(part_mean["fixed0"]["A"]["n_rows"][p] for p in ALL_PARTS)),
        "total_transition_rows": int(sum(part_mean["fixed0"]["A"]["transition_n_rows"][p] for p in ALL_PARTS)),
        "total_post_change_0_3_rows": int(sum(part_mean["fixed0"]["A"]["post_change_0_3_n_rows"][p] for p in ALL_PARTS)),
    }

    # Save learning curves mean per epoch
    curves_mean = {a: np.mean(np.asarray(ep_curves[a], np.float64), axis=0).tolist() for a in ARMS}
    arr_out = {a: {k: (v.tolist() if isinstance(v, np.ndarray) else int(v)) for k, v in d.items()} for a, d in arr_agg.items()}

    out = {
        "schema": "pbs1a-results-v1",
        "n_configurations": n_loaded,
        "counts": counts_summary,
        "arrival_stats_totals": arr_out,
        "learning_curves_mean_loss": curves_mean,
        "robustness_summary": robust_summary,
        "historical_parity": parity,
        "summary_by_regime_arm": summary,
        "contrasts_by_regime": contrasts,
    }
    with open(os.path.join(HERE, "CMJ_PBS1A_RESULTS.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(PRIV_OUT, "participant_level_metrics.json"), "w") as f:
        json.dump({reg: {a: dict(part_mean[reg][a]) for a in ARMS} for reg in REGIME_NAMES}, f)
    with open(os.path.join(HERE, "CMJ_PBS1A_COMPARISON_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["regime", "arm", "metric", "mean", "ci95_low", "ci95_high"])
        w.writeheader()
        w.writerows(csv_rows)
    print(f"[PB-S1A AGG DONE] n_configs={n_loaded} fixed0 A={summary['fixed0']['A']['macro_f1_19']['mean']:.6f} B={summary['fixed0']['B']['macro_f1_19']['mean']:.6f} B-A={contrasts['fixed0']['B-A']['macro_f1_19']['mean_difference']:+.6f}")


if __name__ == "__main__":
    main()

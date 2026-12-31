#!/usr/bin/env python3
"""PB-S2B1-R Aggregator — 10k paired participant bootstrap, relationship diagnostics & Pareto table."""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
EVAL_DIR = os.path.join(PRIV, "pbs2b1r", "eval")
OUT_PRIV = os.path.join(PRIV, "pbs2b1r")
ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
SCALARS = ["macro_f1_19", "nll", "stable_acc", "seg_f1_10_nobg", "seg_f1_25_nobg", "seg_f1_50_nobg", "edit_nobg", "false_changes_per_1k_stable"]
T_KEYS = ["early03_acc", "early03_prev_rate", "pre_false_rate", "d1", "m1", "d2", "m2"]


def bci(arr: np.ndarray, idx: np.ndarray):
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5], method="linear")
    lo, hi = float(lo), float(hi)
    return (hi, lo) if lo > hi else (lo, hi)


def pboot(va, vb, idx):
    d = np.asarray(va, np.float64) - np.asarray(vb, np.float64)
    lo, hi = bci(d, idx)
    return {"mean_diff": float(d.mean()), "ci95_low": lo, "ci95_high": hi,
            "win_tie_loss": [int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))]}


def main():
    per_mp = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    max_s2_diff = 0.0
    rel_acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    flips = defaultdict(lambda: [0, 0])
    ema_sels = []
    for r in ROTS:
        for s in SEEDS:
            d = json.load(open(os.path.join(EVAL_DIR, f"rot{r}_seed{s}.json")))
            max_s2_diff = max(max_s2_diff, d["max_s2b1_macro_f1_diff"])
            ema_sels.append({"rot": r, "seed": s, "f1": d["ema_sel_f1"], "seg50": d["ema_sel_seg"]})
            for k, v in d["hj_flips_fixed4"].items():
                flips[k][0] += v[0]; flips[k][1] += v[1]
            for age, md in d["rel_diag"].items():
                for mdl, sdict in md.items():
                    for st, vals in sdict.items():
                        if vals is None: continue
                        for mk, mv in vals.items():
                            if mv is not None:
                                rel_acc[age][mdl][st][mk].append(float(mv))
            for reg in REGIMES:
                for p, pd in d["metrics"][reg].items():
                    for ak, mv in pd.items():
                        per_mp[reg][ak][p].append(mv)

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx = rng.integers(0, 17, size=(10000, 17))
    summary = {}
    part_sc = defaultdict(lambda: defaultdict(dict))
    csv_rows = []
    for reg in REGIMES:
        summary[reg] = {}
        for ak in sorted(per_mp[reg].keys()):
            ad = {}
            for mk in SCALARS:
                vals = [float(np.mean([x[mk] for x in per_mp[reg][ak][p] if x[mk] is not None])) for p in ALL_PARTS]
                arr = np.asarray(vals, np.float64)
                lo, hi = bci(arr, bidx)
                ad[mk] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi}
                part_sc[reg][f"{ak}__{mk}"] = vals
                csv_rows.append({"regime": reg, "variant": ak, "metric": mk, "mean": round(float(arr.mean()), 6), "ci95_low": round(lo, 6), "ci95_high": round(hi, 6)})
            ad["transitions"] = {}
            for tt in ("BG_to_FG", "FG_to_BG", "FG_to_FG"):
                td = {}
                for tm in T_KEYS:
                    pvals = []
                    for p in ALL_PARTS:
                        sv = [x["tstats"][tt][tm] for x in per_mp[reg][ak][p] if x["tstats"][tt] is not None]
                        if sv: pvals.append(float(np.mean(sv)))
                    if pvals:
                        td[tm] = float(np.mean(pvals))
                        td["n_participants"] = len(pvals)
                ad["transitions"][tt] = td
            summary[reg][ak] = ad

    # Contrasts for H vs C,D,E,F,G,I,J across key metrics (raw & bgcal)
    contrasts = {}
    for reg in REGIMES:
        contrasts[reg] = {}
        for mode in ("raw", "bgcal"):
            for oth in ("C", "D", "E", "F", "G", "I", "J"):
                for mk in ("macro_f1_19", "nll", "stable_acc", "seg_f1_50_nobg", "edit_nobg", "false_changes_per_1k_stable"):
                    va = part_sc[reg][f"H_{mode}__{mk}"]
                    vb = part_sc[reg][f"{oth}_{mode}__{mk}"]
                    contrasts[reg][f"H_{mode}_vs_{oth}_{mode}__{mk}"] = pboot(va, vb, bidx)

    # Relationship diagnostics summary
    rel_sum = {age: {mdl: {st: {mk: float(np.mean(vs)) for mk, vs in mdict.items()}
                           for st, mdict in sdict.items()}
                     for mdl, sdict in md.items()}
               for age, md in rel_acc.items()}

    # Descriptive Pareto dominance on fixed4 (max macro_f1_19, max seg_f1_50_nobg, min false_changes_per_1k_stable)
    pts = []
    for ak, d in summary["fixed4"].items():
        pts.append((ak, d["macro_f1_19"]["mean"], d["seg_f1_50_nobg"]["mean"], d["false_changes_per_1k_stable"]["mean"]))
    pareto = []
    for i, (ak, f1, s50, fp) in enumerate(pts):
        dom = any((f1_o >= f1 and s50_o >= s50 and fp_o <= fp) and (f1_o > f1 or s50_o > s50 or fp_o < fp)
                  for j, (_, f1_o, s50_o, fp_o) in enumerate(pts) if j != i)
        if not dom:
            pareto.append({"variant": ak, "macro_f1_19": f1, "seg_f1_50_nobg": s50, "fp1k": fp})

    out = {
        "schema": "pbs2b1r-results-v1",
        "max_s2b1_macro_f1_diff": max_s2_diff,
        "hj_flips_fixed4": {k: {"disagree": v[0], "total": v[1], "rate": float(v[0] / max(v[1], 1))} for k, v in flips.items()},
        "rel_diag_summary": rel_sum,
        "ema_selections_by_rot_seed": ema_sels,
        "summary_by_regime_variant": summary,
        "contrasts": contrasts,
        "fixed4_pareto_frontier": pareto,
    }
    with open(os.path.join(HERE, "CMJ_PBS2B1R_RESULTS.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(OUT_PRIV, "part_scores.json"), "w") as f:
        json.dump({r: {k: v for k, v in part_sc[r].items() if k.endswith("__macro_f1_19")} for r in REGIMES}, f)
    with open(os.path.join(HERE, "CMJ_PBS2B1R_COMPARISON_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["regime", "variant", "metric", "mean", "ci95_low", "ci95_high"])
        w.writeheader(); w.writerows(csv_rows)
    print(f"[PB-S2B1-R AGG DONE] max_s2b1_diff={max_s2_diff:.2e} pareto={len(pareto)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""PB-S2B1 Aggregator — aggregates 20 (rot, seed) eval JSONs with 10,000 paired participant bootstrap."""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV_EVAL = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbs2b1/eval"
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbs2b1"
ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
METHODS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
SCALARS = ["macro_f1_19", "foreground_macro_f1_18", "accuracy", "nll", "stable_acc", "cond_fg_acc",
           "false_changes_per_1k_stable", "seg_f1_10_nobg", "seg_f1_25_nobg", "seg_f1_50_nobg", "edit_nobg"]


def boot_ci(arr: np.ndarray, idx: np.ndarray):
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5], method="linear")
    lo, hi = float(lo), float(hi)
    return (hi, lo) if lo > hi else (lo, hi)


def main():
    per_mp = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    sels = []
    max_B_err = 0.0
    total_nonfinite = 0
    total_inf_s = 0.0
    param_counts = None
    for r in ROTS:
        for s in SEEDS:
            d = json.load(open(os.path.join(PRIV_EVAL, f"rot{r}_seed{s}.json")))
            sels.append({"rot": r, "seed": s, **d["selected"], "elapsed_sec": d["elapsed_sec"]})
            max_B_err = max(max_B_err, d["max_B_col_sum_err"])
            total_nonfinite += d["logL_ev_nonfinite"]
            total_inf_s += d["ecep_inf_sec_all_regimes"]
            if param_counts is None:
                param_counts = d["param_counts"]
            for reg in REGIMES:
                for p, pdict in d["metrics"][reg].items():
                    for ak, md in pdict.items():
                        per_mp[reg][ak][p].append(md)

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx = rng.integers(0, 17, size=(10000, 17))
    summary = {}
    part_f1 = defaultdict(lambda: defaultdict(dict))
    csv_rows = []
    for reg in REGIMES:
        summary[reg] = {}
        for ak in sorted(per_mp[reg].keys()):
            ad = {}
            for mk in SCALARS:
                vals = [float(np.mean([x[mk] for x in per_mp[reg][ak][p] if x[mk] is not None])) for p in ALL_PARTS]
                arr = np.asarray(vals, dtype=np.float64)
                lo, hi = boot_ci(arr, bidx)
                ad[mk] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi}
                if mk == "macro_f1_19":
                    part_f1[reg][ak] = {p: vals[i] for i, p in enumerate(ALL_PARTS)}
                csv_rows.append({"regime": reg, "variant": ak, "metric": mk, "mean": round(float(arr.mean()), 6), "ci95_low": round(lo, 6), "ci95_high": round(hi, 6)})
            ad["transitions"] = {}
            for tt in ("BG_to_FG", "FG_to_BG", "FG_to_FG"):
                td = {}
                for tm in ("early03_acc", "d1", "m1", "d2", "m2"):
                    pvals = []
                    for p in ALL_PARTS:
                        sv = [x["tstats"][tt][tm] for x in per_mp[reg][ak][p] if x["tstats"][tt] is not None]
                        if sv: pvals.append(float(np.mean(sv)))
                    if pvals:
                        td[tm] = float(np.mean(pvals))
                        td["n_participants"] = len(pvals)
                ad["transitions"][tt] = td
            summary[reg][ak] = ad

    # Primary contrasts H - {C,D,E,F,G,I,J,A} for both raw and bgcal across all regimes
    contrasts = {}
    for reg in REGIMES:
        contrasts[reg] = {}
        for mode in ("raw", "bgcal"):
            for other in ("C", "D", "E", "F", "G", "I", "J", "A"):
                ka, kb = f"H_{mode}", f"{other}_{mode}"
                va = np.asarray([part_f1[reg][ka][p] for p in ALL_PARTS], np.float64)
                vb = np.asarray([part_f1[reg][kb][p] for p in ALL_PARTS], np.float64)
                d = va - vb
                lo, hi = boot_ci(d, bidx)
                contrasts[reg][f"{ka}__vs__{kb}"] = {
                    "mean_diff": float(d.mean()), "ci95_low": lo, "ci95_high": hi,
                    "win_tie_loss": [int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))],
                }

    out = {
        "schema": "pbs2b1-results-v1",
        "param_counts": param_counts,
        "max_B_col_sum_err": max_B_err,
        "total_logL_nonfinite": total_nonfinite,
        "total_ecep_inf_sec_all_regimes": total_inf_s,
        "selections_by_rot_seed": sels,
        "summary_by_regime_variant": summary,
        "contrasts_macro_f1_19": contrasts,
    }
    with open(os.path.join(HERE, "CMJ_PBS2B1_RESULTS.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(PRIV_OUT, "participant_f1.json"), "w") as f:
        json.dump({r: dict(part_f1[r]) for r in REGIMES}, f)
    with open(os.path.join(HERE, "CMJ_PBS2B1_COMPARISON_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["regime", "variant", "metric", "mean", "ci95_low", "ci95_high"])
        w.writeheader(); w.writerows(csv_rows)
    print(f"[PB-S2B1 AGG DONE] max_B_err={max_B_err:.2e} nonfinite={total_nonfinite}")


if __name__ == "__main__":
    main()

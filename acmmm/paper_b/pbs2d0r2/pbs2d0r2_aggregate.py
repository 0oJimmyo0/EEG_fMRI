#!/usr/bin/env python3
"""PB-S2D0-R2 Aggregator — cached artifacts only.

Participant-first seed averaging (n=17), 10,000 paired participant bootstrap draws
(PCG64 SeedSequence([42])), ordered 95% CIs, direction-correct W/T/L, and
delay-specific interaction vs fixed0.
"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
EVAL_DIR = os.path.join(PRIV, "pbs2d0r2", "eval")

ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
SCALARS = ["macro_f1_19", "nll", "stable_acc", "seg_f1_50_nobg", "edit_nobg",
           "false_changes_per_1k_stable", "mean_early03_acc"]

CONTRAST_DEFS = [
    ("C", "A", "C_minus_A"),
    ("D", "D_asym", "D_minus_D_asym"),
    ("D", "C", "D_minus_C"),
    ("C", "E", "C_minus_E"),
    ("C", "F", "C_minus_F"),
    ("D", "G", "D_minus_G"),
    ("D", "H", "D_minus_H"),
    ("C", "S2B1_F_surv", "C_minus_S2B1_F_surv"),
    ("D", "S2B1_F_surv", "D_minus_S2B1_F_surv"),
    ("C", "pf_const_alpha", "C_minus_pf_const_alpha"),
    ("D", "pf_const_alpha", "D_minus_pf_const_alpha"),
    ("C_biascal", "C", "C_biascal_minus_C"),
    ("D_biascal", "D", "D_biascal_minus_D"),
    ("C_biascal", "S2B1_F_surv", "C_biascal_minus_S2B1_F_surv"),
    ("D_biascal", "S2B1_F_surv", "D_biascal_minus_S2B1_F_surv"),
    ("C", "mean_alpha_const_C", "C_minus_mean_alpha_const_C"),
    ("D", "mean_alpha_const_D", "D_minus_mean_alpha_const_D"),
]


def bci(arr, idx):
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5], method="linear")
    lo, hi = float(lo), float(hi)
    return (hi, lo) if lo > hi else (lo, hi)


def pboot(d, idx):
    lo, hi = bci(d, idx)
    return {"mean_diff": float(d.mean()), "ci95_low": lo, "ci95_high": hi,
            "win_tie_loss": [int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))]}


def main():
    per_m = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    per_e = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    per_uc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    diag_acc = defaultdict(lambda: defaultdict(list))
    ca_all = []
    ma_acc = defaultdict(list)

    for r in ROTS:
        for s in SEEDS:
            d = json.load(open(os.path.join(EVAL_DIR, f"rot{r}_seed{s}.json")))
            ca_all.append(float(d["pf_const_alpha"]))
            for k, v in d["pf_mean_alphas"].items():
                ma_acc[k].append(float(v))
            for spn, sd in d["diag_splits"].items():
                for mk, mv in sd.items():
                    diag_acc[spn][mk].append(float(mv))
            for reg in REGIMES:
                for p, md in d["metrics"][reg].items():
                    for ak, vals in md.items():
                        per_m[reg][ak][p].append(vals)
                for p, md in d["metrics_ema"][reg].items():
                    for ak, vals in md.items():
                        per_e[reg][ak][p].append(vals)
                for p, ud in d["util_cal"][reg].items():
                    for ak, vals in ud.items():
                        per_uc[reg][ak][p].append(vals)

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx = rng.integers(0, 17, size=(10000, 17))

    def agg(store):
        out = {}; ps = defaultdict(dict); rows = []
        for reg in REGIMES:
            out[reg] = {}
            for ak in sorted(store[reg].keys()):
                ad = {}
                for mk in SCALARS:
                    pv = [float(np.mean([x[mk] for x in store[reg][ak][p] if x.get(mk) is not None])) for p in ALL_PARTS]
                    arr = np.asarray(pv, np.float64)
                    lo, hi = bci(arr, bidx)
                    ad[mk] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi}
                    ps[reg][f"{ak}__{mk}"] = arr
                    rows.append({"regime": reg, "variant": ak, "metric": mk, "mean": round(float(arr.mean()), 6), "ci95_low": round(lo, 6), "ci95_high": round(hi, 6)})
                ad["transitions"] = {}
                for tt in ("BG_to_FG", "FG_to_BG"):
                    td = {}
                    for tm in ("early03_acc", "pre_false_rate"):
                        pv = [float(np.mean([x["tstats"][tt][tm] for x in store[reg][ak][p] if x["tstats"][tt] is not None])) for p in ALL_PARTS]
                        arr = np.asarray(pv, np.float64)
                        lo, hi = bci(arr, bidx)
                        td[tm] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi}
                    ad["transitions"][tt] = td
                out[reg][ak] = ad
        return out, ps, rows

    raw_sum, raw_ps, csv_rows = agg(per_m)
    ema_sum, _, _ = agg(per_e)

    contrasts = {}; interactions = {}
    for reg in REGIMES:
        contrasts[reg] = {}; interactions[reg] = {}
        for ma, mb, nm in CONTRAST_DEFS:
            for mk in ("macro_f1_19", "nll", "seg_f1_50_nobg", "false_changes_per_1k_stable", "mean_early03_acc"):
                if f"{ma}__{mk}" not in raw_ps[reg] or f"{mb}__{mk}" not in raw_ps[reg]:
                    continue
                d = raw_ps[reg][f"{ma}__{mk}"] - raw_ps[reg][f"{mb}__{mk}"]
                contrasts[reg][f"{nm}__{mk}"] = pboot(d, bidx)
                if reg != "fixed0" and f"{ma}__{mk}" in raw_ps["fixed0"] and f"{mb}__{mk}" in raw_ps["fixed0"]:
                    d0 = raw_ps["fixed0"][f"{ma}__{mk}"] - raw_ps["fixed0"][f"{mb}__{mk}"]
                    interactions[reg][f"{nm}__{mk}"] = pboot(d - d0, bidx)

    uc_sum = {}
    for ak in sorted(per_uc["fixed4"].keys()):
        ud = {}; keys = set()
        for p in ALL_PARTS:
            for x in per_uc["fixed4"][ak][p]: keys.update(x.keys())
        for mk in sorted(keys):
            pvs = [float(np.mean([x[mk] for x in per_uc["fixed4"][ak][p] if x.get(mk) is not None]))
                   for p in ALL_PARTS if any(x.get(mk) is not None for x in per_uc["fixed4"][ak][p])]
            if pvs: ud[mk] = float(np.mean(pvs))
        uc_sum[ak] = ud

    diag_sum = {spn: {mk: float(np.mean(vs)) for mk, vs in md.items()} for spn, md in diag_acc.items()}
    out = {
        "schema": "pbs2d0r2-results-v1",
        "pf_const_alpha_mean": float(np.mean(ca_all)),
        "pf_mean_alphas": {k: float(np.mean(v)) for k, v in ma_acc.items()},
        "diag_splits_mean": diag_sum,
        "util_cal_fixed4": uc_sum,
        "raw_summary": raw_sum,
        "ema_summary": ema_sum,
        "contrasts_raw": contrasts,
        "delay_interactions_vs_fixed0": interactions,
    }
    with open(os.path.join(HERE, "CMJ_PBS2D0R2_RESULTS.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    with open(os.path.join(HERE, "CMJ_PBS2D0R2_COMPARISON_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["regime", "variant", "metric", "mean", "ci95_low", "ci95_high"])
        w.writeheader(); w.writerows(csv_rows)
    print(f"[PB-S2D0-R2 AGG DONE] C_f4={raw_sum['fixed4']['C']['macro_f1_19']['mean']:.4f} D_f4={raw_sum['fixed4']['D']['macro_f1_19']['mean']:.4f} A_f4={raw_sum['fixed4']['A']['macro_f1_19']['mean']:.4f}")


if __name__ == "__main__":
    main()

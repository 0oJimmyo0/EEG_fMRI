#!/usr/bin/env python3
"""PB-S2D0 Aggregator — cached artifacts only.

Participant-first seed averaging (n=17), 10,000 paired participant bootstrap draws
(PCG64 SeedSequence([42])), ordered 95% CIs, W/T/L, and delay-specific interaction:
  (method - baseline)_delay - (method - baseline)_fixed0.
"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
EVAL_DIR = os.path.join(PRIV, "pbs2d0", "eval")

ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
ALL_ARMS = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]
REF_ARMS = ["S2B1_A_imu", "S2B1_C_mix", "S2B1_E_age", "S2B1_F_surv", "S2B1_H_ecep"]
SCALARS = [
    "macro_f1_19", "nll", "nll_gain_vs_imu", "stable_acc",
    "seg_f1_10_nobg", "seg_f1_25_nobg", "seg_f1_50_nobg",
    "edit_nobg", "false_changes_per_1k_stable", "mean_early03_acc",
]
CONTRASTS = [("F", "B"), ("F", "E"), ("F", "G"), ("F", "H"), ("F", "S2B1_F_surv")]


def bci(arr, idx):
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5], method="linear")
    lo, hi = float(lo), float(hi)
    return (hi, lo) if lo > hi else (lo, hi)


def pboot(d, idx):
    lo, hi = bci(d, idx)
    return {"mean_diff": float(d.mean()), "ci95_low": lo, "ci95_high": hi,
            "win_tie_loss": [int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))]}


def main():
    per_raw = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    per_ema = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    per_arr = defaultdict(lambda: defaultdict(list))
    per_ud = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    decomp_acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    r2_acc = defaultdict(list)

    for r in ROTS:
        for s in SEEDS:
            d = json.load(open(os.path.join(EVAL_DIR, f"rot{r}_seed{s}.json")))
            for lag, ld in d["decomp_by_lag"].items():
                r2_acc[lag].append(float(ld["r2_sF_d1"]))
                for sn, sd in ld["strata"].items():
                    if sd is None: continue
                    for mk, mv in sd.items():
                        decomp_acc[lag][sn][mk].append(float(mv))
            for reg in REGIMES:
                for p, ad in d["arr_audits"][reg].items():
                    per_arr[reg][p].append(ad)
                for p, md in d["metrics"][reg].items():
                    for arm, vals in md.items():
                        per_raw[reg][arm][p].append(vals)
                for p, md in d["metrics_ema"][reg].items():
                    for arm, vals in md.items():
                        per_ema[reg][arm][p].append(vals)
                for p, ud in d["util_diag"][reg].items():
                    for arm, vals in ud.items():
                        per_ud[reg][arm][p].append(vals)

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx = rng.integers(0, 17, size=(10000, 17))

    def agg_block(store, metrics_list):
        out = {}
        part_sc = defaultdict(dict)
        rows = []
        for reg in REGIMES:
            out[reg] = {}
            for arm in sorted(store[reg].keys()):
                ad = {}
                for mk in metrics_list:
                    pv = [float(np.mean([x[mk] for x in store[reg][arm][p] if x.get(mk) is not None])) for p in ALL_PARTS]
                    arr = np.asarray(pv, np.float64)
                    lo, hi = bci(arr, bidx)
                    ad[mk] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi}
                    part_sc[reg][f"{arm}__{mk}"] = arr
                    rows.append({"regime": reg, "arm": arm, "metric": mk, "mean": round(float(arr.mean()), 6), "ci95_low": round(lo, 6), "ci95_high": round(hi, 6)})
                ad["transitions"] = {}
                for tt in ("BG_to_FG", "FG_to_BG"):
                    td = {}
                    for tm in ("early03_acc", "pre_false_rate"):
                        pv = [float(np.mean([x["tstats"][tt][tm] for x in store[reg][arm][p] if x["tstats"][tt] is not None])) for p in ALL_PARTS]
                        arr = np.asarray(pv, np.float64)
                        lo, hi = bci(arr, bidx)
                        td[tm] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi}
                        part_sc[reg][f"{arm}__{tt}__{tm}"] = arr
                    ad["transitions"][tt] = td
                out[reg][arm] = ad
        return out, part_sc, rows

    raw_sum, raw_ps, csv_raw = agg_block(per_raw, SCALARS)
    ema_sum, ema_ps, _ = agg_block(per_ema, [m for m in SCALARS if m != "nll_gain_vs_imu"])

    # Primary contrasts & delay-specific interactions vs fixed0
    contrasts = {}
    interactions = {}
    c_mks = ["macro_f1_19", "nll", "nll_gain_vs_imu", "seg_f1_50_nobg", "edit_nobg",
             "false_changes_per_1k_stable", "mean_early03_acc",
             "BG_to_FG__early03_acc", "FG_to_BG__early03_acc"]
    for reg in REGIMES:
        contrasts[reg] = {}
        interactions[reg] = {}
        for ma, mb in CONTRASTS:
            for mk in c_mks:
                d = raw_ps[reg][f"{ma}__{mk}"] - raw_ps[reg][f"{mb}__{mk}"]
                contrasts[reg][f"{ma}_vs_{mb}__{mk}"] = pboot(d, bidx)
                if reg != "fixed0":
                    d0 = raw_ps["fixed0"][f"{ma}__{mk}"] - raw_ps["fixed0"][f"{mb}__{mk}"]
                    interactions[reg][f"{ma}_vs_{mb}__{mk}"] = pboot(d - d0, bidx)

    # Arrival audit summary
    arr_sum = {}
    arr_keys = ["n_unique_arrived", "n_discarded", "discard_rate", "n_repeatedly_selected",
                "mean_reuse", "max_reuse", "n_out_of_order_sources", "boundary_crossing_rate",
                "disc_n_eval", "disc_alone_mean_gain", "disc_cond05_mean_gain",
                "disc_cond10_mean_gain", "disc_cond05_pos_rate"]
    for reg in REGIMES:
        arr_sum[reg] = {}
        for k in arr_keys:
            pvals = []
            for p in ALL_PARTS:
                sv = [x[k] for x in per_arr[reg][p] if x[k] is not None]
                if sv: pvals.append(float(np.mean(sv)))
            arr_sum[reg][k] = float(np.mean(pvals)) if pvals else None

    # Utility diagnostics summary
    ud_sum = {}
    for reg in REGIMES:
        ud_sum[reg] = {}
        for arm in ALL_ARMS:
            ad = {}
            for k in ("mean_alpha", "util_auroc", "util_auprc", "util_rmse_d1", "util_cal_gap_d1"):
                pvals = []
                for p in ALL_PARTS:
                    sv = [x[k] for x in per_ud[reg][arm][p] if x.get(k) is not None]
                    if sv: pvals.append(float(np.mean(sv)))
                ad[k] = float(np.mean(pvals)) if pvals else None
            # alpha histogram
            h_list = []
            for p in ALL_PARTS:
                sh = [x["alpha_hist"] for x in per_ud[reg][arm][p]]
                if sh: h_list.append(np.mean(sh, axis=0))
            ad["alpha_hist"] = [float(v) for v in np.mean(h_list, axis=0)] if h_list else None
            ud_sum[reg][arm] = ad

    # Decomposition summary
    decomp_sum = {
        lag: {
            "r2_sF_d1": float(np.mean(r2_acc[lag])),
            "strata": {sn: {mk: float(np.mean(vs)) for mk, vs in mdict.items()} for sn, mdict in sdict.items()},
        }
        for lag, sdict in decomp_acc.items()
    }

    out = {
        "schema": "pbs2d0-results-v1",
        "decomp_summary_by_lag": decomp_sum,
        "arrival_audit_by_regime": arr_sum,
        "utility_diag_by_regime_arm": ud_sum,
        "raw_summary": raw_sum,
        "ema_summary": ema_sum,
        "contrasts_raw": contrasts,
        "delay_interactions_vs_fixed0": interactions,
    }
    with open(os.path.join(HERE, "CMJ_PBS2D0_RESULTS.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    with open(os.path.join(HERE, "CMJ_PBS2D0_COMPARISON_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["regime", "arm", "metric", "mean", "ci95_low", "ci95_high"])
        w.writeheader(); w.writerows(csv_raw)
    print(f"[PB-S2D0 AGG DONE] regs={len(REGIMES)} arms={len(ALL_ARMS)+len(REF_ARMS)}")


if __name__ == "__main__":
    main()

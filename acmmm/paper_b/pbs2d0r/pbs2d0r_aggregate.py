#!/usr/bin/env python3
"""PB-S2D0-R Aggregator — cached artifacts only.

Participant-first seed averaging (n=17), 10,000 paired participant bootstrap draws
(PCG64 SeedSequence([42])), ordered 95% CIs, and direction-correct W/T/L.
"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
EVAL_DIR = os.path.join(PRIV, "pbs2d0r", "eval")

ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
SCALARS = ["macro_f1_19", "nll", "stable_acc", "seg_f1_50_nobg", "edit_nobg",
           "false_changes_per_1k_stable", "mean_early03_acc"]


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
    per_uc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    diag_acc = defaultdict(lambda: defaultdict(list))
    traj_list = []
    r2_eps = []
    t_inner_all = []
    ca_all = []
    h_hist = np.zeros(10, dtype=np.int64)
    eff_sizes = defaultdict(list)

    for r in ROTS:
        for s in SEEDS:
            d = json.load(open(os.path.join(EVAL_DIR, f"rot{r}_seed{s}.json")))
            ca_all.append(float(d["pf_const_alpha"]))
            traj_list.append(d["oof_meta"]["traj_inner_val_nll"])
            r2_eps.extend(d["oof_meta"]["best_ep_R2"])
            t_inner_all.extend(d["oof_meta"]["T_inner"])
            for k, vs in d["oof_meta"]["eff_sizes"].items():
                eff_sizes[k].extend(vs)
            for hh in d["h_gate_hist_R3_f4"]:
                h_hist += np.asarray(hh, dtype=np.int64)
            for spn, sd in d["diag_splits"].items():
                for mk, mv in sd.items():
                    diag_acc[spn][mk].append(float(mv))
            for reg in REGIMES:
                for p, md in d["metrics"][reg].items():
                    for ak, vals in md.items():
                        per_m[reg][ak][p].append(vals)
                for p, ud in d["util_cal"][reg].items():
                    for ak, vals in ud.items():
                        per_uc[reg][ak][p].append(vals)

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx = rng.integers(0, 17, size=(10000, 17))

    summary = {}
    part_sc = defaultdict(dict)
    csv_rows = []
    for reg in REGIMES:
        summary[reg] = {}
        for ak in sorted(per_m[reg].keys()):
            ad = {}
            for mk in SCALARS:
                pv = [float(np.mean([x[mk] for x in per_m[reg][ak][p] if x.get(mk) is not None])) for p in ALL_PARTS]
                arr = np.asarray(pv, np.float64)
                lo, hi = bci(arr, bidx)
                ad[mk] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi}
                part_sc[reg][f"{ak}__{mk}"] = arr
                csv_rows.append({"regime": reg, "variant": ak, "metric": mk, "mean": round(float(arr.mean()), 6), "ci95_low": round(lo, 6), "ci95_high": round(hi, 6)})
            ad["transitions"] = {}
            for tt in ("BG_to_FG", "FG_to_BG"):
                td = {}
                for tm in ("early03_acc", "pre_false_rate"):
                    pv = [float(np.mean([x["tstats"][tt][tm] for x in per_m[reg][ak][p] if x["tstats"][tt] is not None])) for p in ALL_PARTS]
                    arr = np.asarray(pv, np.float64)
                    lo, hi = bci(arr, bidx)
                    td[tm] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi}
                    part_sc[reg][f"{ak}__{tt}__{tm}"] = arr
                ad["transitions"][tt] = td
            summary[reg][ak] = ad

    # Required paired contrasts on primary fixed4
    contrast_defs = [
        ("R1_iid_F", "R0_iid_F", "R1_minus_R0__F"),
        ("R0_iid_F", "R0_unif_F", "R0_iid_minus_R0_unif__F"),
        ("R2_iid_F", "R1m_iid_F", "R2_minus_R1m__F"),
        ("R3_iid_F", "R2_iid_F", "R3_minus_R2__F"),
        ("R1_iid_F", "S2B1_F_surv", "R1_F_minus_S2B1_F_surv"),
        ("R3_iid_F", "S2B1_F_surv", "R3_F_minus_S2B1_F_surv"),
        ("R3_iid_F_biascal", "R3_iid_F", "R3_F_biascal_minus_R3_F"),
        ("R3_iid_F_biascal", "S2B1_F_surv", "R3_F_biascal_minus_S2B1_F_surv"),
        ("R3_iid_F", "pf_const_alpha", "R3_F_minus_pf_const_alpha"),
        ("R3_iid_F", "R3_iid_G", "R3_F_minus_R3_G"),
        ("R3_iid_F", "R3_iid_H", "R3_F_minus_R3_H"),
        ("R3_iid_H", "S2B1_F_surv", "R3_H_minus_S2B1_F_surv"),
    ]
    contrasts = {}
    for reg in REGIMES:
        contrasts[reg] = {}
        for ma, mb, name in contrast_defs:
            for mk in ("macro_f1_19", "nll", "seg_f1_50_nobg", "false_changes_per_1k_stable", "mean_early03_acc"):
                d = part_sc[reg][f"{ma}__{mk}"] - part_sc[reg][f"{mb}__{mk}"]
                contrasts[reg][f"{name}__{mk}"] = pboot(d, bidx)

    # Utility calibration summary on fixed4
    uc_sum = {}
    for ak in sorted(per_uc["fixed4"].keys()):
        ud = {}
        keys = set()
        for p in ALL_PARTS:
            for x in per_uc["fixed4"][ak][p]:
                keys.update(x.keys())
        for mk in sorted(keys):
            pvs = []
            for p in ALL_PARTS:
                sv = [x[mk] for x in per_uc["fixed4"][ak][p] if x.get(mk) is not None]
                if sv: pvs.append(float(np.mean(sv)))
            if pvs:
                ud[mk] = float(np.mean(pvs))
        uc_sum[ak] = ud

    diag_sum = {spn: {mk: float(np.mean(vs)) for mk, vs in md.items()} for spn, md in diag_acc.items()}
    ep_hist = {str(ep): int(sum(1 for e in r2_eps if e == ep)) for ep in range(1, 13)}
    h_tot = int(np.sum(h_hist))
    h_dist = [float(v / max(h_tot, 1)) for v in h_hist]

    out = {
        "schema": "pbs2d0r-results-v1",
        "oof_summary": {
            "eff_sizes_mean": {k: float(np.mean(v)) for k, v in eff_sizes.items()},
            "traj_inner_val_nll_ep1_12": [float(v) for v in np.mean(traj_list, axis=0)],
            "best_ep_R2_hist": ep_hist,
            "T_inner_mean": float(np.mean(t_inner_all)),
            "T_inner_std": float(np.std(t_inner_all)),
            "pf_const_alpha_mean": float(np.mean(ca_all)),
        },
        "h_gate_hist_R3_fixed4_10bins": h_dist,
        "diag_splits_mean": diag_sum,
        "util_cal_fixed4": uc_sum,
        "summary_by_regime": summary,
        "contrasts": contrasts,
    }
    with open(os.path.join(HERE, "CMJ_PBS2D0R_RESULTS.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    with open(os.path.join(HERE, "CMJ_PBS2D0R_COMPARISON_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["regime", "variant", "metric", "mean", "ci95_low", "ci95_high"])
        w.writeheader(); w.writerows(csv_rows)
    print(f"[PB-S2D0-R AGG DONE] best_ep_R2={ep_hist} T_inner_mean={np.mean(t_inner_all):.3f}")


if __name__ == "__main__":
    main()

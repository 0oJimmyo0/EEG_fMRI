#!/usr/bin/env python3
"""PB-S2D0-R3 Aggregator — cached artifacts only.

Participant-first seed averaging (n=17), 10,000 paired participant bootstrap draws
(PCG64 SeedSequence([42])), ordered 95% CIs, direction-correct W/T/L, and
delay-specific interactions relative to fixed0.
"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
EVAL_DIR = os.path.join(PRIV, "pbs2d0r3", "eval")

ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
TEMPORAL_ARMS = ["H", "D", "H_asym", "H_in", "H_noTime", "S2B1_F_surv", "pf_const_alpha"]
OPS = ["sel_f1", "sel_seg50", "sel_early_constrained"]
SCALARS = ["macro_f1_19", "nll", "stable_acc", "seg_f1_50_nobg", "edit_nobg",
           "false_changes_per_1k_stable", "mean_early03_acc"]

RAW_CONTRASTS = [
    ("H", "D"), ("H", "H_asym"), ("H", "H_in"), ("H", "H_hidden_cap"),
    ("H", "H_hidden"), ("H", "H_noS"), ("H", "H_noAge"), ("H", "H_noTime"),
    ("H", "H_conf"), ("H", "H_shuffle"),
    ("H", "S2B1_F_surv"), ("H", "S2B1_H_ecep"), ("H", "pf_const_alpha"),
    ("H", "mean_alpha_const_H"),
]


def bci(arr, idx):
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5], method="linear")
    lo, hi = float(lo), float(hi)
    return (hi, lo) if lo > hi else (lo, hi)


def pboot(d, idx):
    n = len(d)
    ii = idx if n == 17 else np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, n]))).integers(0, n, size=(10000, n))
    lo, hi = bci(d, ii)
    return {"n_participants": int(n), "mean_diff": float(d.mean()), "ci95_low": lo, "ci95_high": hi,
            "win_tie_loss": [int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))]}


def main():
    per_r = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    per_e = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    per_b = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    feas_e = defaultdict(lambda: defaultdict(int))
    feas_b = defaultdict(lambda: defaultdict(int))
    al_acc = defaultdict(lambda: defaultdict(list))
    corr_acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    param_counts = None
    tot_lat_H = 0.0
    sym_src = defaultdict(int)

    for r in ROTS:
        for s in SEEDS:
            d = json.load(open(os.path.join(EVAL_DIR, f"rot{r}_seed{s}.json")))
            param_counts = d["param_counts"]
            tot_lat_H += float(d["lat_H_fixed4_sec"])
            sym_src[d["sym_src"]] += 1
            for arm in TEMPORAL_ARMS:
                for op in OPS:
                    if d["ema_sel"][arm][op]["feasible"]: feas_e[op][arm] += 1
                    if d["bm_sel"][arm][op]["feasible"]: feas_b[op][arm] += 1
            for p, ad in d["alpha_sum_f4"].items():
                for arm, v in ad.items(): al_acc[arm][p].append(float(v))
            for p, cd in d["corr_stats_f4"].items():
                for cn, sd in cd.items():
                    for sn, vd in sd.items():
                        for mk, mv in vd.items():
                            corr_acc[cn][sn][mk][p].append(float(mv))
            for reg in REGIMES:
                for p, md in d["metrics"][reg].items():
                    for ak, vals in md.items(): per_r[reg][ak][p].append(vals)
                for p, md in d["metrics_ema"][reg].items():
                    for ak, vals in md.items():
                        if vals is not None: per_e[reg][ak][p].append(vals)
                for p, md in d["metrics_bm"][reg].items():
                    for ak, vals in md.items():
                        if vals is not None: per_b[reg][ak][p].append(vals)

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx = rng.integers(0, 17, size=(10000, 17))

    def agg(store):
        out = {}; ps = defaultdict(dict); rows = []
        for reg in REGIMES:
            out[reg] = {}
            for ak in sorted(store[reg].keys()):
                ad = {"n_participants": sum(1 for p in ALL_PARTS if len(store[reg][ak][p]) > 0)}
                for mk in SCALARS:
                    pv = {}
                    for p in ALL_PARTS:
                        sv = [x[mk] for x in store[reg][ak][p] if x.get(mk) is not None]
                        if sv: pv[p] = float(np.mean(sv))
                    ps[reg][f"{ak}__{mk}"] = pv
                    if len(pv) == 17:
                        arr = np.asarray([pv[p] for p in ALL_PARTS], np.float64)
                        lo, hi = bci(arr, bidx)
                        ad[mk] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi, "n_participants": 17}
                        rows.append({"regime": reg, "variant": ak, "metric": mk, "mean": round(float(arr.mean()), 6), "ci95_low": round(lo, 6), "ci95_high": round(hi, 6)})
                    elif pv:
                        arr = np.asarray(list(pv.values()), np.float64)
                        ad[mk] = {"mean": float(arr.mean()), "ci95_low": None, "ci95_high": None, "n_participants": len(pv)}
                    else:
                        ad[mk] = None
                ad["transitions"] = {}
                for tt in ("BG_to_FG", "FG_to_BG"):
                    td = {}
                    for tm in ("early03_acc", "pre_false_rate"):
                        sv_p = [float(np.mean([x["tstats"][tt][tm] for x in store[reg][ak][p] if x["tstats"][tt] is not None]))
                                for p in ALL_PARTS if any(x["tstats"][tt] is not None for x in store[reg][ak][p])]
                        if sv_p: td[tm] = float(np.mean(sv_p))
                    ad["transitions"][tt] = td
                out[reg][ak] = ad
        return out, ps, rows

    raw_sum, raw_ps, csv_raw = agg(per_r)
    ema_sum, ema_ps, _ = agg(per_e)
    bm_sum, bm_ps, _ = agg(per_b)

    contrasts = {}; interactions = {}
    for reg in REGIMES:
        contrasts[reg] = {}; interactions[reg] = {}
        for ma, mb in RAW_CONTRASTS:
            for mk in ("macro_f1_19", "nll", "seg_f1_50_nobg", "false_changes_per_1k_stable", "mean_early03_acc"):
                pa = raw_ps[reg].get(f"{ma}__{mk}", {}); pb = raw_ps[reg].get(f"{mb}__{mk}", {})
                com = [p for p in ALL_PARTS if p in pa and p in pb]
                if len(com) == 17:
                    d = np.asarray([pa[p] - pb[p] for p in com], np.float64)
                    contrasts[reg][f"{ma}_minus_{mb}__{mk}"] = pboot(d, bidx)
                    if reg != "fixed0":
                        p0a = raw_ps["fixed0"][f"{ma}__{mk}"]; p0b = raw_ps["fixed0"][f"{mb}__{mk}"]
                        d0 = np.asarray([p0a[p] - p0b[p] for p in com], np.float64)
                        interactions[reg][f"{ma}_minus_{mb}__{mk}"] = pboot(d - d0, bidx)

    # Matched temporal contrasts on fixed4 (H vs D, H_asym, H_in, H_noTime, S2B1_F_surv, pf_const_alpha)
    temp_contrasts = {"ema": {}, "bm": {}}
    for tk, tps in (("ema", ema_ps), ("bm", bm_ps)):
        for op in OPS:
            for mb in ("D", "H_asym", "H_in", "H_noTime", "S2B1_F_surv", "pf_const_alpha"):
                for mk in ("macro_f1_19", "seg_f1_50_nobg", "false_changes_per_1k_stable", "mean_early03_acc"):
                    pa = tps["fixed4"].get(f"H__{op}__{mk}", {}); pb = tps["fixed4"].get(f"{mb}__{op}__{mk}", {})
                    com = [p for p in ALL_PARTS if p in pa and p in pb]
                    if com:
                        d = np.asarray([pa[p] - pb[p] for p in com], np.float64)
                        temp_contrasts[tk][f"{op}__H_minus_{mb}__{mk}"] = pboot(d, bidx)

    alpha_mean = {arm: float(np.mean([np.mean(al_acc[arm][p]) for p in ALL_PARTS])) for arm in al_acc}
    corr_sum = {cn: {sn: {mk: float(np.mean([np.mean(corr_acc[cn][sn][mk][p]) for p in ALL_PARTS])) for mk in vd} for sn, vd in sd.items()} for cn, sd in corr_acc.items()}

    out = {
        "schema": "pbs2d0r3-results-v1",
        "sym_sources": dict(sym_src),
        "param_counts": param_counts,
        "mean_lat_H_fixed4_per_participant_sec": tot_lat_H / max(17 * 5, 1),
        "feasibility_ema_out_of_20": {op: dict(feas_e[op]) for op in OPS},
        "feasibility_bm_out_of_20": {op: dict(feas_b[op]) for op in OPS},
        "alpha_mean_fixed4": alpha_mean,
        "corr_dmg_H_fixed4": corr_sum,
        "raw_summary": raw_sum,
        "ema_summary": ema_sum,
        "bm_summary": bm_sum,
        "contrasts_raw": contrasts,
        "delay_interactions_vs_fixed0": interactions,
        "temporal_contrasts_fixed4": temp_contrasts,
    }
    with open(os.path.join(HERE, "CMJ_PBS2D0R3_RESULTS.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    with open(os.path.join(HERE, "CMJ_PBS2D0R3_COMPARISON_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["regime", "variant", "metric", "mean", "ci95_low", "ci95_high"])
        w.writeheader(); w.writerows(csv_raw)
    print(f"[PB-S2D0-R3 AGG DONE] H_f4={raw_sum['fixed4']['H']['macro_f1_19']['mean']:.4f} D_f4={raw_sum['fixed4']['D']['macro_f1_19']['mean']:.4f} H_noTime={raw_sum['fixed4']['H_noTime']['macro_f1_19']['mean']:.4f}")


if __name__ == "__main__":
    main()

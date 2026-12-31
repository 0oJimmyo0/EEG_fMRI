#!/usr/bin/env python3
"""PB-S2C1 Aggregator — cached artifacts only.

Participant-first seed averaging (n=17), 10,000 paired participant bootstrap draws
(PCG64 SeedSequence([42])), ordered 95% CIs and W/T/L.
"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
EVAL_DIR = os.path.join(PRIV, "pbs2c1", "eval")
OUT_PRIV = os.path.join(PRIV, "pbs2c1")

ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
DEPLOY_METHODS = ["A", "A_eff", "B", "C", "D", "E", "F", "G"]
CONTRAST_OTHERS = ["A", "A_eff", "B", "C", "D", "E", "F"]
OPS = ["sel_f1", "sel_seg50", "sel_early_constrained"]
SCALARS = [
    "macro_f1_19", "nll", "stable_acc",
    "seg_f1_10_nobg", "seg_f1_25_nobg", "seg_f1_50_nobg",
    "edit_nobg", "false_changes_per_1k_stable", "mean_early03_acc",
]
T_KEYS = ["early03_acc", "early03_prev_rate", "pre_false_rate", "d1", "m1", "d2", "m2"]


def bci(arr: np.ndarray, idx: np.ndarray):
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5], method="linear")
    lo, hi = float(lo), float(hi)
    return (hi, lo) if lo > hi else (lo, hi)


def pboot(va: np.ndarray, vb: np.ndarray, idx: np.ndarray):
    d = va - vb
    n = len(d)
    if n == 17:
        ii = idx
    else:
        rng_l = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, n])))
        ii = rng_l.integers(0, n, size=(10000, n))
    lo, hi = bci(d, ii)
    return {
        "n_participants": int(n),
        "mean_diff": float(d.mean()),
        "ci95_low": lo,
        "ci95_high": hi,
        "win_tie_loss": [int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))],
    }


def main():
    per_mp = {tag: defaultdict(lambda: defaultdict(lambda: defaultdict(list))) for tag in ("F", "H")}
    feas = {tag: defaultdict(lambda: defaultdict(int)) for tag in ("F", "H")}
    selections = {"F": [], "H": []}
    mem_diag_acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    max_s2b2_diff = 0.0
    tot_elapsed = 0.0
    tot_lat_G = 0.0
    ckpt_src = defaultdict(int)

    for r in ROTS:
        for s in SEEDS:
            d = json.load(open(os.path.join(EVAL_DIR, f"rot{r}_seed{s}.json")))
            max_s2b2_diff = max(max_s2b2_diff, float(d["max_s2b2_macro_f1_diff"]))
            tot_elapsed += float(d["elapsed_sec"])
            tot_lat_G += float(d["mem_latency_fixed4_F_G_sec"])
            ckpt_src[d["ckpt_src"]] += 1

            for tag, sk in (("F", "sel_F"), ("H", "sel_H")):
                so = d[sk]
                rs = {"rot": r, "seed": s, "constraints": so["constraints"]}
                for op in OPS:
                    rs[op] = {}
                    for m in DEPLOY_METHODS:
                        e = so[op][m]
                        rs[op][m] = e
                        if e["feasible"]:
                            feas[tag][op][m] += 1
                selections[tag].append(rs)

            for op, md in d["mem_diag_F_fixed4"].items():
                for m, pd in md.items():
                    for p, vals in pd.items():
                        for mk, mv in vals.items():
                            if mv is not None:
                                mem_diag_acc[op][m][mk][p].append(float(mv))

            for tag, mk_ in (("F", "metrics_F"), ("H", "metrics_H")):
                for reg in REGIMES:
                    for p, pd in d[mk_][reg].items():
                        for ak, mv in pd.items():
                            if mv is not None:
                                per_mp[tag][reg][ak][p].append(mv)

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx = rng.integers(0, 17, size=(10000, 17))

    summary = {"F": {}, "H": {}}
    part_sc = {"F": defaultdict(dict), "H": defaultdict(dict)}
    part_tr = {"F": defaultdict(dict), "H": defaultdict(dict)}
    csv_rows = []
    for tag in ("F", "H"):
        for reg in REGIMES:
            summary[tag][reg] = {}
            for ak in sorted(per_mp[tag][reg].keys()):
                ad = {"n_participants": sum(1 for p in ALL_PARTS if len(per_mp[tag][reg][ak][p]) > 0)}
                for mk in SCALARS:
                    pv = {}
                    for p in ALL_PARTS:
                        sv = [x[mk] for x in per_mp[tag][reg][ak][p] if x[mk] is not None]
                        if sv:
                            pv[p] = float(np.mean(sv))
                    part_sc[tag][reg][f"{ak}__{mk}"] = pv
                    if len(pv) == 17:
                        arr = np.asarray([pv[p] for p in ALL_PARTS], np.float64)
                        lo, hi = bci(arr, bidx)
                        ad[mk] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi, "n_participants": 17}
                        csv_rows.append({
                            "input": tag, "regime": reg, "variant": ak, "metric": mk,
                            "mean": round(float(arr.mean()), 6), "ci95_low": round(lo, 6), "ci95_high": round(hi, 6),
                            "n_participants": 17,
                        })
                    elif len(pv) > 0:
                        arr = np.asarray(list(pv.values()), np.float64)
                        ad[mk] = {"mean": float(arr.mean()), "ci95_low": None, "ci95_high": None, "n_participants": len(pv)}
                    else:
                        ad[mk] = None
                ad["transitions"] = {}
                for tt in ("BG_to_FG", "FG_to_BG", "FG_to_FG"):
                    td = {}
                    for tm in T_KEYS:
                        pv = {}
                        for p in ALL_PARTS:
                            sv = [x["tstats"][tt][tm] for x in per_mp[tag][reg][ak][p] if x["tstats"][tt] is not None]
                            if sv:
                                pv[p] = float(np.mean(sv))
                        part_tr[tag][reg][f"{ak}__{tt}__{tm}"] = pv
                        if len(pv) == 17:
                            arr = np.asarray([pv[p] for p in ALL_PARTS], np.float64)
                            lo, hi = bci(arr, bidx)
                            td[tm] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi, "n_participants": 17}
                        elif len(pv) > 0:
                            arr = np.asarray(list(pv.values()), np.float64)
                            td[tm] = {"mean": float(arr.mean()), "ci95_low": None, "ci95_high": None, "n_participants": len(pv)}
                    ad["transitions"][tt] = td
                summary[tag][reg][ak] = ad

    # Contrasts: G vs every deployable control at matched selection objectives
    contrasts = {"F": {}, "H": {}}
    c_metrics = [
        ("scalar", "macro_f1_19"),
        ("scalar", "nll"),
        ("scalar", "stable_acc"),
        ("scalar", "seg_f1_10_nobg"),
        ("scalar", "seg_f1_25_nobg"),
        ("scalar", "seg_f1_50_nobg"),
        ("scalar", "edit_nobg"),
        ("scalar", "false_changes_per_1k_stable"),
        ("scalar", "mean_early03_acc"),
        ("tr", "BG_to_FG__early03_acc"),
        ("tr", "BG_to_FG__pre_false_rate"),
        ("tr", "FG_to_BG__early03_acc"),
        ("tr", "FG_to_BG__pre_false_rate"),
    ]
    for tag in ("F", "H"):
        for reg in REGIMES:
            contrasts[tag][reg] = {}
            for op in OPS:
                for mb in CONTRAST_OTHERS:
                    for kind, mk in c_metrics:
                        src = part_sc[tag][reg] if kind == "scalar" else part_tr[tag][reg]
                        pa = src.get(f"G__{op}__{mk}", {})
                        pb = src.get(f"{mb}__{op}__{mk}", {})
                        common = [p for p in ALL_PARTS if (p in pa and p in pb)]
                        ck = f"{op}__G_vs_{mb}__{mk}"
                        if not common:
                            contrasts[tag][reg][ck] = {"n_participants": 0, "infeasible": True}
                        else:
                            va = np.asarray([pa[p] for p in common], np.float64)
                            vb = np.asarray([pb[p] for p in common], np.float64)
                            contrasts[tag][reg][ck] = pboot(va, vb, bidx)

    # Persistent memory diagnostics summary (participant-first mean)
    mem_diag_sum = {}
    for op, md in mem_diag_acc.items():
        mem_diag_sum[op] = {}
        for m, mkd in md.items():
            mem_diag_sum[op][m] = {}
            for mk, pmap in mkd.items():
                pvals = [float(np.mean(pmap[p])) for p in ALL_PARTS if p in pmap]
                if pvals:
                    mem_diag_sum[op][m][mk] = float(np.mean(pvals))

    # Responsiveness-inclusive Pareto frontier on primary F_input fixed4 (deployable only)
    pts = []
    for ak, d in summary["F"]["fixed4"].items():
        if ak.startswith(("H_shuf_diag", "I_oracle")):
            continue
        if d["n_participants"] < 17:
            continue
        pts.append((ak, d["macro_f1_19"]["mean"], d["seg_f1_50_nobg"]["mean"],
                    d["false_changes_per_1k_stable"]["mean"], d["mean_early03_acc"]["mean"]))
    pareto_F = []
    for i, (ak, f1, s50, fp, ea) in enumerate(pts):
        dom = any(
            (fo >= f1 and so >= s50 and fpo <= fp and eo >= ea)
            and (fo > f1 or so > s50 or fpo < fp or eo > ea)
            for j, (_, fo, so, fpo, eo) in enumerate(pts) if j != i
        )
        if not dom:
            pareto_F.append({"variant": ak, "macro_f1_19": f1, "seg_f1_50_nobg": s50,
                             "false_changes_per_1k_stable": fp, "mean_early03_acc": ea})

    out = {
        "schema": "pbs2c1-results-v1",
        "max_s2b2_macro_f1_diff": max_s2b2_diff,
        "checkpoint_sources": dict(ckpt_src),
        "omitted_methods": {
            "J": "Omitted: m_F SurvivalGate was trained strictly on lags d in [1, 8]. Lags d in [9, 64] have zero direct training support; extrapolation omitted per protocol."
        },
        "timing": {
            "total_config_elapsed_sec": tot_elapsed,
            "total_mem_latency_fixed4_F_G_sec": tot_lat_G,
            "mean_mem_latency_fixed4_F_G_per_participant_sec": tot_lat_G / max(17 * 5 * 3, 1),
        },
        "feasibility_out_of_20": {tag: {op: {m: int(feas[tag][op][m]) for m in DEPLOY_METHODS} for op in OPS} for tag in ("F", "H")},
        "mem_diag_F_fixed4": mem_diag_sum,
        "summary_by_input_regime_variant": summary,
        "contrasts": contrasts,
        "fixed4_F_pareto_frontier_resp_inclusive": pareto_F,
        "selections_by_rot_seed": selections,
    }
    with open(os.path.join(HERE, "CMJ_PBS2C1_RESULTS.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    with open(os.path.join(OUT_PRIV, "part_scores.json"), "w") as f:
        json.dump({
            tag: {
                reg: {
                    k: v for k, v in part_sc[tag][reg].items()
                    if k.endswith(("__macro_f1_19", "__seg_f1_50_nobg", "__false_changes_per_1k_stable", "__mean_early03_acc"))
                }
                for reg in REGIMES
            }
            for tag in ("F", "H")
        }, f)
    with open(os.path.join(HERE, "CMJ_PBS2C1_COMPARISON_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["input", "regime", "variant", "metric", "mean", "ci95_low", "ci95_high", "n_participants"])
        w.writeheader()
        w.writerows(csv_rows)
    print(f"[PB-S2C1 AGG DONE] max_s2b2_diff={max_s2b2_diff:.2e} pareto_F={len(pareto_F)} feas_F_early={out['feasibility_out_of_20']['F']['sel_early_constrained']}")


if __name__ == "__main__":
    main()

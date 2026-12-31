#!/usr/bin/env python3
"""PB-S2B2 Aggregator — cached artifacts only.

Averages seed metrics within participant first (n=17), runs 10,000 paired
participant bootstrap draws (PCG64 SeedSequence([42])) with ordered 95% CIs
and W/T/L including transition and selected-EMA metrics.
"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PB = os.path.abspath(os.path.join(HERE, ".."))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
EVAL_DIR = os.path.join(PRIV, "pbs2b2", "eval")
OUT_PRIV = os.path.join(PRIV, "pbs2b2")
S2B1R_RES = os.path.join(PB, "pbs2b1r", "CMJ_PBS2B1R_RESULTS.json")

ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
DEPLOY_METHODS = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]
OPS = ["sel_f1", "sel_seg50", "sel_early_constrained"]
SCALARS = [
    "macro_f1_19", "nll", "stable_acc",
    "seg_f1_10_nobg", "seg_f1_25_nobg", "seg_f1_50_nobg",
    "edit_nobg", "false_changes_per_1k_stable", "mean_early03_acc",
]
T_KEYS = ["early03_acc", "early03_prev_rate", "pre_false_rate", "d1", "m1", "d2", "m2"]
CONTRAST_PAIRS = [
    ("H", "F"), ("H", "G"), ("H", "I"), ("H", "A"),
    ("E", "A"), ("E", "B"), ("E", "C"), ("E", "D"),
    ("H", "E"),
]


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
    per_mp = {tag: defaultdict(lambda: defaultdict(lambda: defaultdict(list))) for tag in ("H", "F")}
    feas_counts = {tag: defaultdict(lambda: defaultdict(int)) for tag in ("H", "F")}
    selections = {"H": [], "F": []}
    sig_acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list)))))
    max_s2_diff = 0.0
    total_elapsed_s = 0.0
    total_sig_s = 0.0
    total_mem_lat_s = 0.0
    ckpt_sources = defaultdict(int)

    for r in ROTS:
        for s in SEEDS:
            d = json.load(open(os.path.join(EVAL_DIR, f"rot{r}_seed{s}.json")))
            max_s2_diff = max(max_s2_diff, float(d["max_s2b1_macro_f1_diff"]))
            total_elapsed_s += float(d["elapsed_sec"])
            total_sig_s += float(d["sig_elapsed_sec"])
            total_mem_lat_s += float(d["mem_latency_fixed4_H_sec"])
            ckpt_sources[d["ckpt_src"]] += 1

            for tag, sel_key in (("H", "sel_H"), ("F", "sel_F")):
                so = d[sel_key]
                rec_s = {"rot": r, "seed": s, "constraints": so["constraints"]}
                for op in OPS:
                    rec_s[op] = {}
                    for m in DEPLOY_METHODS:
                        e = so[op][m]
                        rec_s[op][m] = e
                        if e["feasible"]:
                            feas_counts[tag][op][m] += 1
                selections[tag].append(rec_s)

            # Deployable event signal diagnostics (average within participant first)
            for p, pdict in d["ev_sig_diag"].items():
                for lag, ldict in pdict.items():
                    for sn, sdict in ldict.items():
                        for tn, tdict in sdict.items():
                            for mk, mv in tdict.items():
                                if mv is not None:
                                    sig_acc[lag][sn][tn][mk][p].append(float(mv))

            for tag, mkey in (("H", "metrics_H"), ("F", "metrics_F")):
                for reg in REGIMES:
                    for p, pd in d[mkey][reg].items():
                        for ak, mv in pd.items():
                            if mv is not None:
                                per_mp[tag][reg][ak][p].append(mv)

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx = rng.integers(0, 17, size=(10000, 17))

    # Summarize deployable event signals (participant-first averaging)
    sig_summary = {}
    for lag in sorted(sig_acc.keys(), key=int):
        sig_summary[lag] = {}
        for sn in ("sH", "sJ", "sF"):
            sig_summary[lag][sn] = {}
            for tn in ("endpoint_change", "any_intervening_boundary"):
                md = {}
                for mk, pmap in sig_acc[lag][sn][tn].items():
                    pvals = [float(np.mean(pmap[p])) for p in ALL_PARTS if p in pmap]
                    if pvals:
                        arr = np.asarray(pvals, np.float64)
                        if len(arr) == 17:
                            lo, hi = bci(arr, bidx)
                            md[mk] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi, "n_participants": 17}
                        else:
                            md[mk] = {"mean": float(arr.mean()), "n_participants": len(arr)}
                sig_summary[lag][sn][tn] = md

    # Summarize metrics by (input_tag, regime, variant)
    summary = {"H": {}, "F": {}}
    part_sc = {"H": defaultdict(dict), "F": defaultdict(dict)}
    part_tr = {"H": defaultdict(dict), "F": defaultdict(dict)}
    csv_rows = []
    for tag in ("H", "F"):
        for reg in REGIMES:
            summary[tag][reg] = {}
            for ak in sorted(per_mp[tag][reg].keys()):
                ad = {}
                n_p_present = sum(1 for p in ALL_PARTS if len(per_mp[tag][reg][ak][p]) > 0)
                ad["n_participants"] = n_p_present
                for mk in SCALARS:
                    pvals = {}
                    for p in ALL_PARTS:
                        sv = [x[mk] for x in per_mp[tag][reg][ak][p] if x[mk] is not None]
                        if sv:
                            pvals[p] = float(np.mean(sv))
                    part_sc[tag][reg][f"{ak}__{mk}"] = pvals
                    if len(pvals) == 17:
                        arr = np.asarray([pvals[p] for p in ALL_PARTS], np.float64)
                        lo, hi = bci(arr, bidx)
                        ad[mk] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi, "n_participants": 17}
                        csv_rows.append({
                            "input": tag, "regime": reg, "variant": ak, "metric": mk,
                            "mean": round(float(arr.mean()), 6), "ci95_low": round(lo, 6), "ci95_high": round(hi, 6),
                            "n_participants": 17,
                        })
                    elif len(pvals) > 0:
                        arr = np.asarray(list(pvals.values()), np.float64)
                        ad[mk] = {"mean": float(arr.mean()), "ci95_low": None, "ci95_high": None, "n_participants": len(pvals)}
                    else:
                        ad[mk] = None
                ad["transitions"] = {}
                for tt in ("BG_to_FG", "FG_to_BG", "FG_to_FG"):
                    td = {}
                    for tm in T_KEYS:
                        pvals = {}
                        for p in ALL_PARTS:
                            sv = [x["tstats"][tt][tm] for x in per_mp[tag][reg][ak][p] if x["tstats"][tt] is not None]
                            if sv:
                                pvals[p] = float(np.mean(sv))
                        part_tr[tag][reg][f"{ak}__{tt}__{tm}"] = pvals
                        if len(pvals) == 17:
                            arr = np.asarray([pvals[p] for p in ALL_PARTS], np.float64)
                            lo, hi = bci(arr, bidx)
                            td[tm] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi, "n_participants": 17}
                        elif len(pvals) > 0:
                            arr = np.asarray(list(pvals.values()), np.float64)
                            td[tm] = {"mean": float(arr.mean()), "ci95_low": None, "ci95_high": None, "n_participants": len(pvals)}
                    ad["transitions"][tt] = td
                summary[tag][reg][ak] = ad

    # Primary & secondary paired contrasts (including transition metrics)
    contrasts = {"H": {}, "F": {}}
    contrast_metrics = [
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
        ("tr", "BG_to_FG__d1"),
        ("tr", "BG_to_FG__m1"),
        ("tr", "BG_to_FG__d2"),
        ("tr", "BG_to_FG__m2"),
        ("tr", "FG_to_BG__early03_acc"),
        ("tr", "FG_to_BG__pre_false_rate"),
        ("tr", "FG_to_BG__d1"),
        ("tr", "FG_to_BG__m1"),
        ("tr", "FG_to_BG__d2"),
        ("tr", "FG_to_BG__m2"),
    ]
    for tag in ("H", "F"):
        for reg in REGIMES:
            contrasts[tag][reg] = {}
            for op in OPS:
                for ma, mb in CONTRAST_PAIRS:
                    aka = f"{ma}__{op}"
                    akb = f"{mb}__{op}"
                    for kind, mk in contrast_metrics:
                        src = part_sc[tag][reg] if kind == "scalar" else part_tr[tag][reg]
                        pa = src.get(f"{aka}__{mk}", {})
                        pb = src.get(f"{akb}__{mk}", {})
                        common = [p for p in ALL_PARTS if (p in pa and p in pb)]
                        ck = f"{op}__{ma}_vs_{mb}__{mk}"
                        if len(common) == 0:
                            contrasts[tag][reg][ck] = {"n_participants": 0, "infeasible": True}
                        else:
                            va = np.asarray([pa[p] for p in common], np.float64)
                            vb = np.asarray([pb[p] for p in common], np.float64)
                            contrasts[tag][reg][ck] = pboot(va, vb, bidx)

    # Historical S2B1-R reference summary (loaded read-only, no recomputation)
    hist_s2b1r = {}
    if os.path.exists(S2B1R_RES):
        sr = json.load(open(S2B1R_RES))
        for reg in REGIMES:
            hist_s2b1r[reg] = {}
            for vk in ("F_emasel_f1", "F_emasel_seg50", "H_emasel_f1", "H_emasel_seg50"):
                if vk in sr["summary_by_regime_variant"].get(reg, {}):
                    hist_s2b1r[reg][vk] = sr["summary_by_regime_variant"][reg][vk]

    # Responsiveness-inclusive Pareto frontier on fixed4 (primary H input, deployable methods + A grid)
    # Objectives: max macro_f1_19, max seg_f1_50_nobg, min false_changes_per_1k_stable, max mean_early03_acc
    pts = []
    for ak, d in summary["H"]["fixed4"].items():
        if ak.startswith("J_oracle"):
            continue
        if d["n_participants"] < 17:
            continue
        f1 = d["macro_f1_19"]["mean"]
        s50 = d["seg_f1_50_nobg"]["mean"]
        fp = d["false_changes_per_1k_stable"]["mean"]
        ea = d["mean_early03_acc"]["mean"]
        pts.append((ak, f1, s50, fp, ea))
    pareto_h = []
    for i, (ak, f1, s50, fp, ea) in enumerate(pts):
        dom = any(
            (fo >= f1 and so >= s50 and fpo <= fp and eo >= ea)
            and (fo > f1 or so > s50 or fpo < fp or eo > ea)
            for j, (_, fo, so, fpo, eo) in enumerate(pts) if j != i
        )
        if not dom:
            pareto_h.append({
                "variant": ak,
                "macro_f1_19": f1,
                "seg_f1_50_nobg": s50,
                "false_changes_per_1k_stable": fp,
                "mean_early03_acc": ea,
            })

    # Feasibility summary
    feas_summary = {
        tag: {op: {m: int(feas_counts[tag][op][m]) for m in DEPLOY_METHODS} for op in OPS}
        for tag in ("H", "F")
    }

    out = {
        "schema": "pbs2b2-results-v1",
        "max_s2b1_macro_f1_diff": max_s2_diff,
        "checkpoint_sources": dict(ckpt_sources),
        "timing": {
            "total_config_elapsed_sec": total_elapsed_s,
            "total_event_signal_sec": total_sig_s,
            "total_mem_latency_fixed4_H_sec": total_mem_lat_s,
            "mean_mem_latency_fixed4_H_per_participant_sec": total_mem_lat_s / max(17 * 5 * 9 * 3, 1),
        },
        "parameter_counts": {
            "f_src_reused": 297875,
            "F_surv_reused": 24769,
            "H_ecep_reused": 25693,
            "J_shuf_reused": 25693,
            "memory_layer_trainable_params": 0,
        },
        "feasibility_summary_out_of_20": feas_summary,
        "deployable_event_signal_summary": sig_summary,
        "summary_by_input_regime_variant": summary,
        "contrasts": contrasts,
        "historical_s2b1r_refs": hist_s2b1r,
        "fixed4_H_pareto_frontier_resp_inclusive": pareto_h,
        "selections_by_rot_seed": selections,
    }
    with open(os.path.join(HERE, "CMJ_PBS2B2_RESULTS.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(OUT_PRIV, "part_scores.json"), "w") as f:
        json.dump({
            "scalar": {
                tag: {
                    reg: {
                        k: v for k, v in part_sc[tag][reg].items()
                        if k.endswith(("__macro_f1_19", "__seg_f1_50_nobg", "__false_changes_per_1k_stable", "__mean_early03_acc"))
                    }
                    for reg in REGIMES
                }
                for tag in ("H", "F")
            },
            "tr": {
                tag: {
                    reg: {
                        k: v for k, v in part_tr[tag][reg].items()
                        if k.endswith(("__early03_acc", "__pre_false_rate"))
                    }
                    for reg in REGIMES
                }
                for tag in ("H", "F")
            },
        }, f)
    with open(os.path.join(HERE, "CMJ_PBS2B2_COMPARISON_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["input", "regime", "variant", "metric", "mean", "ci95_low", "ci95_high", "n_participants"])
        w.writeheader()
        w.writerows(csv_rows)
    print(f"[PB-S2B2 AGG DONE] max_s2b1_diff={max_s2_diff:.2e} pareto_H={len(pareto_h)} feas_H_early={feas_summary['H']['sel_early_constrained']}")


if __name__ == "__main__":
    main()

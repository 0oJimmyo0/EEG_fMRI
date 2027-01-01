#!/usr/bin/env python3
"""PB-S2D0-R3V Aggregator — cached artifacts only.

Produces:
- CMJ_PBS2D0R3V_RESULTS.json (matched op-points, FP-budget tradeoffs, joint intersections, direction-correct W/T/L)
- CMJ_PBS2D0R3V_COMPARISON_TABLE.csv
- CMJ_PBS2D0R3_ERRATA.json (additive before/after errata for R3 without modifying pbs2d0r3/)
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
R3V_EVAL = os.path.join(PRIV, "pbs2d0r3v", "eval")
R3_EVAL = os.path.join(PRIV, "pbs2d0r3", "eval")
R3_RES = os.path.join(PB, "pbs2d0r3", "CMJ_PBS2D0R3_RESULTS.json")

ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
AUDIT_ARMS = ["H", "D", "H_noTime", "H_conf", "S2B1_F_surv", "S2B1_H_ecep", "pf_const_alpha_fixed"]
FP_BUDGETS = [10, 20, 30, 40, 50, 75, 100]
OPS = ["sel_f1", "op_5pct", "op_10pct"] + [f"fp_b{b}" for b in FP_BUDGETS]
SCALARS = [
    "macro_f1_19", "nll", "seg_f1_50_nobg", "edit_nobg", "stable_acc",
    "false_changes_per_1k_stable", "mean_early03_acc",
]
LOWER_IS_BETTER = {"nll", "false_changes_per_1k_stable", "pre_false_rate"}
CONTRASTS = [
    ("H", "D"), ("H", "H_noTime"), ("H", "H_conf"),
    ("H", "S2B1_F_surv"), ("H", "S2B1_H_ecep"), ("H", "pf_const_alpha_fixed"),
    ("D", "S2B1_F_surv"), ("H_noTime", "S2B1_F_surv"), ("H_conf", "S2B1_F_surv"),
]


def bci(arr: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5], method="linear")
    lo, hi = float(lo), float(hi)
    return (hi, lo) if lo > hi else (lo, hi)


def wtl(d: np.ndarray, metric: str) -> list[int]:
    if metric in LOWER_IS_BETTER:
        return [int(np.sum(d < 0)), int(np.sum(d == 0)), int(np.sum(d > 0))]
    return [int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))]


def pboot_dir(d: np.ndarray, bidx17: np.ndarray, metric: str) -> dict:
    n = len(d)
    if n == 0:
        return {"n_participants": 0, "mean_diff": None, "ci95_low": None, "ci95_high": None, "win_tie_loss": [0, 0, 0], "direction": "lower_is_better" if metric in LOWER_IS_BETTER else "higher_is_better"}
    ii = bidx17 if n == 17 else np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, n]))).integers(0, n, size=(10000, n))
    lo, hi = bci(d, ii)
    return {
        "n_participants": int(n),
        "mean_diff": float(d.mean()),
        "ci95_low": lo,
        "ci95_high": hi,
        "win_tie_loss": wtl(d, metric),
        "direction": "lower_is_better" if metric in LOWER_IS_BETTER else "higher_is_better",
    }


def _get_val(rec: dict | None, metric: str):
    if rec is None:
        return None
    if metric == "BG_to_FG_early03_acc":
        ts = rec.get("tstats", {}).get("BG_to_FG", {})
        return ts.get("early03_acc")
    if metric == "FG_to_BG_early03_acc":
        ts = rec.get("tstats", {}).get("FG_to_BG", {})
        return ts.get("early03_acc")
    if metric == "BG_to_FG_pre_false_rate":
        ts = rec.get("tstats", {}).get("BG_to_FG", {})
        return ts.get("pre_false_rate")
    if metric == "FG_to_BG_pre_false_rate":
        ts = rec.get("tstats", {}).get("FG_to_BG", {})
        return ts.get("pre_false_rate")
    return rec.get(metric)


def _metric_dir_key(metric: str) -> str:
    if metric.endswith("pre_false_rate"):
        return "pre_false_rate"
    return metric


ALL_METRICS = SCALARS + [
    "BG_to_FG_early03_acc", "FG_to_BG_early03_acc",
    "BG_to_FG_pre_false_rate", "FG_to_BG_pre_false_rate",
]


def agg_smoother(configs: dict, mkey: str, skey: str, bidx17: np.ndarray):
    """Aggregate absolute summaries and EXACT joint-intersection paired contrasts."""
    feas_counts = {op: {a: 0 for a in AUDIT_ARMS} for op in OPS}
    for (r, s), d in configs.items():
        for op in OPS:
            for a in AUDIT_ARMS:
                if d[skey][a][op]["feasible"]:
                    feas_counts[op][a] += 1

    abs_out = {}
    csv_rows = []
    contrasts_out = {}
    joint_cov = {}

    for reg in REGIMES:
        abs_out[reg] = {}
        contrasts_out[reg] = {}
        joint_cov[reg] = {}
        for op in OPS:
            abs_out[reg][op] = {}
            for a in AUDIT_ARMS:
                ak = f"{a}__{op}"
                pmap = {}
                for (r, s), d in configs.items():
                    for p, md in d[mkey][reg].items():
                        v = md.get(ak)
                        if v is not None:
                            pmap.setdefault(p, []).append(v)
                ad = {"n_participants": len(pmap), "n_configs_feasible": feas_counts[op][a]}
                for mk in ALL_METRICS:
                    pv = {}
                    for p in ALL_PARTS:
                        if p in pmap:
                            sv = [_get_val(x, mk) for x in pmap[p] if _get_val(x, mk) is not None]
                            if sv:
                                pv[p] = float(np.mean(sv))
                    if len(pv) == 17:
                        arr = np.asarray([pv[p] for p in ALL_PARTS], np.float64)
                        lo, hi = bci(arr, bidx17)
                        ad[mk] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi, "n_participants": 17}
                        if mk in SCALARS:
                            csv_rows.append({
                                "smoother": skey.replace("_sels", ""), "regime": reg, "op": op,
                                "arm": a, "metric": mk, "n_participants": 17,
                                "n_configs_feasible": feas_counts[op][a],
                                "mean": round(float(arr.mean()), 6), "ci95_low": round(lo, 6), "ci95_high": round(hi, 6),
                            })
                    elif pv:
                        arr = np.asarray(list(pv.values()), np.float64)
                        ad[mk] = {"mean": float(arr.mean()), "ci95_low": None, "ci95_high": None, "n_participants": len(pv)}
                    else:
                        ad[mk] = None
                abs_out[reg][op][a] = ad

            # Exact (rot, seed, p) intersection BEFORE seed averaging for each contrast
            contrasts_out[reg][op] = {}
            joint_cov[reg][op] = {}
            for a1, a2 in CONTRASTS:
                k1, k2 = f"{a1}__{op}", f"{a2}__{op}"
                joint_pairs = defaultdict(list)  # p -> list of (rec1, rec2)
                n_joint_cfg = 0
                for (r, s), d in configs.items():
                    if not (d[skey][a1][op]["feasible"] and d[skey][a2][op]["feasible"]):
                        continue
                    n_joint_cfg += 1
                    for p, md in d[mkey][reg].items():
                        v1, v2 = md.get(k1), md.get(k2)
                        if v1 is not None and v2 is not None:
                            joint_pairs[p].append((v1, v2))
                covered_p = [p for p in ALL_PARTS if joint_pairs[p]]
                excluded_p = [p for p in ALL_PARTS if not joint_pairs[p]]
                joint_cov[reg][op][f"{a1}_vs_{a2}"] = {
                    "n_joint_configs": n_joint_cfg,
                    "n_participants_covered": len(covered_p),
                    "excluded_participants": excluded_p,
                    "n_pairs_total": sum(len(v) for v in joint_pairs.values()),
                }
                cd = {"n_joint_configs": n_joint_cfg, "n_participants_covered": len(covered_p)}
                for mk in ALL_METRICS:
                    diffs = []
                    for p in covered_p:
                        dvals = []
                        for r1, r2 in joint_pairs[p]:
                            x1, x2 = _get_val(r1, mk), _get_val(r2, mk)
                            if x1 is not None and x2 is not None:
                                dvals.append(float(x1) - float(x2))
                        if dvals:
                            diffs.append(float(np.mean(dvals)))
                    cd[mk] = pboot_dir(np.asarray(diffs, np.float64), bidx17, _metric_dir_key(mk))
                contrasts_out[reg][op][f"{a1}_minus_{a2}"] = cd

    return {"feasibility_configs_of_20": feas_counts, "summary": abs_out, "contrasts": contrasts_out, "joint_coverage": joint_cov}, csv_rows


def build_r3_errata(r3_configs: dict, r3v_configs: dict, bidx17: np.ndarray) -> dict:
    """Additive before/after errata for PB-S2D0-R3 without modifying pbs2d0r3/."""
    # 1. pf_const_alpha fix
    ca_changes = []
    for (r, s) in sorted(r3_configs.keys()):
        old_ca = float(r3_configs[(r, s)]["pf_const_alpha"])
        new_ca = float(r3v_configs[(r, s)]["pf_const_alpha_fixed"])
        ca_changes.append({"rot": r, "seed": s, "old": old_ca, "fixed": new_ca, "changed": old_ca != new_ca})

    # 2. Direction-corrected W/T/L in R3 raw fixed4
    r3_res = json.load(open(R3_RES))
    wtl_fixes = []
    for ck, cd in r3_res["contrasts_raw"]["fixed4"].items():
        if "__" not in ck:
            continue
        cname, mk = ck.split("__", 1)
        if mk in ("nll", "false_changes_per_1k_stable"):
            old_wtl = cd["win_tie_loss"]
            new_wtl = [old_wtl[2], old_wtl[1], old_wtl[0]]
            if old_wtl != new_wtl:
                wtl_fixes.append({"contrast": cname, "metric": mk, "old_wtl": old_wtl, "corrected_wtl": new_wtl, "rule": "lower_is_better"})

    # 3. R3 constrained temporal contrasts (sel_early_constrained) recomputed with EXACT joint (rot, seed, p) intersection
    r3_temp_arms = ["H", "D", "H_asym", "H_in", "H_noTime", "S2B1_F_surv", "pf_const_alpha"]
    r3_temp_errata = {}
    for sk, mkey, selkey in (("ema", "metrics_ema", "ema_sel"), ("bm_surv", "metrics_bm", "bm_sel")):
        r3_temp_errata[sk] = {}
        for a2 in ("D", "H_asym", "H_in", "H_noTime", "S2B1_F_surv", "pf_const_alpha"):
            k1, k2 = "H__sel_early_constrained", f"{a2}__sel_early_constrained"
            jp = defaultdict(list); nj = 0
            for (r, s), d in r3_configs.items():
                if d[selkey]["H"]["sel_early_constrained"]["feasible"] and d[selkey][a2]["sel_early_constrained"]["feasible"]:
                    nj += 1
                    for p, md in d[mkey]["fixed4"].items():
                        v1, v2 = md.get(k1), md.get(k2)
                        if v1 is not None and v2 is not None:
                            jp[p].append((v1, v2))
            cov = [p for p in ALL_PARTS if jp[p]]
            excl = [p for p in ALL_PARTS if not jp[p]]
            out_m = {}
            for mk in ("macro_f1_19", "seg_f1_50_nobg", "false_changes_per_1k_stable", "mean_early03_acc"):
                dv = [float(np.mean([float(x1[mk]) - float(x2[mk]) for x1, x2 in jp[p]])) for p in cov]
                out_m[mk] = pboot_dir(np.asarray(dv, np.float64), bidx17, _metric_dir_key(mk))
            r3_temp_errata[sk][f"H_minus_{a2}"] = {
                "n_joint_configs_of_20": nj,
                "n_participants_covered": len(cov),
                "excluded_participants": excl,
                "after_joint_intersection": out_m,
            }
    return {
        "schema": "pbs2d0r3-errata-v1",
        "preserves_historical_pbs2d0r3": True,
        "pf_const_alpha_fix": {
            "defect": "pbs2d0r3_run.py applied candidate alpha at d=0 during policy_fit IID selection instead of enforcing alpha=1.0 as in deployment.",
            "n_configs_changed": sum(1 for c in ca_changes if c["changed"]),
            "per_config": ca_changes,
        },
        "wtl_direction_fix": {
            "defect": "pbs2d0r3_aggregate.py reported W/T/L as (d>0, d==0, d<0) even for lower-is-better metrics (nll, false_changes_per_1k_stable, pre_false_rate).",
            "n_entries_reversed": len(wtl_fixes),
            "fixed4_raw_examples": wtl_fixes,
        },
        "constrained_intersection_fix": {
            "defect": "pbs2d0r3_aggregate.py averaged each arm over its own feasible subset before subtracting instead of taking exact joint (rot, seed, participant) intersections before seed averaging.",
            "fixed4_sel_early_constrained": r3_temp_errata,
        },
    }


def main():
    r3v_configs = {}; r3_configs = {}
    prov_counts = defaultdict(int)
    max_f1_diff = 0.0; max_nll_diff = 0.0
    for r in ROTS:
        for s in SEEDS:
            d = json.load(open(os.path.join(R3V_EVAL, f"rot{r}_seed{s}.json")))
            r3v_configs[(r, s)] = d
            r3_configs[(r, s)] = json.load(open(os.path.join(R3_EVAL, f"rot{r}_seed{s}.json")))
            prov_counts[d["head_src"]] += 1
            max_f1_diff = max(max_f1_diff, float(d["max_r3_f1_diff"]))
            max_nll_diff = max(max_nll_diff, float(d["max_r3_nll_diff"]))

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx17 = rng.integers(0, 17, size=(10000, 17))

    ema_res, ema_rows = agg_smoother(r3v_configs, "metrics_ema", "ema_sels", bidx17)
    bm_res, bm_rows = agg_smoother(r3v_configs, "metrics_bm", "bm_sels", bidx17)
    errata = build_r3_errata(r3_configs, r3v_configs, bidx17)

    results = {
        "schema": "pbs2d0r3v-results-v1",
        "n_configs": len(r3v_configs),
        "checkpoint_provenance_counts": dict(prov_counts),
        "r3_raw_parity": {"max_f1_diff_all_11_arms_7_regimes": max_f1_diff, "max_nll_diff_all_11_arms_7_regimes": max_nll_diff},
        "pf_const_alpha_fixed_summary": {
            "n_changed_of_20": errata["pf_const_alpha_fix"]["n_configs_changed"],
            "values": {f"r{r}_s{s}": r3v_configs[(r, s)]["pf_const_alpha_fixed"] for r, s in sorted(r3v_configs)},
        },
        "ema": ema_res,
        "bm_surv": bm_res,
    }
    res_path = os.path.join(HERE, "CMJ_PBS2D0R3V_RESULTS.json")
    with open(res_path, "w") as f:
        json.dump(results, f, separators=(",", ":"))
    csv_path = os.path.join(HERE, "CMJ_PBS2D0R3V_COMPARISON_TABLE.csv")
    all_rows = ema_rows + bm_rows
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    err_path = os.path.join(HERE, "CMJ_PBS2D0R3_ERRATA.json")
    with open(err_path, "w") as f:
        json.dump(errata, f, indent=2)

    print(f"[PB-S2D0-R3V aggregate] configs={len(r3v_configs)} prov={dict(prov_counts)} r3_f1_diff={max_f1_diff:.2e} r3_nll_diff={max_nll_diff:.2e}")
    print(f"  wrote {res_path} ({os.path.getsize(res_path)} B), {csv_path} ({os.path.getsize(csv_path)} B), {err_path} ({os.path.getsize(err_path)} B)")
    for sk, obj in (("ema", ema_res), ("bm_surv", bm_res)):
        print(f"  [{sk}] fixed4 feasibility (of 20 configs):")
        for op in ("op_5pct", "op_10pct", "fp_b20", "fp_b30", "fp_b50"):
            print(f"    {op}: {obj['feasibility_configs_of_20'][op]}")


if __name__ == "__main__":
    main()

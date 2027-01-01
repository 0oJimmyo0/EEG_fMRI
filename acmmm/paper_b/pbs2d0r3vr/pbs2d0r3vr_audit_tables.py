#!/usr/bin/env python3
"""PB-S2D0-R3V-R Numerical Audit Tables (cached artifacts only).

Reports H_conf - H, H_conf - S2B1_F_surv, and H - S2B1_F_surv across:
- raw (from pbs2d0r3/eval/*.json, 20 configs, direction-correct W/T/L)
- EMA and bounded-survival memory (from pbs2d0r3v/CMJ_PBS2D0R3V_RESULTS.json)
Primary fixed4; secondary all remaining 6 delay regimes.
Explicitly distinguishes policy_fit budget matching from realized evaluation matching.
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PB = os.path.abspath(os.path.join(HERE, ".."))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
R3_EVAL = os.path.join(PRIV, "pbs2d0r3", "eval")
R3V_RES = os.path.join(PB, "pbs2d0r3v", "CMJ_PBS2D0R3V_RESULTS.json")

ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
LOWER_IS_BETTER = {"nll", "false_changes_per_1k_stable", "BG_to_FG_pre_false_rate", "FG_to_BG_pre_false_rate"}
METRICS = [
    "macro_f1_19", "nll", "seg_f1_50_nobg", "false_changes_per_1k_stable",
    "BG_to_FG_early03_acc", "FG_to_BG_early03_acc",
    "BG_to_FG_pre_false_rate", "FG_to_BG_pre_false_rate",
]
PAIRS = [("H_conf", "H"), ("H_conf", "S2B1_F_surv"), ("H", "S2B1_F_surv")]
TEMP_OPS = ["sel_f1", "op_5pct", "op_10pct", "fp_b20", "fp_b30", "fp_b50"]


def _get_raw(rec, mk):
    if mk == "BG_to_FG_early03_acc":
        return rec["tstats"]["BG_to_FG"]["early03_acc"]
    if mk == "FG_to_BG_early03_acc":
        return rec["tstats"]["FG_to_BG"]["early03_acc"]
    if mk == "BG_to_FG_pre_false_rate":
        return rec["tstats"]["BG_to_FG"]["pre_false_rate"]
    if mk == "FG_to_BG_pre_false_rate":
        return rec["tstats"]["FG_to_BG"]["pre_false_rate"]
    return rec[mk]


def _wtl(d, mk):
    if mk in LOWER_IS_BETTER:
        return [int(np.sum(d < 0)), int(np.sum(d == 0)), int(np.sum(d > 0))]
    return [int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))]


def _pboot(d, bidx17, mk):
    lo, hi = np.percentile(d[bidx17].mean(axis=1), [2.5, 97.5], method="linear")
    if lo > hi:
        lo, hi = hi, lo
    return {
        "n_participants": len(d),
        "mean_diff": float(d.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "win_tie_loss": _wtl(d, mk),
        "direction": "lower_is_better" if mk in LOWER_IS_BETTER else "higher_is_better",
    }


def main():
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx17 = rng.integers(0, 17, size=(10000, 17))
    r3v = json.load(open(R3V_RES))
    r3_ev = {(r, s): json.load(open(os.path.join(R3_EVAL, f"rot{r}_seed{s}.json"))) for r in ROTS for s in SEEDS}

    raw_out = {}
    csv_rows = []
    for reg in REGIMES:
        raw_out[reg] = {}
        for a1, a2 in PAIRS:
            ck = f"{a1}_minus_{a2}"
            raw_out[reg][ck] = {}
            for mk in METRICS:
                pdiffs = []
                for p in ALL_PARTS:
                    ds = [float(_get_raw(r3_ev[(r, s)]["metrics"][reg][p][a1], mk)) - float(_get_raw(r3_ev[(r, s)]["metrics"][reg][p][a2], mk))
                          for (r, s) in r3_ev if p in r3_ev[(r, s)]["metrics"][reg]]
                    pdiffs.append(float(np.mean(ds)))
                st = _pboot(np.asarray(pdiffs, np.float64), bidx17, mk)
                raw_out[reg][ck][mk] = st
                csv_rows.append({
                    "view": "raw", "op": "raw", "regime": reg, "contrast": ck, "metric": mk,
                    "n_joint_configs": 20, "n_participants": 17,
                    "mean_diff": round(st["mean_diff"], 6), "ci95_low": round(st["ci95_low"], 6),
                    "ci95_high": round(st["ci95_high"], 6), "wtl": str(st["win_tie_loss"]),
                    "direction": st["direction"],
                })

    temp_out = {"ema": {}, "bm_surv": {}}
    for sk in ("ema", "bm_surv"):
        for reg in REGIMES:
            temp_out[sk][reg] = {}
            for op in TEMP_OPS:
                temp_out[sk][reg][op] = {}
                for a1, a2 in PAIRS:
                    ck = f"{a1}_minus_{a2}"
                    cd = r3v[sk]["contrasts"][reg][op][ck]
                    temp_out[sk][reg][op][ck] = {
                        "n_joint_configs": cd["n_joint_configs"],
                        "n_participants_covered": cd["n_participants_covered"],
                        **{mk: cd[mk] for mk in METRICS},
                    }
                    for mk in METRICS:
                        st = cd[mk]
                        if st["mean_diff"] is None:
                            continue
                        csv_rows.append({
                            "view": sk, "op": op, "regime": reg, "contrast": ck, "metric": mk,
                            "n_joint_configs": cd["n_joint_configs"], "n_participants": cd["n_participants_covered"],
                            "mean_diff": round(st["mean_diff"], 6), "ci95_low": round(st["ci95_low"], 6),
                            "ci95_high": round(st["ci95_high"], 6), "wtl": str(st["win_tie_loss"]),
                            "direction": st["direction"],
                        })

    out = {"schema": "pbs2d0r3vr-audit-tables-v1", "raw": raw_out, **temp_out}
    jp = os.path.join(HERE, "CMJ_PBS2D0R3VR_AUDIT_TABLES.json")
    cp = os.path.join(HERE, "CMJ_PBS2D0R3VR_AUDIT_TABLES.csv")
    with open(jp, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    with open(cp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader(); w.writerows(csv_rows)
    print(f"[PB-S2D0-R3V-R audit] wrote {jp} ({os.path.getsize(jp)} B), {cp} ({os.path.getsize(cp)} B)")
    print("=== FIXED4 PRIMARY AUDIT (raw / ema sel_f1 / bm_surv sel_f1) ===")
    for ck in ("H_conf_minus_H", "H_conf_minus_S2B1_F_surv", "H_minus_S2B1_F_surv"):
        print(f"\n--- {ck} ---")
        for view, rec in (("raw", raw_out["fixed4"][ck]), ("ema:sel_f1", temp_out["ema"]["fixed4"]["sel_f1"][ck]), ("bm:sel_f1", temp_out["bm_surv"]["fixed4"]["sel_f1"][ck]), ("ema:fp_b20", temp_out["ema"]["fixed4"]["fp_b20"][ck]), ("bm:fp_b20", temp_out["bm_surv"]["fixed4"]["fp_b20"][ck])):
            print(f"  [{view}]")
            for mk in ("macro_f1_19", "nll", "seg_f1_50_nobg", "false_changes_per_1k_stable", "BG_to_FG_early03_acc", "FG_to_BG_early03_acc"):
                m = rec[mk]
                print(f"    {mk:28s} {m['mean_diff']:+.4f} [{m['ci95_low']:+.4f},{m['ci95_high']:+.4f}] WTL={m['win_tie_loss']}")


if __name__ == "__main__":
    main()

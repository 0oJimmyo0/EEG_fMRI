#!/usr/bin/env python3
"""PB-S2D0-R Zero-Production-Import Independent Verifier.

Independently verifies labels vs wear_split_1.json, u+d_u<=t and newest-available-source
identity, saved R3_iid predictions/metrics against eval JSONs, log-prob normalization,
and 10,000 paired bootstrap draws directly from all 20 raw eval JSONs.
Runs genuine artifact-copy mutations through validate_bundle() (zero injected flags).
"""
from __future__ import annotations

import copy
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
ANN_PATH = os.path.join(PRIV, "pbn3a", "annotations", "60fps", "wear_split_1.json")
EVAL_DIR = os.path.join(PRIV, "pbs2d0r", "eval")
REPLAY_DIR = os.path.join(PRIV, "pbs2d0r", "replay")
RES_JSON = os.path.join(HERE, "CMJ_PBS2D0R_RESULTS.json")
OUT_JSON = os.path.join(HERE, "CMJ_PBS2D0R_VERIFY_RECEIPT.json")

GROUPS = {
    0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"],
    1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
    2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"],
    3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"],
}
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]


def _load_labels(ann_db, p, T):
    ivs = sorted([(float(a["segment"][0]), float(a["segment"][1]), int(a["label_id"]) + 1)
                  for a in ann_db["database"][p]["annotations"]], key=lambda x: x[0])
    mids = (np.arange(T, dtype=np.float64) * 0.5) + 0.5
    out = np.zeros(T, dtype=np.int64)
    j = 0
    for i, m in enumerate(mids):
        while j < len(ivs) and ivs[j][1] <= m:
            j += 1
        if j < len(ivs) and ivs[j][0] <= m < ivs[j][1]:
            out[i] = ivs[j][2]
    return out


def _newest_u_ref(delays):
    T = len(delays); out = np.full(T, -1, np.int64)
    cur = -1
    best_at = np.full(T, -1, np.int64)
    s = np.arange(T, dtype=np.int64); a = s + delays; v = (delays >= 0) & (a < T)
    np.maximum.at(best_at, a[v], s[v])
    for t in range(T):
        if best_at[t] > cur: cur = int(best_at[t])
        out[t] = cur
    return out


def _f1_19(pred, y):
    cm = np.bincount(y * 19 + pred, minlength=361).reshape(19, 19)
    d = np.diag(cm).astype(np.float64); den = (cm.sum(0) + cm.sum(1)).astype(np.float64)
    return float(np.mean(np.where(den > 0, 2.0 * d / np.maximum(den, 1.0), 0.0)))


def validate_bundle(b: dict) -> dict:
    reasons = []
    res = b["res"]; eval_jsons = b["eval_jsons"]; replays = b["replays"]
    ann_db = b["ann_db"]; bidx = b["bidx"]

    lbl_bad = arr_bad = norm_bad = 0
    max_f1_err = max_nll_err = 0.0
    for rot in ROTS:
        ej = eval_jsons[(rot, 42)]
        for p in GROUPS[rot]:
            for arm in ("F", "F_biascal", "G", "H"):
                z = replays[f"{rot}|{p}|{arm}"]
                y = z["y"]; T = len(y)
                if int(np.sum(_load_labels(ann_db, p, T) != y)) > 0:
                    lbl_bad += 1
                u_ref = _newest_u_ref(z["delays"])
                if not np.array_equal(u_ref, z["u_idx"]):
                    arr_bad += 1
                has = z["u_idx"] >= 0
                if np.any(z["u_idx"][has] + z["delays"][z["u_idx"][has]] > np.arange(T)[has]):
                    arr_bad += 1
                lp = z["lp_out"].astype(np.float64)
                lse = float(np.max(np.abs(np.log(np.sum(np.exp(lp - np.max(lp, axis=1, keepdims=True)), axis=1)) + np.max(lp, axis=1))))
                if lse > 1e-4:
                    norm_bad += 1
                f1 = _f1_19(np.argmax(lp, axis=1), y)
                nll = float(-np.mean(lp[np.arange(T), y]))
                prod = ej["metrics"]["fixed4"][p][f"R3_iid_{arm}"]
                max_f1_err = max(max_f1_err, abs(f1 - prod["macro_f1_19"]))
                max_nll_err = max(max_nll_err, abs(nll - prod["nll"]))
    if lbl_bad: reasons.append(f"label_mismatch_{lbl_bad}")
    if arr_bad: reasons.append(f"arrival_causality_mismatch_{arr_bad}")
    if norm_bad: reasons.append(f"unnormalized_logprobs_{norm_bad}")
    if max_f1_err > 1e-4 or max_nll_err > 1e-4:
        reasons.append(f"metric_err_f1={max_f1_err:.2e}_nll={max_nll_err:.2e}")

    # Full 10k bootstrap replay directly from all 20 eval JSONs
    max_boot_err = 0.0; rev_cis = 0
    for ma, mb, nm in (
        ("R1_iid_F", "R0_iid_F", "R1_minus_R0__F"),
        ("R2_iid_F", "R1m_iid_F", "R2_minus_R1m__F"),
        ("R3_iid_F", "R2_iid_F", "R3_minus_R2__F"),
        ("R3_iid_F", "S2B1_F_surv", "R3_F_minus_S2B1_F_surv"),
        ("R3_iid_F_biascal", "R3_iid_F", "R3_F_biascal_minus_R3_F"),
        ("R3_iid_F", "R3_iid_G", "R3_F_minus_R3_G"),
        ("R3_iid_F", "R3_iid_H", "R3_F_minus_R3_H"),
    ):
        for mk in ("macro_f1_19", "nll", "seg_f1_50_nobg", "false_changes_per_1k_stable", "mean_early03_acc"):
            rep = res["contrasts"]["fixed4"][f"{nm}__{mk}"]
            if rep["ci95_low"] > rep["ci95_high"]:
                rev_cis += 1; continue
            pa, pb = defaultdict(list), defaultdict(list)
            for (r, s), ej in eval_jsons.items():
                for p, pd in ej["metrics"]["fixed4"].items():
                    pa[p].append(float(pd[ma][mk])); pb[p].append(float(pd[mb][mk]))
            d = np.asarray([np.mean(pa[p]) - np.mean(pb[p]) for p in ALL_PARTS], np.float64)
            lo, hi = np.percentile(d[bidx].mean(axis=1), [2.5, 97.5], method="linear")
            lo, hi = (float(hi), float(lo)) if lo > hi else (float(lo), float(hi))
            max_boot_err = max(max_boot_err, abs(float(d.mean()) - rep["mean_diff"]), abs(lo - rep["ci95_low"]), abs(hi - rep["ci95_high"]))
            if [int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))] != rep["win_tie_loss"]:
                max_boot_err = max(max_boot_err, 1.0)
    if rev_cis: reasons.append(f"reversed_cis_{rev_cis}")
    if max_boot_err > 1e-9: reasons.append(f"bootstrap_err_{max_boot_err:.3e}")

    return {"passed": len(reasons) == 0, "reasons": reasons,
            "max_f1_err": max_f1_err, "max_nll_err": max_nll_err, "max_boot_err": max_boot_err}


def main():
    ann_db = json.load(open(ANN_PATH))
    res = json.load(open(RES_JSON))
    eval_jsons = {(r, s): json.load(open(os.path.join(EVAL_DIR, f"rot{r}_seed{s}.json"))) for r in ROTS for s in SEEDS}
    replays = {}
    for rot in ROTS:
        for p in GROUPS[rot]:
            for arm in ("F", "F_biascal", "G", "H"):
                z = np.load(os.path.join(REPLAY_DIR, f"rot{rot}_{p}_{arm}.npz"))
                replays[f"{rot}|{p}|{arm}"] = {k: z[k].copy() for k in z.files}
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx = rng.integers(0, 17, size=(10000, 17))
    clean = {"res": res, "eval_jsons": eval_jsons, "replays": replays, "ann_db": ann_db, "bidx": bidx}
    clean_out = validate_bundle(clean)

    muts = {}
    if clean_out["passed"]:
        def run_mut(name, fn):
            mb = {
                "res": copy.deepcopy(res),
                "eval_jsons": copy.deepcopy(eval_jsons),
                "replays": {k: {kk: vv.copy() for kk, vv in d.items()} for k, d in replays.items()},
                "ann_db": ann_db, "bidx": bidx,
            }
            fn(mb)
            o = validate_bundle(mb)
            muts[name] = {"rejected": not o["passed"], "reasons": o["reasons"]}

        run_mut("altered_prediction", lambda b: b["replays"]["0|sbj_1|F"]["lp_out"].__setitem__((0, 5), 5.0))
        run_mut("altered_label", lambda b: b["replays"]["0|sbj_1|F"]["y"].__setitem__(0, (int(b["replays"]["0|sbj_1|F"]["y"][0]) + 1) % 19))
        run_mut("future_u_idx", lambda b: b["replays"]["0|sbj_1|F"]["u_idx"].__setitem__(10, 50))
        run_mut("altered_prod_metric", lambda b: b["eval_jsons"][(0, 42)]["metrics"]["fixed4"]["sbj_1"]["R3_iid_F"].__setitem__("macro_f1_19", 0.999))
        def _mci(b):
            c = b["res"]["contrasts"]["fixed4"]["R3_F_minus_S2B1_F_surv__macro_f1_19"]
            c["ci95_low"], c["ci95_high"] = c["ci95_high"], c["ci95_low"]
        run_mut("reversed_ci", _mci)
        def _mbt(b):
            b["res"]["contrasts"]["fixed4"]["R1_minus_R0__F__macro_f1_19"]["mean_diff"] += 0.05
        run_mut("altered_bootstrap", _mbt)

    all_passed = clean_out["passed"] and len(muts) == 6 and all(v["rejected"] for v in muts.values())
    rec = {"schema": "pbs2d0r-verify-receipt-v1", "zero_production_imports": True,
           "all_passed": all_passed, "clean_validation": clean_out, "mutations": muts}
    with open(OUT_JSON, "w") as f:
        json.dump(rec, f, indent=2)
    print(f"[PB-S2D0-R VERIFY] all_passed={all_passed} clean={clean_out} muts_rejected={sum(v['rejected'] for v in muts.values())}/{len(muts)}")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()

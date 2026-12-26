#!/usr/bin/env python3
"""ICME-R15B-V Task 2: Independent production verification against ACTUAL saved
alpha_records (NOT setting alpha_prod=alpha_ref!) plus full independent replay
of participant aggregation, preferences, metric disagreements, and usefulness counts.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R10_DIR = WT / "pilot/transfer/icme_r10"
R15B_DIR = WT / "pilot/transfer/icme_r15b"
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
PRIV_R15B = WT.parent / "runs/icme-r15b-internal"

for d in (R10_DIR,):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402

ALPHA_GRID = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
ALPHA_GRID_HIST = ALPHA_GRID[:11]
LABELS = ("N3", "N6", "N9")
ARMS = ("A", "H", "C_rho0.01", "fixed_norm100", "CV_1SE")
REPS_6 = ("C1", "C2", "F1", "F2", "R1", "R2")


def _sk_fit_predict(X_tr, Y_tr, X_ev, alpha_norm):
    # Source: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
    # Source: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
    sc = StandardScaler(with_mean=True, with_std=True)
    Z_tr = sc.fit_transform(X_tr)
    Z_ev = sc.transform(X_ev)
    n_tr = float(X_tr.shape[0])
    reg = Ridge(alpha=float(alpha_norm) * n_tr, fit_intercept=True, solver="svd")
    reg.fit(Z_tr, Y_tr)
    return reg.predict(Z_ev)


def _sk_fixed_df(X_tr, rho=0.01):
    sc = StandardScaler(with_mean=True, with_std=True)
    Z_tr = sc.fit_transform(X_tr)
    Zc = Z_tr - Z_tr.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Zc, compute_uv=False)
    s2 = sv * sv
    target = float(rho) * float(X_tr.shape[0])
    lo, hi = 0.0, 1.0
    while float(np.sum(s2 / (s2 + hi))) > target:
        hi *= 4.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if float(np.sum(s2 / (s2 + mid))) > target:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi)) / float(X_tr.shape[0])


def main() -> int:
    t0 = time.time()
    manifest = json.loads((R15B_DIR / "r15b_coverage_manifest.json").read_text(encoding="utf-8"))
    planned = manifest["planned_cases"]

    npz_p = PRIV_R15B / "participant_metrics_r15b.npz"
    with np.load(npz_p, allow_pickle=True) as z:
        reps14 = [str(x) for x in z["reps"].tolist()]
        arms = [str(x) for x in z["arms"].tolist()]
        labels = [str(x) for x in z["labels"].tolist()]
        metrics = [str(x) for x in z["metrics"].tolist()]
        pm14 = np.asarray(z["participant_metrics"], dtype=np.float64)
        alpha_records = np.asarray(z["alpha_records"], dtype=np.float64)

    meta = c10.load_r9b_metadata()
    plan = rl.build_allocation_plan(meta)
    targets = rl.load_targets(meta)
    pids_sorted = sorted(meta["alias_by_pid"])
    pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    Y_all = np.stack([targets[p] for p in pids_sorted], axis=0).astype(np.float64)

    # Exact allocation-index -> (label, slot_within_label) mapping matching r15b_engine.py
    lab_ctr = {l: 0 for l in LABELS}
    ai_to_slot = {}
    for ai, a in enumerate(plan["allocations"]):
        lab = f"N{int(a['n_participants'])}"
        ai_to_slot[ai] = (lab, lab_ctr[lab])
        lab_ctr[lab] += 1

    feat_cache = {}
    results = []
    n_fail = 0
    for case in planned:
        cid, rep, ai, exp_lab, arm = case["id"], case["rep"], int(case["alloc_index"]), case["expected_label"], case["arm"]
        lab, slot = ai_to_slot[ai]
        assert lab == exp_lab
        a = plan["allocations"][ai]
        if rep not in feat_cache:
            fd = rl.load_features(R10_PRIV, meta, rep)
            feat_cache[rep] = np.stack([np.asarray(fd[p], dtype=np.float64) for p in pids_sorted], axis=0)
        F = feat_cache[rep]
        pids = sorted(a["pids"])
        slot_pi = [pid_to_idx[p] for p in pids]
        offs = [int(a["segments"][p]["offset_in_support"]) for p in pids]
        lens = [int(a["segments"][p]["length"]) for p in pids]
        seg_starts = np.concatenate([[0], np.cumsum(lens)])[:-1]
        X_tr = np.concatenate([F[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
        Y_tr = np.concatenate([Y_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)

        # Independent sklearn CV selection / fixed_df / fixed100
        if arm in ("A", "H", "CV_1SE"):
            folds_raw = rl.inner_folds_for_universe(int(a["universe"]), pids)
            scores = np.zeros((3, len(ALPHA_GRID)), dtype=np.float64)
            for fi, f in enumerate(folds_raw):
                fr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["fit_slots"])])
                vr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["validation_slots"])])
                var_in = Y_tr[fr].var(axis=0, ddof=0)
                for g_i, anorm in enumerate(ALPHA_GRID):
                    pv = _sk_fit_predict(X_tr[fr], Y_tr[fr], X_tr[vr], anorm)
                    scores[fi, g_i] = float(np.mean(np.mean((Y_tr[vr] - pv) ** 2, axis=0) / var_in))
            curve = scores.mean(axis=0)
            if arm == "A":
                alpha_indep = float(ALPHA_GRID[int(np.argmin(curve))])
            elif arm == "H":
                alpha_indep = float(ALPHA_GRID[int(np.argmin(curve[:len(ALPHA_GRID_HIST)]))])
            else:
                b = int(np.argmin(curve))
                se = float(np.std(scores[:, b], ddof=1) / math.sqrt(3.0))
                alpha_indep = float(ALPHA_GRID[int(np.where(curve <= curve[b] + se)[0].max())])
        elif arm == "C_rho0.01":
            alpha_indep = _sk_fixed_df(X_tr, 0.01)
        else:
            alpha_indep = 100.0

        # COMPARE DIRECTLY AGAINST ACTUAL SAVED PRODUCTION alpha_records!
        saved_alpha = float(alpha_records[reps14.index(rep), arms.index(arm), labels.index(lab), slot])
        adiff = abs(saved_alpha - alpha_indep)
        arel = adiff / max(abs(alpha_indep), 1.0)
        ok = arel <= 1e-10
        if not ok:
            n_fail += 1
        results.append({
            "id": cid, "rep": rep, "alloc_index": ai, "label": lab, "slot": slot, "arm": arm,
            "alpha_indep_sklearn": alpha_indep, "alpha_saved_production": saved_alpha,
            "abs_diff": adiff, "rel_diff": arel, "status": "PASS" if ok else "FAIL",
        })
        print(f"[r15bv-alpha] {cid}: {'PASS' if ok else 'FAIL'} indep={alpha_indep:.6g} saved={saved_alpha:.6g} rel={arel:.2e}", flush=True)

    # Independent aggregate replay from pm14 (verify F1 prefs A=N9, C=N3, CV1SE=N6 + metric disag + pos zero/R2 counts)
    mi = {k: i for i, k in enumerate(metrics)}
    pm6 = np.empty((6, 5, 3, 13, len(metrics)), dtype=np.float64)
    for ri, rep in enumerate(("C1", "C2", "F1", "F2")):
        pm6[ri] = pm14[reps14.index(rep)]
    pm6[4] = pm14[[i for i, r in enumerate(reps14) if r.startswith("R1_")]].mean(axis=0)
    pm6[5] = pm14[[i for i, r in enumerate(reps14) if r.startswith("R2_")]].mean(axis=0)

    def _pref(ri, ai, key, is_min=True):
        ms = {l: float(pm6[ri, ai, li, :, mi[key]].mean()) for li, l in enumerate(labels)}
        return min(labels, key=lambda l: (ms[l], l)) if is_min else max(labels, key=lambda l: (ms[l], l))

    f1_prefs = {arm: _pref(2, arms.index(arm), "nmse", True) for arm in ("A", "C_rho0.01", "CV_1SE")}
    f1_prefs_ok = (f1_prefs == {"A": "N9", "C_rho0.01": "N3", "CV_1SE": "N6"})

    # Metric disagreements (orig mode, 30 cells)
    agree3 = sum(
        1 for ri in range(6) for ai in range(5)
        if _pref(ri, ai, "nmse", True) == _pref(ri, ai, "pearson_r", False) == _pref(ri, ai, "r2_eval", False)
    )
    dis_nr = sum(1 for ri in range(6) for ai in range(5) if _pref(ri, ai, "nmse", True) != _pref(ri, ai, "pearson_r", False))
    dis_nr2 = sum(1 for ri in range(6) for ai in range(5) if _pref(ri, ai, "nmse", True) != _pref(ri, ai, "r2_eval", False))

    # Positive zero-baseline improvement and positive R2 point-mean counts (of 90 cells per mode)
    pos_counts = {}
    for mode, (k_iz, k_r2) in (
        ("orig", ("improvement_zero", "r2_eval")),
        ("offset", ("improvement_zero_offset", "r2_eval_offset")),
        ("pc", ("improvement_zero_pc", "r2_eval_pc")),
    ):
        pos_counts[mode] = {
            "impr_zero_gt_0": sum(1 for ri in range(6) for ai in range(5) for li in range(3) if pm6[ri, ai, li, :, mi[k_iz]].mean() > 0),
            "r2_gt_0": sum(1 for ri in range(6) for ai in range(5) for li in range(3) if pm6[ri, ai, li, :, mi[k_r2]].mean() > 0),
        }

    ok_all = (n_fail == 0 and f1_prefs_ok and len(results) == len(planned))
    out = {
        "schema": "icme-r15b-v-independent-verify-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "status": "PASS" if ok_all else "FAIL",
        "alpha_records_verification": {
            "planned": len(planned), "compared": len(results), "failed": n_fail,
            "max_rel_diff": max(r["rel_diff"] for r in results),
            "cases": results,
        },
        "independent_aggregate_replay": {
            "F1_orig_prefs": f1_prefs,
            "F1_orig_prefs_exact_match": f1_prefs_ok,
            "metric_sensitivity_orig_30_cells": {"all_three_agree": agree3, "nmse_vs_r_disagree": dis_nr, "nmse_vs_r2_disagree": dis_nr2},
            "positive_point_mean_counts_of_90": pos_counts,
        },
    }
    (HERE / "R15BV_VERIFICATION_RECEIPT.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r15bv-verify] {out['status']} alpha_compared={len(results)}/{len(planned)} fail={n_fail} "
          f"F1_prefs={f1_prefs} pos_counts={pos_counts}")
    return 0 if ok_all else 2


if __name__ == "__main__":
    raise SystemExit(main())

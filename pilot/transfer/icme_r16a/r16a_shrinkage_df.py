#!/usr/bin/env python3
"""ICME-R16A Task 2: Complete shrinkage, upper-grid saturation, effective df,
temporal prediction variance ratio, allocation-specific intercept equality,
common-baseline cancellation, and F1 G_excess / N6-vs-N3 uncertainty.

Reuses authorized read-only ds007216 feature caches and saved R15B
participant_metrics_r15b.npz (alpha_records + participant_metrics).
Validates representative effective-df calculations against an independent
direct linear-algebra trace(X (X^T X + n*alpha*I)^{-1} X^T) implementation
(dual/primal identity depending on p vs n).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import csv
import itertools
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R10_DIR = WT / "pilot/transfer/icme_r10"
R12H_DIR = WT / "pilot/transfer/icme_r12h"
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
PRIV_R15B = WT.parent / "runs/icme-r15b-internal"

for d in (R10_DIR, R12H_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402
import r12h_engine as eng  # noqa: E402

ARMS = ("A", "H", "C_rho0.01", "fixed_norm100", "CV_1SE")
LABELS = ("N3", "N6", "N9")
REPS_6 = ("C1", "C2", "F1", "F2", "R1", "R2")


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _paired_stats(x: np.ndarray, signs: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    se = sd / math.sqrt(float(n))
    if se <= 0.0:
        return {"mean": mu, "se": 0.0, "ci_low": mu, "ci_high": mu, "p_t": 1.0 if mu == 0.0 else 0.0, "p_sf": 1.0 if mu == 0.0 else 0.0}
    tc = float(stats.t.ppf(0.975, df=n - 1))
    p_t = float(stats.ttest_rel(x, np.zeros_like(x)).pvalue)
    obs = abs(mu)
    p_sf = float(np.mean(np.abs((signs @ x) / float(n)) >= obs - 1e-15))
    return {"mean": mu, "se": se, "ci_low": mu - tc * se, "ci_high": mu + tc * se, "p_t": p_t, "p_sf": p_sf}


def _independent_df_direct_linalg(X_raw: np.ndarray, alpha_norm: float) -> float:
    """Independent df = trace(X_s (X_s^T X_s + n*alpha*I)^{-1} X_s^T) using
    StandardScaler-equivalent centering/scaling and explicit linear solve."""
    X = np.asarray(X_raw, dtype=np.float64)
    n, p = X.shape
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, ddof=0, keepdims=True)
    keep = sd.ravel() > 0.0
    Xs = (X[:, keep] - mu[:, keep]) / sd[:, keep]
    lam = float(alpha_norm) * float(n)
    if n <= p:
        # Dual identity: tr(Xs (Xs^T Xs + lam I)^{-1} Xs^T) = tr(K (K + lam I)^{-1}), K = Xs Xs^T
        K = Xs @ Xs.T
        M = np.linalg.solve(K + lam * np.eye(n, dtype=np.float64), K)
        return float(np.trace(M))
    G = Xs.T @ Xs
    M = np.linalg.solve(G + lam * np.eye(Xs.shape[1], dtype=np.float64), G)
    return float(np.trace(M))


def main() -> int:
    t0 = time.time()
    with np.load(PRIV_R15B / "participant_metrics_r15b.npz", allow_pickle=True) as z:
        reps14 = [str(x) for x in z["reps"].tolist()]
        arms = [str(x) for x in z["arms"].tolist()]
        labels = [str(x) for x in z["labels"].tolist()]
        metrics = [str(x) for x in z["metrics"].tolist()]
        pm14 = np.asarray(z["participant_metrics"], dtype=np.float64)
        alpha_rec = np.asarray(z["alpha_records"], dtype=np.float64)

    mi = {k: i for i, k in enumerate(metrics)}
    nR, nA, nL = len(reps14), len(arms), len(labels)
    nP = pm14.shape[3]
    assert nR == 14 and nA == 5 and nL == 3 and nP == 13

    # 1. Load metadata, targets (for temporal target variance), and allocation plan
    meta = c10.load_r9b_metadata()
    plan = rl.build_allocation_plan(meta)
    targets = rl.load_targets(meta)
    eval_pids = sorted(meta["eval_pids"])
    pids_sorted = sorted(meta["alias_by_pid"])
    pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    eval_idx = np.asarray([pid_to_idx[p] for p in eval_pids], dtype=np.int64)
    Y_ev = np.stack([targets[p] for p in eval_pids], axis=0).astype(np.float64)  # (13,120,64)
    # Temporal target variance per participant (mean over 64 ROIs of ddof=0 time variance)
    temp_target_var_p = np.mean(np.var(Y_ev, axis=1, ddof=0), axis=1)  # (13,)
    temp_target_var_mean = float(np.mean(temp_target_var_p))

    allocs = []
    lab_counter = {l: 0 for l in LABELS}
    for a in plan["allocations"]:
        pids = sorted(a["pids"])
        slot_pi = np.asarray([pid_to_idx[p] for p in pids], dtype=np.int64)
        offs = np.asarray([int(a["segments"][p]["offset_in_support"]) for p in pids], dtype=np.int64)
        lens = np.asarray([int(a["segments"][p]["length"]) for p in pids], dtype=np.int64)
        lab = f"N{int(a['n_participants'])}"
        li = LABELS.index(lab)
        li_c = lab_counter[lab]
        lab_counter[lab] += 1
        allocs.append({"lab": lab, "li": li, "li_c": li_c, "slot_pi": slot_pi, "offs": offs, "lens": lens})

    # 2. Compute exact effective df = sum(s^2 / (s^2 + n*alpha_norm)) for ALL 14 reps x 360 allocs x 5 arms (25,200 entries)
    #    and validate 18 representative cases against independent direct linear-algebra solve.
    df_all = np.zeros((nR, nA, nL, 120), dtype=np.float64)
    indep_checks = []
    max_df_rel_err = 0.0

    rep_df_targets = {("C1", 0), ("F1", 0), ("F1", 1), ("F1", 2), ("R1_seed11", 0), ("R2_seed11", 0)}
    for ri, rep in enumerate(reps14):
        fdict = rl.load_features(R10_PRIV, meta, rep)
        F_all = np.stack([np.asarray(fdict[p], dtype=np.float64) for p in pids_sorted], axis=0)
        for al in allocs:
            li, li_c = al["li"], al["li_c"]
            X_tr = np.concatenate([
                F_all[int(al["slot_pi"][s]), int(al["offs"][s]):int(al["offs"][s]) + int(al["lens"][s]), :]
                for s in range(len(al["slot_pi"]))
            ], axis=0)
            n_tr = float(X_tr.shape[0])
            st = eng.design_svd(X_tr)
            s2 = np.asarray(st["singular_values"], dtype=np.float64) ** 2
            for ai_arm in range(nA):
                anorm = float(alpha_rec[ri, ai_arm, li, li_c])
                df_svd = float(np.sum(s2 / (s2 + n_tr * anorm)))
                df_all[ri, ai_arm, li, li_c] = df_svd
                # Independent direct linear-algebra check on deterministic representative slices
                if (rep, li_c) in rep_df_targets and ai_arm in (0, 2, 4):
                    df_lin = _independent_df_direct_linalg(X_tr, anorm)
                    rel_err = abs(df_svd - df_lin) / max(abs(df_lin), 1e-12)
                    max_df_rel_err = max(max_df_rel_err, rel_err)
                    indep_checks.append({
                        "rep": rep, "arm": arms[ai_arm], "label": al["lab"], "alloc_slot": li_c,
                        "alpha_norm": anorm, "df_svd": df_svd, "df_direct_linalg": df_lin,
                        "abs_diff": abs(df_svd - df_lin), "rel_diff": rel_err,
                        "pass": bool(rel_err <= 1e-11),
                    })

    # 3. Emit complete 14-rep x 5-arm x 3-label (210-row) penalty + df + variance-ratio table
    rows_210 = []
    for ri, rep in enumerate(reps14):
        for ai, arm in enumerate(arms):
            for li, lab in enumerate(labels):
                av = alpha_rec[ri, ai, li, :]
                dv = df_all[ri, ai, li, :]
                tpv_p = pm14[ri, ai, li, :, mi["temp_pred_var"]]
                ratio_p = tpv_p / temp_target_var_p
                rows_210.append({
                    "rep": rep, "arm": arm, "allocation": lab, "n_allocs": int(av.size),
                    "alpha_min": float(av.min()), "alpha_q25": float(np.percentile(av, 25)),
                    "alpha_median": float(np.median(av)), "alpha_q75": float(np.percentile(av, 75)),
                    "alpha_max": float(av.max()),
                    "frac_eq_1e5": float(np.mean(av >= 99999.0)),
                    "frac_ge_1e4": float(np.mean(av >= 9999.0)),
                    "df_mean": float(dv.mean()), "df_median": float(np.median(dv)),
                    "df_min": float(dv.min()), "df_max": float(dv.max()),
                    "temp_pred_var_mean": float(tpv_p.mean()),
                    "temp_target_var_mean": temp_target_var_mean,
                    "ratio_mean_over_mean": float(tpv_p.mean() / temp_target_var_mean),
                    "ratio_participant_mean": float(ratio_p.mean()),
                    "ratio_participant_median": float(np.median(ratio_p)),
                })
    _write_csv(HERE / "R16A_PENALTY_AND_DF_BY_REP14.csv", rows_210)

    # 4. Participant-level allocation-specific intercept equality across all 5 readouts and 6 aggregated reps
    pm6 = np.empty((6, nA, nL, nP, len(metrics)), dtype=np.float64)
    for ri, rep in enumerate(("C1", "C2", "F1", "F2")):
        pm6[ri] = pm14[reps14.index(rep)]
    pm6[4] = pm14[[i for i, r in enumerate(reps14) if r.startswith("R1_")]].mean(axis=0)
    pm6[5] = pm14[[i for i, r in enumerate(reps14) if r.startswith("R2_")]].mean(axis=0)

    tm_ref = pm6[0, 0, :, :, mi["trainmean_nmse"]]  # (3,13)
    max_tm_eq_diff = float(np.max(np.abs(pm6[:, :, :, :, mi["trainmean_nmse"]] - tm_ref[None, None, :, :])))

    # Common-baseline cancellation for EVERY unordered readout pair (10 pairs x 6 reps = 60 checks)
    max_cancel_diff = 0.0
    n_cancel_checks = 0
    for ri in range(6):
        for i in range(nA):
            for j in range(i + 1, nA):
                g_tm_i = pm6[ri, i, 0, :, mi["trainmean_nmse"]] - pm6[ri, i, 2, :, mi["trainmean_nmse"]]
                g_tm_j = pm6[ri, j, 0, :, mi["trainmean_nmse"]] - pm6[ri, j, 2, :, mi["trainmean_nmse"]]
                max_cancel_diff = max(max_cancel_diff, float(np.max(np.abs(g_tm_i - g_tm_j))))
                n_cancel_checks += 1

    # 5. F1 G_excess and all 3 pairwise allocation contrasts (N3-N6, N6-N9, N3-N9) + alloc_trainmean
    signs_all = np.asarray(list(itertools.product([-1.0, 1.0], repeat=nP)), dtype=np.float64)
    f1_contrasts = []
    ri_f1 = 2
    tm3, tm6, tm9 = [pm6[ri_f1, 0, li, :, mi["trainmean_nmse"]] for li in range(3)]
    for label_name, arr3, arr6, arr9 in [
        ("alloc_trainmean", tm3, tm6, tm9),
        ("A", pm6[ri_f1, 0, 0, :, mi["nmse"]], pm6[ri_f1, 0, 1, :, mi["nmse"]], pm6[ri_f1, 0, 2, :, mi["nmse"]]),
        ("C_rho0.01", pm6[ri_f1, 2, 0, :, mi["nmse"]], pm6[ri_f1, 2, 1, :, mi["nmse"]], pm6[ri_f1, 2, 2, :, mi["nmse"]]),
        ("CV_1SE", pm6[ri_f1, 4, 0, :, mi["nmse"]], pm6[ri_f1, 4, 1, :, mi["nmse"]], pm6[ri_f1, 4, 2, :, mi["nmse"]]),
    ]:
        for ctype, v3, v6, v9 in [
            ("absolute", arr3, arr6, arr9),
            ("excess_over_alloc_tm", arr3 - tm3, arr6 - tm6, arr9 - tm9),
        ]:
            if label_name == "alloc_trainmean" and ctype == "excess_over_alloc_tm":
                continue
            for cname, diff in [("N3-N9", v3 - v9), ("N3-N6", v3 - v6), ("N6-N9", v6 - v9), ("N6-N3", v6 - v3)]:
                st_c = _paired_stats(diff, signs_all)
                f1_contrasts.append({
                    "readout": label_name, "objective": ctype, "contrast": cname,
                    "mean": st_c["mean"], "se": st_c["se"],
                    "ci_low": st_c["ci_low"], "ci_high": st_c["ci_high"],
                    "p_t": st_c["p_t"], "p_signflip": st_c["p_sf"],
                })
    _write_csv(HERE / "R16A_F1_EXCESS_AND_PAIRWISE_CONTRASTS.csv", f1_contrasts)

    # Check CV_1SE upper-grid saturation across ALL 14 reps
    cv_rows = [r for r in rows_210 if r["arm"] == "CV_1SE"]
    cv_min_frac_1e5 = min(r["frac_eq_1e5"] for r in cv_rows)
    cv_max_df = max(r["df_max"] for r in cv_rows)
    cv_mean_df_f1 = {
        lab: float(np.mean(df_all[reps14.index("F1"), arms.index("CV_1SE"), labels.index(lab), :]))
        for lab in labels
    }

    summary = {
        "schema": "icme-r16a-shrinkage-df-summary-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "n_total_alpha_and_df_entries": int(df_all.size),
        "n_indep_df_linalg_checks": len(indep_checks),
        "n_indep_df_linalg_passed": sum(1 for c in indep_checks if c["pass"]),
        "max_df_linalg_rel_err": max_df_rel_err,
        "intercept_equality_max_abs_diff": max_tm_eq_diff,
        "common_baseline_cancel_checks": n_cancel_checks,
        "common_baseline_cancel_max_abs_diff": max_cancel_diff,
        "cv1se_min_frac_eq_1e5_across_all_14reps_3labels": cv_min_frac_1e5,
        "cv1se_max_df_across_all_14reps_3labels": cv_max_df,
        "cv1se_F1_mean_df": cv_mean_df_f1,
        "f1_A_mean_df": {
            lab: float(np.mean(df_all[reps14.index("F1"), arms.index("A"), labels.index(lab), :]))
            for lab in labels
        },
        "f1_C_mean_df": {
            lab: float(np.mean(df_all[reps14.index("F1"), arms.index("C_rho0.01"), labels.index(lab), :]))
            for lab in labels
        },
        "indep_df_checks": indep_checks,
        "status": "PASS" if (all(c["pass"] for c in indep_checks) and max_tm_eq_diff <= 1e-12 and max_cancel_diff <= 1e-12) else "FAIL",
    }
    (HERE / "R16A_SHRINKAGE_DF_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r16a-shrinkage] {summary['status']} wall={summary['wall_s']:.1f}s | entries={summary['n_total_alpha_and_df_entries']} "
          f"indep_df={summary['n_indep_df_linalg_passed']}/{summary['n_indep_df_linalg_checks']} max_rel={max_df_rel_err:.2e}")
    print(f"  intercept_eq={max_tm_eq_diff:.2e} | cancel({n_cancel_checks})={max_cancel_diff:.2e} | "
          f"CV1SE min_frac_1e5={cv_min_frac_1e5:.4f} max_df={cv_max_df:.6f}")
    print(f"  F1 mean df: A={summary['f1_A_mean_df']} | C={summary['f1_C_mean_df']} | CV1SE={summary['cv1se_F1_mean_df']}")
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

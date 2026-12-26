#!/usr/bin/env python3
"""ICME-R18X Experiment 3: Leakage-Free Top-k Predictable ROI Subset Check.

Strict leakage-free selection:
  For each training universe u and representation (F1, C1, F2, C2) on ds007216
  B360 (historical design + 3-seed joint_historical), rank the 64 DiFuMo ROIs
  strictly by INNER-CV TRAINING-FOLD performance:
    (a) mean inner-CV NMSE improvement over zero (zero_mse - val_mse) / V_u
    (b) mean inner-CV temporal Pearson r
  ZERO evaluation-participant targets ever enter ROI ranking or selection.

Evaluates training-selected top-7 (NeuroBOLT-scale) and top-16 ROIs on the
untouched n=13 evaluation participants under global A, C_df, CV_1SE, and A_ROI.
Saves R18X_TOPK_ROI_USEFULNESS.csv and R18X_TOPK_LEAKAGE_AUDIT.json.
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
AUDIT_DIR = WT / "pilot/transfer/icme_r16c_audit"
R10_DIR = WT / "pilot/transfer/icme_r10"
R12H_DIR = WT / "pilot/transfer/icme_r12h"
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
R16CR_PRIV = WT.parent / "runs/icme-r16cr-internal"

for d in (str(AUDIT_DIR), str(R10_DIR), str(R12H_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402
import r16c_hardened as h  # noqa: E402
import r12h_common as rc  # noqa: E402

ALPHA_GRID = np.asarray(rc.ALPHA_GRID, dtype=np.float64)
N_ALPHA = ALPHA_GRID.size
LABELS = ("N3", "N6", "N9")
N_ROI = 64
T_FRAMES = 120
TOP_KS = (7, 16)
MASTER_SEEDS = (42, 1024, 3407)
REPS = ("F1", "C1", "F2", "C2")
ARMS = ("A", "C_df", "CV_1SE", "A_ROI")


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _exact_signflip_p(x: np.ndarray, signs: np.ndarray) -> float:
    obs = abs(float(np.mean(x)))
    if obs == 0.0:
        return 1.0
    means = np.abs((signs @ x) / float(x.shape[0]))
    return float(np.mean(means >= obs - 1e-15))


def _paired_ci_lo(x: np.ndarray) -> float:
    n = int(x.shape[0])
    mu = float(np.mean(x))
    se = float(np.std(x, ddof=1)) / math.sqrt(float(n))
    tcrit = float(stats.t.ppf(0.975, df=n - 1))
    return mu - tcrit * se


def _inner_cv_scores(X_tr: np.ndarray, Y_tr: np.ndarray, V: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """Compute inner-CV MSE and Pearson r strictly on training-fold participants."""
    n_f = len(folds)
    fold_mse = np.zeros((n_f, N_ALPHA, N_ROI), dtype=np.float64)
    fold_r = np.zeros((n_f, N_ALPHA, N_ROI), dtype=np.float64)
    fold_zero = np.zeros((n_f, N_ROI), dtype=np.float64)
    for fi, (fr, vr) in enumerate(folds):
        st_f = h.design_svd(X_tr[fr])
        Q_v = h.eval_Q(st_f, X_tr[vr])
        s_f = st_f["singular_values"]
        U_f = st_f["U"]
        n_fit = float(st_f["n_train"])
        y_fit = Y_tr[fr]
        y_mu = y_fit.mean(axis=0, keepdims=True)
        Uy = U_f.T @ (y_fit - y_mu)
        y_val = Y_tr[vr]
        y_val_d = y_val - y_mu
        y_val_c = y_val - y_val.mean(axis=0, keepdims=True)
        sy = np.sqrt(np.maximum((y_val_c * y_val_c).mean(axis=0), 0.0))
        fold_zero[fi] = (y_val ** 2).mean(axis=0)
        pos = s_f > 0.0
        for ai, anorm in enumerate(ALPHA_GRID):
            fac = np.zeros_like(s_f)
            fac[pos] = s_f[pos] / (s_f[pos] ** 2 + anorm * n_fit)
            pv = (Q_v * fac[None, :]) @ Uy
            fold_mse[fi, ai] = ((y_val_d - pv) ** 2).mean(axis=0)
            pv_c = pv - pv.mean(axis=0, keepdims=True)
            sp = np.sqrt(np.maximum((pv_c * pv_c).mean(axis=0), 0.0))
            den = sp * sy
            fold_r[fi, ai] = np.where(den > 1e-24, (pv_c * y_val_c).mean(axis=0) / np.where(den > 1e-24, den, 1.0), 0.0)

    mean_mse_r = fold_mse.mean(axis=0)  # (13, 64)
    se_mse_r = fold_mse.std(axis=0, ddof=1) / math.sqrt(float(n_f))
    mean_r_r = fold_r.mean(axis=0)
    mean_zero_r = fold_zero.mean(axis=0)

    # Global inner-CV (normalized by V)
    fold_nmse_g = (fold_mse / V[None, None, :]).mean(axis=2)  # (3,13)
    mean_g = fold_nmse_g.mean(axis=0)
    se_g = fold_nmse_g.std(axis=0, ddof=1) / math.sqrt(float(n_f))
    idx_a_g = int(np.argmin(mean_g))
    th_g = mean_g[idx_a_g] + se_g[idx_a_g]
    ok_g = mean_g <= (th_g + 1e-15)
    idx_1se_g = int(N_ALPHA - 1 - np.argmax(ok_g[::-1]))

    # Per-ROI Adaptive
    idx_a_r = np.argmin(mean_mse_r, axis=0)
    # Per-ROI training-fold score for ranking (using global A alpha_idx for A/C/CV1SE ranking!)
    impr_zero_r = (mean_zero_r - mean_mse_r[idx_a_g]) / V
    r_score_r = mean_r_r[idx_a_g]
    return {
        "alpha_A": float(ALPHA_GRID[idx_a_g]),
        "alpha_1se": float(ALPHA_GRID[idx_1se_g]),
        "alphas_A_roi": ALPHA_GRID[idx_a_r],
        "impr_zero_r": impr_zero_r,
        "r_score_r": r_score_r,
    }


def _predict_per_roi(Q_ev: np.ndarray, s_out: np.ndarray, Uy: np.ndarray, yb: np.ndarray, n_tr: float, alphas_r: np.ndarray) -> np.ndarray:
    pos = s_out > 0.0
    out = np.empty((Q_ev.shape[0], N_ROI), dtype=np.float64)
    for a_val in np.unique(alphas_r):
        cols = np.where(alphas_r == a_val)[0]
        fac = np.zeros_like(s_out)
        fac[pos] = s_out[pos] / (s_out[pos] ** 2 + float(a_val) * n_tr)
        out[:, cols] = (Q_ev * fac[None, :]) @ Uy[:, cols] + yb[:, cols]
    return out


def main() -> int:
    t0 = time.time()
    meta = c10.load_r9b_metadata()
    targets = rl.load_targets(meta)
    pids_sorted = sorted(meta["alias_by_pid"])
    pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    eval_pids_set = set(meta["eval_pids"])
    eval_pids = sorted(eval_pids_set)
    eval_idx = np.asarray([pid_to_idx[p] for p in eval_pids], dtype=np.int64)
    nP = len(eval_pids)
    signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=nP)), dtype=np.float64)

    Y_all = np.stack([targets[p] for p in pids_sorted], axis=0).astype(np.float64)
    Y_ev = Y_all[eval_idx]
    Y1 = Y_ev.mean(axis=1)
    Y2 = (Y_ev * Y_ev).mean(axis=1)
    Y_c = Y_ev - Y1[:, None, :]
    varY = np.maximum(Y2 - Y1 * Y1, 0.0)
    varY_safe = np.where(varY <= 1e-24, 1.0, varY)
    V_by_u = {
        int(ud["universe"]): rl.common_reference_variance(targets, sorted(ud["point_to_participant"].values()))
        for ud in meta["b360"]["universes"]
    }
    plan_hist = rl.build_allocation_plan(meta)["allocations"]
    designs = [("historical_20261222", None)] + [(f"joint_historical_s{s}", s) for s in MASTER_SEEDS]

    n_train_alloc_checked = 0
    leakage_violations = 0
    out_rows: list[dict[str, Any]] = []

    for rep in REPS:
        F_all = np.stack([np.asarray(rl.load_features(R10_PRIV, meta, rep)[p], dtype=np.float64) for p in pids_sorted], axis=0)
        F_ev = F_all[eval_idx].reshape(nP * T_FRAMES, -1)

        for dname, seed in designs:
            allocs = plan_hist if seed is None else json.loads((R16CR_PRIV / f"faithful_manifest_seed{seed}_private.json").read_text(encoding="utf-8"))
            # Pass 1: inner-CV ROI ranking STRICTLY using training participants (per universe u)
            impr_u = np.zeros((10, N_ROI), dtype=np.float64)
            r_u = np.zeros((10, N_ROI), dtype=np.float64)
            u_cnt = np.zeros(10, dtype=np.int64)
            cached_cv = []
            for a in allocs:
                u = int(a["universe"])
                pids = sorted(a["pids"])
                # STRICT LEAKAGE CHECK: no eval pid may enter training / ROI selection
                n_train_alloc_checked += 1
                if any(p in eval_pids_set for p in pids):
                    leakage_violations += 1
                    raise RuntimeError("LEAKAGE DETECTED: eval pid in training allocation!")
                slot_pi = [pid_to_idx[p] for p in pids]
                offs = [int(a["segments"][p]["offset_in_support"]) for p in pids]
                lens = [int(a["segments"][p]["length"]) for p in pids]
                seg_starts = np.concatenate([[0], np.cumsum(lens)])[:-1]
                X_tr = np.concatenate([F_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
                Y_tr = np.concatenate([Y_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
                folds_raw = h.inner_folds_seeded(pids, universe=u, master_seed=seed)
                folds = []
                for f in folds_raw:
                    fr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["fit_slots"])])
                    vr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["validation_slots"])])
                    folds.append((fr, vr))
                cv = _inner_cv_scores(X_tr, Y_tr, V_by_u[u], folds)
                impr_u[u] += cv["impr_zero_r"]
                r_u[u] += cv["r_score_r"]
                u_cnt[u] += 1
                cached_cv.append((a, X_tr, Y_tr, cv))

            impr_u /= u_cnt[:, None]
            r_u /= u_cnt[:, None]
            # Top-k ROI index sets strictly per universe u
            roi_sets: dict[tuple[str, int], list[np.ndarray]] = {}
            for crit, mat in (("inner_cv_nmse", impr_u), ("inner_cv_r", r_u)):
                for k in TOP_KS:
                    roi_sets[(crit, k)] = [np.argsort(mat[u])[::-1][:k] for u in range(10)]

            # Pass 2: Evaluate on untouched n=13 evaluation participants
            # shape: (n_sets, n_arms=4, n_labels=3, nP=13)
            set_keys = [(crit, k) for crit in ("inner_cv_nmse", "inner_cv_r") for k in TOP_KS]
            nS = len(set_keys)
            pm_nmse = np.zeros((nS, 4, 3, nP), dtype=np.float64)
            pm_zero = np.zeros((nS, 3, nP), dtype=np.float64)
            pm_tm = np.zeros((nS, 3, nP), dtype=np.float64)
            pm_r = np.zeros((nS, 4, 3, nP), dtype=np.float64)
            pm_r2 = np.zeros((nS, 4, 3, nP), dtype=np.float64)

            for a, X_tr, Y_tr, cv in cached_cv:
                u = int(a["universe"])
                li = LABELS.index(f"N{int(a['n_participants'])}")
                V2 = V_by_u[u][None, :]
                yb = Y_tr.mean(axis=0, keepdims=True)
                st_out = h.design_svd(X_tr)
                Q_ev = h.eval_Q(st_out, F_ev)
                s_out, U_out = st_out["singular_values"], st_out["U"]
                n_tr = float(st_out["n_train"])
                Uy = U_out.T @ (Y_tr - yb)
                a_c = float(h.fixed_df_alpha_norm(s_out, int(n_tr), 0.01)["alpha_normalized"])
                zero_pr = Y2 / V2
                tm_pr = (Y2 - 2.0 * yb * Y1 + yb * yb) / V2
                for si, sk in enumerate(set_keys):
                    idx_r = roi_sets[sk][u]
                    pm_zero[si, li] += zero_pr[:, idx_r].mean(axis=1) / 120.0
                    pm_tm[si, li] += tm_pr[:, idx_r].mean(axis=1) / 120.0

                alpha_vecs = (
                    np.full(N_ROI, cv["alpha_A"]),
                    np.full(N_ROI, a_c),
                    np.full(N_ROI, cv["alpha_1se"]),
                    cv["alphas_A_roi"],
                )
                for ai, avec in enumerate(alpha_vecs):
                    P = _predict_per_roi(Q_ev, s_out, Uy, yb, n_tr, avec).reshape(nP, T_FRAMES, N_ROI)
                    mse_pr = np.mean((Y_ev - P) ** 2, axis=1)
                    nm_pr = mse_pr / V2
                    P_c = P - P.mean(axis=1, keepdims=True)
                    den = np.sqrt(np.maximum((P_c * P_c).mean(axis=1), 0.0)) * np.sqrt(varY)
                    r_pr = np.where(den > 1e-24, (P_c * Y_c).mean(axis=1) / np.where(den > 1e-24, den, 1.0), 0.0)
                    r2_pr = 1.0 - mse_pr / varY_safe
                    for si, sk in enumerate(set_keys):
                        idx_r = roi_sets[sk][u]
                        pm_nmse[si, ai, li] += nm_pr[:, idx_r].mean(axis=1) / 120.0
                        pm_r[si, ai, li] += r_pr[:, idx_r].mean(axis=1) / 120.0
                        pm_r2[si, ai, li] += r2_pr[:, idx_r].mean(axis=1) / 120.0

            for si, (crit, k) in enumerate(set_keys):
                for ai, aname in enumerate(ARMS):
                    n_means = {LABELS[li]: float(pm_nmse[si, ai, li].mean()) for li in range(3)}
                    z_means = {LABELS[li]: float(pm_zero[si, li].mean()) for li in range(3)}
                    beats_z = int(sum(1 for li in range(3) if n_means[LABELS[li]] < z_means[LABELS[li]]))
                    use_pass = 0
                    for li in range(3):
                        iz_v = pm_zero[si, li] - pm_nmse[si, ai, li]
                        it_v = pm_tm[si, li] - pm_nmse[si, ai, li]
                        if _paired_ci_lo(iz_v) > 0 and _paired_ci_lo(it_v) > 0 and pm_r[si, ai, li].mean() > 0 and pm_r2[si, ai, li].mean() > 0:
                            use_pass += 1
                    out_rows.append({
                        "rep": rep, "design": dname, "selection_criterion": crit, "top_k": k, "arm": aname,
                        "nmse_N3": n_means["N3"], "nmse_N6": n_means["N6"], "nmse_N9": n_means["N9"],
                        "zero_nmse_N3": z_means["N3"],
                        "r_N3": float(pm_r[si, ai, 0].mean()), "r_N6": float(pm_r[si, ai, 1].mean()), "r_N9": float(pm_r[si, ai, 2].mean()),
                        "r2_N3": float(pm_r2[si, ai, 0].mean()),
                        "pref_nmse": min(LABELS, key=lambda lb: n_means[lb]),
                        "beats_zero_of_3": beats_z, "complete_useful_of_3": use_pass,
                    })
            print(f"[exp3] {rep} {dname} done ({time.time()-t0:.1f}s)")

    _write_csv(HERE / "R18X_TOPK_ROI_USEFULNESS.csv", out_rows)
    audit = {
        "n_train_alloc_checked": n_train_alloc_checked,
        "leakage_violations": leakage_violations,
        "eval_pids_count": nP,
        "selection_criteria": ["inner_cv_nmse", "inner_cv_r"],
        "top_k_values": list(TOP_KS),
        "status": "PASS" if leakage_violations == 0 else "FAIL",
    }
    (HERE / "R18X_TOPK_LEAKAGE_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    n_u = sum(r["complete_useful_of_3"] for r in out_rows)
    n_bz = sum(r["beats_zero_of_3"] for r in out_rows)
    print(f"[exp3] TOTALS across {len(out_rows)*3} cells: beats_zero={n_bz}, complete_useful={n_u}, leakage={leakage_violations}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""ICME-R18X Experiment 2: Per-ROI Regularization (alpha_r) Control.

Vectorized over all 64 DiFuMo ROIs x 13 log-spaced alpha_norm in [1e-7, 1e5]
using a single shared SVD per inner fold / outer training design.

Part 1 — Real ds007216 B360 (F1 and C1):
  Historical design (seed 20261222) + 3 faithful nested seeds (42, 1024, 3407)
  under joint_historical (exact R16D manifests & inner CV folds).
  Saves R18X_PER_ROI_DS007216.csv and R18X_PER_ROI_DS007216_INTERACTION.csv.

Part 2 — Synthetic useful regimes (F1 and C1):
  3 useful teacher-SNR settings (common_balanced/strong, F1_planted/moderate,
  F1_planted/strong), original + feature-offset removed + prediction centered,
  comparing A_ROI and CV_1SE_ROI alongside global A, C_df, F100, CV_1SE.
  Saves R18X_PER_ROI_SYNTHETIC.csv.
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
import r12h_generator as rg  # noqa: E402

ALPHA_GRID = np.asarray(rc.ALPHA_GRID, dtype=np.float64)
N_ALPHA = ALPHA_GRID.size
LABELS = ("N3", "N6", "N9")
N_ROI = 64
T_FRAMES = 120
NONTRIVIAL_K = np.arange(9, 112, dtype=np.int64)
MASTER_SEEDS = (42, 1024, 3407)
Z95 = 1.959963984540054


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


def _paired_stats(x: np.ndarray, signs: np.ndarray) -> dict[str, float]:
    n = int(x.shape[0])
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    se = sd / math.sqrt(float(n))
    tcrit = float(stats.t.ppf(0.975, df=n - 1))
    p_t = float(stats.ttest_1samp(x, 0.0).pvalue) if sd > 0 else (1.0 if mu == 0.0 else 0.0)
    p_sf = _exact_signflip_p(x, signs)
    return {"mean": mu, "ci_lo": mu - tcrit * se, "ci_hi": mu + tcrit * se, "p_t": p_t, "p_sf": p_sf}


def _fft_circ_nmse(P: np.ndarray, Y: np.ndarray, V: np.ndarray, fY_conj: np.ndarray) -> np.ndarray:
    nP, T, _ = P.shape
    V2 = V[None, :]
    p2_term = np.mean((P * P).mean(axis=1) / V2, axis=1)
    y2_term = np.mean((Y * Y).mean(axis=1) / V2, axis=1)
    fP = np.fft.rfft(P, axis=1)
    cross = np.fft.irfft(np.conj(fP) * np.conj(fY_conj), n=T, axis=1) / float(T)
    cross_term = np.mean(cross / V[None, None, :], axis=2)
    return (y2_term + p2_term)[:, None] - 2.0 * cross_term


def _per_roi_cv_select(X_tr: np.ndarray, Y_tr: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (alpha_A_roi[64], alpha_1se_roi[64], mean_cv_loss[13, 64])."""
    n_f = len(folds)
    fold_losses = np.zeros((n_f, N_ALPHA, N_ROI), dtype=np.float64)
    for fi, (fr, vr) in enumerate(folds):
        st_f = h.design_svd(X_tr[fr])
        Q_v = h.eval_Q(st_f, X_tr[vr])
        s_f = st_f["singular_values"]
        U_f = st_f["U"]
        n_fit = float(st_f["n_train"])
        y_fit = Y_tr[fr]
        y_mu = y_fit.mean(axis=0, keepdims=True)
        Uy = U_f.T @ (y_fit - y_mu)
        y_val_d = Y_tr[vr] - y_mu
        pos = s_f > 0.0
        for ai, anorm in enumerate(ALPHA_GRID):
            fac = np.zeros_like(s_f)
            fac[pos] = s_f[pos] / (s_f[pos] ** 2 + anorm * n_fit)
            pv = (Q_v * fac[None, :]) @ Uy
            fold_losses[fi, ai] = np.mean((y_val_d - pv) ** 2, axis=0)
    mean_cv = fold_losses.mean(axis=0)  # (13, 64)
    se_cv = fold_losses.std(axis=0, ddof=1) / math.sqrt(float(n_f))
    idx_a = np.argmin(mean_cv, axis=0)  # (64,)
    roi_idx = np.arange(N_ROI)
    thresh = mean_cv[idx_a, roi_idx] + se_cv[idx_a, roi_idx]
    ok = mean_cv <= (thresh[None, :] + 1e-15)
    idx_1se = N_ALPHA - 1 - np.argmax(ok[::-1, :], axis=0)
    return ALPHA_GRID[idx_a], ALPHA_GRID[idx_1se], mean_cv


def _predict_per_roi(Q_ev: np.ndarray, s_out: np.ndarray, Uy: np.ndarray, yb: np.ndarray, n_tr: float, alphas_r: np.ndarray) -> np.ndarray:
    """Predict (nP*T, 64) using a potentially distinct alpha_norm per ROI."""
    pos = s_out > 0.0
    # Group ROIs sharing identical alpha_norm for speed
    out = np.empty((Q_ev.shape[0], N_ROI), dtype=np.float64)
    for a_val in np.unique(alphas_r):
        cols = np.where(alphas_r == a_val)[0]
        fac = np.zeros_like(s_out)
        fac[pos] = s_out[pos] / (s_out[pos] ** 2 + float(a_val) * n_tr)
        out[:, cols] = (Q_ev * fac[None, :]) @ Uy[:, cols] + yb[:, cols]
    return out


def _part1_real_ds007216() -> None:
    t0 = time.time()
    meta = c10.load_r9b_metadata()
    targets = rl.load_targets(meta)
    pids_sorted = sorted(meta["alias_by_pid"])
    pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    eval_pids = sorted(meta["eval_pids"])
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
    fY_conj = np.conj(np.fft.rfft(Y_ev, axis=1))
    V_by_u = {
        int(ud["universe"]): rl.common_reference_variance(targets, sorted(ud["point_to_participant"].values()))
        for ud in meta["b360"]["universes"]
    }
    plan_hist = rl.build_allocation_plan(meta)["allocations"]

    # Design list: historical (seed=None) + joint_historical seeds (42, 1024, 3407)
    designs = [("historical_20261222", None)] + [(f"joint_historical_s{s}", s) for s in MASTER_SEEDS]
    feats = {rep: np.stack([np.asarray(rl.load_features(R10_PRIV, meta, rep)[p], dtype=np.float64) for p in pids_sorted], axis=0) for rep in ("F1", "C1")}

    roi_rows: list[dict[str, Any]] = []
    inter_rows: list[dict[str, Any]] = []
    # Also save inner-CV ROI-level score proxy? Done in Exp 3 separately.
    # For global C_df comparison in D_ROI we read matching global C_df from R16CR_PRIV / compute directly.
    for dname, seed in designs:
        allocs = plan_hist if seed is None else json.loads((R16CR_PRIV / f"faithful_manifest_seed{seed}_private.json").read_text(encoding="utf-8"))
        # store participant-level NMSE for (rep, arm_name, label, nP)
        # arms: A_ROI, CV1SE_ROI, C_df_global (needed for D_ROI contrast vs C_df)
        arm_names = ("A_ROI", "CV_1SE_ROI", "C_df_global")
        pm_nmse: dict[str, np.ndarray] = {}
        pm_nmse_sh: dict[str, np.ndarray] = {}
        pm_iz: dict[str, np.ndarray] = {}
        pm_it: dict[str, np.ndarray] = {}
        pm_r: dict[str, np.ndarray] = {}
        pm_r2: dict[str, np.ndarray] = {}
        pm_zero = np.zeros((3, nP), dtype=np.float64)

        for rep in ("F1", "C1"):
            F_all = feats[rep]
            F_ev = F_all[eval_idx].reshape(nP * T_FRAMES, -1)
            nm = np.zeros((3, 3, nP), dtype=np.float64)
            nm_sh = np.zeros((3, 3, nP), dtype=np.float64)
            iz = np.zeros((3, 3, nP), dtype=np.float64)
            it = np.zeros((3, 3, nP), dtype=np.float64)
            rr = np.zeros((3, 3, nP), dtype=np.float64)
            r2 = np.zeros((3, 3, nP), dtype=np.float64)
            pm_zero[:] = 0.0

            for a in allocs:
                u = int(a["universe"])
                li = LABELS.index(f"N{int(a['n_participants'])}")
                V = V_by_u[u]
                V2 = V[None, :]
                pids = sorted(a["pids"])
                slot_pi = [pid_to_idx[p] for p in pids]
                offs = [int(a["segments"][p]["offset_in_support"]) for p in pids]
                lens = [int(a["segments"][p]["length"]) for p in pids]
                seg_starts = np.concatenate([[0], np.cumsum(lens)])[:-1]
                X_tr = np.concatenate([F_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
                Y_tr = np.concatenate([Y_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
                yb = Y_tr.mean(axis=0, keepdims=True)
                folds_raw = h.inner_folds_seeded(pids, universe=u, master_seed=seed)
                folds = []
                for f in folds_raw:
                    fr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["fit_slots"])])
                    vr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["validation_slots"])])
                    folds.append((fr, vr))

                a_roi, a_1se_roi, _ = _per_roi_cv_select(X_tr, Y_tr, folds)
                st_out = h.design_svd(X_tr)
                Q_ev = h.eval_Q(st_out, F_ev)
                s_out, U_out = st_out["singular_values"], st_out["U"]
                n_tr = float(st_out["n_train"])
                Uy = U_out.T @ (Y_tr - yb)
                c_res = h.fixed_df_alpha_norm(s_out, int(n_tr), 0.01)
                a_c_vec = np.full(N_ROI, float(c_res["alpha_normalized"]), dtype=np.float64)

                zero_p = np.mean(Y2 / V2, axis=1)
                tm_p = np.mean((Y2 - 2.0 * yb * Y1 + yb * yb) / V2, axis=1)
                if rep == "F1":
                    pm_zero[li] += zero_p / 120.0

                for ai, avec in enumerate((a_roi, a_1se_roi, a_c_vec)):
                    P = _predict_per_roi(Q_ev, s_out, Uy, yb, n_tr, avec).reshape(nP, T_FRAMES, N_ROI)
                    mse_pr = np.mean((Y_ev - P) ** 2, axis=1)
                    nm_p = np.mean(mse_pr / V2, axis=1)
                    nm[ai, li] += nm_p / 120.0
                    iz[ai, li] += (zero_p - nm_p) / 120.0
                    it[ai, li] += (tm_p - nm_p) / 120.0
                    sh_arr = _fft_circ_nmse(P, Y_ev, V, fY_conj)
                    nm_sh[ai, li] += sh_arr[:, NONTRIVIAL_K].mean(axis=1) / 120.0
                    P_c = P - P.mean(axis=1, keepdims=True)
                    den = np.sqrt(np.maximum((P_c * P_c).mean(axis=1), 0.0)) * np.sqrt(varY)
                    r_pr = np.where(den > 1e-24, (P_c * Y_c).mean(axis=1) / np.where(den > 1e-24, den, 1.0), 0.0)
                    rr[ai, li] += r_pr.mean(axis=1) / 120.0
                    r2[ai, li] += (1.0 - mse_pr / varY_safe).mean(axis=1) / 120.0

            pm_nmse[rep] = nm
            pm_nmse_sh[rep] = nm_sh
            pm_iz[rep] = iz
            pm_it[rep] = it
            pm_r[rep] = rr
            pm_r2[rep] = r2

            for ai, aname in enumerate(arm_names):
                if aname == "C_df_global":
                    continue
                n_means = {LABELS[li]: float(nm[ai, li].mean()) for li in range(3)}
                beats_z = int(sum(1 for li in range(3) if n_means[LABELS[li]] < float(pm_zero[li].mean())))
                use_pass = 0
                for li in range(3):
                    iz_s = _paired_stats(iz[ai, li], signs)
                    it_s = _paired_stats(it[ai, li], signs)
                    rm = float(rr[ai, li].mean())
                    r2m = float(r2[ai, li].mean())
                    if iz_s["ci_lo"] > 0 and it_s["ci_lo"] > 0 and rm > 0 and r2m > 0:
                        use_pass += 1
                G_vec = nm[ai, 0] - nm[ai, 2]
                Gs = _paired_stats(G_vec, signs)
                roi_rows.append({
                    "design": dname, "rep": rep, "arm": aname,
                    "nmse_N3": n_means["N3"], "nmse_N6": n_means["N6"], "nmse_N9": n_means["N9"],
                    "zero_nmse_N3": float(pm_zero[0].mean()),
                    "r_N3": float(rr[ai, 0].mean()), "r_N6": float(rr[ai, 1].mean()), "r_N9": float(rr[ai, 2].mean()),
                    "r2_N3": float(r2[ai, 0].mean()),
                    "pref_nmse": min(LABELS, key=lambda k: n_means[k]),
                    "G_N3_N9": Gs["mean"], "G_ci_lo": Gs["ci_lo"], "G_ci_hi": Gs["ci_hi"],
                    "G_p_t": Gs["p_t"], "G_p_sf": Gs["p_sf"],
                    "beats_zero_of_3": beats_z, "complete_useful_of_3": use_pass,
                })

        # Interaction D_ROI = [G_{A_ROI}(F1) - G_{C_df}(F1)] - [G_{A_ROI}(C1) - G_{C_df}(C1)]
        dF1_o = (pm_nmse["F1"][0, 0] - pm_nmse["F1"][0, 2]) - (pm_nmse["F1"][2, 0] - pm_nmse["F1"][2, 2])
        dC1_o = (pm_nmse["C1"][0, 0] - pm_nmse["C1"][0, 2]) - (pm_nmse["C1"][2, 0] - pm_nmse["C1"][2, 2])
        D_o = dF1_o - dC1_o
        dF1_s = (pm_nmse_sh["F1"][0, 0] - pm_nmse_sh["F1"][0, 2]) - (pm_nmse_sh["F1"][2, 0] - pm_nmse_sh["F1"][2, 2])
        dC1_s = (pm_nmse_sh["C1"][0, 0] - pm_nmse_sh["C1"][0, 2]) - (pm_nmse_sh["C1"][2, 0] - pm_nmse_sh["C1"][2, 2])
        D_s = dF1_s - dC1_s
        s_Do = _paired_stats(D_o, signs)
        s_Ds = _paired_stats(D_s, signs)
        s_dD = _paired_stats(D_s - D_o, signs)
        s_dF1 = _paired_stats(dF1_s - dF1_o, signs)
        s_dC1 = _paired_stats(dC1_s - dC1_o, signs)
        inter_rows.append({
            "design": dname,
            "D_ROI_orig": s_Do["mean"], "D_ROI_orig_ci_lo": s_Do["ci_lo"], "D_ROI_orig_ci_hi": s_Do["ci_hi"],
            "D_ROI_orig_p_t": s_Do["p_t"], "D_ROI_orig_p_sf": s_Do["p_sf"],
            "D_ROI_shift": s_Ds["mean"], "D_ROI_shift_ci_lo": s_Ds["ci_lo"], "D_ROI_shift_ci_hi": s_Ds["ci_hi"],
            "D_ROI_shift_p_t": s_Ds["p_t"], "D_ROI_shift_p_sf": s_Ds["p_sf"],
            "delta_D_ROI": s_dD["mean"], "delta_F1_ROI": s_dF1["mean"], "delta_C1_ROI": s_dC1["mean"],
            "identity_err": float(abs(s_dD["mean"] - (s_dF1["mean"] - s_dC1["mean"]))),
        })
        print(f"[exp2-p1] {dname}: D_ROI={s_Do['mean']:+.5f} -> shift={s_Ds['mean']:+.5f} (dD={s_dD['mean']:+.5f}, dF1={s_dF1['mean']:+.5f}, dC1={s_dC1['mean']:+.5f})")

    _write_csv(HERE / "R18X_PER_ROI_DS007216.csv", roi_rows)
    _write_csv(HERE / "R18X_PER_ROI_DS007216_INTERACTION.csv", inter_rows)
    print(f"[exp2-p1] DONE in {time.time()-t0:.1f}s")


def _part2_synthetic_per_roi() -> None:
    """Fast vectorized per-ROI alpha_r check on the 3 useful synthetic teacher-SNR
    settings (F1 and C1, D_REFERENCE=200 draws -> fast and exact) under orig,
    feature-offset removed, and prediction centered modes.
    """
    t0 = time.time()
    bundle = rg.load_bundle(reps=("C1", "C2", "F1", "F2"))
    teachers = rg.build_teacher_signals(bundle["features"])
    n_draws = rc.D_REFERENCE  # 200 disjoint reference draws
    resid_corr = rg.generate_residual_draws("correlated", n_draws, "reference")
    eval_idx = bundle["eval_indices"]
    u_core = bundle["universe_core"]
    allocs = bundle["allocations"]

    settings = [
        ("common_balanced", "strong"),
        ("F1_planted", "moderate"),
        ("F1_planted", "strong"),
    ]
    out_rows: list[dict[str, Any]] = []
    ARMS_6 = ("A_ROI", "CV_1SE_ROI", "A_global", "C_df", "F100", "CV_1SE_global")
    PAIRS = (
        ("A_ROI", "C_df"),
        ("A_ROI", "F100"),
        ("A_ROI", "CV_1SE_ROI"),
        ("CV_1SE_ROI", "C_df"),
        ("CV_1SE_ROI", "F100"),
        ("A_global", "C_df"),
        ("A_global", "F100"),
        ("C_df", "CV_1SE_global"),
        ("F100", "CV_1SE_global"),
    )

    for rep in ("F1", "C1"):
        X_all = bundle["features"][rep]
        # Precompute SVD geometry once per allocation
        geom = []
        for al in allocs:
            X_tr_raw = X_all[al["train_pid_idx"], al["train_frame_idx"], :]
            st_out = h.design_svd(X_tr_raw)
            X_ev_raw = X_all[eval_idx].reshape(-1, X_all.shape[2])
            Q_ev = h.eval_Q(st_out, X_ev_raw)
            # Centered feature offsets for offset-removal intervention
            X_ev_mu_p = X_all[eval_idx].mean(axis=1, keepdims=True)  # (13,1,d)
            X_ev_c = (X_all[eval_idx] - X_ev_mu_p + st_out["mu"][None, None, :]).reshape(-1, X_all.shape[2])
            Q_ev_off = h.eval_Q(st_out, X_ev_c)
            s_out = st_out["singular_values"]
            U_out = st_out["U"]
            a_c = float(h.fixed_df_alpha_norm(s_out, 360, 0.01)["alpha_normalized"])
            fold_geom = []
            for f in al["folds"]:
                fr, vr = f["fit_rows"], f["validation_rows"]
                st_f = h.design_svd(X_tr_raw[fr])
                Q_v = h.eval_Q(st_f, X_tr_raw[vr])
                sf, Uf = st_f["singular_values"], st_f["U"]
                fold_geom.append((fr, vr, Q_v, sf, Uf, float(st_f["n_train"])))
            geom.append((al, U_out, s_out, Q_ev, Q_ev_off, a_c, fold_geom))

        for tch, snr_name in settings:
            snr = float(rc.SNR_LEVELS[snr_name])
            cs = math.sqrt(snr / (1.0 + snr))
            ce = math.sqrt(1.0 / (1.0 + snr))
            sig = teachers[f"{tch}|shared"]
            Y_all = cs * sig[None, :, :, :] + ce * resid_corr
            Y_ev = Y_all[:, eval_idx, :, :]  # (nd,13,120,64)
            Y_ev_mean = Y_ev.mean(axis=2, keepdims=True)
            Y_ev_c = Y_ev - Y_ev_mean
            varY = (Y_ev_c * Y_ev_c).mean(axis=2)
            varY_safe = np.where(varY <= 1e-24, 1.0, varY)
            sd_y = np.sqrt(np.maximum(varY, 0.0))

            V_ud = np.empty((10, n_draws, 64), dtype=np.float64)
            for u in range(10):
                V_ud[u] = Y_all[:, u_core[u], :, :].reshape(n_draws, -1, 64).var(axis=1, ddof=0)
                V_ud[u] = np.where(V_ud[u] <= 1e-30, 1.0, V_ud[u])

            # Accumulate per (mode, arm, label, draw)
            nmse_m_acc = np.zeros((3, 6, 3, n_draws), dtype=np.float64)  # modes: orig, offset, pc
            iz_acc = np.zeros((3, 6, 3, n_draws), dtype=np.float64)
            it_acc = np.zeros((3, 6, 3, n_draws), dtype=np.float64)
            r_acc = np.zeros((6, 3, n_draws), dtype=np.float64)
            r2_acc = np.zeros((3, 6, 3, n_draws), dtype=np.float64)

            CHUNK = 25
            for al, U_out, s_out, Q_ev, Q_ev_off, a_c, fold_geom in geom:
                u = al["universe"]
                li = LABELS.index(al["label"])
                Y_tr_all = Y_all[:, al["train_pid_idx"], al["train_frame_idx"], :]
                fold_W = []
                for fr, vr, Q_v, sf, Uf, n_fit in fold_geom:
                    sh = sf[None, :] / (sf[None, :] ** 2 + (ALPHA_GRID * n_fit)[:, None])
                    fold_W.append((fr, vr, np.einsum("vk,ak,fk->avf", Q_v, sh, Uf, optimize=True)))
                for d0 in range(0, n_draws, CHUNK):
                    d1 = min(n_draws, d0 + CHUNK)
                    nd = d1 - d0
                    Y_tr_ch = Y_tr_all[d0:d1]
                    yb = Y_tr_ch.mean(axis=1)  # (nd, 64)
                    Y_tr_c = (Y_tr_ch - yb[:, None, :]).transpose(1, 0, 2).reshape(360, nd * 64)
                    V_ch = V_ud[u, d0:d1]  # (nd, 64)

                    fold_loss_r = np.zeros((3, N_ALPHA, nd, 64), dtype=np.float64)
                    for fi, (fr, vr, W_f) in enumerate(fold_W):
                        yf = Y_tr_ch[:, fr, :]
                        yf_mu = yf.mean(axis=1, keepdims=True)
                        yf_c = (yf - yf_mu).transpose(1, 0, 2).reshape(fr.size, nd * 64)
                        yv_d = Y_tr_ch[:, vr, :].transpose(1, 0, 2).reshape(vr.size, nd * 64) - yf_mu.reshape(1, nd * 64)
                        pv = W_f @ yf_c
                        fold_loss_r[fi] = ((yv_d[None] - pv) ** 2).mean(axis=1).reshape(N_ALPHA, nd, 64)

                    mean_cv_r = fold_loss_r.mean(axis=0)  # (13, nd, 64)
                    se_cv_r = fold_loss_r.std(axis=0, ddof=1) / math.sqrt(3.0)
                    idx_a_r = np.argmin(mean_cv_r, axis=0)  # (nd, 64)
                    di_g, ri_g = np.meshgrid(np.arange(nd), np.arange(64), indexing="ij")
                    th_r = mean_cv_r[idx_a_r, di_g, ri_g] + se_cv_r[idx_a_r, di_g, ri_g]
                    ok_r = mean_cv_r <= (th_r[None] + 1e-15)
                    idx_1se_r = N_ALPHA - 1 - np.argmax(ok_r[::-1], axis=0)

                    # Global CV losses normalized by V_ch
                    fold_loss_g = (fold_loss_r / V_ch[None, None, :, :]).mean(axis=3)  # (3,13,nd)
                    mean_cv_g = fold_loss_g.mean(axis=0)
                    se_cv_g = fold_loss_g.std(axis=0, ddof=1) / math.sqrt(3.0)
                    idx_a_g = np.argmin(mean_cv_g, axis=0)
                    th_g = mean_cv_g[idx_a_g, np.arange(nd)] + se_cv_g[idx_a_g, np.arange(nd)]
                    ok_g = mean_cv_g <= (th_g[None] + 1e-15)
                    idx_1se_g = N_ALPHA - 1 - np.argmax(ok_g[::-1], axis=0)

                    # Outer base
                    UtY = (U_out.T @ Y_tr_c).reshape(s_out.size, nd, 64)
                    Y_ev_ch = Y_ev[d0:d1]
                    Y_ev_c_ch = Y_ev_c[d0:d1]
                    zero_nm = ((Y_ev_ch ** 2).mean(axis=2) / V_ch[:, None, :]).mean(axis=(1, 2))
                    tm_nm = (((Y_ev_ch - yb[:, None, None, :]) ** 2).mean(axis=2) / V_ch[:, None, :]).mean(axis=(1, 2))

                    # Precompute predictions across all 13 alpha values -> gather per arm!
                    # Actually cheaper to compute per arm by grouping unique alphas or using full bank per chunk
                    alpha_idx_map = {
                        0: idx_a_r,  # (nd,64)
                        1: idx_1se_r,
                        2: np.broadcast_to(idx_a_g[:, None], (nd, 64)),
                        5: np.broadcast_to(idx_1se_g[:, None], (nd, 64)),
                    }
                    # Compute P_c bank only for unique alpha indices used in this chunk (<=13)
                    pos = s_out > 0.0
                    s2 = s_out * s_out
                    P_orig_arms = np.empty((6, nd, 13, 120, 64), dtype=np.float64)
                    P_off_arms = np.empty((6, nd, 13, 120, 64), dtype=np.float64)
                    for ai_g in range(N_ALPHA):
                        # check if any arm uses ai_g
                        mask_dict = {}
                        for arm_i, idx_arr in alpha_idx_map.items():
                            m = (idx_arr == ai_g)
                            if m.any():
                                mask_dict[arm_i] = m
                        if not mask_dict:
                            continue
                        fac = np.zeros_like(s_out)
                        fac[pos] = s_out[pos] / (s2[pos] + float(ALPHA_GRID[ai_g]) * 360.0)
                        W_u = (fac[:, None, None] * UtY).reshape(s_out.size, nd * 64)
                        Po = (Q_ev @ W_u).reshape(13, 120, nd, 64).transpose(2, 0, 1, 3)
                        Pf = (Q_ev_off @ W_u).reshape(13, 120, nd, 64).transpose(2, 0, 1, 3)
                        for arm_i, m in mask_dict.items():
                            dd_i, rr_i = np.where(m)
                            P_orig_arms[arm_i, dd_i, :, :, rr_i] = Po[dd_i, :, :, rr_i]
                            P_off_arms[arm_i, dd_i, :, :, rr_i] = Pf[dd_i, :, :, rr_i]
                    for arm_i, a_val in ((3, a_c), (4, 100.0)):
                        fac = np.zeros_like(s_out)
                        fac[pos] = s_out[pos] / (s2[pos] + a_val * 360.0)
                        W_u = (fac[:, None, None] * UtY).reshape(s_out.size, nd * 64)
                        P_orig_arms[arm_i] = (Q_ev @ W_u).reshape(13, 120, nd, 64).transpose(2, 0, 1, 3)
                        P_off_arms[arm_i] = (Q_ev_off @ W_u).reshape(13, 120, nd, 64).transpose(2, 0, 1, 3)

                    for arm_i in range(6):
                        Po = P_orig_arms[arm_i] + yb[:, None, None, :]
                        Pf = P_off_arms[arm_i] + yb[:, None, None, :]
                        Po_c = Po - Po.mean(axis=2, keepdims=True)
                        # Pearson r (identical across orig/offset/pc)
                        den = np.sqrt(np.maximum((Po_c * Po_c).mean(axis=2), 0.0)) * sd_y[d0:d1]
                        r_val = np.where(den > 1e-24, (Po_c * Y_ev_c_ch).mean(axis=2) / np.where(den > 1e-24, den, 1.0), 0.0)
                        r_acc[arm_i, li, d0:d1] += r_val.mean(axis=(1, 2))

                        for mi, (P_m, Y_m, z_m, t_m, v_m) in enumerate((
                            (Po, Y_ev_ch, zero_nm, tm_nm, varY_safe[d0:d1]),
                            (Pf, Y_ev_ch, zero_nm, tm_nm, varY_safe[d0:d1]),
                            (Po_c, Y_ev_c_ch, ((Y_ev_c_ch ** 2).mean(axis=2) / V_ch[:, None, :]).mean(axis=(1, 2)), ((Y_ev_c_ch ** 2).mean(axis=2) / V_ch[:, None, :]).mean(axis=(1, 2)), varY_safe[d0:d1]),
                        )):
                            mse_p = ((Y_m - P_m) ** 2).mean(axis=2)
                            nm_d = (mse_p / V_ch[:, None, :]).mean(axis=(1, 2))
                            nmse_m_acc[mi, arm_i, li, d0:d1] += nm_d
                            iz_acc[mi, arm_i, li, d0:d1] += (z_m - nm_d)
                            it_acc[mi, arm_i, li, d0:d1] += (t_m - nm_d)
                            r2_acc[mi, arm_i, li, d0:d1] += (1.0 - mse_p / v_m).mean(axis=(1, 2))

            nmse_m_acc /= 120.0
            iz_acc /= 120.0
            it_acc /= 120.0
            r_acc /= 120.0
            r2_acc /= 120.0

            def _is_useful(mi: int, ai: int, li: int) -> bool:
                iz_v = iz_acc[mi, ai, li]
                it_v = it_acc[mi, ai, li]
                iz_lo = iz_v.mean() - Z95 * iz_v.std(ddof=1) / math.sqrt(n_draws)
                it_lo = it_v.mean() - Z95 * it_v.std(ddof=1) / math.sqrt(n_draws)
                return bool(iz_lo > 0 and it_lo > 0 and r_acc[ai, li].mean() > 0 and r2_acc[mi, ai, li].mean() > 0)

            for mi, mname in enumerate(("orig", "offset", "pc")):
                for a_n, b_n in PAIRS:
                    ia, ib = ARMS_6.index(a_n), ARMS_6.index(b_n)
                    ma = nmse_m_acc[mi, ia].mean(axis=1)
                    mb = nmse_m_acc[mi, ib].mean(axis=1)
                    ga = float(ma[0] - ma[2])
                    gb = float(mb[0] - mb[2])
                    pa = min(LABELS, key=lambda k: ma[LABELS.index(k)])
                    pb = min(LABELS, key=lambda k: mb[LABELS.index(k)])
                    u_str = int(all(_is_useful(mi, ia, li) and _is_useful(mi, ib, li) for li in range(3)))
                    rev = int((ga * gb < 0) and (pa != pb))
                    reg_ab = float((mb[LABELS.index(pa)] - mb[LABELS.index(pb)]) / mb[LABELS.index(pb)]) * 100.0
                    reg_ba = float((ma[LABELS.index(pb)] - ma[LABELS.index(pa)]) / ma[LABELS.index(pa)]) * 100.0
                    out_rows.append({
                        "rep": rep, "teacher": tch, "snr_stratum": snr_name, "mode": mname,
                        "arm_a": a_n, "arm_b": b_n,
                        "ga": ga, "gb": gb, "pref_a": pa, "pref_b": pb,
                        "strict_rev": rev, "stringent_useful": u_str,
                        "regret_ab_pct": reg_ab, "regret_ba_pct": reg_ba,
                        "max_regret_pct": max(reg_ab, reg_ba),
                    })
            print(f"[exp2-p2] Finished {rep} {tch}/{snr_name} ({time.time()-t0:.1f}s)")

    _write_csv(HERE / "R18X_PER_ROI_SYNTHETIC.csv", out_rows)
    n_u_rev_roi = sum(1 for r in out_rows if r["mode"] == "orig" and r["stringent_useful"] and r["strict_rev"] and "ROI" in (r["arm_a"] + r["arm_b"]))
    print(f"[exp2-p2] Original stringent useful reversals involving ROI-alpha: {n_u_rev_roi}")


def main() -> int:
    _part1_real_ds007216()
    _part2_synthetic_per_roi()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

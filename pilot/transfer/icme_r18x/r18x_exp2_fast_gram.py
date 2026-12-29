#!/usr/bin/env python3
"""ICME-R18X Experiment 2 (Fast Dual-Gram Edition, <= 400 MB RAM):
Per-ROI Regularization (alpha_r) Control on Real ds007216 & Synthetic Useful Regimes.

Uses exact dual-Gram eigendecomposition (ev, U = eigh(X_z @ X_z.T), 21x faster than
SVD for d > n with ~2.7e-16 parity to sklearn Ridge(solver='svd')).

Part 1 — Real ds007216 B360 (F1 and C1):
  Historical design (seed 20261222) + 3 faithful nested seeds (42, 1024, 3407)
  under joint_historical (exact R16D manifests & inner CV folds).
  Saves R18X_PER_ROI_DS007216.csv and R18X_PER_ROI_DS007216_INTERACTION.csv.

Part 2 — Synthetic useful regimes (F1 and C1):
  3 useful teacher-SNR settings (common_balanced/strong, F1_planted/moderate,
  F1_planted/strong), original + feature-offset removed + prediction centered,
  comparing A_ROI and CV_1SE_ROI alongside global A, C_df, F100, CV_1SE across
  D_REFERENCE=200 disjoint reference draws (outer batches of 25 draws).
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


def _std_ddof0(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd = np.where(sd <= 1e-12, 1.0, sd)
    return (X - mu) / sd, mu, sd


def _gram_eigh(X_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    G = X_z @ X_z.T
    ev, U = np.linalg.eigh(G)
    return np.maximum(ev, 0.0), U


def _bisect_df_alpha_norm(ev: np.ndarray, n_tr: int, target_rho: float) -> float:
    target_df = target_rho * float(n_tr)
    if ev.size == 0 or float(ev.max()) <= 1e-30:
        return 1.0
    lo, hi = 1e-12, 1e16
    while float(np.sum(ev / (ev + lo))) < target_df and lo > 1e-24:
        lo *= 1e-2
    while float(np.sum(ev / (ev + hi))) > target_df and hi < 1e30:
        hi *= 1e2
    llo, lhi = math.log(lo), math.log(hi)
    for _ in range(90):
        mid = 0.5 * (llo + lhi)
        if float(np.sum(ev / (ev + math.exp(mid)))) > target_df:
            llo = mid
        else:
            lhi = mid
    return math.exp(0.5 * (llo + lhi)) / float(n_tr)


def _exact_signflip_p(x: np.ndarray, signs: np.ndarray) -> float:
    obs = abs(float(np.mean(x)))
    if obs == 0.0:
        return 1.0
    return float(np.mean(np.abs((signs @ x) / float(x.shape[0])) >= obs - 1e-15))


def _paired_stats(x: np.ndarray, signs: np.ndarray) -> dict[str, float]:
    n = int(x.shape[0])
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    se = sd / math.sqrt(float(n))
    tcrit = float(stats.t.ppf(0.975, df=n - 1))
    p_t = float(stats.ttest_1samp(x, 0.0).pvalue) if sd > 0 else (1.0 if mu == 0.0 else 0.0)
    return {"mean": mu, "ci_lo": mu - tcrit * se, "ci_hi": mu + tcrit * se, "p_t": p_t, "p_sf": _exact_signflip_p(x, signs)}


def _fft_circ_nmse(P: np.ndarray, Y: np.ndarray, V: np.ndarray, fY_conj: np.ndarray) -> np.ndarray:
    nP, T, _ = P.shape
    V2 = V[None, :]
    p2_term = np.mean((P * P).mean(axis=1) / V2, axis=1)
    y2_term = np.mean((Y * Y).mean(axis=1) / V2, axis=1)
    fP = np.fft.rfft(P, axis=1)
    cross = np.fft.irfft(np.conj(fP) * np.conj(fY_conj), n=T, axis=1) / float(T)
    return (y2_term + p2_term)[:, None] - 2.0 * np.mean(cross / V[None, None, :], axis=2)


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
    designs = [("historical_20261222", None)] + [(f"joint_historical_s{s}", s) for s in MASTER_SEEDS]
    feats = {rep: np.stack([np.asarray(rl.load_features(R10_PRIV, meta, rep)[p], dtype=np.float64) for p in pids_sorted], axis=0) for rep in ("F1", "C1")}

    roi_rows: list[dict[str, Any]] = []
    inter_rows: list[dict[str, Any]] = []
    arm_names = ("A_ROI", "CV_1SE_ROI", "C_df_global")

    for dname, seed in designs:
        allocs = plan_hist if seed is None else json.loads((R16CR_PRIV / f"faithful_manifest_seed{seed}_private.json").read_text(encoding="utf-8"))
        pm_nmse: dict[str, np.ndarray] = {}
        pm_nmse_sh: dict[str, np.ndarray] = {}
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

                # Inner CV per ROI via dual Gram
                fold_losses = np.zeros((3, N_ALPHA, N_ROI), dtype=np.float64)
                for fi, f in enumerate(folds_raw):
                    fr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["fit_slots"])])
                    vr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["validation_slots"])])
                    Xf_z, fmu, fsd = _std_ddof0(X_tr[fr])
                    ev_f, Uf = _gram_eigh(Xf_z)
                    Kv_U = (((X_tr[vr] - fmu) / fsd) @ Xf_z.T) @ Uf
                    yf = Y_tr[fr]
                    ymu = yf.mean(axis=0, keepdims=True)
                    Uy_f = Uf.T @ (yf - ymu)
                    yv_d = Y_tr[vr] - ymu
                    n_fit = float(fr.size)
                    for ai_g, anorm in enumerate(ALPHA_GRID):
                        fac = 1.0 / (ev_f + anorm * n_fit)
                        pv = (Kv_U * fac[None, :]) @ Uy_f
                        fold_losses[fi, ai_g] = np.mean((yv_d - pv) ** 2, axis=0)
                mean_cv = fold_losses.mean(axis=0)
                se_cv = fold_losses.std(axis=0, ddof=1) / math.sqrt(3.0)
                idx_a = np.argmin(mean_cv, axis=0)
                th = mean_cv[idx_a, np.arange(N_ROI)] + se_cv[idx_a, np.arange(N_ROI)]
                ok = mean_cv <= (th[None, :] + 1e-15)
                idx_1se = N_ALPHA - 1 - np.argmax(ok[::-1, :], axis=0)
                a_roi = ALPHA_GRID[idx_a]
                a_1se_roi = ALPHA_GRID[idx_1se]

                # Outer dual Gram
                X_tr_z, mu, sd = _std_ddof0(X_tr)
                ev_o, U_o = _gram_eigh(X_tr_z)
                K_ev_U = (((F_ev - mu) / sd) @ X_tr_z.T) @ U_o
                Uy_o = U_o.T @ (Y_tr - yb)
                a_c = _bisect_df_alpha_norm(ev_o, 360, 0.01)
                a_c_vec = np.full(N_ROI, a_c, dtype=np.float64)

                zero_p = np.mean(Y2 / V2, axis=1)
                tm_p = np.mean((Y2 - 2.0 * yb * Y1 + yb * yb) / V2, axis=1)
                pm_zero[li] += zero_p / 120.0

                for ai, avec in enumerate((a_roi, a_1se_roi, a_c_vec)):
                    P_flat = np.empty((nP * T_FRAMES, N_ROI), dtype=np.float64)
                    for av in np.unique(avec):
                        cols = np.where(avec == av)[0]
                        fac = 1.0 / (ev_o + float(av) * 360.0)
                        P_flat[:, cols] = (K_ev_U * fac[None, :]) @ Uy_o[:, cols] + yb[:, cols]
                    P = P_flat.reshape(nP, T_FRAMES, N_ROI)
                    mse_pr = np.mean((Y_ev - P) ** 2, axis=1)
                    nm_p = np.mean(mse_pr / V2, axis=1)
                    nm[ai, li] += nm_p / 120.0
                    iz[ai, li] += (zero_p - nm_p) / 120.0
                    it[ai, li] += (tm_p - nm_p) / 120.0
                    nm_sh[ai, li] += _fft_circ_nmse(P, Y_ev, V, fY_conj)[:, NONTRIVIAL_K].mean(axis=1) / 120.0
                    P_c = P - P.mean(axis=1, keepdims=True)
                    den = np.sqrt(np.maximum((P_c * P_c).mean(axis=1), 0.0)) * np.sqrt(varY)
                    r_pr = np.where(den > 1e-24, (P_c * Y_c).mean(axis=1) / np.where(den > 1e-24, den, 1.0), 0.0)
                    rr[ai, li] += r_pr.mean(axis=1) / 120.0
                    r2[ai, li] += (1.0 - mse_pr / varY_safe).mean(axis=1) / 120.0

            pm_nmse[rep] = nm
            pm_nmse_sh[rep] = nm_sh
            for ai in (0, 1):
                aname = arm_names[ai]
                n_means = {LABELS[li]: float(nm[ai, li].mean()) for li in range(3)}
                beats_z = int(sum(1 for li in range(3) if n_means[LABELS[li]] < float(pm_zero[li].mean())))
                use_pass = 0
                for li in range(3):
                    iz_s = _paired_stats(iz[ai, li], signs)
                    it_s = _paired_stats(it[ai, li], signs)
                    if iz_s["ci_lo"] > 0 and it_s["ci_lo"] > 0 and rr[ai, li].mean() > 0 and r2[ai, li].mean() > 0:
                        use_pass += 1
                Gs = _paired_stats(nm[ai, 0] - nm[ai, 2], signs)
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

        dF1_o = (pm_nmse["F1"][0, 0] - pm_nmse["F1"][0, 2]) - (pm_nmse["F1"][2, 0] - pm_nmse["F1"][2, 2])
        dC1_o = (pm_nmse["C1"][0, 0] - pm_nmse["C1"][0, 2]) - (pm_nmse["C1"][2, 0] - pm_nmse["C1"][2, 2])
        D_o = dF1_o - dC1_o
        dF1_s = (pm_nmse_sh["F1"][0, 0] - pm_nmse_sh["F1"][0, 2]) - (pm_nmse_sh["F1"][2, 0] - pm_nmse_sh["F1"][2, 2])
        dC1_s = (pm_nmse_sh["C1"][0, 0] - pm_nmse_sh["C1"][0, 2]) - (pm_nmse_sh["C1"][2, 0] - pm_nmse_sh["C1"][2, 2])
        D_s = dF1_s - dC1_s
        s_Do, s_Ds = _paired_stats(D_o, signs), _paired_stats(D_s, signs)
        s_dD, s_dF1, s_dC1 = _paired_stats(D_s - D_o, signs), _paired_stats(dF1_s - dF1_o, signs), _paired_stats(dC1_s - dC1_o, signs)
        inter_rows.append({
            "design": dname,
            "D_ROI_orig": s_Do["mean"], "D_ROI_orig_ci_lo": s_Do["ci_lo"], "D_ROI_orig_ci_hi": s_Do["ci_hi"],
            "D_ROI_orig_p_t": s_Do["p_t"], "D_ROI_orig_p_sf": s_Do["p_sf"],
            "D_ROI_shift": s_Ds["mean"], "D_ROI_shift_ci_lo": s_Ds["ci_lo"], "D_ROI_shift_ci_hi": s_Ds["ci_hi"],
            "D_ROI_shift_p_t": s_Ds["p_t"], "D_ROI_shift_p_sf": s_Ds["p_sf"],
            "delta_D_ROI": s_dD["mean"], "delta_F1_ROI": s_dF1["mean"], "delta_C1_ROI": s_dC1["mean"],
            "identity_err": float(abs(s_dD["mean"] - (s_dF1["mean"] - s_dC1["mean"]))),
        })
        print(f"[exp2-p1] {dname}: D_ROI={s_Do['mean']:+.5f} -> shift={s_Ds['mean']:+.5f} (dD={s_dD['mean']:+.5f}, dF1={s_dF1['mean']:+.5f}, dC1={s_dC1['mean']:+.5f}) [{time.time()-t0:.1f}s]", flush=True)

    _write_csv(HERE / "R18X_PER_ROI_DS007216.csv", roi_rows)
    _write_csv(HERE / "R18X_PER_ROI_DS007216_INTERACTION.csv", inter_rows)


def _gen_corr_batch(d0: int, d1: int, Lt: np.ndarray, Lr: np.ndarray, namespace: str = "reference") -> np.ndarray:
    nd = d1 - d0
    out = np.empty((nd, rc.N_PARTICIPANTS, rc.FRAMES, rc.Q_ROIS), dtype=np.float64)
    for i, d in enumerate(range(d0, d1)):
        rng = np.random.default_rng(rc.seed63(f"r12h-resid|{namespace}|correlated|{d}"))
        Z = rng.standard_normal((rc.N_PARTICIPANTS, rc.FRAMES, rc.Q_ROIS))
        E = np.einsum("ij,pjk,lk->pil", Lt, Z, Lr, optimize=True)
        out[i] = E / max(float(np.sqrt(np.mean(E * E))), 1e-30)
    return out


def _part2_synthetic_per_roi() -> None:
    t0 = time.time()
    bundle = rg.load_bundle(reps=("C1", "C2", "F1", "F2"))
    teachers = rg.build_teacher_signals(bundle["features"])
    feats = {k: bundle["features"][k].copy() for k in ("F1", "C1")}
    bundle["features"].clear()
    eval_idx = bundle["eval_indices"]
    u_core = bundle["universe_core"]
    allocs = bundle["allocations"]

    Rt, Rr = rg.residual_covariances()
    Lt, Lr = rg._chol_psd(Rt), rg._chol_psd(Rr)
    settings = [("common_balanced", "strong"), ("F1_planted", "moderate"), ("F1_planted", "strong")]
    n_draws = rc.D_REFERENCE  # 200 disjoint reference draws
    BATCH = 25
    ARMS_6 = ("A_ROI", "CV_1SE_ROI", "A_global", "C_df", "F100", "CV_1SE_global")
    PAIRS = (
        ("A_ROI", "C_df"), ("A_ROI", "F100"), ("A_ROI", "CV_1SE_ROI"),
        ("CV_1SE_ROI", "C_df"), ("CV_1SE_ROI", "F100"),
        ("A_global", "C_df"), ("A_global", "F100"),
        ("C_df", "CV_1SE_global"), ("F100", "CV_1SE_global"),
    )
    out_rows: list[dict[str, Any]] = []

    for rep in ("F1", "C1"):
        X_all = feats[rep]
        X_ev_raw = X_all[eval_idx].reshape(-1, X_all.shape[2])
        X_ev_mu_p = X_all[eval_idx].mean(axis=1, keepdims=True)
        nmse_acc = np.zeros((len(settings), 3, 6, 3, n_draws), dtype=np.float64)
        iz_acc = np.zeros((len(settings), 3, 6, 3, n_draws), dtype=np.float64)
        it_acc = np.zeros((len(settings), 3, 6, 3, n_draws), dtype=np.float64)
        r_acc = np.zeros((len(settings), 6, 3, n_draws), dtype=np.float64)
        r2_acc = np.zeros((len(settings), 3, 6, 3, n_draws), dtype=np.float64)

        for d0 in range(0, n_draws, BATCH):
            d1 = min(n_draws, d0 + BATCH)
            nd = d1 - d0
            resid_b = _gen_corr_batch(d0, d1, Lt, Lr, namespace="reference")
            Y_l, V_l, Yev_l, Yevc_l, sdy_l, vary_l = [], [], [], [], [], []
            for tch, snr_name in settings:
                snr = float(rc.SNR_LEVELS[snr_name])
                Yb = math.sqrt(snr / (1.0 + snr)) * teachers[f"{tch}|shared"][None] + math.sqrt(1.0 / (1.0 + snr)) * resid_b
                Vb = np.empty((10, nd, 64), dtype=np.float64)
                for u in range(10):
                    vv = Yb[:, u_core[u], :, :].reshape(nd, -1, 64).var(axis=1, ddof=0)
                    Vb[u] = np.where(vv <= 1e-30, 1.0, vv)
                Yev = Yb[:, eval_idx]
                Yevc = Yev - Yev.mean(axis=2, keepdims=True)
                vy = (Yevc * Yevc).mean(axis=2)
                Y_l.append(Yb); V_l.append(Vb); Yev_l.append(Yev); Yevc_l.append(Yevc)
                vary_l.append(np.where(vy <= 1e-24, 1.0, vy))
                sdy_l.append(np.sqrt(np.maximum(vy, 0.0)))

            for al in allocs:
                u = al["universe"]
                li = LABELS.index(al["label"])
                X_tr = X_all[al["train_pid_idx"], al["train_frame_idx"], :]
                X_tr_z, mu, sd = _std_ddof0(X_tr)
                ev_o, U_o = _gram_eigh(X_tr_z)
                K_ev_U = (((X_ev_raw - mu) / sd) @ X_tr_z.T) @ U_o
                X_ev_off = (X_all[eval_idx] - X_ev_mu_p + mu[None, None, :]).reshape(-1, X_all.shape[2])
                K_off_U = (((X_ev_off - mu) / sd) @ X_tr_z.T) @ U_o
                a_c = _bisect_df_alpha_norm(ev_o, 360, 0.01)

                fold_W = []
                for f in al["folds"]:
                    fr, vr = f["fit_rows"], f["validation_rows"]
                    Xf_z, fmu, fsd = _std_ddof0(X_tr[fr])
                    ev_f, Uf = _gram_eigh(Xf_z)
                    Kv_U = (((X_tr[vr] - fmu) / fsd) @ Xf_z.T) @ Uf
                    sh_f = 1.0 / (ev_f[None, :] + (ALPHA_GRID * float(fr.size))[:, None])
                    fold_W.append((fr, vr, np.einsum("vk,ak,fk->avf", Kv_U, sh_f, Uf, optimize=True)))

                for si in range(len(settings)):
                    Y_tr = Y_l[si][:, al["train_pid_idx"], al["train_frame_idx"], :]
                    yb = Y_tr.mean(axis=1)
                    Y_tr_c = (Y_tr - yb[:, None, :]).transpose(1, 0, 2).reshape(360, nd * 64)
                    V_ch = V_l[si][u]

                    fl_r = np.zeros((3, N_ALPHA, nd, 64), dtype=np.float64)
                    for fi, (fr, vr, W_f) in enumerate(fold_W):
                        yf = Y_tr[:, fr, :]
                        ym = yf.mean(axis=1, keepdims=True)
                        yf_c = (yf - ym).transpose(1, 0, 2).reshape(fr.size, nd * 64)
                        yv_d = Y_tr[:, vr, :].transpose(1, 0, 2).reshape(vr.size, nd * 64) - ym.reshape(1, nd * 64)
                        fl_r[fi] = ((yv_d[None] - W_f @ yf_c) ** 2).mean(axis=1).reshape(N_ALPHA, nd, 64)

                    m_r = fl_r.mean(axis=0)
                    se_r = fl_r.std(axis=0, ddof=1) / math.sqrt(3.0)
                    ia_r = np.argmin(m_r, axis=0)
                    dg, rg_ = np.meshgrid(np.arange(nd), np.arange(64), indexing="ij")
                    i1_r = N_ALPHA - 1 - np.argmax((m_r <= (m_r[ia_r, dg, rg_] + se_r[ia_r, dg, rg_])[None] + 1e-15)[::-1], axis=0)

                    fl_g = (fl_r / V_ch[None, None]).mean(axis=3)
                    m_g = fl_g.mean(axis=0)
                    se_g = fl_g.std(axis=0, ddof=1) / math.sqrt(3.0)
                    ia_g = np.argmin(m_g, axis=0)
                    i1_g = N_ALPHA - 1 - np.argmax((m_g <= (m_g[ia_g, np.arange(nd)] + se_g[ia_g, np.arange(nd)])[None] + 1e-15)[::-1], axis=0)

                    UtY = (U_o.T @ Y_tr_c).reshape(ev_o.size, nd, 64)
                    Yev, Yevc, vy_s, sdy = Yev_l[si], Yevc_l[si], vary_l[si], sdy_l[si]
                    z_nm = ((Yev ** 2).mean(axis=2) / V_ch[:, None]).mean(axis=(1, 2))
                    tm_nm = (((Yev - yb[:, None, None]) ** 2).mean(axis=2) / V_ch[:, None]).mean(axis=(1, 2))
                    z_pc = ((Yevc ** 2).mean(axis=2) / V_ch[:, None]).mean(axis=(1, 2))

                    idx_map = {0: ia_r, 1: i1_r, 2: np.broadcast_to(ia_g[:, None], (nd, 64)), 5: np.broadcast_to(i1_g[:, None], (nd, 64))}
                    Po_a = np.empty((6, nd, 13, 120, 64), dtype=np.float64)
                    Pf_a = np.empty((6, nd, 13, 120, 64), dtype=np.float64)
                    for ag in range(N_ALPHA):
                        md = {ai_: (arr == ag) for ai_, arr in idx_map.items() if (arr == ag).any()}
                        if not md:
                            continue
                        fac = 1.0 / (ev_o + float(ALPHA_GRID[ag]) * 360.0)
                        Wu = (fac[:, None, None] * UtY).reshape(ev_o.size, nd * 64)
                        Po = (K_ev_U @ Wu).reshape(13, 120, nd, 64).transpose(2, 0, 1, 3)
                        Pf = (K_off_U @ Wu).reshape(13, 120, nd, 64).transpose(2, 0, 1, 3)
                        for ai_, m in md.items():
                            dd_i, rr_i = np.where(m)
                            Po_a[ai_, dd_i, :, :, rr_i] = Po[dd_i, :, :, rr_i]
                            Pf_a[ai_, dd_i, :, :, rr_i] = Pf[dd_i, :, :, rr_i]
                    for ai_, av in ((3, a_c), (4, 100.0)):
                        fac = 1.0 / (ev_o + av * 360.0)
                        Wu = (fac[:, None, None] * UtY).reshape(ev_o.size, nd * 64)
                        Po_a[ai_] = (K_ev_U @ Wu).reshape(13, 120, nd, 64).transpose(2, 0, 1, 3)
                        Pf_a[ai_] = (K_off_U @ Wu).reshape(13, 120, nd, 64).transpose(2, 0, 1, 3)

                    for ai_ in range(6):
                        Po = Po_a[ai_] + yb[:, None, None]
                        Pf = Pf_a[ai_] + yb[:, None, None]
                        Poc = Po - Po.mean(axis=2, keepdims=True)
                        den = np.sqrt(np.maximum((Poc * Poc).mean(axis=2), 0.0)) * sdy
                        r_acc[si, ai_, li, d0:d1] += np.where(den > 1e-24, (Poc * Yevc).mean(axis=2) / np.where(den > 1e-24, den, 1.0), 0.0).mean(axis=(1, 2))
                        for mi, (Pm, Ym, zm, tm) in enumerate(((Po, Yev, z_nm, tm_nm), (Pf, Yev, z_nm, tm_nm), (Poc, Yevc, z_pc, z_pc))):
                            mp = ((Ym - Pm) ** 2).mean(axis=2)
                            nmd = (mp / V_ch[:, None]).mean(axis=(1, 2))
                            nmse_acc[si, mi, ai_, li, d0:d1] += nmd
                            iz_acc[si, mi, ai_, li, d0:d1] += (zm - nmd)
                            it_acc[si, mi, ai_, li, d0:d1] += (tm - nmd)
                            r2_acc[si, mi, ai_, li, d0:d1] += (1.0 - mp / vy_s).mean(axis=(1, 2))
            print(f"[exp2-p2] {rep} batch {d0}..{d1}/{n_draws} ({time.time()-t0:.1f}s)", flush=True)

        nmse_acc /= 120.0; iz_acc /= 120.0; it_acc /= 120.0; r_acc /= 120.0; r2_acc /= 120.0
        for si, (tch, snr_name) in enumerate(settings):
            def _u(mi: int, ai: int, li: int) -> bool:
                izv, itv = iz_acc[si, mi, ai, li], it_acc[si, mi, ai, li]
                return bool((izv.mean() - Z95 * izv.std(ddof=1) / math.sqrt(n_draws) > 0) and
                            (itv.mean() - Z95 * itv.std(ddof=1) / math.sqrt(n_draws) > 0) and
                            (r_acc[si, ai, li].mean() > 0) and (r2_acc[si, mi, ai, li].mean() > 0))
            for mi, mname in enumerate(("orig", "offset", "pc")):
                for an, bn in PAIRS:
                    ia, ib = ARMS_6.index(an), ARMS_6.index(bn)
                    ma, mb = nmse_acc[si, mi, ia].mean(axis=1), nmse_acc[si, mi, ib].mean(axis=1)
                    ga, gb = float(ma[0] - ma[2]), float(mb[0] - mb[2])
                    pa = min(LABELS, key=lambda k: ma[LABELS.index(k)])
                    pb = min(LABELS, key=lambda k: mb[LABELS.index(k)])
                    u_str = int(all(_u(mi, ia, li) and _u(mi, ib, li) for li in range(3)))
                    rev = int((ga * gb < 0) and (pa != pb))
                    rab = float((mb[LABELS.index(pa)] - mb[LABELS.index(pb)]) / mb[LABELS.index(pb)]) * 100.0
                    rba = float((ma[LABELS.index(pb)] - ma[LABELS.index(pa)]) / ma[LABELS.index(pa)]) * 100.0
                    out_rows.append({
                        "rep": rep, "teacher": tch, "snr_stratum": snr_name, "mode": mname,
                        "arm_a": an, "arm_b": bn, "ga": ga, "gb": gb, "pref_a": pa, "pref_b": pb,
                        "strict_rev": rev, "stringent_useful": u_str,
                        "regret_ab_pct": rab, "regret_ba_pct": rba, "max_regret_pct": max(rab, rba),
                    })

    _write_csv(HERE / "R18X_PER_ROI_SYNTHETIC.csv", out_rows)
    n_ur = sum(1 for r in out_rows if r["mode"] == "orig" and r["stringent_useful"] and r["strict_rev"] and "ROI" in (r["arm_a"] + r["arm_b"]))
    print(f"[exp2-p2] DONE in {time.time()-t0:.1f}s | orig stringent useful reversals involving ROI-alpha: {n_ur}", flush=True)


def main() -> int:
    _part1_real_ds007216()
    if "--part1-only" not in sys.argv:
        _part2_synthetic_per_roi()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

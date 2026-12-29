#!/usr/bin/env python3
"""ICME-R18X-R Exp 1 Part 3: EXACT D_PRIMARY=500 draws replay of the 3 useful
synthetic teacher-SNR settings on F1, comparing NMSE vs temporal Pearson r.

Uses 5 workers (100 exact R12H 'test' residual draws per worker, <= 450 MB/worker).
Each worker computes each of the 360 allocations' dual-Gram geometry ONCE and
evaluates its 100 draws across all 3 settings in a single vectorized pass.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import concurrent.futures
import csv
import math
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R10_DIR = WT / "pilot/transfer/icme_r10"
R12H_DIR = WT / "pilot/transfer/icme_r12h"
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))

for d in (str(R10_DIR), str(R12H_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r12h_common as rc  # noqa: E402
import r12h_generator as rg  # noqa: E402

LABELS = ("N3", "N6", "N9")
SYN_ARMS = ("A", "C_rho0.01", "fixed_norm100", "CV_1SE")
SYN_PAIRS = (
    ("A", "C_rho0.01"), ("A", "fixed_norm100"), ("A", "CV_1SE"),
    ("C_rho0.01", "fixed_norm100"), ("C_rho0.01", "CV_1SE"), ("fixed_norm100", "CV_1SE"),
)
SETTINGS = [("common_balanced", "strong"), ("F1_planted", "moderate"), ("F1_planted", "strong")]
ALPHA_GRID = np.asarray(rc.ALPHA_GRID, dtype=np.float64)
N_ALPHA = ALPHA_GRID.size
N_DRAWS = rc.D_PRIMARY  # 500 exact draws
N_WORKERS = int(os.environ.get("R18X_WORKERS", "5"))


def _std_ddof0(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0, ddof=0) <= 1e-12, 1.0, X.std(axis=0, ddof=0))
    return (X - mu) / sd, mu, sd


def _svd_stable(X_z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        return np.linalg.svd(X_z, full_matrices=False)
    except np.linalg.LinAlgError:
        import scipy.linalg
        return scipy.linalg.svd(X_z, full_matrices=False, lapack_driver="gesvd")


def _bisect_df_alpha(ev: np.ndarray, target_df: float) -> float:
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
    return math.exp(0.5 * (llo + lhi))


def _worker(args: tuple[int, int, int]) -> tuple[int, int, np.ndarray, np.ndarray]:
    wid, d0, d1 = args
    nd = d1 - d0
    t0 = time.time()
    bundle = rg.load_bundle(reps=("C1", "C2", "F1", "F2"))
    teachers = rg.build_teacher_signals(bundle["features"])
    X_all = bundle["features"]["F1"].copy()
    bundle["features"].clear()
    eval_idx = bundle["eval_indices"]
    u_core = bundle["universe_core"]
    allocs = bundle["allocations"]
    X_ev_raw = X_all[eval_idx].reshape(-1, X_all.shape[2])

    Rt, Rr = rg.residual_covariances()
    Lt, Lr = rg._chol_psd(Rt), rg._chol_psd(Rr)
    resid_b = np.empty((nd, rc.N_PARTICIPANTS, rc.FRAMES, rc.Q_ROIS), dtype=np.float64)
    for i, d in enumerate(range(d0, d1)):
        rng = np.random.default_rng(rc.seed63(f"r12h-resid|test|correlated|{d}"))
        Z = rng.standard_normal((rc.N_PARTICIPANTS, rc.FRAMES, rc.Q_ROIS))
        E = np.einsum("ij,pjk,lk->pil", Lt, Z, Lr, optimize=True)
        resid_b[i] = E / max(float(np.sqrt(np.mean(E * E))), 1e-30)

    # Precompute Y_list for this worker's 100 draws (only 141 MB per setting -> 423 MB? Better: loop setting outer OR use 25-draw sub-batches!)
    nmse_sum = np.zeros((len(SETTINGS), 4, 3, nd), dtype=np.float64)
    r_sum = np.zeros((len(SETTINGS), 4, 3, nd), dtype=np.float64)
    SUB = 25

    for al_i, al in enumerate(allocs):
        u = al["universe"]
        li = LABELS.index(al["label"])
        X_tr = X_all[al["train_pid_idx"], al["train_frame_idx"], :]
        X_tr_z, mu, sd = _std_ddof0(X_tr)
        U, s, Vt = _svd_stable(X_tr_z)
        s2 = s * s
        Q_ev = ((X_ev_raw - mu) / sd) @ Vt.T
        a_c = _bisect_df_alpha(s2, rc.FIXED_DF_RHO * 360.0)

        fold_W = []
        for f in al["folds"]:
            fr, vr = f["fit_rows"], f["validation_rows"]
            Xf_z, fmu, fsd = _std_ddof0(X_tr[fr])
            Uf, sf, Vtf = _svd_stable(Xf_z)
            Q_v = ((X_tr[vr] - fmu) / fsd) @ Vtf.T
            sh_f = sf[None, :] / ((sf * sf)[None, :] + (ALPHA_GRID * float(fr.size))[:, None])
            fold_W.append((fr, vr, np.einsum("vk,ak,fk->avf", Q_v, sh_f, Uf, optimize=True)))

        tp, tf = al["train_pid_idx"], al["train_frame_idx"]
        for si, (tch, snr_name) in enumerate(SETTINGS):
            snr = float(rc.SNR_LEVELS[snr_name])
            cs, ce = math.sqrt(snr / (1.0 + snr)), math.sqrt(1.0 / (1.0 + snr))
            sig = teachers[f"{tch}|shared"]
            for s0 in range(0, nd, SUB):
                s1 = min(nd, s0 + SUB)
                ns = s1 - s0
                Yb = cs * sig[None] + ce * resid_b[s0:s1]
                vv = Yb[:, u_core[u], :, :].reshape(ns, -1, 64).var(axis=1, ddof=0)
                V_ch = np.where(vv <= 1e-30, 1.0, vv)
                Yev = Yb[:, eval_idx]
                Yevc = Yev - Yev.mean(axis=2, keepdims=True)
                sdy = np.sqrt(np.maximum((Yevc * Yevc).mean(axis=2), 0.0))

                Y_tr = Yb[:, tp, tf, :]
                yb = Y_tr.mean(axis=1)
                Y_tr_c = (Y_tr - yb[:, None, :]).transpose(1, 0, 2).reshape(360, ns * 64)

                fl = np.zeros((3, N_ALPHA, ns), dtype=np.float64)
                for fi, (fr, vr, W_f) in enumerate(fold_W):
                    yf = Y_tr[:, fr, :]
                    ym = yf.mean(axis=1, keepdims=True)
                    yvar_fit = np.where(yf.var(axis=1, ddof=0) <= 1e-30, 1.0, yf.var(axis=1, ddof=0))
                    yf_c = (yf - ym).transpose(1, 0, 2).reshape(fr.size, ns * 64)
                    yv_d = Y_tr[:, vr, :].transpose(1, 0, 2).reshape(vr.size, ns * 64) - ym.reshape(1, ns * 64)
                    fl[fi] = (((yv_d[None] - W_f @ yf_c) ** 2).mean(axis=1).reshape(N_ALPHA, ns, 64) / yvar_fit[None]).mean(axis=2)
                mc = fl.mean(axis=0)
                se = fl.std(axis=0, ddof=1) / math.sqrt(3.0)
                ia = np.argmin(mc, axis=0)
                i1 = N_ALPHA - 1 - np.argmax((mc <= (mc[ia, np.arange(ns)] + se[ia, np.arange(ns)])[None] + 1e-15)[::-1], axis=0)

                UtY = U.T @ Y_tr_c
                a_mat = np.empty((4, ns), dtype=np.float64)
                a_mat[0] = ALPHA_GRID[ia] * 360.0
                a_mat[1] = a_c
                a_mat[2] = 100.0 * 360.0
                a_mat[3] = ALPHA_GRID[i1] * 360.0

                for ai in range(4):
                    if ai in (1, 2):
                        sh = s / (s2 + a_mat[ai, 0])
                        P_c = (Q_ev @ (sh[:, None] * UtY)).reshape(13, 120, ns, 64).transpose(2, 0, 1, 3)
                    else:
                        sh = s[None] / (s2[None] + a_mat[ai, :, None])
                        sc = (sh[:, :, None] * UtY.reshape(s.size, ns, 64).transpose(1, 0, 2)).transpose(1, 0, 2).reshape(s.size, ns * 64)
                        P_c = (Q_ev @ sc).reshape(13, 120, ns, 64).transpose(2, 0, 1, 3)
                    P = P_c + yb[:, None, None]
                    mse_p = ((Yev - P) ** 2).mean(axis=2)
                    nmse_sum[si, ai, li, s0:s1] += (mse_p / V_ch[:, None]).mean(axis=(1, 2))
                    Pcc = P - P.mean(axis=2, keepdims=True)
                    den = np.sqrt(np.maximum((Pcc * Pcc).mean(axis=2), 0.0)) * sdy
                    r_sum[si, ai, li, s0:s1] += np.where(den > 1e-24, (Pcc * Yevc).mean(axis=2) / np.where(den > 1e-24, den, 1.0), 0.0).mean(axis=(1, 2))

        if (al_i + 1) % 90 == 0:
            print(f"[w{wid} {d0}..{d1}] {al_i+1}/360 ({time.time()-t0:.1f}s)", flush=True)
    return d0, d1, nmse_sum, r_sum


def main() -> int:
    t0 = time.time()
    step = N_DRAWS // N_WORKERS
    tasks = [(i, i * step, N_DRAWS if i == N_WORKERS - 1 else (i + 1) * step) for i in range(N_WORKERS)]
    nmse_tot = np.zeros((len(SETTINGS), 4, 3, N_DRAWS), dtype=np.float64)
    r_tot = np.zeros((len(SETTINGS), 4, 3, N_DRAWS), dtype=np.float64)
    with concurrent.futures.ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for d0, d1, ns, rs in ex.map(_worker, tasks):
            nmse_tot[:, :, :, d0:d1] = ns
            r_tot[:, :, :, d0:d1] = rs

    r12iv = list(csv.DictReader(open(WT / "pilot/transfer/icme_r12i_v/R12I_V_ORIGINAL_6_STRINGENT_REVERSALS.csv", encoding="utf-8")))
    max_diff = 0.0
    out_rows = []
    for si, (tch, snr_name) in enumerate(SETTINGS):
        nmse_m = (nmse_tot[si] / 120.0).mean(axis=2)
        r_m = (r_tot[si] / 120.0).mean(axis=2)
        cond_str = f"{tch}|shared|correlated|{snr_name}"
        for an, bn in SYN_PAIRS:
            ia, ib = SYN_ARMS.index(an), SYN_ARMS.index(bn)
            ga_n, gb_n = float(nmse_m[ia, 0] - nmse_m[ia, 2]), float(nmse_m[ib, 0] - nmse_m[ib, 2])
            pa_n = min(LABELS, key=lambda k: nmse_m[ia, LABELS.index(k)])
            pb_n = min(LABELS, key=lambda k: nmse_m[ib, LABELS.index(k)])
            rev_n = int((ga_n * gb_n < 0) and (pa_n != pb_n))
            rab_n = float((nmse_m[ib, LABELS.index(pa_n)] - nmse_m[ib, LABELS.index(pb_n)]) / nmse_m[ib, LABELS.index(pb_n)]) * 100.0
            rba_n = float((nmse_m[ia, LABELS.index(pb_n)] - nmse_m[ia, LABELS.index(pa_n)]) / nmse_m[ia, LABELS.index(pa_n)]) * 100.0

            ga_r, gb_r = float(r_m[ia, 2] - r_m[ia, 0]), float(r_m[ib, 2] - r_m[ib, 0])
            pa_r = max(LABELS, key=lambda k: r_m[ia, LABELS.index(k)])
            pb_r = max(LABELS, key=lambda k: r_m[ib, LABELS.index(k)])
            rev_r = int((ga_r * gb_r < 0) and (pa_r != pb_r))
            rab_r = float((r_m[ib, LABELS.index(pb_r)] - r_m[ib, LABELS.index(pa_r)]) / max(abs(r_m[ib, LABELS.index(pb_r)]), 1e-30)) * 100.0
            rba_r = float((r_m[ia, LABELS.index(pa_r)] - r_m[ia, LABELS.index(pb_r)]) / max(abs(r_m[ia, LABELS.index(pa_r)]), 1e-30)) * 100.0

            ref = next((x for x in r12iv if x["condition"] == cond_str and x["arm_a"] == an and x["arm_b"] == bn), None)
            if ref is not None:
                max_diff = max(max_diff, abs(ga_n - float(ref["ga_orig"])), abs(gb_n - float(ref["gb_orig"])))

            out_rows.append({
                "condition": cond_str, "teacher": tch, "snr_stratum": snr_name,
                "arm_a": an, "arm_b": bn, "in_r12iv_6_reversals": int(ref is not None),
                "n_draws": N_DRAWS,
                "ga_nmse": ga_n, "gb_nmse": gb_n, "pref_a_nmse": pa_n, "pref_b_nmse": pb_n, "strict_rev_nmse": rev_n,
                "regret_ab_nmse_pct": rab_n, "regret_ba_nmse_pct": rba_n,
                "ga_r": ga_r, "gb_r": gb_r, "pref_a_r": pa_r, "pref_b_r": pb_r, "strict_rev_r": rev_r,
                "regret_ab_r_pct": rab_r, "regret_ba_r_pct": rba_r,
                "r_a_N3": float(r_m[ia, 0]), "r_a_N6": float(r_m[ia, 1]), "r_a_N9": float(r_m[ia, 2]),
                "r_b_N3": float(r_m[ib, 0]), "r_b_N6": float(r_m[ib, 1]), "r_b_N9": float(r_m[ib, 2]),
            })

    with open(HERE / "R18X_SYNTHETIC_PEARSON_R_CHECK.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    n_rev_r = sum(r["strict_rev_r"] for r in out_rows if r["in_r12iv_6_reversals"])
    print(f"[exp1-p3-full500] DONE in {time.time()-t0:.1f}s | max |ga/gb - R12I_V| = {max_diff:.3e} | strict_rev_r among 6 = {n_rev_r}/6", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

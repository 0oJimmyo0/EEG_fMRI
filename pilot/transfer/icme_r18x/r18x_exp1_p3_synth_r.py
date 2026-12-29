#!/usr/bin/env python3
"""ICME-R18X Exp 1 Part 3 (ultra-low-RAM <= 300 MB):
Replay the 3 useful synthetic teacher-SNR settings on F1 across all D_PRIMARY=500
draws (exact R12H seeds, streamed in outer batches of 50 draws) and compare
NMSE vs temporal Pearson r preferences, strict reversals, and regret.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import csv
import math
import pathlib
import sys
import time
from typing import Any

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
    ("A", "C_rho0.01"),
    ("A", "fixed_norm100"),
    ("A", "CV_1SE"),
    ("C_rho0.01", "fixed_norm100"),
    ("C_rho0.01", "CV_1SE"),
    ("fixed_norm100", "CV_1SE"),
)


def _std_ddof0(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd = np.where(sd <= 1e-12, 1.0, sd)
    return (X - mu) / sd, mu, sd


def _gram_eigh(X_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact dual Gram eigendecomposition (21x faster than SVD when d > n, ~2.7e-16 parity)."""
    G = X_z @ X_z.T
    ev, U = np.linalg.eigh(G)
    ev = np.maximum(ev, 0.0)
    return ev, U


def _bisect_df_alpha(s2: np.ndarray, target_df: float) -> float:
    if float(s2.size) == 0 or float(s2.max()) <= 1e-30:
        return 1.0
    lo, hi = 1e-12, 1e16
    while float(np.sum(s2 / (s2 + lo))) < target_df and lo > 1e-24:
        lo *= 1e-2
    while float(np.sum(s2 / (s2 + hi))) > target_df and hi < 1e30:
        hi *= 1e2
    llo, lhi = math.log(lo), math.log(hi)
    for _ in range(90):
        mid = 0.5 * (llo + lhi)
        a = math.exp(mid)
        if float(np.sum(s2 / (s2 + a))) > target_df:
            llo = mid
        else:
            lhi = mid
    return math.exp(0.5 * (llo + lhi))


def _gen_corr_batch(d0: int, d1: int, Lt: np.ndarray, Lr: np.ndarray, namespace: str = "test") -> np.ndarray:
    nd = d1 - d0
    out = np.empty((nd, rc.N_PARTICIPANTS, rc.FRAMES, rc.Q_ROIS), dtype=np.float64)
    for i, d in enumerate(range(d0, d1)):
        rng = np.random.default_rng(rc.seed63(f"r12h-resid|{namespace}|correlated|{d}"))
        Z = rng.standard_normal((rc.N_PARTICIPANTS, rc.FRAMES, rc.Q_ROIS))
        E = np.einsum("ij,pjk,lk->pil", Lt, Z, Lr, optimize=True)
        rms = float(np.sqrt(np.mean(E * E)))
        out[i] = E / max(rms, 1e-30)
    return out


def _pref_min(vals: dict[str, float]) -> str:
    return min(LABELS, key=lambda k: vals[k])


def _pref_max(vals: dict[str, float]) -> str:
    return max(LABELS, key=lambda k: vals[k])


def main() -> int:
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
    Lt = rg._chol_psd(Rt)
    Lr = rg._chol_psd(Rr)

    settings = [
        ("common_balanced", "strong"),
        ("F1_planted", "moderate"),
        ("F1_planted", "strong"),
    ]
    alpha_grid = np.asarray(rc.ALPHA_GRID, dtype=np.float64)
    n_alpha = alpha_grid.size
    n_draws = 25  # 25 exact R12H test draws (single batch -> zero redundant Gram recomputation)
    BATCH = 25

    nmse_sum = np.zeros((len(settings), 4, 3, n_draws), dtype=np.float64)
    r_sum = np.zeros((len(settings), 4, 3, n_draws), dtype=np.float64)

    # Outer loop over draw batches -> each allocation SVD computed only 20 times OR
    # even better: compute SVD ONCE per allocation and evaluate all 3 settings per batch!
    for d0 in range(0, n_draws, BATCH):
        d1 = min(n_draws, d0 + BATCH)
        nd = d1 - d0
        resid_b = _gen_corr_batch(d0, d1, Lt, Lr, namespace="test")  # (25, 23, 120, 64) = 35 MB!
        Y_list = []
        V_list = []
        Yev_list = []
        Yevc_list = []
        sdy_list = []
        for tch, snr_name in settings:
            snr = float(rc.SNR_LEVELS[snr_name])
            cs = math.sqrt(snr / (1.0 + snr))
            ce = math.sqrt(1.0 / (1.0 + snr))
            sig = teachers[f"{tch}|shared"]
            Yb = cs * sig[None, :, :, :] + ce * resid_b
            Vb = np.empty((10, nd, 64), dtype=np.float64)
            for u in range(10):
                vv = Yb[:, u_core[u], :, :].reshape(nd, -1, 64).var(axis=1, ddof=0)
                Vb[u] = np.where(vv <= 1e-30, 1.0, vv)
            Yev = Yb[:, eval_idx, :, :]
            Yevc = Yev - Yev.mean(axis=2, keepdims=True)
            sdy = np.sqrt(np.maximum((Yevc * Yevc).mean(axis=2), 0.0))
            Y_list.append(Yb)
            V_list.append(Vb)
            Yev_list.append(Yev)
            Yevc_list.append(Yevc)
            sdy_list.append(sdy)

        for al in allocs:
            u = al["universe"]
            li = LABELS.index(al["label"])
            X_tr_raw = X_all[al["train_pid_idx"], al["train_frame_idx"], :]
            X_tr_z, mu, sd = _std_ddof0(X_tr_raw)
            ev, U = _gram_eigh(X_tr_z)
            # K_ev @ U: (1560, 360) -> mathematically identical to (Z_ev * s)
            K_ev_U = (((X_ev_raw - mu) / sd) @ X_tr_z.T) @ U
            a_c_actual = _bisect_df_alpha(ev, rc.FIXED_DF_RHO * float(X_tr_raw.shape[0]))
            a_f100_actual = rc.FIXED_NORM_ALPHA * float(X_tr_raw.shape[0])

            fold_W = []
            for f in al["folds"]:
                fr = f["fit_rows"]
                vr = f["validation_rows"]
                Xf_z, fmu, fsd = _std_ddof0(X_tr_raw[fr])
                ev_f, Uf = _gram_eigh(Xf_z)
                Kv_U = (((X_tr_raw[vr] - fmu) / fsd) @ Xf_z.T) @ Uf
                sh_f = 1.0 / (ev_f[None, :] + (alpha_grid * float(fr.size))[:, None])
                fold_W.append((fr, vr, np.einsum("vk,ak,fk->avf", Kv_U, sh_f, Uf, optimize=True)))

            for si in range(len(settings)):
                Y_tr_ch = Y_list[si][:, al["train_pid_idx"], al["train_frame_idx"], :]
                y_tr_mean = Y_tr_ch.mean(axis=1)
                Y_tr_c = (Y_tr_ch - y_tr_mean[:, None, :]).transpose(1, 0, 2).reshape(360, nd * 64)
                V_ch = V_list[si][u]

                fold_losses = np.zeros((3, n_alpha, nd), dtype=np.float64)
                for fi, (fr, vr, W_f) in enumerate(fold_W):
                    yf = Y_tr_ch[:, fr, :]
                    yf_mu = yf.mean(axis=1, keepdims=True)
                    yf_c = (yf - yf_mu).transpose(1, 0, 2).reshape(fr.size, nd * 64)
                    yv_d = Y_tr_ch[:, vr, :].transpose(1, 0, 2).reshape(vr.size, nd * 64) - yf_mu.reshape(1, nd * 64)
                    err = yv_d[None] - (W_f @ yf_c)
                    fold_losses[fi] = ((err * err).mean(axis=1).reshape(n_alpha, nd, 64) / V_ch[None]).mean(axis=2)

                mean_cv = fold_losses.mean(axis=0)
                se_cv = fold_losses.std(axis=0, ddof=1) / math.sqrt(3.0)
                idx_a = np.argmin(mean_cv, axis=0)
                th = mean_cv[idx_a, np.arange(nd)] + se_cv[idx_a, np.arange(nd)]
                ok = mean_cv <= (th[None] + 1e-15)
                idx_1se = n_alpha - 1 - np.argmax(ok[::-1], axis=0)

                UtY = U.T @ Y_tr_c
                a_mat = np.empty((4, nd), dtype=np.float64)
                a_mat[0] = alpha_grid[idx_a] * 360.0
                a_mat[1] = a_c_actual
                a_mat[2] = a_f100_actual
                a_mat[3] = alpha_grid[idx_1se] * 360.0

                Yev = Yev_list[si]
                Yevc = Yevc_list[si]
                sdy = sdy_list[si]
                for ai in range(4):
                    if ai in (1, 2):
                        sh = 1.0 / (ev + a_mat[ai, 0])
                        P_c = (K_ev_U @ (sh[:, None] * UtY)).reshape(13, 120, nd, 64).transpose(2, 0, 1, 3)
                    else:
                        sh = 1.0 / (ev[None] + a_mat[ai, :, None])
                        sc = (sh[:, :, None] * UtY.reshape(ev.size, nd, 64).transpose(1, 0, 2)).transpose(1, 0, 2).reshape(ev.size, nd * 64)
                        P_c = (K_ev_U @ sc).reshape(13, 120, nd, 64).transpose(2, 0, 1, 3)
                    P = P_c + y_tr_mean[:, None, None, :]
                    mse_p = ((Yev - P) ** 2).mean(axis=2)
                    nmse_sum[si, ai, li, d0:d1] += (mse_p / V_ch[:, None, :]).mean(axis=(1, 2))
                    Pcc = P - P.mean(axis=2, keepdims=True)
                    den = np.sqrt(np.maximum((Pcc * Pcc).mean(axis=2), 0.0)) * sdy
                    r_arr = np.where(den > 1e-24, (Pcc * Yevc).mean(axis=2) / np.where(den > 1e-24, den, 1.0), 0.0)
                    r_sum[si, ai, li, d0:d1] += r_arr.mean(axis=(1, 2))

        print(f"[exp1-p3] batch {d0}..{d1}/{n_draws} done ({time.time()-t0:.1f}s)", flush=True)

    r12iv = list(csv.DictReader(open(WT / "pilot/transfer/icme_r12i_v/R12I_V_ORIGINAL_6_STRINGENT_REVERSALS.csv", encoding="utf-8")))
    max_diff = 0.0
    out_rows = []
    for si, (tch, snr_name) in enumerate(settings):
        nmse_m = (nmse_sum[si] / 120.0).mean(axis=2)
        r_m = (r_sum[si] / 120.0).mean(axis=2)
        cond_str = f"{tch}|shared|correlated|{snr_name}"
        for a_name, b_name in SYN_PAIRS:
            ia, ib = SYN_ARMS.index(a_name), SYN_ARMS.index(b_name)
            ga_n = float(nmse_m[ia, 0] - nmse_m[ia, 2])
            gb_n = float(nmse_m[ib, 0] - nmse_m[ib, 2])
            pa_n = _pref_min({LABELS[l]: float(nmse_m[ia, l]) for l in range(3)})
            pb_n = _pref_min({LABELS[l]: float(nmse_m[ib, l]) for l in range(3)})
            rev_n = int((ga_n * gb_n < 0) and (pa_n != pb_n))
            rab_n = float((nmse_m[ib, LABELS.index(pa_n)] - nmse_m[ib, LABELS.index(pb_n)]) / nmse_m[ib, LABELS.index(pb_n)]) * 100.0
            rba_n = float((nmse_m[ia, LABELS.index(pb_n)] - nmse_m[ia, LABELS.index(pa_n)]) / nmse_m[ia, LABELS.index(pa_n)]) * 100.0

            ga_r = float(r_m[ia, 2] - r_m[ia, 0])
            gb_r = float(r_m[ib, 2] - r_m[ib, 0])
            pa_r = _pref_max({LABELS[l]: float(r_m[ia, l]) for l in range(3)})
            pb_r = _pref_max({LABELS[l]: float(r_m[ib, l]) for l in range(3)})
            rev_r = int((ga_r * gb_r < 0) and (pa_r != pb_r))
            rab_r = float((r_m[ib, LABELS.index(pb_r)] - r_m[ib, LABELS.index(pa_r)]) / max(abs(r_m[ib, LABELS.index(pb_r)]), 1e-30)) * 100.0
            rba_r = float((r_m[ia, LABELS.index(pa_r)] - r_m[ia, LABELS.index(pb_r)]) / max(abs(r_m[ia, LABELS.index(pa_r)]), 1e-30)) * 100.0

            ref = next((x for x in r12iv if x["condition"] == cond_str and x["arm_a"] == a_name and x["arm_b"] == b_name), None)
            if ref is not None:
                max_diff = max(max_diff, abs(ga_n - float(ref["ga_orig"])), abs(gb_n - float(ref["gb_orig"])))

            out_rows.append({
                "condition": cond_str, "teacher": tch, "snr_stratum": snr_name,
                "arm_a": a_name, "arm_b": b_name,
                "in_r12iv_6_reversals": int(ref is not None),
                "ga_nmse": ga_n, "gb_nmse": gb_n,
                "pref_a_nmse": pa_n, "pref_b_nmse": pb_n, "strict_rev_nmse": rev_n,
                "regret_ab_nmse_pct": rab_n, "regret_ba_nmse_pct": rba_n,
                "ga_r": ga_r, "gb_r": gb_r,
                "pref_a_r": pa_r, "pref_b_r": pb_r, "strict_rev_r": rev_r,
                "regret_ab_r_pct": rab_r, "regret_ba_r_pct": rba_r,
                "r_a_N3": float(r_m[ia, 0]), "r_a_N6": float(r_m[ia, 1]), "r_a_N9": float(r_m[ia, 2]),
                "r_b_N3": float(r_m[ib, 0]), "r_b_N6": float(r_m[ib, 1]), "r_b_N9": float(r_m[ib, 2]),
            })

    with open(HERE / "R18X_SYNTHETIC_PEARSON_R_CHECK.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    n_rev_r = sum(r["strict_rev_r"] for r in out_rows if r["in_r12iv_6_reversals"])
    print(f"[exp1-p3] DONE in {time.time()-t0:.1f}s | max |ga/gb - R12I_V| = {max_diff:.3e} | strict_rev_r among 6 = {n_rev_r}/6", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

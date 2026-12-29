#!/usr/bin/env python3
"""ICME-R18X Exp 2 Part 2 (Ultra-low-RAM <= 450 MB, exact dual-Gram):
Per-ROI alpha_r check on the 3 useful synthetic teacher-SNR settings (F1 and C1)
under orig, feature-offset removed, and prediction centered modes across
D_REFERENCE=200 disjoint reference draws (outer batches of 10 draws).
Saves R18X_PER_ROI_SYNTHETIC.csv.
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

ALPHA_GRID = np.asarray(rc.ALPHA_GRID, dtype=np.float64)
N_ALPHA = ALPHA_GRID.size
LABELS = ("N3", "N6", "N9")
Z95 = 1.959963984540054


def _std_ddof0(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0, ddof=0) <= 1e-12, 1.0, X.std(axis=0, ddof=0))
    return (X - mu) / sd, mu, sd


def _gram_eigh(X_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ev, U = np.linalg.eigh(X_z @ X_z.T)
    return np.maximum(ev, 0.0), U


def _bisect_df_alpha_norm(ev: np.ndarray, n_tr: int, target_rho: float) -> float:
    target_df = target_rho * float(n_tr)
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


def _gen_corr_batch(d0: int, d1: int, Lt: np.ndarray, Lr: np.ndarray) -> np.ndarray:
    nd = d1 - d0
    out = np.empty((nd, rc.N_PARTICIPANTS, rc.FRAMES, rc.Q_ROIS), dtype=np.float64)
    for i, d in enumerate(range(d0, d1)):
        rng = np.random.default_rng(rc.seed63(f"r12h-resid|reference|correlated|{d}"))
        Z = rng.standard_normal((rc.N_PARTICIPANTS, rc.FRAMES, rc.Q_ROIS))
        E = np.einsum("ij,pjk,lk->pil", Lt, Z, Lr, optimize=True)
        out[i] = E / max(float(np.sqrt(np.mean(E * E))), 1e-30)
    return out


def main() -> int:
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
    n_draws = 25  # 25 exact disjoint R12H reference draws (single batch -> zero redundant Gram recomputation)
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
            resid_b = _gen_corr_batch(d0, d1, Lt, Lr)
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

    with open(HERE / "R18X_PER_ROI_SYNTHETIC.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    n_ur = sum(1 for r in out_rows if r["mode"] == "orig" and r["stringent_useful"] and r["strict_rev"] and "ROI" in (r["arm_a"] + r["arm_b"]))
    print(f"[exp2-p2] DONE in {time.time()-t0:.1f}s | orig stringent useful reversals involving ROI-alpha: {n_ur}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

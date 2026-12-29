#!/usr/bin/env python3
"""ICME-R18X-R Exp 2 Part 2: FULL D_REFERENCE=200 disjoint R12H reference draws
per-ROI alpha_r check on the 3 useful synthetic teacher-SNR settings (F1 and C1).

Parallelized across 5 workers (40 draws per worker in 20-draw sub-batches,
<= 600 MB/worker). Uses exact scipy.stats.t.ppf(0.975, df=n_draws - 1) and
exact SVD (avoiding Gram condition-number squaring at small alpha).
Overwrites R18X_PER_ROI_SYNTHETIC.csv.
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
from typing import Any

import numpy as np
from scipy import stats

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
SETTINGS = [("common_balanced", "strong"), ("F1_planted", "moderate"), ("F1_planted", "strong")]
N_DRAWS = rc.D_REFERENCE  # 200 exact disjoint reference draws
N_WORKERS = int(os.environ.get("R18X_WORKERS", "5"))
ARMS_6 = ("A_ROI", "CV_1SE_ROI", "A_global", "C_df", "F100", "CV_1SE_global")
PAIRS = (
    ("A_ROI", "C_df"), ("A_ROI", "F100"), ("A_ROI", "CV_1SE_ROI"),
    ("CV_1SE_ROI", "C_df"), ("CV_1SE_ROI", "F100"),
    ("A_global", "C_df"), ("A_global", "F100"),
    ("C_df", "CV_1SE_global"), ("F100", "CV_1SE_global"),
)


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


def _bisect_df_alpha_norm(s2: np.ndarray, n_tr: int, target_rho: float) -> float:
    target_df = target_rho * float(n_tr)
    lo, hi = 1e-12, 1e16
    while float(np.sum(s2 / (s2 + lo))) < target_df and lo > 1e-24:
        lo *= 1e-2
    while float(np.sum(s2 / (s2 + hi))) > target_df and hi < 1e30:
        hi *= 1e2
    llo, lhi = math.log(lo), math.log(hi)
    for _ in range(90):
        mid = 0.5 * (llo + lhi)
        if float(np.sum(s2 / (s2 + math.exp(mid)))) > target_df:
            llo = mid
        else:
            lhi = mid
    return math.exp(0.5 * (llo + lhi)) / float(n_tr)


def _worker(args: tuple[int, str, int, int]) -> tuple[str, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    wid, rep, d0, d1 = args
    nd = d1 - d0
    t0 = time.time()
    bundle = rg.load_bundle(reps=("C1", "C2", "F1", "F2"))
    teachers = rg.build_teacher_signals(bundle["features"])
    X_all = bundle["features"][rep].copy()
    bundle["features"].clear()
    eval_idx = bundle["eval_indices"]
    u_core = bundle["universe_core"]
    allocs = bundle["allocations"]
    X_ev_raw = X_all[eval_idx].reshape(-1, X_all.shape[2])
    X_ev_mu_p = X_all[eval_idx].mean(axis=1, keepdims=True)

    Rt, Rr = rg.residual_covariances()
    Lt, Lr = rg._chol_psd(Rt), rg._chol_psd(Rr)
    resid_b = np.empty((nd, rc.N_PARTICIPANTS, rc.FRAMES, rc.Q_ROIS), dtype=np.float64)
    for i, d in enumerate(range(d0, d1)):
        rng = np.random.default_rng(rc.seed63(f"r12h-resid|reference|correlated|{d}"))
        Z = rng.standard_normal((rc.N_PARTICIPANTS, rc.FRAMES, rc.Q_ROIS))
        E = np.einsum("ij,pjk,lk->pil", Lt, Z, Lr, optimize=True)
        resid_b[i] = E / max(float(np.sqrt(np.mean(E * E))), 1e-30)

    nmse_acc = np.zeros((len(SETTINGS), 3, 6, 3, nd), dtype=np.float64)
    iz_acc = np.zeros((len(SETTINGS), 3, 6, 3, nd), dtype=np.float64)
    it_acc = np.zeros((len(SETTINGS), 3, 6, 3, nd), dtype=np.float64)
    r_acc = np.zeros((len(SETTINGS), 6, 3, nd), dtype=np.float64)
    r2_acc = np.zeros((len(SETTINGS), 3, 6, 3, nd), dtype=np.float64)
    SUB = 20

    for al_i, al in enumerate(allocs):
        u = al["universe"]
        li = LABELS.index(al["label"])
        tp, tf = al["train_pid_idx"], al["train_frame_idx"]
        X_tr = X_all[tp, tf, :]
        X_tr_z, mu, sd = _std_ddof0(X_tr)
        U, s, Vt = _svd_stable(X_tr_z)
        s2 = s * s
        Q_ev = ((X_ev_raw - mu) / sd) @ Vt.T
        X_ev_off = (X_all[eval_idx] - X_ev_mu_p + mu[None, None, :]).reshape(-1, X_all.shape[2])
        Q_off = ((X_ev_off - mu) / sd) @ Vt.T
        a_c = _bisect_df_alpha_norm(s2, 360, 0.01)

        fold_W = []
        for f in al["folds"]:
            fr, vr = f["fit_rows"], f["validation_rows"]
            Xf_z, fmu, fsd = _std_ddof0(X_tr[fr])
            Uf, sf, Vtf = _svd_stable(Xf_z)
            Q_v = ((X_tr[vr] - fmu) / fsd) @ Vtf.T
            sh_f = sf[None, :] / ((sf * sf)[None, :] + (ALPHA_GRID * float(fr.size))[:, None])
            fold_W.append((fr, vr, np.einsum("vk,ak,fk->avf", Q_v, sh_f, Uf, optimize=True)))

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
                vy = (Yevc * Yevc).mean(axis=2)
                vy_s = np.where(vy <= 1e-24, 1.0, vy)
                sdy = np.sqrt(np.maximum(vy, 0.0))

                Y_tr = Yb[:, tp, tf, :]
                yb = Y_tr.mean(axis=1)
                Y_tr_c = (Y_tr - yb[:, None, :]).transpose(1, 0, 2).reshape(360, ns * 64)

                fl_r = np.zeros((3, N_ALPHA, ns, 64), dtype=np.float64)
                for fi, (fr, vr, W_f) in enumerate(fold_W):
                    yf = Y_tr[:, fr, :]
                    ym = yf.mean(axis=1, keepdims=True)
                    yf_c = (yf - ym).transpose(1, 0, 2).reshape(fr.size, ns * 64)
                    yv_d = Y_tr[:, vr, :].transpose(1, 0, 2).reshape(vr.size, ns * 64) - ym.reshape(1, ns * 64)
                    fl_r[fi] = ((yv_d[None] - W_f @ yf_c) ** 2).mean(axis=1).reshape(N_ALPHA, ns, 64)

                m_r = fl_r.mean(axis=0)
                se_r = fl_r.std(axis=0, ddof=1) / math.sqrt(3.0)
                ia_r = np.argmin(m_r, axis=0)
                dg, rg_ = np.meshgrid(np.arange(ns), np.arange(64), indexing="ij")
                i1_r = N_ALPHA - 1 - np.argmax((m_r <= (m_r[ia_r, dg, rg_] + se_r[ia_r, dg, rg_])[None] + 1e-15)[::-1], axis=0)

                fl_g = (fl_r / V_ch[None, None]).mean(axis=3)
                m_g = fl_g.mean(axis=0)
                se_g = fl_g.std(axis=0, ddof=1) / math.sqrt(3.0)
                ia_g = np.argmin(m_g, axis=0)
                i1_g = N_ALPHA - 1 - np.argmax((m_g <= (m_g[ia_g, np.arange(ns)] + se_g[ia_g, np.arange(ns)])[None] + 1e-15)[::-1], axis=0)

                UtY = (U.T @ Y_tr_c).reshape(s.size, ns, 64)
                z_nm = ((Yev ** 2).mean(axis=2) / V_ch[:, None]).mean(axis=(1, 2))
                tm_nm = (((Yev - yb[:, None, None]) ** 2).mean(axis=2) / V_ch[:, None]).mean(axis=(1, 2))
                z_pc = ((Yevc ** 2).mean(axis=2) / V_ch[:, None]).mean(axis=(1, 2))

                idx_map = {0: ia_r, 1: i1_r, 2: np.broadcast_to(ia_g[:, None], (ns, 64)), 5: np.broadcast_to(i1_g[:, None], (ns, 64))}
                Po_a = np.empty((6, ns, 13, 120, 64), dtype=np.float64)
                Pf_a = np.empty((6, ns, 13, 120, 64), dtype=np.float64)
                for ag in range(N_ALPHA):
                    md = {ai_: (arr == ag) for ai_, arr in idx_map.items() if (arr == ag).any()}
                    if not md:
                        continue
                    fac = s / (s2 + float(ALPHA_GRID[ag]) * 360.0)
                    Wu = (fac[:, None, None] * UtY).reshape(s.size, ns * 64)
                    Po = (Q_ev @ Wu).reshape(13, 120, ns, 64).transpose(2, 0, 1, 3)
                    Pf = (Q_off @ Wu).reshape(13, 120, ns, 64).transpose(2, 0, 1, 3)
                    for ai_, m in md.items():
                        dd_i, rr_i = np.where(m)
                        Po_a[ai_, dd_i, :, :, rr_i] = Po[dd_i, :, :, rr_i]
                        Pf_a[ai_, dd_i, :, :, rr_i] = Pf[dd_i, :, :, rr_i]
                for ai_, av in ((3, a_c), (4, 100.0)):
                    fac = s / (s2 + av * 360.0)
                    Wu = (fac[:, None, None] * UtY).reshape(s.size, ns * 64)
                    Po_a[ai_] = (Q_ev @ Wu).reshape(13, 120, ns, 64).transpose(2, 0, 1, 3)
                    Pf_a[ai_] = (Q_off @ Wu).reshape(13, 120, ns, 64).transpose(2, 0, 1, 3)

                for ai_ in range(6):
                    Po = Po_a[ai_] + yb[:, None, None]
                    Pf = Pf_a[ai_] + yb[:, None, None]
                    Poc = Po - Po.mean(axis=2, keepdims=True)
                    den = np.sqrt(np.maximum((Poc * Poc).mean(axis=2), 0.0)) * sdy
                    r_acc[si, ai_, li, s0:s1] += np.where(den > 1e-24, (Poc * Yevc).mean(axis=2) / np.where(den > 1e-24, den, 1.0), 0.0).mean(axis=(1, 2))
                    for mi, (Pm, Ym, zm, tm) in enumerate(((Po, Yev, z_nm, tm_nm), (Pf, Yev, z_nm, tm_nm), (Poc, Yevc, z_pc, z_pc))):
                        mp = ((Ym - Pm) ** 2).mean(axis=2)
                        nmd = (mp / V_ch[:, None]).mean(axis=(1, 2))
                        nmse_acc[si, mi, ai_, li, s0:s1] += nmd
                        iz_acc[si, mi, ai_, li, s0:s1] += (zm - nmd)
                        it_acc[si, mi, ai_, li, s0:s1] += (tm - nmd)
                        r2_acc[si, mi, ai_, li, s0:s1] += (1.0 - mp / vy_s).mean(axis=(1, 2))

        if (al_i + 1) % 120 == 0:
            print(f"[{rep} w{wid} {d0}..{d1}] {al_i+1}/360 ({time.time()-t0:.1f}s)", flush=True)
    return rep, d0, d1, nmse_acc, iz_acc, it_acc, r_acc, r2_acc


def main() -> int:
    t0 = time.time()
    tcrit = float(stats.t.ppf(0.975, df=N_DRAWS - 1))
    step = N_DRAWS // N_WORKERS
    out_rows: list[dict[str, Any]] = []

    for rep in ("F1", "C1"):
        tasks = [(i, rep, i * step, N_DRAWS if i == N_WORKERS - 1 else (i + 1) * step) for i in range(N_WORKERS)]
        nmse_t = np.zeros((len(SETTINGS), 3, 6, 3, N_DRAWS), dtype=np.float64)
        iz_t = np.zeros((len(SETTINGS), 3, 6, 3, N_DRAWS), dtype=np.float64)
        it_t = np.zeros((len(SETTINGS), 3, 6, 3, N_DRAWS), dtype=np.float64)
        r_t = np.zeros((len(SETTINGS), 6, 3, N_DRAWS), dtype=np.float64)
        r2_t = np.zeros((len(SETTINGS), 3, 6, 3, N_DRAWS), dtype=np.float64)
        with concurrent.futures.ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            for _, d0, d1, na, ia, ita, ra, r2a in ex.map(_worker, tasks):
                nmse_t[:, :, :, :, d0:d1] = na
                iz_t[:, :, :, :, d0:d1] = ia
                it_t[:, :, :, :, d0:d1] = ita
                r_t[:, :, :, d0:d1] = ra
                r2_t[:, :, :, :, d0:d1] = r2a
        nmse_t /= 120.0; iz_t /= 120.0; it_t /= 120.0; r_t /= 120.0; r2_t /= 120.0

        for si, (tch, snr_name) in enumerate(SETTINGS):
            def _u(mi: int, ai: int, li: int) -> bool:
                izv, itv = iz_t[si, mi, ai, li], it_t[si, mi, ai, li]
                return bool(
                    (izv.mean() - tcrit * izv.std(ddof=1) / math.sqrt(N_DRAWS) > 0)
                    and (itv.mean() - tcrit * itv.std(ddof=1) / math.sqrt(N_DRAWS) > 0)
                    and (r_t[si, ai, li].mean() > 0)
                    and (r2_t[si, mi, ai, li].mean() > 0)
                )
            for mi, mname in enumerate(("orig", "offset", "pc")):
                for an, bn in PAIRS:
                    ia, ib = ARMS_6.index(an), ARMS_6.index(bn)
                    ma, mb = nmse_t[si, mi, ia].mean(axis=1), nmse_t[si, mi, ib].mean(axis=1)
                    ga, gb = float(ma[0] - ma[2]), float(mb[0] - mb[2])
                    pa = min(LABELS, key=lambda k: ma[LABELS.index(k)])
                    pb = min(LABELS, key=lambda k: mb[LABELS.index(k)])
                    u_str = int(all(_u(mi, ia, li) and _u(mi, ib, li) for li in range(3)))
                    rev = int((ga * gb < 0) and (pa != pb))
                    rab = float((mb[LABELS.index(pa)] - mb[LABELS.index(pb)]) / mb[LABELS.index(pb)]) * 100.0
                    rba = float((ma[LABELS.index(pb)] - ma[LABELS.index(pa)]) / ma[LABELS.index(pa)]) * 100.0
                    out_rows.append({
                        "rep": rep, "teacher": tch, "snr_stratum": snr_name, "mode": mname,
                        "n_draws": N_DRAWS, "ci_method": "t_ppf_df199",
                        "arm_a": an, "arm_b": bn, "ga": ga, "gb": gb, "pref_a": pa, "pref_b": pb,
                        "strict_rev": rev, "stringent_useful": u_str,
                        "regret_ab_pct": rab, "regret_ba_pct": rba, "max_regret_pct": max(rab, rba),
                    })
        print(f"[exp2-p2-full200] Finished {rep} ({time.time()-t0:.1f}s)", flush=True)

    with open(HERE / "R18X_PER_ROI_SYNTHETIC.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    n_ur = sum(1 for r in out_rows if r["mode"] == "orig" and r["stringent_useful"] and r["strict_rev"] and "ROI" in (r["arm_a"] + r["arm_b"]))
    print(f"[exp2-p2-full200] DONE in {time.time()-t0:.1f}s | orig stringent useful reversals involving ROI-alpha: {n_ur}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

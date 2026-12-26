#!/usr/bin/env python3
"""ICME-R18X-V Task 2b: Matched-protocol per-ROI alpha_r synthetic extension.

Strictly follows frozen R12I definitions:
  - Usefulness: 500 PRIMARY TEST draws (r12h-resid|test|correlated|{d}),
    one-sided lower 95% z-CI > 0 (Z95 = 1.959963984540054) on improvement_zero
    and improvement_trainmean, plus mean(r) > 0 and mean(R^2) > 0 across N3, N6, N9.
  - Expected gains, preferred labels, bootstrap exp_rev (BOOT_REPS=2000,
    BOOT_SEED=20261225), strict reversals, and regret: 200 disjoint REFERENCE
    draws (r12h-resid|reference|correlated|{d}).
  - Global inner CV uses fitting-fold variance yvar_fit = yf.var(axis=1, ddof=0)
    matching r12h_engine.py:231 (fixing the V_ch bug in r18x_exp2_p2_full200.py).
  - 1-SE eligibility uses exact `<= thresh` matching r12h_engine.py:293 (no +1e-15).
  - Exact float64 SVD everywhere (no Gram condition-number squaring).

Supports `--smoke` to verify <= 1e-13 parity against r12h_engine.evaluate_draw_metrics
before launching the full 20-CPU run.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import concurrent.futures
import csv
import hashlib
import json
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
R12I_PRIV = WT.parent / "runs/icme-r12i-internal"
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))

for d in (str(R10_DIR), str(R12H_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r12h_common as rc  # noqa: E402
import r12h_generator as rg  # noqa: E402
import r12h_engine as eng  # noqa: E402

ALPHA_GRID = np.asarray(rc.ALPHA_GRID, dtype=np.float64)
N_ALPHA = ALPHA_GRID.size
LABELS = ("N3", "N6", "N9")
SETTINGS = [("common_balanced", "strong"), ("F1_planted", "moderate"), ("F1_planted", "strong")]
Z95 = rc.USEFULNESS_CI_Z
BOOT_REPS = rc.REF_BOOT_REPS
BOOT_SEED = rc.BOOT_SEED
N_WORKERS = int(os.environ.get("R18XV_WORKERS", "20"))
ARMS_6 = ("A_ROI", "CV_1SE_ROI", "A_global", "C_df", "F100", "CV_1SE_global")
GLOBAL_TO_R12I = {"A_global": "A", "C_df": "C_rho0.01", "F100": "fixed_norm100", "CV_1SE_global": "CV_1SE"}
PAIRS = (
    ("A_ROI", "C_df"), ("A_ROI", "F100"), ("A_ROI", "CV_1SE_ROI"),
    ("CV_1SE_ROI", "C_df"), ("CV_1SE_ROI", "F100"),
    ("A_global", "C_df"), ("A_global", "F100"),
    ("C_df", "CV_1SE_global"), ("F100", "CV_1SE_global"),
)


def _seed63(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big") & ((1 << 63) - 1)


def _std_ddof0(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd_raw = X.std(axis=0, ddof=0)
    sd = np.where(sd_raw <= 0.0, 1.0, sd_raw)
    return (X - mu) / sd, mu, sd


def _svd_stable(X_z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        return np.linalg.svd(X_z, full_matrices=False)
    except np.linalg.LinAlgError:
        import scipy.linalg
        return scipy.linalg.svd(X_z, full_matrices=False, lapack_driver="gesvd")


def _bisect_df_alpha_norm(s: np.ndarray, n_tr: int, target_rho: float) -> float:
    return float(eng.fixed_df_alpha(s, target_rho * float(n_tr))["alpha_actual"] / float(n_tr))


def _boot_ci(diff: np.ndarray, key: str) -> tuple[float, float, float]:
    D = diff.shape[0]
    idx = np.random.default_rng(_seed63(f"r12h-boot|{BOOT_SEED}|{key}")).integers(0, D, size=(BOOT_REPS, D))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def _ci_lo_z(x: np.ndarray) -> float:
    return float(x.mean() - Z95 * x.std(ddof=1) / math.sqrt(float(x.shape[0])))


def _select_1se_exact(mc: np.ndarray, se: np.ndarray, ia: np.ndarray) -> np.ndarray:
    """Exact <= thresh matching r12h_engine.select_arms_from_curves (no +1e-15)."""
    thresh = np.take_along_axis(mc, ia[None, ...], axis=0) + np.take_along_axis(se, ia[None, ...], axis=0)
    elig = mc <= thresh
    return N_ALPHA - 1 - np.argmax(elig[::-1], axis=0)


def _worker(args: tuple[int, str, str, int, int]) -> tuple[str, str, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    wid, rep, namespace, d0, d1 = args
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
        rng = np.random.default_rng(rc.seed63(f"r12h-resid|{namespace}|correlated|{d}"))
        Z = rng.standard_normal((rc.N_PARTICIPANTS, rc.FRAMES, rc.Q_ROIS))
        E = np.einsum("ij,pjk,lk->pil", Lt, Z, Lr, optimize=True)
        resid_b[i] = E / max(float(np.sqrt(np.mean(E * E))), 1e-30)

    # 6 arms: A_ROI, CV_1SE_ROI, A_global, C_df, F100, CV_1SE_global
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
        a_c = _bisect_df_alpha_norm(s, 360, rc.FIXED_DF_RHO)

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

                fl_r_raw = np.zeros((3, N_ALPHA, ns, 64), dtype=np.float64)
                fl_r_norm = np.zeros((3, N_ALPHA, ns, 64), dtype=np.float64)
                for fi, (fr, vr, W_f) in enumerate(fold_W):
                    yf = Y_tr[:, fr, :]
                    ym = yf.mean(axis=1, keepdims=True)
                    yvar_fit = np.where(yf.var(axis=1, ddof=0) <= 1e-30, 1.0, yf.var(axis=1, ddof=0))
                    yf_c = (yf - ym).transpose(1, 0, 2).reshape(fr.size, ns * 64)
                    yv_d = Y_tr[:, vr, :].transpose(1, 0, 2).reshape(vr.size, ns * 64) - ym.reshape(1, ns * 64)
                    mse_f = ((yv_d[None] - W_f @ yf_c) ** 2).mean(axis=1).reshape(N_ALPHA, ns, 64)
                    fl_r_raw[fi] = mse_f
                    fl_r_norm[fi] = mse_f / yvar_fit[None]  # EXACT r12h_engine.py:231!

                # Per-ROI CV (scale-invariant per ROI across alpha)
                m_r = fl_r_raw.mean(axis=0)
                se_r = fl_r_raw.std(axis=0, ddof=1) / math.sqrt(3.0)
                ia_r = np.argmin(m_r, axis=0)
                i1_r = _select_1se_exact(m_r, se_r, ia_r)

                # Global CV using EXACT inner-fit variance yvar_fit (NOT outer V_ch!)
                fl_g = fl_r_norm.mean(axis=3)
                m_g = fl_g.mean(axis=0)
                se_g = fl_g.std(axis=0, ddof=1) / math.sqrt(3.0)
                ia_g = np.argmin(m_g, axis=0)
                i1_g = _select_1se_exact(m_g, se_g, ia_g)

                UtY = (U.T @ Y_tr_c).reshape(s.size, ns, 64)
                z_nm = ((Yev ** 2).mean(axis=2) / V_ch[:, None]).mean(axis=(1, 2))
                tm_nm = (((Yev - yb[:, None, None]) ** 2).mean(axis=2) / V_ch[:, None]).mean(axis=(1, 2))
                z_pc = ((Yevc ** 2).mean(axis=2) / V_ch[:, None]).mean(axis=(1, 2))

                idx_map = {
                    0: ia_r,
                    1: i1_r,
                    2: np.broadcast_to(ia_g[:, None], (ns, 64)),
                    5: np.broadcast_to(i1_g[:, None], (ns, 64)),
                }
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
                for ai_, av in ((3, a_c), (4, float(rc.FIXED_NORM_ALPHA))):
                    fac = s / (s2 + av * 360.0)
                    Wu = (fac[:, None, None] * UtY).reshape(s.size, ns * 64)
                    Po_a[ai_] = (Q_ev @ Wu).reshape(13, 120, ns, 64).transpose(2, 0, 1, 3)
                    Pf_a[ai_] = (Q_off @ Wu).reshape(13, 120, ns, 64).transpose(2, 0, 1, 3)

                for ai_ in range(6):
                    Po = Po_a[ai_] + yb[:, None, None]
                    Pf = Pf_a[ai_] + yb[:, None, None]
                    Poc = Po - Po.mean(axis=2, keepdims=True)
                    den = np.sqrt(np.maximum((Poc * Poc).mean(axis=2), 0.0)) * sdy
                    r_acc[si, ai_, li, s0:s1] += np.where(
                        den > 1e-24, (Poc * Yevc).mean(axis=2) / np.where(den > 1e-24, den, 1.0), 0.0
                    ).mean(axis=(1, 2))
                    for mi, (Pm, Ym, zm, tm) in enumerate(((Po, Yev, z_nm, tm_nm), (Pf, Yev, z_nm, tm_nm), (Poc, Yevc, z_pc, z_pc))):
                        mp = ((Ym - Pm) ** 2).mean(axis=2)
                        nmd = (mp / V_ch[:, None]).mean(axis=(1, 2))
                        nmse_acc[si, mi, ai_, li, s0:s1] += nmd
                        iz_acc[si, mi, ai_, li, s0:s1] += (zm - nmd)
                        it_acc[si, mi, ai_, li, s0:s1] += (tm - nmd)
                        r2_acc[si, mi, ai_, li, s0:s1] += (1.0 - mp / vy_s).mean(axis=(1, 2))

        if (al_i + 1) % 180 == 0:
            print(f"[{rep}/{namespace} w{wid} {d0}..{d1}] {al_i+1}/360 ({time.time()-t0:.1f}s)", flush=True)
    return rep, namespace, d0, d1, nmse_acc, iz_acc, it_acc, r_acc, r2_acc


def run_smoke() -> int:
    print("[smoke] Verifying exact float64 parity vs r12h_engine.evaluate_draw_metrics...")
    bundle = rg.load_bundle(reps=("C1", "C2", "F1", "F2"))
    teachers = rg.build_teacher_signals(bundle["features"])
    conds = [rc.COND_BY_NAME[f"{t}|shared|correlated|{s}"] for t, s in SETTINGS]
    skeys = sorted({rc.signal_key(c["teacher"], c["mapping"]) for c in conds})
    E_ref = rg.generate_residual_draws("correlated", 2, "reference")
    max_diff = 0.0
    for rep in ("F1", "C1"):
        X_all = bundle["features"][rep]
        eval_idx = bundle["eval_indices"]
        u_core = bundle["universe_core"]
        X_ev_raw = X_all[eval_idx].reshape(-1, X_all.shape[2])
        for ai in (0, 120, 240):
            al = bundle["allocations"][ai]
            pre = eng.precompute_allocation(al, X_all, eval_idx, teachers, skeys, u_core)
            tp, tf = al["train_pid_idx"], al["train_frame_idx"]
            X_tr = X_all[tp, tf, :]
            X_tr_z, mu, sd = _std_ddof0(X_tr)
            U, s, Vt = _svd_stable(X_tr_z)
            s2 = s * s
            Q_ev = ((X_ev_raw - mu) / sd) @ Vt.T
            a_c = _bisect_df_alpha_norm(s, 360, rc.FIXED_DF_RHO)
            fold_W = []
            for f in al["folds"]:
                fr, vr = f["fit_rows"], f["validation_rows"]
                Xf_z, fmu, fsd = _std_ddof0(X_tr[fr])
                Uf, sf, Vtf = _svd_stable(Xf_z)
                Q_v = ((X_tr[vr] - fmu) / fsd) @ Vtf.T
                sh_f = sf[None, :] / ((sf * sf)[None, :] + (ALPHA_GRID * float(fr.size))[:, None])
                fold_W.append((fr, vr, np.einsum("vk,ak,fk->avf", Q_v, sh_f, Uf, optimize=True)))
            for d in range(2):
                res = eng.evaluate_draw_metrics(pre, E_ref[d], conds, teachers)
                for si, (tch, snr_name) in enumerate(SETTINGS):
                    snr = float(rc.SNR_LEVELS[snr_name])
                    cs, ce = math.sqrt(snr / (1.0 + snr)), math.sqrt(1.0 / (1.0 + snr))
                    Yb = cs * teachers[f"{tch}|shared"] + ce * E_ref[d]
                    V_ch = Yb[u_core[al["universe"]]].reshape(-1, 64).var(axis=0, ddof=0)
                    Yev = Yb[eval_idx]
                    Y_tr = Yb[tp, tf, :]
                    yb = Y_tr.mean(axis=0)
                    Y_tr_c = Y_tr - yb
                    fl_g = np.zeros((3, N_ALPHA), dtype=np.float64)
                    for fi, (fr, vr, W_f) in enumerate(fold_W):
                        yf = Y_tr[fr]
                        ym = yf.mean(axis=0, keepdims=True)
                        yvar_fit = yf.var(axis=0, ddof=0)
                        mse_f = ((Y_tr[vr] - ym - (W_f @ (yf - ym))) ** 2).mean(axis=1)
                        fl_g[fi] = (mse_f / yvar_fit[None]).mean(axis=1)
                    m_g = fl_g.mean(axis=0)
                    se_g = fl_g.std(axis=0, ddof=1) / math.sqrt(3.0)
                    ia_g = int(np.argmin(m_g))
                    i1_g = int(_select_1se_exact(m_g, se_g, np.asarray(ia_g)))
                    assert ia_g == int(res["grid_idx_A"][si]), f"A idx mismatch {rep}/{ai}/{d}/{si}: {ia_g} vs {res['grid_idx_A'][si]}"
                    assert i1_g == int(res["grid_idx_CV1SE"][si]), f"1SE idx mismatch {rep}/{ai}/{d}/{si}: {i1_g} vs {res['grid_idx_CV1SE'][si]}"
                    UtY = U.T @ Y_tr_c
                    for eng_idx, anorm in ((0, float(ALPHA_GRID[ia_g])), (2, a_c), (3, 100.0), (4, float(ALPHA_GRID[i1_g]))):
                        P = (Q_ev @ ((s / (s2 + anorm * 360.0))[:, None] * UtY)).reshape(13, 120, 64) + yb
                        nm = (((Yev - P) ** 2).mean(axis=1) / V_ch[None]).mean()
                        diff = abs(float(nm) - float(res["metrics"][si, eng_idx, 0]))
                        max_diff = max(max_diff, diff)
    print(f"[smoke] PASS | max_nmse_diff_vs_r12h_engine = {max_diff:.3e}")
    assert max_diff <= 1e-13, f"smoke diff too large: {max_diff}"
    return 0


def _collect_namespace(rep: str, namespace: str, n_draws: int) -> dict[str, np.ndarray]:
    step = n_draws // N_WORKERS
    tasks = [(i, rep, namespace, i * step, n_draws if i == N_WORKERS - 1 else (i + 1) * step) for i in range(N_WORKERS)]
    nmse_t = np.zeros((len(SETTINGS), 3, 6, 3, n_draws), dtype=np.float64)
    iz_t = np.zeros((len(SETTINGS), 3, 6, 3, n_draws), dtype=np.float64)
    it_t = np.zeros((len(SETTINGS), 3, 6, 3, n_draws), dtype=np.float64)
    r_t = np.zeros((len(SETTINGS), 6, 3, n_draws), dtype=np.float64)
    r2_t = np.zeros((len(SETTINGS), 3, 6, 3, n_draws), dtype=np.float64)
    with concurrent.futures.ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for _, _, d0, d1, na, ia, ita, ra, r2a in ex.map(_worker, tasks):
            nmse_t[:, :, :, :, d0:d1] = na
            iz_t[:, :, :, :, d0:d1] = ia
            it_t[:, :, :, :, d0:d1] = ita
            r_t[:, :, :, d0:d1] = ra
            r2_t[:, :, :, :, d0:d1] = r2a
    nmse_t /= 120.0; iz_t /= 120.0; it_t /= 120.0; r_t /= 120.0; r2_t /= 120.0
    return {"nmse": nmse_t, "iz": iz_t, "it": it_t, "r": r_t, "r2": r2_t}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        return run_smoke()

    t0 = time.time()
    out_rows: list[dict[str, Any]] = []
    parity_report: dict[str, Any] = {}

    for rep in ("F1", "C1"):
        ref_d = _collect_namespace(rep, "reference", rc.D_REFERENCE)  # 200 disjoint reference draws
        tst_d = _collect_namespace(rep, "test", rc.D_PRIMARY)         # 500 primary test draws

        # Verify 4 global arms against R12I per_draw_36_{reference,primary}_{rep}.npz
        z_ref = np.load(R12I_PRIV / f"per_draw_36_reference_{rep}.npz", allow_pickle=True)
        z_pri = np.load(R12I_PRIV / f"per_draw_36_primary_{rep}.npz", allow_pickle=True)
        r_conds = [str(x) for x in z_ref["conditions"].tolist()]
        r_arms = [str(x) for x in z_ref["arms"].tolist()]
        r_mets = [str(x) for x in z_ref["metrics"].tolist()]
        rep_par = {}
        for mode, mi_i, k_nm in (("orig", 0, "nmse"), ("offset", 1, "nmse_offset"), ("pc", 2, "nmse_pc")):
            m_idx = r_mets.index(k_nm)
            mx_ref = {}; mx_tst = {}
            for gname, rname in GLOBAL_TO_R12I.items():
                gai = ARMS_6.index(gname)
                rai = r_arms.index(rname)
                mr = 0.0; mt = 0.0
                for si, (tch, snr) in enumerate(SETTINGS):
                    ci = r_conds.index(f"{tch}|shared|correlated|{snr}")
                    g_ours = ref_d["nmse"][si, mi_i, gai, 0] - ref_d["nmse"][si, mi_i, gai, 2]
                    g_r12i = z_ref["label_N3"][ci, :, rai, m_idx] - z_ref["label_N9"][ci, :, rai, m_idx]
                    mr = max(mr, float(abs(g_ours.mean() - g_r12i.mean())))
                    t_ours = tst_d["nmse"][si, mi_i, gai, 0] - tst_d["nmse"][si, mi_i, gai, 2]
                    t_r12i = z_pri["label_N3"][ci, :, rai, m_idx] - z_pri["label_N9"][ci, :, rai, m_idx]
                    mt = max(mt, float(abs(t_ours.mean() - t_r12i.mean())))
                mx_ref[gname] = mr
                mx_tst[gname] = mt
            rep_par[mode] = {"ref200_max_abs_diff": mx_ref, "test500_max_abs_diff": mx_tst}
        parity_report[rep] = rep_par
        print(f"[r18xv-exp2] Global parity {rep}: {json.dumps(rep_par['orig'])}", flush=True)

        for si, (tch, snr_name) in enumerate(SETTINGS):
            cname = f"{tch}|shared|correlated|{snr_name}"

            def _u(mi: int, ai: int, li: int) -> bool:
                izv, itv = tst_d["iz"][si, mi, ai, li], tst_d["it"][si, mi, ai, li]
                return bool(
                    (_ci_lo_z(izv) > 0.0) and (_ci_lo_z(itv) > 0.0)
                    and (tst_d["r"][si, ai, li].mean() > 0.0)
                    and (tst_d["r2"][si, mi, ai, li].mean() > 0.0)
                )

            for mi, mname in enumerate(("orig", "offset", "pc")):
                for an, bn in PAIRS:
                    ia, ib = ARMS_6.index(an), ARMS_6.index(bn)
                    ga_v = ref_d["nmse"][si, mi, ia, 0] - ref_d["nmse"][si, mi, ia, 2]
                    gb_v = ref_d["nmse"][si, mi, ib, 0] - ref_d["nmse"][si, mi, ib, 2]
                    bkey = f"reference|{rep}|{cname}|{an}|{bn}" if mname == "orig" else f"reference|{mname}|{rep}|{cname}|{an}|{bn}"
                    _, lo_b, hi_b = _boot_ci(ga_v - gb_v, bkey)
                    ma, mb = ref_d["nmse"][si, mi, ia].mean(axis=1), ref_d["nmse"][si, mi, ib].mean(axis=1)
                    ga, gb = float(ma[0] - ma[2]), float(mb[0] - mb[2])
                    pa = min(LABELS, key=lambda k: (ma[LABELS.index(k)], k))
                    pb = min(LABELS, key=lambda k: (mb[LABELS.index(k)], k))
                    u_str = int(all(_u(mi, ia, li) and _u(mi, ib, li) for li in range(3)))
                    rev = int((ga * gb < 0) and (pa != pb))
                    exp_rev_boot = int((np.sign(ga) != np.sign(gb)) and (lo_b > 0.0 or hi_b < 0.0))
                    rab = float((mb[LABELS.index(pa)] - mb[LABELS.index(pb)]) / mb[LABELS.index(pb)]) * 100.0
                    rba = float((ma[LABELS.index(pb)] - ma[LABELS.index(pa)]) / ma[LABELS.index(pa)]) * 100.0
                    out_rows.append({
                        "rep": rep, "teacher": tch, "snr_stratum": snr_name, "mode": mname,
                        "n_draws_usefulness_test": rc.D_PRIMARY, "n_draws_expected_ref": rc.D_REFERENCE,
                        "ci_method": "r12i_z95_test500_boot2000_ref200",
                        "arm_a": an, "arm_b": bn, "ga": ga, "gb": gb,
                        "boot_lo": lo_b, "boot_hi": hi_b,
                        "pref_a": pa, "pref_b": pb,
                        "strict_rev": rev, "exp_rev_boot": exp_rev_boot,
                        "stringent_useful": u_str,
                        "regret_ab_pct": rab, "regret_ba_pct": rba, "max_regret_pct": max(rab, rba),
                    })
        print(f"[r18xv-exp2] Finished {rep} ({time.time()-t0:.1f}s)", flush=True)

    with open(HERE / "R18XV_PER_ROI_SYNTHETIC_MATCHED.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader(); w.writerows(out_rows)
    (HERE / "R18XV_EXP2_GLOBAL_PARITY.json").write_text(json.dumps(parity_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for mname in ("orig", "offset", "pc"):
        tot = sum(1 for r in out_rows if r["mode"] == mname and r["stringent_useful"] and r["strict_rev"])
        roi = sum(1 for r in out_rows if r["mode"] == mname and r["stringent_useful"] and r["strict_rev"] and "ROI" in (r["arm_a"] + r["arm_b"]))
        boot = sum(1 for r in out_rows if r["mode"] == mname and r["stringent_useful"] and r["exp_rev_boot"] and "ROI" in (r["arm_a"] + r["arm_b"]))
        mx = max([r["max_regret_pct"] for r in out_rows if r["mode"] == mname and r["stringent_useful"] and r["strict_rev"] and "ROI" in (r["arm_a"] + r["arm_b"])], default=0.0)
        print(f"[r18xv-exp2] {mname:6s}: total_useful_rev={tot}, involving_ROI={roi} (boot={boot}), max_regret_ROI={mx:.2f}%", flush=True)
    print(f"[r18xv-exp2] DONE in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""ICME-R18X-V Task 3: Full N3/N6/N9 export of leakage-free top-k ROI usefulness
(k=7, 16) on ds007216 B360, including r2_N3/N6/N9, zero_nmse_N3/N6/N9,
trainmean_nmse_N3/N6/N9, and explicit supervision-budget audit metadata.

Uses exact SVD per allocation (no Gram condition-number squaring).
Zero evaluation participants ever enter ranking or fitting.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import concurrent.futures
import csv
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


def _ci_lo_t(x: np.ndarray) -> float:
    n = int(x.shape[0])
    return float(np.mean(x)) - float(stats.t.ppf(0.975, df=n - 1)) * float(np.std(x, ddof=1)) / math.sqrt(float(n))


def _worker(rep: str) -> tuple[str, list[dict[str, Any]], int, int]:
    meta = c10.load_r9b_metadata()
    targets = rl.load_targets(meta)
    pids_sorted = sorted(meta["alias_by_pid"])
    pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    eval_pids_set = set(meta["eval_pids"])
    eval_pids = sorted(eval_pids_set)
    eval_idx = np.asarray([pid_to_idx[p] for p in eval_pids], dtype=np.int64)
    nP = len(eval_pids)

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
    F_all = np.stack([np.asarray(rl.load_features(R10_PRIV, meta, rep)[p], dtype=np.float64) for p in pids_sorted], axis=0)
    F_ev = F_all[eval_idx].reshape(nP * T_FRAMES, -1)
    plan_hist = rl.build_allocation_plan(meta)["allocations"]
    designs = [("historical_20261222", None)] + [(f"joint_historical_s{s}", s) for s in MASTER_SEEDS]

    n_checked = 0
    leak_cnt = 0
    rows: list[dict[str, Any]] = []
    set_keys = [(crit, k) for crit in ("inner_cv_nmse", "inner_cv_r") for k in TOP_KS]
    nS = len(set_keys)

    for dname, seed in designs:
        allocs = plan_hist if seed is None else json.loads((R16CR_PRIV / f"faithful_manifest_seed{seed}_private.json").read_text(encoding="utf-8"))
        impr_u = np.zeros((10, N_ROI), dtype=np.float64)
        r_u = np.zeros((10, N_ROI), dtype=np.float64)
        u_cnt = np.zeros(10, dtype=np.int64)
        cache = []
        for a in allocs:
            u = int(a["universe"])
            pids = sorted(a["pids"])
            n_checked += 1
            if any(p in eval_pids_set for p in pids):
                leak_cnt += 1
                raise RuntimeError("LEAKAGE!")
            slot_pi = [pid_to_idx[p] for p in pids]
            offs = [int(a["segments"][p]["offset_in_support"]) for p in pids]
            lens = [int(a["segments"][p]["length"]) for p in pids]
            seg_starts = np.concatenate([[0], np.cumsum(lens)])[:-1]
            X_tr = np.concatenate([F_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
            Y_tr = np.concatenate([Y_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
            folds_raw = h.inner_folds_seeded(pids, universe=u, master_seed=seed)

            fold_mse = np.zeros((3, N_ALPHA, N_ROI), dtype=np.float64)
            fold_r = np.zeros((3, N_ALPHA, N_ROI), dtype=np.float64)
            fold_zero = np.zeros((3, N_ROI), dtype=np.float64)
            for fi, f in enumerate(folds_raw):
                fr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["fit_slots"])])
                vr = np.concatenate([np.arange(int(seg_starts[s]), int(seg_starts[s] + lens[s]), dtype=np.int64) for s in sorted(int(x) for x in f["validation_slots"])])
                Xf_z, fmu, fsd = _std_ddof0(X_tr[fr])
                Uf, sf, Vtf = _svd_stable(Xf_z)
                Q_v = ((X_tr[vr] - fmu) / fsd) @ Vtf.T
                yf = Y_tr[fr]
                ymu = yf.mean(axis=0, keepdims=True)
                Ufy = Uf.T @ (yf - ymu)
                yv = Y_tr[vr]
                yv_d = yv - ymu
                yv_c = yv - yv.mean(axis=0, keepdims=True)
                sy = np.sqrt(np.maximum((yv_c * yv_c).mean(axis=0), 0.0))
                fold_zero[fi] = (yv ** 2).mean(axis=0)
                n_fit = float(fr.size)
                for ai_g, anorm in enumerate(ALPHA_GRID):
                    pv = Q_v @ ((sf / (sf * sf + anorm * n_fit))[:, None] * Ufy)
                    fold_mse[fi, ai_g] = ((yv_d - pv) ** 2).mean(axis=0)
                    pvc = pv - pv.mean(axis=0, keepdims=True)
                    den = np.sqrt(np.maximum((pvc * pvc).mean(axis=0), 0.0)) * sy
                    fold_r[fi, ai_g] = np.where(den > 1e-24, (pvc * yv_c).mean(axis=0) / np.where(den > 1e-24, den, 1.0), 0.0)

            mean_mse_r = fold_mse.mean(axis=0)
            fl_g = (fold_mse / V_by_u[u][None, None, :]).mean(axis=2)
            mean_g = fl_g.mean(axis=0)
            se_g = fl_g.std(axis=0, ddof=1) / math.sqrt(3.0)
            ia_g = int(np.argmin(mean_g))
            i1_g = int(N_ALPHA - 1 - np.argmax((mean_g <= mean_g[ia_g] + se_g[ia_g])[::-1]))
            ia_r = np.argmin(mean_mse_r, axis=0)
            impr_u[u] += (fold_zero.mean(axis=0) - mean_mse_r[ia_g]) / V_by_u[u]
            r_u[u] += fold_r.mean(axis=0)[ia_g]
            u_cnt[u] += 1
            cache.append((u, LABELS.index(f"N{int(a['n_participants'])}"), ia_g, i1_g, ia_r, a))

        impr_u /= u_cnt[:, None]
        r_u /= u_cnt[:, None]
        masks = np.empty((10, nS, 64), dtype=bool)
        for u in range(10):
            ord_nm = np.argsort(-impr_u[u])
            ord_r = np.argsort(-r_u[u])
            for si, (crit, k) in enumerate(set_keys):
                m = np.zeros(N_ROI, dtype=bool)
                m[(ord_nm if crit == "inner_cv_nmse" else ord_r)[:k]] = True
                masks[u, si] = m

        # Pass 2: evaluate on untouched n=13 eval participants (all 3 allocations N3/N6/N9)
        nmse_p = np.zeros((nS, 4, 3, nP), dtype=np.float64)
        zero_p = np.zeros((nS, 3, nP), dtype=np.float64)
        tm_p = np.zeros((nS, 3, nP), dtype=np.float64)
        r_p = np.zeros((nS, 4, 3, nP), dtype=np.float64)
        r2_p = np.zeros((nS, 4, 3, nP), dtype=np.float64)

        for u, li, ia_g, i1_g, ia_r, a in cache:
            pids = sorted(a["pids"])
            slot_pi = [pid_to_idx[p] for p in pids]
            offs = [int(a["segments"][p]["offset_in_support"]) for p in pids]
            lens = [int(a["segments"][p]["length"]) for p in pids]
            X_tr = np.concatenate([F_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
            Y_tr = np.concatenate([Y_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
            X_tr_z, mu, sd = _std_ddof0(X_tr)
            U, s, Vt = _svd_stable(X_tr_z)
            s2 = s * s
            Q_ev = ((F_ev - mu) / sd) @ Vt.T
            a_c = _bisect_df_alpha_norm(s2, 360, rc.FIXED_DF_RHO)
            yb = Y_tr.mean(axis=0)
            Uy = U.T @ (Y_tr - yb)
            V_u = V_by_u[u]

            z_roi = Y2 / V_u[None, :]
            tm_roi = ((Y_ev - yb[None, None, :]) ** 2).mean(axis=1) / V_u[None, :]
            for si in range(nS):
                m = masks[u, si]
                zero_p[si, li] += z_roi[:, m].mean(axis=1)
                tm_p[si, li] += tm_roi[:, m].mean(axis=1)

            # Fit 4 arms once across all 64 ROIs
            P_a = np.empty((4, nP, T_FRAMES, N_ROI), dtype=np.float64)
            for ai_, anorm in ((0, float(ALPHA_GRID[ia_g])), (1, a_c), (2, float(ALPHA_GRID[i1_g]))):
                P_a[ai_] = (Q_ev @ ((s / (s2 + anorm * 360.0))[:, None] * Uy)).reshape(nP, T_FRAMES, N_ROI) + yb
            # A_ROI
            Pr = np.empty((nP, T_FRAMES, N_ROI), dtype=np.float64)
            for ag in np.unique(ia_r):
                rm = (ia_r == ag)
                Pr[:, :, rm] = (Q_ev @ ((s / (s2 + float(ALPHA_GRID[ag]) * 360.0))[:, None] * Uy[:, rm])).reshape(nP, T_FRAMES, int(rm.sum())) + yb[rm]
            P_a[3] = Pr

            for ai_ in range(4):
                P = P_a[ai_]
                mp = ((Y_ev - P) ** 2).mean(axis=1)
                nm_roi = mp / V_u[None, :]
                r2_roi = 1.0 - mp / varY_safe
                Pc = P - P.mean(axis=1, keepdims=True)
                den = np.sqrt(np.maximum((Pc * Pc).mean(axis=1), 0.0) * varY)
                rr_roi = np.where(den > 1e-24, (Pc * Y_c).mean(axis=1) / np.where(den > 1e-24, den, 1.0), 0.0)
                for si in range(nS):
                    m = masks[u, si]
                    nmse_p[si, ai_, li] += nm_roi[:, m].mean(axis=1)
                    r2_p[si, ai_, li] += r2_roi[:, m].mean(axis=1)
                    r_p[si, ai_, li] += rr_roi[:, m].mean(axis=1)

        nmse_p /= 120.0; zero_p /= 120.0; tm_p /= 120.0; r_p /= 120.0; r2_p /= 120.0
        for si, (crit, k) in enumerate(set_keys):
            for ai_, aname in enumerate(ARMS):
                bz_list = []
                cu_list = []
                for li in range(3):
                    iz = zero_p[si, li] - nmse_p[si, ai_, li]
                    it = tm_p[si, li] - nmse_p[si, ai_, li]
                    bz = int(_ci_lo_t(iz) > 0.0)
                    cu = int(bz and (_ci_lo_t(it) > 0.0) and (r_p[si, ai_, li].mean() > 0.0) and (r2_p[si, ai_, li].mean() > 0.0))
                    bz_list.append(bz); cu_list.append(cu)
                m_nm = [float(nmse_p[si, ai_, li].mean()) for li in range(3)]
                rows.append({
                    "rep": rep, "design": dname, "selection_criterion": crit, "top_k": k, "arm": aname,
                    "nmse_N3": m_nm[0], "nmse_N6": m_nm[1], "nmse_N9": m_nm[2],
                    "zero_nmse_N3": float(zero_p[si, 0].mean()), "zero_nmse_N6": float(zero_p[si, 1].mean()), "zero_nmse_N9": float(zero_p[si, 2].mean()),
                    "trainmean_nmse_N3": float(tm_p[si, 0].mean()), "trainmean_nmse_N6": float(tm_p[si, 1].mean()), "trainmean_nmse_N9": float(tm_p[si, 2].mean()),
                    "r_N3": float(r_p[si, ai_, 0].mean()), "r_N6": float(r_p[si, ai_, 1].mean()), "r_N9": float(r_p[si, ai_, 2].mean()),
                    "r2_N3": float(r2_p[si, ai_, 0].mean()), "r2_N6": float(r2_p[si, ai_, 1].mean()), "r2_N9": float(r2_p[si, ai_, 2].mean()),
                    "pref_nmse": LABELS[int(np.argmin(m_nm))],
                    "beats_zero_N3": bz_list[0], "beats_zero_N6": bz_list[1], "beats_zero_N9": bz_list[2],
                    "beats_zero_of_3": sum(bz_list),
                    "complete_useful_of_3": sum(cu_list),
                })
    return rep, rows, n_checked, leak_cnt


def main() -> int:
    t0 = time.time()
    all_rows: list[dict[str, Any]] = []
    tot_chk = 0; tot_leak = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        for rep, rows, nc, lc in ex.map(_worker, REPS):
            all_rows.extend(rows); tot_chk += nc; tot_leak += lc
            print(f"[r18xv-topk] {rep}: {len(rows)} rows ({time.time()-t0:.1f}s)", flush=True)
    with open(HERE / "R18XV_TOPK_FULL_EXPORT.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    bz = sum(r["beats_zero_of_3"] for r in all_rows)
    cu = sum(r["complete_useful_of_3"] for r in all_rows)
    mx_r2 = max(max(r["r2_N3"], r["r2_N6"], r["r2_N9"]) for r in all_rows)
    print(f"[r18xv-topk] DONE in {time.time()-t0:.1f}s | checked={tot_chk} leaks={tot_leak} | beats_zero={bz}/{len(all_rows)*3} | complete_useful={cu}/{len(all_rows)*3} | max_r2_any_alloc={mx_r2:.6f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

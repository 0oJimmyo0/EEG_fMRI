#!/usr/bin/env python3
"""ICME-R18X Experiment 3 (Fast Dual-Gram Edition, <= 300 MB/worker):
Leakage-Free Top-k Predictable ROI Subset Check (k=7, 16) on ds007216 B360.

Strictly ranks the 64 DiFuMo ROIs using ONLY inner-CV training-fold performance
(zero evaluation participant targets ever touch ranking or selection).
Evaluates top-7 and top-16 ROIs on untouched n=13 evaluation participants under
global A, C_df, CV_1SE, and A_ROI.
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
    sd = X.std(axis=0, ddof=0)
    sd = np.where(sd <= 1e-12, 1.0, sd)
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


def _paired_ci_lo(x: np.ndarray) -> float:
    n = int(x.shape[0])
    return float(np.mean(x)) - float(stats.t.ppf(0.975, df=n - 1)) * float(np.std(x, ddof=1)) / math.sqrt(float(n))


def _worker(rep: str) -> tuple[list[dict[str, Any]], int, int]:
    t0 = time.time()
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
        # Pass 1: inner-CV ROI ranking STRICTLY using training participants (no X_tr stored!)
        impr_u = np.zeros((10, N_ROI), dtype=np.float64)
        r_u = np.zeros((10, N_ROI), dtype=np.float64)
        u_cnt = np.zeros(10, dtype=np.int64)
        sel_alphas = []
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
                ev_f, Uf = _gram_eigh(Xf_z)
                Kv_U = (((X_tr[vr] - fmu) / fsd) @ Xf_z.T) @ Uf
                yf = Y_tr[fr]
                ymu = yf.mean(axis=0, keepdims=True)
                Uy_f = Uf.T @ (yf - ymu)
                yv = Y_tr[vr]
                yv_d = yv - ymu
                yv_c = yv - yv.mean(axis=0, keepdims=True)
                sy = np.sqrt(np.maximum((yv_c * yv_c).mean(axis=0), 0.0))
                fold_zero[fi] = (yv ** 2).mean(axis=0)
                n_fit = float(fr.size)
                for ai_g, anorm in enumerate(ALPHA_GRID):
                    pv = (Kv_U * (1.0 / (ev_f + anorm * n_fit))[None, :]) @ Uy_f
                    fold_mse[fi, ai_g] = ((yv_d - pv) ** 2).mean(axis=0)
                    pvc = pv - pv.mean(axis=0, keepdims=True)
                    den = np.sqrt(np.maximum((pvc * pvc).mean(axis=0), 0.0)) * sy
                    fold_r[fi, ai_g] = np.where(den > 1e-24, (pvc * yv_c).mean(axis=0) / np.where(den > 1e-24, den, 1.0), 0.0)

            mean_mse_r = fold_mse.mean(axis=0)
            mean_g = (fold_mse / V_by_u[u][None, None, :]).mean(axis=2).mean(axis=0)
            se_g = (fold_mse / V_by_u[u][None, None, :]).mean(axis=2).std(axis=0, ddof=1) / math.sqrt(3.0)
            ia_g = int(np.argmin(mean_g))
            i1_g = int(N_ALPHA - 1 - np.argmax((mean_g <= mean_g[ia_g] + se_g[ia_g] + 1e-15)[::-1]))
            ia_r = np.argmin(mean_mse_r, axis=0)
            impr_u[u] += (fold_zero.mean(axis=0) - mean_mse_r[ia_g]) / V_by_u[u]
            r_u[u] += fold_r.mean(axis=0)[ia_g]
            u_cnt[u] += 1
            sel_alphas.append((float(ALPHA_GRID[ia_g]), float(ALPHA_GRID[i1_g]), ALPHA_GRID[ia_r]))

        impr_u /= u_cnt[:, None]
        r_u /= u_cnt[:, None]
        roi_sets = {
            (crit, k): [np.argsort(mat[u])[::-1][:k] for u in range(10)]
            for crit, mat in (("inner_cv_nmse", impr_u), ("inner_cv_r", r_u))
            for k in TOP_KS
        }

        # Pass 2: Evaluate on untouched n=13 evaluation participants
        pm_nmse = np.zeros((nS, 4, 3, nP), dtype=np.float64)
        pm_zero = np.zeros((nS, 3, nP), dtype=np.float64)
        pm_tm = np.zeros((nS, 3, nP), dtype=np.float64)
        pm_r = np.zeros((nS, 4, 3, nP), dtype=np.float64)
        pm_r2 = np.zeros((nS, 4, 3, nP), dtype=np.float64)

        for a, (a_A, a_1se, a_roi) in zip(allocs, sel_alphas):
            u = int(a["universe"])
            li = LABELS.index(f"N{int(a['n_participants'])}")
            V2 = V_by_u[u][None, :]
            pids = sorted(a["pids"])
            slot_pi = [pid_to_idx[p] for p in pids]
            offs = [int(a["segments"][p]["offset_in_support"]) for p in pids]
            lens = [int(a["segments"][p]["length"]) for p in pids]
            X_tr = np.concatenate([F_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
            Y_tr = np.concatenate([Y_all[slot_pi[s], offs[s]:offs[s] + lens[s], :] for s in range(len(pids))], axis=0)
            yb = Y_tr.mean(axis=0, keepdims=True)
            X_tr_z, mu, sd = _std_ddof0(X_tr)
            ev_o, U_o = _gram_eigh(X_tr_z)
            K_ev_U = (((F_ev - mu) / sd) @ X_tr_z.T) @ U_o
            Uy_o = U_o.T @ (Y_tr - yb)
            a_c = _bisect_df_alpha_norm(ev_o, 360, 0.01)

            zero_pr, tm_pr = Y2 / V2, (Y2 - 2.0 * yb * Y1 + yb * yb) / V2
            for si, sk in enumerate(set_keys):
                idx_r = roi_sets[sk][u]
                pm_zero[si, li] += zero_pr[:, idx_r].mean(axis=1) / 120.0
                pm_tm[si, li] += tm_pr[:, idx_r].mean(axis=1) / 120.0

            for ai, avec in enumerate((np.full(N_ROI, a_A), np.full(N_ROI, a_c), np.full(N_ROI, a_1se), a_roi)):
                Pf = np.empty((nP * T_FRAMES, N_ROI), dtype=np.float64)
                for av in np.unique(avec):
                    cols = np.where(avec == av)[0]
                    Pf[:, cols] = (K_ev_U * (1.0 / (ev_o + float(av) * 360.0))[None, :]) @ Uy_o[:, cols] + yb[:, cols]
                P = Pf.reshape(nP, T_FRAMES, N_ROI)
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
                nm_d = {LABELS[li]: float(pm_nmse[si, ai, li].mean()) for li in range(3)}
                z_d = {LABELS[li]: float(pm_zero[si, li].mean()) for li in range(3)}
                bz = int(sum(1 for li in range(3) if nm_d[LABELS[li]] < z_d[LABELS[li]]))
                up = int(sum(
                    1 for li in range(3)
                    if _paired_ci_lo(pm_zero[si, li] - pm_nmse[si, ai, li]) > 0
                    and _paired_ci_lo(pm_tm[si, li] - pm_nmse[si, ai, li]) > 0
                    and pm_r[si, ai, li].mean() > 0 and pm_r2[si, ai, li].mean() > 0
                ))
                rows.append({
                    "rep": rep, "design": dname, "selection_criterion": crit, "top_k": k, "arm": aname,
                    "nmse_N3": nm_d["N3"], "nmse_N6": nm_d["N6"], "nmse_N9": nm_d["N9"],
                    "zero_nmse_N3": z_d["N3"],
                    "r_N3": float(pm_r[si, ai, 0].mean()), "r_N6": float(pm_r[si, ai, 1].mean()), "r_N9": float(pm_r[si, ai, 2].mean()),
                    "r2_N3": float(pm_r2[si, ai, 0].mean()),
                    "pref_nmse": min(LABELS, key=lambda lb: nm_d[lb]),
                    "beats_zero_of_3": bz, "complete_useful_of_3": up,
                })
        print(f"[exp3-gram] {rep} {dname} done ({time.time()-t0:.1f}s)", flush=True)
    return rows, n_checked, leak_cnt


def main() -> int:
    t0 = time.time()
    all_rows, tot_chk, tot_leak = [], 0, 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for rows, chk, lk in ex.map(_worker, REPS):
            all_rows.extend(rows)
            tot_chk += chk
            tot_leak += lk
    with open(HERE / "R18X_TOPK_ROI_USEFULNESS.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    audit = {
        "n_train_alloc_checked": tot_chk,
        "leakage_violations": tot_leak,
        "eval_pids_count": 13,
        "selection_criteria": ["inner_cv_nmse", "inner_cv_r"],
        "top_k_values": list(TOP_KS),
        "status": "PASS" if tot_leak == 0 else "FAIL",
    }
    (HERE / "R18X_TOPK_LEAKAGE_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    n_u = sum(r["complete_useful_of_3"] for r in all_rows)
    n_bz = sum(r["beats_zero_of_3"] for r in all_rows)
    print(f"[exp3-gram] DONE in {time.time()-t0:.1f}s | cells={len(all_rows)*3} beats_zero={n_bz} complete_useful={n_u} leakage={tot_leak}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

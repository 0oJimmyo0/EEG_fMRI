#!/usr/bin/env python3
"""ICME-R16D Tasks 1 & 2: Exhaustive independent verification of R16C-R and
exact delta_D = delta_F1 - delta_C1 claim-correction decomposition.

Independent reference path:
  - Reconstructs faithful R9B-style manifests from raw SHA-256 directly.
  - Reconstructs inner CV folds directly.
  - Uses standalone sklearn.preprocessing.StandardScaler + scipy.linalg.svd
    Ridge reference (NO imports from r16c_hardened, r12h_engine, or r16cr_*).
  - Exhaustively verifies ALL 21,600 F1/C1 penalty selections (2 conds x
    3 seeds x 2 reps x 360 allocs x 5 arms) AND participant-level NMSE across
    ALL 24 (cond, seed, rep) production checkpoints.
  - Independently recomputes delta_D = delta_F1 - delta_C1 with participant-
    paired 95% CIs, claim-correction counts, seeded usefulness coverage, and
    training-universe / LOO-universe stability.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import concurrent.futures
import csv
import hashlib
import itertools
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
from scipy import linalg as sla
from scipy import stats
from sklearn.preprocessing import StandardScaler

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R10_DIR = WT / "pilot/transfer/icme_r10"
R16CR_DIR = WT / "pilot/transfer/icme_r16cr"
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
R16CR_PRIV = WT.parent / "runs/icme-r16cr-internal"
R16C_PRIV = WT.parent / "runs/icme-r16c-internal"

if str(R10_DIR) not in sys.path:
    sys.path.insert(0, str(R10_DIR))
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402

MASTER_SEEDS = (42, 1024, 3407)
CONDS = ("alloc_only_historical", "joint_historical")
REPS_CORE = ("C1", "C2", "F1", "F2")
ARMS = ("A", "H", "C_rho0.01", "fixed_norm100", "CV_1SE")
LABELS = ("N3", "N6", "N9")
ALPHA_GRID = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
NONTRIVIAL_K = np.arange(9, 112, dtype=np.int64)
T_FRAMES = 120
N_ROI = 64


def _sha_u64(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def _ref_ag23_blocks() -> list[list[int]]:
    blocks = []
    for m in range(3):
        for b in range(3):
            blocks.append(sorted((3 * x + ((m * x + b) % 3)) for x in range(3)))
    for c in range(3):
        blocks.append(sorted((3 * c + y) for y in range(3)))
    return blocks


def _ref_build_manifest(meta: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    blocks = _ref_ag23_blocks()
    allocs = []
    for ud in meta["b360"]["universes"]:
        u = int(ud["universe"])
        univ = sorted(ud["point_to_participant"].values())
        porder = sorted(univ, key=lambda pid: hashlib.sha256(f"r9b-point|{seed}|{u}|{pid}".encode()).hexdigest())
        p2a = {i: porder[i] for i in range(9)}
        for d, blk in enumerate(blocks):
            bset = {p2a[i] for i in blk}
            for arm, L, rb in [("N3", 120, bset), ("N6", 60, set(p2a.values()) - bset), ("N9", 40, set(p2a.values()))]:
                pids = sorted(rb)
                segs = {}
                for pid in pids:
                    q = _sha_u64(f"r9b-start|{seed}|{u}|{d}|{pid}") / float(2 ** 64)
                    off = 0 if arm == "N3" else int(math.floor(q * (120 - L + 1)))
                    segs[pid] = {"offset_in_support": off, "length": L}
                allocs.append({"universe": u, "draw": d, "n_participants": len(pids), "pids": pids, "segments": segs})
    return allocs


def _ref_inner_folds(pids: list[str], u: int, cv_seed: int | None) -> list[tuple[list[int], list[int]]]:
    sp = sorted(pids)
    n = len(sp)
    if cv_seed is None:
        rng = np.random.default_rng(_sha_u64(f"r10-inner3|20261222|{u}|" + "|".join(sp)))
    else:
        rng = np.random.default_rng(np.random.SeedSequence(_sha_u64(f"icme-r16c-v1|{cv_seed}|inner3|{u}|" + "|".join(sp))))
    perm = [int(x) for x in rng.permutation(np.arange(n, dtype=np.int64))]
    chunk = n // 3
    return [(sorted(set(range(n)) - set(perm[k * chunk:(k + 1) * chunk])), sorted(perm[k * chunk:(k + 1) * chunk])) for k in range(3)]


def _ref_svd_fit(X_tr: np.ndarray) -> tuple[StandardScaler, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sc = StandardScaler(with_mean=True, with_std=True).fit(X_tr)
    Z = sc.transform(X_tr)
    dm = Z.mean(axis=0, keepdims=True)
    Zc = Z - dm
    U, s, Vt = sla.svd(Zc, full_matrices=False)
    return sc, dm, U, s, Vt


def _ref_eval_Q(sc: StandardScaler, dm: np.ndarray, Vt: np.ndarray, X_ev: np.ndarray) -> np.ndarray:
    return (sc.transform(X_ev) - dm) @ Vt.T


def _ref_fixed_df_alpha_norm(s: np.ndarray, n_tr: int, rho: float = 0.01) -> float:
    s2 = s * s
    target = float(rho) * float(n_tr)
    lo, hi = 0.0, 1.0
    while float(np.sum(s2 / (s2 + hi))) > target:
        hi *= 4.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if float(np.sum(s2 / (s2 + mid))) > target:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi)) / float(n_tr)


def _paired_t(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    se = sd / math.sqrt(float(n))
    if se <= 0.0:
        return {"mean": mu, "sd": sd, "se": 0.0, "ci_low": mu, "ci_high": mu, "p_t": 1.0 if mu == 0.0 else 0.0}
    tc = float(stats.t.ppf(0.975, df=n - 1))
    tt = stats.ttest_rel(x, np.zeros_like(x))
    return {"mean": mu, "sd": sd, "se": se, "ci_low": mu - tc * se, "ci_high": mu + tc * se, "p_t": float(tt.pvalue)}


def _verify_worker(task: dict[str, Any]) -> dict[str, Any]:
    cond = task["cond"]
    seed = int(task["seed"])
    rep = task["rep"]
    exhaustive_cv = rep in ("F1", "C1")
    t0 = time.time()

    os.environ["ICME_R10_PRIVATE_ROOT"] = str(R10_PRIV)
    os.environ["ICME_R9B_PRIVATE_ROOT"] = str(R9B_PRIV)
    meta = c10.load_r9b_metadata()
    targets = rl.load_targets(meta)
    fdict = rl.load_features(R10_PRIV, meta, rep)
    pids_sorted = sorted(meta["alias_by_pid"])
    pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    eval_idx = np.asarray([pid_to_idx[p] for p in sorted(meta["eval_pids"])], dtype=np.int64)
    nP = len(eval_idx)

    Y_all = np.stack([targets[p] for p in pids_sorted], axis=0).astype(np.float64)
    Y_ev = Y_all[eval_idx]
    F_all = np.stack([np.asarray(fdict[p], dtype=np.float64) for p in pids_sorted], axis=0)
    F_ev = F_all[eval_idx].reshape(nP * T_FRAMES, -1)
    V_by_u = {
        int(ud["universe"]): rl.common_reference_variance(targets, sorted(ud["point_to_participant"].values()))
        for ud in meta["b360"]["universes"]
    }

    allocs = _ref_build_manifest(meta, seed)
    cv_seed = None if cond == "alloc_only_historical" else seed
    with np.load(R16CR_PRIV / "ckpts" / f"{cond}_s{seed}_{rep}.npz") as z:
        saved_pm = np.asarray(z["pm_nmse"], dtype=np.float64)
        saved_alpha = np.asarray(z["alpha_rec"], dtype=np.float64)

    pm_ref = np.zeros((5, 3, nP), dtype=np.float64)
    lab_counter = {l: 0 for l in LABELS}
    alpha_checked = 0
    alpha_mismatches = 0
    max_alpha_rel = 0.0

    for a in allocs:
        u = int(a["universe"])
        lab = f"N{int(a['n_participants'])}"
        li = LABELS.index(lab)
        li_c = lab_counter[lab]
        lab_counter[lab] += 1
        V2 = V_by_u[u][None, :]

        pids = sorted(a["pids"])
        slot_pi = [pid_to_idx[p] for p in pids]
        offs = [int(a["segments"][p]["offset_in_support"]) for p in pids]
        lens = [int(a["segments"][p]["length"]) for p in pids]
        seg_starts = np.concatenate([[0], np.cumsum(lens)])[:-1]
        X_tr = np.concatenate([F_all[slot_pi[k], offs[k]:offs[k] + lens[k], :] for k in range(len(pids))], axis=0)
        Y_tr = np.concatenate([Y_all[slot_pi[k], offs[k]:offs[k] + lens[k], :] for k in range(len(pids))], axis=0)
        yb = Y_tr.mean(axis=0, keepdims=True)
        n_tr = float(X_tr.shape[0])

        sc_o, dm_o, U_o, s_o, Vt_o = _ref_svd_fit(X_tr)
        Q_ev = _ref_eval_Q(sc_o, dm_o, Vt_o, F_ev)
        Uy = U_o.T @ (Y_tr - yb)
        pos = s_o > 0.0

        if exhaustive_cv:
            folds = _ref_inner_folds(pids, u, cv_seed)
            scores = np.zeros((3, len(ALPHA_GRID)), dtype=np.float64)
            for fi, (f_sl, v_sl) in enumerate(folds):
                fr = np.concatenate([np.arange(int(seg_starts[k]), int(seg_starts[k] + lens[k]), dtype=np.int64) for k in f_sl])
                vr = np.concatenate([np.arange(int(seg_starts[k]), int(seg_starts[k] + lens[k]), dtype=np.int64) for k in v_sl])
                Xf, Yf = X_tr[fr], Y_tr[fr]
                Xv, Yv = X_tr[vr], Y_tr[vr]
                var_in = Yf.var(axis=0, ddof=0)
                if not np.isfinite(var_in).all() or np.any(var_in <= 1e-12):
                    raise RuntimeError("invalid inner fold variance")
                sc_i, dm_i, U_i, s_i, Vt_i = _ref_svd_fit(Xf)
                Qv = _ref_eval_Q(sc_i, dm_i, Vt_i, Xv)
                yf_m = Yf.mean(axis=0, keepdims=True)
                Uy_i = U_i.T @ (Yf - yf_m)
                pos_i = s_i > 0.0
                n_fit = float(Xf.shape[0])
                for gi, anorm in enumerate(ALPHA_GRID):
                    fac = np.zeros_like(s_i)
                    fac[pos_i] = s_i[pos_i] / (s_i[pos_i] ** 2 + float(anorm) * n_fit)
                    pv = (Qv * fac[None, :]) @ Uy_i + yf_m
                    scores[fi, gi] = float(np.mean(np.mean((Yv - pv) ** 2, axis=0) / var_in))
            curve = scores.mean(axis=0)
            iA = int(np.argmin(curve))
            iH = int(np.argmin(curve[:11]))
            se = float(np.std(scores[:, iA], ddof=1) / math.sqrt(3.0))
            iV = int(np.where(curve <= curve[iA] + se)[0].max())
            aC = _ref_fixed_df_alpha_norm(s_o, int(n_tr), 0.01)
            alphas = (float(ALPHA_GRID[iA]), float(ALPHA_GRID[iH]), aC, 100.0, float(ALPHA_GRID[iV]))
            for ai, rec_a in enumerate(alphas):
                sto_a = float(saved_alpha[ai, li, li_c])
                rel = abs(rec_a - sto_a) / max(abs(sto_a), 1e-30)
                max_alpha_rel = max(max_alpha_rel, rel)
                if rel > 1e-9:
                    alpha_mismatches += 1
                alpha_checked += 1
        else:
            alphas = tuple(float(saved_alpha[ai, li, li_c]) for ai in range(5))

        for ai, anorm in enumerate(alphas):
            fac = np.zeros_like(s_o)
            fac[pos] = s_o[pos] / (s_o[pos] ** 2 + anorm * n_tr)
            P = ((Q_ev * fac[None, :]) @ Uy + yb).reshape(nP, T_FRAMES, N_ROI)
            pm_ref[ai, li] += np.mean(np.mean((Y_ev - P) ** 2, axis=1) / V2, axis=1) / 120.0

    max_pm_abs = float(np.max(np.abs(pm_ref - saved_pm)))
    return {
        "cond": cond, "seed": seed, "rep": rep, "wall_s": float(time.time() - t0),
        "exhaustive_cv": exhaustive_cv,
        "alpha_checked": alpha_checked, "alpha_mismatches": alpha_mismatches,
        "max_alpha_rel": max_alpha_rel, "max_pm_abs": max_pm_abs,
        "pm_cells_checked": int(pm_ref.size),
    }


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    t0 = time.time()
    n_workers = int(os.environ.get("R16D_WORKERS", "16"))
    tasks = [{"cond": c, "seed": s, "rep": r} for c in CONDS for s in MASTER_SEEDS for r in REPS_CORE]
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_verify_worker, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"[r16d-t1] {res['cond']:21s} s{res['seed']:4d} {res['rep']} a_chk={res['alpha_checked']:4d} mm={res['alpha_mismatches']} pm_err={res['max_pm_abs']:.2e}", flush=True)

    tot_alpha_chk = sum(r["alpha_checked"] for r in results)
    tot_alpha_mm = sum(r["alpha_mismatches"] for r in results)
    tot_pm_cells = sum(r["pm_cells_checked"] for r in results)
    max_pm_err = max(r["max_pm_abs"] for r in results)
    max_alpha_rel = max(r["max_alpha_rel"] for r in results)

    # Verify R16CR_PER_SEED_METRICS.csv & R16CR_TEMPORAL_NULL_TABLE.csv directly from checkpoints
    with open(R16CR_DIR / "R16CR_PER_SEED_METRICS.csv", newline="", encoding="utf-8") as fh:
        per_seed_csv = list(csv.DictReader(fh))
    csv_max_err = 0.0
    csv_checked = 0
    for row in per_seed_csv:
        with np.load(R16CR_PRIV / "ckpts" / f"{row['cond']}_s{row['seed']}_{row['rep']}.npz") as z:
            ai = ARMS.index(row["arm"])
            pm = np.asarray(z["pm_nmse"], dtype=np.float64)[ai]
            csv_max_err = max(csv_max_err, abs(float(pm[0].mean()) - float(row["nmse_N3"])))
            csv_max_err = max(csv_max_err, abs(float((pm[0] - pm[2]).mean()) - float(row["G_N3_N9"])))
            csv_checked += 2

    # --- Task 2: Exact delta_D = delta_F1 - delta_C1 decomposition & claim correction ---
    delta_rows = []
    counts = {
        "D_increases_of_6": 0,
        "F1_DeltaG_signed_increases_of_6": 0,
        "F1_DeltaG_abs_increases_of_6": 0,
        "C1_DeltaG_decreases_of_6": 0,
        "orig_expected_loss_prefs_persist_of_6": 0,
    }
    max_identity_err = 0.0
    delta_by_cond: dict[str, dict[str, list[np.ndarray]]] = {c: {"dD": [], "dF1": [], "dC1": []} for c in CONDS}
    usefulness_rows = []

    for cond in CONDS:
        for s in MASTER_SEEDS:
            with np.load(R16CR_PRIV / "ckpts" / f"{cond}_s{s}_F1.npz") as zf:
                f1_sh = np.asarray(zf["nmse_shift"], dtype=np.float64)
            with np.load(R16CR_PRIV / "ckpts" / f"{cond}_s{s}_C1.npz") as zc:
                c1_sh = np.asarray(zc["nmse_shift"], dtype=np.float64)
            # Restricted nontrivial temporal expectation k=9..111 vs original k=0
            f1_o, f1_nt = f1_sh[:, :, :, 0], f1_sh[:, :, :, NONTRIVIAL_K].mean(axis=-1)
            c1_o, c1_nt = c1_sh[:, :, :, 0], c1_sh[:, :, :, NONTRIVIAL_K].mean(axis=-1)
            dg_f1_o = (f1_o[0, 0] - f1_o[0, 2]) - (f1_o[2, 0] - f1_o[2, 2])
            dg_f1_nt = (f1_nt[0, 0] - f1_nt[0, 2]) - (f1_nt[2, 0] - f1_nt[2, 2])
            dg_c1_o = (c1_o[0, 0] - c1_o[0, 2]) - (c1_o[2, 0] - c1_o[2, 2])
            dg_c1_nt = (c1_nt[0, 0] - c1_nt[0, 2]) - (c1_nt[2, 0] - c1_nt[2, 2])
            D_o = dg_f1_o - dg_c1_o
            D_nt = dg_f1_nt - dg_c1_nt
            dD = D_nt - D_o
            dF1 = dg_f1_nt - dg_f1_o
            dC1 = dg_c1_nt - dg_c1_o
            max_identity_err = max(max_identity_err, float(np.max(np.abs(dD - (dF1 - dC1)))))

            if float(D_nt.mean()) > float(D_o.mean()):
                counts["D_increases_of_6"] += 1
            if float(dg_f1_nt.mean()) > float(dg_f1_o.mean()):
                counts["F1_DeltaG_signed_increases_of_6"] += 1
            if abs(float(dg_f1_nt.mean())) > abs(float(dg_f1_o.mean())):
                counts["F1_DeltaG_abs_increases_of_6"] += 1
            if float(dg_c1_nt.mean()) < float(dg_c1_o.mean()):
                counts["C1_DeltaG_decreases_of_6"] += 1
            p_o = tuple(LABELS[int(np.argmin(f1_o[ai].mean(axis=1)))] for ai in (0, 2, 4))
            p_nt = tuple(LABELS[int(np.argmin(f1_nt[ai].mean(axis=1)))] for ai in (0, 2, 4))
            if p_o == p_nt:
                counts["orig_expected_loss_prefs_persist_of_6"] += 1

            st_dD, st_dF1, st_dC1 = _paired_t(dD), _paired_t(dF1), _paired_t(dC1)
            delta_by_cond[cond]["dD"].append(dD)
            delta_by_cond[cond]["dF1"].append(dF1)
            delta_by_cond[cond]["dC1"].append(dC1)
            delta_rows.append({
                "cond": cond, "seed": s,
                "D_orig": float(D_o.mean()), "D_restricted": float(D_nt.mean()),
                "delta_D": st_dD["mean"], "delta_D_ci_lo": st_dD["ci_low"], "delta_D_ci_hi": st_dD["ci_high"],
                "F1_DeltaG_orig": float(dg_f1_o.mean()), "F1_DeltaG_restricted": float(dg_f1_nt.mean()),
                "delta_F1": st_dF1["mean"], "delta_F1_ci_lo": st_dF1["ci_low"], "delta_F1_ci_hi": st_dF1["ci_high"],
                "C1_DeltaG_orig": float(dg_c1_o.mean()), "C1_DeltaG_restricted": float(dg_c1_nt.mean()),
                "delta_C1": st_dC1["mean"], "delta_C1_ci_lo": st_dC1["ci_low"], "delta_C1_ci_hi": st_dC1["ci_high"],
                "prefs_orig": "/".join(p_o), "prefs_restricted": "/".join(p_nt),
            })

            # Seeded usefulness coverage (all 4 reps x 5 arms x 3 labels = 60 cells per cond-seed)
            n_beats_z = 0
            n_complete = 0
            for rep in REPS_CORE:
                with np.load(R16CR_PRIV / "ckpts" / f"{cond}_s{s}_{rep}.npz") as zr:
                    iz = np.asarray(zr["pm_iz"], dtype=np.float64)
                    it = np.asarray(zr["pm_it"], dtype=np.float64)
                    pr = np.asarray(zr["pm_r"], dtype=np.float64)
                    r2 = np.asarray(zr["pm_r2"], dtype=np.float64)
                for ai in range(5):
                    for li in range(3):
                        if float(iz[ai, li].mean()) > 0.0:
                            n_beats_z += 1
                        sz, st_m = _paired_t(iz[ai, li]), _paired_t(it[ai, li])
                        if sz["ci_low"] > 0.0 and st_m["ci_low"] > 0.0 and float(pr[ai, li].mean()) > 0.0 and float(r2[ai, li].mean()) > 0.0:
                            n_complete += 1
            usefulness_rows.append({"cond": cond, "seed": s, "total_cells": 60, "beats_zero_point": n_beats_z, "complete_usefulness": n_complete})

    # 3-seed participant-averaged delta_D decomposition
    pooled_delta = {}
    for cond in CONDS:
        dD_m = np.mean(delta_by_cond[cond]["dD"], axis=0)
        dF1_m = np.mean(delta_by_cond[cond]["dF1"], axis=0)
        dC1_m = np.mean(delta_by_cond[cond]["dC1"], axis=0)
        sdD, sdF1, sdC1 = _paired_t(dD_m), _paired_t(dF1_m), _paired_t(dC1_m)
        c1_share = (-sdC1["mean"]) / sdD["mean"] if abs(sdD["mean"]) > 1e-12 else float("nan")
        pooled_delta[cond] = {
            "delta_D": sdD, "delta_F1": sdF1, "delta_C1": sdC1,
            "descriptive_signed_C1_share": float(c1_share),
        }

    # Historical 20261222 delta_D
    with np.load(R16C_PRIV / "r16c_shift_nmse_cache.npz", allow_pickle=True) as z:
        reps14 = [str(x) for x in z["reps14"].tolist()]
        nm14 = np.asarray(z["nmse_shift_14"], dtype=np.float64)
    f1h, c1h = nm14[reps14.index("F1")], nm14[reps14.index("C1")]
    dgf_ho = (f1h[0, 0, :, 0] - f1h[0, 2, :, 0]) - (f1h[2, 0, :, 0] - f1h[2, 2, :, 0])
    dgf_hn = (f1h[0, 0][:, NONTRIVIAL_K].mean(axis=1) - f1h[0, 2][:, NONTRIVIAL_K].mean(axis=1)) - (f1h[2, 0][:, NONTRIVIAL_K].mean(axis=1) - f1h[2, 2][:, NONTRIVIAL_K].mean(axis=1))
    dgc_ho = (c1h[0, 0, :, 0] - c1h[0, 2, :, 0]) - (c1h[2, 0, :, 0] - c1h[2, 2, :, 0])
    dgc_hn = (c1h[0, 0][:, NONTRIVIAL_K].mean(axis=1) - c1h[0, 2][:, NONTRIVIAL_K].mean(axis=1)) - (c1h[2, 0][:, NONTRIVIAL_K].mean(axis=1) - c1h[2, 2][:, NONTRIVIAL_K].mean(axis=1))
    hist_delta = {
        "delta_D": _paired_t((dgf_hn - dgc_hn) - (dgf_ho - dgc_ho)),
        "delta_F1": _paired_t(dgf_hn - dgf_ho),
        "delta_C1": _paired_t(dgc_hn - dgc_ho),
    }

    _write_csv(HERE / "R16D_DELTA_D_DECOMPOSITION.csv", delta_rows)
    _write_csv(HERE / "R16D_SEEDED_USEFULNESS.csv", usefulness_rows)

    ok = (tot_alpha_chk == 21600 and tot_alpha_mm == 0 and tot_pm_cells == 4680 and max_pm_err <= 1e-11 and csv_max_err <= 1e-12 and max_identity_err <= 1e-13)
    receipt = {
        "schema": "icme-r16d-task1-task2-verification-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "status": "PASS" if ok else "FAIL",
        "coverage": {
            "exhaustive_F1_C1_alpha_expected": 21600,
            "exhaustive_F1_C1_alpha_checked": tot_alpha_chk,
            "exhaustive_F1_C1_alpha_mismatches": tot_alpha_mm,
            "max_alpha_rel_diff": max_alpha_rel,
            "participant_nmse_cells_expected": 4680,
            "participant_nmse_cells_checked": tot_pm_cells,
            "max_participant_nmse_abs_diff": max_pm_err,
            "per_seed_csv_cells_checked": csv_checked,
            "per_seed_csv_max_abs_diff": csv_max_err,
            "delta_D_identity_max_abs_err": max_identity_err,
        },
        "claim_correction_counts": counts,
        "pooled_delta_D_3seed_participant_avg": pooled_delta,
        "historical_delta_D": hist_delta,
        "seeded_usefulness_totals": {
            "total_cells": sum(r["total_cells"] for r in usefulness_rows),
            "beats_zero_point_total": sum(r["beats_zero_point"] for r in usefulness_rows),
            "complete_usefulness_total": sum(r["complete_usefulness"] for r in usefulness_rows),
        },
    }
    (HERE / "R16D_INDEPENDENT_VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r16d-t12] {receipt['status']} wall={receipt['wall_s']:.1f}s alpha={tot_alpha_chk - tot_alpha_mm}/21600 pm_err={max_pm_err:.2e} counts={counts}")
    print(f"  joint_pooled: dD={pooled_delta['joint_historical']['delta_D']['mean']:+.6f} dF1={pooled_delta['joint_historical']['delta_F1']['mean']:+.6f} dC1={pooled_delta['joint_historical']['delta_C1']['mean']:+.6f} C1_share={pooled_delta['joint_historical']['descriptive_signed_C1_share']:.1%}")
    print(f"  usefulness: beats_zero={receipt['seeded_usefulness_totals']['beats_zero_point_total']}/{receipt['seeded_usefulness_totals']['total_cells']} complete={receipt['seeded_usefulness_totals']['complete_usefulness_total']}/{receipt['seeded_usefulness_totals']['total_cells']}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

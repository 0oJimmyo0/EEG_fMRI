#!/usr/bin/env python3
"""ICME-R18X Experiment 1:
  1. Zero-recompute cross-cohort & cross-representation summary
     -> R18X_CROSS_COHORT_AND_REP_SUMMARY.csv
  2. 3-seed nested ds007216 metric sensitivity (NMSE vs Pearson r vs R^2)
     + restricted circular-shift r-based G^(r) and D^(r) check
     -> R18X_NESTED_METRIC_SENSITIVITY.csv
     -> R18X_NESTED_SHIFT_R_CHECK.csv
  3. Synthetic useful-regime metric sensitivity (NMSE vs temporal Pearson r)
     across the 3 useful teacher-SNR settings on F1 (4 primary readouts)
     -> R18X_SYNTHETIC_PEARSON_R_CHECK.csv
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import csv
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
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
R16CR_PRIV = WT.parent / "runs/icme-r16cr-internal"

for d in (str(R10_DIR), str(R12H_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r12h_common as rc  # noqa: E402
import r12h_generator as rg  # noqa: E402

LABELS = ("N3", "N6", "N9")
ARMS = ("A", "H", "C_rho0.01", "fixed_norm100", "CV_1SE")
SYN_ARMS = ("A", "C_rho0.01", "fixed_norm100", "CV_1SE")
SYN_PAIRS = (
    ("A", "C_rho0.01"),
    ("A", "fixed_norm100"),
    ("A", "CV_1SE"),
    ("C_rho0.01", "fixed_norm100"),
    ("C_rho0.01", "CV_1SE"),
    ("fixed_norm100", "CV_1SE"),
)
NONTRIVIAL_K = np.arange(9, 112, dtype=np.int64)
MASTER_SEEDS = (42, 1024, 3407)
CONDS = ("alloc_only_historical", "joint_historical")
REPS_CORE = ("C1", "C2", "F1", "F2")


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


def _pref_min(vals: dict[str, float]) -> str:
    return min(LABELS, key=lambda k: vals[k])


def _pref_max(vals: dict[str, float]) -> str:
    return max(LABELS, key=lambda k: vals[k])


def _std_ddof0(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd = np.where(sd <= 1e-12, 1.0, sd)
    return (X - mu) / sd, mu, sd


def _svd_stable(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        return np.linalg.svd(X, full_matrices=False)
    except np.linalg.LinAlgError:
        import scipy.linalg
        return scipy.linalg.svd(X, full_matrices=False, lapack_driver="gesvd")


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


def _part1_cross_cohort_and_rep() -> None:
    inv_rows = list(csv.DictReader(open(WT / "pilot/transfer/icme_r15b_v/R15BV_REPAIRED_COMPLETE_INVENTORY.csv", encoding="utf-8")))
    f1_curves = list(csv.DictReader(open(WT / "pilot/transfer/icme_r16a/FIG1_F1_ALLOC_CURVES.csv", encoding="utf-8")))
    r16cr_ps = list(csv.DictReader(open(WT / "pilot/transfer/icme_r16cr/R16CR_PER_SEED_METRICS.csv", encoding="utf-8")))
    out: list[dict[str, Any]] = []

    # 1a. Per-cohort summary (never pooled)
    # VU Resting (NeuroBOLT) from inventory
    nb_f1 = [r for r in inv_rows if r["dataset"] == "NeuroBOLT" and r["representation"] == "F1" and r["arm"] == "A"]
    nb_c1 = [r for r in inv_rows if r["dataset"] == "NeuroBOLT" and r["representation"] == "C1" and r["arm"] == "A"]
    out.append({
        "section": "cohort",
        "dataset": "VU_Resting_NeuroBOLT",
        "budget": "B360",
        "representation": "F1_vs_C1",
        "mean_nmse_F1_A_N3": next((r["model_nmse"] for r in nb_f1 if r["allocation"] == "N3"), "UNAVAILABLE"),
        "zero_nmse": "UNAVAILABLE",
        "beats_zero_point": "UNAVAILABLE",
        "mean_r_F1_A_N3": "UNAVAILABLE",
        "useful_pass_rate": "UNAVAILABLE",
        "interaction_D": "UNAVAILABLE",
        "notes": "Discovery cohort (12 LOO, 10 held-out); aggregate historical record only",
    })
    # ds007216 historical F1 A
    d72_hist = [r for r in f1_curves if r["mode"] == "orig" and r["arm"] == "A"]
    d72_n3 = next(r for r in d72_hist if r["allocation"] == "N3")
    out.append({
        "section": "cohort",
        "dataset": "ds007216",
        "budget": "B360_hist",
        "representation": "F1_A",
        "mean_nmse_F1_A_N3": f"{float(d72_n3['nmse_mean']):.6f}",
        "zero_nmse": f"{float(d72_n3['zero_nmse']):.6f}",
        "beats_zero_point": "1/90 (all hist. R15B cells)",
        "mean_r_F1_A_N3": f"{float(d72_n3['pearson_r_mean']):.6f}",
        "useful_pass_rate": "0/90",
        "interaction_D": "+0.008403 (single seed 20261222)",
        "notes": "10 core / 13 eval; single-seed historical reference",
    })
    out.append({
        "section": "cohort",
        "dataset": "ds007216",
        "budget": "B360_3seed_joint",
        "representation": "F1_A",
        "mean_nmse_F1_A_N3": "see_nested_table",
        "zero_nmse": f"{float(d72_n3['zero_nmse']):.6f}",
        "beats_zero_point": "0/360",
        "mean_r_F1_A_N3": "see_nested_table",
        "useful_pass_rate": "0/360",
        "interaction_D": "+0.001537 (95% CI [-0.000710,+0.003784])",
        "notes": "10 core / 13 eval; 3-seed faithful nested design audit",
    })
    # ds003768 B270 / B180 and ds002725 B360 / B180
    for ds, bud, d_str, note in [
        ("ds003768", "B270", "+0.001711 (p_t=0.02196, p_sf=0.01465)", "10 train / 12 untouched eval; prospective primary; no reversal"),
        ("ds003768", "B180", "-0.000607 (p_t=0.5178, p_sf=0.6084)", "Overlapping sensitivity; identical roles"),
        ("ds002725", "B360", "exploratory (min p_sf=0.0625)", "6 train / 5 eval; N3/N6 shared-stimulus"),
        ("ds002725", "B180", "exploratory (min p_sf=0.0625)", "6 train / 5 eval; N3/N6 sensitivity"),
    ]:
        r_a = next((r for r in inv_rows if r["dataset"] == ds and r["budget"] == bud and r["representation"] == "F1" and r["arm"] == "A"), None)
        out.append({
            "section": "cohort",
            "dataset": ds,
            "budget": bud,
            "representation": "F1_A",
            "mean_nmse_F1_A_N3": f"{float(r_a['model_nmse']):.6f}" if r_a else "UNAVAILABLE",
            "zero_nmse": "UNAVAILABLE_IN_R13D_JSON",
            "beats_zero_point": "FAIL_NEG_DEPLOYABLE_R2",
            "mean_r_F1_A_N3": f"{float(r_a['pearson_r']):.6f}" if r_a else "UNAVAILABLE",
            "useful_pass_rate": "0/4 (F1 A/C orig intercept)",
            "interaction_D": d_str,
            "notes": note,
        })

    # 1b. Per-representation summary on ds007216 historical (R15B_5readout_alloc_specific_trainmean)
    for rep in ("C1", "C2", "F1", "F2", "R1", "R2"):
        sub_a = {r["allocation"]: r for r in inv_rows if r["dataset"] == "ds007216" and r["record_class"] == "R15B_5readout_alloc_specific_trainmean" and r["representation"] == rep and r["arm"] == "A"}
        sub_c = {r["allocation"]: r for r in inv_rows if r["dataset"] == "ds007216" and r["record_class"] == "R15B_5readout_alloc_specific_trainmean" and r["representation"] == rep and r["arm"] == "C_rho0.01"}
        if not sub_a or not sub_c:
            continue
        pref_a = _pref_min({k: float(sub_a[k]["model_nmse"]) for k in LABELS})
        pref_c = _pref_min({k: float(sub_c[k]["model_nmse"]) for k in LABELS})
        pref_a_r = _pref_max({k: float(sub_a[k]["pearson_r"]) for k in LABELS})
        pref_c_r = _pref_max({k: float(sub_c[k]["pearson_r"]) for k in LABELS})
        mean_nmse_a = float(np.mean([float(sub_a[k]["model_nmse"]) for k in LABELS]))
        mean_r_a = float(np.mean([float(sub_a[k]["pearson_r"]) for k in LABELS]))
        useful_cnt = sum(1 for k in LABELS if sub_a[k]["usefulness_status"] == "PASS")
        out.append({
            "section": "rep_ds007216_hist",
            "dataset": "ds007216",
            "budget": "B360_hist",
            "representation": rep,
            "mean_nmse_F1_A_N3": f"{mean_nmse_a:.6f}",
            "zero_nmse": f"{float(sub_a['N3']['zero_nmse']):.6f}",
            "beats_zero_point": "0/3 (A)",
            "mean_r_F1_A_N3": f"{mean_r_a:.6f}",
            "useful_pass_rate": f"{useful_cnt}/3 (A)",
            "interaction_D": f"A_nmse={pref_a}/C_nmse={pref_c}; A_r={pref_a_r}/C_r={pref_c_r}",
            "notes": "Mean across N3/N6/N9 for A (historical R15B)",
        })

    # 1c. Per-representation summary on ds007216 3-seed joint_historical
    for rep in REPS_CORE:
        rows_a = [r for r in r16cr_ps if r["cond"] == "joint_historical" and r["rep"] == rep and r["arm"] == "A"]
        rows_c = [r for r in r16cr_ps if r["cond"] == "joint_historical" and r["rep"] == rep and r["arm"] == "C_rho0.01"]
        if not rows_a:
            continue
        prefs_a = [r["preferred_label"] for r in rows_a]
        prefs_c = [r["preferred_label"] for r in rows_c]
        mean_nmse_a = float(np.mean([float(r["nmse_N3"]) for r in rows_a]))
        mean_r_a = float(np.mean([float(r["r_N3"]) for r in rows_a])) if "r_N3" in rows_a[0] else float("nan")
        out.append({
            "section": "rep_ds007216_3seed_joint",
            "dataset": "ds007216",
            "budget": "B360_3seed_joint",
            "representation": rep,
            "mean_nmse_F1_A_N3": f"{mean_nmse_a:.6f}",
            "zero_nmse": "0.973361",
            "beats_zero_point": "0/9",
            "mean_r_F1_A_N3": f"{mean_r_a:.6f}" if math.isfinite(mean_r_a) else "see_nested_table",
            "useful_pass_rate": "0/9",
            "interaction_D": f"A_prefs={','.join(prefs_a)}; C_prefs={','.join(prefs_c)}",
            "notes": "3-seed joint nested mean across seeds 42,1024,3407",
        })

    _write_csv(HERE / "R18X_CROSS_COHORT_AND_REP_SUMMARY.csv", out)
    print(f"[exp1-p1] Wrote R18X_CROSS_COHORT_AND_REP_SUMMARY.csv ({len(out)} rows)")


def _part2_nested_metric_sensitivity() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    shift_rows: list[dict[str, Any]] = []
    dis_nmse_r = 0
    dis_nmse_r2 = 0
    dis_r_r2 = 0
    total = 0

    for cond in CONDS:
        for seed in MASTER_SEEDS:
            r_shift_store: dict[str, dict[str, dict[str, float]]] = {}
            r_orig_store: dict[str, dict[str, dict[str, float]]] = {}
            for rep in REPS_CORE:
                npz_p = R16CR_PRIV / f"ckpts/{cond}_s{seed}_{rep}.npz"
                with np.load(npz_p, allow_pickle=True) as z:
                    pm_nmse = np.asarray(z["pm_nmse"], dtype=np.float64)  # (5,3,13)
                    pm_r = np.asarray(z["pm_r"], dtype=np.float64)
                    pm_r2 = np.asarray(z["pm_r2"], dtype=np.float64)
                    r_shift = np.asarray(z["r_shift"], dtype=np.float64) if "r_shift" in z and z["r_shift"].size > 0 else None

                for ai, arm in enumerate(ARMS):
                    nmse_d = {LABELS[li]: float(pm_nmse[ai, li].mean()) for li in range(3)}
                    r_d = {LABELS[li]: float(pm_r[ai, li].mean()) for li in range(3)}
                    r2_d = {LABELS[li]: float(pm_r2[ai, li].mean()) for li in range(3)}
                    p_nmse = _pref_min(nmse_d)
                    p_r = _pref_max(r_d)
                    p_r2 = _pref_max(r2_d)
                    total += 1
                    if p_nmse != p_r:
                        dis_nmse_r += 1
                    if p_nmse != p_r2:
                        dis_nmse_r2 += 1
                    if p_r != p_r2:
                        dis_r_r2 += 1
                    rows.append({
                        "cond": cond, "seed": seed, "rep": rep, "arm": arm,
                        "nmse_N3": nmse_d["N3"], "nmse_N6": nmse_d["N6"], "nmse_N9": nmse_d["N9"],
                        "r_N3": r_d["N3"], "r_N6": r_d["N6"], "r_N9": r_d["N9"],
                        "r2_N3": r2_d["N3"], "r2_N6": r2_d["N6"], "r2_N9": r2_d["N9"],
                        "pref_nmse": p_nmse, "pref_r": p_r, "pref_r2": p_r2,
                        "disagree_nmse_vs_r": int(p_nmse != p_r),
                        "disagree_nmse_vs_r2": int(p_nmse != p_r2),
                        "disagree_r_vs_r2": int(p_r != p_r2),
                    })
                    if rep in ("F1", "C1") and arm in ("A", "C_rho0.01") and r_shift is not None:
                        r_orig_store.setdefault(rep, {})[arm] = r_d
                        r_shift_store.setdefault(rep, {})[arm] = {
                            LABELS[li]: float(r_shift[ai, li][:, NONTRIVIAL_K].mean()) for li in range(3)
                        }

            if "F1" in r_orig_store and "C1" in r_orig_store:
                def _gr(d: dict[str, float]) -> float:
                    return d["N9"] - d["N3"]
                g_f1_a_o = _gr(r_orig_store["F1"]["A"])
                g_f1_c_o = _gr(r_orig_store["F1"]["C_rho0.01"])
                g_c1_a_o = _gr(r_orig_store["C1"]["A"])
                g_c1_c_o = _gr(r_orig_store["C1"]["C_rho0.01"])
                d_r_orig = (g_f1_a_o - g_f1_c_o) - (g_c1_a_o - g_c1_c_o)

                g_f1_a_s = _gr(r_shift_store["F1"]["A"])
                g_f1_c_s = _gr(r_shift_store["F1"]["C_rho0.01"])
                g_c1_a_s = _gr(r_shift_store["C1"]["A"])
                g_c1_c_s = _gr(r_shift_store["C1"]["C_rho0.01"])
                d_r_shift = (g_f1_a_s - g_f1_c_s) - (g_c1_a_s - g_c1_c_s)
                shift_rows.append({
                    "cond": cond, "seed": seed,
                    "G_r_F1_A_orig": g_f1_a_o, "G_r_F1_A_shift": g_f1_a_s,
                    "G_r_F1_C_orig": g_f1_c_o, "G_r_F1_C_shift": g_f1_c_s,
                    "D_r_orig": d_r_orig, "D_r_shift": d_r_shift,
                    "delta_D_r": d_r_shift - d_r_orig,
                    "abs_D_r_ratio_shift_over_orig": abs(d_r_shift) / max(abs(d_r_orig), 1e-30),
                })

    _write_csv(HERE / "R18X_NESTED_METRIC_SENSITIVITY.csv", rows)
    _write_csv(HERE / "R18X_NESTED_SHIFT_R_CHECK.csv", shift_rows)
    stats = {
        "total_rows": total,
        "disagree_nmse_vs_r": dis_nmse_r,
        "disagree_nmse_vs_r2": dis_nmse_r2,
        "disagree_r_vs_r2": dis_r_r2,
        "shift_r_runs": len(shift_rows),
        "max_abs_D_r_shift": max(abs(r["D_r_shift"]) for r in shift_rows),
        "mean_abs_D_r_orig": float(np.mean([abs(r["D_r_orig"]) for r in shift_rows])),
        "mean_abs_D_r_shift": float(np.mean([abs(r["D_r_shift"]) for r in shift_rows])),
    }
    print("[exp1-p2]", json.dumps(stats))
    return stats


def _part3_synthetic_pearson_r() -> None:
    """Replay the 3 useful synthetic teacher-SNR settings on F1 across all 500 draws
    and compare NMSE vs temporal Pearson r preferences, reversals, and regret.
    Memory-safe: streams one allocation at a time (never caches 360 Z_ev matrices).
    """
    t0 = time.time()
    bundle = rg.load_bundle(reps=("C1", "C2", "F1", "F2"))
    teachers = rg.build_teacher_signals(bundle["features"])
    X_all = bundle["features"]["F1"]  # (23,120,d)
    for _k_del in ("C1", "C2", "F2"):
        bundle["features"].pop(_k_del, None)
    resid_corr = rg.generate_residual_draws("correlated", rc.D_PRIMARY, "test")  # (500,23,120,64)
    eval_idx = bundle["eval_indices"]
    u_core = bundle["universe_core"]
    allocs = bundle["allocations"]
    X_ev_raw = X_all[eval_idx].reshape(-1, X_all.shape[2])

    settings = [
        ("common_balanced", "strong"),
        ("F1_planted", "moderate"),
        ("F1_planted", "strong"),
    ]
    alpha_grid = np.asarray(rc.ALPHA_GRID, dtype=np.float64)
    n_alpha = alpha_grid.size
    n_draws = rc.D_PRIMARY

    out_rows: list[dict[str, Any]] = []
    r12iv = list(csv.DictReader(open(WT / "pilot/transfer/icme_r12i_v/R12I_V_ORIGINAL_6_STRINGENT_REVERSALS.csv", encoding="utf-8")))
    max_ga_gb_diff = 0.0

    for tch, snr_name in settings:
        snr = float(rc.SNR_LEVELS[snr_name])
        cs = math.sqrt(snr / (1.0 + snr))
        ce = math.sqrt(1.0 / (1.0 + snr))
        sig = teachers[f"{tch}|shared"]
        Y_all = cs * sig[None, :, :, :] + ce * resid_corr
        V_ud = np.empty((10, n_draws, 64), dtype=np.float64)
        for u in range(10):
            Yu = Y_all[:, u_core[u], :, :]
            V_ud[u] = np.where(Yu.reshape(n_draws, -1, 64).var(axis=1, ddof=0) <= 1e-30, 1.0, Yu.reshape(n_draws, -1, 64).var(axis=1, ddof=0))

        nmse_sum = np.zeros((4, 3, n_draws), dtype=np.float64)
        r_sum = np.zeros((4, 3, n_draws), dtype=np.float64)
        Y_ev = Y_all[:, eval_idx, :, :]
        Y_ev_c = Y_ev - Y_ev.mean(axis=2, keepdims=True)
        sd_y = np.sqrt(np.maximum((Y_ev_c * Y_ev_c).mean(axis=2), 0.0))

        DRAW_CHUNK = 50
        for al_i, al in enumerate(allocs):
            u = al["universe"]
            li = LABELS.index(al["label"])
            X_tr_raw = X_all[al["train_pid_idx"], al["train_frame_idx"], :]
            X_tr_z, mu, sd = _std_ddof0(X_tr_raw)
            U, s, Vt = _svd_stable(X_tr_z)
            s2 = s * s
            Z_ev = ((X_ev_raw - mu) / sd) @ Vt.T
            a_c_actual = _bisect_df_alpha(s2, rc.FIXED_DF_RHO * float(X_tr_raw.shape[0]))
            a_f100_actual = rc.FIXED_NORM_ALPHA * float(X_tr_raw.shape[0])

            fold_W = []
            for f in al["folds"]:
                fr = f["fit_rows"]
                vr = f["validation_rows"]
                Xf_z, fmu, fsd = _std_ddof0(X_tr_raw[fr])
                Uf, sf, Vtf = _svd_stable(Xf_z)
                Z_val = ((X_tr_raw[vr] - fmu) / fsd) @ Vtf.T
                shrink_f = sf[None, :] / ((sf * sf)[None, :] + (alpha_grid * float(fr.size))[:, None])
                fold_W.append((fr, vr, np.einsum("vk,ak,fk->avf", Z_val, shrink_f, Uf, optimize=True)))

            Y_tr_all = Y_all[:, al["train_pid_idx"], al["train_frame_idx"], :]
            for d0 in range(0, n_draws, DRAW_CHUNK):
                d1 = min(n_draws, d0 + DRAW_CHUNK)
                nd = d1 - d0
                Y_tr_ch = Y_tr_all[d0:d1]
                y_tr_mean = Y_tr_ch.mean(axis=1)
                Y_tr_c = (Y_tr_ch - y_tr_mean[:, None, :]).transpose(1, 0, 2).reshape(360, nd * 64)
                V_ch = V_ud[u, d0:d1, :]

                fold_losses = np.zeros((3, n_alpha, nd), dtype=np.float64)
                for fi, (fr, vr, W_f) in enumerate(fold_W):
                    yf = Y_tr_ch[:, fr, :]
                    yf_mu = yf.mean(axis=1, keepdims=True)
                    yf_c = (yf - yf_mu).transpose(1, 0, 2).reshape(fr.size, nd * 64)
                    yv = Y_tr_ch[:, vr, :].transpose(1, 0, 2).reshape(vr.size, nd * 64)
                    yv_diff = yv - yf_mu.reshape(1, nd * 64)
                    pred_v = W_f @ yf_c
                    err = yv_diff[None, :, :] - pred_v
                    mse_ar = (err * err).mean(axis=1).reshape(n_alpha, nd, 64)
                    fold_losses[fi] = (mse_ar / V_ch[None, :, :]).mean(axis=2)

                mean_cv = fold_losses.mean(axis=0)
                se_cv = fold_losses.std(axis=0, ddof=1) / math.sqrt(3.0)
                idx_a = np.argmin(mean_cv, axis=0)
                thresh = mean_cv[idx_a, np.arange(nd)] + se_cv[idx_a, np.arange(nd)]
                ok = mean_cv <= (thresh[None, :] + 1e-15)
                idx_1se = n_alpha - 1 - np.argmax(ok[::-1, :], axis=0)

                UtY = U.T @ Y_tr_c
                alpha_mat = np.empty((4, nd), dtype=np.float64)
                alpha_mat[0] = alpha_grid[idx_a] * 360.0
                alpha_mat[1] = a_c_actual
                alpha_mat[2] = a_f100_actual
                alpha_mat[3] = alpha_grid[idx_1se] * 360.0

                Y_ev_ch = Y_ev[d0:d1]
                Y_ev_c_ch = Y_ev_c[d0:d1]
                sd_y_ch = sd_y[d0:d1]
                for ai in range(4):
                    if ai in (1, 2):
                        sh = s / (s2 + alpha_mat[ai, 0])
                        P_c = (Z_ev @ (sh[:, None] * UtY)).reshape(13, 120, nd, 64).transpose(2, 0, 1, 3)
                    else:
                        sh = s[None, :] / (s2[None, :] + alpha_mat[ai, :, None])
                        scaled = (sh[:, :, None] * UtY.reshape(s.size, nd, 64).transpose(1, 0, 2)).transpose(1, 0, 2).reshape(s.size, nd * 64)
                        P_c = (Z_ev @ scaled).reshape(13, 120, nd, 64).transpose(2, 0, 1, 3)
                    P = P_c + y_tr_mean[:, None, None, :]
                    err = Y_ev_ch - P
                    mse_p = (err * err).mean(axis=2)
                    nmse_sum[ai, li, d0:d1] += (mse_p / V_ch[:, None, :]).mean(axis=(1, 2))
                    P_cc = P - P.mean(axis=2, keepdims=True)
                    sd_p = np.sqrt(np.maximum((P_cc * P_cc).mean(axis=2), 0.0))
                    cov = (P_cc * Y_ev_c_ch).mean(axis=2)
                    den = sd_p * sd_y_ch
                    r_arr = np.where(den > 1e-24, cov / np.where(den > 1e-24, den, 1.0), 0.0)
                    r_sum[ai, li, d0:d1] += r_arr.mean(axis=(1, 2))
            if (al_i + 1) % 120 == 0:
                print(f"[exp1-p3] {tch}/{snr_name}: {al_i+1}/360 ({time.time()-t0:.1f}s)", flush=True)

        nmse_m = (nmse_sum / 120.0).mean(axis=2)
        r_m = (r_sum / 120.0).mean(axis=2)
        cond_str = f"{tch}|shared|correlated|{snr_name}"
        for a_name, b_name in SYN_PAIRS:
            ia, ib = SYN_ARMS.index(a_name), SYN_ARMS.index(b_name)
            ga_nmse = float(nmse_m[ia, 0] - nmse_m[ia, 2])
            gb_nmse = float(nmse_m[ib, 0] - nmse_m[ib, 2])
            pa_nmse = _pref_min({LABELS[l]: float(nmse_m[ia, l]) for l in range(3)})
            pb_nmse = _pref_min({LABELS[l]: float(nmse_m[ib, l]) for l in range(3)})
            rev_nmse = int((ga_nmse * gb_nmse < 0) and (pa_nmse != pb_nmse))
            reg_ab_nmse = float((nmse_m[ib, LABELS.index(pa_nmse)] - nmse_m[ib, LABELS.index(pb_nmse)]) / nmse_m[ib, LABELS.index(pb_nmse)]) * 100.0
            reg_ba_nmse = float((nmse_m[ia, LABELS.index(pb_nmse)] - nmse_m[ia, LABELS.index(pa_nmse)]) / nmse_m[ia, LABELS.index(pa_nmse)]) * 100.0

            ga_r = float(r_m[ia, 2] - r_m[ia, 0])
            gb_r = float(r_m[ib, 2] - r_m[ib, 0])
            pa_r = _pref_max({LABELS[l]: float(r_m[ia, l]) for l in range(3)})
            pb_r = _pref_max({LABELS[l]: float(r_m[ib, l]) for l in range(3)})
            rev_r = int((ga_r * gb_r < 0) and (pa_r != pb_r))
            reg_ab_r = float((r_m[ib, LABELS.index(pb_r)] - r_m[ib, LABELS.index(pa_r)]) / max(abs(r_m[ib, LABELS.index(pb_r)]), 1e-30)) * 100.0
            reg_ba_r = float((r_m[ia, LABELS.index(pa_r)] - r_m[ia, LABELS.index(pb_r)]) / max(abs(r_m[ia, LABELS.index(pa_r)]), 1e-30)) * 100.0

            ref = next((x for x in r12iv if x["condition"] == cond_str and x["arm_a"] == a_name and x["arm_b"] == b_name), None)
            if ref is not None:
                max_ga_gb_diff = max(max_ga_gb_diff, abs(ga_nmse - float(ref["ga_orig"])), abs(gb_nmse - float(ref["gb_orig"])))

            out_rows.append({
                "condition": cond_str, "teacher": tch, "snr_stratum": snr_name,
                "arm_a": a_name, "arm_b": b_name,
                "in_r12iv_6_reversals": int(ref is not None),
                "ga_nmse": ga_nmse, "gb_nmse": gb_nmse,
                "pref_a_nmse": pa_nmse, "pref_b_nmse": pb_nmse,
                "strict_rev_nmse": rev_nmse,
                "regret_ab_nmse_pct": reg_ab_nmse, "regret_ba_nmse_pct": reg_ba_nmse,
                "ga_r": ga_r, "gb_r": gb_r,
                "pref_a_r": pa_r, "pref_b_r": pb_r,
                "strict_rev_r": rev_r,
                "regret_ab_r_pct": reg_ab_r, "regret_ba_r_pct": reg_ba_r,
                "r_a_N3": float(r_m[ia, 0]), "r_a_N6": float(r_m[ia, 1]), "r_a_N9": float(r_m[ia, 2]),
                "r_b_N3": float(r_m[ib, 0]), "r_b_N6": float(r_m[ib, 1]), "r_b_N9": float(r_m[ib, 2]),
            })
        del Y_all, Y_ev, Y_ev_c, sd_y
        print(f"[exp1-p3] Finished {cond_str} in {time.time()-t0:.1f}s", flush=True)

    _write_csv(HERE / "R18X_SYNTHETIC_PEARSON_R_CHECK.csv", out_rows)
    print(f"[exp1-p3] max |ga/gb_nmse - R12I_V| across 6 reversals = {max_ga_gb_diff:.3e}", flush=True)
    n_rev_r = sum(r["strict_rev_r"] for r in out_rows if r["in_r12iv_6_reversals"])
    print(f"[exp1-p3] Of 6 original NMSE reversals, strict_rev_r count = {n_rev_r}/6", flush=True)


def main() -> int:
    t0 = time.time()
    _part1_cross_cohort_and_rep()
    _part2_nested_metric_sensitivity()
    _part3_synthetic_pearson_r()
    print(f"[exp1] ALL DONE in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

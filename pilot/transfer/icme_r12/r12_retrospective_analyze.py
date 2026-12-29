#!/usr/bin/env python3
"""ICME-R12E retrospective aggregation, frozen diagnostics validation and inference."""
from __future__ import annotations

import csv
import json
import math
import pathlib
import sys
from typing import Any

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12_common as rc  # noqa: E402
import r12_synthetic as syn  # noqa: E402

Z95 = 1.959963984540054


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _spearman(x, y) -> float:
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def _pearson(x, y) -> float:
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(stats.pearsonr(x, y).statistic)


def _paired_inference(x: np.ndarray) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float64).ravel()
    n = int(x.size)
    mean = float(np.mean(x)); sd = float(np.std(x, ddof=1)); se = sd / math.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, n - 1))
    tstat = mean / se if se > 0 else float("nan")
    p_t = float(2.0 * stats.t.sf(abs(tstat), n - 1)) if se > 0 else float("nan")
    # corrected bootstrap indexing (int16) seed 20261222
    rng = np.random.default_rng(rc.BOOTSTRAP_SEED)
    idx = rng.integers(0, n, size=(rc.BOOTSTRAP_REPLICATES, n), dtype=np.int16)
    boot = x[idx].mean(axis=1)
    ci_boot = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    # exact sign-flip (2^n)
    if n <= 16:
        signs = ((np.arange(1 << n)[:, None] >> np.arange(n)[None, :]) & 1) * 2 - 1
        flip = signs * x[None, :]
        abs_means = np.abs(flip.mean(axis=1))
        p_sign = float(np.mean(abs_means >= abs(mean) - 1e-15))
    else:
        p_sign = float("nan")
    return {
        "n": n, "mean": mean, "sd_sample": sd, "se": se,
        "ci95_t_low": float(mean - tcrit * se), "ci95_t_high": float(mean + tcrit * se),
        "ci95_bootstrap_low": ci_boot[0], "ci95_bootstrap_high": ci_boot[1],
        "p_two_sided_t": p_t, "p_exact_sign_flip_two_sided": p_sign,
        "negative_count": int(np.sum(x < 0)), "positive_count": int(np.sum(x > 0)),
        "min": float(np.min(x)), "max": float(np.max(x)),
    }


def main() -> int:
    p = rc.PRIV / "retrospective" / "retro_private.npz"
    if not p.is_file():
        raise SystemExit("retrospective private output missing")
    z = np.load(p, allow_pickle=True)
    real = np.asarray(z["real_metrics"], dtype=np.float64)
    diag = np.asarray(z["real_diag"], dtype=np.float64)
    nobs = np.asarray(z["null_obs_energy"], dtype=np.float64)
    nalign = np.asarray(z["null_obs_align"], dtype=np.float64)
    nkex = np.asarray(z["null_k_exact"], dtype=np.float64)
    nktr = np.asarray(z["null_k_train"], dtype=np.float64)
    nalpha = np.asarray(z["null_alpha_norm"], dtype=np.float64)
    alloc_N = np.asarray(z["alloc_N"], dtype=np.int64)
    alloc_draw = np.asarray(z["alloc_draw"], dtype=np.int64)
    reps = [str(x) for x in z["reps"].tolist()]
    arms = [str(x) for x in z["arms"].tolist()]
    metric_keys = [str(x) for x in z["metric_keys"].tolist()]
    diag_keys = [str(x) for x in z["diag_keys"].tolist()]
    max_closure = float(z["max_closure"])
    ai = {a: i for i, a in enumerate(arms)}
    MI = {k: i for i, k in enumerate(metric_keys)}
    idx_nmse, idx_energy, idx_align, idx_zero = MI["nmse"], MI["energy_nmse"], MI["alignment_nmse"], MI["zero_nmse"]
    N_label = alloc_N[0]
    if not np.all(alloc_N == alloc_N[0]):
        raise RuntimeError("alloc_N differs across universes")
    rep_idx = {r: i for i, r in enumerate(reps)}

    # ---------------- 1. Analytic validation vs R11 synthetic-null ----------------
    arm_null = ["A_r11", "C_rho0.01_r11"]
    val_rows = []
    analytic_summary = {}
    for ai_null, aname in enumerate(arm_null):
        obs = nobs[:, :, :, ai_null, :].ravel()
        kex = nkex[:, :, :, ai_null, :].ravel()
        ktr = nktr[:, :, :, ai_null, :].ravel()
        al = nalign[:, :, :, ai_null, :].ravel()
        ratio_ex = obs / np.maximum(kex, 1e-30)
        ratio_tr = obs / np.maximum(ktr, 1e-30)
        analytic_summary[aname] = {
            "n_cells": int(obs.size),
            "observed_energy_mean": float(np.mean(obs)),
            "K_exact_mean": float(np.mean(kex)),
            "K_train_mean": float(np.mean(ktr)),
            "spearman_K_exact_vs_observed": _spearman(kex, obs),
            "pearson_K_exact_vs_observed": _pearson(kex, obs),
            "spearman_K_train_vs_observed": _spearman(ktr, obs),
            "pearson_K_train_vs_observed": _pearson(ktr, obs),
            "ratio_obs_over_K_exact_median": float(np.median(ratio_ex)),
            "ratio_obs_over_K_exact_iqr": [float(np.percentile(ratio_ex, 25)), float(np.percentile(ratio_ex, 75))],
            "ratio_obs_over_K_train_median": float(np.median(ratio_tr)),
            "ratio_obs_over_K_train_iqr": [float(np.percentile(ratio_tr, 25)), float(np.percentile(ratio_tr, 75))],
            "median_abs_log_ratio_K_exact": float(np.median(np.abs(np.log(ratio_ex)))),
            "median_abs_log_ratio_K_train": float(np.median(np.abs(np.log(ratio_tr)))),
            "observed_alignment_mean": float(np.mean(al)),
            "observed_alignment_abs_median": float(np.median(np.abs(al))),
            "alpha_norm_median": float(np.median(nalpha[:, :, :, ai_null, :])),
        }
        # per rep x arm summary
        for ri, rep in enumerate(reps):
            o = nobs[ri, :, :, ai_null, :].ravel()
            ke = nkex[ri, :, :, ai_null, :].ravel()
            kt = nktr[ri, :, :, ai_null, :].ravel()
            val_rows.append({
                "representation": rep, "r11_arm": aname,
                "observed_energy_mean": float(np.mean(o)),
                "K_exact_mean": float(np.mean(ke)),
                "K_train_mean": float(np.mean(kt)),
                "ratio_obs_over_K_exact": float(np.mean(o) / max(np.mean(ke), 1e-30)),
                "ratio_obs_over_K_train": float(np.mean(o) / max(np.mean(kt), 1e-30)),
                "spearman_K_exact_vs_observed_within_rep": _spearman(ke, o),
                "spearman_K_train_vs_observed_within_rep": _spearman(kt, o),
                "n_cells_within_rep": int(o.size),
            })
    _write_csv(HERE / "R12E_ANALYTIC_VALIDATION.csv", val_rows)

    # N3-N9 gap validation per rep/universe/draw/arm
    mask3 = N_label == 3; mask9 = N_label == 9
    gap_summary = {}
    gap_rows = []
    for ai_null, aname in enumerate(arm_null):
        obs_gap = (nobs[:, :, mask3, ai_null, :].mean(axis=2) - nobs[:, :, mask9, ai_null, :].mean(axis=2))
        kex_gap = (nkex[:, :, mask3, ai_null, :].mean(axis=2) - nkex[:, :, mask9, ai_null, :].mean(axis=2))
        ktr_gap = (nktr[:, :, mask3, ai_null, :].mean(axis=2) - nktr[:, :, mask9, ai_null, :].mean(axis=2))
        of = obs_gap.ravel(); kef = kex_gap.ravel(); ktf = ktr_gap.ravel()
        gap_summary[aname] = {
            "n_cells": int(of.size),
            "observed_gap_mean": float(np.mean(of)), "observed_gap_sd": float(np.std(of, ddof=1)),
            "K_exact_gap_mean": float(np.mean(kef)), "K_train_gap_mean": float(np.mean(ktf)),
            "pearson_K_exact_gap_vs_observed_gap": _pearson(kef, of),
            "spearman_K_exact_gap_vs_observed_gap": _spearman(kef, of),
            "pearson_K_train_gap_vs_observed_gap": _pearson(ktf, of),
            "spearman_K_train_gap_vs_observed_gap": _spearman(ktf, of),
            "sign_match_K_exact_fraction": float(np.mean(np.sign(kef) == np.sign(of))),
            "sign_match_K_train_fraction": float(np.mean(np.sign(ktf) == np.sign(of))),
        }
    # per-rep gap means across universes/draws for CSV
    for ai_null, aname in enumerate(arm_null):
        obs_gap = (nobs[:, :, mask3, ai_null, :].mean(axis=(1, 2, 3)) - nobs[:, :, mask9, ai_null, :].mean(axis=(1, 2, 3)))
        kex_gap = (nkex[:, :, mask3, ai_null, :].mean(axis=(1, 2, 3)) - nkex[:, :, mask9, ai_null, :].mean(axis=(1, 2, 3)))
        ktr_gap = (nktr[:, :, mask3, ai_null, :].mean(axis=(1, 2, 3)) - nktr[:, :, mask9, ai_null, :].mean(axis=(1, 2, 3)))
        for ri, rep in enumerate(reps):
            gap_rows.append({"representation": rep, "r11_arm": aname,
                             "observed_N3_minus_N9_energy_mean": float(obs_gap[ri]),
                             "K_exact_N3_minus_N9_mean": float(kex_gap[ri]),
                             "K_train_N3_minus_N9_mean": float(ktr_gap[ri])})
    _write_csv(HERE / "R12E_N3_N9_GAP_VALIDATION.csv", gap_rows)

    # ---------------- 2. Real ds007216 metrics -----------------
    # Average over universes and allocations per participant for each N, rep, arm, metric.
    # real shape (14,10,36,8,13,6)
    real_by_N = {}
    for N in (3, 6, 9):
        mask = N_label == N
        # mean over universes (axis1) and selected allocations (axis2)
        real_by_N[N] = real[:, :, mask, :, :, :].mean(axis=(1, 2))  # (14,8,13,6)
    g_part = {N: real_by_N[N] for N in (3, 6, 9)}
    # Primary F1-C1 interaction; rep-specific G = N3 - N9
    primary_rows = []
    primary_results: dict[str, Any] = {}
    for arm in arms:
        a = ai[arm]
        GP = {N: g_part[N][:, a, :, :] for N in (3, 6, 9)}  # (14,13,6)
        # G per rep/participant/metric
        G_rep = GP[3] - GP[9]  # (14,13,6)
        rf = rep_idx["F1"]; rc1 = rep_idx["C1"]
        I_part = G_rep[rf] - G_rep[rc1]  # (13,6)
        I_d = _paired_inference(I_part[:, idx_nmse])
        I_e = _paired_inference(I_part[:, idx_energy])
        I_a = _paired_inference(I_part[:, idx_align])
        primary_rows.append({
            "arm": arm, "contrast": "F1_minus_C1_Arm", "representation_pair": "F1-C1",
            "metric": "common_reference_nmse",
            "mean": I_d["mean"], "ci95_t_low": I_d["ci95_t_low"], "ci95_t_high": I_d["ci95_t_high"],
            "ci95_bootstrap_low": I_d["ci95_bootstrap_low"], "ci95_bootstrap_high": I_d["ci95_bootstrap_high"],
            "p_two_sided_t": I_d["p_two_sided_t"], "p_exact_sign_flip_two_sided": I_d["p_exact_sign_flip_two_sided"],
            "positive_count": I_d["positive_count"], "negative_count": I_d["negative_count"],
            "energy_mean": I_e["mean"], "alignment_mean": I_a["mean"],
        })
        primary_results[arm] = {
            "I_F1_minus_C1_nmse": I_d, "I_energy": I_e, "I_alignment": I_a,
            "G_C1": _paired_inference(G_rep[rc1, :, idx_nmse]),
            "G_F1": _paired_inference(G_rep[rf, :, idx_nmse]),
        }
    _write_csv(HERE / "R12E_REAL_PRIMARY_INTERACTIONS.csv", primary_rows)

    # Absolute performance for C1/F1 N3/N9 per arm
    abs_rows = []
    for rep in ("C1", "F1"):
        ri = rep_idx[rep]
        for arm in arms:
            a = ai[arm]
            for N in (3, 9):
                vals = g_part[N][ri, a, :, idx_nmse]
                inf = _paired_inference(vals)
                abs_rows.append({
                    "representation": rep, "arm": arm, "allocation": f"N{N}",
                    "metric": "common_reference_nmse", "mean": inf["mean"],
                    "ci95_t_low": inf["ci95_t_low"], "ci95_t_high": inf["ci95_t_high"],
                    "p_two_sided_t": inf["p_two_sided_t"], "positive_count": inf["positive_count"],
                    "negative_count": inf["negative_count"],
                    "energy_mean": float(np.mean(g_part[N][ri, a, :, idx_energy])),
                    "alignment_mean": float(np.mean(g_part[N][ri, a, :, idx_align])),
                    "zero_mean": float(np.mean(g_part[N][ri, a, :, idx_zero])),
                })
    _write_csv(HERE / "R12E_REAL_ABSOLUTE.csv", abs_rows)

    # G for all 14 reps vs C1 per arm (participant-level mean across eval participants)
    all_g_rows = []
    for arm in arms:
        a = ai[arm]
        G_rep = g_part[3][:, a, :, :] - g_part[9][:, a, :, :]  # (14,13,6)
        for ri, rep in enumerate(reps):
            inf = _paired_inference(G_rep[ri, :, idx_nmse])
            ie = _paired_inference(G_rep[ri, :, idx_energy])
            ia = _paired_inference(G_rep[ri, :, idx_align])
            all_g_rows.append({
                "representation": rep, "arm": arm, "G_nmse_mean": inf["mean"],
                "G_ci95_low": inf["ci95_t_low"], "G_ci95_high": inf["ci95_t_high"],
                "G_p_t": inf["p_two_sided_t"], "G_signflip_p": inf["p_exact_sign_flip_two_sided"],
                "G_energy_mean": ie["mean"], "G_alignment_mean": ia["mean"],
            })
    _write_csv(HERE / "R12E_REAL_G_ALL_REPS.csv", all_g_rows)

    # Real decomposition predicted-null diagnostic summary per arm/reps
    # For fixed arms, compare K_exact vs real observed energy averaged over allocations/reps
    diag_real_rows = []
    for ri, rep in enumerate(reps):
        for arm in arms:
            a = ai[arm]
            for N in (3, 6, 9):
                mask = N_label == N
                obs_e = float(np.mean(real[ri, :, mask, a, :, idx_energy]))
                k_ex = float(np.mean(diag[ri, :, mask, a, 1]))
                k_tr = float(np.mean(diag[ri, :, mask, a, 0]))
                diag_real_rows.append({
                    "representation": rep, "arm": arm, "allocation": f"N{N}",
                    "observed_real_energy_nmse": obs_e,
                    "K_exact_mean": k_ex, "K_train_mean": k_tr,
                    "ratio_obs_over_K_exact": obs_e / max(k_ex, 1e-30),
                    "mean_effective_df": float(np.mean(diag[ri, :, mask, a, 2])),
                    "mean_alpha_norm": float(np.mean(diag[ri, :, mask, a, 3])),
                })
    _write_csv(HERE / "R12E_REAL_DIAGNOSTICS.csv", diag_real_rows)

    # Replay parity vs frozen R11 sweep private metrics for fixed_df_0.01 and fixed_df_0.05
    parity = {}
    try:
        cu = np.load(rc.R11_PRIV / "results" / "r11_sweep_cond_u_private.npz", allow_pickle=True)
        cond_u = np.asarray(cu["cond_u"], dtype=np.float64)  # (5,14,3,15,10,13)
        rho_grid = np.asarray(cu["rho_grid"], dtype=np.float64)
        reps_cu = [str(x) for x in cu["reps"].tolist()]
        metric_names_cu = [str(x) for x in cu["metric_names"].tolist()]
        map_cu = {k: i for i, k in enumerate(metric_names_cu)}
        # our real averaged over draws per universe: real shape (14,10,36,8,13,6); need mean over draws for N per universe
        for arm_name, rho in (("fixed_df_0.01", 0.01), ("fixed_df_0.05", 0.05)):
            ri_rho = int(np.argmin(np.abs(rho_grid - rho)))
            diffs = []
            for ri, rep in enumerate(reps):
                ri_cu = reps_cu.index(rep)
                for u in range(10):
                    for ni, N in enumerate((3, 6, 9)):
                        mask = (N_label == N)
                        # resample: within universe u (axis1), mean over draws/allocs per participant
                        our = real[ri, u, mask, ai[arm_name], :, :].mean(axis=0)  # (13,6)
                        for mname in ("nmse", "energy_nmse", "alignment_nmse"):
                            cu_k = {"nmse": "common_reference_nmse", "energy_nmse": "energy_nmse", "alignment_nmse": "alignment_nmse"}[mname]
                            theirs = cond_u[ri_rho, ri_cu, ni, map_cu[cu_k], u, :]
                            diffs.append(np.max(np.abs(our[:, MI[mname]] - theirs)))
            parity[arm_name] = {"max_abs_diff_vs_R11_private": float(max(diffs)), "n_compared_arrays": len(diffs)}
        # R10 Arm A parity via participant condition arrays
        p10 = np.load(rc.R10_PRIV / "results" / "participant_condition_arrays_private.npz", allow_pickle=True)
        diffs_A = []
        for ri, rep in enumerate(reps):
            for N in (3, 6, 9):
                key = f"cond__A__{rep}__N{N}__common_reference_nmse"
                if key not in p10.files:
                    continue
                theirs = p10[key]  # (10 universes,13)
                mask = (N_label == N)
                # our mean over draws per universe: shape (10,13)
                vals = []
                for u in range(10):
                    vals.append(real[ri, u, mask, ai["A_tuned_ridge"], :, idx_nmse].mean(axis=0))
                ours = np.stack(vals, axis=0)
                if theirs.shape == ours.shape:
                    diffs_A.append(float(np.max(np.abs(ours - theirs))))
        parity["Arm_A"] = {"max_abs_diff_vs_R10_private": float(max(diffs_A)) if diffs_A else None,
                           "n_compared_arrays": len(diffs_A)}
    except Exception as exc:
        parity["error"] = repr(exc)

    # ---------------- 3. Classifications (frozen rules) ----------------
    sA = analytic_summary["A_r11"]; sC = analytic_summary["C_rho0.01_r11"]
    gA = gap_summary["A_r11"]; gC = gap_summary["C_rho0.01_r11"]
    cond1 = bool(sC["spearman_K_exact_vs_observed"] >= 0.90 and sA["spearman_K_exact_vs_observed"] >= 0.90)
    cond2 = bool(sC["spearman_K_train_vs_observed"] >= 0.80 or sA["spearman_K_train_vs_observed"] >= 0.80)
    cond3 = bool(gA["pearson_K_exact_gap_vs_observed_gap"] >= 0.80 and gC["pearson_K_exact_gap_vs_observed_gap"] >= 0.80)
    if cond1 and cond2 and cond3:
        retro_label = "RETRO_DIAGNOSTIC_SUPPORTED"
    elif cond1 or cond2 or cond3:
        retro_label = "RETRO_DIAGNOSTIC_PARTIAL"
    else:
        retro_label = "RETRO_DIAGNOSTIC_NOT_SUPPORTED"
    # Real control labels for primary F1-C1 interaction
    I_A = primary_results["A_tuned_ridge"]["I_F1_minus_C1_nmse"]
    I_N = primary_results["NEC_0.05"]["I_F1_minus_C1_nmse"]
    ratio_nec_A = abs(I_N["mean"]) / max(abs(I_A["mean"]), 1e-30)
    if ratio_nec_A <= 0.5:
        real_label = "REAL_INTERACTION_ATTENUATED"
    elif ratio_nec_A < 1.5:
        real_label = "REAL_INTERACTION_SIMILAR"
    else:
        real_label = "REAL_INTERACTION_STRENGTHENED"
    real_control = {
        "I_F1_C1_ArmA_mean": I_A["mean"], "I_F1_C1_NEC005_mean": I_N["mean"],
        "ratio_abs_NEC_over_A": float(ratio_nec_A), "label": real_label,
        "sign_reversal_vs_A": bool(np.sign(I_A["mean"]) != np.sign(I_N["mean"])),
        "all_arm_I_means": {a: primary_results[a]["I_F1_minus_C1_nmse"]["mean"] for a in arms},
    }
    out = {
        "schema": "icme-r12e-retrospective-summary-v1",
        "stage": "ICME-R12E",
        "created_utc": rc.now_utc(),
        "reps": reps, "arms": arms,
        "n_allocations": int(real.shape[2]), "max_closure": max_closure,
        "analytic_validation_vs_R11_synthetic_null": analytic_summary,
        "n3_n9_gap_validation": gap_summary,
        "primary_interaction_results": primary_results,
        "retrospective_diagnostic_condition_exact_spearman": cond1,
        "retrospective_diagnostic_condition_train_spearman": cond2,
        "retrospective_diagnostic_condition_gap_pearson": cond3,
        "retrospective_diagnostic_label": retro_label,
        "real_control_effect": real_control,
        "replay_parity": parity,
    }
    rc.write_json(HERE / "R12E_RETROSPECTIVE_SUMMARY.json", out)
    print(json.dumps({
        "retro_label": retro_label,
        "spearman_exact_A": sA["spearman_K_exact_vs_observed"],
        "spearman_exact_C": sC["spearman_K_exact_vs_observed"],
        "spearman_train_A": sA["spearman_K_train_vs_observed"],
        "spearman_train_C": sC["spearman_K_train_vs_observed"],
        "gap_pearson_A": gA["pearson_K_exact_gap_vs_observed_gap"],
        "gap_pearson_C": gC["pearson_K_exact_gap_vs_observed_gap"],
        "real_control": real_control,
        "replay_parity": parity,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

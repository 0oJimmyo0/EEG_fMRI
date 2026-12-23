#!/usr/bin/env python3
"""R12F-D retrospective phase-surrogate null analysis and observed parity."""
from __future__ import annotations

import csv
import math
import pathlib
import sys

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "icme_r12"))
import r12f_common as rc  # noqa: E402
import r12_synthetic as syn  # noqa: E402

T975_12 = 2.1788128296634177
MI = {k: i for i, k in enumerate(syn.METRIC_KEYS)}
DIAG_ARMS = ("A_tuned_ridge", "fixed_df_0.01", "fixed_norm_100")
DIAG_IDX = {a: i for i, a in enumerate(DIAG_ARMS)}
S_DRAWS = 199
REPS = ["F1", "C1", "C2", "F2"]
VARIANTS = ("mean_preserved", "centered")
CONTRASTS = {"F1_minus_C1": ("F1", "C1"), "C2_minus_C1": ("C2", "C1"),
             "F2_minus_C1": ("F2", "C1"), "F2_minus_C2": ("F2", "C2")}
COMPS = (("nmse", "total"), ("energy_nmse", "energy"), ("alignment_nmse", "alignment"))


def _write_csv(path, rows):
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


def _summary(x):
    x = np.asarray(x, float); m = float(np.mean(x)); sd = float(np.std(x, ddof=1)) if x.size > 1 else 0.0
    return m, sd


def main() -> int:
    # Load all task files
    missing = []
    for v in VARIANTS:
        for rep in REPS:
            for u in range(10):
                p = rc.PRIV / "retro_phase" / "tasks" / f"{v}_{rep}_u{u:02d}.npz"
                if not p.is_file():
                    missing.append(str(p.name))
    if missing:
        print("missing retro task files:", len(missing), missing[:5])
        return 2
    G_surr = {v: {rep: None for rep in REPS} for v in VARIANTS}
    G_obs_tasks = {rep: np.zeros((10, len(DIAG_ARMS), rc.EVAL_PARTICIPANTS, len(syn.METRIC_KEYS))) for rep in REPS}
    for v in VARIANTS:
        for rep in REPS:
            arr_u = []
            for u in range(10):
                with np.load(rc.PRIV / "retro_phase" / "tasks" / f"{v}_{rep}_u{u:02d}.npz", allow_pickle=True) as z:
                    arr_u.append(np.asarray(z["G_surr"], dtype=np.float64))
                    gobs = np.asarray(z["G_obs"], dtype=np.float64)
                    G_obs_tasks[rep][u] = gobs
            G_surr[v][rep] = np.mean(np.stack(arr_u, axis=0), axis=0)  # S,3,13,6 averaged over universes
    # Observed per rep from tasks averaged over universes
    G_obs = {rep: G_obs_tasks[rep].mean(axis=0) for rep in REPS}  # 3,13,6
    # Observed from frozen R12 retrospective private for parity and all 8 arms
    with np.load(rc.R12_PRIV / "retrospective" / "retro_private.npz", allow_pickle=True) as z:
        real = np.asarray(z["real_metrics"], dtype=np.float64)
        r_reps = [str(x) for x in z["reps"].tolist()]
        r_arms = [str(x) for x in z["arms"].tolist()]
        alloc_N = np.asarray(z["alloc_N"], dtype=np.int64)[0]
    mask3 = alloc_N == 3; mask9 = alloc_N == 9
    # R12 real metrics average over universes and allocations per N (14,8,13,6)
    real_avgN = {N: real[:, :, (alloc_N == N), :, :, :].mean(axis=(1, 2)) for N in (3, 6, 9)}
    G_real_obs_all = {rep: {} for rep in r_reps}
    parity_rows = []
    for rep in r_reps:
        ri = r_reps.index(rep)
        for arm in DIAG_ARMS:
            ai = r_arms.index(arm)
            g = real_avgN[3][ri, ai, :, :] - real_avgN[9][ri, ai, :, :]  # 13,6
            G_real_obs_all[rep][arm] = g
            if rep in REPS:
                p = np.max(np.abs(G_obs[rep][DIAG_IDX[arm]] - g))
                parity_rows.append({"representation": rep, "arm": arm,
                                    "max_abs_diff_phase_obs_vs_R12_private_G": float(p)})
    max_parity = float(max(r["max_abs_diff_phase_obs_vs_R12_private_G"] for r in parity_rows))
    # Build observed interaction per contrast/arm/component (participant-level)
    obs_rows = []; surr_rows = []; class_rows = []
    for cname, (rn, fn) in CONTRASTS.items():
        for arm in DIAG_ARMS:
            for key, comp in COMPS:
                ki = MI[key]
                Ip = G_real_obs_all[rn][arm][:, ki] - G_real_obs_all[fn][arm][:, ki]  # 13
                mean_i = float(np.mean(Ip)); sd_i = float(np.std(Ip, ddof=1)); se_i = sd_i / math.sqrt(len(Ip))
                tstat = mean_i / se_i if se_i > 0 else float("nan")
                p_t = float(2 * stats.t.sf(abs(tstat), len(Ip) - 1)) if se_i > 0 else float("nan")
                obs_rows.append({"contrast": cname, "arm": arm, "component": comp,
                                 "observed_mean": mean_i, "observed_sd": sd_i,
                                 "ci95_t_low": float(mean_i - T975_12 * se_i),
                                 "ci95_t_high": float(mean_i + T975_12 * se_i),
                                 "p_t": p_t, "negative_count": int(np.sum(Ip < 0)),
                                 "positive_count": int(np.sum(Ip > 0))})
                for v in VARIANTS:
                    # participant-level surrogate interaction average over13 participants
                    Ip_s = G_surr[v][rn][:, DIAG_IDX[arm], :, ki] - G_surr[v][fn][:, DIAG_IDX[arm], :, ki]
                    I_s = Ip_s.mean(axis=1)  # S
                    sm, ssd = _summary(I_s)
                    qlo, qhi = np.percentile(I_s, [2.5, 97.5])
                    p_le = (1.0 + np.sum(I_s <= mean_i)) / (S_DRAWS + 1.0)
                    p_ge = (1.0 + np.sum(I_s >= mean_i)) / (S_DRAWS + 1.0)
                    p_rank = float(min(1.0, 2.0 * min(p_le, p_ge)))
                    p_center = float((1.0 + np.sum(np.abs(I_s - sm) >= abs(mean_i - sm))) / (S_DRAWS + 1.0))
                    exceeds = bool((mean_i < qlo or mean_i > qhi) and p_rank <= 0.05)
                    surr_rows.append({
                        "variant": v, "contrast": cname, "arm": arm, "component": comp,
                        "observed_mean": mean_i, "surr_mean": sm, "surr_sd": ssd,
                        "surr_q025": float(qlo), "surr_q975": float(qhi),
                        "surr_min": float(np.min(I_s)), "surr_max": float(np.max(I_s)),
                        "rank_p_two_sided_add1": p_rank,
                        "centered_p_two_sided_add1": p_center,
                        "observed_outside_95": bool(mean_i < qlo or mean_i > qhi),
                        "exceeds_null": exceeds,
                        "n_surrogates": S_DRAWS,
                        "surr_mean_mc_se": float(ssd / math.sqrt(S_DRAWS)),
                    })
    _write_csv(HERE / "R12F_D_RETRO_OBSERVED.csv", obs_rows)
    _write_csv(HERE / "R12F_D_RETRO_SURROGATE_NULL.csv", surr_rows)
    # Classifications per contrast/arm/component/variant and cross-variant consistency
    primary_components = {}
    for r in surr_rows:
        key = (r["contrast"], r["arm"], r["component"])
        primary_components.setdefault(key, {})[r["variant"]] = r
    for key, d in primary_components.items():
        checks = {v: d[v]["exceeds_null"] for v in VARIANTS}
        primary = d["mean_preserved"]
        centered = d["centered"]
        dir_consistent = bool(np.sign(primary["observed_mean"] - primary["surr_mean"]) ==
                              np.sign(centered["observed_mean"] - centered["surr_mean"]))
        label = "RETRO_OBSERVED_EXCEEDS_SURROGATE_NULL" if (
            primary["exceeds_null"] and centered["exceeds_null"] and dir_consistent) else (
            "RETRO_INCONCLUSIVE" if (primary["observed_outside_95"] or centered["observed_outside_95"]) else "RETRO_NO_EXCEEDANCE")
        class_rows.append({
            "contrast": key[0], "arm": key[1], "component": key[2],
            "primary_variant": "mean_preserved",
            "observed_mean": primary["observed_mean"],
            "surr_mean_primary": primary["surr_mean"],
            "rank_p_primary": primary["rank_p_two_sided_add1"],
            "exceeds_primary": primary["exceeds_null"],
            "exceeds_centered_sensitivity": checks.get("centered", False),
            "direction_consistent_across_variants": dir_consistent,
            "classification": label,
        })
    _write_csv(HERE / "R12F_D_RETRO_CLASSIFICATION.csv", class_rows)
    # Primary table & parity summary
    prim_obs = [r for r in obs_rows if r["contrast"] == "F1_minus_C1" and r["arm"] in ("A_tuned_ridge", "fixed_df_0.01", "fixed_norm_100") and r["component"] == "total"]
    summary = {
        "schema": "icme-r12f-d-retro-analysis-v1", "stage": "ICME-R12F-D",
        "created_utc": rc.now_utc(), "n_surrogates": S_DRAWS,
        "reps": REPS, "variants": list(VARIANTS),
        "parity_max_abs_phase_G_vs_R12_private": max_parity,
        "parity_rows": parity_rows,
        "primary_F1_minus_C1_observed": prim_obs,
        "classification_rows": class_rows,
        "surrogate_rows": surr_rows,
        "retrospective_note": "Exploratory only; phase surrogate preserves observed target covariance/spectra/ROI circular covariance/participant means (mean_preserved) or removes participant temporal means (centered); fixed observed common-reference V normalization preserved across refits; Arm A selection repeated inside every surrogate refit.",
    }
    rc.write_json(HERE / "R12F_D_RETRO_SUMMARY.json", summary)
    print(f"R12F-D retro analysis done; parity max={max_parity:.2e}; rows obs/surr={len(obs_rows)}/{len(surr_rows)}")
    for r in prim_obs:
        print(r["contrast"], r["arm"], r["component"], round(r["observed_mean"], 6))
    for r in surr_rows:
        if r["contrast"] == "F1_minus_C1" and r["arm"] in ("A_tuned_ridge", "fixed_df_0.01") and r["component"] == "total":
            print(r["variant"], r["arm"], r["component"], "obs", round(r["observed_mean"], 6),
                  "surr mean", round(r["surr_mean"], 6), "q", round(r["surr_q025"], 6), round(r["surr_q975"], 6),
                  "p", round(r["rank_p_two_sided_add1"], 4), "exceeds", r["exceeds_null"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

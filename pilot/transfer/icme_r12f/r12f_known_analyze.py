#!/usr/bin/env python3
"""R12F-C known-signal observed, analytical null/alternative and surrogate power analysis."""
from __future__ import annotations

import csv
import glob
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
from r12f_known import KNOWN_GROUPS, KNOWN_REPS, KNOWN_SNRS, COMP, MI

Z95 = 1.959963984540054
ARM_NAMES = ("A_tuned_ridge", "fixed_df_0.01", "fixed_df_0.05", "fixed_norm_100")
FIXED_NAMES = ("fixed_df_0.01", "fixed_df_0.05", "fixed_norm_100")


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


def _mean_ci(x):
    x = np.asarray(x, float); m = float(np.mean(x)); sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    se = sd / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return m, se, m - Z95 * se if len(x) > 1 else float("nan"), m + Z95 * se if len(x) > 1 else float("nan")


def load_known_obs():
    data = {}
    for group in KNOWN_GROUPS:
        data[group] = {}
        for snr in KNOWN_SNRS:
            obs_parts = []; null_parts = []; alt_parts = []
            for rep_start in range(0, KNOWN_REPS, 10):
                rep_end = min(KNOWN_REPS, rep_start + 10)
                tag = f"{group}_{str(snr).replace('.', 'p')}_{rep_start:03d}_{rep_end:03d}.npz"
                p = rc.PRIV / "known" / "chunks" / tag
                if not p.is_file():
                    raise FileNotFoundError(str(p))
                with np.load(p, allow_pickle=True) as z:
                    obs_parts.append(np.asarray(z["obs"], dtype=np.float64))
                    null_parts.append(np.asarray(z["null_oracle"], dtype=np.float64))
                    alt_parts.append(np.asarray(z["alt_oracle"], dtype=np.float64))
            data[group][float(snr)] = {
                "obs": np.concatenate(obs_parts, axis=0),
                "null": np.concatenate(null_parts, axis=0),
                "alt": np.concatenate(alt_parts, axis=0),
            }
    return data


def main() -> int:
    data = load_known_obs()
    rows = [];
    null_tests = []
    for group, spec in KNOWN_GROUPS.items():
        scen = list(spec["scenarios"]); rn = spec["aligned"]; fn = [s for s in scen if s != rn][0]
        ri, fi = scen.index(rn), scen.index(fn)
        for snr in KNOWN_SNRS:
            d = data[group][float(snr)]
            obs = d["obs"]  # R,2scen,2alloc,4arms,13,6
            null = d["null"]; alt = d["alt"]  # R,3fixed,6 fields
            # observed known-signal interaction participant-level per rep
            for ai, arm in enumerate(ARM_NAMES):
                for key, comp in (("energy_nmse", "energy"), ("alignment_nmse", "alignment"), ("nmse", "total")):
                    k = MI[key]
                    Gr = obs[:, ri, 0, ai, :, k] - obs[:, ri, 1, ai, :, k]
                    Gf = obs[:, fi, 0, ai, :, k] - obs[:, fi, 1, ai, :, k]
                    Ipart = Gr - Gf  # R,13
                    Irep = Ipart.mean(axis=1)
                    m, se, lo, hi = _mean_ci(Irep)
                    rows.append({"group": group, "snr": float(snr), "arm": arm, "component": comp,
                                 "observed_interaction_mean": m, "observed_se": se,
                                 "observed_ci95_low": lo, "observed_ci95_high": hi,
                                 "positive_rep_fraction": float(np.mean(Irep > 0))})
            # fixed-arm analytical null vs alternative total interaction shifts
            for afi, arm in enumerate(FIXED_NAMES):
                # fields: energy_mean0 energy_var1 align_mean2 align_var3 total_mean4 total_var5
                null_mean = null[:, afi, 4]; alt_mean = alt[:, afi, 4]
                null_var = null[:, afi, 5]; alt_var = alt[:, afi, 5]
                shift = alt_mean - null_mean
                sm, sse, slo, shi = _mean_ci(shift)
                null_sd_rms = float(np.sqrt(np.mean(null_var)))
                # observed participant-average total interaction vs oracle null interval
                k = MI["nmse"]
                Gr = obs[:, ri, 0, ARM_NAMES.index(arm), :, k] - obs[:, ri, 1, ARM_NAMES.index(arm), :, k]
                Gf = obs[:, fi, 0, ARM_NAMES.index(arm), :, k] - obs[:, fi, 1, ARM_NAMES.index(arm), :, k]
                Iobs = (Gr - Gf).mean(axis=1)
                lo = null_mean - Z95 * np.sqrt(np.maximum(null_var, 0.0))
                hi = null_mean + Z95 * np.sqrt(np.maximum(null_var, 0.0))
                rej_oracle = float(np.mean((Iobs < lo) | (Iobs > hi)))
                lo_a = alt_mean - Z95 * np.sqrt(np.maximum(alt_var, 0.0))
                hi_a = alt_mean + Z95 * np.sqrt(np.maximum(alt_var, 0.0))
                cover_alt = float(np.mean((Iobs >= lo_a) & (Iobs <= hi_a)))
                null_tests.append({
                    "group": group, "snr": float(snr), "arm": arm,
                    "true_null_total_mean": float(np.mean(null_mean)),
                    "true_alt_total_mean": float(np.mean(alt_mean)),
                    "true_signal_shift": sm, "true_signal_shift_se": sse,
                    "true_signal_shift_ci_low": slo, "true_signal_shift_ci_high": shi,
                    "null_predictive_sd_rms": null_sd_rms,
                    "shift_over_null_sd": sm / max(null_sd_rms, 1e-30),
                    "oracle_null_interval_rejection_rate_obs": rej_oracle,
                    "oracle_alt_interval_coverage_obs": cover_alt,
                    "observed_mean_total_interaction": float(np.mean(Iobs)),
                })
    _write_csv(HERE / "R12F_C_KNOWN_OBSERVED.csv", rows)
    _write_csv(HERE / "R12F_C_KNOWN_ORACLE_TESTS.csv", null_tests)
    summary = {"groups": list(KNOWN_GROUPS), "snrs": list(KNOWN_SNRS),
               "known_reps": KNOWN_REPS, "observed_rows": len(rows),
               "genuine_signal_cells": [r for r in null_tests if float(r["snr"]) == 8.0],
               "note": "Analytical oracle alternative moments use exact signal mean mu and true noise covariance via R12F-B nonzero-mean formulas; Arm A analytical oracle not claimed because selection is outcome-adaptive."}
    # Known surrogate analysis if available
    sp = rc.PRIV / "known_surrogate" / "known_surrogate_private.npz"
    if sp.is_file():
        with np.load(sp, allow_pickle=True) as z:
            sdata = {k: np.asarray(z[k], dtype=np.float64) for k in z.files if k.startswith(("surr_", "test_"))}
            snrs = [float(x) for x in z["snrs"].tolist()]
            arms = [str(x) for x in z["arms"].tolist()]
            comps = [str(x) for x in z["comps"].tolist()]
        srows = []
        comp_name = {"nmse": "total", "energy_nmse": "energy", "alignment_nmse": "alignment"}
        for g in KNOWN_GROUPS:
            surr = sdata[f"surr_{g}"]  # D,SNR,S,arms,comps
            test = sdata[f"test_{g}"]  # D,SNR,H,arms,comps
            for si, snr in enumerate(snrs):
                for ai, arm in enumerate(arms):
                    for ci, comp in enumerate(comps):
                        cname = comp_name.get(comp, comp)
                        rejects = []; covered = []; obs_vals = []; sm_vals = []; sv_vals = []
                        for di in range(surr.shape[0]):
                            sv = surr[di, si, :, ai, ci]
                            S = sv.size; sm = float(np.mean(sv)); svar = float(np.var(sv, ddof=1))
                            qlo, qhi = np.percentile(sv, [2.5, 97.5])
                            for h in range(test.shape[2]):
                                x = float(test[di, si, h, ai, ci])
                                p_le = (1.0 + np.sum(sv <= x)) / (S + 1.0)
                                p_ge = (1.0 + np.sum(sv >= x)) / (S + 1.0)
                                pval = float(min(1.0, 2.0 * min(p_le, p_ge)))
                                rejects.append(pval <= 0.05)
                                covered.append(qlo <= x <= qhi)
                                obs_vals.append(x); sm_vals.append(sm); sv_vals.append(svar)
                        obs = np.array(obs_vals); sm = np.array(sm_vals); sv = np.array(sv_vals)
                        srows.append({
                            "group": g, "snr": snr, "arm": arm, "component": cname,
                            "surrogate_test_rejection_rate": float(np.mean(rejects)),
                            "surrogate_interval_coverage": float(np.mean(covered)),
                            "n_tests": len(obs),
                            "mean_obs": float(np.mean(obs)), "mean_surr_mean": float(np.mean(sm)),
                            "surr_mean_bias_scaled": float(abs(np.mean(sm) - np.mean(obs)) / max(float(np.std(obs, ddof=1)), 1e-30)),
                            "surr_var_over_obs_var": float(np.mean(sv) / max(float(np.var(obs, ddof=1)), 1e-30)),
                        })
        _write_csv(HERE / "R12F_C_KNOWN_SURROGATE.csv", srows)
        # summarize high-SNR total/energy
        def power(g, snr, comp):
            rr = [r for r in srows if r["group"] == g and float(r["snr"]) == float(snr) and r["component"] == comp]
            return max(float(r["surrogate_test_rejection_rate"]) for r in rr), {r["arm"]: r["surrogate_test_rejection_rate"] for r in rr}
        summary["surrogate_known"] = {g: {str(s): {c: power(g, s, c) for c in ("total", "energy", "alignment")} for s in snrs} for g in KNOWN_GROUPS}
    rc.write_json(HERE / "R12F_C_KNOWN_ANALYSIS.json", summary)
    print(f"known analysis: observed rows={len(rows)}; oracle tests={len(null_tests)}")
    print("SNR8 shifts:", [(r["group"], r["arm"], round(r["true_signal_shift"], 5), round(r["shift_over_null_sd"], 2), round(r["oracle_null_interval_rejection_rate_obs"], 3)) for r in null_tests if float(r["snr"]) == 8.0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

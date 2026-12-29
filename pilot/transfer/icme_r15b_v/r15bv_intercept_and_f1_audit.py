#!/usr/bin/env python3
"""ICME-R15B-V Tasks 3–4: Intercept, shrinkage, L_excess/G_excess diagnostic,
N3-N6 / N6-N9 / N3-N9 uncertainty, and compact reviewer-facing F1 table.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import pathlib
import time

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV_R15B = WT.parent / "runs/icme-r15b-internal"

REPS_6 = ("C1", "C2", "F1", "F2", "R1", "R2")
LABELS = ("N3", "N6", "N9")
BOOT_REPS = 10000
BOOT_SEED = 20261225


def _t_ci(x):
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    mu = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(float(n)))
    tc = float(stats.t.ppf(0.975, df=n - 1))
    p = float(2.0 * stats.t.sf(abs(mu / se), df=n - 1)) if se > 0 else 1.0
    return mu, se, mu - tc * se, mu + tc * se, p


def _sf_p(x):
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    obs = abs(float(x.mean()))
    if obs == 0.0:
        return 1.0
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
    return float(np.mean(np.abs((signs @ x) / float(n)) >= obs - 1e-15))


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    t0 = time.time()
    with np.load(PRIV_R15B / "participant_metrics_r15b.npz", allow_pickle=True) as z:
        reps14 = [str(x) for x in z["reps"].tolist()]
        arms = [str(x) for x in z["arms"].tolist()]
        labels = [str(x) for x in z["labels"].tolist()]
        metrics = [str(x) for x in z["metrics"].tolist()]
        pm14 = np.asarray(z["participant_metrics"], dtype=np.float64)
        alpha_rec = np.asarray(z["alpha_records"], dtype=np.float64)

    mi = {k: i for i, k in enumerate(metrics)}
    pm6 = np.empty((6, 5, 3, 13, len(metrics)), dtype=np.float64)
    for ri, rep in enumerate(("C1", "C2", "F1", "F2")):
        pm6[ri] = pm14[reps14.index(rep)]
    pm6[4] = pm14[[i for i, r in enumerate(reps14) if r.startswith("R1_")]].mean(axis=0)
    pm6[5] = pm14[[i for i, r in enumerate(reps14) if r.startswith("R2_")]].mean(axis=0)

    # Penalty summary per (6 reps x 5 arms x 3 labels)
    alpha_map = {}
    for ri, rep in enumerate(REPS_6):
        if rep in ("C1", "C2", "F1", "F2"):
            idxs = [reps14.index(rep)]
        elif rep == "R1":
            idxs = [i for i, r in enumerate(reps14) if r.startswith("R1_")]
        else:
            idxs = [i for i, r in enumerate(reps14) if r.startswith("R2_")]
        for ai, arm in enumerate(arms):
            for li, lab in enumerate(labels):
                vals = alpha_rec[idxs, ai, li, :].ravel()
                alpha_map[(rep, arm, lab)] = {
                    "median": float(np.median(vals)),
                    "frac_1e5": float(np.mean(vals >= 99999.0)),
                    "frac_ge_1e4": float(np.mean(vals >= 9999.0)),
                }

    # Intercept-only (allocated training_mean) reference preference & G
    tm_N3 = pm6[2, 0, 0, :, mi["trainmean_nmse"]]
    tm_N6 = pm6[2, 0, 1, :, mi["trainmean_nmse"]]
    tm_N9 = pm6[2, 0, 2, :, mi["trainmean_nmse"]]
    tm_G = tm_N3 - tm_N9
    tm_ms = {"N3": float(tm_N3.mean()), "N6": float(tm_N6.mean()), "N9": float(tm_N9.mean())}
    tm_pref = min(labels, key=lambda l: (tm_ms[l], l))

    rng = np.random.default_rng(BOOT_SEED)
    bidx = rng.integers(0, 13, size=(BOOT_REPS, 13))

    diag_rows = []
    max_g_exc_cl = 0.0
    for ri, rep in enumerate(REPS_6):
        for ai, arm in enumerate(arms):
            nm3, nm6, nm9 = [pm6[ri, ai, li, :, mi["nmse"]] for li in range(3)]
            t3, t6, t9 = [pm6[ri, ai, li, :, mi["trainmean_nmse"]] for li in range(3)]
            g_mod = nm3 - nm9
            g_tm = t3 - t9
            g_exc = g_mod - g_tm
            # Closure check: G_excess == (nm3-t3) - (nm9-t9)
            cl = float(np.max(np.abs(g_exc - ((nm3 - t3) - (nm9 - t9)))))
            max_g_exc_cl = max(max_g_exc_cl, cl)

            mu_m, se_m, lo_m, hi_m, p_m = _t_ci(g_mod)
            mu_e, se_e, lo_e, hi_e, p_e = _t_ci(g_exc)
            sf_e = _sf_p(g_exc)
            g36_mu, _, g36_lo, g36_hi, g36_p = _t_ci(nm3 - nm6)
            g69_mu, _, g69_lo, g69_hi, g69_p = _t_ci(nm6 - nm9)

            ms_o = {"N3": float(nm3.mean()), "N6": float(nm6.mean()), "N9": float(nm9.mean())}
            ms_e = {"N3": float((nm3 - t3).mean()), "N6": float((nm6 - t6).mean()), "N9": float((nm9 - t9).mean())}
            pref_o = min(labels, key=lambda l: (ms_o[l], l))
            pref_e = min(labels, key=lambda l: (ms_e[l], l))
            bstack = np.stack([nm3[bidx].mean(axis=1), nm6[bidx].mean(axis=1), nm9[bidx].mean(axis=1)], axis=1)
            stab_o = float(np.mean(np.argmin(bstack, axis=1) == labels.index(pref_o)))

            loo_ok = sum(
                1 for j in range(13)
                if min(labels, key=lambda l: (float(np.delete([nm3, nm6, nm9][labels.index(l)], j).mean()), l)) == pref_o
            )

            diag_rows.append({
                "rep": rep, "arm": arm,
                "alpha_med_N3": alpha_map[(rep, arm, "N3")]["median"],
                "alpha_med_N6": alpha_map[(rep, arm, "N6")]["median"],
                "alpha_med_N9": alpha_map[(rep, arm, "N9")]["median"],
                "frac_1e5_N3": alpha_map[(rep, arm, "N3")]["frac_1e5"],
                "frac_1e5_N6": alpha_map[(rep, arm, "N6")]["frac_1e5"],
                "frac_1e5_N9": alpha_map[(rep, arm, "N9")]["frac_1e5"],
                "G_model": mu_m, "G_model_ci_low": lo_m, "G_model_ci_high": hi_m, "G_model_p_t": p_m,
                "G_alloc_trainmean": float(g_tm.mean()),
                "G_excess": mu_e, "G_excess_ci_low": lo_e, "G_excess_ci_high": hi_e,
                "G_excess_p_t": p_e, "G_excess_p_signflip": sf_e,
                "G_N3_N6": g36_mu, "G_N3_N6_ci_low": g36_lo, "G_N3_N6_ci_high": g36_hi, "G_N3_N6_p_t": g36_p,
                "G_N6_N9": g69_mu, "G_N6_N9_ci_low": g69_lo, "G_N6_N9_ci_high": g69_hi, "G_N6_N9_p_t": g69_p,
                "pref_orig": pref_o, "pref_alloc_trainmean": tm_pref, "pref_excess": pref_e,
                "boot_stab_orig": stab_o, "loo13_stab_orig": loo_ok / 13.0,
                "L_excess_N3": ms_e["N3"], "L_excess_N6": ms_e["N6"], "L_excess_N9": ms_e["N9"],
                "temp_pred_var_N3": float(pm6[ri, ai, 0, :, mi["temp_pred_var"]].mean()),
                "temp_pred_var_N9": float(pm6[ri, ai, 2, :, mi["temp_pred_var"]].mean()),
            })
    _write_csv(HERE / "R15BV_INTERCEPT_SHRINKAGE_DIAGNOSTIC.csv", diag_rows)

    # Compact reviewer-facing F1 table (A, C_rho0.01, CV_1SE)
    f1_table = []
    for arm in ("A", "C_rho0.01", "CV_1SE"):
        ai = arms.index(arm)
        dr = [r for r in diag_rows if r["rep"] == "F1" and r["arm"] == arm][0]
        f1_table.append({
            "readout": arm,
            "nmse_N3": float(pm6[2, ai, 0, :, mi["nmse"]].mean()),
            "nmse_N6": float(pm6[2, ai, 1, :, mi["nmse"]].mean()),
            "nmse_N9": float(pm6[2, ai, 2, :, mi["nmse"]].mean()),
            "zero_nmse_mean": float(pm6[2, ai, 0, :, mi["zero_nmse"]].mean()),
            "alloc_tm_N3": float(pm6[2, ai, 0, :, mi["trainmean_nmse"]].mean()),
            "alloc_tm_N6": float(pm6[2, ai, 1, :, mi["trainmean_nmse"]].mean()),
            "alloc_tm_N9": float(pm6[2, ai, 2, :, mi["trainmean_nmse"]].mean()),
            "pearson_r_N3": float(pm6[2, ai, 0, :, mi["pearson_r"]].mean()),
            "r2_eval_N3": float(pm6[2, ai, 0, :, mi["r2_eval"]].mean()),
            "temp_pred_var_N3": dr["temp_pred_var_N3"],
            "frac_1e5_N3": dr["frac_1e5_N3"],
            "G_model": dr["G_model"],
            "G_alloc_tm": dr["G_alloc_trainmean"],
            "G_excess": dr["G_excess"],
            "G_excess_p_t": dr["G_excess_p_t"],
            "pref_orig": dr["pref_orig"],
            "pref_excess": dr["pref_excess"],
            "boot_stab_orig": dr["boot_stab_orig"],
            "loo13_stab_orig": dr["loo13_stab_orig"],
        })
    _write_csv(HERE / "R15BV_F1_READOUT_TABLE.csv", f1_table)

    # Check exact cancellation of G_alloc_trainmean across readouts in G_a - G_b
    g_tm_cancel = float(np.max(np.abs(
        (pm6[2, 0, 0, :, mi["trainmean_nmse"]] - pm6[2, 0, 2, :, mi["trainmean_nmse"]])
        - (pm6[2, 4, 0, :, mi["trainmean_nmse"]] - pm6[2, 4, 2, :, mi["trainmean_nmse"]])
    )))

    summary = {
        "schema": "icme-r15b-v-intercept-summary-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "max_G_excess_closure": max_g_exc_cl,
        "G_alloc_trainmean_cross_readout_cancel_diff": g_tm_cancel,
        "alloc_trainmean_F1_G": float(tm_G.mean()),
        "alloc_trainmean_F1_pref": tm_pref,
        "F1_CV1SE_summary": [r for r in diag_rows if r["rep"] == "F1" and r["arm"] == "CV_1SE"][0],
    }
    (HERE / "R15BV_INTERCEPT_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    cv = summary["F1_CV1SE_summary"]
    print(f"[r15bv-intercept] max_cl={max_g_exc_cl:.2e} tm_cancel={g_tm_cancel:.2e}")
    print(f"  alloc_trainmean F1: G={tm_G.mean():+.8f} pref={tm_pref}")
    print(f"  F1 CV_1SE: G={cv['G_model']:+.8f} G_excess={cv['G_excess']:+.8f} (p={cv['G_excess_p_t']:.3f}) "
          f"frac_1e5=(N3:{cv['frac_1e5_N3']:.3f}, N6:{cv['frac_1e5_N6']:.3f}, N9:{cv['frac_1e5_N9']:.3f}) pref={cv['pref_orig']} pref_excess={cv['pref_excess']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

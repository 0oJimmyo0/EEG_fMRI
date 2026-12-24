#!/usr/bin/env python3
"""ICME-R15B Tasks 2–4: Complete ds007216 allocation decision audit, readout
robustness, participant-offset intervention, and metric sensitivity.

Reads verified runs/icme-r15b-internal/participant_metrics_r15b.npz (SHA-256 +
schema verified). Averages R1x5 and R2x5 seed-specific scores WITHIN each of the
13 evaluation participants before inference.
"""
from __future__ import annotations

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
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R10_DIR = WT / "pilot/transfer/icme_r10"
PRIV_R15B = WT.parent / "runs/icme-r15b-internal"

SCHEMA = "icme-r15b-real-ds007216-f64-v1"
REPS_6 = ("C1", "C2", "F1", "F2", "R1", "R2")
ARMS = ("A", "H", "C_rho0.01", "fixed_norm100", "CV_1SE")
LABELS = ("N3", "N6", "N9")
BOOT_REPS = 10000
BOOT_SEED = 20261225
READOUT_PAIRS = (
    ("A", "C_rho0.01"),
    ("A", "CV_1SE"),
    ("A", "fixed_norm100"),
    ("C_rho0.01", "CV_1SE"),
    ("C_rho0.01", "fixed_norm100"),
    ("fixed_norm100", "CV_1SE"),
)


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _paired_t_stats(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    mu = float(x.mean())
    sd = float(x.std(ddof=1))
    se = sd / math.sqrt(float(n))
    if se <= 0.0:
        return {"mean": mu, "se": 0.0, "ci_low": mu, "ci_high": mu, "p_t": 1.0 if mu == 0.0 else 0.0}
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    t_stat = mu / se
    p_t = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    return {"mean": mu, "se": se, "ci_low": mu - t_crit * se, "ci_high": mu + t_crit * se, "p_t": p_t}


def _exact_signflip_p(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    obs = abs(float(x.mean()))
    if obs == 0.0:
        return 1.0
    # 2^13 = 8192 exact sign flips
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
    means = np.abs((signs @ x) / float(n))
    return float(np.mean(means >= obs - 1e-15))


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def main() -> int:
    t0 = time.time()
    npz_p = PRIV_R15B / "participant_metrics_r15b.npz"
    prov_p = PRIV_R15B / "participant_metrics_r15b.provenance.json"
    prov = json.loads(prov_p.read_text(encoding="utf-8"))
    if prov.get("schema") != SCHEMA or _sha256(npz_p) != prov.get("sha256"):
        raise RuntimeError("provenance check failed for participant_metrics_r15b.npz")

    with np.load(npz_p, allow_pickle=True) as z:
        reps14 = [str(x) for x in z["reps"].tolist()]
        arms = [str(x) for x in z["arms"].tolist()]
        labels = [str(x) for x in z["labels"].tolist()]
        metrics = [str(x) for x in z["metrics"].tolist()]
        pm14 = np.asarray(z["participant_metrics"], dtype=np.float64)  # (14,5,3,13,30)
        max_cl_eng = float(z["max_closure"])
        max_r_inv = float(z["max_r_invar"])

    mi = {k: i for i, k in enumerate(metrics)}
    nP = pm14.shape[3]
    assert nP == 13

    # Average R1x5 and R2x5 seed-specific scores WITHIN each evaluation participant before inference!
    pm6 = np.empty((6, len(arms), len(labels), nP, len(metrics)), dtype=np.float64)
    for ri, rep in enumerate(("C1", "C2", "F1", "F2")):
        pm6[ri] = pm14[reps14.index(rep)]
    r1_idx = [i for i, r in enumerate(reps14) if r.startswith("R1_")]
    r2_idx = [i for i, r in enumerate(reps14) if r.startswith("R2_")]
    pm6[4] = pm14[r1_idx].mean(axis=0)
    pm6[5] = pm14[r2_idx].mean(axis=0)

    # 1. Verify exact reproduction of R10 A/H/C absolute NMSE and F1-C1 interaction
    r10_arm_map = {"A": "A", "H": "H", "C": "C_rho0.01"}
    max_r10_abs_diff = 0.0
    with open(R10_DIR / "R10_ABSOLUTE_PERFORMANCE.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["metric"] == "common_reference_nmse":
                ri = REPS_6.index(r["representation"])
                ai = arms.index(r10_arm_map[r["arm"]])
                li = labels.index(r["allocation"])
                got = float(pm6[ri, ai, li, :, mi["nmse"]].mean())
                max_r10_abs_diff = max(max_r10_abs_diff, abs(got - float(r["mean"])))

    with open(R10_DIR / "R10_INTERACTION_SUMMARY.csv", newline="", encoding="utf-8") as fh:
        r10_prim = [r for r in csv.DictReader(fh) if r["contrast"] == "primary_F1_vs_C1" and r["arm"] == "A"][0]
    i_f1c1_A = (pm6[2, 0, 0, :, mi["nmse"]] - pm6[2, 0, 2, :, mi["nmse"]]) \
             - (pm6[0, 0, 0, :, mi["nmse"]] - pm6[0, 0, 2, :, mi["nmse"]])
    r10_int_diff = abs(float(i_f1c1_A.mean()) - float(r10_prim["mean"]))

    # Shared-index participant bootstrap (10,000 resamples, seed 20261225)
    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_idx = rng_boot.integers(0, nP, size=(BOOT_REPS, nP))

    MODES = {
        "orig": ("nmse", "improvement_zero", "improvement_trainmean", "r2_eval", "pearson_r"),
        "offset": ("nmse_offset", "improvement_zero_offset", "improvement_trainmean_offset", "r2_eval_offset", "pearson_r_offset"),
        "pc": ("nmse_pc", "improvement_zero_pc", "improvement_trainmean_pc", "r2_eval_pc", "pearson_r_pc"),
    }

    # 2. Absolute metrics & usefulness table (6 reps x 5 arms x 3 labels x 3 modes)
    abs_rows = []
    n_useful_cells = {m: 0 for m in MODES}
    for mode, (k_nm, k_iz, k_it, k_r2, k_r) in MODES.items():
        for ri, rep in enumerate(REPS_6):
            for ai, arm in enumerate(arms):
                for li, lab in enumerate(labels):
                    nm = _paired_t_stats(pm6[ri, ai, li, :, mi[k_nm]])
                    iz = _paired_t_stats(pm6[ri, ai, li, :, mi[k_iz]])
                    it = _paired_t_stats(pm6[ri, ai, li, :, mi[k_it]])
                    pr = _paired_t_stats(pm6[ri, ai, li, :, mi[k_r]])
                    r2 = _paired_t_stats(pm6[ri, ai, li, :, mi[k_r2]])
                    useful = bool(iz["ci_low"] > 0.0 and it["ci_low"] > 0.0 and pr["mean"] > 0.0 and r2["mean"] > 0.0)
                    if useful:
                        n_useful_cells[mode] += 1
                    abs_rows.append({
                        "mode": mode, "rep": rep, "arm": arm, "allocation": lab,
                        "nmse_mean": nm["mean"], "nmse_ci_low": nm["ci_low"], "nmse_ci_high": nm["ci_high"],
                        "zero_nmse": float(pm6[ri, ai, li, :, mi["zero_nmse"]].mean()),
                        "trainmean_nmse": float(pm6[ri, ai, li, :, mi["trainmean_nmse"]].mean()),
                        "impr_zero_mean": iz["mean"], "impr_zero_ci_low": iz["ci_low"],
                        "impr_tm_mean": it["mean"], "impr_tm_ci_low": it["ci_low"],
                        "pearson_r_mean": pr["mean"], "pearson_r_ci_low": pr["ci_low"],
                        "r2_eval_mean": r2["mean"], "r2_eval_ci_low": r2["ci_low"], "r2_eval_ci_high": r2["ci_high"],
                        "energy_nmse_mean": float(pm6[ri, ai, li, :, mi["energy_nmse"]].mean()),
                        "temp_pred_var_mean": float(pm6[ri, ai, li, :, mi["temp_pred_var"]].mean()),
                        "useful_beats_both_nulls_pos_r_r2": int(useful),
                    })
    _write_csv(HERE / "R15B_ABSOLUTE_AND_USEFULNESS.csv", abs_rows)

    # 3. Allocation decisions & readout robustness (G, N3-N6, N6-N9, preferred labels, margins, LOO-13, boot)
    dec_rows = []
    pair_rows = []
    decomp_rows = []
    metric_sens_rows = []

    for mode, (k_nm, _, _, k_r2, k_r) in MODES.items():
        for ri, rep in enumerate(REPS_6):
            # Per-arm decisions
            arm_pref = {}
            arm_means = {}
            for ai, arm in enumerate(arms):
                x3, x6, x9 = pm6[ri, ai, 0, :, mi[k_nm]], pm6[ri, ai, 1, :, mi[k_nm]], pm6[ri, ai, 2, :, mi[k_nm]]
                ms = {"N3": float(x3.mean()), "N6": float(x6.mean()), "N9": float(x9.mean())}
                ord_l = sorted(ms.items(), key=lambda kv: (kv[1], kv[0]))
                best_l, best_v = ord_l[0]
                sec_v = ord_l[1][1]
                arm_pref[arm] = best_l
                arm_means[arm] = ms

                g39 = _paired_t_stats(x3 - x9)
                g36 = _paired_t_stats(x3 - x6)
                g69 = _paired_t_stats(x6 - x9)
                sf39 = _exact_signflip_p(x3 - x9)
                # Shared-index bootstrap stability
                bstack = np.stack([x3[boot_idx].mean(axis=1), x6[boot_idx].mean(axis=1), x9[boot_idx].mean(axis=1)], axis=1)
                stab = float(np.mean(np.argmin(bstack, axis=1) == labels.index(best_l)))
                # LOO-13 stability of preferred label
                loo_agree = 0
                for j in range(nP):
                    mask = np.ones(nP, dtype=bool)
                    mask[j] = False
                    lms = {"N3": float(x3[mask].mean()), "N6": float(x6[mask].mean()), "N9": float(x9[mask].mean())}
                    if min(lms, key=lambda l: (lms[l], l)) == best_l:
                        loo_agree += 1

                dec_rows.append({
                    "mode": mode, "rep": rep, "arm": arm,
                    "nmse_N3": ms["N3"], "nmse_N6": ms["N6"], "nmse_N9": ms["N9"],
                    "preferred_label": best_l, "best_vs_runner_up_margin": float(sec_v - best_v),
                    "boot_pref_stability": stab, "loo13_pref_stability": loo_agree / float(nP),
                    "G_N3_N9": g39["mean"], "G_ci_low": g39["ci_low"], "G_ci_high": g39["ci_high"],
                    "G_p_t": g39["p_t"], "G_p_signflip": sf39,
                    "contrast_N3_N6": g36["mean"], "contrast_N6_N9": g69["mean"],
                })

            # Pairwise readout comparisons & regret
            for a, b in READOUT_PAIRS:
                ia, ib = arms.index(a), arms.index(b)
                ga = pm6[ri, ia, 0, :, mi[k_nm]] - pm6[ri, ia, 2, :, mi[k_nm]]
                gb = pm6[ri, ib, 0, :, mi[k_nm]] - pm6[ri, ib, 2, :, mi[k_nm]]
                diff = ga - gb
                st = _paired_t_stats(diff)
                sf_p = _exact_signflip_p(diff)
                bdiff = diff[boot_idx].mean(axis=1)
                blo, bhi = np.percentile(bdiff, [2.5, 97.5])
                pa, pb = arm_pref[a], arm_pref[b]
                ma, mb = arm_means[a], arm_means[b]
                rab = mb[pa] - min(mb.values())
                rba = ma[pb] - min(ma.values())
                pair_rows.append({
                    "mode": mode, "rep": rep, "arm_a": a, "arm_b": b,
                    "G_a": float(ga.mean()), "G_b": float(gb.mean()),
                    "G_diff_a_minus_b": st["mean"], "G_diff_ci_low": st["ci_low"], "G_diff_ci_high": st["ci_high"],
                    "G_diff_boot_low": float(blo), "G_diff_boot_high": float(bhi),
                    "G_diff_p_t": st["p_t"], "G_diff_p_signflip": sf_p,
                    "endpoint_sign_reversal": int(np.sign(ga.mean()) != np.sign(gb.mean())),
                    "pref_a": pa, "pref_b": pb, "pref_disagree": int(pa != pb),
                    "regret_a_to_b": rab, "regret_b_to_a": rba,
                    "rel_regret_opt_ab": rab / min(mb.values()),
                    "rel_regret_opt_ba": rba / min(ma.values()),
                })

                # Decomposition for orig mode
                if mode == "orig":
                    drow = {"rep": rep, "arm_a": a, "arm_b": b}
                    for ck in ("nmse", "mean_energy", "temp_energy", "mean_align", "temp_align",
                               "ybar_train_sq", "feat_offset_sq", "ybar_feat_offset_cross"):
                        cv = ((pm6[ri, ia, 0, :, mi[ck]] - pm6[ri, ia, 2, :, mi[ck]])
                              - (pm6[ri, ib, 0, :, mi[ck]] - pm6[ri, ib, 2, :, mi[ck]]))
                        drow[f"Gdiff_{ck}"] = float(cv.mean())
                    decomp_rows.append(drow)

            # Metric sensitivity on identical fitted predictions (NMSE vs Pearson r vs R2)
            for ai, arm in enumerate(arms):
                nm_ms = {l: float(pm6[ri, ai, li, :, mi[k_nm]].mean()) for li, l in enumerate(labels)}
                pr_ms = {l: float(pm6[ri, ai, li, :, mi[k_r]].mean()) for li, l in enumerate(labels)}
                r2_ms = {l: float(pm6[ri, ai, li, :, mi[k_r2]].mean()) for li, l in enumerate(labels)}
                p_nm = min(labels, key=lambda l: (nm_ms[l], l))
                p_pr = max(labels, key=lambda l: (pr_ms[l], l))
                p_r2 = max(labels, key=lambda l: (r2_ms[l], l))
                metric_sens_rows.append({
                    "mode": mode, "rep": rep, "arm": arm,
                    "pref_nmse": p_nm, "pref_pearson_r": p_pr, "pref_r2_eval": p_r2,
                    "all_three_agree": int(p_nm == p_pr == p_r2),
                    "nmse_vs_r_disagree": int(p_nm != p_pr),
                    "nmse_vs_r2_disagree": int(p_nm != p_r2),
                })

    # Holm multiplicity across the 6 reps for primary mechanism (A vs C) and robustness (A vs CV_1SE) in orig mode
    for pair_key in (("A", "C_rho0.01"), ("A", "CV_1SE")):
        sub = [r for r in pair_rows if r["mode"] == "orig" and (r["arm_a"], r["arm_b"]) == pair_key]
        adj = _holm([r["G_diff_p_t"] for r in sub])
        for r, hp in zip(sub, adj):
            r["holm_p_6reps"] = hp

    _write_csv(HERE / "R15B_ALLOCATION_DECISIONS.csv", dec_rows)
    _write_csv(HERE / "R15B_PAIRWISE_READOUT_COMPARISON.csv", pair_rows)
    _write_csv(HERE / "R15B_OFFSET_DECOMPOSITION.csv", decomp_rows)
    _write_csv(HERE / "R15B_METRIC_SENSITIVITY.csv", metric_sens_rows)

    summary = {
        "schema": "icme-r15b-analysis-summary-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "r10_reproduction": {
            "max_abs_nmse_diff_54_cells": max_r10_abs_diff,
            "primary_F1_vs_C1_ArmA_diff": r10_int_diff,
        },
        "engine_checks": {"max_closure": max_cl_eng, "max_r_invariance_diff": max_r_inv},
        "useful_cells_count_of_90": n_useful_cells,
        "F1_primary_comparisons": [
            r for r in pair_rows
            if r["rep"] == "F1" and (r["arm_a"], r["arm_b"]) in (("A", "C_rho0.01"), ("A", "CV_1SE"))
        ],
    }
    (HERE / "R15B_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[r15b-analyze] done in {summary['wall_s']:.2f}s | r10_abs_diff={max_r10_abs_diff:.2e} r10_int_diff={r10_int_diff:.2e}")
    print("  useful cells (of 90 per mode):", n_useful_cells)
    for r in summary["F1_primary_comparisons"]:
        print(f"  {r['mode']:6s} F1 {r['arm_a']} vs {r['arm_b']}: G=({r['G_a']:+.5f},{r['G_b']:+.5f}) diff={r['G_diff_a_minus_b']:+.5f} p={r['G_diff_p_t']:.2e} pref={r['pref_a']}/{r['pref_b']} reg=({r['regret_a_to_b']:.5f},{r['regret_b_to_a']:.5f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

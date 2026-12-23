#!/usr/bin/env python3
"""R12F-A shared-manifest sensitivity analysis vs frozen R12 original metrics."""
from __future__ import annotations

import csv
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "icme_r12"))
import r12f_common as rc  # noqa: E402
import r12_synthetic as syn  # noqa: E402

T975_12 = 2.1788128296634177
MI = {k: i for i, k in enumerate(syn.METRIC_KEYS)}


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
    x = np.asarray(x, dtype=np.float64)
    n = x.size; m = float(np.mean(x)); sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    return m, se, m - 1.959963984540054 * se if n > 1 else float("nan"), m + 1.959963984540054 * se if n > 1 else float("nan")


def main() -> int:
    scen = [s["name"] for s in rc.R12_SCENARIOS]
    arms = list(rc.SHARED_MANIFEST_ARMS)
    ai = {a: i for i, a in enumerate(arms)}
    orig = {}
    for s in scen:
        p = rc.R12_PRIV / "synthetic" / f"null_{s}_private.npz"
        with np.load(p, allow_pickle=True) as z:
            orig[s] = np.asarray(z["metrics"], dtype=np.float64)
    with np.load(rc.PRIV / "shared" / "shared_null_private.npz", allow_pickle=True) as z:
        shared_all = np.asarray(z["metrics"], dtype=np.float64)
        scen_saved = [str(x) for x in z["scenarios"].tolist()]
        arms_saved = [str(x) for x in z["arms"].tolist()]
        max_closure = float(z["max_closure"])
    if scen_saved != scen or arms_saved != arms:
        raise RuntimeError("shared scenario/arm ordering mismatch")
    shared = {s: shared_all[:, si] for si, s in enumerate(scen)}
    R = shared_all.shape[0]
    # per-rep participant-average metrics
    o_mean = {s: orig[s].mean(axis=3) for s in scen}  # R,2alloc,8arms,6
    s_mean = {s: shared[s].mean(axis=3) for s in scen}
    G_rows = []
    H_orig = {a: [] for a in arms}; H_shared = {a: [] for a in arms}
    for s in scen:
        for arm in arms:
            a = ai[arm]
            for label, d in (("original", o_mean), ("shared", s_mean)):
                G = d[s][:, 0, a, MI["nmse"]] - d[s][:, 1, a, MI["nmse"]]
                Ge = d[s][:, 0, a, MI["energy_nmse"]] - d[s][:, 1, a, MI["energy_nmse"]]
                Ga = d[s][:, 0, a, MI["alignment_nmse"]] - d[s][:, 1, a, MI["alignment_nmse"]]
                m, se, lo, hi = _mean_ci(G)
                G_rows.append({"scenario": s, "arm": arm, "dataset": label,
                               "G_mean": m, "G_se": se, "G_ci95_low": lo, "G_ci95_high": hi,
                               "G_energy_mean": float(np.mean(Ge)), "G_alignment_mean": float(np.mean(Ga))})
    _write_csv(HERE / "R12F_A_SHARED_G.csv", G_rows)

    # interactions and rejection/coverage for primary pairs
    int_rows = []
    pair_data = {}
    for rname, fname in rc.R12_PRIMARY_PAIRS:
        pair = f"{rname}_minus_{fname}"
        pair_data[pair] = {}
        # participant-level arrays original/shared: R, arms, 13
        def pI(src, arm):
            Gp = (src[rname][:, 0, ai[arm], :, MI["nmse"]] - src[rname][:, 1, ai[arm], :, MI["nmse"]]
                  - src[fname][:, 0, ai[arm], :, MI["nmse"]] + src[fname][:, 1, ai[arm], :, MI["nmse"]])
            return Gp  # R,13
        for arm in arms:
            a = ai[arm]
            Io_p = pI(orig, arm); Is_p = pI(shared, arm)
            Io = Io_p.mean(axis=1); Is = Is_p.mean(axis=1)
            diff = Is - Io
            mo, seo, loo, hio = _mean_ci(Io)
            ms, ses, los, his = _mean_ci(Is)
            md, sed, lod, hid = _mean_ci(diff)
            H_orig[arm].append(abs(mo)); H_shared[arm].append(abs(ms))
            pair_data[pair][arm] = {"I_orig": Io, "I_shared": Is, "I_orig_part": Io_p, "I_shared_part": Is_p}
            sign_agree_rep = float(np.mean(np.sign(Io) == np.sign(Is)))
            for label, Ip, mt in (("original", Io_p, mo), ("shared", Is_p, ms)):
                mu = Ip.mean(axis=1)
                sd = Ip.std(axis=1, ddof=1)
                se_i = sd / math.sqrt(Ip.shape[1])
                zero_rej = (np.abs(mu) > T975_12 * se_i) & (se_i > 0)
                centered_rej = (np.abs(mu - mt) > T975_12 * se_i) & (se_i > 0)
                if label == "original":
                    zero_orig = float(np.mean(zero_rej)); cen_orig = float(np.mean(centered_rej)); cov_orig = 1 - cen_orig
                else:
                    zero_shared = float(np.mean(zero_rej)); cen_shared = float(np.mean(centered_rej)); cov_shared = 1 - cen_shared
            int_rows.append({
                "pair": pair, "arm": arm,
                "I_orig_mean": mo, "I_orig_se": seo, "I_orig_ci_low": loo, "I_orig_ci_high": hio,
                "I_shared_mean": ms, "I_shared_se": ses, "I_shared_ci_low": los, "I_shared_ci_high": his,
                "paired_diff_shared_minus_orig": md, "paired_diff_se": sed,
                "paired_diff_ci_low": lod, "paired_diff_ci_high": hid,
                "per_rep_sign_agreement": sign_agree_rep,
                "zero_rejection_original": zero_orig, "center_rejection_original": cen_orig,
                "correct_null_interval_coverage_original": cov_orig,
                "zero_rejection_shared": zero_shared, "center_rejection_shared": cen_shared,
                "correct_null_interval_coverage_shared": cov_shared,
                "n_reps": int(R),
            })
    _write_csv(HERE / "R12F_A_SHARED_INTERACTIONS.csv", int_rows)

    # readout reversal rates orig vs shared
    rev_rows = []
    arm_pairs = [("A_tuned_ridge", "fixed_df_0.01"), ("A_tuned_ridge", "fixed_df_0.05"),
                 ("A_tuned_ridge", "fixed_norm_100"), ("fixed_df_0.01", "fixed_norm_100")]
    for rname, fname in rc.R12_PRIMARY_PAIRS:
        pair = f"{rname}_minus_{fname}"
        for a1, a2 in arm_pairs:
            out = {"pair": pair, "arm1": a1, "arm2": a2}
            for label, src in (("original", orig), ("shared", shared)):
                # participant-average interactions per rep
                def Gm(src2, arm):
                    return ((src2[rname][:, 0, ai[arm], :, MI["nmse"]].mean(axis=1)
                             - src2[rname][:, 1, ai[arm], :, MI["nmse"]].mean(axis=1))
                            - (src2[fname][:, 0, ai[arm], :, MI["nmse"]].mean(axis=1)
                               - src2[fname][:, 1, ai[arm], :, MI["nmse"]].mean(axis=1)))
                v1 = Gm(src, a1); v2 = Gm(src, a2)
                out[f"reversal_rate_{label}"] = float(np.mean(np.sign(v1) != np.sign(v2)))
                out[f"mean_I_arm1_{label}"] = float(np.mean(v1))
                out[f"mean_I_arm2_{label}"] = float(np.mean(v2))
                out[f"mean_sign_reversal_{label}"] = bool(np.sign(np.mean(v1)) != np.sign(np.mean(v2)))
            rev_rows.append(out)
    _write_csv(HERE / "R12F_A_SHARED_REVERSALS.csv", rev_rows)

    H_o = {a: float(np.mean(v)) for a, v in H_orig.items()}
    H_s = {a: float(np.mean(v)) for a, v in H_shared.items()}
    # stability classification
    stable_cells = []
    for row in int_rows:
        ok = abs(row["paired_diff_shared_minus_orig"]) <= 3.0 * max(row["paired_diff_se"], 1e-30)
        sign_ok = (np.sign(row["I_orig_mean"]) == np.sign(row["I_shared_mean"])) or (
            abs(row["I_orig_mean"]) < 1e-12 or abs(row["I_shared_mean"]) < 1e-12)
        stable_cells.append({"pair": row["pair"], "arm": row["arm"],
                             "diff_within_3se": bool(ok), "mean_sign_agree": bool(sign_ok),
                             "rep_sign_agreement": row["per_rep_sign_agreement"]})
    mean_sign_agree = float(np.mean([c["rep_sign_agreement"] for c in stable_cells]))
    all_3se = all(c["diff_within_3se"] for c in stable_cells)
    all_sign = all(c["mean_sign_agree"] for c in stable_cells)
    label = "SHARED_MANIFEST_STABLE" if (all_3se and all_sign and mean_sign_agree > 0.90) else "SHARED_MANIFEST_SENSITIVE"
    summary = {
        "schema": "icme-r12f-shared-manifest-analysis-v1", "stage": "ICME-R12F-A",
        "created_utc": rc.now_utc(), "n_reps": int(R),
        "scenarios": scen, "arms": arms, "pairs": [f"{a}_minus_{b}" for a, b in rc.R12_PRIMARY_PAIRS],
        "max_closure": max_closure,
        "H_null_original": H_o, "H_null_shared": H_s,
        "H_null_abs_change": {a: abs(H_s[a]) - abs(H_o[a]) for a in arms},
        "stability_cells": stable_cells,
        "mean_per_rep_sign_agreement": mean_sign_agree,
        "all_diffs_within_3se": all_3se, "all_mean_signs_agree": all_sign,
        "shared_manifest_label": label,
    }
    rc.write_json(HERE / "R12F_A_SHARED_SUMMARY.json", summary)
    print(f"R12F-A shared analysis: {label}; mean_sign_agreement={mean_sign_agree:.3f}; all_3se={all_3se}; all_sign={all_sign}")
    print("H orig", {k: round(v, 8) for k, v in H_o.items()})
    print("H shared", {k: round(v, 8) for k, v in H_s.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

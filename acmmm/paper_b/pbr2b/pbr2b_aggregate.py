#!/usr/bin/env python3
"""PB-R2B aggregation: Task 2 real-data feasibility + Task 3 association reliability.

Computes participant-level means across rotations (4 eval rotations/participant,
17 participants), paired shared-draw bootstrap CIs (10,000 draws x 17) for all
arms vs P and MIX across all 12 metrics, convergence/norm diagnostics, and
Task 3 summary tables. No best-arm selection or oracle claims.
"""
from __future__ import annotations

import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr2b_common as C  # noqa: E402


def _boot_ci(diffs: np.ndarray, idx: np.ndarray):
    # diffs: (17,) float64
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size != len(C.PARTICIPANTS) or not np.all(np.isfinite(arr)):
        return None
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(np.mean(arr)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n_negative": int(np.sum(arr < 0.0)),
        "n_positive": int(np.sum(arr > 0.0)),
        "fraction_negative": float(np.mean(arr < 0.0)),
        "fraction_positive": float(np.mean(arr > 0.0)),
    }


def _agg_list(vals):
    v = [float(x) for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return None
    return {
        "mean": float(np.mean(v)),
        "std": float(np.std(v, ddof=0)),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
        "n": len(v),
    }


def main():
    t0 = time.perf_counter()
    C.verify_protocol(check_env=True)
    idx_boot = C.shared_bootstrap_indices()

    # Load all 17 real-data rotations
    real_rots = [C.load_json(os.path.join(C.PBR2B_PRIVATE, "real", f"rot{r}.json")) for r in range(C.N_ROTATIONS)]
    assoc_rots = [C.load_json(os.path.join(C.PBR2B_PRIVATE, "assoc", f"rot{r}.json")) for r in range(C.N_ROTATIONS)]

    # Participant means per (cond, trep, arm, metric)
    p_vals = {}
    for rot_obj in real_rots:
        for cell in rot_obj["cells"]:
            key = (cell["condition_key"], cell["teacher_representation"], cell["arm"])
            p_vals.setdefault(key, {p: {m: [] for m in C.METRICS} for p in C.PARTICIPANTS})
            for p, met in cell["metrics_by_participant"].items():
                for m in C.METRICS:
                    if met.get(m) is not None:
                        p_vals[key][p][m].append(float(met[m]))

    p_means = {}
    for key, pmap in p_vals.items():
        p_means[key] = {}
        for p in C.PARTICIPANTS:
            p_means[key][p] = {
                m: (float(np.mean(pmap[p][m])) if pmap[p][m] else None) for m in C.METRICS
            }

    # Save private participant means for independent verification
    pm_private = {
        f"{c}|{t}|{a}": p_means[(c, t, a)]
        for (c, t, a) in sorted(p_means.keys())
    }
    C.save_json_atomic(os.path.join(C.PBR2B_PRIVATE, "aggregated", "participant_means_private.json"), pm_private)

    # Point estimates across 17 participants
    arm_summaries = []
    for cond in C.CONDITIONS:
        for trep in C.TEACHERS:
            for arm in C.ARMS:
                row = {"condition_key": cond, "teacher_representation": trep, "arm": arm}
                for m in C.METRICS:
                    vals = [p_means[(cond, trep, arm)][p][m] for p in C.PARTICIPANTS]
                    row[m] = _agg_list(vals)
                arm_summaries.append(row)

    # Paired shared-draw contrasts vs P and vs MIX
    contrasts = []
    for ref_arm in ("P", "MIX"):
        for cond in C.CONDITIONS:
            for trep in C.TEACHERS:
                for arm in C.ARMS:
                    if arm == ref_arm:
                        continue
                    c_entry = {
                        "condition_key": cond,
                        "teacher_representation": trep,
                        "arm": arm,
                        "reference": ref_arm,
                        "metrics": {},
                    }
                    for m in C.METRICS:
                        va = [p_means[(cond, trep, arm)][p][m] for p in C.PARTICIPANTS]
                        vr = [p_means[(cond, trep, ref_arm)][p][m] for p in C.PARTICIPANTS]
                        if any(x is None for x in va) or any(x is None for x in vr):
                            c_entry["metrics"][m] = None
                        else:
                            diffs = np.asarray(va, dtype=np.float64) - np.asarray(vr, dtype=np.float64)
                            c_entry["metrics"][m] = _boot_ci(diffs, idx_boot)
                    contrasts.append(c_entry)

    # Fit diagnostics / convergence / norms summary
    fit_diag = {}
    all_conv = True
    max_grad_all = 0.0
    max_P_obj_err = 0.0
    max_P_grad_err = 0.0
    for rot_obj in real_rots:
        max_P_obj_err = max(max_P_obj_err, float(rot_obj["checks"]["max_P_parity_obj"]))
        max_P_grad_err = max(max_P_grad_err, float(rot_obj["checks"]["max_P_parity_grad"]))
        for fs in rot_obj["fit_stats"]:
            if not fs["converged"]:
                all_conv = False
            max_grad_all = max(max_grad_all, float(fs["grad_inf_norm"]))
            dk = (fs["condition_key"], fs["teacher_representation"], fs["arm"])
            fit_diag.setdefault(dk, {
                "W_fro": [], "W_spec": [], "b_inf": [], "grad_inf": [],
                "marg_res": [], "min_mq": [], "n_fits": 0, "n_converged": 0,
            })
            d = fit_diag[dk]
            d["W_fro"].append(fs["W_fro_norm"])
            d["W_spec"].append(fs["W_spectral_norm"])
            d["b_inf"].append(fs["b_inf_norm"])
            d["grad_inf"].append(fs["grad_inf_norm"])
            d["marg_res"].append(fs["marginal_residual_inf"])
            d["min_mq"].append(fs["min_mq"])
            d["n_fits"] += 1
            if fs["converged"]:
                d["n_converged"] += 1

    fit_diag_summary = {}
    for (c, t, a), d in sorted(fit_diag.items()):
        fit_diag_summary[f"{c}|{t}|{a}"] = {
            "n_fits": d["n_fits"],
            "n_converged": d["n_converged"],
            "W_fro_mean": float(np.mean(d["W_fro"])),
            "W_fro_max": float(np.max(d["W_fro"])),
            "W_spec_mean": float(np.mean(d["W_spec"])),
            "W_spec_max": float(np.max(d["W_spec"])),
            "b_inf_max": float(np.max(d["b_inf"])),
            "grad_inf_max": float(np.max(d["grad_inf"])),
            "marginal_residual_max": float(np.max(d["marg_res"])),
            "min_mq_min": float(np.min(d["min_mq"])),
        }

    # CSV comparison table (all arms vs P and MIX, key metrics + all 12)
    comp_csv = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2B_COMPARISON_TABLE.csv")
    with open(comp_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "condition", "teacher", "arm", "reference", "metric",
            "mean_diff", "ci95_low", "ci95_high", "min_diff", "max_diff",
            "n_negative", "n_positive", "fraction_negative",
        ])
        for c in contrasts:
            for m in C.METRICS:
                st = c["metrics"][m]
                if st is None:
                    continue
                w.writerow([
                    c["condition_key"], c["teacher_representation"], c["arm"], c["reference"], m,
                    f"{st['mean']:.6f}", f"{st['ci95_low']:.6f}", f"{st['ci95_high']:.6f}",
                    f"{st['min']:.6f}", f"{st['max']:.6f}",
                    st["n_negative"], st["n_positive"], f"{st['fraction_negative']:.4f}",
                ])

    # Arm absolute means CSV
    arms_csv = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2B_ARM_MEANS_TABLE.csv")
    with open(arms_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "teacher", "arm"] + C.METRICS)
        for row in arm_summaries:
            w.writerow(
                [row["condition_key"], row["teacher_representation"], row["arm"]]
                + [("" if row[m] is None else f"{row[m]['mean']:.6f}") for m in C.METRICS]
            )

    # Task 3 aggregation
    assoc_by_ct = {}
    for rot_obj in assoc_rots:
        for rec in rot_obj["records"]:
            ct = (rec["condition_key"], rec["teacher_representation"])
            assoc_by_ct.setdefault(ct, []).append(rec)

    assoc_summary = []
    assoc_csv = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2B_ASSOCIATION_TABLE.csv")
    with open(assoc_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "condition", "teacher", "n_rotations",
            "pool_fro_mean", "energy_er_mean", "entropy_er_mean",
            "h1_h2_fro_align_mean", "h1_h2_fro_align_null_mean",
            "within_h1_h2_fro_align_mean", "between_p_fro_align_mean",
            "within_energy_frac_mean", "between_energy_frac_mean", "cross_term_frac_mean",
            "bg_energy_frac_pool_mean", "fg_orth_energy_frac_pool_mean",
            "bg_energy_frac_within_mean", "bg_energy_frac_between_mean",
            "h1_h2_bg_align_mean", "h1_h2_fg_orth_align_mean",
            "fg_orth_energy_er_mean", "fg_orth_entropy_er_mean",
        ])
        for cond in C.CONDITIONS:
            for trep in C.TEACHERS:
                recs = assoc_by_ct[(cond, trep)]
                pool_fro = [r["spectrum_pool"]["fro_norm"] for r in recs]
                en_er = [r["spectrum_pool"]["energy_effective_rank"] for r in recs]
                ent_er = [r["spectrum_pool"]["entropy_effective_rank"] for r in recs]
                h12_align = [r["pooled_h1_vs_h2"]["normalized_fro_alignment"] for r in recs]
                h12_null = [
                    np.mean([s["h1_h2_fro_alignment"] for s in r["block_permutation_null"]["per_seed"] if s["h1_h2_fro_alignment"] is not None])
                    for r in recs
                ]
                wp_align = [
                    v["normalized_fro_alignment"]
                    for r in recs for v in r["within_participant_h1_vs_h2"].values()
                    if v["normalized_fro_alignment"] is not None
                ]
                bp_align = [
                    v["normalized_fro_alignment"]
                    for r in recs for v in r["between_participant_pairs"].values()
                    if v["normalized_fro_alignment"] is not None
                ]
                wf = [r["within_between_decomposition"]["within_energy_fraction"] for r in recs]
                bf = [r["within_between_decomposition"]["between_energy_fraction"] for r in recs]
                cf = [r["within_between_decomposition"]["cross_term_energy_fraction"] for r in recs]
                wb_err = max(r["within_between_decomposition"]["identity_max_abs_err"] for r in recs)
                bg_pf = [r["bg_vs_fg_orth"]["pool"]["bg_energy_fraction"] for r in recs]
                fg_pf = [r["bg_vs_fg_orth"]["pool"]["fg_orth_energy_fraction"] for r in recs]
                bg_wf = [r["bg_vs_fg_orth"]["within"]["bg_energy_fraction"] for r in recs]
                bg_bf = [r["bg_vs_fg_orth"]["between"]["bg_energy_fraction"] for r in recs]
                h12_bg = [r["bg_vs_fg_orth"]["h1_h2_bg_fro_alignment"] for r in recs]
                h12_fg = [r["bg_vs_fg_orth"]["h1_h2_fg_orth_fro_alignment"] for r in recs]
                fg_en = [r["bg_vs_fg_orth"]["pool"]["fg_orth_energy_effective_rank"] for r in recs]
                fg_ent = [r["bg_vs_fg_orth"]["pool"]["fg_orth_entropy_effective_rank"] for r in recs]

                rank_stats = {}
                for rk in [str(x) for x in C.ASSOC_RANKS]:
                    ls = [r["pooled_h1_vs_h2"]["by_rank"][rk]["left_subspace_agreement"] for r in recs]
                    rs = [r["pooled_h1_vs_h2"]["by_rank"][rk]["right_subspace_agreement"] for r in recs]
                    ce = [r["pooled_h1_vs_h2"]["by_rank"][rk]["heldout_captured_energy_sym"] for r in recs]
                    dc = [r["pooled_h1_vs_h2"]["by_rank"][rk]["directional_corr_sym"] for r in recs]
                    deg = sum(
                        1 for r in recs
                        if r["pooled_h1_vs_h2"]["by_rank"][rk]["degenerate_A"]
                        or r["pooled_h1_vs_h2"]["by_rank"][rk]["degenerate_B"]
                    )
                    null_ls = [
                        np.mean([s["h1_h2_by_rank"][rk]["left_subspace_agreement"] for s in r["block_permutation_null"]["per_seed"]])
                        for r in recs
                    ]
                    null_rs = [
                        np.mean([s["h1_h2_by_rank"][rk]["right_subspace_agreement"] for s in r["block_permutation_null"]["per_seed"]])
                        for r in recs
                    ]
                    null_ce = [
                        np.mean([s["h1_h2_by_rank"][rk]["heldout_captured_energy_sym"] for s in r["block_permutation_null"]["per_seed"] if s["h1_h2_by_rank"][rk]["heldout_captured_energy_sym"] is not None])
                        for r in recs
                    ]
                    null_dc = [
                        np.mean([s["h1_h2_by_rank"][rk]["directional_corr_sym"] for s in r["block_permutation_null"]["per_seed"] if s["h1_h2_by_rank"][rk]["directional_corr_sym"] is not None])
                        for r in recs
                    ]
                    rank_stats[rk] = {
                        "left_subspace_agreement": _agg_list(ls),
                        "right_subspace_agreement": _agg_list(rs),
                        "heldout_captured_energy_sym": _agg_list(ce),
                        "directional_corr_sym": _agg_list(dc),
                        "degenerate_count": int(deg),
                        "null_left_subspace_agreement": _agg_list(null_ls),
                        "null_right_subspace_agreement": _agg_list(null_rs),
                        "null_heldout_captured_energy_sym": _agg_list(null_ce),
                        "null_directional_corr_sym": _agg_list(null_dc),
                    }

                entry = {
                    "condition_key": cond,
                    "teacher_representation": trep,
                    "n_rotations": len(recs),
                    "pool_fro": _agg_list(pool_fro),
                    "energy_effective_rank": _agg_list(en_er),
                    "entropy_effective_rank": _agg_list(ent_er),
                    "h1_h2_fro_alignment": _agg_list(h12_align),
                    "h1_h2_fro_alignment_null": _agg_list(h12_null),
                    "within_participant_h1_h2_fro_alignment": _agg_list(wp_align),
                    "between_participant_fro_alignment": _agg_list(bp_align),
                    "within_energy_fraction": _agg_list(wf),
                    "between_energy_fraction": _agg_list(bf),
                    "cross_term_energy_fraction": _agg_list(cf),
                    "within_between_identity_max_abs_err": float(wb_err),
                    "bg_energy_fraction_pool": _agg_list(bg_pf),
                    "fg_orth_energy_fraction_pool": _agg_list(fg_pf),
                    "bg_energy_fraction_within": _agg_list(bg_wf),
                    "bg_energy_fraction_between": _agg_list(bg_bf),
                    "h1_h2_bg_fro_alignment": _agg_list(h12_bg),
                    "h1_h2_fg_orth_fro_alignment": _agg_list(h12_fg),
                    "fg_orth_energy_effective_rank": _agg_list(fg_en),
                    "fg_orth_entropy_effective_rank": _agg_list(fg_ent),
                    "by_rank": rank_stats,
                }
                assoc_summary.append(entry)
                w.writerow([
                    cond, trep, len(recs),
                    f"{entry['pool_fro']['mean']:.5f}",
                    f"{entry['energy_effective_rank']['mean']:.4f}",
                    f"{entry['entropy_effective_rank']['mean']:.4f}",
                    f"{entry['h1_h2_fro_alignment']['mean']:.4f}",
                    f"{entry['h1_h2_fro_alignment_null']['mean']:.4f}",
                    f"{entry['within_participant_h1_h2_fro_alignment']['mean']:.4f}",
                    f"{entry['between_participant_fro_alignment']['mean']:.4f}",
                    f"{entry['within_energy_fraction']['mean']:.4f}",
                    f"{entry['between_energy_fraction']['mean']:.4f}",
                    f"{entry['cross_term_energy_fraction']['mean']:.4f}",
                    f"{entry['bg_energy_fraction_pool']['mean']:.4f}",
                    f"{entry['fg_orth_energy_fraction_pool']['mean']:.4f}",
                    f"{entry['bg_energy_fraction_within']['mean']:.4f}",
                    f"{entry['bg_energy_fraction_between']['mean']:.4f}",
                    f"{entry['h1_h2_bg_fro_alignment']['mean']:.4f}",
                    f"{entry['h1_h2_fg_orth_fro_alignment']['mean']:.4f}",
                    f"{entry['fg_orth_energy_effective_rank']['mean']:.4f}",
                    f"{entry['fg_orth_entropy_effective_rank']['mean']:.4f}",
                ])

    results = {
        "schema": "pbr2b-results-v1",
        "protocol_sha256": C.sha256_file(C.PROTOCOL_PATH),
        "bootstrap": {
            "draws": C.BOOTSTRAP_DRAWS,
            "n_participants": len(C.PARTICIPANTS),
            "shared_seed_base": C.SHARED_BOOTSTRAP_BASE,
        },
        "global_checks": {
            "n_real_rotations": len(real_rots),
            "n_assoc_rotations": len(assoc_rots),
            "all_fits_converged": bool(all_conv),
            "max_grad_inf_all_fits": float(max_grad_all),
            "max_P_parity_obj_err": float(max_P_obj_err),
            "max_P_parity_grad_err": float(max_P_grad_err),
        },
        "fit_diagnostics": fit_diag_summary,
        "arm_summaries": arm_summaries,
        "contrasts": contrasts,
        "association_summary": assoc_summary,
        "wall_s": time.perf_counter() - t0,
    }
    C.save_json_atomic(os.path.join(C.PUBLIC_ROOT, "PB_R2B_RESULTS.json"), results)
    print(
        f"PBR2B_AGG_DONE all_conv={all_conv} max_grad={max_grad_all:.2e} "
        f"P_obj={max_P_obj_err:.2e} wall={results['wall_s']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

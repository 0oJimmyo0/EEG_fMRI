#!/usr/bin/env python3
"""PB-R2D-R aggregation across all 17 rotations."""
from __future__ import annotations

import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr2dr_common as C  # noqa: E402


def _boot_ci(diffs: np.ndarray, idx: np.ndarray):
    arr = np.asarray(diffs, dtype=np.float64)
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
    }


def main():
    t0 = time.perf_counter()
    C.verify_protocol(check_env=True)
    idx_boot = C.shared_bootstrap_indices()
    rots = [C.load_json(os.path.join(C.PBR2DR_PRIVATE, "real", f"rot{r}.json")) for r in range(C.N_ROTATIONS)]

    p_vals = {}
    for ro in rots:
        for cell in ro["cells"]:
            key = (cell["condition_key"], cell["teacher_representation"], cell["arm"])
            p_vals.setdefault(key, {p: {m: [] for m in C.METRICS} for p in C.PARTICIPANTS})
            for p, met in cell["metrics_by_participant"].items():
                for m in C.METRICS:
                    p_vals[key][p][m].append(float(met[m]))

    p_means = {
        key: {p: {m: float(np.mean(pmap[p][m])) for m in C.METRICS} for p in C.PARTICIPANTS}
        for key, pmap in p_vals.items()
    }
    C.save_json_atomic(
        os.path.join(C.PBR2DR_PRIVATE, "aggregated", "participant_means_private.json"),
        {f"{c}|{t}|{a}": p_means[(c, t, a)] for (c, t, a) in sorted(p_means.keys())},
    )

    arm_summaries = []
    for cond in C.CONDITIONS:
        for trep in C.TEACHERS:
            for arm in C.ARMS:
                row = {"condition_key": cond, "teacher_representation": trep, "arm": arm}
                for m in C.METRICS:
                    vs = [p_means[(cond, trep, arm)][p][m] for p in C.PARTICIPANTS]
                    row[m] = {"mean": float(np.mean(vs)), "std": float(np.std(vs, ddof=0))}
                arm_summaries.append(row)

    # Compare BARY-MIX against EVERY baseline, plus BARY/SS/P-STRONG/P-SMOOTH/P-HIST vs P
    contrast_specs = [
        ("BARY-MIX", "P"),
        ("BARY-MIX", "P-HIST"),
        ("BARY-MIX", "P-STRONG"),
        ("BARY-MIX", "P-SMOOTH"),
        ("BARY-MIX", "NULL-MIX"),
        ("BARY-MIX", "MIX"),
        ("BARY", "P"),
        ("SS", "P"),
        ("MIX", "P"),
        ("P-HIST", "P"),
        ("P-STRONG", "P"),
        ("P-SMOOTH", "P"),
        ("NULL-MIX", "P"),
    ]
    contrasts = []
    comp_csv = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2DR_COMPARISON_TABLE.csv")
    with open(comp_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "teacher", "arm", "reference", "metric", "mean_diff", "ci95_low", "ci95_high", "n_negative", "n_positive"])
        for cond in C.CONDITIONS:
            for trep in C.TEACHERS:
                for arm, ref in contrast_specs:
                    entry = {"condition_key": cond, "teacher_representation": trep, "arm": arm, "reference": ref, "metrics": {}}
                    for m in C.METRICS:
                        diffs = np.asarray([p_means[(cond, trep, arm)][p][m] - p_means[(cond, trep, ref)][p][m] for p in C.PARTICIPANTS])
                        st = _boot_ci(diffs, idx_boot)
                        entry["metrics"][m] = st
                        w.writerow([cond, trep, arm, ref, m, f"{st['mean']:.6f}", f"{st['ci95_low']:.6f}", f"{st['ci95_high']:.6f}", st["n_negative"], st["n_positive"]])
                    contrasts.append(entry)

    # Projections & replay diffs summary
    n_qual = 0; n_tot = 0; n_reused = 0
    max_gap_signed = -float("inf"); min_gap_signed = float("inf")
    max_r_resid = 0.0; max_row_resid = 0.0; max_col_resid = 0.0
    proj_by_ct = {}
    all_fits_conv = True; max_grad = 0.0; max_10m_phist = 0.0
    fit_diag = {}
    all_replay = []
    for ro in rots:
        all_fits_conv = all_fits_conv and bool(ro["all_fits_converged"])
        max_10m_phist = max(max_10m_phist, float(ro["max_10m_phist_diff"]))
        all_replay.extend(ro["replay_diffs"])
        for pr in ro["projections"]:
            n_tot += 1
            if pr["qualified"]:
                n_qual += 1
            if pr["reused_r2d"]:
                n_reused += 1
            gs = float(pr["gap_dual_signed"])
            max_gap_signed = max(max_gap_signed, gs)
            min_gap_signed = min(min_gap_signed, gs)
            max_r_resid = max(max_r_resid, float(pr["R_row_sum_max_resid"]))
            max_row_resid = max(max_row_resid, float(pr["row_marginal_max_resid"]))
            max_col_resid = max(max_col_resid, float(pr["col_marginal_max_resid"]))
            proj_by_ct.setdefault((pr["condition_key"], pr["teacher_representation"]), []).append(pr)
        for fs in ro["fit_stats"]:
            max_grad = max(max_grad, float(fs["grad_inf_norm"]))
            dk = (fs["condition_key"], fs["teacher_representation"], fs["arm"])
            fit_diag.setdefault(dk, {"W_fro": [], "b_inf": [], "grad_inf": []})
            fit_diag[dk]["W_fro"].append(fs["W_fro_norm"])
            fit_diag[dk]["b_inf"].append(fs["b_inf_norm"])
            fit_diag[dk]["grad_inf"].append(fs["grad_inf_norm"])

    proj_csv = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2DR_PROJECTION_TABLE.csv")
    proj_summary = []
    with open(proj_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "teacher", "n_qualified", "n_reused", "obj_mean", "gap_signed_min", "gap_signed_max", "rel_gap_max", "R_row_resid_max", "S_cos_mean"])
        for cond in C.CONDITIONS:
            for trep in C.TEACHERS:
                sub = proj_by_ct[(cond, trep)]
                row = {
                    "condition_key": cond, "teacher_representation": trep,
                    "n_qualified": int(sum(1 for x in sub if x["qualified"])),
                    "n_reused": int(sum(1 for x in sub if x["reused_r2d"])),
                    "obj_mean": float(np.mean([x["obj_final"] for x in sub])),
                    "gap_signed_min": float(np.min([x["gap_dual_signed"] for x in sub])),
                    "gap_signed_max": float(np.max([x["gap_dual_signed"] for x in sub])),
                    "rel_gap_max": float(np.max([x["rel_gap"] for x in sub])),
                    "R_row_resid_max": float(np.max([x["R_row_sum_max_resid"] for x in sub])),
                    "S_cos_mean": float(np.mean([x["S_cosine_alignment"] for x in sub])),
                }
                proj_summary.append(row)
                w.writerow([cond, trep, row["n_qualified"], row["n_reused"], f"{row['obj_mean']:.5f}", f"{row['gap_signed_min']:.2e}", f"{row['gap_signed_max']:.2e}", f"{row['rel_gap_max']:.2e}", f"{row['R_row_resid_max']:.2e}", f"{row['S_cos_mean']:.4f}"])

    replay_summary = {}
    for arm in ("BARY", "BARY-MIX"):
        sub = [x for x in all_replay if x["arm"] == arm]
        replay_summary[arm] = {
            "n_cells": len(sub),
            "n_repaired": int(sum(1 for x in sub if not x["reused_projection"])),
            "W_max_abs_diff_max": float(np.max([x["W_max_abs_diff"] for x in sub])),
            "pred_disagreement_frac_mean": float(np.mean([x["pred_disagreement_frac"] for x in sub])),
            "pred_disagreement_frac_max": float(np.max([x["pred_disagreement_frac"] for x in sub])),
            "macro_f1_diff_abs_max": float(np.max([abs(x["macro_f1_diff"]) for x in sub])),
            "nll_unclipped_diff_abs_max": float(np.max([abs(x["nll_unclipped_diff"]) for x in sub])),
        }

    out = {
        "schema": "pbr2dr-results-v1",
        "protocol_sha256": C.sha256_file(C.PROTOCOL_PATH),
        "global_checks": {
            "n_rotations": len(rots),
            "n_projections_total": n_tot,
            "n_projections_qualified": n_qual,
            "n_projections_reused_r2d": n_reused,
            "all_68_qualified": bool(n_qual == 68),
            "gap_dual_signed_min": float(min_gap_signed),
            "gap_dual_signed_max": float(max_gap_signed),
            "R_row_sum_max_resid": float(max_r_resid),
            "row_marginal_max_resid": float(max_row_resid),
            "col_marginal_max_resid": float(max_col_resid),
            "all_fits_converged": bool(all_fits_conv),
            "max_grad_inf": float(max_grad),
            "max_10m_phist_vs_p_diff": float(max_10m_phist),
        },
        "projection_summary": proj_summary,
        "replay_vs_historical_r2d": replay_summary,
        "fit_diagnostics": {
            f"{c}|{t}|{a}": {
                "W_fro_mean": float(np.mean(v["W_fro"])), "W_fro_max": float(np.max(v["W_fro"])),
                "b_inf_max": float(np.max(v["b_inf"])), "grad_inf_max": float(np.max(v["grad_inf"])),
            }
            for (c, t, a), v in sorted(fit_diag.items())
        },
        "arm_summaries": arm_summaries,
        "contrasts": contrasts,
        "wall_s": time.perf_counter() - t0,
    }
    C.save_json_atomic(os.path.join(C.PUBLIC_ROOT, "PB_R2DR_RESULTS.json"), out)
    print(
        f"PBR2DR_AGG_DONE qual={n_qual}/{n_tot} reused={n_reused} conv={all_fits_conv} "
        f"max_R={max_r_resid:.2e} gap=[{min_gap_signed:.2e},{max_gap_signed:.2e}] wall={out['wall_s']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

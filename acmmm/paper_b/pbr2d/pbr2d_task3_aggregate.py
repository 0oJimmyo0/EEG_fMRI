#!/usr/bin/env python3
"""PB-R2D Task 3 aggregation across all 17 rotations."""
from __future__ import annotations

import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr2d_common as C  # noqa: E402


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
    rots = [C.load_json(os.path.join(C.PBR2D_PRIVATE, "real", f"rot{r}.json")) for r in range(C.N_ROTATIONS)]

    # Participant means per (cond, trep, arm, metric)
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
        os.path.join(C.PBR2D_PRIVATE, "aggregated", "participant_means_private.json"),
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

    # Required contrasts: all vs P, plus BARY-MIX vs MIX and NULL-MIX
    contrast_specs = [(a, "P") for a in C.ARMS if a != "P"] + [("BARY-MIX", "MIX"), ("BARY-MIX", "NULL-MIX")]
    contrasts = []
    comp_csv = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2D_COMPARISON_TABLE.csv")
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

    # Projection summary & fit norms
    proj_by_ct = {}
    all_proj_ok = True
    all_fits_conv = True
    max_grad = 0.0
    fit_diag = {}
    for ro in rots:
        all_proj_ok = all_proj_ok and bool(ro["all_projections_qualified"])
        all_fits_conv = all_fits_conv and bool(ro["all_fits_converged"])
        for pr in ro["projections"]:
            proj_by_ct.setdefault((pr["condition_key"], pr["teacher_representation"]), []).append(pr)
        for fs in ro["fit_stats"]:
            max_grad = max(max_grad, float(fs["grad_inf_norm"]))
            dk = (fs["condition_key"], fs["teacher_representation"], fs["arm"])
            fit_diag.setdefault(dk, {"W_fro": [], "b_inf": [], "grad_inf": []})
            fit_diag[dk]["W_fro"].append(fs["W_fro_norm"])
            fit_diag[dk]["b_inf"].append(fs["b_inf_norm"])
            fit_diag[dk]["grad_inf"].append(fs["grad_inf_norm"])

    proj_summary = []
    proj_csv = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2D_PROJECTION_TABLE.csv")
    with open(proj_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "teacher", "n_rotations", "n_qualified", "obj_init_mean", "obj_final_mean", "obj_final_max", "rel_gap_max", "row_resid_max", "col_resid_max", "S_ret_ratio_mean", "S_cos_mean", "wall_s_mean"])
        for cond in C.CONDITIONS:
            for trep in C.TEACHERS:
                sub = proj_by_ct[(cond, trep)]
                row = {
                    "condition_key": cond, "teacher_representation": trep,
                    "n_rotations": len(sub),
                    "n_qualified": int(sum(1 for x in sub if x["qualified"])),
                    "obj_init_mean": float(np.mean([x["obj_init"] for x in sub])),
                    "obj_final_mean": float(np.mean([x["obj_final"] for x in sub])),
                    "obj_final_max": float(np.max([x["obj_final"] for x in sub])),
                    "rel_gap_max": float(np.max([x["rel_gap"] for x in sub])),
                    "row_resid_max": float(np.max([x["row_marginal_max_resid"] for x in sub])),
                    "col_resid_max": float(np.max([x["col_marginal_max_resid"] for x in sub])),
                    "S_ret_ratio_mean": float(np.mean([x["S_fro_retention_ratio"] for x in sub])),
                    "S_cos_mean": float(np.mean([x["S_cosine_alignment"] for x in sub])),
                    "wall_s_mean": float(np.mean([x["wall_s"] for x in sub])),
                    "equiv_err_max": float(np.max([x["soft_target_equiv_max_err"] for x in sub])),
                }
                proj_summary.append(row)
                w.writerow([cond, trep, row["n_rotations"], row["n_qualified"], f"{row['obj_init_mean']:.4f}", f"{row['obj_final_mean']:.4f}", f"{row['obj_final_max']:.4f}", f"{row['rel_gap_max']:.2e}", f"{row['row_resid_max']:.2e}", f"{row['col_resid_max']:.2e}", f"{row['S_ret_ratio_mean']:.4f}", f"{row['S_cos_mean']:.4f}", f"{row['wall_s_mean']:.1f}"])

    out = {
        "schema": "pbr2d-results-v1",
        "protocol_sha256": C.sha256_file(C.PROTOCOL_PATH),
        "global_checks": {
            "n_rotations": len(rots),
            "all_projections_qualified": all_proj_ok,
            "all_fits_converged": all_fits_conv,
            "max_grad_inf": float(max_grad),
        },
        "projection_summary": proj_summary,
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
    C.save_json_atomic(os.path.join(C.PUBLIC_ROOT, "PB_R2D_RESULTS.json"), out)
    print(f"PBR2D_AGG_DONE proj_ok={all_proj_ok} fits_conv={all_fits_conv} max_grad={max_grad:.2e} wall={out['wall_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

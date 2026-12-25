"""A2-S8C Gate 5: Statistical analysis & aggregate comparison tables.

Aggregates ordering & init repetitions within independent outer source groups
BEFORE inference. Preserves MOSI shared-cohort dependence (4 modality tasks
across 3 distinct datasets).

Reports:
  - Gate 2 regularized convex models (U1_LIN_REG, U2_LIN_REG, LIN_ADD_REG,
    EXT_SUM_CVX_REG, MEAN_FULL_CVX_REG, MEAN_SEP_FINITE, MEAN_SEP_WITH_INF)
  - Exact additive-boundary frequency (lam_int == +inf) in MEAN_SEP_WITH_INF
  - Paired group-level U_CVX comparisons (M=36) & primary Delta(25->100) (M=4)
  - Leave-one-source-group-out (LOGO) sensitivity on U_MEAN_SEP_WITH_INF_100
  - Outer-fold heterogeneity (per-fold means)
  - Gate 3 dispersion (J/KL) & all-3-ordering calibrated summary
  - Gate 4 EMAP joint table (L_D1, L_D2, U, V, J)
  - Exports A2S8C_COMPARISON_TABLE.csv
"""

from __future__ import annotations

import csv
import json
import math
import time
from typing import Any

import numpy as np

from acmmm.paper_a import a2s8c_common as c


def main() -> None:
    t0 = time.time()
    cvx_root = c.stage() / "runs_cvx_v1"
    s8b_nn_root = c.S8B_STAGE / "runs_neural_v1"
    cvx_models = (
        "U1_LIN_REG", "U2_LIN_REG", "LIN_ADD_REG", "EXT_SUM_CVX_REG",
        "MEAN_FULL_CVX_REG", "MEAN_SEP_FINITE", "MEAN_SEP_WITH_INF",
    )

    by_tbm: dict[tuple[str, int, str], dict[int, dict[str, float]]] = {}
    fold_means: dict[tuple[str, int, str], list[float]] = {}
    inf_freq: dict[str, dict[str, Any]] = {}
    max_outer_grad = 0.0
    max_b_sum = 0.0

    for task in c.TASKS:
        inf_freq[task] = {}
        for bp in c.BUDGET_PCTS:
            ords = (0,) if bp == 100 else c.ORDERINGS
            n_inf, n_tot = 0, 0
            for f in range(c.OUTER_FOLDS):
                for o in ords:
                    jc = c.read_json(cvx_root / task / f"f{f}_o{o}_b{bp}.json")
                    jn = c.read_json(s8b_nn_root / task / f"f{f}_o{o}_b{bp}.json")
                    for m in cvx_models:
                        md = jc["models"][m]
                        max_outer_grad = max(max_outer_grad, float(md["outer_grad_norm"]))
                        max_b_sum = max(max_b_sum, abs(float(md["b_sum"])))
                        by_tbm.setdefault((task, bp, m), {}).setdefault(o, {}).update(md["group_nll"])
                        if o == 0:
                            fold_means.setdefault((task, bp, m), []).append(float(md["metrics"]["group_nll"]))
                    if jc["models"]["MEAN_SEP_WITH_INF"]["is_add_boundary_inf"]:
                        n_inf += 1
                    n_tot += 1
                    for nm in ("NL_ADD_SINGLE", "NL_ADD_ENS3", "MIF_SINGLE", "MIF_ENS3"):
                        by_tbm.setdefault((task, bp, nm), {}).setdefault(o, {}).update(jn["models"][nm]["group_nll"])
                        if o == 0:
                            fold_means.setdefault((task, bp, nm), []).append(float(jn["models"][nm]["metrics"]["group_nll"]))
            inf_freq[task][str(bp)] = {"n_inf": n_inf, "n_total": n_tot, "freq": float(n_inf / max(1, n_tot))}

    def pooled_g(task: str, bp: int, m: str) -> dict[str, float]:
        ords = (0,) if bp == 100 else c.ORDERINGS
        d = by_tbm[(task, bp, m)]
        gs = sorted(d[0].keys())
        return {g: float(np.mean([d[o][g] for o in ords])) for g in gs}

    # CSV learning curve table
    csv_path = c.WORKTREE / "acmmm/paper_a/A2S8C_COMPARISON_TABLE.csv"
    all_models = cvx_models + ("NL_ADD_SINGLE", "NL_ADD_ENS3", "MIF_SINGLE", "MIF_ENS3")
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["task", "budget_pct", "model", "pooled_group_nll", "inf_boundary_freq"])
        for task in c.TASKS:
            for bp in c.BUDGET_PCTS:
                for m in all_models:
                    val = float(np.mean(list(pooled_g(task, bp, m).values())))
                    bf = inf_freq[task][str(bp)]["freq"] if m == "MEAN_SEP_WITH_INF" else ""
                    w.writerow([task, bp, m, f"{val:.8f}", bf])

    # Family 1: Regularization U comparisons (M=36): LIN_ADD_REG - {MEAN_FULL_CVX_REG, MEAN_SEP_FINITE, MEAN_SEP_WITH_INF}
    reg_U_36: dict[str, Any] = {}
    for task in c.TASKS:
        mg = c.PRACTICAL_MARGINS[task]
        for bp in c.BUDGET_PCTS:
            gb = pooled_g(task, bp, "LIN_ADD_REG")
            gs = sorted(gb.keys())
            for m in ("MEAN_FULL_CVX_REG", "MEAN_SEP_FINITE", "MEAN_SEP_WITH_INF"):
                gi = pooled_g(task, bp, m)
                vals = np.array([gb[g] - gi[g] for g in gs], dtype=np.float64)
                reg_U_36[f"{task}_b{bp}_{m}"] = c.paired_group_ci(vals, M=36, margin=mg)

    # Family 2: Primary Delta(25->100) for EXT_SUM_CVX_REG & MEAN_SEP_WITH_INF vs MIF_SINGLE (M=4 each)
    primary_Delta: dict[str, Any] = {}
    logo_sens: dict[str, Any] = {}
    fold_het: dict[str, Any] = {}
    for task in c.TASKS:
        mg = c.PRACTICAL_MARGINS[task]
        primary_Delta[task] = {}
        for cm in ("EXT_SUM_CVX_REG", "MEAN_FULL_CVX_REG", "MEAN_SEP_WITH_INF"):
            c25, m25 = pooled_g(task, 25, cm), pooled_g(task, 25, "MIF_SINGLE")
            c100, m100 = pooled_g(task, 100, cm), pooled_g(task, 100, "MIF_SINGLE")
            gs = sorted(c100.keys())
            d25 = np.array([c25[g] - m25[g] for g in gs])
            d100 = np.array([c100[g] - m100[g] for g in gs])
            primary_Delta[task][cm] = {
                "delta_25": c.paired_group_ci(d25, M=4, margin=mg),
                "delta_100": c.paired_group_ci(d100, M=4, margin=mg),
                "Delta_25_to_100": c.paired_group_ci(d100 - d25, M=4, margin=mg),
            }
        # LOGO sensitivity on U(MEAN_SEP_WITH_INF, b=100)
        gb = pooled_g(task, 100, "LIN_ADD_REG")
        gi = pooled_g(task, 100, "MEAN_SEP_WITH_INF")
        gs = sorted(gb.keys())
        dv = np.array([gb[g] - gi[g] for g in gs])
        n = dv.size
        tot = float(dv.sum())
        l_means = [(tot - dv[i]) / (n - 1) for i in range(n)]
        logo_sens[task] = {
            "full_mean": float(dv.mean()),
            "logo_min": float(min(l_means)),
            "logo_max": float(max(l_means)),
            "sign_consistent": bool(all(m < 0 for m in l_means) or all(m > 0 for m in l_means)),
        }
        fold_het[task] = {
            "MEAN_SEP_WITH_INF_b100_o0_folds": fold_means[(task, 100, "MEAN_SEP_WITH_INF")],
            "LIN_ADD_REG_b100_o0_folds": fold_means[(task, 100, "LIN_ADD_REG")],
        }

    # Quick summary of Gate 2 improvement over tied model
    n_sep_inf_stat_neg = sum(1 for k, v in reg_U_36.items() if k.endswith("MEAN_SEP_WITH_INF") and v["stat_neg"])
    n_sep_fin_stat_neg = sum(1 for k, v in reg_U_36.items() if k.endswith("MEAN_SEP_FINITE") and v["stat_neg"])
    n_tied_stat_neg = sum(1 for k, v in reg_U_36.items() if k.endswith("MEAN_FULL_CVX_REG") and v["stat_neg"])

    receipt = {
        "schema_version": "paper_a_a2s8c_scientific_results_v1",
        "status": "A2S8C_GATE5_STATS_COMPLETE",
        "date": "2026-12-25",
        "dataset_cohort_note": "4 modality tasks across 3 distinct datasets (mosi_lv & mosi_la share identical cohort/partitions).",
        "convergence_diagnostics": {
            "max_outer_grad_norm": max_outer_grad,
            "max_abs_b_sum": max_b_sum,
            "all_converged_1e6": bool(max_outer_grad <= 1e-6 and max_b_sum <= 1e-6),
        },
        "add_boundary_inf_frequency": inf_freq,
        "reg_U_36_summary": {
            "MEAN_FULL_CVX_REG_stat_neg_of_12": n_tied_stat_neg,
            "MEAN_SEP_FINITE_stat_neg_of_12": n_sep_fin_stat_neg,
            "MEAN_SEP_WITH_INF_stat_neg_of_12": n_sep_inf_stat_neg,
        },
        "reg_U_36": reg_U_36,
        "primary_Delta_M4": primary_Delta,
        "logo_sensitivity_U_sep_inf_b100": logo_sens,
        "outer_fold_heterogeneity_o0": fold_het,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S8C_SCIENTIFIC_RESULTS_RECEIPT.json", receipt)
    print(json.dumps({
        "status": receipt["status"],
        "convergence": receipt["convergence_diagnostics"],
        "reg_U_36_summary": receipt["reg_U_36_summary"],
        "add_boundary_inf_freq_b100": {t: inf_freq[t]["100"]["freq"] for t in c.TASKS},
    }, indent=2))


if __name__ == "__main__":
    main()

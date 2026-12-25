"""A2-S8B Gate 4: Group-level scientific inference, sensitivity, and learning-curve CSV.

Reads cached Gate 2 outputs only (never triggers fitting).
Aggregates 3 init seeds and 3 nested orderings within each independent source group
BEFORE paired Student-t inference (df = G - 1).
"""

from __future__ import annotations

import csv
import json
import math
import time
from typing import Any

import numpy as np
from scipy.stats import t as tdist

from acmmm.paper_a import a2s8b_common as c


def _t_stats(vec: np.ndarray, M: int, margin: float) -> dict[str, Any]:
    d = np.asarray(vec, dtype=np.float64)
    n = int(d.size)
    m = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    ta = float(tdist.ppf(1.0 - c.ALPHA / (2.0 * M), max(1, n - 1)))
    lo, hi = m - ta * se, m + ta * se
    logo_means = [float(np.mean(np.delete(d, i))) for i in range(n)] if n > 2 else [m]
    return {
        "G": n, "M": M, "margin": margin,
        "mean": m, "sd": sd, "se": se,
        "ci95_adj": [lo, hi],
        "logo_min_mean": float(min(logo_means)),
        "logo_max_mean": float(max(logo_means)),
        "stat_pos": bool(lo > 0.0),
        "stat_neg": bool(hi < 0.0),
        "point_ge_margin": bool(abs(m) >= margin),
        "ci_excludes_pos_margin": bool(lo > margin),
        "ci_excludes_neg_margin": bool(hi < -margin),
    }


def main() -> None:
    t0 = time.time()
    cvx_root = c.stage() / "runs_cvx_v1"
    nn_root = c.stage() / "runs_neural_v1"

    def load_case(task: str, f: int, o: int, bp: int):
        oo = 0 if bp == 100 else o
        jc = c.read_json(cvx_root / task / f"f{f}_o{oo}_b{bp}.json")
        jn = c.read_json(nn_root / task / f"f{f}_o{oo}_b{bp}.json")
        merged = {**jc["models"], **jn["models"]}
        return merged, jc, jn

    all_models = (
        "PREV", "U1_LIN", "U2_LIN", "LIN_ADD",
        "EXT_SUM_CVX", "MEAN_FULL_CVX",
        "NL_ADD_SINGLE", "NL_ADD_ENS3",
        "MIF_SINGLE", "MIF_ENS3",
    )

    csv_rows = []
    task_results: dict[str, Any] = {}

    for task in c.TASKS:
        margin = c.PRACTICAL_MARGINS[task]
        # Aggregate per-group mean NLL across the 3 orderings for each (bp, model)
        grp_nll_agg: dict[tuple[int, str], dict[str, float]] = {}
        grp_nll_by_ord: dict[tuple[int, int, str], dict[str, float]] = {}
        fold_means: dict[tuple[int, str], list[float]] = {}
        bnd_freq: dict[tuple[int, str], float] = {}

        for bp in c.BUDGET_PCTS:
            for m in all_models:
                by_g: dict[str, list[float]] = {}
                f_ms = []
                b_hits = 0
                b_tot = 0
                for f in range(c.OUTER_FOLDS):
                    ord_vals = []
                    for o in c.ORDERINGS:
                        merged, jc, _ = load_case(task, f, o, bp)
                        gn = merged[m]["group_nll"]
                        grp_nll_by_ord[(bp, o, m)] = {**grp_nll_by_ord.get((bp, o, m), {}), **gn}
                        for gk, gv in gn.items():
                            by_g.setdefault(gk, []).append(float(gv))
                        ord_vals.append(float(merged[m]["metrics"]["group_nll"]))
                        if m in ("EXT_SUM_CVX", "MEAN_FULL_CVX") and not (bp == 100 and o > 0):
                            b_tot += 1
                            if merged[m].get("hit_boundary"):
                                b_hits += 1
                    f_ms.append(float(np.mean(ord_vals)))
                grp_nll_agg[(bp, m)] = {g: float(np.mean(vs)) for g, vs in by_g.items()}
                fold_means[(bp, m)] = f_ms
                if b_tot:
                    bnd_freq[(bp, m)] = float(b_hits / b_tot)

                # Learning curve row
                obs_nlls, briers, baccs, f1s, aurocs = [], [], [], [], []
                for f in range(c.OUTER_FOLDS):
                    for o in c.ORDERINGS:
                        merged, _, _ = load_case(task, f, o, bp)
                        mt = merged[m]["metrics"]
                        obs_nlls.append(mt["obs_nll"])
                        briers.append(mt["group_brier"])
                        baccs.append(mt["balanced_accuracy"])
                        f1s.append(mt["macro_f1"])
                        if mt["auroc"] is not None:
                            aurocs.append(mt["auroc"])
                csv_rows.append({
                    "task": task, "budget_pct": bp, "model": m,
                    "group_nll": float(np.mean(list(grp_nll_agg[(bp, m)].values()))),
                    "obs_nll": float(np.mean(obs_nlls)),
                    "group_brier": float(np.mean(briers)),
                    "balanced_accuracy": float(np.mean(baccs)),
                    "macro_f1": float(np.mean(f1s)),
                    "auroc": float(np.mean(aurocs)) if aurocs else "",
                    "boundary_freq": bnd_freq.get((bp, m), ""),
                })

        groups_sorted = sorted(grp_nll_agg[(100, "PREV")].keys())

        def vec(bp: int, m: str) -> np.ndarray:
            return np.array([grp_nll_agg[(bp, m)][g] for g in groups_sorted], dtype=np.float64)

        # Primary family (M = 4 per task): delta(25), delta(50), delta(100), Delta(100-25)
        d25 = vec(25, "EXT_SUM_CVX") - vec(25, "MIF_SINGLE")
        d50 = vec(50, "EXT_SUM_CVX") - vec(50, "MIF_SINGLE")
        d100 = vec(100, "EXT_SUM_CVX") - vec(100, "MIF_SINGLE")
        primary = {
            "delta_25": _t_stats(d25, 4, margin),
            "delta_50": _t_stats(d50, 4, margin),
            "delta_100": _t_stats(d100, 4, margin),
            "Delta_25_to_100": _t_stats(d100 - d25, 4, margin),
        }

        # Secondary contrasts (M = 12 per task)
        sec_items = {
            "adj_delta_25_to_50": d50 - d25,
            "adj_delta_50_to_100": d100 - d50,
            "mean_cvx_delta_100": vec(100, "MEAN_FULL_CVX") - vec(100, "MIF_SINGLE"),
            "mean_cvx_Delta_25_to_100": (vec(100, "MEAN_FULL_CVX") - vec(100, "MIF_SINGLE")) - (vec(25, "MEAN_FULL_CVX") - vec(25, "MIF_SINGLE")),
            "ens_delta_100": vec(100, "EXT_SUM_CVX") - vec(100, "MIF_ENS3"),
            "ens_Delta_25_to_100": (vec(100, "EXT_SUM_CVX") - vec(100, "MIF_ENS3")) - (vec(25, "EXT_SUM_CVX") - vec(25, "MIF_ENS3")),
            "U_CVX_100": vec(100, "LIN_ADD") - vec(100, "EXT_SUM_CVX"),
            "U_MIF_100": vec(100, "NL_ADD_SINGLE") - vec(100, "MIF_SINGLE"),
            "U_ENS_100": vec(100, "NL_ADD_ENS3") - vec(100, "MIF_ENS3"),
            "V_CVX_100": vec(100, "PREV") - vec(100, "EXT_SUM_CVX"),
            "V_MIF_ENS3_100": vec(100, "PREV") - vec(100, "MIF_ENS3"),
            "ens_spec_adv_100": (vec(100, "MIF_SINGLE") - vec(100, "MIF_ENS3")) - (vec(100, "NL_ADD_SINGLE") - vec(100, "NL_ADD_ENS3")),
        }
        secondary = {k: _t_stats(v, len(sec_items), margin) for k, v in sec_items.items()}

        # Ordering-specific Delta(25->100) sensitivity
        ord_sens = {}
        for o in c.ORDERINGS:
            do25 = np.array([grp_nll_by_ord[(25, o, "EXT_SUM_CVX")][g] - grp_nll_by_ord[(25, o, "MIF_SINGLE")][g] for g in groups_sorted])
            do100 = np.array([grp_nll_by_ord[(100, o, "EXT_SUM_CVX")][g] - grp_nll_by_ord[(100, o, "MIF_SINGLE")][g] for g in groups_sorted])
            ord_sens[f"ord_{o}"] = {"delta_25": float(do25.mean()), "delta_100": float(do100.mean()), "Delta": float((do100 - do25).mean())}

        task_results[task] = {
            "G": len(groups_sorted),
            "practical_margin": margin,
            "primary_M4": primary,
            "secondary_M12": secondary,
            "ordering_sensitivity": ord_sens,
            "outer_fold_means_100": {m: fold_means[(100, m)] for m in ("EXT_SUM_CVX", "MIF_SINGLE", "MIF_ENS3", "NL_ADD_ENS3", "PREV")},
            "boundary_freq": {f"b{bp}_{m}": v for (bp, m), v in bnd_freq.items()},
        }

    # Write learning curves CSV
    csv_path = c.WORKTREE / "acmmm/paper_a/A2S8B_LEARNING_CURVES.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    receipt = {
        "schema_version": "paper_a_a2s8b_gate4_v1",
        "status": "A2S8B_GATE4_COMPLETE",
        "date": "2026-12-25",
        "tasks": task_results,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S8B_SCIENTIFIC_RESULTS_RECEIPT.json", receipt)
    for task, tr in task_results.items():
        p = tr["primary_M4"]
        s = tr["secondary_M12"]
        print(f"\n=== {task} (G={tr['G']}, margin={tr['practical_margin']}) ===")
        for k in ("delta_25", "delta_50", "delta_100", "Delta_25_to_100"):
            r = p[k]
            print(f"  [PRIM] {k:18s}: {r['mean']:+.4f} [{r['ci95_adj'][0]:+.4f}, {r['ci95_adj'][1]:+.4f}] pos={r['stat_pos']} neg={r['stat_neg']}")
        for k in ("U_CVX_100", "U_MIF_100", "U_ENS_100", "ens_delta_100", "ens_Delta_25_to_100", "ens_spec_adv_100"):
            r = s[k]
            print(f"  [SEC ] {k:22s}: {r['mean']:+.4f} [{r['ci95_adj'][0]:+.4f}, {r['ci95_adj'][1]:+.4f}] pos={r['stat_pos']} neg={r['stat_neg']}")


if __name__ == "__main__":
    main()

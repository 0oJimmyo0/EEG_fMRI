#!/usr/bin/env python3
"""ICME-R13D Tasks 3 & 4: Representation-ranking reliability & full N3/N6/N9 allocation regret.

Purely from frozen R13B private checkpoints (zero new model fitting).
Preserves all R13B/R13C artifacts unchanged.
"""
from __future__ import annotations

import itertools
import json
import math
import pathlib
import sys
from typing import Any

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
for _d in (str(WT / "pilot/transfer/icme_r13b"), str(WT / "pilot/transfer/p6/p6a1"), str(WT / "pilot/transfer/p6/p6b1"), str(WT / "pilot/transfer/icme_r13a")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import r13b_common as c  # noqa: E402

OUT_DIR = HERE / "results"
ARMS = ("A", "H", "C", "R100")
REPS = ("C1", "C2", "F1", "F2", "R1_mean", "R2_mean")
REPS_NO_C1 = ("C2", "F1", "F2", "R1_mean", "R2_mean")
THRESHOLDS = (0.0005, 0.001, 0.002, 0.005)


def load_part_metrics(ds: str, budget: str) -> dict[str, dict[str, np.ndarray]]:
    ck = c.PRIV_R13B / ds / "checkpoints" / budget / "orig"
    out: dict[str, dict[str, np.ndarray]] = {}
    for rep in ("C1", "C2", "F1", "F2"):
        with np.load(ck / f"{rep}.npz") as z:
            pm = z["part_metrics"][:, :4, :, :]  # (n_arms, 4, n_eval, 15)
            out[rep] = {"nmse": pm[..., 0], "pearson_r": pm[..., 9]}
    for arch in ("R1", "R2"):
        nm, pr = [], []
        for s in (11, 23, 47, 89, 137):
            with np.load(ck / f"{arch}_seed{s}.npz") as z:
                pm = z["part_metrics"][:, :4, :, :]
                nm.append(pm[..., 0])
                pr.append(pm[..., 9])
        out[f"{arch}_mean"] = {"nmse": np.mean(nm, axis=0), "pearson_r": np.mean(pr, axis=0)}
    return out


def ranking_pair_metrics(vals_x: np.ndarray, vals_y: np.ndarray, names: tuple[str, ...]) -> dict[str, Any]:
    tau, tau_p = stats.kendalltau(vals_x, vals_y, variant="b")
    rho, rho_p = stats.spearmanr(vals_x, vals_y)
    # Pairwise reversals
    revs = []
    for i, j in itertools.combinations(range(len(names)), 2):
        dx, dy = vals_x[i] - vals_x[j], vals_y[i] - vals_y[j]
        if (dx < 0 < dy) or (dy < 0 < dx):
            revs.append({"rep_i": names[i], "rep_j": names[j], "diff_x": float(dx), "diff_y": float(dy)})
    top_x = names[int(np.argmin(vals_x))]
    top_y = names[int(np.argmin(vals_y))]
    return {
        "kendall_tau_b": float(tau), "kendall_p": float(tau_p),
        "spearman_rho": float(rho), "spearman_p": float(rho_p),
        "n_reversals": len(revs), "reversals": revs,
        "top_x": top_x, "top_y": top_y, "top_agree": top_x == top_y,
    }


def task3_rankings() -> dict[str, Any]:
    rng = np.random.default_rng(20261223)
    B_boot = 10000
    configs = [
        ("ds003768", "B270", 2),
        ("ds003768", "B180", 2),
        ("ds002725", "B360", 1),
        ("ds002725", "B180", 1),
    ]
    out: dict[str, Any] = {}
    for ds, budget, hi_idx in configs:
        pm = load_part_metrics(ds, budget)
        n_eval = pm["F1"]["nmse"].shape[2]
        # G matrix: (4[A/H/C/R100], 6[REPS], n_eval)
        G_mat = np.stack([[pm[r]["nmse"][0, ai] - pm[r]["nmse"][hi_idx, ai] for r in REPS] for ai in range(4)], axis=0)
        # Absolute NMSE at N3: (4, 6, n_eval); Pearson r at N3
        abs_nmse = np.stack([[pm[r]["nmse"][0, ai] for r in REPS] for ai in range(4)], axis=0)
        abs_r = np.stack([[pm[r]["pearson_r"][0, ai] for r in REPS] for ai in range(4)], axis=0)

        g_mean = G_mat.mean(axis=2)
        nm_mean = abs_nmse.mean(axis=2)
        r_mean = abs_r.mean(axis=2)

        # Pairwise readout comparisons of G rankings (with and without C1)
        pair_G, pair_G_noC1 = {}, {}
        pair_abs_nmse, pair_abs_r = {}, {}
        for i, j in itertools.combinations(range(4), 2):
            key = f"{ARMS[i]}_vs_{ARMS[j]}"
            pair_G[key] = ranking_pair_metrics(g_mean[i], g_mean[j], REPS)
            pair_G_noC1[key] = ranking_pair_metrics(g_mean[i, 1:], g_mean[j, 1:], REPS_NO_C1)
            pair_abs_nmse[key] = ranking_pair_metrics(nm_mean[i], nm_mean[j], REPS)
            pair_abs_r[key] = ranking_pair_metrics(-r_mean[i], -r_mean[j], REPS)

        # Bootstrap top-rank stability & A vs C tau_b CI
        boot_idx = rng.integers(0, n_eval, size=(B_boot, n_eval))
        top_prob = {}
        for ai, arm in enumerate(ARMS):
            bmeans = G_mat[ai][:, boot_idx].mean(axis=2)  # (6, B_boot)
            tops = np.argmin(bmeans, axis=0)
            top_prob[arm] = {REPS[k]: float(np.mean(tops == k)) for k in range(len(REPS))}
        taus_ac = []
        for b in range(min(B_boot, 2000)):
            ga = G_mat[0][:, boot_idx[b]].mean(axis=1)
            gc = G_mat[2][:, boot_idx[b]].mean(axis=1)
            taus_ac.append(float(stats.kendalltau(ga, gc, variant="b").statistic))
        # LOO stability of A vs C top-rank
        loo_top_A = [REPS[int(np.argmin(np.delete(G_mat[0], e, axis=1).mean(axis=1)))] for e in range(n_eval)]
        loo_top_C = [REPS[int(np.argmin(np.delete(G_mat[2], e, axis=1).mean(axis=1)))] for e in range(n_eval)]

        # Threshold check on pairwise reversals A vs C
        ac_revs_by_th = {}
        for th in THRESHOLDS:
            revs_ge = sum(1 for rv in pair_G["A_vs_C"]["reversals"] if abs(rv["diff_x"]) >= th or abs(rv["diff_y"]) >= th)
            ac_revs_by_th[str(th)] = int(revs_ge)

        out[f"{ds}_{budget}"] = {
            "n_eval": n_eval,
            "G_means_by_arm": {ARMS[ai]: {REPS[k]: float(g_mean[ai, k]) for k in range(6)} for ai in range(4)},
            "pairwise_G_rankings": pair_G,
            "pairwise_G_rankings_no_C1": pair_G_noC1,
            "pairwise_abs_NMSE_N3_rankings": pair_abs_nmse,
            "pairwise_abs_PearsonR_N3_rankings": pair_abs_r,
            "bootstrap_top_rank_prob_G": top_prob,
            "bootstrap_tau_b_A_vs_C_ci95": [float(np.percentile(taus_ac, 2.5)), float(np.percentile(taus_ac, 97.5))],
            "loo_top_rank_A_counts": {r: loo_top_A.count(r) for r in set(loo_top_A)},
            "loo_top_rank_C_counts": {r: loo_top_C.count(r) for r in set(loo_top_C)},
            "A_vs_C_reversals_exceeding_threshold": ac_revs_by_th,
        }
    return out


def task4_full_allocation_regret() -> dict[str, Any]:
    configs = [
        ("ds003768", "B270", ("N3", "N6", "N9")),
        ("ds003768", "B180", ("N3", "N6", "N9")),
        ("ds002725", "B360", ("N3", "N6")),
        ("ds002725", "B180", ("N3", "N6")),
    ]
    out: dict[str, Any] = {}
    for ds, budget, n_labels in configs:
        pm = load_part_metrics(ds, budget)
        n_eval = pm["F1"]["nmse"].shape[2]
        n_k = len(n_labels)
        rep_out = {}
        for r in REPS:
            nm = pm[r]["nmse"]  # (n_k, 4, n_eval)
            # Means & pairwise diffs
            means = {ARMS[ai]: {n_labels[ni]: float(np.mean(nm[ni, ai])) for ni in range(n_k)} for ai in range(4)}
            best_arm = {ARMS[ai]: n_labels[int(np.argmin([np.mean(nm[ni, ai]) for ni in range(n_k)]))] for ai in range(4)}
            # Full cross-protocol regret matrix (pick arm optimal under X, eval NMSE loss under Y)
            regret = {}
            for ax_i, ax in enumerate(ARMS):
                pick_i = int(np.argmin([np.mean(nm[ni, ax_i]) for ni in range(n_k)]))
                for ay_i, ay in enumerate(ARMS):
                    opt_i = int(np.argmin([np.mean(nm[ni, ay_i]) for ni in range(n_k)]))
                    dv = nm[pick_i, ay_i] - nm[opt_i, ay_i]
                    regret[f"pick_{ax}_eval_{ay}"] = {
                        "picked_arm": n_labels[pick_i], "oracle_arm": n_labels[opt_i],
                        "mean_regret": float(np.mean(dv)),
                        "se": float(np.std(dv, ddof=1) / math.sqrt(n_eval)) if n_eval > 1 else 0.0,
                    }
            # Pairwise NMSE diffs between allocations within each readout
            pair_diffs = {}
            for ai, arm in enumerate(ARMS):
                pair_diffs[arm] = {}
                for i, j in itertools.combinations(range(n_k), 2):
                    dv = nm[i, ai] - nm[j, ai]
                    tr = stats.ttest_1samp(dv, 0.0)
                    tc = float(stats.t.ppf(0.975, df=n_eval - 1))
                    se = float(np.std(dv, ddof=1) / math.sqrt(n_eval))
                    pair_diffs[arm][f"{n_labels[i]}_minus_{n_labels[j]}"] = {
                        "mean": float(np.mean(dv)), "ci95_low": float(np.mean(dv) - tc * se),
                        "ci95_high": float(np.mean(dv) + tc * se), "t_p": float(tr.pvalue),
                    }
            rep_out[r] = {"mean_nmse": means, "best_arm": best_arm, "cross_protocol_regret": regret, "pairwise_allocation_diffs": pair_diffs}
        max_reg = max(v["mean_regret"] for r in REPS for v in rep_out[r]["cross_protocol_regret"].values())
        out[f"{ds}_{budget}"] = {"n_arms": list(n_labels), "n_eval": n_eval, "max_cross_protocol_regret_nmse": float(max_reg), "by_representation": rep_out}
    return out


def main() -> None:
    print("[R13D Task 3] Computing representation-ranking reliability...", flush=True)
    t3 = task3_rankings()
    c.write_json(OUT_DIR / "r13d_task3_ranking_reliability.json", {"schema": "icme-r13d-task3-ranking-reliability-v1", "created_utc": c.utc(), "datasets": t3})

    print("[R13D Task 4] Computing full N3/N6/N9 allocation regret...", flush=True)
    t4 = task4_full_allocation_regret()
    c.write_json(OUT_DIR / "r13d_task4_full_allocation_regret.json", {"schema": "icme-r13d-task4-full-allocation-regret-v1", "created_utc": c.utc(), "datasets": t4})
    print("R13D_TASKS3_4_DONE", flush=True)


if __name__ == "__main__":
    main()

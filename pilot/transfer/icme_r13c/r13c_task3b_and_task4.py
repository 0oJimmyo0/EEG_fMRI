#!/usr/bin/env python3
"""ICME-R13C Task 3b (universe/draw stability) & Task 4 (practical acquisition consequences).

Operates strictly on existing frozen R13B checkpoints + caches (zero new fitting
for Task 4; fast universe/draw replay for ds003768 B270/B180 F1/C1 Arm A/C).
"""
from __future__ import annotations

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
for _d in (str(WT / "pilot/transfer/icme_r13b"), str(WT / "pilot/transfer/p6/p6a1"), str(WT / "pilot/transfer/p6/p6b1"), str(WT / "pilot/transfer/icme_r13a")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import r13b_common as c  # noqa: E402

OUT_DIR = HERE / "results"
ARMS = ("A", "H", "C", "R100")
REPS_CORE = ("C1", "C2", "F1", "F2")


def task3_universe_and_draw_stability() -> dict[str, Any]:
    cfg = c.load_cfg()
    roles, alloc = c.load_roles_and_allocations()
    r68 = roles["ds003768"]
    ev68 = sorted(r68["untouched_eval_ids"])
    t270 = c.load_targets_support("ds003768", r68, "B270", pathlib.Path(__file__).name)
    grid_ext = cfg["readouts"]["alpha_grid_extended"]

    out: dict[str, Any] = {}
    for budget in ("B270", "B180"):
        B_int = 270 if budget == "B270" else 180
        if budget == "B180":
            targets = {}
            for p in sorted(r68["train_core_ids"] + ev68):
                pi, si = list(r68["support_indices_B270"][p]), list(r68["support_indices_B180"][p])
                targets[p] = t270[p][[pi.index(x) for x in si]].copy()
        else:
            targets = t270
        feats = {rep: c.load_features_for_rep("ds003768", r68, rep, budget) for rep in ("F1", "C1")}
        universes = alloc["ds003768"][budget]["universes"]
        # Store per-universe and per-draw D values (10 universes, 12 draws each = 120 total)
        u_D = np.zeros((10, 12), dtype=np.float64)
        u_IA = np.zeros((10, 12), dtype=np.float64)
        u_IC = np.zeros((10, 12), dtype=np.float64)
        d_all = np.zeros((10, 12), dtype=np.float64)
        for ui, univ in enumerate(universes):
            rv = np.concatenate([targets[p] for p in sorted(univ["point_to_participant"].values())], axis=0).var(axis=0, ddof=0)
            for di, draw in enumerate(univ["draws"]):
                g_map = {}
                for rep in ("F1", "C1"):
                    evX = {p: feats[rep][p] for p in ev68}
                    evY = {p: targets[p] for p in ev68}
                    nm_by = {}
                    for n_arm in ("N3", "N9"):
                        spec = draw["arms"][n_arm]
                        segs = {sl: {"alias": r68["alias_by_pid"][pid], "x": feats[rep][pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])],
                                     "y": targets[pid][int(si["offset_in_support"]):int(si["offset_in_support"])+int(si["length"])], "length": int(si["length"])}
                                for sl, (pid, si) in enumerate(sorted(spec["segments"].items()))}
                        res, _ = c.fit_and_eval_alloc_core(segs, spec["inner_folds"], B_int, evX, evY, ev68, rv, grid_ext, arms=("A", "C"))
                        nm_by[n_arm] = {arm: np.array([res[arm][p]["nmse"] for p in ev68]) for arm in ("A", "C")}
                    for arm in ("A", "C"):
                        g_map[(rep, arm)] = nm_by["N3"][arm] - nm_by["N9"][arm]
                ia = g_map[("F1", "A")] - g_map[("C1", "A")]
                ic = g_map[("F1", "C")] - g_map[("C1", "C")]
                dv = ia - ic
                u_IA[ui] += ia / 12.0
                u_IC[ui] += ic / 12.0
                u_D[ui] += dv / 12.0
                d_all[ui, di] = float(np.mean(dv))
        u_means = u_D.mean(axis=1)
        u_ia_m = u_IA.mean(axis=1)
        u_ic_m = u_IC.mean(axis=1)
        out[budget] = {
            "note": "Overlapping 9-participant LOO universes and 12 draws are dependent stability diagnostics, NOT independent replications.",
            "n_universes": 10,
            "n_draws_total": 120,
            "per_universe_D_mean": [round(float(x), 6) for x in u_means],
            "per_universe_IA_mean": [round(float(x), 6) for x in u_ia_m],
            "per_universe_IC_mean": [round(float(x), 6) for x in u_ic_m],
            "universe_D_min": float(np.min(u_means)),
            "universe_D_max": float(np.max(u_means)),
            "universe_D_sd": float(np.std(u_means, ddof=1)),
            "universe_D_positive_count": int(np.sum(u_means > 0)),
            "universe_D_negative_count": int(np.sum(u_means < 0)),
            "draw_D_mean": float(np.mean(d_all)),
            "draw_D_sd": float(np.std(d_all, ddof=1)),
            "draw_D_min": float(np.min(d_all)),
            "draw_D_max": float(np.max(d_all)),
            "draw_D_positive_of_120": int(np.sum(d_all > 0)),
            "draw_D_negative_of_120": int(np.sum(d_all < 0)),
        }
    return out


def task4_acquisition_consequences() -> dict[str, Any]:
    """Readout-specific G, sign disagreements, rankings, cross-protocol regret, thresholds."""
    thresholds = (0.0005, 0.001, 0.002, 0.005)
    out: dict[str, Any] = {"indifference_thresholds": list(thresholds), "datasets": {}}
    configs = [
        ("ds003768", "B270", 2, "N3_minus_N9"),
        ("ds003768", "B180", 2, "N3_minus_N9"),
        ("ds002725", "B360", 1, "N3_minus_N6"),
        ("ds002725", "B180", 1, "N3_minus_N6"),
    ]
    for ds, budget, hi_idx, g_label in configs:
        ck_base = c.PRIV_R13B / ds / "checkpoints" / budget / "orig"
        # Load part_metrics for C1, C2, F1, F2, R1_mean, R2_mean
        pm_map: dict[str, np.ndarray] = {}
        for rep in REPS_CORE:
            with np.load(ck_base / f"{rep}.npz") as z:
                pm_map[rep] = z["part_metrics"][:, :4, :, 0]  # (n_arms, 4[A/H/C/R100], n_eval) nmse
        for arch in ("R1", "R2"):
            mats = []
            for s in (11, 23, 47, 89, 137):
                with np.load(ck_base / f"{arch}_seed{s}.npz") as z:
                    mats.append(z["part_metrics"][:, :4, :, 0])
            pm_map[f"{arch}_mean"] = np.mean(mats, axis=0)

        rep_names = list(pm_map.keys())
        g_summary: dict[str, Any] = {}
        regret_table: dict[str, Any] = {}
        rankings: dict[str, list[str]] = {}
        sign_disagree: list[dict[str, Any]] = []
        thresh_sens: dict[str, dict[str, dict[str, int]]] = {str(th): {} for th in thresholds}

        for ai, arm in enumerate(ARMS):
            g_summary[arm] = {}
            mean_nmse_best = {}
            for r in rep_names:
                gv = pm_map[r][0, ai] - pm_map[r][hi_idx, ai]
                gm = float(np.mean(gv))
                se = float(np.std(gv, ddof=1) / math.sqrt(len(gv)))
                tr = stats.ttest_1samp(gv, 0.0)
                pref = "N3" if gm < 0 else ("N_high" if gm > 0 else "tie")
                g_summary[arm][r] = {
                    "G_mean": gm, "G_se": se, "t_p": float(tr.pvalue),
                    "nmse_N3": float(np.mean(pm_map[r][0, ai])),
                    "nmse_N_high": float(np.mean(pm_map[r][hi_idx, ai])),
                    "preferred_arm": pref,
                }
                mean_nmse_best[r] = float(np.mean(pm_map[r][0, ai]))
            rankings[arm] = sorted(rep_names, key=lambda r: g_summary[arm][r]["G_mean"])

        # Cross-protocol regret: pick best arm under readout X, evaluate mean NMSE loss under readout Y
        for r in rep_names:
            regret_table[r] = {}
            for ax_i, ax in enumerate(ARMS):
                pick_hi = g_summary[ax][r]["G_mean"] > 0  # True if X chooses N_high
                for ay_i, ay in enumerate(ARMS):
                    n3_y = g_summary[ay][r]["nmse_N3"]
                    nh_y = g_summary[ay][r]["nmse_N_high"]
                    chosen = nh_y if pick_hi else n3_y
                    oracle = min(n3_y, nh_y)
                    regret_table[r][f"pick_{ax}_eval_{ay}"] = float(chosen - oracle)

            # Pairwise sign disagreements across readouts
            for ax, ay in itertools.combinations(ARMS, 2):
                gx, gy = g_summary[ax][r]["G_mean"], g_summary[ay][r]["G_mean"]
                if (gx < 0 < gy) or (gy < 0 < gx):
                    sign_disagree.append({"rep": r, "readout_x": ax, "readout_y": ay, "G_x": gx, "G_y": gy})

        # Indifference-threshold sensitivity: count how many reps prefer N3 / indifferent / N_high
        for th in thresholds:
            for arm in ARMS:
                n3_c = ind_c = nh_c = 0
                for r in rep_names:
                    gm = g_summary[arm][r]["G_mean"]
                    if gm < -th:
                        n3_c += 1
                    elif gm > th:
                        nh_c += 1
                    else:
                        ind_c += 1
                thresh_sens[str(th)][arm] = {"prefer_N3": n3_c, "indifferent": ind_c, "prefer_N_high": nh_c}

        out["datasets"][f"{ds}_{budget}"] = {
            "gain_definition": g_label,
            "representation_G": g_summary,
            "rankings_by_G_most_N3_favoring_first": rankings,
            "sign_disagreements": sign_disagree,
            "cross_protocol_regret_nmse": regret_table,
            "indifference_threshold_counts": thresh_sens,
        }
    return out


def main() -> None:
    t0 = time.time()
    print("[Task 3b] Computing ds003768 per-universe & per-draw stability...", flush=True)
    stab = task3_universe_and_draw_stability()
    c.write_json(OUT_DIR / "r13c_task3_universe_draw_stability.json", {"schema": "icme-r13c-task3-universe-draw-stability-v1", "created_utc": c.utc(), "ds003768": stab})

    print("[Task 4] Computing practical acquisition consequences (A/H/C/R100)...", flush=True)
    acq = task4_acquisition_consequences()
    acq["schema"] = "icme-r13c-task4-acquisition-consequences-v1"
    acq["created_utc"] = c.utc()
    c.write_json(OUT_DIR / "r13c_task4_acquisition_consequences.json", acq)
    print(f"TASK3B_AND_TASK4_DONE wall_s={round(time.time()-t0, 2)}", flush=True)


if __name__ == "__main__":
    main()

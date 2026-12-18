"""Aggregate P3 private fit units into public-safe decomposition results."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

P3_DIR = Path(__file__).resolve().parent
if str(P3_DIR) not in sys.path:
    sys.path.insert(0, str(P3_DIR))

from p3_common import (
    P1_DIR,
    P2_DIR,
    P3_DIR as P3_COMMON_DIR,
    PRIVATE,
    json_read,
    write_json,
)
from p3_config import (
    ALLOCATIONS,
    ALPHAS_NORMALIZED,
    ARM_A,
    ARM_B,
    ARM_C,
    ARM_CF,
    ARMS,
    BUDGETS,
    COMPLEXITY_FRACTIONS,
    FAMILIES,
    FIXED_ALPHA_NORMALIZED,
    FIXED_COMPLEXITY_FRACTION,
    FRAMES_BY_BUDGET_N,
    N_PARTICIPANTS,
    P3_DRAWS,
    PLACEMENTS,
    PRACTICAL_SCREEN_ABS_INTERACTION,
    PRACTICAL_SCREEN_MIN_PARTICIPANTS,
    PRIMARY_BUDGET,
    PRIMARY_FAMILIES,
    SCHEMA,
    SUPPORTING_BUDGET,
)
from p3_sampling import build_unit_table

RESULTS_DIR = PRIVATE / "results_private"
METRICS = (
    "normalized_mse",
    "budget_local_normalized_mse",
    "mse",
    "pearson_r",
    "prediction_variance",
    "bias",
    "r2_evaluation_mean",
    "r2_training_mean",
    "residual_variance",
)
METRIC_KEYS = {
    "normalized_mse": "primary_common_nmse",
    "budget_local_normalized_mse": "primary_budget_local_nmse",
    "mse": "raw_mse",
    "pearson_r": "pearson_r",
    "prediction_variance": "prediction_variance",
    "bias": "bias",
    "r2_evaluation_mean": "r2_evaluation_mean",
    "r2_training_mean": "r2_training_mean",
    "residual_variance": "residual_variance",
}


def _load_units() -> list[dict[str, Any]]:
    units = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        result = json_read(path)
        if result.get("schema") != "p3-private-unit-result-v1":
            raise ValueError(f"unexpected private result schema: {path.name}")
        units.append(result)
    if not units:
        raise ValueError("no P3 private results found")
    return units


def _build_index(units: Sequence[Mapping[str, Any]]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    index: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for result in units:
        fi = int(result["fold"])
        budget = int(result["budget"])
        n = int(result["n_participants"])
        family = str(result["family"])
        for arm, armrow in result["arms"].items():
            person_vals: dict[str, dict[str, list[float]]] = defaultdict(
                lambda: defaultdict(list)
            )
            for sid, scan_row in armrow["per_scan"].items():
                person = scan_row["participant"]
                for metric in METRICS:
                    if metric == "budget_local_normalized_mse":
                        value = float(scan_row["budget_local"]["normalized_mse"])
                    else:
                        value = float(scan_row["common"][metric])
                    person_vals[person][metric].append(value)
            pv = {
                p: {m: float(np.mean(vals)) for m, vals in mm.items()}
                for p, mm in person_vals.items()
            }
            selection = armrow.get("selection", {})
            fraction = selection.get("selected_complexity_fraction")
            if fraction is None:
                fraction = selection.get("fixed_complexity_fraction")
            meta = {
                "alpha_normalized": float(armrow["alpha_normalized"]),
                "alpha_actual": float(armrow["alpha_actual"]),
                "effective_df": float(armrow["effective_df"]),
                "effective_df_fraction": float(armrow["effective_df_fraction"]),
                "target_df": armrow.get("target_df"),
                "complexity_fraction": (
                    None if fraction is None else float(fraction)
                ),
                "selected_alpha_normalized": selection.get("selected_alpha_normalized"),
                "selection_mode": selection.get("selection_mode"),
            }
            for spec in result["labels"]:
                key = (
                    budget, spec["placement"], spec["allocation_policy"],
                    arm, n, family,
                )
                index[key].append({
                    "unit_id": result["unit_id"],
                    "label_id": spec["label_id"],
                    "fold": fi,
                    "draw": int(spec["draw"]),
                    "person_values": pv,
                    "arm_meta": meta,
                })
    return dict(index)


def _summary(values: Mapping[str, float], anonymize: bool = True) -> dict[str, Any]:
    people = sorted(values)
    array = np.asarray([values[p] for p in people], dtype=np.float64)
    out = {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
        "negative_count": int(np.sum(array < 0)),
        "positive_count": int(np.sum(array > 0)),
    }
    if anonymize:
        out["values_anonymized_sorted"] = [float(x) for x in sorted(array.tolist())]
    else:
        out["values_by_participant"] = {p: float(values[p]) for p in people}
    return out


def _person_values(rows: Sequence[Mapping[str, Any]], metric: str,
                   expected_count: int | None = 12) -> dict[str, float]:
    by_person: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for person, values in row["person_values"].items():
            by_person[person].append(float(values[metric]))
    if expected_count is not None and len(by_person) != expected_count:
        raise ValueError(
            f"expected {expected_count} participants, got {len(by_person)}"
        )
    return {p: float(np.mean(vals)) for p, vals in by_person.items()}


def _interaction_values(index: Mapping[tuple[Any, ...], list[dict[str, Any]]],
                        budget: int, placement: str, allocation: str,
                        arm: str) -> dict[str, float]:
    keys = {
        "a9": (budget, placement, allocation, arm, 9, "band_power"),
        "b9": (budget, placement, allocation, arm, 9, "pretrained_cbramod"),
        "a3": (budget, placement, allocation, arm, 3, "band_power"),
        "b3": (budget, placement, allocation, arm, 3, "pretrained_cbramod"),
    }
    vals = {
        name: _person_values(index[key], "normalized_mse")
        for name, key in keys.items()
    }
    people = sorted(set(vals["a9"]) & set(vals["b9"]) & set(vals["a3"]) & set(vals["b3"]))
    if len(people) != 12:
        raise ValueError("interaction participant coverage mismatch")
    return {
        p: (vals["a9"][p] - vals["b9"][p]) - (vals["a3"][p] - vals["b3"][p])
        for p in people
    }


def _interaction(index: Mapping[tuple[Any, ...], list[dict[str, Any]]],
                 budget: int, placement: str, allocation: str, arm: str,
                 anonymize: bool = True) -> dict[str, Any]:
    values = _interaction_values(index, budget, placement, allocation, arm)
    summary = _summary(values, anonymize=anonymize)
    summary["direction"] = "negative" if summary["mean"] < 0 else "positive"
    summary["directionally_consistent_count"] = (
        summary["negative_count"] if summary["mean"] < 0 else summary["positive_count"]
    )
    per_draw = {}
    for draw in range(P3_DRAWS):
        parts = {}
        for label, n, family in (
            ("a9", 9, "band_power"), ("b9", 9, "pretrained_cbramod"),
            ("a3", 3, "band_power"), ("b3", 3, "pretrained_cbramod"),
        ):
            key = (budget, placement, allocation, arm, n, family)
            rows = [r for r in index[key] if r["draw"] == draw]
            parts[label] = _person_values(rows, "normalized_mse")
        people = sorted(parts["a9"])
        per_draw[str(draw)] = float(np.mean([
            (parts["a9"][p] - parts["b9"][p]) - (parts["a3"][p] - parts["b3"][p])
            for p in people
        ]))
    per_fold = {}
    for fold in range(4):
        parts = {}
        for label, n, family in (
            ("a9", 9, "band_power"), ("b9", 9, "pretrained_cbramod"),
            ("a3", 3, "band_power"), ("b3", 3, "pretrained_cbramod"),
        ):
            key = (budget, placement, allocation, arm, n, family)
            rows = [r for r in index[key] if r["fold"] == fold]
            parts[label] = _person_values(rows, "normalized_mse", expected_count=None)
        people = sorted(parts["a9"])
        if set(parts["a9"]) != set(parts["b9"]) or set(parts["a9"]) != set(parts["a3"]) or set(parts["a9"]) != set(parts["b3"]):
            raise ValueError("per-fold interaction participant sets differ")
        per_fold[str(fold)] = float(np.mean([
            (parts["a9"][p] - parts["b9"][p]) - (parts["a3"][p] - parts["b3"][p])
            for p in people
        ]))
    loo_values = np.asarray([
        float(np.mean([values[q] for q in sorted(values) if q != person]))
        for person in sorted(values)
    ])
    return {
        "formula": (
            "[NMSE_band_power(N=9)-NMSE_pretrained_cbramod(N=9)] - "
            "[NMSE_band_power(N=3)-NMSE_pretrained_cbramod(N=3)]"
        ),
        "interaction": float(summary["mean"]),
        "abs_interaction": float(abs(summary["mean"])),
        "participant_level": summary,
        "per_draw_interaction": per_draw,
        "per_fold_interaction": per_fold,
        "leave_one_participant_out_mean": {
            "min": float(loo_values.min()),
            "max": float(loo_values.max()),
            "range": float(loo_values.max() - loo_values.min()),
        },
    }


def _screen(interaction: Mapping[str, Any]) -> dict[str, Any]:
    value = float(interaction["interaction"])
    consistent = int(interaction["participant_level"]["directionally_consistent_count"])
    return {
        "descriptive_only": True,
        "negative_interaction": value < 0,
        "abs_interaction_min": PRACTICAL_SCREEN_ABS_INTERACTION,
        "abs_interaction": abs(value),
        "abs_interaction_pass": abs(value) >= PRACTICAL_SCREEN_ABS_INTERACTION,
        "min_directionally_consistent_participants": PRACTICAL_SCREEN_MIN_PARTICIPANTS,
        "directionally_consistent_participants": consistent,
        "direction_pass": consistent >= PRACTICAL_SCREEN_MIN_PARTICIPANTS,
        "pass": bool(
            value < 0
            and abs(value) >= PRACTICAL_SCREEN_ABS_INTERACTION
            and consistent >= PRACTICAL_SCREEN_MIN_PARTICIPANTS
        ),
        "note": "Historical practical screen reported descriptively; no P3 arm is promoted.",
    }


def _condition(index: Mapping[tuple[Any, ...], list[dict[str, Any]]],
               budget: int, placement: str, allocation: str, arm: str,
               n: int, family: str, anonymize: bool = True) -> dict[str, Any]:
    key = (budget, placement, allocation, arm, n, family)
    rows = index[key]
    out: dict[str, Any] = {
        "budget": budget,
        "placement": placement,
        "allocation_policy": allocation,
        "arm": arm,
        "n_participants": n,
        "family": family,
        "frames_per_participant": FRAMES_BY_BUDGET_N[budget][n],
        "label_count": len(rows),
    }
    for metric in METRICS:
        values = _person_values(rows, metric)
        out[METRIC_KEYS[metric]] = _summary(values, anonymize=anonymize)
    draw_values = {}
    for draw in range(P3_DRAWS):
        subset = [r for r in rows if r["draw"] == draw]
        pv = _person_values(subset, "normalized_mse")
        draw_values[str(draw)] = float(np.mean(list(pv.values())))
    out["per_draw_primary_common_nmse"] = draw_values
    out["std_over_draws"] = float(np.std(list(draw_values.values())))
    return out


def _absolute_n_values(index: Mapping[tuple[Any, ...], list[dict[str, Any]]],
                       budget: int, placement: str, allocation: str, arm: str,
                       family: str) -> dict[str, float]:
    k3 = (budget, placement, allocation, arm, 3, family)
    k9 = (budget, placement, allocation, arm, 9, family)
    p3 = _person_values(index[k3], "normalized_mse")
    p9 = _person_values(index[k9], "normalized_mse")
    return {p: float(p3[p] - p9[p]) for p in sorted(set(p3) & set(p9))}


def _arm_metadata_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    alphas = [float(r["arm_meta"]["alpha_normalized"]) for r in rows]
    dfs = [float(r["arm_meta"]["effective_df"]) for r in rows]
    fracs = [float(r["arm_meta"]["effective_df_fraction"]) for r in rows]
    alpha_counts = Counter(f"{a:g}" for a in alphas)
    fractions = [
        float(r["arm_meta"]["complexity_fraction"]) for r in rows
        if r["arm_meta"]["complexity_fraction"] is not None
    ]
    out = {
        "alpha_normalized": {
            "count": len(alphas),
            "mean": float(np.mean(alphas)),
            "median": float(np.median(alphas)),
            "min": float(np.min(alphas)),
            "max": float(np.max(alphas)),
            "counts": dict(sorted(alpha_counts.items(), key=lambda kv: float(kv[0]))),
            "upper_boundary_count": int(sum(1 for a in alphas if a == float(ALPHAS_NORMALIZED[-1]))),
            "lower_boundary_count": int(sum(1 for a in alphas if a == float(ALPHAS_NORMALIZED[0]))),
        },
        "effective_df": {
            "mean": float(np.mean(dfs)),
            "median": float(np.median(dfs)),
            "min": float(np.min(dfs)),
            "max": float(np.max(dfs)),
        },
        "effective_df_fraction": {
            "mean": float(np.mean(fracs)),
            "median": float(np.median(fracs)),
            "min": float(np.min(fracs)),
            "max": float(np.max(fracs)),
        },
    }
    if fractions:
        counts = Counter(f"{f:g}" for f in fractions)
        out["complexity_fraction"] = {
            "count": len(fractions),
            "mean": float(np.mean(fractions)),
            "min": float(np.min(fractions)),
            "max": float(np.max(fractions)),
            "counts": dict(sorted(counts.items(), key=lambda kv: float(kv[0]))),
        }
    return out


def _diagnostics(units: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    alpha_counts = Counter()
    alpha_boundary_lower = 0
    alpha_boundary_upper = 0
    alpha_gaps = []
    alpha_ranges = []
    alpha_agreement = []
    rho_counts = Counter()
    rho_boundary_lower = 0
    rho_boundary_upper = 0
    rho_gaps = []
    rho_ranges = []
    rho_agreement = []
    df_target_errors = []
    df_achieved_by_arm: dict[str, list[float]] = defaultdict(list)
    df_fraction_by_group: dict[str, list[float]] = defaultdict(list)
    alpha_by_group: dict[str, Counter] = defaultdict(Counter)
    rho_by_group: dict[str, Counter] = defaultdict(Counter)
    for result in units:
        budget = int(result["budget"])
        n = int(result["n_participants"])
        family = result["family"]
        group = f"B{budget}_N{n}_{family}"
        sel_a = result["arms"][ARM_A]["selection"]
        alpha = float(sel_a["selected_alpha_normalized"])
        alpha_counts[f"{alpha:g}"] += 1
        alpha_by_group[group][f"{alpha:g}"] += 1
        if alpha == float(ALPHAS_NORMALIZED[0]):
            alpha_boundary_lower += 1
        if alpha == float(ALPHAS_NORMALIZED[-1]):
            alpha_boundary_upper += 1
        curve = {float(k): float(v) for k, v in sel_a["alpha_curve_by_string"].items()}
        ordered = sorted(curve.items(), key=lambda kv: (kv[1], kv[0]))
        alpha_gaps.append(float(ordered[1][1] - ordered[0][1]))
        alpha_ranges.append(float(max(curve.values()) - min(curve.values())))
        fold_best = []
        for fold in result["inner_folds"]:
            scores = {float(k): float(v) for k, v in fold["alpha_curve_by_string"].items()}
            fold_best.append(min(scores.items(), key=lambda kv: (kv[1], kv[0]))[0])
        alpha_agreement.append(float(sum(1 for a in fold_best if a == alpha) / 3.0))
        sel_c = result["arms"][ARM_C]["selection"]
        rho = float(sel_c["selected_complexity_fraction"])
        rho_counts[f"{rho:g}"] += 1
        rho_by_group[group][f"{rho:g}"] += 1
        if rho == float(COMPLEXITY_FRACTIONS[0]):
            rho_boundary_lower += 1
        if rho == float(COMPLEXITY_FRACTIONS[-1]):
            rho_boundary_upper += 1
        ccurve = {float(k): float(v) for k, v in sel_c["complexity_curve_by_string"].items()}
        corder = sorted(ccurve.items(), key=lambda kv: (kv[1], kv[0]))
        rho_gaps.append(float(corder[1][1] - corder[0][1]))
        rho_ranges.append(float(max(ccurve.values()) - min(ccurve.values())))
        fold_best_c = []
        for fold in result["inner_folds"]:
            scores = {float(k): float(v) for k, v in fold["complexity_curve_by_string"].items()}
            fold_best_c.append(min(scores.items(), key=lambda kv: (kv[1], kv[0]))[0])
        rho_agreement.append(float(sum(1 for r in fold_best_c if r == rho) / 3.0))
        for arm in ARMS:
            armrow = result["arms"][arm]
            df_achieved_by_arm[arm].append(float(armrow["effective_df"]))
            df_fraction_by_group[f"{arm}|{group}"].append(
                float(armrow["effective_df_fraction"])
            )
            if arm in (ARM_C, ARM_CF):
                target = float(armrow["target_df"])
                df_target_errors.append(
                    abs(float(armrow["effective_df"]) - target) / target
                )
    return {
        "unit_count": len(units),
        "selected_alpha": {
            "counts": dict(sorted(alpha_counts.items(), key=lambda kv: float(kv[0]))),
            "boundary_lower_count": int(alpha_boundary_lower),
            "boundary_upper_count": int(alpha_boundary_upper),
            "upper_boundary_alpha": float(ALPHAS_NORMALIZED[-1]),
            "best_second_best_gap": {
                "mean": float(np.mean(alpha_gaps)),
                "median": float(np.median(alpha_gaps)),
                "min": float(np.min(alpha_gaps)),
                "max": float(np.max(alpha_gaps)),
            },
            "curve_range": {
                "mean": float(np.mean(alpha_ranges)),
                "median": float(np.median(alpha_ranges)),
                "min": float(np.min(alpha_ranges)),
                "max": float(np.max(alpha_ranges)),
            },
            "inner_fold_best_agrees_fraction_mean": float(np.mean(alpha_agreement)),
            "by_group_counts": {
                k: dict(sorted(v.items(), key=lambda kv: float(kv[0])))
                for k, v in sorted(alpha_by_group.items())
            },
        },
        "selected_complexity": {
            "counts": dict(sorted(rho_counts.items(), key=lambda kv: float(kv[0]))),
            "boundary_lower_count": int(rho_boundary_lower),
            "boundary_upper_count": int(rho_boundary_upper),
            "grid": list(COMPLEXITY_FRACTIONS),
            "best_second_best_gap": {
                "mean": float(np.mean(rho_gaps)),
                "median": float(np.median(rho_gaps)),
                "min": float(np.min(rho_gaps)),
                "max": float(np.max(rho_gaps)),
            },
            "curve_range": {
                "mean": float(np.mean(rho_ranges)),
                "median": float(np.median(rho_ranges)),
                "min": float(np.min(rho_ranges)),
                "max": float(np.max(rho_ranges)),
            },
            "inner_fold_best_agrees_fraction_mean": float(np.mean(rho_agreement)),
            "by_group_counts": {
                k: dict(sorted(v.items(), key=lambda kv: float(kv[0])))
                for k, v in sorted(rho_by_group.items())
            },
        },
        "effective_df_achieved": {
            "by_arm": {
                arm: {
                    "mean": float(np.mean(vals)),
                    "median": float(np.median(vals)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                }
                for arm, vals in df_achieved_by_arm.items()
            },
            "fraction_by_arm_group": {
                key: {
                    "mean": float(np.mean(vals)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                }
                for key, vals in sorted(df_fraction_by_group.items())
            },
            "complexity_target_rel_error_max": (
                float(max(df_target_errors)) if df_target_errors else 0.0
            ),
        },
    }


def _historical_anchors() -> dict[str, Any]:
    p1 = json_read(P1_DIR / "P1_RESULTS.json")
    p2 = json_read(P2_DIR / "P2_RESULTS.json")
    inter = p1["primary_analysis"]["interactions"]
    out = {
        "p1_lopo_selected_alpha": {
            "B1440": float(inter["B1440"]["interaction"]),
            "B720": float(inter["B720"]["interaction"]),
        },
        "p2b_threefold_selected_alpha": {},
        "p2b_fixed_alpha": [],
        "p2c_full_support_balanced_sampling": {},
        "note": (
            "Verified P1/P2 values retained as historical descriptive anchors. "
            "P2-C has the repeated-triple sampling limitation audited in P3_AUDIT.json."
        ),
    }
    for budget in BUDGETS:
        key = f"B{budget}"
        b = p2["p2b"]["interactions"][key]
        c = p2["p2c"]["interactions"][key]
        out["p2b_threefold_selected_alpha"][key] = {
            "interaction": float(b["interaction"]),
            "participant_negative_count": int(b["participant_level"]["negative_count"]),
        }
        out["p2c_full_support_balanced_sampling"][key] = {
            "interaction": float(c["interaction"]),
            "participant_negative_count": int(c["participant_level"]["negative_count"]),
        }
    for row in p2["p2b_fixed_alpha"]["interactions"]:
        out["p2b_fixed_alpha"].append({
            "budget": int(row["budget"]),
            "alpha": float(row["alpha"]),
            "interaction": float(row["interaction"]),
            "participant_negative_count": int(
                row["participant_level"]["negative_count"]
            ),
        })
    return out


def _aggregate(units: Sequence[Mapping[str, Any]], anonymize: bool = True) -> dict[str, Any]:
    index = _build_index(units)
    cells: dict[str, Any] = {}
    screens: dict[str, Any] = {}
    interactions: dict[tuple[int, str, str, str], dict[str, float]] = {}
    for budget in BUDGETS:
        for placement in PLACEMENTS:
            for allocation in ALLOCATIONS:
                for arm in ARMS:
                    text = f"B{budget}_{placement}_{allocation}_{arm}"
                    inter = _interaction(
                        index, budget, placement, allocation, arm,
                        anonymize=anonymize,
                    )
                    cell = {
                        "budget": budget,
                        "placement": placement,
                        "allocation_policy": allocation,
                        "arm": arm,
                        "conditions": {},
                        "interaction": inter,
                        "screen_descriptive": _screen(inter),
                        "absolute_N_improvement": {},
                        "arm_metadata_overall": _arm_metadata_summary(
                            [
                                row
                                for (b, p, a, ar, n, f), rows in index.items()
                                if b == budget and p == placement and a == allocation
                                and ar == arm
                                for row in rows
                            ]
                        ),
                    }
                    for n in N_PARTICIPANTS:
                        for family in FAMILIES:
                            cell["conditions"][f"N{n}_{family}"] = _condition(
                                index, budget, placement, allocation, arm,
                                n, family, anonymize=anonymize,
                            )
                    for family in FAMILIES:
                        values = _absolute_n_values(
                            index, budget, placement, allocation, arm, family
                        )
                        summary = _summary(values, anonymize=anonymize)
                        summary["meaning"] = (
                            "NMSE(N=3) - NMSE(N=9); positive means N=9 has lower NMSE"
                        )
                        cell["absolute_N_improvement"][family] = summary
                    cells[text] = cell
                    screens[text] = cell["screen_descriptive"]
                    interactions[(budget, placement, allocation, arm)] = (
                        _interaction_values(index, budget, placement, allocation, arm)
                    )
    decomposition: dict[str, Any] = {
        "placement_effect_on_I": {},
        "allocation_effect_on_I": {},
        "placement_x_allocation_interaction_on_I": {},
        "readout_complexity": {},
        "selected_vs_fixed_alpha": {},
    }
    for budget in BUDGETS:
        for arm in ARMS:
            for allocation in ALLOCATIONS:
                a = interactions[(budget, "fullsup", allocation, arm)]
                b = interactions[(budget, "anchor", allocation, arm)]
                diff = {p: a[p] - b[p] for p in sorted(set(a) & set(b))}
                decomposition["placement_effect_on_I"][
                    f"B{budget}_{arm}_{allocation}"
                ] = _summary(diff, anonymize=anonymize)
            for placement in PLACEMENTS:
                a = interactions[(budget, placement, "bibd", arm)]
                b = interactions[(budget, placement, "random", arm)]
                diff = {p: a[p] - b[p] for p in sorted(set(a) & set(b))}
                decomposition["allocation_effect_on_I"][
                    f"B{budget}_{arm}_{placement}"
                ] = _summary(diff, anonymize=anonymize)
            a = interactions[(budget, "fullsup", "bibd", arm)]
            b = interactions[(budget, "anchor", "bibd", arm)]
            c = interactions[(budget, "fullsup", "random", arm)]
            d = interactions[(budget, "anchor", "random", arm)]
            diff = {
                p: (a[p] - b[p]) - (c[p] - d[p])
                for p in sorted(set(a) & set(b) & set(c) & set(d))
            }
            decomposition["placement_x_allocation_interaction_on_I"][
                f"B{budget}_{arm}"
            ] = _summary(diff, anonymize=anonymize)
        for placement in PLACEMENTS:
            for allocation in ALLOCATIONS:
                vals = {
                    arm: interactions[(budget, placement, allocation, arm)]
                    for arm in ARMS
                }
                stratum = f"B{budget}_{placement}_{allocation}"
                decomposition["readout_complexity"][stratum] = {
                    arm: _summary(vals[arm], anonymize=anonymize)
                    for arm in ARMS
                }
                decomposition["selected_vs_fixed_alpha"][f"{budget}_{placement}_{allocation}"] = _summary(
                    {
                        p: vals[ARM_A][p] - vals[ARM_B][p]
                        for p in sorted(vals[ARM_A])
                    },
                    anonymize=anonymize,
                )
    # Complexity-matched interactions summary.
    decomposition["complexity_matched"] = {
        f"B{budget}_{placement}_{allocation}": _summary(
            interactions[(budget, placement, allocation, ARM_C)],
            anonymize=anonymize,
        )
        for budget in BUDGETS
        for placement in PLACEMENTS
        for allocation in ALLOCATIONS
    }
    return {
        "schema": SCHEMA,
        "cells": cells,
        "screens_descriptive": screens,
        "decomposition": decomposition,
        "diagnostics": _diagnostics(units),
        "historical_anchors": _historical_anchors(),
        "matrix_summary": {
            "unique_unit_count": len(units),
            "labeled_config_count": sum(len(u["labels"]) for u in units),
            "draws": P3_DRAWS,
            "families": list(PRIMARY_FAMILIES),
            "budgets": list(BUDGETS),
            "n_participants": list(N_PARTICIPANTS),
            "placements": list(PLACEMENTS),
            "allocation_policies": list(ALLOCATIONS),
            "arms": list(ARMS),
            "fixed_alpha_normalized": float(FIXED_ALPHA_NORMALIZED),
            "fixed_complexity_fraction": float(FIXED_COMPLEXITY_FRACTION),
            "complexity_fractions": list(COMPLEXITY_FRACTIONS),
            "primary_budget": PRIMARY_BUDGET,
            "supporting_budget": SUPPORTING_BUDGET,
        },
        "verification_note": {
            "participant_identifiers_removed": bool(anonymize),
            "private_predictions_not_public": True,
            "uncertainty_scope": (
                "overlapping outer fits and a shared discovery cohort; draws, "
                "segments and allocations are not independent subjects"
            ),
            "screen_status": (
                "Historical negative-I practical screen reported descriptively "
                "for each prespecified cell; no favorable arm is promoted."
            ),
        },
    }


def aggregate(anonymize: bool = True) -> dict[str, Any]:
    units = _load_units()
    return _aggregate(units, anonymize=anonymize)


def main() -> None:
    public = aggregate(anonymize=True)
    private = aggregate(anonymize=False)
    # Strip participant-level private mappings to keep the private aggregate
    # under the private namespace only; public output excludes all identifiers.
    write_json(P3_DIR / "P3_RESULTS.json", public, mode=0o644)
    write_json(
        PRIVATE / "analysis/p3_aggregate_private.json", private, mode=0o600
    )
    summary = {
        "cells": len(public["cells"]),
        "diagnostics_units": public["diagnostics"]["unit_count"],
        "screens_pass_count": sum(
            1 for s in public["screens_descriptive"].values() if s["pass"]
        ),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

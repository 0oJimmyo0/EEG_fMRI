"""Aggregate P2-B, P2-B fixed-alpha and P2-C private results."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from p2_common import P1_DIR, P1_PRIVATE, P2_DIR, PRIVATE, json_read, write_json
from p2_config import (
    BUDGETS,
    FAMILIES,
    FIXED_ALPHAS,
    N_PARTICIPANTS,
    P2C_DRAWS,
    PRACTICAL_SCREEN_ABS_INTERACTION,
    PRACTICAL_SCREEN_MIN_PARTICIPANTS,
    PRIMARY_BUDGET,
    SUPPORTING_BUDGET,
)

RESULTS_DIR = PRIVATE / "results_private"


def _load(suite: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        result = json_read(path)
        if result.get("suite") == suite:
            rows.append(result)
    return rows


def _person_values(record: Mapping[str, Any], metric: str) -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    for row in record["per_scan"].values():
        values[row["participant"]].append(float(row["common"][metric]))
    return {person: float(np.mean(vals)) for person, vals in values.items()}


def _condition_participants(records: Sequence[Mapping[str, Any]], budget: int,
                            n: int, family: str,
                            metric: str = "normalized_mse") -> dict[str, float]:
    by_person: dict[str, list[float]] = defaultdict(list)
    for record in records:
        if (int(record["budget"]) != budget or int(record["n_participants"]) != n
                or record["family"] != family):
            continue
        for person, value in _person_values(record, metric).items():
            by_person[person].append(value)
    if not by_person:
        raise ValueError("empty P2 condition")
    return {person: float(np.mean(vals)) for person, vals in by_person.items()}


def _summary(values: Mapping[str, float], anonymize: bool = True) -> dict[str, Any]:
    array = np.asarray([values[p] for p in sorted(values)], dtype=np.float64)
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
        out["values_by_participant"] = {p: float(v) for p, v in sorted(values.items())}
    return out


def _condition(records: Sequence[Mapping[str, Any]], budget: int, n: int,
               family: str, anonymize: bool = True) -> dict[str, Any]:
    metrics = (
        "normalized_mse", "mse", "pearson_r", "prediction_variance",
        "r2_evaluation_mean", "bias", "residual_variance",
    )
    out = {
        "budget": budget,
        "n_participants": n,
        "family": family,
        "frames_per_participant": None,
    }
    for record in records:
        if (int(record["budget"]) == budget and int(record["n_participants"]) == n
                and record["family"] == family):
            out["frames_per_participant"] = int(record["allocation"]["frames_per_participant"])
            break
    for metric in metrics:
        values = _condition_participants(records, budget, n, family, metric)
        key = {
            "normalized_mse": "primary_common_nmse",
            "mse": "raw_mse",
        }.get(metric, metric)
        out[key] = _summary(values, anonymize=anonymize)
    # Per-draw condition means for the primary endpoint.
    draw_values = {}
    for draw in sorted({int(r["draw"]) for r in records}):
        subset = [r for r in records if int(r["draw"]) == draw]
        vals = _condition_participants(subset, budget, n, family)
        draw_values[str(draw)] = float(np.mean(list(vals.values())))
    out["per_draw_primary_common_nmse"] = draw_values
    out["std_over_draws"] = float(np.std(list(draw_values.values())))
    return out


def _interaction(records: Sequence[Mapping[str, Any]], budget: int,
                 family_a: str, family_b: str,
                 metric: str = "normalized_mse",
                 anonymize: bool = True) -> dict[str, Any]:
    a9 = _condition_participants(records, budget, 9, family_a, metric)
    b9 = _condition_participants(records, budget, 9, family_b, metric)
    a3 = _condition_participants(records, budget, 3, family_a, metric)
    b3 = _condition_participants(records, budget, 3, family_b, metric)
    people = sorted(set(a9) & set(b9) & set(a3) & set(b3))
    values = {p: (a9[p] - b9[p]) - (a3[p] - b3[p]) for p in people}
    summary = _summary(values, anonymize=anonymize)
    summary["direction"] = "negative" if summary["mean"] < 0 else "positive"
    summary["directionally_consistent_count"] = (
        summary["negative_count"] if summary["mean"] < 0 else summary["positive_count"]
    )
    # Per-draw interaction: condition means over all folds/participants.
    per_draw = {}
    for draw in sorted({int(r["draw"]) for r in records}):
        subset = [r for r in records if int(r["draw"]) == draw]
        a9d = _condition_participants(subset, budget, 9, family_a, metric)
        b9d = _condition_participants(subset, budget, 9, family_b, metric)
        a3d = _condition_participants(subset, budget, 3, family_a, metric)
        b3d = _condition_participants(subset, budget, 3, family_b, metric)
        per_draw[str(draw)] = float(
            (np.mean(list(a9d.values())) - np.mean(list(b9d.values())))
            - (np.mean(list(a3d.values())) - np.mean(list(b3d.values())))
        )
    # Per-fold interaction over that fold's three held participants.
    per_fold = {}
    for fold in sorted({int(r["fold"]) for r in records}):
        subset = [r for r in records if int(r["fold"]) == fold]
        a9f = _condition_participants(subset, budget, 9, family_a, metric)
        b9f = _condition_participants(subset, budget, 9, family_b, metric)
        a3f = _condition_participants(subset, budget, 3, family_a, metric)
        b3f = _condition_participants(subset, budget, 3, family_b, metric)
        people_f = sorted(set(a9f) & set(b9f) & set(a3f) & set(b3f))
        vals = [(a9f[p] - b9f[p]) - (a3f[p] - b3f[p]) for p in people_f]
        per_fold[str(fold)] = float(np.mean(vals))
    # Descriptive leave-one-participant-out influence.
    loo = {}
    for person in people:
        rest = [values[p] for p in people if p != person]
        loo[person] = float(np.mean(rest))
    loo_values = np.asarray(list(loo.values()))
    return {
        "formula": f"[NMSE_{family_a}(N=9)-NMSE_{family_b}(N=9)] - "
                   f"[NMSE_{family_a}(N=3)-NMSE_{family_b}(N=3)]",
        "metric": metric,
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
        "negative_interaction": value < 0,
        "abs_interaction_min": PRACTICAL_SCREEN_ABS_INTERACTION,
        "abs_interaction": abs(value),
        "abs_interaction_pass": abs(value) >= PRACTICAL_SCREEN_ABS_INTERACTION,
        "min_directionally_consistent_participants": PRACTICAL_SCREEN_MIN_PARTICIPANTS,
        "directionally_consistent_participants": consistent,
        "direction_pass": consistent >= PRACTICAL_SCREEN_MIN_PARTICIPANTS,
        "pass": bool(
            value < 0 and abs(value) >= PRACTICAL_SCREEN_ABS_INTERACTION
            and consistent >= PRACTICAL_SCREEN_MIN_PARTICIPANTS
        ),
    }


def _alpha_audit(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    boundary = Counter()
    by_group = defaultdict(Counter)
    gaps = []
    ranges = []
    agreement = []
    for record in records:
        if record["selection"]["selection_mode"] == "fixed-normalized-alpha":
            continue
        alpha = float(record["selected_alpha_normalized"])
        counts[str(alpha)] += 1
        if alpha == 1e-7:
            boundary["lower"] += 1
        if alpha == 1000.0:
            boundary["upper"] += 1
        group = f"B{record['budget']}_N{record['n_participants']}_{record['family']}"
        by_group[group][str(alpha)] += 1
        curve = {float(k): float(v) for k, v in record["selection"]["alpha_curve_by_string"].items()}
        ordered = sorted(curve.items(), key=lambda kv: (kv[1], kv[0]))
        gaps.append(float(ordered[1][1] - ordered[0][1]))
        ranges.append(float(max(curve.values()) - min(curve.values())))
        fold_best = []
        for fold in record["selection"]["inner_folds"]:
            scores = {float(k): float(v) for k, v in fold["inner_val_normalized_mse"].items()}
            fold_best.append(min(scores.items(), key=lambda kv: (kv[1], kv[0]))[0])
        agreement.append(float(sum(1 for a in fold_best if a == alpha) / max(1, len(fold_best))))
    return {
        "selected_alpha_counts": dict(sorted(counts.items(), key=lambda x: float(x[0]))),
        "boundary_counts": dict(boundary),
        "by_group": {k: dict(v) for k, v in sorted(by_group.items())},
        "best_second_best_gap": {
            "mean": float(np.mean(gaps)), "median": float(np.median(gaps)),
            "min": float(np.min(gaps)), "max": float(np.max(gaps)),
        },
        "curve_range": {
            "mean": float(np.mean(ranges)), "median": float(np.median(ranges)),
            "min": float(np.min(ranges)), "max": float(np.max(ranges)),
        },
        "inner_fold_best_agrees_with_selected_mean_fraction": float(np.mean(agreement)),
        "selection_config_count": int(len(gaps)),
    }


def _suite_summary(records: Sequence[Mapping[str, Any]], anonymize: bool = True) -> dict[str, Any]:
    conditions = {}
    for budget in BUDGETS:
        for n in N_PARTICIPANTS:
            for family in FAMILIES:
                key = f"B{budget}_N{n}_{family}"
                conditions[key] = _condition(records, budget, n, family, anonymize=anonymize)
    interactions = {}
    secondary = {}
    for budget in BUDGETS:
        interactions[f"B{budget}"] = _interaction(
            records, budget, "band_power", "pretrained_cbramod", anonymize=anonymize
        )
        interactions[f"B{budget}"]["screen"] = _screen(interactions[f"B{budget}"])
        secondary[f"B{budget}_pretrained_vs_random_cbramod"] = _interaction(
            records, budget, "random_cbramod", "pretrained_cbramod", anonymize=anonymize
        )
        secondary[f"B{budget}_band_power_vs_labram"] = _interaction(
            records, budget, "band_power", "pretrained_labram", anonymize=anonymize
        )
        secondary[f"B{budget}_pretrained_cbramod_vs_labram"] = _interaction(
            records, budget, "pretrained_cbramod", "pretrained_labram", anonymize=anonymize
        )
    return {
        "conditions": conditions,
        "interactions": interactions,
        "secondary_interactions": secondary,
        "alpha_audit": _alpha_audit(records),
    }


def _fixed_alpha(records: Sequence[Mapping[str, Any]], anonymize: bool = True) -> dict[str, Any]:
    rows = []
    for budget in BUDGETS:
        for n in (3, 9):
            for family in ("band_power", "pretrained_cbramod"):
                for alpha in FIXED_ALPHAS:
                    subset = [r for r in records if int(r["budget"]) == budget
                              and int(r["n_participants"]) == n and r["family"] == family
                              and float(r["selected_alpha_normalized"]) == alpha]
                    if not subset:
                        continue
                    condition = _condition(subset, budget, n, family, anonymize=anonymize)
                    rows.append({
                        "budget": budget,
                        "n_participants": n,
                        "family": family,
                        "alpha": alpha,
                        "primary_common_nmse": condition["primary_common_nmse"],
                        "raw_mse": condition["raw_mse"],
                    })
    interactions = []
    for budget in BUDGETS:
        for alpha in FIXED_ALPHAS:
            subset = [r for r in records if int(r["budget"]) == budget
                      and float(r["selected_alpha_normalized"]) == alpha]
            inter = _interaction(
                subset, budget, "band_power", "pretrained_cbramod", anonymize=anonymize
            )
            interactions.append({
                "budget": budget, "alpha": alpha,
                "interaction": inter["interaction"],
                "abs_interaction": inter["abs_interaction"],
                "participant_level": inter["participant_level"],
                "per_draw_interaction": inter["per_draw_interaction"],
            })
    return {"rows": rows, "interactions": interactions}


def aggregate(anonymize: bool = True) -> dict[str, Any]:
    p2b = _suite_summary(_load("p2b"), anonymize=anonymize)
    p2c = _suite_summary(_load("p2c"), anonymize=anonymize)
    fixed = _fixed_alpha(_load("p2b_fixed"), anonymize=anonymize)
    p1_results = json_read(P1_DIR / "P1_RESULTS.json")
    comparison = {}
    for budget in BUDGETS:
        key = f"B{budget}"
        p1_inter = float(p1_results["primary_analysis"]["interactions"][key]["interaction"])
        p2b_inter = float(p2b["interactions"][key]["interaction"])
        comparison[key] = {
            "p1_lopo_interaction": p1_inter,
            "p2b_threefold_interaction": p2b_inter,
            "p2b_minus_p1": p2b_inter - p1_inter,
            "p1_condition_BP_N9": float(p1_results["conditions"][f"{key}_N9_band_power"]["primary_common_nmse"]),
            "p2b_condition_BP_N9": float(p2b["conditions"][f"{key}_N9_band_power"]["primary_common_nmse"]["mean"]),
            "p1_condition_PT_N9": float(p1_results["conditions"][f"{key}_N9_pretrained_cbramod"]["primary_common_nmse"]),
            "p2b_condition_PT_N9": float(p2b["conditions"][f"{key}_N9_pretrained_cbramod"]["primary_common_nmse"]["mean"]),
            "p1_condition_BP_N3": float(p1_results["conditions"][f"{key}_N3_band_power"]["primary_common_nmse"]),
            "p2b_condition_BP_N3": float(p2b["conditions"][f"{key}_N3_band_power"]["primary_common_nmse"]["mean"]),
            "p1_condition_PT_N3": float(p1_results["conditions"][f"{key}_N3_pretrained_cbramod"]["primary_common_nmse"]),
            "p2b_condition_PT_N3": float(p2b["conditions"][f"{key}_N3_pretrained_cbramod"]["primary_common_nmse"]["mean"]),
        }
    c_screen = {
        key: _screen(p2c["interactions"][key]) for key in ("B1440", "B720")
    }
    b_screen = {
        key: _screen(p2b["interactions"][key]) for key in ("B1440", "B720")
    }
    return {
        "schema": "p2-results-v1",
        "p2b": p2b,
        "p2b_fixed_alpha": fixed,
        "p2c": p2c,
        "p2b_vs_p1_lopo": comparison,
        "screens": {
            "p2b_threefold": b_screen,
            "p2c_balanced_sampling": c_screen,
            "primary_budget": PRIMARY_BUDGET,
            "supporting_budget": SUPPORTING_BUDGET,
            "note": "Descriptive pilot screen only; draws/windows are not independent subjects.",
        },
        "matrix_summary": {
            "p2b_configs": len(_load("p2b")),
            "p2b_fixed_alpha_configs": len(_load("p2b_fixed")),
            "p2c_configs": len(_load("p2c")),
            "p2c_draws": P2C_DRAWS,
            "families": list(FAMILIES),
            "budgets": list(BUDGETS),
            "n_participants": list(N_PARTICIPANTS),
        },
        "verification_note": {
            "participant_identifiers_removed": bool(anonymize),
            "private_predictions_not_public": True,
            "uncertainty_scope": "overlapping outer fits and shared discovery cohort; not independent-subject inference",
        },
    }


def main() -> None:
    public = aggregate(anonymize=True)
    private = aggregate(anonymize=False)
    write_json(P2_DIR / "P2_RESULTS.json", public, mode=0o644)
    write_json(PRIVATE / "analysis/p2_aggregate_private.json", private, mode=0o600)
    print(json.dumps(public["screens"], indent=2))


if __name__ == "__main__":
    main()

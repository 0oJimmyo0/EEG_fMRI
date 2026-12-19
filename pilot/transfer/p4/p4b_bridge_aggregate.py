"""Aggregate P4-B0 B360 bridge private unit results into public-safe JSON."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

P4_DIR = Path(__file__).resolve().parent
if str(P4_DIR) not in sys.path:
    sys.path.insert(0, str(P4_DIR))

from p4b_common import (
    BRIDGE_ARMS,
    BRIDGE_DRAWS,
    BRIDGE_FAMILIES,
    BRIDGE_PRIVATE,
    BRIDGE_RESULTS_SCHEMA,
    P3_DIR,
    json_read,
    write_json,
)

RESULTS_DIR = BRIDGE_PRIVATE / "results_private"
METRICS = (
    "normalized_mse", "mse", "pearson_r", "prediction_variance", "bias",
    "r2_evaluation_mean", "r2_training_mean", "residual_variance",
)
METRIC_KEYS = {"normalized_mse": "primary_common_nmse", "mse": "raw_mse",
               "pearson_r": "pearson_r", "prediction_variance": "prediction_variance",
               "bias": "bias", "r2_evaluation_mean": "r2_evaluation_mean",
               "r2_training_mean": "r2_training_mean",
               "residual_variance": "residual_variance"}


def _summary(values: Mapping[str, float], anonymize: bool = True) -> dict[str, Any]:
    people = sorted(values)
    arr = np.asarray([values[p] for p in people], dtype=np.float64)
    out = {
        "n": int(len(arr)), "mean": float(arr.mean()), "std": float(arr.std(ddof=0)),
        "median": float(np.median(arr)), "min": float(arr.min()), "max": float(arr.max()),
        "negative_count": int(np.sum(arr < 0)), "positive_count": int(np.sum(arr > 0)),
    }
    if anonymize:
        out["values_anonymized_sorted"] = [float(x) for x in sorted(arr.tolist())]
    else:
        out["values_by_participant"] = {p: float(values[p]) for p in people}
    return out


def _load_units() -> list[dict[str, Any]]:
    units = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        result = json_read(path)
        if result.get("schema") != "p4b-bridge-private-unit-result-v1":
            raise ValueError(f"unexpected unit result schema: {path.name}")
        units.append(result)
    if len(units) != 192:
        raise ValueError(f"expected 192 bridge results, got {len(units)}")
    return units


def _index(units: Sequence[Mapping[str, Any]], anonymize: bool) -> dict[str, Any]:
    # Collect per (arm,N,family,draw,participant) metric lists over held scans.
    val_lists: dict[tuple[str, int, str, int, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    unit_rows = []
    for result in units:
        fold = int(result["fold"])
        n = int(result["n_participants"])
        family = str(result["family"])
        for spec in result["labels"]:
            draw = int(spec["draw"])
        # each unit has one label spec (asserted in design)
        draws = {int(s["draw"]) for s in result["labels"]}
        if len(draws) != 1:
            raise ValueError("bridge unit should have one draw")
        draw = draws.pop()
        unit_rows.append(result)
        for arm, armrow in result["arms"].items():
            for sid, scan_row in armrow["per_scan"].items():
                person = scan_row["participant"]
                for metric in METRICS:
                    val_lists[(arm, n, family, draw, person)][metric].append(
                        float(scan_row["common"][metric])
                    )
    # average scans within participant/draw, then draws within participant
    per_draw_condition: dict[tuple[str, int, str, int, str], dict[str, float]] = {}
    for key, metric_lists in val_lists.items():
        per_draw_condition[key] = {m: float(np.mean(vals)) for m, vals in metric_lists.items()}
    participants = sorted({k[4] for k in per_draw_condition})
    if len(participants) != 12:
        raise ValueError(f"expected 12 participants, got {len(participants)}")
    condition_values: dict[tuple[str, int, str, str], dict[str, float]] = {}
    for arm in BRIDGE_ARMS:
        for n in (3, 9):
            for family in BRIDGE_FAMILIES:
                for metric in METRICS:
                    person_vals = {}
                    for person in participants:
                        draw_vals = [
                            per_draw_condition[(arm, n, family, d, person)][metric]
                            for d in range(BRIDGE_DRAWS)
                        ]
                        person_vals[person] = float(np.mean(draw_vals))
                    condition_values[(arm, n, family, metric)] = person_vals
    return {
        "participants": participants,
        "per_draw_condition": per_draw_condition,
        "condition_values": condition_values,
        "units": unit_rows,
    }


def _interaction(index: Mapping[str, Any], arm: str, anonymize: bool = True) -> dict[str, Any]:
    cv = index["condition_values"]
    participants = index["participants"]
    vals = {
        p: (cv[(arm, 9, "band_power", "normalized_mse")][p]
            - cv[(arm, 9, "pretrained_cbramod", "normalized_mse")][p])
        - (cv[(arm, 3, "band_power", "normalized_mse")][p]
           - cv[(arm, 3, "pretrained_cbramod", "normalized_mse")][p])
        for p in participants
    }
    summary = _summary(vals, anonymize=anonymize)
    per_draw = {}
    pdc = index["per_draw_condition"]
    for d in range(BRIDGE_DRAWS):
        per_draw[str(d)] = float(np.mean([
            (pdc[(arm, 9, "band_power", d, p)]["normalized_mse"]
             - pdc[(arm, 9, "pretrained_cbramod", d, p)]["normalized_mse"])
            - (pdc[(arm, 3, "band_power", d, p)]["normalized_mse"]
               - pdc[(arm, 3, "pretrained_cbramod", d, p)]["normalized_mse"])
            for p in participants
        ]))
    # per-fold: participants whose held fold is fold; derive mapping from units
    held_fold = {}
    for result in index["units"]:
        for sid, row in result["arms"][BRIDGE_ARMS[0]]["per_scan"].items():
            held_fold[row["participant"]] = int(result["fold"])
    per_fold = {}
    for fold in range(4):
        people = [p for p in participants if held_fold.get(p) == fold]
        per_fold[str(fold)] = float(np.mean([
            (cv[(arm, 9, "band_power", "normalized_mse")][p]
             - cv[(arm, 9, "pretrained_cbramod", "normalized_mse")][p])
            - (cv[(arm, 3, "band_power", "normalized_mse")][p]
               - cv[(arm, 3, "pretrained_cbramod", "normalized_mse")][p])
            for p in people
        ]))
    loo = np.asarray([
        float(np.mean([vals[q] for q in participants if q != p])) for p in participants
    ])
    screen = {
        "descriptive_only": True,
        "negative_interaction": bool(summary["mean"] < 0),
        "abs_interaction": float(abs(summary["mean"])),
        "abs_interaction_pass": bool(abs(summary["mean"]) >= 0.01),
        "directionally_consistent_count": int(summary["negative_count"]),
        "direction_pass": bool(summary["negative_count"] >= 9),
        "pass": bool(summary["mean"] < 0 and abs(summary["mean"]) >= 0.01
                     and summary["negative_count"] >= 9),
    }
    return {
        "formula": "I = [NMSE_BP(9)-NMSE_PT(9)] - [NMSE_BP(3)-NMSE_PT(3)] at B=360",
        "interaction": float(summary["mean"]),
        "participant_level": summary,
        "per_draw_interaction": per_draw,
        "per_fold_interaction": per_fold,
        "leave_one_participant_out_mean": {
            "min": float(loo.min()), "max": float(loo.max()),
            "range": float(loo.max() - loo.min()),
        },
        "screen_descriptive": screen,
    }


def aggregate(anonymize: bool = True) -> dict[str, Any]:
    units = _load_units()
    index = _index(units, anonymize)
    cv = index["condition_values"]
    participants = index["participants"]
    cells: dict[str, Any] = {}
    conditions: dict[str, Any] = {}
    absolute_benefit: dict[str, Any] = {}
    for arm in BRIDGE_ARMS:
        cells[arm] = _interaction(index, arm, anonymize=anonymize)
        for n in (3, 9):
            for family in BRIDGE_FAMILIES:
                key = f"N{n}_{family}"
                cond = {"n_participants": n, "family": family}
                for metric in METRICS:
                    cond[METRIC_KEYS[metric]] = _summary(
                        cv[(arm, n, family, metric)], anonymize=anonymize)
                conditions[f"{arm}|{key}"] = cond
        for family in BRIDGE_FAMILIES:
            vals = {
                p: cv[(arm, 3, family, "normalized_mse")][p]
                - cv[(arm, 9, family, "normalized_mse")][p]
                for p in participants
            }
            absolute_benefit[f"{arm}|{family}"] = _summary(vals, anonymize=anonymize)
    # ranking reversal at participant level
    ranking = {}
    if True:
        cv = index["condition_values"]
        for arm in BRIDGE_ARMS:
            for n in (3, 9):
                better_bp = {
                    p: bool(cv[(arm, n, "band_power", "normalized_mse")][p]
                            < cv[(arm, n, "pretrained_cbramod", "normalized_mse")][p])
                    for p in participants
                }
                ranking[f"{arm}|N{n}"] = {
                    "bp_better_count": int(sum(better_bp.values())),
                    "pt_better_count": int(len(participants) - sum(better_bp.values())),
                }
            # condition-level mean ranking and participant reversal count
            mean3_bp = float(np.mean(list(cv[(arm, 3, "band_power", "normalized_mse")].values())))
            mean3_pt = float(np.mean(list(cv[(arm, 3, "pretrained_cbramod", "normalized_mse")].values())))
            mean9_bp = float(np.mean(list(cv[(arm, 9, "band_power", "normalized_mse")].values())))
            mean9_pt = float(np.mean(list(cv[(arm, 9, "pretrained_cbramod", "normalized_mse")].values())))
            ranking[f"{arm}|mean_condition"] = {
                "N3_bp_nmse": mean3_bp, "N3_pt_nmse": mean3_pt,
                "N9_bp_nmse": mean9_bp, "N9_pt_nmse": mean9_pt,
                "bp_better_at_N3": bool(mean3_bp < mean3_pt),
                "bp_better_at_N9": bool(mean9_bp < mean9_pt),
                "mean_ranking_reversal": bool((mean3_bp < mean3_pt) != (mean9_bp < mean9_pt)),
            }
            ranking[f"{arm}|participant_reversal_count"] = int(sum(
                1 for p in participants
                if (cv[(arm, 3, "band_power", "normalized_mse")][p]
                    < cv[(arm, 3, "pretrained_cbramod", "normalized_mse")][p])
                != (cv[(arm, 9, "band_power", "normalized_mse")][p]
                    < cv[(arm, 9, "pretrained_cbramod", "normalized_mse")][p])
            ))
    # diagnostics from units
    alpha_counts = Counter()
    alpha_gaps = []
    alpha_agreement = []
    df_by_arm: dict[str, list[float]] = defaultdict(list)
    target_errors = []
    for result in units:
        sel = result["arms"]["A_selected_alpha"]["selection"]
        alpha = float(sel["selected_alpha_normalized"])
        alpha_counts[f"{alpha:g}"] += 1
        curve = {float(k): float(v) for k, v in sel["alpha_curve_by_string"].items()}
        ordered = sorted(curve.items(), key=lambda kv: (kv[1], kv[0]))
        alpha_gaps.append(float(ordered[1][1] - ordered[0][1]))
        folds_best = []
        for f in result["inner_folds"]:
            s = {float(k): float(v) for k, v in f["alpha_curve_by_string"].items()}
            folds_best.append(min(s.items(), key=lambda kv: (kv[1], kv[0]))[0])
        alpha_agreement.append(float(sum(1 for a in folds_best if a == alpha) / len(folds_best)))
        for arm in BRIDGE_ARMS:
            row = result["arms"][arm]
            df_by_arm[arm].append(float(row["effective_df"]))
            if arm == "C_fixed_complexity":
                target = float(row["target_df"])
                target_errors.append(abs(float(row["effective_df"]) - target) / target)
    diagnostics = {
        "unit_count": len(units),
        "selected_alpha_counts": dict(sorted(alpha_counts.items(), key=lambda kv: float(kv[0]))),
        "upper_boundary_alpha_count": int(alpha_counts.get("1000", 0)),
        "lower_boundary_alpha_count": int(alpha_counts.get("1e-07", 0) + alpha_counts.get("1e-7", 0)),
        "best_second_best_gap": {
            "mean": float(np.mean(alpha_gaps)), "median": float(np.median(alpha_gaps)),
            "min": float(np.min(alpha_gaps)), "max": float(np.max(alpha_gaps)),
        },
        "inner_fold_best_agrees_fraction_mean": float(np.mean(alpha_agreement)),
        "effective_df": {
            arm: {"mean": float(np.mean(vals)), "median": float(np.median(vals)),
                  "min": float(np.min(vals)), "max": float(np.max(vals))}
            for arm, vals in df_by_arm.items()
        },
        "fixed_complexity_target_rel_error_max": float(max(target_errors)) if target_errors else 0.0,
    }
    p3 = json_read(P3_DIR / "P3_RESULTS.json")
    anchors = {
        "p3_interactions_selected_alpha": {
            f"B{b}_{pl}_{pol}": p3["cells"][f"B{b}_{pl}_{pol}_A_selected_alpha"]["interaction"]["interaction"]
            for b in (1440, 720) for pl in ("anchor", "fullsup") for pol in ("random", "bibd")
        },
        "p3_interactions_C_fixed": {
            f"B{b}_{pl}_{pol}": p3["cells"][f"B{b}_{pl}_{pol}_C_fixed_complexity"]["interaction"]["interaction"]
            for b in (1440, 720) for pl in ("anchor", "fullsup") for pol in ("random", "bibd")
        },
        "p1_p2_anchors": p3["historical_anchors"],
        "note": "Historical same-cohort anchors; bridge B=360 is a budget-transport control, not a replacement for P3.",
    }
    return {
        "schema": BRIDGE_RESULTS_SCHEMA,
        "matrix_summary": {
            "budget": 360,
            "n_participants": [3, 9],
            "frames_per_participant": {"3": 120, "9": 40},
            "support_frames_inclusive": [223, 342],
            "support_frame_count": 120,
            "draws": 12,
            "families": list(BRIDGE_FAMILIES),
            "arms": list(BRIDGE_ARMS),
            "unique_unit_count": len(units),
            "labeled_config_count": 192,
            "common_reference": "nine outer-fit participants' scans on fixed 120-frame support; evaluation metric only",
        },
        "interactions": cells,
        "conditions": conditions,
        "absolute_N_improvement": absolute_benefit,
        "ranking": ranking,
        "diagnostics": diagnostics,
        "historical_anchors": anchors,
        "verification_note": {
            "participant_identifiers_removed": bool(anonymize),
            "private_predictions_not_public": True,
            "scope": "B360 same-cohort budget-transport control; not a new exploratory sweep; no screen promotion",
            "independence": "12 participants/15 scans reused; draws/folds/ROIs not independent replicates",
        },
    }


def main() -> None:
    public = aggregate(anonymize=True)
    private = aggregate(anonymize=False)
    write_json(P4_DIR / "P4B_BRIDGE_RESULTS.json", public, mode=0o644)
    write_json(BRIDGE_PRIVATE / "analysis/p4b_bridge_aggregate_private.json", private, mode=0o600)
    print(json.dumps({
        "interactions": {arm: public["interactions"][arm]["interaction"] for arm in BRIDGE_ARMS},
        "screens": {arm: public["interactions"][arm]["screen_descriptive"]["pass"] for arm in BRIDGE_ARMS},
        "units": public["diagnostics"]["unit_count"],
    }, indent=2))


if __name__ == "__main__":
    main()

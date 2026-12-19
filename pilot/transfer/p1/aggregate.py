"""Aggregate P1 private results into public-safe endpoints and private details."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

P1_DIR = Path(__file__).resolve().parent
if str(P1_DIR) not in sys.path:
    sys.path.insert(0, str(P1_DIR))

from p1_common import PRIVATE, json_read, sha256_file, write_json, write_json_public
from p1_config import (
    BUDGETS,
    DRAWS,
    FAMILIES,
    FRAMES_BY_BUDGET_N,
    N_PARTICIPANTS,
    PRIMARY_BUDGET,
    PRIMARY_COMPARATOR,
    PRIMARY_FAMILY,
    PRACTICAL_SCREEN_ABS_INTERACTION,
    PRACTICAL_SCREEN_MIN_PARTICIPANTS,
    SUPPORTING_BUDGET,
    SCHEMA,
    SUPPORT_FRAMES,
    TR_SECONDS,
)
from sampling import build_allocation, config_id, load_training_scans, ordered_folds, scans_by_id

METRIC_KEYS = (
    "mse", "normalized_mse", "pearson_r", "r2_evaluation_mean",
    "r2_training_mean", "bias", "prediction_variance", "target_variance",
    "residual_variance",
)


def _mean_std(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
        "n": int(len(arr)),
    }


def aggregate(private: Path = PRIVATE,
              out_public: Path | None = None,
              out_private: Path | None = None) -> dict[str, Any]:
    scans, manifest = load_training_scans()
    by_id = scans_by_id(scans)
    folds = ordered_folds(scans)
    participant_ids = sorted({s.participant for s in scans})
    # results[(budget, n, family)][fold][draw] = result dict
    results: dict[tuple[int, int, str], dict[int, dict[int, dict[str, Any]]]] = {}
    for budget in BUDGETS:
        for n in N_PARTICIPANTS:
            for family in FAMILIES:
                results[(budget, n, family)] = {fi: {} for fi in range(len(folds))}
    for fi in range(len(folds)):
        for di in range(DRAWS):
            for budget in BUDGETS:
                for n in N_PARTICIPANTS:
                    for family in FAMILIES:
                        cid = config_id(fi, di, budget, n, family)
                        result = json_read(private / "results_private" / f"{cid}.json")
                        archive_path = private / "predictions" / f"{cid}.npz"
                        if sha256_file(archive_path) != result["predictions_sha256"]:
                            raise ValueError(f"archive hash mismatch for {cid}")
                        results[(budget, n, family)][fi][di] = result
    # Fill participant-level average across scans per fold/draw.
    # participant_condition[person][(budget,n,family)][draw] = {common, local metrics}
    participant_condition: dict[str, dict[tuple[int, int, str], dict[int, dict[str, dict[str, float]]]]] = {
        p: {(b, n, f): {} for b in BUDGETS for n in N_PARTICIPANTS for f in FAMILIES}
        for p in participant_ids
    }
    for budget in BUDGETS:
        for n in N_PARTICIPANTS:
            for family in FAMILIES:
                for di in range(DRAWS):
                    for fi in range(len(folds)):
                        result = results[(budget, n, family)][fi][di]
                        by_person: dict[str, list[dict[str, Any]]] = {}
                        for sid, entry in result["per_scan"].items():
                            person = entry["participant"]
                            by_person.setdefault(person, []).append(entry)
                        for person, entries in by_person.items():
                            if di in participant_condition[person][(budget, n, family)]:
                                raise ValueError("duplicate participant draw entry")
                            common_avg = {
                                k: float(np.mean([e["common"][k] for e in entries]))
                                for k in METRIC_KEYS
                            }
                            local_avg = {
                                k: float(np.mean([e["budget_local"][k] for e in entries]))
                                for k in METRIC_KEYS
                            }
                            participant_condition[person][(budget, n, family)][di] = {
                                "common": common_avg,
                                "budget_local": local_avg,
                                "scan_count": len(entries),
                            }
    # Per-draw aggregate outcomes across all 12 participants.
    draw_outcomes: dict[str, Any] = {}
    condition_aggregate: dict[str, Any] = {}
    for budget in BUDGETS:
        for n in N_PARTICIPANTS:
            for family in FAMILIES:
                key = f"B{budget}_N{n}_{family}"
                per_draw = {}
                for di in range(DRAWS):
                    primary_values = []
                    local_values = []
                    metrics_common = {k: [] for k in METRIC_KEYS}
                    metrics_local = {k: [] for k in METRIC_KEYS}
                    for person in participant_ids:
                        rec = participant_condition[person][(budget, n, family)][di]
                        primary_values.append(rec["common"]["normalized_mse"])
                        local_values.append(rec["budget_local"]["normalized_mse"])
                        for k in METRIC_KEYS:
                            metrics_common[k].append(rec["common"][k])
                            metrics_local[k].append(rec["budget_local"][k])
                    per_draw[str(di)] = {
                        "primary_common_nmse": float(np.mean(primary_values)),
                        "primary_common_nmse_std_across_participants": float(np.std(primary_values)),
                        "budget_local_nmse": float(np.mean(local_values)),
                        "raw_mse": float(np.mean(metrics_common["mse"])),
                        "pearson_r": float(np.mean(metrics_common["pearson_r"])),
                        "r2_evaluation_mean": float(np.mean(metrics_common["r2_evaluation_mean"])),
                        "r2_training_mean": float(np.mean(metrics_common["r2_training_mean"])),
                        "bias": float(np.mean(metrics_common["bias"])),
                        "prediction_variance": float(np.mean(metrics_common["prediction_variance"])),
                        "target_variance": float(np.mean(metrics_common["target_variance"])),
                        "residual_variance": float(np.mean(metrics_common["residual_variance"])),
                    }
                primary_draws = [per_draw[str(d)]["primary_common_nmse"] for d in range(DRAWS)]
                local_draws = [per_draw[str(d)]["budget_local_nmse"] for d in range(DRAWS)]
                draw_outcomes[key] = {
                    "budget": budget,
                    "n_participants": n,
                    "family": family,
                    "frames_per_participant": FRAMES_BY_BUDGET_N[budget][n],
                    "draws": per_draw,
                    "primary_common_nmse_mean_over_draws": float(np.mean(primary_draws)),
                    "primary_common_nmse_std_over_draws": float(np.std(primary_draws)),
                    "budget_local_nmse_mean_over_draws": float(np.mean(local_draws)),
                    "raw_mse_mean_over_draws": float(np.mean([per_draw[str(d)]["raw_mse"] for d in range(DRAWS)])),
                    "pearson_r_mean_over_draws": float(np.mean([per_draw[str(d)]["pearson_r"] for d in range(DRAWS)])),
                    "r2_evaluation_mean_over_draws": float(np.mean([per_draw[str(d)]["r2_evaluation_mean"] for d in range(DRAWS)])),
                    "bias_mean_over_draws": float(np.mean([per_draw[str(d)]["bias"] for d in range(DRAWS)])),
                    "prediction_variance_mean_over_draws": float(np.mean([per_draw[str(d)]["prediction_variance"] for d in range(DRAWS)])),
                }
                # condition participant averages and summaries
                part_primary = {}
                part_local = {}
                for person in participant_ids:
                    recs = participant_condition[person][(budget, n, family)]
                    part_primary[person] = float(np.mean([recs[d]["common"]["normalized_mse"] for d in range(DRAWS)]))
                    part_local[person] = float(np.mean([recs[d]["budget_local"]["normalized_mse"] for d in range(DRAWS)]))
                condition_aggregate[key] = {
                    "budget": budget,
                    "n_participants": n,
                    "family": family,
                    "frames_per_participant": FRAMES_BY_BUDGET_N[budget][n],
                    "unique_scan_count": n,
                    "unique_participant_count": n,
                    "total_fitted_frames": budget,
                    "total_target_duration_seconds": float(budget * TR_SECONDS),
                    "unique_eeg_coverage_frames": budget,
                    "primary_common_nmse": draw_outcomes[key]["primary_common_nmse_mean_over_draws"],
                    "primary_common_nmse_std_over_draws": draw_outcomes[key]["primary_common_nmse_std_over_draws"],
                    "budget_local_nmse": draw_outcomes[key]["budget_local_nmse_mean_over_draws"],
                    "raw_mse": draw_outcomes[key]["raw_mse_mean_over_draws"],
                    "pearson_r": draw_outcomes[key]["pearson_r_mean_over_draws"],
                    "r2_evaluation_mean": draw_outcomes[key]["r2_evaluation_mean_over_draws"],
                    "bias": draw_outcomes[key]["bias_mean_over_draws"],
                    "prediction_variance": draw_outcomes[key]["prediction_variance_mean_over_draws"],
                    "participant_primary_common_nmse_summary": _mean_std(list(part_primary.values())),
                    "participant_budget_local_nmse_summary": _mean_std(list(part_local.values())),
                }
    def get_cond(budget: int, n: int, family: str) -> float:
        return condition_aggregate[f"B{budget}_N{n}_{family}"]["primary_common_nmse"]

    def interaction_at(budget: int, family_a: str, family_b: str) -> dict[str, Any]:
        # [A(9)-B(9)] - [A(3)-B(3)]
        value = (get_cond(budget, 9, family_a) - get_cond(budget, 9, family_b)) - (
            get_cond(budget, 3, family_a) - get_cond(budget, 3, family_b)
        )
        per_draw = {}
        for di in range(DRAWS):
            a9 = draw_outcomes[f"B{budget}_N9_{family_a}"]["draws"][str(di)]["primary_common_nmse"]
            b9 = draw_outcomes[f"B{budget}_N9_{family_b}"]["draws"][str(di)]["primary_common_nmse"]
            a3 = draw_outcomes[f"B{budget}_N3_{family_a}"]["draws"][str(di)]["primary_common_nmse"]
            b3 = draw_outcomes[f"B{budget}_N3_{family_b}"]["draws"][str(di)]["primary_common_nmse"]
            per_draw[str(di)] = float((a9 - b9) - (a3 - b3))
        participant_values = []
        for person in participant_ids:
            def pavg(n: int, fam: str) -> float:
                recs = participant_condition[person][(budget, n, fam)]
                return float(np.mean([recs[d]["common"]["normalized_mse"] for d in range(DRAWS)]))
            participant_values.append(
                (pavg(9, family_a) - pavg(9, family_b)) - (pavg(3, family_a) - pavg(3, family_b))
            )
        arr = np.asarray(participant_values, dtype=np.float64)
        if value > 0:
            consistent = int(np.sum(arr > 0))
        elif value < 0:
            consistent = int(np.sum(arr < 0))
        else:
            consistent = int(np.sum(arr == 0))
        return {
            "interaction": float(value),
            "formula": f"[NMSE_{family_a}(N=9)-NMSE_{family_b}(N=9)] - [NMSE_{family_a}(N=3)-NMSE_{family_b}(N=3)]",
            "abs_interaction": float(abs(value)),
            "per_draw_interaction": per_draw,
            "participant_level": {
                **_mean_std(arr.tolist()),
                "positive_count": int(np.sum(arr > 0)),
                "negative_count": int(np.sum(arr < 0)),
                "directionally_consistent_count": consistent,
                "direction": "positive" if value > 0 else ("negative" if value < 0 else "zero"),
                "values_anonymized_sorted": [float(x) for x in sorted(arr.tolist())],
            },
            "practical_screen_pass": bool(
                abs(value) >= PRACTICAL_SCREEN_ABS_INTERACTION
                and consistent >= PRACTICAL_SCREEN_MIN_PARTICIPANTS
            ),
        }

    primary_interactions = {
        f"B{budget}": interaction_at(budget, PRIMARY_FAMILY, PRIMARY_COMPARATOR)
        for budget in (PRIMARY_BUDGET, SUPPORTING_BUDGET)
    }
    cbramod_pt_random_interactions = {
        f"B{budget}": interaction_at(budget, "random_cbramod", "pretrained_cbramod")
        for budget in (PRIMARY_BUDGET, SUPPORTING_BUDGET)
    }
    # Secondary: absolute allocation effects N=9 vs N=3
    absolute_allocation_effects = {}
    for budget in BUDGETS:
        for family in FAMILIES:
            delta = get_cond(budget, 9, family) - get_cond(budget, 3, family)
            pvalues = []
            for person in participant_ids:
                p9 = float(np.mean([
                    participant_condition[person][(budget, 9, family)][d]["common"]["normalized_mse"]
                    for d in range(DRAWS)
                ]))
                p3 = float(np.mean([
                    participant_condition[person][(budget, 3, family)][d]["common"]["normalized_mse"]
                    for d in range(DRAWS)
                ]))
                pvalues.append(p9 - p3)
            arr = np.asarray(pvalues)
            absolute_allocation_effects[f"B{budget}_{family}_N9_vs_N3"] = {
                "budget": budget,
                "family": family,
                "delta_nmse_N9_minus_N3": float(delta),
                "relative_change_vs_N3": float(delta / get_cond(budget, 3, family)),
                "participant_delta_summary": _mean_std(arr.tolist()),
                "participants_N9_lower_nmse": int(np.sum(arr < 0)),
                "participants_N9_higher_nmse": int(np.sum(arr > 0)),
            }
    # Secondary: recording-budget effect at fixed N (B1440 vs B720)
    recording_budget_effects = {}
    for n in N_PARTICIPANTS:
        for family in FAMILIES:
            delta = get_cond(1440, n, family) - get_cond(720, n, family)
            pvalues = []
            for person in participant_ids:
                p1440 = float(np.mean([
                    participant_condition[person][(1440, n, family)][d]["common"]["normalized_mse"]
                    for d in range(DRAWS)
                ]))
                p720 = float(np.mean([
                    participant_condition[person][(720, n, family)][d]["common"]["normalized_mse"]
                    for d in range(DRAWS)
                ]))
                pvalues.append(p1440 - p720)
            arr = np.asarray(pvalues)
            recording_budget_effects[f"N{n}_{family}_B1440_vs_B720"] = {
                "n_participants": n,
                "family": family,
                "delta_nmse_B1440_minus_B720": float(delta),
                "relative_change_vs_B720": float(delta / get_cond(720, n, family)),
                "participant_delta_summary": _mean_std(arr.tolist()),
                "participants_B1440_lower_nmse": int(np.sum(arr < 0)),
                "participants_B1440_higher_nmse": int(np.sum(arr > 0)),
            }
    labram_sensitivity = {
        "conditions": {
            f"B{budget}_N{n}": condition_aggregate[f"B{budget}_N{n}_pretrained_labram"]
            for budget in BUDGETS for n in N_PARTICIPANTS
        },
        "absolute_allocation_effects": {
            f"B{budget}": absolute_allocation_effects[f"B{budget}_pretrained_labram_N9_vs_N3"]
            for budget in BUDGETS
        },
        "interaction_vs_band_power": {
            f"B{budget}": interaction_at(budget, PRIMARY_FAMILY, "pretrained_labram")
            for budget in BUDGETS
        },
    }
    # Private participant-level full table (IDs allowed only in private JSON)
    private_participant_level = {}
    for person in participant_ids:
        rec = {}
        for budget in BUDGETS:
            for n in N_PARTICIPANTS:
                for family in FAMILIES:
                    key = f"B{budget}_N{n}_{family}"
                    recs = participant_condition[person][(budget, n, family)]
                    rec[key] = {
                        "draws": {str(d): recs[d] for d in range(DRAWS)},
                        "mean_primary_common_nmse": float(np.mean([
                            recs[d]["common"]["normalized_mse"] for d in range(DRAWS)
                        ])),
                        "mean_budget_local_nmse": float(np.mean([
                            recs[d]["budget_local"]["normalized_mse"] for d in range(DRAWS)
                        ])),
                        "mean_raw_mse": float(np.mean([
                            recs[d]["common"]["mse"] for d in range(DRAWS)
                        ])),
                        "mean_pearson_r": float(np.mean([
                            recs[d]["common"]["pearson_r"] for d in range(DRAWS)
                        ])),
                    }
        private_participant_level[person] = rec
    public_payload = {
        "schema": "p1-results-v1",
        "protocol_schema": SCHEMA,
        "created_utc_epoch": time.time(),
        "matrix_summary": {
            "outer_folds": len(folds),
            "draws": DRAWS,
            "budgets": list(BUDGETS),
            "n_participants": list(N_PARTICIPANTS),
            "families": list(FAMILIES),
            "configurations": len(folds) * DRAWS * len(BUDGETS) * len(N_PARTICIPANTS) * len(FAMILIES),
            "held_out_participants": 12,
            "held_out_scans": 15,
            "support_frames": SUPPORT_FRAMES,
        },
        "metric_definition": {
            "primary": "participant-macro ROI-macro NMSE using common outer-training fold variance; evaluator-only",
            "budget_local": "same MSE denominators using allocated fit-segment variance only",
            "raw_mse": "MSE in release-direct BOLD units",
            "participant_self_normalization": False,
        },
        "conditions": condition_aggregate,
        "draw_outcomes": draw_outcomes,
        "primary_analysis": {
            "primary_budget": PRIMARY_BUDGET,
            "supporting_budget": SUPPORTING_BUDGET,
            "formula": "[NMSE_BP(N=9)-NMSE_PT(N=9)] - [NMSE_BP(N=3)-NMSE_PT(N=3)]",
            "practical_screen_rule": {
                "abs_interaction_min": PRACTICAL_SCREEN_ABS_INTERACTION,
                "min_directionally_consistent_participants": PRACTICAL_SCREEN_MIN_PARTICIPANTS,
                "participant_count": 12,
                "note": "pilot practical screen only; not significance threshold",
            },
            "interactions": primary_interactions,
        },
        "secondary_analysis": {
            "pretrained_vs_random_cbramod_interactions": cbramod_pt_random_interactions,
            "absolute_allocation_effects_N9_vs_N3": absolute_allocation_effects,
            "recording_budget_effects_B1440_vs_B720": recording_budget_effects,
            "labram_sensitivity": labram_sensitivity,
        },
        "verification_note": {
            "private_predictions_not_public": True,
            "participant_identifiers_removed": True,
            "participant_level_values_only_as_anonymized_sorted_interaction_lists": True,
        },
    }
    if out_public is not None:
        write_json_public(out_public, public_payload)
    if out_private is not None:
        private_payload = {
            "schema": "p1-private-aggregate-v1",
            "created_utc_epoch": time.time(),
            "condition_aggregate": condition_aggregate,
            "draw_outcomes": draw_outcomes,
            "participant_level": private_participant_level,
            "primary_interactions": primary_interactions,
            "secondary_analysis": public_payload["secondary_analysis"],
        }
        write_json(out_private, private_payload, mode=0o600)
    return public_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, default=PRIVATE)
    parser.add_argument("--out-public", type=Path, default=P1_DIR / "P1_RESULTS.json")
    parser.add_argument("--out-private", type=Path, default=PRIVATE / "analysis/aggregate_private.json")
    args = parser.parse_args()
    payload = aggregate(args.private, args.out_public, args.out_private)
    pi = payload["primary_analysis"]["interactions"]
    print("Primary interactions:")
    for budget, rec in pi.items():
        print(budget, round(rec["interaction"], 6), rec["participant_level"]["directionally_consistent_count"],
              rec["practical_screen_pass"])
    print("conditions:")
    for key, rec in payload["conditions"].items():
        print(key, round(rec["primary_common_nmse"], 6), round(rec["budget_local_nmse"], 6),
              round(rec["raw_mse"], 6), round(rec["pearson_r"], 4))


if __name__ == "__main__":
    main()

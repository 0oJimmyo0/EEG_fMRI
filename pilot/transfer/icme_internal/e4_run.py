"""ICME-R2B-R4 E4 production execution of the frozen matched-temporal-block matrix.

Executes exactly the frozen 576 outer fit states (conditions A/B/C x
representations C1/C2/F1/F2 x 4 universes x 12 draws) resolving Arm A
nested-alpha Ridge and Arm C fixed-effective-DF rho=0.01 Ridge.

Private outputs (predictions + per-record metadata) are written only under
ICME_INTERNAL_PRIVATE_ROOT. Public-safe outputs:
  ICME_R2B_R4_E4_RESULTS.json
  TEMPORAL_BLOCK_RESULTS.csv
  ICME_R2B_R4_E4_EXECUTION_RECEIPT.json
"""
from __future__ import annotations

import csv
import json
import os
import resource
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e4_temporal_block as e4  # noqa: E402

METRICS = (
    "common_reference_nmse",
    "raw_mse",
    "pearson_r",
    "r2_eval",
    "bias",
    "prediction_variance",
    "target_variance",
)
BOOTSTRAP_SEED = 20261223
BOOTSTRAP_RESAMPLES = 10000


def _participant_index_map(private_binding: dict) -> dict[str, int]:
    names = list(private_binding.get("participant_aliases_sorted") or [])
    if len(names) != 12:
        raise e4.E4Error("participant alias list must contain 12 anonymized aliases")
    return {str(name): i for i, name in enumerate(sorted(names))}


def _bootstrap_ci(values: np.ndarray, seed: int = BOOTSTRAP_SEED, n_resamples: int = BOOTSTRAP_RESAMPLES) -> tuple[float, float]:
    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim != 1 or vals.size == 0 or not np.isfinite(vals).all():
        raise e4.E4Error("bootstrap input invalid")
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, vals.size, size=(int(n_resamples), vals.size))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _summary_from_draw_participant(arr: np.ndarray) -> dict:
    s = e4.summarize_condition_metric(arr)
    vals = np.asarray(s["condition_participant_values_sorted_anonymized"], dtype=np.float64)
    lo, hi = _bootstrap_ci(vals)
    return {
        "mean": float(s["condition_mean"]),
        "sd_sample": float(s["condition_participant_sd_sample"]),
        "min": float(vals.min()),
        "max": float(vals.max()),
        "median": float(np.median(vals)),
        "negative_count": int(np.sum(vals < 0.0)),
        "positive_count": int(np.sum(vals > 0.0)),
        "zero_count": int(np.sum(vals == 0.0)),
        "bootstrap_ci_low": lo,
        "bootstrap_ci_high": hi,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "participant_values_sorted_anonymized": [float(x) for x in vals],
        "per_draw_condition_mean": s["per_draw_condition_mean"],
        "draw_sd_sample": s["condition_draw_sd_sample"],
    }


def _diag_summary(values: list[float]) -> dict:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
    }


def _scan_metric_rows(entry: dict, arm: str, res: dict, targets: dict, ref_var: np.ndarray,
                      hist: dict) -> tuple[dict, dict]:
    fit = hist["fitting"]
    held = e4.held_scan_aliases(entry, res["_private_binding"])
    out = {}
    residual_ess = []
    for alias in held:
        pred = np.asarray(res["predictions"][arm][alias], dtype=np.float64)
        tgt = np.asarray(targets[alias], dtype=np.float64)
        m = fit.scan_metrics(pred, tgt, ref_var)
        out[alias] = {
            "common_reference_nmse": float(m["common_reference_nmse_roi_macro"]),
            "raw_mse": float(m["raw_mse"]),
            "pearson_r": float(m["pearson_r_roi_macro"]),
            "r2_eval": float(m["r2_eval_roi_macro"]),
            "bias": float(m["bias"]),
            "prediction_variance": float(m["prediction_variance"]),
            "target_variance": float(m["target_variance"]),
        }
        ess = e4.ess_k10_timeseries_matrix(tgt - pred, K=10)
        residual_ess.append(float(ess["ess_over_T_mean"]))
    return out, {"residual_ess_k10_over_T_held_mean": float(np.mean(residual_ess))}


def main() -> int:
    t0 = time.time()
    config_path = e4.public_dir() / "ICME_R2B_R4_E4_FROZEN_CONFIG.json"
    pub_manifest_path = e4.public_dir() / "ICME_R2B_R4_E4_ALLOCATIONS.json"
    config = e4.load_json(config_path)
    if e4.sha256_file(pub_manifest_path) != config["bindings"]["e4_public_manifest_sha256"]:
        raise e4.E4Error("frozen public manifest hash changed")
    if e4.sha256_file(e4.public_dir() / "e4_temporal_block.py") != config["bindings"]["implementation_sha256"]["e4_temporal_block.py"]:
        raise e4.E4Error("frozen e4 implementation hash changed")
    qual = e4.load_json(e4.public_dir() / "ICME_R2B_R4_E4_QUALIFICATION_RECEIPT.json")
    if qual.get("decision") != "E4_QUALIFICATION_PASS":
        raise e4.E4Error("E4 qualification gate not PASS")
    if qual.get("checks", [{}]) and any(not r.get("passed") for r in qual["checks"]):
        raise e4.E4Error("E4 qualification contains failed checks")

    hist = e4.import_historical_modules()
    reb = e4.role_binding(hist)
    rb = reb["binding"]
    priv = e4.private_root_from_env()
    p6b1_root = e4.p6b1_private_root_from_env()
    manifest, private_binding = e4.load_manifests(pub_manifest_path, priv)
    part_idx = _participant_index_map(private_binding)
    scan_to_part_alias = private_binding["scan_alias_to_participant_alias"]

    all_aliases = sorted(rb["all_scan_aliases"])
    features = e4.load_feature_caches(p6b1_root, all_aliases, list(e4.PRIMARY_VARIANTS.values()))
    targets = e4.load_training_targets(all_aliases, hist=hist, reb=reb)
    refs = {
        u: e4.compute_universe_reference_variance(u, private_binding, targets, hist=hist)
        for u in range(e4.UNIVERSES)
    }
    # Full-501 target ESS diagnostic (15 training scans, 64 ROIs, K10).
    full_ess_rows = []
    for alias in all_aliases:
        ess = e4.ess_k10_timeseries_matrix(targets[alias], K=10)
        full_ess_rows.append({
            "ess_over_T_mean": float(ess["ess_over_T_mean"]),
            "ess_mean_nonconstant": float(ess["ess_mean_nonconstant"]),
            "constant_roi_count": int(ess["constant_roi_count"]),
        })

    rec_root = priv / "e4" / "records"
    arrays: dict[str, dict[str, dict[str, np.ndarray]]] = {
        metric: {cond: {var: {arm: np.full((12, 12), np.nan, dtype=np.float64) for arm in e4.ARMS}
                        for var in e4.PRIMARY_VARIANTS.values()}
                 for cond in ("A", "B", "C")}
        for metric in METRICS
    }
    entry_diag: dict[str, dict] = {}
    target_ess_by_entry: dict[str, dict] = {}
    record_meta_all = []
    fits_executed = 0
    records_resumed = 0
    scan_predictions_scored = 0

    entries = manifest["allocations"]
    for ent_idx, ent in enumerate(entries):
        cond = str(ent["condition"])
        u = int(ent["universe"])
        d = int(ent["draw"])
        slot_to_alias = e4.entry_slot_to_alias(ent, private_binding)
        e4.validate_entry(ent, manifest, private_binding, slot_to_alias)
        tess = e4.allocated_target_ess_k10(ent, targets, slot_to_alias)
        target_ess_by_entry[ent["allocation_id"]] = tess
        for fam in e4.PRIMARY_REPRESENTATIONS:
            variant = e4.PRIMARY_VARIANTS[fam]
            out_dir = rec_root / cond / variant
            out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            npz_path = out_dir / f"u{u}_d{d:02d}.npz"
            meta_path = out_dir / f"u{u}_d{d:02d}.json"
            if npz_path.is_file() and meta_path.is_file() and not npz_path.is_symlink():
                meta = e4.load_json(meta_path)
                if (meta.get("condition") != cond or meta.get("variant") != variant or int(meta.get("universe", -1)) != u
                        or int(meta.get("draw", -1)) != d or meta.get("frozen_manifest_sha256") != config["bindings"]["e4_public_manifest_sha256"]):
                    raise e4.E4Error("existing private E4 record does not match frozen key")
                held_check = e4.held_scan_aliases(ent, private_binding)
                with np.load(npz_path, allow_pickle=False) as z:
                    if set(z.files) != {"pred_A", "pred_C"}:
                        raise e4.E4Error("existing private E4 record arrays invalid")
                    for arm in e4.ARMS:
                        arr = z[f"pred_{arm}"]
                        if (arr.dtype != np.float32 or arr.shape != (len(held_check), 501, 64)
                                or not np.isfinite(arr).all()):
                            raise e4.E4Error("existing private E4 record shape/dtype/finite invalid")
                records_resumed += 1
            else:
                res = e4.fit_and_predict_entry(
                    ent, variant, features=features, targets=targets,
                    private_binding=private_binding, hist=hist, return_state=True,
                )
                state = res["state"]
                meta = dict(res["meta"])
                meta["frozen_manifest_sha256"] = config["bindings"]["e4_public_manifest_sha256"]
                meta["effective_rank"] = e4.effective_rank_summary(state["singular_values"], int(state["n_train"]))
                meta["target_ess_k10"] = tess
                meta["arm_scan_metrics"] = {}
                meta["arm_ess"] = {}
                # Score held predictions against held targets and evaluator-only reference variance.
                for arm in e4.ARMS:
                    held = e4.held_scan_aliases(ent, private_binding)
                    scan_rows = {}
                    residual_ess = []
                    for alias in held:
                        pred = np.asarray(res["predictions"][arm][alias], dtype=np.float64)
                        tgt = np.asarray(targets[alias], dtype=np.float64)
                        m = hist["fitting"].scan_metrics(pred, tgt, refs[u]["variance"])
                        scan_rows[alias] = {
                            "common_reference_nmse": float(m["common_reference_nmse_roi_macro"]),
                            "raw_mse": float(m["raw_mse"]),
                            "pearson_r": float(m["pearson_r_roi_macro"]),
                            "r2_eval": float(m["r2_eval_roi_macro"]),
                            "bias": float(m["bias"]),
                            "prediction_variance": float(m["prediction_variance"]),
                            "target_variance": float(m["target_variance"]),
                        }
                        ess = e4.ess_k10_timeseries_matrix(tgt - pred, K=10)
                        residual_ess.append(float(ess["ess_over_T_mean"]))
                        scan_predictions_scored += 1
                    meta["arm_scan_metrics"][arm] = scan_rows
                    meta["arm_ess"][arm] = {"residual_ess_k10_over_T_held_mean": float(np.mean(residual_ess))}
                held_for_save = e4.held_scan_aliases(ent, private_binding)
                pred_a_stack = np.stack([np.asarray(res["predictions"]["A"][a], dtype=np.float32) for a in held_for_save], axis=0)
                pred_c_stack = np.stack([np.asarray(res["predictions"]["C"][a], dtype=np.float32) for a in held_for_save], axis=0)
                if pred_a_stack.shape != (len(held_for_save), 501, 64) or pred_c_stack.shape != (len(held_for_save), 501, 64):
                    raise e4.E4Error("stacked prediction shape invalid")
                np.savez_compressed(npz_path, pred_A=pred_a_stack, pred_C=pred_c_stack)
                os.chmod(npz_path, 0o600)
                e4.write_json(meta_path, meta, mode=0o600)
                fits_executed += 1
                del res
            # Fill per-draw participant arrays from private record scan metrics.
            held = e4.held_scan_aliases(ent, private_binding)
            for arm in e4.ARMS:
                scan_rows = meta["arm_scan_metrics"][arm]
                by_participant: dict[str, list[dict]] = {}
                for alias in held:
                    pa = scan_to_part_alias[alias]
                    by_participant.setdefault(pa, []).append(scan_rows[alias])
                if sorted(by_participant) != sorted(set(scan_to_part_alias[a] for a in held)):
                    raise e4.E4Error("held participant grouping mismatch")
                for pa, rows in by_participant.items():
                    pidx = part_idx[pa]
                    for metric in METRICS:
                        val = float(np.mean([r[metric] for r in rows]))
                        target_arr = arrays[metric][cond][variant][arm]
                        if np.isfinite(target_arr[d, pidx]):
                            raise e4.E4Error("duplicate participant/draw fill")
                        target_arr[d, pidx] = val
            record_meta_all.append({
                "allocation_id": str(ent["allocation_id"]),
                "condition": cond, "universe": u, "draw": d,
                "variant": variant, "n_participants": int(ent["n_participants"]),
                "held_scan_count": len(held),
                "selected_alpha_normalized_A": float(meta["selected_alpha_normalized_A"]),
                "achieved_df_A": float(meta["achieved_df_A"]),
                "alpha_normalized_C": float(meta["alpha_normalized_C"]),
                "achieved_df_C": float(meta["achieved_df_C"]),
                "target_rel_error_C": float(meta["target_rel_error_C"]),
                "rank": int(meta["rank"]),
                "positive_rank": int(meta["effective_rank"]["positive_rank"]),
                "participation_ratio": float(meta["effective_rank"]["participation_ratio"]),
                "entropy_erank": float(meta["effective_rank"]["entropy_erank"]),
                "inner_fold_best_agrees_fraction": float(meta["inner_fold_best_agrees_fraction"]),
                "alpha_upper_boundary_hit_A": bool(meta["alpha_upper_boundary_hit_A"]),
                "alpha_historical_upper_boundary_hit_A": bool(meta["alpha_historical_upper_boundary_hit_A"]),
                "alpha_lower_boundary_hit_A": bool(meta["alpha_lower_boundary_hit_A"]),
                "residual_ess_k10_over_T_held_mean_A": float(meta["arm_ess"]["A"]["residual_ess_k10_over_T_held_mean"]),
                "residual_ess_k10_over_T_held_mean_C": float(meta["arm_ess"]["C"]["residual_ess_k10_over_T_held_mean"]),
            })
        if (ent_idx + 1) % 12 == 0:
            print(f"progress {ent_idx + 1}/{len(entries)} entries fits_executed={fits_executed} resumed={records_resumed}", flush=True)

    # Validate complete fill.
    for metric in METRICS:
        for cond in ("A", "B", "C"):
            for variant in e4.PRIMARY_VARIANTS.values():
                for arm in e4.ARMS:
                    if not np.isfinite(arrays[metric][cond][variant][arm]).all():
                        raise e4.E4Error(f"incomplete condition array {cond}/{variant}/{arm}/{metric}")

    # Build public summaries.
    condition_summaries = {}
    diagnostics = {}
    for cond in ("A", "B", "C"):
        for fam in e4.PRIMARY_REPRESENTATIONS:
            variant = e4.PRIMARY_VARIANTS[fam]
            for arm in e4.ARMS:
                key = f"{cond}|{variant}|{arm}"
                condition_summaries[key] = {}
                for metric in METRICS:
                    condition_summaries[key][metric] = _summary_from_draw_participant(arrays[metric][cond][variant][arm])
                subset = [m for m in record_meta_all if m["condition"] == cond and m["variant"] == variant]
                diagnostics[key] = {
                    "n_fit_states": len(subset),
                    "selected_alpha_normalized_A": _diag_summary([m["selected_alpha_normalized_A"] for m in subset]),
                    "achieved_df_A": _diag_summary([m["achieved_df_A"] for m in subset]),
                    "alpha_normalized_C": _diag_summary([m["alpha_normalized_C"] for m in subset]),
                    "achieved_df_C": _diag_summary([m["achieved_df_C"] for m in subset]),
                    "target_rel_error_C_max": float(max(m["target_rel_error_C"] for m in subset)),
                    "rank": _diag_summary([m["rank"] for m in subset]),
                    "positive_rank": _diag_summary([m["positive_rank"] for m in subset]),
                    "participation_ratio": _diag_summary([m["participation_ratio"] for m in subset]),
                    "entropy_erank": _diag_summary([m["entropy_erank"] for m in subset]),
                    "inner_fold_best_agrees_fraction": _diag_summary([m["inner_fold_best_agrees_fraction"] for m in subset]),
                    "alpha_upper_boundary_1e5_rate": float(np.mean([m["alpha_upper_boundary_hit_A"] for m in subset])),
                    "alpha_historical_upper_boundary_1e3_rate": float(np.mean([m["alpha_historical_upper_boundary_hit_A"] for m in subset])),
                    "alpha_lower_boundary_1e-7_rate": float(np.mean([m["alpha_lower_boundary_hit_A"] for m in subset])),
                    "residual_ess_k10_over_T_held_mean_A": _diag_summary([m["residual_ess_k10_over_T_held_mean_A"] for m in subset]),
                    "residual_ess_k10_over_T_held_mean_C": _diag_summary([m["residual_ess_k10_over_T_held_mean_C"] for m in subset]),
                }
    # Gains and interactions vs C1.
    gains = {}
    interactions = {}
    for metric in METRICS:
        for fam in e4.PRIMARY_REPRESENTATIONS:
            variant = e4.PRIMARY_VARIANTS[fam]
            for arm in e4.ARMS:
                for pair in (("A", "B"), ("B", "C"), ("A", "C")):
                    gname = f"{pair[0]}-{pair[1]}"
                    diff = arrays[metric][pair[0]][variant][arm] - arrays[metric][pair[1]][variant][arm]
                    participant_vals = diff.mean(axis=0)
                    key = f"{gname}|{variant}|{arm}"
                    s = _summary_from_draw_participant(diff)
                    gains[f"{metric}|{key}"] = s | {
                        "condition_left": pair[0], "condition_right": pair[1],
                        "representation": fam, "variant": variant, "arm": arm, "metric": metric,
                        "gain_mean": float(s["mean"]),
                    }
                    if fam != "C1":
                        ref_diff = arrays[metric][pair[0]]["C1_ordered"][arm] - arrays[metric][pair[1]]["C1_ordered"][arm]
                        inter_arr = diff - ref_diff
                        s2 = _summary_from_draw_participant(inter_arr)
                        interactions[f"{metric}|{gname}|{fam}|{arm}"] = s2 | {
                            "gain": gname, "representation": fam, "variant": variant, "arm": arm, "metric": metric,
                            "reference_representation": "C1", "interaction_mean": float(s2["mean"]),
                        }
    # ESS summaries per condition and per representation/arm.
    ess_by_condition = {}
    for cond in ("A", "B", "C"):
        es = [target_ess_by_entry[e["allocation_id"]] for e in entries if e["condition"] == cond]
        ess_by_condition[cond] = {
            "condition_mean_sum_within_block_ess": _diag_summary([x["condition_mean_sum_within_block_ess"] for x in es]),
            "condition_mean_within_block_ess_over_length": _diag_summary([x["condition_mean_within_block_ess_over_length"] for x in es]),
        }
    full501_ess = {
        "n_scans": len(full_ess_rows),
        "ess_over_T_mean": _diag_summary([x["ess_over_T_mean"] for x in full_ess_rows]),
        "constant_roi_count_total": int(sum(x["constant_roi_count"] for x in full_ess_rows)),
    }
    # Write public-safe TEMPORAL_BLOCK_RESULTS.csv.
    public_dir = e4.public_dir()
    csv_path = public_dir / "TEMPORAL_BLOCK_RESULTS.csv"
    fields = [
        "row_type", "condition_or_gain", "representation", "variant", "arm", "metric",
        "comparison_reference", "budget", "n_participants", "mean", "sd_sample", "min", "max", "median",
        "negative_count", "positive_count", "zero_count", "bootstrap_ci_low", "bootstrap_ci_high",
        "bootstrap_seed", "bootstrap_resamples", "draw_sd_sample", "inner_fold_agreement_mean",
        "alpha_normalized_mean", "achieved_df_mean", "alpha_upper_boundary_1e5_rate",
        "alpha_historical_upper_boundary_1e3_rate", "alpha_lower_boundary_1e-7_rate",
        "positive_rank_mean", "participation_ratio_mean", "entropy_erank_mean",
        "block_length_frames", "n_blocks_per_participant", "min_block_start_frame", "max_block_end_frame",
        "min_history_separation_frames", "history_overlap_count", "target_ess_allocated_k10_mean",
        "residual_ess_k10_over_T_held_mean",
    ]
    rows_out = []
    # Layout constants from public manifest.
    layout = manifest["block_layout"]["position_starts"]
    cond_layout = {
        "A": {"block_length_frames": 240, "n_blocks_per_participant": 1, "min_block_start_frame": 0, "max_block_end_frame": 500},
        "B": {"block_length_frames": 80, "n_blocks_per_participant": 3,
              "min_block_start_frame": layout["early"], "max_block_end_frame": layout["late"] + 79},
        "C": {"block_length_frames": 80, "n_blocks_per_participant": 1,
              "min_block_start_frame": layout["early"], "max_block_end_frame": layout["late"] + 79},
    }
    min_sep = manifest["block_layout"]["condition_B_pairwise_separation_example"]["frame_start_difference"]
    def _row_common(row_type, name, fam, variant, arm, metric, ref, mean, sd, mn, mx, med, neg, pos, zero,
                    lo, hi, draw_sd, diag, cond_for_layout, extra_ess):
        d = diag.get(f"{arm}") or {}
        return {
            "row_type": row_type, "condition_or_gain": name, "representation": fam, "variant": variant,
            "arm": arm, "metric": metric, "comparison_reference": ref, "budget": 720, "n_participants": 12,
            "mean": mean, "sd_sample": sd, "min": mn, "max": mx, "median": med,
            "negative_count": neg, "positive_count": pos, "zero_count": zero,
            "bootstrap_ci_low": lo, "bootstrap_ci_high": hi, "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "draw_sd_sample": draw_sd,
            "inner_fold_agreement_mean": d.get("inner_fold_best_agrees_fraction", {}).get("mean") if arm == "A" else None,
            "alpha_normalized_mean": d.get("selected_alpha_normalized_A" if arm == "A" else "alpha_normalized_C", {}).get("mean"),
            "achieved_df_mean": d.get("achieved_df_A" if arm == "A" else "achieved_df_C", {}).get("mean"),
            "alpha_upper_boundary_1e5_rate": d.get("alpha_upper_boundary_1e5_rate") if arm == "A" else None,
            "alpha_historical_upper_boundary_1e3_rate": d.get("alpha_historical_upper_boundary_1e3_rate") if arm == "A" else None,
            "alpha_lower_boundary_1e-7_rate": d.get("alpha_lower_boundary_1e-7_rate") if arm == "A" else None,
            "positive_rank_mean": d.get("positive_rank", {}).get("mean"),
            "participation_ratio_mean": d.get("participation_ratio", {}).get("mean"),
            "entropy_erank_mean": d.get("entropy_erank", {}).get("mean"),
            "block_length_frames": cond_layout[cond_for_layout]["block_length_frames"],
            "n_blocks_per_participant": cond_layout[cond_for_layout]["n_blocks_per_participant"],
            "min_block_start_frame": cond_layout[cond_for_layout]["min_block_start_frame"],
            "max_block_end_frame": cond_layout[cond_for_layout]["max_block_end_frame"],
            "min_history_separation_frames": min_sep if cond_for_layout == "B" else None,
            "history_overlap_count": 0,
            "target_ess_allocated_k10_mean": ess_by_condition[cond_for_layout]["condition_mean_sum_within_block_ess"]["mean"],
            "residual_ess_k10_over_T_held_mean": extra_ess,
        }
    for cond in ("A", "B", "C"):
        for fam in e4.PRIMARY_REPRESENTATIONS:
            variant = e4.PRIMARY_VARIANTS[fam]
            for arm in e4.ARMS:
                key = f"{cond}|{variant}|{arm}"
                diag_arm = {arm: diagnostics[key]}
                for metric in METRICS:
                    s = condition_summaries[key][metric]
                    ess_val = diagnostics[key][f"residual_ess_k10_over_T_held_mean_{arm}"]["mean"]
                    rows_out.append(_row_common(
                        "condition", cond, fam, variant, arm, metric, "none",
                        s["mean"], s["sd_sample"], s["min"], s["max"], s["median"],
                        s["negative_count"], s["positive_count"], s["zero_count"],
                        s["bootstrap_ci_low"], s["bootstrap_ci_high"], s["draw_sd_sample"],
                        diag_arm, cond, ess_val,
                    ))
    for metric in METRICS:
        for fam in e4.PRIMARY_REPRESENTATIONS:
            variant = e4.PRIMARY_VARIANTS[fam]
            for arm in e4.ARMS:
                for pair in (("A", "B"), ("B", "C"), ("A", "C")):
                    gname = f"{pair[0]}-{pair[1]}"
                    s = gains[f"{metric}|{gname}|{variant}|{arm}"]
                    rows_out.append(_row_common(
                        "gain", gname, fam, variant, arm, metric, f"NMSE_{pair[0]}_minus_NMSE_{pair[1]}" if metric == "common_reference_nmse" else f"{metric}_{pair[0]}_minus_{pair[1]}",
                        s["mean"], s["sd_sample"], s["min"], s["max"], s["median"],
                        s["negative_count"], s["positive_count"], s["zero_count"],
                        s["bootstrap_ci_low"], s["bootstrap_ci_high"], s["draw_sd_sample"],
                        {arm: diagnostics[f"{pair[0]}|{variant}|{arm}"]}, pair[0], None,
                    ))
                    if fam != "C1":
                        s2 = interactions[f"{metric}|{gname}|{fam}|{arm}"]
                        rows_out.append(_row_common(
                            "interaction_vs_C1", gname, fam, variant, arm, metric, "C1",
                            s2["mean"], s2["sd_sample"], s2["min"], s2["max"], s2["median"],
                            s2["negative_count"], s2["positive_count"], s2["zero_count"],
                            s2["bootstrap_ci_low"], s2["bootstrap_ci_high"], s2["draw_sd_sample"],
                            {arm: diagnostics[f"{pair[0]}|{variant}|{arm}"]}, pair[0], None,
                        ))
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows_out:
            w.writerow({k: r.get(k) for k in fields})

    # Public results JSON.
    results = {
        "schema": "icme-r2b-r4-e4-results-v1",
        "stage": "ICME-R2B-R4_E4",
        "status": "E4_PRODUCTION_COMPLETE_PENDING_INDEPENDENT_REPLAY",
        "public_safe_results": True,
        "config_sha256": e4.sha256_file(config_path),
        "public_manifest_sha256": e4.sha256_file(pub_manifest_path),
        "qualification_receipt_sha256": e4.sha256_file(public_dir / "ICME_R2B_R4_E4_QUALIFICATION_RECEIPT.json"),
        "matrix_counts": {
            "outer_fit_states": len(record_meta_all),
            "arm_configurations": len(record_meta_all) * 2,
            "representations": list(e4.PRIMARY_VARIANTS.values()),
            "conditions": ["A", "B", "C"],
            "universes": e4.UNIVERSES,
            "draws": e4.DRAWS,
            "fits_executed_this_invocation": fits_executed,
            "records_resumed": records_resumed,
            "held_scan_predictions_scored": scan_predictions_scored,
        },
        "design_geometry": manifest["block_layout"],
        "block_starts_positions": layout,
        "temporal_diagnostics": {
            "condition_layout": cond_layout,
            "condition_B_min_history_separation_frames": min_sep,
            "history_overlap_count_all_conditions": 0,
            "target_ess_allocated_k10": ess_by_condition,
            "target_ess_full501": full501_ess,
        },
        "condition_summaries": condition_summaries,
        "diagnostics_by_condition_representation_arm": diagnostics,
        "gains": gains,
        "interactions_vs_C1": interactions,
        "bootstrap": {
            "unit": "participant_cluster_descriptive",
            "seed": BOOTSTRAP_SEED,
            "resamples": BOOTSTRAP_RESAMPLES,
            "independent_unit_note": "12 discovery participants; draws/blocks/seeds are not independent participants; shared training-core limitation preserved",
        },
        "limitations": [
            "Exploratory discovery-cohort matched-temporal-block experiment; does not establish complete independence or causal isolation.",
            "Conditions A/B/C use the same 12 discovery participants, 4 overlapping outer-fit universes and shared training cores; participant-cluster bootstrap is descriptive only.",
            "Condition B concatenates separated blocks within one scan; 16-s EEG histories are disjoint across blocks but full-record preprocessing/filtering dependence remains.",
            "Condition A equals frozen P6-B1 B720 N3 allocations and is verified against historical stored records; B/C are new temporal-block designs.",
            "No external validation, no locked-test access, no development access, no neural training, no new feature extraction.",
        ],
    }
    e4.write_json(public_dir / "ICME_R2B_R4_E4_RESULTS.json", results)
    # Private condition arrays for later uncertainty / verification.
    priv_npz = priv / "e4" / "e4_condition_arrays_private.npz"
    flat = {}
    for metric in METRICS:
        for cond in ("A", "B", "C"):
            for variant in e4.PRIMARY_VARIANTS.values():
                for arm in e4.ARMS:
                    flat[f"{metric}|{cond}|{variant}|{arm}"] = arrays[metric][cond][variant][arm]
    np.savez_compressed(priv_npz, **flat)
    os.chmod(priv_npz, 0o600)
    e4.write_json(
        priv / "e4" / "e4_record_metadata_private.json",
        {
            "schema": "icme-r2b-r4-e4-record-metadata-private-v1",
            "records": record_meta_all,
            "target_ess_by_entry": target_ess_by_entry,
        },
        mode=0o600,
    )
    # Resource accounting.
    priv_bytes = 0
    priv_files = 0
    if (priv / "e4").is_dir():
        for dp, _, fn in os.walk(priv / "e4"):
            for name in fn:
                p = Path(dp) / name
                if p.is_file():
                    priv_files += 1
                    priv_bytes += p.stat().st_size
    cpu_s = float(time.process_time())
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    wall = float(time.time() - t0)
    receipt = {
        "schema": "icme-r2b-r4-e4-execution-receipt-v1",
        "stage": "ICME-R2B-R4_E4",
        "decision": "E4_PRODUCTION_EXECUTION_COMPLETE_PENDING_INDEPENDENT_REPLAY",
        "frozen_manifest_hash_verified": True,
        "qualification_gate_verified": True,
        "counts": results["matrix_counts"],
        "public_outputs": {
            "results_json": "ICME_R2B_R4_E4_RESULTS.json",
            "temporal_block_results_csv": "TEMPORAL_BLOCK_RESULTS.csv",
        },
        "resource_accounting": {
            "wall_seconds": wall,
            "process_cpu_seconds": cpu_s,
            "max_rss_kb": rss,
            "private_e4_files": priv_files,
            "private_e4_apparent_bytes": priv_bytes,
            "prediction_arrays_private_not_in_git": True,
        },
        "runtime": {"wall_seconds": wall},
    }
    e4.write_json(public_dir / "ICME_R2B_R4_E4_EXECUTION_RECEIPT.json", receipt)
    print(json.dumps({"decision": receipt["decision"], "fits_executed": fits_executed, "resumed": records_resumed,
                      "wall_seconds": wall, "cpu_seconds": cpu_s}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

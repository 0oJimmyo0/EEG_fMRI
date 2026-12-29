#!/usr/bin/env python
"""D0 T1 retrospective regularization and prediction-quality diagnostics.

Read-only, bounded retrospective analysis of the existing verified T1-E private
archives. It never fits a model, never regenerates features, and never opens
development or locked-test arrays. It reads only the training-role artifacts
referenced by the sealed T1 private manifest.

The script intentionally re-implements metric definitions derived from
pilot/transfer/t1/verify_archive.py so that its numbers can be checked against
the published T1-E participant-macro summary within a strict tolerance.

Outputs:
  --outdir/t1_selection_diagnostics.json
  --outdir/t1_prediction_diagnostics.json
  --outdir/t1_feature_diagnostics.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.signal import butter, filtfilt

TR_SECONDS = 2.1
FS_HZ = 1.0 / TR_SECONDS
SPECTRAL_BANDS = (
    (0.0, 0.05, "0_00_0_05"),
    (0.05, 0.10, "0_05_0_10"),
    (0.10, 0.15, "0_10_0_15"),
    (0.15, FS_HZ / 2 + 1e-12, "0_15_nyquist"),
)
BASE_FAMILIES = (
    "band_power",
    "covariance",
    "pretrained_cbramod",
    "random_cbramod",
    "pretrained_labram",
)
REPORT_PATHWAYS = (
    "direct",
    "native_then_filter",
    "direct_fixed_native_hyperparameters",
)


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    return value


def target_q(y: np.ndarray, cutoff: float) -> np.ndarray:
    if cutoff == 0:
        return np.asarray(y, dtype=np.float64).copy()
    b, a = butter(5, cutoff / (FS_HZ / 2), btype="low", analog=False, output="ba")
    return filtfilt(b, a, np.asarray(y, dtype=np.float64), axis=0,
                    padtype="odd", padlen=None, method="pad")


def exact_metrics(prediction: np.ndarray, target: np.ndarray, mean: np.ndarray,
                  variance: np.ndarray) -> dict:
    """Exact T1-E metric definitions (mirrors transfer/t1/verify_archive.py)."""
    p = np.asarray(prediction, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64)
    var = np.asarray(variance, dtype=np.float64)
    if p.shape != y.shape or p.ndim != 2 or p.shape[1] != 64:
        raise ValueError("prediction/target shape invalid")
    if mu.shape != (64,) or var.shape != (64,) or np.any(var <= 1e-12):
        raise ValueError("normalization invalid")
    residual = y - p
    mse_roi = np.mean(residual * residual, axis=0)
    eval_mean = np.mean(y, axis=0)
    eval_ss = np.sum((y - eval_mean) ** 2, axis=0)
    train_ss = np.sum((y - mu) ** 2, axis=0)
    if np.any(eval_ss <= 1e-12) or np.any(train_ss <= 1e-12):
        raise ValueError("R2 denominator invalid")
    pc = p - p.mean(axis=0)
    yc = y - eval_mean
    den = np.sqrt(np.sum(pc * pc, axis=0) * eval_ss)
    corr = np.divide(np.sum(pc * yc, axis=0), den,
                     out=np.zeros(64, dtype=np.float64), where=den > 1e-12)
    frequencies = np.fft.rfftfreq(len(residual), d=TR_SECONDS)
    power = np.abs(np.fft.rfft(residual, axis=0)) ** 2 / len(residual)
    spectral = {}
    for low, high, name in SPECTRAL_BANDS:
        mask = (frequencies >= low) & (frequencies < high)
        spectral[f"residual_spectral_energy_{name}"] = float(power[mask].sum(axis=0).mean())
    return {
        "mse": float(mse_roi.mean()),
        "roi_mse": mse_roi,
        "normalized_mse": float(np.mean(mse_roi / var)),
        "rmse": float(np.sqrt(mse_roi.mean())),
        "pearson_r": float(corr.mean()),
        "roi_pearson_r": corr,
        "r2_evaluation_mean": float(np.mean(1.0 - np.sum(residual * residual, axis=0) / eval_ss)),
        "r2_training_mean": float(np.mean(1.0 - np.sum(residual * residual, axis=0) / train_ss)),
        "target_variance": float(np.var(y, axis=0).mean()),
        "residual_variance": float(np.var(residual, axis=0).mean()),
        "prediction_variance": float(np.var(p, axis=0).mean()),
        "bias": float(np.mean(p - y)),
        **spectral,
    }


def calibration_stats(prediction: np.ndarray, target: np.ndarray) -> dict:
    """Per-ROI ordinary-least-squares calibration slope/intercept and moments."""
    p = np.asarray(prediction, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    pc = p - p.mean(axis=0)
    yc = y - y.mean(axis=0)
    var_p = np.mean(pc * pc, axis=0)
    var_y = np.mean(yc * yc, axis=0)
    cov = np.mean(pc * yc, axis=0)
    slope = np.divide(cov, var_p, out=np.zeros_like(cov), where=var_p > 1e-15)
    intercept = y.mean(axis=0) - slope * p.mean(axis=0)
    sd_p = np.sqrt(var_p)
    sd_y = np.sqrt(var_y)
    return {
        "var_p_roi": var_p,
        "var_y_roi": var_y,
        "cov_roi": cov,
        "slope_roi": slope,
        "intercept_roi": intercept,
        "sd_ratio_roi": np.divide(sd_p, sd_y, out=np.zeros_like(sd_p), where=sd_y > 1e-15),
        "bias_roi": (p - y).mean(axis=0),
    }


# ---------------------------------------------------------------------------
# Selection diagnostics
# ---------------------------------------------------------------------------

def collect_candidate_curves(fold_meta: list[dict]) -> list[dict]:
    curves = []
    for meta in fold_meta:
        fold = int(meta["fold"])
        for curve in meta["candidate_score_curves"]:
            curves.append({
                "fold": fold,
                "family": curve["family"],
                "cutoff_hz": float(curve["cutoff_hz"]),
                "alpha": curve["alpha"],
                "gamma": curve["gamma"],
                "inner_selection": curve["inner_selection"],
            })
    return curves


def analyze_selection(root: Path, worktree: Path, outdir: Path) -> dict:
    t1e = root / ".work/runs/t1-transfer/t1e-output"
    config = json.loads((worktree / "pilot/transfer/TRANSFER_T1_CONFIG.json").read_text())
    alpha_grid = [float(a) for a in config["readout_selection"]["normalized_alpha_grid"]]
    fold_meta = [json.loads((t1e / f"fold-{f:02d}.json").read_text()) for f in range(1, 5)]
    curves = collect_candidate_curves(fold_meta)
    rows = []
    alpha_values_by_family_cutoff: dict[str, list[float]] = {}
    gamma_by_family_cutoff: dict[str, list] = {}
    for c in curves:
        fam, cut, fold = c["family"], c["cutoff_hz"], c["fold"]
        key = f"{fam}|{cut:g}"
        row = {"fold": fold, "family": fam, "cutoff_hz": cut}
        if c["gamma"] is None:
            isel = c["inner_selection"]
            scores = []
            for a in alpha_grid:
                if str(a) not in isel and repr(a) not in isel:
                    # string key formatting may differ; resolve by float value
                    matches = [v for k, v in isel.items()
                               if k != "selected_inner_nmse" and abs(float(k) - a) <= 1e-12 * max(1.0, abs(a))]
                    if len(matches) != 1:
                        raise ValueError(f"alpha key resolution failed for {key} {a}")
                    scores.append(float(matches[0]))
                else:
                    scores.append(float(isel[str(a) if str(a) in isel else repr(a)]))
            scores = np.asarray(scores, dtype=np.float64)
            best_idx = int(np.argmin(scores))
            best = float(scores[best_idx])
            order = np.argsort(scores)
            second = float(scores[order[1]]) if len(scores) > 1 else np.nan
            rel = (scores - best) / best
            row.update({
                "kind": "ridge",
                "selected_alpha": float(c["alpha"]),
                "grid_best_alpha": alpha_grid[best_idx],
                "selected_is_grid_best": bool(abs(alpha_grid[best_idx] - float(c["alpha"])) <= 1e-12),
                "selected_at_lower_boundary": bool(abs(float(c["alpha"]) - min(alpha_grid)) <= 1e-12),
                "selected_at_upper_boundary": bool(abs(float(c["alpha"]) - max(alpha_grid)) <= 1e-12),
                "best_inner_score": best,
                "second_best_inner_score": second,
                "best_to_second_relative_gap": float((second - best) / best) if np.isfinite(second) else None,
                "alphas_within_1pct": int(np.sum(rel <= 0.01)),
                "alphas_within_2pct": int(np.sum(rel <= 0.02)),
                "alphas_within_5pct": int(np.sum(rel <= 0.05)),
                "alpha_scores": scores,
                "alpha_grid": alpha_grid,
                "boundary_lower_score_relative_gap": float((scores[0] - best) / best),
                "boundary_upper_score_relative_gap": float((scores[-1] - best) / best),
            })
        else:
            isel = c["inner_selection"]
            gammas = np.asarray(isel["gamma_candidates"], dtype=np.float64)
            alphas = [float(a) for a in isel["normalized_alphas"]]
            score = np.asarray(isel["participant_macro_roi_macro_nmse"], dtype=np.float64)
            n_g, n_a = len(gammas), len(alphas)
            if score.shape == (n_g, n_a):
                pass
            elif score.shape == (n_a, n_g):
                score = score.T
            else:
                raise ValueError(f"unexpected banded score shape {score.shape} for {key}")
            flat_idx = int(np.argmin(score))
            gi, ai = divmod(flat_idx, n_a)
            gamma = gammas[gi]
            best = float(score[gi, ai])
            flat_sorted = np.sort(score.ravel())
            second = float(flat_sorted[1])
            marginal_alpha = score.min(axis=0)
            a_best = int(np.argmin(marginal_alpha))
            rel = (score - best) / best
            selected = np.asarray(c["gamma"], dtype=np.float64)
            sel_match = bool(np.max(np.abs(selected - gamma)) <= 1e-12)
            alpha_match = bool(abs(float(c["alpha"]) - alphas[ai]) <= 1e-12)
            # Which gamma index matches the runtime selected gamma?
            sel_gi = int(np.argmin(np.max(np.abs(gammas - selected[None, :]), axis=1)))
            row.update({
                "kind": "banded",
                "selected_alpha": float(c["alpha"]),
                "grid_best_alpha": alphas[ai],
                "selected_gamma": selected,
                "grid_best_gamma": gamma,
                "selected_matches_grid_argmin_gamma": sel_match,
                "selected_matches_grid_argmin_alpha": alpha_match,
                "selected_gamma_index": sel_gi,
                "grid_best_gamma_index": gi,
                "selected_gamma_simplex_sum": float(selected.sum()),
                "selected_gamma_min_component": float(selected.min()),
                "selected_gamma_components_below_1e-3": int(np.sum(selected < 1e-3)),
                "selected_gamma_components_below_1e-6": int(np.sum(selected < 1e-6)),
                "gamma_candidate_min_component": float(gammas.min()),
                "gamma_candidate_min_component_exact_zero_count": int(np.sum(gammas == 0.0)),
                "gamma_candidate_near_vertex_count_below_1e-6": int(np.sum(gammas < 1e-6)),
                "best_inner_score": best,
                "second_best_candidate_score": second,
                "best_to_second_relative_gap": float((second - best) / best),
                "candidates_within_1pct": int(np.sum(rel <= 0.01)),
                "candidates_within_2pct": int(np.sum(rel <= 0.02)),
                "candidates_within_5pct": int(np.sum(rel <= 0.05)),
                "total_candidates": int(score.size),
                "alpha_marginal_best": alphas[a_best],
                "alpha_marginal_best_matches_selected_alpha": bool(abs(alphas[a_best] - float(c["alpha"])) <= 1e-12),
                "alpha_marginal_relative_gap_to_selected": float((marginal_alpha[a_best] - best) / best),
                "alpha_marginal_best_to_second_relative_gap": float(
                    (np.sort(marginal_alpha)[1] - marginal_alpha[a_best]) / marginal_alpha[a_best]),
                "alphas_within_1pct_of_marginal_best": int(np.sum(
                    (marginal_alpha - marginal_alpha[a_best]) / marginal_alpha[a_best] <= 0.01)),
                "selected_at_lower_boundary": bool(abs(float(c["alpha"]) - min(alphas)) <= 1e-12),
                "selected_at_upper_boundary": bool(abs(float(c["alpha"]) - max(alphas)) <= 1e-12),
                "lower_boundary_marginal_relative_gap": float((marginal_alpha[0] - marginal_alpha[a_best]) / marginal_alpha[a_best]),
                "upper_boundary_marginal_relative_gap": float((marginal_alpha[-1] - marginal_alpha[a_best]) / marginal_alpha[a_best]),
                "alpha_marginal_scores": marginal_alpha,
                "alpha_grid": alphas,
                "gamma_candidates_shape": list(gammas.shape),
            })
        rows.append(row)
        alpha_values_by_family_cutoff.setdefault(key, []).append(float(c["alpha"]))
        if c["gamma"] is not None:
            gamma_by_family_cutoff.setdefault(key, []).append([float(v) for v in c["gamma"]])

    # Aggregate summaries
    agg = {}
    for key in sorted(alpha_values_by_family_cutoff):
        vals = alpha_values_by_family_cutoff[key]
        agg[key] = {
            "selected_alphas_across_folds": vals,
            "unique_selected_alphas": sorted(set(vals)),
            "n_distinct_alphas": len(set(vals)),
            "n_at_lower_boundary": int(sum(abs(v - min(alpha_grid)) <= 1e-12 for v in vals)),
            "n_at_upper_boundary": int(sum(abs(v - max(alpha_grid)) <= 1e-12 for v in vals)),
        }
        if key in gamma_by_family_cutoff:
            gm = np.asarray(gamma_by_family_cutoff[key], dtype=np.float64)
            agg[key]["selected_gamma_matrix_folds_x_blocks"] = gm
            agg[key]["block_mean_gamma"] = gm.mean(axis=0)
            agg[key]["block_min_gamma"] = gm.min(axis=0)
            agg[key]["block_max_gamma"] = gm.max(axis=0)
            agg[key]["fraction_folds_component_below_1e-4"] = (gm < 1e-4).mean(axis=0)
            agg[key]["fraction_folds_component_below_1e-2"] = (gm < 1e-2).mean(axis=0)
            agg[key]["n_distinct_selected_gamma_vectors"] = len({tuple(np.round(r, 12)) for r in gm})
    # Family-level curve shape summaries
    shape = {}
    for row in rows:
        fam_key = f"{row['family']}|{row['cutoff_hz']:g}"
        shape.setdefault(fam_key, []).append({
            "fold": row["fold"],
            "selected_alpha": row["selected_alpha"],
            "selected_at_upper_boundary": row["selected_at_upper_boundary"],
            "selected_at_lower_boundary": row["selected_at_lower_boundary"],
            "best_to_second_relative_gap": row["best_to_second_relative_gap"],
            "within_1pct": row.get("alphas_within_1pct", row.get("candidates_within_1pct")),
            "within_2pct": row.get("alphas_within_2pct", row.get("candidates_within_2pct")),
            "within_5pct": row.get("alphas_within_5pct", row.get("candidates_within_5pct")),
            "boundary_lower_relative_gap": row.get(
                "boundary_lower_score_relative_gap", row.get("lower_boundary_marginal_relative_gap")),
            "boundary_upper_relative_gap": row.get(
                "boundary_upper_score_relative_gap", row.get("upper_boundary_marginal_relative_gap")),
            "selected_gamma": row.get("selected_gamma"),
            "alpha_grid": row.get("alpha_grid"),
            "alpha_marginal_scores": row.get("alpha_marginal_scores", row.get("alpha_scores")),
        })
    result = {
        "schema": "eeg-fmri.d0.t1-selection-diagnostics.v1",
        "alpha_grid": alpha_grid,
        "rows": rows,
        "aggregate_by_family_cutoff": agg,
        "curve_shape_by_family_cutoff": shape,
    }
    (outdir / "t1_selection_diagnostics.json").write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n")
    return result


# ---------------------------------------------------------------------------
# Prediction diagnostics
# ---------------------------------------------------------------------------

def participant_macro_rows(rows: list[dict], keys: list[str]) -> dict:
    by_person: dict[str, list[dict]] = {}
    for row in rows:
        by_person.setdefault(row["participant"], []).append(row)
    out = {}
    for k in keys:
        per_person = {p: float(np.mean([r[k] for r in rs])) for p, rs in by_person.items()}
        out[k] = float(np.mean([per_person[p] for p in sorted(per_person)]))
    return out


def analyze_predictions(root: Path, outdir: Path) -> dict:
    t1e = root / ".work/runs/t1-transfer/t1e-output"
    summary = json.loads((t1e / "summary.json").read_text())
    scalar_keys = ["mse", "normalized_mse", "rmse", "pearson_r", "r2_evaluation_mean",
                   "r2_training_mean", "target_variance", "residual_variance",
                   "prediction_variance", "bias",
                   "residual_spectral_energy_0_00_0_05",
                   "residual_spectral_energy_0_05_0_10",
                   "residual_spectral_energy_0_10_0_15",
                   "residual_spectral_energy_0_15_nyquist"]
    all_records = []
    sha_checks = []
    for fold in range(1, 5):
        meta = json.loads((t1e / f"fold-{fold:02d}.json").read_text())
        arr_path = t1e / f"fold-{fold:02d}.npz"
        actual_sha = sha256_file(arr_path)
        sha_checks.append({"fold": fold, "matches": actual_sha == meta["array_sha256"]})
        if actual_sha != meta["array_sha256"]:
            raise ValueError(f"fold {fold} array hash mismatch")
        with np.load(arr_path, allow_pickle=False) as z:
            for rec in meta["records"]:
                if rec["family"] in ("training_mean", "strongest_conventional"):
                    continue
                pred = np.asarray(z[rec["prediction_key"]], dtype=np.float64)
                target_full = np.asarray(z[rec["target_key"]], dtype=np.float64)
                indices = np.asarray(z[rec["frame_indices_key"]], dtype=np.int64)
                mean = np.asarray(z[rec["train_mean_key"]], dtype=np.float64)
                variance = np.asarray(z[rec["train_variance_key"]], dtype=np.float64)
                support = np.arange(33, 534, dtype=np.int64)
                q = float(rec["cutoff_hz"])
                yq = target_q(target_full, q)
                if len(indices) == 567:
                    if not np.array_equal(indices, np.arange(567)):
                        raise ValueError("full-scan frames not in native order")
                    pred = pred[support]
                    target = yq[support]
                elif len(indices) == 501:
                    if not np.array_equal(indices, support):
                        raise ValueError("shift-control support mismatch")
                    target = yq[indices]
                else:
                    raise ValueError("unexpected frame-index length")
                if pred.shape != target.shape or pred.shape != (501, 64):
                    raise ValueError("unexpected scored shape")
                m = exact_metrics(pred, target, mean, variance)
                cal = calibration_stats(pred, target)
                row = {
                    "fold": fold,
                    "family": rec["family"],
                    "cutoff_hz": float(rec["cutoff_hz"]),
                    "pathway": rec["pathway"],
                    "participant": rec["participant"],
                    "scan_id": rec["scan_id"],
                    "alpha": rec["alpha"],
                    "gamma": rec["gamma"],
                    "selected_from_family": rec.get("selected_from_family"),
                    "metrics": {k: m[k] for k in scalar_keys},
                    "roi_mse": m["roi_mse"],
                    "roi_pearson_r": m["roi_pearson_r"],
                    "calibration": {
                        "var_p_roi": cal["var_p_roi"],
                        "var_y_roi": cal["var_y_roi"],
                        "cov_roi": cal["cov_roi"],
                        "slope_roi": cal["slope_roi"],
                        "intercept_roi": cal["intercept_roi"],
                        "sd_ratio_roi": cal["sd_ratio_roi"],
                        "bias_roi": cal["bias_roi"],
                    },
                }
                all_records.append(row)

    # Aggregate by family/cutoff/pathway
    groups: dict[tuple[str, float, str], list[dict]] = {}
    for row in all_records:
        groups.setdefault((row["family"], row["cutoff_hz"], row["pathway"]), []).append(row)

    agg = {}
    replay_diffs = {"normalized_mse": 0.0, "pearson_r": 0.0}
    for (fam, cut, pathway), rows in sorted(groups.items()):
        agg_key = f"{fam}|{cut:g}|{pathway}"
        macro = participant_macro_rows(
            [{"participant": r["participant"], **r["metrics"]} for r in rows], scalar_keys)
        # Calibration macros
        cal_macro = {}
        for ck in ("var_p_roi", "var_y_roi", "cov_roi", "slope_roi", "bias_roi", "sd_ratio_roi"):
            per_person = {}
            for p in sorted({r["participant"] for r in rows}):
                vals = [r["calibration"][ck] for r in rows if r["participant"] == p]
                per_person[p] = np.mean(np.stack(vals, axis=0), axis=0)
            cal_macro[ck] = np.mean(np.stack([per_person[p] for p in sorted(per_person)], axis=0), axis=0)
        agg[agg_key] = {
            "n_scans": len(rows),
            "n_participants": len({r["participant"] for r in rows}),
            "alpha_by_fold": {str(f): sorted({r["alpha"] for r in rows if r["fold"] == f})
                              for f in range(1, 5)},
            "gamma_by_fold": {str(f): [r["gamma"] for r in rows if r["fold"] == f][:1]
                              for f in range(1, 5)},
            "metrics_participant_macro": macro,
            "calibration_participant_macro": {
                "mean_var_p": float(np.mean(cal_macro["var_p_roi"])),
                "mean_var_y": float(np.mean(cal_macro["var_y_roi"])),
                "mean_cov": float(np.mean(cal_macro["cov_roi"])),
                "mean_slope": float(np.mean(cal_macro["slope_roi"])),
                "median_slope": float(np.median(cal_macro["slope_roi"])),
                "mean_bias_abs": float(np.mean(np.abs(cal_macro["bias_roi"]))),
                "mean_sd_ratio": float(np.mean(cal_macro["sd_ratio_roi"])),
                "median_sd_ratio": float(np.median(cal_macro["sd_ratio_roi"])),
                "per_roi_slope": cal_macro["slope_roi"],
                "per_roi_sd_ratio": cal_macro["sd_ratio_roi"],
                "per_roi_var_p": cal_macro["var_p_roi"],
                "per_roi_var_y": cal_macro["var_y_roi"],
            },
            "per_roi": {
                "mean_roi_mse": np.mean(np.stack([r["roi_mse"] for r in rows], axis=0), axis=0).tolist(),
                "mean_roi_pearson_r": np.mean(np.stack([r["roi_pearson_r"] for r in rows], axis=0), axis=0).tolist(),
            },
        }
        # Verify against published summary for direct pathway
        skey = f"{fam}|{cut:g}|{pathway}"
        if skey in summary["metrics_participant_macro"]:
            pub = summary["metrics_participant_macro"][skey]
            for mk, rk in (("normalized_mse", "normalized_mse"), ("pearson_r", "pearson_r")):
                replay_diffs[mk] = max(replay_diffs[mk], abs(pub[mk] - macro[mk]))

    # Participant variability (no IDs in public-safe doc, but private JSON keeps)
    participant_var = {}
    for (fam, cut, pathway), rows in sorted(groups.items()):
        agg_key = f"{fam}|{cut:g}|{pathway}"
        by_person = {}
        for r in rows:
            by_person.setdefault(r["participant"], []).append(r["metrics"]["normalized_mse"])
        pn = {p: float(np.mean(v)) for p, v in by_person.items()}
        vals = np.asarray([pn[p] for p in sorted(pn)])
        participant_var[agg_key] = {
            "per_participant_nmse": pn,
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "median": float(np.median(vals)),
            "iqr": [float(np.percentile(vals, 25)), float(np.percentile(vals, 75))],
            "n_below_one": int(np.sum(vals < 1.0)),
        }

    # Paired F1 vs F5 comparisons per participant/scan/ROI (same fold & support)
    def pair_key(row):
        return (row["fold"], row["scan_id"], row["cutoff_hz"], row["pathway"])

    indexed = {pair_key(r): r for r in all_records}
    paired_summary = {}
    for cut in (0.0, 0.15, 0.1, 0.05):
        for pathway in ("direct",):
            pairs = []
            for r in all_records:
                if r["family"] != "F1_band_power" or r["cutoff_hz"] != cut or r["pathway"] != pathway:
                    continue
                other = indexed.get((r["fold"], r["scan_id"], r["cutoff_hz"], r["pathway"]))
                # locate F5 in same fold/scan/cutoff/pathway
                f5 = next((q for q in all_records
                           if q["family"] == "F5_pretrained_cbramod"
                           and q["fold"] == r["fold"] and q["scan_id"] == r["scan_id"]
                           and q["cutoff_hz"] == cut and q["pathway"] == pathway), None)
                if f5 is None:
                    continue
                pairs.append((r, f5))
            if not pairs:
                continue
            per_person_dn = {}
            per_person_dr = {}
            for r1, r5 in pairs:
                p = r1["participant"]
                per_person_dn.setdefault(p, []).append(
                    r5["metrics"]["normalized_mse"] - r1["metrics"]["normalized_mse"])
                per_person_dr.setdefault(p, []).append(
                    r5["metrics"]["pearson_r"] - r1["metrics"]["pearson_r"])
            mean_dn = float(np.mean([np.mean(v) for v in per_person_dn.values()]))
            mean_dr = float(np.mean([np.mean(v) for v in per_person_dr.values()]))
            # ROI-paired decomposition over all pairs
            mse_diff = []
            nmse_diff = []
            r_diff = []
            varp_diff = []
            slope_diff = []
            cov_diff = []
            for r1, r5 in pairs:
                mse_diff.append(r5["metrics"]["mse"] - r1["metrics"]["mse"])
                nmse_diff.append(r5["metrics"]["normalized_mse"] - r1["metrics"]["normalized_mse"])
                r_diff.append(r5["metrics"]["pearson_r"] - r1["metrics"]["pearson_r"])
                varp_diff.append(r5["metrics"]["prediction_variance"] - r1["metrics"]["prediction_variance"])
                cal1, cal5 = r1["calibration"], r5["calibration"]
                slope_diff.append(np.mean(cal5["slope_roi"] - cal1["slope_roi"]))
                cov_diff.append(np.mean(cal5["cov_roi"] - cal1["cov_roi"]))
            # Exact population MSE decomposition from archived per-ROI arrays:
            # MSE = Var(p) + Var(y) - 2 Cov(p,y) + Bias^2
            dec = {k: [] for k in ("dvarp", "dcov", "dbias2", "dmse", "dnmse", "dr")}
            for r1, r5 in pairs:
                c1, c5 = r1["calibration"], r5["calibration"]
                dvarp = float(np.mean(c5["var_p_roi"] - c1["var_p_roi"]))
                dcov = float(np.mean(c5["cov_roi"] - c1["cov_roi"]))
                dbias2 = float(np.mean(c5["bias_roi"] ** 2 - c1["bias_roi"] ** 2))
                dmse = float(r5["metrics"]["mse"] - r1["metrics"]["mse"])
                dnmse = float(r5["metrics"]["normalized_mse"] - r1["metrics"]["normalized_mse"])
                dr = float(r5["metrics"]["pearson_r"] - r1["metrics"]["pearson_r"])
                dec["dvarp"].append(dvarp)
                dec["dcov"].append(dcov)
                dec["dbias2"].append(dbias2)
                dec["dmse"].append(dmse)
                dec["dnmse"].append(dnmse)
                dec["dr"].append(dr)
            mean_dec = {k: float(np.mean(v)) for k, v in dec.items()}
            mean_dec["identity_residual_dmse_minus_terms"] = (
                mean_dec["dmse"] - (mean_dec["dvarp"] - 2.0 * mean_dec["dcov"] + mean_dec["dbias2"]))
            dnmse_roi_arr = np.mean(np.stack([
                (np.asarray(r5["roi_mse"]) - np.asarray(r1["roi_mse"])) for r1, r5 in pairs], axis=0), axis=0)
            dr_roi_arr = np.mean(np.stack([
                (np.asarray(r5["roi_pearson_r"]) - np.asarray(r1["roi_pearson_r"])) for r1, r5 in pairs], axis=0), axis=0)
            paired_summary[f"F1_vs_F5|{cut:g}|{pathway}"] = {
                "n_scan_pairs": len(pairs),
                "n_participants": len(per_person_dn),
                "mean_participant_delta_NMSE_F5_minus_F1": mean_dn,
                "mean_participant_delta_pearson_r_F5_minus_F1": mean_dr,
                "mean_scan_delta_mse_F5_minus_F1": float(np.mean(mse_diff)),
                "mean_scan_delta_nmse_F5_minus_F1": float(np.mean(nmse_diff)),
                "mean_scan_delta_prediction_variance_F5_minus_F1": float(np.mean(varp_diff)),
                "mean_scan_delta_pearson_r_F5_minus_F1": float(np.mean(r_diff)),
                "mean_scan_delta_cov_F5_minus_F1": float(np.mean(cov_diff)),
                "mean_roi_delta_slope_F5_minus_F1": float(np.mean(slope_diff)),
                "participants_F5_lower_NMSE": int(sum(np.mean(v) < 0 for v in per_person_dn.values())),
                "participants_F5_higher_r": int(sum(np.mean(v) > 0 for v in per_person_dr.values())),
                "exact_mse_decomposition": mean_dec,
                "roi_corr_delta_mse_vs_delta_r": float(np.corrcoef(dnmse_roi_arr, dr_roi_arr)[0, 1]),
                "fraction_rois_F5_lower_mse": float(np.mean(dnmse_roi_arr < 0)),
                "fraction_rois_F5_lower_r": float(np.mean(dr_roi_arr < 0)),
            }

    result = {
        "schema": "eeg-fmri.d0.t1-prediction-diagnostics.v1",
        "verification": {
            "fold_array_sha_checks": sha_checks,
            "max_abs_replay_diff_vs_published_summary": replay_diffs,
        },
        "aggregate_by_family_cutoff_pathway": agg,
        "participant_variability": participant_var,
        "paired_F1_vs_F5": paired_summary,
        "private_record_count": len(all_records),
    }
    (outdir / "t1_prediction_diagnostics.json").write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n")
    return result


# ---------------------------------------------------------------------------
# Feature-space diagnostics
# ---------------------------------------------------------------------------

def locate_cbramod(root: Path, scan: str, family: str, expected_sha: str) -> Path:
    candidates = []
    if family == "pretrained_cbramod":
        candidates.append(root / f".work/runs/unebolt-pilot/cbramod-upstream/{scan}.npz")
        candidates.append(root / f".work/runs/primary-cohort-p0/cbramod-missing-retry1/pretrained-{scan}.npz")
    else:
        candidates.append(root / f".work/runs/cbramod-pilot/random-calibration/{scan}.npz")
        candidates.append(root / f".work/runs/primary-cohort-p0/cbramod-missing-retry1/random-{scan}.npz")
        candidates.append(root / f".work/runs/cbramod-pilot/random-development/{scan}.npz")
    for p in candidates:
        if p.is_file() and sha256_file(p) == expected_sha:
            return p
    raise FileNotFoundError(f"no verified cache for {family} {scan}")


def load_base_features(root: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    pm = json.loads((root / ".work/runs/t1-transfer/private-training-manifest-v8.json").read_text())
    scans = sorted(pm["records"].keys())
    blocks = {f: [] for f in BASE_FAMILIES}
    for scan in scans:
        rec = pm["records"][scan]
        pooled_path = root / f".work/runs/stage-d-v1/upstream/{scan}-pooled.npz"
        pooled_sha = rec["features"]["band_power"]["sha256"]
        if sha256_file(pooled_path) != pooled_sha:
            raise ValueError(f"pooled cache hash mismatch {scan}")
        with np.load(pooled_path, allow_pickle=False) as z:
            spectral = np.asarray(z["spectral"])  # (567, 26, 4, 5)
            band = spectral.transpose(0, 2, 1, 3).reshape(len(spectral), -1)
            temporal = np.asarray(z["temporal"]).reshape(len(spectral), -1)
        if band.shape != (567, 520) or temporal.shape != (567, 800):
            raise ValueError("unexpected pooled feature shape")
        blocks["band_power"].append(band.astype(np.float64))
        blocks["pretrained_labram"].append(temporal.astype(np.float64))
        cov_path = root / f".work/runs/s1-rq1-v1/covariance-v1-repair5/features/{scan}.npz"
        if sha256_file(cov_path) != rec["features"]["covariance"]["sha256"]:
            raise ValueError(f"covariance hash mismatch {scan}")
        with np.load(cov_path, allow_pickle=False) as z:
            blocks["covariance"].append(np.asarray(z["features"], dtype=np.float64))
        for fam in ("pretrained_cbramod", "random_cbramod"):
            p = locate_cbramod(root, scan, fam, rec["features"][fam]["sha256"])
            with np.load(p, allow_pickle=False) as z:
                blocks[fam].append(np.asarray(z["features"], dtype=np.float64))
    out = {f: np.concatenate(v, axis=0) for f, v in blocks.items()}
    # Fold scan membership for grouped CV (from fold metadata expected_scan_ids)
    folds = {}
    t1e = root / ".work/runs/t1-transfer/t1e-output"
    for f in range(1, 5):
        meta = json.loads((t1e / f"fold-{f:02d}.json").read_text())
        folds[f] = list(meta["expected_scan_ids"])
    return out, {"scans": scans}, folds


def standardize_columns(X: np.ndarray, mean: np.ndarray | None = None,
                        std: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if mean is None:
        mean = X.mean(axis=0)
    if std is None:
        std = X.std(axis=0, ddof=0)
        std = np.where(std > 1e-12, std, 1.0)
    return (X - mean) / std, mean, std


def spectral_diagnostics(Xs: np.ndarray) -> dict:
    n, d = Xs.shape
    C = (Xs.T @ Xs) / n
    eig = linalg.eigvalsh(C)  # ascending
    eig = np.clip(eig, 0.0, None)
    total = float(eig.sum())
    p = eig / total
    nz = p[p > 0]
    pr = float(total * total / np.sum(eig * eig))
    entropy_rank = float(np.exp(-np.sum(nz * np.log(nz))))
    cum = np.cumsum(eig[::-1]) / total
    def k_for(frac):
        return int(np.searchsorted(cum, frac) + 1)
    return {
        "n_rows": int(n),
        "n_features": int(d),
        "total_standardized_energy": float(np.sum(np.var(Xs, axis=0))),
        "eigen_sum": total,
        "participation_ratio_effective_rank": pr,
        "entropy_effective_rank": entropy_rank,
        "top1_variance_fraction": float(cum[0]),
        "top10_variance_fraction": float(cum[min(9, d - 1)]),
        "top50_variance_fraction": float(cum[min(49, d - 1)]),
        "components_for_90pct_variance": k_for(0.90),
        "components_for_95pct_variance": k_for(0.95),
        "components_for_99pct_variance": k_for(0.99),
        "min_nonzero_eigenvalue": float(eig[eig > 0].min()) if np.any(eig > 0) else 0.0,
        "max_eigenvalue": float(eig.max()),
        "condition_number_top_over_min_positive": float(eig.max() / eig[eig > 0].min()) if np.any(eig > 0) else None,
        "eigenvalues_desc_summary": {
            "top20": eig[::-1][:20].tolist(),
            "median": float(np.median(eig)),
            "bottom5": eig[:5].tolist(),
        },
    }


def canonical_correlations(Xs_a: np.ndarray, Xs_b: np.ndarray,
                           Caa: np.ndarray | None = None,
                           Cbb: np.ndarray | None = None,
                           Cab: np.ndarray | None = None) -> dict:
    n = Xs_a.shape[0]
    if Caa is None:
        Caa = (Xs_a.T @ Xs_a) / n
    if Cbb is None:
        Cbb = (Xs_b.T @ Xs_b) / n
    if Cab is None:
        Cab = (Xs_a.T @ Xs_b) / n
    jitter = 1e-8
    Caa = Caa + jitter * np.eye(Caa.shape[0])
    Cbb = Cbb + jitter * np.eye(Cbb.shape[0])
    La = linalg.cholesky(Caa, lower=True)
    Lb = linalg.cholesky(Cbb, lower=True)
    M = linalg.solve_triangular(La, Cab, lower=True)
    M = linalg.solve_triangular(Lb, M.T, lower=True).T
    s = linalg.svdvals(M)
    s = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)
    r2 = s * s
    return {
        "n_canonical": int(len(s)),
        "top1": float(s[0]) if len(s) else None,
        "top5_mean": float(np.mean(s[:5])),
        "median": float(np.median(s)),
        "mean_rho2": float(np.mean(r2)),
        "fraction_rho2_gt_0.1": float(np.mean(r2 > 0.1)),
        "fraction_rho2_gt_0.5": float(np.mean(r2 > 0.5)),
        "fraction_rho2_gt_0.9": float(np.mean(r2 > 0.9)),
        "top10": s[:10].tolist(),
    }


def grouped_cv_predictability(X_source: np.ndarray, Y_target: np.ndarray,
                              scans: list[str], folds: dict[int, list[str]]) -> dict:
    """Participant-grouped 4-fold out-of-fold linear R^2 predicting Y from X."""
    scan_index = {s: i for i, s in enumerate(scans)}
    n_scans = len(scans)
    rows_per_scan = X_source.shape[0] // n_scans
    # Build scan row slices
    slices = {s: slice(i * rows_per_scan, (i + 1) * rows_per_scan) for i, s in enumerate(scans)}
    alphas = (0.01, 0.1, 1.0, 10.0)
    best_alpha_r2 = {}
    oof_by_alpha = {alpha: np.full_like(Y_target, np.nan, dtype=np.float64) for alpha in alphas}
    for f, held in folds.items():
        train_scans = [s for s in scans if s not in held]
        test_scans = [s for s in scans if s in held]
        tr_idx = np.concatenate([np.arange(slices[s].start, slices[s].stop) for s in train_scans])
        te_idx = np.concatenate([np.arange(slices[s].start, slices[s].stop) for s in test_scans])
        Xtr = X_source[tr_idx]
        Xte = X_source[te_idx]
        Ytr = Y_target[tr_idx]
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0, ddof=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        Xtr_s = (Xtr - mu) / sd
        Xte_s = (Xte - mu) / sd
        ym = Ytr.mean(axis=0)
        Ytr_c = Ytr - ym
        dt = Xtr_s.shape[1]
        C = (Xtr_s.T @ Xtr_s) / len(Xtr_s)
        D = (Xtr_s.T @ Ytr_c) / len(Xtr_s)
        for alpha in alphas:
            coef = linalg.solve(C + alpha * np.eye(dt), D, assume_a="pos")
            oof_by_alpha[alpha][te_idx] = Xte_s @ coef + ym
    ss_tot = np.sum((Y_target - Y_target.mean(axis=0)) ** 2, axis=0)
    for alpha in alphas:
        resid = Y_target - oof_by_alpha[alpha]
        r2 = 1.0 - np.sum(resid * resid, axis=0) / np.where(ss_tot > 1e-12, ss_tot, 1.0)
        best_alpha_r2[alpha] = float(np.mean(r2))
    resid = Y_target - oof_by_alpha[1.0]
    r2_by_feature = 1.0 - np.sum(resid * resid, axis=0) / np.where(ss_tot > 1e-12, ss_tot, 1.0)
    return {
        "mean_R2_across_target_features_by_alpha": best_alpha_r2,
        "alpha1_mean_R2": float(np.mean(r2_by_feature)),
        "alpha1_median_R2": float(np.median(r2_by_feature)),
        "alpha1_q25_R2": float(np.percentile(r2_by_feature, 25)),
        "alpha1_q75_R2": float(np.percentile(r2_by_feature, 75)),
        "alpha1_min_R2": float(np.min(r2_by_feature)),
        "alpha1_max_R2": float(np.max(r2_by_feature)),
        "alpha1_fraction_R2_gt_0.1": float(np.mean(r2_by_feature > 0.1)),
        "alpha1_fraction_R2_gt_0.5": float(np.mean(r2_by_feature > 0.5)),
        "alpha1_fraction_R2_gt_0.9": float(np.mean(r2_by_feature > 0.9)),
    }


def analyze_features(root: Path, outdir: Path) -> dict:
    blocks, meta, folds = load_base_features(root)
    scans = meta["scans"]
    result = {
        "schema": "eeg-fmri.d0.t1-feature-diagnostics.v1",
        "n_scans": len(scans),
        "n_rows_total": int(next(iter(blocks.values())).shape[0]),
        "blocks": {},
        "pairwise_canonical_correlations": {},
        "out_of_fold_predictability": {},
    }
    standardized = {}
    raw_stats = {}
    for fam, X in blocks.items():
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        std = X.std(axis=0, ddof=0)
        std_safe = np.where(std > 1e-12, std, 1.0)
        Xs = (X - mean) / std_safe
        standardized[fam] = Xs
        raw_stats[fam] = {
            "n_features": int(X.shape[1]),
            "raw_total_variance": float(np.sum(var)),
            "raw_mean_feature_variance": float(np.mean(var)),
            "raw_median_feature_variance": float(np.median(var)),
            "raw_min_feature_variance": float(np.min(var)),
            "raw_max_feature_variance": float(np.max(var)),
            "n_near_zero_variance_features_lt_1e-8": int(np.sum(var < 1e-8)),
            "n_features_variance_lt_1e-4": int(np.sum(var < 1e-4)),
            "standardized_total_energy": float(np.sum(Xs.var(axis=0))),
            "standardized_mean_feature_variance": float(np.mean(Xs.var(axis=0))),
        }
        spec = spectral_diagnostics(Xs)
        result["blocks"][fam] = {**raw_stats[fam], "spectrum": spec}
        print(f"[features] {fam}: raw_var_sum={raw_stats[fam]['raw_total_variance']:.4g} "
              f"PR={spec['participation_ratio_effective_rank']:.1f} "
              f"erank={spec['entropy_effective_rank']:.1f}", flush=True)

    families = list(BASE_FAMILIES)
    n_total = standardized[families[0]].shape[0]
    cov_cache = {f: (standardized[f].T @ standardized[f]) / n_total for f in families}
    for i in range(len(families)):
        for j in range(i + 1, len(families)):
            a, b = families[i], families[j]
            cross = (standardized[a].T @ standardized[b]) / n_total
            cc = canonical_correlations(standardized[a], standardized[b],
                                        cov_cache[a], cov_cache[b], cross)
            result["pairwise_canonical_correlations"][f"{a}__vs__{b}"] = cc
            print(f"[features] canonical {a} vs {b}: top1={cc['top1']:.3f} "
                  f"mean_rho2={cc['mean_rho2']:.3f}", flush=True)

    # Combined feature-space spectra
    for combo_name, combo in (
        ("F3_band_power_covariance", ("band_power", "covariance")),
        ("F7_band_power_covariance_pretrained_cbramod",
         ("band_power", "covariance", "pretrained_cbramod")),
        ("F8_band_power_covariance_random_cbramod",
         ("band_power", "covariance", "random_cbramod")),
    ):
        Xc = np.concatenate([standardized[f] for f in combo], axis=1)
        spec = spectral_diagnostics(Xc)
        result["blocks"][combo_name] = {
            "n_features": int(Xc.shape[1]),
            "source_blocks": list(combo),
            "standardized_total_energy": float(np.sum(Xc.var(axis=0))),
            "spectrum": spec,
        }
        print(f"[features] {combo_name}: PR={spec['participation_ratio_effective_rank']:.1f} "
              f"erank={spec['entropy_effective_rank']:.1f}", flush=True)

    # Out-of-fold linear predictability of CBraMod spaces from conventional blocks
    X_conv = np.concatenate([standardized["band_power"], standardized["covariance"]], axis=1)
    for target_fam in ("pretrained_cbramod", "random_cbramod", "pretrained_labram"):
        pred = grouped_cv_predictability(X_conv, standardized[target_fam], scans, folds)
        result["out_of_fold_predictability"][f"{target_fam}_from_band_power_plus_covariance"] = pred
        print(f"[features] OOF predictability {target_fam} from conv: "
              f"mean R2(alpha=1)={pred['alpha1_mean_R2']:.3f} "
              f"median={pred['alpha1_median_R2']:.3f}", flush=True)
    # Band power from covariance (to gauge within-conventional redundancy) and vice versa
    for src, tgt in (("covariance", "band_power"), ("band_power", "covariance")):
        pred = grouped_cv_predictability(standardized[src], standardized[tgt], scans, folds)
        result["out_of_fold_predictability"][f"{tgt}_from_{src}"] = pred
        print(f"[features] OOF predictability {tgt} from {src}: "
              f"mean R2(alpha=1)={pred['alpha1_mean_R2']:.3f}", flush=True)

    (outdir / "t1_feature_diagnostics.json").write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--worktree", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--stages", default="selection,prediction,features")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if "selection" in stages:
        print("[stage] selection diagnostics", flush=True)
        r = analyze_selection(args.root, args.worktree, args.outdir)
        print(f"[stage] selection done: {len(r['rows'])} curves", flush=True)
    if "prediction" in stages:
        print("[stage] prediction diagnostics", flush=True)
        r = analyze_predictions(args.root, args.outdir)
        print("[stage] prediction replay diffs:",
              r["verification"]["max_abs_replay_diff_vs_published_summary"], flush=True)
    if "features" in stages:
        print("[stage] feature diagnostics", flush=True)
        analyze_features(args.root, args.outdir)
        print("[stage] features done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Nested participant-grouped T1 readout runner (array API only).

The CLI deliberately offers synthetic mode only. Real data require a separately
authorized, audited loader and cannot be read by this module.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from core import (
    ALPHAS_NORMALIZED, ROI_COUNT, Scan, apply_target_operator, banded_candidate_scores,
    banded_candidate_scores_cross_operator, banded_candidate_scores_reused_svd,
    common_support, fit_banded_ridge, fit_single_ridge, inner_leave_one_participant_out,
    interaction_did, outer_folds, participant, participant_macro, scan_metrics, training_scale,
    ridge_grid_predictions_cross_operator, ridge_grid_predictions_reused_svd,
    validate_scan_contract, require_exact_endpoint, screening_relative_improvement,
)


FAMILY_BLOCKS = {
    "F1_band_power": ("band_power",),
    "F2_covariance": ("covariance",),
    "F3_band_power_covariance": ("band_power", "covariance"),
    "F4_random_cbramod": ("random_cbramod",),
    "F5_pretrained_cbramod": ("pretrained_cbramod",),
    "F6_pretrained_labram": ("pretrained_labram",),
    "F7_conventional_pretrained_cbramod": ("band_power", "covariance", "pretrained_cbramod"),
    "F8_conventional_random_cbramod": ("band_power", "covariance", "random_cbramod"),
}


@dataclass
class FittedReadout:
    family: str
    block_names: tuple[str, ...]
    scalers: tuple[StandardScaler, ...]
    model: object
    gamma: np.ndarray | None
    frame_count: int

    def predict(self, scan: Scan, indices: np.ndarray) -> np.ndarray:
        blocks = [self.scalers[i].transform(scan.features[name][indices])
                  for i, name in enumerate(self.block_names)]
        if self.gamma is not None:
            blocks = [x * np.sqrt(g) for x, g in zip(blocks, self.gamma, strict=True)]
        return self.model.predict(np.concatenate(blocks, axis=1))


def deterministic_gamma_candidates(n_groups: int, count: int = 64,
                                   seed: int = 20261214) -> np.ndarray:
    if n_groups < 2 or count < 2:
        raise ValueError("banded ridge requires at least two groups and two candidates")
    from core import _himalaya_source
    _himalaya_source()
    from himalaya.kernel_ridge import generate_dirichlet_samples
    return np.asarray(generate_dirichlet_samples(count, n_groups,
                                                  concentration=[0.1, 1.0],
                                                  random_state=seed), dtype=np.float64)


def _concat_targets(scans: Sequence[Scan], targets: Mapping[str, np.ndarray],
                    support: np.ndarray) -> np.ndarray:
    return np.concatenate([targets[s.scan_id][support] for s in scans], axis=0)


def _concat_blocks(scans: Sequence[Scan], block_names: Sequence[str],
                   indices: np.ndarray) -> list[np.ndarray]:
    return [np.concatenate([s.features[name][indices] for s in scans], axis=0)
            for name in block_names]


def _native_then_filter_score(native_prediction: np.ndarray, transformed_target: np.ndarray,
                              native_training_targets: Sequence[np.ndarray], cutoff_hz: float,
                              support: np.ndarray) -> dict:
    """Score Q(predicted native Y) against QY with Q-training-only scales."""
    prediction_q = apply_target_operator(native_prediction, cutoff_hz)
    training_q = [apply_target_operator(y, cutoff_hz) for y in native_training_targets]
    mean_q, variance_q = training_scale(training_q, support)
    return scan_metrics(prediction_q[support], transformed_target[support], mean_q, variance_q)


def _macro_validation_score(rows: Sequence[tuple[str, str, float]]) -> float:
    by_person: dict[str, list[float]] = defaultdict(list)
    for scan_id, person, value in rows:
        if participant(scan_id) != person:
            raise ValueError("scan/participant mismatch during inner validation")
        by_person[person].append(float(value))
    if not by_person:
        raise ValueError("no inner validation rows")
    return float(np.mean([np.mean(by_person[p]) for p in sorted(by_person)]))


def _select_hyperparameters(scans: Sequence[Scan], train_ids: Sequence[str],
                            family: str, targets: Mapping[str, np.ndarray],
                            support: np.ndarray, alphas: Sequence[float],
                            gamma_candidates: np.ndarray | None,
                            himalaya_source=None) -> tuple[float, np.ndarray | None, dict]:
    by_id = {s.scan_id: s for s in scans}
    outer_train = [by_id[s] for s in train_ids]
    inner_folds = inner_leave_one_participant_out(train_ids)
    block_names = FAMILY_BLOCKS[family]
    if len(block_names) == 1:
        scores: dict[float, list[tuple[str, str, float]]] = {float(a): [] for a in alphas}
        for inner_fit_ids, inner_val_ids in inner_folds:
            fit_scans = [by_id[s] for s in inner_fit_ids]
            val_scans = [by_id[s] for s in inner_val_ids]
            yfit = _concat_targets(fit_scans, targets, support)
            mean, variance = training_scale([targets[s.scan_id] for s in fit_scans], support)
            xfit = np.concatenate([s.features[block_names[0]][support] for s in fit_scans])
            eval_by_scan = {scan.scan_id: scan.features[block_names[0]][support]
                            for scan in val_scans}
            predictions_by_alpha = ridge_grid_predictions_reused_svd(
                xfit, yfit, eval_by_scan, alphas)
            for alpha in alphas:
                for scan in val_scans:
                    prediction = predictions_by_alpha[float(alpha)][scan.scan_id]
                    metric = scan_metrics(prediction, targets[scan.scan_id][support], mean, variance)
                    scores[float(alpha)].append((scan.scan_id, scan.participant, metric["normalized_mse"]))
        curve = {str(a): _macro_validation_score(rows) for a, rows in scores.items()}
        selected = min((float(a) for a in alphas), key=lambda a: (curve[str(a)], a))
        curve["selected_inner_nmse"] = curve[str(selected)]
        return selected, None, curve

    if gamma_candidates is None or gamma_candidates.shape[1] != len(block_names):
        raise ValueError("missing/mismatched Himalaya gamma candidate matrix")
    # Each inner split holds out one participant. All scans have equal frame
    # support; Himalaya's per-split mean loss therefore equals scan-macro loss
    # for that participant. The outer wrapper averages participants equally.
    per_person_scores = []
    for inner_fit_ids, inner_val_ids in inner_folds:
        fit_scans = [by_id[s] for s in inner_fit_ids]
        val_scans = [by_id[s] for s in inner_val_ids]
        yfit = _concat_targets(fit_scans, targets, support)
        yval = _concat_targets(val_scans, targets, support)
        mean, variance = training_scale([targets[s.scan_id] for s in fit_scans], support)
        xfit = _concat_blocks(fit_scans, block_names, support)
        xval = _concat_blocks(val_scans, block_names, support)
        person_cube = banded_candidate_scores_reused_svd(
            xfit, xval, yfit, yval, alphas, gamma_candidates, variance)
        per_person_scores.append(person_cube)
    cube = np.stack(per_person_scores, axis=0)  # participant × gamma × alpha × ROI
    aggregate = cube.mean(axis=(0, 3))
    gi, ai = np.unravel_index(np.argmin(aggregate), aggregate.shape)
    curve = {"gamma_candidates": gamma_candidates.tolist(),
             "normalized_alphas": [float(a) for a in alphas],
             "participant_macro_roi_macro_nmse": aggregate.tolist(),
             "selected_inner_nmse": float(aggregate[gi, ai])}
    return float(alphas[ai]), np.asarray(gamma_candidates[gi]), curve


def _select_hyperparameters_all_operators(
        scans: Sequence[Scan], train_ids: Sequence[str], family: str,
        targets_by_q: Mapping[float, Mapping[str, np.ndarray]],
        cutoffs_hz: Sequence[float], support: np.ndarray,
        alphas: Sequence[float], gamma_candidates: np.ndarray | None,
        max_workers: int = 1) -> dict[float, tuple[float, np.ndarray | None, dict]]:
    """Select independent hyperparameters for all target operators from one SVD per split/gamma."""
    by_id = {s.scan_id: s for s in scans}
    inner_folds = inner_leave_one_participant_out(train_ids)
    block_names = FAMILY_BLOCKS[family]
    q_list = [float(q) for q in cutoffs_hz]
    if len(block_names) == 1:
        scores: dict[float, dict[float, list[tuple[str, str, float]]]] = {
            q: {float(a): [] for a in alphas} for q in q_list
        }
        for inner_fit_ids, inner_val_ids in inner_folds:
            fit_scans = [by_id[s] for s in inner_fit_ids]
            val_scans = [by_id[s] for s in inner_val_ids]
            yfit_by_q = {q: _concat_targets(fit_scans, targets_by_q[q], support) for q in q_list}
            scale_by_q = {q: training_scale([targets_by_q[q][s.scan_id] for s in fit_scans], support)
                          for q in q_list}
            xfit = np.concatenate([s.features[block_names[0]][support] for s in fit_scans])
            eval_by_scan = {scan.scan_id: scan.features[block_names[0]][support]
                            for scan in val_scans}
            preds_by_q = ridge_grid_predictions_cross_operator(xfit, yfit_by_q, eval_by_scan, alphas)
            for q in q_list:
                mean_q, var_q = scale_by_q[q]
                for alpha in alphas:
                    for scan in val_scans:
                        prediction = preds_by_q[q][float(alpha)][scan.scan_id]
                        metric = scan_metrics(prediction, targets_by_q[q][scan.scan_id][support],
                                              mean_q, var_q)
                        scores[q][float(alpha)].append(
                            (scan.scan_id, scan.participant, metric["normalized_mse"]))
        out: dict[float, tuple[float, np.ndarray | None, dict]] = {}
        for q in q_list:
            curve = {str(a): _macro_validation_score(rows) for a, rows in scores[q].items()}
            selected = min((float(a) for a in alphas), key=lambda a: (curve[str(a)], a))
            curve["selected_inner_nmse"] = curve[str(selected)]
            out[q] = (selected, None, curve)
        return out

    if gamma_candidates is None or gamma_candidates.shape[1] != len(block_names):
        raise ValueError("missing/mismatched Himalaya gamma candidate matrix")
    per_person_by_q: dict[float, list[np.ndarray]] = {q: [] for q in q_list}
    for inner_fit_ids, inner_val_ids in inner_folds:
        fit_scans = [by_id[s] for s in inner_fit_ids]
        val_scans = [by_id[s] for s in inner_val_ids]
        yfit_by_q = {q: _concat_targets(fit_scans, targets_by_q[q], support) for q in q_list}
        yval_by_q = {q: _concat_targets(val_scans, targets_by_q[q], support) for q in q_list}
        var_by_q = {q: training_scale([targets_by_q[q][s.scan_id] for s in fit_scans], support)[1]
                    for q in q_list}
        xfit = _concat_blocks(fit_scans, block_names, support)
        xval = _concat_blocks(val_scans, block_names, support)
        cubes_by_q = banded_candidate_scores_cross_operator(
            xfit, xval, yfit_by_q, yval_by_q, alphas, gamma_candidates, var_by_q,
            max_workers=max_workers)
        for q in q_list:
            per_person_by_q[q].append(cubes_by_q[q])
    out = {}
    for q in q_list:
        cube = np.stack(per_person_by_q[q], axis=0)
        aggregate = cube.mean(axis=(0, 3))
        gi, ai = np.unravel_index(np.argmin(aggregate), aggregate.shape)
        curve = {"gamma_candidates": gamma_candidates.tolist(),
                 "normalized_alphas": [float(a) for a in alphas],
                 "participant_macro_roi_macro_nmse": aggregate.tolist(),
                 "selected_inner_nmse": float(aggregate[gi, ai])}
        out[q] = (float(alphas[ai]), np.asarray(gamma_candidates[gi]), curve)
    return out


def _fit_readout(scans: Sequence[Scan], train_ids: Sequence[str], family: str,
                 targets: Mapping[str, np.ndarray], support: np.ndarray,
                 alpha: float, gamma: np.ndarray | None,
                 himalaya_source=None) -> FittedReadout:
    by_id = {s.scan_id: s for s in scans}
    fit_scans = [by_id[s] for s in train_ids]
    block_names = FAMILY_BLOCKS[family]
    y = _concat_targets(fit_scans, targets, support)
    raw_blocks = _concat_blocks(fit_scans, block_names, support)
    scalers = tuple(StandardScaler().fit(x) for x in raw_blocks)
    blocks = [scaler.transform(x) for scaler, x in zip(scalers, raw_blocks, strict=True)]
    if gamma is None:
        model = Ridge(alpha=float(alpha) * len(y), fit_intercept=True, solver="svd")
        model.fit(blocks[0], y)
        return FittedReadout(family, tuple(block_names), scalers, model, None, len(support))
    _, HimalayaRidge = __import__("core")._himalaya_source(himalaya_source)
    weighted = [x * np.sqrt(g) for x, g in zip(blocks, gamma, strict=True)]
    model = HimalayaRidge(alpha=float(alpha) * len(y), fit_intercept=True,
                          solver="svd", force_cpu=True)
    model.fit(np.concatenate(weighted, axis=1), y)
    return FittedReadout(family, tuple(block_names), scalers, model,
                         np.asarray(gamma), len(support))


def run_experiment(scans: Sequence[Scan], *, cutoffs_hz: Sequence[float],
                   edge_guard: int, alphas: Sequence[float] = tuple(ALPHAS_NORMALIZED),
                   families: Sequence[str] = tuple(FAMILY_BLOCKS),
                   gamma_candidates: Mapping[int, np.ndarray] | None = None,
                   himalaya_source=None, seed: int = 42,
                   include_timing_controls: bool = True,
                   archive_dir=None, archive_identity: Mapping | None = None,
                   roi_order: Sequence[str] | None = None,
                   cache_hashes: Mapping[str, str] | None = None,
                   max_workers: int = 1,
                   fold_indices: Sequence[int] | None = None) -> dict:
    """Run nested grouped OOF matrix over already-validated in-memory arrays."""
    validate_scan_contract(scans)
    scan_ids = [s.scan_id for s in scans]
    by_id = {s.scan_id: s for s in scans}
    if set(families) - set(FAMILY_BLOCKS):
        raise ValueError("unknown T1 model family")
    support = common_support(scans[0].target.shape[0], edge_guard)
    transformed = {float(q): {s.scan_id: apply_target_operator(s.target, float(q)) for s in scans}
                   for q in cutoffs_hz}
    folds = outer_folds(scan_ids, seed)
    active_folds = None if fold_indices is None else {int(f) for f in fold_indices}
    if active_folds is not None and (not active_folds or not active_folds <= set(range(1, len(folds) + 1))):
        raise ValueError(f"invalid fold_indices: {fold_indices}")
    rows: dict[tuple[str, float, str, int], list[tuple[str, str, dict]]] = defaultdict(list)
    selected_inner: dict[tuple[str, float, int], float] = {}
    curves = []
    replay_rows = []
    for fold_i, (fit_ids, held_ids) in enumerate(folds, 1):
        if active_folds is not None and fold_i not in active_folds:
            continue
        if archive_dir is not None:
            from archive import verify_resume
            from verify_archive import replay_fold
            archive_path = Path(archive_dir)
            fold_npz = archive_path / f"fold-{fold_i:02d}.npz"
            fold_json = archive_path / f"fold-{fold_i:02d}.json"
            fold_tmp = (archive_path / f"fold-{fold_i:02d}.npz.tmp",
                        archive_path / f"fold-{fold_i:02d}.json.tmp")
            if any(path.exists() for path in fold_tmp):
                raise ValueError("incomplete fold temporary artifact found; preserve and inspect before resume")
            if fold_npz.exists() or fold_json.exists():
                identity = dict(archive_identity or {})
                if not identity or not (fold_npz.exists() and fold_json.exists()):
                    raise ValueError("partial fold archive or missing execution identity")
                meta = verify_resume(archive_path, identity, fold_i)
                if meta.get("expected_scan_ids") != list(held_ids):
                    raise ValueError("completed fold archive has a different participant split")
                order = list(roi_order or meta["roi_order"])
                fold_replay = replay_fold(archive_path, fold_i, identity, set(held_ids), order)
                for row in fold_replay:
                    key = (row["family"], float(row["cutoff_hz"]), row["pathway"], fold_i)
                    rows[key].append((row["scan_id"], row["participant"], row["metrics"]))
                for curve in meta.get("candidate_score_curves", []):
                    curves.append(curve)
                    selected_inner[(curve["family"], float(curve["cutoff_hz"]), fold_i)] = float(
                        curve["inner_selection"]["selected_inner_nmse"])
                for key, value in meta.get("selection_scores", {}).items():
                    family, q = key.rsplit("|", 1)
                    selected_inner[(family, float(q), fold_i)] = float(value)
                replay_rows.extend(fold_replay)
                continue
        fold_archive_records = []

        def save_prediction(scan_id, family, cutoff, pathway, prediction, indices,
                            mean, variance, alpha, gamma):
            if archive_dir is None:
                return
            fold_archive_records.append({
                "scan_id": scan_id, "participant": by_id[scan_id].participant,
                "family": family, "cutoff_hz": float(cutoff), "pathway": pathway,
                "prediction": np.asarray(prediction), "target": by_id[scan_id].target,
                "indices": np.asarray(indices), "train_mean": np.asarray(mean),
                "train_variance": np.asarray(variance), "alpha": float(alpha),
                "gamma": gamma, "source_hashes": dict(cache_hashes or {}),
            })

        for q in cutoffs_hz:
            q = float(q)
            fit_y = [transformed[q][s] for s in fit_ids]
            train_mean, train_var = training_scale(fit_y, support)
            for sid in held_ids:
                prediction = np.broadcast_to(train_mean, (len(support), len(train_mean)))
                metric = scan_metrics(prediction, transformed[q][sid][support], train_mean, train_var)
                rows[("training_mean", q, "target_mean", fold_i)].append(
                    (sid, by_id[sid].participant, metric))
                save_prediction(sid, "training_mean", q, "target_mean", prediction,
                                support, train_mean, train_var, 0.0, None)
        for family in families:
            block_count = len(FAMILY_BLOCKS[family])
            gamma_grid = None if block_count == 1 else (gamma_candidates or {}).get(block_count)
            if block_count > 1 and gamma_grid is None:
                gamma_grid = deterministic_gamma_candidates(block_count)
            # Select hyperparameters across all target operators from one SVD per inner split/gamma.
            selections_by_q = _select_hyperparameters_all_operators(
                scans, fit_ids, family, transformed, cutoffs_hz, support,
                alphas, gamma_grid, max_workers=max_workers)
            native_alpha, native_gamma, native_curve = selections_by_q[0.0]
            native_model = _fit_readout(scans, fit_ids, family, transformed[0.0], support,
                                        native_alpha, native_gamma, himalaya_source)
            native_predictions = {sid: native_model.predict(by_id[sid], np.arange(len(by_id[sid].target)))
                                  for sid in held_ids}
            fit_y = [transformed[0.0][s] for s in fit_ids]
            train_mean, train_var = training_scale(fit_y, support)
            selected_inner[(family, 0.0, fold_i)] = float(native_curve["selected_inner_nmse"])
            for sid in held_ids:
                pred = native_predictions[sid][support]
                metric = scan_metrics(pred, transformed[0.0][sid][support], train_mean, train_var)
                rows[(family, 0.0, "direct", fold_i)].append((sid, by_id[sid].participant, metric))
                save_prediction(sid, family, 0.0, "direct", native_predictions[sid],
                                np.arange(len(native_predictions[sid])), train_mean, train_var,
                                native_alpha, native_gamma)
                if include_timing_controls:
                    for offset in (-30, 30):
                        shifted = native_model.predict(by_id[sid], support + offset)
                        shifted_metric = scan_metrics(
                            shifted, transformed[0.0][sid][support], train_mean, train_var)
                        rows[(family, 0.0, f"aligned_train_shifted_eval_{offset:+d}TR", fold_i)].append(
                            (sid, by_id[sid].participant, shifted_metric))
                        save_prediction(sid, family, 0.0,
                                        f"aligned_train_shifted_eval_{offset:+d}TR",
                                        shifted, support, train_mean, train_var,
                                        native_alpha, native_gamma)
            curves.append({"fold": fold_i, "family": family, "cutoff_hz": 0.0,
                           "alpha": native_alpha, "gamma": None if native_gamma is None else native_gamma.tolist(),
                           "inner_selection": native_curve})
            for cutoff in cutoffs_hz:
                q = float(cutoff)
                if q == 0:
                    continue
                for sid in held_ids:
                    pred_q = apply_target_operator(native_predictions[sid], q)
                    q_mean, q_var = training_scale([apply_target_operator(y, q) for y in fit_y], support)
                    metric = scan_metrics(pred_q[support], transformed[q][sid][support], q_mean, q_var)
                    rows[(family, q, "native_then_filter", fold_i)].append((sid, by_id[sid].participant, metric))
                    save_prediction(sid, family, q, "native_then_filter", pred_q,
                                    np.arange(len(pred_q)), q_mean, q_var, native_alpha, native_gamma)

                direct_alpha, direct_gamma, direct_curve = selections_by_q[q]
                direct_model = _fit_readout(scans, fit_ids, family, transformed[q], support,
                                            direct_alpha, direct_gamma, himalaya_source)
                direct_fit_y = [transformed[q][s] for s in fit_ids]
                direct_mean, direct_var = training_scale(direct_fit_y, support)
                selected_inner[(family, q, fold_i)] = float(direct_curve["selected_inner_nmse"])
                for sid in held_ids:
                    indices = np.arange(len(by_id[sid].target))
                    pred_all = direct_model.predict(by_id[sid], indices)
                    metric = scan_metrics(pred_all[support], transformed[q][sid][support], direct_mean, direct_var)
                    rows[(family, q, "direct", fold_i)].append((sid, by_id[sid].participant, metric))
                    save_prediction(sid, family, q, "direct", pred_all, indices,
                                    direct_mean, direct_var, direct_alpha, direct_gamma)
                    if include_timing_controls:
                        for offset in (-30, 30):
                            shifted = direct_model.predict(by_id[sid], support + offset)
                            shifted_metric = scan_metrics(shifted, transformed[q][sid][support], direct_mean, direct_var)
                            rows[(family, q, f"aligned_train_shifted_eval_{offset:+d}TR", fold_i)].append(
                                (sid, by_id[sid].participant, shifted_metric))
                            save_prediction(sid, family, q,
                                            f"aligned_train_shifted_eval_{offset:+d}TR",
                                            shifted, support, direct_mean, direct_var,
                                            direct_alpha, direct_gamma)
                # Retune-vs-fixed regularization: Q-target readout fit at native parameters.
                fixed_model = _fit_readout(scans, fit_ids, family, transformed[q], support,
                                           native_alpha, native_gamma, himalaya_source)
                for sid in held_ids:
                    pred = fixed_model.predict(by_id[sid], np.arange(len(by_id[sid].target)))[support]
                    metric = scan_metrics(pred, transformed[q][sid][support], direct_mean, direct_var)
                    rows[(family, q, "direct_fixed_native_hyperparameters", fold_i)].append(
                        (sid, by_id[sid].participant, metric))
                    pred_all = fixed_model.predict(by_id[sid], np.arange(len(by_id[sid].target)))
                    save_prediction(sid, family, q, "direct_fixed_native_hyperparameters",
                                    pred_all, np.arange(len(pred_all)), direct_mean, direct_var,
                                    native_alpha, native_gamma)
                curves.append({"fold": fold_i, "family": family, "cutoff_hz": q,
                               "alpha": direct_alpha,
                               "gamma": None if direct_gamma is None else direct_gamma.tolist(),
                               "inner_selection": direct_curve})
        if archive_dir is not None:
            from archive import mark_fold_verified, write_fold_archive
            from verify_archive import replay_fold
            identity = dict(archive_identity or {})
            if not identity:
                raise ValueError("prediction archives require a complete code/config/cache identity")
            order = list(roi_order or [f"synthetic_roi_{i:02d}" for i in range(64)])
            eligible = [f for f in ("F1_band_power", "F2_covariance", "F3_band_power_covariance")
                        if f in families]
            selection_scores = {}
            for q in cutoffs_hz:
                q = float(q)
                candidates = [f for f in eligible if (f, q, fold_i) in selected_inner]
                if not candidates:
                    continue
                chosen = min(candidates, key=lambda f: (selected_inner[(f, q, fold_i)], f))
                for candidate in candidates:
                    selection_scores[f"{candidate}|{q:g}"] = selected_inner[(candidate, q, fold_i)]
                for sid in held_ids:
                    source = next(r for r in fold_archive_records
                                  if r["scan_id"] == sid and r["family"] == chosen
                                  and float(r["cutoff_hz"]) == q and r["pathway"] == "direct")
                    selected_record = dict(source)
                    selected_record["family"] = "strongest_conventional"
                    selected_record["selected_from_family"] = chosen
                    fold_archive_records.append(selected_record)
            fold_train_targets = {s: by_id[s].target for s in fit_ids}
            expected_eps = []
            for sid in held_ids:
                for cutoff in cutoffs_hz:
                    expected_eps.append((sid, "training_mean", float(cutoff), "target_mean"))
                    expected_eps.append((sid, "strongest_conventional", float(cutoff), "direct"))
                    for family in families:
                        expected_eps.append((sid, family, float(cutoff), "direct"))
                        if float(cutoff) == 0.0:
                            if include_timing_controls:
                                expected_eps.extend((sid, family, 0.0,
                                                     f"aligned_train_shifted_eval_{offset:+d}TR")
                                                    for offset in (-30, 30))
                        else:
                            expected_eps.extend((sid, family, float(cutoff), path) for path in
                                                ("native_then_filter", "direct_fixed_native_hyperparameters"))
                            if include_timing_controls:
                                expected_eps.extend((sid, family, float(cutoff),
                                                     f"aligned_train_shifted_eval_{offset:+d}TR")
                                                    for offset in (-30, 30))
            metadata = write_fold_archive(
                archive_dir, fold_i, fold_archive_records, identity=identity,
                expected_scan_ids=held_ids, roi_order=order,
                training_targets=fold_train_targets, selection_scores=selection_scores,
                candidate_score_curves=[curve for curve in curves if curve["fold"] == fold_i])
            fold_replay = replay_fold(archive_dir, fold_i, identity, set(held_ids), order,
                                      allow_unverified=True)
            mark_fold_verified(archive_dir, fold_i, identity, held_ids, expected_eps,
                               replay_rows=fold_replay)
            replay_rows.extend(fold_replay)
    if active_folds is not None and active_folds != set(range(1, len(folds) + 1)):
        return {
            "partial_folds": sorted(active_folds),
            "fold_count": len(folds),
            "families": list(families),
            "cutoffs_hz": [float(q) for q in cutoffs_hz],
            "locked_test_access": False,
            "development_access": False,
        }
    # The strongest eligible conventional reference is chosen within each outer
    # fold using only that fold's nested inner-CV scores, then its OOF rows copied.
    eligible = [f for f in ("F1_band_power", "F2_covariance", "F3_band_power_covariance")
                if f in families]
    for fold_i in range(1, len(folds) + 1):
        for q in cutoffs_hz:
            q = float(q)
            present = [f for f in eligible if (f, q, fold_i) in selected_inner]
            if not present:
                continue
            chosen = min(present, key=lambda f: (selected_inner[(f, q, fold_i)], f))
            rows[("strongest_conventional", q, "direct", fold_i)] = list(
                rows[(chosen, q, "direct", fold_i)])

    grouped_rows: dict[tuple[str, float, str], list[tuple[str, str, dict]]] = defaultdict(list)
    for (family, q, path, _fold), items in rows.items():
        grouped_rows[(family, q, path)].extend(items)
    expected_people = sorted({s.participant for s in scans})
    expected_scan_ids = sorted(scan_ids)
    aggregate = {}
    for (family, q, path), items in sorted(grouped_rows.items()):
        # Endpoints are complete scan predictions from each of the four OOF
        # folds. Do not silently intersect partial participant coverage.
        require_exact_endpoint(items, expected_scan_ids, expected_people,
                               expected_folds=len(folds), frames=len(support), rois=ROI_COUNT)
        aggregate[f"{family}|{q:g}|{path}"] = participant_macro(items)
    participant_nmse = {}
    for key, items in grouped_rows.items():
        per_person: dict[str, list[float]] = defaultdict(list)
        for scan_id, person, metric in items:
            if participant(scan_id) != person:
                raise ValueError("participant identity mismatch in OOF aggregation")
            per_person[person].append(float(metric["normalized_mse"]))
        participant_nmse[f"{key[0]}|{key[1]:g}|{key[2]}"] = {
            p: float(np.mean(values)) for p, values in sorted(per_person.items())}
    primary = {}
    native_band = participant_nmse.get("F1_band_power|0|direct", {})
    native_cbra = participant_nmse.get("F5_pretrained_cbramod|0|direct", {})
    low_band = participant_nmse.get("F1_band_power|0.05|direct", {})
    low_cbra = participant_nmse.get("F5_pretrained_cbramod|0.05|direct", {})
    common_people = expected_people
    primary_enabled = "F1_band_power" in families and "F5_pretrained_cbramod" in families
    if primary_enabled and any(set(x) != set(expected_people)
                               for x in (native_band, native_cbra, low_band, low_cbra)):
        raise ValueError("primary contrast endpoint does not contain the exact expected cohort")
    if primary_enabled and common_people:
        did_values = {p: interaction_did(native_band[p], native_cbra[p], low_band[p], low_cbra[p])
                      for p in common_people}
        rng = np.random.default_rng(20261214)
        samples = np.asarray([did_values[p] for p in common_people])
        boot = samples[rng.integers(0, len(samples), size=(10000, len(samples)))].mean(axis=1)
        primary = {"contrast": "(BandPower−CBraMod) at 0.05 Hz minus (BandPower−CBraMod) at identity",
                   "difference_in_differences": float(samples.mean()),
                   "absolute_screen_0_02_pass": bool(abs(samples.mean()) >= 0.02),
                   "participant_improvement_count_cbramod_over_band_native": int(sum(native_cbra[p] < native_band[p] for p in common_people)),
                   "descriptive_participant_bootstrap_95pct": np.quantile(boot, [0.025, 0.975]).tolist(),
                   "participant_level_values_no_identifiers": samples.tolist()}
    secondary_screening = {}
    for q in ((0.0, 0.05) if "F7_conventional_pretrained_cbramod" in families else ()):
        reference = participant_nmse.get(f"strongest_conventional|{q:g}|direct", {})
        fused = participant_nmse.get(f"F7_conventional_pretrained_cbramod|{q:g}|direct", {})
        if set(reference) != set(expected_people) or set(fused) != set(expected_people):
            raise ValueError("fusion screening endpoint does not contain the exact expected cohort")
        people = expected_people
        if people:
            rel = np.asarray([(reference[p] - fused[p]) / reference[p] for p in people])
            macro_gain = screening_relative_improvement(
                aggregate[f"strongest_conventional|{q:g}|direct"]["normalized_mse"],
                aggregate[f"F7_conventional_pretrained_cbramod|{q:g}|direct"]["normalized_mse"])
            secondary_screening[f"F7_vs_inner_selected_conventional|{q:g}"] = {
                "macro_relative_nmse_improvement_G": macro_gain,
                "mean_participant_relative_nmse_improvement_descriptive": float(rel.mean()),
                "participants_improved": int(np.sum(rel > 0)),
                "participant_count": len(people),
                "screen_2pct_and_9_of_12_pass": bool(macro_gain >= 0.02 and np.sum(rel > 0) >= 9),
            }
    for family in families:
        direct = participant_nmse.get(f"{family}|0.05|direct", {})
        post = participant_nmse.get(f"{family}|0.05|native_then_filter", {})
        if set(direct) != set(expected_people) or set(post) != set(expected_people):
            raise ValueError("target-fitting endpoint does not contain the exact expected cohort")
        people = expected_people
        if people:
            rel = np.asarray([(post[p] - direct[p]) / post[p] for p in people])
            macro_gain = screening_relative_improvement(
                aggregate[f"{family}|0.05|native_then_filter"]["normalized_mse"],
                aggregate[f"{family}|0.05|direct"]["normalized_mse"])
            secondary_screening[f"direct_vs_native_then_filter|{family}|0.05"] = {
                "macro_relative_nmse_improvement_G": macro_gain,
                "mean_participant_relative_nmse_improvement_descriptive": float(rel.mean()),
                "participants_direct_better": int(np.sum(rel > 0)),
                "participant_count": len(people),
                "screen_2pct_pass": bool(macro_gain >= 0.02),
            }
    independent_replay = None
    if archive_dir is not None:
        from verify_archive import replay_all
        independent_replay = replay_all(
            [replay_rows], set(expected_scan_ids), set(expected_people))
        for key, replay_metric in independent_replay["aggregates"].items():
            current = aggregate.get(key)
            if current is None:
                # The strongest-conventional endpoint is reconstructed from
                # fold-selected candidate rows and also present in the archive.
                raise ValueError(f"independent replay produced an unexpected endpoint: {key}")
            for metric_name, replay_value in replay_metric.items():
                if not np.isclose(replay_value, current[metric_name], atol=2e-10, rtol=2e-10):
                    raise ValueError("runner summary differs from independent archive replay")
        if primary is None or not np.isclose(
                independent_replay["primary_interaction"]["difference_in_differences"],
                primary["difference_in_differences"], atol=2e-10, rtol=2e-10):
            raise ValueError("runner primary interaction differs from independent replay")
        if (independent_replay["primary_interaction"]["absolute_screen_0_02_pass"]
                != primary["absolute_screen_0_02_pass"]
                or independent_replay["primary_interaction"][
                    "participant_improvement_count_cbramod_over_band_native"]
                != primary["participant_improvement_count_cbramod_over_band_native"]):
            raise ValueError("runner primary screening decision differs from independent replay")
        replay_screens = independent_replay["secondary_screening"]
        if set(replay_screens) != set(secondary_screening):
            raise ValueError("runner and independent replay screening endpoints differ")
        for key, replay_screen in replay_screens.items():
            current = secondary_screening[key]
            for metric in ("macro_relative_nmse_improvement_G",
                           "mean_participant_relative_nmse_improvement_descriptive"):
                if not np.isclose(replay_screen[metric], current[metric], atol=2e-10, rtol=2e-10):
                    raise ValueError("runner secondary screening differs from independent replay")
            for metric in ("participants_improved", "participants_direct_better",
                           "screen_2pct_pass", "screen_2pct_and_9_of_12_pass"):
                if metric in replay_screen and replay_screen[metric] != current.get(metric):
                    raise ValueError("runner secondary screening decision differs from independent replay")
    return {"support_frames": support.tolist(), "support_count": int(len(support)),
            "fold_count": len(folds), "families": list(families),
            "cutoffs_hz": [float(q) for q in cutoffs_hz],
            "metrics_participant_macro": aggregate,
            "participant_nmse_private_review": participant_nmse,
            "primary_interaction": primary,
            "secondary_screening": secondary_screening,
            "selected_conventional_family_per_outer_fold": {
                f"fold{fold_i}|{q:g}": min(
                    [f for f in eligible if (f, float(q), fold_i) in selected_inner],
                    key=lambda f: (selected_inner[(f, float(q), fold_i)], f))
                for fold_i in range(1, len(folds) + 1) for q in cutoffs_hz
                if [f for f in eligible if (f, float(q), fold_i) in selected_inner]},
            "selection_curves": curves,
            "independent_archive_replay": independent_replay,
            "timing_protocol": "aligned train; evaluate source at t±30 TR without wrap; common support",
            "locked_test_access": False, "development_access": False}


def synthetic_scans(seed: int = 20261214, participants: int = 12,
                    frames: int = 567, rois: int = 64) -> list[Scan]:
    """Small-dimension but full-frame synthetic records for integration tests."""
    if participants != 12 or frames != 567 or rois != 64:
        raise ValueError("synthetic integration contract fixes 12 groups, 567 frames, 64 targets")
    rng = np.random.default_rng(seed)
    scans = []
    for p in range(participants):
        pid = f"sub{p + 1:02d}"
        scan_count = 2 if p < 3 else 1  # 15 scans, 12 people, three multi-scan groups.
        for scan_index in range(scan_count):
            latent = rng.normal(size=(frames, 2))
            target = np.column_stack([latent[:, 0] + 0.1 * rng.normal(size=frames),
                                      latent[:, 1] + 0.1 * rng.normal(size=frames)])
            target = np.pad(target, ((0, 0), (0, rois - target.shape[1])))
            target[:, 2:] = rng.normal(size=(frames, rois - 2))
            common = latent @ rng.normal(size=(2, 3)) + 0.1 * rng.normal(size=(frames, 3))
            features = {
                "band_power": common,
                "covariance": rng.normal(size=(frames, 3)),
                "random_cbramod": rng.normal(size=(frames, 3)),
                "pretrained_cbramod": common + 0.2 * rng.normal(size=(frames, 3)),
                "pretrained_labram": rng.normal(size=(frames, 3)),
            }
            scans.append(Scan(f"{pid}-scan{scan_index + 1}", pid, "train", features, target))
    return scans


def run_synthetic_smoke(archive_dir=None) -> dict:
    """Full family/operator integration through the runner with a tiny grid."""
    scans = synthetic_scans()
    gammas = {2: np.array([[0.5, 0.5], [0.9, 0.1], [0.1, 0.9]]),
              3: np.array([[1/3, 1/3, 1/3], [0.8, 0.1, 0.1],
                           [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])}
    result = run_experiment(scans, cutoffs_hz=(0.0, 0.15, 0.10, 0.05), edge_guard=33,
                            alphas=(1e-2, 1e-1),
                            families=tuple(FAMILY_BLOCKS),
                            gamma_candidates=gammas, include_timing_controls=True,
                            archive_dir=archive_dir,
                            archive_identity=({"code": "synthetic-code", "config": "synthetic-config",
                                               "cache": "synthetic-cache"} if archive_dir else None),
                            roi_order=([f"synthetic_roi_{i:02d}" for i in range(64)] if archive_dir else None))
    return {"synthetic_only": True, "seed": 20261214,
            "synthetic_scan_count": len(scans),
            "synthetic_participant_count": len({s.participant for s in scans}), **result}


def enforce_serialized_result_cap(result: Mapping, max_bytes: int) -> bytes:
    payload = (json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if max_bytes <= 0 or len(payload) > max_bytes:
        raise ValueError("serialized output exceeds the configured byte cap")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic",), default="synthetic",
                        help="This preparation build is synthetic-only; real-data mode is not implemented.")
    parser.add_argument("--max-output-mib", type=float, default=5.0)
    args = parser.parse_args(argv)
    result = run_synthetic_smoke()
    payload = enforce_serialized_result_cap(result, int(args.max_output_mib * 1024 * 1024))
    print(payload.decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

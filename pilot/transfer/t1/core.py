"""Pure-array T1 utilities. This module never opens data or authorizes a run."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
from typing import Mapping, Sequence

import numpy as np
from scipy.signal import butter, filtfilt, freqz
from sklearn.linear_model import Ridge as SklearnRidge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


TR_SECONDS = 2.1
FS_HZ = 1.0 / TR_SECONDS
ROI_COUNT = 64
EXPECTED_FRAMES = 567
FILTER_ORDER = 5
FILTER_EDGE_RELATIVE_TOLERANCE = 1e-3
MAX_SHIFT_TR = 30
ALPHAS_NORMALIZED = np.logspace(-7, 3, 11)


@dataclass(frozen=True)
class Scan:
    """In-memory authorized scan record; ``role`` is checked before arrays."""

    scan_id: str
    participant: str
    role: str
    features: Mapping[str, np.ndarray]
    target: np.ndarray


def _require_finite_2d(array: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(array)
    if value.ndim != 2 or not np.issubdtype(value.dtype, np.number):
        raise ValueError(f"{name} must be a numeric 2D array")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values")
    return value


def validate_scan_contract(scans: Sequence[Scan], expected_rois: int = ROI_COUNT) -> None:
    """Fail closed on roles, duplicate scans, frame counts and feature identity."""
    if not scans or len({s.scan_id for s in scans}) != len(scans):
        raise ValueError("scan list is empty or contains duplicate scan IDs")
    people = {}
    for scan in scans:
        if scan.role != "train":
            raise PermissionError(f"T1 accepts training-role scans only: {scan.role}")
        if not scan.scan_id or not scan.participant:
            raise ValueError("scan and participant IDs must be non-empty")
        people.setdefault(scan.participant, set()).add(scan.role)
        target = _require_finite_2d(scan.target, f"target[{scan.scan_id}]")
        if target.shape != (EXPECTED_FRAMES, expected_rois):
            raise ValueError(f"unexpected target shape for {scan.scan_id}: {target.shape}")
        if not scan.features:
            raise ValueError(f"no feature families supplied for {scan.scan_id}")
        lengths = set()
        for family, x in scan.features.items():
            value = _require_finite_2d(x, f"features[{family}][{scan.scan_id}]")
            if value.shape[0] != EXPECTED_FRAMES or value.shape[1] == 0:
                raise ValueError(f"invalid frame/feature dimension for {family}/{scan.scan_id}")
            lengths.add(value.shape[0])
        if lengths != {EXPECTED_FRAMES}:
            raise ValueError(f"feature frame alignment mismatch for {scan.scan_id}")
    if any(roles != {"train"} for roles in people.values()):
        raise PermissionError("participant role collision")


def butter_coefficients(cutoff_hz: float | None, fs_hz: float = FS_HZ,
                        order: int = FILTER_ORDER) -> tuple[np.ndarray, np.ndarray]:
    """Match NeuroBOLT's butter(N=5, normalized Wn, default output='ba')."""
    if cutoff_hz is None:
        raise ValueError("identity is represented by cutoff_hz=0, not None")
    if cutoff_hz == 0:
        return np.array([1.0]), np.array([1.0])
    if not (0 < cutoff_hz < fs_hz / 2):
        raise ValueError("cutoff must lie below Nyquist")
    wn = cutoff_hz / (fs_hz / 2)
    return butter(N=order, Wn=wn, btype="low", analog=False)


def apply_target_operator(target: np.ndarray, cutoff_hz: float,
                          fs_hz: float = FS_HZ) -> np.ndarray:
    """Apply identity or exact upstream BA/filtfilt processing to one scan."""
    y = _require_finite_2d(target, "target")
    if cutoff_hz == 0:
        return y.copy()
    b, a = butter_coefficients(cutoff_hz, fs_hz)
    # Deliberately use upstream BA coefficients and SciPy filtfilt defaults:
    # axis=0, padtype='odd', padlen=None, method='pad'.
    return filtfilt(b, a, y, axis=0)


def impulse_guard(cutoffs_hz: Sequence[float], tolerance: float = FILTER_EDGE_RELATIVE_TOLERANCE,
                  fs_hz: float = FS_HZ) -> tuple[int, dict[str, int]]:
    """Derive a conservative common guard from synthetic centered impulses.

    Guard is one sample beyond the largest distance whose forward-backward
    impulse response exceeds ``tolerance * peak``. No recorded data are read.
    """
    if not 0 < tolerance < 1:
        raise ValueError("impulse tolerance must be in (0, 1)")
    n = 12001
    center = n // 2
    impulse = np.zeros((n, 1), dtype=np.float64)
    impulse[center, 0] = 1.0
    radii: dict[str, int] = {}
    for cutoff in cutoffs_hz:
        if cutoff == 0:
            radii[str(cutoff)] = 0
            continue
        response = apply_target_operator(impulse, float(cutoff), fs_hz)[:, 0]
        peak = abs(response[center])
        if peak <= 0 or not np.isfinite(response).all():
            raise FloatingPointError("invalid synthetic impulse response")
        distances = np.abs(np.arange(n) - center)
        active = np.flatnonzero(np.abs(response) > tolerance * peak)
        radii[str(cutoff)] = int(distances[active].max()) if active.size else 0
    return max(radii.values(), default=0) + 1, radii


def common_support(frame_count: int, edge_guard: int,
                   max_shift_tr: int = MAX_SHIFT_TR) -> np.ndarray:
    """Common identity/filter/±shift target indices; returned indices are exact."""
    if frame_count <= 0 or edge_guard < 0 or max_shift_tr < 0:
        raise ValueError("invalid frame count or support guard")
    lo = max(edge_guard, max_shift_tr)
    hi = min(frame_count - 1 - edge_guard, frame_count - 1 - max_shift_tr)
    if hi < lo:
        raise ValueError("common valid support is empty")
    return np.arange(lo, hi + 1, dtype=np.int64)


def shift_source_without_wrap(source: np.ndarray, target_indices: np.ndarray,
                              offset_tr: int) -> np.ndarray:
    x = _require_finite_2d(source, "source")
    indices = np.asarray(target_indices, dtype=np.int64) + int(offset_tr)
    if np.any(indices < 0) or np.any(indices >= len(x)):
        raise IndexError("temporal shift crosses a scan boundary")
    return x[indices]


def participant(scan_id: str) -> str:
    match = re.match(r"^(sub[^-]+)-scan", scan_id)
    if match is None:
        raise ValueError(f"malformed NeuroBOLT scan key: {scan_id!r}")
    return match.group(1)


def outer_folds(scan_ids: Sequence[str], seed: int = 42) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
    """Reproduce P0 guard.py: RNG(42) permutation, 4 groups of 3 participants."""
    if len(scan_ids) != len(set(scan_ids)) or not scan_ids:
        raise ValueError("scan IDs must be nonempty and unique")
    people = sorted({participant(s) for s in scan_ids})
    if len(people) != 12:
        raise ValueError("T1 requires the existing 12-participant training role")
    order = np.random.default_rng(seed).permutation(people).tolist()
    folds = []
    for i in range(4):
        held_people = set(order[i * 3:(i + 1) * 3])
        fit = tuple(s for s in scan_ids if participant(s) not in held_people)
        held = tuple(s for s in scan_ids if participant(s) in held_people)
        if {participant(s) for s in fit} & {participant(s) for s in held}:
            raise AssertionError("outer fold participant leakage")
        folds.append((fit, held))
    return tuple(folds)


def inner_leave_one_participant_out(scan_ids: Sequence[str]) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
    people = sorted({participant(s) for s in scan_ids})
    if len(people) < 2:
        raise ValueError("inner grouped selection requires at least two participants")
    return tuple((tuple(s for s in scan_ids if participant(s) != p),
                  tuple(s for s in scan_ids if participant(s) == p)) for p in people)


def training_scale(targets: Sequence[np.ndarray], support: np.ndarray,
                   variance_floor: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Training-only per-ROI mean and variance; invalid near-constant ROI fails."""
    if not targets:
        raise ValueError("no training targets")
    joined = np.concatenate([_require_finite_2d(y, "target")[support] for y in targets], axis=0)
    mean = joined.mean(axis=0)
    variance = joined.var(axis=0)
    if np.any(~np.isfinite(variance)) or np.any(variance <= variance_floor):
        raise ValueError("training target contains a near-zero-variance ROI")
    return mean, variance


def scan_metrics(prediction: np.ndarray, target: np.ndarray, train_mean: np.ndarray,
                 train_variance: np.ndarray) -> dict[str, np.ndarray | float]:
    pred = _require_finite_2d(prediction, "prediction")
    y = _require_finite_2d(target, "target")
    if pred.shape != y.shape or pred.shape[1] != len(train_mean):
        raise ValueError("prediction/target dimensions disagree")
    if np.any(train_variance <= 1e-12):
        raise ValueError("invalid training normalization variance")
    residual = y - pred
    mse_roi = np.mean(residual ** 2, axis=0)
    var_roi = np.var(y, axis=0)
    denom_eval = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    denom_train = np.sum((y - train_mean) ** 2, axis=0)
    if np.any(denom_eval <= 1e-12) or np.any(denom_train <= 1e-12):
        raise ValueError("evaluation target has an invalid R2 denominator")
    centered_pred = pred - pred.mean(axis=0)
    centered_y = y - y.mean(axis=0)
    corr_denom = np.sqrt(np.sum(centered_pred ** 2, axis=0) * denom_eval)
    corr = np.divide(np.sum(centered_pred * centered_y, axis=0), corr_denom,
                     out=np.zeros_like(corr_denom), where=corr_denom > 1e-12)
    frequencies = np.fft.rfftfreq(len(residual), d=TR_SECONDS)
    power = np.abs(np.fft.rfft(residual, axis=0)) ** 2 / len(residual)
    spectral = {}
    bands = ((0.0, 0.05, "0_00_0_05"), (0.05, 0.10, "0_05_0_10"),
             (0.10, 0.15, "0_10_0_15"), (0.15, FS_HZ / 2 + 1e-12, "0_15_nyquist"))
    for low, high, name in bands:
        mask = (frequencies >= low) & (frequencies < high)
        spectral[f"residual_spectral_energy_{name}"] = float(power[mask].sum(axis=0).mean())
    return {
        "mse": float(mse_roi.mean()),
        "normalized_mse": float(np.mean(mse_roi / train_variance)),
        "rmse": float(np.sqrt(mse_roi.mean())),
        "pearson_r": float(corr.mean()),
        "r2_evaluation_mean": float(np.mean(1.0 - np.sum(residual ** 2, axis=0) / denom_eval)),
        "r2_training_mean": float(np.mean(1.0 - np.sum(residual ** 2, axis=0) / denom_train)),
        "target_variance": float(var_roi.mean()),
        "residual_variance": float(np.var(residual, axis=0).mean()),
        "prediction_variance": float(np.var(pred, axis=0).mean()),
        "bias": float(np.mean(pred - y)),
        "roi_mse": mse_roi,
        **spectral,
    }


def participant_macro(scan_rows: Sequence[tuple[str, str, dict]]) -> dict[str, float]:
    """Average scans within participant, then participants equally."""
    if not scan_rows:
        raise ValueError("no scan metric rows")
    by_person: dict[str, list[dict]] = {}
    for scan_id, person, metrics in scan_rows:
        if participant(scan_id) != person:
            raise ValueError("participant key does not match scan identifier")
        by_person.setdefault(person, []).append(metrics)
    keys = ("mse", "normalized_mse", "rmse", "pearson_r", "r2_evaluation_mean",
            "r2_training_mean", "target_variance", "residual_variance",
            "prediction_variance", "bias", "residual_spectral_energy_0_00_0_05",
            "residual_spectral_energy_0_05_0_10", "residual_spectral_energy_0_10_0_15",
            "residual_spectral_energy_0_15_nyquist")
    person_values = {p: {k: float(np.mean([m[k] for m in rows])) for k in keys}
                     for p, rows in by_person.items()}
    return {k: float(np.mean([person_values[p][k] for p in sorted(person_values)])) for k in keys}


def interaction_did(nmse_band_native: float, nmse_cbra_native: float,
                    nmse_band_low: float, nmse_cbra_low: float) -> float:
    """(band−CBra gain at low-pass) − (band−CBra gain at identity)."""
    return (nmse_band_low - nmse_cbra_low) - (nmse_band_native - nmse_cbra_native)


def relative_improvement(reference: float, candidate: float) -> float:
    if not np.isfinite(reference) or reference <= 0 or not np.isfinite(candidate):
        raise ValueError("relative improvement requires finite positive reference NMSE")
    return (reference - candidate) / reference


def screening_relative_improvement(reference_macro_nmse: float,
                                   candidate_macro_nmse: float) -> float:
    """Screen using the ratio of participant-macro NMSEs (protocol R2)."""
    return relative_improvement(float(reference_macro_nmse), float(candidate_macro_nmse))


def require_exact_endpoint(scan_rows: Sequence[tuple[str, str, dict]],
                           expected_scan_ids: Sequence[str],
                           expected_people: Sequence[str],
                           expected_folds: int = 4,
                           frames: int = 501, rois: int = ROI_COUNT) -> None:
    """Reject missing/duplicate/unexpected scan rows before endpoint aggregation.

    Each row is expected to represent a complete scan prediction; the supplied
    metrics must include a 64-vector ROI result to guard against accidental
    batch/window aggregation.
    """
    ids = [row[0] for row in scan_rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected_scan_ids):
        raise ValueError("endpoint scan coverage is incomplete, duplicated, or unexpected")
    people = {row[1] for row in scan_rows}
    if people != set(expected_people) or len(people) != 12:
        raise ValueError("endpoint participant coverage is incomplete or unexpected")
    if len(expected_scan_ids) != 15 or expected_folds != 4 or frames != 501 or rois != 64:
        raise ValueError("T1 endpoint contract must be 12 participants/15 scans/4 folds/501x64")
    for scan_id, person, metric in scan_rows:
        if participant(scan_id) != person:
            raise ValueError("endpoint participant identity differs from scan identity")
        roi_mse = np.asarray(metric.get("roi_mse", ()))
        if roi_mse.shape != (rois,) or not np.isfinite(roi_mse).all():
            raise ValueError("endpoint is missing complete-scan ROI metrics")


def fit_single_ridge(x_train: np.ndarray, y_train: np.ndarray,
                     x_eval: np.ndarray, normalized_alpha: float) -> np.ndarray:
    """Train-only scaling and P0/S1 normalized-alpha convention."""
    x_train = _require_finite_2d(x_train, "x_train")
    x_eval = _require_finite_2d(x_eval, "x_eval")
    y_train = _require_finite_2d(y_train, "y_train")
    if x_train.shape[0] != y_train.shape[0] or x_train.shape[1] != x_eval.shape[1]:
        raise ValueError("ridge input dimensions disagree")
    scaler = StandardScaler().fit(x_train)
    alpha = float(normalized_alpha) * len(x_train)
    model = SklearnRidge(alpha=alpha, fit_intercept=True, solver="svd")
    model.fit(scaler.transform(x_train), y_train)
    return model.predict(scaler.transform(x_eval))


def ridge_grid_predictions_reused_svd(
        x_train: np.ndarray, y_train: np.ndarray,
        x_eval_by_key: Mapping[str, np.ndarray],
        normalized_alphas: Sequence[float]) -> dict[float, dict[str, np.ndarray]]:
    """Compute the frozen Ridge alpha grid from one train-only SVD."""
    x_train = _require_finite_2d(x_train, "x_train").astype(np.float64, copy=False)
    y_train = _require_finite_2d(y_train, "y_train").astype(np.float64, copy=False)
    if x_train.shape[0] != y_train.shape[0] or not x_eval_by_key:
        raise ValueError("Ridge SVD-grid dimensions disagree")
    for key, value in x_eval_by_key.items():
        x = _require_finite_2d(value, f"x_eval[{key}]")
        if x.shape[1] != x_train.shape[1]:
            raise ValueError("Ridge SVD-grid feature dimension mismatch")
    alphas = np.asarray(normalized_alphas, dtype=np.float64)
    if np.any(~np.isfinite(alphas)) or np.any(alphas <= 0):
        raise ValueError("Ridge normalized-alpha grid must be finite and positive")
    scaler = StandardScaler().fit(x_train)
    xs = scaler.transform(x_train)
    y_mean = y_train.mean(axis=0)
    yc = y_train - y_mean
    u, singular, vt = np.linalg.svd(xs, full_matrices=False)
    projection = u.T @ yc
    eval_scaled = {key: scaler.transform(np.asarray(x, dtype=np.float64))
                   for key, x in x_eval_by_key.items()}
    result = {}
    for norm_alpha in alphas:
        factors = singular / (singular * singular + float(norm_alpha) * len(y_train))
        coef = vt.T @ (factors[:, None] * projection)
        result[float(norm_alpha)] = {key: x @ coef + y_mean
                                     for key, x in eval_scaled.items()}
    return result


def ridge_grid_predictions_cross_operator(
        x_train: np.ndarray,
        y_train_by_q: Mapping[float, np.ndarray],
        x_eval_by_key: Mapping[str, np.ndarray],
        normalized_alphas: Sequence[float]) -> dict[float, dict[float, dict[str, np.ndarray]]]:
    """Compute the frozen Ridge alpha grid across multiple target operators from one SVD."""
    if not y_train_by_q:
        raise ValueError("y_train_by_q must be non-empty")
    x_train = _require_finite_2d(x_train, "x_train").astype(np.float64, copy=False)
    if not x_eval_by_key:
        raise ValueError("Ridge SVD-grid evaluation inputs must be non-empty")
    for key, value in x_eval_by_key.items():
        x = _require_finite_2d(value, f"x_eval[{key}]")
        if x.shape[1] != x_train.shape[1]:
            raise ValueError("Ridge SVD-grid feature dimension mismatch")
    alphas = np.asarray(normalized_alphas, dtype=np.float64)
    if np.any(~np.isfinite(alphas)) or np.any(alphas <= 0):
        raise ValueError("Ridge normalized-alpha grid must be finite and positive")
    y_arrays: dict[float, np.ndarray] = {}
    for q, y_val in y_train_by_q.items():
        y_arr = _require_finite_2d(y_val, f"y_train[{q}]").astype(np.float64, copy=False)
        if y_arr.shape[0] != x_train.shape[0]:
            raise ValueError("Ridge SVD-grid dimensions disagree")
        y_arrays[float(q)] = y_arr

    scaler = StandardScaler().fit(x_train)
    xs = scaler.transform(x_train)
    u, singular, vt = np.linalg.svd(xs, full_matrices=False)
    eval_scaled = {key: scaler.transform(np.asarray(x, dtype=np.float64))
                   for key, x in x_eval_by_key.items()}
    n_train = len(x_train)
    out: dict[float, dict[float, dict[str, np.ndarray]]] = {}
    for q, y_train in y_arrays.items():
        y_mean = y_train.mean(axis=0)
        yc = y_train - y_mean
        projection = u.T @ yc
        q_result: dict[float, dict[str, np.ndarray]] = {}
        for norm_alpha in alphas:
            factors = singular / (singular * singular + float(norm_alpha) * n_train)
            coef = vt.T @ (factors[:, None] * projection)
            q_result[float(norm_alpha)] = {key: x @ coef + y_mean
                                           for key, x in eval_scaled.items()}
        out[q] = q_result
    return out


def _himalaya_source(source: str | Path | None = None):
    """Load pinned official source without installing or modifying an environment."""
    expected = "8d7a5218081c611ca56687f5d9e466845005744e"
    default_source = Path(__file__).resolve().parents[4] / "upstream" / "himalaya"
    path = Path(source or os.environ.get("T1_HIMALAYA_SOURCE", default_source)).resolve()
    if not (path / ".git").exists():
        raise RuntimeError(f"official Himalaya source checkout missing: {path}")
    import subprocess
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain"], text=True).strip()
    if revision != expected or status:
        raise RuntimeError("Himalaya source revision or working tree differs from pinned clean checkout")
    import sys
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    from himalaya.ridge import solve_banded_ridge_random_search, Ridge as HimalayaRidge
    import himalaya
    if himalaya.__version__ != "0.4.11" or not Path(himalaya.__file__).resolve().is_relative_to(path):
        raise RuntimeError("Himalaya import origin/version does not match pinned checkout")
    return solve_banded_ridge_random_search, HimalayaRidge


def _standardized_blocks(train_blocks: Sequence[np.ndarray], eval_blocks: Sequence[np.ndarray]):
    train_out, eval_out = [], []
    for xt, xe in zip(train_blocks, eval_blocks, strict=True):
        scaler = StandardScaler().fit(xt)
        train_out.append(scaler.transform(xt).astype(np.float64, copy=False))
        eval_out.append(scaler.transform(xe).astype(np.float64, copy=False))
    return train_out, eval_out


def banded_candidate_scores(train_blocks: Sequence[np.ndarray], valid_blocks: Sequence[np.ndarray],
                            y_train: np.ndarray, y_valid: np.ndarray,
                            normalized_alphas: Sequence[float], gamma_candidates: np.ndarray,
                            fit_target_variance: np.ndarray,
                            source: str | Path | None = None) -> np.ndarray:
    """Score official Himalaya simplex candidates on one held participant.

    Scaling is fitted outside Himalaya on this inner-fit partition. A single
    materialized split is passed to the official low-level solver, because its
    checker calls ``cv.split(Y)`` without ``groups``. Returned shape is
    (gamma, alpha, ROI); caller aggregates scan/participant and ROI metrics.
    """
    solver, _ = _himalaya_source(source)
    xs_train, xs_valid = _standardized_blocks(train_blocks, valid_blocks)
    n_train = len(y_train)
    all_xs = [np.concatenate([a, b], axis=0) for a, b in zip(xs_train, xs_valid, strict=True)]
    y = np.concatenate([np.asarray(y_train, dtype=np.float64),
                        np.asarray(y_valid, dtype=np.float64)], axis=0)
    split = [(np.arange(n_train), np.arange(n_train, len(y)))]
    scores = np.empty((len(gamma_candidates), len(normalized_alphas), y.shape[1]), dtype=np.float64)
    for ai, norm_alpha in enumerate(normalized_alphas):
        # Official solver returns ``deltas, weights, scores, intercept`` when
        # fit_intercept=True; only the validation scores are needed here.
        _, _, fold_scores, _ = solver(
            Xs=all_xs, Y=y, n_iter=np.asarray(gamma_candidates, dtype=np.float64),
            alphas=float(norm_alpha) * n_train, fit_intercept=True,
            cv=split, return_weights=False, local_alpha=False,
            random_state=20261214, progress_bar=False, warn=False)
        # Himalaya's _select_best_alphas adds log(alpha)*1e-10 while choosing
        # among alphas. We call its official solver once per prescribed alpha
        # to preserve a gamma×alpha×ROI score cube; remove that internal tie
        # slope so the project selects on the declared raw MSE objective.
        raw_mse = (-np.asarray(fold_scores, dtype=np.float64)
                   + np.log(float(norm_alpha) * n_train) * 1e-10)
        scores[:, ai, :] = raw_mse / fit_target_variance[None, :]
    return scores


def banded_candidate_scores_reused_svd(
        train_blocks: Sequence[np.ndarray], valid_blocks: Sequence[np.ndarray],
        y_train: np.ndarray, y_valid: np.ndarray,
        normalized_alphas: Sequence[float], gamma_candidates: np.ndarray,
        fit_target_variance: np.ndarray) -> np.ndarray:
    """Equivalent primal-SVD scoring that reuses each gamma decomposition.

    This computes the same held-out MSE tensor as the pinned Himalaya solver,
    but avoids recomputing the SVD once per alpha. It is only a candidate for
    production use after parity tests against ``banded_candidate_scores``.
    """
    xt, xv = _standardized_blocks(train_blocks, valid_blocks)
    y_train = _require_finite_2d(y_train, "y_train").astype(np.float64, copy=False)
    y_valid = _require_finite_2d(y_valid, "y_valid").astype(np.float64, copy=False)
    gamma_candidates = np.asarray(gamma_candidates, dtype=np.float64)
    alphas = np.asarray(normalized_alphas, dtype=np.float64)
    target_variance = np.asarray(fit_target_variance, dtype=np.float64)
    if (len(xt) != len(xv) or gamma_candidates.ndim != 2
            or gamma_candidates.shape[1] != len(xt)
            or any(len(x) != y_train.shape[0] for x in train_blocks)
            or any(len(x) != y_valid.shape[0] for x in valid_blocks)
            or target_variance.shape != (y_train.shape[1],)
            or np.any(target_variance <= 0) or np.any(~np.isfinite(target_variance))
            or np.any(alphas <= 0) or np.any(~np.isfinite(alphas))):
        raise ValueError("reused-SVD banded scorer inputs are inconsistent")
    n_train = len(y_train)
    result = np.empty((len(gamma_candidates), len(alphas), y_train.shape[1]), dtype=np.float64)
    y_mean = y_train.mean(axis=0)
    yc = y_train - y_mean
    for gi, gamma in enumerate(gamma_candidates):
        if (np.any(gamma <= 0) or not np.isclose(gamma.sum(), 1.0, rtol=0, atol=1e-12)):
            raise ValueError("gamma candidates must be positive simplex rows")
        x = np.concatenate([block * np.sqrt(weight)
                            for block, weight in zip(xt, gamma, strict=True)], axis=1)
        xe = np.concatenate([block * np.sqrt(weight)
                             for block, weight in zip(xv, gamma, strict=True)], axis=1)
        x_mean = x.mean(axis=0)
        xc, xec = x - x_mean, xe - x_mean
        u, singular, vt = np.linalg.svd(xc, full_matrices=False)
        projection = u.T @ yc
        for ai, norm_alpha in enumerate(alphas):
            alpha = float(norm_alpha) * n_train
            factors = singular / (singular * singular + alpha)
            coef = vt.T @ (factors[:, None] * projection)
            prediction = xec @ coef + y_mean
            raw_mse = np.mean((y_valid - prediction) ** 2, axis=0)
            result[gi, ai] = raw_mse / target_variance
    return result


_CROSS_OP_STATE: dict = {}


def _score_one_gamma_cross_operator(gi: int) -> tuple[int, dict[float, np.ndarray]]:
    state = _CROSS_OP_STATE
    xt = state["xt"]
    xv = state["xv"]
    gamma = state["gamma_candidates"][gi]
    alphas = state["alphas"]
    n_train = state["n_train"]
    n_rois = state["n_rois"]
    y_train_by_q = state["y_train_by_q"]
    y_valid_by_q = state["y_valid_by_q"]
    target_var_by_q = state["target_var_by_q"]

    with threadpool_limits(limits=1):
        x = np.concatenate([block * np.sqrt(weight)
                            for block, weight in zip(xt, gamma, strict=True)], axis=1)
        xe = np.concatenate([block * np.sqrt(weight)
                             for block, weight in zip(xv, gamma, strict=True)], axis=1)
        x_mean = x.mean(axis=0)
        xc, xec = x - x_mean, xe - x_mean
        # For tall matrices (n_train > 1.2 * p), reduced QR + SVD(R) is
        # mathematically identical to SVD(xc) and avoids forming full U in O(n*p^2).
        if xc.shape[0] > int(1.2 * xc.shape[1]):
            q_mat, r_mat = np.linalg.qr(xc, mode="reduced")
            u_r, singular, vt = np.linalg.svd(r_mat, full_matrices=False)
            use_qr = True
        else:
            u, singular, vt = np.linalg.svd(xc, full_matrices=False)
            use_qr = False

        scores_by_q: dict[float, np.ndarray] = {}
        for q, y_train in y_train_by_q.items():
            y_mean = y_train.mean(axis=0)
            yc = y_train - y_mean
            projection = u_r.T @ (q_mat.T @ yc) if use_qr else u.T @ yc
            y_valid = y_valid_by_q[q]
            tvar = target_var_by_q[q]
            q_scores = np.empty((len(alphas), n_rois), dtype=np.float64)
            for ai, norm_alpha in enumerate(alphas):
                alpha = float(norm_alpha) * n_train
                factors = singular / (singular * singular + alpha)
                coef = vt.T @ (factors[:, None] * projection)
                prediction = xec @ coef + y_mean
                raw_mse = np.mean((y_valid - prediction) ** 2, axis=0)
                q_scores[ai] = raw_mse / tvar
            scores_by_q[q] = q_scores
        return gi, scores_by_q


def banded_candidate_scores_cross_operator(
        train_blocks: Sequence[np.ndarray],
        valid_blocks: Sequence[np.ndarray],
        y_train_by_q: Mapping[float, np.ndarray],
        y_valid_by_q: Mapping[float, np.ndarray],
        normalized_alphas: Sequence[float],
        gamma_candidates: np.ndarray,
        fit_target_variance_by_q: Mapping[float, np.ndarray],
        max_workers: int = 1) -> dict[float, np.ndarray]:
    """Compute banded candidate score tensors across all target operators from one SVD per gamma."""
    if not y_train_by_q or set(y_train_by_q) != set(y_valid_by_q) or set(y_train_by_q) != set(fit_target_variance_by_q):
        raise ValueError("cross-operator target dictionaries must share identical keys")
    xt, xv = _standardized_blocks(train_blocks, valid_blocks)
    gamma_candidates = np.asarray(gamma_candidates, dtype=np.float64)
    alphas = np.asarray(normalized_alphas, dtype=np.float64)
    if (len(xt) != len(xv) or gamma_candidates.ndim != 2
            or gamma_candidates.shape[1] != len(xt)
            or np.any(alphas <= 0) or np.any(~np.isfinite(alphas))):
        raise ValueError("cross-operator banded scorer inputs are inconsistent")
    for gi, gamma in enumerate(gamma_candidates):
        if np.any(gamma <= 0) or not np.isclose(gamma.sum(), 1.0, rtol=0, atol=1e-12):
            raise ValueError(f"gamma candidate {gi} must be a positive simplex row")

    q_keys = sorted(float(q) for q in y_train_by_q)
    y_tr = {}
    y_va = {}
    tvar = {}
    n_train = len(xt[0])
    n_valid = len(xv[0])
    n_rois = None
    for q in q_keys:
        yt = _require_finite_2d(y_train_by_q[q], f"y_train[{q}]").astype(np.float64, copy=False)
        yv = _require_finite_2d(y_valid_by_q[q], f"y_valid[{q}]").astype(np.float64, copy=False)
        tv = np.asarray(fit_target_variance_by_q[q], dtype=np.float64)
        if yt.shape[0] != n_train or yv.shape[0] != n_valid or yt.shape[1] != yv.shape[1]:
            raise ValueError("cross-operator target row/ROI counts disagree")
        if n_rois is None:
            n_rois = yt.shape[1]
        elif yt.shape[1] != n_rois:
            raise ValueError("cross-operator target ROI counts disagree")
        if tv.shape != (n_rois,) or np.any(tv <= 0) or np.any(~np.isfinite(tv)):
            raise ValueError("cross-operator target variance is invalid")
        y_tr[q], y_va[q], tvar[q] = yt, yv, tv

    results = {q: np.empty((len(gamma_candidates), len(alphas), n_rois), dtype=np.float64)
               for q in q_keys}
    _CROSS_OP_STATE.clear()
    _CROSS_OP_STATE.update({
        "xt": xt, "xv": xv, "gamma_candidates": gamma_candidates,
        "alphas": alphas, "n_train": n_train, "n_rois": n_rois,
        "y_train_by_q": y_tr, "y_valid_by_q": y_va, "target_var_by_q": tvar,
    })
    try:
        workers = max(1, int(max_workers))
        if workers > 1 and len(gamma_candidates) >= 4:
            ctx = mp.get_context("fork")
            with ProcessPoolExecutor(max_workers=min(workers, len(gamma_candidates)),
                                     mp_context=ctx) as pool:
                for gi, scores_by_q in pool.map(_score_one_gamma_cross_operator,
                                                range(len(gamma_candidates))):
                    for q in q_keys:
                        results[q][gi] = scores_by_q[q]
        else:
            for gi in range(len(gamma_candidates)):
                _, scores_by_q = _score_one_gamma_cross_operator(gi)
                for q in q_keys:
                    results[q][gi] = scores_by_q[q]
    finally:
        _CROSS_OP_STATE.clear()
    return results


def fit_banded_ridge(train_blocks: Sequence[np.ndarray], eval_blocks: Sequence[np.ndarray],
                     y_train: np.ndarray, gamma: np.ndarray, normalized_alpha: float,
                     source: str | Path | None = None) -> np.ndarray:
    """Refit the selected Himalaya group-ridge solution on training data only."""
    _, Ridge = _himalaya_source(source)
    xt, xe = _standardized_blocks(train_blocks, eval_blocks)
    gamma = np.asarray(gamma, dtype=np.float64)
    if gamma.shape != (len(xt),) or np.any(gamma <= 0) or not np.isclose(gamma.sum(), 1):
        raise ValueError("gamma must be a positive simplex vector matching feature blocks")
    x_train = np.concatenate([x * np.sqrt(g) for x, g in zip(xt, gamma, strict=True)], axis=1)
    x_eval = np.concatenate([x * np.sqrt(g) for x, g in zip(xe, gamma, strict=True)], axis=1)
    model = Ridge(alpha=float(normalized_alpha) * len(y_train), fit_intercept=True,
                  solver="svd", force_cpu=True)
    model.fit(x_train, np.asarray(y_train, dtype=np.float64))
    return model.predict(x_eval)


def select_global_grid(candidate_scores: np.ndarray, gamma_candidates: np.ndarray,
                       normalized_alphas: Sequence[float]) -> tuple[np.ndarray, float, float]:
    """Select one gamma/alpha by participant- and ROI-macro inner error."""
    scores = np.asarray(candidate_scores, dtype=np.float64)
    if scores.ndim != 4 or scores.shape[1:3] != (len(gamma_candidates), len(normalized_alphas)):
        raise ValueError("scores must have shape (inner participant, gamma, alpha, ROI)")
    aggregate = scores.mean(axis=(0, 3))
    gi, ai = np.unravel_index(np.argmin(aggregate), aggregate.shape)
    return np.asarray(gamma_candidates[gi]), float(normalized_alphas[ai]), float(aggregate[gi, ai])


def array_manifest_hash(metadata: Mapping) -> str:
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()

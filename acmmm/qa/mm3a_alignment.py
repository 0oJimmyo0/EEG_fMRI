"""Fixed, fit-participant-only conventional alignment baselines for MM-3A.

This module implements only the frozen ridge, rank-truncated ridge and
regularized CCA configurations. It performs no hyperparameter selection.
"""

from __future__ import annotations

import math

import numpy as np

from .mm3a_evaluation import reciprocal_rank


def fit_standardizer(train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit mean/scale on training rows and drop only training-constant columns."""
    x = np.asarray(train, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError("training features must be finite nonempty 2-D data with at least two rows")
    mean = x.mean(axis=0)
    scale = x.std(axis=0, ddof=0)
    keep = np.isfinite(scale) & (scale > 0)
    if not np.any(keep):
        raise ValueError("all training features are constant")
    return mean[keep], scale[keep], keep


def transform_standardizer(
    values: np.ndarray, fitted: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> np.ndarray:
    """Apply a training-only standardizer without fitting on evaluation rows."""
    x = np.asarray(values, dtype=np.float64)
    mean, scale, keep = fitted
    if x.ndim != 2 or x.shape[1] != keep.size or not np.isfinite(x).all():
        raise ValueError("input feature axes or values do not match the fitted standardizer")
    result = (x[:, keep] - mean) / scale
    if not np.isfinite(result).all():
        raise ValueError("standardized features contain nonfinite values")
    return result


def _validate_pair(train_x: np.ndarray, train_y: np.ndarray,
                   eval_x: np.ndarray, eval_y: np.ndarray) -> tuple[np.ndarray, ...]:
    arrays = tuple(np.asarray(value, dtype=np.float64)
                   for value in (train_x, train_y, eval_x, eval_y))
    x_train, y_train, x_eval, y_eval = arrays
    if any(value.ndim != 2 or value.shape[0] == 0 or value.shape[1] == 0 for value in arrays):
        raise ValueError("alignment inputs must be nonempty 2-D feature matrices")
    if x_train.shape[0] != y_train.shape[0] or x_eval.shape[0] != y_eval.shape[0]:
        raise ValueError("paired fitting/evaluation rows must correspond")
    if x_train.shape[0] < 2 or x_eval.shape[0] < 2:
        raise ValueError("at least two fitting and evaluation pairs are required")
    if not all(np.isfinite(value).all() for value in arrays):
        raise ValueError("alignment inputs contain nonfinite values")
    return arrays


def cosine_score_matrix(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """Cosine similarities with fail-closed zero-norm handling."""
    q = np.asarray(query, dtype=np.float64)
    g = np.asarray(gallery, dtype=np.float64)
    if q.ndim != 2 or g.ndim != 2 or q.shape[1] != g.shape[1]:
        raise ValueError("query and gallery must have matching feature dimensions")
    if not np.isfinite(q).all() or not np.isfinite(g).all():
        raise ValueError("query or gallery contains nonfinite values")
    qnorm = np.linalg.norm(q, axis=1)
    gnorm = np.linalg.norm(g, axis=1)
    if np.any(qnorm <= 0) or np.any(gnorm <= 0):
        raise ValueError("cosine retrieval is undefined for zero-norm rows")
    return (q @ g.T) / qnorm[:, None] / gnorm[None, :]


def _ridge_coefficient(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    if not math.isfinite(alpha) or alpha != 1.0:
        raise ValueError("MM-3A ridge alpha is frozen at 1.0")
    # Dual solve is stable when the feature dimension is much larger than K.
    gram = x @ x.T
    coefficient = x.T @ np.linalg.solve(gram + alpha * np.eye(x.shape[0]), y)
    if not np.isfinite(coefficient).all():
        raise ValueError("ridge coefficient contains nonfinite values")
    return coefficient


def _truncate_rank(coefficient: np.ndarray, rank: int) -> np.ndarray:
    if rank != 4:
        raise ValueError("MM-3A reduced-rank ridge rank is frozen at 4")
    u, singular, vh = np.linalg.svd(coefficient, full_matrices=False)
    keep = min(rank, singular.size)
    result = (u[:, :keep] * singular[:keep]) @ vh[:keep, :]
    if not np.isfinite(result).all():
        raise ValueError("reduced-rank coefficient contains nonfinite values")
    return result


def _directions(
    train_x: np.ndarray, train_y: np.ndarray, eval_x: np.ndarray, eval_y: np.ndarray,
    *, rank: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    sx = fit_standardizer(train_x)
    sy = fit_standardizer(train_y)
    x_train, y_train = transform_standardizer(train_x, sx), transform_standardizer(train_y, sy)
    x_eval, y_eval = transform_standardizer(eval_x, sx), transform_standardizer(eval_y, sy)
    b_xy = _ridge_coefficient(x_train, y_train, 1.0)
    b_yx = _ridge_coefficient(y_train, x_train, 1.0)
    if rank is not None:
        b_xy, b_yx = _truncate_rank(b_xy, rank), _truncate_rank(b_yx, rank)
    return cosine_score_matrix(x_eval @ b_xy, y_eval), cosine_score_matrix(y_eval @ b_yx, x_eval)


def ridge_scores(train_x: np.ndarray, train_y: np.ndarray,
                 eval_x: np.ndarray, eval_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fixed alpha-1 multioutput ridge scores in both retrieval directions."""
    arrays = _validate_pair(train_x, train_y, eval_x, eval_y)
    return _directions(*arrays)


def reduced_rank_ridge_scores(
    train_x: np.ndarray, train_y: np.ndarray, eval_x: np.ndarray, eval_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed alpha-1 ridge maps truncated to rank four, scored both ways."""
    arrays = _validate_pair(train_x, train_y, eval_x, eval_y)
    return _directions(*arrays, rank=4)


def _inverse_sqrt_regularized(covariance: np.ndarray) -> np.ndarray:
    dimension = covariance.shape[0]
    regularizer = 0.1 * float(np.trace(covariance)) / dimension
    if not math.isfinite(regularizer) or regularizer <= 0:
        raise ValueError("CCA covariance has nonpositive trace")
    values, vectors = np.linalg.eigh(covariance + regularizer * np.eye(dimension))
    if np.any(values <= 0) or not np.isfinite(values).all():
        raise ValueError("regularized CCA covariance is not positive definite")
    return (vectors * (1.0 / np.sqrt(values))) @ vectors.T


def regularized_cca_scores(
    train_x: np.ndarray, train_y: np.ndarray, eval_x: np.ndarray, eval_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Four-dimensional CCA with fit-only means, scales and covariance ridge.

    When the fit sample is rank-limited, use min(4, K_fit-1, d_x, d_y), as
    frozen in the MM-3A pre-score protocol.
    """
    arrays = _validate_pair(train_x, train_y, eval_x, eval_y)
    x_train_raw, y_train_raw, x_eval_raw, y_eval_raw = arrays
    sx, sy = fit_standardizer(x_train_raw), fit_standardizer(y_train_raw)
    x_train, y_train = transform_standardizer(x_train_raw, sx), transform_standardizer(y_train_raw, sy)
    x_eval, y_eval = transform_standardizer(x_eval_raw, sx), transform_standardizer(y_eval_raw, sy)
    n = x_train.shape[0]
    rank = min(4, n - 1, x_train.shape[1], y_train.shape[1])
    if rank < 1:
        raise ValueError("regularized CCA has no supported canonical dimensions")
    cov_x = (x_train.T @ x_train) / (n - 1)
    cov_y = (y_train.T @ y_train) / (n - 1)
    cross = (x_train.T @ y_train) / (n - 1)
    wx = _inverse_sqrt_regularized(cov_x)
    wy = _inverse_sqrt_regularized(cov_y)
    u, singular, vh = np.linalg.svd(wx @ cross @ wy, full_matrices=False)
    if not np.isfinite(singular).all():
        raise ValueError("regularized CCA decomposition is nonfinite")
    proj_x = wx @ u[:, :rank]
    proj_y = wy @ vh[:rank, :].T
    return cosine_score_matrix(x_eval @ proj_x, y_eval @ proj_y), cosine_score_matrix(y_eval @ proj_y, x_eval @ proj_x)


def score_directions(scores_xy: np.ndarray, scores_yx: np.ndarray) -> dict[str, object]:
    """Summarize independently fitted EEG→fMRI and fMRI→EEG retrieval."""
    xy = np.asarray(scores_xy)
    yx = np.asarray(scores_yx)
    if xy.shape != yx.shape or xy.ndim != 2 or xy.shape[0] != xy.shape[1]:
        raise ValueError("both retrieval directions must be square matched galleries")
    positive = tuple(range(xy.shape[0]))
    mrr_xy, rr_xy = reciprocal_rank(xy, positive)
    mrr_yx, rr_yx = reciprocal_rank(yx, positive)
    return {
        "query_to_gallery_mrr": mrr_xy,
        "gallery_to_query_mrr": mrr_yx,
        "bidirectional_mrr": (mrr_xy + mrr_yx) / 2.0,
        "query_to_gallery_reciprocal_ranks": rr_xy,
        "gallery_to_query_reciprocal_ranks": rr_yx,
    }

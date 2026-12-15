"""Small fail-closed evaluation primitives for the MM-3A development study.

Linear CKA follows Kornblith et al., ICML 2019:
https://proceedings.mlr.press/v97/kornblith19a.html
The MRR implementation uses reciprocal rank with average-rank handling for
ties; gallery chance is reported separately and is not a significance test.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math

import numpy as np


def require_exact_identity(expected: Mapping, actual: Mapping, *, label: str) -> None:
    """Require exact metadata equality so stale/mixed feature caches fail closed."""
    if dict(expected) != dict(actual):
        differing = sorted(k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k))
        raise ValueError(f"{label} identity mismatch: {differing}")


def require_disjoint_roles(fit_roles: Iterable[str], evaluation_roles: Iterable[str]) -> None:
    """Reject any participant role appearing in both fitting and evaluation."""
    fit = frozenset(fit_roles)
    evaluation = frozenset(evaluation_roles)
    if not fit or not evaluation:
        raise ValueError("fitting and evaluation roles must both be nonempty")
    overlap = fit & evaluation
    if overlap:
        raise ValueError("participant-role leakage between fitting and evaluation")


def require_matched_candidate_ids(
    c0_ids: Sequence[str], c5_ids: Sequence[str], *, minimum_gallery_size: int = 8
) -> tuple[str, ...]:
    """Freeze identical, unique observations for both timing conventions."""
    if minimum_gallery_size < 2:
        raise ValueError("minimum gallery size must be at least two")
    left = tuple(c0_ids)
    right = tuple(c5_ids)
    if not left or len(set(left)) != len(left) or len(set(right)) != len(right):
        raise ValueError("candidate identifiers must be nonempty and unique")
    if left != right:
        raise ValueError("C0 and C5 candidate identifiers are not matched in the same order")
    if len(left) < minimum_gallery_size:
        raise ValueError("candidate gallery is below the frozen minimum size")
    return left


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Compute centered linear CKA from paired observations, not coordinates."""
    left = np.asarray(x, dtype=np.float64)
    right = np.asarray(y, dtype=np.float64)
    if left.ndim != 2 or right.ndim != 2 or left.shape[0] != right.shape[0]:
        raise ValueError("CKA inputs must be 2-D with the same observation count")
    if left.shape[0] < 3 or left.shape[1] == 0 or right.shape[1] == 0:
        raise ValueError("CKA requires at least three paired observations and nonempty features")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("CKA inputs contain nonfinite values")
    left = left - left.mean(axis=0, keepdims=True)
    right = right - right.mean(axis=0, keepdims=True)
    cross = left.T @ right
    left_gram = left.T @ left
    right_gram = right.T @ right
    denominator = float(np.linalg.norm(left_gram, ord="fro") * np.linalg.norm(right_gram, ord="fro"))
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("CKA is undefined for a constant or degenerate representation")
    value = float(np.sum(cross * cross) / denominator)
    if not math.isfinite(value) or value < -1e-10 or value > 1.0 + 1e-8:
        raise ValueError("CKA result is outside its valid numerical range")
    return min(1.0, max(0.0, value))


def cyclic_shift_cka_null(x: np.ndarray, y: np.ndarray) -> tuple[float, ...]:
    """Return all nonzero cyclic row shifts; values are descriptive, not p-values."""
    left = np.asarray(x)
    right = np.asarray(y)
    if left.ndim != 2 or right.ndim != 2 or left.shape[0] != right.shape[0]:
        raise ValueError("null inputs must be paired 2-D matrices")
    if left.shape[0] < 3:
        raise ValueError("cyclic null requires at least three observations")
    return tuple(linear_cka(left, np.roll(right, shift, axis=0))
                 for shift in range(1, left.shape[0]))


def reciprocal_rank(scores: np.ndarray, positive_columns: Sequence[int]) -> tuple[float, tuple[float, ...]]:
    """Return MRR and per-query reciprocal ranks with average-rank ties."""
    matrix = np.asarray(scores, dtype=np.float64)
    positives = tuple(int(index) for index in positive_columns)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 2:
        raise ValueError("scores must contain at least one query and a two-item gallery")
    if matrix.shape[0] != len(positives) or not np.isfinite(matrix).all():
        raise ValueError("score rows and positive labels must match and be finite")
    reciprocal = []
    for row, positive in zip(matrix, positives):
        if positive < 0 or positive >= matrix.shape[1]:
            raise ValueError("positive gallery label is outside candidate set")
        value = row[positive]
        greater = int(np.count_nonzero(row > value))
        tied = int(np.count_nonzero(row == value))
        rank = 1.0 + greater + (tied - 1) / 2.0
        reciprocal.append(1.0 / rank)
    return float(np.mean(reciprocal)), tuple(float(v) for v in reciprocal)


def bidirectional_mrr(scores: np.ndarray) -> dict[str, float | tuple[float, ...]]:
    """Compute both retrieval directions from one square query-gallery score matrix."""
    matrix = np.asarray(scores, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("bidirectional retrieval requires a square matched-candidate score matrix")
    labels = tuple(range(matrix.shape[0]))
    forward, forward_rr = reciprocal_rank(matrix, labels)
    reverse, reverse_rr = reciprocal_rank(matrix.T, labels)
    return {
        "query_to_gallery_mrr": forward,
        "gallery_to_query_mrr": reverse,
        "bidirectional_mrr": (forward + reverse) / 2.0,
        "query_to_gallery_reciprocal_ranks": forward_rr,
        "gallery_to_query_reciprocal_ranks": reverse_rr,
    }


def random_ranking_mrr_chance(gallery_size: int) -> float:
    """Expected MRR for a uniformly random single-positive ranking of size K."""
    if gallery_size < 2:
        raise ValueError("gallery size must be at least two")
    return sum(1.0 / rank for rank in range(1, gallery_size + 1)) / gallery_size

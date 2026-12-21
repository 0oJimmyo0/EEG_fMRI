#!/usr/bin/env python3
"""PB-N1 schedule engine (deterministic NumPy float64 synthetic specification).

Reference implementation principles inspected at pinned public commits:
- CAPE https://github.com/dzungdinhh/CAPE @ cd983aecee5e71fd7059796ee27d487fa88ddbf7
  cape/scoring.py (temporal prefix/future masking and acquisition cost)
- GDFS https://github.com/iancovert/dynamic-selection @ e2b6f7403fdac4d217ac2ec5dea96acd60240b60
  dynamic_selection/greedy.py (observed-input masking with binary masks)
The exchange engine below is our own frozen PB-N1 specification (see CMJ_PBN1_SPEC_FROZEN.json).
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

COST_CONSERVATION_TOL = 1e-12


def validate_costs(costs: Sequence[float], m_expected: int | None = None) -> np.ndarray:
    c = np.asarray(costs, dtype=np.float64)
    if c.ndim != 1:
        raise ValueError("costs must be a 1-D array")
    if m_expected is not None and c.shape[0] != int(m_expected):
        raise ValueError(f"costs length {c.shape[0]} != M {m_expected}")
    if not np.isfinite(c).all():
        raise ValueError("costs must be finite")
    if np.any(c <= 0.0):
        raise ValueError("costs must be strictly positive")
    return c.copy()


def validate_mask(A: np.ndarray, t_expected: int | None = None, m_expected: int | None = None) -> np.ndarray:
    arr = np.asarray(A)
    if arr.ndim != 2:
        raise ValueError("A must have shape [T, M]")
    if t_expected is not None and arr.shape[0] != int(t_expected):
        raise ValueError(f"A T {arr.shape[0]} != {t_expected}")
    if m_expected is not None and arr.shape[1] != int(m_expected):
        raise ValueError(f"A M {arr.shape[1]} != {m_expected}")
    if arr.dtype.kind not in ("i", "u", "b"):
        # allow integer-valued float masks only if exactly 0/1? Spec says binary masks;
        # production rejects non-integer binary representations rather than guessing.
        if not np.isfinite(arr).all() or not np.all((arr == 0) | (arr == 1)):
            raise ValueError("A must be binary {0,1}")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("A must be binary {0,1}")
    return arr.astype(np.int8, copy=True)


def periodic_schedule(T: int, M: int, strides: Sequence[int], phases: Sequence[int]) -> np.ndarray:
    """Periodic reference schedule: cheap m=0 always observed; m>0 if t % stride[m] == phase[m]."""
    T_i, M_i = int(T), int(M)
    if T_i < 1 or M_i < 2:
        raise ValueError("require T>=1 and M>=2")
    if len(strides) != M_i or len(phases) != M_i:
        raise ValueError("strides/phases length must equal M")
    A = np.zeros((T_i, M_i), dtype=np.int8)
    for m in range(M_i):
        stride = int(strides[m])
        phase = int(phases[m])
        if stride <= 0:
            raise ValueError("strides must be positive integers")
        if phase < 0 or phase >= stride:
            raise ValueError("phases must satisfy 0 <= phase < stride")
        if m == 0:
            A[:, 0] = 1
        else:
            for t in range(T_i):
                if t % stride == phase:
                    A[t, m] = 1
    return A


def modality_counts(A: np.ndarray) -> np.ndarray:
    arr = validate_mask(A)
    return arr.sum(axis=0, dtype=np.int64)


def total_cost(A: np.ndarray, costs: Sequence[float]) -> float:
    arr = validate_mask(A)
    c = validate_costs(costs, m_expected=arr.shape[1])
    return float(np.sum(arr.astype(np.float64) * c[None, :], dtype=np.float64))


def _validate_exchange_indices(A: np.ndarray, t: int, s: int, m: int) -> Tuple[int, int, int]:
    if isinstance(t, bool) or isinstance(s, bool) or isinstance(m, bool):
        raise ValueError("indices must be integers, not bool")
    t_i, s_i, m_i = int(t), int(s), int(m)
    if t_i != t or s_i != s or m_i != m:
        raise ValueError("indices must be integers")
    T, M = A.shape
    if m_i <= 0 or m_i >= M:
        raise ValueError("m must satisfy 1 <= m < M (cheap modality m=0 may not be exchanged)")
    if not (0 <= t_i < s_i < T):
        raise ValueError("require 0 <= t < s < T")
    if int(A[t_i, m_i]) != 0:
        raise ValueError("require A[t,m] == 0")
    if int(A[s_i, m_i]) != 1:
        raise ValueError("require A[s,m] == 1")
    return t_i, s_i, m_i


def is_valid_exchange(A: np.ndarray, t: int, s: int, m: int, costs: Sequence[float]) -> bool:
    try:
        arr = validate_mask(A)
        _validate_exchange_indices(arr, t, s, m)
        apply_exchange(arr, t, s, m, costs)
        return True
    except (ValueError, TypeError):
        return False


def apply_exchange(A: np.ndarray, t: int, s: int, m: int, costs: Sequence[float]) -> np.ndarray:
    """Validate and apply A' = A + e(t,m) - e(s,m) as a single exchange."""
    arr = validate_mask(A)
    c = validate_costs(costs, m_expected=arr.shape[1])
    t_i, s_i, m_i = _validate_exchange_indices(arr, t, s, m)
    candidate = arr.copy()
    candidate[t_i, m_i] = 1
    candidate[s_i, m_i] = 0
    validate_mask(candidate, t_expected=arr.shape[0], m_expected=arr.shape[1])
    expected = arr.copy()
    expected[t_i, m_i] = 1
    expected[s_i, m_i] = 0
    if not np.array_equal(candidate, expected):
        raise ValueError("candidate differs outside exchange cells")
    if not np.array_equal(np.sum(candidate, axis=0, dtype=np.int64), np.sum(arr, axis=0, dtype=np.int64)):
        raise ValueError("per-modality observation counts not conserved")
    if not np.array_equal(candidate[:, 0], arr[:, 0]):
        raise ValueError("cheap modality unchanged invariant violated")
    if t_i > 0 and not np.array_equal(candidate[:t_i, :], arr[:t_i, :]):
        raise ValueError("unchanged past invariant violated")
    cost_diff = abs(total_cost(candidate, c) - total_cost(arr, c))
    if cost_diff > COST_CONSERVATION_TOL:
        raise ValueError(f"total cost not conserved within 1e-12 (diff={cost_diff})")
    return candidate


def enumerate_valid_exchanges(A: np.ndarray, costs: Sequence[float] | None = None) -> List[Tuple[int, int, int]]:
    """Return all valid single exchanges sorted lexicographically by (t, s, m)."""
    arr = validate_mask(A)
    if costs is not None:
        validate_costs(costs, m_expected=arr.shape[1])
    T, M = arr.shape
    out: List[Tuple[int, int, int]] = []
    for m in range(1, M):
        for s in range(T):
            if int(arr[s, m]) != 1:
                continue
            for t in range(s):
                if int(arr[t, m]) != 0:
                    continue
                if costs is not None:
                    apply_exchange(arr, t, s, m, costs)
                out.append((t, s, m))
    out.sort(key=lambda x: (x[0], x[1], x[2]))
    return out

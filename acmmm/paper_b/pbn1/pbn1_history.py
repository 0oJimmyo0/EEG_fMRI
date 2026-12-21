#!/usr/bin/env python3
"""PB-N1 causal pre-decision history construction (labels excluded by construction)."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from pbn1_schedule import validate_costs, validate_mask


def validate_X(X: np.ndarray, T: int | None = None, M: int | None = None, D: int | None = None) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError("X must have shape [T, M, D]")
    if T is not None and arr.shape[0] != int(T):
        raise ValueError("X T mismatch")
    if M is not None and arr.shape[1] != int(M):
        raise ValueError("X M mismatch")
    if D is not None and arr.shape[2] != int(D):
        raise ValueError("X D mismatch")
    if not np.isfinite(arr).all():
        raise ValueError("X must be finite")
    return arr


def build_history(
    X: np.ndarray,
    A: np.ndarray,
    reference_schedule: np.ndarray,
    costs: Sequence[float],
    t: int,
) -> Dict[str, np.ndarray | int]:
    """Build pre-decision H_t.

    H_t contains only:
    - cheap modality m=0 observations through t inclusive (mask=1);
    - previously acquired expensive observations strictly before t where A[u,m]=1;
    - zeros for all excluded entries (including current-time expensive m>0 and future);
    - times 0..t, costs copy, and the known full binary reference schedule (no payload).
    It never accepts labels and never copies future/unacquired payload values.
    """
    Xv = validate_X(X)
    Av = validate_mask(A, t_expected=Xv.shape[0], m_expected=Xv.shape[1])
    T, M, D = Xv.shape
    if isinstance(t, bool) or int(t) != t:
        raise ValueError("t must be an integer")
    ti = int(t)
    if not (0 <= ti < T):
        raise ValueError("0 <= t < T required")
    ref = validate_mask(reference_schedule, t_expected=T, m_expected=M)
    c = validate_costs(costs, m_expected=M)
    mask = np.zeros((ti + 1, M), dtype=np.int8)
    mask[:, 0] = 1  # cheap observations through t inclusive
    if ti > 0:
        for m in range(1, M):
            mask[:ti, m] = Av[:ti, m]  # expensive observations strictly before t only
    # mask[ti, m>0] remains 0 even if A[ti,m] == 1 (pre-decision history excludes it)
    obs = np.zeros((ti + 1, M, D), dtype=np.float64)
    allowed = mask.astype(bool)
    obs[allowed] = Xv[: ti + 1][allowed]
    return {
        "t": ti,
        "obs": obs,
        "mask": mask,
        "times": np.arange(ti + 1, dtype=np.int64),
        "costs": c.copy(),
        "reference_schedule": ref.copy(),
    }


def effect_of_history(history: Dict[str, np.ndarray | int]) -> np.ndarray:
    """Return the causal additive observation effect sum_m H.obs[t,m,:] without labels."""
    obs = np.asarray(history["obs"], dtype=np.float64)
    if obs.ndim != 3:
        raise ValueError("history obs shape invalid")
    return obs

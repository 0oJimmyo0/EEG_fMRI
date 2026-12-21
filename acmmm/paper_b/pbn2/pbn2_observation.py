#!/usr/bin/env python3
"""PB-N2 strict observation interface: accepts only observed payloads and known schedule metadata.

Policy-facing adapter must not accept a full-stream payload tensor or labels. Unavailable payload
entries are represented by a singleton sentinel that is never converted or numerically inspected.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

import numpy as np


class UnavailablePayload:
    """Singleton sentinel for an unavailable payload slot; numeric conversion is forbidden."""

    def __repr__(self) -> str:
        return "<UNAVAILABLE>"

    def __array__(self, *args, **kwargs):
        raise RuntimeError("UNAVAILABLE sentinel must never be inspected as an array")

    def __float__(self):
        raise RuntimeError("UNAVAILABLE sentinel must never be inspected as a float")


UNAVAILABLE = UnavailablePayload()
_REQUIRED_METADATA = {"T", "M", "D", "costs", "reference_schedule"}


def _validate_schedule_metadata(schedule_metadata: Mapping[str, Any]):
    if not isinstance(schedule_metadata, Mapping):
        raise ValueError("schedule_metadata must be a mapping")
    keys = set(schedule_metadata.keys())
    if keys != _REQUIRED_METADATA:
        raise ValueError("schedule_metadata must contain exactly T,M,D,costs,reference_schedule")
    T = int(schedule_metadata["T"])
    M = int(schedule_metadata["M"])
    D = int(schedule_metadata["D"])
    if T < 1 or M < 2 or D < 1:
        raise ValueError("require T>=1, M>=2, D>=1")
    ref = np.asarray(schedule_metadata["reference_schedule"])
    if ref.shape != (T, M) or not np.all((ref == 0) | (ref == 1)):
        raise ValueError("reference_schedule must be binary shape (T,M)")
    ref = ref.astype(np.int8, copy=True)
    costs = np.asarray(schedule_metadata["costs"], dtype=np.float64)
    if costs.shape != (M,) or not np.isfinite(costs).all() or np.any(costs <= 0):
        raise ValueError("costs must be positive finite shape (M,)")
    return T, M, D, costs.copy(), ref


def build_strict_history(
    decision_time: int,
    payloads: Mapping[tuple[int, int], Any],
    schedule_metadata: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build policy view from observed payloads only plus known schedule metadata.

    payloads: mapping (u,m) -> finite 1-D numeric payload of length D or UNAVAILABLE sentinel.
    Only keys with 0 <= u <= decision_time and 0 <= m < M are accepted; future keys are rejected.
    Omitted keys are treated as unavailable (mask=0, obs=0). Only supplied observed payloads are
    numerically validated; the policy interface performs no full-stream payload validation.
    """
    if isinstance(decision_time, bool) or int(decision_time) != decision_time:
        raise ValueError("decision_time must be an integer")
    ti = int(decision_time)
    T, M, D, costs, ref = _validate_schedule_metadata(schedule_metadata)
    if not (0 <= ti < T):
        raise ValueError("require 0 <= decision_time < T")
    if not isinstance(payloads, Mapping):
        raise ValueError("payloads must be a mapping")
    obs = np.zeros((ti + 1, M, D), dtype=np.float64)
    mask = np.zeros((ti + 1, M), dtype=np.int8)
    for key, value in payloads.items():
        if not (isinstance(key, tuple) and len(key) == 2):
            raise ValueError("payload keys must be (time, modality) tuples")
        u, m = key
        if isinstance(u, bool) or isinstance(m, bool) or int(u) != u or int(m) != m:
            raise ValueError("payload key indices must be integers")
        u_i, m_i = int(u), int(m)
        if u_i > ti:
            raise ValueError("future payload key is not accepted by policy interface")
        if u_i < 0 or m_i < 0 or m_i >= M:
            raise ValueError("payload key out of range")
        if value is UNAVAILABLE:
            # Never inspect/convert sentinel; mask stays 0 and obs stays 0.
            continue
        if isinstance(value, UnavailablePayload):
            raise ValueError("UNAVAILABLE sentinel must be the module singleton")
        # Validate only supplied observed payloads; no full-stream validation here.
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != (D,):
            raise ValueError("observed payload must have shape (D,)")
        if not np.isfinite(arr).all():
            raise ValueError("observed payload must be finite")
        obs[u_i, m_i, :] = arr
        mask[u_i, m_i] = 1
    return {
        "t": ti,
        "obs": obs,
        "mask": mask,
        "times": np.arange(ti + 1, dtype=np.int64),
        "costs": costs,
        "reference_schedule": ref,
    }

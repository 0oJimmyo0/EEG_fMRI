"""Fail-closed identities for frozen MM-3A input and representation caches.

This module validates metadata and array contracts. It does not establish
scientific correspondence between modalities or score representations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import math

import numpy as np


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def validate_cache_identity(
    identity: Mapping[str, object],
    *,
    expected: Mapping[str, object],
    allowed_roles: Sequence[str] = ("DEV-0", "DEV-1"),
) -> None:
    """Require exact frozen identity and reject sealed/non-development roles."""
    if identity.get("role") not in tuple(allowed_roles):
        raise ValueError("cache role is outside the authorized development set")
    if identity.get("reserved_access") != "DENIED":
        raise ValueError("reserved-participant access must remain denied")
    differences = sorted(
        key for key, value in expected.items() if identity.get(key) != value
    )
    if differences:
        raise ValueError(f"cache identity mismatch: {differences}")


def validate_candidate_arrays(
    arrays: Mapping[str, np.ndarray],
    *,
    expected_candidates: Sequence[int],
    minimum_gallery_size: int = 8,
    required_features: Sequence[str] = (),
) -> tuple[int, ...]:
    """Check exact C0/C5 candidates and finite, nondegenerate feature rows."""
    if minimum_gallery_size < 2:
        raise ValueError("minimum gallery size must be at least two")
    expected = tuple(int(value) for value in expected_candidates)
    if len(expected) < minimum_gallery_size or len(set(expected)) != len(expected):
        raise ValueError("frozen candidate gallery is invalid or below its floor")
    for scenario in ("C0", "C5"):
        key = f"{scenario}_candidate_indices"
        if key not in arrays:
            raise ValueError(f"missing candidate identity array: {key}")
        actual = tuple(int(value) for value in np.asarray(arrays[key]).reshape(-1))
        if actual != expected:
            raise ValueError(f"{scenario} candidate identity/order mismatch")
    for name in required_features:
        for scenario in ("C0", "C5"):
            key = f"{scenario}_{name}"
            if key not in arrays:
                raise ValueError(f"missing required feature array: {key}")
            values = np.asarray(arrays[key])
            if values.ndim != 2 or values.shape[0] != len(expected) or values.shape[1] == 0:
                raise ValueError(f"invalid feature axes: {key}")
            if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
                raise ValueError(f"non-numeric or nonfinite feature values: {key}")
            if not math.isfinite(float(np.std(values.astype(np.float64)))) or float(
                np.std(values.astype(np.float64))
            ) <= 0:
                raise ValueError(f"constant feature cache: {key}")
    return expected


def validate_artifact_bytes(payload: bytes, expected_sha256: str, expected_bytes: int) -> None:
    """Bind an artifact to its verified local digest and exact byte count."""
    if len(payload) != int(expected_bytes):
        raise ValueError("cache artifact byte count mismatch")
    if sha256_bytes(payload) != expected_sha256:
        raise ValueError("cache artifact SHA-256 mismatch")

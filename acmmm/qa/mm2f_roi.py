"""Fail-closed extraction of the Brain-JEPA ordered 450 ROI time series.

Brain-JEPA's project clarification places Tian subcortical ROIs before
Schaefer cortical ROIs: https://github.com/Eric-LRL/Brain-JEPA/issues/15.
ANTsPy documents that ``apply_transforms`` maps a moving image into the
fixed image domain and recommends ``genericLabel`` for label images:
https://antspyx.readthedocs.io/en/stable/registration.html#ants.registration.apply_transforms.
The spatial transform is performed before calling this array-only extractor.
"""

from __future__ import annotations

import numpy as np


def _validate_atlas(labels: np.ndarray, expected_count: int, name: str) -> tuple[np.ndarray, np.ndarray]:
    atlas = np.asarray(labels)
    if atlas.ndim != 3:
        raise ValueError(f"{name} atlas must be a 3-D label volume")
    if not np.issubdtype(atlas.dtype, np.integer):
        if not np.isfinite(atlas).all() or not np.equal(atlas, np.floor(atlas)).all():
            raise ValueError(f"{name} atlas contains non-integer labels")
        atlas = atlas.astype(np.int64)
    present = np.unique(atlas)
    if present.size == 0 or present[0] < 0 or present[-1] > expected_count:
        raise ValueError(f"{name} atlas contains unexpected labels")
    expected = np.arange(1, expected_count + 1, dtype=np.int64)
    missing = np.setdiff1d(expected, present, assume_unique=True)
    if missing.size:
        raise ValueError(f"{name} atlas missing labels: {missing.tolist()}")
    counts = np.bincount(atlas.astype(np.int64, copy=False).ravel(), minlength=expected_count + 1)[1:]
    if counts.size != expected_count or np.any(counts == 0):
        raise ValueError(f"{name} atlas contains empty regions")
    return atlas, counts


def extract_ordered_450(
    bold_4d: np.ndarray,
    schaefer_400: np.ndarray,
    tian_s3_50: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Average BOLD within Tian 1..50 then Schaefer 1..400 labels.

    Inputs must already occupy the same verified 3-D spatial grid. The output
    uses the source-defined row order and retains the original BOLD time axis.
    It deliberately performs no normalization or temporal resampling.
    """
    data = np.asarray(bold_4d)
    if data.ndim != 4:
        raise ValueError("BOLD input must be a 4-D spatial-by-time array")
    if not np.issubdtype(data.dtype, np.number) or not np.isfinite(data).all():
        raise ValueError("BOLD input contains nonfinite or nonnumeric values")
    sch, sch_counts = _validate_atlas(schaefer_400, 400, "Schaefer-400")
    tian, tian_counts = _validate_atlas(tian_s3_50, 50, "Tian-S3")
    if data.shape[:3] != sch.shape or data.shape[:3] != tian.shape:
        raise ValueError("BOLD and atlas spatial dimensions differ")
    if np.any((sch > 0) & (tian > 0)):
        raise ValueError("Tian and Schaefer atlases overlap in the target grid")

    rows: list[np.ndarray] = []
    for atlas, count in ((tian, 50), (sch, 400)):
        for label in range(1, count + 1):
            values = data[atlas == label, :]
            if values.shape[0] == 0:
                raise ValueError(f"empty parcel label {label}")
            mean = values.mean(axis=0, dtype=np.float64)
            if not np.isfinite(mean).all():
                raise ValueError(f"nonfinite time series for label {label}")
            if np.ptp(mean) == 0:
                raise ValueError(f"constant time series for label {label}")
            rows.append(mean)
    result = np.stack(rows, axis=0)
    if result.shape != (450, data.shape[3]):
        raise ValueError("extracted ROI matrix has unexpected shape")
    counts = np.concatenate((tian_counts, sch_counts))
    return result, counts

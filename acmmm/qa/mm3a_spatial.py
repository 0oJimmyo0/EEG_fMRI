"""Source-backed NATVIEW spatial adaptation and ordered ROI extraction.

The transform order and interpolation semantics follow the pinned MM-2F asset
contract and ANTsPy ``apply_transforms`` reference. Continuous 4-D BOLD is
warped with ``linear`` interpolation and ``imagetype=3``; the Schaefer label
volume uses ``genericLabel``. Tian-S3 is already in the target space. This is a
documented spatial adaptation, not a claim of native Brain-JEPA preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from acmmm.qa.mm2f_roi import extract_ordered_450


@dataclass(frozen=True)
class SpatialExtraction:
    transformed_bold: np.ndarray
    schaefer_labels: np.ndarray
    tian_labels: np.ndarray
    brain_mask: np.ndarray
    observed_brain_support: np.ndarray
    roi: np.ndarray
    voxel_counts: np.ndarray
    roi_coverage_fraction: np.ndarray
    tr_seconds: float


def _shape3(image: Any) -> tuple[int, int, int]:
    shape = tuple(int(x) for x in image.shape)
    if len(shape) not in (3, 4):
        raise ValueError("spatial image must have three axes, with optional time axis")
    return shape[:3]


def _spatial_geometry(image: Any) -> tuple[tuple[int, ...], np.ndarray, np.ndarray, np.ndarray]:
    ndim = len(tuple(image.shape))
    if ndim not in (3, 4):
        raise ValueError("spatial image must have three axes, with optional time axis")
    spacing = np.asarray(image.spacing, dtype=np.float64)[:3]
    origin = np.asarray(image.origin, dtype=np.float64)[:3]
    direction = np.asarray(image.direction, dtype=np.float64)[:3, :3]
    if spacing.shape != (3,) or origin.shape != (3,) or direction.shape != (3, 3):
        raise ValueError("image spatial geometry is malformed")
    if not np.isfinite(spacing).all() or not np.isfinite(origin).all() or not np.isfinite(direction).all():
        raise ValueError("image spatial geometry is nonfinite")
    return _shape3(image), spacing, origin, direction


def _same_spatial_geometry(left: Any, right: Any) -> bool:
    a_shape, a_spacing, a_origin, a_direction = _spatial_geometry(left)
    b_shape, b_spacing, b_origin, b_direction = _spatial_geometry(right)
    return (
        a_shape == b_shape
        and np.allclose(a_spacing, b_spacing, rtol=0, atol=1e-5)
        and np.allclose(a_origin, b_origin, rtol=0, atol=1e-5)
        and np.allclose(a_direction, b_direction, rtol=0, atol=1e-6)
    )


def observed_support_mask(bold: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    """Exclude target-mask voxels outside the transformed BOLD field of view.

    NATVIEW's transformed 4-D derivative uses zero-valued background outside
    the acquired support. A target-space anatomical mask can extend beyond
    that field of view, so ROI means must not average those fill zeros as data.
    """
    data = np.asarray(bold)
    mask = np.asarray(brain_mask)
    if data.ndim != 4 or mask.ndim != 3 or data.shape[:3] != mask.shape:
        raise ValueError("BOLD and brain mask must have matching spatial axes")
    if not np.issubdtype(data.dtype, np.number) or not np.isfinite(data).all():
        raise ValueError("BOLD must be finite numeric data")
    if not np.isfinite(mask).all() or not np.isin(mask, (0, 1, False, True)).all():
        raise ValueError("brain mask must be finite and binary")
    support = np.any(data != 0, axis=3) & mask.astype(bool, copy=False)
    if not support.any():
        raise ValueError("BOLD has no observed voxels inside the target brain mask")
    return support


def transform_and_extract_450(
    ants: Any,
    source_bold: Any,
    source_reference: Any,
    target_reference: Any,
    transform_path: str,
    schaefer_source: Any,
    tian_target: Any,
    brain_mask_target: Any,
) -> SpatialExtraction:
    """Warp one run, validate target-space products, then extract 450 ROIs.

    ``source_reference`` must be the exact pinned CCS 3-mm reference. The BOLD
    spatial geometry is checked against it before applying the approved
    NLin6Asym-to-NLin2009cAsym transform. The function never edits NIfTI
    headers, changes TR, fills missing parcels, or normalizes the ROI series.
    """
    if len(tuple(source_bold.shape)) != 4:
        raise ValueError("BOLD must be a 4-D spatial-by-time image")
    if not _same_spatial_geometry(source_bold, source_reference):
        raise ValueError("source BOLD grid differs from the pinned CCS reference")
    if len(tuple(target_reference.shape)) != 3:
        raise ValueError("target reference must be a 3-D anatomical image")
    if not transform_path:
        raise ValueError("pinned spatial transform path is required")

    input_time = int(source_bold.shape[3])
    input_spacing = tuple(float(x) for x in source_bold.spacing)
    if len(input_spacing) != 4 or not np.isfinite(input_spacing[3]) or input_spacing[3] <= 0:
        raise ValueError("BOLD temporal spacing is invalid")

    warped_bold = ants.apply_transforms(
        fixed=target_reference,
        moving=source_bold,
        transformlist=[transform_path],
        interpolator="linear",
        imagetype=3,
        singleprecision=True,
    )
    warped_schaefer = ants.apply_transforms(
        fixed=target_reference,
        moving=schaefer_source,
        transformlist=[transform_path],
        interpolator="genericLabel",
        singleprecision=True,
    )

    if len(tuple(warped_bold.shape)) != 4 or int(warped_bold.shape[3]) != input_time:
        raise ValueError("spatial transform changed the BOLD time axis")
    if not np.isclose(float(warped_bold.spacing[3]), input_spacing[3], rtol=0, atol=1e-5):
        raise ValueError("spatial transform changed BOLD TR")
    for name, image in (
        ("transformed BOLD", warped_bold),
        ("Schaefer labels", warped_schaefer),
        ("Tian labels", tian_target),
        ("brain mask", brain_mask_target),
    ):
        if not _same_spatial_geometry(image, target_reference):
            raise ValueError(f"{name} target geometry differs from the reference")

    bold = np.asarray(warped_bold.numpy(), dtype=np.float32)
    schaefer = np.asarray(warped_schaefer.numpy())
    tian = np.asarray(tian_target.numpy())
    mask_values = np.asarray(brain_mask_target.numpy())
    if bold.shape != tuple(target_reference.shape) + (input_time,):
        raise ValueError("transformed BOLD axes do not match target geometry and source time")
    if not np.isfinite(bold).all() or not np.ptp(bold):
        raise ValueError("transformed BOLD is nonfinite or constant")
    if not np.isfinite(mask_values).all() or not np.isin(mask_values, (0, 1)).all():
        raise ValueError("target brain mask must be finite and binary")
    if not np.isfinite(schaefer).all() or not np.equal(schaefer, np.floor(schaefer)).all():
        raise ValueError("transformed Schaefer atlas is not an integer label map")
    if not np.isfinite(tian).all() or not np.equal(tian, np.floor(tian)).all():
        raise ValueError("Tian atlas is not an integer label map")

    schaefer_i = schaefer.astype(np.int32, copy=False)
    tian_i = tian.astype(np.int32, copy=False)
    mask = mask_values.astype(bool, copy=False)
    observed = observed_support_mask(bold, mask)
    roi, voxel_counts = extract_ordered_450(
        bold, schaefer_i, tian_i, brain_mask=observed
    )
    coverage = []
    for atlas, count in ((tian_i, 50), (schaefer_i, 400)):
        for label in range(1, count + 1):
            anatomical = (atlas == label) & mask
            if not anatomical.any():
                raise ValueError(f"empty anatomical parcel label {label}")
            coverage.append(float(((atlas == label) & observed).sum() / anatomical.sum()))
    return SpatialExtraction(
        transformed_bold=bold,
        schaefer_labels=schaefer_i,
        tian_labels=tian_i,
        brain_mask=mask,
        observed_brain_support=observed,
        roi=roi.astype(np.float32, copy=False),
        voxel_counts=voxel_counts,
        roi_coverage_fraction=np.asarray(coverage, dtype=np.float32),
        tr_seconds=input_spacing[3],
    )

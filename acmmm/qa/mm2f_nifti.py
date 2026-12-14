"""NIfTI header and array checks for MM-2F.

NiBabel's image model keeps the data array, voxel-to-world affine and header
metadata distinct; see https://nipy.org/nibabel/coordinate_systems.html and
https://nipy.org/nibabel/nifti_images.html. Grid agreement is not proof of
anatomical registration or reference-space identity.
"""

from __future__ import annotations

import numpy as np
import nibabel as nib


def spatial_metadata(image: nib.spatialimages.SpatialImage) -> dict:
    qform, qcode = image.header.get_qform(coded=True)
    sform, scode = image.header.get_sform(coded=True)
    units = image.header.get_xyzt_units()
    return {
        "shape": tuple(int(x) for x in image.shape),
        "spatial_zooms": tuple(float(x) for x in image.header.get_zooms()[:3]),
        "temporal_zoom": float(image.header.get_zooms()[3]) if len(image.shape) > 3 else None,
        "spatial_units": units[0],
        "temporal_units": units[1],
        "orientation": tuple(nib.aff2axcodes(image.affine)),
        "affine": np.asarray(image.affine, dtype=float),
        "qform": None if qform is None else np.asarray(qform, dtype=float),
        "qform_code": None if qcode is None else int(qcode),
        "sform": None if sform is None else np.asarray(sform, dtype=float),
        "sform_code": None if scode is None else int(scode),
    }


def require_same_voxel_grid(image: nib.spatialimages.SpatialImage,
                            reference: nib.spatialimages.SpatialImage,
                            atol: float = 1e-4) -> None:
    if tuple(image.shape[:3]) != tuple(reference.shape[:3]):
        raise ValueError("spatial dimensions differ")
    if not np.allclose(image.affine, reference.affine, rtol=0.0, atol=atol):
        raise ValueError("voxel-to-world affines differ")


def require_consistent_forms(image: nib.spatialimages.SpatialImage,
                             atol: float = 1e-4) -> None:
    qform, _ = image.header.get_qform(coded=True)
    sform, _ = image.header.get_sform(coded=True)
    if qform is None or sform is None:
        raise ValueError("qform or sform is undefined")
    if not np.allclose(qform, sform, rtol=0.0, atol=atol):
        raise ValueError("qform and sform matrices differ")


def require_finite(data: np.ndarray) -> dict:
    array = np.asarray(data)
    finite = np.isfinite(array)
    if not finite.all():
        raise ValueError(f"nonfinite values: {int(array.size - finite.sum())}")
    if array.size == 0:
        raise ValueError("empty image data")
    return {
        "count": int(array.size),
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean(dtype=np.float64)),
        "std": float(array.std(dtype=np.float64)),
        "constant": bool(array.max() == array.min()),
    }


def world_bounds(image: nib.spatialimages.SpatialImage) -> tuple[tuple[float, float], ...]:
    shape = image.shape[:3]
    corners = np.array([[i, j, k, 1.0]
                        for i in (0, shape[0] - 1)
                        for j in (0, shape[1] - 1)
                        for k in (0, shape[2] - 1)])
    world = (image.affine @ corners.T).T[:, :3]
    return tuple((float(world[:, axis].min()), float(world[:, axis].max()))
                 for axis in range(3))

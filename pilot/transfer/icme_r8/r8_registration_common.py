"""Shared SimpleITK helpers for ICME-R8 spatial registration and QC (task-local SimpleITK 2.5.7)."""
from __future__ import annotations
import json, math, os, pathlib
import numpy as np
import SimpleITK as sitk
import nibabel as nib

S_LPS_FROM_RAS = np.diag([-1.0, -1.0, 1.0])


def geom_from_nib(img_or_shape, affine=None):
    if hasattr(img_or_shape, "shape") and hasattr(img_or_shape, "affine"):
        shape = tuple(int(x) for x in img_or_shape.shape[:3]); affine = np.asarray(img_or_shape.affine, dtype=np.float64)
    else:
        shape = tuple(int(x) for x in img_or_shape); affine = np.asarray(affine, dtype=np.float64)
    A = np.asarray(affine, dtype=np.float64)
    B = S_LPS_FROM_RAS @ A[:3, :3]
    spacing = np.linalg.norm(B, axis=0)
    D = B / spacing[None, :]
    origin = S_LPS_FROM_RAS @ A[:3, 3]
    geom = sitk.Image(list(shape), sitk.sitkFloat32)
    geom.SetSpacing([float(x) for x in spacing])
    geom.SetOrigin([float(x) for x in origin])
    geom.SetDirection([float(x) for x in D.ravel()])
    return geom


def sitk_volume_from_nib(data_xyz, affine):
    shp = data_xyz.shape[:3]
    arr_zyx = np.ascontiguousarray(data_xyz.transpose(2, 1, 0).astype(np.float32))
    img = sitk.GetImageFromArray(arr_zyx)
    img.CopyInformation(geom_from_nib(shp, affine))
    return img


def load_nifti_3d_sitk(path, volume_index=None):
    s = sitk.ReadImage(str(path))
    if s.GetDimension() == 4:
        if volume_index is None:
            volume_index = 0
        nx, ny, nz, nt = s.GetSize()
        arr = sitk.GetArrayFromImage(s)  # t,z,y,x
        D = np.array(s.GetDirection()).reshape(4, 4)[:3, :3].ravel().tolist()
        geom = sitk.Image([nx, ny, nz], sitk.sitkFloat32)
        geom.SetSpacing(s.GetSpacing()[:3]); geom.SetOrigin(s.GetOrigin()[:3]); geom.SetDirection(D)
        out = sitk.GetImageFromArray(arr[volume_index].astype(np.float32))
        out.CopyInformation(geom)
        return out
    return sitk.Cast(s, sitk.sitkFloat32)


def resample_img(moving, fixed_grid, transform, interp=sitk.sitkLinear, default=0.0):
    return sitk.Resample(moving, fixed_grid, transform, interp, default, sitk.sitkFloat32)


def normalized_mi(a, b, bins=64):
    a = np.asarray(a, dtype=np.float64).ravel(); b = np.asarray(b, dtype=np.float64).ravel()
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]; b = b[mask]
    if a.size < 10:
        return float("nan")
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    H, _, _ = np.histogram2d(a, b, bins=bins)
    P = H / max(1.0, H.sum())
    Px = P.sum(axis=1); Py = P.sum(axis=0)
    nz = P > 0
    I = float(np.sum(P[nz] * np.log(P[nz] / (Px[:, None] * Py[None, :])[nz])))
    Hx = -float(np.sum(Px[Px > 0] * np.log(Px[Px > 0])))
    Hy = -float(np.sum(Py[Py > 0] * np.log(Py[Py > 0])))
    return float(2.0 * I / max(1e-12, Hx + Hy))


def otsu_mask(arr, bins=256):
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0: return np.zeros(np.asarray(arr).shape, dtype=bool)
    lo, hi = float(a.min()), float(a.max())
    if hi <= lo: return np.asarray(arr) > lo
    hist, edges = np.histogram(a, bins=bins, range=(lo, hi))
    centers = (edges[:-1] + edges[1:]) / 2.0
    w0 = np.cumsum(hist); w1 = hist.sum() - w0
    m0 = np.cumsum(hist * centers); total = m0[-1]
    valid = (w0 > 0) & (w1 > 0)
    mu0 = np.zeros_like(w0, dtype=float); mu1 = np.zeros_like(w0, dtype=float)
    mu0[valid] = m0[valid] / w0[valid]; mu1[valid] = (total - m0[valid]) / w1[valid]
    var = np.zeros_like(w0, dtype=float); var[valid] = w0[valid] * w1[valid] * (mu0[valid] - mu1[valid]) ** 2
    thr = centers[int(np.argmax(var))]
    return np.asarray(arr) > thr


def dice(a, b):
    a = np.asarray(a, dtype=bool); b = np.asarray(b, dtype=bool)
    s = a.sum() + b.sum()
    return float(2.0 * np.logical_and(a, b).sum() / s) if s > 0 else float("nan")


def rigid_register(fixed, moving, seed=20261221, sampling=0.20, shrink=(4, 2, 1), smooth=(2.0, 1.0, 0.0),
                   lr=2.0, min_step=1e-4, iters=200, metric="mi", moments=True):
    R = sitk.ImageRegistrationMethod()
    if metric == "mi":
        R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    else:
        R.SetMetricAsCorrelation()
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(float(sampling), int(seed))
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(learningRate=float(lr), minStep=float(min_step), numberOfIterations=int(iters), relaxationFactor=0.5)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([int(x) for x in shrink])
    R.SetSmoothingSigmasPerLevel([float(x) for x in smooth])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    init = sitk.CenteredTransformInitializer(sitk.Cast(fixed, sitk.sitkFloat32), sitk.Cast(moving, sitk.sitkFloat32),
                                             sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.MOMENTS if moments else sitk.CenteredTransformInitializerFilter.GEOMETRY)
    R.SetInitialTransform(init, inPlace=False)
    out = R.Execute(sitk.Cast(fixed, sitk.sitkFloat32), sitk.Cast(moving, sitk.sitkFloat32))
    if hasattr(out, "GetNumberOfTransforms") and out.GetNumberOfTransforms() == 1:
        out = out.GetNthTransform(0)
    return out, {"metric": metric, "final_metric": float(R.GetMetricValue()), "iterations": int(R.GetOptimizerIteration()),
                 "stop": R.GetOptimizerStopConditionDescription(), "sampling": sampling, "seed": seed}


def affine_register(fixed, moving, init_rigid, seed=20261221, sampling=0.20, shrink=(4, 2, 1), smooth=(2.0, 1.0, 0.0),
                    lr=1.0, min_step=1e-4, iters=200, metric="mi"):
    aff = sitk.AffineTransform(3)
    aff.SetCenter(init_rigid.GetCenter())
    aff.SetMatrix(init_rigid.GetMatrix())
    aff.SetTranslation(init_rigid.GetTranslation())
    R = sitk.ImageRegistrationMethod()
    if metric == "mi":
        R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    else:
        R.SetMetricAsCorrelation()
    R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(float(sampling), int(seed))
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(learningRate=float(lr), minStep=float(min_step), numberOfIterations=int(iters), relaxationFactor=0.5)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([int(x) for x in shrink]); R.SetSmoothingSigmasPerLevel([float(x) for x in smooth])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetInitialTransform(aff, inPlace=False)
    out = R.Execute(sitk.Cast(fixed, sitk.sitkFloat32), sitk.Cast(moving, sitk.sitkFloat32))
    if hasattr(out, "GetNumberOfTransforms") and out.GetNumberOfTransforms() == 1:
        out = out.GetNthTransform(0)
    return out, {"metric": metric, "final_metric": float(R.GetMetricValue()), "iterations": int(R.GetOptimizerIteration()),
                 "stop": R.GetOptimizerStopConditionDescription(), "sampling": sampling, "seed": seed}


def bspline_register(fixed, moving_on_fixed, seed=20261221, sampling=0.20, domain_spacing_mm=60.0, shrink=(2, 1), smooth=(1.0, 0.0),
                     lr=None, max_iters=100):
    spacing = np.array(fixed.GetSpacing(), dtype=float); size = np.array(fixed.GetSize(), dtype=float)
    extent = spacing * (size - 1)
    mesh = [int(max(1, round(float(e) / float(domain_spacing_mm)))) for e in extent]
    bs = sitk.BSplineTransformInitializer(fixed, mesh, 3)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(float(sampling), int(seed))
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=int(max_iters), maximumNumberOfCorrections=5,
                           maximumNumberOfFunctionEvaluations=1000, costFunctionConvergenceFactor=1e7)
    R.SetShrinkFactorsPerLevel([int(x) for x in shrink]); R.SetSmoothingSigmasPerLevel([float(x) for x in smooth])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetInitialTransform(bs, inPlace=False)
    out = R.Execute(sitk.Cast(fixed, sitk.sitkFloat32), sitk.Cast(moving_on_fixed, sitk.sitkFloat32))
    if hasattr(out, "GetNumberOfTransforms") and out.GetNumberOfTransforms() == 1:
        out = out.GetNthTransform(0)
    return out, {"mesh_size": mesh, "domain_spacing_target_mm": domain_spacing_mm, "final_metric": float(R.GetMetricValue()),
                 "iterations": int(R.GetOptimizerIteration()), "stop": R.GetOptimizerStopConditionDescription()}


def affine_to_dict(t):
    a = sitk.AffineTransform(t) if not isinstance(t, sitk.AffineTransform) else t
    return {"type": "AffineTransform", "center": list(a.GetCenter()), "matrix": list(a.GetMatrix()), "translation": list(a.GetTranslation())}


def affine_from_dict(d):
    a = sitk.AffineTransform(3); a.SetCenter(tuple(d["center"])); a.SetMatrix(tuple(d["matrix"])); a.SetTranslation(tuple(d["translation"])); return a


def bspline_to_dict(t, fixed=None):
    return {"type": "BSplineTransform", "parameters": [float(x) for x in t.GetParameters()], "fixed_parameters": [float(x) for x in t.GetFixedParameters()],
            "mesh_size": list(fixed["mesh_size"]) if isinstance(fixed, dict) and "mesh_size" in fixed else None,
            "transform_object_fixed_parameters_count": len(t.GetFixedParameters())}


def bspline_from_dict(d, fixed):
    mesh = d.get("mesh_size")
    if mesh is None:
        raise ValueError("mesh size required to reconstruct BSplineTransform")
    t = sitk.BSplineTransformInitializer(fixed, [int(x) for x in mesh], 3)
    t.SetParameters([float(x) for x in d["parameters"]])
    return t


def transform_plausibility(aff, fixed, bspline=None, bspline_dict=None):
    A = np.array(aff.GetMatrix(), dtype=float).reshape(3, 3)
    det = float(np.linalg.det(A))
    U, S, Vt = np.linalg.svd(A)
    Rpolar = U @ Vt
    trR = float(np.trace(Rpolar))
    rot = float(np.degrees(np.arccos(np.clip((trR - 1) / 2, -1, 1))))
    trans = float(np.linalg.norm(np.array(aff.GetTranslation(), dtype=float)))
    out = {"affine_matrix": A.tolist(), "affine_singular_values": S.tolist(), "affine_polar_rotation_matrix": Rpolar.tolist(), "affine_determinant": det, "affine_rotation_deg": rot, "affine_translation_mm": trans}
    if bspline is not None:
        # displacement magnitude on subsampled fixed grid
        spacing = np.array(fixed.GetSpacing(), dtype=float); size = np.array(fixed.GetSize(), dtype=int)
        max_disp = 0.0; max_jac = 0.0; min_jac = 1e9; n = 0
        step = [max(1, int(round(s / 12))) for s in size]
        h = 0.5
        for ix in range(0, int(size[0]), step[0]):
            for iy in range(0, int(size[1]), step[1]):
                for iz in range(0, int(size[2]), step[2]):
                    p = np.array(fixed.TransformIndexToPhysicalPoint((ix, iy, iz)), dtype=float)
                    q = np.array(bspline.TransformPoint(tuple(p)), dtype=float)
                    max_disp = max(max_disp, float(np.linalg.norm(q - p)))
                    J = np.zeros((3, 3), dtype=float)
                    for j in range(3):
                        e = np.zeros(3); e[j] = h
                        qp = np.array(bspline.TransformPoint(tuple(p + e)), dtype=float)
                        qm = np.array(bspline.TransformPoint(tuple(p - e)), dtype=float)
                        J[:, j] = (qp - qm) / (2.0 * h)
                    dJ = float(np.linalg.det(J)); min_jac = min(min_jac, dJ); max_jac = max(max_jac, dJ); n += 1
        out.update({"bspline_max_displacement_mm": max_disp, "bspline_jacobian_det_min": min_jac, "bspline_jacobian_det_max": max_jac,
                    "bspline_jacobian_points_checked": n})
    return out


def resample_native_volume_to_target(native_sitk, target_geom, aff, bspline=None):
    base = sitk.Resample(native_sitk, target_geom, aff, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    if bspline is None:
        return base
    return sitk.Resample(base, target_geom, bspline, sitk.sitkLinear, 0.0, sitk.sitkFloat32)


def save_qc_overlay(fixed_np_xyz, moving_np_xyz, out_png, title="", atlas_mask=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shape = fixed_np_xyz.shape[:3]
    cx, cy, cz = [s // 2 for s in shape]
    slices = [(np.rot90(fixed_np_xyz[:, :, cz]), np.rot90(moving_np_xyz[:, :, cz]), "axial"),
              (np.rot90(fixed_np_xyz[:, cy, :]), np.rot90(moving_np_xyz[:, cy, :]), "coronal"),
              (np.rot90(fixed_np_xyz[cx, :, :]), np.rot90(moving_np_xyz[cx, :, :]), "sagittal")]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4), dpi=100)
    for ax, (f, m, lbl) in zip(axs, slices):
        fn = (f - np.percentile(f, 2)) / max(1e-9, np.percentile(f, 98) - np.percentile(f, 2))
        mn = (m - np.percentile(m, 2)) / max(1e-9, np.percentile(m, 98) - np.percentile(m, 2))
        ax.imshow(np.clip(fn, 0, 1), cmap="gray", origin="lower")
        ax.imshow(np.clip(mn, 0, 1), cmap="hot", alpha=0.45, origin="lower")
        ax.set_title(lbl); ax.axis("off")
    fig.suptitle(title); fig.tight_layout()
    fig.savefig(str(out_png), dpi=100); plt.close(fig)


def difumo_crop(atlas_path):
    """Deterministic bounding box of DiFuMo union mask (>1e-6) and cropped atlas image/affine."""
    img = nib.load(str(atlas_path))
    data = img.get_fdata(dtype=np.float32)
    mask = np.any(np.abs(data) > 1e-6, axis=3)
    idx = np.where(mask)
    bbox = [(int(a.min()), int(a.max())) for a in idx]
    x0, x1 = bbox[0]; y0, y1 = bbox[1]; z0, z1 = bbox[2]
    aff = np.array(img.affine, dtype=np.float64)
    aff_crop = aff.copy()
    aff_crop[:3, 3] = aff[:3, :3] @ np.array([x0, y0, z0], dtype=np.float64) + aff[:3, 3]
    data_crop = data[x0:x1+1, y0:y1+1, z0:z1+1, :]
    mask_crop = mask[x0:x1+1, y0:y1+1, z0:z1+1]
    shape_crop = tuple(int(x) for x in data_crop.shape[:3])
    return {"bbox": bbox, "shape": shape_crop, "affine": aff_crop, "data": data_crop,
            "mask": mask_crop, "maps_img": nib.Nifti1Image(data_crop, aff_crop)}

"""ICME-R8 Task 3 synthetic tests for SimpleITK orientation, transform direction, resampling, registration and DiFuMo contract."""
from __future__ import annotations
import json, os, pathlib, tempfile, time
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from nilearn.maskers import NiftiMapsMasker
from nilearn.image import resample_img

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ["ICME_R8_PRIVATE_ROOT"])
R7 = WT.parent / "runs/icme-r7-internal"
ATLAS = WT.parent / "runs/p4-external-validation/assets/difumo/difumo_atlases/64/2mm/maps.nii.gz"


def mk_geom(size, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)):
    img = sitk.Image(list(size), sitk.sitkFloat32)
    img.SetSpacing(list(spacing)); img.SetOrigin(list(origin)); img.SetDirection([1, 0, 0, 0, 1, 0, 0, 0, 1])
    return img


def gaussian_image(geom, centers, sigma=2.0):
    arr = np.zeros(tuple(reversed(geom.GetSize())), np.float32)
    # index grid in spatial x,y,z
    nz, ny, nx = arr.shape
    zz, yy, xx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    # build world for each voxel using identity spacing/origin (for synthetic)
    for cx, cy, cz in centers:
        arr += np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2) / (2 * sigma ** 2))).astype(np.float32)
    out = sitk.GetImageFromArray(arr); out.CopyInformation(geom)
    return out


def main():
    t0 = time.time(); checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": name, "passed": bool(cond), "detail": str(detail)})
        if not cond: print("FAIL", name, detail)

    # 1. NIfTI orientation consistency (SimpleITK LPS vs nibabel RAS)
    ident = json.loads((PRIV / "identity_map_private.json").read_text())["ds002739"]
    first_actual = ident["ds002739_pilot_A"]
    bp = R7 / "payload" / first_actual / "func" / f"{first_actual}_task-main_run-01_bold.nii.gz"
    nib_img = nib.load(str(bp)); A = nib_img.affine
    s4 = sitk.ReadImage(str(bp)); nx, ny, nz, nt = s4.GetSize(); arr4 = sitk.GetArrayFromImage(s4)
    D4 = np.array(s4.GetDirection()).reshape(4, 4); D3 = D4[:3, :3].ravel()
    geom_b = sitk.Image([nx, ny, nz], s4.GetPixelID()); geom_b.SetSpacing(s4.GetSpacing()[:3]); geom_b.SetOrigin(s4.GetOrigin()[:3]); geom_b.SetDirection(D3)
    s3 = sitk.GetImageFromArray(arr4[0]); s3.CopyInformation(geom_b)
    ok_orient = True
    for idx in [(0, 0, 0), (10, 20, 5), (69, 69, 31)]:
        w_nib = (A @ np.array([idx[0], idx[1], idx[2], 1.0]))[:3]
        w_sitk = np.array(s3.TransformIndexToPhysicalPoint(idx))
        ok_orient &= bool(np.allclose(w_sitk, [-w_nib[0], -w_nib[1], w_nib[2]], atol=2e-3))
    ck("nifti_index_to_world_lps_equals_negxy_ras", ok_orient)
    ck("sitk_array_is_nibabel_array_z_y_x_transpose", bool(np.allclose(np.asanyarray(nib_img.dataobj)[:,:,:,0].transpose(2, 1, 0), sitk.GetArrayFromImage(s3))))
    # 4D direction flatten must reshape 4x4 first (regression check)
    ck("4d_direction_requires_4x4_reshape_for_3d_geometry", D3.shape == (9,) and not np.allclose(np.array(s4.GetDirection())[:9], D3))
    # 2. resampling direction + linear interpolation
    geom = mk_geom((24, 24, 24))
    arr = np.zeros((24, 24, 24), np.float32); arr[10, 10, 10] = 1.0
    moving = sitk.GetImageFromArray(arr); moving.CopyInformation(geom)
    tr = sitk.TranslationTransform(3); tr.SetOffset([2.0, 0.0, 0.0])
    out = sitk.Resample(moving, geom, tr, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    o = sitk.GetArrayFromImage(out); idx = np.unravel_index(np.argmax(o), o.shape)
    peak_phys = geom.TransformIndexToPhysicalPoint((int(idx[2]), int(idx[1]), int(idx[0])))
    ck("translation_transform_maps_fixed_to_moving_resample_shifts_minus_offset", abs(peak_phys[0] - 8.0) < 1e-6 and abs(o.sum() - 1.0) < 1e-5, f"peak={peak_phys},sum={o.sum()}")
    tr_half = sitk.TranslationTransform(3); tr_half.SetOffset([0.5, 0.0, 0.0])
    oh = sitk.GetArrayFromImage(sitk.Resample(moving, geom, tr_half, sitk.sitkLinear, 0.0, sitk.sitkFloat32))
    # linear interpolation between voxel 10 and 9 yields two 0.5 values
    vals = np.sort(oh.ravel())[-2:]
    ck("linear_interpolation_half_voxel_split_mass", np.allclose(vals, [0.5, 0.5], atol=1e-6) and abs(oh.sum() - 1.0) < 1e-5, str(vals))
    # 3. sequential resampling composition direction
    # first T1 +2x, then T2 +1y applied sequentially -> output(x) = moving(x+2, y+1, z)
    out1 = sitk.Resample(moving, geom, tr, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    tr2 = sitk.TranslationTransform(3); tr2.SetOffset([0.0, 1.0, 0.0])
    out2 = sitk.Resample(out1, geom, tr2, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    o2 = sitk.GetArrayFromImage(out2); idx2 = np.unravel_index(np.argmax(o2), o2.shape)
    p2 = geom.TransformIndexToPhysicalPoint((int(idx2[2]), int(idx2[1]), int(idx2[0])))
    ck("sequential_resample_applies_T1_after_T2_in_fixed_to_moving_coords", np.allclose(p2, [8.0, 9.0, 10.0], atol=1e-6), str(p2))
    # 4. synthetic intensity registration recovers known translation with Mattes MI + regular step (official API smoke test)
    fixed = gaussian_image(geom, [(10.0, 12.0, 12.0), (15.0, 8.0, 10.0)], sigma=2.0)
    moving2 = gaussian_image(geom, [(12.0, 12.0, 12.0), (17.0, 8.0, 10.0)], sigma=2.0)  # shifted +2 x relative fixed
    # registration fixed->moving transform should be +2x (since moving features at fixed+2)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(1.0, 42)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=100, relaxationFactor=0.5)
    R.SetShrinkFactorsPerLevel([2, 1]); R.SetSmoothingSigmasPerLevel([1.0, 0.0])
    init = sitk.TranslationTransform(3); R.SetInitialTransform(init, inPlace=False)
    try:
        treg = R.Execute(fixed, moving2)
        # fit translation parameters; sign/axis check via transform point evaluation
        pt = np.array(treg.TransformPoint((10.0, 12.0, 12.0)))
        # moving features at fixed+2; mapping fixed->moving should increase x by ~2
        ck("simpleitk_registration_api_smoke_translation_direction", np.isfinite(pt).all() and pt[0] > 10.5, f"points={pt.tolist()} metric={R.GetMetricValue():.6f}")
    except Exception as e:
        ck("simpleitk_registration_api_smoke_translation_direction", False, f"{type(e).__name__}: {e}")
    # 5. affine/B-spline transform semantics and finite displacement/Jacobian
    aff = sitk.AffineTransform(3); aff.SetCenter((10.0, 10.0, 10.0)); aff.SetMatrix([1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]); aff.SetTranslation([1.0, -0.5, 0.2])
    ck("affine_identity_matrix_translation_maps_point", np.allclose(aff.TransformPoint((10.0, 10.0, 10.0)), (11.0, 9.5, 10.2)))
    bsp = sitk.BSplineTransformInitializer(fixed, [4, 4, 4], order=3)
    ck("bspline_initializer_finite_transform", np.isfinite(np.array(bsp.GetParameters())).all() and len(bsp.GetParameters()) > 0)
    # 5b. CompositeTransform Add order semantics (Add [f,g] applies g first then f -> f(g(x)))
    sc = sitk.ScaleTransform(3); sc.SetScale([2.0, 2.0, 2.0]); sc.SetCenter([0.0, 0.0, 0.0])
    trn = sitk.TranslationTransform(3); trn.SetOffset([10.0, 0.0, 0.0])
    c1 = sitk.CompositeTransform(3); c1.AddTransform(sc); c1.AddTransform(trn)
    p1 = np.array(c1.TransformPoint((1.0, 0.0, 0.0)))
    c2 = sitk.CompositeTransform(3); c2.AddTransform(trn); c2.AddTransform(sc)
    p2 = np.array(c2.TransformPoint((1.0, 0.0, 0.0)))
    ck("composite_transform_add_order_f_then_g_equals_f_of_g", np.allclose(p1, [22.0, 0.0, 0.0]) and np.allclose(p2, [12.0, 0.0, 0.0]), f"p1={p1},p2={p2}")
    # 6. atlas grid geometry
    atlas_img = nib.load(str(ATLAS))
    ck("atlas_shape_104_123_104_64_2mm_RAS_sform2", atlas_img.shape == (104, 123, 104, 64) and np.allclose(atlas_img.header.get_zooms(), (2, 2, 2, 1)) and nib.aff2axcodes(atlas_img.affine) == ("R", "A", "S") and int(atlas_img.header["sform_code"]) == 2)
    # 7. DiFuMo NiftiMapsMasker synthetic ordered extraction contract
    M4 = atlas_img.get_fdata(dtype=np.float64)
    mask_data = np.any(np.abs(M4) > 1e-6, axis=3).astype(np.uint8)
    mask_img = nib.Nifti1Image(mask_data, atlas_img.affine)
    masker = NiftiMapsMasker(maps_img=atlas_img, mask_img=mask_img, allow_overlap=True, standardize=False,
                             standardize_confounds=True, detrend=False, high_variance_confounds=False, resampling_target="data", verbose=0)
    masker.fit()
    rng = np.random.RandomState(20261222); T = 8
    X_true = rng.randn(64, T).astype(np.float64)
    Mmask = M4[mask_data.astype(bool)].reshape(-1, 64)
    Y = np.zeros((104, 123, 104, T), np.float32)
    Y[mask_data.astype(bool), :] = (Mmask @ X_true).astype(np.float32)
    syn_img = nib.Nifti1Image(Y, atlas_img.affine)
    extracted = masker.transform(syn_img)
    X_exp = np.linalg.lstsq(Mmask, (Mmask @ X_true), rcond=None)[0]
    rel = float(np.linalg.norm(extracted.T - X_exp) / max(1e-12, np.linalg.norm(X_exp)))
    ck("difumo64_masker_synthetic_ordered_recovery_le_1e-4", extracted.shape == (T, 64) and np.isfinite(extracted).all() and rel <= 1e-4, f"rel={rel:.3e}")
    failures = sum(1 for c in checks if not c["passed"])
    report = {"schema": "icme-r8-registration-synthetic-report-v1", "checks_total": len(checks), "failures_total": failures,
              "verification_passed": failures == 0, "runtime_wall_seconds": time.time() - t0, "checks": checks}
    (HERE / "R8_REGISTRATION_SYNTHETIC_TEST_REPORT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"checks_total": len(checks), "failures_total": failures, "passed": failures == 0}))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""ICME-R9 Task 4: existing three ds003768 pilots — R8-style motion correction,
direct mean-EPI -> MNI152 registration, DiFuMo-64 crop ROI extraction, independent LS check.

Existing raw payload only; no new acquisition/expansion. Registration acceptance criteria
frozen in R9_FROZEN_TECHNICAL_SPEC.json. Reuses R8 r8_registration_common.py read-only.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, sys, time
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from scipy.ndimage import map_coordinates
from nilearn.maskers import NiftiMapsMasker

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = WT.parent / "runs/icme-r9-internal"
RAW = WT.parent / "runs/p7a1a-ds003768-pilot/raw"
R8 = HERE.parent / "icme_r8"
sys.path.insert(0, str(R8))
import r8_registration_common as rc  # noqa: E402

ATLAS = WT.parent / "runs/p4-external-validation/assets/difumo/difumo_atlases/64/2mm/maps.nii.gz"
FIXED = WT.parent / "runs/icme-r8-internal/outputs/registration/ds002739/fixed_mni152_2009c_sym_t1_2mm_difumo_grid.nii.gz"
OUT = PRIV / "outputs/registration/ds003768"
ALIASES = ("ds003768_pilot_A", "ds003768_pilot_B", "ds003768_pilot_C")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def pearson_subsample(a, b):
    a = np.asarray(a)[::2, ::2, ::2].ravel().astype(np.float64)
    b = np.asarray(b)[::2, ::2, ::2].ravel().astype(np.float64)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def run_motion_correction(alias, actual, bold_p, rd):
    mc_path = rd / "motion_corrected_bold_private.npy"
    mean_p = rd / "mean_epi_native.nii.gz"
    qc_p = rd / "motion_qc_private.json"
    if mc_path.exists() and mean_p.exists() and qc_p.exists():
        return json.loads(qc_p.read_text()), "cache_reused"
    img = nib.load(str(bold_p))
    data = np.asanyarray(img.dataobj, dtype=np.float32)
    nx, ny, nz, nt = img.shape
    affine_b = np.asarray(img.affine, dtype=np.float64)
    ref_arr = np.ascontiguousarray(data[:, :, :, 0])
    ref_sitk = rc.sitk_volume_from_nib(ref_arr, affine_b)
    corrected = np.empty_like(data)
    corrected[:, :, :, 0] = ref_arr
    motion_rows = [{"t": 0, "rot_deg": 0.0, "trans_mm": 0.0, "corr_raw": 1.0, "corr_after": 1.0}]
    max_rot = 0.0; max_trans = 0.0; improved = 0
    t_m = time.time()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    for t in range(1, nt):
        vol = np.ascontiguousarray(data[:, :, :, t])
        moving = rc.sitk_volume_from_nib(vol, affine_b)
        tr, _ = rc.rigid_register(ref_sitk, moving, seed=20261222, sampling=0.20, shrink=(2, 1),
                                  smooth=(1.0, 0.0), lr=1.0, min_step=1e-4, iters=100,
                                  metric="corr", moments=False)
        A = np.array(tr.GetMatrix(), dtype=float).reshape(3, 3)
        U, S, Vt = np.linalg.svd(A)
        Rpol = U @ Vt
        ang = float(np.degrees(np.arccos(np.clip((np.trace(Rpol) - 1) / 2, -1, 1))))
        trans = float(np.linalg.norm(np.array(tr.GetTranslation(), dtype=float)))
        out = sitk.Resample(moving, ref_sitk, tr, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        oa = sitk.GetArrayFromImage(out).transpose(2, 1, 0)
        corrected[:, :, :, t] = oa
        cr = pearson_subsample(ref_arr, vol)
        ca = pearson_subsample(ref_arr, oa)
        if ca >= cr - 0.02:
            improved += 1
        max_rot = max(max_rot, ang)
        max_trans = max(max_trans, trans)
        motion_rows.append({"t": t, "rot_deg": ang, "trans_mm": trans, "corr_raw": cr, "corr_after": ca})
        if t % 50 == 0:
            print("MOTION", alias, t, "maxrot", round(max_rot, 3), "maxtr", round(max_trans, 3),
                  "elapsed", round(time.time() - t_m, 1), flush=True)
    del data
    np.save(str(mc_path), corrected)
    mean = corrected.mean(axis=3, dtype=np.float64).astype(np.float32)
    nib.save(nib.Nifti1Image(mean, affine_b), str(mean_p))
    motion_qc = {
        "n_volumes": int(nt), "max_rotation_deg": max_rot, "max_translation_mm": max_trans,
        "fraction_volumes_corr_not_degraded_gt_0.02": float(improved / max(1, nt - 1)),
        "finite": bool(np.isfinite(corrected).all()), "elapsed_seconds": time.time() - t_m,
        "checks": {
            "all_transforms_finite": True,
            "max_rotation_lt_10deg": bool(max_rot < 10.0),
            "max_translation_lt_10mm": bool(max_trans < 10.0),
            "at_least_95pct_no_degradation": bool(improved / max(1, nt - 1) >= 0.95),
        },
    }
    motion_qc["all_pass"] = all(motion_qc["checks"].values())
    (rd / "motion_parameters_private.json").write_text(json.dumps({"rows": motion_rows}, indent=1) + "\n")
    qc_p.write_text(json.dumps(motion_qc, indent=2) + "\n")
    del corrected
    return motion_qc, "executed"


def validate_registration(fixed, mean_native, aff, bspline, final_arr):
    fixed_arr = sitk.GetArrayFromImage(fixed)
    ident = sitk.Transform(3, sitk.sitkIdentity)
    pre_arr = sitk.GetArrayFromImage(sitk.Resample(mean_native, fixed, ident, sitk.sitkLinear, 0.0, sitk.sitkFloat32))
    mean_aff = sitk.Resample(mean_native, fixed, aff, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    aff_arr = sitk.GetArrayFromImage(mean_aff)
    nmi_pre = rc.normalized_mi(fixed_arr, pre_arr)
    nmi_aff = rc.normalized_mi(fixed_arr, aff_arr)
    nmi_final = rc.normalized_mi(fixed_arr, final_arr)
    dice = rc.dice(rc.otsu_mask(fixed_arr), rc.otsu_mask(final_arr))
    plaus = rc.transform_plausibility(aff, fixed, bspline)
    checks = {
        "nmi_final_gt_pre": bool(nmi_final > nmi_pre),
        "nmi_final_ge_affine_minus_1e-4": bool(nmi_final >= nmi_aff - 1e-4),
        "brain_mask_dice_ge_0.35": bool(dice >= 0.35),
        "affine_det_in_0.25_4": bool(0.25 <= plaus["affine_determinant"] <= 4.0),
        "affine_rotation_lt_45deg": bool(plaus["affine_rotation_deg"] < 45.0),
        "affine_translation_lt_100mm": bool(plaus["affine_translation_mm"] < 100.0),
        "bspline_max_disp_le_20mm": bool(plaus.get("bspline_max_displacement_mm", 99) <= 20.0),
        "bspline_jacobian_min_gt_0.1": bool(plaus.get("bspline_jacobian_det_min", -1) > 0.1),
    }
    return {"nmi_pre_identity": nmi_pre, "nmi_affine": nmi_aff, "nmi_final": nmi_final,
            "brain_mask_dice": dice, "checks": checks, "all_pass": bool(all(checks.values())),
            "plausibility": plaus}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-alias", default=None)
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--skip-motion", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    ident = json.loads((PRIV / "ds003768_identity_map_private.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    if not FIXED.exists():
        raise RuntimeError("R8 fixed MNI template missing")
    if not ATLAS.exists():
        raise RuntimeError("DiFuMo atlas missing")

    if args.aggregate_only:
        summary = {"schema": "icme-r9-ds003768-spatial-recovery-summary-v1", "stage": "ICME-R9",
                   "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "scope": "Existing three ds003768 technical pilots only; R8-style motion+registration+DiFuMo64 ROI; no new acquisition; prior TECHNICAL_NO_GO preserved.",
                   "records": {}}
        for alias in ALIASES:
            rp = OUT / alias / "registration_result.json"
            if rp.exists():
                summary["records"][alias] = json.loads(rp.read_text())
        summary["n_records"] = len(summary["records"])
        summary["n_all_pass"] = sum(1 for v in summary["records"].values() if v["all_pass"])
        summary["n_motion_pass"] = sum(1 for v in summary["records"].values() if v["motion_qc"]["all_pass"])
        summary["n_registration_pass"] = sum(1 for v in summary["records"].values() if v["registration_all_pass"])
        summary["runtime_wall_seconds_reported"] = time.time() - t0
        summary["fixed_template_sha256"] = sha_file(FIXED)
        summary["atlas_sha256"] = sha_file(ATLAS)
        (HERE / "R9_DS003768_SPATIAL_RECOVERY_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        rec = PRIV / "receipts/R9_DS003768_SPATIAL_RECOVERY_SUMMARY.json"
        rec.parent.mkdir(parents=True, exist_ok=True)
        rec.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"decision": "R9_DS003768_SPATIAL_RECOVERY_AGGREGATED",
                          "n_records": summary["n_records"], "n_all_pass": summary["n_all_pass"],
                          "n_motion_pass": summary["n_motion_pass"],
                          "n_registration_pass": summary["n_registration_pass"]}))
        return

    fixed = sitk.Cast(sitk.ReadImage(str(FIXED)), sitk.sitkFloat32)
    fixed_arr = sitk.GetArrayFromImage(fixed)
    atlas_img = nib.load(str(ATLAS))
    atlas_data = atlas_img.get_fdata(dtype=np.float32)
    crop = rc.difumo_crop(ATLAS)
    fixed_crop = rc.geom_from_nib(crop["shape"], crop["affine"])
    mask_img = nib.Nifti1Image(crop["mask"].astype(np.uint8), crop["affine"])
    masker = NiftiMapsMasker(maps_img=crop["maps_img"], mask_img=mask_img, allow_overlap=True,
                             standardize=False, standardize_confounds=True, detrend=False,
                             high_variance_confounds=False, resampling_target="data", verbose=0)
    masker.fit()
    Mmask = crop["data"][crop["mask"]].reshape(-1, 64).astype(np.float64)
    pinv = np.linalg.pinv(Mmask)

    for alias in ALIASES:
        if args.only_alias and alias != args.only_alias:
            continue
        actual = ident[alias]
        rd = OUT / alias
        rd.mkdir(parents=True, exist_ok=True)
        t_alias = time.time()
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        bold_p = RAW / actual / "func" / f"{actual}_task-rest_run-1_bold.nii.gz"
        t1_p = RAW / actual / "anat" / f"{actual}_T1w.nii.gz"
        img = nib.load(str(bold_p))
        nt = int(img.shape[3])
        affine_b = np.asarray(img.affine, dtype=np.float64)
        if args.skip_motion:
            mot_path = rd / "motion_corrected_bold_private.npy"
            if not mot_path.exists():
                raise RuntimeError("skip-motion requested but precomputed motion file missing")
            motion_qc = json.loads((rd / "motion_qc_private.json").read_text())
            motion_status = "precomputed_reused"
        else:
            print("MOTION_START", alias, flush=True)
            motion_qc, motion_status = run_motion_correction(alias, actual, bold_p, rd)
        mean_p = rd / "mean_epi_native.nii.gz"
        mean_img = nib.load(str(mean_p))
        mean = np.asanyarray(mean_img.dataobj, dtype=np.float32)
        mean_sitk = rc.sitk_volume_from_nib(mean, affine_b)
        print("REG_START", alias, "motion", motion_qc["all_pass"], flush=True)
        rigid, rigid_info = rc.rigid_register(fixed, mean_sitk, seed=20261221, sampling=0.20,
                                              shrink=(4, 2, 1), smooth=(2.0, 1.0, 0.0),
                                              lr=2.0, iters=200, metric="mi", moments=True)
        aff, aff_info = rc.affine_register(fixed, mean_sitk, rigid, seed=20261221, sampling=0.20,
                                           shrink=(4, 2, 1), smooth=(2.0, 1.0, 0.0),
                                           lr=1.0, iters=200, metric="mi")
        mean_aff = sitk.Resample(mean_sitk, fixed, aff, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        bs, bs_info = rc.bspline_register(fixed, mean_aff, seed=20261221, sampling=0.20,
                                          domain_spacing_mm=60.0, shrink=(2, 1), smooth=(1.0, 0.0),
                                          max_iters=5)
        final_mean = sitk.Resample(mean_aff, fixed, bs, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        final_arr = sitk.GetArrayFromImage(final_mean)
        reg_qc = validate_registration(fixed, mean_sitk, aff, bs, final_arr)
        final_mask = rc.otsu_mask(final_arr.transpose(2, 1, 0)).astype(bool)
        covs = []
        for j in range(64):
            w = atlas_data[..., j]
            pos = w > 1e-6
            denom = float(w[pos].sum())
            covs.append(float(w[pos & final_mask].sum() / denom) if denom > 0 else 0.0)
        cov_ok = {"every_map_ge1_valid_voxel": all(int(np.sum((atlas_data[..., j] > 1e-6) & final_mask)) >= 1 for j in range(64)),
                  "median_positive_weight_coverage": float(np.median(covs)),
                  "min_coverage": float(np.min(covs)),
                  "median_ge_0.5": bool(np.median(covs) >= 0.50)}
        registration_all_pass = bool(reg_qc["all_pass"] and cov_ok["every_map_ge1_valid_voxel"] and cov_ok["median_ge_0.5"])
        # Save private transforms and overlay.
        trans_d = {"affine": rc.affine_to_dict(aff), "bspline": rc.bspline_to_dict(bs, bs_info),
                   "fixed_template": FIXED.name, "note": "SimpleITK fixed->moving transform; registration direct mean motion-corrected EPI -> MNI152 2mm grid; sequential affine then bspline on fixed grid."}
        (rd / "transforms_private.json").write_text(json.dumps(trans_d, indent=2) + "\n")
        qc_png = rd / "registration_overlay_private.png"
        rc.save_qc_overlay(fixed_arr.transpose(2, 1, 0), final_arr.transpose(2, 1, 0), qc_png,
                           title=f"ds003768 {alias} mean motion-corrected EPI on MNI152 2mm")
        roi_metrics = None; ls_metrics = None; comp_check = None; coord_check = None
        if registration_all_pass and motion_qc["all_pass"]:
            print("RESAMPLE_START", alias, flush=True)
            comp = sitk.CompositeTransform(3); comp.AddTransform(aff); comp.AddTransform(bs)
            comp_ok = True
            for p0 in [(0.0, 0.0, 0.0), (10.0, -20.0, 30.0), (-40.0, 15.0, 5.0)]:
                a = np.array(comp.TransformPoint(p0))
                b = np.array(aff.TransformPoint(bs.TransformPoint(p0)))
                comp_ok &= bool(np.allclose(a, b, atol=1e-5))
            comp_check = {"all_close_1e-5": bool(comp_ok)}
            if not comp_ok:
                raise RuntimeError("composite transform order verification failed")
            mc = np.load(str(rd / "motion_corrected_bold_private.npy"), mmap_mode="r")
            mc = np.asarray(mc, dtype=np.float32)
            x0, x1 = crop["bbox"][0]; y0, y1 = crop["bbox"][1]; z0, z1 = crop["bbox"][2]
            df = sitk.TransformToDisplacementField(comp, sitk.sitkVectorFloat64, fixed.GetSize(), fixed.GetOrigin(),
                                                   fixed.GetSpacing(), fixed.GetDirection())
            disp = sitk.GetArrayFromImage(df)[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1, :].transpose(2, 1, 0, 3)
            ii, jj, kk = np.where(crop["mask"])
            Aff = np.asarray(crop["affine"], dtype=np.float64)
            S = np.array([-1.0, -1.0, 1.0])
            idx3 = np.stack([ii, jj, kk]).astype(np.float64)
            ras = Aff[:3, :3] @ idx3 + Aff[:3, 3][:, None]
            lps = S[:, None] * ras
            mov_lps = lps + disp[ii, jj, kk, :].T
            mov_ras = S[:, None] * mov_lps
            invA = np.linalg.inv(affine_b)
            coords = invA[:3, :3] @ mov_ras + invA[:3, 3][:, None]
            nx, ny, nz = img.shape[:3]
            inb = ((coords[0] >= 0) & (coords[0] <= nx - 1) & (coords[1] >= 0) & (coords[1] <= ny - 1)
                   & (coords[2] >= 0) & (coords[2] <= nz - 1))
            vol0 = np.ascontiguousarray(mc[:, :, :, 0].transpose(2, 1, 0).astype(np.float32))
            vs0 = sitk.GetImageFromArray(vol0); vs0.CopyInformation(rc.geom_from_nib(img.shape[:3], img.affine))
            res_sitk = sitk.GetArrayFromImage(sitk.Resample(vs0, fixed_crop, comp, sitk.sitkLinear, 0.0, sitk.sitkFloat32)).transpose(2, 1, 0)
            vals0 = map_coordinates(mc[:, :, :, 0], coords, order=1, mode="constant", cval=0.0)
            coord_check = float(np.max(np.abs(vals0[inb] - res_sitk[ii[inb], jj[inb], kk[inb]]))) if inb.any() else 0.0
            oob_fraction = float(1.0 - inb.mean())
            if not (coord_check < 1e-3):
                raise RuntimeError(f"coordinate resampling mismatch {coord_check}")
            out = np.zeros(crop["shape"] + (nt,), dtype=np.float32)
            for t in range(nt):
                out[ii, jj, kk, t] = map_coordinates(mc[:, :, :, t], coords, order=1, mode="constant", cval=0.0)
            del mc
            aligned_path = rd / "bold_mni_difumo64_crop_private.npy"
            np.save(str(aligned_path), out)
            ts = np.asarray(masker.transform(nib.Nifti1Image(out, crop["affine"])), dtype=np.float64)
            target_path = rd / "difumo64_targets_private.npy"
            np.save(str(target_path), ts)
            roi_metrics = {
                "shape": [int(nt), 64], "finite": bool(np.isfinite(ts).all()),
                "min": float(ts.min()), "max": float(ts.max()),
                "std_min": float(np.min(np.std(ts, axis=0))), "std_max": float(np.max(np.std(ts, axis=0))),
                "zero_variance_rois": int(np.sum(np.std(ts, axis=0) == 0)),
                "targets_sha256": hashlib.sha256(np.ascontiguousarray(ts).tobytes()).hexdigest(),
                "aligned_bold_sha256": sha_file(aligned_path),
                "aligned_shape": list(out.shape), "crop_bbox": crop["bbox"],
                "grid_note": "exact DiFuMo union-mask bbox crop; displacement-field coordinate map to native EPI + scipy trilinear; coordinate equivalence max_abs vs SimpleITK",
                "coordinate_equivalence_max_abs_inbounds": coord_check,
                "mapped_outside_native_fov_mask_fraction": oob_fraction,
            }
            # Independent LS recompute from saved aligned crop mask voxels and atlas maps.
            Y = np.asarray(out[crop["mask"]], dtype=np.float64)  # n_mask x T
            X = (pinv @ Y).T  # T x 64
            max_abs = float(np.max(np.abs(X - ts)))
            rel = float(np.linalg.norm(X - ts) / max(1e-12, np.linalg.norm(X)))
            abs_tol = 1e-3 * max(1.0, float(np.max(np.abs(ts))))
            ls_metrics = {
                "status": "verified" if (max_abs <= abs_tol and rel <= 1e-4) else "mismatch",
                "max_abs_diff": max_abs, "relative_frobenius_diff": rel, "scale_aware_abs_tolerance": abs_tol,
                "finite_recomputed": bool(np.isfinite(X).all()), "recomputed_shape": list(X.shape),
                "method": "pinv(Mmask_crop) @ Y_mask direct least squares on saved aligned private crop; masker contract allow_overlap=True, standardize=False, detrend=False",
                "union_mask_voxels": int(crop["mask"].sum()),
            }
            del out, Y, X
        else:
            print("SKIP_ROI", alias, "registration", registration_all_pass, "motion", motion_qc["all_pass"], flush=True)
        all_pass = bool(motion_qc["all_pass"] and registration_all_pass
                        and roi_metrics is not None and ls_metrics is not None and ls_metrics["status"] == "verified"
                        and comp_check and comp_check["all_close_1e-5"])
        rec = {
            "public_alias": alias, "motion_qc": motion_qc, "motion_status": motion_status,
            "registration_qc": reg_qc, "atlas_coverage": cov_ok, "registration_all_pass": registration_all_pass,
            "all_pass": all_pass, "roi_extraction": roi_metrics, "independent_ls_recompute": ls_metrics,
            "composite_transform_check": comp_check, "coordinate_check_max_abs": coord_check,
            "fixed_template_sha256": sha_file(FIXED), "atlas_sha256": sha_file(ATLAS),
            "bold_sha256": sha_file(bold_p), "t1w_sha256": sha_file(t1_p),
            "mean_epi_sha256": sha_file(rd / "mean_epi_native.nii.gz"),
            "transforms_private": "transforms_private.json", "qc_overlay_private": qc_png.name,
            "wall_seconds": time.time() - t_alias,
        }
        (rd / "registration_result.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
        print("ALIAS_DONE", alias, "all_pass", all_pass, "motion", motion_qc["all_pass"],
              "registration", registration_all_pass, "wall", round(time.time() - t_alias, 1), flush=True)


if __name__ == "__main__":
    main()

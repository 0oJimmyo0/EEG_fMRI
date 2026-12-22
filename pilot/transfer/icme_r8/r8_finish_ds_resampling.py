"""ICME-R8 versioned repair: finish ds002739 full-grid resampling using exact DiFuMo union-mask bbox crop from saved frozen registration transforms."""
from __future__ import annotations
import hashlib, json, os, pathlib, sys, time
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from scipy.ndimage import map_coordinates
from nilearn.maskers import NiftiMapsMasker

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import r8_registration_common as rc

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ["ICME_R8_PRIVATE_ROOT"])
R7 = WT.parent / "runs/icme-r7-internal"
OUT = PRIV / "outputs/registration/ds002739"
ATLAS = WT.parent / "runs/p4-external-validation/assets/difumo/difumo_atlases/64/2mm/maps.nii.gz"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def validate_registration(fixed, mean_native, aff, bspline, final_arr):
    fixed_arr = sitk.GetArrayFromImage(fixed)
    ident = sitk.Transform(3, sitk.sitkIdentity)
    pre_arr = sitk.GetArrayFromImage(sitk.Resample(mean_native, fixed, ident, sitk.sitkLinear, 0.0, sitk.sitkFloat32))
    mean_aff = sitk.Resample(mean_native, fixed, aff, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    aff_arr = sitk.GetArrayFromImage(mean_aff)
    nmi_pre = rc.normalized_mi(fixed_arr, pre_arr); nmi_aff = rc.normalized_mi(fixed_arr, aff_arr); nmi_final = rc.normalized_mi(fixed_arr, final_arr)
    dice = rc.dice(rc.otsu_mask(fixed_arr), rc.otsu_mask(final_arr))
    plaus = rc.transform_plausibility(aff, fixed, bspline)
    checks = {"nmi_final_gt_pre": bool(nmi_final > nmi_pre), "nmi_final_ge_affine_minus_1e-4": bool(nmi_final >= nmi_aff - 1e-4),
              "brain_mask_dice_ge_0.35": bool(dice >= 0.35), "affine_det_in_0.25_4": bool(0.25 <= plaus["affine_determinant"] <= 4.0),
              "affine_rotation_lt_45deg": bool(plaus["affine_rotation_deg"] < 45.0), "affine_translation_lt_100mm": bool(plaus["affine_translation_mm"] < 100.0),
              "bspline_max_disp_le_20mm": bool(plaus.get("bspline_max_displacement_mm", 99) <= 20.0),
              "bspline_jacobian_min_gt_0.1": bool(plaus.get("bspline_jacobian_det_min", -1) > 0.1)}
    return {"nmi_pre_identity": nmi_pre, "nmi_affine": nmi_aff, "nmi_final": nmi_final, "brain_mask_dice": dice,
            "checks": checks, "all_pass": bool(all(checks.values())), "plausibility": plaus}


def main():
    t0 = time.time()
    ident = json.loads((PRIV / "identity_map_private.json").read_text())["ds002739"]
    fixed_path = OUT / "fixed_mni152_2009c_sym_t1_2mm_difumo_grid.nii.gz"
    fixed = sitk.Cast(sitk.ReadImage(str(fixed_path)), sitk.sitkFloat32)
    crop = rc.difumo_crop(ATLAS)
    fixed_crop = rc.geom_from_nib(crop["shape"], crop["affine"])
    mask_img = nib.Nifti1Image(crop["mask"].astype(np.uint8), crop["affine"])
    masker = NiftiMapsMasker(maps_img=crop["maps_img"], mask_img=mask_img, allow_overlap=True, standardize=False,
                             standardize_confounds=True, detrend=False, high_variance_confounds=False,
                             resampling_target="data", verbose=0)
    masker.fit()
    # save cropped atlas geometry metadata/reference for independent verification
    (OUT / "difumo64_crop_private.json").write_text(json.dumps({"bbox": crop["bbox"], "shape": list(crop["shape"]), "affine": crop["affine"].tolist(),
                                                                  "union_mask_voxels": int(crop["mask"].sum())}, indent=2) + "\n")
    all_results = {}; pass_count = 0
    for pub in ("ds002739_pilot_A", "ds002739_pilot_B", "ds002739_pilot_C"):
        actual = ident[pub]
        for run in ("01", "02"):
            key = f"{pub}_run-{run}"; rd = OUT / pub
            td = json.loads((rd / f"run-{run}_transforms_private.json").read_text())
            aff = rc.affine_from_dict(td["affine"]); bs = rc.bspline_from_dict(td["bspline"], fixed)
            mean_native = sitk.Cast(sitk.ReadImage(str(rd / f"run-{run}_mean_epi_native.nii.gz")), sitk.sitkFloat32)
            # full-grid mean metrics QC (no full 4D array)
            mean_aff = sitk.Resample(mean_native, fixed, aff, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
            final_mean = sitk.Resample(mean_aff, fixed, bs, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
            final_arr = sitk.GetArrayFromImage(final_mean)
            qc = validate_registration(fixed, mean_native, aff, bs, final_arr)
            final_mask = rc.otsu_mask(final_arr.transpose(2, 1, 0)).astype(bool)
            fixed_arr = sitk.GetArrayFromImage(fixed)
            atlas_full = nib.load(str(ATLAS)).get_fdata(dtype=np.float32)
            covs = [float(atlas_full[..., j][(atlas_full[..., j] > 1e-6) & final_mask].sum() / atlas_full[..., j][atlas_full[..., j] > 1e-6].sum()) if (atlas_full[..., j] > 1e-6).sum() > 0 else 0.0 for j in range(64)]
            cov_ok = {"every_map_ge1_valid_voxel": all(int(((atlas_full[..., j] > 1e-6) & final_mask).sum()) >= 1 for j in range(64)),
                      "median_positive_weight_coverage": float(np.median(covs)), "min_coverage": float(np.min(covs)), "median_ge_0.5": bool(np.median(covs) >= 0.50)}
            qc["atlas_coverage"] = cov_ok; qc["all_pass"] = bool(qc["all_pass"] and cov_ok["every_map_ge1_valid_voxel"] and cov_ok["median_ge_0.5"])
            rd.mkdir(parents=True, exist_ok=True)
            fixed_xyz = fixed_arr.transpose(2, 1, 0)
            qc_png = rd / f"run-{run}_registration_overlay_private.png"
            rc.save_qc_overlay(fixed_xyz, final_arr.transpose(2, 1, 0), qc_png, title=f"ds002739 {pub} run-{run} mean EPI on MNI152 2mm")
            trans_p = rd / f"run-{run}_transforms_private.json"
            if not qc["all_pass"]:
                print("QC_FAIL", key, qc["checks"], flush=True)
                target_metrics = None
            else:
                print("CROP_RESAMPLE", key, "crop", crop["shape"], flush=True)
                bold_path = R7 / "payload" / actual / "func" / f"{actual}_task-main_run-{run}_bold.nii.gz"
                img = nib.load(str(bold_path)); data = np.asanyarray(img.dataobj, dtype=np.float32)
                T = img.shape[3]
                comp = sitk.CompositeTransform(3); comp.AddTransform(aff); comp.AddTransform(bs)
                for p0 in [(0.0, 0.0, 0.0), (10.0, -20.0, 30.0), (-40.0, 15.0, 5.0)]:
                    assert np.allclose(comp.TransformPoint(p0), aff.TransformPoint(bs.TransformPoint(p0)), atol=1e-5)
                # Fast exact mask-coordinate resampling: evaluate frozen transform once into displacement field,
                # analytically map exact DiFuMo union-mask voxels to native EPI coordinates, then linear trilinear sampling.
                x0, x1 = crop["bbox"][0]; y0, y1 = crop["bbox"][1]; z0, z1 = crop["bbox"][2]
                df = sitk.TransformToDisplacementField(comp, sitk.sitkVectorFloat64, fixed.GetSize(), fixed.GetOrigin(), fixed.GetSpacing(), fixed.GetDirection())
                disp = sitk.GetArrayFromImage(df)[z0:z1+1, y0:y1+1, x0:x1+1, :].transpose(2, 1, 0, 3)  # x,y,z,3
                ii, jj, kk = np.where(crop["mask"])  # local crop indices of exact union mask voxels
                Aff = np.asarray(crop["affine"], dtype=np.float64); S = np.array([-1.0, -1.0, 1.0])
                idx3 = np.stack([ii, jj, kk]).astype(np.float64)
                ras = Aff[:3, :3] @ idx3 + Aff[:3, 3][:, None]
                lps = S[:, None] * ras
                mov_lps = lps + disp[ii, jj, kk, :].T
                mov_ras = S[:, None] * mov_lps
                invA = np.linalg.inv(np.asarray(img.affine, dtype=np.float64))
                coords = invA[:3, :3] @ mov_ras + invA[:3, 3][:, None]  # 3 x n_mask native voxel coords
                # one-volume equivalence check against SimpleITK Resample linear interpolation
                vol0 = np.ascontiguousarray(data[:, :, :, 0].transpose(2, 1, 0).astype(np.float32))
                vs0 = sitk.GetImageFromArray(vol0); vs0.CopyInformation(rc.geom_from_nib(img.shape[:3], img.affine))
                res_sitk = sitk.GetArrayFromImage(sitk.Resample(vs0, fixed_crop, comp, sitk.sitkLinear, 0.0, sitk.sitkFloat32)).transpose(2, 1, 0)
                inb = (coords[0] >= 0) & (coords[0] <= data.shape[0] - 1) & (coords[1] >= 0) & (coords[1] <= data.shape[1] - 1) & (coords[2] >= 0) & (coords[2] <= data.shape[2] - 1)
                vals0 = map_coordinates(data[:, :, :, 0], coords, order=1, mode="constant", cval=0.0)
                coord_check = float(np.max(np.abs(vals0[inb] - res_sitk[ii[inb], jj[inb], kk[inb]]))) if inb.any() else 0.0
                oob_fraction = float(1.0 - inb.mean())
                assert coord_check < 1e-3, f"coordinate resampling mismatch {coord_check}"
                out = np.zeros(crop["shape"] + (T,), dtype=np.float32)
                for t in range(T):
                    vals = map_coordinates(data[:, :, :, t], coords, order=1, mode="constant", cval=0.0)
                    out[ii, jj, kk, t] = vals
                del data
                aligned_path = rd / f"run-{run}_bold_mni_difumo64_crop_private.npy"
                np.save(str(aligned_path), out)
                ts = np.asarray(masker.transform(nib.Nifti1Image(out, crop["affine"])), dtype=np.float64)
                target_path = rd / f"run-{run}_difumo64_targets_private.npy"
                np.save(str(target_path), ts)
                target_metrics = {"shape": [int(T), 64], "finite": bool(np.isfinite(ts).all()), "min": float(ts.min()), "max": float(ts.max()),
                                  "std_min": float(np.min(np.std(ts, axis=0))), "std_max": float(np.max(np.std(ts, axis=0))),
                                  "zero_variance_rois": int(np.sum(np.std(ts, axis=0) == 0)),
                                  "aligned_bold_sha256": sha_file(aligned_path), "targets_sha256": hashlib.sha256(np.ascontiguousarray(ts).tobytes()).hexdigest(),
                                  "composite_transform_order_verified": True, "target_path_private": target_path.name,
                                  "aligned_path_private": aligned_path.name, "aligned_shape": list(out.shape),
                                  "crop_bbox": crop["bbox"], "grid_note": "exact DiFuMo union-mask bbox crop; mask voxels sampled via displacement-field coordinate map and scipy trilinear; coordinate equivalence max_abs vs SimpleITK", "coordinate_equivalence_max_abs_inbounds": coord_check, "mapped_outside_native_fov_mask_fraction": oob_fraction}
                del out
            result = {"key": key, "public_alias": pub, "run": run, "rigid_info": {}, "affine_info": {}, "bspline_info": {"mesh_size": td["bspline"].get("mesh_size")},
                      "qc": dict(qc, roi_extraction=target_metrics), "qc_overlay_private": qc_png.name, "transforms_private": trans_p.name,
                      "mean_native_sha256": sha_file(rd / f"run-{run}_mean_epi_native.nii.gz"), "fixed_template_sha256": sha_file(fixed_path),
                      "atlas_sha256": sha_file(ATLAS), "wall_seconds": round(time.time() - t0, 3)}
            (rd / f"run-{run}_registration_result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            all_results[key] = result; pass_count += 1 if qc["all_pass"] else 0
            print("DONE", key, "pass", qc["all_pass"], "elapsed", round(time.time() - t0, 1), flush=True)
    summary = {"schema": "icme-r8-ds002739-registration-summary-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "fixed_template_sha256": sha_file(fixed_path), "atlas_sha256": sha_file(ATLAS), "records": all_results,
               "n_records": len(all_results), "n_pass": pass_count, "registration_pipeline_executed": True,
               "versioned_repair_note": "full-grid resampling replaced by exact union-mask bbox crop for memory/runtime after OOM; all mask voxels retained; registration QC unchanged",
               "runtime_wall_seconds": time.time() - t0}
    (HERE / "R8_DS002739_REGISTRATION_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (PRIV / "outputs/R8_DS002739_REGISTRATION_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"decision": "R8_DS002739_FINISH_RESAMPLING_COMPLETE", "n_records": len(all_results), "n_pass": pass_count, "wall_seconds": time.time() - t0}))


if __name__ == "__main__":
    main()

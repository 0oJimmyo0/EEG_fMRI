"""ICME-R8 Task 3: ds002739 mean-EPI -> MNI registration, QC, DiFuMo-64 target extraction (pilots only)."""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, sys, time
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from nilearn.image import resample_img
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


def ensure_fixed_template():
    OUT.mkdir(parents=True, exist_ok=True)
    fixed_p = OUT / "fixed_mni152_2009c_sym_t1_2mm_difumo_grid.nii.gz"
    atlas_img = nib.load(str(ATLAS))
    if not fixed_p.exists():
        import nilearn
        src = pathlib.Path(nilearn.__file__).parent / "datasets/data/mni_icbm152_t1_tal_nlin_sym_09a_converted.nii.gz"
        t1 = nib.load(str(src))
        tgt_aff = atlas_img.affine
        tgt_shape = atlas_img.shape[:3]
        r = resample_img(t1, target_affine=tgt_aff, target_shape=tgt_shape, interpolation="continuous", force_resample=True, copy_header=False)
        arr = np.asanyarray(r.dataobj, dtype=np.float32)
        out = nib.Nifti1Image(arr, tgt_aff)
        nib.save(out, str(fixed_p))
    return fixed_p, atlas_img


def validate_registration(fixed, mean_native, aff, bspline, final_arr):
    fixed_arr = sitk.GetArrayFromImage(fixed)
    # identity world-grid resample for pre metric
    ident = sitk.Transform(3, sitk.sitkIdentity)
    pre = sitk.Resample(mean_native, fixed, ident, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    pre_arr = sitk.GetArrayFromImage(pre)
    mean_aff = sitk.Resample(mean_native, fixed, aff, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    aff_arr = sitk.GetArrayFromImage(mean_aff)
    nmi_pre = rc.normalized_mi(fixed_arr, pre_arr)
    nmi_aff = rc.normalized_mi(fixed_arr, aff_arr)
    nmi_final = rc.normalized_mi(fixed_arr, final_arr)
    mask_fixed = rc.otsu_mask(fixed_arr)
    mask_final = rc.otsu_mask(final_arr)
    dice = rc.dice(mask_fixed, mask_final)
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
    return {"nmi_pre_identity": nmi_pre, "nmi_affine": nmi_aff, "nmi_final": nmi_final, "brain_mask_dice": dice,
            "checks": checks, "all_pass": bool(all(checks.values())), "plausibility": plaus}


def extract_targets(aligned_nii_path, atlas_img, masker):
    img = nib.load(str(aligned_nii_path))
    T = img.shape[3]
    ts = masker.transform(img)
    ts = np.asarray(ts, dtype=np.float64)
    return ts, {"shape": [int(T), 64], "finite": bool(np.isfinite(ts).all()), "min": float(ts.min()), "max": float(ts.max()),
                "std_min": float(np.min(np.std(ts, axis=0))), "std_max": float(np.max(np.std(ts, axis=0))),
                "zero_variance_rois": int(np.sum(np.std(ts, axis=0) == 0))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only-key", default=None); args = ap.parse_args()
    t0 = time.time()
    ident = json.loads((PRIV / "identity_map_private.json").read_text())["ds002739"]
    fixed_path, atlas_img = ensure_fixed_template()
    fixed = sitk.Cast(sitk.ReadImage(str(fixed_path)), sitk.sitkFloat32)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    atlas_data = atlas_img.get_fdata(dtype=np.float32)
    union_mask = np.any(np.abs(atlas_data) > 1e-6, axis=3).astype(np.uint8)
    mask_img = nib.Nifti1Image(union_mask, atlas_img.affine)
    masker = NiftiMapsMasker(maps_img=atlas_img, mask_img=mask_img, allow_overlap=True, standardize=False,
                             standardize_confounds=True, detrend=False, high_variance_confounds=False,
                             resampling_target="data", verbose=0)
    masker.fit()
    mask_bool = union_mask.astype(bool)
    map_weights = {
        "maps_positive_voxel_counts": [int(np.sum(atlas_data[..., j] > 1e-6)) for j in range(64)],
    }
    results = {}; failures = []
    for pub in ("ds002739_pilot_A", "ds002739_pilot_B", "ds002739_pilot_C"):
        actual = ident[pub]
        for run in ("01", "02"):
            key = f"{pub}_run-{run}"
            if args.only_key and key != args.only_key:
                continue
            run_dir = OUT / pub; run_dir.mkdir(parents=True, exist_ok=True)
            resj = run_dir / f"run-{run}_registration_result.json"
            sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
            bold_path = R7 / "payload" / actual / "func" / f"{actual}_task-main_run-{run}_bold.nii.gz"
            img = nib.load(str(bold_path))
            data = np.asanyarray(img.dataobj, dtype=np.float32)
            mean = data.mean(axis=3, dtype=np.float64).astype(np.float32)
            mean_p = run_dir / f"run-{run}_mean_epi_native.nii.gz"
            nib.save(nib.Nifti1Image(mean, img.affine), str(mean_p))
            mean_native = rc.sitk_volume_from_nib(mean, img.affine)
            print("REG", key, "rigid...", flush=True)
            rigid, rigid_info = rc.rigid_register(fixed, mean_native, seed=20261221, sampling=0.20, shrink=(4, 2, 1), smooth=(2.0, 1.0, 0.0), lr=2.0, iters=200, metric="mi", moments=True)
            print("REG", key, "affine...", flush=True)
            aff, aff_info = rc.affine_register(fixed, mean_native, rigid, seed=20261221, sampling=0.20, shrink=(4, 2, 1), smooth=(2.0, 1.0, 0.0), lr=1.0, iters=200, metric="mi")
            mean_aff = sitk.Resample(mean_native, fixed, aff, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
            print("REG", key, "bspline...", flush=True)
            bs, bs_info = rc.bspline_register(fixed, mean_aff, seed=20261221, sampling=0.20, domain_spacing_mm=60.0, shrink=(2, 1), smooth=(1.0, 0.0), max_iters=5)
            final_mean = sitk.Resample(mean_aff, fixed, bs, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
            final_arr = sitk.GetArrayFromImage(final_mean)  # z,y,x
            final_arr_xyz = final_arr.transpose(2, 1, 0)
            qc = validate_registration(fixed, mean_native, aff, bs, final_arr)
            # atlas coverage on final mean brain mask
            final_mask = rc.otsu_mask(final_arr_xyz).astype(bool)
            covs = []
            for j in range(64):
                w = atlas_data[..., j]
                pos = w > 1e-6
                denom = float(w[pos].sum())
                covs.append(float(w[pos & final_mask].sum() / denom) if denom > 0 else 0.0)
            cov_ok = {"every_map_ge1_valid_voxel": all(int(np.sum((atlas_data[..., j] > 1e-6) & final_mask)) >= 1 for j in range(64)),
                      "median_positive_weight_coverage": float(np.median(covs)), "min_coverage": float(np.min(covs)),
                      "median_ge_0.5": bool(np.median(covs) >= 0.50)}
            qc["atlas_coverage"] = cov_ok
            qc["all_pass"] = bool(qc["all_pass"] and cov_ok["every_map_ge1_valid_voxel"] and cov_ok["median_ge_0.5"])
            # save QC overlay private
            fixed_xyz = sitk.GetArrayFromImage(fixed).transpose(2, 1, 0)
            qc_png = run_dir / f"run-{run}_registration_overlay_private.png"
            rc.save_qc_overlay(fixed_xyz, final_arr_xyz, qc_png, title=f"ds002739 {pub} run-{run} mean EPI on MNI152 2mm")
            # save private transform dictionaries
            aff_d = rc.affine_to_dict(aff)
            bs_d = rc.bspline_to_dict(bs, bs_info)
            trans_p = run_dir / f"run-{run}_transforms_private.json"
            trans_p.write_text(json.dumps({"affine": aff_d, "bspline": bs_d, "fixed_template": str(fixed_path.name),
                                           "atlas_affine": atlas_img.affine.tolist(), "atlas_shape": list(atlas_img.shape),
                                           "note": "SimpleITK fixed->moving: affine maps MNI target points to native EPI; sequential resampling applies affine then bspline on fixed grid."}, indent=2) + "\n")
            # resample full BOLD only if registration QC passes
            target_metrics = None; aligned_path = None; target_path = None
            if qc["all_pass"]:
                print("REG", key, "resampling 771 volumes...", flush=True)
                sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
                comp = sitk.CompositeTransform(3); comp.AddTransform(aff); comp.AddTransform(bs)
                # verify composite direction against explicit composition before use
                cok = True
                for p0 in [(0.0, 0.0, 0.0), (10.0, -20.0, 30.0), (-40.0, 15.0, 5.0)]:
                    a = np.array(comp.TransformPoint(p0)); b = np.array(aff.TransformPoint(bs.TransformPoint(p0)))
                    cok &= bool(np.allclose(a, b, atol=1e-5))
                assert cok, "composite transform order verification failed"
                T = img.shape[3]
                out4 = np.empty((104, 123, 104, T), dtype=np.float32)
                for t in range(T):
                    vol = np.ascontiguousarray(data[:, :, :, t].transpose(2, 1, 0))
                    vs = sitk.GetImageFromArray(vol); vs.CopyInformation(rc.geom_from_nib(img.shape[:3], img.affine))
                    out = sitk.Resample(vs, fixed, comp, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
                    out4[:, :, :, t] = sitk.GetArrayFromImage(out).transpose(2, 1, 0)
                del data
                aligned_path = run_dir / f"run-{run}_bold_mni_difumo64_grid_private.nii.gz"
                nib.save(nib.Nifti1Image(out4, atlas_img.affine), str(aligned_path))
                del out4
                ts, target_metrics = extract_targets(aligned_path, atlas_img, masker)
                target_path = run_dir / f"run-{run}_difumo64_targets_private.npy"
                np.save(str(target_path), ts)
                target_metrics.update({"aligned_bold_sha256": sha_file(aligned_path), "targets_sha256": hashlib.sha256(np.ascontiguousarray(ts).tobytes()).hexdigest(), "composite_transform_order_verified": bool(cok),
                                       "target_path_private": str(target_path.name), "aligned_path_private": str(aligned_path.name)})
                qc["roi_extraction"] = target_metrics
            else:
                print("REG", key, "QC FAILED; skipping full BOLD resample/ROI extraction", flush=True)
                qc["roi_extraction"] = None
                del data
            result = {"key": key, "public_alias": pub, "run": run, "rigid_info": rigid_info, "affine_info": aff_info, "bspline_info": bs_info,
                      "qc": qc, "qc_overlay_private": qc_png.name, "transforms_private": trans_p.name,
                      "mean_native_sha256": sha_file(mean_p), "fixed_template_sha256": sha_file(fixed_path), "atlas_sha256": sha_file(ATLAS),
                      "wall_seconds": 0.0}
            resj.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            results[key] = result
            if not qc["all_pass"]:
                failures.append(key)
            print("REG_DONE", key, "pass", qc["all_pass"], "nmi", round(qc["nmi_final"], 4), "dice", round(qc["brain_mask_dice"], 4),
                  "cov_med", round(qc["atlas_coverage"]["median_positive_weight_coverage"], 3), flush=True)
    # aggregate existing results
    all_results = {}
    for pub in ("ds002739_pilot_A", "ds002739_pilot_B", "ds002739_pilot_C"):
        for run in ("01", "02"):
            p = OUT / pub / f"run-{run}_registration_result.json"
            if p.exists():
                all_results[f"{pub}_run-{run}"] = json.loads(p.read_text())
    summary = {"schema": "icme-r8-ds002739-registration-summary-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "fixed_template_sha256": sha_file(fixed_path), "atlas_sha256": sha_file(ATLAS),
               "records": all_results, "n_records": len(all_results),
               "n_pass": sum(1 for v in all_results.values() if v["qc"]["all_pass"]),
               "registration_pipeline_executed": True,
               "new_records_this_run": list(results.keys()), "runtime_wall_seconds": time.time() - t0}
    (HERE / "R8_DS002739_REGISTRATION_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (PRIV / "outputs/R8_DS002739_REGISTRATION_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"decision": "R8_DS002739_REGISTRATION_RUN_COMPLETE", "n_records": len(all_results), "n_pass": summary["n_pass"], "wall_seconds": time.time()-t0}))


if __name__ == "__main__":
    main()

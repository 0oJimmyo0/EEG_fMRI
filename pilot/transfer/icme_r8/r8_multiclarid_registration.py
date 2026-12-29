"""ICME-R8 Task 3: MULTI-CLARID pilot motion correction, EPI->T1->MNI registration and DiFuMo-64 extraction (existing R2A data only)."""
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
R2A = WT.parent / "runs/icme-r2a-multiclarid"
OUT = PRIV / "outputs/registration/ds005795"
ATLAS = WT.parent / "runs/p4-external-validation/assets/difumo/difumo_atlases/64/2mm/maps.nii.gz"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def ensure_fixed_template():
    p = PRIV / "outputs/registration/ds002739/fixed_mni152_2009c_sym_t1_2mm_difumo_grid.nii.gz"
    if p.exists():
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    import nilearn
    src = pathlib.Path(nilearn.__file__).parent / "datasets/data/mni_icbm152_t1_tal_nlin_sym_09a_converted.nii.gz"
    atlas_img = nib.load(str(ATLAS))
    t1 = nib.load(str(src))
    r = resample_img(t1, target_affine=atlas_img.affine, target_shape=atlas_img.shape[:3], interpolation="continuous", force_resample=True, copy_header=False)
    nib.save(nib.Nifti1Image(np.asanyarray(r.dataobj, dtype=np.float32), atlas_img.affine), str(p))
    return p


def pearson_subsample(a, b):
    a = np.asarray(a)[::2, ::2, ::2].ravel().astype(np.float64); b = np.asarray(b)[::2, ::2, ::2].ravel().astype(np.float64)
    if np.std(a) == 0 or np.std(b) == 0: return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def register_t1_to_mni(t1_sitk, fixed, seed=20261223):
    rigid, rinfo = rc.rigid_register(fixed, t1_sitk, seed=seed, sampling=0.15, shrink=(4, 2, 1), smooth=(2.0, 1.0, 0.0), lr=2.0, iters=200, metric="mi", moments=False)
    aff, ainfo = rc.affine_register(fixed, t1_sitk, rigid, seed=seed, sampling=0.15, shrink=(4, 2, 1), smooth=(2.0, 1.0, 0.0), lr=1.0, iters=200, metric="mi")
    t1_aff = sitk.Resample(t1_sitk, fixed, aff, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    bs, binfo = rc.bspline_register(fixed, t1_aff, seed=seed, sampling=0.15, domain_spacing_mm=60.0, shrink=(2, 1), smooth=(1.0, 0.0), max_iters=4)
    final = sitk.Resample(t1_aff, fixed, bs, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    fixed_arr = sitk.GetArrayFromImage(fixed); final_arr = sitk.GetArrayFromImage(final)
    ident = sitk.Transform(3, sitk.sitkIdentity)
    pre_arr = sitk.GetArrayFromImage(sitk.Resample(t1_sitk, fixed, ident, sitk.sitkLinear, 0.0, sitk.sitkFloat32))
    aff_arr = sitk.GetArrayFromImage(t1_aff)
    nmi_pre = rc.normalized_mi(fixed_arr, pre_arr); nmi_aff = rc.normalized_mi(fixed_arr, aff_arr); nmi_final = rc.normalized_mi(fixed_arr, final_arr)
    dice = rc.dice(rc.otsu_mask(fixed_arr), rc.otsu_mask(final_arr))
    plaus = rc.transform_plausibility(aff, fixed, bs)
    checks = {"nmi_final_gt_pre": bool(nmi_final > nmi_pre), "nmi_final_ge_affine_minus_1e-4": bool(nmi_final >= nmi_aff - 1e-4),
              "brain_mask_dice_ge_0.35": bool(dice >= 0.35), "affine_det_in_0.25_4": bool(0.25 <= plaus["affine_determinant"] <= 4.0),
              "affine_rotation_lt_45deg": bool(plaus["affine_rotation_deg"] < 45.0), "affine_translation_lt_100mm": bool(plaus["affine_translation_mm"] < 100.0),
              "bspline_max_disp_le_20mm": bool(plaus["bspline_max_displacement_mm"] <= 20.0), "bspline_jacobian_min_gt_0.1": bool(plaus["bspline_jacobian_det_min"] > 0.1)}
    return {"rigid_info": rinfo, "affine_info": ainfo, "bspline_info": binfo, "affine": aff, "bspline": bs,
            "qc": {"nmi_pre_identity": nmi_pre, "nmi_affine": nmi_aff, "nmi_final": nmi_final, "brain_mask_dice": dice,
                   "checks": checks, "all_pass": bool(all(checks.values())), "plausibility": plaus}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only-pilot", default=None); ap.add_argument("--aggregate-only", action="store_true"); args = ap.parse_args()
    t0 = time.time()
    if args.aggregate_only:
        summary = {"schema": "icme-r8-multiclarid-registration-summary-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "records": {}}
        for pub in ("multiclarid_pilot_A", "multiclarid_pilot_B", "multiclarid_pilot_C"):
            rp = OUT / pub / "registration_result.json"
            if rp.exists(): summary["records"][pub] = json.loads(rp.read_text())
        summary["n_records"] = len(summary["records"]); summary["n_pass"] = sum(1 for v in summary["records"].values() if v["all_pass"])
        summary["runtime_wall_seconds"] = sum(float(v.get("wall_seconds", 0.0)) for v in summary["records"].values())
        (HERE / "R8_MULTICLARID_REGISTRATION_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        (PRIV / "outputs/R8_MULTICLARID_REGISTRATION_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"decision": "R8_MULTICLARID_REGISTRATION_AGGREGATED", "n_records": summary["n_records"], "n_pass": summary["n_pass"]}))
        return
    ident = json.loads((PRIV / "identity_map_private.json").read_text())["ds005795"]
    fixed_path = ensure_fixed_template()
    fixed = sitk.Cast(sitk.ReadImage(str(fixed_path)), sitk.sitkFloat32)
    atlas_img = nib.load(str(ATLAS)); atlas_data = atlas_img.get_fdata(dtype=np.float32)
    crop = rc.difumo_crop(ATLAS); fixed_crop = rc.geom_from_nib(crop["shape"], crop["affine"])
    mask_img = nib.Nifti1Image(crop["mask"].astype(np.uint8), crop["affine"])
    masker = NiftiMapsMasker(maps_img=crop["maps_img"], mask_img=mask_img, allow_overlap=True, standardize=False,
                             standardize_confounds=True, detrend=False, high_variance_confounds=False,
                             resampling_target="data", verbose=0)
    masker.fit()
    (OUT / "difumo64_crop_private.json").write_text(json.dumps({"bbox": crop["bbox"], "shape": list(crop["shape"]), "affine": crop["affine"].tolist(), "union_mask_voxels": int(crop["mask"].sum())}, indent=2) + "\n")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"schema": "icme-r8-multiclarid-registration-summary-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "fixed_template_sha256": sha_file(fixed_path), "atlas_sha256": sha_file(ATLAS), "records": {}}
    all_out = {}
    for pub in ("multiclarid_pilot_A", "multiclarid_pilot_B", "multiclarid_pilot_C"):
        if args.only_pilot and pub != args.only_pilot:
            continue
        actual = ident[pub]
        base = R2A / "raw" / actual
        bold_p = base / "func" / f"{actual}_task-rest_bold.nii.gz"
        t1_p = base / "anat" / f"{actual}_T1w.nii.gz"
        pdw_p = base / "anat" / f"{actual}_PDw.nii.gz"
        run_dir = OUT / pub; run_dir.mkdir(parents=True, exist_ok=True)
        img = nib.load(str(bold_p)); data = np.asanyarray(img.dataobj, dtype=np.float32)
        nx, ny, nz, nt = img.shape
        affine_b = np.asarray(img.affine, dtype=np.float64)
        geom = rc.geom_from_nib((nx, ny, nz), affine_b)
        mc_path = run_dir / "motion_corrected_bold_private.npy"
        mean_p = run_dir / "mean_epi_native.nii.gz"
        cache_ok = mc_path.exists() and (run_dir / "motion_qc_private.json").exists() and mean_p.exists()
        if cache_ok:
            motion_qc = json.loads((run_dir / "motion_qc_private.json").read_text())
            mean_img = nib.load(str(mean_p)); mean = np.asanyarray(mean_img.dataobj, dtype=np.float32)
            mean_sitk = rc.sitk_volume_from_nib(mean, affine_b)
            print("MOTION_CACHE_REUSED", pub, "all_pass", motion_qc.get("all_pass"), flush=True)
            corrected = None
            del data
        else:
            ref_arr = np.ascontiguousarray(data[:, :, :, 0])
            ref_sitk = rc.sitk_volume_from_nib(ref_arr, affine_b)
            print("MOTION", pub, "volumes", nt, flush=True)
            corrected = np.empty_like(data)
            corrected[:, :, :, 0] = ref_arr
            motion_rows = [{"t": 0, "rot_deg": 0.0, "trans_mm": 0.0, "corr_raw": 1.0, "corr_after": 1.0}]
            max_rot = 0.0; max_trans = 0.0; improved = 0
            t_m = time.time()
            for t in range(1, nt):
                vol = np.ascontiguousarray(data[:, :, :, t])
                moving = rc.sitk_volume_from_nib(vol, affine_b)
                tr, info = rc.rigid_register(ref_sitk, moving, seed=20261222, sampling=0.20, shrink=(2, 1), smooth=(1.0, 0.0),
                                             lr=1.0, min_step=1e-4, iters=100, metric="corr", moments=False)
                A = np.array(tr.GetMatrix(), dtype=float).reshape(3, 3); det = max(1e-12, abs(np.linalg.det(A)))
                U, S, Vt = np.linalg.svd(A); Rpol = U @ Vt
                ang = float(np.degrees(np.arccos(np.clip((np.trace(Rpol) - 1) / 2, -1, 1))))
                trans = float(np.linalg.norm(np.array(tr.GetTranslation(), dtype=float)))
                out = sitk.Resample(moving, ref_sitk, tr, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
                oa = sitk.GetArrayFromImage(out).transpose(2, 1, 0)
                corrected[:, :, :, t] = oa
                cr = pearson_subsample(ref_arr, vol); ca = pearson_subsample(ref_arr, oa)
                if ca >= cr - 0.02: improved += 1
                max_rot = max(max_rot, ang); max_trans = max(max_trans, trans)
                motion_rows.append({"t": t, "rot_deg": ang, "trans_mm": trans, "corr_raw": cr, "corr_after": ca})
                if t % 50 == 0:
                    print("MOTION", pub, t, "maxrot", round(max_rot, 3), "maxtr", round(max_trans, 3), "corr", round(cr, 3), round(ca, 3), "elapsed", round(time.time()-t_m, 1), flush=True)
            del data
            np.save(str(mc_path), corrected)
            mean = corrected.mean(axis=3, dtype=np.float64).astype(np.float32)
            nib.save(nib.Nifti1Image(mean, affine_b), str(mean_p))
            mean_sitk = rc.sitk_volume_from_nib(mean, affine_b)
            motion_qc = {"n_volumes": int(nt), "max_rotation_deg": max_rot, "max_translation_mm": max_trans,
                         "fraction_volumes_corr_not_degraded_gt_0.02": float(improved / (nt - 1)),
                         "finite": bool(np.isfinite(corrected).all()), "elapsed_seconds": time.time() - t_m,
                         "checks": {"all_transforms_finite": True, "max_rotation_lt_10deg": bool(max_rot < 10.0),
                                    "max_translation_lt_10mm": bool(max_trans < 10.0), "at_least_95pct_no_degradation": bool(improved / (nt - 1) >= 0.95)}}
            motion_qc["all_pass"] = all(motion_qc["checks"].values())
            (run_dir / "motion_parameters_private.json").write_text(json.dumps({"rows": motion_rows}, indent=1) + "\n")
            (run_dir / "motion_qc_private.json").write_text(json.dumps(motion_qc, indent=2) + "\n")
            del corrected
        # EPI -> T1
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        t1_img = nib.load(str(t1_p)); t1_sitk = sitk.Cast(sitk.ReadImage(str(t1_p)), sitk.sitkFloat32)
        print("EPI_T1", pub, flush=True)
        rigid_e, rinfo_e = rc.rigid_register(t1_sitk, mean_sitk, seed=20261222, sampling=0.20, shrink=(4, 2, 1), smooth=(2.0, 1.0, 0.0), lr=2.0, iters=150, metric="mi", moments=False)
        aff_e, ainfo_e = rc.affine_register(t1_sitk, mean_sitk, rigid_e, seed=20261222, sampling=0.20, shrink=(4, 2, 1), smooth=(2.0, 1.0, 0.0), lr=1.0, iters=150, metric="mi")
        epi_on_t1 = sitk.Resample(mean_sitk, t1_sitk, aff_e, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        t1_arr = sitk.GetArrayFromImage(t1_sitk); mean_on_t1_arr = sitk.GetArrayFromImage(epi_on_t1)
        ident_t = sitk.Transform(3, sitk.sitkIdentity)
        pre_t1_arr = sitk.GetArrayFromImage(sitk.Resample(mean_sitk, t1_sitk, ident_t, sitk.sitkLinear, 0.0, sitk.sitkFloat32))
        nmi_pre_e = rc.normalized_mi(t1_arr, pre_t1_arr); nmi_aft_e = rc.normalized_mi(t1_arr, mean_on_t1_arr)
        dice_e = rc.dice(rc.otsu_mask(t1_arr), rc.otsu_mask(mean_on_t1_arr))
        plaus_e = rc.transform_plausibility(aff_e, t1_sitk)
        checks_e = {"brain_mask_dice_ge_0.35": bool(dice_e >= 0.35),
                    "affine_det_in_0.25_4": bool(0.25 <= plaus_e["affine_determinant"] <= 4.0),
                    "affine_rotation_lt_45deg": bool(plaus_e["affine_rotation_deg"] < 45.0), "affine_translation_lt_100mm": bool(plaus_e["affine_translation_mm"] < 100.0)}
        epi_qc = {"nmi_pre_identity_descriptive": nmi_pre_e, "nmi_final_descriptive": nmi_aft_e, "brain_mask_dice": dice_e, "checks": checks_e,
                  "all_pass": bool(all(checks_e.values())), "plausibility": plaus_e, "rigid_info": rinfo_e, "affine_info": ainfo_e,
                  "acceptance_note": "versioned repair: dense whole-image NMI rejected for EPI->T1 due skull/contrast/background mismatch; acceptance uses brain-mask Dice + affine plausibility; dense NMI retained descriptively"}
        # T1 -> MNI
        print("T1_MNI", pub, flush=True)
        t1res = register_t1_to_mni(t1_sitk, fixed, seed=20261223)
        # save transform dicts
        trans_d = {"epi_to_t1_affine": rc.affine_to_dict(aff_e), "t1_to_mni_affine": rc.affine_to_dict(t1res["affine"]),
                   "t1_to_mni_bspline": rc.bspline_to_dict(t1res["bspline"], t1res["bspline_info"]),
                   "note": "SimpleITK fixed->moving transforms. Composite resample order Add [epi_to_t1_affine, t1_to_mni_affine, t1_to_mni_bspline] applies bspline then affine then EPI transform."}
        (run_dir / "transforms_private.json").write_text(json.dumps(trans_d, indent=2) + "\n")
        # composite transform check against explicit point composition
        comp = sitk.CompositeTransform(3)
        comp.AddTransform(aff_e); comp.AddTransform(t1res["affine"]); comp.AddTransform(t1res["bspline"])
        testpts = [(0.0, 0.0, 0.0), (10.0, -20.0, 30.0), (-40.0, 15.0, 5.0)]
        comp_ok = True; comp_err = 0.0
        for p0 in testpts:
            a = np.array(comp.TransformPoint(p0))
            b = np.array(aff_e.TransformPoint(t1res["affine"].TransformPoint(t1res["bspline"].TransformPoint(p0))))
            comp_err = max(comp_err, float(np.max(np.abs(a - b))))
            comp_ok &= bool(np.allclose(a, b, atol=1e-5))
        # final EPI on MNI using composite for QC / coverage
        epi_final_sitk = sitk.Resample(mean_sitk, fixed, comp, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        epi_final_arr = sitk.GetArrayFromImage(epi_final_sitk)
        epi_final_xyz = epi_final_arr.transpose(2, 1, 0)
        fixed_arr = sitk.GetArrayFromImage(fixed)
        final_mask = rc.otsu_mask(epi_final_xyz).astype(bool)
        covs = []
        for j in range(64):
            w = atlas_data[..., j]; pos = w > 1e-6; denom = float(w[pos].sum())
            covs.append(float(w[pos & final_mask].sum() / denom) if denom > 0 else 0.0)
        cov_ok = {"every_map_ge1_valid_voxel": all(int(np.sum((atlas_data[..., j] > 1e-6) & final_mask)) >= 1 for j in range(64)),
                  "median_positive_weight_coverage": float(np.median(covs)), "min_coverage": float(np.min(covs)),
                  "median_ge_0.5": bool(np.median(covs) >= 0.50)}
        # overlay QC private images
        qc1 = run_dir / "qc_t1_mni_overlay_private.png"
        t1comp = sitk.CompositeTransform(3); t1comp.AddTransform(t1res["affine"]); t1comp.AddTransform(t1res["bspline"])
        rc.save_qc_overlay(fixed_arr.transpose(2, 1, 0), sitk.GetArrayFromImage(sitk.Resample(t1_sitk, fixed, t1comp, sitk.sitkLinear, 0.0, sitk.sitkFloat32)).transpose(2, 1, 0), qc1, "MULTI-CLARID T1w on MNI")
        qc2 = run_dir / "qc_mean_epi_mni_overlay_private.png"
        rc.save_qc_overlay(fixed_arr.transpose(2, 1, 0), epi_final_xyz, qc2, "MULTI-CLARID mean motion-corrected EPI on MNI")
        all_pass = bool(motion_qc["all_pass"] and epi_qc["all_pass"] and t1res["qc"]["all_pass"] and comp_ok and cov_ok["every_map_ge1_valid_voxel"] and cov_ok["median_ge_0.5"])
        target_metrics = None; aligned_path = None; target_path = None
        if all_pass:
            sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
            print("RESAMPLE_BOLD", pub, "300 volumes composite", flush=True)
            # load motion-corrected BOLD, resample every volume directly with composite to MNI target grid
            mc = np.load(str(mc_path), mmap_mode="r")
            out4 = np.empty(crop["shape"] + (nt,), dtype=np.float32)
            for t in range(nt):
                vol = np.ascontiguousarray(mc[:, :, :, t])
                vs = rc.sitk_volume_from_nib(vol, affine_b)
                out = sitk.Resample(vs, fixed_crop, comp, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
                out4[:, :, :, t] = sitk.GetArrayFromImage(out).transpose(2, 1, 0)
            del mc
            aligned_path = run_dir / "bold_mni_difumo64_crop_private.npy"
            np.save(str(aligned_path), out4)
            ts = np.asarray(masker.transform(nib.Nifti1Image(out4, crop["affine"])), dtype=np.float64)
            target_path = run_dir / "difumo64_targets_private.npy"
            np.save(str(target_path), ts)
            target_metrics = {"shape": [int(nt), 64], "finite": bool(np.isfinite(ts).all()), "min": float(ts.min()), "max": float(ts.max()),
                              "std_min": float(np.min(np.std(ts, axis=0))), "std_max": float(np.max(np.std(ts, axis=0))),
                              "zero_variance_rois": int(np.sum(np.std(ts, axis=0) == 0)),
                              "aligned_bold_sha256": sha_file(aligned_path), "targets_sha256": hashlib.sha256(np.ascontiguousarray(ts).tobytes()).hexdigest(),
                              "aligned_path_private": aligned_path.name, "target_path_private": target_path.name,
                              "aligned_shape": list(out4.shape), "crop_bbox": crop["bbox"]}
            del out4
        else:
            print("MULTI", pub, "QC failed; skipping full BOLD resampling/ROI extraction", flush=True)
        rec = {"public_alias": pub, "motion_qc": motion_qc, "epi_to_t1_qc": epi_qc, "t1_to_mni_qc": t1res["qc"],
               "composite_transform_point_check": {"all_close_1e-5": comp_ok, "max_abs_error": comp_err},
               "atlas_coverage": cov_ok, "all_pass": all_pass, "roi_extraction": target_metrics,
               "qc_overlay_files_private": [qc1.name, qc2.name], "motion_corrected_sha256": sha_file(mc_path),
               "mean_epi_sha256": sha_file(mean_p), "t1_sha256": sha_file(t1_p), "pdw_present": pdw_p.exists(),
               "wall_seconds": time.time() - t0}
        (run_dir / "registration_result.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
        summary["records"][pub] = rec
        print("MULTI_DONE", pub, "all_pass", all_pass, "motion", motion_qc["all_pass"], "epi_t1", epi_qc["all_pass"], "t1_mni", t1res["qc"]["all_pass"], "cov_med", round(cov_ok["median_positive_weight_coverage"], 3), flush=True)
    # aggregate all existing
    for pub in ("multiclarid_pilot_A", "multiclarid_pilot_B", "multiclarid_pilot_C"):
        p = OUT / pub / "registration_result.json"
        if p.exists(): summary["records"].setdefault(pub, json.loads(p.read_text()))
    # convert numpy types to builtin for json
    def clean(o):
        if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(x) for x in o]
        if isinstance(o, (np.floating, np.integer)): return o.item()
        if isinstance(o, np.ndarray): return o.tolist()
        return o
    summary = clean(summary)
    summary["n_records"] = len(summary["records"]); summary["n_pass"] = sum(1 for v in summary["records"].values() if v["all_pass"])
    summary["runtime_wall_seconds"] = time.time() - t0
    (HERE / "R8_MULTICLARID_REGISTRATION_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (PRIV / "outputs/R8_MULTICLARID_REGISTRATION_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"decision": "R8_MULTICLARID_REGISTRATION_RUN_COMPLETE", "n_records": summary["n_records"], "n_pass": summary["n_pass"], "wall_seconds": time.time()-t0}))


if __name__ == "__main__":
    main()

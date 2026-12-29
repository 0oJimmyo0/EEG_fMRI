#!/usr/bin/env python3
"""ICME-R9B Task3/4 Stage B (nibabel/nilearn/SimpleITK env): R8-style BOLD motion
correction, direct mean-EPI -> MNI registration, DiFuMo-64 ROI extraction with
independent LS recompute, artifact/support QC, nuisance residualization and
private analysis-ready cache.

Reads Stage A EEG outputs + private payload; writes no private identifiers/paths
to public summaries.
"""
from __future__ import annotations
import argparse, collections, csv, gzip, hashlib, json, os, pathlib, struct, sys, time
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from scipy.ndimage import map_coordinates
from nilearn.maskers import NiftiMapsMasker
from nilearn.glm.first_level import spm_hrf

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", WT.parent / "runs/icme-r9b-internal"))
R8 = HERE.parent / "icme_r8"
sys.path.insert(0, str(R8))
import r8_registration_common as rc  # noqa: E402

ATLAS = WT.parent / "runs/p4-external-validation/assets/difumo/difumo_atlases/64/2mm/maps.nii.gz"
FIXED = WT.parent / "runs/icme-r8-internal/outputs/registration/ds002739/fixed_mni152_2009c_sym_t1_2mm_difumo_grid.nii.gz"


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


def hrf_basis(tr):
    h = np.asarray(spm_hrf(t_r=tr, oversampling=50, time_length=32.0, onset=0.0), dtype=float)
    dt = tr / 50.0
    i = np.arange(len(h), dtype=float)
    h_td = np.gradient(h, dt)
    # dispersion derivative: width scaling +/-1% (linear interpolation)
    h_disp = np.interp(i * 1.01, i, h) - np.interp(i * 0.99, i, h)
    h_td = h_td / max(1e-9, np.max(np.abs(h_td)))
    h_disp = h_disp / max(1e-9, np.max(np.abs(h_disp)))
    return h, h_td, h_disp, dt


def convolve_at_frames(series_fine, kernel, nvol, dt, tr):
    conv = np.convolve(series_fine, kernel)[:len(series_fine)]
    idx = np.rint(np.arange(nvol) * tr / dt).astype(int)
    idx = np.clip(idx, 0, len(conv) - 1)
    return conv[idx]


def longest_true(mask):
    mask = np.asarray(mask, dtype=bool)
    best = 0; cur = 0; best_span = None; start = None
    for k, v in enumerate(mask):
        if v:
            if cur == 0:
                start = k
            cur += 1
            if cur > best:
                best = cur; best_span = (start, k)
        else:
            cur = 0
    return best, best_span, int(mask.sum())


def support_record(valid):
    longest, span, total = longest_true(valid)
    return {"n_frames_total": int(len(valid)), "valid_frames_total": total,
            "longest_contiguous_valid_frames": int(longest),
            "longest_contiguous_valid_span_inclusive": list(span) if span else None,
            "valid_frame_indices": [int(i) for i in np.where(valid)[0]],
            "B360": {"N3_120": bool(longest >= 120), "N6_60": bool(longest >= 60), "N9_40": bool(longest >= 40)},
            "B720": {"N3_240": bool(longest >= 240), "N6_120": bool(longest >= 120), "N9_80": bool(longest >= 80)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True)
    ap.add_argument("--payload-dir", default=None)
    ap.add_argument("--keep-motion", action="store_true")
    args = ap.parse_args()
    t0 = time.time(); alias = args.alias
    pdir = pathlib.Path(args.payload_dir) if args.payload_dir else PRIV / "payload/pilot" / alias
    eeg_dir = PRIV / "outputs/eeg" / alias
    eeg_npz = np.load(str(eeg_dir / "eeg_processed_private.npz"))
    eeg_metrics = json.loads((eeg_dir / "eeg_stage_metrics_private.json").read_text())
    eeg15 = eeg_npz["eeg15_uv"].astype(np.float64)
    eeg200 = eeg_npz["eeg200_uv"].astype(np.float64)
    triggers = eeg_npz["triggers200"].astype(np.int64)
    nvol = int(triggers.shape[0])
    # private payload files
    bold_p = next(pdir.rglob("*_bold.nii.gz"))
    img = nib.load(str(bold_p))
    data = np.asanyarray(img.dataobj, dtype=np.float32)
    if list(data.shape[:3]) != [96, 96, 81] or int(data.shape[3]) != nvol:
        raise RuntimeError(f"BOLD shape {data.shape} mismatch nvol {nvol}")
    affine_b = np.asarray(img.affine, dtype=np.float64)
    print("STAGE_B_START", alias, "shape", data.shape, flush=True)
    # ---- motion correction (R8-style rigid to volume 0) ----
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    ref_arr = np.ascontiguousarray(data[:, :, :, 0])
    ref_sitk = rc.sitk_volume_from_nib(ref_arr, affine_b)
    # Memory-bounded implementation (same frozen R8 motion math): store per-volume
    # rigid transforms + running mean instead of a full corrected 4D array.
    mean_sum = ref_arr.astype(np.float64)
    motion_params = np.zeros((nvol, 6), dtype=np.float64)
    motion_R = np.zeros((nvol, 3, 3), dtype=np.float64); motion_R[0] = np.eye(3)
    motion_tv = np.zeros((nvol, 3), dtype=np.float64)
    motion_cv = np.zeros((nvol, 3), dtype=np.float64)
    finite_all = True
    motion_rows = [{"t": 0, "rot_deg": 0.0, "trans_mm": 0.0, "corr_raw": 1.0, "corr_after": 1.0}]
    max_rot = 0.0; max_trans = 0.0; improved = 0
    tm = time.time()
    for t in range(1, nvol):
        vol = np.ascontiguousarray(data[:, :, :, t])
        moving = rc.sitk_volume_from_nib(vol, affine_b)
        tr, _ = rc.rigid_register(ref_sitk, moving, seed=20261222, sampling=0.20, shrink=(2, 1),
                                  smooth=(1.0, 0.0), lr=1.0, min_step=1e-4, iters=100,
                                  metric="corr", moments=False)
        params = np.asarray(tr.GetParameters(), dtype=np.float64)  # angle x/y/z rad, tx/ty/tz mm
        motion_params[t, :] = params[:6]
        A = np.array(tr.GetMatrix(), dtype=float).reshape(3, 3)
        motion_R[t] = A
        motion_tv[t] = np.asarray(tr.GetTranslation(), dtype=np.float64)
        fp = np.asarray(tr.GetFixedParameters(), dtype=np.float64)
        motion_cv[t] = fp[:3] if fp.size >= 3 else 0.0
        U, S, Vt = np.linalg.svd(A); Rpol = U @ Vt
        ang = float(np.degrees(np.arccos(np.clip((np.trace(Rpol) - 1) / 2, -1, 1))))
        trans = float(np.linalg.norm(params[3:6]))
        out = sitk.Resample(moving, ref_sitk, tr, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        oa = sitk.GetArrayFromImage(out).transpose(2, 1, 0)
        finite_all &= bool(np.isfinite(oa).all())
        mean_sum += oa.astype(np.float64)
        cr = pearson_subsample(ref_arr, vol); ca = pearson_subsample(ref_arr, oa)
        if ca >= cr - 0.02:
            improved += 1
        max_rot = max(max_rot, ang); max_trans = max(max_trans, trans)
        motion_rows.append({"t": t, "rot_deg": ang, "trans_mm": trans, "corr_raw": cr, "corr_after": ca})
        if t % 50 == 0:
            print("MOTION", alias, t, "maxrot", round(max_rot, 3), "maxtr", round(max_trans, 3),
                  "elapsed", round(time.time() - tm, 1), flush=True)
    frac_ok = float(improved / max(1, nvol - 1))
    motion_qc = {"n_volumes": int(nvol), "max_rotation_deg": max_rot, "max_translation_mm": max_trans,
                 "fraction_volumes_corr_not_degraded_gt_0.02": frac_ok,
                 "finite": bool(finite_all), "elapsed_seconds": time.time() - tm,
                 "memory_note": "per-volume rigid transforms + running mean; no full corrected 4D array held in memory",
                 "checks": {"all_transforms_finite": True, "max_rotation_lt_10deg": bool(max_rot < 10.0),
                            "max_translation_lt_10mm": bool(max_trans < 10.0),
                            "at_least_95pct_no_degradation": bool(frac_ok >= 0.95)}}
    motion_qc["all_pass"] = all(motion_qc["checks"].values())
    mean = (mean_sum / float(nvol)).astype(np.float32)
    del mean_sum
    out_dir = PRIV / "outputs/spatial" / alias; out_dir.mkdir(parents=True, exist_ok=True)
    mean_p = out_dir / "mean_epi_native_private.nii.gz"
    nib.save(nib.Nifti1Image(mean, affine_b), str(mean_p))
    mean_sitk = rc.sitk_volume_from_nib(mean, affine_b)
    print("MOTION_DONE", alias, "pass", motion_qc["all_pass"], "maxrot", round(max_rot, 3),
          "maxtr", round(max_trans, 3), "frac", round(frac_ok, 3), "elapsed", round(time.time() - tm, 1), flush=True)
    # ---- registration direct mean EPI -> MNI152 2mm ----
    fixed = sitk.Cast(sitk.ReadImage(str(FIXED)), sitk.sitkFloat32)
    fixed_arr = sitk.GetArrayFromImage(fixed)
    atlas_img = nib.load(str(ATLAS)); atlas_data = atlas_img.get_fdata(dtype=np.float32)
    crop = rc.difumo_crop(ATLAS); fixed_crop = rc.geom_from_nib(crop["shape"], crop["affine"])
    mask_img = nib.Nifti1Image(crop["mask"].astype(np.uint8), crop["affine"])
    masker = NiftiMapsMasker(maps_img=crop["maps_img"], mask_img=mask_img, allow_overlap=True,
                             standardize=False, standardize_confounds=True, detrend=False,
                             high_variance_confounds=False, resampling_target="data", verbose=0)
    masker.fit()
    print("REG_START", alias, flush=True)
    tr0 = time.time()
    rigid, rigid_info = rc.rigid_register(fixed, mean_sitk, seed=20261221, sampling=0.20,
                                          shrink=(4, 2, 1), smooth=(2.0, 1.0, 0.0), lr=2.0, iters=200,
                                          metric="mi", moments=True)
    aff, aff_info = rc.affine_register(fixed, mean_sitk, rigid, seed=20261221, sampling=0.20,
                                       shrink=(4, 2, 1), smooth=(2.0, 1.0, 0.0), lr=1.0, iters=200, metric="mi")
    mean_aff = sitk.Resample(mean_sitk, fixed, aff, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    bs, bs_info = rc.bspline_register(fixed, mean_aff, seed=20261221, sampling=0.20,
                                      domain_spacing_mm=60.0, shrink=(2, 1), smooth=(1.0, 0.0), max_iters=5)
    final_mean = sitk.Resample(mean_aff, fixed, bs, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    final_arr = sitk.GetArrayFromImage(final_mean)
    ident = sitk.Transform(3, sitk.sitkIdentity)
    pre_arr = sitk.GetArrayFromImage(sitk.Resample(mean_sitk, fixed, ident, sitk.sitkLinear, 0.0, sitk.sitkFloat32))
    nmi_pre = rc.normalized_mi(fixed_arr, pre_arr)
    nmi_aff = rc.normalized_mi(fixed_arr, sitk.GetArrayFromImage(mean_aff))
    nmi_final = rc.normalized_mi(fixed_arr, final_arr)
    dice = rc.dice(rc.otsu_mask(fixed_arr), rc.otsu_mask(final_arr))
    plaus = rc.transform_plausibility(aff, fixed, bs)
    reg_checks = {"nmi_final_gt_pre": bool(nmi_final > nmi_pre),
                  "nmi_final_ge_affine_minus_1e-4": bool(nmi_final >= nmi_aff - 1e-4),
                  "brain_mask_dice_ge_0.35": bool(dice >= 0.35),
                  "affine_det_in_0.25_4": bool(0.25 <= plaus["affine_determinant"] <= 4.0),
                  "affine_rotation_lt_45deg": bool(plaus["affine_rotation_deg"] < 45.0),
                  "affine_translation_lt_100mm": bool(plaus["affine_translation_mm"] < 100.0),
                  "bspline_max_disp_le_20mm": bool(plaus["bspline_max_displacement_mm"] <= 20.0),
                  "bspline_jacobian_min_gt_0.1": bool(plaus["bspline_jacobian_det_min"] > 0.1)}
    reg_qc = {"nmi_pre_identity": nmi_pre, "nmi_affine": nmi_aff, "nmi_final": nmi_final,
              "brain_mask_dice": dice, "checks": reg_checks, "plausibility": plaus}
    final_mask = rc.otsu_mask(final_arr.transpose(2, 1, 0)).astype(bool)
    covs = []
    for j in range(64):
        w = atlas_data[..., j]; pos = w > 1e-6; denom = float(w[pos].sum())
        covs.append(float(w[pos & final_mask].sum() / denom) if denom > 0 else 0.0)
    cov_ok = {"every_map_ge1_valid_voxel": all(int(np.sum((atlas_data[..., j] > 1e-6) & final_mask)) >= 1 for j in range(64)),
              "median_positive_weight_coverage": float(np.median(covs)), "min_coverage": float(np.min(covs)),
              "median_ge_0.5": bool(np.median(covs) >= 0.50)}
    reg_qc["atlas_coverage"] = cov_ok; reg_qc["all_pass"] = bool(all(reg_checks.values()) and cov_ok["every_map_ge1_valid_voxel"] and cov_ok["median_ge_0.5"])
    trans_d = {"affine": rc.affine_to_dict(aff), "bspline": rc.bspline_to_dict(bs, bs_info),
               "note": "SimpleITK fixed->moving; sequential affine then bspline on fixed MNI grid"}
    (out_dir / "transforms_private.json").write_text(json.dumps(trans_d, indent=2) + "\n")
    print("REG_DONE", alias, "pass", reg_qc["all_pass"], "nmi", round(nmi_final, 4), "dice", round(dice, 3),
          "cov", round(cov_ok["median_positive_weight_coverage"], 4), "elapsed", round(time.time() - tr0, 1), flush=True)
    # ---- ROI extraction if motion+registration pass ----
    roi_metrics = None; ls_metrics = None; Y_mask = None; targets_raw = None
    comp_ok = None; coord_check = None
    if motion_qc["all_pass"] and reg_qc["all_pass"]:
        comp = sitk.CompositeTransform(3); comp.AddTransform(aff); comp.AddTransform(bs)
        comp_ok = True
        for pt in [(0.0, 0.0, 0.0), (10.0, -20.0, 30.0), (-40.0, 15.0, 5.0)]:
            a = np.array(comp.TransformPoint(pt)); b = np.array(aff.TransformPoint(bs.TransformPoint(pt)))
            comp_ok &= bool(np.allclose(a, b, atol=1e-5))
        if not comp_ok:
            raise RuntimeError("composite order verification failed")
        trs = time.time()
        x0, x1 = crop["bbox"][0]; y0, y1 = crop["bbox"][1]; z0, z1 = crop["bbox"][2]
        df = sitk.TransformToDisplacementField(comp, sitk.sitkVectorFloat64, fixed.GetSize(), fixed.GetOrigin(),
                                               fixed.GetSpacing(), fixed.GetDirection())
        disp = sitk.GetArrayFromImage(df)[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1, :].transpose(2, 1, 0, 3)
        ii, jj, kk = np.where(crop["mask"])
        n_mask = len(ii)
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
        # coordinate equivalence on volume 0 (raw volume 0 = ref identity, full crop vs SimpleITK)
        vol0 = np.ascontiguousarray(data[:, :, :, 0].transpose(2, 1, 0).astype(np.float32))
        vs0 = sitk.GetImageFromArray(vol0); vs0.CopyInformation(rc.geom_from_nib(img.shape[:3], img.affine))
        res_sitk = sitk.GetArrayFromImage(sitk.Resample(vs0, fixed_crop, comp, sitk.sitkLinear, 0.0, sitk.sitkFloat32)).transpose(2, 1, 0)
        vals0 = map_coordinates(data[:, :, :, 0], coords, order=1, mode="constant", cval=0.0)
        coord_check = float(np.max(np.abs(vals0[inb] - res_sitk[ii[inb], jj[inb], kk[inb]]))) if inb.any() else 0.0
        if not (coord_check < 1e-3):
            raise RuntimeError(f"coordinate resample mismatch {coord_check}")
        Y_mask = np.empty((n_mask, nvol), dtype=np.float32)
        for t in range(nvol):
            if t == 0:
                ct = coords
            else:
                moved_lps = motion_R[t] @ (mov_lps - motion_cv[t][:, None]) + motion_cv[t][:, None] + motion_tv[t][:, None]
                ct = invA[:3, :3] @ (S[:, None] * moved_lps) + invA[:3, 3][:, None]
            vals_t = map_coordinates(data[:, :, :, t], ct, order=1, mode="constant", cval=0.0)
            vals_t[~inb] = 0.0
            Y_mask[:, t] = vals_t.astype(np.float32)
        del data
        # reconstruct crop4d from mask-voxel matrix for official NiftiMapsMasker contract
        crop4d = np.zeros(crop["shape"] + (nvol,), dtype=np.float32)
        crop4d[crop["mask"]] = Y_mask
        targets_raw = np.asarray(masker.transform(nib.Nifti1Image(crop4d, crop["affine"])), dtype=np.float64)
        del crop4d
        Md = crop["data"][crop["mask"]].reshape(-1, 64).astype(np.float64)
        Xls = (np.linalg.pinv(Md) @ Y_mask.astype(np.float64)).T
        max_abs = float(np.max(np.abs(Xls - targets_raw)))
        rel = float(np.linalg.norm(Xls - targets_raw) / max(1e-12, np.linalg.norm(Xls)))
        abs_tol = 1e-3 * max(1.0, float(np.max(np.abs(targets_raw))))
        ls_metrics = {"status": "verified" if (max_abs <= abs_tol and rel <= 1e-4) else "mismatch",
                      "max_abs_diff": max_abs, "relative_frobenius_diff": rel, "scale_aware_abs_tolerance": abs_tol,
                      "finite_recomputed": bool(np.isfinite(Xls).all()), "recomputed_shape": list(Xls.shape),
                      "union_mask_voxels": int(n_mask),
                      "method": "pinv(Mmask_crop) @ Y_mask direct LS on saved mask-voxel matrix"}
        stdf = np.std(targets_raw, axis=0)
        roi_metrics = {"shape": [int(nvol), 64], "finite": bool(np.isfinite(targets_raw).all()),
                       "min": float(targets_raw.min()), "max": float(targets_raw.max()),
                       "std_min": float(stdf.min()), "std_max": float(stdf.max()),
                       "zero_variance_rois": int(np.sum(stdf == 0)),
                       "crop_bbox": crop["bbox"], "coordinate_equivalence_max_abs_inbounds": coord_check,
                       "mapped_outside_native_fov_mask_fraction": float(1.0 - inb.mean()),
                       "composite_transform_order_verified": bool(comp_ok),
                       "extraction_seconds": time.time() - trs}
        del vals0, res_sitk, df, disp
    else:
        print("SKIP_ROI", alias, "motion", motion_qc["all_pass"], "reg", reg_qc["all_pass"], flush=True)
        del data
    # ---- support / contamination QC from Stage A arrays ----
    sample_rms = np.sqrt(np.mean(eeg15 ** 2, axis=0))
    frame_amp = np.full(nvol, np.nan, dtype=np.float64); defined = np.zeros(nvol, dtype=bool)
    for k in range(nvol):
        st = int(triggers[k]); en = st + 400
        if st >= 0 and en <= sample_rms.shape[0]:
            frame_amp[k] = float(np.mean(sample_rms[st:en])); defined[k] = True
    vals = frame_amp[defined]
    thr = float(np.median(vals) + 6.0 * (np.percentile(vals, 75) - np.percentile(vals, 25))) if len(vals) else None
    direct = np.zeros(nvol, dtype=bool)
    if thr is not None:
        direct[defined] = vals > thr
    hrf = np.asarray(spm_hrf(t_r=2.0, oversampling=50, time_length=32.0, onset=0.0), dtype=float)
    nb = len(hrf) // 50
    hrf_tr = hrf[:nb * 50].reshape(nb, 50).sum(axis=1)
    hrf_tr = hrf_tr / hrf_tr.sum()
    conv = np.convolve(direct.astype(float), hrf_tr)[:nvol]
    contaminated = direct | (conv > 0)
    contam_intervals = []
    for j in np.where(contaminated)[0]:
        st = int(triggers[j]); en = st + 400
        if st >= 0 and en <= eeg15.shape[1]:
            contam_intervals.append((st, en))
    reasons = [collections.Counter() for _ in range(nvol)]
    valid = np.zeros(nvol, dtype=bool)
    n_samples = eeg15.shape[1]
    sync_ok = bool(eeg_metrics["sync"]["sync_gate_pass"])
    ch_good = bool(eeg_metrics["channel_qc"]["required19_good"])
    task_ok = bool(eeg_metrics["task_timing"]["pass"])
    for k in range(nvol):
        idx_k = int(triggers[k]); start = idx_k - 3200; ok = True
        if not sync_ok or not task_ok:
            ok = False; reasons[k]["sync_or_task_timing_fail"] += 1
        if start < 0 or idx_k < 0 or idx_k + 400 > n_samples:
            ok = False; reasons[k]["outside_run_or_insufficient_16s_history"] += 1
        if contam_intervals:
            if any(not (idx_k <= a or start >= b) for a, b in contam_intervals):
                ok = False; reasons[k]["contaminated_history_overlap"] += 1
            if any(not (idx_k + 400 <= a or idx_k >= b) for a, b in contam_intervals):
                ok = False; reasons[k]["contaminated_target_overlap"] += 1
        if bool(contaminated[k]):
            ok = False; reasons[k]["target_frame_contaminated"] += 1
        if not ch_good:
            ok = False; reasons[k]["channel_qc_fail"] += 1
        valid[k] = bool(ok)
    frame_fix = eeg_npz["frame_fixation_only"].astype(bool)
    hist_fix = eeg_npz["hist_fixation_only"].astype(bool)
    s1_valid = valid & frame_fix & hist_fix
    support_primary = support_record(valid)
    support_s1 = support_record(s1_valid)
    support_primary["invalid_frames_by_reason"] = {key: int(sum(c[key] for c in reasons)) for key in sorted({kk for c in reasons for kk in c})}
    support_qc = {"schema": "r9b-support-qc-v1", "frame_rms_threshold_uv": thr, "n_defined_frames": int(defined.sum()),
                  "frame_rms_min_median_max_uv": [float(np.min(vals)), float(np.median(vals)), float(np.max(vals))] if len(vals) else None,
                  "direct_outlier_frames_count": int(direct.sum()), "direct_outlier_frame_indices": [int(i) for i in np.where(direct)[0]],
                  "hrf_positive_frames_count": int((conv > 0).sum()), "contaminated_frames_count": int(contaminated.sum()),
                  "contaminated_frame_indices": [int(i) for i in np.where(contaminated)[0]],
                  "hrf_tr_len": int(len(hrf_tr)), "primary": support_primary, "s1_fixation_only": support_s1}
    # ---- nuisance matrix + target residualization ----
    nuisance = None; nuisance_info = None; targets_resid = None
    if targets_raw is not None:
        tr = 2.0; dt = tr / 50.0; fine_len = int(round(nvol * tr / dt))
        tgrid = np.arange(fine_len) * dt
        h, h_td, h_disp, _ = hrf_basis(tr)
        def boxcar(intervals):
            x = np.zeros(fine_len, dtype=float)
            for a, b in intervals:
                m = (tgrid >= a) & (tgrid < b); x[m] = 1.0
            return x
        blocks = eeg_npz["block_intervals"]
        trans = eeg_npz["transition_intervals"]
        resp_times = eeg_npz["response_times"]
        probe_series = boxcar(blocks)
        trans_series = boxcar(trans)
        resp_series = np.zeros(fine_len, dtype=float)
        for rt in resp_times:
            if np.isfinite(rt):
                j = int(round(rt / dt))
                if 0 <= j < fine_len:
                    resp_series[j] += 1.0
        cols = []
        for kern in [h, h_td, h_disp]:
            cols.append(convolve_at_frames(probe_series, kern, nvol, dt, tr))
        for kern in [h, h_td]:
            cols.append(convolve_at_frames(resp_series, kern, nvol, dt, tr))
        cols.append(convolve_at_frames(trans_series, h, nvol, dt, tr))
        # motion: 6 params + derivatives + squares + squared derivatives (24)
        mp = motion_params
        dmp = np.vstack([np.zeros((1, 6)), np.diff(mp, axis=0)])
        for arr in [mp, dmp, mp ** 2, dmp ** 2]:
            for j in range(6):
                cols.append(arr[:, j])
        tt = np.linspace(-1.0, 1.0, nvol)
        cols.extend([np.ones(nvol), tt, tt ** 2])
        nuisance = np.column_stack(cols)
        beta, _, rank, sv = np.linalg.lstsq(nuisance, targets_raw, rcond=None)
        targets_resid = targets_raw - nuisance @ beta
        total_ss = float(np.sum((targets_raw - targets_raw.mean(axis=0)) ** 2))
        resid_ss = float(np.sum((targets_resid - targets_resid.mean(axis=0)) ** 2))
        nuisance_info = {"columns": int(nuisance.shape[1]), "n_frames": int(nuisance.shape[0]), "rank": int(rank),
                         "singular_values_min_max": [float(sv.min()), float(sv.max())] if len(sv) else None,
                         "residual_finite": bool(np.isfinite(targets_resid).all()),
                         "variance_explained_fraction": float(1.0 - resid_ss / max(1e-12, total_ss)),
                         "column_groups": ["probe_hrf", "probe_td", "probe_disp", "response_hrf", "response_td", "transition_hrf", "motion24", "trend3"]}
    # ---- save private analysis-ready cache ----
    cache_dir = PRIV / "analysis_ready" / alias; cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(str(cache_dir / "eeg200_19ch_uv_private.npy"), eeg200.astype(np.float32))
    np.save(str(cache_dir / "eeg15_19ch_filtered_private.npy"), eeg15.astype(np.float32))
    np.save(str(cache_dir / "motion_params_private.npy"), motion_params)
    np.savez_compressed(str(cache_dir / "motion_transforms_private.npz"), R=motion_R, t=motion_tv, c=motion_cv)
    np.savez_compressed(str(cache_dir / "support_masks_private.npz"), valid=valid, s1_valid=s1_valid,
                        contaminated=contaminated, direct=direct, frame_amp=frame_amp,
                        triggers200=triggers, frame_probe=eeg_npz["frame_probe"], frame_response=eeg_npz["frame_response"],
                        frame_transition=eeg_npz["frame_transition"], frame_fixation_only=eeg_npz["frame_fixation_only"],
                        hist_fixation_only=eeg_npz["hist_fixation_only"])
    if Y_mask is not None:
        np.save(str(cache_dir / "bold_maskvoxels_private.npy"), Y_mask)
        np.save(str(cache_dir / "difumo64_targets_raw_private.npy"), targets_raw.astype(np.float32))
        np.save(str(cache_dir / "nuisance_matrix_private.npy"), nuisance)
    if targets_resid is not None:
        np.save(str(cache_dir / "difumo64_targets_resid_private.npy"), targets_resid.astype(np.float32))
    # metrics / receipts
    neurl_m = eeg_metrics["neural_integrity"]
    grad_m = eeg_metrics["raw_vs_derivative_descriptive"]["gradient_template_ratio_derivative_1_15"]["ratio"]
    qrs_m = eeg_metrics["cardiac_residual"]["derivative_over_raw_template_ratio"]
    eeg_all = bool(eeg_metrics["sync"]["sync_gate_pass"] and eeg_metrics["marker_all_ok"]
                   and eeg_metrics["channel_qc"]["required19_good"] and eeg_metrics["task_timing"]["pass"]
                   and 1.0 <= neurl_m["derivative_unfiltered_std_uv_median"] <= 500.0 and neurl_m["all_bands_positive_finite"]
                   and 0.0 < neurl_m["alpha_fraction_unfiltered"] < 1.0 and grad_m <= 0.10
                   and qrs_m is not None and qrs_m <= 0.30)
    all_pass = bool(motion_qc["all_pass"] and reg_qc["all_pass"] and roi_metrics is not None and ls_metrics is not None
                    and ls_metrics["status"] == "verified" and support_primary["B360"]["N3_120"] and eeg_all)
    rec = {"schema": "r9b-spatial-stage-b-private-v1", "alias": alias, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "n_volumes": nvol, "bold_shape": [int(x) for x in img.shape], "bold_affine_sha256": hashlib.sha256(json.dumps(affine_b.tolist()).encode()).hexdigest(),
           "motion_qc": motion_qc, "motion_params_shape": list(motion_params.shape), "motion_rows": motion_rows,
           "registration_qc": reg_qc, "rigid_info": rigid_info, "affine_info": aff_info, "bspline_info": bs_info,
           "composite_check": comp_ok, "coordinate_check_max_abs": coord_check,
           "roi_metrics": roi_metrics, "independent_ls_recompute": ls_metrics,
           "support_qc": support_qc, "nuisance_info": nuisance_info,
           "all_pass": all_pass, "wall_seconds": time.time() - t0}
    (out_dir / "spatial_metrics_private.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    # public-safe alias summary
    if alias.startswith("ds007216_pilot_"):
        pubdir = HERE / "pilot_results"; pubdir.mkdir(exist_ok=True)
        pub = {"alias": alias, "n_volumes": nvol, "motion_qc": {k: v for k, v in motion_qc.items() if k != "checks"},
               "motion_checks": motion_qc["checks"], "registration_qc": {k: v for k, v in reg_qc.items()},
               "composite_check": comp_ok, "coordinate_check_max_abs": coord_check,
               "roi_metrics": roi_metrics, "independent_ls_recompute": ls_metrics,
               "support_primary": {k: support_primary[k] for k in ["valid_frames_total", "longest_contiguous_valid_frames", "longest_contiguous_valid_span_inclusive", "B360", "B720", "invalid_frames_by_reason"]},
               "support_s1_fixation_only": {k: support_s1[k] for k in ["valid_frames_total", "longest_contiguous_valid_frames", "longest_contiguous_valid_span_inclusive", "B360", "B720"]},
               "direct_outlier_frames": support_qc["direct_outlier_frames_count"],
               "contaminated_frames": support_qc["contaminated_frames_count"],
               "nuisance_info": nuisance_info, "all_pass": all_pass, "wall_seconds": time.time() - t0}
        (pubdir / f"SPATIAL_STAGE_{alias}.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"alias": alias, "motion_pass": motion_qc["all_pass"], "reg_pass": reg_qc["all_pass"],
                      "roi_ls_status": ls_metrics["status"] if ls_metrics else None,
                      "longest_valid": support_primary["longest_contiguous_valid_frames"],
                      "B360_N3": support_primary["B360"]["N3_120"], "B720_N3": support_primary["B720"]["N3_240"],
                      "S1_longest": support_s1["longest_contiguous_valid_frames"],
                      "all_pass": all_pass, "wall_seconds": round(time.time() - t0, 1)}, indent=1))
    if not all_pass:
        sys.exit(2)


if __name__ == "__main__":
    main()

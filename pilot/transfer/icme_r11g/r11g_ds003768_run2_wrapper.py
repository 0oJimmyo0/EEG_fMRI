#!/usr/bin/env python3
"""ICME-R11G ds003768 resting run-2 SSP2+ICA-only wrapper.

Modes:
  --mode verify  : Verify exact SSP2+ICA wrapper equivalence on existing R11F
                   exposed alias ds003768_run2_02 before acquiring remaining 24.
  --mode eeg     : Run frozen R11F SSP2+ICA on one continuation alias
                   (OBS3+ICA remains disqualified and is NOT run).
  --mode spatial : Run exact R11F spatial core (SimpleITK 2.5.7 motion/reg,
                   DiFuMo-64 LS, resting motion24+trend3 rank27) for an alias
                   passing SSP2+ICA signal integrity & >=B180 support.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import nibabel as nib  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from r11g_common import PRIV, PRIV_R11F, check_freeze, longest_true_span, support_budget_flags, utc  # noqa: E402

R11F_DIR = HERE.parent / "icme_r11f"
R8_DIR = HERE.parent / "icme_r8"
ATLAS = WT.parent / "runs/p4-external-validation/assets/difumo/difumo_atlases/64/2mm/maps.nii.gz"
FIXED = WT.parent / "runs/icme-r8-internal/outputs/registration/ds002739/fixed_mni152_2009c_sym_t1_2mm_difumo_grid.nii.gz"


def run_eeg(alias: str, stage: str, pdir: pathlib.Path, outdir: pathlib.Path, r11f_cfg: dict, save_pub: bool = True):
    sys.path.insert(0, str(R11F_DIR))
    from r11f_eeg_lib import process_run  # noqa: E402
    t0 = time.time()
    raw_eeg = next(pdir.rglob("*_task-rest_run-2_eeg.eeg"))
    vhdr = next(pdir.rglob("*_task-rest_run-2_eeg.vhdr"))
    vmrk = next(pdir.rglob("*_task-rest_run-2_eeg.vmrk"))
    bold = next(pdir.rglob("*_task-rest_run-2_bold.nii.gz"))
    bold_json = next(pdir.rglob("*_task-rest_run-2_bold.json"))
    img = nib.load(str(bold))
    nvol = int(img.shape[3])
    tr = float(json.loads(bold_json.read_text()).get("RepetitionTime"))
    if list(img.shape[:3]) != [80, 80, 35] or tr != 2.1:
        raise RuntimeError(f"unexpected BOLD header {img.shape} TR={tr}")
    res = process_run(raw_eeg, vhdr, vmrk, nvol, "ssp2", r11f_cfg)
    metrics = res.get("metrics", {})
    if "arm" not in metrics:
        metrics = {
            "schema": "icme-r11g-ds003768-eeg-private-v1", "arm": "ssp2",
            "failure_stage": res.get("failure_stage", "pre_sync"),
            "gates": res.get("gates", {"sync": False}),
            "support": {"longest_contiguous_valid_frames": 0, **support_budget_flags(0)},
            "all_eeg_pass": False,
        }
    gates = metrics.get("gates", {})
    sig_gates = ["sync", "timing_resample", "qrs", "gradient", "bcg", "channel_neural", "lowpass"]
    sig_fail = [g for g in sig_gates if not bool(gates.get(g, False))]
    sig_pass = len(sig_fail) == 0
    longest = int(metrics.get("support", {}).get("longest_contiguous_valid_frames", 0))
    bflags = support_budget_flags(longest)
    if not sig_pass:
        fcls = "SIGNAL_INTEGRITY_FAILURE"
    elif not bflags["B180"]["N3_60"]:
        fcls = "SUPPORT_ONLY_BELOW_B180"
    elif not bflags["B270"]["N3_90"]:
        fcls = "PASS_B180_ONLY"
    elif not bflags["B360"]["N3_120"]:
        fcls = "PASS_B180_B270_ONLY"
    else:
        fcls = "PASS_B180_B270_B360"
    metrics.update({
        "alias": alias, "stage": stage, "created_utc": utc(),
        "wall_seconds": round(time.time() - t0, 2), "bold_nvol": nvol, "bold_tr_s": tr,
        "signal_integrity_pass": sig_pass, "signal_integrity_failures": sig_fail,
        "budget_support_flags": bflags, "failure_class": fcls,
    })
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "metrics_private.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
    if "arrays" in res and sig_pass and bflags["B180"]["N3_60"]:
        np.savez_compressed(str(outdir / "eeg_processed_private.npz"), **res["arrays"])
    pub = {
        "schema": "icme-r11g-ds003768-eeg-public-v1", "alias": alias, "arm": "ssp2",
        "created_utc": metrics["created_utc"], "bold_nvol": nvol, "bold_tr_s": tr,
        "signal_integrity_pass": sig_pass, "signal_integrity_failures": sig_fail,
        "failure_class": fcls, "gates": gates,
        "bcg": {k: metrics.get("bcg", {}).get(k) for k in ["matched_domain_template_residual_ratio", "inps_harmonic_power_ratio", "matched_domain_pass", "inps_pass"]},
        "gradient": metrics.get("gradient"),
        "channel_qc_standard19": {k: metrics.get("channel_qc_standard19", {}).get(k) for k in ["required19_good", "neural_gate_pass", "bad_channels"]},
        "longest_contiguous_valid_frames": longest,
        "budget_support_flags": bflags, "wall_seconds": metrics["wall_seconds"],
    }
    if save_pub:
        pubdir = HERE / "results/ds003768"
        pubdir.mkdir(parents=True, exist_ok=True)
        (pubdir / f"EEG_{alias}.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    return metrics, pub


def pearson_subsample(a, b):
    a = np.asarray(a)[::2, ::2, ::2].ravel().astype(np.float64)
    b = np.asarray(b)[::2, ::2, ::2].ravel().astype(np.float64)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def run_spatial(alias: str, pdir: pathlib.Path, fm_root: pathlib.Path, participant: str, r11f_cfg: dict):
    import SimpleITK as sitk  # noqa: E402
    import nilearn  # noqa: E402
    from scipy.ndimage import map_coordinates  # noqa: E402
    from nilearn.maskers import NiftiMapsMasker  # noqa: E402
    sys.path.insert(0, str(R8_DIR))
    import r8_registration_common as rc  # noqa: E402

    t0 = time.time()
    eeg_dir = PRIV / "outputs/eeg_ds003768" / alias / "ssp2"
    eeg_m = json.loads((eeg_dir / "metrics_private.json").read_text())
    if not (eeg_m.get("signal_integrity_pass") and eeg_m.get("budget_support_flags", {}).get("B180", {}).get("N3_60")):
        raise SystemExit(f"REFUSING spatial stage for {alias}: did not pass SSP2+ICA signal integrity + B180")
    bold_p = next(pdir.rglob("*_task-rest_run-2_bold.nii.gz"))
    bold_j = next(pdir.rglob("*_task-rest_run-2_bold.json"))
    t1_p = next(pdir.rglob("*_T1w.nii.gz"))
    t1_j = next(pdir.rglob("*_T1w.json"))
    xx = int(participant.split("-")[1])
    fm_dir = fm_root / "sourcedata/fMRI_field_map" / f"Sub-{xx:02d}" / "anat"
    fm_p = next(fm_dir.glob("*_fieldmap.nii"))
    fm_j = next(fm_dir.glob("*_fieldmap.json"))

    sp = r11f_cfg["spatial"]
    TR = 2.1
    START = int(sp["analyzed_bold_start_zero_based"])
    NVOL = int(sp["n_analyzed_frames"])
    img = nib.load(str(bold_p))
    full_data = np.asanyarray(img.dataobj, dtype=np.float32)
    if list(full_data.shape[:3]) != [80, 80, 35] or int(full_data.shape[3]) != 286:
        raise RuntimeError(f"BOLD shape mismatch {full_data.shape}")
    bj = json.loads(bold_j.read_text())
    if float(bj.get("RepetitionTime")) != TR or len(bj.get("SliceTiming", [])) != 35:
        raise RuntimeError("BOLD JSON TR/slice-timing mismatch")
    data = np.ascontiguousarray(full_data[..., START:START + NVOL])
    del full_data
    affine_b = np.asarray(img.affine, dtype=np.float64)

    t1_img = nib.load(str(t1_p)); t1_arr = np.asanyarray(t1_img.dataobj, dtype=np.float32)
    fm_img = nib.load(str(fm_p)); fm_arr = np.asanyarray(fm_img.dataobj, dtype=np.float32)
    fmj = json.loads(fm_j.read_text()); t1j = json.loads(t1_j.read_text())
    anatomy = {
        "t1_shape": [int(x) for x in t1_img.shape], "t1_finite": bool(np.isfinite(t1_arr).all()),
        "fieldmap_shape": [int(x) for x in fm_img.shape], "fieldmap_finite": bool(np.isfinite(fm_arr).all()),
        "fieldmap_echo_number": fmj.get("EchoNumber"),
        "sdc_status": "not applied: EchoNumber 2 only without Units/phase-pair",
        "slice_timing_status": "not interpolated: direct R8/R9B/R11F path preserves volume timing",
    }

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    ref_arr = np.ascontiguousarray(data[:, :, :, 0]); ref_sitk = rc.sitk_volume_from_nib(ref_arr, affine_b)
    mean_sum = ref_arr.astype(np.float64); motion_params = np.zeros((NVOL, 6), dtype=np.float64)
    motion_R = np.zeros((NVOL, 3, 3), dtype=np.float64); motion_R[0] = np.eye(3)
    motion_tv = np.zeros((NVOL, 3), dtype=np.float64); motion_cv = np.zeros((NVOL, 3), dtype=np.float64)
    finite_all = True; max_rot = 0.0; max_trans = 0.0; improved = 0; tm = time.time()
    mp = sp["motion_correction"]
    for t in range(1, NVOL):
        vol = np.ascontiguousarray(data[:, :, :, t]); moving = rc.sitk_volume_from_nib(vol, affine_b)
        tr, _ = rc.rigid_register(
            ref_sitk, moving, seed=int(mp["seed"]), sampling=float(mp["sampling_percentage"]),
            shrink=tuple(mp["shrink_factors"]), smooth=tuple(mp["smoothing_sigmas"]),
            lr=float(mp["learning_rate"]), min_step=float(mp["min_step"]), iters=int(mp["iterations"]),
            metric=mp["metric"], moments=False,
        )
        params = np.asarray(tr.GetParameters(), dtype=np.float64); motion_params[t, :] = params[:6]
        A = np.array(tr.GetMatrix(), dtype=float).reshape(3, 3); motion_R[t] = A
        motion_tv[t] = np.asarray(tr.GetTranslation(), dtype=np.float64)
        fp = np.asarray(tr.GetFixedParameters(), dtype=np.float64); motion_cv[t] = fp[:3] if fp.size >= 3 else 0.0
        U, _, Vt = np.linalg.svd(A); Rpol = U @ Vt
        ang = float(np.degrees(np.arccos(np.clip((np.trace(Rpol) - 1) / 2, -1, 1))))
        trans = float(np.linalg.norm(params[3:6]))
        out = sitk.Resample(moving, ref_sitk, tr, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        oa = sitk.GetArrayFromImage(out).transpose(2, 1, 0)
        finite_all &= bool(np.isfinite(oa).all()); mean_sum += oa.astype(np.float64)
        cr = pearson_subsample(ref_arr, vol); ca = pearson_subsample(ref_arr, oa)
        if ca >= cr - 0.02: improved += 1
        max_rot = max(max_rot, ang); max_trans = max(max_trans, trans)
    frac_ok = float(improved / max(1, NVOL - 1))
    mean = (mean_sum / float(NVOL)).astype(np.float32); del mean_sum
    mq = sp["motion_qc"]
    motion_qc = {
        "n_volumes": int(NVOL), "max_rotation_deg": max_rot, "max_translation_mm": max_trans,
        "fraction_volumes_corr_not_degraded_gt_0.02": frac_ok, "finite": bool(finite_all),
        "checks": {
            "all_transforms_finite": bool(finite_all),
            "max_rotation_lt_10deg": bool(max_rot < float(mq["max_rotation_deg"])),
            "max_translation_lt_10mm": bool(max_trans < float(mq["max_translation_mm"])),
            "at_least_95pct_no_degradation": bool(frac_ok >= float(mq["fraction_not_degraded_corr_gt_0.02_min"])),
        },
    }
    motion_qc["all_pass"] = bool(all(motion_qc["checks"].values()))

    mean_sitk = rc.sitk_volume_from_nib(mean, affine_b)
    fixed = sitk.Cast(sitk.ReadImage(str(FIXED)), sitk.sitkFloat32); fixed_arr = sitk.GetArrayFromImage(fixed)
    atlas_img = nib.load(str(ATLAS)); atlas_data = atlas_img.get_fdata(dtype=np.float32)
    crop = rc.difumo_crop(ATLAS); fixed_crop = rc.geom_from_nib(crop["shape"], crop["affine"])
    mask_img = nib.Nifti1Image(crop["mask"].astype(np.uint8), crop["affine"])
    masker = NiftiMapsMasker(maps_img=crop["maps_img"], mask_img=mask_img, allow_overlap=True,
                             standardize=False, standardize_confounds=True, detrend=False,
                             high_variance_confounds=False, resampling_target="data", verbose=0)
    masker.fit()
    rp = sp["registration"]
    rigid, _ = rc.rigid_register(fixed, mean_sitk, seed=int(rp["seed"]), sampling=float(rp["sampling"]),
                                 shrink=tuple(rp["rigid_shrink"]), smooth=tuple(rp["rigid_smooth"]), lr=float(rp["rigid_lr"]),
                                 iters=int(rp["rigid_iters"]), metric="mi", moments=True)
    aff, _ = rc.affine_register(fixed, mean_sitk, rigid, seed=int(rp["seed"]), sampling=float(rp["sampling"]),
                                shrink=tuple(rp["affine_shrink"]), smooth=tuple(rp["affine_smooth"]), lr=float(rp["affine_lr"]),
                                iters=int(rp["affine_iters"]), metric="mi")
    mean_aff = sitk.Resample(mean_sitk, fixed, aff, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    bs, bs_info = rc.bspline_register(fixed, mean_aff, seed=int(rp["seed"]), sampling=float(rp["sampling"]),
                                      domain_spacing_mm=float(rp["bspline_domain_spacing_mm"]), shrink=tuple(rp["bspline_shrink"]),
                                      smooth=tuple(rp["bspline_smooth"]), max_iters=int(rp["bspline_max_iters"]))
    final_mean = sitk.Resample(mean_aff, fixed, bs, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    final_arr = sitk.GetArrayFromImage(final_mean); ident = sitk.Transform(3, sitk.sitkIdentity)
    pre_arr = sitk.GetArrayFromImage(sitk.Resample(mean_sitk, fixed, ident, sitk.sitkLinear, 0.0, sitk.sitkFloat32))
    nmi_pre = rc.normalized_mi(fixed_arr, pre_arr); nmi_aff = rc.normalized_mi(fixed_arr, sitk.GetArrayFromImage(mean_aff))
    nmi_final = rc.normalized_mi(fixed_arr, final_arr); dice = rc.dice(rc.otsu_mask(fixed_arr), rc.otsu_mask(final_arr))
    plaus = rc.transform_plausibility(aff, fixed, bs)
    reg_checks = {
        "nmi_final_gt_pre": bool(nmi_final > nmi_pre),
        "nmi_final_ge_affine_minus_1e-4": bool(nmi_final >= nmi_aff - 1e-4),
        "brain_mask_dice_ge_0.35": bool(dice >= 0.35),
        "affine_det_in_0.25_4": bool(0.25 <= plaus["affine_determinant"] <= 4.0),
        "affine_rotation_lt_45deg": bool(plaus["affine_rotation_deg"] < 45.0),
        "affine_translation_lt_100mm": bool(plaus["affine_translation_mm"] < 100.0),
        "bspline_max_disp_le_20mm": bool(plaus["bspline_max_displacement_mm"] <= 20.0),
        "bspline_jacobian_min_gt_0.1": bool(plaus["bspline_jacobian_det_min"] > 0.1),
    }
    final_mask = rc.otsu_mask(final_arr.transpose(2, 1, 0)).astype(bool); covs = []
    for j in range(64):
        w = atlas_data[..., j]; pos = w > 1e-6; denom = float(w[pos].sum())
        covs.append(float(w[pos & final_mask].sum() / denom) if denom > 0 else 0.0)
    cov_ok = {
        "every_map_ge1_valid_voxel": bool(all(int(np.sum((atlas_data[..., j] > 1e-6) & final_mask)) >= 1 for j in range(64))),
        "median_positive_weight_coverage": float(np.median(covs)),
        "min_coverage": float(np.min(covs)),
        "median_ge_0.5": bool(np.median(covs) >= 0.50),
    }
    reg_qc = {"nmi_pre_identity": nmi_pre, "nmi_affine": nmi_aff, "nmi_final": nmi_final, "brain_mask_dice": dice,
              "checks": reg_checks, "plausibility": plaus, "atlas_coverage": cov_ok}
    reg_qc["all_pass"] = bool(all(reg_checks.values()) and cov_ok["every_map_ge1_valid_voxel"] and cov_ok["median_ge_0.5"])

    roi_metrics = None; ls_metrics = None; Y_mask = None; targets_raw = None; comp_ok = False
    if motion_qc["all_pass"] and reg_qc["all_pass"]:
        comp = sitk.CompositeTransform(3); comp.AddTransform(aff); comp.AddTransform(bs); comp_ok = True
        for pt in [(0.0, 0.0, 0.0), (10.0, -20.0, 30.0), (-40.0, 15.0, 5.0)]:
            a = np.array(comp.TransformPoint(pt)); b = np.array(aff.TransformPoint(bs.TransformPoint(pt)))
            comp_ok &= bool(np.allclose(a, b, atol=1e-5))
        if not comp_ok:
            raise RuntimeError("composite order verification failed")
        x0, x1 = crop["bbox"][0]; y0, y1 = crop["bbox"][1]; z0, z1 = crop["bbox"][2]
        df = sitk.TransformToDisplacementField(comp, sitk.sitkVectorFloat64, fixed.GetSize(), fixed.GetOrigin(), fixed.GetSpacing(), fixed.GetDirection())
        disp = sitk.GetArrayFromImage(df)[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1, :].transpose(2, 1, 0, 3)
        ii, jj, kk = np.where(crop["mask"]); n_mask = len(ii); Aff = np.asarray(crop["affine"], dtype=np.float64); S = np.array([-1.0, -1.0, 1.0])
        idx3 = np.stack([ii, jj, kk]).astype(np.float64); ras = Aff[:3, :3] @ idx3 + Aff[:3, 3][:, None]; lps = S[:, None] * ras
        mov_lps = lps + disp[ii, jj, kk, :].T; mov_ras = S[:, None] * mov_lps; invA = np.linalg.inv(affine_b)
        coords = invA[:3, :3] @ mov_ras + invA[:3, 3][:, None]; nx, ny, nz = img.shape[:3]
        inb = ((coords[0] >= 0) & (coords[0] <= nx - 1) & (coords[1] >= 0) & (coords[1] <= ny - 1) & (coords[2] >= 0) & (coords[2] <= nz - 1))
        vol0 = np.ascontiguousarray(data[:, :, :, 0].transpose(2, 1, 0).astype(np.float32))
        vs0 = sitk.GetImageFromArray(vol0); vs0.CopyInformation(rc.geom_from_nib(img.shape[:3], img.affine))
        res_sitk = sitk.GetArrayFromImage(sitk.Resample(vs0, fixed_crop, comp, sitk.sitkLinear, 0.0, sitk.sitkFloat32)).transpose(2, 1, 0)
        vals0 = map_coordinates(data[:, :, :, 0], coords, order=1, mode="constant", cval=0.0)
        coord_check = float(np.max(np.abs(vals0[inb] - res_sitk[ii[inb], jj[inb], kk[inb]]))) if inb.any() else 0.0
        if not (coord_check < 1e-3):
            raise RuntimeError(f"coordinate resample mismatch {coord_check}")
        Y_mask = np.empty((n_mask, NVOL), dtype=np.float32)
        for t in range(NVOL):
            if t == 0:
                ct = coords
            else:
                moved_lps = motion_R[t] @ (mov_lps - motion_cv[t][:, None]) + motion_cv[t][:, None] + motion_tv[t][:, None]
                ct = invA[:3, :3] @ (S[:, None] * moved_lps) + invA[:3, 3][:, None]
            vals_t = map_coordinates(data[:, :, :, t], ct, order=1, mode="constant", cval=0.0); vals_t[~inb] = 0.0
            Y_mask[:, t] = vals_t.astype(np.float32)
        crop4d = np.zeros(crop["shape"] + (NVOL,), dtype=np.float32); crop4d[crop["mask"]] = Y_mask
        targets_raw = np.asarray(masker.transform(nib.Nifti1Image(crop4d, crop["affine"])), dtype=np.float64); del crop4d
        Md = crop["data"][crop["mask"]].reshape(-1, 64).astype(np.float64); Xls = (np.linalg.pinv(Md) @ Y_mask.astype(np.float64)).T
        max_abs = float(np.max(np.abs(Xls - targets_raw))); rel = float(np.linalg.norm(Xls - targets_raw) / max(1e-12, np.linalg.norm(Xls)))
        abs_tol = 1e-3 * max(1.0, float(np.max(np.abs(targets_raw))))
        ls_metrics = {"status": "verified" if (max_abs <= abs_tol and rel <= 1e-4) else "mismatch",
                      "max_abs_diff": max_abs, "relative_frobenius_diff": rel, "union_mask_voxels": int(n_mask)}
        stdf = np.std(targets_raw, axis=0)
        roi_metrics = {"shape": [int(NVOL), 64], "finite": bool(np.isfinite(targets_raw).all()),
                       "zero_variance_rois": int(np.sum(stdf == 0)),
                       "coordinate_equivalence_max_abs_inbounds": coord_check}

    nuisance = None; nuisance_info = None; targets_resid = None
    if targets_raw is not None:
        cols = []
        mp_c = motion_params.copy(); dmp = np.vstack([np.zeros((1, 6)), np.diff(mp_c, axis=0)])
        for arr in [mp_c, dmp, mp_c ** 2, dmp ** 2]:
            for j in range(6):
                cols.append(np.asarray(arr[:, j], dtype=np.float64))
        tt = np.linspace(-1.0, 1.0, NVOL); cols.extend([np.ones(NVOL), tt, tt ** 2])
        nuisance = np.column_stack(cols)
        beta, _, rank, _ = np.linalg.lstsq(nuisance, targets_raw, rcond=None)
        targets_resid = targets_raw - nuisance @ beta
        closure = float(np.max(np.abs(targets_resid - (targets_raw - nuisance @ beta))))
        nuisance_info = {"columns": int(nuisance.shape[1]), "n_frames": int(NVOL), "rank": int(rank),
                         "residual_finite": bool(np.isfinite(targets_resid).all()), "closure_max_abs": closure}

    nuis_pass = bool(nuisance_info is not None and nuisance_info["residual_finite"] and nuisance_info["rank"] >= 20 and nuisance_info["closure_max_abs"] <= 1e-6)
    roi_pass = bool(roi_metrics is not None and roi_metrics["finite"] and roi_metrics["zero_variance_rois"] == 0 and ls_metrics is not None and ls_metrics["status"] == "verified")
    spatial_core_pass = bool(motion_qc["all_pass"] and reg_qc["all_pass"] and roi_pass and nuis_pass)

    longest = int(eeg_m["support"]["longest_contiguous_valid_frames"])
    bflags = support_budget_flags(longest)
    elig = {b: bool(spatial_core_pass and eeg_m["signal_integrity_pass"] and bflags[b][f"N3_{n3}"])
            for b, n3 in [("B180", 60), ("B270", 90), ("B360", 120)]}

    cache = PRIV / "analysis_ready/ds003768" / alias
    cache.mkdir(parents=True, exist_ok=True)
    npz = np.load(str(eeg_dir / "eeg_processed_private.npz"))
    np.save(str(cache / "eeg19ch_200uv_ssp2_private.npy"), npz["clean19_200_uv"].astype(np.float32))
    np.save(str(cache / "eeg15_19ch_ssp2_private.npy"), npz["eeg15_19_uv"].astype(np.float32))
    np.save(str(cache / "valid_mask_ssp2_private.npy"), npz["valid_mask"].astype(bool))
    if Y_mask is not None:
        np.save(str(cache / "difumo64_targets_raw_private.npy"), targets_raw.astype(np.float32))
        np.save(str(cache / "difumo64_targets_resid_private.npy"), targets_resid.astype(np.float32))
        np.save(str(cache / "nuisance_matrix_private.npy"), nuisance)
    np.save(str(cache / "motion_params_private.npy"), motion_params)

    out_dir = PRIV / "outputs/spatial_ds003768" / alias
    out_dir.mkdir(parents=True, exist_ok=True)
    pub = {
        "schema": "icme-r11g-ds003768-spatial-public-v1", "alias": alias, "arm": "ssp2",
        "created_utc": utc(), "anatomy_checks": anatomy,
        "motion_pass": motion_qc["all_pass"], "registration_pass": reg_qc["all_pass"],
        "nmi_final": reg_qc["nmi_final"], "brain_mask_dice": reg_qc["brain_mask_dice"],
        "roi_pass": roi_pass, "nuisance_pass": nuis_pass, "nuisance_rank": nuisance_info["rank"] if nuisance_info else None,
        "spatial_core_pass": spatial_core_pass,
        "longest_contiguous_valid_frames": longest,
        "budget_support_flags": bflags,
        "eligible_by_budget": elig,
        "wall_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "spatial_metrics_private.json").write_text(json.dumps(pub, indent=2, default=str) + "\n")
    pubdir = HERE / "results/ds003768"
    pubdir.mkdir(parents=True, exist_ok=True)
    (pubdir / f"SPATIAL_{alias}.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"alias": alias, "spatial_core": spatial_core_pass, "longest": longest, "elig": elig, "wall_s": pub["wall_seconds"]}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["verify", "eeg", "spatial"])
    ap.add_argument("--alias", default="ds003768_run2_02")
    args = ap.parse_args()
    check_freeze()
    r11f_cfg = json.loads((R11F_DIR / "R11F_FROZEN_CONFIG.json").read_text())
    order = json.loads((PRIV_R11F / "outputs/r11f_order_private.json").read_text())

    if args.mode == "verify":
        alias = args.alias
        assert alias in order["stage_aliases"]["task2_screen"], "verify mode requires existing R11F screen alias"
        participant = order["alias_to_participant"][alias]
        pdir = PRIV_R11F / "payload/task2_screen" / participant
        outdir = PRIV / "outputs/eeg_ds003768/verify_wrapper" / alias
        met, _ = run_eeg(alias, "verify_wrapper", pdir, outdir, r11f_cfg, save_pub=False)
        ref = json.loads((PRIV_R11F / "outputs/eeg" / alias / "ssp2/metrics_private.json").read_text())
        eq = {
            "alias": alias,
            "all_eeg_pass_eq": met.get("all_eeg_pass") == ref.get("all_eeg_pass"),
            "gates_eq": met.get("gates") == ref.get("gates"),
            "bcg_ratio_diff": abs(met["bcg"]["matched_domain_template_residual_ratio"] - ref["bcg"]["matched_domain_template_residual_ratio"]),
            "inps_diff": abs(met["bcg"]["inps_harmonic_power_ratio"] - ref["bcg"]["inps_harmonic_power_ratio"]),
            "longest_valid_eq": met["support"]["longest_contiguous_valid_frames"] == ref["support"]["longest_contiguous_valid_frames"],
            "valid_total_eq": met["support"]["valid_frames_total"] == ref["support"]["valid_frames_total"],
        }
        eq["all_pass"] = (
            eq["all_eeg_pass_eq"] and eq["gates_eq"] and eq["bcg_ratio_diff"] <= 1e-12
            and eq["inps_diff"] <= 1e-12 and eq["longest_valid_eq"] and eq["valid_total_eq"]
        )
        receipt = {"schema": "icme-r11g-ds003768-wrapper-equiv-v1", "created_utc": utc(), "equivalence": eq}
        (HERE / "R11G_DS003768_WRAPPER_EQUIV_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt, indent=2))
        if not eq["all_pass"]:
            raise SystemExit(1)
        return

    alias = args.alias
    if alias not in order["stage_aliases"]["task3_continuation"]:
        raise SystemExit(f"alias {alias} not in R11F frozen remaining 24 continuation aliases")
    participant = order["alias_to_participant"][alias]
    fm_root = PRIV / "payload/ds003768/task3_continuation"
    pdir = fm_root / participant
    if args.mode == "eeg":
        outdir = PRIV / "outputs/eeg_ds003768" / alias / "ssp2"
        _, pub = run_eeg(alias, "task3_continuation", pdir, outdir, r11f_cfg, save_pub=True)
        print(json.dumps({"alias": alias, "sig_pass": pub["signal_integrity_pass"], "fcls": pub["failure_class"],
                          "bcg_r": pub["bcg"]["matched_domain_template_residual_ratio"],
                          "inps": pub["bcg"]["inps_harmonic_power_ratio"],
                          "longest": pub["longest_contiguous_valid_frames"], "wall_s": pub["wall_seconds"]}))
    else:
        run_spatial(alias, pdir, fm_root, participant, r11f_cfg)


if __name__ == "__main__":
    main()

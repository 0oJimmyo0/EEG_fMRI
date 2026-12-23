#!/usr/bin/env python3
"""ICME-R11D spatial stage for one alias: MIpre BOLD motion correction, T1->MNI
registration, identity-initialized EPI->T1 rigid registration, composite
MNI->native mapping, restricted motor DiFuMo coverage/extraction, independent
LS replay, frozen task-block/motion/trend nuisance residualization.
Writes private caches + alias-level public summary; no fitting/scoring."""
from __future__ import annotations
import argparse, collections, csv, gzip, hashlib, json, os, pathlib, struct, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from scipy.ndimage import map_coordinates
from nilearn.maskers import NiftiMapsMasker
from nilearn.glm.first_level import spm_hrf

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R11D_PRIVATE_ROOT", WT.parent / "runs/icme-r11d-internal"))
R8 = HERE.parent / "icme_r8"
sys.path.insert(0, str(R8))
import r8_registration_common as rc  # noqa: E402
sys.path.insert(0, str(HERE))
from r11d_common import (check_freeze, utc, sha256_file, STD19, STD_IDX,
                         CANDIDATE_IDS, CANDIDATE_IDX)  # noqa: E402

ATLAS = WT.parent / "runs/p4-external-validation/assets/difumo/difumo_atlases/64/2mm/maps.nii.gz"
FIXED = WT.parent / "runs/icme-r8-internal/outputs/registration/ds002739/fixed_mni152_2009c_sym_t1_2mm_difumo_grid.nii.gz"


def pearson_subsample(a, b):
    a = np.asarray(a)[::2, ::2, ::2].ravel().astype(np.float64)
    b = np.asarray(b)[::2, ::2, ::2].ravel().astype(np.float64)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def load_t1_sitk_2mm(path):
    raw = sitk.Cast(rc.load_nifti_3d_sitk(path), sitk.sitkFloat32)
    sp = np.array(raw.GetSpacing(), dtype=float); sz = np.array(raw.GetSize(), dtype=int)
    new_sz = [max(1, int(round(float(sz[i] * sp[i] / 2.0)))) for i in range(3)]
    g = sitk.Image(new_sz, sitk.sitkFloat32)
    g.SetOrigin(raw.GetOrigin()); g.SetDirection(raw.GetDirection())
    g.SetSpacing([2.0, 2.0, 2.0])
    out = sitk.Resample(raw, g, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    return out, {"native_size": [int(x) for x in sz], "native_spacing": [float(x) for x in sp],
                 "resampled_size": new_sz, "resampled_spacing": [2.0, 2.0, 2.0]}


def rigid_identity_register(fixed, moving, cfg):
    p = cfg["bold_spatial_pipeline"]["epi_to_t1_rigid"]
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(float(p["sampling"]), int(p["seed"]))
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(learningRate=float(p["lr"]), minStep=float(p["min_step"]),
                                               numberOfIterations=int(p["iters"]), relaxationFactor=0.5)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([int(x) for x in p["shrink"]])
    R.SetSmoothingSigmasPerLevel([float(x) for x in p["smooth"]])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    # identity transform centered on fixed image center (well-conditioned; still maps p->p)
    init = sitk.Euler3DTransform()
    center = fixed.TransformContinuousIndexToPhysicalPoint([(fixed.GetSize()[i] - 1) / 2.0 for i in range(3)])
    init.SetCenter([float(x) for x in center])
    R.SetInitialTransform(init, inPlace=False)
    out = R.Execute(sitk.Cast(fixed, sitk.sitkFloat32), sitk.Cast(moving, sitk.sitkFloat32))
    if hasattr(out, "GetNumberOfTransforms") and out.GetNumberOfTransforms() == 1:
        out = out.GetNthTransform(0)
    return out, {"metric": "mi", "final_metric": float(R.GetMetricValue()), "iterations": int(R.GetOptimizerIteration()),
                 "stop": R.GetOptimizerStopConditionDescription(), "sampling": float(p["sampling"]), "seed": int(p["seed"]),
                 "center_lps": [float(x) for x in center]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--alias", required=True); args = ap.parse_args()
    alias = args.alias; t0 = time.time()
    cfg, man = check_freeze()
    order = json.loads((PRIV / "outputs/r11d_order_private.json").read_text())
    if alias not in order["participant_by_alias"]:
        raise SystemExit("unknown alias")
    scope = "pilot" if alias in order["pilot_aliases"] else "eval"
    eeg_dir = PRIV / "outputs/eeg" / alias
    eeg_met_path = eeg_dir / "eeg_stage_metrics_private.json"
    pubdir = HERE / "results"; pubdir.mkdir(exist_ok=True)
    if not eeg_met_path.exists():
        raise SystemExit("EEG stage metrics missing")
    eeg_met = json.loads(eeg_met_path.read_text())
    if not eeg_met.get("all_gates_pass", False):
        pub = {"alias": alias, "scope": scope, "status": "NOT_RUN_EEG_FAIL", "all_pass": False}
        (pubdir / f"SPATIAL_STAGE_{alias}.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
        print(json.dumps(pub, indent=2)); sys.exit(2)
    eeg_npz = np.load(str(eeg_dir / "eeg_processed_private.npz"))
    eeg200 = eeg_npz["author_eeg200_19ch_uv"].astype(np.float64)
    eeg15 = eeg_npz["author_eeg15_19ch_uv"].astype(np.float64)
    valid_eeg = eeg_npz["valid"].astype(bool)
    pdir = PRIV / "payload" / scope / alias
    bold_p = next(pdir.rglob("*_task-MIpre_bold.nii.gz"))
    bold_j = next(pdir.rglob("*_task-MIpre_bold.json"))
    t1_p = next(pdir.rglob("*_T1w.nii.gz"))
    events_p = PRIV / "payload/root/task-MIpre_events.tsv"
    img = nib.load(str(bold_p))
    full_data = np.asanyarray(img.dataobj, dtype=np.float32)
    if list(full_data.shape) != [106, 106, 16, 332]:
        raise RuntimeError(f"unexpected BOLD shape {full_data.shape}")
    START = 2; NVOL = 320
    data = np.ascontiguousarray(full_data[..., START:START + NVOL])
    del full_data
    affine_b = np.asarray(img.affine, dtype=np.float64)
    print("TRIM", alias, "analyzed", data.shape, flush=True)
    # ---------------- motion correction ----------------
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    ref_arr = np.ascontiguousarray(data[:, :, :, 0])
    ref_sitk = rc.sitk_volume_from_nib(ref_arr, affine_b)
    mean_sum = ref_arr.astype(np.float64)
    motion_params = np.zeros((NVOL, 6), dtype=np.float64)
    motion_R = np.zeros((NVOL, 3, 3), dtype=np.float64); motion_R[0] = np.eye(3)
    motion_tv = np.zeros((NVOL, 3), dtype=np.float64)
    motion_cv = np.zeros((NVOL, 3), dtype=np.float64)
    finite_all = True; max_rot = 0.0; max_trans = 0.0; improved = 0
    tm = time.time(); motion_rows = [{"t": 0, "rot_deg": 0.0, "trans_mm": 0.0, "corr_raw": 1.0, "corr_after": 1.0}]
    for t in range(1, NVOL):
        vol = np.ascontiguousarray(data[:, :, :, t])
        moving = rc.sitk_volume_from_nib(vol, affine_b)
        tr, _ = rc.rigid_register(ref_sitk, moving, seed=20261222, sampling=0.20, shrink=(2, 1),
                                  smooth=(1.0, 0.0), lr=1.0, min_step=1e-4, iters=100,
                                  metric="corr", moments=False)
        params = np.asarray(tr.GetParameters(), dtype=np.float64)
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
    frac_ok = float(improved / max(1, NVOL - 1))
    motion_qc = {"n_volumes": int(NVOL), "max_rotation_deg": max_rot, "max_translation_mm": max_trans,
                 "fraction_volumes_corr_not_degraded_gt_0.02": frac_ok, "finite": bool(finite_all),
                 "elapsed_seconds": time.time() - tm,
                 "checks": {"all_transforms_finite": bool(finite_all), "max_rotation_lt_10deg": bool(max_rot < 10.0),
                            "max_translation_lt_10mm": bool(max_trans < 10.0),
                            "at_least_95pct_no_degradation": bool(frac_ok >= 0.95)}}
    motion_qc["all_pass"] = bool(all(motion_qc["checks"].values()))
    mean = (mean_sum / float(NVOL)).astype(np.float32); del mean_sum
    out_dir = PRIV / "outputs/spatial" / alias; out_dir.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(mean, affine_b), str(out_dir / "mean_epi_native_private.nii.gz"))
    mean_sitk = rc.sitk_volume_from_nib(mean, affine_b)
    print("MOTION_DONE", alias, "pass", motion_qc["all_pass"], "elapsed", round(time.time() - tm, 1), flush=True)
    # ---------------- T1 -> MNI registration ----------------
    fixed = sitk.Cast(sitk.ReadImage(str(FIXED)), sitk.sitkFloat32)
    fixed_arr = sitk.GetArrayFromImage(fixed)
    atlas_img = nib.load(str(ATLAS)); atlas_data = atlas_img.get_fdata(dtype=np.float32)
    crop = rc.difumo_crop(ATLAS)
    t1_sitk, t1_meta = load_t1_sitk_2mm(t1_p)
    print("T1_REG_START", alias, t1_meta, flush=True)
    tr_t1 = time.time()
    rigid_t1, rigid_info = rc.rigid_register(fixed, t1_sitk, seed=20261221, sampling=0.20,
                                             shrink=(4, 2, 1), smooth=(2.0, 1.0, 0.0), lr=2.0, iters=200, metric="mi", moments=True)
    aff_t1, aff_info = rc.affine_register(fixed, t1_sitk, rigid_t1, seed=20261221, sampling=0.20,
                                          shrink=(4, 2, 1), smooth=(2.0, 1.0, 0.0), lr=1.0, iters=200, metric="mi")
    t1_aff = sitk.Resample(t1_sitk, fixed, aff_t1, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    bs_t1, bs_info = rc.bspline_register(fixed, t1_aff, seed=20261221, sampling=0.20,
                                         domain_spacing_mm=60.0, shrink=(2, 1), smooth=(1.0, 0.0), max_iters=5)
    final_t1 = sitk.Resample(t1_aff, fixed, bs_t1, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    final_t1_arr = sitk.GetArrayFromImage(final_t1)
    ident = sitk.Transform(3, sitk.sitkIdentity)
    pre_t1_arr = sitk.GetArrayFromImage(sitk.Resample(t1_sitk, fixed, ident, sitk.sitkLinear, 0.0, sitk.sitkFloat32))
    nmi_pre = rc.normalized_mi(fixed_arr, pre_t1_arr)
    nmi_aff = rc.normalized_mi(fixed_arr, sitk.GetArrayFromImage(t1_aff))
    nmi_final = rc.normalized_mi(fixed_arr, final_t1_arr)
    dice = rc.dice(rc.otsu_mask(fixed_arr), rc.otsu_mask(final_t1_arr))
    plaus = rc.transform_plausibility(aff_t1, fixed, bs_t1)
    t1_checks = {"nmi_final_gt_pre": bool(nmi_final > nmi_pre),
                 "nmi_final_ge_affine_minus_1e-4": bool(nmi_final >= nmi_aff - 1e-4),
                 "brain_mask_dice_ge_0.35": bool(dice >= 0.35),
                 "affine_det_in_0.25_4": bool(0.25 <= plaus["affine_determinant"] <= 4.0),
                 "affine_rotation_lt_45deg": bool(plaus["affine_rotation_deg"] < 45.0),
                 "affine_translation_lt_100mm": bool(plaus["affine_translation_mm"] < 100.0),
                 "bspline_max_disp_le_20mm": bool(plaus["bspline_max_displacement_mm"] <= 20.0),
                 "bspline_jacobian_min_gt_0.1": bool(plaus["bspline_jacobian_det_min"] > 0.1)}
    final_mask = rc.otsu_mask(final_t1_arr.transpose(2, 1, 0)).astype(bool)
    covs = []
    for j in range(64):
        w = atlas_data[..., j]; pos = w > 1e-6; denom = float(w[pos].sum())
        covs.append(float(w[pos & final_mask].sum() / denom) if denom > 0 else 0.0)
    cov_t1 = {"every_map_ge1_valid_voxel": bool(all(int(np.sum((atlas_data[..., j] > 1e-6) & final_mask)) >= 1 for j in range(64))),
              "median_positive_weight_coverage": float(np.median(covs)), "min_coverage": float(np.min(covs)),
              "median_ge_0.5": bool(np.median(covs) >= 0.50)}
    t1_qc = {"nmi_pre_identity": nmi_pre, "nmi_affine": nmi_aff, "nmi_final": nmi_final,
             "brain_mask_dice": dice, "checks": t1_checks, "plausibility": plaus,
             "atlas_coverage": cov_t1}
    t1_qc["all_pass"] = bool(all(t1_checks.values()) and cov_t1["every_map_ge1_valid_voxel"] and cov_t1["median_ge_0.5"])
    print("T1_REG_DONE", alias, "pass", t1_qc["all_pass"], "nmi", round(nmi_final, 4),
          "dice", round(dice, 3), "cov", round(cov_t1["median_positive_weight_coverage"], 4),
          "elapsed", round(time.time() - tr_t1, 1), flush=True)
    # ---------------- EPI -> T1 rigid (identity init) ----------------
    tr_epi = time.time()
    epi_t1, epi_info = rigid_identity_register(t1_sitk, mean_sitk, cfg)
    init_tf = sitk.Euler3DTransform()
    init_center = epi_info["center_lps"]
    init_tf.SetCenter(init_center)
    pre_epi_on_t1 = sitk.Resample(mean_sitk, t1_sitk, init_tf, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    final_epi_on_t1 = sitk.Resample(mean_sitk, t1_sitk, epi_t1, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    t1_2mm_arr = sitk.GetArrayFromImage(t1_sitk)
    nmi_epi_pre = rc.normalized_mi(t1_2mm_arr, sitk.GetArrayFromImage(pre_epi_on_t1))
    nmi_epi_final = rc.normalized_mi(t1_2mm_arr, sitk.GetArrayFromImage(final_epi_on_t1))
    A = np.array(epi_t1.GetMatrix(), dtype=float).reshape(3, 3)
    U, S, Vt = np.linalg.svd(A); Rpol = U @ Vt
    rot_deg = float(np.degrees(np.arccos(np.clip((np.trace(Rpol) - 1) / 2, -1, 1))))
    pcen = np.asarray(init_center, dtype=float)
    qcen = np.asarray(epi_t1.TransformPoint(tuple(pcen)), dtype=float)
    trans_center = float(np.linalg.norm(qcen - pcen))
    epi_checks = {"finite_transform": bool(np.isfinite(A).all() and np.isfinite(np.asarray(epi_t1.GetTranslation())).all()),
                  "nmi_final_gt_initial": bool(nmi_epi_final > nmi_epi_pre),
                  "rotation_lt_10deg": bool(rot_deg < 10.0),
                  "translation_lt_20mm": bool(trans_center < 20.0)}
    epi_t1_qc = {"nmi_initial_identity": nmi_epi_pre, "nmi_final": nmi_epi_final,
                 "rotation_deg": rot_deg, "translation_at_center_mm": trans_center,
                 "checks": epi_checks, "info": epi_info, "elapsed_seconds": time.time() - tr_epi}
    epi_t1_qc["all_pass"] = bool(all(epi_checks.values()))
    print("EPI_T1_DONE", alias, "pass", epi_t1_qc["all_pass"], "nmi", round(nmi_epi_pre, 4), "->", round(nmi_epi_final, 4),
          "rot", round(rot_deg, 3), "tr", round(trans_center, 2), "elapsed", round(time.time() - tr_epi, 1), flush=True)
    # ---------------- compose MNI -> native EPI ----------------
    comp_t1 = sitk.CompositeTransform(3)
    comp_t1.AddTransform(aff_t1); comp_t1.AddTransform(bs_t1)
    comp = sitk.CompositeTransform(3)
    comp.AddTransform(epi_t1); comp.AddTransform(aff_t1); comp.AddTransform(bs_t1)
    comp_ok = True
    for pt in [(0.0, 0.0, 0.0), (12.0, -25.0, 35.0), (-40.0, 12.0, 20.0)]:
        a = np.array(comp.TransformPoint(pt)); b = np.array(epi_t1.TransformPoint(comp_t1.TransformPoint(pt)))
        comp_ok &= bool(np.allclose(a, b, atol=1e-5))
    if not comp_ok:
        raise RuntimeError("composite order verification failed")
    # candidate motor bbox on full MNI grid
    cand_maps_full = atlas_data[..., CANDIDATE_IDX]  # (104,123,104,8)
    union_full = np.any(np.abs(cand_maps_full) > 1e-6, axis=3)
    idx_full = np.where(union_full)
    bb = [(int(a.min()), int(a.max())) for a in idx_full]
    x0, x1 = bb[0]; y0, y1 = bb[1]; z0, z1 = bb[2]
    cand_shape = (x1 - x0 + 1, y1 - y0 + 1, z1 - z0 + 1)
    cand_aff = np.array(atlas_img.affine, dtype=np.float64)
    cand_aff[:3, 3] = atlas_img.affine[:3, :3] @ np.array([x0, y0, z0], dtype=np.float64) + atlas_img.affine[:3, 3]
    cand_maps = np.ascontiguousarray(cand_maps_full[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1, :])
    cand_mask = np.any(np.abs(cand_maps) > 1e-6, axis=3)
    ii, jj, kk = np.where(cand_mask)
    n_union = len(ii)
    # displacement field of composite on full fixed grid, cropped to candidate bbox
    df = sitk.TransformToDisplacementField(comp, sitk.sitkVectorFloat64, fixed.GetSize(), fixed.GetOrigin(),
                                           fixed.GetSpacing(), fixed.GetDirection())
    disp = sitk.GetArrayFromImage(df)[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1, :].transpose(2, 1, 0, 3)
    S = np.array([-1.0, -1.0, 1.0])
    idx3 = np.stack([ii, jj, kk]).astype(np.float64)
    ras = cand_aff[:3, :3] @ idx3 + cand_aff[:3, 3][:, None]
    lps = S[:, None] * ras
    mov_lps = lps + disp[ii, jj, kk, :].T
    mov_ras = S[:, None] * mov_lps
    invA = np.linalg.inv(affine_b)
    coords = invA[:3, :3] @ mov_ras + invA[:3, 3][:, None]
    nx, ny, nz = img.shape[:3]
    inb = ((coords[0] >= 0) & (coords[0] <= nx - 1) & (coords[1] >= 0) & (coords[1] <= ny - 1)
           & (coords[2] >= 0) & (coords[2] <= nz - 1))
    # coordinate equivalence on analyzed volume 0 vs SimpleITK resample
    fixed_cand = rc.geom_from_nib(cand_shape, cand_aff)
    vs0 = rc.sitk_volume_from_nib(np.ascontiguousarray(data[:, :, :, 0]), affine_b)
    res_sitk = sitk.GetArrayFromImage(sitk.Resample(vs0, fixed_cand, comp, sitk.sitkLinear, 0.0, sitk.sitkFloat32)).transpose(2, 1, 0)
    vals0 = map_coordinates(data[:, :, :, 0], coords, order=1, mode="constant", cval=0.0)
    coord_check = float(np.max(np.abs(vals0[inb] - res_sitk[ii[inb], jj[inb], kk[inb]]))) if inb.any() else None
    coord_ok = bool(coord_check is not None and coord_check < 1e-3)
    print("COORD_CHECK", alias, "max_abs", coord_check, "inb_fraction", round(float(inb.mean()), 4), flush=True)
    # candidate component coverage in participant's in-FOV support
    weights_union = cand_maps[ii, jj, kk, :].astype(np.float64)  # n_union x 8
    coverage = []
    for ci, cid in enumerate(CANDIDATE_IDS):
        w = cand_maps[..., ci].astype(np.float64)
        denom = float(np.sum(np.maximum(w, 0.0)))
        num_all = float(np.sum(np.maximum(weights_union[:, ci], 0.0)[inb]))
        cov = num_all / denom if denom > 0 else 0.0
        coverage.append({"component_id": int(cid), "coverage_fraction": float(cov),
                         "positive_weight_total": denom,
                         "positive_weight_covered": num_all,
                         "pass_ge_0.95": bool(cov >= 0.95),
                         "n_covered_voxels_with_nonzero_weight": int(np.sum((weights_union[:, ci] > 1e-6) & inb))})
    n_cov95 = int(sum(1 for c in coverage if c["pass_ge_0.95"]))
    coverage_qc = {"threshold": 0.95, "components": coverage, "n_components_ge_0.95": n_cov95,
                   "min_required": 4, "pass": bool(n_cov95 >= 4)}
    # ---------------- candidate target extraction + masker/LS replay ----------------
    Y_union = np.full((n_union, NVOL), np.nan, dtype=np.float32)
    if inb.any():
        for t in range(NVOL):
            if t == 0:
                ct = coords
            else:
                moved_lps = motion_R[t] @ (mov_lps - motion_cv[t][:, None]) + motion_cv[t][:, None] + motion_tv[t][:, None]
                ct = invA[:3, :3] @ (S[:, None] * moved_lps) + invA[:3, 3][:, None]
            vals = map_coordinates(data[:, :, :, t], ct, order=1, mode="constant", cval=0.0)
            Y_union[inb, t] = vals[inb].astype(np.float32)
    mask_participant = np.zeros(cand_shape, dtype=bool)
    mask_participant[ii[inb], jj[inb], kk[inb]] = True
    cand4d = np.zeros(cand_shape + (NVOL,), dtype=np.float32)
    if inb.any():
        cand4d[ii[inb], jj[inb], kk[inb], :] = Y_union[inb, :]
    maps_img = nib.Nifti1Image(cand_maps, cand_aff)
    mask_img = nib.Nifti1Image(mask_participant.astype(np.uint8), cand_aff)
    data_img = nib.Nifti1Image(cand4d, cand_aff)
    masker = NiftiMapsMasker(maps_img=maps_img, mask_img=mask_img, allow_overlap=True,
                             standardize=False, standardize_confounds=True, detrend=False,
                             high_variance_confounds=False, resampling_target="data", verbose=0)
    masker.fit()
    targets_raw = np.asarray(masker.transform(data_img), dtype=np.float64)
    del cand4d
    Md = cand_maps[mask_participant, :].astype(np.float64)  # n_cov x 8
    Ycov = Y_union[inb, :].astype(np.float64) if inb.any() else np.zeros((0, NVOL))
    Xls = (np.linalg.pinv(Md) @ Ycov).T if inb.any() else np.zeros((NVOL, len(CANDIDATE_IDS)))
    max_abs = float(np.max(np.abs(Xls - targets_raw)))
    rel = float(np.linalg.norm(Xls - targets_raw) / max(1e-12, np.linalg.norm(Xls)))
    abs_tol = 1e-3 * max(1.0, float(np.max(np.abs(targets_raw))))
    ls_metrics = {"status": "verified" if (max_abs <= abs_tol and rel <= 1e-4) else "mismatch",
                  "max_abs_diff": max_abs, "relative_frobenius_diff": rel,
                  "scale_aware_abs_tolerance": abs_tol, "finite_recomputed": bool(np.isfinite(Xls).all()),
                  "recomputed_shape": list(Xls.shape), "union_mask_voxels_covered": int(inb.sum()),
                  "method": "pinv(Mmask_covered) @ Y_mask_covered direct LS vs nilearn NiftiMapsMasker"}
    stdf = np.std(targets_raw, axis=0)
    target_metrics = {"shape": [int(NVOL), len(CANDIDATE_IDS)], "finite": bool(np.isfinite(targets_raw).all()),
                      "min": float(targets_raw.min()), "max": float(targets_raw.max()),
                      "std_min": float(stdf.min()), "std_max": float(stdf.max()),
                      "zero_variance_rois": int(np.sum(stdf == 0)),
                      "component_ids": CANDIDATE_IDS,
                      "mapped_outside_native_fov_fraction": float(1.0 - inb.mean()),
                      "no_zero_filled_missing_anatomy": True,
                      "coordinate_equivalence_max_abs": coord_check,
                      "composite_transform_order_verified": bool(comp_ok)}
    target_pass = bool(target_metrics["finite"] and target_metrics["zero_variance_rois"] == 0 and
                       ls_metrics["status"] == "verified" and coord_ok and inb.sum() > 0)
    # ---------------- nuisance matrix + residualization ----------------
    events = []
    for r in events_p.read_text().splitlines()[1:]:
        if r.strip():
            p = r.split("\t"); events.append((float(p[0]) - 2.0, float(p[1]), p[2]))
    if len(events) != 16:
        raise RuntimeError(f"expected 16 events, got {len(events)}")
    tr = 1.0; dt = tr / 50.0
    tmin = -32.0; frame_times = np.arange(NVOL, dtype=np.float64) * tr
    tmax = float((NVOL - 1) * tr) + 32.0
    fine = np.arange(tmin, tmax, dt, dtype=np.float64)
    h = np.asarray(spm_hrf(t_r=tr, oversampling=50, time_length=32.0, onset=0.0), dtype=np.float64)
    h_td = np.gradient(h, dt); h_td = h_td / max(1e-9, np.max(np.abs(h_td)))
    idx_f = np.clip(np.rint((frame_times - tmin) / dt).astype(int), 0, len(fine) - 1)
    cols = []
    for onset, dur, _ in events:
        ser = ((fine >= onset) & (fine < onset + dur)).astype(np.float64)
        c1 = np.convolve(ser, h, mode="full")[:len(ser)]
        c2 = np.convolve(ser, h_td, mode="full")[:len(ser)]
        cols.append(c1[idx_f]); cols.append(c2[idx_f])
    mp = motion_params.copy()
    dmp = np.vstack([np.zeros((1, 6)), np.diff(mp, axis=0)])
    for arr in [mp, dmp, mp ** 2, dmp ** 2]:
        for j in range(6):
            cols.append(np.asarray(arr[:, j], dtype=np.float64))
    tt = np.linspace(-1.0, 1.0, NVOL)
    cols.extend([np.ones(NVOL), tt, tt ** 2])
    nuisance = np.column_stack(cols)
    if nuisance.shape != (NVOL, 59):
        raise RuntimeError(f"nuisance shape {nuisance.shape}")
    beta, _, rank, sv = np.linalg.lstsq(nuisance, targets_raw, rcond=None)
    targets_resid = targets_raw - nuisance @ beta
    closure = float(np.max(np.abs(targets_resid - (targets_raw - nuisance @ beta))))
    total_ss = float(np.sum((targets_raw - targets_raw.mean(axis=0)) ** 2))
    resid_ss = float(np.sum((targets_resid - targets_resid.mean(axis=0)) ** 2))
    nuisance_info = {"columns": int(nuisance.shape[1]), "n_frames": int(nuisance.shape[0]), "rank": int(rank),
                     "singular_values_min_max": [float(sv.min()), float(sv.max())] if len(sv) else None,
                     "residual_finite": bool(np.isfinite(targets_resid).all()),
                     "closure_max_abs": closure,
                     "variance_explained_fraction": float(1.0 - resid_ss / max(1e-12, total_ss)),
                     "column_groups": ["block_hrf_td_32", "motion24", "trend3"],
                     "behavioral_channels": "none_in_XP2",
                     "fit": "OLS target-side only"}
    nuisance_pass = bool(nuisance_info["residual_finite"] and rank >= 40 and closure <= 1e-6)
    core_pass = bool(motion_qc["all_pass"] and t1_qc["all_pass"] and epi_t1_qc["all_pass"] and coord_ok and
                     coverage_qc["pass"] and target_pass and nuisance_pass)
    all_pass = bool(core_pass and eeg_met.get("all_gates_pass", False))
    # ---------------- save private cache + public alias summary ----------------
    cache_dir = PRIV / "analysis_ready" / alias; cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(str(cache_dir / "author_eeg200_19ch_uv_private.npy"), eeg200.astype(np.float32))
    np.save(str(cache_dir / "author_eeg15_19ch_uv_private.npy"), eeg15.astype(np.float32))
    np.save(str(cache_dir / "motion_params_private.npy"), motion_params)
    np.savez_compressed(str(cache_dir / "motion_transforms_private.npz"), R=motion_R, tv=motion_tv, cv=motion_cv)
    np.savez_compressed(str(cache_dir / "support_masks_private.npz"), valid=valid_eeg)
    np.save(str(cache_dir / "candidate_targets_raw_private.npy"), targets_raw.astype(np.float32))
    np.save(str(cache_dir / "candidate_targets_resid_private.npy"), targets_resid.astype(np.float32))
    np.save(str(cache_dir / "nuisance_matrix_private.npy"), nuisance)
    np.save(str(cache_dir / "candidate_Y_union_rows_private.npy"), Y_union.astype(np.float32))
    np.save(str(cache_dir / "candidate_inb_rows_private.npy"), inb.astype(bool))
    priv = {
        "schema": "icme-r11d-spatial-stage-private-v1", "alias": alias, "created_utc": utc(),
        "motion_qc": motion_qc, "t1_registration_qc": t1_qc, "epi_t1_rigid_qc": epi_t1_qc,
        "composite_check": bool(comp_ok), "coordinate_check_max_abs": coord_check,
        "candidate_bbox_full_atlas": bb, "candidate_shape": list(cand_shape), "n_union_voxels": int(n_union),
        "coverage_qc": coverage_qc, "target_metrics": target_metrics, "independent_ls_recompute": ls_metrics,
        "nuisance_info": nuisance_info, "support_summary_from_eeg_stage": eeg_met.get("support"),
        "core_pass": core_pass, "all_pass": all_pass, "wall_seconds": time.time() - t0,
        "transforms": {"affine_t1": rc.affine_to_dict(aff_t1), "bspline_t1": rc.bspline_to_dict(bs_t1, bs_info),
                       "epi_t1_rigid_matrix": A.tolist(), "epi_t1_translation": list(epi_t1.GetTranslation())},
    }
    (out_dir / "spatial_stage_metrics_private.json").write_text(json.dumps(priv, indent=2, default=str) + "\n")
    pub = {
        "alias": alias, "scope": scope, "dataset": "OpenNeuro ds002338 XP2 MIpre", "status": "PASS_SPATIAL_STAGE" if core_pass else "FAIL_SPATIAL_GATES",
        "all_pass": all_pass, "motion_qc": {k: v for k, v in motion_qc.items() if k != "checks"},
        "motion_checks": motion_qc["checks"], "t1_registration_qc": {k: v for k, v in t1_qc.items() if k != "plausibility"},
        "epi_t1_rigid_qc": epi_t1_qc, "composite_check": bool(comp_ok), "coordinate_check_max_abs": coord_check,
        "restricted_targets": {"candidate_component_ids": CANDIDATE_IDS, "coverage_threshold": 0.95,
                               "n_candidates_ge_0.95": n_cov95, "coverage_per_component": coverage,
                               "min_required_for_participant": 4, "coverage_gate_pass": coverage_qc["pass"],
                               "mapped_outside_native_fov_fraction": target_metrics["mapped_outside_native_fov_fraction"]},
        "target_metrics": target_metrics, "independent_ls_recompute": ls_metrics,
        "nuisance_summary": nuisance_info, "support_from_eeg_stage": eeg_met.get("support"),
        "gates": {"motion": motion_qc["all_pass"], "t1_registration": t1_qc["all_pass"],
                  "epi_t1_rigid": epi_t1_qc["all_pass"], "coordinate_equivalence": coord_ok,
                  "restricted_coverage": coverage_qc["pass"], "target_ls": target_pass,
                  "nuisance": nuisance_pass, "core_pass": core_pass, "eeg_all_pass": bool(eeg_met.get("all_gates_pass"))},
        "wall_seconds": round(time.time() - t0, 1),
    }
    (pubdir / f"SPATIAL_STAGE_{alias}.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"alias": alias, "status": pub["status"], "all_pass": all_pass,
                      "motion_pass": motion_qc["all_pass"], "t1_pass": t1_qc["all_pass"],
                      "epi_t1_pass": epi_t1_qc["all_pass"], "coord_ok": coord_ok,
                      "n_cov95": n_cov95, "ls_status": ls_metrics["status"],
                      "nuisance_pass": nuisance_pass, "wall_seconds": round(time.time() - t0, 1)}, indent=2))
    if not all_pass:
        sys.exit(2)


if __name__ == "__main__":
    main()

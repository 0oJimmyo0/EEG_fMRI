#!/usr/bin/env python3
"""ICME-R11F spatial stage for one ds003768 run-2 alias.

Adapted from frozen R11B/R9B direct mean-EPI -> MNI152 2mm DiFuMo-grid
SimpleITK spatial path: motion correction, registration, full DiFuMo-64 ROI
extraction with independent direct-LS replay, resting motion+trend nuisance,
and private analysis-ready caches. No scientific fitting/outcome processing.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, shutil, sys, time
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1'); os.environ.setdefault('NUMEXPR_NUM_THREADS','1')
import numpy as np
import nibabel as nib
import SimpleITK as sitk
import nilearn
from scipy.ndimage import map_coordinates
from nilearn.maskers import NiftiMapsMasker
from r11f_common import PRIV, HERE, WT, utc, check_freeze

R8 = HERE.parent / 'icme_r8'
sys.path.insert(0, str(R8))
import r8_registration_common as rc
ATLAS = WT.parent / 'runs/p4-external-validation/assets/difumo/difumo_atlases/64/2mm/maps.nii.gz'
FIXED = WT.parent / 'runs/icme-r8-internal/outputs/registration/ds002739/fixed_mni152_2009c_sym_t1_2mm_difumo_grid.nii.gz'

def pearson_subsample(a, b):
    a = np.asarray(a)[::2, ::2, ::2].ravel().astype(np.float64); b = np.asarray(b)[::2, ::2, ::2].ravel().astype(np.float64)
    if np.std(a) == 0 or np.std(b) == 0: return 0.0
    return float(np.corrcoef(a, b)[0, 1])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--alias', required=True); ap.add_argument('--stage', required=True, choices=['task2_screen','task3_continuation'])
    args = ap.parse_args(); alias = args.alias; t0 = time.time()
    cfg, man = check_freeze()
    order = json.loads((PRIV / 'outputs/r11f_order_private.json').read_text())
    if alias not in order['alias_to_participant'] or alias not in order['stage_aliases'][args.stage]:
        raise RuntimeError('alias not in frozen stage')
    participant = order['alias_to_participant'][alias]; pdir = PRIV / 'payload' / args.stage / participant
    bold_p = next(pdir.rglob('*_task-rest_run-2_bold.nii.gz')); bold_j = next(pdir.rglob('*_task-rest_run-2_bold.json'))
    t1_p = next(pdir.rglob('*_T1w.nii.gz')); t1_j = next(pdir.rglob('*_T1w.json'))
    fm_p = next((PRIV / 'payload' / args.stage).rglob('*_fieldmap.nii')) if False else None
    # fieldmap path is under payload stage root sourcedata/...; locate by matching participant number
    xx = int(participant.split('-')[1]); fm_dir = PRIV / 'payload' / args.stage / 'sourcedata/fMRI_field_map' / f'Sub-{xx:02d}' / 'anat'
    fm_p = next(fm_dir.glob('*_fieldmap.nii')); fm_j = next(fm_dir.glob('*_fieldmap.json'))
    # EEG outputs for both arms
    eeg = {}
    for arm in ['obs3','ssp2']:
        md = PRIV / 'outputs/eeg' / alias / arm
        if not (md / 'metrics_private.json').exists():
            raise RuntimeError(f'missing EEG arm {arm} metrics for alias')
        eeg[arm] = json.loads((md / 'metrics_private.json').read_text())
        eeg[arm]['_npz_path'] = md / 'eeg_processed_private.npz'
    sp = cfg['spatial']
    TR = 2.1; START = int(sp['analyzed_bold_start_zero_based']); NVOL = int(sp['n_analyzed_frames'])
    img = nib.load(str(bold_p)); full_data = np.asanyarray(img.dataobj, dtype=np.float32)
    if list(full_data.shape[:3]) != [80,80,35] or int(full_data.shape[3]) != 286:
        raise RuntimeError(f'BOLD shape mismatch {full_data.shape}')
    bj = json.loads(bold_j.read_text())
    if float(bj.get('RepetitionTime')) != TR or len(bj.get('SliceTiming', [])) != 35:
        raise RuntimeError('BOLD JSON TR/slice-timing metadata mismatch')
    data = np.ascontiguousarray(full_data[..., START:START + NVOL]); del full_data
    affine_b = np.asarray(img.affine, dtype=np.float64)
    # structural/fieldmap metadata checks (T1 not needed for direct EPI->MNI; acquired anatomy checked)
    t1_img = nib.load(str(t1_p)); t1_arr = np.asanyarray(t1_img.dataobj, dtype=np.float32)
    fm_img = nib.load(str(fm_p)); fm_arr = np.asanyarray(fm_img.dataobj, dtype=np.float32)
    fmj = json.loads(fm_j.read_text()); t1j = json.loads(t1_j.read_text())
    anatomy = {'t1_shape': [int(x) for x in t1_img.shape], 't1_zooms': [float(x) for x in t1_img.header.get_zooms()[:3]],
               't1_finite': bool(np.isfinite(t1_arr).all()), 't1_nonzero_fraction': float(np.mean(t1_arr != 0)),
               't1_te_s': t1j.get('EchoTime'), 't1_tr_s': t1j.get('RepetitionTime'),
               'fieldmap_shape': [int(x) for x in fm_img.shape], 'fieldmap_zooms': [float(x) for x in fm_img.header.get_zooms()[:3]],
               'fieldmap_finite': bool(np.isfinite(fm_arr).all()), 'fieldmap_echo_number': fmj.get('EchoNumber'),
               'fieldmap_echo_time_s': fmj.get('EchoTime'), 'fieldmap_tr_s': fmj.get('RepetitionTime'),
               'fieldmap_matches_bold_grid': bool(list(fm_img.shape) == [80,80,35] and np.allclose(fm_img.header.get_zooms()[:3], [3.0,3.0,4.0], atol=1e-3)),
               'sdc_status': 'not applied: released fieldmap JSON is EchoNumber 2 only with no Units/phase-difference/B0 companion; not established as SDC-usable',
               'slice_timing_status': 'not interpolated: SliceTiming present but R8/R9B/ICME direct spatial path preserves volume timing; disclosed limitation'}
    # motion correction
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    ref_arr = np.ascontiguousarray(data[:, :, :, 0]); ref_sitk = rc.sitk_volume_from_nib(ref_arr, affine_b)
    mean_sum = ref_arr.astype(np.float64); motion_params = np.zeros((NVOL, 6), dtype=np.float64)
    motion_R = np.zeros((NVOL, 3, 3), dtype=np.float64); motion_R[0] = np.eye(3)
    motion_tv = np.zeros((NVOL, 3), dtype=np.float64); motion_cv = np.zeros((NVOL, 3), dtype=np.float64)
    finite_all = True; max_rot = 0.0; max_trans = 0.0; improved = 0; tm = time.time()
    mp = sp['motion_correction']
    for t in range(1, NVOL):
        vol = np.ascontiguousarray(data[:, :, :, t]); moving = rc.sitk_volume_from_nib(vol, affine_b)
        tr, _ = rc.rigid_register(ref_sitk, moving, seed=int(mp['seed']), sampling=float(mp['sampling_percentage']),
                                  shrink=tuple(mp['shrink_factors']), smooth=tuple(mp['smoothing_sigmas']),
                                  lr=float(mp['learning_rate']), min_step=float(mp['min_step']), iters=int(mp['iterations']),
                                  metric=mp['metric'], moments=False)
        params = np.asarray(tr.GetParameters(), dtype=np.float64); motion_params[t, :] = params[:6]
        A = np.array(tr.GetMatrix(), dtype=float).reshape(3, 3); motion_R[t] = A
        motion_tv[t] = np.asarray(tr.GetTranslation(), dtype=np.float64)
        fp = np.asarray(tr.GetFixedParameters(), dtype=np.float64); motion_cv[t] = fp[:3] if fp.size >= 3 else 0.0
        U, S, Vt = np.linalg.svd(A); Rpol = U @ Vt
        ang = float(np.degrees(np.arccos(np.clip((np.trace(Rpol) - 1) / 2, -1, 1))))
        trans = float(np.linalg.norm(params[3:6]))
        out = sitk.Resample(moving, ref_sitk, tr, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        oa = sitk.GetArrayFromImage(out).transpose(2, 1, 0)
        finite_all &= bool(np.isfinite(oa).all()); mean_sum += oa.astype(np.float64)
        cr = pearson_subsample(ref_arr, vol); ca = pearson_subsample(ref_arr, oa)
        if ca >= cr - 0.02: improved += 1
        max_rot = max(max_rot, ang); max_trans = max(max_trans, trans)
        if t % 50 == 0: print('MOTION', alias, t, 'maxrot', round(max_rot, 3), 'maxtr', round(max_trans, 3), 'elapsed', round(time.time() - tm, 1), flush=True)
    frac_ok = float(improved / max(1, NVOL - 1)); mean = (mean_sum / float(NVOL)).astype(np.float32); del mean_sum
    mq = sp['motion_qc']
    motion_qc = {'n_volumes': int(NVOL), 'max_rotation_deg': max_rot, 'max_translation_mm': max_trans,
                 'fraction_volumes_corr_not_degraded_gt_0.02': frac_ok, 'finite': bool(finite_all),
                 'elapsed_seconds': time.time() - tm,
                 'checks': {'all_transforms_finite': bool(finite_all), 'max_rotation_lt_10deg': bool(max_rot < float(mq['max_rotation_deg'])),
                            'max_translation_lt_10mm': bool(max_trans < float(mq['max_translation_mm'])),
                            'at_least_95pct_no_degradation': bool(frac_ok >= float(mq['fraction_not_degraded_corr_gt_0.02_min']))}}
    motion_qc['all_pass'] = bool(all(motion_qc['checks'].values()))
    out_dir = PRIV / 'outputs/spatial' / alias; out_dir.mkdir(parents=True, exist_ok=True)
    mean_sitk = rc.sitk_volume_from_nib(mean, affine_b)
    bold_mean_fingerprint = hashlib.sha256(np.ascontiguousarray(mean).tobytes()).hexdigest()
    print('MOTION_DONE', alias, 'pass', motion_qc['all_pass'], 'elapsed', round(time.time() - tm, 1), flush=True)
    # direct mean EPI -> MNI registration (R8/R9B R11B path)
    fixed = sitk.Cast(sitk.ReadImage(str(FIXED)), sitk.sitkFloat32); fixed_arr = sitk.GetArrayFromImage(fixed)
    atlas_img = nib.load(str(ATLAS)); atlas_data = atlas_img.get_fdata(dtype=np.float32)
    crop = rc.difumo_crop(ATLAS); fixed_crop = rc.geom_from_nib(crop['shape'], crop['affine'])
    mask_img = nib.Nifti1Image(crop['mask'].astype(np.uint8), crop['affine'])
    masker = NiftiMapsMasker(maps_img=crop['maps_img'], mask_img=mask_img, allow_overlap=True,
                             standardize=False, standardize_confounds=True, detrend=False,
                             high_variance_confounds=False, resampling_target='data', verbose=0); masker.fit()
    rp = sp['registration']; tr0 = time.time()
    rigid, rigid_info = rc.rigid_register(fixed, mean_sitk, seed=int(rp['seed']), sampling=float(rp['sampling']),
                                          shrink=tuple(rp['rigid_shrink']), smooth=tuple(rp['rigid_smooth']), lr=float(rp['rigid_lr']),
                                          iters=int(rp['rigid_iters']), metric='mi', moments=True)
    aff, aff_info = rc.affine_register(fixed, mean_sitk, rigid, seed=int(rp['seed']), sampling=float(rp['sampling']),
                                       shrink=tuple(rp['affine_shrink']), smooth=tuple(rp['affine_smooth']), lr=float(rp['affine_lr']),
                                       iters=int(rp['affine_iters']), metric='mi')
    mean_aff = sitk.Resample(mean_sitk, fixed, aff, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    bs, bs_info = rc.bspline_register(fixed, mean_aff, seed=int(rp['seed']), sampling=float(rp['sampling']),
                                      domain_spacing_mm=float(rp['bspline_domain_spacing_mm']), shrink=tuple(rp['bspline_shrink']),
                                      smooth=tuple(rp['bspline_smooth']), max_iters=int(rp['bspline_max_iters']))
    final_mean = sitk.Resample(mean_aff, fixed, bs, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    final_arr = sitk.GetArrayFromImage(final_mean); ident = sitk.Transform(3, sitk.sitkIdentity)
    pre_arr = sitk.GetArrayFromImage(sitk.Resample(mean_sitk, fixed, ident, sitk.sitkLinear, 0.0, sitk.sitkFloat32))
    nmi_pre = rc.normalized_mi(fixed_arr, pre_arr); nmi_aff = rc.normalized_mi(fixed_arr, sitk.GetArrayFromImage(mean_aff))
    nmi_final = rc.normalized_mi(fixed_arr, final_arr); dice = rc.dice(rc.otsu_mask(fixed_arr), rc.otsu_mask(final_arr))
    plaus = rc.transform_plausibility(aff, fixed, bs)
    reg_checks = {'nmi_final_gt_pre': bool(nmi_final > nmi_pre), 'nmi_final_ge_affine_minus_1e-4': bool(nmi_final >= nmi_aff - 1e-4),
                  'brain_mask_dice_ge_0.35': bool(dice >= 0.35), 'affine_det_in_0.25_4': bool(0.25 <= plaus['affine_determinant'] <= 4.0),
                  'affine_rotation_lt_45deg': bool(plaus['affine_rotation_deg'] < 45.0),
                  'affine_translation_lt_100mm': bool(plaus['affine_translation_mm'] < 100.0),
                  'bspline_max_disp_le_20mm': bool(plaus['bspline_max_displacement_mm'] <= 20.0),
                  'bspline_jacobian_min_gt_0.1': bool(plaus['bspline_jacobian_det_min'] > 0.1)}
    final_mask = rc.otsu_mask(final_arr.transpose(2, 1, 0)).astype(bool); covs = []
    for j in range(64):
        w = atlas_data[..., j]; pos = w > 1e-6; denom = float(w[pos].sum())
        covs.append(float(w[pos & final_mask].sum() / denom) if denom > 0 else 0.0)
    cov_ok = {'every_map_ge1_valid_voxel': bool(all(int(np.sum((atlas_data[..., j] > 1e-6) & final_mask)) >= 1 for j in range(64))),
              'median_positive_weight_coverage': float(np.median(covs)), 'min_coverage': float(np.min(covs)),
              'median_ge_0.5': bool(np.median(covs) >= 0.50)}
    reg_qc = {'nmi_pre_identity': nmi_pre, 'nmi_affine': nmi_aff, 'nmi_final': nmi_final, 'brain_mask_dice': dice,
              'checks': reg_checks, 'plausibility': plaus, 'atlas_coverage': cov_ok}
    reg_qc['all_pass'] = bool(all(reg_checks.values()) and cov_ok['every_map_ge1_valid_voxel'] and cov_ok['median_ge_0.5'])
    print('REG_DONE', alias, 'pass', reg_qc['all_pass'], 'nmi', round(nmi_final, 4), 'dice', round(dice, 3),
          'cov', round(cov_ok['median_positive_weight_coverage'], 4), 'elapsed', round(time.time() - tr0, 1), flush=True)
    # ROI extraction
    roi_metrics = None; ls_metrics = None; Y_mask = None; targets_raw = None; comp_ok = False
    if motion_qc['all_pass'] and reg_qc['all_pass']:
        comp = sitk.CompositeTransform(3); comp.AddTransform(aff); comp.AddTransform(bs); comp_ok = True
        for pt in [(0.0, 0.0, 0.0), (10.0, -20.0, 30.0), (-40.0, 15.0, 5.0)]:
            a = np.array(comp.TransformPoint(pt)); b = np.array(aff.TransformPoint(bs.TransformPoint(pt)))
            comp_ok &= bool(np.allclose(a, b, atol=1e-5))
        if not comp_ok: raise RuntimeError('composite order verification failed')
        trs = time.time(); x0, x1 = crop['bbox'][0]; y0, y1 = crop['bbox'][1]; z0, z1 = crop['bbox'][2]
        df = sitk.TransformToDisplacementField(comp, sitk.sitkVectorFloat64, fixed.GetSize(), fixed.GetOrigin(), fixed.GetSpacing(), fixed.GetDirection())
        disp = sitk.GetArrayFromImage(df)[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1, :].transpose(2, 1, 0, 3)
        ii, jj, kk = np.where(crop['mask']); n_mask = len(ii); Aff = np.asarray(crop['affine'], dtype=np.float64); S = np.array([-1.0, -1.0, 1.0])
        idx3 = np.stack([ii, jj, kk]).astype(np.float64); ras = Aff[:3, :3] @ idx3 + Aff[:3, 3][:, None]; lps = S[:, None] * ras
        mov_lps = lps + disp[ii, jj, kk, :].T; mov_ras = S[:, None] * mov_lps; invA = np.linalg.inv(affine_b)
        coords = invA[:3, :3] @ mov_ras + invA[:3, 3][:, None]; nx, ny, nz = img.shape[:3]
        inb = ((coords[0] >= 0) & (coords[0] <= nx - 1) & (coords[1] >= 0) & (coords[1] <= ny - 1) & (coords[2] >= 0) & (coords[2] <= nz - 1))
        vol0 = np.ascontiguousarray(data[:, :, :, 0].transpose(2, 1, 0).astype(np.float32))
        vs0 = sitk.GetImageFromArray(vol0); vs0.CopyInformation(rc.geom_from_nib(img.shape[:3], img.affine))
        res_sitk = sitk.GetArrayFromImage(sitk.Resample(vs0, fixed_crop, comp, sitk.sitkLinear, 0.0, sitk.sitkFloat32)).transpose(2, 1, 0)
        vals0 = map_coordinates(data[:, :, :, 0], coords, order=1, mode='constant', cval=0.0)
        coord_check = float(np.max(np.abs(vals0[inb] - res_sitk[ii[inb], jj[inb], kk[inb]]))) if inb.any() else 0.0
        if not (coord_check < 1e-3): raise RuntimeError(f'coordinate resample mismatch {coord_check}')
        Y_mask = np.empty((n_mask, NVOL), dtype=np.float32)
        for t in range(NVOL):
            if t == 0: ct = coords
            else:
                moved_lps = motion_R[t] @ (mov_lps - motion_cv[t][:, None]) + motion_cv[t][:, None] + motion_tv[t][:, None]
                ct = invA[:3, :3] @ (S[:, None] * moved_lps) + invA[:3, 3][:, None]
            vals_t = map_coordinates(data[:, :, :, t], ct, order=1, mode='constant', cval=0.0); vals_t[~inb] = 0.0
            Y_mask[:, t] = vals_t.astype(np.float32)
        crop4d = np.zeros(crop['shape'] + (NVOL,), dtype=np.float32); crop4d[crop['mask']] = Y_mask
        targets_raw = np.asarray(masker.transform(nib.Nifti1Image(crop4d, crop['affine'])), dtype=np.float64); del crop4d
        Md = crop['data'][crop['mask']].reshape(-1, 64).astype(np.float64); Xls = (np.linalg.pinv(Md) @ Y_mask.astype(np.float64)).T
        max_abs = float(np.max(np.abs(Xls - targets_raw))); rel = float(np.linalg.norm(Xls - targets_raw) / max(1e-12, np.linalg.norm(Xls)))
        abs_tol = 1e-3 * max(1.0, float(np.max(np.abs(targets_raw))))
        ls_metrics = {'status': 'verified' if (max_abs <= abs_tol and rel <= 1e-4) else 'mismatch', 'max_abs_diff': max_abs,
                      'relative_frobenius_diff': rel, 'scale_aware_abs_tolerance': abs_tol, 'finite_recomputed': bool(np.isfinite(Xls).all()),
                      'recomputed_shape': list(Xls.shape), 'union_mask_voxels': int(n_mask), 'method': 'pinv(Mmask_crop) @ Y_mask'}
        stdf = np.std(targets_raw, axis=0)
        roi_metrics = {'shape': [int(NVOL), 64], 'finite': bool(np.isfinite(targets_raw).all()), 'min': float(targets_raw.min()),
                       'max': float(targets_raw.max()), 'std_min': float(stdf.min()), 'std_max': float(stdf.max()),
                       'zero_variance_rois': int(np.sum(stdf == 0)), 'coordinate_equivalence_max_abs_inbounds': coord_check,
                       'mapped_outside_native_fov_mask_fraction': float(1.0 - inb.mean()),
                       'composite_transform_order_verified': bool(comp_ok), 'extraction_seconds': time.time() - trs}
        del vals0, res_sitk, df, disp
    # resting nuisance: motion24 + trend3
    nuisance = None; nuisance_info = None; targets_resid = None
    if targets_raw is not None:
        cols = []
        mp = motion_params.copy(); dmp = np.vstack([np.zeros((1, 6)), np.diff(mp, axis=0)])
        for arr in [mp, dmp, mp ** 2, dmp ** 2]:
            for j in range(6): cols.append(np.asarray(arr[:, j], dtype=np.float64))
        tt = np.linspace(-1.0, 1.0, NVOL); cols.extend([np.ones(NVOL), tt, tt ** 2])
        nuisance = np.column_stack(cols)
        if nuisance.shape != (NVOL, 27): raise RuntimeError(f'nuisance shape {nuisance.shape}')
        beta, _, rank, sv = np.linalg.lstsq(nuisance, targets_raw, rcond=None); targets_resid = targets_raw - nuisance @ beta
        closure = float(np.max(np.abs(targets_resid - (targets_raw - nuisance @ beta))))
        total_ss = float(np.sum((targets_raw - targets_raw.mean(axis=0)) ** 2)); resid_ss = float(np.sum((targets_resid - targets_resid.mean(axis=0)) ** 2))
        nuisance_info = {'columns': int(nuisance.shape[1]), 'n_frames': int(NVOL), 'rank': int(rank),
                         'singular_values_min_max': [float(sv.min()), float(sv.max())] if len(sv) else None,
                         'residual_finite': bool(np.isfinite(targets_resid).all()), 'closure_max_abs': closure,
                         'variance_explained_fraction': float(1.0 - resid_ss / max(1e-12, total_ss)),
                         'column_groups': ['motion24', 'trend3'], 'fit': 'OLS target-side only; no task/behavioral channels in rest release'}
    nuisance_pass = bool(nuisance_info is not None and nuisance_info['residual_finite'] and nuisance_info['rank'] >= 20 and nuisance_info['closure_max_abs'] <= 1e-6)
    roi_pass = bool(roi_metrics is not None and roi_metrics['finite'] and roi_metrics['zero_variance_rois'] == 0 and
                    ls_metrics is not None and ls_metrics['status'] == 'verified')
    spatial_core_pass = bool(motion_qc['all_pass'] and reg_qc['all_pass'] and roi_pass and nuisance_pass)
    arm_result = {}
    cache = PRIV / 'analysis_ready' / alias; cache.mkdir(parents=True, exist_ok=True)
    for arm in ['obs3','ssp2']:
        em = eeg[arm]; eeg_pass = bool(em.get('all_eeg_pass', False)); all_pass = bool(spatial_core_pass and eeg_pass)
        arm_result[arm] = {'eeg_all_eeg_pass': eeg_pass, 'spatial_core_pass': spatial_core_pass, 'all_pass': all_pass,
                           'support': em.get('support', {}).get('primary_B360_N3_gate_pass', em.get('support', {}).get('B360', {}))}
        npz = np.load(str(eeg[arm]['_npz_path']))
        np.save(str(cache / f'eeg19ch_200uv_{arm}_private.npy'), npz['clean19_200_uv'].astype(np.float32))
        np.save(str(cache / f'eeg15_19ch_{arm}_private.npy'), npz['eeg15_19_uv'].astype(np.float32))
        np.save(str(cache / f'valid_mask_{arm}_private.npy'), npz['valid_mask'].astype(bool))
    if Y_mask is not None:
        np.save(str(cache / 'bold_maskvoxels_private.npy'), Y_mask)
        np.save(str(cache / 'difumo64_targets_raw_private.npy'), targets_raw.astype(np.float32))
        np.save(str(cache / 'difumo64_targets_resid_private.npy'), targets_resid.astype(np.float32))
        np.save(str(cache / 'nuisance_matrix_private.npy'), nuisance)
    np.save(str(cache / 'motion_params_private.npy'), motion_params)
    np.savez_compressed(str(cache / 'motion_transforms_private.npz'), R=motion_R, tv=motion_tv, cv=motion_cv)
    np.savez_compressed(str(cache / 'support_common_private.npz'), valid_obs3=np.load(str(cache / 'valid_mask_obs3_private.npy')),
                        valid_ssp2=np.load(str(cache / 'valid_mask_ssp2_private.npy')))
    # private receipt
    priv = {'schema':'icme-r11f-spatial-stage-private-v1','alias':alias,'stage':args.stage,'created_utc':utc(),
            'analyzed_bold_start_zero_based':START,'n_volumes_analyzed':NVOL,'tr_s':TR,
            'anatomy_checks':anatomy,'motion_qc':motion_qc,'registration_qc':reg_qc,
            'composite_check':bool(comp_ok),'coordinate_check_max_abs':None if roi_metrics is None else roi_metrics['coordinate_equivalence_max_abs_inbounds'],
            'roi_metrics':roi_metrics,'independent_ls_recompute':ls_metrics,'nuisance_info':nuisance_info,
            'spatial_core_pass':spatial_core_pass,'arm_result':arm_result,'wall_seconds':time.time()-t0,
            'transforms':{'affine':rc.affine_to_dict(aff),'bspline':rc.bspline_to_dict(bs,bs_info)}}
    priv['bold_mean_fingerprint'] = bold_mean_fingerprint
    (out_dir / 'spatial_metrics_private.json').write_text(json.dumps(priv,indent=2,default=str)+'\n')
    pub = {'alias':alias,'stage':args.stage,'status':'PASS_SPATIAL_STAGE' if spatial_core_pass else 'FAIL_SPATIAL_GATES',
           'runtime_versions':{'SimpleITK':sitk.Version_VersionString(),'nibabel':nib.__version__,'nilearn':nilearn.__version__},
           'all_spatial_core_pass':spatial_core_pass,'arms':arm_result,
           'anatomy_checks':anatomy,'motion_qc':motion_qc,'registration_qc':reg_qc,
           'roi_metrics':roi_metrics,'independent_ls_recompute':ls_metrics,'nuisance_summary':nuisance_info,
           'wall_seconds':round(time.time()-t0,1)}
    (HERE / 'results' / f'SPATIAL_STAGE_{alias}.json').write_text(json.dumps(pub,indent=2,default=str,sort_keys=True)+'\n')
    print(json.dumps({'alias':alias,'spatial_core_pass':spatial_core_pass,'motion_pass':motion_qc['all_pass'],'reg_pass':reg_qc['all_pass'],
                      'roi_pass':roi_pass,'nuisance_pass':nuisance_pass,'arms':arm_result,'wall_seconds':round(time.time()-t0,1)},default=str),flush=True)

if __name__ == '__main__': main()

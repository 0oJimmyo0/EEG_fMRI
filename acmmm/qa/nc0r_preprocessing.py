"""NC-0R-P provenance-bound behavioral & offline ROI preprocessing on ds006040 GRADON runs."""

from __future__ import annotations

import csv
import gc
import hashlib
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform

from acmmm.qa.mm4a_diagnostics import extract_motion_40s_features
from acmmm.qa.nc0_complementarity import (
    ALL_SUBS,
    compute_run_trial_vtc,
    parse_gradcpt_beh_tsv,
    summarize_window_behavior,
)


STARTS: tuple[int, ...] = (5, 25, 45, 65, 85, 105, 125, 145, 165)
M_COLS: tuple[str, ...] = ("trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z")
BEH_CACHE_VERSION = "nc0r_beh_v2"
ROI_CACHE_VERSION = "nc0r_roi_psc_cos_mot_v1"


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_causal_beh_history_vector(
    s245_onsets: np.ndarray,
    trial_img: np.ndarray,
    assigned_rt: np.ndarray,
    t0: float,
    sidx: int,
    run_id: int,
    n_trials_in_win: float,
    press_cond: int = 6,
) -> np.ndarray:
    """Build strictly causal 8-D behavioral history vector using ONLY trials with S245 < t0.

    No future RTs, no future run-level mean/SD, and no future interpolation are used.
    """
    prior_all = s245_onsets < t0
    prior_prev_win = (s245_onsets >= (t0 - 40.0)) & (s245_onsets < t0)
    n_prev_trials = int(np.sum(prior_prev_win))

    has_prev = 1.0 if n_prev_trials >= 10 else 0.0
    prev_hit = 0.0
    prev_mean_rt_s = 0.0
    prev_sd_rt_s = 0.0
    prev_causal_vtc = 0.0

    if has_prev > 0.0:
        prev_go = prior_prev_win & (trial_img == press_cond)
        n_prev_go = int(np.sum(prev_go))
        prev_go_valid = prev_go & np.isfinite(assigned_rt)
        n_prev_go_valid = int(np.sum(prev_go_valid))
        prev_hit = float(n_prev_go_valid) / float(max(1, n_prev_go))
        if n_prev_go_valid >= 2:
            rts_prev_s = assigned_rt[prev_go_valid] / 1000.0
            prev_mean_rt_s = float(np.mean(rts_prev_s))
            prev_sd_rt_s = float(np.std(rts_prev_s))

        # Causal VTC baseline uses ONLY responded Go trials strictly before t0
        prior_go_valid = prior_all & (trial_img == press_cond) & np.isfinite(assigned_rt)
        if int(np.sum(prior_go_valid)) >= 10 and n_prev_go_valid >= 1:
            mu_prior = float(np.mean(assigned_rt[prior_go_valid]))
            sd_prior = float(np.std(assigned_rt[prior_go_valid]))
            if sd_prior > 1e-6:
                prev_causal_vtc = float(np.mean(np.abs(assigned_rt[prev_go_valid] - mu_prior) / sd_prior))

    return np.array(
        [
            has_prev,
            prev_hit,
            prev_mean_rt_s,
            prev_sd_rt_s,
            prev_causal_vtc,
            float(sidx) / 8.0,
            float(run_id),
            float(n_trials_in_win) / 50.0,
        ],
        dtype=np.float64,
    )


def dct_highpass_basis(n_tp: int, tr_sec: float = 2.0, cutoff_hz: float = 0.008) -> np.ndarray:
    """Standard SPM/fMRIPrep discrete cosine transform drift basis (excluding DC)."""
    n_cos = int(np.floor(2.0 * n_tp * tr_sec * cutoff_hz))
    n = np.arange(n_tp, dtype=np.float64)[:, None]
    cols = [np.cos(np.pi * k * (n + 0.5) / float(n_tp)) for k in range(1, n_cos + 1)]
    return np.hstack(cols) if cols else np.empty((n_tp, 0), dtype=np.float64)


def clean_roi_timeseries_psc_detrend(
    roi_ts: np.ndarray,
    motion_par: np.ndarray,
    tr_sec: float = 2.0,
    cutoff_hz: float = 0.008,
) -> np.ndarray:
    """Apply per-run % signal change and OLS regression of intercept + DCT cosines + 6-DOF motion.

    Explicitly an offline contemporaneous preprocessing step (uses full run baseline).
    """
    n_roi, n_tp = roi_ts.shape
    if motion_par.shape != (n_tp, 6):
        raise ValueError(f"Expected motion_par shape ({n_tp}, 6), got {motion_par.shape}")
    ts = roi_ts.astype(np.float64, copy=False)
    mu = np.mean(ts, axis=1, keepdims=True)
    valid = np.abs(mu) > 1e-6
    psc = np.where(valid, 100.0 * (ts - mu) / np.where(valid, mu, 1.0), 0.0)

    mot_c = motion_par.astype(np.float64) - np.mean(motion_par, axis=0, keepdims=True)
    cos = dct_highpass_basis(n_tp, tr_sec=tr_sec, cutoff_hz=cutoff_hz)
    design = np.column_stack([np.ones(n_tp, dtype=np.float64), cos, mot_c])
    # Solve (T x P) least squares for all ROIs at once
    beta, _, _, _ = np.linalg.lstsq(design, psc.T, rcond=None)
    resid = (psc.T - design @ beta).T
    return resid.astype(np.float64)


def build_nc0r_beh_cache(
    raw_root: Path,
    cpu_npz_path: Path,
    out_cache_path: Path,
) -> dict[str, np.ndarray]:
    """Build versioned NC-0R behavioral target & strictly causal history cache."""
    cpu_sha = sha256_file(cpu_npz_path)
    cpu_npz = np.load(cpu_npz_path, allow_pickle=False)
    arrays: dict[str, np.ndarray] = {
        "cache_version": np.array(BEH_CACHE_VERSION),
        "cpu_npz_sha256": np.array(cpu_sha),
    }

    for sub in ALL_SUBS:
        sk = sub.replace("-", "_")
        rid = np.asarray(cpu_npz[f"{sk}_run_id"], dtype=np.int64)
        grad_mask = (rid == 0) | (rid == 1)
        mot = np.asarray(cpu_npz[f"{sk}_motion_nuisance"], dtype=np.float64)[grad_mask]
        rid_grad = rid[grad_mask]

        kept_start_idx: list[int] = []
        t0_tr_list: list[float] = []
        t1_tr_list: list[float] = []
        s245_interp_flags: list[int] = []
        vtc_c320_list: list[float] = []
        vtc_c320_fwhm9_list: list[float] = []
        vtc_c1120_list: list[float] = []
        hit_c320_list: list[float] = []
        lsd_c320_list: list[float] = []
        ntrials_list: list[float] = []
        ngovalid_c320_list: list[float] = []
        causal_hist_list: list[np.ndarray] = []

        for r_idx, rn in ((0, "run-1"), (1, "run-2")):
            conf_p = raw_root / f"derivatives/{sub}/func/{sub}_task-GRAD_{rn}_desc-confounds_timeseries.tsv"
            with conf_p.open() as fh:
                rows = list(csv.DictReader(fh, delimiter="\t"))
            par = np.array([[float(r[c]) for c in M_COLS] for r in rows], dtype=np.float64)
            cand_mot = np.stack([extract_motion_40s_features(par[k : k + 20]) for k in STARTS], axis=0)
            sub_mot = mot[rid_grad == r_idx]
            run_kept: list[int] = []
            for row in sub_mot:
                dists = np.linalg.norm(cand_mot - row, axis=1)
                idx = int(np.argmin(dists))
                assert dists[idx] < 1e-5, (sub, rn, dists[idx])
                run_kept.append(idx)
            assert len(run_kept) == len(set(run_kept)) and run_kept == sorted(run_kept), (sub, rn, run_kept)

            eeg_p = raw_root / f"derivatives/{sub}/eeg/{sub}_task-GRADON_{rn}_desc-anc0qrsrm_eeg.set"
            raw = mne.io.read_raw_eeglab(str(eeg_p), preload=False, verbose=False)
            trs = np.array([float(a["onset"]) for a in raw.annotations if str(a["description"]).strip() == "TR"])
            s245 = np.array([float(a["onset"]) for a in raw.annotations if str(a["description"]).strip() == "S245"])
            interp_flag = 0
            if len(s245) == 449:
                gap_idx = int(np.where(np.diff(s245) > 1.0)[0][0])
                s245 = np.insert(s245, gap_idx + 1, s245[gap_idx] + float(np.median(np.diff(s245))))
                interp_flag = 1
            assert len(s245) == 450, (sub, rn, len(s245))

            tsv_p = raw_root / f"derivatives/{sub}/beh/{sub}_task-GRADON_{rn}_beh.tsv"
            img_c320, rt_c320 = parse_gradcpt_beh_tsv(tsv_p, cutoff_mode="comment_320")
            img_c1120, rt_c1120 = parse_gradcpt_beh_tsv(tsv_p, cutoff_mode="literal_1120")

            vtc_c320 = compute_run_trial_vtc(img_c320, rt_c320, smooth_fwhm_trials=None)
            vtc_c320_fwhm9 = compute_run_trial_vtc(img_c320, rt_c320, smooth_fwhm_trials=9.0)
            vtc_c1120 = compute_run_trial_vtc(img_c1120, rt_c1120, smooth_fwhm_trials=None)

            for wi in run_kept:
                k = STARTS[wi]
                t0, t1 = float(trs[k]), float(trs[k + 20])
                s320 = summarize_window_behavior(s245, t0, t1, img_c320, rt_c320, vtc_c320)
                s320_sm = summarize_window_behavior(s245, t0, t1, img_c320, rt_c320, vtc_c320_fwhm9)
                s1120 = summarize_window_behavior(s245, t0, t1, img_c1120, rt_c1120, vtc_c1120)

                kept_start_idx.append(wi)
                t0_tr_list.append(t0)
                t1_tr_list.append(t1)
                s245_interp_flags.append(interp_flag)
                vtc_c320_list.append(s320["vtc_mean"])
                vtc_c320_fwhm9_list.append(s320_sm["vtc_mean"])
                vtc_c1120_list.append(s1120["vtc_mean"])
                hit_c320_list.append(s320["go_hit_rate"])
                lsd_c320_list.append(s320["log_sd_rt"])
                ntrials_list.append(s320["n_trials"])
                ngovalid_c320_list.append(s320["n_go_valid"])
                causal_hist_list.append(
                    build_causal_beh_history_vector(
                        s245, img_c320, rt_c320, t0=t0, sidx=wi, run_id=r_idx, n_trials_in_win=s320["n_trials"]
                    )
                )

        arrays[f"{sk}_grad_mask"] = grad_mask
        arrays[f"{sk}_run_id"] = rid_grad
        arrays[f"{sk}_kept_start_idx"] = np.array(kept_start_idx, dtype=np.int64)
        arrays[f"{sk}_t0_tr"] = np.array(t0_tr_list, dtype=np.float64)
        arrays[f"{sk}_t1_tr"] = np.array(t1_tr_list, dtype=np.float64)
        arrays[f"{sk}_s245_interp_flag"] = np.array(s245_interp_flags, dtype=np.int64)
        arrays[f"{sk}_vtc_c320"] = np.array(vtc_c320_list, dtype=np.float64)
        arrays[f"{sk}_vtc_c320_fwhm9"] = np.array(vtc_c320_fwhm9_list, dtype=np.float64)
        arrays[f"{sk}_vtc_c1120"] = np.array(vtc_c1120_list, dtype=np.float64)
        arrays[f"{sk}_go_hit_rate_c320"] = np.array(hit_c320_list, dtype=np.float64)
        arrays[f"{sk}_log_sd_rt_c320"] = np.array(lsd_c320_list, dtype=np.float64)
        arrays[f"{sk}_n_trials"] = np.array(ntrials_list, dtype=np.float64)
        arrays[f"{sk}_n_go_valid_c320"] = np.array(ngovalid_c320_list, dtype=np.float64)
        arrays[f"{sk}_causal_beh_hist"] = np.stack(causal_hist_list, axis=0)

    np.savez(out_cache_path, **arrays)
    return arrays


def build_nc0r_roi_cache(
    raw_root: Path,
    assets_root: Path,
    schaefer_a4_path: Path,
    cpu_npz_path: Path,
    beh_npz: dict[str, np.ndarray],
    out_cache_path: Path,
) -> dict[str, np.ndarray]:
    """Build versioned per-run %SC + DCT cosine + 6-DOF motion detrended 445-ROI cache."""
    cpu_sha = sha256_file(cpu_npz_path)
    cpu_npz = np.load(cpu_npz_path, allow_pickle=False)
    common_roi_mask = np.asarray(cpu_npz["common_roi_mask"], dtype=bool)
    assert int(np.sum(common_roi_mask)) == 445

    ref_t1 = nib.load(str(assets_root / "A4_tpl-MNI152NLin2009cAsym_res-02_desc-brain_T1w.nii.gz"))
    mask_2mm = nib.load(str(assets_root / "A5_tpl-MNI152NLin2009cAsym_res-02_desc-brain_mask.nii.gz")).get_fdata() > 0
    ref_shape = ref_t1.shape[:3]
    ref_aff = ref_t1.affine
    tian = np.rint(nib.load(str(assets_root / "A8_Tian_Subcortex_S3_3T_2009cAsym.nii.gz")).get_fdata()).astype(np.int32)
    schaefer = np.rint(nib.load(str(schaefer_a4_path)).get_fdata()).astype(np.int32)
    assert schaefer.shape == ref_shape

    def resample_to_ref(vol_3d: np.ndarray, src_aff: np.ndarray, order: int = 1) -> np.ndarray:
        mat = np.linalg.inv(src_aff) @ ref_aff
        return affine_transform(
            vol_3d, mat[:3, :3], offset=mat[:3, 3], output_shape=ref_shape, order=order, mode="constant", cval=0.0
        )

    arrays: dict[str, np.ndarray] = {
        "cache_version": np.array(ROI_CACHE_VERSION),
        "cpu_npz_sha256": np.array(cpu_sha),
    }
    max_raw_parity_diff = 0.0

    for sub in ALL_SUBS:
        sk = sub.replace("-", "_")
        gmask = np.asarray(beh_npz[f"{sk}_grad_mask"], dtype=bool)
        rid = np.asarray(beh_npz[f"{sk}_run_id"], dtype=np.int64)
        sidx = np.asarray(beh_npz[f"{sk}_kept_start_idx"], dtype=np.int64)
        cached_raw_roi = np.asarray(cpu_npz[f"{sk}_roi_common_lag0"], dtype=np.float64)[gmask]

        roi_clean_runs: list[np.ndarray] = []
        roi_raw_runs: list[np.ndarray] = []
        for r_idx, rn in ((0, "run-1"), (1, "run-2")):
            bold_img = nib.load(
                str(raw_root / f"derivatives/{sub}/func/{sub}_task-GRAD_{rn}_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz")
            )
            bmask_img = nib.load(
                str(raw_root / f"derivatives/{sub}/func/{sub}_task-GRAD_{rn}_space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz")
            )
            bmask_2mm = resample_to_ref(bmask_img.get_fdata(), bmask_img.affine, order=0) > 0.5
            obs_mask = mask_2mm & bmask_2mm
            src_4d = np.asarray(bold_img.get_fdata(), dtype=np.float32)
            n_tp = src_4d.shape[3]
            assert n_tp == 190, (sub, rn, n_tp)
            bdata = np.empty((*ref_shape, n_tp), dtype=np.float32)
            for t in range(n_tp):
                bdata[..., t] = resample_to_ref(src_4d[..., t], bold_img.affine, order=1)
            del src_4d

            roi_ts_450 = np.full((450, n_tp), np.nan, dtype=np.float64)
            for idx_p in range(1, 51):
                obs_m = (tian == idx_p) & obs_mask
                if np.any(obs_m):
                    roi_ts_450[idx_p - 1] = bdata[obs_m].mean(axis=0)
            for idx_p in range(1, 401):
                obs_m = (schaefer == idx_p) & obs_mask
                if np.any(obs_m):
                    roi_ts_450[49 + idx_p] = bdata[obs_m].mean(axis=0)
            del bdata
            gc.collect()

            roi_ts = roi_ts_450[common_roi_mask]
            assert np.isfinite(roi_ts).all(), (sub, rn)

            conf_p = raw_root / f"derivatives/{sub}/func/{sub}_task-GRAD_{rn}_desc-confounds_timeseries.tsv"
            with conf_p.open() as fh:
                rows = list(csv.DictReader(fh, delimiter="\t"))
            par = np.array([[float(r[c]) for c in M_COLS] for r in rows], dtype=np.float64)
            roi_clean_ts = clean_roi_timeseries_psc_detrend(roi_ts, par, tr_sec=2.0, cutoff_hz=0.008)

            run_kept = sidx[rid == r_idx].tolist()
            raw_win = np.stack([roi_ts[:, STARTS[wi] : STARTS[wi] + 20].mean(axis=1) for wi in run_kept], axis=0)
            clean_win = np.stack([roi_clean_ts[:, STARTS[wi] : STARTS[wi] + 20].mean(axis=1) for wi in run_kept], axis=0)
            roi_raw_runs.append(raw_win)
            roi_clean_runs.append(clean_win)

        raw_cat = np.concatenate(roi_raw_runs, axis=0)
        parity_diff = float(np.max(np.abs(raw_cat - cached_raw_roi)))
        max_raw_parity_diff = max(max_raw_parity_diff, parity_diff)
        assert parity_diff < 1e-3, (sub, parity_diff)
        arrays[f"{sk}_roi_psc_detrended"] = np.concatenate(roi_clean_runs, axis=0).astype(np.float64)
        print(f"[NC-0R-P ROI] {sub}: windows={len(raw_cat)}, raw_parity_max_diff={parity_diff:.3e}", flush=True)

    arrays["raw_parity_max_diff"] = np.array(max_raw_parity_diff, dtype=np.float64)
    np.savez(out_cache_path, **arrays)
    return arrays

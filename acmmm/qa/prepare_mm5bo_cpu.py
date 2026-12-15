"""CPU derivative preprocessing for MM-5B-O (ds006040: 450-ROI, SwiFT 96^3, EEG 200Hz)."""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform
from scipy.signal import butter, filtfilt, iirnotch, resample_poly

from acmmm.qa.mm2g_swift import prepare_windows
from acmmm.qa.mm3a_features import conventional_eeg_features
from acmmm.qa.mm4a_diagnostics import extract_ecg_40s_features, extract_motion_40s_features


STARTS = (5, 25, 45, 65, 85, 105, 125, 145, 165)
CANON19 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--derived-root", required=True, type=Path)
    parser.add_argument("--assets-root", required=True, type=Path)
    parser.add_argument("--schaefer-a4", required=True, type=Path)
    parser.add_argument("--spatial-qa-out", required=True, type=Path)
    args = parser.parse_args()

    args.derived_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    ref_t1 = nib.load(str(args.assets_root / "A4_tpl-MNI152NLin2009cAsym_res-02_desc-brain_T1w.nii.gz"))
    mask_2mm = nib.load(str(args.assets_root / "A5_tpl-MNI152NLin2009cAsym_res-02_desc-brain_mask.nii.gz")).get_fdata() > 0
    ref_shape = ref_t1.shape[:3]
    ref_aff = ref_t1.affine

    def resample_to_ref(vol_3d: np.ndarray, src_aff: np.ndarray, order: int = 1) -> np.ndarray:
        mat = np.linalg.inv(src_aff) @ ref_aff
        return affine_transform(vol_3d, mat[:3, :3], offset=mat[:3, 3], output_shape=ref_shape, order=order, mode="constant", cval=0.0)

    tian = np.rint(nib.load(str(args.assets_root / "A8_Tian_Subcortex_S3_3T_2009cAsym.nii.gz")).get_fdata()).astype(np.int32)
    schaefer = np.rint(nib.load(str(args.schaefer_a4)).get_fdata()).astype(np.int32)
    assert schaefer.shape == ref_shape, (schaefer.shape, ref_shape)

    cache_arrays: dict[str, np.ndarray] = {"candidate_starts": np.array(STARTS, dtype=np.int64)}
    spatial_qa: dict[str, dict] = {}
    all_cov_fracs: list[np.ndarray] = []

    for sub in ("sub-001", "sub-002"):
        spatial_qa[sub] = {}
        all_cb_in, all_bp, all_cov, all_both, all_ecg, all_mot, all_roi, all_swift = [], [], [], [], [], [], [], []
        all_y_task, all_run_id = [], []
        run_idx = 0
        for e_task, f_task, y_lbl in (("GRADON", "GRAD", 0), ("IMGRADON", "IMGRAD", 1)):
            for run in ("run-1", "run-2"):
                key = f"{f_task}_{run}"
                bold_img = nib.load(str(args.raw_root / f"derivatives/{sub}/func/{sub}_task-{f_task}_{run}_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz"))
                bmask_img = nib.load(str(args.raw_root / f"derivatives/{sub}/func/{sub}_task-{f_task}_{run}_space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz"))
                bmask_2mm = resample_to_ref(bmask_img.get_fdata(), bmask_img.affine, order=0) > 0.5
                obs_mask = mask_2mm & bmask_2mm

                src_4d = np.asarray(bold_img.get_fdata(), dtype=np.float32)
                bdata = np.empty((*ref_shape, src_4d.shape[3]), dtype=np.float32)
                for t in range(src_4d.shape[3]):
                    bdata[..., t] = resample_to_ref(src_4d[..., t], bold_img.affine, order=1)
                del src_4d

                roi_ts = np.full((450, bdata.shape[3]), np.nan, dtype=np.float32)
                cov_frac = np.zeros(450, dtype=np.float32)
                for idx_p in range(1, 51):
                    full_m = (tian == idx_p) & mask_2mm
                    obs_m = (tian == idx_p) & obs_mask
                    cov_frac[idx_p - 1] = float(np.sum(obs_m)) / max(1, int(np.sum(full_m)))
                    if np.any(obs_m):
                        roi_ts[idx_p - 1] = bdata[obs_m].mean(axis=0)
                for idx_p in range(1, 401):
                    full_m = (schaefer == idx_p) & mask_2mm
                    obs_m = (schaefer == idx_p) & obs_mask
                    cov_frac[49 + idx_p] = float(np.sum(obs_m)) / max(1, int(np.sum(full_m)))
                    if np.any(obs_m):
                        roi_ts[49 + idx_p] = bdata[obs_m].mean(axis=0)

                all_cov_fracs.append(cov_frac)
                roi_win = np.stack([roi_ts[:, k : k + 20].mean(axis=1) for k in STARTS], axis=0).astype(np.float32)
                all_roi.append(roi_win)

                bdata *= obs_mask[..., None]
                sw_list, sw_stats = prepare_windows(bdata, obs_mask, STARTS, frames=20)
                del bdata
                gc.collect()
                sw_wins = np.stack([w.tensor for w in sw_list], axis=0).astype(np.float16)
                del sw_list
                all_swift.append(sw_wins)
                spatial_qa[sub][key] = {
                    "mask_cov": float(np.sum(obs_mask)) / float(np.sum(mask_2mm)),
                    "min_parcel_cov": float(cov_frac.min()),
                    "parcels_below_99pct": int(np.sum(cov_frac < 0.99)),
                    "swift_wins_shape": list(sw_wins.shape),
                    "swift_stats": sw_stats,
                }

                conf_p = args.raw_root / f"derivatives/{sub}/func/{sub}_task-{f_task}_{run}_desc-confounds_timeseries.tsv"
                with conf_p.open() as cf:
                    rows = list(csv.DictReader(cf, delimiter="\t"))
                m_cols = ("trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z")
                par = np.array([[float(r[c]) for c in m_cols] for r in rows], dtype=np.float64)
                all_mot.append(np.stack([extract_motion_40s_features(par[k : k + 20]) for k in STARTS], axis=0))

                raw = mne.io.read_raw_eeglab(str(args.raw_root / f"derivatives/{sub}/eeg/{sub}_task-{e_task}_{run}_desc-anc0qrsrm_eeg.set"), preload=True, verbose=False)
                tr_times = [float(a["onset"]) for a in raw.annotations if str(a["description"]).strip() == "TR"]
                assert len(tr_times) == 190
                picks19 = [raw.ch_names.index(c) for c in CANON19]
                ecg_idx = raw.ch_names.index("ECG")
                eeg_uv = raw.get_data(picks=picks19) * 1e6
                ecg_uv = raw.get_data(picks=[ecg_idx])[0] * 1e6
                del raw
                gc.collect()

                eeg_200 = resample_poly(eeg_uv, 1, 25, axis=-1)
                ecg_200 = resample_poly(ecg_uv, 1, 25, axis=-1)
                del eeg_uv, ecg_uv
                b_bp, a_bp = butter(4, [0.3, 75.0], btype="bandpass", fs=200.0)
                b_n, a_n = iirnotch(60.0, 30.0, fs=200.0)
                eeg_f = filtfilt(b_n, a_n, filtfilt(b_bp, a_bp, eeg_200, axis=-1), axis=-1)
                ecg_f = filtfilt(b_n, a_n, filtfilt(b_bp, a_bp, ecg_200, axis=-1), axis=-1)

                for k in STARTS:
                    s0 = int(round((tr_times[k] + 5.965) * 200.0))
                    seg30 = eeg_f[:, s0 : s0 + 6000]
                    assert seg30.shape == (19, 6000) and np.isfinite(seg30).all()
                    all_cb_in.append((seg30 / 100.0).reshape(19, 30, 200).astype(np.float32))

                    s0_42 = int(round((tr_times[k] - 1.035) * 200.0))
                    seg42 = eeg_f[:, s0_42 : s0_42 + 8400].astype(np.float32)
                    assert seg42.shape == (19, 8400) and np.isfinite(seg42).all()
                    feats = conventional_eeg_features(seg42)
                    all_bp.append(feats["log_band_power"])
                    all_cov.append(feats["log_covariance"])
                    all_both.append(feats["log_band_power_plus_covariance"])

                    s0_40 = int(round((tr_times[k] + 0.965) * 200.0))
                    all_ecg.append(extract_ecg_40s_features(ecg_f[s0_40 : s0_40 + 8000]))
                    all_y_task.append(y_lbl)
                    all_run_id.append(run_idx)
                run_idx += 1
                print(f"Prepared {sub} {key}: cov_min={cov_frac.min():.4f}, mask_cov={spatial_qa[sub][key]['mask_cov']:.4f}", flush=True)

        p = sub.replace("-", "_")
        cache_arrays[f"{p}_cb_input_scaled"] = np.stack(all_cb_in, axis=0)
        cache_arrays[f"{p}_log_band_power"] = np.stack(all_bp, axis=0)
        cache_arrays[f"{p}_log_covariance"] = np.stack(all_cov, axis=0)
        cache_arrays[f"{p}_log_band_power_plus_covariance"] = np.stack(all_both, axis=0)
        cache_arrays[f"{p}_ecg_nuisance"] = np.stack(all_ecg, axis=0)
        cache_arrays[f"{p}_motion_nuisance"] = np.concatenate(all_mot, axis=0)
        cache_arrays[f"{p}_roi450_lag0"] = np.concatenate(all_roi, axis=0)
        cache_arrays[f"{p}_y_task"] = np.array(all_y_task, dtype=np.int64)
        cache_arrays[f"{p}_run_id"] = np.array(all_run_id, dtype=np.int64)
        np.save(args.derived_root / f"{sub}_swift_inputs_f16_private.npy", np.concatenate(all_swift, axis=0))

    common_roi_mask = np.all(np.stack(all_cov_fracs, axis=0) > 0.0, axis=0)
    assert int(np.sum(common_roi_mask)) >= 440, int(np.sum(common_roi_mask))
    cache_arrays["common_roi_mask"] = common_roi_mask
    for sub in ("sub-001", "sub-002"):
        p = sub.replace("-", "_")
        masked = cache_arrays[f"{p}_roi450_lag0"][:, common_roi_mask]
        assert np.isfinite(masked).all()
        cache_arrays[f"{p}_roi_common_lag0"] = masked
    spatial_qa["common_roi_count"] = int(np.sum(common_roi_mask))
    spatial_qa["excluded_roi_indices"] = [int(i) for i in np.where(~common_roi_mask)[0].tolist()]

    np.savez(args.derived_root / "mm5bo_cpu_features_private.npz", **cache_arrays)
    args.spatial_qa_out.write_text(json.dumps(spatial_qa, indent=2) + "\n")
    print("MM5BO_CPU_PREP_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

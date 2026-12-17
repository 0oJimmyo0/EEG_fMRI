"""MM-5D CPU preprocessing for sub-010..sub-017 using frozen 445-ROI dev support & identical EEG/ROI contracts."""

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

from acmmm.qa.mm3a_features import conventional_eeg_features
from acmmm.qa.mm4a_diagnostics import extract_ecg_40s_features, extract_motion_40s_features
from acmmm.qa.mm5d_prospective import QUAL_ROLES
from acmmm.qa.nc0r_preprocessing import M_COLS, STARTS, clean_roi_timeseries_psc_detrend, sha256_file


CANON19 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo"),
    )
    parser.add_argument(
        "--assets-root",
        type=Path,
        default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/natview-mm2a2/mm2f-spatial-assets"),
    )
    parser.add_argument(
        "--schaefer-a4",
        type=Path,
        default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/natview-mm2a2/mm2f-work/mm2f_schaefer_to_A4_private.nii.gz"),
    )
    args = parser.parse_args()

    raw_root = args.data_root / "raw"
    derived = args.data_root / "derived"
    dev_cpu_path = derived / "mm5c_cpu_features_private.npz"
    dev_cpu = np.load(dev_cpu_path, allow_pickle=False)
    common_roi_mask = np.asarray(dev_cpu["common_roi_mask"], dtype=bool)
    assert int(np.sum(common_roi_mask)) == 445

    ref_t1 = nib.load(str(args.assets_root / "A4_tpl-MNI152NLin2009cAsym_res-02_desc-brain_T1w.nii.gz"))
    mask_2mm = nib.load(str(args.assets_root / "A5_tpl-MNI152NLin2009cAsym_res-02_desc-brain_mask.nii.gz")).get_fdata() > 0
    ref_shape = ref_t1.shape[:3]
    ref_aff = ref_t1.affine
    tian = np.rint(nib.load(str(args.assets_root / "A8_Tian_Subcortex_S3_3T_2009cAsym.nii.gz")).get_fdata()).astype(np.int32)
    schaefer = np.rint(nib.load(str(args.schaefer_a4)).get_fdata()).astype(np.int32)
    assert schaefer.shape == ref_shape

    def resample_to_ref(vol_3d: np.ndarray, src_aff: np.ndarray, order: int = 1) -> np.ndarray:
        mat = np.linalg.inv(src_aff) @ ref_aff
        return affine_transform(vol_3d, mat[:3, :3], offset=mat[:3, 3], output_shape=ref_shape, order=order, mode="constant", cval=0.0)

    arrays: dict[str, np.ndarray] = {
        "dev_cpu_sha256": np.array(sha256_file(dev_cpu_path)),
        "common_roi_mask": common_roi_mask,
    }
    qa: dict[str, dict] = {}

    for sub in QUAL_ROLES:
        p = sub.replace("-", "_")
        qa[sub] = {}
        all_cb_in, all_both, all_ecg, all_mot, all_roi_clean = [], [], [], [], []
        all_y_task, all_run_id, all_kept_sidx = [], [], []
        run_idx = 0

        for e_task, f_task, y_lbl in (("GRADON", "GRAD", 0), ("IMGRADON", "IMGRAD", 1)):
            for rn in ("run-1", "run-2"):
                bold_img = nib.load(str(raw_root / f"derivatives/{sub}/func/{sub}_task-{f_task}_{rn}_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz"))
                bmask_img = nib.load(str(raw_root / f"derivatives/{sub}/func/{sub}_task-{f_task}_{rn}_space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz"))
                bmask_2mm = resample_to_ref(bmask_img.get_fdata(), bmask_img.affine, order=0) > 0.5
                obs_mask = mask_2mm & bmask_2mm
                src_4d = np.asarray(bold_img.get_fdata(), dtype=np.float32)
                n_tp = src_4d.shape[3]
                if n_tp != 190:
                    qa[sub][f"{f_task}_{rn}"] = {"excluded": True, "reason": f"n_tp={n_tp} != 190"}
                    run_idx += 1
                    continue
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

                # Frozen 445-ROI dev support: if a parcel has zero overlap in a qual run, report & fail closed
                roi_ts = roi_ts_450[common_roi_mask]
                if not np.isfinite(roi_ts).all():
                    raise RuntimeError(f"Missing parcel support in frozen 445-ROI mask for {sub} {f_task} {rn}")

                conf_p = raw_root / f"derivatives/{sub}/func/{sub}_task-{f_task}_{rn}_desc-confounds_timeseries.tsv"
                with conf_p.open() as fh:
                    rows = list(csv.DictReader(fh, delimiter="\t"))
                par = np.array([[float(r[c]) for c in M_COLS] for r in rows], dtype=np.float64)
                roi_clean_ts = clean_roi_timeseries_psc_detrend(roi_ts, par, tr_sec=2.0, cutoff_hz=0.008)

                raw = mne.io.read_raw_eeglab(str(raw_root / f"derivatives/{sub}/eeg/{sub}_task-{e_task}_{rn}_desc-anc0qrsrm_eeg.set"), preload=True, verbose=False)
                tr_times = [float(a["onset"]) for a in raw.annotations if str(a["description"]).strip() == "TR"]
                assert len(tr_times) == 190, (sub, e_task, rn, len(tr_times))
                picks19 = [raw.ch_names.index(c) for c in CANON19]
                ecg_idx = raw.ch_names.index("ECG")
                eeg_uv = raw.get_data(picks=picks19) * 1e6
                ecg_uv = raw.get_data(picks=[ecg_idx])[0] * 1e6
                del raw
                gc.collect()

                finite_mask_5k = np.all(np.isfinite(eeg_uv), axis=0) & np.isfinite(ecg_uv)
                b_bp, a_bp = butter(4, [0.3, 75.0], btype="bandpass", fs=200.0)
                b_n, a_n = iirnotch(60.0, 30.0, fs=200.0)
                eeg_f = np.full((19, int(np.ceil(eeg_uv.shape[1] / 25.0))), np.nan, dtype=np.float32)
                ecg_f = np.full(eeg_f.shape[1], np.nan, dtype=np.float32)
                padded_f = np.concatenate(([False], finite_mask_5k, [False]))
                for ss, se in zip(np.where(~padded_f[:-1] & padded_f[1:])[0].tolist(), np.where(padded_f[:-1] & ~padded_f[1:])[0].tolist()):
                    if se - ss < 25 * 30:
                        continue
                    e_sub = filtfilt(b_n, a_n, filtfilt(b_bp, a_bp, resample_poly(eeg_uv[:, ss:se], 1, 25, axis=-1), axis=-1), axis=-1)
                    c_sub = filtfilt(b_n, a_n, filtfilt(b_bp, a_bp, resample_poly(ecg_uv[ss:se], 1, 25, axis=-1), axis=-1), axis=-1)
                    o0 = ss // 25
                    n_put = min(e_sub.shape[1], eeg_f.shape[1] - o0)
                    eeg_f[:, o0 : o0 + n_put] = e_sub[:, :n_put].astype(np.float32)
                    ecg_f[o0 : o0 + n_put] = c_sub[:n_put].astype(np.float32)
                del eeg_uv, ecg_uv

                kept = []
                for wi, k in enumerate(STARTS):
                    s0_5k = int(round((tr_times[k] - 1.035) * 5000.0))
                    s1_5k = s0_5k + 42 * 5000
                    if s0_5k < 0 or s1_5k > finite_mask_5k.size or not np.all(finite_mask_5k[s0_5k:s1_5k]):
                        continue
                    s0 = int(round((tr_times[k] + 5.965) * 200.0))
                    seg30 = eeg_f[:, s0 : s0 + 6000]
                    s0_42 = int(round((tr_times[k] - 1.035) * 200.0))
                    seg42 = eeg_f[:, s0_42 : s0_42 + 8400]
                    s0_40 = int(round((tr_times[k] + 0.965) * 200.0))
                    seg40_ecg = ecg_f[s0_40 : s0_40 + 8000]
                    if not (
                        seg30.shape == (19, 6000) and np.isfinite(seg30).all()
                        and seg42.shape == (19, 8400) and np.isfinite(seg42).all()
                        and seg40_ecg.shape == (8000,) and np.isfinite(seg40_ecg).all()
                    ):
                        continue
                    all_cb_in.append((seg30 / 100.0).reshape(19, 30, 200).astype(np.float32))
                    all_both.append(conventional_eeg_features(seg42)["log_band_power_plus_covariance"])
                    all_ecg.append(extract_ecg_40s_features(seg40_ecg))
                    all_mot.append(extract_motion_40s_features(par[k : k + 20]))
                    all_roi_clean.append(roi_clean_ts[:, k : k + 20].mean(axis=1))
                    all_y_task.append(y_lbl)
                    all_run_id.append(run_idx)
                    all_kept_sidx.append(wi)
                    kept.append(wi)
                assert len(kept) >= 2, (sub, f_task, rn, kept)
                qa[sub][f"{f_task}_{rn}"] = {"kept_windows": len(kept), "kept_start_idx": kept}
                run_idx += 1

        arrays[f"{p}_cb_input_scaled"] = np.stack(all_cb_in, axis=0)
        arrays[f"{p}_log_band_power_plus_covariance"] = np.stack(all_both, axis=0)
        arrays[f"{p}_ecg_nuisance"] = np.stack(all_ecg, axis=0)
        arrays[f"{p}_motion_nuisance"] = np.stack(all_mot, axis=0)
        arrays[f"{p}_roi_psc_detrended"] = np.stack(all_roi_clean, axis=0)
        arrays[f"{p}_y_task"] = np.array(all_y_task, dtype=np.int64)
        arrays[f"{p}_run_id"] = np.array(all_run_id, dtype=np.int64)
        arrays[f"{p}_kept_start_idx"] = np.array(all_kept_sidx, dtype=np.int64)
        print(f"[MM-5D CPU] {sub}: total_windows={len(all_y_task)}", flush=True)

    np.savez(derived / "mm5d_qual_cpu_features_private.npz", **arrays)
    (args.data_root / "receipts/mm5d_qual_cpu_qa_private.json").write_text(json.dumps(qa, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

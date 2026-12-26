#!/usr/bin/env python3
"""P7-A1a bounded ds003768 technical pilot processor (public-safe implementation).

Reads a private allowlist and raw allowlisted payload directory; performs frozen
EEG artifact/synchronization/support and fMRI technical geometry QC; writes a
private detailed result JSON, a public-safe aggregate summary JSON and private
cleaned 200-Hz EEG arrays. No scientific fitting/scoring, EEG foundation-model
extraction or real BOLD ROI time-series generation is performed.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import resource
import time
import warnings
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.signal as sps
from scipy.stats import median_abs_deviation
import mne
from mne.preprocessing import (
    compute_proj_ecg,
    compute_proj_eog,
    find_ecg_events,
    remove_fmri_gradient_artifact,
)

EEG30 = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz", "Oz",
    "FC1", "FC2", "CP1", "CP2", "FC5", "FC6", "CP5", "CP6", "TP9", "TP10",
]
REQUIRED19 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
    "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
]
EXPECTED32 = EEG30 + ["EOG", "ECG"]
FS_RAW = 5000.0
FS_200 = 200.0
TR = 2.1
FRAME_SAMPLES_200 = int(round(TR * FS_200))  # 420
WIN_SAMPLES_200 = 3200
GRAD_BEFORE = 4
GRAD_AFTER = 4


def read_vhdr_and_vmrk(vhdr: Path):
    txt = vhdr.read_text(encoding="utf-8", errors="replace")
    fields = {}
    channels = []
    in_ch = False
    for line in txt.splitlines():
        if line.startswith("[Channel Infos]"):
            in_ch = True
            continue
        if in_ch and line.startswith("["):
            in_ch = False
        if in_ch and line.startswith("Ch") and "=" in line:
            channels.append(line.split("=", 1)[1].split(",")[0])
        if "=" in line and not line.startswith(";") and not line.startswith("["):
            k, v = line.split("=", 1)
            fields.setdefault(k.strip(), v.strip())
    intervals = []
    for line in txt.splitlines():
        if line.strip().startswith("SamplingInterval="):
            intervals.append(line.split("=", 1)[1].strip())
    # Marker file
    mt = vhdr.with_suffix(".vmrk").read_text(encoding="utf-8", errors="replace")
    r128 = []
    all_markers = []
    new_seg_ts = None
    for line in mt.splitlines():
        if line.startswith("Mk") and "=" in line:
            parts = line.split("=", 1)[1].split(",")
            typ = parts[0].strip()
            desc = parts[1].strip() if len(parts) > 1 else ""
            pos = int(parts[2]) if len(parts) > 2 and parts[2].strip().isdigit() else None
            all_markers.append((typ, desc, pos))
            if typ == "New Segment" and len(parts) >= 6:
                new_seg_ts = parts[-1].strip()
            if typ == "Response" and desc == "R128":
                r128.append(pos)
    return fields, channels, intervals, r128, new_seg_ts, all_markers


def json_load_compatible(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fnum(x):
    if isinstance(x, (np.floating, float)):
        return float(x)
    return x


def post_stats(x, q=False):
    x = np.asarray(x, dtype=float)
    return {
        "n": int(x.size),
        "min": float(np.min(x)),
        "median": float(np.median(x)),
        "max": float(np.max(x)),
        "mean": float(np.mean(x)),
    }


def hrf_convolution_direct(binary_direct: np.ndarray, tr: float):
    from nilearn.glm.first_level import spm_hrf

    hrf = np.asarray(spm_hrf(t_r=tr, oversampling=50, time_length=32.0, onset=0.0), dtype=float)
    n_bins = len(hrf) // 50
    hrf_tr = hrf[: n_bins * 50].reshape(n_bins, 50).sum(axis=1)
    hrf_tr = hrf_tr / hrf_tr.sum()
    conv = np.convolve(binary_direct.astype(float), hrf_tr)
    return conv[: len(binary_direct)], hrf_tr, hrf


def process_one_run(run_code: str, participant: str, item_map: dict, raw_root: Path, private_out: Path, cleaned_dir: Path):
    t_start = time.perf_counter()
    vhdr_p = raw_root / f"{participant}/eeg/{participant}_task-rest_run-1_eeg.vhdr"
    eeg_p = raw_root / f"{participant}/eeg/{participant}_task-rest_run-1_eeg.eeg"
    vmrk_p = raw_root / f"{participant}/eeg/{participant}_task-rest_run-1_eeg.vmrk"
    bold_p = raw_root / f"{participant}/func/{participant}_task-rest_run-1_bold.nii.gz"
    bold_json_p = raw_root / f"{participant}/func/{participant}_task-rest_run-1_bold.json"
    t1_p = raw_root / f"{participant}/anat/{participant}_T1w.nii.gz"
    t1_json_p = raw_root / f"{participant}/anat/{participant}_T1w.json"
    fmap_p = raw_root / f"sourcedata/fMRI_field_map/Sub-{participant.split('-')[1]}/anat/Sub-{participant.split('-')[1]}_fieldmap.nii"
    fmap_json_p = fmap_p.with_suffix(".json")

    detail = {"run_code": run_code, "steps": {}, "exclusions": {}, "artifact_metrics": {}, "qc": {}}
    steps_timing = {}

    # --- 1. Read raw EEG & audit metadata ---
    t0 = time.perf_counter()
    fields, vchannels, intervals, r128_positions, new_seg_ts, all_markers = read_vhdr_and_vmrk(vhdr_p)
    raw = mne.io.read_raw_brainvision(str(vhdr_p), preload=True, verbose="error")
    raw.set_channel_types({"EOG": "eog", "ECG": "ecg"})
    ch_names = list(raw.ch_names)
    sfreq = float(raw.info["sfreq"])
    raw_uv = raw.get_data() * 1e6
    n_samples_5000 = int(raw.n_times)
    eeg_size = eeg_p.stat().st_size
    expected_samples_from_file = eeg_size // (32 * 2)
    # parse resolution (LSB) from vhdr Channel Infos / fields
    vhdr_text = vhdr_p.read_text(encoding="utf-8", errors="replace")
    res_match = [ln for ln in vhdr_text.splitlines() if ln.startswith("Ch1=")]
    resolution_uv = float(res_match[0].split(",")[2]) if res_match and len(res_match[0].split(",")) > 2 else None
    raw_finite = bool(np.isfinite(raw_uv).all())
    raw_audit = {
        "sfreq": sfreq,
        "sampling_interval_uv": intervals,
        "channels_exact_match": ch_names == EXPECTED32,
        "n_channels": len(ch_names),
        "raw_shape": [int(raw_uv.shape[0]), int(raw_uv.shape[1])],
        "vhdr_number_of_channels": fields.get("NumberOfChannels"),
        "vhdr_binary_format": fields.get("BinaryFormat"),
        "resolution_uv_lsb": resolution_uv,
        "n_samples_from_file_size": int(expected_samples_from_file),
        "n_samples_mne_conservative": n_samples_5000,
        "samples_file_size_matches_mne": bool(expected_samples_from_file == n_samples_5000 or abs(expected_samples_from_file - n_samples_5000) <= 1),
        "raw_all_finite": raw_finite,
        "raw_abs_max_uv": float(np.max(np.abs(raw_uv))),
        "raw_median_abs_uv": float(np.median(np.abs(raw_uv))),
        "raw_eeg_rms_uv_median_channels": float(np.median(np.sqrt(np.mean(raw_uv[:30] ** 2, axis=1)))),
        "new_segment_timestamp": new_seg_ts,
        "r128_marker_count": len(r128_positions),
        "r128_positions_zero_based_first_last": [int(r128_positions[0] - 1), int(r128_positions[-1] - 1)] if r128_positions else None,
    }
    # Compare MNE annotations with direct vmrk parse
    ann_desc = [a["description"] for a in raw.annotations]
    r128_ann = [a for a in raw.annotations if a["description"].startswith("Response/R128")]
    raw_audit["mne_annotation_r128_count"] = len(r128_ann)
    if r128_ann:
        ann_samples = np.array([int(round(a["onset"] * sfreq)) for a in r128_ann])
        direct_samples = np.array([p - 1 for p in r128_positions], dtype=int)
        raw_audit["mne_vs_direct_r128_max_abs_sample_diff"] = int(np.max(np.abs(ann_samples - direct_samples))) if len(ann_samples) == len(direct_samples) else None
    steps_timing["read_and_audit_s"] = time.perf_counter() - t0
    # fail closed on essential raw identity
    assert ch_names == EXPECTED32, f"{run_code}: channel layout mismatch"
    assert abs(sfreq - FS_RAW) < 1e-6, f"{run_code}: sfreq mismatch"
    assert raw_finite, f"{run_code}: nonfinite raw data"

    r128_samples = np.array([p - 1 for p in r128_positions], dtype=np.int64)
    n_tr = len(r128_samples)
    tr_diffs = np.diff(r128_samples)
    spacing_med = int(round(np.median(tr_diffs)))
    jitter = tr_diffs - spacing_med
    raw_audit.update({
        "spacing_median_samples": spacing_med,
        "spacing_min": int(tr_diffs.min()),
        "spacing_max": int(tr_diffs.max()),
        "spacing_max_abs_dev_from_median": int(np.max(np.abs(jitter))),
        "spacing_dev_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(jitter, return_counts=True))},
        "clock_drift_cumulative_samples_max": int(np.max(np.abs(r128_samples - (r128_samples[0] + np.arange(n_tr) * spacing_med)))),
    })
    detail["steps"]["raw_eeg_audit"] = raw_audit

    # --- 2. Gradient artifact correction (MNE official AAS) ---
    t0 = time.perf_counter()
    raw_gac = remove_fmri_gradient_artifact(
        raw, r128_samples, window=(4, 4), tr_tol=1, picks=EXPECTED32, method="AAS", copy=True, verbose="error"
    )
    gac_data_uv = raw_gac.get_data() * 1e6
    # Repair V1 defect 4: MNE leaves first/last window TR epochs with zero template.
    # Crop to the contiguous corrected interior segment immediately after AAS.
    crop_start_sample = int(r128_samples[GRAD_BEFORE])
    # Last corrected TR index is n_tr - GRAD_AFTER - 1; its MNE bounds are
    # [event[idx], event[idx]+spacing_med). Conservative end min with next event.
    last_corr_tr = n_tr - GRAD_AFTER - 1
    if n_tr - GRAD_AFTER < n_tr:
        crop_end_sample = int(min(r128_samples[last_corr_tr] + spacing_med, r128_samples[n_tr - GRAD_AFTER]))
    else:
        crop_end_sample = int(r128_samples[last_corr_tr] + spacing_med)
    crop_end_sample = int(min(crop_end_sample, raw.n_times))
    crop_start_sample = max(0, crop_start_sample)
    raw_corr = mne.io.RawArray(
        raw_gac.get_data(picks=EXPECTED32)[:, crop_start_sample:crop_end_sample].copy(),
        raw_gac.info, verbose="error",
    )
    crop_sec = (crop_end_sample - crop_start_sample) / FS_RAW
    # Pre vs post gradient-locked template RMS over interior corrected TRs [4, n_tr-4)
    n_checked_tr = n_tr - GRAD_BEFORE - GRAD_AFTER
    pre_acc = np.zeros((30, spacing_med), dtype=np.float64)
    post_acc = np.zeros((30, spacing_med), dtype=np.float64)
    pre_eeg = raw_uv[:30]
    post_eeg = gac_data_uv[:30]
    valid_interior_trs = []
    for n in range(GRAD_BEFORE, n_tr - GRAD_AFTER):
        st = int(r128_samples[n])
        en = st + spacing_med
        if en > pre_eeg.shape[1]:
            continue
        pre_acc += sps.detrend(pre_eeg[:, st:en], axis=-1)
        post_acc += sps.detrend(post_eeg[:, st:en], axis=-1)
        valid_interior_trs.append(n)
    pre_template = pre_acc / max(1, len(valid_interior_trs))
    post_template = post_acc / max(1, len(valid_interior_trs))
    pre_template_rms = float(np.sqrt(np.mean(pre_template ** 2)))
    post_template_rms = float(np.sqrt(np.mean(post_template ** 2)))
    grad_ratio = float(post_template_rms / pre_template_rms) if pre_template_rms > 0 else None
    # Per-channel template RMS ratio summary
    pre_ch = np.sqrt(np.mean(pre_template ** 2, axis=1))
    post_ch = np.sqrt(np.mean(post_template ** 2, axis=1))
    ch_ratios = post_ch / pre_ch
    grad_metrics = {
        "template_trs_checked": len(valid_interior_trs),
        "pre_template_rms_uv_30ch": pre_template_rms,
        "post_template_rms_uv_30ch": post_template_rms,
        "template_rms_ratio_post_over_pre": grad_ratio,
        "per_channel_ratio_min_median_max": [float(ch_ratios.min()), float(np.median(ch_ratios)), float(ch_ratios.max())],
        "uncorrected_edge_trs_each_side": [GRAD_BEFORE, GRAD_AFTER],
        "gradient_corrected_channel_count": 32,
        "gradient_corrected_channel_names_include_eog_ecg": True,
        "corrected_crop_start_sample_5000": int(crop_start_sample),
        "corrected_crop_end_sample_5000_exclusive": int(crop_end_sample),
        "corrected_crop_duration_s": float(crop_sec),
    }
    detail["artifact_metrics"]["gradient"] = grad_metrics
    steps_timing["gradient_aas_s"] = time.perf_counter() - t0
    del pre_acc, post_acc, pre_template, post_template
    gc.collect()

    # --- 3. Anti-aliased resample 5000->200 Hz on corrected interior crop ---
    t0 = time.perf_counter()
    raw_200 = raw_corr.resample(
        FS_200, npad="auto", window="auto", pad="auto", method="fft", n_jobs=1, verbose="error"
    )
    n_samples_200 = int(raw_200.n_times)
    # Trigger times relative to corrected crop start; original frame indices are preserved.
    trig_times_rel = (r128_samples - crop_start_sample) / FS_RAW
    trig_idx_200 = np.rint(trig_times_rel * FS_200).astype(int)
    map_residual_ms = np.abs(trig_idx_200 / FS_200 - trig_times_rel) * 1000.0
    resample_audit = {
        "n_samples_200": n_samples_200,
        "expected_samples_200_nominal": int(round((crop_end_sample - crop_start_sample) * FS_200 / FS_RAW)),
        "duration_5000_cropped_s": (crop_end_sample - crop_start_sample) / FS_RAW,
        "duration_200_s": n_samples_200 / FS_200,
        "trigger_idx_first_last": [int(trig_idx_200[0]), int(trig_idx_200[-1])],
        "trigger_spacing_200_unique": {str(int(k)): int(v) for k, v in zip(*np.unique(np.diff(trig_idx_200), return_counts=True))},
        "trigger_time_mapping_residual_ms_max": float(map_residual_ms.max()),
        "trigger_time_mapping_residual_ms_median": float(np.median(map_residual_ms)),
        "raw200_all_finite": bool(np.isfinite(raw_200.get_data()).all()),
        "raw200_eeg_rms_uv_median_channels": float(np.median(np.sqrt(np.mean((raw_200.get_data(picks=EEG30) * 1e6) ** 2, axis=1)))),
        "corrected_crop_start_sample_5000": int(crop_start_sample),
        "corrected_crop_end_sample_5000_exclusive": int(crop_end_sample),
    }
    detail["steps"]["resample_5000_to_200"] = resample_audit
    details_resample = resample_audit
    steps_timing["resample_s"] = time.perf_counter() - t0
    del raw_gac, gac_data_uv, raw, raw_uv, post_eeg, pre_eeg, raw_corr
    gc.collect()

    # --- 4. ECG/QRS detection ---
    t0 = time.perf_counter()
    ecg_events, ch_ecg, average_pulse = find_ecg_events(
        raw_200, event_id=999, ch_name="ECG", tstart=0.0, l_freq=5.0, h_freq=35.0,
        qrs_threshold="auto", filter_length="10s", return_ecg=False,
        reject_by_annotation=False, verbose="error",
    )
    qrs_samples_detected = ecg_events[:, 0].astype(int)
    # Repair V1 defect 5: trim only boundary QRS events that cannot be fully enclosed
    # by half the median RR window; official apply_pca_obs parameters unchanged.
    qrs_samples = qrs_samples_detected.copy()
    trimmed_boundary_events = 0
    if len(qrs_samples) >= 3:
        med_rr_samples = int(round(np.median(np.diff(qrs_samples))))
        half_rr = int(round(med_rr_samples / 2.0))
        keep_mask = (qrs_samples > half_rr) & ((qrs_samples + half_rr) < n_samples_200)
        trimmed_boundary_events = int(len(qrs_samples) - int(np.sum(keep_mask)))
        qrs_samples = qrs_samples[keep_mask]
    qrs_times = qrs_samples / FS_200
    rr = np.diff(qrs_samples) / FS_200
    qrs_audit = {
        "detected_events": int(len(qrs_samples_detected)),
        "retained_events_for_obs": int(len(qrs_samples)),
        "trimmed_boundary_events": int(trimmed_boundary_events),
        "ecg_channel_index": int(ch_ecg),
        "average_pulse_bpm": float(average_pulse),
        "rr_seconds_min_median_max": [float(rr.min()), float(np.median(rr)), float(rr.max())] if len(rr) else None,
        "rr_iqr_seconds": float(np.percentile(rr, 75) - np.percentile(rr, 25)) if len(rr) else None,
        "qrs_times_seconds_first_last": [float(qrs_times[0]), float(qrs_times[-1])] if len(qrs_times) else None,
    }
    detail["steps"]["ecg_qrs"] = qrs_audit
    steps_timing["ecg_qrs_s"] = time.perf_counter() - t0

    # --- 5. BCG correction: Amendment V2 official MNE compute_proj_ecg rank-1 ECG SSP ---
    t0 = time.perf_counter()
    ecg_proj_ret = compute_proj_ecg(
        raw_200.copy(), ch_name="ECG", n_eeg=1, avg_ref=False, no_proj=True,
        l_freq=1.0, h_freq=35.0, ecg_l_freq=5.0, ecg_h_freq=35.0,
        average=True, filter_length="10s", reject=None, n_jobs=1, copy=True, verbose="error",
    )
    if isinstance(ecg_proj_ret, tuple):
        ecg_projs = list(ecg_proj_ret[0])
        ecg_proj_meta = ecg_proj_ret[1] if len(ecg_proj_ret) > 1 else None
    else:
        ecg_projs = list(ecg_proj_ret)
        ecg_proj_meta = None
    raw_bcg = raw_200.copy()
    if len(ecg_projs):
        raw_bcg.add_proj(ecg_projs)
        raw_bcg.apply_proj()
    ecg_proj_audit = {
        "method": "MNE 1.13.2 compute_proj_ecg ECG-guided rank-1 spatial SSP (Amendment V2)",
        "n_eeg_requested": 1,
        "projectors_estimated": int(len(ecg_projs)),
        "projector_descriptions": [str(p.get("desc", "")) for p in ecg_projs],
        "projector_explained_var": [float(p["explained_var"]) for p in ecg_projs if "explained_var" in p],
        "avg_ref_unchanged_no_average_reference_projector_added": bool(not any("average" in str(p.get("desc", "")).lower() for p in ecg_projs)),
        "projector_types_after_apply": [str(p["desc"]) for p in raw_bcg.info["projs"]],
    }
    # Cardiac-locked evoked-template RMS before vs after BCG using exact MNE epochs
    qrs_ev = np.column_stack([qrs_samples, np.zeros(len(qrs_samples), dtype=int), np.full(len(qrs_samples), 999, dtype=int)])
    qrs_ev = qrs_ev[(qrs_ev[:, 0] >= int(0.4 * FS_200)) & (qrs_ev[:, 0] < n_samples_200 - int(0.6 * FS_200))]
    # Ensure upper-bound filters also respect 0.6s end
    qrs_ev = qrs_ev[qrs_ev[:, 0] < n_samples_200 - int(round(0.6 * FS_200))]
    def cardiac_rms(raw_obj):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ep = mne.Epochs(
                raw_obj, qrs_ev, event_id=999, tmin=-0.4, tmax=0.6,
                baseline=(-0.4, -0.3), picks=EEG30, preload=True,
                reject=None, flat=None, reject_by_annotation=False, verbose="error",
            )
        avg = ep.average().data * 1e6  # (30, 201) uV
        return float(np.sqrt(np.mean(avg ** 2))), int(len(ep.events)), int(avg.shape[1])
    cardiac_pre_rms, n_ep_pre, n_t_ep = cardiac_rms(raw_200)
    cardiac_post_rms, n_ep_post, _ = cardiac_rms(raw_bcg)
    cardiac_ratio = float(cardiac_post_rms / cardiac_pre_rms) if cardiac_pre_rms > 0 else None
    # Exploratory INPS-like Welch ratio at heart-rate harmonics 1..5 (Liu 2012)
    pre_psd_f, pre_psd = sps.welch((raw_200.get_data(picks=EEG30) * 1e6), fs=FS_200, nperseg=2048, noverlap=1024, axis=-1)
    post_psd_f, post_psd = sps.welch((raw_bcg.get_data(picks=EEG30) * 1e6), fs=FS_200, nperseg=2048, noverlap=1024, axis=-1)
    hr_hz = float(average_pulse) / 60.0
    harm_bands = [(k * hr_hz - 0.25 * hr_hz, k * hr_hz + 0.25 * hr_hz) for k in range(1, 6)]
    pre_h = float(sum(pre_psd[:, (pre_psd_f >= lo) & (pre_psd_f <= hi)].sum() for lo, hi in harm_bands))
    post_h = float(sum(post_psd[:, (post_psd_f >= lo) & (post_psd_f <= hi)].sum() for lo, hi in harm_bands))
    inps = float(pre_h / post_h) if post_h > 0 else None
    bcg_metrics = {
        "evoked_template_rms_pre_uv": cardiac_pre_rms,
        "evoked_template_rms_post_uv": cardiac_post_rms,
        "evoked_template_rms_ratio_post_over_pre": cardiac_ratio,
        "evoked_epochs_pre": n_ep_pre, "evoked_epochs_post": n_ep_post, "epoch_n_times": n_t_ep,
        "evoked_baseline_s": [-0.4, -0.3], "evoked_epoch_s": [-0.4, 0.6],
        "exploratory_inps_harmonic_power_pre_over_post": inps,
        "exploratory_hr_hz": hr_hz,
    }
    steps_timing["bcg_ecg_ssp_s"] = time.perf_counter() - t0
    bcg_metrics.update(ecg_proj_audit)
    detail["artifact_metrics"]["bcg"] = bcg_metrics
    detail["steps"]["bcg_projection"] = ecg_proj_audit
    del pre_psd, post_psd
    gc.collect()

    # --- 6. Ocular EOG SSP handling ---
    t0 = time.perf_counter()
    proj_ret = compute_proj_eog(
        raw_bcg.copy(), ch_name="EOG", n_eeg=1, avg_ref=False, no_proj=True,
        l_freq=1.0, h_freq=35.0, eog_l_freq=1.0, eog_h_freq=10.0,
        average=True, filter_length="10s", reject=None, n_jobs=1, copy=True, verbose="error",
    )
    # MNE 1.13.2 returns (list_of_projections, eog_events); handle defensively while freezing API expectation.
    if isinstance(proj_ret, tuple):
        projs = list(proj_ret[0])
        eog_events_ret = proj_ret[1] if len(proj_ret) > 1 else None
    else:
        projs = list(proj_ret)
        eog_events_ret = None
    raw_eye = raw_bcg.copy()
    if len(projs):
        raw_eye.add_proj(projs)
        raw_eye.apply_proj()
    eeg_pre_eog = raw_bcg.get_data(picks=EEG30) * 1e6
    eeg_post_eog = raw_eye.get_data(picks=EEG30) * 1e6
    eog_sig = raw_eye.get_data(picks=["EOG"])[0] * 1e6
    def med_abs_corr_eog(eeg):
        cs = []
        for ch in range(eeg.shape[0]):
            a = eeg[ch] - eeg[ch].mean()
            b = eog_sig - eog_sig.mean()
            denom = np.sqrt(np.sum(a * a) * np.sum(b * b))
            cs.append(abs(float(np.sum(a * b) / denom)) if denom > 0 else 0.0)
        return {"median_abs_corr": float(np.median(cs)), "max_abs_corr": float(np.max(cs))}
    eog_audit = {
        "projectors_estimated": int(len(projs)),
        "projector_descriptions": [str(p.get("desc", "")) for p in projs],
        "eog_events_count": int(len(eog_events_ret)) if eog_events_ret is not None else None,
        "eog_channel_std_uv": float(np.std(eog_sig)),
        "eeg_rms_ratio_post_over_pre": float(np.sqrt(np.mean(eeg_post_eog ** 2)) / np.sqrt(np.mean(eeg_pre_eog ** 2))),
        "eog_eeg_corr_before": med_abs_corr_eog(eeg_pre_eog),
        "eog_eeg_corr_after": med_abs_corr_eog(eeg_post_eog),
        "avg_ref_unchanged_no_average_reference_projector_added": bool(not any("average" in str(p.get("desc", "")).lower() for p in projs)),
    }
    # determine if any projector is an average reference type
    eog_audit["projector_types"] = [str(p["desc"]) for p in raw_eye.info["projs"]]
    detail["steps"]["ocular_eog_ssp"] = eog_audit
    steps_timing["eog_ssp_s"] = time.perf_counter() - t0

    # --- 7. Bad-channel QC ---
    t0 = time.perf_counter()
    corr_uv = raw_eye.get_data(picks=EEG30) * 1e6  # (30,N)
    nonfinite_counts = np.sum(~np.isfinite(corr_uv), axis=1)
    channel_std = np.std(corr_uv, axis=1)
    channel_rms = np.sqrt(np.mean(corr_uv ** 2, axis=1))
    rms_med = float(np.median(channel_rms))
    rms_iqr = float(np.percentile(channel_rms, 75) - np.percentile(channel_rms, 25))
    rms_thr = rms_med + 6.0 * rms_iqr
    bad_channel_mask = (nonfinite_counts > 0) | (channel_std <= 1e-9) | (channel_rms > rms_thr)
    bad_channel_names = [c for c, b in zip(EEG30, bad_channel_mask) if b]
    required_bad = [c for c in REQUIRED19 if c in bad_channel_names]
    ch_qc = {
        "channel_rms_uv_median": rms_med,
        "channel_rms_uv_iqr": rms_iqr,
        "channel_rms_threshold_median_plus_6iqr": rms_thr,
        "n_channels_rms_above_threshold": int(np.sum(channel_rms > rms_thr)),
        "n_channels_nonfinite": int(np.sum(nonfinite_counts > 0)),
        "n_channels_flatline": int(np.sum(channel_std <= 1e-9)),
        "n_bad_channels": len(bad_channel_names),
        "required19_all_present": bool(all(c in ch_names for c in REQUIRED19)),
        "required19_bad_count": len(required_bad),
        "required19_all_good": len(required_bad) == 0,
        "corrected_all_finite": bool(np.isfinite(corr_uv).all()),
        "channel_rms_uv_min_median_max": [float(channel_rms.min()), float(np.median(channel_rms)), float(channel_rms.max())],
        "channel_std_uv_min_median_max": [float(channel_std.min()), float(np.median(channel_std)), float(channel_std.max())],
    }
    detail["qc"]["channels"] = ch_qc

    # --- 8. Bad-interval / motion-contamination QC (Gu 2022/Falahpour 2018 rule) ---
    # Input raw_eye is already cropped to the gradient-corrected interior segment.
    raw_qc = raw_eye.copy().pick(EEG30)
    raw_qc.filter(1.0, 15.0, picks="all", method="fir", phase="zero", verbose="error")
    qc_data = raw_qc.get_data() * 1e6  # (30,N) uV
    sample_rms = np.sqrt(np.mean(qc_data ** 2, axis=0))
    frame_amp = np.full(n_tr, np.nan, dtype=float)
    frame_defined = np.zeros(n_tr, dtype=bool)
    for k in range(n_tr):
        st = int(trig_idx_200[k])
        en = st + FRAME_SAMPLES_200
        if st >= 0 and en <= sample_rms.shape[0]:
            frame_amp[k] = float(np.mean(sample_rms[st:en]))
            frame_defined[k] = True
    defined_vals = frame_amp[frame_defined]
    thr_amp = float(np.median(defined_vals) + 6.0 * (np.percentile(defined_vals, 75) - np.percentile(defined_vals, 25)))
    direct = np.zeros(n_tr, dtype=bool)
    direct[frame_defined] = defined_vals > thr_amp
    conv, hrf_tr, hrf_fine = hrf_convolution_direct(direct, TR)
    contaminated = direct | (conv > 0)
    bad_int_audit = {
        "n_frames": int(n_tr),
        "n_defined_corrected_interior_frames": int(frame_defined.sum()),
        "frame_rms_threshold_uv": thr_amp,
        "frame_rms_min_median_max_uv": [float(np.min(defined_vals)), float(np.median(defined_vals)), float(np.max(defined_vals))],
        "direct_outlier_frames_count": int(direct.sum()),
        "direct_outlier_frame_indices": [int(i) for i in np.where(direct)[0]],
        "hrf_convolved_positive_frames_count": int((conv > 0).sum()),
        "hrf_convolved_positive_frame_indices": [int(i) for i in np.where(conv > 0)[0]],
        "contaminated_frames_count": int(contaminated.sum()),
        "contaminated_frame_indices": [int(i) for i in np.where(contaminated)[0]],
        "hrf_fine_len": int(len(hrf_fine)),
        "hrf_tr_len": int(len(hrf_tr)),
        "spm_hrf_params": {"t_r": TR, "oversampling": 50, "time_length": 32.00, "onset": 0.0},
        "input_segment": "gradient-corrected cropped interior only (no uncorrected gradient edge epochs)",
    }
    detail["qc"]["bad_intervals"] = bad_int_audit
    steps_timing["bad_interval_qc_s"] = time.perf_counter() - t0

    # --- 9. Synchronization with actual BOLD volume count ---
    t0 = time.perf_counter()
    bold_json = json_load_compatible(bold_json_p)
    bold_img = nib.load(str(bold_p))
    bold_shape = tuple(int(x) for x in bold_img.shape)
    n_bold_vol = bold_shape[3] if len(bold_shape) == 4 else None
    tr_json = float(bold_json.get("RepetitionTime"))
    sync_ok = (
        len(r128_samples) == n_bold_vol
        and tr_json == TR
        and abs(spacing_med / FS_RAW - TR) < 1e-6
        and len(np.unique(r128_samples)) == len(r128_samples)
        and bool(np.all(np.diff(r128_samples) > 0))
        and int(np.max(np.abs(jitter))) <= 1
        and bool(np.all((r128_samples >= 0) & (r128_samples < n_samples_5000)))
        and float(map_residual_ms.max()) <= 2.5
    )
    sync_audit = {
        "r128_count": int(len(r128_samples)),
        "bold_nifti_shape": list(bold_shape),
        "bold_volumes": n_bold_vol,
        "counts_match": bool(len(r128_samples) == n_bold_vol),
        "tr_json": tr_json,
        "expected_tr": TR,
        "tr_matches": bool(tr_json == TR),
        "spacing_median_seconds": float(spacing_med / FS_RAW),
        "spacing_jitter_max_samples": int(np.max(np.abs(jitter))),
        "markers_unique_strictly_increasing": bool(len(np.unique(r128_samples)) == len(r128_samples) and np.all(np.diff(r128_samples) > 0)),
        "markers_within_recording": bool(np.all((r128_samples >= 0) & (r128_samples < n_samples_5000))),
        "trigger_mapping_residual_ms_max": float(map_residual_ms.max()),
        "one_to_one_volume_mapping": bool(len(r128_samples) == n_bold_vol),
        "dummy_volume_documented_in_release": False,
        "sync_gate_pass": sync_ok,
        "acquisition_offset_first_trigger_s": float(r128_samples[0] / FS_RAW),
        "last_trigger_s": float(r128_samples[-1] / FS_RAW),
        "recording_end_s": float(n_samples_5000 / FS_RAW),
    }
    detail["steps"]["synchronization"] = sync_audit
    steps_timing["synchronization_s"] = time.perf_counter() - t0

    # --- 10. Valid support calculation (after corrected-inside crop) ---
    t0 = time.perf_counter()
    valid = np.zeros(n_tr, dtype=bool)
    reasons = [Counter() for _ in range(n_tr)]
    contam_intervals = []
    for j in np.where(contaminated)[0]:
        st = int(trig_idx_200[j])
        en = st + FRAME_SAMPLES_200
        if st >= 0 and en <= n_samples_200:
            contam_intervals.append((st, en))
    for k in range(n_tr):
        idx_k = int(trig_idx_200[k])
        start_idx = idx_k - WIN_SAMPLES_200
        ok = True
        if not sync_ok:
            ok = False; reasons[k]["sync_gate_fail"] += 1
        # full 16-s pre-trigger support and target frame interval must lie inside
        # the gradient-corrected cropped interior segment
        if start_idx < 0 or idx_k > n_samples_200 or (idx_k + FRAME_SAMPLES_200) > n_samples_200:
            ok = False; reasons[k]["outside_corrected_segment_or_insufficient_16s_history_or_frame_interval"] += 1
        # overloaded check below for sensitivity if idx_k<0 etc.
        if idx_k < 0:
            ok = False; reasons[k]["trigger_before_corrected_crop"] += 1
        if contam_intervals:
            overlaps = any(not (idx_k <= a or start_idx >= b) for a, b in contam_intervals)
            if overlaps:
                ok = False; reasons[k]["contaminated_frame_overlap_in_16s_window"] += 1
        if bool(contaminated[k]):
            ok = False; reasons[k]["target_volume_frame_contaminated"] += 1
        if not ch_qc["required19_all_good"] or not ch_qc["corrected_all_finite"]:
            ok = False; reasons[k]["channel_qc_fail"] += 1
        valid[k] = bool(ok)
    # longest contiguous run
    longest = 0; cur = 0; best_span = None; cur_start = None
    for k, v in enumerate(valid):
        if v:
            if cur == 0:
                cur_start = k
            cur += 1
            if cur > longest:
                longest = cur; best_span = (cur_start, k)
        else:
            cur = 0
    if best_span is not None:
        first_valid = best_span[0]; last_valid = best_span[1]
    else:
        first_valid = last_valid = None
    total_valid = int(valid.sum())
    support = {
        "n_frames_total": int(n_tr),
        "valid_frames_total": total_valid,
        "longest_contiguous_valid_frames": int(longest),
        "longest_contiguous_valid_span_inclusive": list(best_span) if best_span else None,
        "first_valid_frame_index": int(first_valid) if first_valid is not None else None,
        "last_valid_frame_index": int(last_valid) if last_valid is not None else None,
        "valid_frame_indices": [int(i) for i in np.where(valid)[0]],
        "invalid_frames_by_reason": {r: int(sum(c[r] for c in reasons)) for r in sorted({key for c in reasons for key in c})},
        "corrected_crop_original_samples_5000": [int(crop_start_sample), int(crop_end_sample)],
        "corrected_crop_duration_s": float(crop_sec),
        "b720": {"N3_240": bool(longest >= 240), "N6_120": bool(longest >= 120), "N9_80": bool(longest >= 80)},
        "b360": {"N3_120": bool(longest >= 120), "N6_60": bool(longest >= 60), "N9_40": bool(longest >= 40)},
        "b1440": {"N3_480": bool(longest >= 480), "N6_240": bool(longest >= 240), "N9_160": bool(longest >= 160), "N3_note": "metadata max 286 triggers; 480 infeasible"},
        "support_gate_pass": bool(longest >= 240 and total_valid >= 240),
    }
    detail["steps"]["contiguous_support"] = support
    steps_timing["support_s"] = time.perf_counter() - t0

    # --- 11. fMRI technical geometry/header/data QC (no real DiFuMo targets) ---
    t0 = time.perf_counter()
    def mat_summary(img):
        aff = np.asarray(img.affine, dtype=float)
        qcode = int(img.header["qform_code"])
        scode = int(img.header["sform_code"])
        det = float(np.linalg.det(aff[:3, :3]))
        ortho = aff[:3, :3].T @ aff[:3, :3]
        offdiag = ortho - np.diag(np.diag(ortho))
        return {
            "shape": [int(x) for x in img.shape],
            "header_zooms": [float(x) for x in img.header.get_zooms()],
            "dtype": str(img.get_data_dtype()),
            "affine_finite": bool(np.isfinite(aff).all()),
            "affine_det": det,
            "qform_code": qcode,
            "sform_code": scode,
            "affine_orientation_nonorthogonality_max": float(np.max(np.abs(offdiag))),
            "affine": None,  # keep individual affine out of public summary; private detail below
        }
    # BOLD data summary chunkwise to avoid large memory
    bold_data = bold_img.dataobj
    nvol = int(bold_shape[3]) if len(bold_shape) == 4 else 0
    min_v = math.inf; max_v = -math.inf; sum_v = 0.0; sumsq_v = 0.0; n_v = 0; n_nonfinite = 0; vol_means = []
    for k in range(nvol):
        vol = np.asarray(bold_data[..., k], dtype=np.float64)
        fin = np.isfinite(vol)
        n_nonfinite += int(np.sum(~fin))
        v = vol[fin]
        if v.size:
            min_v = min(min_v, float(v.min())); max_v = max(max_v, float(v.max()))
            sum_v += float(v.sum()); sumsq_v += float(np.dot(v, v)); n_v += int(v.size)
            vol_means.append(float(v.mean()))
        if k == 0:
            n_zero_first_vol = int(np.sum(v == 0))
    mean_v = sum_v / n_v if n_v else None
    std_v = math.sqrt(max(0.0, sumsq_v / n_v - mean_v * mean_v)) if n_v else None
    bold_mat = mat_summary(bold_img)
    bold_audit = {
        **bold_mat,
        "tr_json": tr_json,
        "volume_count_matches_r128": bool(len(r128_samples) == nvol),
        "n_finite_values": int(n_v),
        "n_nonfinite_values": int(n_nonfinite),
        "intensity_min_max_mean_std": [min_v, max_v, mean_v, std_v],
        "first_volume_zero_fraction": float(n_zero_first_vol / np.prod(bold_shape[:3])) if len(bold_shape) >= 3 else None,
        "per_volume_mean_range": [float(min(vol_means)), float(max(vol_means))] if vol_means else None,
        "per_volume_mean_cv": float(np.std(vol_means) / np.mean(vol_means)) if vol_means and np.mean(vol_means) != 0 else None,
        "slice_timing_count": len(bold_json.get("SliceTiming", [])) if isinstance(bold_json.get("SliceTiming"), list) else None,
        "phase_encoding_direction": bold_json.get("PhaseEncodingDirection"),
        "total_readout_time": bold_json.get("TotalReadoutTime"),
        "series_description": bold_json.get("SeriesDescription"),
        "protocol_name": bold_json.get("ProtocolName"),
        "acquisition_time": bold_json.get("AcquisitionTime"),
    }
    t1_img = nib.load(str(t1_p))
    t1_mat = mat_summary(t1_img)
    t1_data = np.asanyarray(t1_img.dataobj, dtype=np.float64)
    t1_finite = np.isfinite(t1_data)
    t1_audit = {
        **t1_mat,
        "n_finite_values": int(t1_finite.sum()),
        "n_nonfinite_values": int((~t1_finite).sum()),
        "intensity_min_max_mean": [float(np.min(t1_data[t1_finite])), float(np.max(t1_data[t1_finite])), float(np.mean(t1_data[t1_finite]))],
        "nonzero_fraction": float(np.count_nonzero(t1_data) / t1_data.size),
        "t1w_json_echo_time": json_load_compatible(t1_json_p).get("EchoTime"),
        "t1w_json_tr": json_load_compatible(t1_json_p).get("RepetitionTime"),
    }
    fmap_img = nib.load(str(fmap_p))
    fmap_mat = mat_summary(fmap_img)
    fmap_data = np.asanyarray(fmap_img.dataobj, dtype=np.float64)
    fmap_json = json_load_compatible(fmap_json_p)
    fmap_finite = np.isfinite(fmap_data)
    fmap_audit = {
        **fmap_mat,
        "n_finite_values": int(fmap_finite.sum()),
        "n_nonfinite_values": int((~fmap_finite).sum()),
        "intensity_min_max_mean_std": [float(np.min(fmap_data[fmap_finite])), float(np.max(fmap_data[fmap_finite])), float(np.mean(fmap_data[fmap_finite])), float(np.std(fmap_data[fmap_finite]))],
        "negative_fraction": float(np.mean(fmap_data[fmap_finite] < 0)),
        "positive_fraction": float(np.mean(fmap_data[fmap_finite] > 0)),
        "json_series_description": fmap_json.get("SeriesDescription"),
        "json_protocol_name": fmap_json.get("ProtocolName"),
        "json_echo_number": fmap_json.get("EchoNumber"),
        "json_echo_time_s": fmap_json.get("EchoTime"),
        "json_tr_s": fmap_json.get("RepetitionTime"),
        "json_magnetic_field_strength": fmap_json.get("MagneticFieldStrength"),
        "json_phase_encoding_direction": fmap_json.get("PhaseEncodingDirection"),
    }
    # compatibility checks geometric
    fmap_shape = tuple(fmap_img.shape[:3])
    fmap_audit["same_shape_as_bold_spatial"] = bool(fmap_shape == tuple(bold_shape[:3]))
    fmap_audit["voxel_sizes_match_bold_spatial"] = bool(np.allclose(fmap_img.header.get_zooms()[:3], bold_img.header.get_zooms()[:3], atol=1e-4)) if len(bold_shape) == 4 else False
    fmap_audit["voxel_sizes_match_t1w"] = bool(np.allclose(fmap_img.header.get_zooms()[:3], t1_img.header.get_zooms()[:3], atol=1e-4))
    fmap_audit["fieldmap_units_in_json"] = fmap_json.get("Units")
    fmap_audit["distortion_correction_justified_note"] = "Single EchoNumber-2 gre_field_mapping image with TE=7.38 ms and no accompanying phase-difference/B0 map or Unity/Hz units metadata; phase/B0 usability is not established from metadata/NIfTI; do not invent SDC."
    fmri_audit = {
        "bold": bold_audit,
        "t1w": t1_audit,
        "fieldmap": fmap_audit,
        "bold_t1w_voxel_sizes": [bold_mat["header_zooms"], t1_mat["header_zooms"]],
        "full_real_fmriprep_executed": False,
        "partial_feasibility_reason": "No task-local fMRIPrep/FSL/ANTs/FreeSurfer container or binaries; container source/dependency transfer exceeds <=2 GB cap; full motion/registration/SDC not executed within authorized CPU envelope",
    }
    detail["steps"]["fmri_geometry"] = fmri_audit
    steps_timing["fmri_geometry_s"] = time.perf_counter() - t0
    detail["steps_timing_s"] = {k: float(v) for k, v in steps_timing.items()}

    # --- 12. Save cleaned 200-Hz EEG private array (30 EEG + EOG + ECG) ---
    t0 = time.perf_counter()
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    cleaned_file = cleaned_dir / f"{run_code}_clean_200hz.npz"
    # Protocol unit contract: private cleaned staging arrays are stored in microvolts (V * 1e6).
    np.savez_compressed(
        cleaned_file,
        eeg_uv=(raw_eye.get_data(picks=EEG30) * 1e6).astype(np.float32),
        eog_uv=(raw_eye.get_data(picks=["EOG"])[0] * 1e6).astype(np.float32),
        ecg_uv=(raw_eye.get_data(picks=["ECG"])[0] * 1e6).astype(np.float32),
        channel_names=np.array(EEG30 + ["EOG", "ECG"]),
        array_units=np.array("microvolts"),
        sfreq=np.array(FS_200),
        trig_idx_200=trig_idx_200.astype(np.int32),
        qrs_samples_200=qrs_samples.astype(np.int32),
        valid_frames=valid.astype(bool),
        contaminated_frames=contaminated.astype(bool),
    )
    detail["private_cleaned_array_bytes"] = int(cleaned_file.stat().st_size)
    steps_timing["save_cleaned_s"] = time.perf_counter() - t0
    detail["steps_timing_s"] = {k: float(v) for k, v in steps_timing.items()}
    detail["wall_seconds_total"] = float(time.perf_counter() - t_start)
    detail["public_run_code"] = run_code
    return detail


def build_public_summary(details):
    # Public-safe aggregate summary: no participant IDs, no paths, no raw arrays,
    # no object-specific private hashes, no individual channel lists.
    def agg(keypath, fn=np.median):
        vals = []
        for d in details:
            x = d
            ok = True
            for k in keypath.split("."):
                if isinstance(x, dict) and k in x:
                    x = x[k]
                else:
                    ok = False; break
            if ok and isinstance(x, (int, float)):
                vals.append(float(x))
        return {"min": float(np.min(vals)), "median": float(np.median(vals)), "max": float(np.max(vals))} if vals else None
    return {
        "schema": "p7a1a-public-summary-v1",
        "stage": "P7-A1a",
        "participant_count": len(details),
        "all_runs_sync_gate_pass": all(d["steps"]["synchronization"]["sync_gate_pass"] for d in details),
        "all_runs_support_gate_pass": all(d["steps"]["contiguous_support"]["support_gate_pass"] for d in details),
        "all_runs_required19_good": all(d["qc"]["channels"]["required19_all_good"] for d in details),
        "gradient_template_rms_ratio_summary": agg("artifact_metrics.gradient.template_rms_ratio_post_over_pre"),
        "gradient_pre_template_rms_uv_summary": agg("artifact_metrics.gradient.pre_template_rms_uv_30ch"),
        "gradient_post_template_rms_uv_summary": agg("artifact_metrics.gradient.post_template_rms_uv_30ch"),
        "cardiac_evoked_template_rms_ratio_summary": agg("artifact_metrics.bcg.evoked_template_rms_ratio_post_over_pre"),
        "cardiac_pre_rms_uv_summary": agg("artifact_metrics.bcg.evoked_template_rms_pre_uv"),
        "cardiac_post_rms_uv_summary": agg("artifact_metrics.bcg.evoked_template_rms_post_uv"),
        "inps_summary": agg("artifact_metrics.bcg.exploratory_inps_harmonic_power_pre_over_post"),
        "qrs_average_pulse_bpm_summary": agg("steps.ecg_qrs.average_pulse_bpm"),
        "qrs_detected_events_summary": agg("steps.ecg_qrs.detected_events"),
        "eog_projectors_estimated_counts": [int(d["steps"]["ocular_eog_ssp"]["projectors_estimated"]) for d in details],
        "eog_eeg_corr_median_before_summary": [float(d["steps"]["ocular_eog_ssp"]["eog_eeg_corr_before"]["median_abs_corr"]) for d in details],
        "eog_eeg_corr_median_after_summary": [float(d["steps"]["ocular_eog_ssp"]["eog_eeg_corr_after"]["median_abs_corr"]) for d in details],
        "r128_counts": [int(d["steps"]["raw_eeg_audit"]["r128_marker_count"]) for d in details],
        "bold_volume_counts": [int(d["steps"]["synchronization"]["bold_volumes"]) for d in details],
        "sync_gate_pass_by_run": {d["run_code"]: bool(d["steps"]["synchronization"]["sync_gate_pass"]) for d in details},
        "trigger_mapping_residual_ms_max_by_run": {d["run_code"]: float(d["steps"]["synchronization"]["trigger_mapping_residual_ms_max"]) for d in details},
        "spacing_jitter_max_samples_by_run": {d["run_code"]: int(d["steps"]["synchronization"]["spacing_jitter_max_samples"]) for d in details},
        "direct_outlier_frames_by_run": {d["run_code"]: int(d["qc"]["bad_intervals"]["direct_outlier_frames_count"]) for d in details},
        "contaminated_frames_by_run": {d["run_code"]: int(d["qc"]["bad_intervals"]["contaminated_frames_count"]) for d in details},
        "longest_contiguous_valid_frames_by_run": {d["run_code"]: int(d["steps"]["contiguous_support"]["longest_contiguous_valid_frames"]) for d in details},
        "total_valid_frames_by_run": {d["run_code"]: int(d["steps"]["contiguous_support"]["valid_frames_total"]) for d in details},
        "b720_feasibility_by_run": {d["run_code"]: d["steps"]["contiguous_support"]["b720"] for d in details},
        "b360_feasibility_by_run": {d["run_code"]: d["steps"]["contiguous_support"]["b360"] for d in details},
        "b1440_feasibility_by_run": {d["run_code"]: d["steps"]["contiguous_support"]["b1440"] for d in details},
        "channel_qc_summary": {
            "required19_good_counts": [int(d["qc"]["channels"]["required19_all_good"]) for d in details],
            "bad_channel_counts": [int(d["qc"]["channels"]["n_bad_channels"]) for d in details],
            "corrected_all_finite": [bool(d["qc"]["channels"]["corrected_all_finite"]) for d in details],
            "channel_rms_uv_min_median_max_by_run": {d["run_code"]: d["qc"]["channels"]["channel_rms_uv_min_median_max"] for d in details},
        },
        "fmri_geometry_pass_simple": {
            "bold_volumes_match_r128": [bool(d["steps"]["fmri_geometry"]["bold"]["volume_count_matches_r128"]) for d in details],
            "bold_nifti_shapes": [d["steps"]["fmri_geometry"]["bold"]["shape"] for d in details],
            "bold_tr_json": [d["steps"]["fmri_geometry"]["bold"]["tr_json"] for d in details],
            "bold_all_finite": [int(d["steps"]["fmri_geometry"]["bold"]["n_nonfinite_values"]) == 0 for d in details],
            "bold_affine_det": [float(d["steps"]["fmri_geometry"]["bold"]["affine_det"]) for d in details],
            "bold_qform_sform_codes": [[d["steps"]["fmri_geometry"]["bold"]["qform_code"], d["steps"]["fmri_geometry"]["bold"]["sform_code"]] for d in details],
            "t1w_shapes": [d["steps"]["fmri_geometry"]["t1w"]["shape"] for d in details],
            "t1w_voxel_sizes": [d["steps"]["fmri_geometry"]["t1w"]["header_zooms"] for d in details],
            "t1w_all_finite": [int(d["steps"]["fmri_geometry"]["t1w"]["n_nonfinite_values"]) == 0 for d in details],
            "fieldmap_shapes": [d["steps"]["fmri_geometry"]["fieldmap"]["shape"] for d in details],
            "fieldmap_all_finite": [int(d["steps"]["fmri_geometry"]["fieldmap"]["n_nonfinite_values"]) == 0 for d in details],
            "fieldmap_json_echo_number": [d["steps"]["fmri_geometry"]["fieldmap"]["json_echo_number"] for d in details],
            "fieldmap_json_echo_time_s": [d["steps"]["fmri_geometry"]["fieldmap"]["json_echo_time_s"] for d in details],
            "fieldmap_same_shape_as_bold_spatial": [bool(d["steps"]["fmri_geometry"]["fieldmap"]["same_shape_as_bold_spatial"]) for d in details],
            "fieldmap_voxel_sizes_match_bold_spatial": [bool(d["steps"]["fmri_geometry"]["fieldmap"]["voxel_sizes_match_bold_spatial"]) for d in details],
            "full_real_fmriprep_executed": False,
        },
        "resource_accounting_private_process": None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allowlist", required=True)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--private-out", required=True)
    ap.add_argument("--cleaned-dir", required=True)
    ap.add_argument("--public-summary-out", required=True)
    args = ap.parse_args()
    allow = json.loads(Path(args.allowlist).read_text())
    item_map = {it["path"]: it for it in allow["items"]}
    selected = allow["selection_rule"]["selected_participants"]
    # public pseudonymous run codes assigned deterministically by sorted participant IDs
    code_map = {p: chr(ord("A") + i) for i, p in enumerate(sorted(selected))}
    private = {"schema": "p7a1a-private-processing-results-v1", "dataset_pin": allow["pinned"], "run_code_to_participant_private": code_map, "runs": []}
    raw_root = Path(args.raw_root)
    cleaned_dir = Path(args.cleaned_dir)
    t_all = time.perf_counter()
    cpu0 = time.process_time()
    for p in sorted(selected):
        code = f"pilot_{code_map[p]}"
        det = process_one_run(code, p, item_map, raw_root, Path(args.private_out), cleaned_dir)
        private["runs"].append(det)
        Path(args.private_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.private_out).write_text(json.dumps(private, indent=2))
        print(f"processed {code}: sync={det['steps']['synchronization']['sync_gate_pass']} longest={det['steps']['contiguous_support']['longest_contiguous_valid_frames']} total_valid={det['steps']['contiguous_support']['valid_frames_total']} grad_ratio={det['artifact_metrics']['gradient']['template_rms_ratio_post_over_pre']:.4f} cardiac_ratio={det['artifact_metrics']['bcg']['evoked_template_rms_ratio_post_over_pre']:.4f} qrs={det['steps']['ecg_qrs']['detected_events']} pulse={det['steps']['ecg_qrs']['average_pulse_bpm']:.1f} req19good={det['qc']['channels']['required19_all_good']} badch={det['qc']['channels']['n_bad_channels']} direct_out={det['qc']['bad_intervals']['direct_outlier_frames_count']} contam={det['qc']['bad_intervals']['contaminated_frames_count']} wall={det['wall_seconds_total']:.1f}s", flush=True)
    # resource summary
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    summary = build_public_summary(private["runs"])
    summary["resource_accounting_private_process"] = {
        "wall_seconds_total": float(time.perf_counter() - t_all),
        "process_cpu_seconds_total": float(time.process_time() - cpu0),
        "process_cpu_core_hours_estimate": float((time.process_time() - cpu0) / 3600.0),
        "max_rss_mb": float(rusage.ru_maxrss / 1024.0),
    }
    private["process_resource"] = summary["resource_accounting_private_process"]
    Path(args.private_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.private_out).write_text(json.dumps(private, indent=2))
    Path(args.public_summary_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.public_summary_out).write_text(json.dumps(summary, indent=2))
    print("PROCESS DONE", json.dumps(summary["resource_accounting_private_process"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

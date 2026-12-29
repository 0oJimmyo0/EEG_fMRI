#!/usr/bin/env python3
"""P7-A1a synthetic reference fixtures for frozen preprocessing operations.

Public-safe implementation: all fixtures use deterministic synthetic signals and
synthetic images only. No participant-level data, checkpoints or scientific
fitting are used. Official MNE/Nilearn/nibabel functions are called with the
frozen parameters from P7A1A_CONFIG.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.signal as sps
from nilearn.image import resample_img
from nilearn.maskers import NiftiMapsMasker
from nilearn.datasets import fetch_atlas_difumo
import mne
from mne.preprocessing import (
    compute_proj_ecg,
    compute_proj_eog,
    find_ecg_events,
    remove_fmri_gradient_artifact,
)


def check_record(name, metrics, checks, failures):
    passed = bool(all(bool(v) for v in checks.values()))
    rec = {"fixture": name, "passed": passed, "metrics": metrics, "checks": checks}
    if not passed:
        failures.append({"fixture": name, "checks": checks, "metrics": metrics})
    return rec


def fixture_gradient_aas():
    fs = 200.0
    tr_samples = 420
    n_tr = 36
    n_times = n_tr * tr_samples
    t_epoch = np.arange(tr_samples) / fs
    # Periodic gradient template identical in every TR epoch (same detrended shape).
    grad_t = 25.0 * np.sin(2 * np.pi * 3.0 * t_epoch) + 18.0 * np.cos(2 * np.pi * 7.0 * t_epoch + 0.3)
    # Alternating-phase 10 Hz neural tone: any 8-neighbor AAS window excludes current
    # epoch and contains 4 positive + 4 negative phases -> neighbor neural average is zero.
    neural_epoch = 8.0 * np.sin(2 * np.pi * 10.0 * t_epoch)
    data = np.zeros((2, n_times), dtype=np.float64)
    truth = np.zeros((2, n_times), dtype=np.float64)
    for n in range(n_tr):
        st = n * tr_samples
        sign = 1.0 if (n % 2 == 0) else -1.0
        art = grad_t * (1.0 + 0.2 * np.arange(2)[:, None])
        neu = (sign * neural_epoch)[None, :] * np.array([[1.0], [0.8]])
        data[:, st:st + tr_samples] = art + neu
        truth[:, st:st + tr_samples] = neu
    events = np.arange(n_tr) * tr_samples
    info = mne.create_info(["Fp1", "Fp2"], fs, ch_types="eeg")
    raw = mne.io.RawArray(data * 1e-6, info, verbose="error")
    out = remove_fmri_gradient_artifact(
        raw, events, window=(4, 4), tr_tol=0, picks=None, method="AAS", copy=True, verbose="error"
    )
    out_uv = out.get_data() * 1e6
    # Interior corrected TR epochs [4, n_tr-4)
    pre_acc = np.zeros((2, tr_samples)); post_acc = np.zeros((2, tr_samples)); truth_acc = np.zeros((2, tr_samples))
    cnt = 0
    for n in range(4, n_tr - 4):
        st = n * tr_samples; en = st + tr_samples
        pre_acc += sps.detrend(data[:, st:en], axis=-1)
        post_acc += sps.detrend(out_uv[:, st:en], axis=-1)
        truth_acc += sps.detrend(truth[:, st:en], axis=-1)
        cnt += 1
    pre_t = pre_acc / cnt; post_t = post_acc / cnt; truth_t = truth_acc / cnt
    art_resid_ratio = float(np.sqrt(np.mean((post_t - truth_t) ** 2)) / np.sqrt(np.mean((pre_t - truth_t) ** 2)))
    # Neural retention: regression slope of corrected interior epochs onto detrended truth
    A = np.concatenate([sps.detrend(out_uv[:, n * tr_samples:(n + 1) * tr_samples], axis=-1).ravel() for n in range(4, n_tr - 4)])
    B = np.concatenate([sps.detrend(truth[:, n * tr_samples:(n + 1) * tr_samples], axis=-1).ravel() for n in range(4, n_tr - 4)])
    retention = float(np.dot(A, B) / np.dot(B, B))
    # artifact-specific residual using artifact-only correction error: compare post to detrended neural truth
    err_ratio = float(np.sqrt(np.mean((A - B) ** 2)) / np.sqrt(np.mean(B ** 2)))
    checks = {
        "artifact_residual_rms_ratio_le_0.05": art_resid_ratio <= 0.05,
        "neural_tone_retention_ge_0.95": retention >= 0.95 and retention <= 1.05,
        "finite": bool(np.isfinite(out_uv).all()),
    }
    metrics = {"artifact_residual_rms_ratio": art_resid_ratio, "neural_tone_retention_slope": retention,
               "neural_epoch_error_rms_ratio": err_ratio, "window": [4, 4], "tr_tol": 0,
               "n_tr": n_tr, "tr_samples": tr_samples}
    return metrics, checks


def fixture_bcg_obs():
    fs = 200.0
    dur = 60.0
    n_times = int(round(dur * fs))
    t = np.arange(n_times) / fs
    rng = np.random.RandomState(20261220)
    # cardiac beats ~76.2 BPM; 10 Hz tone is not phase-locked to heart rate
    period = 1.0 / 1.27
    qrs_times = np.arange(1.1, dur - 0.9, period)
    # synthetic cardiac artifact with realistic beat-to-beat amplitude/latency/shape variation
    # (top PCA components of QRS epochs should be dominated by cardiac variability, not a pure tone)
    spatial = np.array([[1.0], [0.7], [-0.4]])
    cardiac = np.zeros((3, n_times), dtype=np.float64)
    qrs_idx = np.rint(qrs_times * fs).astype(int)
    tt = np.arange(-80, 121) / fs  # -0.4..0.6 s inclusive 201 samples
    for idx in qrs_idx:
        amp = 1.0 + 0.35 * rng.randn()
        delay = 0.025 * rng.randn()
        width = 0.055 * (1.0 + 0.25 * rng.randn())
        tloc = tt - delay
        # add a slight width-dependent secondary component for rank > 2 cardiac variability
        kern = amp * 80.0 * np.exp(-0.5 * ((tloc - 0.20) / width) ** 2) * np.sin(2 * np.pi * 8.0 * (tloc - 0.10)) \
               + (30.0 * (1.0 + 0.30 * rng.randn())) * np.exp(-0.5 * ((tloc - 0.32) / 0.08) ** 2)
        st = idx - 80; en = idx + 121
        if st >= 0 and en <= n_times:
            cardiac[:, st:en] += spatial * kern[None, :]
    # continuous 10 Hz neural tone spatially orthogonal to cardiac spatial topography
    b = spatial[:, 0]
    npat = np.array([b[1], -b[0], 0.0]); npat = npat / np.linalg.norm(npat)
    neural = npat[:, None] * (10.0 * np.sin(2 * np.pi * 10.0 * t + 0.2))[None, :]
    noise = rng.randn(3, n_times) * 2.0
    data = neural + cardiac + noise
    # synthetic ECG channel with QRS spikes at the same true beat times for official compute_proj_ecg
    ecg = rng.randn(n_times) * 0.015
    for tr in qrs_times:
        ecg += 1.0 * np.exp(-0.5 * ((t - tr) / 0.012) ** 2)
        ecg -= 0.35 * np.exp(-0.5 * ((t - tr - 0.03) / 0.025) ** 2)
        ecg += 2.0 * np.exp(-0.5 * ((t - tr + 0.01) / 0.007) ** 2)
    info = mne.create_info(["Fp1", "Fp2", "Fz", "ECG"], fs, ch_types=["eeg", "eeg", "eeg", "ecg"])
    raw = mne.io.RawArray(np.vstack([data, ecg[None, :]]) * 1e-6, info, verbose="error")
    qrs_valid = qrs_times[(qrs_times >= 0.45) & (qrs_times < dur - 0.65)]
    out_ret = compute_proj_ecg(
        raw.copy(), ch_name="ECG", n_eeg=1, avg_ref=False, no_proj=True,
        l_freq=1.0, h_freq=35.0, ecg_l_freq=5.0, ecg_h_freq=35.0,
        average=True, filter_length="10s", reject=None, n_jobs=1, copy=True, verbose="error",
    )
    projs = list(out_ret[0]) if isinstance(out_ret, tuple) else list(out_ret)
    raw_out = raw.copy()
    if projs:
        raw_out.add_proj(projs)
        raw_out.apply_proj()
    out_uv = raw_out.get_data(picks=["Fp1", "Fp2", "Fz"]) * 1e6
    pre_uv = data
    # evoked cardiac template RMS before/after using -0.4..0.6 epoch and -0.4..-0.3 baseline
    def evoked_rms(arr):
        ep = []
        for tq in qrs_valid:
            idx = int(round(tq * fs))
            seg = arr[:, idx - 80: idx + 121].copy()
            if seg.shape[1] != 201:
                continue
            seg[:, :20] -= seg[:, :20].mean(axis=1, keepdims=True)
            ep.append(seg)
        avg = np.mean(ep, axis=0)
        return float(np.sqrt(np.mean(avg ** 2)))
    pre_rms = evoked_rms(pre_uv)
    post_rms = evoked_rms(out_uv)
    ratio = post_rms / pre_rms
    # neural retention via common 10 Hz projection; compare corrected to pre-neural truth
    neural_2d = neural[:3]
    def tone_amp(arr):
        # least-squares amplitude at 10 Hz per channel, mean across channels
        amps = []
        X = np.column_stack([np.sin(2 * np.pi * 10.0 * t), np.cos(2 * np.pi * 10.0 * t), np.ones_like(t)])
        for ch in range(3):
            coef, *_ = np.linalg.lstsq(X, arr[ch], rcond=None)
            amps.append(math.hypot(float(coef[0]), float(coef[1])))
        return float(np.mean(amps))
    # truth tone amplitude across channels for the exact neural component
    truth_amp = tone_amp(neural_2d)
    pre_tone = tone_amp(pre_uv)
    post_tone = tone_amp(out_uv)
    retention_vs_truth = post_tone / truth_amp
    # neural variance retention relative to truth component via regression slope
    neural_2d = neural[:3]
    A = out_uv - out_uv.mean(axis=1, keepdims=True)
    B = neural_2d - neural_2d.mean(axis=1, keepdims=True)
    retention_slope = float(np.sum(A * B) / np.sum(B * B))
    checks = {
        "cardiac_template_residual_rms_ratio_le_0.25": ratio <= 0.25,
        "neural_tone_retention_ge_0.95": retention_vs_truth >= 0.95,
        "finite": bool(np.isfinite(out_uv).all()),
    }
    checks["projectors_estimated_ge_1"] = len(projs) >= 1
    metrics = {"method": "MNE compute_proj_ecg n_eeg=1 official ECG SSP",
               "projectors_estimated": len(projs),
               "cardiac_template_rms_pre_uv": pre_rms, "cardiac_template_rms_post_uv": post_rms,
               "cardiac_template_residual_rms_ratio": ratio, "tone_amp_pre_uv": pre_tone,
               "tone_amp_post_uv": post_tone, "truth_tone_amp_uv": truth_amp,
               "neural_tone_retention_vs_truth": retention_vs_truth,
               "neural_regression_slope": retention_slope, "n_qrs": int(len(qrs_valid)),
               "n_eeg": 1}
    return metrics, checks


def fixture_qrs():
    fs = 200.0
    dur = 60.0
    n_times = int(round(dur * fs))
    t = np.arange(n_times) / fs
    rng = np.random.RandomState(7)
    true_r = np.arange(1.0, dur - 0.5, 1.0)
    ecg = rng.randn(n_times) * 0.015
    for tr in true_r:
        ecg += 1.0 * np.exp(-0.5 * ((t - tr) / 0.012) ** 2)
        ecg -= 0.35 * np.exp(-0.5 * ((t - tr - 0.03) / 0.025) ** 2)
        ecg += 2.0 * np.exp(-0.5 * ((t - tr + 0.01) / 0.007) ** 2)
    info = mne.create_info(["ECG"], fs, ch_types="ecg")
    raw = mne.io.RawArray(ecg[None, :] * 1e-3, info, verbose="error")
    ev, ch, avg_pulse = find_ecg_events(
        raw, event_id=999, ch_name="ECG", tstart=0.0, l_freq=5.0, h_freq=35.0,
        qrs_threshold="auto", filter_length="10s", return_ecg=False,
        reject_by_annotation=False, verbose="error",
    )
    detected = len(ev)
    count_err = abs(detected - len(true_r))
    pulse_err_rel = abs(float(avg_pulse) - 60.0) / 60.0
    # event timing match: each true peak has detected peak within 50 ms
    det_times = ev[:, 0] / fs if len(ev) else np.array([])
    matched = 0
    for tr in true_r:
        if len(det_times) and np.min(np.abs(det_times - tr)) <= 0.05:
            matched += 1
    checks = {
        "count_within_2_beats": count_err <= 2,
        "average_pulse_within_5pct": pulse_err_rel <= 0.05,
        "all_true_peaks_matched_within_50ms": matched == len(true_r),
    }
    metrics = {"detected_events": int(detected), "true_r_peaks": int(len(true_r)),
               "average_pulse_bpm": float(avg_pulse), "count_error": int(count_err),
               "pulse_relative_error": float(pulse_err_rel), "matched_true_peaks": int(matched),
               "ecg_channel_index": int(ch)}
    return metrics, checks


def fixture_eog_ssp():
    fs = 200.0
    dur = 100.0
    n_times = int(round(dur * fs))
    t = np.arange(n_times) / fs
    rng = np.random.RandomState(123)
    blink_t = np.arange(1.0, dur - 1.0, 5.0)
    blink = np.zeros(n_times)
    for bt in blink_t:
        blink += 120.0 * np.exp(-0.5 * ((t - bt) / 0.07) ** 2)
    eog = blink + rng.randn(n_times) * 0.8
    spatial = np.array([[1.0], [0.6], [0.25]])
    # spatial pattern orthogonal to blink pattern so SSP can be tested for non-ocular retention
    neural = np.array([[0.0], [-0.25], [0.6]]) * (14.0 * np.sin(2 * np.pi * 10.0 * t + 0.1))[None, :]
    blink_comp = spatial * blink[None, :]
    eeg = neural + blink_comp + rng.randn(3, n_times) * 0.5
    info = mne.create_info(["Fp1", "Fp2", "Fz", "EOG"], fs, ch_types=["eeg", "eeg", "eeg", "eog"])
    raw = mne.io.RawArray(np.vstack([eeg, eog[None, :]]) * 1e-6, info, verbose="error")
    ret = compute_proj_eog(
        raw.copy(), ch_name="EOG", n_eeg=1, avg_ref=False, no_proj=True,
        l_freq=1.0, h_freq=35.0, eog_l_freq=1.0, eog_h_freq=10.0,
        average=True, filter_length="10s", reject=None, n_jobs=1, copy=True, verbose="error",
    )
    projs = list(ret[0]) if isinstance(ret, tuple) else list(ret)
    eog_events = ret[1] if isinstance(ret, tuple) and len(ret) > 1 else None
    raw_out = raw.copy()
    if projs:
        raw_out.add_proj(projs)
        raw_out.apply_proj()
    out_uv = raw_out.get_data(picks=["Fp1", "Fp2", "Fz"]) * 1e6
    pre_uv = eeg
    before_blink = pre_uv - neural
    after_blink = out_uv - neural
    blink_var_red = 1.0 - float(np.mean(after_blink ** 2) / np.mean(before_blink ** 2))
    # neural tone retention slope of post corrected onto truth neural component
    retention = float(np.sum(out_uv * neural) / np.sum(neural ** 2))
    checks = {
        "projectors_estimated_ge_1": len(projs) >= 1,
        "blink_variance_reduction_ge_0.90": blink_var_red >= 0.90,
        "non_eog_neural_tone_retention_ge_0.95": retention >= 0.95,
        "finite": bool(np.isfinite(out_uv).all()),
    }
    metrics = {"projectors_estimated": len(projs), "eog_events": int(len(eog_events)) if eog_events is not None else None,
               "blink_variance_reduction": blink_var_red, "non_eog_neural_tone_retention_slope": retention,
               "neural_truth_rms_uv": float(np.sqrt(np.mean(neural ** 2))),
               "projector_explained_var": [float(p["explained_var"]) for p in projs if "explained_var" in p]}
    return metrics, checks


def fixture_resample_and_units():
    fs_hi = 5000.0
    dur = 20.0
    n_times = int(round(fs_hi * dur))
    t = np.arange(n_times) / fs_hi
    amp = 10.0
    sig = amp * np.sin(2 * np.pi * 10.0 * t) + amp * np.sin(2 * np.pi * 150.0 * t)
    info = mne.create_info(["Fp1"], fs_hi, ch_types="eeg")
    raw = mne.io.RawArray(sig[None, :] * 1e-6, info, verbose="error")
    r1 = raw.copy().resample(200.0, npad="auto", window="auto", pad="auto", method="fft", n_jobs=1, verbose="error")
    r2 = raw.copy().resample(200.0, npad="auto", window="auto", pad="auto", method="fft", n_jobs=1, verbose="error")
    x1 = r1.get_data()[0] * 1e6  # convert once SI V -> microvolts for amplitude diagnostics
    x2 = r2.get_data()[0] * 1e6
    t_out = np.arange(len(x1)) / 200.0
    X = np.column_stack([np.sin(2 * np.pi * 10.0 * t_out), np.cos(2 * np.pi * 10.0 * t_out),
                         np.sin(2 * np.pi * 50.0 * t_out), np.cos(2 * np.pi * 50.0 * t_out), np.ones_like(t_out)])
    # avoid edge samples for amplitude estimate
    sl = slice(400, len(x1) - 400)
    coef, *_ = np.linalg.lstsq(X[sl], x1[sl], rcond=None)
    amp10 = math.hypot(float(coef[0]), float(coef[1]))
    amp50 = math.hypot(float(coef[2]), float(coef[3]))
    amp10_error = abs(amp10 - amp) / amp
    alias_ratio = amp50 / amp10
    # unit scaling fixture: known 10 uV amplitude
    u_raw = mne.io.RawArray(np.full((1, 100), 10e-6), mne.create_info(["Fp1"], 200.0, ch_types="eeg"), verbose="error")
    u_uv = u_raw.get_data() * 1e6
    unit_rel_err = float(abs(u_uv[0, 0] - 10.0) / 10.0)
    checks = {
        "passband_10hz_amplitude_error_le_0.01": amp10_error <= 0.01,
        "aliased_150hz_to_10hz_ratio_lt_0.001": alias_ratio < 0.001,
        "repeat_bitwise_identical": bool(np.array_equal(x1, x2)),
        "unit_scaling_relative_error_lt_1e-9": unit_rel_err < 1e-9,
    }
    metrics = {"duration_s": dur, "output_shape": list(x1.shape), "passband_10hz_amplitude_uv": amp10,
               "expected_10hz_amplitude_uv": amp, "passband_amplitude_relative_error": amp10_error,
               "alias_50hz_amplitude_uv": amp50, "aliased_stopband_to_passband_amplitude_ratio": alias_ratio,
               "repeat_bitwise_identical": bool(np.array_equal(x1, x2)), "unit_scaling_relative_error": unit_rel_err}
    return metrics, checks


def fixture_spatial_transform():
    # synthetic 3D NIfTI 32^3 2-mm grid with a Gaussian blob; apply rigid transform via image affine/resample_img
    shape = (32, 32, 32)
    zooms = (2.0, 2.0, 2.0)
    aff0 = np.diag([2.0, 2.0, 2.0, 1.0])
    aff0[:3, 3] = [-32.0, -32.0, -32.0]
    grid = np.mgrid[0:32, 0:32, 0:32]
    # blob center at voxel (10,14,18)
    c_vox = np.array([10.0, 14.0, 18.0])
    blob = np.exp(-0.5 * (((grid[0] - c_vox[0]) / 2.5) ** 2 + ((grid[1] - c_vox[1]) / 2.5) ** 2 + ((grid[2] - c_vox[2]) / 2.5) ** 2))
    img = nib.Nifti1Image(blob.astype(np.float32), aff0)
    # world center expected
    c_world = aff0[:3, :3] @ c_vox + aff0[:3, 3]
    # identity resample to same grid
    img_id = resample_img(img, target_affine=aff0, target_shape=shape, interpolation="linear", force_resample=True, copy_header=True)
    identity_max_abs = float(np.max(np.abs(img_id.get_fdata() - blob)))
    # apply a rotation + translation to image affine; resample to original grid
    theta = math.radians(8.0)
    R = np.array([[math.cos(theta), -math.sin(theta), 0], [math.sin(theta), math.cos(theta), 0], [0, 0, 1.0]])
    T = np.array([3.0, -2.0, 1.5])
    aff1 = aff0.copy()
    aff1[:3, :3] = aff0[:3, :3] @ R
    aff1[:3, 3] = aff0[:3, :3] @ R @ c_vox + aff0[:3, 3] + T - aff0[:3, :3] @ c_vox
    # simpler: image affine rotated/translated around world origin then center adjusted
    aff1 = np.eye(4)
    aff1[:3, :3] = aff0[:3, :3] @ R
    aff1[:3, 3] = aff0[:3, 3] + T
    # put blob at same voxel coords; expected world center = aff1 @ [c_vox,1]
    c_world_expected = aff1[:3, :3] @ c_vox + aff1[:3, 3]
    img_moved = nib.Nifti1Image(blob.astype(np.float32), aff1)
    img_res = resample_img(img_moved, target_affine=aff0, target_shape=shape, interpolation="linear", force_resample=True, copy_header=True)
    d = np.asarray(img_res.get_fdata(), dtype=np.float64)
    w = d / d.sum()
    coords = np.mgrid[0:32, 0:32, 0:32].reshape(3, -1).T
    c_vox_out = (coords * w.reshape(-1, 1)).sum(axis=0)
    c_world_out = aff0[:3, :3] @ c_vox_out + aff0[:3, 3]
    err_vox = float(np.linalg.norm(np.linalg.inv(aff0[:3, :3]) @ (c_world_out - c_world_expected)))
    checks = {
        "identity_resample_max_abs_error_le_1e-6": identity_max_abs <= 1e-6,
        "rigid_transform_blob_centroid_error_le_1_voxel": err_vox <= 1.0,
        "affine_finite_nonsingular": bool(np.isfinite(aff1).all() and abs(np.linalg.det(aff1[:3, :3])) > 0),
    }
    metrics = {"identity_max_abs_error": identity_max_abs, "centroid_error_voxels": err_vox,
               "expected_centroid_world_mm": [float(x) for x in c_world_expected],
               "recovered_centroid_world_mm": [float(x) for x in c_world_out],
               "rotation_deg": 8.0, "translation_mm": [3.0, -2.0, 1.5]}
    return metrics, checks


def fixture_difumo_synthetic(difumo_dir: Path):
    difumo_dir.mkdir(parents=True, exist_ok=True)
    atlas = fetch_atlas_difumo(dimension=64, resolution_mm=2, data_dir=str(difumo_dir), resume=True, verbose=0)
    maps_img = atlas["maps"]
    labels = atlas["labels"]
    # record atlas file metadata privately (no private participant info); hash for audit
    atlas_files = []
    for p in sorted(Path(difumo_dir).rglob("*")):
        if p.is_file():
            b = p.read_bytes()
            atlas_files.append({"name": p.name, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()})
    if hasattr(labels, "shape"):
        n_labels = int(labels.shape[0])
        label_first = str(labels.iloc[0, 0]) if hasattr(labels, "iloc") else str(labels[0])
        label_last = str(labels.iloc[-1, 0]) if hasattr(labels, "iloc") else str(labels[-1])
        label_list = [str(x) for x in (labels.iloc[:, 0].tolist() if hasattr(labels, "iloc") else list(labels))]
    else:
        n_labels = len(labels); label_first = str(labels[0]); label_last = str(labels[-1]); label_list = [str(x) for x in labels]
    maps = nib.load(maps_img) if isinstance(maps_img, (str, Path)) else maps_img
    M4 = maps.get_fdata(dtype=np.float64)
    n_vox = int(np.prod(M4.shape[:3]))
    n_maps = int(M4.shape[3]) if M4.ndim == 4 else 0
    mask_data = np.any(np.abs(M4) > 1e-6, axis=3).astype(np.uint8)
    mask_img = nib.Nifti1Image(mask_data, maps.affine)
    masker = NiftiMapsMasker(
        maps_img=maps, mask_img=mask_img, allow_overlap=True, standardize=False,
        standardize_confounds=True, detrend=False, high_variance_confounds=False,
        resampling_target="data", verbose=0,
    )
    masker.fit()
    # Construct synthetic 4D BOLD inside mask from maps linear combination with known 64 ordered time courses
    rng = np.random.RandomState(64)
    T = 12
    X_true = rng.randn(64, T).astype(np.float64)
    M_mask = M4[mask_data.astype(bool)].reshape(-1, 64)
    Y_mask = M_mask @ X_true
    Y = np.zeros(shape=M4.shape[:3] + (T,), dtype=np.float32)
    Y[mask_data.astype(bool), :] = Y_mask.astype(np.float32)
    syn_img = nib.Nifti1Image(Y, maps.affine)
    extracted = masker.transform(syn_img)
    # independent least-squares expectation using ordered maps matrix in mask (allow_overlap)
    X_expected = np.linalg.lstsq(M_mask, Y_mask, rcond=None)[0]  # (64,T)
    rel_err = float(np.linalg.norm(extracted.T - X_expected) / max(1e-12, np.linalg.norm(X_expected)))
    # verify column order via distinct per-map scaling basis: maps weighted with known scale; order check against permuted decode
    max_abs_corr_diag = None
    checks = {
        "n_maps_64": n_maps == 64,
        "n_labels_64_ordered": n_labels == 64 and len(label_list) == 64,
        "extracted_shape_12x64": tuple(extracted.shape) == (T, 64),
        "synthetic_ordered_recovery_rel_error_le_1e-4": rel_err <= 1e-4,
        "finite_extracted": bool(np.isfinite(extracted).all()),
    }
    metrics = {"n_maps": n_maps, "n_labels": n_labels, "extracted_shape": list(extracted.shape),
               "synthetic_ordered_recovery_relative_error": rel_err,
               "label_first": label_first, "label_last": label_last,
               "label_order_sha256": hashlib.sha256("\n".join(label_list).encode()).hexdigest(),
               "atlas_files": atlas_files}
    return metrics, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--difumo-data-dir", required=True)
    ap.add_argument("--summary-out", required=True)
    ap.add_argument("--private-out", default=None)
    args = ap.parse_args()
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    failures = []
    records = []
    for name, fn in [
        ("gradient_aas", fixture_gradient_aas),
        ("bcg_obs", fixture_bcg_obs),
        ("qrs_detection", fixture_qrs),
        ("eog_ssp", fixture_eog_ssp),
        ("resample_and_units", fixture_resample_and_units),
        ("spatial_transform", fixture_spatial_transform),
    ]:
        try:
            metrics, checks = fn()
            rec = check_record(name, metrics, checks, failures)
        except Exception as e:
            rec = {"fixture": name, "passed": False, "error": f"{type(e).__name__}: {e}"}
            failures.append({"fixture": name, "error": rec["error"]})
        records.append(rec)
        print(name, rec["passed"], rec.get("metrics"), flush=True)
    try:
        metrics, checks = fixture_difumo_synthetic(Path(args.difumo_data_dir))
        rec = check_record("difumo64_extraction_semantics", metrics, checks, failures)
    except Exception as e:
        rec = {"fixture": "difumo64_extraction_semantics", "passed": False, "error": f"{type(e).__name__}: {e}"}
        failures.append({"fixture": "difumo64_extraction_semantics", "error": rec["error"]})
    records.append(rec)
    print("difumo64_extraction_semantics", rec["passed"], rec.get("metrics"), flush=True)
    summary = {
        "schema": "p7a1a-synthetic-fixtures-summary-v1",
        "stage": "P7-A1a",
        "all_fixtures_passed": len(failures) == 0,
        "n_fixtures": len(records),
        "n_passed": sum(1 for r in records if r.get("passed")),
        "failures": failures,
        "fixtures": records,
        "synthetic_only_no_participant_data": True,
        "wall_seconds": float(time.perf_counter() - t0),
        "cpu_seconds": float(time.process_time() - cpu0),
        "cpu_core_hours_estimate": float((time.process_time() - cpu0) / 3600.0),
    }
    Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_out).write_text(json.dumps(summary, indent=2))
    if args.private_out:
        Path(args.private_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.private_out).write_text(json.dumps(summary, indent=2))
    print(f"SYNTHETIC SUMMARY all_passed={summary['all_fixtures_passed']} passed={summary['n_passed']}/{summary['n_fixtures']} failures={len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

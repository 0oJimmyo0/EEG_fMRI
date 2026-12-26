#!/usr/bin/env python3
"""Independent synthetic forensic probes for P7-R0 (synthetic data only).

Requires MNE-Python 1.13.2 (the P7-A1a pinned implementation version);
run with the task-local/scratch environment containing MNE 1.13.2.
No participant data, private paths, checkpoints or model fitting are used.
Prints deterministic JSON; output is mirrored in P7R0_SYNTHETIC_AUDIT_RESULTS.json.
"""
import json, math
import numpy as np
import scipy.signal as sps
import mne
mne.set_log_level("ERROR")
from mne.preprocessing import compute_proj_ecg, apply_pca_obs

FS = 200.0
DUR = 120.0
N = int(round(DUR * FS))
t = np.arange(N) / FS

rng = np.random.RandomState(20261221)
# R peaks ~72 BPM
qrs_times = np.arange(1.0, DUR - 0.8, 1.0 / 1.20)
qrs_idx = np.rint(qrs_times * FS).astype(int)

# orthonormal spatial patterns over 8 EEG channels
Q, _ = np.linalg.qr(rng.randn(8, 8))
v_fast = Q[:, 0]
v_slow = Q[:, 1]
v_second = Q[:, 2]
v_neural = Q[:, 3]

tt = np.arange(-40, 81) / FS  # -0.2..0.4 s, 121 samples
# in-band (1-35 Hz) fast cardiac kernel, amplitude 80 uV at R peak
k_fast = 80.0 * np.exp(-0.5 * ((tt - 0.06) / 0.03) ** 2) * np.sin(2 * np.pi * 7.0 * (tt - 0.02))
# slow (<1 Hz) component spanning wider window, amplitude 35 uV
tt2 = np.arange(-80, 121) / FS  # -0.4..0.6 s, 201 samples
k_slow = 35.0 * np.exp(-0.5 * ((tt2 - 0.10) / 0.18) ** 2)
# second in-band component (multi-rank BCG), amplitude 45 uV
k_second = 45.0 * np.exp(-0.5 * ((tt - 0.20) / 0.05) ** 2) * np.sin(2 * np.pi * 11.0 * (tt - 0.05))

cardiac_fast = np.zeros((8, N))
cardiac_slow = np.zeros((8, N))
for idx in qrs_idx:
    # fast in-band component
    st, en = idx - 40, idx + 81
    if st >= 0 and en <= N:
        amp = 1.0 + 0.25 * rng.randn()
        cardiac_fast[:, st:en] += np.outer(v_fast, amp * k_fast)
        # second in-band (multi-rank) component
        amp2 = 1.0 + 0.25 * rng.randn()
        cardiac_fast[:, st:en] += np.outer(v_second, amp2 * k_second)
    # slow component
    st2, en2 = idx - 80, idx + 121
    if st2 >= 0 and en2 <= N:
        amp3 = 1.0 + 0.20 * rng.randn()
        cardiac_slow[:, st2:en2] += np.outer(v_slow, amp3 * k_slow)

neural10 = np.outer(v_neural, 10.0 * np.sin(2 * np.pi * 10.0 * t + 0.3))

# ECG channel with QRS spikes
ecg = rng.randn(N) * 0.015
for tr in qrs_times:
    ecg += 1.0 * np.exp(-0.5 * ((t - tr) / 0.012) ** 2)
    ecg -= 0.35 * np.exp(-0.5 * ((t - tr - 0.03) / 0.025) ** 2)
    ecg += 2.0 * np.exp(-0.5 * ((t - tr + 0.01) / 0.007) ** 2)

names8 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"]


def evoked_metric(arr, qrs_t, tmin, tmax, bl):
    pre = int(round(-tmin * FS))
    post = int(round(tmax * FS))
    epochs = []
    for tq in qrs_t:
        idx = int(round(tq * FS))
        st, en = idx - pre, idx + post + 1
        if st < 0 or en > arr.shape[1]:
            continue
        seg = arr[:, st:en].copy()
        if bl is not None:
            b0, b1 = bl
            i0 = int(round((b0 - tmin) * FS))
            i1 = int(round((b1 - tmin) * FS))
            if i1 <= i0:
                i1 = i0 + 1
            seg -= seg[:, i0:i1].mean(axis=1, keepdims=True)
        epochs.append(seg)
    avg = np.mean(epochs, axis=0)
    return float(np.sqrt(np.mean(avg ** 2))), len(epochs)


def make_raw(eeg_uv, ecg_uv, ch_names):
    info = mne.create_info(ch_names + ["ECG"], FS, ch_types=["eeg"] * len(ch_names) + ["ecg"], verbose="error")
    data = np.vstack([eeg_uv, ecg_uv[None, :]]) * 1e-6
    return mne.io.RawArray(data, info, verbose="error")


def run_ssp_case(cardiac, label):
    noise = rng.randn(8, N) * 1.5
    pre = cardiac + neural10 + noise
    raw = make_raw(pre, ecg, names8)
    out = compute_proj_ecg(raw.copy(), ch_name="ECG", n_eeg=1, avg_ref=False, no_proj=True,
                           l_freq=1.0, h_freq=35.0, ecg_l_freq=5.0, ecg_h_freq=35.0,
                           average=True, filter_length="10s", reject=None, n_jobs=1, copy=True, verbose="error")
    projs = list(out[0]) if isinstance(out, tuple) else list(out)
    raw_out = raw.copy()
    if projs:
        raw_out.add_proj(projs)
        raw_out.apply_proj()
    post = raw_out.get_data(picks=names8) * 1e6
    qrs_valid = qrs_times[(qrs_times >= 0.45) & (qrs_times < DUR - 0.65)]
    pre_bb, ne = evoked_metric(pre, qrs_valid, -0.4, 0.6, (-0.4, -0.3))
    post_bb, _ = evoked_metric(post, qrs_valid, -0.4, 0.6, (-0.4, -0.3))
    # matched estimation domain: 1-35 Hz FIR (same band/window as compute_proj_ecg)
    raw_pre_f = make_raw(pre, ecg, names8).filter(1.0, 35.0, picks=names8, verbose="error")
    raw_post_f = make_raw(post, ecg, names8).filter(1.0, 35.0, picks=names8, verbose="error")
    pre_f = raw_pre_f.get_data(picks=names8) * 1e6
    post_f = raw_post_f.get_data(picks=names8) * 1e6
    pre_m, _ = evoked_metric(pre_f, qrs_valid, -0.2, 0.4, None)
    post_m, _ = evoked_metric(post_f, qrs_valid, -0.2, 0.4, None)
    # neural tone amplitude via least squares at 10 Hz per channel, mean over truth-pattern channels / total
    X = np.column_stack([np.sin(2 * np.pi * 10.0 * t), np.cos(2 * np.pi * 10.0 * t), np.ones_like(t)])
    def tone_amp(arr):
        coef, *_ = np.linalg.lstsq(X, arr.T, rcond=None)
        return float(np.mean(np.hypot(coef[0], coef[1])))
    neural_ret = tone_amp(post) / tone_amp(neural10)
    ev = float(projs[0]["explained_var"]) if projs and "explained_var" in projs[0] else None
    return {
        "label": label,
        "projectors": len(projs),
        "explained_var": ev,
        "frozen_broadband_window_template_ratio": post_bb / pre_bb,
        "matched_filtered_window_template_ratio": post_m / pre_m,
        "frozen_pre_rms_uv": pre_bb,
        "frozen_post_rms_uv": post_bb,
        "matched_pre_rms_uv": pre_m,
        "matched_post_rms_uv": post_m,
        "neural_tone_retention": neural_ret,
        "predicted_residual_if_matched_rank1_sqrt1_minus_ev": float(math.sqrt(max(0.0, 1.0 - ev))) if ev is not None else None,
    }

res_fast = run_ssp_case(cardiac_fast, "rank2_inband_only")
res_full = run_ssp_case(cardiac_fast + cardiac_slow, "rank2_inband_plus_slow_orthogonal")

# PCA-OBS neural retention probe
def pca_obs_probe(neural_signal, label, n_components_list=(0, 1, 2, 3, 4)):
    # 3 EEG channels + ECG; rank-1 cardiac spatial pattern
    nch = 3
    spatial = np.array([1.0, 0.7, -0.4])
    spatial = spatial / np.linalg.norm(spatial)
    cardiac = np.zeros((nch, N))
    for idx in qrs_idx:
        st, en = idx - 80, idx + 121
        if st >= 0 and en <= N:
            amp = 1.0 + 0.35 * rng.randn()
            delay = 0.025 * rng.randn()
            width = 0.055 * (1.0 + 0.25 * rng.randn())
            tloc = tt2 - delay
            kern = amp * 80.0 * np.exp(-0.5 * ((tloc - 0.20) / width) ** 2) * np.sin(2 * np.pi * 8.0 * (tloc - 0.10)) \
                   + (30.0 * (1.0 + 0.30 * rng.randn())) * np.exp(-0.5 * ((tloc - 0.32) / 0.08) ** 2)
            cardiac[:, st:en] += spatial[:, None] * kern[None, :]
    noise = rng.randn(nch, N) * 2.0
    data = cardiac + neural_signal + noise
    info = mne.create_info(["Fp1", "Fp2", "Fz"], FS, ch_types="eeg", verbose="error")
    out = {}
    qrs_valid = qrs_times[(qrs_times >= 0.45) & (qrs_times < DUR - 0.65)]
    pre_rms, _ = evoked_metric(data, qrs_valid, -0.4, 0.6, (-0.4, -0.3))
    X = np.column_stack([np.sin(2 * np.pi * 10.0 * t), np.cos(2 * np.pi * 10.0 * t), np.ones_like(t)])
    def tone_amp(arr):
        coef, *_ = np.linalg.lstsq(X, arr.T, rcond=None)
        return float(np.mean(np.hypot(coef[0], coef[1])))
    truth_amp = tone_amp(neural_signal)
    for nc in n_components_list:
        raw = mne.io.RawArray(data * 1e-6, info, verbose="error")
        if nc == 0:
            corrected = raw.get_data() * 1e6
        else:
            out_raw = apply_pca_obs(raw, picks=["Fp1", "Fp2", "Fz"], qrs_times=qrs_times,
                                    n_components=nc, n_jobs=1, copy=True, verbose="error")
            corrected = out_raw.get_data() * 1e6
        post_rms, _ = evoked_metric(corrected, qrs_valid, -0.4, 0.6, (-0.4, -0.3))
        out[f"n_components_{nc}"] = {
            "cardiac_template_ratio": post_rms / pre_rms,
            "tone_retention_vs_truth": tone_amp(corrected) / truth_amp,
        }
    return {"label": label, "results": out}

neural_stationary = np.outer(np.array([0.7, -1.0, 0.0]) / np.linalg.norm([0.7, -1.0, 0.0]),
                             10.0 * np.sin(2 * np.pi * 10.0 * t + 0.2))
# nonstationary alpha: 10 Hz carrier amplitude-modulated by OU-like envelope + phase jitter
env = np.clip(1.0 + 0.6 * sps.savgol_filter(rng.randn(N), 201, 2), 0.1, 2.5)
phase_jitter = np.cumsum(rng.randn(N)) * 0.002
alpha_ns = 10.0 * env * np.sin(2 * np.pi * 10.0 * t + 0.2 + phase_jitter)
neural_nonstationary = np.outer(np.array([0.7, -1.0, 0.0]) / np.linalg.norm([0.7, -1.0, 0.0]), alpha_ns)

res_obs_stat = pca_obs_probe(neural_stationary, "stationary_10Hz_tone_orthogonal")
res_obs_ns = pca_obs_probe(neural_nonstationary, "amplitude_modulated_10Hz_alpha_orthogonal")

# QRS duplication probe: construct a broad high-amplitude ECG burst crossing window boundary
from mne.preprocessing.ecg import qrs_detector
qrs_probe = {}
# case A: regular synthetic ECG from fixture (should be ~count matches)
fs_q = 200.0; dur_q = 60.0; nq = int(dur_q * fs_q); tq = np.arange(nq) / fs_q
ecg_a = rng.randn(nq) * 0.015
for tr in np.arange(1.0, dur_q - 0.5, 1.0):
    ecg_a += 1.0 * np.exp(-0.5 * ((tq - tr) / 0.012) ** 2)
    ecg_a -= 0.35 * np.exp(-0.5 * ((tq - tr - 0.03) / 0.025) ** 2)
    ecg_a += 2.0 * np.exp(-0.5 * ((tq - tr + 0.01) / 0.007) ** 2)
for name, sig in [("fixture_like_60bpm", ecg_a)]:
    ev = qrs_detector(fs_q, sig, l_freq=5, h_freq=35, filter_length="10s", verbose=False)
    rr = np.diff(ev) / fs_q if len(ev) > 1 else []
    qrs_probe[name] = {"n_events": int(len(ev)), "min_rr_s": float(np.min(rr)) if len(rr) else None,
                       "median_rr_s": float(np.median(rr)) if len(rr) else None}
# case B: make a peak straddle the 0.5 s window boundary at 100 samples by adding a two-sample plateau
for offset in [99, 199, 299]:
    sig = np.zeros(nq)
    for k in range(1, 20):
        c = k * 100 + offset
        sig[max(0, c - 2):min(nq, c + 3)] = 3.0
    ev = qrs_detector(fs_q, sig, thresh_value=0.5, l_freq=None, h_freq=None, verbose=False)
    rr = np.diff(ev) / fs_q if len(ev) > 1 else []
    qrs_probe[f"plateau_offset_{offset}"] = {"n_events": int(len(ev)),
                                             "min_rr_s": float(np.min(rr)) if len(rr) else None}
# direct straddle: two-sample plateau exactly across a 100-sample window boundary, baseline noise
sig2 = rng.randn(nq) * 0.001
for k in range(1, 30):
    c = k * 100
    sig2[c - 1] = 5.0
    sig2[c] = 5.0
ev = qrs_detector(fs_q, sig2, thresh_value=0.5, l_freq=None, h_freq=None, verbose=False)
rr = np.diff(ev) / fs_q if len(ev) > 1 else []
qrs_probe["two_sample_boundary_straddle"] = {"n_events": int(len(ev)),
                                             "min_rr_s": float(np.min(rr)) if len(rr) else None,
                                             "event_tail": [int(x) for x in ev[:6]]}

out_all = {
    "mne_version": mne.__version__,
    "ssp_rank2_inband_only": res_fast,
    "ssp_rank2_inband_plus_slow_orthogonal": res_full,
    "pca_obs_stationary": res_obs_stat,
    "pca_obs_nonstationary": res_obs_ns,
    "qrs_duplication_probe": qrs_probe,
    "threshold_algebra": {
        "ratio_for_ev_862_B": float(math.sqrt(1 - 0.862)),
        "ratio_for_ev_683": float(math.sqrt(1 - 0.683)),
        "ratio_for_ev_668": float(math.sqrt(1 - 0.668)),
        "required_ev_for_ratio_0_30": 1 - 0.30 ** 2,
        "required_inps_power_equiv": 1 / 0.30 ** 2,
    },
}
print(json.dumps(out_all, indent=2))

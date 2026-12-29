#!/usr/bin/env python3
"""Deterministic realistic synthetic fixtures for P7-A2-P (no real data).

Development and held-out fixture families are generated from the frozen config.
Covers multichannel multi-rank nonstationary cardiac artifacts, variable RR,
QRS errors/jitter, gradient artifacts, neural narrowband/broadband/transient,
overlapping neural/artifact subspaces, flatline/missing channels, EOG blinks,
trigger/dummy/synchronization hypotheses and TR 1.94 s support fixtures.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import math
import numpy as np
import scipy.signal as sps
import scipy.linalg as sla
from p7a2p_preprocessing import load_config


def _bandpass_noise(rng, n, fs, lo, hi, slope=1.0):
    """1/f^slope band-limited noise normalized to unit RMS."""
    white = rng.randn(n)
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    F = np.fft.rfft(white)
    scale = np.ones_like(f)
    nz = f > 0
    scale[nz] = 1.0 / (f[nz] ** (slope / 2.0))
    scale[(f < lo) | (f > hi)] = 0.0
    x = np.fft.irfft(F * scale, n=n)
    x = x - x.mean()
    return x / (np.std(x) + 1e-12)


def generate_beat_times(rng, duration_s, hr_bpm, rr_cv):
    mean_rr = 60.0 / float(hr_bpm)
    resp_freq = rng.uniform(0.16, 0.30)
    resp_phase = rng.uniform(0, 2 * math.pi)
    t = 0.8
    beats = []
    while t < duration_s - 0.8:
        beats.append(t)
        rsa = 0.04 * math.sin(2 * math.pi * resp_freq * t + resp_phase)
        rr = mean_rr * (1.0 + 0.5 * float(rr_cv) * rng.randn() + rsa)
        rr = float(np.clip(rr, 0.32, 1.7))
        t += rr
    return np.asarray(beats, dtype=float)


def synthesize_ecg(t, beats, rng, qrs_jitter_ms=0.0, qrs_error_rate=0.0, fs=200.0):
    """Synthetic ECG in uV with variable RR, optional peak jitter and errors."""
    ecg = np.zeros_like(t)
    true_peaks = []
    extra_peaks = []
    missed = []
    for bt in beats:
        if qrs_error_rate > 0 and rng.rand() < qrs_error_rate * 0.5:
            missed.append(float(bt))
            continue
        jit = (qrs_jitter_ms / 1000.0) * rng.randn() if qrs_jitter_ms > 0 else 0.0
        peak = float(bt + jit)
        true_peaks.append(peak)
        # P Q R S T morphology (uV)
        ecg += 150.0 * np.exp(-0.5 * ((t - (peak - 0.16)) / 0.030) ** 2)
        ecg -= 120.0 * np.exp(-0.5 * ((t - (peak - 0.025)) / 0.010) ** 2)
        ecg += 1100.0 * np.exp(-0.5 * ((t - peak) / 0.009) ** 2)
        ecg -= 260.0 * np.exp(-0.5 * ((t - (peak + 0.030)) / 0.012) ** 2)
        ecg += 320.0 * np.exp(-0.5 * ((t - (peak + 0.20)) / 0.065) ** 2)
    if qrs_error_rate > 0:
        n_extra = int(round(qrs_error_rate * 0.5 * len(beats)))
        for _ in range(n_extra):
            # false spike away from true beats and outside refractory from true peaks
            for _try in range(20):
                cand = rng.uniform(0.5, t[-1] - 0.5)
                if np.min(np.abs(np.asarray(true_peaks) - cand)) > 0.35:
                    break
            extra_peaks.append(float(cand))
            ecg += 1300.0 * np.exp(-0.5 * ((t - cand) / 0.008) ** 2)
    ecg += 45.0 * np.sin(2 * math.pi * 0.22 * t + rng.uniform(0, 2 * math.pi))
    ecg += 18.0 * rng.randn(len(t))
    return ecg, np.asarray(true_peaks, dtype=float), np.asarray(missed, dtype=float), np.asarray(extra_peaks, dtype=float)


def generate_bcg_fixture(spec, config):
    """Generate one 19-channel BCG/neural synthetic fixture with known truths."""
    seed = int(spec["seed"])
    rng = np.random.RandomState(seed)
    fs = float(config["contract"]["target_fs_hz"])
    dur = float(spec["duration_s"])
    n = int(round(dur * fs))
    t = np.arange(n) / fs
    names = list(config["contract"]["required19"])
    n_ch = len(names)
    # orthonormal cardiac subspace
    rank = int(spec["cardiac_rank"])
    Q, _ = np.linalg.qr(rng.randn(n_ch, max(rank, 4) + 4))
    cardiac_basis = Q[:, :rank].copy()
    # orthogonal complement helper for neural patterns
    basis_orth = Q[:, rank:rank + 4].copy()

    beats = generate_beat_times(rng, dur, spec["hr_bpm"], spec["rr_cv"])
    ecg, true_ecg_peaks, missed, extra = synthesize_ecg(
        t, beats, rng, qrs_jitter_ms=float(spec.get("qrs_jitter_ms", 0)),
        qrs_error_rate=float(spec.get("qrs_error_rate", 0)), fs=fs
    )
    # ----- multi-rank nonstationary cardiac artifacts (truth components) -----
    cardiac = np.zeros((n_ch, n), dtype=float)
    # temporal kernel definitions per rank
    modes = []
    for m in range(rank):
        if m == 0:
            mode = {"kind": "osc", "freq": 8.0, "width": 0.035, "center": 0.18, "amp": 75.0}
        elif m == 1:
            mode = {"kind": "gauss", "freq": 0.0, "width": 0.085, "center": 0.30, "amp": 48.0}
        elif m == 2:
            mode = {"kind": "osc", "freq": 14.0, "width": 0.050, "center": 0.24, "amp": 32.0}
        else:
            mode = {"kind": "gauss", "freq": 0.0, "width": 0.14, "center": 0.45, "amp": 24.0}
        mode["slow_env_freq"] = rng.uniform(0.015, 0.06)
        mode["slow_env_phase"] = rng.uniform(0, 2 * math.pi)
        modes.append(mode)
    win_s = 0.90
    offs = np.arange(-int(0.10 * fs), int(win_s * fs))
    tt = offs / fs
    for bi, bt in enumerate(beats):
        env_beat = 1.0 + 0.20 * rng.randn()
        for m, mode in enumerate(modes):
            lat = (0.015 * rng.randn()) if m == 0 else (0.025 * rng.randn())
            width = max(0.015, mode["width"] * (1.0 + 0.22 * rng.randn()))
            c = mode["center"] + lat
            if mode["kind"] == "osc":
                kern = np.exp(-0.5 * ((tt - c) / width) ** 2) * np.sin(
                    2 * math.pi * mode["freq"] * (tt - (c - 0.04)))
            else:
                kern = np.exp(-0.5 * ((tt - c) / width) ** 2)
            amp_beat = mode["amp"] * env_beat * (1.0 + 0.18 * rng.randn())
            # slow nonstationary envelope across time
            env_t = 1.0 + 0.35 * math.sin(2 * math.pi * mode["slow_env_freq"] * bt + mode["slow_env_phase"])
            idx = int(round(bt * fs))
            st = idx + offs[0]; en = idx + offs[-1] + 1
            if st >= 0 and en <= n:
                cardiac[:, st:en] += np.outer(cardiac_basis[:, m], amp_beat * env_t * kern)
    # slow baseline drift (multi-channel; partly in cardiac subspace + independent)
    drift_amp = float(spec.get("slow_uv", 12.0))
    drift_vec = 0.6 * cardiac_basis[:, 0] + 0.4 * basis_orth[:, 0]
    drift_vec = drift_vec / (np.linalg.norm(drift_vec) + 1e-12)
    drift = drift_amp * (np.sin(2 * math.pi * 0.045 * t + rng.uniform(0, 2 * math.pi))
                         + 0.6 * np.sin(2 * math.pi * 0.11 * t + rng.uniform(0, 2 * math.pi)))
    cardiac += np.outer(drift_vec, drift)

    # ----- neural truth components -----
    rho = float(spec.get("alpha_overlap_rho", 0.05))
    u_orth = basis_orth[:, 1] / np.linalg.norm(basis_orth[:, 1])
    v0 = cardiac_basis[:, 0]
    n_alpha = rho * v0 + math.sqrt(max(0.0, 1.0 - rho * rho)) * u_orth
    n_alpha = n_alpha / np.linalg.norm(n_alpha)
    alpha_amp = 4.5 if spec.get("narrowband") == "alpha_weak" else 12.0
    env_alpha = np.clip(1.0 + 0.55 * _bandpass_noise(rng, n, fs, 0.01, 0.25, 1.0), 0.25, 2.2)
    phase = rng.uniform(0, 2 * math.pi) + 0.25 * np.sin(2 * math.pi * 0.07 * t)
    alpha = alpha_amp * env_alpha * np.sin(2 * math.pi * 10.0 * t + phase)
    narrowband = np.outer(n_alpha, alpha)

    # broadband 1/f neural component orthogonal to cardiac subspace
    pink = _bandpass_noise(rng, n, fs, 1.0, 45.0, slope=1.2)
    n_broad = basis_orth[:, 2] / np.linalg.norm(basis_orth[:, 2])
    broadband = np.outer(n_broad, 9.0 * pink)

    # transient neural bursts / ERP-like events
    transient = np.zeros((n_ch, n), dtype=float)
    if spec.get("transient", False):
        n_trans = max(4, int(round(dur / 22.0)))
        n_trans_pat = basis_orth[:, 3] / np.linalg.norm(basis_orth[:, 3])
        for _ in range(n_trans):
            tc = rng.uniform(3.0, dur - 3.0)
            f_burst = rng.uniform(5.0, 11.0)
            width = rng.uniform(0.10, 0.22)
            amp = rng.uniform(12.0, 24.0)
            burst = amp * np.exp(-0.5 * ((t - tc) / width) ** 2) * np.sin(2 * math.pi * f_burst * (t - tc))
            transient += np.outer(n_trans_pat, burst)
    noise = rng.randn(n_ch, n) * float(spec.get("noise_uv", 2.5))
    eeg = cardiac + narrowband + broadband + transient + noise
    # EOG channel synthetic blinks (optional; not used in BCG gate)
    eog = 25.0 * rng.randn(n)
    for tc in rng.uniform(2.0, dur - 2.0, size=max(3, int(dur / 25.0))):
        eog += rng.uniform(150.0, 300.0) * np.exp(-0.5 * ((t - tc) / 0.12) ** 2)
    return {
        "spec": spec, "fs": fs, "duration_s": dur, "t": t, "eeg_names": names,
        "eeg_uv": eeg, "ecg_uv": ecg, "eog_uv": eog,
        "truth": {"cardiac": cardiac, "narrowband": narrowband, "broadband": broadband,
                  "transient": transient, "noise": noise, "drift_vector": drift_vec,
                  "cardiac_basis": cardiac_basis, "alpha_overlap_rho": rho},
        "beats_nominal": beats, "ecg_true_peaks": true_ecg_peaks,
        "ecg_missed": missed, "ecg_extra": extra,
        "overlap_type": "alpha_overlap" if spec.get("narrowband") == "alpha_overlap" else "none",
    }


def generate_gradient_fixture(spec, config):
    """Synthetic gradient artifact + neural tone fixture at requested sampling rate."""
    rng = np.random.RandomState(int(spec["seed"]))
    fs = float(spec["fs_hz"])
    tr = float(spec["tr_s"])
    n_vol = int(spec["n_volumes"])
    spacing = int(round(tr * fs))
    n = n_vol * spacing
    t = np.arange(n) / fs
    ch_names = list(config["contract"]["required19"])
    n_ch = len(ch_names)
    trig = np.arange(n_vol, dtype=np.int64) * spacing
    # per-TR gradient artifact waveform: boxcar/harmonic complex with slow drift & phase jitter
    amp = float(spec["gradient_amp_uv"])
    drift = float(spec.get("drift", 0.2))
    phase_jit_deg = float(spec.get("phase_jitter_deg", 5))
    Qg, _ = np.linalg.qr(rng.randn(n_ch, 4))
    Qn, _ = np.linalg.qr(rng.randn(n_ch, 4))
    # constant spatial topography across TRs (as in real fixed slice/coil geometry),
    # with per-TR phase/amplitude jitter and slow amplitude drift
    grad_pat = 0.90 * Qg[:, 0] + 0.25 * Qg[:, 1]
    grad_pat = grad_pat / np.linalg.norm(grad_pat)
    base_t = np.arange(spacing) / fs
    grad = np.zeros((n_ch, n), dtype=float)
    for k in range(n_vol):
        st = k * spacing; en = st + spacing
        ph = np.deg2rad(phase_jit_deg) * rng.randn()
        amp_scale = amp * (1.0 + drift * math.sin(2 * math.pi * 0.02 * k * tr) + 0.03 * rng.randn())
        w = (0.70 * np.sin(2 * math.pi * 55.0 * base_t + ph)
             + 0.55 * np.sin(2 * math.pi * 23.0 * base_t + 0.4 * ph)
             + 0.30 * np.sin(2 * math.pi * 113.0 * base_t + 0.7 * ph)
             + 0.25 * np.exp(-base_t / 0.08))
        grad[:, st:en] += np.outer(grad_pat, amp_scale * w)
    neural_amp = float(spec.get("neural_amp_uv", 10.0))
    n1 = 0.65 * Qn[:, 0] + 0.35 * np.ones(n_ch) / math.sqrt(n_ch)
    n1 = n1 / np.linalg.norm(n1)
    n2 = Qn[:, 1]
    # nonstationary narrowband alpha + broadband neural (avoids coherent stationary-tone bias)
    env = np.clip(1.0 + 0.55 * _bandpass_noise(rng, n, fs, 0.01, 0.25, 1.0), 0.25, 2.2)
    phase = 0.2 + 0.25 * np.sin(2 * math.pi * 0.07 * t) + 0.35 * _bandpass_noise(rng, n, fs, 0.01, 0.15, 1.0)
    alpha = neural_amp * env * np.sin(2 * math.pi * 10.0 * t + phase)
    bb = _bandpass_noise(rng, n, fs, 2.0, 30.0, 1.0)
    neural_alpha = np.outer(n1, alpha)
    neural_broadband = np.outer(n2, 0.35 * neural_amp * bb)
    neural = neural_alpha + neural_broadband
    noise = rng.randn(n_ch, n) * 1.5
    eeg = grad + neural + noise
    return {"spec": spec, "fs": fs, "tr_s": tr, "n_vol": n_vol, "spacing": spacing,
            "trigger_samples": trig, "eeg_names": ch_names, "eeg_uv": eeg,
            "truth": {"gradient": grad, "neural": neural, "neural_alpha": neural_alpha,
                      "neural_broadband": neural_broadband, "noise": noise}}


def make_eog_fixture(seed, config):
    rng = np.random.RandomState(int(seed))
    fs = float(config["contract"]["target_fs_hz"])
    dur = 90.0; n = int(round(dur * fs)); t = np.arange(n) / fs
    names = list(config["contract"]["required19"]); n_ch = len(names)
    Q, _ = np.linalg.qr(rng.randn(n_ch, 3))
    blink_pat = Q[:, 0]
    neural_pat = Q[:, 1]
    eog = 15.0 * rng.randn(n)
    blink_truth = np.zeros(n)
    for tc in np.arange(3.0, dur - 3.0, 6.5):
        tc = tc + rng.uniform(-0.8, 0.8)
        w = rng.uniform(0.08, 0.14)
        amp = rng.uniform(180.0, 350.0)
        b = amp * np.exp(-0.5 * ((t - tc) / w) ** 2)
        eog += b
        blink_truth += b
    neural = np.outer(neural_pat, 10.0 * np.sin(2 * math.pi * 10.0 * t + 0.2))
    blink_eeg = np.outer(blink_pat, blink_truth)
    noise = rng.randn(n_ch, n) * 2.0
    eeg = blink_eeg + neural + noise
    return {"seed": seed, "fs": fs, "t": t, "eeg_names": names, "eeg_uv": eeg,
            "eog_uv": eog, "truth": {"blink_eeg": blink_eeg, "blink_truth": blink_truth,
                                     "neural": neural, "blink_pattern": blink_pat, "neural_pattern": neural_pat,
                                     "noise": noise}}


def make_alignment_cases(config):
    fs = 5000.0
    tr = float(config["contract"]["tr_s"])
    spacing = int(round(tr * fs))
    start = 50000
    base = start + np.arange(661, dtype=np.int64) * spacing
    cases = {}
    cases["H0_no_dummy_661_661"] = {"triggers": base.copy(), "n_bold": 661, "evidence": {}, "expected": "PASS", "expected_hypothesis": "H0_no_dummy_661_661"}
    trig666 = start + np.arange(666, dtype=np.int64) * spacing
    cases["H1_leading5_661_666"] = {"triggers": trig666.copy(), "n_bold": 661, "evidence": {"dummy_position": "leading"}, "expected": "PASS", "expected_hypothesis": "H1_leading5_661_666"}
    cases["H2_trailing5_661_666"] = {"triggers": trig666.copy(), "n_bold": 661, "evidence": {"dummy_position": "trailing"}, "expected": "PASS", "expected_hypothesis": "H2_trailing5_661_666"}
    cases["H3_bold_dummies_666_666"] = {"triggers": trig666.copy(), "n_bold": 666, "evidence": {}, "expected": "PASS", "expected_hypothesis": "H3_bold_dummies_present_666_666"}
    cases["H4_ambiguous_no_evidence"] = {"triggers": trig666.copy(), "n_bold": 661, "evidence": {}, "expected": "FAIL", "expected_status": "FAIL_AMBIGUOUS_DUMMY_ALIGNMENT"}
    # missing trigger
    miss = np.concatenate([base[:200], base[201:]])
    cases["H4_missing_trigger"] = {"triggers": miss, "n_bold": 661, "evidence": {}, "expected": "FAIL"}
    # duplicate trigger
    dup = base.copy(); dup[100] = dup[99]
    cases["H4_duplicate_trigger"] = {"triggers": dup, "n_bold": 661, "evidence": {}, "expected": "FAIL"}
    # jitter > tolerance
    jit = base.copy()
    for i in range(1, len(jit)):
        jit[i] += 3 if i % 2 else -3
    # ensure monotonic by using cumulative alternating +3/-3 on differences; simpler add alternating small
    jit = base.copy()
    diffs = np.diff(base).copy()
    diffs[::2] += 3; diffs[1::2] -= 3
    jit = np.concatenate([[base[0]], base[0] + np.cumsum(diffs)])
    cases["H4_jitter_exceeds"] = {"triggers": jit, "n_bold": 661, "evidence": {}, "expected": "FAIL"}
    # clock drift 8 ppm
    idx = np.arange(661, dtype=float)
    drift = np.rint(start + idx * spacing * (1.0 + 500e-6)).astype(np.int64)
    cases["H4_clock_drift_exceeds"] = {"triggers": drift, "n_bold": 661, "evidence": {}, "expected": "FAIL"}
    return cases


def make_channel_qc_cases(config):
    rng = np.random.RandomState(9101)
    names = list(config["contract"]["required19"])
    base = rng.randn(len(names), 4000) * 10.0
    cases = {
        "good_19": (base.copy(), names.copy()),
        "flatline_required_channel": (base.copy(), names.copy()),
        "nonfinite_required_channel": (base.copy(), names.copy()),
        "outlier_rms_channel": (base.copy(), names.copy()),
        "missing_required_name": (base.copy(), names.copy()),
    }
    cases["flatline_required_channel"][0][4, :] = 0.0
    cases["nonfinite_required_channel"][0][7, 100] = np.nan
    cases["outlier_rms_channel"][0][2, :] *= 50.0
    cases["missing_required_name"][1][9] = "X_unknown"
    return cases

#!/usr/bin/env python3
"""Deterministic synthetic fixtures for P7-A2-R (no participant data).

All fixtures are generated in memory from public-safe specifications and
integer seeds. Development and held-out specifications/seeds are disjoint;
held-out seeds are locked by P7A2R_FREEZE_MANIFEST.json before evaluation.
"""
import math
import numpy as np

BANDS = {
    "delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 12.0),
    "beta": (12.0, 30.0), "gamma": (30.0, 45.0),
}


def colored_noise(rng, n, fs, fmin=1.0, fmax=45.0, exponent=1.0):
    """Band-limited 1/f-like Gaussian noise normalized to unit sample RMS."""
    freqs = np.fft.rfftfreq(int(n), 1.0 / float(fs))
    amp = np.zeros_like(freqs)
    mask = (freqs >= float(fmin)) & (freqs <= float(fmax))
    amp[mask] = freqs[mask] ** (-float(exponent) / 2.0)
    amp[0] = 0.0
    phase = rng.uniform(0.0, 2.0 * math.pi, size=len(freqs))
    x = np.fft.irfft(amp * np.exp(1j * phase), n=int(n))
    x -= x.mean()
    return x / (x.std() + 1e-12)


def slow_envelope(rng, n, fs, lo=0.01, hi=0.25, mod=0.45, min_val=0.25, max_val=2.2):
    e = colored_noise(rng, n, fs, lo, hi, 1.0)
    return np.clip(1.0 + float(mod) * e, float(min_val), float(max_val))


def generate_epi_artifact(rng, spec, n_ch, spatial_pattern, spacing, fs, tr_s):
    n_vol = int(spec["n_volumes"])
    n = n_vol * spacing
    base_t = np.arange(spacing) / float(fs)
    amp = float(spec["gradient_amp_uv"])
    drift = float(spec.get("drift", 0.10))
    drift_freq = float(spec.get("drift_freq_hz", 0.013))
    phase_jit_deg = float(spec.get("phase_jitter_deg", 3.0))
    amp_noise = float(spec.get("amp_noise_fraction", 0.02))
    grad = np.zeros((n_ch, n), dtype=float)
    pat = spatial_pattern / (np.linalg.norm(spatial_pattern) + 1e-12)
    for k in range(n_vol):
        st = k * spacing
        ph = np.deg2rad(phase_jit_deg) * rng.randn()
        amp_scale = amp * (1.0 + drift * math.sin(2.0 * math.pi * drift_freq * k * tr_s)
                           + amp_noise * rng.randn())
        waveform = (0.70 * np.sin(2.0 * math.pi * 55.0 * base_t + ph)
                    + 0.55 * np.sin(2.0 * math.pi * 23.0 * base_t + 0.4 * ph)
                    + 0.30 * np.sin(2.0 * math.pi * 113.0 * base_t + 0.7 * ph)
                    + 0.25 * np.exp(-base_t / 0.08))
        grad[:, st:st + spacing] += np.outer(pat, amp_scale * waveform)
    return grad


def generate_gradient_neural_fixture(spec, required19):
    """Gradient artifact + multi-source stochastic neural fixture.

    Neural truth components are orthogonal in space via orthonormal Q columns:
    0 alpha narrowband/nonstationary, 1 broadband 1/f, 2 beta bursts,
    3 transient/ERP-like events. Artifact and neural arrays are returned
    separately to enable paired counterfactual isolation.
    """
    rng = np.random.RandomState(int(spec["seed"]))
    fs = float(spec.get("fs_hz", 200.0))
    tr = float(spec.get("tr_s", 1.94))
    nvol = int(spec["n_volumes"])
    spacing = int(round(tr * fs))
    actual_tr = spacing / float(fs)
    n = nvol * spacing
    t = np.arange(n, dtype=float) / fs
    names = list(required19)
    n_ch = len(names)
    triggers = np.arange(nvol, dtype=np.int64) * spacing
    offset = int(spec.get("trigger_offset_samples", 0))
    if offset:
        triggers = triggers + offset
        n = max(n, int(triggers[-1]) + spacing + 8)
        t = np.arange(n, dtype=float) / fs
    Q, _ = np.linalg.qr(rng.randn(n_ch, 6))
    Qg, _ = np.linalg.qr(rng.randn(n_ch, 4))
    grad_base = 0.90 * Qg[:, 0] + 0.25 * Qg[:, 1]
    grad_base = grad_base / np.linalg.norm(grad_base)
    overlap_rho = float(spec.get("gradient_neural_overlap_rho", 0.0))
    if abs(overlap_rho) > 0:
        grad_pat = overlap_rho * Q[:, 0] + math.sqrt(max(0.0, 1.0 - overlap_rho ** 2)) * grad_base
        grad_pat = grad_pat / np.linalg.norm(grad_pat)
    else:
        grad_pat = grad_base
    # Artifact is generated on the nominal scanner grid (before any trigger
    # sample perturbation), then returned with true sample triggers.
    n_art = nvol * spacing
    grad = np.zeros((n_ch, n), dtype=float)
    grad[:, :n_art] = generate_epi_artifact(
        rng, spec, n_ch, grad_pat, spacing, fs, actual_tr
    )
    # Neural sources
    neural_amp = float(spec.get("neural_amp_uv", 10.0))
    alpha_f = float(spec["alpha_f_hz"])
    env_mod = float(spec.get("alpha_env_mod", 0.45))
    phase_mod = float(spec.get("alpha_phase_mod_rad", 0.30))
    env_a = slow_envelope(rng, n, fs, 0.01, 0.25, env_mod, 0.25, 2.2)
    phase = (rng.uniform(0.0, 2.0 * math.pi)
             + 0.25 * np.sin(2.0 * math.pi * float(spec.get("alpha_phase_slow_hz", 0.05)) * t + rng.uniform(0, 2 * math.pi))
             + phase_mod * colored_noise(rng, n, fs, 0.01, 0.15, 1.0))
    alpha_share = float(spec.get("alpha_share", 0.90))
    alpha_src = neural_amp * alpha_share * env_a * np.sin(2.0 * math.pi * alpha_f * t + phase)
    bb_share = float(spec.get("broadband_share", 0.80))
    bb_env = slow_envelope(rng, n, fs, 0.02, 0.30, float(spec.get("broadband_env_mod", 0.40)), 0.25, 2.2)
    bb_src = neural_amp * bb_share * colored_noise(rng, n, fs, 0.8, 45.0, 1.0) * bb_env
    # beta oscillatory bursts (Gaussian envelopes)
    beta_share = float(spec.get("beta_share", 0.50))
    dur = n / fs
    beta_src = np.zeros(n, dtype=float)
    n_bursts = max(8, int(round(dur / float(spec.get("burst_interval_s", 9.0)))))
    for _ in range(n_bursts):
        c = rng.uniform(0.4, max(0.5, dur - 0.4))
        width = rng.uniform(0.12, 0.30)
        fc = rng.uniform(16.0, 24.0)
        beta_src += np.exp(-0.5 * ((t - c) / width) ** 2) * np.sin(2.0 * math.pi * fc * (t - c))
    beta_src *= neural_amp * beta_share / max(1.0, np.std(beta_src) + 1e-12)
    # transient ERP-like bursts
    trans_amp = float(spec.get("transient_amp_uv", 0.0))
    transient_src = np.zeros(n, dtype=float)
    if trans_amp > 0:
        n_trans = max(4, int(round(dur / 20.0)))
        for _ in range(n_trans):
            c = rng.uniform(0.5, max(0.6, dur - 0.5))
            width = rng.uniform(0.10, 0.22)
            fc = rng.uniform(5.0, 11.0)
            amp = trans_amp * rng.uniform(0.6, 1.4)
            transient_src += amp * np.exp(-0.5 * ((t - c) / width) ** 2) * np.sin(2.0 * math.pi * fc * (t - c))
    neural = (np.outer(Q[:, 0], alpha_src) + np.outer(Q[:, 1], bb_src)
              + np.outer(Q[:, 2], beta_src) + np.outer(Q[:, 3], transient_src))
    noise = rng.randn(n_ch, n) * float(spec.get("noise_uv", 1.5))
    return {
        "spec": spec, "fs_hz": fs, "tr_s": actual_tr, "n_volumes": nvol,
        "spacing_samples": spacing, "n_samples": n, "triggers": triggers,
        "eeg_names": names, "Q": Q,
        "gradient": grad, "neural": neural, "noise": noise,
        "sources": {"alpha": alpha_src, "broadband": bb_src, "beta": beta_src,
                    "transient": transient_src},
        "source_maps": {"alpha": Q[:, 0], "broadband": Q[:, 1],
                        "beta": Q[:, 2], "transient": Q[:, 3]},
    }


# ------------------------- ECG / BCG fixture helpers -------------------------
def generate_beat_times(rng, duration_s, hr_bpm, rr_cv):
    mean_rr = 60.0 / float(hr_bpm)
    resp_freq = rng.uniform(0.16, 0.30)
    resp_phase = rng.uniform(0.0, 2.0 * math.pi)
    tcur = 0.8
    beats = []
    while tcur < duration_s - 0.8:
        beats.append(tcur)
        rsa = 0.04 * math.sin(2.0 * math.pi * resp_freq * tcur + resp_phase)
        rr = mean_rr * (1.0 + 0.5 * float(rr_cv) * rng.randn() + rsa)
        rr = float(np.clip(rr, 0.32, 1.7))
        tcur += rr
    return np.asarray(beats, dtype=float)


def synthesize_ecg(t, beats, rng, qrs_jitter_ms=0.0, qrs_error_rate=0.0):
    ecg = np.zeros_like(t)
    true_peaks = []
    extra_peaks = []
    missed = []
    for bt in beats:
        if qrs_error_rate > 0 and rng.rand() < qrs_error_rate * 0.5:
            missed.append(float(bt)); continue
        jit = (qrs_jitter_ms / 1000.0) * rng.randn() if qrs_jitter_ms > 0 else 0.0
        peak = float(bt + jit)
        true_peaks.append(peak)
        ecg += 150.0 * np.exp(-0.5 * ((t - (peak - 0.16)) / 0.030) ** 2)
        ecg -= 120.0 * np.exp(-0.5 * ((t - (peak - 0.025)) / 0.010) ** 2)
        ecg += 1100.0 * np.exp(-0.5 * ((t - peak) / 0.009) ** 2)
        ecg -= 260.0 * np.exp(-0.5 * ((t - (peak + 0.030)) / 0.012) ** 2)
        ecg += 320.0 * np.exp(-0.5 * ((t - (peak + 0.20)) / 0.065) ** 2)
    if qrs_error_rate > 0:
        n_extra = int(round(qrs_error_rate * 0.5 * len(beats)))
        for _ in range(n_extra):
            cand = rng.uniform(0.5, max(0.6, t[-1] - 0.5))
            extra_peaks.append(float(cand))
            ecg += 1300.0 * np.exp(-0.5 * ((t - cand) / 0.008) ** 2)
    ecg += 45.0 * np.sin(2.0 * math.pi * 0.22 * t + rng.uniform(0.0, 2.0 * math.pi))
    ecg += 18.0 * rng.randn(len(t))
    return ecg, np.asarray(true_peaks, dtype=float), np.asarray(missed, dtype=float), np.asarray(extra_peaks, dtype=float)


def generate_combined_bcg_fixture(spec, required19):
    """Gradient + neural + cardiac/BCG (rank-2) fixture at target fs.

    Returns 19-channel artifact-only and mixture arrays plus ECG/EOG, all
    generated from the same seed; alpha spatial overlap rho is spec-controlled.
    """
    base = generate_gradient_neural_fixture(spec, required19)
    rng = np.random.RandomState(int(spec["seed"]) + 700001)
    fs = base["fs_hz"]; n = base["n_samples"]; t = np.arange(n) / fs
    names = base["eeg_names"]; n_ch = len(names)
    # Spatial bases: cardiac Qc[:, :2]; neural maps in complement or overlap
    Qc, _ = np.linalg.qr(rng.randn(n_ch, 6))
    cardiac_basis = Qc[:, :2].copy()
    Qrem, _ = np.linalg.qr(rng.randn(n_ch, 6))
    # orthogonalize Qrem against cardiac_basis
    for j in range(Qrem.shape[1]):
        v = Qrem[:, j].copy()
        for q in cardiac_basis.T:
            v -= (v @ q) * q
        Qrem[:, j] = v / (np.linalg.norm(v) + 1e-12)
    overlap_rho = float(spec.get("alpha_overlap_rho", 0.0))
    alpha_map = overlap_rho * cardiac_basis[:, 0] + math.sqrt(max(0.0, 1.0 - overlap_rho ** 2)) * Qrem[:, 0]
    alpha_map = alpha_map / (np.linalg.norm(alpha_map) + 1e-12)
    source_maps = {
        "alpha": alpha_map, "broadband": Qrem[:, 1], "beta": Qrem[:, 2],
        "transient": Qrem[:, 3],
    }
    src = base["sources"]
    neural_comb = (np.outer(source_maps["alpha"], src["alpha"])
                   + np.outer(source_maps["broadband"], src["broadband"])
                   + np.outer(source_maps["beta"], src["beta"])
                   + np.outer(source_maps["transient"], src["transient"]))
    # ECG and cardiac artifact
    duration = n / fs
    beats = generate_beat_times(rng, duration, float(spec.get("hr_bpm", 72.0)),
                                float(spec.get("rr_cv", 0.04)))
    ecg, true_peaks, missed, extra = synthesize_ecg(
        t, beats, rng, qrs_jitter_ms=float(spec.get("qrs_jitter_ms", 0.0)),
        qrs_error_rate=float(spec.get("qrs_error_rate", 0.0))
    )
    cardiac = np.zeros((n_ch, n), dtype=float)
    modes = []
    for m in range(2):
        if m == 0:
            mode = {"kind": "osc", "freq": 8.0, "width": 0.035, "center": 0.18, "amp": 75.0}
        else:
            mode = {"kind": "gauss", "freq": 0.0, "width": 0.085, "center": 0.30, "amp": 48.0}
        mode["slow_env_freq"] = rng.uniform(0.015, 0.06)
        mode["slow_env_phase"] = rng.uniform(0.0, 2.0 * math.pi)
        modes.append(mode)
    win_s = 0.90
    offs = np.arange(-int(0.10 * fs), int(win_s * fs))
    tt = offs / float(fs)
    for bt in beats:
        env_beat = 1.0 + 0.20 * rng.randn()
        for m, mode in enumerate(modes):
            lat = 0.015 * rng.randn() if m == 0 else 0.025 * rng.randn()
            width = max(0.015, mode["width"] * (1.0 + 0.22 * rng.randn()))
            c = mode["center"] + lat
            if mode["kind"] == "osc":
                kern = np.exp(-0.5 * ((tt - c) / width) ** 2) * np.sin(
                    2.0 * math.pi * mode["freq"] * (tt - (c - 0.04)))
            else:
                kern = np.exp(-0.5 * ((tt - c) / width) ** 2)
            amp_beat = mode["amp"] * env_beat * (1.0 + 0.18 * rng.randn())
            env_t = 1.0 + 0.35 * math.sin(2.0 * math.pi * mode["slow_env_freq"] * bt + mode["slow_env_phase"])
            idx = int(round(bt * fs))
            st = idx + offs[0]; en = idx + offs[-1] + 1
            if st >= 0 and en <= n:
                cardiac[:, st:en] += np.outer(cardiac_basis[:, m], amp_beat * env_t * kern)
    drift_amp = float(spec.get("slow_uv", 6.0))
    drift_vec = 0.6 * cardiac_basis[:, 0] + 0.4 * Qrem[:, 4]
    drift_vec = drift_vec / (np.linalg.norm(drift_vec) + 1e-12)
    drift = drift_amp * (np.sin(2.0 * math.pi * 0.045 * t + rng.uniform(0, 2 * math.pi))
                         + 0.6 * np.sin(2.0 * math.pi * 0.11 * t + rng.uniform(0, 2 * math.pi)))
    cardiac += np.outer(drift_vec, drift)
    # EOG channel blinks (same in both conditions; not used for BCG gates)
    eog = 25.0 * rng.randn(n)
    for tc in rng.uniform(2.0, max(2.1, duration - 2.0), size=max(3, int(duration / 25.0))):
        eog += rng.uniform(150.0, 300.0) * np.exp(-0.5 * ((t - tc) / 0.12) ** 2)
    # Add gradient artifact to ECG/EOG channels (all channels are AAS-corrected)
    grad_ecg = 0.30 * base["gradient"][0]
    grad_eog = 0.20 * base["gradient"][1]
    ecg_full = ecg + grad_ecg
    eog_full = eog + grad_eog
    noise = base["noise"]
    eeg_artifact = base["gradient"] + cardiac + noise
    eeg_mixture = base["gradient"] + cardiac + neural_comb + noise
    return {
        "spec": spec, "fs_hz": fs, "tr_s": base["tr_s"], "n_volumes": base["n_volumes"],
        "spacing_samples": base["spacing_samples"], "n_samples": n,
        "triggers": base["triggers"], "eeg_names": names,
        "eeg_artifact": eeg_artifact, "eeg_mixture": eeg_mixture,
        "ecg": ecg_full, "eog": eog_full,
        "gradient": base["gradient"], "cardiac": cardiac, "noise": noise,
        "neural": neural_comb, "truth_sources": src, "source_maps": source_maps,
        "ecg_true_peaks": true_peaks, "ecg_missed": missed, "ecg_extra": extra,
        "alpha_overlap_rho": overlap_rho,
        "overlap_type": "alpha_overlap" if overlap_rho >= 0.35 else "none",
    }

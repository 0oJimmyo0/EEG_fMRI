#!/usr/bin/env python3
"""P7-A2-R task-local preprocessing and qualification components (synthetic only).

Official-source wrappers pinned for this task:
- MNE-Python 1.13.2 GradientRemover / remove_fmri_gradient_artifact (AAS;
  Allen et al. 2000), find_ecg_events, compute_proj_ecg, filter_data, resample.
  https://github.com/mne-tools/mne-python/tree/v1.13.2
- nilearn 0.12.1 spm_hrf where needed by inherited lock-step support tests.

No participant data, private paths, payloads, containers, checkpoints or model
fitting. Callers supply deterministic synthetic or authorized in-memory arrays.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json
import math
from pathlib import Path
import numpy as np
from scipy import signal as sps
import mne
from mne.preprocessing import remove_fmri_gradient_artifact, find_ecg_events, compute_proj_ecg

mne.set_log_level("ERROR")
HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "P7A2R_FROZEN_CONFIG_V2.json"


def load_config(path=None):
    return json.loads(Path(path or CONFIG_PATH).read_text(encoding="utf-8"))


# ------------------------- support arithmetic -------------------------
def max_possible_support_frames(n_volumes, tr_s, edge_before, edge_after):
    """Corrected-interior minus full 16-s pre-trigger history (ceil frames)."""
    return int(n_volumes - edge_before - edge_after - math.ceil(16.0 / float(tr_s) - 1e-12))


def minimum_volumes_for_support(support_frames, tr_s, edge_before, edge_after):
    return int(support_frames + edge_before + edge_after + math.ceil(16.0 / float(tr_s) - 1e-12))


def expected_first_last_valid(n_volumes, tr_s, fs_target, edge_before, edge_after):
    history_frames = int(math.ceil(16.0 / float(tr_s) - 1e-12))
    first = int(edge_before + history_frames)
    last = int(n_volumes - edge_after - 1)
    return {
        "edge_before": int(edge_before), "edge_after": int(edge_after),
        "history_frames_ceil": history_frames,
        "first_valid_trigger_index": first, "last_valid_trigger_index": last,
        "count": int(last - first + 1),
        "max_possible_count": max_possible_support_frames(n_volumes, tr_s, edge_before, edge_after),
        "min_saved_volumes_for_S501": minimum_volumes_for_support(501, tr_s, edge_before, edge_after),
        "fs_target": float(fs_target),
    }


def support_from_actual_triggers(trigger_samples, fs_raw, edge_before, edge_after, history_s=16.0):
    """Brute-force nominal-grid check of actual sample-level support validity.

    A frame k is eligible if trigger k is in corrected interior and the
    pre-trigger 16-s history starts at/after the first corrected interior sample.
    This returns raw trigger indices valid under this arithmetic (before any
    contamination/QC exclusion).
    """
    trig = np.asarray(trigger_samples, dtype=np.int64)
    n = len(trig)
    spacing = int(round(np.median(np.diff(trig))))
    first_interior_sample = int(trig[edge_before])
    last_interior_trigger = int(n - edge_after - 1)
    hist_samples = int(round(float(history_s) * fs_raw))
    # robustly evaluate end condition even when edge_after == 0
    valid = []
    end_int = int(trig[n - edge_after]) if edge_after > 0 else int(trig[-1] + spacing)
    for k in range(edge_before, last_interior_trigger + 1):
        t_k = int(trig[k])
        if (t_k - hist_samples >= first_interior_sample) and (t_k + spacing <= end_int):
            valid.append(k)
    return {
        "n_valid": len(valid),
        "first_valid_trigger_index": int(valid[0]) if valid else None,
        "last_valid_trigger_index": int(valid[-1]) if valid else None,
        "contiguous_nominal_count": int(valid[-1] - valid[0] + 1) if valid else 0,
    }


# ------------------------- alignment (inherited frozen semantics) -------------------------
def validate_trigger_series(trigger_samples, fs_raw, tr_s, config):
    a = np.asarray(trigger_samples, dtype=np.int64)
    al = config["alignment"]
    errs = []
    if a.ndim != 1 or a.size < 2:
        return {"ok": False, "errors": ["trigger_series_too_short_or_not_1d"]}
    if not np.all(np.isfinite(a)):
        errs.append("nonfinite_trigger_sample")
    if len(np.unique(a)) != len(a):
        errs.append("duplicate_triggers")
    if not np.all(np.diff(a) > 0):
        errs.append("non_increasing_triggers")
    diffs = np.diff(a)
    med = float(np.median(diffs))
    tr_med_ms = abs(med / float(fs_raw) - float(tr_s)) * 1000.0
    jitter_samples = int(np.max(np.abs(diffs - med))) if len(diffs) else 0
    if tr_med_ms > al["require_tr_median_tolerance_ms"]:
        errs.append(f"median_spacing_error_ms={tr_med_ms:.3f}")
    if jitter_samples > al["max_jitter_raw_samples"]:
        errs.append(f"jitter_samples={jitter_samples}>{al['max_jitter_raw_samples']}")
    t = a.astype(float) / float(fs_raw)
    idx = np.arange(len(t), dtype=float)
    A = np.column_stack([np.ones_like(idx), idx])
    coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    resid = t - (coef[0] + coef[1] * idx)
    drift_ppm = (coef[1] - float(tr_s)) / float(tr_s) * 1e6
    max_resid_ms = float(np.max(np.abs(resid)) * 1000.0)
    cumulative_drift_ms = abs(float((coef[1] - float(tr_s)) * (len(t) - 1) * 1000.0))
    if max_resid_ms > al["max_mapping_residual_ms"]:
        errs.append(f"nonlinear_timing_residual_ms={max_resid_ms:.3f}>{al['max_mapping_residual_ms']}")
    if abs(drift_ppm) > al["max_abs_clock_drift_ppm"]:
        errs.append(f"clock_drift_ppm={drift_ppm:.3f}>{al['max_abs_clock_drift_ppm']}")
    if cumulative_drift_ms > al["max_cumulative_drift_ms"]:
        errs.append(f"cumulative_clock_drift_ms={cumulative_drift_ms:.2f}>{al['max_cumulative_drift_ms']}")
    return {
        "ok": len(errs) == 0, "errors": errs, "n_triggers": int(len(a)),
        "median_spacing_raw": med, "median_tr_error_ms": float(tr_med_ms),
        "jitter_max_raw_samples": int(jitter_samples),
        "clock_drift_ppm": float(drift_ppm),
        "nonlinear_timing_residual_max_ms": max_resid_ms,
        "cumulative_clock_drift_ms": cumulative_drift_ms,
    }


def resolve_dummy_alignment(trigger_samples, fs_raw, tr_s, n_bold_saved, config, evidence=None):
    al = config["alignment"]
    tr = validate_trigger_series(trigger_samples, fs_raw, tr_s, config)
    evidence = evidence or {}
    if not tr["ok"]:
        return {"ok": False, "status": "FAIL_TRIGGER_VALIDATION", "validation": tr,
                "compatible": [], "mapping": None}
    ntrig = len(trigger_samples)
    compatible = []
    for hname, h in al["hypotheses"].items():
        if hname.startswith("H4") or "action" in h:
            continue
        if h["bold_volumes"] == n_bold_saved and h["trigger_count"] == ntrig:
            compatible.append(hname)
    if set(compatible) == {"H1_leading5_661_666", "H2_trailing5_661_666"}:
        pos = evidence.get("dummy_position")
        if pos == "leading":
            compatible = ["H1_leading5_661_666"]
        elif pos == "trailing":
            compatible = ["H2_trailing5_661_666"]
        else:
            return {"ok": False, "status": "FAIL_AMBIGUOUS_DUMMY_ALIGNMENT",
                    "validation": tr, "compatible": compatible, "mapping": None,
                    "reason": "count-degenerate leading vs trailing five-dummy hypotheses; require sidecar/timestamp evidence"}
    if len(compatible) != 1:
        return {"ok": False, "status": "FAIL_ALIGNMENT_HYPOTHESIS_COUNT",
                "validation": tr, "compatible": compatible, "mapping": None}
    hname = compatible[0]
    h = al["hypotheses"][hname]
    d_bold = int(h["discard_bold_volumes"])
    d_lead = int(h["discard_leading_triggers"])
    d_trail = int(h["discard_trailing_triggers"])
    effective_bold = n_bold_saved - d_bold
    trig_used = np.asarray(trigger_samples, dtype=np.int64)[d_lead: ntrig - d_trail if d_trail else ntrig]
    if len(trig_used) != effective_bold:
        return {"ok": False, "status": "FAIL_HYPOTHESIS_ARITHMETIC", "validation": tr,
                "compatible": compatible, "mapping": None}
    vol_indices = np.arange(d_bold, d_bold + effective_bold, dtype=int)
    t_rel = trig_used / float(fs_raw)
    t_idx_200 = np.rint(t_rel * config["contract"]["target_fs_hz"]).astype(np.int64)
    residual_ms = float(np.max(np.abs(t_idx_200 / config["contract"]["target_fs_hz"] - t_rel)) * 1000.0)
    if residual_ms > al["max_mapping_residual_ms"]:
        return {"ok": False, "status": "FAIL_TARGET_MAPPING_RESIDUAL",
                "validation": tr, "compatible": compatible, "mapping": None,
                "residual_ms": residual_ms}
    return {
        "ok": True, "status": "PASS_UNIQUE_ALIGNMENT", "validation": tr,
        "compatible": compatible, "hypothesis": hname, "mapping": {
            "saved_volume_indices": vol_indices,
            "trigger_indices_in_input": np.arange(d_lead, ntrig - d_trail if d_trail else ntrig, dtype=int),
            "trigger_samples_used": trig_used,
            "trigger_times_s_used": t_rel,
            "target_fs_indices": t_idx_200,
            "mapping_residual_ms_max": residual_ms,
            "effective_saved_volumes": effective_bold,
            "discard_bold_volumes": d_bold,
        }
    }


# ------------------------- gradient AAS / analytical response -------------------------
def analytical_aas_response(freqs, tr_s, before, after):
    """Ideal symmetric/asymmetric neighbor-template transfer function.

    For a phase-coherent stationary sinusoid and no per-epoch detrending,
    MNE AAS template subtraction gives
        H(f) = 1 - [sum_{k=1..before} cos(2*pi*f*k*TR)
                    + sum_{k=1..after} cos(2*pi*f*k*TR)] / (before + after).
    For (K,K) this is 1 - (1/K) sum_{k=1..K} cos(2*pi*f*k*TR).
    """
    f = np.asarray(freqs, dtype=float)
    a, b = int(before), int(after)
    if a < 0 or b < 0 or (a + b) <= 0:
        raise ValueError("invalid AAS window")
    term = np.zeros_like(f, dtype=float)
    for k in range(1, a + 1):
        term += np.cos(2.0 * np.pi * f * k * float(tr_s))
    for k in range(1, b + 1):
        term += np.cos(2.0 * np.pi * f * k * float(tr_s))
    return 1.0 - term / float(a + b)


def apply_aas_ndarray(data_uv, trigger_samples, window, tr_tol=1):
    """Official MNE 1.13.2 GradientRemover on channels x samples (uV unchanged)."""
    from mne.preprocessing._fmri_gradient import GradientRemover
    gr = GradientRemover(np.asarray(data_uv, dtype=float),
                         np.asarray(trigger_samples, dtype=np.int64),
                         window=tuple(int(x) for x in window), tr_tol=int(tr_tol))
    return gr.corrected, gr


def gradient_aas_crop(data_uv, fs, trigger_samples, tr_s, window, tr_tol=1):
    """Official MNE AAS + corrected interior crop [before, n_tr-after).

    Returns corrected cropped array, cropped trigger info, and fully dynamic
    provenance metadata (no hardcoded window string).
    """
    before, after = int(window[0]), int(window[1])
    trig = np.asarray(trigger_samples, dtype=np.int64)
    n_tr = len(trig)
    if n_tr <= before + after:
        raise ValueError("too_few_volumes_for_AAS_edges")
    corrected, gr = apply_aas_ndarray(data_uv, trig, window, tr_tol)
    spacing = int(gr.tr_spacing)
    start = int(trig[before])
    last_corr_tr = int(n_tr - after - 1)
    edge_end = int(trig[n_tr - after]) if after > 0 else int(data_uv.shape[1])
    end = int(min(trig[last_corr_tr] + spacing, edge_end, corrected.shape[1]))
    if end <= start:
        raise ValueError("empty_corrected_interior")
    crop = corrected[:, start:end].copy()
    trig_rel_s = (trig - start) / float(fs)
    interior_trigger_indices = list(range(before, n_tr - after))
    trig_interior_rel_s = (trig[interior_trigger_indices] - start) / float(fs)
    fs_t = float(fs)
    idx_target = np.rint(trig_rel_s * fs_t).astype(np.int64)
    residual_ms = float(np.max(np.abs(idx_target / fs_t - trig_rel_s)) * 1000.0)
    meta = {
        "implementation": "MNE 1.13.2 GradientRemover (wrapped by remove_fmri_gradient_artifact; official AAS)",
        "mne_version": mne.__version__,
        "window": [before, after], "tr_tol": int(tr_tol),
        "tr_s": float(tr_s), "fs_hz": fs_t, "spacing_samples": spacing,
        "n_tr": int(n_tr), "uncorrected_edge_trs_each_side": [before, after],
        "crop_start_sample": start, "crop_end_sample_exclusive": end,
        "last_corrected_tr_index": last_corr_tr,
        "n_corrected_interior_trs": int(n_tr - before - after),
        "max_possible_support_after_history": max_possible_support_frames(n_tr, tr_s, before, after),
        "trigger_times_rel_s": trig_rel_s,
        "interior_trigger_indices": interior_trigger_indices,
        "interior_trigger_times_rel_s": trig_interior_rel_s,
        "target_fs_indices_all": idx_target,
        "mapping_residual_ms_max": residual_ms,
    }
    return crop, meta


def remove_gradient_raw(raw, trigger_samples, tr_s, window, tr_tol=1):
    """Official Raw-level remove_fmri_gradient_artifact wrapper."""
    raw_corr = remove_fmri_gradient_artifact(
        raw, np.asarray(trigger_samples, dtype=np.int64),
        window=tuple(int(x) for x in window), tr_tol=int(tr_tol),
        picks=list(raw.ch_names), method="AAS", copy=True, verbose="error"
    )
    return raw_corr, {
        "implementation": "mne.preprocessing.remove_fmri_gradient_artifact",
        "mne_version": mne.__version__, "window": [int(window[0]), int(window[1])],
        "tr_tol": int(tr_tol), "tr_s": float(tr_s),
    }


def gradient_template_residual_ratio(raw_artifact, corrected_artifact, trigger_samples,
                                     edge_before, edge_after):
    """Historical gradient-locked average-template residual RMS ratio."""
    pre = np.asarray(raw_artifact, dtype=float)
    post = np.asarray(corrected_artifact, dtype=float)
    trig = np.asarray(trigger_samples, dtype=np.int64)
    spacing = int(round(np.median(np.diff(trig))))
    n = len(trig)
    pre_acc = np.zeros((pre.shape[0], spacing), dtype=float)
    post_acc = np.zeros_like(pre_acc)
    used = 0
    for k in range(int(edge_before), n - int(edge_after)):
        st = int(trig[k]); en = st + spacing
        if st < 0 or en > pre.shape[1] or en > post.shape[1]:
            continue
        pre_acc += sps.detrend(pre[:, st:en], axis=-1)
        post_acc += sps.detrend(post[:, st:en], axis=-1)
        used += 1
    if used == 0:
        return None, 0
    pre_t = pre_acc / used
    post_t = post_acc / used
    denom = float(np.sqrt(np.mean(pre_t ** 2)))
    ratio = float(np.sqrt(np.mean(post_t ** 2)) / denom) if denom > 0 else None
    return ratio, int(used)


def cropped_episode_residual_metrics(raw_crop, corr_crop, spacing):
    """Historical template ratio + temporal RMS ratio on aligned interior crop."""
    raw = np.asarray(raw_crop, dtype=float)
    post = np.asarray(corr_crop, dtype=float)
    n_ep = int(min(raw.shape[1], post.shape[1]) // int(spacing))
    if n_ep <= 0:
        return {"template_residual_ratio": None, "temporal_residual_rms_ratio": None, "n_epochs": 0}
    pre_acc = np.zeros((raw.shape[0], int(spacing)), dtype=float)
    post_acc = np.zeros_like(pre_acc)
    pre_sq = post_sq = 0.0
    for k in range(n_ep):
        st = k * int(spacing); en = st + int(spacing)
        dpre = sps.detrend(raw[:, st:en], axis=-1)
        dpost = post[:, st:en]
        pre_acc += dpre; post_acc += dpost
        pre_sq += float(np.sum(dpre ** 2)); post_sq += float(np.sum(dpost ** 2))
    pre_t = pre_acc / n_ep; post_t = post_acc / n_ep
    denom = float(np.sqrt(np.mean(pre_t ** 2)))
    return {
        "template_residual_ratio": float(np.sqrt(np.mean(post_t ** 2)) / denom) if denom > 0 else None,
        "temporal_residual_rms_ratio": float(math.sqrt(post_sq / pre_sq)) if pre_sq > 0 else None,
        "n_epochs": int(n_ep),
    }


def gradient_temporal_residual_rms_ratio(raw_artifact, corrected_artifact,
                                         trigger_samples, edge_before, edge_after):
    """Per-TR temporal residual RMS relative to per-TR detrended raw artifact."""
    pre = np.asarray(raw_artifact, dtype=float)
    post = np.asarray(corrected_artifact, dtype=float)
    trig = np.asarray(trigger_samples, dtype=np.int64)
    spacing = int(round(np.median(np.diff(trig))))
    n = len(trig)
    pre_sq, post_sq, count = 0.0, 0.0, 0
    for k in range(int(edge_before), n - int(edge_after)):
        st = int(trig[k]); en = st + spacing
        if st < 0 or en > pre.shape[1] or en > post.shape[1]:
            continue
        dpre = sps.detrend(pre[:, st:en], axis=-1)
        dpost = post[:, st:en]
        pre_sq += float(np.sum(dpre ** 2))
        post_sq += float(np.sum(dpost ** 2))
        count += dpre.size
    if count == 0 or pre_sq <= 0:
        return None
    return float(math.sqrt(post_sq / pre_sq))


# ------------------------- spectral / temporal metrics -------------------------
def make_raw_uv(eeg_uv, fs, eeg_names, ecg_uv=None, eog_uv=None):
    ch = list(eeg_names)
    data = [np.asarray(eeg_uv, dtype=float)]
    types = ["eeg"] * len(eeg_names)
    if ecg_uv is not None:
        ch.append("ECG")
        data.append(np.atleast_2d(ecg_uv))
        types.append("ecg")
    if eog_uv is not None:
        ch.append("EOG")
        data.append(np.atleast_2d(eog_uv))
        types.append("eog")
    arr = np.vstack(data) * 1e-6
    info = mne.create_info(ch, float(fs), ch_types=types, verbose="error")
    return mne.io.RawArray(arr, info, verbose="error")


def resample_raw_to_target(raw, target_sfreq=200.0):
    out = raw.copy().resample(
        target_sfreq, npad="auto", window="auto", pad="auto",
        method="fft", n_jobs=1, verbose="error"
    )
    return out, {"n_in": int(raw.n_times), "n_out": int(out.n_times),
                 "sfreq_in": float(raw.info["sfreq"]), "sfreq_out": float(out.info["sfreq"])}


def welch_band_power(x, fs, lo, hi, nperseg_s=8.0):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[None, :]
    n = x.shape[-1]
    nperseg = int(min(max(8, round(float(nperseg_s) * fs)), n))
    if nperseg % 2:
        nperseg -= 1
    nperseg = max(8, nperseg)
    f, p = sps.welch(x, fs=float(fs), nperseg=nperseg,
                     noverlap=nperseg // 2, window="hann",
                     detrend="constant", axis=-1)
    m = (f >= float(lo)) & (f <= float(hi))
    if not np.any(m):
        return 0.0
    vals = np.trapezoid(p[:, m], f[m], axis=-1) if hasattr(np, "trapezoid") else np.trapz(p[:, m], f[m], axis=-1)
    return float(np.mean(vals))


def waveform_metrics(corrected, truth):
    c = np.asarray(corrected, dtype=float)
    t = np.asarray(truth, dtype=float)
    denom_t = float(np.sum(t * t))
    denom_c = float(np.sum(c * c))
    slope = float(np.sum(c * t) / denom_t) if denom_t > 0 else None
    rel_rms = float(np.sqrt(np.mean((c - t) ** 2)) / (np.sqrt(np.mean(t ** 2)) + 1e-12))
    if c.ndim == 1:
        cc = c - c.mean(); tt = t - t.mean()
        corr = float(np.sum(cc * tt) / (np.sqrt(np.sum(cc * cc) * np.sum(tt * tt)) + 1e-12))
    else:
        vals = []
        for i in range(c.shape[0]):
            cc = c[i] - c[i].mean(); tt = t[i] - t[i].mean()
            vals.append(float(np.sum(cc * tt) / (np.sqrt(np.sum(cc * cc) * np.sum(tt * tt)) + 1e-12)))
        corr = float(np.mean(vals))
    return {
        "retention_slope": slope,
        "relative_rms_error": rel_rms,
        "correlation": corr,
        "rms_ratio": float(np.sqrt(np.mean(c ** 2)) / (np.sqrt(np.mean(t ** 2)) + 1e-12)),
    }


def temporal_autocovariance_error(corrected, truth, fs, max_lag_s=6.0, step_s=0.1):
    """Relative RMS difference of normalized autocovariance over selected lags."""
    c = np.asarray(corrected, dtype=float)
    t = np.asarray(truth, dtype=float)
    if c.ndim == 2:
        vals = [temporal_autocovariance_error(c[i], t[i], fs, max_lag_s, step_s) for i in range(c.shape[0])]
        return float(np.mean(vals))
    def ac(x):
        x = x - x.mean()
        n = len(x)
        f = np.fft.rfft(x, 2 * n)
        a = np.fft.irfft(f * np.conj(f))[:n]
        return a / (a[0] + 1e-12)
    lags = np.arange(0, int(round(max_lag_s * fs)) + 1, int(round(step_s * fs)))
    lags = lags[lags < len(c)]
    a1, a2 = ac(c), ac(t)
    return float(np.sqrt(np.mean((a1[lags] - a2[lags]) ** 2)))


def band_power_ratios(corrected, truth, fs, bands, nperseg_s=8.0):
    out = {}
    for name, (lo, hi) in bands.items():
        tp = welch_band_power(truth, fs, lo, hi, nperseg_s)
        cp = welch_band_power(corrected, fs, lo, hi, nperseg_s)
        out[name] = float(cp / tp) if tp > 0 else None
    return out


def spatial_covariance_error(corrected, truth):
    c = np.asarray(corrected, dtype=float)
    t = np.asarray(truth, dtype=float)
    tc = t - t.mean(axis=1, keepdims=True)
    cc = c - c.mean(axis=1, keepdims=True)
    Ct = tc @ tc.T
    Cc = cc @ cc.T
    denom = float(np.linalg.norm(Ct, "fro"))
    err = float(np.linalg.norm(Cc - Ct, "fro") / denom) if denom > 0 else None
    # correlation matrix error
    def corrmat(x):
        sd = np.std(x, axis=1, keepdims=True)
        z = (x - x.mean(axis=1, keepdims=True)) / (sd + 1e-12)
        return (z @ z.T) / x.shape[1]
    return {
        "covariance_relative_frobenius_error": err,
        "correlation_relative_frobenius_error": float(np.linalg.norm(corrmat(cc) - corrmat(tc), "fro")),
    }


def evaluate_neural_transfer(corrected_neural, truth_neural, fs, alpha_f_hz, source_maps,
                             bands, alpha_band=(8.0, 12.0)):
    """Evaluate isolated neural transfer from paired counterfactual outputs.

    source_maps: dict with orthonormal spatial columns for alpha, broadband,
    burst, transient. Projection recovers component time courses exactly for
    channelwise-linear AAS; cross terms vanish when maps are orthogonal.
    """
    corrected_neural = np.asarray(corrected_neural, dtype=float)
    truth_neural = np.asarray(truth_neural, dtype=float)
    out = {
        "whole": waveform_metrics(corrected_neural, truth_neural),
        "spatial_covariance": spatial_covariance_error(corrected_neural, truth_neural),
        "source_metrics": {},
    }
    for name, q in source_maps.items():
        if q is None:
            continue
        t_src = truth_neural.T @ q
        if float(np.sqrt(np.mean(t_src ** 2))) < 1e-12:
            continue
        c_src = corrected_neural.T @ q
        wm = waveform_metrics(c_src, t_src)
        wm["temporal_autocovariance_error"] = temporal_autocovariance_error(c_src, t_src, fs)
        if name == "alpha":
            wm["narrowband_power_ratio"] = (
                welch_band_power(c_src, fs, alpha_f_hz - 0.75, alpha_f_hz + 0.75)
                / welch_band_power(t_src, fs, alpha_f_hz - 0.75, alpha_f_hz + 0.75)
            )
            wm["alpha_band_power_ratio_8_12"] = (
                welch_band_power(c_src, fs, alpha_band[0], alpha_band[1])
                / welch_band_power(t_src, fs, alpha_band[0], alpha_band[1])
            )
        if name == "broadband":
            wm["band_power_ratios"] = band_power_ratios(c_src, t_src, fs, bands)
        out["source_metrics"][name] = wm
    return out


# ------------------------- ECG / BCG (official MNE) -------------------------
def dedup_refractory_events(detected, filtered_ecg, fs, refractory_s):
    refr = int(round(float(refractory_s) * float(fs)))
    detected = np.asarray(detected, dtype=np.int64)
    if len(detected) <= 1:
        return detected.copy(), []
    clusters = []
    cur = [int(detected[0])]
    for s in detected[1:]:
        if int(s) - cur[-1] < refr:
            cur.append(int(s))
        else:
            clusters.append(cur); cur = [int(s)]
    clusters.append(cur)
    kept_list = []; dropped = []
    for cl in clusters:
        if len(cl) == 1:
            kept_list.append(cl[0])
        else:
            vals = [abs(filtered_ecg[min(max(c, 0), len(filtered_ecg) - 1)]) for c in cl]
            best = cl[int(np.argmax(vals))]
            kept_list.append(best)
            dropped.extend([c for c in cl if c != best])
    return np.array(sorted(kept_list), dtype=np.int64), dropped


def detect_qrs_refractory(raw_with_ecg, config):
    qp = config["preprocessing"]["ecg_qrs"]
    events, ch_idx, average_pulse = find_ecg_events(
        raw_with_ecg, event_id=999, ch_name=qp["ch_name"], tstart=qp["tstart"],
        l_freq=qp["l_freq"], h_freq=qp["h_freq"], qrs_threshold=qp["qrs_threshold"],
        filter_length=qp["filter_length"], return_ecg=False,
        reject_by_annotation=qp["reject_by_annotation"], verbose="error"
    )
    detected = events[:, 0].astype(np.int64) if len(events) else np.array([], dtype=np.int64)
    fs = float(raw_with_ecg.info["sfreq"])
    ecg_raw = raw_with_ecg.get_data(picks=[qp["ch_name"]])[0].astype(float)
    if len(detected) <= 1:
        kept = detected.copy(); dropped = []
    else:
        ecg_f = mne.filter.filter_data(
            ecg_raw, fs, qp["l_freq"], qp["h_freq"], None, qp["filter_length"],
            0.5, 0.5, 1, "fir", None, copy=False, phase="zero-double",
            fir_window="hann", fir_design="firwin2", verbose="error"
        )
        kept, dropped = dedup_refractory_events(detected, ecg_f, fs, qp["refractory_dedup_s"])
    rr = np.diff(kept) / fs if len(kept) > 1 else np.array([])
    duration_min = raw_with_ecg.n_times / fs / 60.0
    retained_pulse = float(len(kept) / duration_min) if duration_min > 0 else 0.0
    errs = []
    if len(kept) < 2:
        errs.append("fewer_than_2_retained_beats")
    if not (qp["average_pulse_range_bpm"][0] <= retained_pulse <= qp["average_pulse_range_bpm"][1]):
        errs.append(f"retained_pulse_out_of_range={retained_pulse:.2f}")
    return {
        "detected_events": int(len(detected)), "retained_events": int(len(kept)),
        "dropped_refractory_events": int(len(dropped)),
        "detected_samples": detected, "retained_samples": kept,
        "rr_s_min_median_max": [float(rr.min()), float(np.median(rr)), float(rr.max())] if len(rr) else None,
        "average_pulse_bpm_official_detected": float(average_pulse),
        "retained_pulse_bpm": retained_pulse,
        "ecg_channel_index": int(ch_idx) if ch_idx is not None else None,
        "ok": len(errs) == 0, "errors": errs,
    }


def apply_ssp_bcg(raw, ecg_ch_name, n_eeg, config):
    p = config["preprocessing"]["bcg"]["ssp_params"]
    out = compute_proj_ecg(
        raw.copy(), ch_name=ecg_ch_name, n_eeg=int(n_eeg), avg_ref=p.get("avg_ref", False),
        no_proj=p.get("no_proj", True), l_freq=p["l_freq"], h_freq=p["h_freq"],
        ecg_l_freq=p["ecg_l_freq"], ecg_h_freq=p["ecg_h_freq"], average=p["average"],
        filter_length=p["filter_length"], reject=p["reject"], n_jobs=p["n_jobs"],
        copy=True, verbose="error"
    )
    projs = list(out[0]) if isinstance(out, tuple) else list(out)
    raw_out = raw.copy()
    if projs:
        raw_out.add_proj(projs); raw_out.apply_proj()
    return raw_out, {"method": f"ssp_rank{n_eeg}", "projectors": len(projs),
                     "mne_version": mne.__version__}


def _filter_1_35(data_uv, fs):
    return mne.filter.filter_data(
        np.asarray(data_uv, dtype=float), float(fs), 1.0, 35.0, None, "10s",
        0.5, 0.5, 1, "fir", None, copy=True, phase="zero-double",
        fir_window="hann", fir_design="firwin2", verbose="error"
    )


def evoked_template_rms(data_uv, qrs_times, fs, tmin, tmax, baseline, matched_filter=False):
    arr = np.asarray(data_uv, dtype=float)
    if matched_filter:
        arr = _filter_1_35(arr, fs)
    pre = int(round(-tmin * fs)); post = int(round(tmax * fs))
    segs = []
    for tq in qrs_times:
        idx = int(round(float(tq) * fs))
        st, en = idx - pre, idx + post + 1
        if st < 0 or en > arr.shape[1]:
            continue
        seg = arr[:, st:en].copy()
        if baseline is not None:
            b0, b1 = baseline
            i0 = int(round((b0 - tmin) * fs)); i1 = int(round((b1 - tmin) * fs))
            if i1 <= i0:
                i1 = i0 + 1
            seg -= seg[:, i0:i1].mean(axis=1, keepdims=True)
        segs.append(seg)
    if not segs:
        return None, 0
    avg = np.mean(segs, axis=0)
    return float(np.sqrt(np.mean(avg ** 2))), len(segs)


def bcg_metrics(pre_uv, post_uv, qrs_times, fs, hr_hz):
    pre_m, n1 = evoked_template_rms(pre_uv, qrs_times, fs, -0.2, 0.4, None, matched_filter=True)
    post_m, n2 = evoked_template_rms(post_uv, qrs_times, fs, -0.2, 0.4, None, matched_filter=True)
    pre_f, n3 = evoked_template_rms(pre_uv, qrs_times, fs, -0.4, 0.6, (-0.4, -0.3), matched_filter=False)
    post_f, n4 = evoked_template_rms(post_uv, qrs_times, fs, -0.4, 0.6, (-0.4, -0.3), matched_filter=False)
    def harmonic_power(x):
        f, p = sps.welch(x, fs=fs, nperseg=min(2048, x.shape[1]),
                         noverlap=min(1024, x.shape[1] // 2), axis=-1)
        tot = np.zeros(p.shape[0], dtype=float)
        for k in range(1, 6):
            lo, hi = max(0.0, (k - 0.25) * hr_hz), (k + 0.25) * hr_hz
            tot += p[:, (f >= lo) & (f <= hi)].sum(axis=1)
        return float(np.sum(tot))
    hp_pre = harmonic_power(pre_uv); hp_post = harmonic_power(post_uv)
    return {
        "matched_domain_pre_rms_uv": pre_m, "matched_domain_post_rms_uv": post_m,
        "matched_domain_template_residual_ratio": (post_m / pre_m) if pre_m and pre_m > 0 else None,
        "matched_domain_epochs": [n1, n2],
        "full_window_pre_rms_uv": pre_f, "full_window_post_rms_uv": post_f,
        "full_window_template_residual_ratio": (post_f / pre_f) if pre_f and pre_f > 0 else None,
        "full_window_epochs": [n3, n4],
        "harmonic_power_pre": hp_pre, "harmonic_power_post": hp_post,
        "inps_harmonic_power_ratio": (hp_pre / hp_post) if hp_post and hp_post > 0 else None,
        "hr_hz_used": float(hr_hz),
    }

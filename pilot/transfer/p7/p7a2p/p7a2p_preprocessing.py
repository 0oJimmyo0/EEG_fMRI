#!/usr/bin/env python3
"""P7-A2-P task-local EEG-fMRI preprocessing components (synthetic qualification).

Official-source wrappers:
- MNE-Python 1.13.2: remove_fmri_gradient_artifact (AAS; Allen et al. 2000),
  Raw.resample, find_ecg_events/qrs_detector, compute_proj_ecg (SSP),
  apply_pca_obs (OBS; Niazy et al. 2005), compute_proj_eog (SSP), ICA,
  filter_data. Sources: https://github.com/mne-tools/mne-python/tree/v1.13.2
- nilearn 0.12.1 spm_hrf: https://github.com/nilearn/nilearn/tree/0.12.1

All functions are public-safe synthetic/abstraction components. No participant
data, private paths, payloads or checkpoints are used. Callers must supply
synthetic or authorized in-memory arrays only.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json, math
from pathlib import Path
import numpy as np
import scipy.signal as sps
import mne
mne.set_log_level("ERROR")
from mne.preprocessing import (
    compute_proj_ecg, apply_pca_obs, compute_proj_eog, remove_fmri_gradient_artifact,
    find_ecg_events, ICA,
)

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "P7A2P_FROZEN_PILOT_CONFIG.json"


def load_config(path=None):
    return json.loads(Path(path or CONFIG_PATH).read_text(encoding="utf-8"))


def max_possible_support_frames(n_volumes, tr_s, edge_before=4, edge_after=4):
    """P7-A1a AAS interior edge + full 16-s pre-trigger history formula."""
    return int(n_volumes - edge_before - edge_after - math.ceil(16.0 / tr_s - 1e-12))


def minimum_volumes_for_support(support_frames, tr_s, edge_before=4, edge_after=4):
    return int(support_frames + edge_before + edge_after + math.ceil(16.0 / tr_s - 1e-12))


# ------------------------- trigger alignment -------------------------
def validate_trigger_series(trigger_samples, fs_raw, tr_s, config):
    """Validate raw trigger samples and return spacing/drift diagnostics."""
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
    expected = float(tr_s) * float(fs_raw)
    tr_med_ms = abs(med / fs_raw - tr_s) * 1000.0
    jitter_samples = int(np.max(np.abs(diffs - med))) if len(diffs) else 0
    if tr_med_ms > al["require_tr_median_tolerance_ms"]:
        errs.append(f"median_spacing_error_ms={tr_med_ms:.3f}")
    if jitter_samples > al["max_jitter_raw_samples"]:
        errs.append(f"jitter_samples={jitter_samples}>{al['max_jitter_raw_samples']}")
    # linear clock-drift fit: sample time vs volume index
    t = a.astype(float) / fs_raw
    idx = np.arange(len(t), dtype=float)
    A = np.column_stack([np.ones_like(idx), idx])
    coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    resid = t - (coef[0] + coef[1] * idx)
    drift_ppm = (coef[1] - tr_s) / tr_s * 1e6
    max_resid_ms = float(np.max(np.abs(resid)) * 1000.0)
    cumulative_drift_ms = abs(float((coef[1] - tr_s) * (len(t) - 1) * 1000.0))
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
    """Enumerate frozen five-dummy hypotheses; require a unique mapping.

    evidence may contain {"dummy_position": "leading"|"trailing"|"none"} when
    counts alone are degenerate (H1 vs H2). Without evidence a 666-trigger /
    661-saved-volume count is ambiguous -> STOP.
    """
    al = config["alignment"]
    tr = validate_trigger_series(trigger_samples, fs_raw, tr_s, config)
    evidence = evidence or {}
    if not tr["ok"]:
        return {"ok": False, "status": "FAIL_TRIGGER_VALIDATION", "validation": tr,
                "compatible": [], "mapping": None}
    ntrig = len(trigger_samples)
    compatible = []
    # Check each frozen hypothesis for count compatibility
    for hname, h in al["hypotheses"].items():
        if hname.startswith("H4") or "action" in h:
            continue
        if h["bold_volumes"] == n_bold_saved and h["trigger_count"] == ntrig:
            compatible.append(hname)
    # Evidence disambiguation for H1/H2 degeneracy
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


# ------------------------- Raw helpers -------------------------
def make_raw_uv(eeg_uv, fs, eeg_names, ecg_uv=None, eog_uv=None):
    ch = list(eeg_names)
    data = [np.asarray(eeg_uv, dtype=float)]
    types = ["eeg"] * len(eeg_names)
    if ecg_uv is not None:
        ch.append("ECG"); data.append(np.atleast_2d(ecg_uv)); types.append("ecg")
    if eog_uv is not None:
        ch.append("EOG"); data.append(np.atleast_2d(eog_uv)); types.append("eog")
    arr = np.vstack(data) * 1e-6  # MNE SI volts, single conversion from uV
    info = mne.create_info(ch, float(fs), ch_types=types, verbose="error")
    return mne.io.RawArray(arr, info, verbose="error")


def resample_raw_to_target(raw, target_sfreq=200.0):
    """Official MNE anti-aliased FFT resampling (P7-A1a pinned call)."""
    out = raw.copy().resample(
        target_sfreq, npad="auto", window="auto", pad="auto", method="fft", n_jobs=1, verbose="error"
    )
    return out, {"n_in": int(raw.n_times), "n_out": int(out.n_times),
                 "sfreq_in": float(raw.info["sfreq"]), "sfreq_out": float(out.info["sfreq"])}


# ------------------------- Gradient AAS -------------------------
def gradient_aas_crop(raw, trigger_samples, tr_s, config, picks=None):
    """Official MNE AAS gradient correction + corrected-interior crop."""
    gp = config["preprocessing"]["gradient"]
    trig = np.asarray(trigger_samples, dtype=np.int64)
    n_tr = len(trig)
    picks_use = list(raw.ch_names) if picks is None else list(picks)
    raw_gac = remove_fmri_gradient_artifact(
        raw, trig, window=tuple(gp["window"]), tr_tol=gp["tr_tol"],
        picks=picks_use, method=gp["method"], copy=True, verbose="error"
    )
    before, after = gp["window"]
    if n_tr <= before + after:
        raise ValueError("too_few_volumes_for_AAS_edges")
    start = int(trig[before])
    last_corr_tr = n_tr - after - 1
    spacing = int(round(np.median(np.diff(trig))))
    end = int(min(trig[last_corr_tr] + spacing, trig[n_tr - after], raw_gac.n_times))
    data = raw_gac.get_data(picks=picks_use)[:, start:end].copy()
    info = mne.create_info(picks_use, raw_gac.info["sfreq"],
                           ch_types=[raw_gac.get_channel_types(picks=picks_use)[i] for i in range(len(picks_use))],
                           verbose="error")
    raw_corr = mne.io.RawArray(data, info, verbose="error")
    trig_rel = (trig - start) / float(raw_gac.info["sfreq"])
    n_samples = int(raw_corr.n_times)
    fs = float(raw_corr.info["sfreq"])
    idx_target = np.rint(trig_rel * config["contract"]["target_fs_hz"]).astype(np.int64)
    residual_ms = float(np.max(np.abs(idx_target / config["contract"]["target_fs_hz"] - trig_rel)) * 1000.0)
    return raw_corr, {
        "method": "MNE 1.13.2 remove_fmri_gradient_artifact AAS window=(4,4) tr_tol=1",
        "n_tr": int(n_tr), "uncorrected_edge_trs_each_side": [before, after],
        "crop_start_sample_native": start, "crop_end_sample_native_exclusive": end,
        "last_corrected_tr_index": int(last_corr_tr),
        "n_corrected_interior_trs": int(n_tr - before - after),
        "max_possible_support_after_history": max_possible_support_frames(n_tr, tr_s, before, after),
        "trigger_times_rel_s": trig_rel, "target_fs_indices": idx_target,
        "n_samples_target": None,  # filled after resample
        "mapping_residual_ms_max": residual_ms,
    }


def gradient_template_metric(pre_uv, post_uv, trig_samples, tr_s, fs, eeg_n=19, edge_before=4, edge_after=4):
    """Gradient-locked average template RMS ratio over corrected interior TRs."""
    trig = np.asarray(trig_samples, dtype=np.int64)
    spacing = int(round(np.median(np.diff(trig))))
    before, after = int(edge_before), int(edge_after)
    pre_acc = np.zeros((eeg_n, spacing), dtype=float)
    post_acc = np.zeros((eeg_n, spacing), dtype=float)
    n = 0
    for k in range(before, len(trig) - after):
        st = int(trig[k]); en = st + spacing
        if en > pre_uv.shape[1]:
            continue
        pre_acc += sps.detrend(pre_uv[:eeg_n, st:en], axis=-1)
        post_acc += sps.detrend(post_uv[:eeg_n, st:en], axis=-1)
        n += 1
    pre_t = pre_acc / max(1, n); post_t = post_acc / max(1, n)
    return float(np.sqrt(np.mean(post_t ** 2)) / np.sqrt(np.mean(pre_t ** 2))), n


# ------------------------- EOG SSP -------------------------
def apply_eog_ssp(raw, eeg_names, eog_name, config):
    ep = config["preprocessing"]["eog"]
    out = compute_proj_eog(
        raw.copy(), ch_name=eog_name, n_eeg=ep["n_eeg"], avg_ref=ep["avg_ref"],
        no_proj=ep["no_proj"], l_freq=ep["l_freq"], h_freq=ep["h_freq"],
        eog_l_freq=ep["eog_l_freq"], eog_h_freq=ep["eog_h_freq"],
        average=ep["average"], filter_length=ep["filter_length"], reject=ep["reject"],
        n_jobs=ep["n_jobs"], copy=True, verbose="error"
    )
    projs = list(out[0]) if isinstance(out, tuple) else list(out)
    raw_eye = raw.copy()
    if projs:
        raw_eye.add_proj(projs)
        raw_eye.apply_proj()
    return raw_eye, {"projectors_estimated": len(projs),
                     "projector_descriptions": [str(p.get("desc", "")) for p in projs]}


# ------------------------- ECG/QRS -------------------------

def dedup_refractory_events(detected, filtered_ecg, fs, refractory_s):
    """Deterministic predeclared refractory dedup of detected QRS samples.

    Events within < refractory_s are clustered; the event with largest
    absolute filtered ECG amplitude is retained. Returns (kept, dropped).
    """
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
    """Official MNE find_ecg_events + predeclared 250-ms refractory dedup."""
    qp = config["preprocessing"]["ecg_qrs"]
    raw = raw_with_ecg
    events, ch_idx, average_pulse = find_ecg_events(
        raw, event_id=999, ch_name=qp["ch_name"], tstart=qp["tstart"],
        l_freq=qp["l_freq"], h_freq=qp["h_freq"], qrs_threshold=qp["qrs_threshold"],
        filter_length=qp["filter_length"], return_ecg=False,
        reject_by_annotation=qp["reject_by_annotation"], verbose="error"
    )
    detected = events[:, 0].astype(np.int64) if len(events) else np.array([], dtype=np.int64)
    fs = float(raw.info["sfreq"])
    # Filter ECG with the same official filter settings as find_ecg_events for max-amplitude tie-breaking
    ecg_raw = raw.get_data(picks=[qp["ch_name"]])[0].astype(float)
    if len(detected) <= 1:
        kept = detected.copy()
        dropped = []
    else:
        ecg_f = mne.filter.filter_data(
            ecg_raw, fs, qp["l_freq"], qp["h_freq"], None, qp["filter_length"],
            0.5, 0.5, 1, "fir", None, copy=False, phase="zero-double",
            fir_window="hann", fir_design="firwin2", verbose="error"
        )
        kept, dropped = dedup_refractory_events(detected, ecg_f, fs, qp["refractory_dedup_s"])
    rr = np.diff(kept) / fs if len(kept) > 1 else np.array([])
    duration_min = raw.n_times / fs / 60.0
    retained_pulse = float(len(kept) / duration_min) if duration_min > 0 else 0.0
    errs = []
    if len(kept) < 2:
        errs.append("fewer_than_2_retained_beats")
    if not (qp["average_pulse_range_bpm"][0] <= retained_pulse <= qp["average_pulse_range_bpm"][1]):
        errs.append(f"retained_pulse_out_of_range={retained_pulse:.2f}")
    return {
        "detected_events": int(len(detected)),
        "retained_events": int(len(kept)),
        "dropped_refractory_events": int(len(dropped)),
        "detected_samples": detected,
        "retained_samples": kept,
        "rr_s_min_median_max": [float(rr.min()), float(np.median(rr)), float(rr.max())] if len(rr) else None,
        "average_pulse_bpm_official_detected": float(average_pulse),
        "retained_pulse_bpm": retained_pulse,
        "ecg_channel_index": int(ch_idx) if ch_idx is not None else None,
        "ok": len(errs) == 0, "errors": errs,
    }


# ------------------------- BCG methods -------------------------
def apply_ssp_bcg(raw, ecg_ch_name, n_eeg, config):
    p = config["preprocessing"]["bcg_candidates"][f"ssp_rank{n_eeg}"]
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
                     "explained_var": [float(p.get("explained_var", np.nan)) for p in projs]}


def apply_obs_bcg(raw, eeg_names, qrs_samples, fs, n_components, config):
    qrs_times = np.asarray(qrs_samples, dtype=float) / float(fs)
    out = apply_pca_obs(raw.copy(), picks=list(eeg_names), qrs_times=qrs_times,
                        n_components=int(n_components), n_jobs=1, copy=True, verbose="error")
    return out, {"method": f"obs_rank{n_components}", "n_components": int(n_components),
                 "qrs_times_count": int(len(qrs_times))}


def apply_ica_ecg_bcg(raw, eeg_names, ecg_ch_name, top_k, config):
    """Official MNE ICA on EEG; remove top-k ICs by |corr(IC, ECG)|."""
    p = config["preprocessing"]["bcg_candidates"][f"ica_ecg_top{top_k}"]
    eeg_raw = raw.copy().pick(list(eeg_names))
    ica = ICA(n_components=p["n_components"], method=p["method"],
              random_state=p["random_state"], max_iter=p["max_iter"],
              fit_params=dict(tol=p.get("tol", 1e-4)), verbose="error")
    ica.fit(eeg_raw, verbose="error")
    sources = ica.get_sources(eeg_raw).get_data()  # n_comp x n_times
    ecg = raw.get_data(picks=[ecg_ch_name])[0].astype(float)
    ecg = ecg - ecg.mean()
    corrs = []
    for k in range(sources.shape[0]):
        s = sources[k] - sources[k].mean()
        denom = np.sqrt(np.sum(s * s) * np.sum(ecg * ecg))
        corrs.append(abs(float(np.sum(s * ecg) / denom)) if denom > 0 else 0.0)
    order = list(np.argsort(corrs)[::-1][:int(top_k)])
    raw_out = raw.copy()
    ica.exclude = order
    raw_clean_eeg = ica.apply(raw_out.copy().pick(list(eeg_names)), verbose="error")
    # replace EEG channels in full raw copy with ICA-cleaned EEG, preserve ECG/EOG untouched
    data_full = raw_out.get_data()
    data_clean = raw_clean_eeg.get_data()
    idx = [raw_out.ch_names.index(c) for c in eeg_names]
    data_full[idx, :] = data_clean
    raw_full = mne.io.RawArray(data_full, raw_out.info, verbose="error")
    return raw_full, {"method": f"ica_ecg_top{top_k}", "selected_components": [int(x) for x in order],
                      "abs_corr_with_ecg": [float(corrs[x]) for x in order],
                      "all_corrs_sorted_desc": sorted([float(c) for c in corrs], reverse=True)[:5]}


def apply_bcg_method(method, raw, eeg_names, ecg_name, qrs_det, fs, config):
    if method == "no_correction":
        return raw.copy(), {"method": method}
    if method.startswith("ssp_rank"):
        n = int(method.replace("ssp_rank", ""))
        return apply_ssp_bcg(raw, ecg_name, n, config)
    if method.startswith("obs_rank"):
        n = int(method.replace("obs_rank", ""))
        return apply_obs_bcg(raw, eeg_names, qrs_det["retained_samples"], fs, n, config)
    if method.startswith("ica_ecg_top"):
        k = int(method.replace("ica_ecg_top", ""))
        return apply_ica_ecg_bcg(raw, eeg_names, ecg_name, k, config)
    raise ValueError(f"unknown BCG method {method}")


# ------------------------- Metrics / QC / support -------------------------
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
            if i1 <= i0: i1 = i0 + 1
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
        f, p = sps.welch(x, fs=fs, nperseg=min(2048, x.shape[1]), noverlap=min(1024, x.shape[1] // 2), axis=-1)
        tot = np.zeros(p.shape[0], dtype=float)
        bands = []
        for k in range(1, 6):
            lo, hi = max(0.0, (k - 0.25) * hr_hz), (k + 0.25) * hr_hz
            bands.append((lo, hi))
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


def neural_retention_slope(corrected_uv, truth_uv):
    C = np.asarray(corrected_uv, dtype=float); T = np.asarray(truth_uv, dtype=float)
    denom = float(np.sum(T * T))
    if denom <= 0:
        return None
    return float(np.sum(C * T) / denom)


def channel_qc_uv(eeg_uv, eeg_names, required_names, config):
    qc = config["preprocessing"]["channel_qc"]
    data = np.asarray(eeg_uv, dtype=float)
    nonfinite = np.sum(~np.isfinite(data), axis=1)
    std = np.std(data, axis=1)
    rms = np.sqrt(np.mean(data ** 2, axis=1))
    finite_rms = rms[np.isfinite(rms)]
    med = float(np.median(finite_rms)) if finite_rms.size else 0.0
    iqr = float(np.percentile(finite_rms, 75) - np.percentile(finite_rms, 25)) if finite_rms.size else 0.0
    thr = med + qc["outlier_rms_median_plus_k_iqr"] * iqr
    bad = (nonfinite > 0) | (std <= qc["flatline_std_uv_max"]) | (rms > thr) | ~np.isfinite(data).all(axis=1)
    names = list(eeg_names)
    missing_req = [r for r in required_names if r not in names]
    bad_names = [n for n, b in zip(names, bad) if b]
    req_bad = [r for r in required_names if r in bad_names]
    return {
        "n_channels": int(data.shape[0]), "channel_rms_uv_median": med, "channel_rms_uv_iqr": iqr,
        "channel_rms_threshold_uv": thr, "n_nonfinite_channels": int(np.sum(nonfinite > 0)),
        "n_flatline_channels": int(np.sum(std <= qc["flatline_std_uv_max"])),
        "bad_channel_names": bad_names, "required19_missing": missing_req,
        "required19_bad": req_bad, "required19_all_good": len(missing_req) == 0 and len(req_bad) == 0,
        "required19_all_present": len(missing_req) == 0,
        "all_finite": bool(np.isfinite(data).all()),
    }


def bad_interval_and_support(eeg_uv, fs, trigger_samples_200, n_vol, config, ch_qc_good=True):
    """Official nilearn SPM HRF contamination propagation + contiguous support."""
    from nilearn.glm.first_level import spm_hrf
    bp = config["preprocessing"]["bad_interval"]
    tr = config["contract"]["tr_s"]
    frame_samples = int(round(tr * fs))
    win_samples = int(round(16.0 * fs))
    # 1-15 Hz zero-phase FIR (MNE official)
    filt = mne.filter.filter_data(np.asarray(eeg_uv, dtype=float), float(fs), bp["l_freq"], bp["h_freq"],
                                  None, "10s", 0.5, 0.5, 1, "fir", None, copy=True,
                                  phase="zero", fir_window="hann", fir_design="firwin2", verbose="error")
    sample_rms = np.sqrt(np.mean(filt ** 2, axis=0))
    frame_amp = np.full(n_vol, np.nan)
    frame_defined = np.zeros(n_vol, dtype=bool)
    for k in range(n_vol):
        st = int(trigger_samples_200[k]); en = st + frame_samples
        if st >= 0 and en <= sample_rms.shape[0]:
            frame_amp[k] = float(np.mean(sample_rms[st:en])); frame_defined[k] = True
    vals = frame_amp[frame_defined]
    med = float(np.median(vals)); iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
    thr = med + 6.0 * iqr
    direct = np.zeros(n_vol, dtype=bool)
    direct[frame_defined] = vals > thr
    h = np.asarray(spm_hrf(t_r=tr, oversampling=50, time_length=32.0, onset=0.0), dtype=float)
    os_ = 50
    nb = len(h) // os_
    htr = h[: nb * os_].reshape(nb, os_).sum(axis=1)
    htr = htr / htr.sum()
    conv = np.convolve(direct.astype(float), htr)[:n_vol]
    contaminated = direct | (conv > 0)
    contam_intervals = []
    for j in np.where(contaminated)[0]:
        st = int(trigger_samples_200[j]); en = st + frame_samples
        if st >= 0 and en <= sample_rms.shape[0]:
            contam_intervals.append((st, en))
    valid = np.zeros(n_vol, dtype=bool)
    reasons = []
    for k in range(n_vol):
        idx_k = int(trigger_samples_200[k])
        start_idx = idx_k - win_samples
        rs = []
        if not ch_qc_good:
            rs.append("channel_qc_fail")
        if start_idx < 0 or (idx_k + frame_samples) > sample_rms.shape[0]:
            rs.append("outside_corrected_or_insufficient_16s_history")
        if contam_intervals and any(not (idx_k <= a or start_idx >= b) for a, b in contam_intervals):
            rs.append("contaminated_overlap_in_16s_window")
        if bool(contaminated[k]):
            rs.append("target_frame_contaminated")
        valid[k] = len(rs) == 0
        reasons.append(rs)
    longest = 0; cur = 0; best = None; cur_start = None
    for k, v in enumerate(valid):
        if v:
            if cur == 0: cur_start = k
            cur += 1
            if cur > longest:
                longest = cur; best = [int(cur_start), int(k)]
        else:
            cur = 0
    return {
        "n_frames": int(n_vol), "frame_samples": frame_samples, "win_samples": win_samples,
        "n_defined_frames": int(frame_defined.sum()), "frame_rms_threshold_uv": thr,
        "direct_outlier_frames": [int(x) for x in np.where(direct)[0]],
        "hrf_tr_len": int(len(htr)),
        "hrf_convolved_positive_frames": [int(x) for x in np.where(conv > 0)[0]],
        "contaminated_frames": [int(x) for x in np.where(contaminated)[0]],
        "valid_frames_total": int(valid.sum()), "longest_contiguous_valid_frames": int(longest),
        "longest_span_inclusive": best, "valid_mask": valid.tolist(),
        "reasons_by_frame": reasons[:20],  # public-safe compact diagnostic preview
    }


def expected_first_last_valid(n_saved_volumes, tr_s, fs_target=200.0, edge_before=4, edge_after=4):
    """Indices in aligned trigger list that can be valid after AAS crop + 16-s history."""
    n_tr = int(n_saved_volumes)
    last = n_tr - edge_after - 1
    first = edge_before + int(math.ceil(16.0 / tr_s - 1e-12))
    count = max(0, last - first + 1)
    return {"first_valid_trigger_index": first, "last_valid_trigger_index": last,
            "max_possible_count": count,
            "formula": "V - edge_before - edge_after - ceil(16/TR)"}

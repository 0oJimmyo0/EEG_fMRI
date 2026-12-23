#!/usr/bin/env python3
"""ICME-R11B EEG processing primitives using pinned official MNE 1.13.2 APIs.
Implements frozen config alignment/gradient/BCG/QC rules; no fitting/scoring.
"""
from __future__ import annotations
import collections, csv, json, math, os, pathlib, time
import numpy as np
from scipy import signal
import mne
from mne.preprocessing._fmri_gradient import GradientRemover
from mne.preprocessing import find_ecg_events, compute_proj_ecg
from r11b_common import STD19, STD_IDX
mne.set_log_level("ERROR")

def parse_events_ttl(events_tsv, edf_duration_s, cfg):
    rows = list(csv.DictReader(open(events_tsv, encoding="utf-8-sig"), delimiter="\t"))
    onset10 = [float(r["onset"]) for r in rows if str(r["trial_type"]) == "10"]
    a = cfg["alignment_and_dummy_contract"]
    errs = []
    n_min = int(a["trigger_validation"]["min_ttl_count_classical"])
    if len(onset10) < n_min:
        errs.append(f"ttl_count={len(onset10)}<{n_min}")
    trig = np.round(np.asarray(onset10, dtype=np.float64) * 1000.0).astype(np.int64)
    if len(trig) > 1:
        if len(np.unique(trig)) != len(trig):
            errs.append("duplicate_ttl")
        if not np.all(np.diff(trig) > 0):
            errs.append("non_increasing_ttl")
        d = np.diff(trig)
        tol = int(a["trigger_validation"]["spacing_tolerance_samples"])
        if len(d) and int(np.max(np.abs(d - 2000))) > tol:
            errs.append(f"spacing_jitter={int(np.max(np.abs(d-2000)))}>{tol}")
    if len(trig) and (trig[0] < 0 or trig[-1] >= int(round(edf_duration_s * 1000.0))):
        errs.append("ttl_outside_edf")
    return {"ok": len(errs) == 0, "errors": errs, "trigger_samples": trig,
            "n_ttl": int(len(trig)), "first_ttl_s": float(trig[0] / 1000.0) if len(trig) else None,
            "last_ttl_s": float(trig[-1] / 1000.0) if len(trig) else None,
            "spacing_max_jitter_samples": int(np.max(np.abs(np.diff(trig) - 2000))) if len(trig) > 1 else None}

def gradient_envelope_alignment(raw_std19_uv, fs, trig_samples, bold_nvol, cfg):
    """Frozen gradient-artifact envelope rule: determine leading m / trailing d-m extra BOLD volumes."""
    al = cfg["alignment_and_dummy_contract"]["gradient_envelope_alignment"]
    x = np.asarray(raw_std19_uv, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != 19:
        raise ValueError("raw std19 shape must be 19 x N")
    fs = float(fs); block = int(round(0.1 * fs)); n = x.shape[1]
    nb = n // block
    if nb < 20: raise ValueError("too few blocks")
    blocks = x[:, :nb * block].reshape(19, nb, block)
    d1 = np.diff(blocks, axis=2)
    # RMS over samples per block/channel, median across 19 channels
    val = np.sqrt(np.mean(d1 ** 2, axis=2))
    p = np.median(val, axis=0)
    bwin = max(1, int(round(0.5 / 0.1)))
    baseline = float(np.median(np.concatenate([p[:bwin], p[-bwin:]])))
    central = float(np.median(p[nb // 4: nb - nb // 4]))
    if not (np.isfinite(baseline) and np.isfinite(central) and baseline > 0 and central > 0):
        return {"ok": False, "status": "FAIL_ENVELOPE_BASELINE", "baseline": baseline, "central": central}
    thr = math.sqrt(baseline * central)
    active = p > thr
    # merge false gaps <= 0.5 s
    max_gap = int(round(float(al["active_merge_gap_s"]) / 0.1))
    i = 0
    while i < nb:
        if not active[i]:
            j = i
            while j < nb and not active[j]: j += 1
            if i > 0 and j < nb and (j - i) <= max_gap:
                active[i:j] = True
            i = j
        else:
            i += 1
    # longest true segment
    best = (0, 0, 0); cur_start = None
    for i in range(nb):
        if active[i] and cur_start is None: cur_start = i
        if (not active[i] or i == nb - 1) and cur_start is not None:
            end = i if (not active[i]) else i + 1
            if end - cur_start > best[0]:
                best = (end - cur_start, cur_start, end)
            cur_start = None
    if best[0] == 0:
        return {"ok": False, "status": "FAIL_NO_ACTIVE_GRADIENT_SEGMENT", "baseline": baseline, "central": central, "threshold": thr}
    _, bs, be = best
    t_on = bs * block / fs
    t_off = be * block / fs
    t_on = max(0.0, t_on - 0.5 * block / fs)
    t_off = min(n / fs, t_off + 0.5 * block / fs)
    TR = 2.0
    n10 = len(trig_samples)
    d = int(bold_nvol) - n10
    max_d = int(cfg["alignment_and_dummy_contract"]["volume_count"]["max_extra_volumes_d"])
    if d < 0 or d > max_d:
        return {"ok": False, "status": "FAIL_EXTRA_VOLUME_COUNT", "d": d, "n_ttl": n10, "bold_nvol": int(bold_nvol)}
    t_first = float(trig_samples[0]) / fs
    t_last = float(trig_samples[-1]) / fs
    tol = float(al["tolerance_s"]); dtol = float(al["duration_tolerance_s"])
    duration = t_off - t_on
    hyps = []
    for m in range(d + 1):
        onset_exp = t_first - m * TR
        end_exp = t_last + TR + (d - m) * TR
        on_err = abs(t_on - onset_exp)
        off_err = abs(t_off - end_exp)
        dur_err = abs(duration - bold_nvol * TR)
        hyps.append({"m_leading": m, "d_trailing": d - m, "expected_onset_s": float(onset_exp), "expected_end_s": float(end_exp),
                     "onset_abs_err_s": float(on_err), "end_abs_err_s": float(off_err), "duration_abs_err_s": float(dur_err),
                     "pass": bool(on_err <= tol and off_err <= tol and dur_err <= dtol)})
    passing = [h for h in hyps if h["pass"]]
    base = {"baseline_block_rms": baseline, "central_block_rms": central, "threshold": thr,
            "observed_scan_onset_s": float(t_on), "observed_scan_end_s": float(t_off),
            "observed_duration_s": float(duration), "bold_nvol": int(bold_nvol), "n_ttl": int(n10), "d": d,
            "hypotheses": hyps, "passing_hypotheses": [h["m_leading"] for h in passing]}
    if len(passing) != 1:
        base.update({"ok": False, "status": "FAIL_ALIGNMENT_AMBIGUOUS_OR_INCONSISTENT"})
        return base
    m = int(passing[0]["m_leading"])
    base.update({"ok": True, "status": "PASS_UNIQUE_ALIGNMENT", "m_leading": m, "d_trailing": d - m,
                 "analyzed_bold_volume_indices": [m, m + n10 - 1], "effective_analyzed_volumes": n10})
    return base

def aas_crop_resample(data_uv, fs, trig_samples, cfg, ch_names=None, ch_types=None):
    """Official MNE GradientRemover AAS at native fs, crop corrected interior, resample to 200 Hz."""
    g = cfg["gradient_aas"]; Kb, Ka = [int(x) for x in g["window"]]
    data = np.asarray(data_uv, dtype=np.float64)
    trig = np.asarray(trig_samples, dtype=np.int64)
    if len(trig) <= Kb + Ka + 10:
        raise RuntimeError("too few triggers for AAS window")
    gr = GradientRemover(data, trig, window=(Kb, Ka), tr_tol=int(g["tr_tol_samples_raw"]))
    corrected = gr.corrected
    if corrected.shape != data.shape:
        raise RuntimeError("GradientRemover shape mismatch")
    start = int(trig[Kb]); end = int(trig[len(trig) - Ka])
    crop = corrected[:, start:end].copy()
    n_keep = len(trig) - Kb - Ka
    triggers_rel = trig[Kb: len(trig) - Ka] - start
    names = list(ch_names) if ch_names is not None else [f"ch{i}" for i in range(data.shape[0])]
    types = list(ch_types) if ch_types is not None else (["eeg"] * (data.shape[0] - 1) + ["ecg"])
    info = mne.create_info(names, float(fs), types, verbose="ERROR")
    raw = mne.io.RawArray(crop * 1e-6, info, verbose="ERROR")
    rr = raw.resample(200.0, npad="auto", window="auto", pad="auto", method="fft", n_jobs=1, verbose="ERROR")
    if isinstance(rr, tuple): rr = rr[0]
    out = (rr.get_data() * 1e6).astype(np.float64)
    sf_target = 200.0
    ideal = triggers_rel.astype(np.float64) * sf_target / float(fs)
    trig200 = np.rint(ideal).astype(np.int64)
    max_resid_ms = float(np.max(np.abs(trig200.astype(np.float64) - ideal)) / sf_target * 1000.0)
    spacing = np.diff(trig200)
    meta = {"window": [Kb, Ka], "n_triggers_input": int(len(trig)), "n_triggers_kept": int(n_keep),
            "crop_start_sample_raw": start, "crop_end_sample_raw_exclusive": end,
            "crop_duration_s": float((end - start) / float(fs)), "target_sfreq_hz": 200.0,
            "n_times_200": int(out.shape[1]), "trigger_mapping_max_residual_ms": max_resid_ms,
            "trigger_spacing_max_jitter_samples_200hz": int(np.max(np.abs(spacing - 400))) if len(spacing) else None,
            "trigger_mapping_ok": bool(max_resid_ms <= 2.5 and len(spacing) and int(np.max(np.abs(spacing - 400))) <= 1)}
    return out, trig200, triggers_rel.astype(np.float64) / float(fs), meta

def qrs_detect_bcg_correct(eeg_ecg_uv, sfreq, cfg, ch_names=None, ch_types=None, ecg_name="ECG"):
    """Official MNE find_ecg_events + compute_proj_ecg SSP rank-2; returns corrected EEG and metrics."""
    b = cfg["ecg_qrs_bcg"]
    data = np.asarray(eeg_ecg_uv, dtype=np.float64)
    names = list(ch_names) if ch_names is not None else ([f"E{i}" for i in range(data.shape[0] - 1)] + [ecg_name])
    types = list(ch_types) if ch_types is not None else (["eeg"] * (data.shape[0] - 1) + ["ecg"])
    info = mne.create_info(names, float(sfreq), types, verbose="ERROR")
    raw = mne.io.RawArray(data * 1e-6, info, verbose="ERROR")
    # ECG winsorization for detection
    ecg_idx = names.index(ecg_name) if ecg_name in names else [i for i, t in enumerate(types) if t == "ecg"][0]
    ecg_uv = data[ecg_idx].copy()
    med = float(np.median(ecg_uv)); mad = float(np.median(np.abs(ecg_uv - med)))
    lim = 8.0 * 1.4826 * max(mad, 1e-12)
    ecg_win = np.clip(ecg_uv, med - lim, med + lim)
    raw_q = raw.copy()
    raw_q._data[ecg_idx] = (ecg_win * 1e-6).astype(float)
    try:
        ev, _, _ = find_ecg_events(raw_q, event_id=999, ch_name=ecg_name, tstart=0.0, l_freq=5.0, h_freq=35.0,
                                   qrs_threshold=b["qrs_params"]["qrs_threshold"], filter_length=b["qrs_params"]["filter_length"],
                                   reject_by_annotation=False, verbose="ERROR")
    except Exception as e:
        return None, {"ok": False, "error": f"find_ecg_events failed: {e!r}"}
    det_samples = ev[:, 0].astype(np.int64)
    # filtered ECG amplitude for refractory retention
    ecg_filt = mne.filter.filter_data(ecg_win, float(sfreq), 5.0, 35.0, verbose="ERROR")
    refr = int(round(float(b["refractory_dedup_s"]) * float(sfreq)))
    # cluster detections with gap < refr; retain max abs filtered amplitude
    kept = []; dropped = 0; i = 0
    ds = np.sort(det_samples)
    while i < len(ds):
        j = i + 1
        while j < len(ds) and (ds[j] - ds[j - 1]) < refr:
            j += 1
        cluster = ds[i:j]
        if len(cluster) == 1:
            kept.append(int(cluster[0]))
        else:
            idx = cluster[np.argmax(np.abs(ecg_filt[cluster]))]
            kept.append(int(idx)); dropped += len(cluster) - 1
        i = j
    kept = np.asarray(kept, dtype=np.int64)
    qtimes = kept.astype(float) / float(sfreq)
    rr = np.diff(qtimes) if len(qtimes) > 1 else np.array([])
    avg_bpm = float(60.0 / np.median(rr)) if len(rr) else None
    min_rr = float(rr.min()) if len(rr) else None
    qrs_ok = bool(len(kept) >= int(b["qrs_gates"]["min_retained_beats"]) and avg_bpm is not None and
                  b["qrs_gates"]["average_pulse_bpm_range"][0] <= avg_bpm <= b["qrs_gates"]["average_pulse_bpm_range"][1] and
                  (min_rr is not None and min_rr >= float(b["qrs_gates"]["min_rr_s"])))
    # compute_proj_ecg on raw (ECG raw values or winsorized? use raw with winsorized ECG for consistency)
    p = b["bcg_params"]
    try:
        out = compute_proj_ecg(raw_q.copy(), ch_name=ecg_name, n_eeg=int(p["n_eeg"]), avg_ref=bool(p["avg_ref"]),
                               no_proj=bool(p["no_proj"]), l_freq=float(p["l_freq"]), h_freq=float(p["h_freq"]),
                               ecg_l_freq=float(p["ecg_l_freq"]), ecg_h_freq=float(p["ecg_h_freq"]),
                               average=bool(p["average"]), filter_length=p["filter_length"], reject=p["reject"],
                               n_jobs=int(p["n_jobs"]), copy=True, verbose="ERROR")
        projs = list(out[0]) if isinstance(out, tuple) else list(out)
        raw_after = raw_q.copy()
        if projs:
            raw_after.add_proj(projs); raw_after.apply_proj()
        corrected = (raw_after.get_data() * 1e6).astype(np.float64)
        eeg_idx = [i for i, t in enumerate(types) if t == "eeg"]
        # only return EEG channels (same order)
        corrected_eeg = corrected[eeg_idx]
    except Exception as e:
        return None, {"ok": False, "error": f"compute_proj_ecg failed: {e!r}"}
    metrics = {"ok": bool(qrs_ok), "n_detected": int(len(det_samples)), "n_retained": int(len(kept)),
               "n_dropped_refractory": int(dropped), "average_pulse_bpm": avg_bpm, "min_rr_s": min_rr,
               "qrs_times_s": qtimes.tolist(), "qrs_gate_pass": qrs_ok,
               "projector_count": int(len(projs)),
               "ecg_winsor_median_uv": med, "ecg_winsor_mad_uv": mad, "ecg_winsor_limit": lim}
    return {"corrected_eeg_uv": corrected_eeg, "raw_eeg_uv": data[[i for i, t in enumerate(types) if t == "eeg"]],
            "ecg_uv": ecg_uv, "qrs_times": qtimes, "qrs_samples": kept, "metrics": metrics}, metrics

def frac_template_ratio(x, centers, pre, post, fs):
    segs = []
    n = x.shape[1]
    for t in centers:
        c = int(round(float(t) * fs))
        st, en = c - int(round(pre * fs)), c + int(round(post * fs))
        if st >= 0 and en <= n:
            segs.append(x[:, st:en])
    if not segs:
        return {"n_epochs": 0, "template_rms": None, "signal_rms": float(np.sqrt(np.mean(x ** 2))), "ratio": None}
    tm = np.mean(np.stack(segs), axis=0)
    trms = float(np.sqrt(np.mean(tm ** 2))); srms = float(np.sqrt(np.mean(x ** 2)))
    return {"n_epochs": len(segs), "template_rms": trms, "signal_rms": srms, "ratio": float(trms / max(1e-12, srms))}

def bcg_metrics(raw_eeg_uv, clean_eeg_uv, qrs_times, sfreq, cfg, pre_uv=None):
    b = cfg["ecg_qrs_bcg"]
    # 1-35 Hz zero-phase FIR as frozen
    f_pre = mne.filter.filter_data(raw_eeg_uv, float(sfreq), 1.0, 35.0, verbose="ERROR")
    f_post = mne.filter.filter_data(clean_eeg_uv, float(sfreq), 1.0, 35.0, verbose="ERROR")
    pre_t = frac_template_ratio(f_pre, qrs_times, 0.2, 0.4, sfreq)
    post_t = frac_template_ratio(f_post, qrs_times, 0.2, 0.4, sfreq)
    ratio = (float(post_t["template_rms"] / pre_t["template_rms"]) if pre_t["template_rms"] and post_t["template_rms"] is not None else None)
    # INPS harmonic power ratio
    hr = None
    if len(qrs_times) > 1:
        rr = np.diff(qrs_times); hr = float(1.0 / np.median(rr))
    def harm_power(arr):
        if hr is None: return None
        f, P = signal.welch(arr, fs=float(sfreq), nperseg=min(1024, arr.shape[1]), axis=1)
        tot = 0.0
        for m in range(1, 6):
            fc = m * hr
            mask = (f >= fc * 0.75) & (f <= fc * 1.25)
            if mask.any(): tot += float(np.sum(P[:, mask]))
        return tot
    hp_pre = harm_power(f_pre); hp_post = harm_power(f_post)
    inps = float(hp_pre / max(1e-30, hp_post)) if (hp_pre is not None and hp_post is not None and hp_post > 0) else None
    # alpha 8-12 Hz ratio post/pre
    def band_power(arr, lo, hi):
        f, P = signal.welch(arr, fs=float(sfreq), nperseg=min(1024, arr.shape[1]), axis=1)
        m = (f >= lo) & (f < hi)
        return float(np.mean(np.sum(P[:, m], axis=1))) if m.any() else None
    a_pre = band_power(f_pre, 8, 12); a_post = band_power(f_post, 8, 12)
    alpha_ratio = float(a_post / a_pre) if (a_pre and a_post is not None) else None
    gates = b["gates"]
    return {"pre_template": pre_t, "post_template": post_t, "matched_domain_template_residual_ratio": ratio,
            "inps_harmonic_power_ratio": inps, "heart_rate_hz_estimate": hr,
            "alpha_power_ratio_post_over_pre_report_only": alpha_ratio,
            "matched_domain_pass": bool(ratio is not None and ratio <= float(gates["matched_domain_qrs_template_residual_ratio_max"])),
            "inps_pass": bool(inps is not None and inps >= float(gates["inps_harmonic_power_ratio_min"])),
            "overlap_alpha_adverse_report_only": bool(alpha_ratio is not None and alpha_ratio < 0.75)}

def channel_qc(eeg200_uv, sfreq, cfg):
    eeg15 = mne.filter.filter_data(eeg200_uv, float(sfreq), 1.0, 15.0, verbose="ERROR")
    std = np.std(eeg15, axis=1); rms = np.sqrt(np.mean(eeg15 ** 2, axis=1))
    med = float(np.median(rms)); iqr = float(np.percentile(rms, 75) - np.percentile(rms, 25)); thr = med + 6.0 * iqr
    bad = (std <= 1e-9) | (rms > thr) | (~np.isfinite(eeg15).all(axis=1))
    # bands on full unfiltered/1-45? use eeg200 for band powers 1-45
    def bp(arr, lo, hi):
        f, P = signal.welch(arr, float(sfreq), nperseg=400, axis=1)
        m = (f >= lo) & (f < hi)
        return float(np.mean(np.sum(P[:, m], axis=1)))
    bands = {k: bp(eeg200_uv, lo, hi) for k, (lo, hi) in cfg["channel_and_neural_qc"]["neural_bands_hz"].items()}
    med_std = float(np.median(np.std(eeg200_uv, axis=1)))
    gates = cfg["channel_and_neural_qc"]
    neural_ok = bool(all(np.isfinite(v) and v > 0 for v in bands.values()) and
                     gates["unit_plausibility_median_std_uv_range"][0] <= med_std <= gates["unit_plausibility_median_std_uv_range"][1])
    return {"required19_good": bool((not bad.any()) and np.isfinite(eeg15).all()), "n_bad_channels": int(bad.sum()),
            "channel_std_min_median_max": [float(np.min(std)), float(np.median(std)), float(np.max(std))],
            "channel_rms_min_median_max": [float(np.min(rms)), med, float(np.max(rms))],
            "rms_threshold": thr, "bands_unfiltered_1_45": bands, "median_unfiltered_std_uv": med_std,
            "neural_gate_pass": neural_ok, "eeg15_uv": eeg15}

def edge_dummy_alignment_v2(raw_std19_uv, fs, trig_samples, bold_nvol, cfg):
    """Amendment V2 alignment: count artifact-bearing leading dummy volumes at record edge.
    Frozen 0.1-s first-difference block RMS p; central median+6*IQR threshold; volume is
    artifact-bearing if fraction of blocks > threshold is >=0.25. Requires contiguous suffix
    immediately before first TTL; m = artifact-bearing leading count; trailing = d - m.
    """
    x = np.asarray(raw_std19_uv, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != 19: raise ValueError("raw std19 shape")
    fs = float(fs); block = int(round(0.1 * fs)); n = x.shape[1]; nb = n // block
    blocks = x[:, :nb * block].reshape(19, nb, block)
    d1 = np.diff(blocks, axis=2)
    p = np.median(np.sqrt(np.mean(d1 ** 2, axis=2)), axis=0)
    cent = p[nb // 4: nb - nb // 4]
    med = float(np.median(cent)); iqr = float(np.percentile(cent, 75) - np.percentile(cent, 25))
    thr = med + 6.0 * iqr
    n10 = len(trig_samples); d = int(bold_nvol) - n10
    max_d = int(cfg["alignment_and_dummy_contract"]["volume_count"]["max_extra_volumes_d"])
    if d < 0 or d > max_d:
        return {"ok": False, "status": "FAIL_EXTRA_VOLUME_COUNT", "d": d, "n_ttl": n10, "bold_nvol": int(bold_nvol),
                "central_median": med, "central_iqr": iqr, "edge_threshold": thr}
    t_first = float(trig_samples[0]) / fs; TR = 2.0
    # evaluate leading volume slots 1..max(d+2,1) but only need 1..d
    slots = []
    for k in range(1, max(d, 1) + 1):
        t0 = t_first - k * TR; t1 = t_first - (k - 1) * TR
        i0 = int(round(t0 / 0.1)); i1 = int(round(t1 / 0.1))
        if i0 < 0 or i1 > nb:
            slots.append({"k_before_first": k, "t0_s": t0, "t1_s": t1, "fraction_high": None, "artifact_bearing": False, "out_of_range": True})
            continue
        frac = float(np.mean(p[i0:i1] > thr))
        slots.append({"k_before_first": k, "t0_s": t0, "t1_s": t1, "fraction_high": frac, "artifact_bearing": bool(frac >= 0.25)})
    if d == 0:
        any_art = any(bool(s["artifact_bearing"]) for s in slots)
        if any_art:
            return {"ok": False, "status": "FAIL_UNEXPECTED_LEADING_ARTIFACT_WITH_D0", "d": 0, "n_ttl": n10,
                    "bold_nvol": int(bold_nvol), "central_median": med, "central_iqr": iqr, "edge_threshold": thr, "leading_slots": slots}
        m = 0; trail = 0
    else:
        # require contiguous artifact suffix immediately before first TTL: slots 1..m true then rest false
        flags = [bool(s["artifact_bearing"]) for s in slots]
        m = 0
        while m < len(flags) and flags[m]: m += 1
        if m == 0:
            return {"ok": False, "status": "FAIL_NO_LEADING_ARTIFACT_DUMMY", "d": d, "n_ttl": n10, "bold_nvol": int(bold_nvol),
                    "central_median": med, "central_iqr": iqr, "edge_threshold": thr, "leading_slots": slots}
        if any(flags[m:]):
            return {"ok": False, "status": "FAIL_NONCONTIGUOUS_LEADING_ARTIFACT", "d": d, "n_ttl": n10, "bold_nvol": int(bold_nvol),
                    "central_median": med, "central_iqr": iqr, "edge_threshold": thr, "leading_slots": slots}
        if m > d:
            return {"ok": False, "status": "FAIL_LEADING_ARTIFACT_EXCEEDS_D", "d": d, "m_leading": m, "n_ttl": n10, "bold_nvol": int(bold_nvol),
                    "central_median": med, "central_iqr": iqr, "edge_threshold": thr, "leading_slots": slots}
        trail = d - m
    return {"ok": True, "status": "PASS_UNIQUE_ALIGNMENT_V2", "rule": "edge_artifact_leading_dummy_count_v2",
            "central_median": med, "central_iqr": iqr, "edge_threshold": thr, "leading_slots": slots,
            "d": d, "n_ttl": int(n10), "bold_nvol": int(bold_nvol), "m_leading": int(m), "d_trailing": int(trail),
            "analyzed_bold_volume_indices": [int(m), int(m + n10 - 1)], "effective_analyzed_volumes": int(n10),
            "final_trigger_to_bold_rule": "trigger k -> BOLD volume m+k for k=0..n_ttl-1; trailing/extra volumes outside range excluded"}

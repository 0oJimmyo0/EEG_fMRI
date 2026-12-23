#!/usr/bin/env python3
"""ICME-R11D EEG processing helpers: author derivative verification, raw rail,
marker mapping, support/contamination. Reuses frozen R11B MNE primitives
read-only and official nilearn spm_hrf.
"""
from __future__ import annotations
import collections, gzip, io, json, pathlib, re, struct, sys
import numpy as np
import mne
from scipy import signal
from nilearn.glm.first_level import spm_hrf

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "icme_r11b"))
from r11b_eeg_lib import (aas_crop_resample, qrs_detect_bcg_correct,
                          frac_template_ratio, bcg_metrics, channel_qc)  # noqa: E402
from r11d_common import STD19, STD_IDX, CANDIDATE_IDS, CANDIDATE_IDX  # noqa: E402
mne.set_log_level("ERROR")


def parse_vmrk(p):
    out = []
    for line in pathlib.Path(p).read_text(errors="ignore").splitlines():
        if not line.startswith("Mk") or "=" not in line:
            continue
        parts = line.split("=", 1)[1].split(",")
        if len(parts) < 3:
            continue
        try:
            pos = int(parts[2])
        except ValueError:
            continue
        out.append((parts[0].strip(), parts[1].strip(), pos))
    return out


def parse_vhdr(p):
    t = pathlib.Path(p).read_text(errors="ignore")

    def get(k):
        m = re.search(k + r"=([^\r\n]+)", t)
        return m.group(1).strip() if m else None

    labels, resolutions, units = [], [], []
    section = None
    for line in t.splitlines():
        st = line.strip()
        if st.startswith("[") and st.endswith("]"):
            section = st
            continue
        if section == "[Channel Infos]" and re.match(r"^Ch\d+=", line):
            parts = line.split("=", 1)[1].split(",")
            labels.append(parts[0].strip() if len(parts) > 0 else "")
            resolutions.append(parts[2].strip() if len(parts) > 2 else "")
            units.append(parts[3].strip() if len(parts) > 3 else "")
    hist = [l.strip() for l in t.splitlines() if "history path" in l.lower()]
    return {
        "nch": int(get("NumberOfChannels") or 0),
        "npoints": int(get("DataPoints")) if get("DataPoints") else None,
        "sampint_us": float(get("SamplingInterval")) if get("SamplingInterval") else None,
        "datafile": get("DataFile"), "markerfile": get("MarkerFile"),
        "dataformat": get("DataFormat"), "orientation": get("DataOrientation"),
        "datatype": get("DataType"), "binaryformat": get("BinaryFormat"),
        "labels": labels, "resolutions": resolutions, "units": units, "history": hist,
        "text": t,
    }


def load_derivative_dat(path, vhdr_info):
    nch, npts = int(vhdr_info["nch"]), int(vhdr_info["npoints"])
    sz = pathlib.Path(path).stat().st_size
    if sz != nch * npts * 4:
        raise RuntimeError(f"derivative dat size mismatch {sz} != {nch*npts*4}")
    raw = np.memmap(path, dtype="<f4", mode="r", shape=(npts, nch))
    data = np.asarray(raw.T, dtype=np.float64).copy()
    return data


def select_near(positions, expected, tol):
    return [p for p in positions if abs(p - expected) <= tol]


def derivative_marker_mapping(raw_markers, der_markers, npoints):
    keys = [("Response", "R128"), ("Stimulus", "S 99"), ("Stimulus", "S  2")]
    rh = {k: [p for t, d, p in raw_markers if (t, d) == k] for k in keys}
    dh = {k: [p for t, d, p in der_markers if (t, d) == k] for k in keys}
    anchors = rh[("Stimulus", "S 99")]
    if not anchors:
        return {"ok": False, "reason": "no_raw_S99"}
    anchor = anchors[0]
    good = []
    for k in range(-100, 101):
        start = anchor + k
        ok = True
        for key in keys:
            rp = [p for p in rh[key] if start <= p < start + 25 * npoints]
            q = sorted(int((p - start) // 25) + 1 for p in rp)
            if q != sorted(dh[key]):
                ok = False
                break
        if ok:
            good.append(k)
    if not good:
        return {"ok": False, "reason": "no_exact_marker_mapping"}
    mn, mx = min(good), max(good)
    mid = 0.5 * (mn + mx)
    return {
        "ok": True,
        "good_offset_count": len(good),
        "raw_crop_offset_min": int(mn), "raw_crop_offset_max": int(mx),
        "raw_crop_offset_mid": float(mid),
        "raw_crop_origin_position_mid": float(anchor + mid),
        "raw_crop_origin_sample0_mid": float(anchor + mid - 1.0),
        "origin_time_uncertainty_ms": float(0.5 * (mx - mn) / 5000.0 * 1000.0),
        "mapping_resolution_ms": 5.0,
        "n_R128_raw_in_crop": len([p for p in rh[("Response", "R128")]
                                   if anchor + mn <= p < anchor + mn + 25 * npoints]),
        "n_R128_derivative": len(dh[("Response", "R128")]),
        "n_S99_derivative": len(dh[("Stimulus", "S 99")]),
        "n_S2_derivative": len(dh[("Stimulus", "S  2")]),
        "R128_derivative_positions": dh[("Response", "R128")],
    }


def derivative_block_schedule(der_markers):
    dS99 = [p for t, d, p in der_markers if d == "S 99"]
    dS2 = [p for t, d, p in der_markers if d == "S  2"]
    counts = []
    for label, positions, first_offset in [("S99", dS99, 0), ("S2", dS2, 4000)]:
        devs = []
        selected = []
        for b in range(8):
            exp = 1 + first_offset + b * 8000
            hits = select_near(positions, exp, 10)
            selected.append(len(hits))
            devs.append(min([abs(p - exp) for p in hits]) if hits else None)
        counts.append({"label": label, "one_each": bool(all(x == 1 for x in selected)),
                       "n_selected_per_block": selected, "max_abs_dev_samples": max([x for x in devs if x is not None], default=None)})
    return {"ok": bool(all(c["one_each"] for c in counts)),
            "tolerance_samples_200hz": 10, "details": counts}


def author_pulse_marker_stats(der_markers):
    pos = sorted([p for t, d, p in der_markers if t == "Pulse Artifact" and d == "R"])
    times = np.asarray([(p - 1) / 200.0 for p in pos], dtype=np.float64)
    dt = np.diff(times) if len(times) > 1 else np.array([])
    if len(dt):
        med_hr = float(60.0 / np.median(dt))
        min_rr = float(dt.min())
        max_rr = float(dt.max())
        n_short = int(np.sum(dt < 0.25))
    else:
        med_hr = min_rr = max_rr = None
        n_short = None
    ok = bool(len(pos) >= 200 and med_hr is not None and 40.0 <= med_hr <= 160.0 and
              min_rr is not None and min_rr >= 0.25)
    return {"n_pulse_markers": len(pos), "median_hr_bpm": med_hr, "min_rr_s": min_rr,
            "max_rr_s": max_rr, "n_rr_lt_0.25s": n_short, "gate_pass": ok,
            "first_last_pos": [pos[0], pos[-1]] if pos else None}


def author_derivative_gradient_ratio(clean_std19_uv, der_markers, cfg):
    eeg15 = mne.filter.filter_data(clean_std19_uv, 200.0, 1.0, 15.0, verbose="ERROR")
    r128 = [p for t, d, p in der_markers if d == "R128"]
    centers = [(p - 1) / 200.0 for p in r128 if (p - 1) + 200 <= clean_std19_uv.shape[1]]
    res = frac_template_ratio(eeg15, centers, 0.0, 1.0, 200.0)
    res["ratio"] = float(res["template_rms"] / max(1e-12, res["signal_rms"])) if res["template_rms"] is not None else None
    res["threshold"] = float(cfg["gradient_aas"]["gate_gradient_template_residual_ratio_max"])
    res["gate_pass"] = bool(res["ratio"] is not None and res["ratio"] <= res["threshold"])
    res["n_R128_total"] = len(r128)
    # also report target-frame template ratio descriptively
    centers_grid = [j / 200.0 for j in range(320)]
    res_grid = frac_template_ratio(eeg15, centers_grid, 0.0, 1.0, 200.0)
    res_grid["ratio"] = float(res_grid["template_rms"] / max(1e-12, res_grid["signal_rms"])) if res_grid["template_rms"] is not None else None
    return {"r128_aligned": res, "protocol_grid_descriptive": res_grid, "eeg15_uv": eeg15}


def lowpass_power_ratio(clean_std19_uv):
    f, P = signal.welch(clean_std19_uv, fs=200.0, nperseg=min(1024, clean_std19_uv.shape[1]), axis=1)
    sig = (f >= 1.0) & (f <= 45.0)
    stop = (f >= 55.0) & (f <= 95.0)
    p_sig = float(np.mean(np.sum(P[:, sig], axis=1))) if sig.any() else 0.0
    p_stop = float(np.mean(np.sum(P[:, stop], axis=1))) if stop.any() else 0.0
    ratio = float(p_stop / p_sig) if p_sig > 0 else None
    return {"power_1_45_mean": p_sig, "power_55_95_mean": p_stop,
            "stop_over_signal_ratio": ratio,
            "threshold": 0.01, "gate_pass": bool(ratio is not None and ratio <= 0.01)}


def _hrf_frame_kernel(tr, time_length=32.0, oversampling=50):
    h = np.asarray(spm_hrf(t_r=float(tr), oversampling=oversampling,
                           time_length=float(time_length), onset=0.0), dtype=np.float64)
    nb = len(h) // oversampling
    k = h[:nb * oversampling].reshape(nb, oversampling).sum(axis=1)
    k = k / max(1e-12, k.sum())
    return h, k


def support_qc_from_eeg15(eeg15_std19_uv, cfg, n_frames=320):
    c = cfg["contamination_and_support"]
    frame_s = int(c["target_frame_samples_200hz"])
    hist = int(c["history_samples_200hz"])
    sample_rms = np.sqrt(np.mean(eeg15_std19_uv ** 2, axis=0))
    amps = np.full(n_frames, np.nan, dtype=np.float64)
    defined = np.zeros(n_frames, dtype=bool)
    for j in range(n_frames):
        st = j * frame_s; en = st + frame_s
        if st >= 0 and en <= sample_rms.shape[0]:
            amps[j] = float(np.mean(sample_rms[st:en])); defined[j] = True
    vals = amps[defined]
    thr = float(np.median(vals) + 6.0 * (np.percentile(vals, 75) - np.percentile(vals, 25))) if len(vals) else None
    direct = np.zeros(n_frames, dtype=bool)
    if thr is not None:
        direct[defined] = vals > thr
    hrf, hrf_tr = _hrf_frame_kernel(float(c["TR_s"]), time_length=32.0, oversampling=50)
    conv = np.convolve(direct.astype(float), hrf_tr)[:n_frames]
    contaminated = direct | (conv > 0)
    n_samples = eeg15_std19_uv.shape[1]
    reasons = [collections.Counter() for _ in range(n_frames)]
    valid = np.zeros(n_frames, dtype=bool)
    for j in range(n_frames):
        st = j * frame_s; en = st + frame_s; hstart = st - hist
        ok = True
        if hstart < 0 or st < 0 or en > n_samples:
            ok = False; reasons[j]["outside_run_or_insufficient_16s_history"] += 1
        for m in np.where(contaminated)[0]:
            a, b = int(m) * frame_s, (int(m) + 1) * frame_s
            # history overlap
            if not (en <= a or hstart >= b):
                ok = False; reasons[j]["contaminated_history_overlap"] += 1
            # target overlap
            if not (en <= a or st >= b):
                ok = False; reasons[j]["contaminated_target_overlap"] += 1
        if bool(contaminated[j]):
            ok = False; reasons[j]["target_frame_contaminated"] += 1
        valid[j] = bool(ok)
    # longest contiguous
    longest = 0; cur = 0; span = None; start = None; best_start = None
    for j, v in enumerate(valid):
        if v:
            if cur == 0:
                start = j
            cur += 1
            if cur > longest:
                longest = cur; span = [start, j]; best_start = start
        else:
            cur = 0
    tr = float(c["TR_s"])
    support = {
        "n_frames_total": int(n_frames),
        "valid_frames_total": int(valid.sum()),
        "longest_contiguous_valid_frames": int(longest),
        "longest_contiguous_valid_seconds": float(longest * tr),
        "longest_contiguous_valid_span_inclusive": span,
        "B360": {"N3_120": bool(longest >= 120), "N6_60": bool(longest >= 60), "N9_40": bool(longest >= 40)},
        "B720": {"N3_240": bool(longest >= 240), "N6_120": bool(longest >= 120), "N9_80": bool(longest >= 80)},
        "B1440": {"N3_480": bool(longest >= 480), "N6_240": bool(longest >= 240), "N9_160": bool(longest >= 160)},
        "duration_seconds_by_criterion": {
            "B360_N3_120_frames_seconds_at_TR1": 120.0,
            "B720_N3_240_frames_seconds_at_TR1": 240.0,
            "B1440_N3_480_frames_seconds_at_TR1": 480.0,
            "R11B_TR2_B360_N3_120frames_duration_s": 240.0,
        },
        "duration_matched_to_R11B_B360_N3_240_frames_240s": bool(longest >= 240),
        "duration_matched_to_R11B_B360_720_frames_720s": bool(longest >= 720),
        "primary_B360_N3_gate_pass": bool(longest >= 120),
        "invalid_frames_by_reason": {k: int(sum(c_[k] for c_ in reasons)) for k in sorted({kk for c_ in reasons for kk in c_})},
    }
    detail = {"frame_rms_threshold_uv": thr,
              "frame_rms_min_median_max_uv": [float(np.min(vals)), float(np.median(vals)), float(np.max(vals))] if len(vals) else None,
              "n_defined_frames": int(defined.sum()), "direct_outlier_frames_count": int(direct.sum()),
              "direct_outlier_frame_indices": [int(x) for x in np.where(direct)[0]],
              "hrf_frame_kernel_len": int(len(hrf_tr)), "hrf_positive_frames_count": int((conv > 0).sum()),
              "contaminated_frames_count": int(contaminated.sum()),
              "contaminated_frame_indices": [int(x) for x in np.where(contaminated)[0]],
              "valid_mask": valid, "direct_mask": direct, "contaminated_mask": contaminated,
              "frame_amp": amps}
    return support, detail


def cross_bcg_metrics(raw_pre_std19_uv, author_post_std19_uv, raw_qrs_times_s,
                      author_qrs_times_s, cfg):
    b = cfg["ecg_qrs_bcg"]
    f_pre = mne.filter.filter_data(raw_pre_std19_uv, 200.0, 1.0, 35.0, verbose="ERROR")
    f_post = mne.filter.filter_data(author_post_std19_uv, 200.0, 1.0, 35.0, verbose="ERROR")
    pre_t = frac_template_ratio(f_pre, raw_qrs_times_s, 0.2, 0.4, 200.0)
    post_t = frac_template_ratio(f_post, author_qrs_times_s, 0.2, 0.4, 200.0)
    ratio = float(post_t["template_rms"] / pre_t["template_rms"]) if pre_t["template_rms"] and post_t["template_rms"] is not None else None
    q = np.asarray(raw_qrs_times_s)
    hr = float(1.0 / np.median(np.diff(q))) if len(q) > 1 else None

    def harm_power(arr):
        if hr is None:
            return None
        f, P = signal.welch(arr, fs=200.0, nperseg=min(1024, arr.shape[1]), axis=1)
        tot = 0.0
        for m in range(1, 6):
            fc = m * hr
            mask = (f >= fc * 0.75) & (f <= fc * 1.25)
            if mask.any():
                tot += float(np.sum(P[:, mask]))
        return tot
    hp_pre = harm_power(f_pre); hp_post = harm_power(f_post)
    inps = float(hp_pre / max(1e-30, hp_post)) if (hp_pre is not None and hp_post is not None and hp_post > 0) else None

    def band_power(arr, lo, hi):
        f, P = signal.welch(arr, fs=200.0, nperseg=min(1024, arr.shape[1]), axis=1)
        m = (f >= lo) & (f < hi)
        return float(np.mean(np.sum(P[:, m], axis=1))) if m.any() else None
    a_pre = band_power(f_pre, 8, 12); a_post = band_power(f_post, 8, 12)
    alpha_ratio = float(a_post / a_pre) if (a_pre and a_post is not None) else None
    gates = b["gates"]
    return {
        "pre_raw_rail_template": pre_t, "post_author_template": post_t,
        "matched_domain_template_residual_ratio": ratio,
        "inps_harmonic_power_ratio": inps,
        "heart_rate_hz_estimate": hr,
        "alpha_power_ratio_post_over_pre_report_only": alpha_ratio,
        "matched_domain_pass": bool(ratio is not None and ratio <= float(gates["matched_domain_qrs_template_residual_ratio_max"])),
        "inps_pass": bool(inps is not None and inps >= float(gates["inps_harmonic_power_ratio_min"])),
        "overlap_alpha_adverse_report_only": bool(alpha_ratio is not None and alpha_ratio < 0.75),
    }


def raw_verification_rail(raw_eeg_path, raw_vhdr_info, raw_markers, cfg):
    """Run independent MNE AAS+BCG verification on raw first 32 channels (31 EEG+ECG)."""
    nch = int(raw_vhdr_info["nch"])
    fs = 1e6 / float(raw_vhdr_info["sampint_us"])
    n_samples = int(pathlib.Path(raw_eeg_path).stat().st_size // (nch * 2))
    if abs(fs - 5000.0) > 1e-9 or nch != 64:
        raise RuntimeError(f"unexpected raw format nch={nch} fs={fs}")
    rpos = [p for t, d, p in raw_markers if d == "R128"]
    trig_all = np.asarray([p - 1 for p in rpos], dtype=np.int64)
    if len(trig_all) > 1 and not np.all(np.diff(trig_all) == 5000):
        raise RuntimeError("raw R128 spacing not 5000 samples")
    complete = trig_all[trig_all + 5000 <= n_samples]
    dropped = int(len(trig_all) - len(complete))
    if len(complete) < 70:
        return {"ok": False, "status": "FAIL_TOO_FEW_COMPLETE_TRIGGERS", "n_complete": int(len(complete))}
    labels = list(raw_vhdr_info["labels"][:32])
    types = ["eeg"] * 31 + ["ecg"]
    mm = np.memmap(raw_eeg_path, dtype="<i2", mode="r", shape=(n_samples, nch))
    data32 = np.asarray(mm[:, :32].T, dtype=np.float64) * 0.5  # 0.5 uV/bit
    out32, trig200, trig_rel_s, aas_meta = aas_crop_resample(data32, fs, complete, cfg,
                                                             ch_names=labels, ch_types=types)
    # R11B primitive hardcodes a 400-sample (TR=2 s) expected spacing in its descriptive
    # trigger metadata; XP2 MIpre has TR=1 s -> correct the spacing check to 200 samples.
    sp200 = np.diff(trig200)
    spacing_jitter = int(np.max(np.abs(sp200 - 200))) if len(sp200) else None
    aas_meta["expected_trigger_spacing_samples_200hz"] = 200
    aas_meta["trigger_spacing_max_jitter_samples_200hz"] = spacing_jitter
    aas_meta["trigger_mapping_ok"] = bool(aas_meta.get("trigger_mapping_max_residual_ms") is not None and
                                          aas_meta["trigger_mapping_max_residual_ms"] <= 2.5 and
                                          spacing_jitter is not None and spacing_jitter <= 1)
    raw_crop_start_sample = int(complete[32])
    raw_crop_end_sample_excl = int(complete[len(complete) - 32])
    bcg_out, qrs_meta = qrs_detect_bcg_correct(out32, 200.0, cfg, ch_names=labels, ch_types=types, ecg_name="ECG")
    if bcg_out is None:
        return {"ok": False, "status": "FAIL_QRS_BCG_RUNTIME", "error": qrs_meta.get("error"),
                "aas_meta": aas_meta}
    clean31 = bcg_out["corrected_eeg_uv"]
    raw_pre31 = bcg_out["raw_eeg_uv"]
    clean19 = clean31[STD_IDX, :].astype(np.float64)
    pre19 = raw_pre31[STD_IDX, :].astype(np.float64)
    qc = channel_qc(clean19, 200.0, cfg)
    eeg15 = qc.pop("eeg15_uv")
    grad = frac_template_ratio(eeg15, trig200 / 200.0, 0.0, 1.0, 200.0)
    grad["ratio"] = float(grad["template_rms"] / max(1e-12, grad["signal_rms"])) if grad["template_rms"] is not None else None
    grad["threshold"] = float(cfg["gradient_aas"]["gate_gradient_template_residual_ratio_max"])
    grad["gate_pass"] = bool(grad["ratio"] is not None and grad["ratio"] <= grad["threshold"])
    bmet = bcg_metrics(pre19, clean19, bcg_out["qrs_times"], 200.0, cfg)
    qrs_gate = bool(qrs_meta.get("qrs_gate_pass"))
    gradient_gate = bool(grad["gate_pass"])
    bcg_gate = bool(bmet["matched_domain_pass"] and bmet["inps_pass"])
    channel_gate = bool(qc["required19_good"] and qc["neural_gate_pass"])
    timing_gate = bool(aas_meta.get("trigger_mapping_ok"))
    raw_ok = bool(timing_gate and gradient_gate and qrs_gate and bcg_gate and channel_gate)
    result = {
        "ok": raw_ok,
        "status": "PASS_RAW_RAIL" if raw_ok else "FAIL_RAW_RAIL",
        "n_samples_raw": int(n_samples), "n_triggers_all": int(len(trig_all)),
        "n_triggers_complete": int(len(complete)), "n_triggers_dropped_incomplete_tail": dropped,
        "raw_crop_start_sample": raw_crop_start_sample,
        "raw_crop_end_sample_exclusive": raw_crop_end_sample_excl,
        "aas": aas_meta,
        "qrs": {k: v for k, v in qrs_meta.items() if k != "qrs_times_s"},
        "gradient": grad,
        "bcg_raw_own": bmet,
        "channel_qc": qc,
        "gates": {"aas_timing": timing_gate, "gradient": gradient_gate, "qrs": qrs_gate,
                  "bcg_raw_own": bcg_gate, "channel_neural": channel_gate, "raw_rail_all_pass": raw_ok},
        "pre_bcg_std19_uv": pre19, "clean_std19_uv": clean19,
        "qrs_times_s_raw_rail": np.asarray(bcg_out["qrs_times"], dtype=np.float64),
    }
    return result

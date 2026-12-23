#!/usr/bin/env python3
"""ICME-R11D pre-pilot synthetic qualification (no real participant data).
Deterministic seeds 4101-4102; tests marker mapping, derivative QC metrics,
support/contamination, low-pass/HRF, and raw-rail AAS/QRS/BCG/neural retention.
"""
from __future__ import annotations
import json, os, pathlib, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import numpy as np
import mne
from scipy import signal
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from r11d_common import HERE as _H, STD19, CANDIDATE_IDS, utc
from r11d_eeg_lib import (derivative_marker_mapping, derivative_block_schedule, support_qc_from_eeg15,
                          lowpass_power_ratio, frac_template_ratio)
sys.path.insert(0, str(HERE.parent / "icme_r11b"))
from r11b_eeg_lib import aas_crop_resample, qrs_detect_bcg_correct, bcg_metrics, channel_qc
mne.set_log_level("ERROR")


def marker_synthetic_test(seed):
    rng = np.random.default_rng(seed)
    raw = [("New Segment", "", 1)]
    p0 = 120000
    for b in range(8):
        raw.append(("Stimulus", "S 99", p0 + b * 200000 + int(rng.integers(-60, 61))))
        raw.append(("Stimulus", "S  2", p0 + (20 + 40 * b) * 5000 + int(rng.integers(-60, 61))))
    for k in range(330):
        raw.append(("Response", "R128", p0 - 300 + k * 5000))
    start = p0 - 11
    npts = 64000
    der = [("Time 0", "", 1), ("New Segment", "", 1)]
    for t, d, p in raw:
        if t in ("Response", "Stimulus") and d in ("R128", "S 99", "S  2"):
            if start <= p < start + 25 * npts:
                der.append((t, d, int((p - start) // 25) + 1))
    m = derivative_marker_mapping(raw, der, npts)
    # derivative block markers nominal selection test uses derivative positions shifted by crop floor;
    # construct a clean derivative marker schedule for this check
    dm = [("Stimulus", "S 99", 1 + b * 8000) for b in range(8)] + [("Stimulus", "S  2", 1 + (20 + 40 * b) * 200) for b in range(8)]
    dm += [("Response", "R128", 191 + k * 200) for k in range(320)]
    blk = derivative_block_schedule(dm)
    return {"mapping_ok": bool(m.get("ok")), "block_ok": bool(blk.get("ok")),
            "mapping_uncertainty_ms": m.get("origin_time_uncertainty_ms"),
            "received_R128_derivative": m.get("n_R128_derivative")}


def derivative_qc_synthetic_test(seed):
    rng = np.random.default_rng(seed)
    n = 64000; fs = 200.0
    t = np.arange(n) / fs
    # neural 1/f-like + alpha
    x = rng.normal(0, 2.0, size=(19, n))
    sos = signal.butter(4, [1.0 / 100.0, 45.0 / 100.0], btype="bandpass", output="sos")
    x = signal.sosfiltfilt(sos, x, axis=1)
    x += 1.5 * np.sin(2 * np.pi * 10.37 * t)[None, :]
    # periodic 1-Hz gradient residual (should fail before subtraction; pass after removal)
    template = rng.normal(0, 4.0, size=200)
    artifact = np.zeros(n)
    for j in range(320):
        artifact[j * 200:(j + 1) * 200] = template
    grad_artifact = x + artifact[None, :]
    r_art = frac_template_ratio(grad_artifact, [float(j) for j in range(320)], 0.0, 1.0, fs)
    ratio_art = float(r_art["template_rms"] / max(1e-12, r_art["signal_rms"]))
    r_clean = frac_template_ratio(x, [float(j) for j in range(320)], 0.0, 1.0, fs)
    ratio_clean = float(r_clean["template_rms"] / max(1e-12, r_clean["signal_rms"]))
    lp_raw = lowpass_power_ratio(rng.normal(0, 1, size=(19, n)))
    xf = mne.filter.filter_data(x, fs, None, 50.0, verbose="ERROR")
    lp_filt = lowpass_power_ratio(xf)
    return {"gradient_artifact_ratio": ratio_art, "gradient_clean_ratio": ratio_clean,
            "artifact_high_ratio_gt_0.10": bool(ratio_art > 0.10),
            "clean_ratio_le_0.10": bool(ratio_clean <= 0.10),
            "lowpass_unfiltered_ratio": lp_raw["stop_over_signal_ratio"], "lowpass_unfiltered_fails": bool(not lp_raw["gate_pass"]),
            "lowpass_filtered_ratio": lp_filt["stop_over_signal_ratio"], "lowpass_filtered_passes": bool(lp_filt["gate_pass"])}


def support_synthetic_test(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 3.0, size=(19, 64000))
    # inject a single large target-frame burst at frame 100 (10-s duration at sample20000..20199)
    x[:, 100 * 200:101 * 200] += 60.0
    cfg = json.loads((HERE / "R11D_FROZEN_CONFIG.json").read_text())
    # support_qc expects already 1-15 Hz filtered data; filter synthetic
    x15 = mne.filter.filter_data(x, 200.0, 1.0, 15.0, verbose="ERROR")
    sup, det = support_qc_from_eeg15(x15, cfg, n_frames=320)
    # verify history rule: frames 0..15 invalid; direct outlier at 100; some propagated frames after 100
    return {"n_frames_total": sup["n_frames_total"], "longest_contiguous_valid_frames": sup["longest_contiguous_valid_frames"],
            "longest_seconds": sup["longest_contiguous_valid_seconds"],
            "first16_invalid": bool(not det["valid_mask"][:16].any()),
            "frame100_direct_outlier": bool(det["contaminated_mask"][100]),
            "propagated_frames_gt0": bool(det["contaminated_mask"][100:].sum() > 1),
            "primary_gate_pass": bool(sup["primary_B360_N3_gate_pass"]),
            "hrf_kernel_len": det["hrf_frame_kernel_len"],
            "duration_matched_flag_present": "duration_matched_to_R11B_B360_N3_240_frames_240s" in sup}


def make_raw_fixture(seed):
    rng = np.random.default_rng(seed)
    fs = 5000.0; tr_samp = 5000; n_tr = 160; pre = 5000; post = 10000
    total = pre + n_tr * tr_samp + post
    trig = pre + np.arange(n_tr) * tr_samp
    V = np.linalg.qr(rng.normal(size=(19, 2)))[0]
    white = rng.normal(size=(19, total))
    freqs = np.fft.rfftfreq(total, d=1.0 / fs)
    shape = np.zeros_like(freqs); mask = (freqs >= 2.0) & (freqs <= 45.0)
    shape[mask] = 1.0 / np.sqrt(np.maximum(freqs[mask], 1.0))
    bb = np.fft.irfft(np.fft.rfft(white, axis=1) * shape[None, :], n=total, axis=1)
    bb = bb / np.std(bb, axis=1, keepdims=True) * 2.5
    alpha = np.sin(2 * np.pi * 10.3 * np.arange(total) / fs + rng.uniform(0, 2 * np.pi, size=(19, 1))) * 2.5
    neural = bb + alpha
    neural_orth = neural - V @ (V.T @ neural)
    # gradient periodic template every TR (16 slice-like bursts)
    g = np.zeros(tr_samp)
    for sl in range(16):
        idx = int(round(sl * tr_samp / 16.0))
        g[idx:idx + 40] += rng.normal(size=40) * 900.0
    gw = rng.uniform(0.8, 1.2, size=19)
    grad = np.zeros((19, total))
    for k in range(-1, n_tr + 1):
        st = pre + k * tr_samp
        if st >= 0 and st + tr_samp <= total:
            grad[:, st:st + tr_samp] = gw[:, None] * g[None, :] * (1.0 + 0.003 * np.sin(2 * np.pi * k / 17.0))
    # ECG + BCG
    ecg = np.zeros(total); qrs = []
    t = 1.0 + rng.uniform(0.0, 0.2)
    while t < (total - 1000) / fs:
        qrs.append(t); qs = int(round(t * fs))
        tt = np.arange(-300, 600)
        wave = (0.25 * np.exp(-((tt + 140) / 50.0) ** 2) - 1.0 * np.exp(-(tt / 16.0) ** 2) +
                0.35 * np.exp(-((tt - 60) / 24.0) ** 2) + 0.25 * np.exp(-((tt - 360) / 90.0) ** 2))
        st = qs - 300; en = qs + 600
        if st >= 0 and en <= total:
            ecg[st:en] += wave * 1200.0
        t += rng.uniform(0.72, 0.98)
    ecg += rng.normal(scale=5.0, size=total)
    qrs = np.asarray(qrs)
    # BCG template around QRS [-0.2, 0.4] s at 5000 Hz (length 3000)
    tt = np.arange(-1000, 2000) / fs
    bcg_wave1 = ((0.95 * np.exp(-tt / 0.45) * np.sin(2 * np.pi * 2.1 * tt) * (tt >= 0) +
                  0.45 * np.exp(-((tt + 0.04) / 0.12) ** 2) + 0.25 * np.exp(-((tt - 0.19) / 0.16) ** 2)) * 95.0)
    bcg_wave2 = ((0.50 * np.exp(-tt / 0.35) * np.sin(2 * np.pi * 3.2 * tt + 0.6) * (tt >= 0) +
                  0.20 * np.exp(-((tt - 0.10) / 0.14) ** 2)) * 95.0)
    bcg = np.zeros((19, total))
    for qi, tq in enumerate(qrs):
        amp = 1.0 + 0.15 * np.sin(2 * np.pi * qi / 17.0)
        lat = int(round(rng.normal(0.0, 0.008) * fs))
        st = int(round(tq * fs)) - 1000 + lat; en = st + 3000
        if st >= 0 and en <= total:
            bcg[:, st:en] += V[:, 0:1] * (0.7 * amp * bcg_wave1[None, :]) + V[:, 1:2] * (0.4 * amp * bcg_wave2[None, :])
    eeg = neural_orth + grad + bcg + rng.normal(scale=0.6, size=(19, total))
    return {"eeg": eeg, "ecg": ecg, "trig": trig, "neural_orth": neural_orth, "fs": fs,
            "n_tr": n_tr, "total": total}


def raw_rail_synthetic_test(seed, cfg):
    t0 = time.time(); fx = make_raw_fixture(seed); fs = fx["fs"]
    data20 = np.vstack([fx["eeg"], fx["ecg"][None, :]])
    names = STD19 + ["ECG"]; types = ["eeg"] * 19 + ["ecg"]
    out, trig200, trig_rel_t, aas_meta = aas_crop_resample(data20, fs, fx["trig"], cfg, names, types)
    sp200 = np.diff(trig200)
    jit = int(np.max(np.abs(sp200 - 200))) if len(sp200) else None
    aas_meta["expected_trigger_spacing_samples_200hz"] = 200
    aas_meta["trigger_spacing_max_jitter_samples_200hz"] = jit
    aas_meta["trigger_mapping_ok"] = bool(aas_meta.get("trigger_mapping_max_residual_ms") is not None and
                                          aas_meta["trigger_mapping_max_residual_ms"] <= 2.5 and
                                          jit is not None and jit <= 1)
    eeg_gac = out[:19]
    # gradient ratio on 1-15 Hz cleaned with 1-s epochs starting at triggers200
    eeg15 = mne.filter.filter_data(eeg_gac, 200.0, 1.0, 15.0, verbose="ERROR")
    grad_res = frac_template_ratio(eeg15, trig200 / 200.0, 0.0, 1.0, 200.0)
    grad_ratio = float(grad_res["template_rms"] / max(1e-12, grad_res["signal_rms"]))
    bcg_out, qrs_meta = qrs_detect_bcg_correct(out, 200.0, cfg, ch_names=names, ch_types=types, ecg_name="ECG")
    if bcg_out is None:
        return {"ok": False, "error": qrs_meta.get("error"), "wall_seconds": time.time() - t0}
    corrected = bcg_out["corrected_eeg_uv"]
    bmet = bcg_metrics(eeg_gac, corrected, bcg_out["qrs_times"], 200.0, cfg)
    qc = channel_qc(corrected, 200.0, cfg)
    qc.pop("eeg15_uv", None)
    # truth neural resampled to 200 Hz on interior crop
    start = int(fx["trig"][32]); end = int(fx["trig"][fx["n_tr"] - 32])
    truth_crop = fx["neural_orth"][:, start:end]
    info = mne.create_info(STD19, fs, "eeg", verbose="ERROR")
    rr = mne.io.RawArray(truth_crop * 1e-6, info, verbose="ERROR").resample(
        200.0, npad="auto", window="auto", pad="auto", method="fft", n_jobs=1, verbose="ERROR")
    if isinstance(rr, tuple):
        rr = rr[0]
    truth200 = rr.get_data() * 1e6

    def filt(x):
        return mne.filter.filter_data(x, 200.0, 1.0, 45.0, verbose="ERROR")
    C = filt(corrected); T = filt(truth200)
    def slope(a, b):
        a = a.ravel(); b = b.ravel(); denom = float(np.dot(b, b))
        return float(np.dot(a, b) / max(1e-12, denom))
    broad = slope(C, T)
    def alpha_band(x):
        return mne.filter.filter_data(x, 200.0, 9.0, 12.0, verbose="ERROR")
    alpha_slope = slope(alpha_band(C), alpha_band(T))
    checks = {"aas_trigger_mapping": bool(aas_meta.get("trigger_mapping_ok")),
              "gradient_residual_le_0.10": bool(grad_ratio <= 0.10),
              "qrs_gate": bool(qrs_meta.get("qrs_gate_pass")),
              "bcg_ratio_le_0.30": bool(bmet["matched_domain_pass"]),
              "inps_ge_4.0": bool(bmet["inps_pass"]),
              "channel_qc": bool(qc["required19_good"] and qc["neural_gate_pass"]),
              "broadband_retention_0.9_1.05": bool(0.90 <= broad <= 1.05),
              "alpha_retention_0.9_1.05": bool(0.90 <= alpha_slope <= 1.05)}
    return {"ok": bool(all(checks.values())), "checks": checks, "aas": aas_meta,
            "gradient_residual_ratio": grad_ratio, "qrs": {k: v for k, v in qrs_meta.items() if k != "qrs_times_s"},
            "bcg": {k: bmet[k] for k in ["matched_domain_template_residual_ratio", "inps_harmonic_power_ratio",
                                         "matched_domain_pass", "inps_pass", "alpha_power_ratio_post_over_pre_report_only"]},
            "neural_retention": {"broadband_slope": broad, "alpha_slope": alpha_slope},
            "channel_qc": {k: qc[k] for k in ["required19_good", "n_bad_channels", "median_unfiltered_std_uv", "neural_gate_pass"]},
            "wall_seconds": time.time() - t0}


def main():
    cfg = json.loads((HERE / "R11D_FROZEN_CONFIG.json").read_text())
    results = []
    for seed in [4101, 4102]:
        t0 = time.time()
        marker = marker_synthetic_test(seed)
        dqc = derivative_qc_synthetic_test(seed)
        supp = support_synthetic_test(seed)
        raw = raw_rail_synthetic_test(seed, cfg)
        checks = {
            "marker_mapping_exact": marker["mapping_ok"], "marker_block_schedule": marker["block_ok"],
            "gradient_metric_discriminates": dqc["artifact_high_ratio_gt_0.10"] and dqc["clean_ratio_le_0.10"],
            "lowpass_metric_discriminates": dqc["lowpass_unfiltered_fails"] and dqc["lowpass_filtered_passes"],
            "support_history_and_outlier_logic": supp["first16_invalid"] and supp["frame100_direct_outlier"] and supp["propagated_frames_gt0"] and supp["primary_gate_pass"],
            "raw_rail_synthetic": bool(raw.get("ok")),
        }
        results.append({"seed": seed, "ok": bool(all(checks.values())), "checks": checks,
                        "marker": marker, "derivative_qc_metric": dqc, "support_logic": supp,
                        "raw_rail": raw, "wall_seconds": time.time() - t0})
    receipt = {"schema": "icme-r11d-synthetic-qualification-v1", "stage": "ICME-R11D Task2 pre-pilot",
               "created_utc": utc(), "status": "PASS" if all(r["ok"] for r in results) else "FAIL",
               "fixtures": results, "candidate_components": CANDIDATE_IDS}
    (HERE / "R11D_SYNTHETIC_QUALIFICATION_RESULTS.json").write_text(json.dumps(receipt, indent=2, default=str) + "\n")
    print(json.dumps({"status": receipt["status"], "fixtures": [{"seed": r["seed"], "ok": r["ok"], "checks": r["checks"], "wall_seconds": r["wall_seconds"]} for r in results]}, indent=2))
    if receipt["status"] != "PASS":
        raise SystemExit(2)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""ICME-R11B pre-pilot synthetic qualification of frozen alignment/AAS/BCG/neural gates.
No real participant data. Deterministic seeds 3101-3102. Writes public-safe receipt.
"""
from __future__ import annotations
import json, os, pathlib, time
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1"); os.environ.setdefault("NUMEXPR_NUM_THREADS","1")
import numpy as np, mne
from scipy import signal
from r11b_common import HERE, STD19, check_freeze
from r11b_eeg_lib import (parse_events_ttl, gradient_envelope_alignment, aas_crop_resample,
                          qrs_detect_bcg_correct, frac_template_ratio, bcg_metrics, channel_qc)
mne.set_log_level("ERROR")

def make_fixture(seed):
    rng = np.random.default_rng(seed)
    fs = 1000; TR = 2.0; tr_samp = 2000; n_tr = 160; pre = 12000; post = 12000
    nvol = n_tr + 4; d = 4; m_lead = 2; m_trail = 2
    total = pre + n_tr * tr_samp + post + int((m_lead + m_trail) * tr_samp)
    # baseline start shifted so triggers fit; scan spans nvol*TR around triggers
    # put first trigger so leading dummy has space
    scan0 = pre
    trig0 = scan0 + m_lead * tr_samp
    trig = trig0 + np.arange(n_tr) * tr_samp
    total = scan0 + nvol * tr_samp + post
    # BCG spatial modes
    V = np.linalg.qr(rng.normal(size=(19, 2)))[0]
    # neural signals orthogonalized against V: broadband + narrowband alpha 10.3Hz
    white = rng.normal(size=(19, total))
    # 1/f shaping via FFT in 1-45 Hz band
    freqs = np.fft.rfftfreq(total, d=1.0 / fs)
    shape = np.zeros_like(freqs)
    mask = (freqs >= 1.0) & (freqs <= 45.0)
    shape[mask] = 1.0 / np.sqrt(np.maximum(freqs[mask], 1.0))
    bb = np.fft.irfft(np.fft.rfft(white, axis=1) * shape[None, :], n=total, axis=1)
    bb = bb / np.std(bb, axis=1, keepdims=True) * 2.5
    alpha = (np.sin(2*np.pi*10.3*np.arange(total)/fs + rng.uniform(0,2*np.pi,size=(19,1))) *
             (2.5 * (1.0 + 0.3*np.sin(2*np.pi*0.07*np.arange(total)/fs))))
    neural = bb + alpha
    neural_orth = neural - V @ (V.T @ neural)
    # gradient artifact template (huge, deterministic) repeated at TR from scan0
    g = rng.normal(size=tr_samp)
    g = signal.lfilter(*signal.butter(2, [20/500, 200/500], btype='band'), g)
    g = g / np.std(g) * 600.0
    g_slice = np.zeros(tr_samp)
    for sl in range(37):
        idx = int(round(sl * TR / 37 * fs))
        g_slice[idx:idx+8] += rng.normal(size=8) * 200.0
    g = g + g_slice
    gw = rng.uniform(0.7, 1.3, size=19)
    grad = np.zeros((19, total))
    for v in range(nvol):
        st = scan0 + v * tr_samp; en = st + tr_samp
        if en <= total:
            mod = 1.0 + 0.03 * np.sin(2*np.pi*v/11.0)
            grad[:, st:en] = gw[:, None] * g[None, :] * mod
    # ECG + BCG
    ecg = np.zeros(total); qrs = []
    t = rng.uniform(0.55, 0.95)
    while t < (total - 1000) / fs:
        qrs.append(t)
        qs = int(round(t * fs))
        # PQRST-ish impulse shape
        tt = np.arange(-150, 300)
        wave = (0.25*np.exp(-((tt+70)/25.0)**2) - 1.0*np.exp(-((tt)/8.0)**2) +
                0.35*np.exp(-((tt-30)/12.0)**2) + 0.25*np.exp(-((tt-180)/45.0)**2))
        st = qs - 150; en = qs + 300
        if st >= 0 and en <= total:
            ecg[st:en] += wave * 1000.0
        t += rng.uniform(0.78, 0.95)
    ecg += rng.normal(scale=5.0, size=total)
    qrs = np.asarray(qrs)
    # BCG temporal template around R peak [-0.2,0.4], beat amplitude/latency jitter
    tt = np.arange(-200, 400) / fs
    bcg_wave = ((0.90*np.exp(-tt/0.40) * np.sin(2*np.pi*2.0*tt) * (tt >= 0) +
                 0.45*np.exp(-((tt+0.04)/0.12)**2) +
                 0.25*np.exp(-((tt-0.18)/0.15)**2)) * 90.0)
    bcg = np.zeros((19, total))
    for qi, tq in enumerate(qrs):
        amp = 1.0 + 0.2*np.sin(2*np.pi*qi/17.0)
        lat = int(round(rng.normal(0.0, 0.01) * fs))
        st = int(round(tq * fs)) - 200 + lat; en = st + 600
        if st >= 0 and en <= total:
            bcg[:, st:en] += (V[:, 0:1] * 0.7 + V[:, 1:2] * 0.4) * (amp * bcg_wave[None, :])
    noise = rng.normal(scale=0.8, size=(19, total))
    eeg = neural_orth + grad + bcg + noise
    return dict(fs=fs, total=total, trig=trig, n_tr=n_tr, nvol=nvol, scan0=scan0, m_lead=m_lead,
                eeg=eeg.astype(np.float64), ecg=ecg.astype(np.float64), neural_orth=neural_orth,
                bcg=bcg, grad=grad, seed=seed)

def run_fixture(seed, cfg):
    t0 = time.time(); fx = make_fixture(seed); fs = fx["fs"]
    # 1 alignment envelope on raw std19 (with 2 leading + 2 trailing extra volumes)
    align = gradient_envelope_alignment(fx["eeg"], fs, fx["trig"], fx["nvol"], cfg)
    # 2 AAS on 20 channels (19 EEG + ECG), crop, resample
    data20 = np.vstack([fx["eeg"], fx["ecg"][None, :]])
    names = STD19 + ["ECG"]; types = ["eeg"]*19 + ["ecg"]
    out, trig200, trig_rel_t, meta = aas_crop_resample(data20, fs, fx["trig"], cfg, names, types)
    eeg_gac = out[:19]; ecg_gac = out[19]
    # truth resampled to 200 on same cropped window
    start = int(fx["trig"][32]); end = int(fx["trig"][fx["n_tr"] - 32])
    truth_crop = fx["neural_orth"][:, start:end]
    info = mne.create_info(STD19, fs, "eeg", verbose="ERROR")
    rr_truth = mne.io.RawArray(truth_crop * 1e-6, info, verbose="ERROR").resample(200.0, npad="auto", window="auto", pad="auto", method="fft", n_jobs=1, verbose="ERROR")
    if isinstance(rr_truth, tuple): rr_truth = rr_truth[0]
    truth200 = rr_truth.get_data(units="uV")
    # gradient residual on cleaned 1-15 Hz
    eeg15 = mne.filter.filter_data(eeg_gac, 200.0, 1.0, 15.0, verbose="ERROR")
    grad_res = frac_template_ratio(eeg15, trig200 / 200.0, 0.0, 2.0, 200.0)
    # QRS + BCG
    bcg_out, qrs_meta = qrs_detect_bcg_correct(out, 200.0, cfg, ch_names=names, ch_types=types, ecg_name="ECG")
    if bcg_out is None:
        return {"seed": seed, "ok": False, "error": qrs_meta.get("error")}
    corrected = bcg_out["corrected_eeg_uv"]
    bmet = bcg_metrics(eeg_gac, corrected, bcg_out["qrs_times"], 200.0, cfg)
    qc = channel_qc(corrected, 200.0, cfg)
    # neural retention: regression slope corrected onto truth after 1-45 filter
    def filt(x): return mne.filter.filter_data(x, 200.0, 1.0, 45.0, verbose="ERROR")
    C = filt(corrected); T = filt(truth200)
    def slope_band(Cx, Tx, lo=None, hi=None):
        if lo is not None:
            Cx = mne.filter.filter_data(Cx, 200.0, lo, hi, verbose="ERROR")
            Tx = mne.filter.filter_data(Tx, 200.0, lo, hi, verbose="ERROR")
        # per-channel slopes then median/mean
        sl = []
        for i in range(19):
            den = float(np.sum(Tx[i]**2))
            if den > 0: sl.append(float(np.sum(Cx[i] * Tx[i]) / den))
        return float(np.mean(sl)) if sl else None
    broad_ret = slope_band(C, T)
    alpha_ret = slope_band(C, T, 9.0, 12.0)
    gates = cfg["synthetic_qualification_pre_pilot"]["gates"]
    checks = {
        "alignment_unique_m2": bool(align.get("ok") and align.get("m_leading") == 2 and align.get("d_trailing") == 2),
        "aas_trigger_mapping": bool(meta["trigger_mapping_ok"]),
        "gradient_template_residual": bool(grad_res["ratio"] is not None and grad_res["ratio"] <= gates["gradient_template_residual_ratio_max"]),
        "qrs_gate": bool(qrs_meta.get("qrs_gate_pass")),
        "bcg_template_residual": bool(bmet["matched_domain_pass"]),
        "inps_harmonic_ratio": bool(bmet["inps_pass"]),
        "alpha_retention": bool(alpha_ret is not None and gates["narrowband_neural_retention_range"][0] <= alpha_ret <= gates["narrowband_neural_retention_range"][1]),
        "broadband_retention": bool(broad_ret is not None and gates["broadband_neural_retention_range"][0] <= broad_ret <= gates["broadband_neural_retention_range"][1]),
        "channel_qc": bool(qc["required19_good"] and qc["neural_gate_pass"]),
    }
    return {"seed": seed, "ok": all(checks.values()), "checks": checks,
            "alignment": {k: align.get(k) for k in ["ok","status","m_leading","d_trailing","baseline_block_rms","central_block_rms","threshold","observed_scan_onset_s","observed_scan_end_s","observed_duration_s","d","n_ttl","bold_nvol"]},
            "aas": meta, "gradient_residual": grad_res, "qrs": {k: qrs_meta.get(k) for k in ["ok","n_detected","n_retained","n_dropped_refractory","average_pulse_bpm","min_rr_s","qrs_gate_pass","projector_count"]},
            "bcg_metrics": {k: bmet[k] for k in ["matched_domain_template_residual_ratio","inps_harmonic_power_ratio","alpha_power_ratio_post_over_pre_report_only","matched_domain_pass","inps_pass","overlap_alpha_adverse_report_only"]},
            "neural_retention": {"broadband_1_45_slope": broad_ret, "alpha_9_12_slope": alpha_ret},
            "channel_qc": {k: qc[k] for k in ["required19_good","n_bad_channels","median_unfiltered_std_uv","neural_gate_pass"]},
            "wall_seconds": time.time() - t0}

def main():
    cfg, _ = check_freeze()
    res = [run_fixture(s, cfg) for s in cfg["synthetic_qualification_pre_pilot"]["seeds"]]
    ok = all(r.get("ok") for r in res)
    out = {"schema": "icme-r11b-synthetic-qualification-v1", "stage": "ICME-R11B Task3 pre-pilot",
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "status": "PASS" if ok else "FAIL", "fixtures": res}
    (HERE / "R11B_SYNTHETIC_QUALIFICATION_RESULTS.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"status": out["status"], "fixtures": [{"seed": r["seed"], "ok": r.get("ok"), "checks": r.get("checks"), "gradient_residual_ratio": r.get("gradient_residual",{}).get("ratio"), "bcg_ratio": r.get("bcg_metrics",{}).get("matched_domain_template_residual_ratio"), "inps": r.get("bcg_metrics",{}).get("inps_harmonic_power_ratio"), "neural": r.get("neural_retention"), "aas": r.get("aas",{}).get("trigger_mapping_ok")} for r in res]}, indent=1))
    if not ok: raise SystemExit(1)
if __name__ == "__main__":
    main()

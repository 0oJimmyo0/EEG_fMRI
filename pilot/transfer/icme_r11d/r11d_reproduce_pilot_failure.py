#!/usr/bin/env python3
"""Independent reproduction of R11D pilot outcomes from private acquired payload.
Fresh implementation path (no r11d_eeg_lib / r11b_eeg_lib metric helpers) using
official MNE 1.13.2 AAS/SSP APIs directly plus SciPy QC metrics.
Writes private detailed receipt + public alias-only aggregate receipt.
"""
from __future__ import annotations
import hashlib, json, os, pathlib, sys, time
for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[k] = "1"
import numpy as np, mne
from scipy import signal
from mne.preprocessing._fmri_gradient import GradientRemover
from mne.preprocessing import find_ecg_events, compute_proj_ecg
mne.set_log_level("ERROR")
HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R11D_PRIVATE_ROOT", WT.parent / "runs/icme-r11d-internal"))
STD19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
         "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
STD_IDX = [0, 1, 10, 2, 16, 3, 11, 12, 4, 17, 5, 13, 14, 6, 18, 7, 15, 8, 9]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def parse_vmrk(p):
    out = []
    for l in p.read_text(errors="ignore").splitlines():
        if l.startswith("Mk") and "=" in l:
            parts = l.split("=", 1)[1].split(",")
            if len(parts) >= 3:
                try:
                    out.append((parts[0].strip(), parts[1].strip(), int(parts[2])))
                except ValueError:
                    pass
    return out


def parse_vhdr_labels(p):
    labels = []; section = None
    for line in p.read_text(errors="ignore").splitlines():
        st = line.strip()
        if st.startswith("[") and st.endswith("]"):
            section = st; continue
        if section == "[Channel Infos]" and line.startswith("Ch") and "=" in line:
            labels.append(line.split("=", 1)[1].split(",")[0].strip())
    return labels


def bandpass(x, lo, hi, fs=200.0, order=4):
    sos = signal.butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, x, axis=1)


def qrs_own(ecg, fs=200.0):
    # independent simple Pan-Tompkins-like detection on derivative/clean ECG
    x = bandpass(ecg[None, :], 5.0, 35.0, fs, 3)[0]
    # derivative energy envelope
    d = np.diff(x, prepend=x[0])
    env = np.convolve(d * d, np.ones(int(0.12 * fs)) / int(0.12 * fs), mode="same")
    # peak find with refractory 0.35s
    thr = np.percentile(env, 97.0)
    peaks = []
    i = 0; min_sep = int(0.30 * fs)
    while i < len(env):
        if env[i] > thr:
            j = min(len(env), i + min_sep)
            pk = i + int(np.argmax(env[i:j]))
            if not peaks or pk - peaks[-1] >= min_sep:
                peaks.append(pk)
            i = j
        else:
            i += 1
    return np.asarray(peaks, dtype=np.int64) / fs


def template_metrics(x, qtimes, fs=200.0):
    xf = bandpass(x, 1.0, 35.0, fs)
    segs = []
    for t in qtimes:
        c = int(round(float(t) * fs)); st = c - int(round(0.2 * fs)); en = c + int(round(0.4 * fs))
        if st >= 0 and en <= xf.shape[1]:
            segs.append(xf[:, st:en])
    if not segs:
        return None
    tm = np.mean(np.stack(segs), axis=0)
    trms = float(np.sqrt(np.mean(tm ** 2))); srms = float(np.sqrt(np.mean(xf ** 2)))
    return {"n": len(segs), "template_rms": trms, "signal_rms": srms, "self_ratio": trms / max(1e-12, srms), "xf": xf}


def harm_power(xf, qtimes, fs=200.0):
    rr = np.diff(qtimes); hr = 1.0 / np.median(rr)
    f, P = signal.welch(xf, fs=fs, nperseg=min(1024, xf.shape[1]), axis=1)
    tot = 0.0
    for m in range(1, 6):
        fc = m * hr; mask = (f >= fc * 0.75) & (f <= fc * 1.25)
        tot += float(np.sum(P[:, mask]))
    return tot, float(hr)


def channel_qc_own(x, fs=200.0):
    xf = bandpass(x, 1.0, 15.0, fs)
    std = np.std(xf, axis=1); rms = np.sqrt(np.mean(xf ** 2, axis=1))
    med = float(np.median(rms)); iqr = float(np.percentile(rms, 75) - np.percentile(rms, 25)); thr = med + 6 * iqr
    bad = [STD19[i] for i in range(19) if (not np.isfinite(xf[i]).all()) or std[i] <= 1e-9 or rms[i] > thr]
    return {"threshold": thr, "median_rms": med, "bad_channels": bad, "n_bad": len(bad),
            "rms_by_channel": {STD19[i]: float(rms[i]) for i in range(19)}}


def process_alias(alias, receipt, cfg):
    out = {"alias": alias}
    # verify source file hashes against acquisition private receipt
    recs = {r["relative_path"]: r for r in receipt["records"]}
    pdir = PRIV / "payload" / receipt["scope"] / alias
    source_ok = True; checked = 0
    for rel, rec in recs.items():
        # map relative path inside payload: acquisition stored key after ds002338/
        k = rec["key"]; payload_rel = k.split("ds002338/", 1)[1]; p = pdir / payload_rel
        if not p.exists() or p.stat().st_size != int(rec["size"]) or sha(p) != rec["sha256"]:
            source_ok = False
        checked += 1
    out["source_integrity_verified"] = {"ok": source_ok, "n_files_checked": checked}
    rv = next(pdir.rglob("*_task-MIpre_eeg.vhdr")); rm = next(pdir.rglob("*_task-MIpre_eeg.vmrk"))
    re_ = next(pdir.rglob("*_task-MIpre_eeg.eeg")); dv = next(pdir.rglob("*_task-MIpre_eeg_pp.vhdr"))
    dm = next(pdir.rglob("*_task-MIpre_eeg_pp.vmrk")); dd = next(pdir.rglob("*_task-MIpre_eeg_pp.dat"))
    labels = parse_vhdr_labels(rv); assert labels == parse_vhdr_labels(dv) and len(labels) == 64
    rmks = parse_vmrk(rm); dmks = parse_vmrk(dm)
    # ---- fresh raw rail ----
    ns = re_.stat().st_size // (64 * 2)
    mm = np.memmap(re_, dtype="<i2", mode="r", shape=(ns, 64))
    data32 = np.asarray(mm[:, :32].T, dtype=np.float64) * 0.5
    trig_all = np.asarray([p - 1 for t, d, p in rmks if d == "R128"], dtype=np.int64)
    complete = trig_all[trig_all + 5000 <= ns]
    start = int(complete[32]); end = int(complete[len(complete) - 32])
    gr = GradientRemover(data32, complete, window=(32, 32), tr_tol=1)
    corr = gr.corrected[:, start:end]
    trig_rel = complete[32:len(complete) - 32] - start
    names32 = labels[:32]; types32 = ["eeg"] * 31 + ["ecg"]
    info = mne.create_info(names32, 5000.0, types32, verbose="ERROR")
    raw_arr = mne.io.RawArray(corr * 1e-6, info, verbose="ERROR")
    rr = raw_arr.resample(200.0, npad="auto", window="auto", pad="auto", method="fft", n_jobs=1, verbose="ERROR")
    out32 = rr.get_data() * 1e6
    ecg_idx = 31; ecg_uv = out32[ecg_idx].copy(); med = float(np.median(ecg_uv)); mad = float(np.median(np.abs(ecg_uv - med)))
    lim = 8 * 1.4826 * max(mad, 1e-12); win = np.clip(ecg_uv, med - lim, med + lim)
    raw_q = rr.copy(); raw_q._data[ecg_idx] = (win * 1e-6).astype(float)
    ev, _, _ = find_ecg_events(raw_q, event_id=999, ch_name="ECG", tstart=0.0, l_freq=5.0, h_freq=35.0,
                               qrs_threshold="auto", filter_length="10s", reject_by_annotation=False, verbose="ERROR")
    ds = ev[:, 0].astype(np.int64)
    ecg_f = bandpass(win[None, :], 5.0, 35.0, 200.0, 3)[0]
    refr = int(round(0.25 * 200)); kept = []; i = 0; ds = np.sort(ds)
    while i < len(ds):
        j = i + 1
        while j < len(ds) and ds[j] - ds[j - 1] < refr:
            j += 1
        cl = ds[i:j]; kept.append(int(cl[np.argmax(np.abs(ecg_f[cl]))] if len(cl) > 1 else cl[0])); i = j
    keep = np.asarray(kept, dtype=np.int64); q_raw = keep / 200.0
    rr_inter = np.diff(q_raw); bpm = float(60.0 / np.median(rr_inter)); minrr = float(rr_inter.min())
    qrs_gate = bool(len(keep) >= 2 and 40.0 <= bpm <= 160.0 and minrr >= 0.25)
    # independent BCG projectors
    p = cfg["ecg_qrs_bcg"]["bcg_params"]
    proj_out = compute_proj_ecg(raw_q.copy(), ch_name="ECG", n_eeg=int(p["n_eeg"]), avg_ref=bool(p["avg_ref"]),
                                no_proj=bool(p["no_proj"]), l_freq=float(p["l_freq"]), h_freq=float(p["h_freq"]),
                                ecg_l_freq=float(p["ecg_l_freq"]), ecg_h_freq=float(p["ecg_h_freq"]),
                                average=bool(p["average"]), filter_length=p["filter_length"], reject=p["reject"],
                                n_jobs=int(p["n_jobs"]), copy=True, verbose="ERROR")
    projs = list(proj_out[0]) if isinstance(proj_out, tuple) else list(proj_out)
    raw_after = raw_q.copy(); raw_after.add_proj(projs); raw_after.apply_proj()
    raw_clean32 = raw_after.get_data() * 1e6
    pre19 = out32[STD_IDX, :]; post19 = raw_clean32[STD_IDX, :]
    pre_qc = channel_qc_own(pre19); post_qc = channel_qc_own(post19)
    pre_met = template_metrics(pre19, q_raw); post_met = template_metrics(post19, q_raw)
    raw_ratio = float(post_met["template_rms"] / pre_met["template_rms"])
    hp_pre, _ = harm_power(pre_met["xf"], q_raw); hp_post, _ = harm_power(post_met["xf"], q_raw)
    raw_inps = float(hp_pre / max(1e-30, hp_post))
    out["raw_rail"] = {
        "n_complete_triggers": int(len(complete)), "crop_start_sample": start, "crop_end_sample_exclusive": end,
        "n_resampled_samples": int(out32.shape[1]), "trigger_spacing_unique": sorted(set(int(x) for x in np.diff(trig_rel))),
        "qrs_n": int(len(q_raw)), "qrs_bpm": bpm, "qrs_min_rr_s": minrr, "qrs_gate_pass": qrs_gate,
        "projector_count": int(len(projs)),
        "raw_own_bcg": {"pre_template_rms": pre_met["template_rms"], "post_template_rms": post_met["template_rms"],
                        "ratio": raw_ratio, "inps": raw_inps,
                        "ratio_pass_le_0.30": bool(raw_ratio <= 0.30), "inps_pass_ge_4": bool(raw_inps >= 4.0)},
        "pre_bcg_channel_qc": pre_qc, "post_bcg_channel_qc": post_qc,
    }
    # ---- author derivative ----
    npts = dd.stat().st_size // (64 * 4)
    dmarr = np.memmap(dd, dtype="<f4", mode="r", shape=(npts, 64))
    auth = np.asarray(dmarr.T, dtype=np.float64)
    a19 = auth[STD_IDX, :]
    a_qc = channel_qc_own(a19)
    # author pulse markers
    pr = sorted([p for t, d, p in dmks if t == "Pulse Artifact" and d == "R"])
    pt = np.asarray([(p - 1) / 200.0 for p in pr]); pdt = np.diff(pt)
    author_pulse = {"n": len(pr), "median_hr_bpm": float(60.0 / np.median(pdt)), "min_rr_s": float(pdt.min()),
                    "max_rr_s": float(pdt.max()), "basic_pass": bool(len(pr) >= 200 and 40 <= 60 / np.median(pdt) <= 160 and pdt.min() >= 0.25)}
    # independent QRS detection on author derivative ECG (channel31) to cross-check time alignment
    q_author_ind = qrs_own(auth[31], 200.0)
    # marker mapping to estimate raw crop origin shift (same deterministic rule, fresh simple search)
    keys = [("Response", "R128"), ("Stimulus", "S 99"), ("Stimulus", "S  2")]
    rh = {k: [p for t, d, p in rmks if (t, d) == k] for k in keys}
    dh = {k: [p for t, d, p in dmks if (t, d) == k] for k in keys}
    anchor = rh[("Stimulus", "S 99")][0]; good = []
    for off in range(-100, 101):
        st0 = anchor + off; ok = True
        for key in keys:
            rp = [p for p in rh[key] if st0 <= p < st0 + 25 * npts]
            if sorted(int((p - st0) // 25) + 1 for p in rp) != sorted(dh[key]):
                ok = False; break
        if ok: good.append(off)
    origin_sample0_mid = anchor + 0.5 * (min(good) + max(good)) - 1.0
    shift_s = (start - origin_sample0_mid) / 5000.0
    raw_q_shifted = q_raw + shift_s
    # refine shift by ECG cross-correlation around expected lag (+/- 25 samples = 0.125 s)
    def ecg_corr_lag(lag_samples):
        # derivative time index = raw rail index + lag_samples
        i0 = max(0, 6000); i1 = min(len(auth[31]), len(out32[31]) + lag_samples)
        # sections overlapping
        a = auth[31, i0:i1]; r = out32[31, i0 - lag_samples:i1 - lag_samples]
        if len(r) != len(a) or len(a) < 1000: return -2.0
        af = bandpass(a[None, :], 0.5, 40.0, 200.0, 2)[0]; rf = bandpass(r[None, :], 0.5, 40.0, 200.0, 2)[0]
        if np.std(af) == 0 or np.std(rf) == 0: return -2.0
        return float(np.corrcoef(af, rf)[0, 1])
    exp_lag = int(round(shift_s * 200.0)); best_lag = exp_lag; best_corr = -2.0
    for lag in range(exp_lag - 25, exp_lag + 26):
        c = ecg_corr_lag(lag)
        if c > best_corr: best_corr = c; best_lag = lag
    shift_s_refined = best_lag / 200.0
    q_for_author = q_raw + shift_s_refined
    # cross BCG metrics
    author_met = template_metrics(a19, q_for_author)
    hp_author, _ = harm_power(author_met["xf"], q_for_author)
    cross_ratio = float(author_met["template_rms"] / pre_met["template_rms"])
    cross_inps = float(hp_pre / max(1e-30, hp_author))
    out["author_derivative"] = {
        "finite": bool(np.isfinite(auth).all()), "n_samples": int(npts),
        "channel_qc": a_qc, "pulse_markers": author_pulse,
        "qrs_independent_n": int(len(q_author_ind)),
        "independent_qrs_bpm": float(60.0 / np.median(np.diff(q_author_ind))) if len(q_author_ind) > 1 else None,
        "marker_mapping_origin_uncertainty_ms": float(0.5 * (max(good) - min(good)) / 5000 * 1000),
        "raw_to_author_shift_s_marker": float(shift_s), "raw_to_author_shift_s_ecg_xcorr": float(shift_s_refined),
        "ecg_xcorr_peak": best_corr, "ecg_xcorr_lag_residual_samples": int(best_lag - exp_lag),
        "self_template_rms": author_met["template_rms"], "self_template_ratio": author_met["self_ratio"],
        "bcg_cross": {"ratio_author_over_raw_pre": cross_ratio, "inps_raw_pre_over_author": cross_inps,
                      "ratio_pass_le_0.30": bool(cross_ratio <= 0.30), "inps_pass_ge_4": bool(cross_inps >= 4.0),
                      "n_paired_epochs_author": author_met["n"]},
    }
    # compare public stage statuses from private metrics
    priv_eeg = json.loads((PRIV / "outputs/eeg" / alias / "eeg_stage_metrics_private.json").read_text())
    out["stage_public_status"] = "PASS_EEG_STAGE" if priv_eeg["all_gates_pass"] else "FAIL_EEG_GATES"
    out["stage_gates"] = priv_eeg["gates"]
    # classify failure (independent reproduction of the frozen mandatory gates)
    fail_reasons = []
    if not (raw_ratio <= 0.30): fail_reasons.append("raw_rail_own_bcg_ratio>0.30")
    if not (raw_inps >= 4.0): fail_reasons.append("raw_rail_own_inps<4.0")
    if len(post_qc["bad_channels"]) > 0: fail_reasons.append("raw_rail_post_bcg_channel_qc_bad:" + ",".join(post_qc["bad_channels"]))
    if not (cross_ratio <= 0.30): fail_reasons.append("author_vs_raw_pre_bcg_ratio>0.30")
    if not (cross_inps >= 4.0): fail_reasons.append("author_vs_raw_pre_inps<4.0")
    if not qrs_gate: fail_reasons.append("raw_rail_qrs_gate")
    if not author_pulse["basic_pass"]: fail_reasons.append("author_pulse_marker_basic")
    out["independent_failure_reasons"] = fail_reasons
    out["independent_reproduction_status"] = ("PASS_CONTROL" if len(fail_reasons) == 0 else "CONFIRMED_PARTICIPANT_LEVEL_FAILURE")
    return out


def main():
    cfg = json.loads((HERE / "R11D_FROZEN_CONFIG.json").read_text())
    allout = {}
    for alias in ["ds002338_pilot_A", "ds002338_pilot_B"]:
        receipt = json.loads((PRIV / "receipts" / f"R11D_ACQ_{alias}_PRIVATE.json").read_text())
        t0 = time.time()
        r = process_alias(alias, receipt, cfg)
        r["wall_seconds"] = time.time() - t0
        allout[alias] = r
        print(alias, r["independent_reproduction_status"], r["independent_failure_reasons"], flush=True)
    priv = {"schema": "icme-r11d-pilot-failure-reproduction-private-v1", "pilots": allout}
    (PRIV / "receipts/R11D_PILOT_FAILURE_REPRODUCTION_PRIVATE.json").write_text(json.dumps(priv, indent=2, default=str) + "\n")
    pub = {"schema": "icme-r11d-pilot-failure-reproduction-v1",
           "status": "CONFIRMED_PARTICIPANT_LEVEL_FAILURE" if allout["ds002338_pilot_B"]["independent_failure_reasons"] else "NOT_CONFIRMED",
           "pilot_A": {"independent_status": allout["ds002338_pilot_A"]["independent_reproduction_status"],
                       "source_integrity_ok": allout["ds002338_pilot_A"]["source_integrity_verified"]["ok"],
                       "raw_own_bcg_ratio": allout["ds002338_pilot_A"]["raw_rail"]["raw_own_bcg"]["ratio"],
                       "raw_own_inps": allout["ds002338_pilot_A"]["raw_rail"]["raw_own_bcg"]["inps"],
                       "raw_post_bad_channels": allout["ds002338_pilot_A"]["raw_rail"]["post_bcg_channel_qc"]["bad_channels"],
                       "author_qc_bad_channels": allout["ds002338_pilot_A"]["author_derivative"]["channel_qc"]["bad_channels"],
                       "ecg_xcorr_lag_residual_samples": allout["ds002338_pilot_A"]["author_derivative"]["ecg_xcorr_lag_residual_samples"]},
           "pilot_B": {"independent_status": allout["ds002338_pilot_B"]["independent_reproduction_status"],
                       "source_integrity_ok": allout["ds002338_pilot_B"]["source_integrity_verified"]["ok"],
                       "raw_own_bcg_ratio": allout["ds002338_pilot_B"]["raw_rail"]["raw_own_bcg"]["ratio"],
                       "raw_own_inps": allout["ds002338_pilot_B"]["raw_rail"]["raw_own_bcg"]["inps"],
                       "raw_post_bad_channels": allout["ds002338_pilot_B"]["raw_rail"]["post_bcg_channel_qc"]["bad_channels"],
                       "author_qc_bad_channels": allout["ds002338_pilot_B"]["author_derivative"]["channel_qc"]["bad_channels"],
                       "author_pulse_basic_pass": allout["ds002338_pilot_B"]["author_derivative"]["pulse_markers"]["basic_pass"],
                       "cross_bcg_ratio": allout["ds002338_pilot_B"]["author_derivative"]["bcg_cross"]["ratio_author_over_raw_pre"],
                       "cross_bcg_inps": allout["ds002338_pilot_B"]["author_derivative"]["bcg_cross"]["inps_raw_pre_over_author"],
                       "ecg_xcorr_lag_residual_samples": allout["ds002338_pilot_B"]["author_derivative"]["ecg_xcorr_lag_residual_samples"],
                       "independent_failure_reasons": allout["ds002338_pilot_B"]["independent_failure_reasons"]}}
    (HERE / "R11D_PILOT_FAILURE_REPRODUCTION.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    print(json.dumps(pub, indent=2))

if __name__ == "__main__":
    main()

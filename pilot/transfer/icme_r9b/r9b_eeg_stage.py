#!/usr/bin/env python3
"""ICME-R9B Task3/4 Stage A (MNE environment): derivative/raw EEG verification,
250->200 Hz resampling, artifact/neural metrics, task periods and frame labels.

Reads only the private payload for one alias; writes private arrays/metrics.
Public outputs contain alias-level metrics without private identifiers.
"""
from __future__ import annotations
import argparse, collections, csv, gzip, hashlib, json, os, pathlib, re, struct, sys, time
import numpy as np
import mne
from mne.preprocessing import find_ecg_events
from scipy import signal

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", WT.parent / "runs/icme-r9b-internal"))
STD19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
RAW_STD_ORDER = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz", "Oz"]
STD_RAW_IDX = [0, 1, 10, 2, 16, 3, 11, 12, 4, 17, 5, 13, 14, 6, 18, 7, 15, 8, 9]
mne.set_log_level("ERROR")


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
                    out.append({"type": parts[0].strip(), "desc": parts[1].strip(), "pos_1based": int(parts[2])})
                except Exception:
                    pass
    return out


def nifti_dim4(p):
    with gzip.open(p, "rb") as f:
        raw = f.read(500)
    if len(raw) < 348:
        raise RuntimeError("short nifti header")
    dim = struct.unpack("<8h", raw[40:56])
    return int(dim[4])


def norm_event_name(t):
    t = str(t)
    if t.startswith("Tr/"):
        return t.split("/", 1)[1]
    if t.startswith("Stimulus/"):
        return t.split("/", 1)[1]
    if t.startswith("SyncStatus/"):
        return t.split("/", 1)[1]
    if t.startswith("New Segment"):
        return "boundary"
    return t


def period_overlap_mask(start_s, end_s, intervals):
    out = np.zeros(len(start_s), dtype=bool)
    for a, b in intervals:
        if b <= a:
            continue
        out |= (start_s < b) & (end_s > a)
    return out


def max_dict_delta(a, b):
    return float(abs(a - b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True)
    ap.add_argument("--payload-dir", default=None)
    args = ap.parse_args()
    t0 = time.time()
    alias = args.alias
    pdir = pathlib.Path(args.payload_dir) if args.payload_dir else PRIV / "payload/pilot" / alias
    if not pdir.exists():
        raise RuntimeError(f"payload dir missing for {alias}")
    setp = next(pdir.rglob("*_eeg_Bergen_CWreg.set"))
    fdtp = setp.with_suffix(".fdt")
    vhdrp = next(pdir.rglob("*_eeg.vhdr"))
    vmrkp = next(pdir.rglob("*_eeg.vmrk"))
    eegp = next(pdir.rglob("*_eeg.eeg"))
    chp = next(pdir.rglob("*_channels.tsv"))
    ejp = next(pdir.rglob("*_eeg.json"))
    eeg_evp = [p for p in pdir.rglob("*_events.tsv") if p.parent.name == "eeg"][0]
    boldp = next(pdir.rglob("*_bold.nii.gz"))
    boldj = next(pdir.rglob("*_bold.json"))
    es_func_events = sorted([p for p in pdir.rglob("*func/*_events*.tsv")])
    if not es_func_events:
        raise RuntimeError("no func events tsv")
    # authoritative corrected if present (release corrected replaces main; main may be absent)
    corr = [p for p in es_func_events if p.name.endswith("_events_corrected.tsv")]
    main_ev = [p for p in es_func_events if p.name.endswith("_events.tsv")]
    func_evp = corr[0] if corr else main_ev[0]
    nvol = nifti_dim4(boldp)
    bj = json.loads(boldj.read_text())
    tr = float(bj.get("RepetitionTime"))
    if abs(tr - 2.0) > 1e-9:
        raise RuntimeError(f"unexpected TR {tr}")
    # raw channels metadata & header
    ch_rows = list(csv.DictReader(chp.open(encoding="utf-8-sig"), delimiter="\t"))
    raw_names = [r["name"] for r in ch_rows]
    if len(raw_names) != 36 or len(set(raw_names)) != 36:
        raise RuntimeError("raw channel count/names unexpected")
    std_idx = [raw_names.index(x) for x in STD19]
    if std_idx != STD_RAW_IDX:
        raise RuntimeError(f"standard19 index mapping differs from frozen: {std_idx}")
    vhdr_txt = vhdrp.read_text(errors="ignore")
    def hget(k):
        m = re.search(k + r"=([^\r\n]+)", vhdr_txt)
        return m.group(1).strip() if m else None
    raw_n = eegp.stat().st_size // (36 * 2)
    raw_meta = {"raw_n_samples_from_size": int(raw_n), "sampling_interval_us": hget("SamplingInterval"),
                "binary_format": hget("BinaryFormat"), "n_channels": hget("NumberOfChannels"),
                "eeg_size_matches_int16_36ch": bool(eegp.stat().st_size == raw_n * 36 * 2)}
    # derivative header & MNE load
    raw = mne.io.read_raw_eeglab(str(setp), preload=True, verbose="ERROR")
    set_ref = None
    try:
        import scipy.io as sio
        md = sio.loadmat(str(setp), squeeze_me=True, struct_as_record=False)
        set_ref = str(md.get("ref")) if md.get("ref") is not None else None
        set_hist = str(md.get("history", ""))
    except Exception as e:
        set_hist = f"ERR:{e}"
    if list(raw.ch_names) != raw_names:
        raise RuntimeError("derivative channel labels/order differ from raw")
    if not np.isclose(raw.info["sfreq"], 250.0, atol=1e-9):
        raise RuntimeError("derivative sfreq not 250")
    deriv_all = raw.get_data(picks=list(range(len(raw.ch_names))), units="uV").astype(np.float64)
    if deriv_all.shape != (36, raw_n // 20):
        raise RuntimeError(f"derivative shape/pnts mismatch {deriv_all.shape} vs {raw_n//20}")
    fdt_ok = fdtp.stat().st_size == deriv_all.shape[1] * 36 * 4
    # reference empirical check on 31 EEG channels in derivative
    mean31 = np.mean(deriv_all[:31], axis=0)
    ref_ratio = float(np.median(np.abs(mean31)) / max(1e-12, np.median(np.std(deriv_all[:31], axis=1))))
    # derivative events from annotations
    ev_all, labels = mne.events_from_annotations(raw, verbose="ERROR")
    id_to_lab = {v: k for k, v in labels.items()}
    # raw events tsv
    eeg_ev = list(csv.DictReader(eeg_evp.open(encoding="utf-8-sig"), delimiter="\t"))
    # vmrk markers
    vmarks = parse_vmrk(vmrkp)
    tr_pos = [m["pos_1based"] for m in vmarks if m["type"] == "Tr"]
    if len(tr_pos) < nvol:
        raise RuntimeError(f"fewer raw Tr ({len(tr_pos)}) than BOLD volumes ({nvol})")
    tr_raw_zero = np.array([p - 1 for p in tr_pos[:nvol]], dtype=np.int64)
    # derivative T1 events
    if "T  1" not in labels:
        raise RuntimeError(f"derivative T1 annotation missing; labels={labels}")
    t1_deriv = ev_all[ev_all[:, 2] == labels["T  1"], 0].astype(np.int64)
    if len(t1_deriv) < nvol:
        raise RuntimeError("derivative T1 count < nvol")
    # compare raw vmrk first nvol to derivative T1 annotations
    trig_map_diff_250 = np.max(np.abs((tr_raw_zero.astype(float) / 20.0) - t1_deriv[:nvol].astype(float)))
    # raw events vs derivative annotations counts/times by normalized type
    raw_by_type = collections.defaultdict(list)
    for r in eeg_ev:
        nm = norm_event_name(r["trial_type"])
        raw_by_type[nm].append(float(r["sample"]))
    der_by_type = collections.defaultdict(list)
    for sample, lab_id in zip(ev_all[:, 0], ev_all[:, 2]):
        der_by_type[id_to_lab[lab_id]].append(float(sample))
    marker_compare = {}
    marker_all_ok = True
    for nm in sorted(set(raw_by_type) | set(der_by_type)):
        raw_arr = sorted(raw_by_type.get(nm, []))
        der_arr = sorted(der_by_type.get(nm, []))
        rec = {"raw_count": len(raw_arr), "deriv_count": len(der_arr)}
        if len(raw_arr) == len(der_arr) and len(raw_arr) > 0:
            rd = np.array(raw_arr) / 20.0
            dd = np.array(der_arr)
            rec["mapping_max_abs_diff_250_samples"] = float(np.max(np.abs(rd - dd)))
            rec["mapping_ok_le_0_5"] = bool(rec["mapping_max_abs_diff_250_samples"] <= 0.5)
        else:
            rec["mapping_ok_le_0_5"] = bool(len(raw_arr) == len(der_arr))
        marker_all_ok &= bool(rec["mapping_ok_le_0_5"])
        marker_compare[nm] = rec
    # raw trigger spacing QC (5000 Hz)
    spacing = np.diff(tr_raw_zero)
    spacing_max_jitter = int(np.max(np.abs(spacing - 10000))) if len(spacing) else 999999
    raw_tr_unique_inc = bool(len(np.unique(tr_raw_zero)) == nvol and np.all(np.diff(tr_raw_zero) > 0))
    # QRS detection on derivative raw copy (before resampling)
    qrs_n = 0; avg_pulse = None; qtimes = np.array([])
    try:
        raw_ecg = raw.copy()
        raw_ecg.set_channel_types({"ECG": "ecg"})
        ecg_uv = raw_ecg.get_data(picks=["ECG"], units="uV")[0]
        med_e = float(np.median(ecg_uv)); mad_e = float(np.median(np.abs(ecg_uv - med_e)))
        lim_e = 8.0 * 1.4826 * max(mad_e, 1e-6)
        ecg_clip = np.clip(ecg_uv, med_e - lim_e, med_e + lim_e)
        raw_ecg._data[raw_ecg.ch_names.index("ECG")] = (ecg_clip * 1e-6).astype(float)
        qev, _, avg_pulse_mne = find_ecg_events(raw_ecg, event_id=999, ch_name="ECG", tstart=0.0, l_freq=1.0, h_freq=35.0,
                                                qrs_threshold=0.3, filter_length="10s", return_ecg=False, verbose="ERROR")
        # deterministic refractory dedup (min RR 0.35 s), retaining earliest of too-close detections
        kept = []
        for smp in qev[:, 0].astype(np.int64):
            if not kept or int(smp) - kept[-1] >= int(0.35 * 250.0):
                kept.append(int(smp))
        kept = np.asarray(kept, dtype=np.int64)
        qrs_n = int(len(kept))
        qtimes = kept.astype(float) / 250.0
        if len(kept) > 2:
            rrq = np.diff(kept) / 250.0
            avg_pulse = float(60.0 / np.median(rrq))
        else:
            avg_pulse = float(avg_pulse_mne) if avg_pulse_mne is not None else None
    except Exception as e:
        qrs_err = repr(e)
    # resample derivative to 200 with raw-derived triggers (at 250 Hz sample positions)
    ev_for_resample = np.column_stack([np.round(tr_raw_zero / 20.0).astype(int), np.zeros(nvol, dtype=int),
                                       np.full(nvol, labels["T  1"], dtype=int)])
    rr, evr = raw.copy().resample(200.0, events=ev_for_resample, verbose="ERROR")
    # Direct raw-vmrk->200 Hz grid mapping avoids double-rounding through 250 Hz;
    # MNE resampled data time grid starts at first_samp; verify MNE event map is close.
    triggers200 = np.rint(tr_raw_zero.astype(np.float64) / 25.0).astype(np.int64)
    evr_trig = evr[:, 0].astype(np.int64) - int(rr.first_samp)
    mne_event_map_residual_ms = float(np.max(np.abs(evr_trig - triggers200)) * 5.0) if len(evr_trig) == nvol else None
    if len(triggers200) != nvol:
        raise RuntimeError("resampled triggers count mismatch")
    ideal200 = tr_raw_zero.astype(float) / 25.0
    trigger_map_resid_ms = float(np.max(np.abs(triggers200.astype(float) - ideal200)) * 5.0)
    trig_spacing = np.diff(triggers200)
    trigger_spacing_max_jitter_200 = int(np.max(np.abs(trig_spacing - 400))) if len(trig_spacing) else 99999
    trigger_qc_ok = bool(raw_tr_unique_inc and spacing_max_jitter <= 1 and trigger_spacing_max_jitter_200 <= 1
                         and trigger_map_resid_ms <= 2.5 and len(triggers200) == nvol)
    dpicks = [rr.ch_names.index(x) for x in STD19]
    eeg200 = rr.get_data(picks=dpicks, units="uV").astype(np.float64)
    if not np.isfinite(eeg200).all():
        raise RuntimeError("resampled derivative nonfinite")
    # deterministic resample repeat check (events-free)
    rr2 = raw.copy().resample(200.0, verbose="ERROR")
    if isinstance(rr2, tuple):
        rr2 = rr2[0]
    eeg200_repeat = rr2.get_data(picks=dpicks, units="uV").astype(np.float64)
    resample_repeat_max = float(np.max(np.abs(eeg200 - eeg200_repeat)))
    del rr2, eeg200_repeat
    # 1-15 Hz filtered derivative (MNE FIR as P7-A1a)
    eeg15 = mne.filter.filter_data(eeg200, 200.0, 1.0, 15.0, verbose="ERROR")
    # channel QC on 1-15 Hz derivative
    ch_std = np.std(eeg15, axis=1); ch_rms = np.sqrt(np.mean(eeg15 ** 2, axis=1))
    rms_med = float(np.median(ch_rms)); rms_iqr = float(np.percentile(ch_rms, 75) - np.percentile(ch_rms, 25))
    rms_thr = rms_med + 6.0 * rms_iqr
    bad_ch = (ch_std <= 1e-9) | (ch_rms > rms_thr)
    required19_good = bool(not bad_ch.any() and np.isfinite(eeg15).all())
    # derivative-only neural integrity
    def band_power(x, fs=200.0):
        f, P = signal.welch(x, fs, nperseg=400, axis=1)
        out = {}
        for k, (lo, hi) in {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 12), "beta": (12, 30), "gamma": (30, 45)}.items():
            m = (f >= lo) & (f < hi)
            out[k] = float(np.mean(np.sum(P[:, m], axis=1)))
        return out
    bp_der = band_power(eeg15)
    bp_der_raw = band_power(eeg200)
    total_der = float(np.sum(list(bp_der_raw.values())))
    neural_integrity = {
        "derivative_unfiltered_std_uv_median": float(np.median(np.std(eeg200, axis=1))),
        "derivative_unfiltered_std_uv_min": float(np.min(np.std(eeg200, axis=1))),
        "derivative_filtered15_std_uv_median": float(np.median(ch_std)),
        "band_powers_unfiltered_19ch_1_45": bp_der_raw,
        "band_powers_filtered15_19ch": bp_der,
        "all_bands_positive_finite": bool(all(np.isfinite(v) and v > 0 for v in bp_der_raw.values())),
        "alpha_fraction_unfiltered": float(bp_der_raw["alpha"] / max(1e-12, total_der)),
        "unit_scale_plausible_uv": bool(1.0 <= np.median(np.std(eeg200, axis=1)) <= 500.0),
    }
    # gradient template residual ratio on derivative (1-15 filtered and unfiltered)
    imgs = {}
    for k in range(nvol):
        st = int(triggers200[k]);
        if st >= 0 and st + 400 <= eeg15.shape[1]:
            imgs.setdefault("idx", []).append(k)
    def gradient_template_ratio(x, trig):
        eps = []
        for t in trig:
            st = int(t)
            if 0 <= st and st + 400 <= x.shape[1]:
                eps.append(x[:, st:st + 400])
        if not eps:
            return None
        tmpl = np.mean(np.stack(eps), axis=0)
        return {"n_epochs": len(eps), "template_rms_uv": float(np.sqrt(np.mean(tmpl ** 2))),
                "signal_rms_uv": float(np.sqrt(np.mean(x ** 2))),
                "ratio": float(np.sqrt(np.mean(tmpl ** 2)) / max(1e-12, np.sqrt(np.mean(x ** 2))))}
    grad_der15 = gradient_template_ratio(eeg15, triggers200)
    grad_der_raw = gradient_template_ratio(eeg200, triggers200)
    # raw BrainVision read, filter, resample for comparison / QRS template ratio
    rraw = mne.io.read_raw_brainvision(str(vhdrp), preload=False, verbose="ERROR")
    if not np.isclose(rraw.info["sfreq"], 5000.0, atol=1e-9):
        raise RuntimeError("raw sfreq not 5000")
    rpicks = [rraw.ch_names.index(x) for x in STD19]
    rraw.pick(rpicks)
    rraw.load_data()
    if list(rraw.ch_names) != STD19:
        raise RuntimeError("raw picked channel order mismatch")
    rawd = rraw.get_data(units="uV").astype(np.float64)
    if not np.isfinite(rawd).all():
        raise RuntimeError("raw signal nonfinite")
    raw15 = mne.filter.filter_data(rawd, 5000.0, 1.0, 15.0, verbose="ERROR")
    raw35 = mne.filter.filter_data(rawd, 5000.0, 1.0, 35.0, verbose="ERROR")
    def to200(arr):
        ob = mne.io.RawArray(arr * 1e-6, mne.create_info(STD19, 5000.0, "eeg", verbose="ERROR"), verbose="ERROR")
        obr = ob.resample(200.0, verbose="ERROR")
        if isinstance(obr, tuple):
            obr = obr[0]
        return obr.get_data(units="uV").astype(np.float64)
    raw15_200 = to200(raw15); raw35_200 = to200(raw35)
    N = min(eeg200.shape[1], raw35_200.shape[1])
    A = eeg200[:, :N]; B = raw35_200[:, :N]
    sr = np.std(A, axis=1) / np.maximum(1e-12, np.std(B, axis=1))
    corrs = []
    for i in range(19):
        aa = A[i] - A[i].mean(); bb = B[i] - B[i].mean()
        corrs.append(float(np.sqrt(np.sum(aa * bb) ** 2 / max(1e-12, np.sum(aa * aa) * np.sum(bb * bb))) * np.sign(np.sum(aa * bb))))
    bp_raw = band_power(raw35_200[:, :N])
    band_ratios = {k: float(bp_der_raw[k] / max(1e-12, bp_raw[k])) for k in bp_raw}
    raw_compare = {
        "descriptive_only": True,
        "note": "raw contains uncorrected gradient/BCG artifacts; raw-vs-derivative correlation/band ratios are descriptive, not neural-preservation gates",
        "scale_ratio_deriv_over_raw_med_min_max": [float(np.median(sr)), float(np.min(sr)), float(np.max(sr))],
        "temporal_corr_1_35hz_med_min_max": [float(np.median(corrs)), float(np.min(corrs)), float(np.max(corrs))],
        "band_power_ratio_deriv_over_raw": band_ratios,
        "raw_band_powers_1_45": bp_raw,
        "gradient_template_ratio_raw_1_15": gradient_template_ratio(raw15_200, triggers200),
        "gradient_template_ratio_derivative_1_15": grad_der15,
        "gradient_template_ratio_derivative_unfiltered": grad_der_raw,
    }
    # QRS-locked template ratio derivative vs raw 1-15 Hz at 200 Hz
    def qrs_template_rms(x, fs, qt):
        npre = int(round(0.4 * fs)); npost = int(round(0.6 * fs)); segs = []
        for t in qt:
            st = int(round(t * fs)) - npre; en = st + npre + npost
            if st >= 0 and en <= x.shape[1]:
                segs.append(x[:, st:en])
        if not segs:
            return {"n_beats": 0, "template_rms_uv": None, "ratio_to_signal_rms": None}
        tm = np.mean(np.stack(segs), axis=0)
        trms = float(np.sqrt(np.mean(tm ** 2)))
        return {"n_beats": len(segs), "template_rms_uv": trms,
                "ratio_to_signal_rms": float(trms / max(1e-12, np.sqrt(np.mean(x ** 2))))}
    qder = qrs_template_rms(eeg15, 200.0, qtimes)
    qraw = qrs_template_rms(raw15_200, 200.0, qtimes)
    cardiac = {
        "qrs_detected_n": int(qrs_n), "average_pulse_bpm": float(avg_pulse) if avg_pulse is not None else None,
        "qrs_detector": "MNE 1.13.2 find_ecg_events l_freq=1,h_freq=35,threshold=0.3,filter_length=10s after 8*1.4826*MAD ECG winsorization; 0.35s refractory dedup",
        "derivative_qrs_template": qder, "raw_qrs_template": qraw,
        "derivative_over_raw_template_ratio": (float(qder["template_rms_uv"] / qraw["template_rms_uv"])
                                                if qder["template_rms_uv"] and qraw["template_rms_uv"] else None),
    }
    # Task periods from authoritative func events
    fr = list(csv.DictReader(func_evp.open(encoding="utf-8-sig"), delimiter="\t"))
    if len(fr) != 78:
        raise RuntimeError(f"func ES event rows {len(fr)} != 78")
    trials = collections.defaultdict(list)
    for r in fr:
        trials[int(r["trial"])].append(r)
    if len(trials) != 6 or any(len(v) != 1 for v in []) or any(len(v) != 13 for v in trials.values()):
        raise RuntimeError("trial/item structure unexpected")
    probe_int = []; resp_int = []; resp_times = []; trans_int = []; block_int = []
    trial_bounds = {}
    for t, rs in sorted(trials.items()):
        rs = sorted(rs, key=lambda r: float(r["onset"]))
        for r in rs:
            on = float(r["onset"]); off = float(r["offset"]); dur = float(r["duration"]); rt = r.get("RT", "")
            probe_int.append((on, off))
            try:
                rtv = float(rt); respv = float(r["response"])
                if np.isfinite(rtv) and np.isfinite(respv) and 0 <= rtv <= max(dur, 1e-6):
                    resp_times.append(on + rtv); resp_int.append((on + rtv, off))
            except Exception:
                pass
        bstart = float(rs[0]["onset"]); bend = float(rs[-1]["offset"])
        block_int.append((bstart, bend)); trial_bounds[t] = (bstart, bend)
    # transitions: 1.5 s after each block end, clipped before next probe block start or run end
    run_end = nvol * tr
    starts = [b[0] for b in block_int]
    for i, (bs, be) in enumerate(block_int):
        nxt = starts[i + 1] if i + 1 < len(starts) else run_end
        en = min(be + 1.5, nxt, run_end)
        if en > be:
            trans_int.append((be, en))
    # timing agreement: raw item marker type matched to func item onsets
    tr_onset_raw = [float(r["onset"]) for r in eeg_ev if r["trial_type"].startswith("Tr/")]
    tr0 = tr_onset_raw[0] if tr_onset_raw else 0.0
    byt = collections.defaultdict(list)
    for r in eeg_ev:
        if r["trial_type"].startswith("Stimulus") and not r["trial_type"].endswith("S255"):
            byt[r["trial_type"]].append(float(r["onset"]) - tr0)
    func_on = np.array([float(r["onset"]) for r in fr])
    best = None
    for typ, ts in byt.items():
        ts_a = np.array(ts); used = set(); matched = []
        for j, x in enumerate(func_on):
            cand = [(abs(ts_a[k] - x), k) for k in range(len(ts_a)) if k not in used and abs(ts_a[k] - x) < 0.8]
            if cand:
                d, k = min(cand); matched.append((j, float(ts_a[k] - x))); used.add(k)
        if best is None or len(matched) > best[0]:
            best = (len(matched), typ, len(ts_a), matched)
    if best is None:
        task_timing = {"pass": False, "reason": "no_item_markers"}
    else:
        nm, typ, ntype, matched = best
        arr = np.array([d for _, d in matched]); med = float(np.median(arr)); maxdev = float(np.max(np.abs(arr - med)))
        task_timing = {"pass": bool(nm == 78 and (ntype - nm) in (0, 6) and maxdev <= 0.15 and abs(med) <= 0.15),
                       "n_matched": nm, "n_markers": ntype, "median_residual_s": med,
                       "max_abs_dev_s": maxdev, "marker_type": typ}
    # frame and history interval labels at frame start times k*TR
    kt = np.arange(nvol) * tr
    fr_start = kt; fr_end = kt + tr; hist_start = kt - 16.0; hist_end = kt
    frame_labels = {
        "probe": period_overlap_mask(fr_start, fr_end, probe_int).tolist(),
        "response": period_overlap_mask(fr_start, fr_end, resp_int).tolist(),
        "transition": period_overlap_mask(fr_start, fr_end, trans_int).tolist(),
    }
    frame_labels["fixation_only"] = (~(np.array(frame_labels["probe"]) | np.array(frame_labels["response"]) | np.array(frame_labels["transition"]))).tolist()
    hist_labels = {
        "probe": period_overlap_mask(hist_start, hist_end, probe_int).tolist(),
        "response": period_overlap_mask(hist_start, hist_end, resp_int).tolist(),
        "transition": period_overlap_mask(hist_start, hist_end, trans_int).tolist(),
    }
    hist_labels["fixation_only"] = (~(np.array(hist_labels["probe"]) | np.array(hist_labels["response"]) | np.array(hist_labels["transition"]))).tolist()
    outdir = PRIV / "outputs/eeg" / alias
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(outdir / "eeg_processed_private.npz"),
                        eeg200_uv=eeg200.astype(np.float32), eeg15_uv=eeg15.astype(np.float32),
                        triggers200=triggers200.astype(np.int64), n_volumes=np.array([nvol], dtype=np.int64),
                        probe_intervals=np.array(probe_int, dtype=np.float64),
                        response_intervals=np.array(resp_int, dtype=np.float64),
                        response_times=np.array(resp_times, dtype=np.float64),
                        transition_intervals=np.array(trans_int, dtype=np.float64),
                        block_intervals=np.array(block_int, dtype=np.float64),
                        frame_probe=np.array(frame_labels["probe"]), frame_response=np.array(frame_labels["response"]),
                        frame_transition=np.array(frame_labels["transition"]), frame_fixation_only=np.array(frame_labels["fixation_only"]),
                        hist_probe=np.array(hist_labels["probe"]), hist_response=np.array(hist_labels["response"]),
                        hist_transition=np.array(hist_labels["transition"]), hist_fixation_only=np.array(hist_labels["fixation_only"]))
    metrics = {
        "schema": "r9b-eeg-stage-a-private-v1", "alias": alias, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "raw_meta": raw_meta, "n_volumes": int(nvol), "tr_s": tr,
        "derivative": {"sfreq_hz": 250.0, "n_channels": 36, "n_times": int(raw.n_times),
                       "fdt_size_matches_float32_36ch": bool(fdt_ok), "raw_samples_over_20": bool(raw.n_times == raw_n // 20),
                       "channel_order_matches_raw": True, "ref_header": set_ref, "ref_mean_abs_ratio_31eeg": ref_ratio,
                       "history_header": set_hist[:500], "finite": True,
                       "units_uv_median_std": float(np.median(np.std(deriv_all[:31], axis=1)))},
        "sync": {"raw_nvol_triggers_first_30": len(tr_pos), "n_volumes": nvol,
                 "first_nvol_trigger_spacing_max_jitter_5000hz": spacing_max_jitter,
                 "unique_strictly_increasing": raw_tr_unique_inc,
                 "resampled_trigger_spacing_max_jitter_200hz": trigger_spacing_max_jitter_200,
                 "trigger_mapping_residual_ms_max": trigger_map_resid_ms,
                 "raw_to_deriv_t1_mapping_max_abs_diff_250_samples": float(trig_map_diff_250),
                 "mne_internal_event_resample_vs_direct_200hz_max_ms": mne_event_map_residual_ms,
                 "sync_gate_pass": trigger_qc_ok},
        "marker_compare_raw_vs_derivative": marker_compare, "marker_all_ok": marker_all_ok,
        "resample": {"target_hz": 200.0, "n_times": int(eeg200.shape[1]), "repeat_max_abs_diff_uv": resample_repeat_max,
                     "method": "MNE 1.13.2 Raw.resample(method=fft,npad=auto,window=auto,pad=auto,n_jobs=1)"},
        "channel_qc": {"required19_good": required19_good, "channel_rms_uv_min_median_max": [float(np.min(ch_rms)), rms_med, float(np.max(ch_rms))],
                       "channel_std_uv_min_median_max": [float(np.min(ch_std)), float(np.median(ch_std)), float(np.max(ch_std))],
                       "rms_threshold_median_plus_6iqr": rms_thr, "n_bad_channels": int(bad_ch.sum())},
        "neural_integrity": neural_integrity,
        "raw_vs_derivative_descriptive": raw_compare,
        "cardiac_residual": cardiac,
        "task_timing": task_timing,
        "periods": {"n_probe_items": len(probe_int), "n_blocks": len(block_int), "n_responses": len(resp_times),
                    "n_transitions": len(trans_int), "func_events_file_kind": "events_corrected.tsv" if corr else "events.tsv",
                    "block_intervals": block_int, "probe_intervals": probe_int, "response_intervals": resp_int,
                    "response_times": resp_times, "transition_intervals": trans_int},
        "frame_labels": frame_labels, "hist_labels": hist_labels,
        "wall_seconds": time.time() - t0,
    }
    (outdir / "eeg_stage_metrics_private.json").write_text(json.dumps(metrics, indent=1, sort_keys=True) + "\n")
    # public-safe alias summary (pilots only; cohort aliases remain private)
    if alias.startswith("ds007216_pilot_"):
        pubdir = HERE / "pilot_results"; pubdir.mkdir(exist_ok=True)
        pub = {"alias": alias, "n_volumes": nvol, "tr_s": tr,
               "derivative": {"sfreq_hz": 250.0, "n_channels": 36, "channel_order_matches_raw": True,
                              "ref_header": set_ref, "ref_mean_abs_ratio_31eeg": ref_ratio,
                              "raw_to_deriv_pnts_exact_div20": bool(raw.n_times == raw_n // 20),
                              "fdt_size_matches": bool(fdt_ok), "finite": True},
               "sync": metrics["sync"], "marker_all_ok": marker_all_ok,
               "marker_compare_counts": {k: [v["raw_count"], v["deriv_count"], v.get("mapping_max_abs_diff_250_samples")] for k, v in marker_compare.items()},
               "resample": metrics["resample"], "channel_qc": metrics["channel_qc"],
               "neural_integrity": neural_integrity,
               "gradient_residual": {"derivative_1_15": grad_der15, "derivative_unfiltered": grad_der_raw},
               "cardiac_residual": cardiac,
               "task_timing": task_timing,
               "period_summary": {"n_blocks": len(block_int), "n_items": len(probe_int), "n_responses": len(resp_times),
                                  "n_transitions": len(trans_int),
                                  "frame_probe_n": int(sum(frame_labels["probe"])),
                                  "frame_response_n": int(sum(frame_labels["response"])),
                                  "frame_transition_n": int(sum(frame_labels["transition"])),
                                  "frame_fixation_only_n": int(sum(frame_labels["fixation_only"])),
                                  "hist_fixation_only_n": int(sum(hist_labels["fixation_only"]))},
               "raw_comparison_descriptive": raw_compare, "wall_seconds": time.time() - t0}
        (pubdir / f"EEG_STAGE_{alias}.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"alias": alias, "sync": metrics["sync"]["sync_gate_pass"], "marker": marker_all_ok,
                      "channel_good": required19_good, "grad_ratio": grad_der15, "qrs_ratio": cardiac["derivative_over_raw_template_ratio"],
                      "task_timing": task_timing["pass"], "fixation_only_frames": int(sum(frame_labels["fixation_only"])),
                      "wall": round(time.time() - t0, 1)}, indent=1, default=str))


if __name__ == "__main__":
    main()

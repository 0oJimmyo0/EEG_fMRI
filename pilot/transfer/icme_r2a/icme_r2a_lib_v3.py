#!/usr/bin/env python3
"""ICME-R2A public-safe helper library (v3 implementation repair) for MULTI-CLARID technical qualification.

Repairs vs frozen v1 (no threshold or methodology change):
- accept equivalent micro units Greek mu U+03BC / micro sign U+00B5 / ASCII u for uV/uS;
- parse BIDS physio TSV files with no header row (columns defined in sidecar JSON).
The original icme_r2a_lib.py and pre-access freeze receipt are preserved unchanged.

Official-source wrappers/pattern sources:
- MNE-Python 1.13.2:
  * read_raw_brainvision: https://mne.tools/1.13/generated/mne.io.read_raw_brainvision.html
  * Raw.resample: https://mne.tools/1.13/generated/mne.io.Raw.resample.html
  * find_ecg_events: https://mne.tools/1.13/generated/mne.preprocessing.find_ecg_events.html
  * filter_data: https://mne.tools/1.13/generated/mne.filter.filter_data.html
- nilearn 0.12.1 spm_hrf: https://nilearn.github.io/stable/modules/generated/nilearn.glm.first_level.spm_hrf.html
- nibabel 5.5.0 NIfTI header API: https://nipy.org/nibabel/reference/nibabel.nifti1.html
- BrainVision Core Data Format marker/header conventions: https://www.brainproducts.com/downloads/file-formats-for-research/
- BIDS EEG/fMRI sidecar conventions: https://bids-specification.readthedocs.io/

No network, model fitting, outcome access or raw artifact reprocessing in this
library. All functions accept synthetic or authorized in-memory arrays/files.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import csv
import gzip
import json
import math
import re
from pathlib import Path
import numpy as np
import scipy.signal as sps
import mne
mne.set_log_level("ERROR")
from mne.preprocessing import find_ecg_events

HERE = Path(__file__).resolve().parent


def load_config(path=None):
    return json.loads(Path(path or HERE / "ICME_R2A_FROZEN_CONFIG.json").read_text(encoding="utf-8"))


def max_possible_support_frames(n_vol, tr_s, edge_before=0, edge_after=0):
    return int(n_vol - edge_before - edge_after - math.ceil(16.0 / tr_s - 1e-12))


def expected_first_last_valid(n_vol, tr_s, edge_before=0, edge_after=0):
    last = int(n_vol - edge_after - 1)
    first = int(edge_before + math.ceil(16.0 / tr_s - 1e-12))
    return {"first_valid_trigger_index": first, "last_valid_trigger_index": last,
            "max_possible_count": max(0, last - first + 1)}


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------- events / triggers / alignment -------------------------
def parse_events_tsv(path):
    """Parse BIDS events.tsv preserving 1-based sample and selecting Scanner Scan Start rows."""
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f, delimiter="\t")
        missing = [c for c in ("onset", "duration", "sample", "trial_type", "value") if c not in (rd.fieldnames or [])]
        if missing:
            raise ValueError(f"events.tsv missing columns {missing}")
        for r in rd:
            rows.append(r)
    scans = [r for r in rows if str(r.get("trial_type", "")).strip() == "Scanner" and str(r.get("value", "")).strip() == "Scan Start"]
    onset = np.array([float(r["onset"]) for r in scans], dtype=float)
    sample = np.array([int(r["sample"]) for r in scans], dtype=np.int64)
    return {"rows_total": len(rows), "scanner_scan_start_count": len(scans), "onset": onset, "sample_1based": sample}


def validate_event_table_consistency(ev, fs_native, config):
    """Check BIDS events.tsv onset/sample agreement and strict trigger ordering."""
    sample = np.asarray(ev["sample_1based"], dtype=np.int64)
    onset = np.asarray(ev["onset"], dtype=float)
    errs = []
    if len(sample) == 0:
        errs.append("no_scanner_scan_start_events")
    if len(np.unique(sample)) != len(sample):
        errs.append("duplicate_event_sample")
    if len(sample) and not np.all(np.diff(sample) > 0):
        errs.append("non_increasing_event_sample")
    resid_ms = 0.0
    if len(sample):
        expected_onset = (sample - 1).astype(float) / float(fs_native)
        resid_ms = float(np.max(np.abs(onset - expected_onset)) * 1000.0)
        if resid_ms > 1.0:
            errs.append(f"onset_sample_residual_ms={resid_ms:.3f}")
    return {"ok": len(errs) == 0, "errors": errs, "n_events": int(len(sample)),
            "onset_sample_residual_ms_max": resid_ms}


def parse_vmrk_marker_file(path):
    """Parse BrainVision vmrk marker lines (New Segment excluded) into 1-based sample positions."""
    markers = []
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            m = re.match(r"^Mk(\d+)=(.*)$", line.strip())
            if not m:
                continue
            parts = m.group(2).split(",")
            if len(parts) < 4:
                continue
            typ = parts[0].strip()
            desc = parts[1].strip()
            try:
                pos = int(parts[2].strip())
            except Exception:
                continue
            if "new segment" in typ.lower() or "new segment" in desc.lower():
                continue
            markers.append({"marker_index": int(m.group(1)), "type": typ, "description": desc, "sample_1based": pos})
    return markers


def validate_trigger_series(trigger_samples_native, fs_native, tr_s, config):
    a = np.asarray(trigger_samples_native, dtype=np.int64)
    al = config["alignment"]
    res = config["contract"]["resampling"]
    errs = []
    if a.ndim != 1 or a.size < 2:
        return {"ok": False, "errors": ["trigger_series_too_short_or_not_1d"], "n_triggers": int(a.size)}
    if not np.all(np.isfinite(a)):
        errs.append("nonfinite_trigger_sample")
    if len(np.unique(a)) != len(a):
        errs.append("duplicate_triggers")
    if not np.all(np.diff(a) > 0):
        errs.append("non_increasing_triggers")
    diffs = np.diff(a)
    med = float(np.median(diffs))
    expected = float(tr_s) * float(fs_native)
    tr_med_ms = abs(med / fs_native - tr_s) * 1000.0
    jitter = int(np.max(np.abs(diffs - med))) if len(diffs) else 0
    if tr_med_ms > res["median_spacing_tolerance_ms"]:
        errs.append(f"median_spacing_error_ms={tr_med_ms:.4f}")
    if jitter > res["max_spacing_jitter_raw_samples"]:
        errs.append(f"jitter_raw_samples={jitter}>{res['max_spacing_jitter_raw_samples']}")
    t = a.astype(float) / float(fs_native)
    idx = np.arange(len(t), dtype=float)
    A = np.column_stack([np.ones_like(idx), idx])
    coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    resid = t - (coef[0] + coef[1] * idx)
    drift_ppm = (coef[1] - tr_s) / tr_s * 1e6
    max_resid_ms = float(np.max(np.abs(resid)) * 1000.0)
    cumulative_ms = abs(float((coef[1] - tr_s) * (len(t) - 1) * 1000.0))
    if max_resid_ms > res["max_nonlinear_timing_residual_ms"]:
        errs.append(f"nonlinear_timing_residual_ms={max_resid_ms:.3f}")
    if abs(drift_ppm) > res["max_abs_clock_drift_ppm"]:
        errs.append(f"clock_drift_ppm={drift_ppm:.3f}")
    if cumulative_ms > res["max_cumulative_clock_drift_ms"]:
        errs.append(f"cumulative_clock_drift_ms={cumulative_ms:.2f}")
    expected_count = int(al["expected_trigger_count_from_metadata"])
    if len(a) != expected_count:
        errs.append(f"trigger_count={len(a)}!=expected_{expected_count}")
    return {
        "ok": len(errs) == 0, "errors": errs, "n_triggers": int(len(a)),
        "median_spacing_raw_samples": med, "median_spacing_tr_error_ms": float(tr_med_ms),
        "jitter_max_raw_samples": int(jitter), "clock_drift_ppm": float(drift_ppm),
        "nonlinear_timing_residual_max_ms": max_resid_ms,
        "cumulative_clock_drift_ms": float(cumulative_ms),
    }


def map_native_to_target(trigger_samples_native, fs_native, fs_target):
    s = np.asarray(trigger_samples_native, dtype=np.int64)
    t_rel = s.astype(float) / float(fs_native)
    idx = np.rint(t_rel * float(fs_target)).astype(np.int64)
    resid_ms = float(np.max(np.abs(idx / float(fs_target) - t_rel)) * 1000.0) if len(s) else float("nan")
    diffs = np.diff(idx)
    med = float(np.median(diffs)) if len(diffs) else 0.0
    jitter = int(np.max(np.abs(diffs - med))) if len(diffs) else 0
    return {
        "trigger_times_s": t_rel, "target_samples": idx,
        "mapping_residual_ms_max": resid_ms,
        "unique_strictly_increasing": bool(len(np.unique(idx)) == len(idx) and np.all(diffs > 0)),
        "target_spacing_median_samples": med,
        "target_spacing_jitter_max_samples": jitter,
    }


def documented_dummy_policy(texts):
    """Return explicit dummy-volume documentation status from metadata texts."""
    joined = "\n".join(str(t) for t in texts if t is not None)
    patterns = [r"dumm(?:y|ies)", r"first\s+(?:five|5)\s+(?:volume|scan)s?\s+(?:were\s+)?(?:removed|discarded)",
                r"discard(?:ed)?\s+(?:the\s+)?(?:first\s+)?(?:five|5)\s+(?:volume|scan)"]
    hits = []
    for p in patterns:
        for m in re.finditer(p, joined, flags=re.IGNORECASE):
            hits.append(m.group(0)[:80])
    if not hits:
        return {"status": "DOCUMENTATION_SILENT", "hits": [], "explicit": False}
    joined_low = joined.lower()
    # Only treat as explicit policy when it states removed/discarded/leading/trailing policy, not merely the word dummy.
    if re.search(r"(removed|discarded|discard|leading|trailing|first\s+five|first\s+5)", joined_low):
        return {"status": "DOCUMENTED_DUMMY_POLICY_PRESENT_REQUIRES_MANUAL_RULE_MATCH", "hits": hits[:5], "explicit": True}
    return {"status": "AMBIGUOUS_MENTION_NO_POLICY", "hits": hits[:5], "explicit": False}


def resolve_alignment(trigger_samples_native, fs_native, tr_s, n_bold_volumes, config, dummy_doc=None, dummy_evidence=None):
    """Resolve predeclared alignment/dummy hypotheses; fail-closed on ambiguity."""
    tr = validate_trigger_series(trigger_samples_native, fs_native, tr_s, config)
    dummy_doc = dummy_doc or {"status": "DOCUMENTATION_SILENT", "explicit": False}
    dummy_evidence = dummy_evidence or {}
    if not tr["ok"]:
        return {"mapping_ok": False, "status": "FAIL_TRIGGER_VALIDATION", "validation": tr,
                "mapping": None, "hypothesis": None, "dummy_provenance_status": "BLOCKED_TRIGGER_VALIDATION"}
    ntrig = len(trigger_samples_native)
    nbold = int(n_bold_volumes)
    if nbold == ntrig:
        # H0 vs H3 count-degenerate; explicit dummy evidence can select H3; documentation silent -> H0 mapping but provenance BLOCKED.
        if dummy_doc.get("explicit") and ("first 5" in json.dumps(dummy_doc).lower() or "dummy" in json.dumps(dummy_doc).lower()):
            # Only if explicit evidence says bold dummies present & first5 discarded; otherwise do not invent discard.
            if dummy_evidence.get("bold_dummies_present_and_discard_first5") is True:
                hname = "H3_bold_dummies_present_equal_count_declared"
                discard_bold, d_lead, d_trail = 5, 5, 0
                dummy_status = "PASS_DOCUMENTED_H3"
            elif dummy_evidence.get("no_dummy_no_discard") is True:
                hname = "H0_equal_no_discard"
                discard_bold, d_lead, d_trail = 0, 0, 0
                dummy_status = "PASS_DOCUMENTED_H0"
            else:
                return {"mapping_ok": False, "status": "BLOCKED_DEGENERATE_DUMMY_COUNT_EQUAL",
                        "validation": tr, "mapping": None, "hypothesis": None,
                        "dummy_provenance_status": "BLOCKED_DEGENERATE_DUMMY_PROVENANCE"}
        else:
            hname = "H0_equal_no_discard"
            discard_bold, d_lead, d_trail = 0, 0, 0
            dummy_status = "BLOCKED_UNRESOLVED_DOCUMENTATION_SILENT"
    elif ntrig == nbold + 5:
        pos = dummy_evidence.get("dummy_position")
        if pos == "leading":
            hname = "H1_leading5_declared"; discard_bold, d_lead, d_trail = 0, 5, 0
            dummy_status = "PASS_DOCUMENTED_H1_LEADING5"
        elif pos == "trailing":
            hname = "H2_trailing5_declared"; discard_bold, d_lead, d_trail = 0, 0, 5
            dummy_status = "PASS_DOCUMENTED_H2_TRAILING5"
        else:
            return {"mapping_ok": False, "status": "FAIL_AMBIGUOUS_DUMMY_ALIGNMENT",
                    "validation": tr, "mapping": None, "hypothesis": None,
                    "dummy_provenance_status": "BLOCKED_AMBIGUOUS_H1_H2"}
    else:
        return {"mapping_ok": False, "status": "FAIL_OR_BLOCK_UNRESOLVED_ALIGNMENT_H4",
                "validation": tr, "mapping": None, "hypothesis": None,
                "dummy_provenance_status": "BLOCKED_UNRESOLVED_COUNT_MISMATCH",
                "n_bold": nbold, "n_triggers": ntrig}
    # compute mapping
    trig = np.asarray(trigger_samples_native, dtype=np.int64)
    trig_used = trig[d_lead: ntrig - d_trail if d_trail else ntrig]
    eff_bold = nbold - discard_bold
    if len(trig_used) != eff_bold:
        return {"mapping_ok": False, "status": "FAIL_HYPOTHESIS_ARITHMETIC", "validation": tr,
                "mapping": None, "hypothesis": hname,
                "dummy_provenance_status": "FAIL_HYPOTHESIS_ARITHMETIC"}
    vol_idx = np.arange(discard_bold, discard_bold + eff_bold, dtype=int)
    tgt = map_native_to_target(trig_used, fs_native, config["contract"]["target_sampling_hz"])
    res = config["contract"]["resampling"]
    errs = []
    if tgt["mapping_residual_ms_max"] > res["max_mapping_residual_ms"]:
        errs.append(f"mapping_residual_ms={tgt['mapping_residual_ms_max']:.3f}")
    if not tgt["unique_strictly_increasing"]:
        errs.append("target_samples_not_unique_increasing")
    if tgt["target_spacing_jitter_max_samples"] > res["max_spacing_jitter_target_samples"]:
        errs.append(f"target_jitter={tgt['target_spacing_jitter_max_samples']}")
    if abs(tgt["target_spacing_median_samples"] - res["expected_target_spacing_samples"]) > 0:
        errs.append(f"target_spacing_median={tgt['target_spacing_median_samples']}")
    if errs:
        return {"mapping_ok": False, "status": "FAIL_TARGET_MAPPING", "validation": tr,
                "mapping_errors": errs, "mapping": None, "hypothesis": hname,
                "dummy_provenance_status": dummy_status}
    return {
        "mapping_ok": True, "status": "PASS_COUNT_CONSISTENT_MAPPING" if "BLOCKED" not in dummy_status else "MAPPING_OK_DUMMY_PROVENANCE_BLOCKED",
        "validation": tr, "hypothesis": hname,
        "dummy_provenance_status": dummy_status,
        "mapping": {
            "saved_volume_indices": vol_idx.tolist(),
            "trigger_indices_in_input": list(range(d_lead, ntrig - d_trail if d_trail else ntrig)),
            "trigger_samples_native_used": trig_used,
            "trigger_times_s_used": tgt["trigger_times_s"],
            "target_samples": tgt["target_samples"],
            "mapping_residual_ms_max": tgt["mapping_residual_ms_max"],
            "target_spacing_median_samples": tgt["target_spacing_median_samples"],
            "target_spacing_jitter_max_samples": tgt["target_spacing_jitter_max_samples"],
            "effective_saved_volumes": int(eff_bold),
            "discard_bold_volumes": int(discard_bold),
            "discard_leading_triggers": int(d_lead),
            "discard_trailing_triggers": int(d_trail),
        }
    }


# ------------------------- channels / QC / resampling -------------------------
def clipping_stats_uv(row_uv, config):
    qc = config["eeg_quality"]["channel_qc"]
    x = np.asarray(row_uv, dtype=float)
    rail = float(qc["clipping_abs_rail_uv"])
    thr = float(qc["clipping_extreme_threshold_uv"])
    run_min = int(qc["clipping_repeat_run_min_samples"])
    finite = x[np.isfinite(x)]
    rail_count = int(np.sum(np.abs(finite) >= rail)) if finite.size else 0
    repeated_extreme = 0
    if finite.size >= run_min:
        absmax = float(np.max(np.abs(finite)))
        if absmax >= thr:
            # identify runs of identical samples at channel max/min absolute value
            target_val_mask = np.isclose(np.abs(x), absmax, rtol=0, atol=1e-9, equal_nan=False)
            # run lengths of consecutive True
            run = 0
            max_run = 0
            for v in target_val_mask:
                if v:
                    run += 1
                    max_run = max(max_run, run)
                else:
                    run = 0
            if max_run >= run_min:
                repeated_extreme = int(max_run)
    clipped = bool(rail_count > 0 or repeated_extreme >= run_min)
    return {"rail_sample_count": rail_count, "repeated_extreme_run_max": repeated_extreme,
            "clipped": clipped, "max_abs_uv": float(np.max(np.abs(finite))) if finite.size else float("nan")}


def channel_qc_uv(data_uv, names, required_names, config):
    """Full-record per-channel QC; data_uv in uV, names matching rows."""
    qc = config["eeg_quality"]["channel_qc"]
    names = list(names)
    required = list(required_names)
    data = np.asarray(data_uv, dtype=float)
    nonfinite = np.sum(~np.isfinite(data), axis=1)
    # std/rms computed on finite-safe arrays; if nonfinite present mark bad
    finite_data = np.where(np.isfinite(data), data, np.nan)
    std = np.nanstd(finite_data, axis=1)
    rms = np.sqrt(np.nanmean(finite_data ** 2, axis=1))
    non_scalp = set(config["contract"]["non_scalp_channels"])
    scalp_idx = [i for i, n in enumerate(names) if n not in non_scalp]
    scalp_rms = rms[scalp_idx]
    finite_rms = scalp_rms[np.isfinite(scalp_rms)]
    med = float(np.median(finite_rms)) if finite_rms.size else float("nan")
    iqr = float(np.percentile(finite_rms, 75) - np.percentile(finite_rms, 25)) if finite_rms.size else float("nan")
    thr = med + float(qc["outlier_rms_median_plus_k_iqr"]) * iqr
    clip = [clipping_stats_uv(data[i], config) for i in range(data.shape[0])]
    names_present = names
    missing_req = [r for r in required if r not in names_present]
    duplicate_names = sorted({n for n in names_present if names_present.count(n) > 1})
    bad = []
    for i, n in enumerate(names_present):
        b = (nonfinite[i] > 0) or (not np.isfinite(std[i])) or std[i] <= qc["flatline_std_uv_max"] or rms[i] > thr or clip[i]["clipped"]
        if b:
            bad.append({"name": n, "reason": "nonfinite" if nonfinite[i] > 0 else ("flatline" if (not np.isfinite(std[i]) or std[i] <= qc["flatline_std_uv_max"]) else ("rms_outlier" if rms[i] > thr else "clipping")), "rms_uv": float(rms[i]) if np.isfinite(rms[i]) else None, "std_uv": float(std[i]) if np.isfinite(std[i]) else None, **clip[i]})
    req_bad = [r for r in required if r in {b["name"] for b in bad}]
    req_indices = [names.index(r) for r in required if r in names]
    return {
        "n_channels_total": int(data.shape[0]),
        "n_scalp_channels": int(len(scalp_idx)),
        "required19_present_count": int(sum(1 for r in required if r in names_present)),
        "required19_missing": missing_req,
        "duplicate_channel_names": duplicate_names,
        "required19_all_present": len(missing_req) == 0,
        "required19_bad": req_bad,
        "required19_all_good": len(missing_req) == 0 and len(req_bad) == 0,
        "n_nonfinite_channels": int(np.sum(nonfinite > 0)),
        "n_flatline_channels": int(np.sum(std <= qc["flatline_std_uv_max"])),
        "n_clipped_channels": int(sum(1 for c in clip if c["clipped"])),
        "n_clipped_required19": int(sum(1 for i in req_indices if clip[i]["clipped"])),
        "clipped_sample_count_total": int(sum(c["rail_sample_count"] for c in clip)),
        "scalp_rms_median_uv": med, "scalp_rms_iqr_uv": iqr, "scalp_rms_threshold_uv": float(thr),
        "required19_rms_min_max_uv": ([float(np.nanmin(rms[req_indices])), float(np.nanmax(rms[req_indices]))] if req_indices else [None, None]),
        "required19_std_min_uv": (float(np.nanmin(std[req_indices])) if req_indices else None),
        "bad_channels": bad,
        "clipping_by_required19": {names_present[i]: clip[i] for i in req_indices},
    }


def read_channels_tsv(path, config):
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f, delimiter="\t")
        for r in rd:
            rows.append(r)
    names = [r["name"] for r in rows]
    units = [r["units"] for r in rows]
    fs = [float(r["sampling_frequency"]) for r in rows]
    req = config["contract"]["required19_order"]
    def norm_unit(u):
        s = str(u).strip()
        if s in ("uV", "µV", "μV"):
            return "uV"
        if s in ("uS", "µS", "μS"):
            return "uS"
        return s
    unit_ok = True
    unit_issues = []
    for r in rows:
        n = r["name"]
        u = r["units"]
        nu = norm_unit(u)
        if n == "GSR_MR_100":
            if nu != "uS":
                unit_ok = False; unit_issues.append((n, u, "uS/µS/μS"))
        else:
            if nu != "uV":
                unit_ok = False; unit_issues.append((n, u, "uV/µV/μV"))
    return {
        "n_rows": len(rows), "names": names, "units": units, "sampling_frequencies": fs,
        "all_sfreq_500": bool(all(abs(x - 500.0) < 1e-9 for x in fs)),
        "unique_names": len(set(names)) == len(names),
        "required19_present_exact": all(r in names for r in req) and len([n for n in names if n in req]) == 19,
        "required19_order_in_tsv": [n for n in names if n in req],
        "units_ok": unit_ok, "unit_issues": unit_issues,
        "n_scalp": sum(1 for n in names if n not in set(config["contract"]["non_scalp_channels"])),
    }


def make_raw_array_uv(data_uv, ch_names, fs, ch_types=None):
    arr = np.asarray(data_uv, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if ch_types is None:
        ch_types = ["eeg"] * len(ch_names)
    info = mne.create_info(list(ch_names), float(fs), ch_types=list(ch_types), verbose="error")
    return mne.io.RawArray(arr * 1e-6, info, verbose="error")


def resample_raw_official(raw, target_fs=200.0):
    out = raw.copy().resample(
        float(target_fs), npad="auto", window="auto", pad="auto", method="fft", n_jobs=1, verbose="error"
    )
    return out, {"n_in": int(raw.n_times), "n_out": int(out.n_times),
                 "sfreq_in": float(raw.info["sfreq"]), "sfreq_out": float(out.info["sfreq"])}


# ------------------------- window construction -------------------------
def extract_centered_window(data_uv_19, target_sample, fs=200.0, config=None):
    """Exact historical P6 window: [t-3200,t) retained, mean over inclusive [t-3200,t] 3201 samples."""
    data = np.asarray(data_uv_19, dtype=float)
    if data.ndim != 2 or data.shape[0] != 19:
        raise ValueError("expected 19 x n samples")
    t = int(target_sample)
    fs = float(fs)
    win = int(round(config["contract"]["window_construction"]["duration_seconds"] * fs)) if config else 3200
    if t - win < 0 or t >= data.shape[1]:
        raise ValueError("target outside recording for 16s window")
    extended = data[:, t - win:t + 1]  # 3201 samples inclusive right endpoint
    if extended.shape[1] != win + 1:
        raise ValueError("extended window shape mismatch")
    mean = extended.mean(axis=1, keepdims=True)
    retained = data[:, t - win:t] - mean
    bins = [retained[:, 0:800].copy(), retained[:, 800:1600].copy(),
            retained[:, 1600:2400].copy(), retained[:, 2400:3200].copy()]
    return retained, bins, {"extended_shape": list(extended.shape), "retained_shape": list(retained.shape),
                            "bin_shapes": [list(b.shape) for b in bins],
                            "extended_mean_abs_max_after_centering_of_extended": float(np.max(np.abs(extended - mean))) if False else None}


def window_construction_check(data_uv_19, target_samples, fs=200.0, config=None):
    ok = True; details = []
    count = 0
    for t in np.asarray(target_samples, dtype=int):
        t = int(t)
        if t - 3200 < 0 or t >= data_uv_19.shape[1]:
            continue
        ret, bins, meta = extract_centered_window(data_uv_19, t, fs, config)
        count += 1
        if ret.shape != (19, 3200) or any(b.shape != (19, 800) for b in bins) or not np.isfinite(ret).all():
            ok = False; details.append(t)
    return {"checked_frames": int(count), "shape_and_finite_ok": bool(ok and count > 0), "fail_frames": details[:5]}


# ------------------------- contamination / support -------------------------
def bad_interval_and_support(eeg_uv_19, fs, trigger_samples_target, n_vol, config, channel_qc_good=True):
    """Adapt P7-A2-P official nilearn SPM-HRF contamination propagation; no AAS edges."""
    from nilearn.glm.first_level import spm_hrf
    bp = config["eeg_quality"]["bad_interval"]
    tr = float(config["contract"]["tr_seconds"])
    frame_samples = int(round(tr * float(fs)))
    win_samples = int(round(16.0 * float(fs)))
    filt = mne.filter.filter_data(
        np.asarray(eeg_uv_19, dtype=float), float(fs), float(bp["l_freq"]), float(bp["h_freq"]),
        None, "10s", 0.5, 0.5, 1, "fir", None, copy=True,
        phase="zero", fir_window="hann", fir_design="firwin2", verbose="error"
    )
    sample_rms = np.sqrt(np.mean(filt ** 2, axis=0))
    n_vol = int(n_vol)
    frame_amp = np.full(n_vol, np.nan)
    frame_defined = np.zeros(n_vol, dtype=bool)
    trig = np.asarray(trigger_samples_target, dtype=np.int64)
    for k in range(n_vol):
        if k >= len(trig):
            break
        st = int(trig[k]); en = st + frame_samples
        if st >= 0 and en <= sample_rms.shape[0]:
            frame_amp[k] = float(np.mean(sample_rms[st:en])); frame_defined[k] = True
    vals = frame_amp[frame_defined]
    if vals.size == 0:
        return {"n_frames": n_vol, "defined_frames": 0, "error": "no_defined_frames",
                "valid_frames_total": 0, "longest_contiguous_valid_frames": 0,
                "longest_span_inclusive": None, "b720_support_pass": False, "b360_support_pass": False}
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
        st = int(trig[j]); en = st + frame_samples
        if st >= 0 and en <= sample_rms.shape[0]:
            contam_intervals.append((st, en))
    valid = np.zeros(n_vol, dtype=bool)
    valid_reasons = []
    for k in range(n_vol):
        idx_k = int(trig[k])
        start_idx = idx_k - win_samples
        reasons = []
        if not channel_qc_good:
            reasons.append("channel_qc_fail")
        if start_idx < 0 or (idx_k + frame_samples) > sample_rms.shape[0]:
            reasons.append("outside_recording_or_insufficient_16s_history")
        if contam_intervals and any(not (idx_k <= a or start_idx >= b) for a, b in contam_intervals):
            reasons.append("contaminated_overlap_in_16s_window")
        if bool(contaminated[k]):
            reasons.append("target_frame_contaminated")
        valid[k] = len(reasons) == 0
        valid_reasons.append(reasons)
    longest = 0; cur = 0; best = None; cur_start = None
    for k, v in enumerate(valid):
        if v:
            if cur == 0:
                cur_start = k
            cur += 1
            if cur > longest:
                longest = cur; best = [int(cur_start), int(k)]
        else:
            cur = 0
    b720_thr = config["contract"]["support"]["B720"]["support_requirement_contiguous_frames"]
    b360_thr = config["contract"]["support"]["B360"]["support_requirement_contiguous_frames"]
    req_both = config["contract"]["support"]["require_both_longest_contiguous_and_total_valid_ge_requirement"]
    b720 = bool((longest >= b720_thr) and (valid.sum() >= b720_thr) if req_both else (longest >= b720_thr))
    b360 = bool((longest >= b360_thr) and (valid.sum() >= b360_thr) if req_both else (longest >= b360_thr))
    return {
        "n_frames": n_vol, "frame_samples": frame_samples, "win_samples": win_samples,
        "n_defined_frames": int(frame_defined.sum()), "frame_rms_threshold_uv": float(thr),
        "frame_rms_median_uv": med, "frame_rms_iqr_uv": iqr,
        "direct_outlier_frame_count": int(direct.sum()),
        "hrf_convolved_positive_frame_count": int((conv > 0).sum()),
        "contaminated_frame_count": int(contaminated.sum()),
        "valid_frames_total": int(valid.sum()),
        "longest_contiguous_valid_frames": int(longest),
        "longest_span_inclusive": best,
        "valid_mask_private": valid.tolist(),
        "contaminated_mask_private": contaminated.tolist(),
        "b720_requirement_frames": int(b720_thr), "b360_requirement_frames": int(b360_thr),
        "b720_support_pass": b720, "b360_support_pass": b360,
        "first_possible_valid_index": int(expected_first_last_valid(n_vol, tr)["first_valid_trigger_index"]),
        "last_possible_valid_index": int(expected_first_last_valid(n_vol, tr)["last_valid_trigger_index"]),
        "max_possible_support_frames": int(max_possible_support_frames(n_vol, tr)),
    }


# ------------------------- artifact diagnostics (descriptive only) -------------------------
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
    kept = []; dropped = []
    for cl in clusters:
        if len(cl) == 1:
            kept.append(cl[0])
        else:
            vals = [abs(filtered_ecg[min(max(c, 0), len(filtered_ecg) - 1)]) for c in cl]
            best = cl[int(np.argmax(vals))]
            kept.append(best)
            dropped.extend([c for c in cl if c != best])
    return np.array(sorted(kept), dtype=np.int64), dropped


def qrs_diagnostics(raw_native, config):
    qp = config["eeg_quality"]["artifact_diagnostics_descriptive_only"]["ecg_qrs"]
    ch_name = "ECG"
    if ch_name not in raw_native.ch_names:
        return {"status": "DIAGNOSTIC_UNAVAILABLE", "reason": "ECG channel absent", "ok_diagnostic": False}
    events, ch_idx, avg_pulse = find_ecg_events(
        raw_native, event_id=999, ch_name=ch_name, tstart=0.0,
        l_freq=5.0, h_freq=35.0, qrs_threshold="auto", filter_length="10s",
        return_ecg=False, reject_by_annotation=False, verbose="error"
    )
    detected = events[:, 0].astype(np.int64) if len(events) else np.array([], dtype=np.int64)
    fs = float(raw_native.info["sfreq"])
    ecg_raw = raw_native.get_data(picks=[ch_name])[0].astype(float)
    try:
        ecg_f = mne.filter.filter_data(
            ecg_raw, fs, 5.0, 35.0, None, "10s", 0.5, 0.5, 1, "fir", None, copy=False,
            phase="zero-double", fir_window="hann", fir_design="firwin2", verbose="error"
        )
        kept, dropped = dedup_refractory_events(detected, ecg_f, fs, qp["refractory_dedup_s"])
    except Exception:
        kept, dropped = detected.copy(), []
    rr = np.diff(kept) / fs if len(kept) > 1 else np.array([])
    duration_min = raw_native.n_times / fs / 60.0
    retained_bpm = float(len(kept) / duration_min) if duration_min > 0 else 0.0
    ok = bool(len(kept) >= int(qp["min_events"]) and qp["average_pulse_bpm_range"][0] <= retained_bpm <= qp["average_pulse_bpm_range"][1])
    return {
        "status": "DIAGNOSTIC_USABLE" if ok else "DIAGNOSTIC_WARNING_OR_UNAVAILABLE",
        "ok_diagnostic": ok,
        "detected_events": int(len(detected)), "retained_events": int(len(kept)),
        "dropped_refractory_events": int(len(dropped)),
        "retained_samples": kept.tolist(),
        "rr_s_min_median_max": [float(rr.min()), float(np.median(rr)), float(rr.max())] if len(rr) else None,
        "average_pulse_bpm_official_detected": float(avg_pulse),
        "retained_pulse_bpm": retained_bpm,
        "ecg_channel_index": int(ch_idx) if ch_idx is not None else None,
        "average_pulse_range_bpm": qp["average_pulse_bpm_range"],
    }


def evoked_template_rms(data_uv, qrs_times, fs, tmin=-0.4, tmax=0.6, baseline=(-0.4, -0.3)):
    arr = np.asarray(data_uv, dtype=float)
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


def cardiac_diagnostics(data200_19_uv, cwl200_uv, ecg200_uv, qrs_samples_native, fs_native, fs200, config):
    qrs_times = np.asarray(qrs_samples_native, dtype=float) / float(fs_native)
    cd = config["eeg_quality"]["artifact_diagnostics_descriptive_only"]["cardiac_template"]
    rec_rms = float(np.sqrt(np.mean(np.asarray(data200_19_uv, dtype=float) ** 2)))
    tmpl, nepo = evoked_template_rms(data200_19_uv, qrs_times, fs200, cd["epoch_s"][0], cd["epoch_s"][1], cd["baseline_s"])
    out = {
        "epochs_used": int(nepo),
        "eeg19_record_rms_uv": rec_rms,
        "eeg19_cardiac_template_rms_uv": tmpl,
        "eeg19_cardiac_template_ratio_to_record_rms": (tmpl / rec_rms) if (tmpl is not None and rec_rms > 0) else None,
        "cwl": {},
        "cwl_to_ecg_abs_corr_median": None,
    }
    if cwl200_uv is not None and cwl200_uv.shape[0] > 0:
        corrs = []
        ecg = np.asarray(ecg200_uv, dtype=float).ravel()
        cwl_names = ["CWL1", "CWL2", "CWL3", "CWL4"]
        for i in range(min(4, cwl200_uv.shape[0])):
            x = np.asarray(cwl200_uv[i], dtype=float)
            t_c, n_c = evoked_template_rms(cwl200_uv[i:i + 1], qrs_times, fs200, cd["epoch_s"][0], cd["epoch_s"][1], cd["baseline_s"])
            rr = float(np.sqrt(np.mean(x ** 2)))
            if np.std(x) > 0 and np.std(ecg) > 0:
                c = float(abs(np.corrcoef(x, ecg)[0, 1]))
                corrs.append(c)
            else:
                c = None
            out["cwl"][cwl_names[i]] = {"record_rms_uv": rr, "cardiac_template_rms_uv": t_c,
                                         "cardiac_template_ratio_to_record_rms": (t_c / rr) if (t_c is not None and rr > 0) else None,
                                         "abs_corr_with_ecg": c}
        if corrs:
            out["cwl_to_ecg_abs_corr_median"] = float(np.median(corrs))
    return out


def gradient_harmonic_diagnostic(data200_19_uv, cwl200_uv, fs200, config):
    gd = config["eeg_quality"]["artifact_diagnostics_descriptive_only"]["gradient_harmonic"]
    nperseg = int(gd["welch_nperseg"]); noverlap = int(gd["welch_noverlap"])
    def calc(arr):
        f, p = sps.welch(np.asarray(arr, dtype=float), fs=float(fs200), nperseg=min(nperseg, arr.shape[1]),
                         noverlap=min(noverlap, arr.shape[1] // 2), axis=-1)
        # guard short arrays
        ratio_bins = f / float(gd["hr_hz"])
        harm = (np.abs(ratio_bins - np.rint(ratio_bins)) < 1e-6) & (f >= float(gd["hr_hz"])) & (f <= 99.5)
        nonharm = (~harm) & (f >= float(gd["hr_hz"])) & (f <= 99.5)
        if not harm.any() or not nonharm.any():
            return None, None
        hp = np.mean(p[:, harm], axis=1)
        bg = np.median(p[:, nonharm], axis=1)
        out = []
        for a, b in zip(hp, bg):
            out.append(float(a / b) if b > 0 else float("nan"))
        out = np.array(out, dtype=float)
        ok = out[np.isfinite(out)]
        if ok.size == 0:
            return None, None
        return float(np.median(ok)), [float(np.min(ok)), float(np.max(ok))]
    med19, rng19 = calc(data200_19_uv)
    res = {"eeg19_median_harmonic_to_background_ratio": med19, "eeg19_range": rng19}
    if cwl200_uv is not None and cwl200_uv.shape[0] > 0:
        mc, rc = calc(cwl200_uv)
        res["cwl_median_harmonic_to_background_ratio"] = mc
        res["cwl_range"] = rc
    res["limits"] = "descriptive only; author-preprocessed release, no raw/pre-correction reference or neural truth; cannot verify neural preservation or isolate gradient from neural/physiological signal; not used for pass/fail or timing offset"
    return res


def parse_physio(physio_path, physio_json_path, config):
    """Parse BIDS physio TSV gz with fail-closed structural diagnostics.

    BIDS physio TSV may be headerless (columns in sidecar JSON). This parser
    also detects structural inconsistencies without silently repairing them:
    nonnumeric/header rows embedded mid-file, multiple time-reset segments,
    duplicate segments, and sidecar sampling-frequency mismatch.
    """
    meta = json.loads(Path(physio_json_path).read_text(encoding="utf-8"))
    cols = meta.get("Columns")
    fs_exp = float(meta.get("SamplingFrequency", 0.0))
    with gzip.open(physio_path, "rt", encoding="utf-8", errors="replace") as f:
        lines = [ln.rstrip("\n\r") for ln in f if ln.strip() != ""]
    if not lines:
        return {"present": True, "parse_ok": False, "reason": "empty"}
    nonnumeric = []
    segments = []
    cur = []
    for i, ln in enumerate(lines):
        parts = ln.split("\t")
        try:
            vals = [float(x) for x in parts]
            cur.append(vals)
        except Exception:
            nonnumeric.append({"line_index_zero_based": i, "fields": len(parts), "preview": ln[:80]})
            if cur:
                segments.append(cur); cur = []
    if cur:
        segments.append(cur)
    seg_summaries = []
    for seg in segments:
        arr = np.array(seg, dtype=float)
        t = arr[:, 0] if arr.ndim == 2 and arr.shape[1] > 0 else np.array([])
        dt = np.diff(t) if len(t) > 1 else np.array([])
        # split subsegments by negative time resets
        reset_idx = np.where(dt < 0)[0] if len(dt) else np.array([], dtype=int)
        med_dt = float(np.median(dt)) if len(dt) else None
        seg_summaries.append({
            "n_rows": int(arr.shape[0]), "n_columns": int(arr.shape[1]) if arr.ndim == 2 else None,
            "all_finite": bool(np.isfinite(arr).all()) if arr.size else False,
            "time_min_s": float(np.min(t)) if len(t) else None,
            "time_max_s": float(np.max(t)) if len(t) else None,
            "median_dt_s": med_dt,
            "implied_sampling_hz": (1.0 / med_dt) if (med_dt and med_dt > 0) else None,
            "time_reset_count": int(len(reset_idx)),
        })
    issues = []
    if nonnumeric:
        issues.append("nonnumeric_or_embedded_header_rows")
    if len(segments) > 1:
        issues.append("multiple_segments_separated_by_nonnumeric_rows")
    if any(sg["time_reset_count"] > 0 for sg in seg_summaries):
        issues.append("time_resets_within_numeric_segment")
    if any(sg["implied_sampling_hz"] is not None and fs_exp > 0 and abs(sg["implied_sampling_hz"] - fs_exp) / fs_exp > 0.01 for sg in seg_summaries):
        issues.append("sidecar_sampling_frequency_mismatch")
    if any(sg["n_columns"] != (len(cols) if cols is not None else -1) for sg in seg_summaries):
        issues.append("column_count_mismatch_vs_sidecar")
    if any(not sg["all_finite"] for sg in seg_summaries):
        issues.append("nonfinite_values")
    # exact duplicate segment detection (data only, ignore header)
    dup_seg = False
    if len(segments) >= 2:
        arrs = [np.array(x, dtype=float) for x in segments]
        for i in range(len(arrs)):
            for j in range(i + 1, len(arrs)):
                if arrs[i].shape == arrs[j].shape and np.array_equal(arrs[i], arrs[j]):
                    dup_seg = True
    if dup_seg:
        issues.append("duplicate_numeric_segment")
    parse_ok = (len(issues) == 0 and len(segments) == 1)
    return {"present": True, "parse_ok": bool(parse_ok), "issues": issues,
            "reason": ";".join(issues) if issues else None,
            "n_nonnumeric_rows": len(nonnumeric), "n_numeric_segments": len(segments),
            "segment_summaries": seg_summaries,
            "duplicate_numeric_segment": bool(dup_seg),
            "header_rows_preview": [r["preview"] for r in nonnumeric[:3]],
            "sampling_frequency_sidecar": fs_exp,
            "columns_sidecar": cols,
            "columns_match_sidecar": bool(cols is not None and all(sg["n_columns"] == len(list(cols)) for sg in seg_summaries)),
            "total_numeric_rows": int(sum(sg["n_rows"] for sg in seg_summaries)),
            "all_numeric_finite": bool(all(sg["all_finite"] for sg in seg_summaries)),
            "note": "BIDS physiological file parsed for descriptive diagnostics only; structural inconsistencies are reported fail-closed, not silently repaired; no timing offset optimization"}


# ------------------------- fMRI/anatomical headers -------------------------
def header_only_nifti(path):
    import nibabel as nib
    img = nib.load(str(path))
    sh = tuple(int(x) for x in img.header.get_data_shape())
    zo = tuple(float(x) for x in img.header.get_zooms())
    aff = np.asarray(img.affine, dtype=float)
    det = float(np.linalg.det(aff[:3, :3])) if aff.shape == (4, 4) else None
    qf = img.header["qform_code"]
    sf = img.header["sform_code"]
    codes = int(qf.item()) if hasattr(qf, "item") else int(qf)
    sform = int(sf.item()) if hasattr(sf, "item") else int(sf)
    return {
        "shape": list(sh), "zooms": list(zo),
        "orientation_axcodes": list(nib.aff2axcodes(aff)),
        "affine_determinant": det,
        "qform_code": codes, "sform_code": sform,
        "header_only": True, "data_array_not_loaded": True,
    }


def fmri_header_checks(bold_path, bold_json_path, t1w_path, pdw_path, expected_n_vol, config):
    meta = json.loads(Path(bold_json_path).read_text(encoding="utf-8"))
    b = header_only_nifti(bold_path)
    t1 = header_only_nifti(t1w_path) if t1w_path and Path(t1w_path).exists() else None
    pd = header_only_nifti(pdw_path) if pdw_path and Path(pdw_path).exists() else None
    tr = meta.get("RepetitionTime")
    st = meta.get("SliceTiming")
    n_slices = int(b["shape"][2]) if len(b["shape"]) >= 3 else None
    n_vol = int(b["shape"][-1]) if len(b["shape"]) >= 4 else None
    st_ok = bool(isinstance(st, list) and len(st) == n_slices and all(isinstance(x, (int, float)) and math.isfinite(x) for x in st)
                 and all(0 <= x < float(tr) for x in st) and st == sorted(st))
    checks = {
        "bold_shape": b["shape"], "bold_zooms": b["zooms"], "bold_orientation_axcodes": b["orientation_axcodes"],
        "bold_affine_determinant": b["affine_determinant"], "bold_qform_code": b["qform_code"], "bold_sform_code": b["sform_code"],
        "tr_sidecar_s": tr, "expected_tr_s": config["fmri_headers"]["expected_sidecar_tr_s"],
        "tr_matches_expected": bool(tr is not None and abs(float(tr) - config["fmri_headers"]["expected_sidecar_tr_s"]) < 1e-9),
        "volume_count_header": n_vol, "expected_volume_count": int(expected_n_vol),
        "volume_count_matches_expected": bool(n_vol == int(expected_n_vol)),
        "slice_count": n_slices, "slice_timing_count": len(st) if isinstance(st, list) else None,
        "slice_timing_present_and_valid": st_ok,
        "slice_timing_s_note": "SliceTiming present per subject JSON; no slice-time correction executed",
        "phase_encoding_direction": meta.get("PhaseEncodingDirection"),
        "effective_echo_spacing_s": meta.get("EffectiveEchoSpacing"),
        "total_readout_time_s": meta.get("EstimatedTotalReadoutTime"),
        "manufacturer_model": meta.get("ManufacturersModelName"),
        "estimated_acquisition_duration_s": meta.get("EstimatedAcquisitionDuration"),
        "t1w_header": t1, "pdw_header": pd,
        "t1w_present": bool(t1 is not None), "pdw_present": bool(pd is not None),
        "anatomical_headers_ok": bool(t1 is not None and len(t1["shape"]) == 3 and pd is not None and len(pd["shape"]) == 3),
        "fieldmap_available": False,
        "fieldmap_note": "no fmap/fieldmap entries in pinned snapshot tree (0/670 objects); no BIDS fieldmap files downloaded or available",
        "no_fmriprep_or_difumo_derivatives_in_snapshot": True,
        "header_only_no_signal_analysis": True,
    }
    return checks

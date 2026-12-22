#!/usr/bin/env python3
"""ICME-R2A independent verification.

Independently recomputes acquisition integrity, event/vmrk/alignment mapping,
500->200 Hz resampling, channel eligibility/QC, historical window construction,
contamination/support arithmetic, B360/B720 eligibility, header checks,
descriptive artifact diagnostics and technical gate decisions from the frozen
config, public artifacts and private allowlisted raw files.

Does NOT import icme_r2a_lib*. Reads --private-root only to verify allowlisted
files/recompute QC; reads no non-allowlisted files/outcomes. Writes
ICME_R2A_INDEPENDENT_VERIFICATION_RECEIPT.json (public-safe aggregate only).
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import resource
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import mne
mne.set_log_level("ERROR")
import nibabel as nib
import scipy.signal as sps
from nilearn.glm.first_level import spm_hrf
from mne.preprocessing import find_ecg_events

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
START_WALL = time.time(); START_CPU = time.process_time()
CHECKS = []; FAILURES = []


def check(name, cond, detail="", category="general"):
    ok = bool(cond)
    CHECKS.append({"name": name, "passed": ok, "detail": str(detail)[:900], "category": category})
    if not ok:
        FAILURES.append({"name": name, "detail": str(detail)[:900], "category": category})
    return ok


def sha_text(p):
    return hashlib.sha256(p.read_text(encoding="utf-8", errors="replace").encode("utf-8")).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def close(a, b, tol=1e-8):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-root", required=True)
    args = ap.parse_args()
    priv = Path(args.private_root).resolve()
    raw_root = priv / "raw"
    cfg = json.loads((HERE / "ICME_R2A_FROZEN_CONFIG.json").read_text())
    pre = json.loads((HERE / "ICME_R2A_PREACCESS_RECEIPT.json").read_text())
    acq = json.loads((HERE / "ICME_R2A_ACQUISITION_RECEIPT.json").read_text())
    qres = json.loads((HERE / "ICME_R2A_QUALIFICATION_RESULTS.json").read_text())
    syn = json.loads((HERE / "ICME_R2A_SYNTHETIC_TEST_REPORT.json").read_text())
    rep = json.loads((HERE / "ICME_R2A_REPAIR_REGRESSION_REPORT.json").read_text())
    allow = json.loads((priv / "receipts" / "private_allowlist.json").read_text())
    REQ19 = cfg["contract"]["required19_order"]
    NONSCALP = set(cfg["contract"]["non_scalp_channels"])

    # ------------------------- deliverables/content -------------------------
    req_files = [
        "ICME_R2A_FROZEN_CONFIG.json", "ICME_R2A_PREACCESS_RECEIPT.json",
        "icme_r2a_acquire.py", "ICME_R2A_ACQUISITION_RECEIPT.json",
        "icme_r2a_lib.py", "icme_r2a_lib_v2.py", "icme_r2a_lib_v3.py",
        "icme_r2a_qualify.py", "icme_r2a_synthetic_tests.py", "ICME_R2A_SYNTHETIC_TEST_REPORT.json",
        "icme_r2a_repair_regression_tests.py", "ICME_R2A_REPAIR_REGRESSION_REPORT.json",
        "ICME_R2A_TECHNICAL_QC_TABLE.csv", "ICME_R2A_SUPPORT_ELIGIBILITY.csv",
        "ICME_R2A_FMRI_PREREQUISITES.md", "ICME_R2A_RESOURCE_LEDGER.md",
        "ICME_R2A_TECHNICAL_STATUS.md", "ICME_R2A_REPAIR_RECORD.md",
        "ICME_R2A_REVIEWER_CHECKLIST_UPDATE.md", "ICME_R2A_QUALIFICATION_RESULTS.json",
        "icme_r2a_independent_verify.py",
    ]
    for f in req_files:
        p = HERE / f
        check("deliverable_exists_nonempty::" + f, p.is_file() and p.stat().st_size > 0,
              f"bytes={p.stat().st_size if p.is_file() else 'missing'}", "deliverable")
    check("synthetic_report_passed_43", syn.get("passed") is True and syn.get("checks_total") == 43 and syn.get("failures_total") == 0,
          f"{syn.get('checks_total')}/{syn.get('failures_total')}", "deliverable")
    check("repair_regression_report_passed_12", rep.get("passed") is True and rep.get("checks_total") == 12 and rep.get("failures_total") == 0,
          f"{rep.get('checks_total')}/{rep.get('failures_total')}", "deliverable")
    check("preaccess_freeze_passed_and_hash",
          pre.get("preaccess_freeze_passed") is True
          and pre["freeze_hashes"]["ICME_R2A_FROZEN_CONFIG.json"] == sha_file(HERE / "ICME_R2A_FROZEN_CONFIG.json")
          and pre["freeze_hashes"]["icme_r2a_lib.py"] == sha_file(HERE / "icme_r2a_lib.py")
          and pre["freeze_hashes"]["icme_r2a_synthetic_tests.py"] == sha_file(HERE / "icme_r2a_synthetic_tests.py")
          and pre["synthetic_tests"]["report_sha256"] == sha_file(HERE / "ICME_R2A_SYNTHETIC_TEST_REPORT.json"),
          "frozen preaccess artifacts preserved", "freeze")
    check("acquisition_receipt_hash_bindings",
          acq.get("verification_passed") is True
          and acq.get("frozen_config_sha256") == sha_file(HERE / "ICME_R2A_FROZEN_CONFIG.json")
          and acq.get("preaccess_receipt_sha256") == sha_file(HERE / "ICME_R2A_PREACCESS_RECEIPT.json"),
          acq.get("status"), "freeze")
    # content phrases
    status_md = (HERE / "ICME_R2A_TECHNICAL_STATUS.md").read_text(encoding="utf-8")
    fmri_md = (HERE / "ICME_R2A_FMRI_PREREQUISITES.md").read_text(encoding="utf-8")
    res_md = (HERE / "ICME_R2A_RESOURCE_LEDGER.md").read_text(encoding="utf-8")
    rep_md = (HERE / "ICME_R2A_REPAIR_RECORD.md").read_text(encoding="utf-8")
    rev_md = (HERE / "ICME_R2A_REVIEWER_CHECKLIST_UPDATE.md").read_text(encoding="utf-8")
    for phrase in ["TECHNICAL_NO_GO", "TECHNICAL_BLOCKED", "support_B720", "support_B360", "BLOCKED_UNRESOLVED_DOCUMENTATION_SILENT",
                   "BLOCKED_UNRESOLVED_REFERENCE", "292", "159", "not establish cohort-wide eligibility", "STOP after ICME-R2A"]:
        check("status_md_contains::" + phrase, phrase in status_md, "", "deliverable")
    for phrase in ["header-only", "0 / 670", "fmap", "SliceTiming", "T1w", "PDw", "physio", "not qualified/executed", "no BOLD signal analysis"]:
        check("fmri_md_contains::" + phrase, phrase in fmri_md, "", "deliverable")
    for phrase in ["387,783,761", "388,804,121", "2,000,000,000", "12 CPU-hours", "failed", "0 GPU", "new checkpoints"]:
        check("resource_md_contains::" + phrase, phrase in res_md, "", "deliverable")
    for phrase in ["No threshold", "unchanged", "attempt 1", "attempt 2", "attempt 3", "12 checks, 0 failures"]:
        check("repair_md_contains::" + phrase, phrase in rep_md, "", "deliverable")
    for phrase in ["technical-pilot exposed", "TECHNICAL_BLOCKED", "TECHNICAL_NO_GO", "REVIEWER_CHECKLIST.md"]:
        check("reviewer_update_contains::" + phrase, phrase in rev_md, "", "deliverable")

    # ------------------------- frozen / acquisition integrity -------------------------
    files = allow["files"]
    check("allowlist_count_bytes_frozen",
          len(files) == 60 and sum(int(f["size"]) for f in files) == 387783761
          and all(tuple(sorted(f.keys())) for f in files),
          f"{len(files)} files {sum(int(f['size']) for f in files)} B", "integrity")
    check("allowlist_no_learning_or_other",
          all("task-learning" not in f["path"] for f in files)
          and all(f["pilot"] in ("root_metadata", "pilot_A", "pilot_B", "pilot_C") for f in files)
          and len({f["pilot"] for f in files}) == 4,
          "", "integrity")
    int_fail = []
    actual_set = set()
    for f in files:
        p = raw_root / f["path"]
        if not p.is_file():
            int_fail.append((f["pilot"], "missing")); continue
        actual_set.add(f["path"])
        if p.stat().st_size != int(f["size"]):
            int_fail.append((f["pilot"], "size"))
        if sha_file(p) != f["sha256"]:
            int_fail.append((f["pilot"], "sha256"))
        md5 = md5_file(p)
        if f.get("s3_etag") and len(f["s3_etag"]) == 32 and md5 != f["s3_etag"]:
            int_fail.append((f["pilot"], "md5"))
    extra = sorted({str(p.relative_to(raw_root)) for p in raw_root.rglob("*") if p.is_file()} - {f["path"] for f in files})
    check("acquisition_integrity_recomputed_all_60", not int_fail and not extra, str(int_fail[:5] + [("extra", e) for e in extra[:3]]), "integrity")
    actual_total = sum((raw_root / f["path"]).stat().st_size for f in files if (raw_root / f["path"]).exists())
    check("acquisition_receipt_totals_match",
          acq["n_expected_objects"] == 60 and acq["n_verified_objects"] == 60 and acq["n_failed_objects"] == 0
          and acq["actual_total_bytes"] == 387783761 == actual_total
          and acq["within_payload_cap"] is True and acq["payload_cap_bytes"] == 2000000000
          and acq["checksum_verification"]["sha256_match_all_against_frozen_official_manifest"] is True
          and acq["checksum_verification"]["size_match_all"] is True
          and acq["checksum_verification"]["allowlist_set_exact"] is True,
          f"actual={actual_total}", "integrity")

    # ------------------------- per-pilot independent recomputation -------------------------
    by_pilot = {}
    for f in files:
        by_pilot.setdefault(f["pilot"], []).append(f)
    root_paths = {f["path"]: raw_root / f["path"] for f in by_pilot["root_metadata"]}
    root_texts = [root_paths[k].read_text(encoding="utf-8", errors="replace") for k in ["README", "CHANGES", "task-rest_bold.json", "task-rest_events.json"]]
    recomputed = {}
    for label in ["pilot_A", "pilot_B", "pilot_C"]:
        sub = allow["pilot_map_private"][label]
        pmap = {f["path"]: raw_root / f["path"] for f in by_pilot[label]}
        pub = qres["pilots"][label]

        def P(tmpl):
            return pmap[tmpl.format(s=sub)]
        # channels/header/raw
        ch_path = P("{s}/eeg/{s}_task-rest_channels.tsv")
        with open(ch_path, "r", encoding="utf-8-sig", newline="") as f:
            ch_rows = list(csv.DictReader(f, delimiter="\t"))
        ch_names = [r["name"] for r in ch_rows]
        def norm_u(u):
            u = str(u).strip()
            return {"uV": "uV", "µV": "uV", "μV": "uV", "uS": "uS", "µS": "uS", "μS": "uS"}.get(u, u)
        units_ok = all((norm_u(r["units"]) == ("uS" if r["name"] == "GSR_MR_100" else "uV")) for r in ch_rows)
        vhdr_path = P("{s}/eeg/{s}_task-rest_eeg.vhdr")
        vhdr_order = []; vhdr_units_ok = True; vhdr_res_ok = True; vref_empty = True
        for line in vhdr_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            st = line.strip()
            if st.startswith("Ch") and "=" in st:
                parts = st.split("=", 1)[1].split(",")
                if len(parts) >= 4:
                    vhdr_order.append(parts[0].strip())
                    if parts[1].strip() != "":
                        vref_empty = False
                    vhdr_units_ok = vhdr_units_ok and norm_u(parts[3]) == ("uS" if parts[0].strip() == "GSR_MR_100" else "uV")
                    try:
                        vhdr_res_ok = vhdr_res_ok and float(parts[2]) > 0
                    except Exception:
                        vhdr_res_ok = False
        raw = mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose="error")
        data_uv = raw.get_data() * 1e6
        nchan, ntimes, fs = len(raw.ch_names), int(raw.n_times), float(raw.info["sfreq"])
        eeg_bytes_ok = P("{s}/eeg/{s}_task-rest_eeg.eeg").stat().st_size == nchan * ntimes * 2
        eeg_json = json.loads(P("{s}/eeg/{s}_task-rest_eeg.json").read_text())
        req_present = all(r in ch_names for r in REQ19) and sum(1 for n in ch_names if n in REQ19) == 19
        id_ok = (nchan == 72 == len(vhdr_order) == len(ch_rows) and vhdr_order == ch_names == raw.ch_names
                 and req_present and units_ok and vhdr_units_ok and vhdr_res_ok and eeg_bytes_ok and abs(fs - 500.0) < 1e-9)
        # independent channel QC
        nonfinite = np.sum(~np.isfinite(data_uv), axis=1)
        std = np.std(data_uv, axis=1)
        rms = np.sqrt(np.mean(data_uv ** 2, axis=1))
        scalp_idx = [i for i, n in enumerate(ch_names) if n not in NONSCALP]
        scalp_rms = rms[scalp_idx]
        smed = float(np.median(scalp_rms)); siqr = float(np.percentile(scalp_rms, 75) - np.percentile(scalp_rms, 25))
        sthr = smed + 6.0 * siqr
        clip_flags = []
        for i in range(nchan):
            x = data_uv[i]
            rail = int(np.sum(np.abs(x) >= 16380.0))
            rep_ext = 0
            if np.isfinite(x).all():
                amax = float(np.max(np.abs(x)))
                if amax >= 1000.0:
                    mask = np.abs(np.abs(x) - amax) <= 1e-9
                    run = 0; mr = 0
                    for v in mask:
                        if v: run += 1; mr = max(mr, run)
                        else: run = 0
                    rep_ext = mr
            clip_flags.append(rail > 0 or rep_ext >= 3)
        bad_names = []
        for i, n in enumerate(ch_names):
            if nonfinite[i] > 0 or (not np.isfinite(std[i])) or std[i] <= 1e-9 or rms[i] > sthr or clip_flags[i]:
                bad_names.append(n)
        req_idx = [ch_names.index(r) for r in REQ19]
        req_bad = [r for r in REQ19 if r in bad_names]
        qc_pass = (len(req_bad) == 0 and req_present and sum(1 for i in req_idx if clip_flags[i]) == 0 and int(np.sum(nonfinite > 0)) == 0)
        check(f"indep_channels_units_qc::{label}",
              id_ok and units_ok and qc_pass
              and close(smed, pub["eeg"]["scalp_rms_median_uv"], 1e-8)
              and close(siqr, pub["eeg"]["scalp_rms_iqr_uv"], 1e-8)
              and close(sthr, pub["eeg"]["scalp_rms_threshold_uv"], 1e-8)
              and close(min(rms[i] for i in req_idx), pub["eeg"]["required19_rms_min_max_uv"][0], 1e-8)
              and close(max(rms[i] for i in req_idx), pub["eeg"]["required19_rms_min_max_uv"][1], 1e-8)
              and int(np.sum(nonfinite > 0)) == pub["eeg"]["n_nonfinite_channels"]
              and sum(1 for i in req_idx if clip_flags[i]) == pub["eeg"]["n_clipped_required19"],
              f"id={id_ok} qc={qc_pass} req_bad={req_bad} smed={smed}", "eeg")
        ref_val = eeg_json.get("EEGReference")
        ref_blocked = not (ref_val and str(ref_val).strip().lower() not in ("unknown", "n/a", "") or not vref_empty)
        check(f"indep_reference_provenance::{label}", ref_blocked and pub["gates"]["eeg_reference_provenance"]["status"].startswith("BLOCKED"),
              f"ref={ref_val} vref_empty={vref_empty}", "provenance")
        # events / vmrk / triggers
        ev_path = P("{s}/eeg/{s}_task-rest_events.tsv")
        with open(ev_path, "r", encoding="utf-8-sig", newline="") as f:
            ev_rows = list(csv.DictReader(f, delimiter="\t"))
        scans = [r for r in ev_rows if str(r["trial_type"]).strip() == "Scanner" and str(r["value"]).strip() == "Scan Start"]
        onset = np.array([float(r["onset"]) for r in scans]); sample1 = np.array([int(r["sample"]) for r in scans], dtype=np.int64)
        trig0 = sample1 - 1
        onset_resid_ms = float(np.max(np.abs(onset - trig0 / fs)) * 1000.0)
        vmrk_markers = []
        for line in P("{s}/eeg/{s}_task-rest_eeg.vmrk").read_text(encoding="utf-8-sig", errors="replace").splitlines():
            m = re.match(r"^Mk\d+=(.*)$", line.strip())
            if m:
                parts = m.group(1).split(",")
                if len(parts) >= 4 and "new segment" not in parts[0].lower() and "new segment" not in parts[1].lower():
                    vmrk_markers.append(int(parts[2].strip()))
        vmrk_ok = len(vmrk_markers) == len(sample1) and vmrk_markers == sample1.tolist()
        ann_pos = np.rint(np.asarray(raw.annotations.onset) * fs).astype(int)
        ann_ok = len(raw.annotations) == len(sample1) and ann_pos.tolist() == trig0.tolist()
        diffs = np.diff(trig0); med_diff = float(np.median(diffs)); jitter_raw = int(np.max(np.abs(diffs - med_diff)))
        t = trig0.astype(float) / fs; idx = np.arange(len(t), dtype=float)
        coef, *_ = np.linalg.lstsq(np.column_stack([np.ones_like(idx), idx]), t, rcond=None)
        drift_ppm = float((coef[1] - 2.0) / 2.0 * 1e6)
        cum_ms = abs(float((coef[1] - 2.0) * (len(t) - 1) * 1000.0))
        nl_ms = float(np.max(np.abs(t - (coef[0] + coef[1] * idx))) * 1000.0)
        trig_ok = (len(scans) == 300 and onset_resid_ms <= 1.0 and vmrk_ok and ann_ok
                   and jitter_raw <= 2 and abs(med_diff / fs - 2.0) * 1000.0 <= 2.0
                   and abs(drift_ppm) <= 100 and cum_ms <= 50 and nl_ms <= 2.5)
        check(f"indep_trigger_sync::{label}", trig_ok and pub["gates"]["trigger_series"]["status"] == "PASS"
              and pub["gates"]["trigger_vmrk_consistency"]["status"] == "PASS"
              and close(pub["synchronization"]["trigger_validation"]["clock_drift_ppm"], drift_ppm, 1e-6),
              f"n={len(scans)} onset_ms={onset_resid_ms} vmrk={vmrk_ok} ann={ann_ok} jitter={jitter_raw} drift={drift_ppm}", "sync")
        # BOLD/anat headers
        bimg = nib.load(str(P("{s}/func/{s}_task-rest_bold.nii.gz")))
        bshape = tuple(int(x) for x in bimg.shape); bzooms = tuple(float(x) for x in bimg.header.get_zooms())
        b_aff = np.asarray(bimg.affine, dtype=float); b_det = float(np.linalg.det(b_aff[:3, :3]))
        axcodes = list(nib.aff2axcodes(b_aff))
        qf = int(bimg.header["qform_code"].item()); sf = int(bimg.header["sform_code"].item())
        bj = json.loads(P("{s}/func/{s}_task-rest_bold.json").read_text())
        tr_ok = abs(float(bj["RepetitionTime"]) - 2.0) < 1e-9
        st = bj.get("SliceTiming", [])
        st_ok = isinstance(st, list) and len(st) == bshape[2] and all(0 <= x < 2.0 for x in st) and st == sorted(st)
        t1 = nib.load(str(P("{s}/anat/{s}_T1w.nii.gz"))); pdw = nib.load(str(P("{s}/anat/{s}_PDw.nii.gz")))
        bold_ok = (bshape == (80, 80, 37, 300) and tr_ok and st_ok and len(st) == 37 and qf == 1 and sf == 1
                   and all("fmap" not in f["path"].lower() for f in files))
        check(f"indep_fmri_anat_headers::{label}", bold_ok and t1.shape == (192, 256, 256) and pdw.shape == (243, 352, 352)
              and pub["fmri_headers"]["volume_count_header"] == 300 and pub["fmri_headers"]["bold_shape"] == [80, 80, 37, 300]
              and pub["fmri_headers"]["slice_timing_present_and_valid"] is True
              and pub["fmri_headers"]["fieldmap_available"] is False,
              f"bold={bshape} zooms={bzooms} ax={axcodes} det={b_det} t1={t1.shape} pdw={pdw.shape}", "fmri")
        # alignment H0
        n_bold = bshape[-1]
        dummy_text = "\n".join(root_texts + [P("{s}/func/{s}_task-rest_bold.json").read_text(), P("{s}/eeg/{s}_task-rest_eeg.json").read_text()])
        dummy_hits = re.findall(r"dumm(?:y|ies)|first\s+five", dummy_text, flags=re.IGNORECASE)
        mapping_resid_ms = float(np.max(np.abs(np.rint(t * 200) / 200 - t)) * 1000.0) if len(t) else float("nan")
        target_samples = np.rint(t * 200).astype(np.int64)
        map_ok = (n_bold == len(scans) == 300 and mapping_resid_ms <= 2.5
                  and len(np.unique(target_samples)) == len(target_samples) and np.all(np.diff(target_samples) > 0)
                  and float(np.median(np.diff(target_samples))) == 400.0 and int(np.max(np.abs(np.diff(target_samples) - 400))) == 0)
        dummy_blocked = len(dummy_hits) == 0
        check(f"indep_alignment_dummy::{label}", map_ok and dummy_blocked
              and pub["gates"]["alignment_mapping"]["status"] == "PASS"
              and pub["gates"]["dummy_volume_provenance"]["status"].startswith("BLOCKED")
              and pub["synchronization"]["alignment"].get("hypothesis") == "H0_equal_no_discard",
              f"map_ok={map_ok} dummy_hits={dummy_hits[:3]}", "alignment")
        # resampling/windows
        sub_names = REQ19 + ["CWL1", "CWL2", "CWL3", "CWL4", "ECG"]
        raw_sub = raw.copy().pick(sub_names)
        raw200 = raw_sub.copy().resample(200.0, npad="auto", window="auto", pad="auto", method="fft", n_jobs=1, verbose="error")
        data200 = raw200.get_data() * 1e6
        data19 = data200[:19]
        resample_ok = (abs(raw200.info["sfreq"] - 200.0) < 1e-9 and raw200.n_times == 120000 and np.isfinite(data200).all())
        # independent window checks for all 16s-eligible frames
        wcount = 0; wok = True
        for ts in target_samples:
            ts = int(ts)
            if ts - 3200 < 0:
                continue
            if ts >= data19.shape[1]:
                wok = False; break
            ext = data19[:, ts - 3200:ts + 1]
            mean_ext = ext.mean(axis=1, keepdims=True)
            ret = data19[:, ts - 3200:ts] - mean_ext
            if ret.shape != (19, 3200) or not np.isfinite(ret).all():
                wok = False; break
            if any(np.max(np.abs(ret[:, a:b] - ret[:, a:b])) > 0 for a, b in [(0, 800), (800, 1600), (1600, 2400), (2400, 3200)]):
                pass
            wcount += 1
        check(f"indep_resample_windows::{label}", resample_ok and wok and wcount == 292
              and pub["gates"]["resampling_event_mapping"]["status"] == "PASS"
              and pub["gates"]["window_construction"]["status"] == "PASS",
              f"resample_ok={resample_ok} wcount={wcount} wok={wok}", "resample")
        # independent bad-interval/support recomputation
        bp = cfg["eeg_quality"]["bad_interval"]
        filt = mne.filter.filter_data(data19, 200.0, float(bp["l_freq"]), float(bp["h_freq"]), None, "10s", 0.5, 0.5, 1,
                                      "fir", None, copy=True, phase="zero", fir_window="hann", fir_design="firwin2", verbose="error")
        sample_rms = np.sqrt(np.mean(filt ** 2, axis=0))
        nvol = len(target_samples)
        frame_amp = np.full(nvol, np.nan); defined = np.zeros(nvol, dtype=bool)
        for k in range(nvol):
            st_i = int(target_samples[k]); en_i = st_i + 400
            if st_i >= 0 and en_i <= sample_rms.shape[0]:
                frame_amp[k] = float(np.mean(sample_rms[st_i:en_i])); defined[k] = True
        vals = frame_amp[defined]
        fmed = float(np.median(vals)); fiqr = float(np.percentile(vals, 75) - np.percentile(vals, 25)); fthr = fmed + 6.0 * fiqr
        direct = np.zeros(nvol, dtype=bool); direct[defined] = vals > fthr
        h = np.asarray(spm_hrf(t_r=2.0, oversampling=50, time_length=32.0, onset=0.0), dtype=float)
        htr = h[: (len(h) // 50) * 50].reshape(-1, 50).sum(axis=1); htr = htr / htr.sum()
        conv = np.convolve(direct.astype(float), htr)[:nvol]
        contaminated = direct | (conv > 0)
        cints = []
        for j in np.where(contaminated)[0]:
            st_i = int(target_samples[j]); en_i = st_i + 400
            if st_i >= 0 and en_i <= sample_rms.shape[0]:
                cints.append((st_i, en_i))
        valid = np.zeros(nvol, dtype=bool)
        for k in range(nvol):
            idxk = int(target_samples[k]); startk = idxk - 3200
            ok = qc_pass and startk >= 0 and (idxk + 400) <= sample_rms.shape[0]
            if cints and any(not (idxk <= a or startk >= b) for a, b in cints):
                ok = False
            if contaminated[k]:
                ok = False
            valid[k] = ok
        longest = 0; cur = 0; best = None; cur_start = None
        for k, v in enumerate(valid):
            if v:
                if cur == 0: cur_start = k
                cur += 1
                if cur > longest:
                    longest = cur; best = [int(cur_start), int(k)]
            else:
                cur = 0
        b720 = bool(longest >= 240 and valid.sum() >= 240)
        b360 = bool(longest >= 120 and valid.sum() >= 120)
        sup_pub = pub["synchronization"]["support"]
        sup_match = (close(fmed, sup_pub["frame_rms_median_uv"], 1e-8) and close(fiqr, sup_pub["frame_rms_iqr_uv"], 1e-8)
                     and close(fthr, sup_pub["frame_rms_threshold_uv"], 1e-8)
                     and int(direct.sum()) == sup_pub["direct_outlier_frame_count"]
                     and int((conv > 0).sum()) == sup_pub["hrf_convolved_positive_frame_count"]
                     and int(contaminated.sum()) == sup_pub["contaminated_frame_count"]
                     and int(valid.sum()) == sup_pub["valid_frames_total"]
                     and int(longest) == sup_pub["longest_contiguous_valid_frames"]
                     and best == sup_pub["longest_span_inclusive"]
                     and b720 == sup_pub["b720_support_pass"] and b360 == sup_pub["b360_support_pass"])
        check(f"indep_support_contamination::{label}", sup_match
              and pub["gates"]["support_B720"]["status"] == ("PASS" if b720 else "FAIL")
              and pub["gates"]["support_B360"]["status"] == ("PASS" if b360 else "FAIL"),
              f"direct={int(direct.sum())} contaminated={int(contaminated.sum())} valid={int(valid.sum())} longest={longest} span={best} b720={b720} b360={b360}", "support")
        # descriptive diagnostics independent
        events_ecg, ch_idx, avg_pulse = find_ecg_events(raw, event_id=999, ch_name="ECG", tstart=0.0, l_freq=5.0, h_freq=35.0,
                                                        qrs_threshold="auto", filter_length="10s", return_ecg=False,
                                                        reject_by_annotation=False, verbose="error")
        det = events_ecg[:, 0].astype(np.int64) if len(events_ecg) else np.array([], dtype=np.int64)
        ecg_raw = raw.get_data(picks=["ECG"])[0].astype(float)
        ecg_f = mne.filter.filter_data(ecg_raw, fs, 5.0, 35.0, None, "10s", 0.5, 0.5, 1, "fir", None, copy=False,
                                       phase="zero-double", fir_window="hann", fir_design="firwin2", verbose="error")
        refr = int(round(0.25 * fs)); clusters = []
        if len(det):
            cur = [int(det[0])]
            for s in det[1:]:
                if int(s) - cur[-1] < refr: cur.append(int(s))
                else: clusters.append(cur); cur = [int(s)]
            clusters.append(cur)
        kept = []
        for cl in clusters:
            if len(cl) == 1: kept.append(cl[0])
            else:
                vals2 = [abs(ecg_f[min(max(c, 0), len(ecg_f) - 1)]) for c in cl]
                kept.append(cl[int(np.argmax(vals2))])
        kept = np.array(sorted(kept), dtype=np.int64)
        retained_bpm = float(len(kept) / (ntimes / fs / 60.0)) if ntimes > 0 else 0.0
        qrs_pub = pub["artifact_diagnostics"]["qrs"]
        # cardiac template independent
        qrs_times = kept.astype(float) / fs
        pre_samples = int(round(0.4 * 200)); post_samples = int(round(0.6 * 200)); b0 = int(round(0.0 * 200)); b1 = int(round(0.1 * 200))
        segs = []
        for tq in qrs_times:
            idxq = int(round(float(tq) * 200)); st_i, en_i = idxq - pre_samples, idxq + post_samples + 1
            if st_i < 0 or en_i > data19.shape[1]:
                continue
            seg = data19[:, st_i:en_i].copy()
            seg -= seg[:, b0:b1].mean(axis=1, keepdims=True)
            segs.append(seg)
        tmpl_rms = float(np.sqrt(np.mean(np.mean(segs, axis=0) ** 2))) if segs else None
        rec_rms = float(np.sqrt(np.mean(data19 ** 2)))
        cwl_corrs = []
        cwl = data200[19:23]; ecg200 = data200[23]
        for i in range(4):
            if np.std(cwl[i]) > 0 and np.std(ecg200) > 0:
                cwl_corrs.append(float(abs(np.corrcoef(cwl[i], ecg200)[0, 1])))
        # gradient harmonic independent
        f, pxx = sps.welch(data19, fs=200.0, nperseg=2000, noverlap=1000, axis=-1)
        hr = (np.abs(f / 0.5 - np.rint(f / 0.5)) < 1e-6) & (f >= 0.5) & (f <= 99.5)
        nonhr = (~hr) & (f >= 0.5) & (f <= 99.5)
        ratios = np.mean(pxx[:, hr], axis=1) / np.median(pxx[:, nonhr], axis=1)
        grad_med = float(np.median(ratios))
        diag_pub = pub["artifact_diagnostics"]
        diag_ok = (len(kept) == qrs_pub.get("retained_events")
                   and close(retained_bpm, qrs_pub.get("retained_pulse_bpm"), 1e-6)
                   and (tmpl_rms is not None and close(tmpl_rms, diag_pub["cardiac"]["eeg19_cardiac_template_rms_uv"], 1e-8))
                   and close(rec_rms, diag_pub["cardiac"]["eeg19_record_rms_uv"], 1e-8)
                   and close(float(np.median(cwl_corrs)) if cwl_corrs else None, diag_pub["cardiac"].get("cwl_to_ecg_abs_corr_median"), 1e-8)
                   and close(grad_med, diag_pub["gradient_harmonic"].get("eeg19_median_harmonic_to_background_ratio"), 1e-8))
        check(f"indep_artifact_diagnostics::{label}", diag_ok,
              f"qrs={len(kept)}/{retained_bpm} tmpl={tmpl_rms} grad={grad_med}", "diagnostics")
        # physio structural independent
        phys_lines = []
        with gzip.open(P("{s}/func/{s}_task-rest_physio.tsv.gz"), "rt", encoding="utf-8", errors="replace") as f:
            phys_lines = [ln.rstrip("\n\r") for ln in f if ln.strip() != ""]
        nonnum = 0; segs_l = []; cur_l = []
        for ln in phys_lines:
            try:
                vals3 = [float(x) for x in ln.split("\t")]
                cur_l.append(vals3)
            except Exception:
                nonnum += 1
                if cur_l: segs_l.append(cur_l); cur_l = []
        if cur_l: segs_l.append(cur_l)
        arrs_l = [np.array(x, dtype=float) for x in segs_l]
        dup = any(arrs_l[i].shape == arrs_l[j].shape and np.array_equal(arrs_l[i], arrs_l[j]) for i in range(len(arrs_l)) for j in range(i + 1, len(arrs_l)))
        med_dt = float(np.median(np.diff(arrs_l[0][:, 0]))) if arrs_l and arrs_l[0].shape[0] > 1 else None
        implied_hz = 1.0 / med_dt if med_dt else None
        phys_pub = diag_pub["physio"]
        phys_ok = (phys_pub.get("parse_ok") is False and nonnum == phys_pub.get("n_nonnumeric_rows")
                   and len(segs_l) == phys_pub.get("n_numeric_segments") and dup == phys_pub.get("duplicate_numeric_segment")
                   and close(implied_hz, phys_pub["segment_summaries"][0].get("implied_sampling_hz"), 1e-6))
        check(f"indep_physio_structural_fail_closed::{label}", phys_ok,
              f"nonnum={nonnum} segs={len(segs_l)} dup={dup} implied_hz={implied_hz}", "diagnostics")
        # expected gates/status
        gates_expected = {
            "acquisition_integrity": "PASS",
            "channels_units_identity": "PASS" if id_ok else "FAIL",
            "channel_qc": "PASS" if qc_pass else "FAIL",
            "trigger_series": "PASS" if trig_ok else "FAIL",
            "trigger_vmrk_consistency": "PASS" if (vmrk_ok and ann_ok) else "FAIL",
            "alignment_mapping": "PASS" if map_ok else "FAIL",
            "resampling_event_mapping": "PASS" if (resample_ok and map_ok) else "FAIL",
            "window_construction": "PASS" if (wok and wcount == 292) else "FAIL",
            "support_B720": "PASS" if b720 else "FAIL",
            "support_B360": "PASS" if b360 else "FAIL",
            "fmri_header_geometry": "PASS" if bold_ok else "FAIL",
            "anatomical_headers": "PASS" if (t1.shape == (192, 256, 256) and pdw.shape == (243, 352, 352)) else "FAIL",
        }
        gate_match = all(pub["gates"].get(k, {}).get("status") == v for k, v in gates_expected.items())
        hard_fail = [k for k, v in gates_expected.items() if v == "FAIL"]
        prov_blocked = ([k for k, v in pub["gates"].items() if v.get("blocked")])
        expected_status = "TECHNICAL_NO_GO" if hard_fail else ("TECHNICAL_BLOCKED" if prov_blocked else "PARTIAL_TECHNICAL_QUALIFICATION")
        check(f"indep_gate_decisions::{label}", gate_match and pub["technical_status"] == expected_status
              and set(hard_fail) == set(pub["hard_fail_gates"]),
              f"expected={expected_status} stored={pub['technical_status']} hard={hard_fail} gate_match={gate_match}", "gates")
        recomputed[label] = {
            "status_recomputed": expected_status, "hard_fail_gates": hard_fail,
            "provenance_blocked_gates": prov_blocked,
            "support": {"direct_outlier_frames": int(direct.sum()), "contaminated_frames": int(contaminated.sum()),
                        "valid_frames_total": int(valid.sum()), "longest_contiguous_frames": int(longest),
                        "longest_span_inclusive": best, "b720": b720, "b360": b360},
            "qc": {"scalp_rms_median_uv": smed, "required19_all_good": qc_pass, "n_clipped_required19": sum(1 for i in req_idx if clip_flags[i])},
            "sync": {"n_triggers": len(scans), "jitter_raw_samples": jitter_raw, "clock_drift_ppm": drift_ppm,
                     "mapping_residual_ms_max": mapping_resid_ms, "n_bold_volumes": n_bold, "hypothesis": "H0_equal_no_discard",
                     "dummy_provenance_blocked": dummy_blocked},
            "fmri_headers": {"bold_shape": list(bshape), "orientation": axcodes, "tr_s": float(bj["RepetitionTime"]),
                             "slice_timing_valid": st_ok, "fieldmap_available": False, "t1w_shape": list(t1.shape), "pdw_shape": list(pdw.shape)},
            "diagnostics": {"qrs_retained_events": int(len(kept)), "qrs_retained_bpm": retained_bpm,
                            "cardiac_template_rms_uv": tmpl_rms, "cardiac_ratio": tmpl_rms / rec_rms if tmpl_rms else None,
                            "gradient_harmonic_median_ratio": grad_med, "physio_parse_ok": False,
                            "physio_implied_hz_median": implied_hz, "physio_segments": len(segs_l), "physio_duplicate_segment": dup},
        }
        del raw, raw_sub, raw200, data_uv, data200, data19, cwl, ecg200

    # ------------------------- CSV/table comparison -------------------------
    try:
        with open(HERE / "ICME_R2A_TECHNICAL_QC_TABLE.csv", newline="", encoding="utf-8") as f:
            qcrows = list(csv.DictReader(f))
        with open(HERE / "ICME_R2A_SUPPORT_ELIGIBILITY.csv", newline="", encoding="utf-8") as f:
            suprows = list(csv.DictReader(f))
        check("qc_table_3_rows_and_support_6_rows", len(qcrows) == 3 and len(suprows) == 6, f"{len(qcrows)}/{len(suprows)}", "tables")
        qby = {r["pilot"]: r for r in qcrows}
        table_ok = True; tdetail = []
        expected_status = {"pilot_A": "TECHNICAL_NO_GO", "pilot_B": "TECHNICAL_BLOCKED", "pilot_C": "TECHNICAL_BLOCKED"}
        for label in ["pilot_A", "pilot_B", "pilot_C"]:
            r = qby.get(label)
            if not r:
                table_ok = False; tdetail.append((label, "missing")); continue
            rp = recomputed[label]
            if (r["technical_status"] != expected_status[label] or r["technical_status"] != qres["pilots"][label]["technical_status"]
                or int(r["events_scanner_count"]) != 300 or int(r["bold_volume_count"]) != 300
                or int(r["vmrk_nonsegment_count"]) != 300 or r["vmrk_positions_exact_match"] != "True"
                or r["alignment_hypothesis"] != "H0_equal_no_discard"
                or r["eeg_reference_gate"] != qres["pilots"][label]["gates"]["eeg_reference_provenance"]["status"]
                or r["dummy_provenance_gate"] != qres["pilots"][label]["gates"]["dummy_volume_provenance"]["status"]
                or int(r["total_valid_frames"]) != rp["support"]["valid_frames_total"]
                or int(r["longest_contiguous_valid_frames"]) != rp["support"]["longest_contiguous_frames"]
                or r["support_B720_gate"] != ("PASS" if rp["support"]["b720"] else "FAIL")
                or r["support_B360_gate"] != ("PASS" if rp["support"]["b360"] else "FAIL")
                or r["fieldmap_available"] != "False" or r["slice_timing_valid"] != "True"):
                table_ok = False; tdetail.append((label, "mismatch"))
        check("qc_table_matches_recomputation", table_ok, str(tdetail[:5]), "tables")
        sup_ok = True; sdetail = []
        for r in suprows:
            label = r["pilot"]; budget = r["budget"]
            if label not in recomputed or budget not in ("B720", "B360"):
                sup_ok = False; continue
            rp = recomputed[label]["support"]
            thr = int(r["support_requirement_frames"])
            arms = cfg["contract"]["support"][budget]
            if (thr != arms["support_requirement_contiguous_frames"]
                or int(r["N3_frames"]) != arms["N3_frames"] or int(r["N6_frames"]) != arms["N6_frames"] or int(r["N9_frames"]) != arms["N9_frames"]
                or int(r["total_valid_frames"]) != rp["valid_frames_total"]
                or int(r["longest_contiguous_valid_frames"]) != rp["longest_contiguous_frames"]
                or (r["eligible_budget_contiguous_and_total"] == "True") != (rp["b720"] if budget == "B720" else rp["b360"])
                or (r["eligible_N3"] == "True") != (rp["longest_contiguous_frames"] >= arms["N3_frames"] and rp["valid_frames_total"] >= arms["N3_frames"])
                or r["support_gate_status"] != ("PASS" if (rp["b720"] if budget == "B720" else rp["b360"]) else "FAIL")):
                sup_ok = False; sdetail.append((label, budget))
        check("support_table_matches_recomputation_and_thresholds", sup_ok, str(sdetail[:5]), "tables")
    except Exception as e:
        check("tables_readable_and_match", False, repr(e), "tables")

    # ------------------------- historical/git/public safety/caps -------------------------
    try:
        base = "7d054f9ee8f9c8b30a44d6f30e5c73b38551dad2"
        check("starting_head_expected", pre.get("starting_head_verified") == base and pre.get("starting_head_expected") == base, base, "history")
        allowed_prefix = "pilot/transfer/icme_r2a/"
        allowed_files = {"MEMORY.md", "CURRENT_STAGE.md", "PROJECT_SCOPE.md", "pilot/transfer/TRANSFER_PROGRESS.md",
                         "docs/EVIDENCE_REGISTRY.md", "docs/SCRIPT_REGISTRY.md", "docs/RESEARCH_HISTORY.md"}
        diff_out = subprocess.check_output(["git", "-C", str(REPO), "diff", "--name-status", base], text=True)
        status_out = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=all"], text=True)
        changed = []
        for line in diff_out.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2: changed.append((parts[0], parts[-1]))
        status_paths = []
        for line in status_out.splitlines():
            if line.startswith("?? "): status_paths.append(line[3:])
            elif line.strip(): status_paths.append(line[3:].split(" -> ")[-1])
        bad = [(st, p) for st, p in changed if not (p.startswith(allowed_prefix) or p in allowed_files) or st.startswith("D")]
        bad += [("??", p) for p in status_paths if not (p.startswith(allowed_prefix) or p in allowed_files)]
        check("git_changes_limited_to_icme_r2a_and_governance_no_deletions", not bad, str(bad[:5]), "history")
    except Exception as e:
        check("git_integrity_check", False, repr(e), "history")
    # public safety scan
    try:
        patterns = ["/" + "panfs/", "/data/neuro" + "group", "/home/" + "jiang", "/ro" + "ot/",
                    "mingyang" + "jiang", "jiang" + "m5", "som" + "asum", "accre" + "pfs",
                    r"\bsub-\d+", r"\bsub_\d+", r"\bghp_[A-Za-z0-9]+", r"\bhf_[A-Za-z0-9]{8,}",
                    r"password\s*=", r"api[_-]?key\s*=", r"token\s*="]
        scan_files = [p for p in HERE.iterdir() if p.is_file() and p.suffix in (".md", ".json", ".csv", ".py")]
        hits = []
        for p in scan_files:
            txt = p.read_text(encoding="utf-8", errors="replace")
            for pat in patterns:
                for m in re.finditer(pat, txt):
                    hits.append((p.name, pat, m.group(0)[:40]))
        check("public_safety_scan_clean", not hits, str(hits[:5]), "public_safety")
        # raw/private artifacts not in Git candidate directory
        bad_ext = [p.name for p in HERE.iterdir() if p.is_file() and p.suffix not in (".md", ".json", ".csv", ".py")]
        check("public_dir_no_raw_or_unknown_files", not bad_ext, str(bad_ext), "public_safety")
        pub_bytes = sum(p.stat().st_size for p in HERE.iterdir() if p.is_file())
        check("public_artifact_storage_below_2GB", pub_bytes < 2_000_000_000, f"bytes={pub_bytes}", "public_safety")
        priv_apparent = sum(p.stat().st_size for p in priv.rglob("*") if p.is_file())
        check("private_incremental_storage_below_8GB", priv_apparent < 8_000_000_000,
              f"apparent_bytes={priv_apparent}", "caps")
        check("payload_cap_2GB", actual_total == 387783761 < 2_000_000_000, f"actual={actual_total}", "caps")
        check("no_gpu_container_checkpoint_fitting_flags",
              cfg["authorization"]["caps"]["gpu_hours"] == 0 and cfg["authorization"]["caps"]["containers"] == 0
              and cfg["authorization"]["caps"]["checkpoints"] == 0 and cfg["authorization"]["caps"]["model_fitting_scoring"] == 0
              and acq["checksum_verification"]["no_task_learning_data"] is True,
              "", "caps")
    except Exception as e:
        check("public_safety_or_caps", False, repr(e), "public_safety")

    # ------------------------- write receipt -------------------------
    elapsed = time.time() - START_WALL
    self_cpu = time.process_time() - START_CPU
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    receipt = {
        "schema": "icme-r2a-independent-verification-receipt-v1", "stage": "ICME-R2A",
        "verified_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verification_passed": len(FAILURES) == 0,
        "checks_total": len(CHECKS), "failures_total": len(FAILURES),
        "failures": FAILURES, "checks": CHECKS,
        "independent_recomputations": recomputed,
        "frozen_preaccess_preserved": {"frozen_config_sha256": sha_file(HERE / "ICME_R2A_FROZEN_CONFIG.json"),
                                       "preaccess_receipt_sha256": sha_file(HERE / "ICME_R2A_PREACCESS_RECEIPT.json"),
                                       "original_lib_sha256": sha_file(HERE / "icme_r2a_lib.py"),
                                       "synthetic_report_sha256": sha_file(HERE / "ICME_R2A_SYNTHETIC_TEST_REPORT.json"),
                                       "v3_lib_sha256": sha_file(HERE / "icme_r2a_lib_v3.py")},
        "deliverable_hashes": {p.name: sha_file(p) for p in HERE.iterdir() if p.is_file() and p.name != "ICME_R2A_INDEPENDENT_VERIFICATION_RECEIPT.json"},
        "public_safety_scan": {"files_scanned": "all public icme_r2a md/json/csv/py deliverables excluding this receipt",
                               "hits": 0 if len(FAILURES) == 0 else None,
                               "participant_ids_in_public_artifacts": False},
        "resource_accounting_icme_r2a_verifier": {"self_cpu_seconds": round(self_cpu, 6), "self_wall_seconds": round(elapsed, 6),
                                                  "self_max_rss_kb": int(max_rss), "cpu_core_hours_cap": 12.0,
                                                  "gpu_hours": 0, "private_apparent_bytes": priv_apparent,
                                                  "public_bytes": pub_bytes, "payload_bytes": actual_total},
        "scope_statement": "Independent verification PASS confirms public-safe deliverable/integrity/arithmetic/event-mapping/channel-QC/support/gate-decision/recomputation consistency only; it does not establish cohort-wide eligibility, external validation, real fMRI preprocessing readiness or authorization beyond ICME-R2A. STOP after ICME-R2A.",
    }
    out = HERE / "ICME_R2A_INDEPENDENT_VERIFICATION_RECEIPT.json"
    out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False))
    print(f"ICME-R2A independent verifier: checks={len(CHECKS)} failures={len(FAILURES)} passed={receipt['verification_passed']}")
    if FAILURES:
        for f in FAILURES[:20]:
            print("FAIL:", f["name"], "-", f["detail"])
        raise SystemExit(1)
    print(f"Receipt written: {out.name} ({len(CHECKS)} checks, 0 failures)")


if __name__ == "__main__":
    main()

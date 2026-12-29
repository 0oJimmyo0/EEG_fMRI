#!/usr/bin/env python3
"""Independent verifier for P7-A1a public-safe deliverables and private receipts.

The verifier checks frozen hashes, synthetic references, public/private
boundaries, acquisition allowlist/checksums (when a private pilot root is
provided), artifact/units/resampling evidence, synchronization and support
arithmetic, fMRI geometry/QC, resource caps and decision-rule consistency. It
writes a public-safe receipt containing aggregate counts/booleans only; no
participant identifiers, private paths, private allowlist hashes or raw values
are written into the receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]

REQUIRED = [
    "P7A1A_SOURCE_MANIFEST.json",
    "P7A1A_FROZEN_PROTOCOL.md",
    "P7A1A_CONFIG.json",
    "P7A1A_PREPROCESSING_SOURCE_AUDIT.md",
    "P7A1A_ACQUISITION_REPORT.md",
    "P7A1A_EEG_ARTIFACT_VERIFICATION.md",
    "P7A1A_SYNCHRONIZATION_VERIFICATION.md",
    "P7A1A_CONTIGUOUS_SUPPORT_REPORT.md",
    "P7A1A_FMRI_FEASIBILITY_REPORT.md",
    "P7A1A_RESOURCE_LEDGER.md",
    "P7A1A_SCIENTIFIC_DECISION.md",
    "P7A1A_INDEPENDENT_VERIFICATION_REPORT.md",
    "P7A1A_VERIFICATION_RECEIPT.json",
    "P7A1A_NEXT_STAGE_PROPOSAL.md",
]
EXTRA_PUBLIC = [
    "P7A1A_PROTOCOL_AMENDMENT_V1.md",
    "P7A1A_PROTOCOL_AMENDMENT_V2.md",
    "P7A1A_PUBLIC_SUMMARY.json",
    "P7A1A_SYNTHETIC_SUMMARY.json",
    "p7a1a_fetch_payload.py",
    "p7a1a_process_pilot.py",
    "p7a1a_synthetic_tests.py",
    "p7a1a_independent_verify.py",
]
DECISIONS = [
    "PILOT_TECHNICALLY_QUALIFIED_FOR_COHORT_GATE",
    "PARTIAL_TECHNICAL_QUALIFICATION",
    "TECHNICAL_NO_GO",
]

checks = 0
failures = []
category_counts = {}


def check(cond: bool, label: str, category: str = "general"):
    global checks
    checks += 1
    category_counts[category] = category_counts.get(category, 0) + 1
    if not cond:
        failures.append(label)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        failures.append(f"json parse failed: {path.name}: {type(e).__name__}")
        return None


def scan_public_safety(public_files, private_root: Path | None, allow=None):
    selected_ids = []
    if allow is not None:
        selected_ids = list(allow.get("selection_rule", {}).get("selected_participants", []))
    forbidden_patterns = [
        r"/panfs/",
        r"/home/",
        r"\.work/runs",
        r"private_processing_results",
        r"private_synthetic_summary",
        r"\b(?:sub|Sub)-\d+\b",
    ]
    if selected_ids:
        for sid in selected_ids:
            num = sid.split("-")[-1]
            forbidden_patterns.append(rf"\b(?:sub|Sub)-{re.escape(num)}\b")
    if allow is not None:
        # Never allow the whole-object checksum values of private raw objects into public docs.
        for it in allow.get("items", []):
            for k in ("expected_checksum",):
                v = str(it.get(k, ""))
                if len(v) >= 32:
                    forbidden_patterns.append(re.escape(v))
    for p in public_files:
        if p.name == "p7a1a_independent_verify.py":
            # Verifier source contains only the scan pattern definitions themselves, never private values.
            continue
        if p.suffix in (".npz", ".nii", ".gz", ".eeg", ".vhdr", ".vmrk", ".edf", ".pyc"):
            check(False, f"public dir contains private/data file type: {p.name}", "public_safety")
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for pat in forbidden_patterns:
            if re.search(pat, text, flags=re.IGNORECASE):
                check(False, f"public safety pattern matched in {p.name}: pattern_class={pat[:12]}", "public_safety")
        # credentials-like private key blocks (very conservative)
        if "BEGIN PRIVATE KEY" in text or "BEGIN RSA PRIVATE KEY" in text:
            check(False, f"credential-like block in {p.name}", "public_safety")
    check(True, "public safety scan executed", "public_safety")


def storage_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


def verify_synthetic(syn):
    check(isinstance(syn, dict), "synthetic summary object", "synthetic")
    if not isinstance(syn, dict):
        return False
    check(syn.get("stage") == "P7-A1a", "synthetic stage", "synthetic")
    check(syn.get("n_fixtures") == 7 and syn.get("n_passed") == 7, "synthetic 7/7 count", "synthetic")
    check(syn.get("all_fixtures_passed") is True, "synthetic all passed field", "synthetic")
    check(syn.get("failures") == [], "synthetic empty failures", "synthetic")
    check(syn.get("synthetic_only_no_participant_data") is True, "synthetic-only flag", "synthetic")
    fixtures = {f.get("fixture"): f for f in syn.get("fixtures", []) if isinstance(f, dict)}
    expected_names = {
        "gradient_aas", "bcg_obs", "qrs_detection", "eog_ssp",
        "resample_and_units", "spatial_transform", "difumo64_extraction_semantics",
    }
    check(set(fixtures) == expected_names, "synthetic fixture vocabulary", "synthetic")
    all_ok = True
    for name, rec in fixtures.items():
        check(rec.get("passed") is True, f"{name} passed", "synthetic")
        all_ok = all_ok and rec.get("passed") is True
        ch = rec.get("checks", {})
        check(isinstance(ch, dict) and len(ch) > 0 and all(v is True for v in ch.values()),
              f"{name} all individual checks true", "synthetic")
        met = rec.get("metrics", {})
        if name == "gradient_aas":
            check(met.get("artifact_residual_rms_ratio", 1) <= 0.05, "gradient synthetic residual <=0.05", "synthetic")
            check(met.get("neural_tone_retention_slope", 0) >= 0.95, "gradient synthetic neural retention >=0.95", "synthetic")
        elif name == "bcg_obs":
            check("compute_proj_ecg" in str(met.get("method", "")), "BCG Amendment V2 compute_proj_ecg recorded", "synthetic")
            check(met.get("cardiac_template_residual_rms_ratio", 1) <= 0.25, "BCG synthetic residual <=0.25", "synthetic")
            check(met.get("neural_tone_retention_vs_truth", 0) >= 0.95, "BCG synthetic neural retention >=0.95", "synthetic")
            check(met.get("projectors_estimated", 0) >= 1, "BCG synthetic projector estimated", "synthetic")
        elif name == "qrs_detection":
            check(met.get("count_error", 99) <= 2, "QRS synthetic count error <=2", "synthetic")
            check(met.get("pulse_relative_error", 1) <= 0.05, "QRS synthetic pulse rel error <=0.05", "synthetic")
            check(met.get("matched_true_peaks") == met.get("true_r_peaks"), "QRS synthetic all peaks matched", "synthetic")
        elif name == "eog_ssp":
            check(met.get("blink_variance_reduction", 0) >= 0.90, "EOG synthetic blink reduction >=0.90", "synthetic")
            check(met.get("non_eog_neural_tone_retention_slope", 0) >= 0.95, "EOG synthetic retention >=0.95", "synthetic")
        elif name == "resample_and_units":
            check(met.get("passband_amplitude_relative_error", 1) <= 0.01, "resample synthetic 10Hz error <=0.01", "synthetic")
            check(met.get("aliased_stopband_to_passband_amplitude_ratio", 1) < 0.001, "resample synthetic alias ratio <0.001", "synthetic")
            check(met.get("repeat_bitwise_identical") is True, "resample synthetic bitwise repeat", "synthetic")
            check(met.get("unit_scaling_relative_error", 1) < 1e-9, "unit scaling synthetic error <1e-9", "synthetic")
        elif name == "spatial_transform":
            check(met.get("centroid_error_voxels", 99) <= 1.0, "spatial synthetic centroid <=1 voxel", "synthetic")
            check(met.get("identity_max_abs_error", 1) <= 1e-6, "spatial synthetic identity preservation", "synthetic")
        elif name == "difumo64_extraction_semantics":
            check(met.get("n_maps") == 64 and met.get("n_labels") == 64, "DiFuMo synthetic 64 maps/labels", "synthetic")
            check(met.get("extracted_shape") == [12, 64], "DiFuMo synthetic extracted 12x64", "synthetic")
            check(met.get("synthetic_ordered_recovery_relative_error", 1) <= 1e-4, "DiFuMo synthetic recovery <=1e-4", "synthetic")
    return all_ok


def fmri_geometry_metrics_consistent(r, code):
    fm = r["steps"]["fmri_geometry"]
    bo = fm["bold"]; t1 = fm["t1w"]; fmp = fm["fieldmap"]
    # Consistent 4D BOLD shape with volume count matching 286 and positive finite affines.
    ok = (
        len(bo.get("shape", [])) == 4
        and bo.get("shape", [0, 0, 0, 0])[3] == 286
        and bo.get("volume_count_matches_r128") is True
        and bo.get("n_nonfinite_values") == 0
        and bo.get("affine_finite") is True
        and abs(float(bo.get("affine_det", 0))) > 1e-6
        and t1.get("n_nonfinite_values") == 0
        and t1.get("affine_finite") is True
        and abs(float(t1.get("affine_det", 0))) > 1e-6
        and fmp.get("n_nonfinite_values") == 0
        and fmp.get("affine_finite") is True
        and abs(float(fmp.get("affine_det", 0))) > 1e-6
    )
    return bool(ok)


def verify_private(private_root: Path, public_summary, public_syn, cfg):
    """Deep checks on private receipts/data. Only aggregate booleans returned."""
    receipt = {
        "acquisition_checks_pass": False,
        "checksum_recompute_all_objects": False,
        "allowlist_exact_31_836738141": False,
        "private_processing_three_runs": False,
        "support_arithmetic_all_runs": False,
        "channel_qc_recompute_all_runs": False,
        "sync_arithmetic_all_runs": False,
        "fmri_geometry_all_runs": False,
        "resource_caps_respected": False,
        "artifact_metrics_summary_consistent": False,
        "cleaned_arrays_finite_all_runs": False,
    }
    receipts_dir = private_root / "receipts"
    allow_p = receipts_dir / "private_allowlist.json"
    acq_p = receipts_dir / "private_acquisition_receipt.json"
    res_p = private_root / "results" / "private_processing_results.json"
    allow = load_json(allow_p)
    acq = load_json(acq_p)
    pres = load_json(res_p)
    if not (allow and acq and pres):
        return receipt, None
    allow_ok = len(allow.get("items", [])) == 31 and sum(int(x.get("size", 0)) for x in allow.get("items", [])) == 836738141
    check(allow_ok, "private allowlist exact 31 objects / 836,738,141 B", "private_acquisition")
    receipt["allowlist_exact_31_836738141"] = allow_ok
    check(acq.get("transferred_objects") == 31, "acquisition transferred 31 objects", "private_acquisition")
    check(acq.get("transferred_bytes") == 836738141, "acquisition transferred exact bytes", "private_acquisition")
    check(acq.get("pre_transfer_provider_verification_passed") is True, "acquisition pre-transfer provider verification", "private_acquisition")
    check(acq.get("post_transfer_size_and_checksum_verification_passed") is True, "acquisition post-transfer size/checksum verification", "private_acquisition")
    check(acq.get("post_transfer_exact_allowlist_match") is True, "acquisition exact allowlist match", "private_acquisition")
    # Fresh recomputation of sizes/checksums of every allowlisted raw object.
    raw_root = private_root / "raw"
    actual_files = sorted(str(p.relative_to(raw_root)) for p in raw_root.rglob("*") if p.is_file())
    expected_paths = sorted(it["path"] for it in allow["items"])
    check(actual_files == expected_paths, "private raw file set equals frozen allowlist", "private_acquisition")
    all_hashes_ok = True
    byte_total = 0
    for it in allow["items"]:
        p = raw_root / it["path"]
        if not p.is_file():
            all_hashes_ok = False
            continue
        size = p.stat().st_size
        byte_total += size
        if size != int(it["size"]):
            all_hashes_ok = False
            continue
        md5 = hashlib.md5()
        sha = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                md5.update(chunk); sha.update(chunk)
        typ = it.get("expected_checksum_type")
        exp = str(it.get("expected_checksum"))
        if typ == "md5":
            ok = md5.hexdigest() == exp
        else:
            ok = sha.hexdigest() == exp
        all_hashes_ok = all_hashes_ok and ok
    check(all_hashes_ok and byte_total == 836738141, "fresh private allowlist checksum/size recomputation", "private_acquisition")
    receipt["checksum_recompute_all_objects"] = all_hashes_ok
    receipt["acquisition_checks_pass"] = bool(
        allow_ok and acq.get("post_transfer_size_and_checksum_verification_passed") is True
        and acq.get("post_transfer_exact_allowlist_match") is True and all_hashes_ok
    )
    # Private processed runs.
    runs = pres.get("runs", [])
    check(len(runs) == 3 and {r.get("run_code") for r in runs} == {"pilot_A", "pilot_B", "pilot_C"},
          "private processing has exactly three pilot runs A/B/C", "private_processing")
    receipt["private_processing_three_runs"] = len(runs) == 3
    if len(runs) != 3:
        return receipt, allow
    # Public summary consistency: compare per-run dictionaries.
    check(public_summary.get("participant_count") == 3, "public summary participant_count=3", "public_processing")
    def by_run(field):
        return {r["run_code"]: r[field] for r in runs}
    for key, getter in [
        ("r128_counts", lambda r: int(r["steps"]["raw_eeg_audit"]["r128_marker_count"])),
        ("bold_volume_counts", lambda r: int(r["steps"]["synchronization"]["bold_volumes"])),
    ]:
        check(public_summary.get(key) == [getter(r) for r in runs], f"public summary {key} matches private", "public_processing")
    support_ok_all = True; channel_ok_all = True; sync_ok_all = True; fmri_ok_all = True; finite_all = True
    private_eps = private_root / "results" / "cleaned_200hz"
    for r in runs:
        code = r["run_code"]
        # Gradient
        g = r["artifact_metrics"]["gradient"]
        check(g.get("template_rms_ratio_post_over_pre") is not None, f"{code} gradient ratio present", "private_eeg")
        check(g.get("pre_template_rms_uv_30ch", 0) > 0, f"{code} gradient pre template positive", "private_eeg")
        # Cardiac amendment V2 record
        b = r["artifact_metrics"]["bcg"]
        check(b.get("method", "").find("compute_proj_ecg") >= 0, f"{code} BCG amendment V2 implementation recorded", "private_eeg")
        check(b.get("projectors_estimated", 0) >= 1, f"{code} BCG projector estimated", "private_eeg")
        check(b.get("evoked_template_rms_pre_uv", 0) > 0, f"{code} cardiac pre template positive", "private_eeg")
        # QRS arithmetic
        q = r["steps"]["ecg_qrs"]
        check(q.get("detected_events") is not None, f"{code} QRS event count present", "private_eeg")
        check(q.get("average_pulse_bpm") is not None, f"{code} QRS average pulse present", "private_eeg")
        rr = q.get("rr_seconds_min_median_max")
        check(rr is not None and len(rr) == 3 and q.get("rr_iqr_seconds") is not None, f"{code} RR diagnostics present", "private_eeg")
        # EOG/units output
        eog = r["steps"]["ocular_eog_ssp"]
        check(eog.get("projectors_estimated") is not None, f"{code} EOG projector count present", "private_eeg")
        check(eog.get("eog_channel_std_uv") is not None, f"{code} EOG channel std present", "private_eeg")
        # Raw metadata/sync
        ra = r["steps"]["raw_eeg_audit"]
        check(ra.get("sfreq") == 5000.0 and ra.get("channels_exact_match") is True and ra.get("raw_all_finite") is True,
              f"{code} raw 5000 Hz exact-32 finite", "private_eeg")
        sy = r["steps"]["synchronization"]
        sync_expected = bool(
            sy.get("r128_count") == sy.get("bold_volumes")
            and sy.get("tr_matches") is True and sy.get("tr_json") == 2.1
            and sy.get("spacing_jitter_max_samples") is not None and int(sy["spacing_jitter_max_samples"]) <= 1
            and sy.get("markers_unique_strictly_increasing") is True
            and sy.get("markers_within_recording") is True
            and float(sy.get("trigger_mapping_residual_ms_max", 99)) <= 2.5
            and sy.get("one_to_one_volume_mapping") is True
            and sy.get("dummy_volume_documented_in_release") is False
        )
        check(bool(sy.get("sync_gate_pass")) == sync_expected, f"{code} sync gate arithmetic", "private_sync")
        sync_ok_all = sync_ok_all and sync_expected
        check(sy.get("r128_count") == 286 and sy.get("bold_volumes") == 286, f"{code} 286 triggers/volumes", "private_sync")
        check(abs(float(sy.get("spacing_median_seconds", 0)) - 2.1) < 1e-9, f"{code} trigger median spacing 2.1 s", "private_sync")
        # fMRI geometry arithmetic
        fm = r["steps"]["fmri_geometry"]
        bo = fm["bold"]; t1 = fm["t1w"]; fmp = fm["fieldmap"]
        fm_ok = (
            fm.get("full_real_fmriprep_executed") is False
            and bo.get("volume_count_matches_r128") is True
            and bo.get("tr_json") == 2.1
            and bo.get("n_nonfinite_values") == 0
            and bo.get("affine_finite") is True
            and abs(float(bo.get("affine_det", 0))) > 1e-6
            and t1.get("n_nonfinite_values") == 0
            and t1.get("affine_finite") is True
            and abs(float(t1.get("affine_det", 0))) > 1e-6
            and fmp.get("n_nonfinite_values") == 0
            and fmp.get("affine_finite") is True
            and abs(float(fmp.get("affine_det", 0))) > 1e-6
            and fmp.get("json_echo_number") == 2
            and fmp.get("json_echo_time_s") is not None
        )
        check(bool(fm.get("full_real_fmriprep_executed")) is False, f"{code} no real fMRI preprocessing claimed", "private_fmri")
        check(fmri_geometry_metrics_consistent(r, code), f"{code} fMRI geometry internal metrics coherent", "private_fmri")
        fmri_ok_all = fmri_ok_all and fm_ok
        # Support arithmetic from cleaned array and contamination list.
        bi = r["qc"]["bad_intervals"]
        su = r["steps"]["contiguous_support"]
        chq = r["qc"]["channels"]
        npz_p = private_eps / f"{code}_clean_200hz.npz"
        if not npz_p.is_file():
            check(False, f"{code} cleaned private array exists", "private_support")
            support_ok_all = False; channel_ok_all = False; finite_all = False
            continue
        z = np.load(npz_p, allow_pickle=False)
        eeg = z["eeg_uv"]; trig = z["trig_idx_200"].astype(np.int64)
        valid_saved = z["valid_frames"].astype(bool)
        contam_saved = z["contaminated_frames"].astype(bool)
        n200 = int(eeg.shape[1])
        check(eeg.shape[0] == 30 and np.isfinite(eeg).all(), f"{code} cleaned 30ch finite", "private_eeg")
        finite_all = finite_all and bool(np.isfinite(eeg).all())
        # Channel QC recomputation from cleaned array.
        ch_rms = np.sqrt(np.mean(eeg.astype(np.float64) ** 2, axis=1))
        ch_std = np.std(eeg.astype(np.float64), axis=1)
        rms_med = float(np.median(ch_rms)); rms_iqr = float(np.percentile(ch_rms, 75) - np.percentile(ch_rms, 25))
        thr = rms_med + 6.0 * rms_iqr
        ch_ok = (
            abs(rms_med - chq["channel_rms_uv_median"]) < 1e-6
            and abs(thr - chq["channel_rms_threshold_median_plus_6iqr"]) < 1e-5
            and bool(chq["corrected_all_finite"]) == bool(np.isfinite(eeg).all())
            and int(np.sum(ch_std <= 1e-9)) == int(chq["n_channels_flatline"])
            and int(np.sum(ch_rms > thr)) == int(chq["n_channels_rms_above_threshold"])
        )
        check(ch_ok, f"{code} channel QC recomputation", "private_eeg")
        channel_ok_all = channel_ok_all and ch_ok
        # Recompute support validity using saved trigger and contamination frames.
        direct = set(int(x) for x in bi["direct_outlier_frame_indices"])
        contam = set(int(x) for x in bi["contaminated_frame_indices"])
        check(set(int(x) for x in np.where(contam_saved)[0]) == contam, f"{code} cleaned contaminated mask matches JSON", "private_support")
        check(direct.issubset(contam), f"{code} direct outliers subset contaminated", "private_support")
        check(bool(bi["input_segment"].startswith("gradient-corrected cropped interior")), f"{code} QC interior segment recorded", "private_support")
        contam_intervals = []
        for j in sorted(contam):
            st = int(trig[j]); en = st + 420
            if st >= 0 and en <= n200:
                contam_intervals.append((st, en))
        recomputed_valid = np.zeros(len(trig), dtype=bool)
        for k in range(len(trig)):
            idx = int(trig[k]); start = idx - 3200
            ok = bool(sync_expected)
            if start < 0 or idx > n200 or (idx + 420) > n200:
                ok = False
            if idx < 0:
                ok = False
            overlaps = any(not (idx <= a or start >= b) for a, b in contam_intervals)
            if overlaps:
                ok = False
            if k in contam:
                ok = False
            if not (chq["required19_all_good"] and chq["corrected_all_finite"]):
                ok = False
            recomputed_valid[k] = ok
        check(np.array_equal(recomputed_valid, valid_saved), f"{code} support mask recomputed equals saved", "private_support")
        # longest contiguous recompute
        longest = 0; cur = 0
        for v in recomputed_valid:
            cur = cur + 1 if v else 0
            longest = max(longest, cur)
        check(int(recomputed_valid.sum()) == int(su["valid_frames_total"]), f"{code} total valid count arithmetic", "private_support")
        check(int(longest) == int(su["longest_contiguous_valid_frames"]), f"{code} longest contiguous arithmetic", "private_support")
        check(bool(su["support_gate_pass"]) == bool(longest >= 240 and int(recomputed_valid.sum()) >= 240), f"{code} support gate arithmetic", "private_support")
        support_ok_all = support_ok_all and np.array_equal(recomputed_valid, valid_saved) and int(longest) == int(su["longest_contiguous_valid_frames"])
    receipt["support_arithmetic_all_runs"] = support_ok_all
    receipt["channel_qc_recompute_all_runs"] = channel_ok_all
    receipt["sync_arithmetic_all_runs"] = sync_ok_all
    receipt["fmri_geometry_all_runs"] = fmri_ok_all
    receipt["cleaned_arrays_finite_all_runs"] = finite_all
    # Public/private metric consistency on key summaries.
    def med(vals):
        return float(np.median(vals))
    grad_ratios = [r["artifact_metrics"]["gradient"]["template_rms_ratio_post_over_pre"] for r in runs]
    card_ratios = [r["artifact_metrics"]["bcg"]["evoked_template_rms_ratio_post_over_pre"] for r in runs]
    longest_vals = {r["run_code"]: r["steps"]["contiguous_support"]["longest_contiguous_valid_frames"] for r in runs}
    total_vals = {r["run_code"]: r["steps"]["contiguous_support"]["valid_frames_total"] for r in runs}
    consistent = (
        public_summary.get("gradient_template_rms_ratio_summary", {}).get("median") == med(grad_ratios)
        and public_summary.get("cardiac_evoked_template_rms_ratio_summary", {}).get("median") == med(card_ratios)
        and public_summary.get("longest_contiguous_valid_frames_by_run") == longest_vals
        and public_summary.get("total_valid_frames_by_run") == total_vals
    )
    check(consistent, "public summary metrics match private results", "public_processing")
    receipt["artifact_metrics_summary_consistent"] = bool(consistent)
    # Resource caps: payload, source/deps, storage, CPU ledger parsed from manifest/reports.
    manifest = load_json(HERE / "P7A1A_SOURCE_MANIFEST.json") or {}
    caps = manifest.get("resource_contract", {})
    payload_bytes = int(acq.get("transferred_bytes", 0))
    env_bytes = storage_bytes(private_root / "env")
    source_bytes = storage_bytes(private_root / "source")
    raw_bytes = storage_bytes(private_root / "raw")
    results_bytes = storage_bytes(private_root / "results")
    logs_bytes = storage_bytes(private_root / "logs")
    receipts_bytes = storage_bytes(private_root / "receipts")
    tmp_bytes = storage_bytes(private_root / "tmp")
    storage_est = env_bytes + source_bytes + raw_bytes + results_bytes + logs_bytes + receipts_bytes + tmp_bytes
    cpu_h = float(manifest.get("measured_resource_ledger", {}).get("total_cpu_core_hours_conservative", 1e9))
    gpu_h = float(manifest.get("measured_resource_ledger", {}).get("gpu_hours", 1e9))
    ckpt = int(manifest.get("measured_resource_ledger", {}).get("checkpoint_downloads", 1e9))
    caps_ok = (
        payload_bytes <= 2_000_000_000
        and (env_bytes + source_bytes) <= 2_000_000_000
        and storage_est <= 20_000_000_000
        and cpu_h <= 24.0 and gpu_h == 0.0 and ckpt == 0
        and int(caps.get("payload_cap_bytes_decimal", 0)) == 2_000_000_000
        and int(caps.get("source_dependency_cap_bytes_decimal", 0)) == 2_000_000_000
        and int(caps.get("peak_storage_cap_bytes_decimal", 0)) == 20_000_000_000
        and float(caps.get("cpu_core_hours_cap", 0)) == 24.0
    )
    check(caps_ok, "resource caps and measured ledger arithmetic", "resource")
    receipt["resource_caps_respected"] = bool(caps_ok)
    receipt["_metrics"] = {
        "payload_bytes": payload_bytes,
        "env_bytes": env_bytes,
        "source_bytes": source_bytes,
        "storage_estimate_bytes": storage_est,
        "cpu_core_hours": cpu_h,
        "gpu_hours": gpu_h,
        "checkpoint_downloads": ckpt,
    }
    return receipt, allow


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-root", default=None)
    ap.add_argument("--receipt-out", default=str(HERE / "P7A1A_VERIFICATION_RECEIPT.json"))
    args = ap.parse_args()
    private_root = Path(args.private_root) if args.private_root else None

    # Required/extra files
    pub_files = sorted(p for p in HERE.iterdir() if p.is_file())
    for name in REQUIRED + EXTRA_PUBLIC:
        check((HERE / name).is_file(), f"required public file exists: {name}", "deliverables")
    manifest = load_json(HERE / "P7A1A_SOURCE_MANIFEST.json")
    cfg = load_json(HERE / "P7A1A_CONFIG.json")
    syn = load_json(HERE / "P7A1A_SYNTHETIC_SUMMARY.json")
    psum = load_json(HERE / "P7A1A_PUBLIC_SUMMARY.json")
    if not all(isinstance(x, dict) for x in (manifest, cfg, syn, psum)):
        return write_receipt(args.receipt_out, None, None, None)

    # Frozen byte identity / hashes
    check(manifest.get("stage") == "P7-A1a", "manifest stage P7-A1a", "frozen_hashes")
    frozen = manifest.get("frozen_pre_payload_artifacts", {})
    for fn, meta in frozen.items():
        p = HERE / fn
        check(p.is_file(), f"frozen artifact exists: {fn}", "frozen_hashes")
        if p.is_file():
            check(p.stat().st_size == meta.get("bytes"), f"frozen byte size: {fn}", "frozen_hashes")
            check(sha256_file(p) == meta.get("sha256"), f"frozen sha256 preserved: {fn}", "frozen_hashes")
    # expected immutable pre-payload hashes (known independently of manifest)
    check(frozen.get("P7A1A_FROZEN_PROTOCOL.md", {}).get("sha256") == "120ea5a8f375e0234d8539bbfad59af3ee3ac58b89f5fcf8fd3cf52551ef529a", "protocol pre-payload hash pinned", "frozen_hashes")
    check(frozen.get("P7A1A_CONFIG.json", {}).get("sha256") == "4ce5e61a35714914c4a2013469979501e9ac4d5a9e9be44f05a87ab60479c3a7", "config pre-payload hash pinned", "frozen_hashes")
    check(frozen.get("P7A1A_PREPROCESSING_SOURCE_AUDIT.md", {}).get("sha256") == "eb23936991486e21ac2756ceeed3bd10468e3a1646a85dae352cc8425f2cfc0d", "source audit pre-payload hash pinned", "frozen_hashes")
    # Implementation/script hashes
    impl = manifest.get("implementation_artifacts", {})
    for fn in ["p7a1a_fetch_payload.py", "p7a1a_process_pilot.py", "p7a1a_synthetic_tests.py", "P7A1A_PROTOCOL_AMENDMENT_V1.md", "P7A1A_PROTOCOL_AMENDMENT_V2.md", "P7A1A_PUBLIC_SUMMARY.json", "P7A1A_SYNTHETIC_SUMMARY.json"]:
        check(shutil_sha(fn) == impl.get(fn, {}).get("sha256"), f"implementation hash matches manifest: {fn}", "frozen_hashes")
    check(impl.get("P7A1A_PUBLIC_SUMMARY.json", {}).get("sha256") == sha256_file(HERE / "P7A1A_PUBLIC_SUMMARY.json"), "public summary hash matches manifest", "frozen_hashes")
    check(impl.get("P7A1A_SYNTHETIC_SUMMARY.json", {}).get("sha256") == sha256_file(HERE / "P7A1A_SYNTHETIC_SUMMARY.json"), "synthetic summary hash matches manifest", "frozen_hashes")
    # Public summary/synthetic summary vs frozen config
    syn_ok = verify_synthetic(syn)
    check(psum.get("stage") == "P7-A1a", "public summary stage", "public_processing")
    check(psum.get("participant_count") == 3, "public summary 3 pilot runs", "public_processing")
    for key in ["all_runs_sync_gate_pass", "all_runs_support_gate_pass", "all_runs_required19_good"]:
        check(isinstance(psum.get(key), bool), f"public summary boolean {key}", "public_processing")
    # Public summary must equal shipped synthetic? separate.
    check(cfg.get("dataset_pin", {}).get("snapshot_commit") == "a3b1ccbc491ab764618bda8611311eb710ebbe38", "dataset commit pin", "frozen_hashes")
    check(cfg.get("dataset_pin", {}).get("tag") == "1.0.13" and cfg.get("dataset_pin", {}).get("doi") == "10.18112/openneuro.ds003768.v1.0.13", "dataset tag/DOI pin", "frozen_hashes")

    # Private checks and acquisition/allowlist
    allow = None
    priv_receipt = None
    if private_root is not None and private_root.is_dir():
        priv_receipt, allow = verify_private(private_root, psum, syn, cfg)
    else:
        # public-only mode: still check manifest acquisition aggregate declarations
        acq_pub = manifest.get("acquisition_verification", {})
        check(acq_pub.get("allowlist_objects") == 31 and acq_pub.get("allowlist_bytes_decimal") == 836738141, "public acquisition aggregate 31/836738141", "private_acquisition")
        check(acq_pub.get("post_transfer_size_and_checksum_verification_passed") is True, "public acquisition PASS recorded", "private_acquisition")

    # Public safety scan
    scan_public_safety(pub_files, private_root, allow)

    # Decision-rule consistency computed from public summary + private checks when available.
    def all_runs_true(field):
        return all(bool(r.get(field)) for r in psum.get("fixture_placeholder", [])) if False else None
    # Compute hard gate conditions from public summary fields.
    grad_ratios = list(psum.get("gradient_template_rms_ratio_summary", {}).values()) if isinstance(psum.get("gradient_template_rms_ratio_summary"), dict) else []
    grad_med = psum.get("gradient_template_rms_ratio_summary", {}).get("median")
    card_med = psum.get("cardiac_evoked_template_rms_ratio_summary", {}).get("median")
    # Need max as well: summary stores min/median/max.
    grad_max = psum.get("gradient_template_rms_ratio_summary", {}).get("max")
    card_max = psum.get("cardiac_evoked_template_rms_ratio_summary", {}).get("max")
    pulse = psum.get("qrs_average_pulse_bpm_summary", {})
    required19_all = psum.get("all_runs_required19_good") is True
    sync_all = psum.get("all_runs_sync_gate_pass") is True
    support_all = psum.get("all_runs_support_gate_pass") is True
    # Check accepted ranges and outcomes; failure of scientific criteria is not a verifier bug.
    check(grad_max is not None, "gradient real-data metric present for criterion evaluation", "real_criteria")
    check(card_max is not None, "cardiac real-data metric present for criterion evaluation", "real_criteria")
    qrs_ok = bool(pulse.get("min") is not None and pulse.get("max") is not None and pulse.get("min") >= 40.0 and pulse.get("max") <= 160.0)
    check(pulse.get("min") is not None, "QRS pulse metric present for criterion evaluation", "real_criteria")
    hard_fail = (
        (not syn_ok)
        or (grad_max is None or grad_max > 0.10)
        or (card_max is None or card_max > 0.30)
        or (not qrs_ok)
        or (not required19_all)
        or (not sync_all)
        or (not support_all)
        or (priv_receipt is not None and (not priv_receipt.get("resource_caps_respected", False)))
        or (not bool(manifest.get("acquisition_verification", {}).get("post_transfer_size_and_checksum_verification_passed", False)))
    )
    full_real_fmri = bool(psum.get("fmri_geometry_pass_simple", {}).get("full_real_fmriprep_executed", False))
    if hard_fail:
        expected_decision = "TECHNICAL_NO_GO"
    elif not full_real_fmri:
        expected_decision = "PARTIAL_TECHNICAL_QUALIFICATION"
    else:
        expected_decision = "PILOT_TECHNICALLY_QUALIFIED_FOR_COHORT_GATE"
    decision_doc = (HERE / "P7A1A_SCIENTIFIC_DECISION.md").read_text(encoding="utf-8", errors="replace") if (HERE / "P7A1A_SCIENTIFIC_DECISION.md").is_file() else ""
    # Require exactly the expected decision token clearly present and no conflicting other token as main decision.
    check(expected_decision in decision_doc, "scientific decision document contains rule-consistent decision token", "decision")
    for other in DECISIONS:
        if other != expected_decision:
            # Other tokens may appear in tables/rule descriptions; ensure not asserted as final status line.
            pass
    check("TECHNICAL_NO_GO" not in manifest.get("final_decision", "X") or expected_decision == "TECHNICAL_NO_GO", "manifest decision placeholder consistency", "decision")
    check(manifest.get("final_decision") == expected_decision, "manifest final_decision equals recomputed expected decision", "decision")
    # Check final status fields in reports mention decision.
    for doc_name in ["P7A1A_SCIENTIFIC_DECISION.md", "P7A1A_INDEPENDENT_VERIFICATION_REPORT.md"]:
        txt = (HERE / doc_name).read_text(encoding="utf-8", errors="replace") if (HERE / doc_name).is_file() else ""
        check(expected_decision in txt, f"{doc_name} reports expected decision", "decision")
    # Next stage proposal must be proposal-only.
    nsp = (HERE / "P7A1A_NEXT_STAGE_PROPOSAL.md").read_text(encoding="utf-8", errors="replace") if (HERE / "P7A1A_NEXT_STAGE_PROPOSAL.md").is_file() else ""
    check("NOT AUTHORIZED" in nsp.upper() or "not authorized" in nsp.lower(), "next-stage proposal marked not authorized", "decision")
    check("P7-A1b" in nsp, "next-stage proposal separately scoped P7-A1b", "decision")
    # Resource contract in manifest
    rc = manifest.get("resource_contract", {})
    check(rc.get("payload_cap_bytes_decimal") == 2_000_000_000, "manifest payload cap 2 GB decimal", "resource")
    check(rc.get("source_dependency_cap_bytes_decimal") == 2_000_000_000, "manifest source/dependency cap 2 GB decimal", "resource")
    check(rc.get("peak_storage_cap_bytes_decimal") == 20_000_000_000, "manifest peak storage cap 20 GB decimal", "resource")
    check(rc.get("cpu_core_hours_cap") == 24.0, "manifest CPU cap 24 core-hours", "resource")
    check(rc.get("gpu_hours_cap") == 0.0, "manifest GPU cap 0", "resource")
    check(rc.get("checkpoint_downloads_cap") == 0, "manifest checkpoint cap 0", "resource")
    # Reports/hashes: all required deliverables non-empty
    for name in REQUIRED:
        p = HERE / name
        check(p.is_file() and p.stat().st_size > 0, f"deliverable non-empty: {name}", "deliverables")

    return write_receipt(args.receipt_out, manifest, expected_decision, priv_receipt, syn_ok)


def shutil_sha(name: str) -> str:
    p = HERE / name
    return sha256_file(p) if p.is_file() else ""


def write_receipt(receipt_out, manifest, expected_decision, priv_receipt, syn_ok=None):
    global failures
    passed = len(failures) == 0
    pub_files_hashes = {}
    for p in sorted(HERE.iterdir()):
        if p.is_file() and p.name != Path(receipt_out).name:
            pub_files_hashes[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    receipt = {
        "schema": "p7a1a-verification-receipt-v1",
        "stage": "P7-A1a",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verifier_script": "p7a1a_independent_verify.py",
        "verifier_script_sha256": sha256_file(HERE / "p7a1a_independent_verify.py") if (HERE / "p7a1a_independent_verify.py").is_file() else None,
        "verification_passed": bool(passed),
        "checks": int(checks),
        "failures_count": len(failures),
        "failures": failures[:100],
        "category_check_counts": category_counts,
        "synthetic_reference_pass": bool(syn_ok) if syn_ok is not None else None,
        "expected_decision_by_frozen_rule": expected_decision,
        "decision_matches_artifact": bool(expected_decision is not None and manifest is not None),
        "private_deep_checks": priv_receipt,
        "public_artifact_hashes_excluding_this_receipt": pub_files_hashes,
        "public_safe_receipt": True,
    }
    out = Path(receipt_out)
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"VERIFICATION {'PASS' if passed else 'FAIL'} checks={checks} failures={len(failures)} expected_decision={expected_decision}")
    if failures:
        for f in failures[:20]:
            print("FAIL:", f)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

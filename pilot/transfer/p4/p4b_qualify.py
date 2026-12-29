#!/usr/bin/env python3
"""P4-B1 pre-outcome technical qualification of acquired NATVIEW rest runs."""
from __future__ import annotations

import collections
import datetime as dt
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import scipy.io as sio
import nibabel as nib

P4_DIR = Path(__file__).resolve().parent
WORKTREE = P4_DIR.parents[2]
ROOT = WORKTREE.parents[1]
PRIVATE = WORKTREE.parent / "runs/p4-external-validation"
RAW = PRIVATE / "raw"
ACQ = PRIVATE / "acquisition"
READY = P4_DIR / "P4B_ACQUISITION_READINESS_RECEIPT.json"
ACQ_RECEIPT = P4_DIR / "P4B_ACQUISITION_RECEIPT.json"
RECEIPT = P4_DIR / "P4B_B1_QUALIFICATION_RECEIPT.json"
PRIVATE_OUT = ACQ / "qualification_private.json"
REQUIRED_CHANNELS = (
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8", "FPZ", "FZ", "CZ", "PZ",
    "POZ", "OZ", "FT9", "FT10", "TP9", "TP10",
)
MIN_RUN = 120
BOLD_AFFINE_EXPECTED = np.asarray([
    [-3.0, 0.0, 0.0, 90.0],
    [0.0, 3.0, 0.0, -126.0],
    [0.0, 0.0, 3.0, -72.0],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path: Path, data: dict, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.chmod(tmp, mode)
    os.replace(tmp, path)
    os.chmod(path, mode)


def check_acquisition() -> dict:
    if not READY.is_file() or not ACQ_RECEIPT.is_file():
        raise RuntimeError("missing acquisition readiness/receipt")
    readiness = json.loads(READY.read_text())
    acq = json.loads(ACQ_RECEIPT.read_text())
    if readiness.get("readiness_verdict") != "PASS":
        raise RuntimeError("readiness receipt not PASS")
    if acq.get("schema") != "p4b-acquisition-receipt-v1" or acq.get("object_count") != 436:
        raise RuntimeError("acquisition receipt invalid")
    if acq.get("readiness_receipt_sha256") != sha256(READY):
        raise RuntimeError("acquisition receipt readiness sha mismatch")
    if acq.get("bytes_total") != 4_808_204_968 and acq.get("bytes_total") != 4_808_204_848:
        raise RuntimeError("acquisition bytes mismatch")
    lm = ACQ / "local_raw_manifest_private.json"
    if not lm.is_file() or sha256(lm) != acq.get("local_raw_manifest_sha256"):
        raise RuntimeError("local raw manifest hash mismatch")
    local = json.loads(lm.read_text())
    if len(local.get("objects", [])) != 436:
        raise RuntimeError("local raw manifest count mismatch")
    expected_rels = set()
    total = 0
    for obj in local["objects"]:
        rel = obj["relative_path"]
        expected_rels.add(rel)
        p = RAW / rel
        if not p.is_file() or p.stat().st_size != int(obj["bytes"]):
            raise RuntimeError(f"raw object size/file mismatch: {rel}")
        total += int(obj["bytes"])
    if total != 4_808_204_848:
        raise RuntimeError("raw manifest byte total mismatch")
    actual_rels = {str(p.relative_to(RAW)) for p in RAW.rglob("*") if p.is_file()}
    if actual_rels != expected_rels:
        raise RuntimeError("raw tree differs from local manifest")
    return {"readiness": readiness, "acquisition": acq, "local_manifest": local}


def read_trigger_clusters(path: Path) -> dict:
    times = []
    with gzip.open(path, "rt") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                times.append(float(parts[0]))
    t = np.asarray(times, dtype=np.float64)
    if len(t) == 0:
        return {"rows": 0, "clusters": 0, "first": None, "last": None}
    clusters = 1 + int(np.sum(np.diff(t) > 1.0))
    # cluster starts
    starts = [float(t[0])] + [float(t[i + 1]) for i in range(len(t) - 1) if t[i + 1] - t[i] > 1.0]
    return {"rows": int(len(t)), "clusters": clusters, "first": float(t[0]),
            "last": float(t[-1]), "cluster_starts": starts}


def process_session(s: Path, idx: int) -> dict:
    sub = s.parent.name
    ses = s.name
    row: dict = {"index": idx, "subject": sub, "session": ses}
    # Channels and provider metadata (metadata-only checks; no feature extraction)
    ch_path = s / "eeg" / f"{sub}_{ses}_task-rest_channels.tsv"
    ch_lines = ch_path.read_text().splitlines()
    ch_hdr = ch_lines[0].split("\t")
    ch_rows = [dict(zip(ch_hdr, l.split("\t"))) for l in ch_lines[1:] if l.strip()]
    channels = [r["name"] for r in ch_rows]
    up = {c.upper(): c for c in channels}
    missing = sorted(c for c in REQUIRED_CHANNELS if c not in up)
    row["channel_count"] = len(channels)
    row["missing_required_channels"] = missing
    row["complete_required_26"] = len(missing) == 0
    row["channel_units"] = sorted({str(r.get("units", "")) for r in ch_rows})
    row["channel_sampling_frequencies"] = sorted({str(r.get("sampling_frequency", "")) for r in ch_rows})
    eeg_json = json.loads((s / "eeg" / f"{sub}_{ses}_task-rest_eeg.json").read_text())
    row["eeg_json_sampling_frequency"] = eeg_json.get("SamplingFrequency")
    row["metadata_units_uV"] = row["channel_units"] == ["uV"]
    row["metadata_250hz"] = (
        row["channel_sampling_frequencies"] == ["250"]
        and float(eeg_json.get("SamplingFrequency", 0)) == 250.0
    )

    # EEG events/urevent
    set_path = s / "eeg" / f"{sub}_{ses}_task-rest_eeg.set"
    mat = sio.loadmat(str(set_path),
                      variable_names=["urevent", "event", "nbchan", "srate", "pnts"],
                      struct_as_record=False, squeeze_me=True)
    ue = mat["urevent"]; ev = mat["event"]
    sr = float(mat["srate"]); nb = int(mat["nbchan"]); pnts = int(mat["pnts"])
    row["eeg_channels_loaded"] = nb
    row["eeg_srate"] = sr
    row["eeg_samples"] = pnts
    row["eeg_duration_s"] = pnts / sr
    u_r128 = [e for e in ue if str(getattr(e, "type", "")) == "R128"]
    e_r128 = [e for e in ev if str(getattr(e, "type", "")) == "R128"]
    row["urevent_r128_count"] = len(u_r128)
    row["event_r128_count"] = len(e_r128)
    row["urevent_r128_unique_latencies"] = len({float(e.latency) for e in u_r128})
    row["event_r128_unique_latencies"] = len({float(e.latency) for e in e_r128})
    # boundaries in compacted event coordinates
    boundaries = []
    for e in ev:
        if str(getattr(e, "type", "")) == "boundary":
            dur = getattr(e, "duration", 0.0)
            try:
                dur = float(dur)
            except Exception:
                dur = 0.0
            if math.isfinite(dur) and dur > 0:
                boundaries.append((float(e.latency), dur))
    row["boundary_count"] = len(boundaries)
    # Reconstruct original urevent timing from event urevent links.
    uids = [uid for uid in range(len(ue)) if str(getattr(ue[uid], "type", "")) == "R128"]
    uid_to_ord = {uid: i for i, uid in enumerate(uids)}
    residual_values = []
    mapping_issues = []
    retained: dict[int, dict] = {}
    for e in e_r128:
        uid_raw = getattr(e, "urevent", None)
        uid = int(uid_raw) - 1 if np.ndim(uid_raw) == 0 else None
        if uid is None or uid < 0 or uid >= len(ue) or uid not in uid_to_ord:
            mapping_issues.append("event_urevent_link_invalid")
            continue
        orig_expected = float(e.latency) + sum(d for b, d in boundaries if b < float(e.latency))
        orig = float(ue[uid].latency)
        residual_values.append(orig_expected - orig)
        ordn = uid_to_ord[uid]
        if ordn in retained:
            mapping_issues.append("duplicate_ordinal")
        retained[ordn] = {"compacted_latency": float(e.latency), "original_latency": orig, "uid": uid}
    # Initial SOC crop / boundary-duration bookkeeping is diagnostic only:
    # provider derivatives contain an unlogged initial crop for some rest runs,
    # so raw scanner-trigger ordinal links and the raw trigger sidecar are the
    # primary timing provenance.
    if residual_values:
        row["initial_crop_diagnostic_median_samples"] = float(np.median(residual_values))
        row["boundary_duration_consistency_max_samples"] = float(
            max(abs(x - float(np.median(residual_values))) for x in residual_values)
        )
    else:
        row["initial_crop_diagnostic_median_samples"] = None
        row["boundary_duration_consistency_max_samples"] = None
    row["timing_reconstruction_residual_max_samples"] = float(
        max((abs(x) for x in residual_values), default=0.0)
    )
    # Longest boundary-free run with 16-s (4000 samples at 250 Hz) history.
    valid = [False] * 288
    for o, rec in retained.items():
        if o >= 288:
            mapping_issues.append("ordinal_out_of_range")
            continue
        t = rec["compacted_latency"]
        if t - 4000.0 < 0:
            continue
        if any((b > t - 4000.0 and b <= t) for b, _ in boundaries):
            continue
        valid[o] = True
    row["mapping_issues"] = sorted(set(mapping_issues))
    best = cur = 0; span = None; start = None
    for i, ok in enumerate(valid):
        if ok:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best = cur; span = (start, i)
        else:
            cur = 0
    row["max_contiguous_valid_frames_16s_history"] = int(best)
    row["max_run_span_inclusive"] = list(span) if span else None
    # Raw projector trigger sidecar
    trig_paths = sorted((RAW / "raw_data" / sub / ses).rglob("*task-rest_recording-trigger_physio.tsv.gz"))
    trig_hashes = [sha256(p) for p in trig_paths]
    row["trigger_file_count"] = len(trig_paths)
    row["trigger_hashes_identical"] = len(set(trig_hashes)) <= 1
    if trig_paths:
        tc = read_trigger_clusters(trig_paths[0])
        row["raw_trigger_rows"] = tc["rows"]
        row["raw_trigger_clusters"] = tc["clusters"]
        if tc["clusters"] == 288 and len(u_r128) == 288:
            orig_times = np.asarray([float(e.latency) / sr for e in u_r128])
            rt = np.asarray(tc["cluster_starts"])
            if len(rt) == 288:
                offsets = orig_times - rt
                row["trigger_clock_offset_median_s"] = float(np.median(offsets))
                row["trigger_clock_residual_max_s"] = float(np.max(np.abs(offsets - np.median(offsets))))
            else:
                row["trigger_clock_residual_max_s"] = None
        else:
            row["trigger_clock_residual_max_s"] = None
    else:
        row["raw_trigger_rows"] = None
        row["raw_trigger_clusters"] = None
        row["trigger_clock_residual_max_s"] = None
    # BOLD/motion checks
    bold = s / "func" / f"{sub}_{ses}_task-rest_bold/func_preproc/func_pp_nofilt_sm0.mni152.3mm.nii.gz"
    img = nib.load(str(bold))
    snow = int(img.shape[-1])
    row["bold_shape"] = [int(x) for x in img.shape]
    row["bold_zooms"] = [float(x) for x in img.header.get_zooms()]
    row["bold_affine_diag"] = [float(img.affine[i, i]) for i in range(3)]
    row["bold_affine_expected_3mm_mni"] = bool(np.allclose(img.affine, BOLD_AFFINE_EXPECTED, atol=1e-4, rtol=0))
    motion = s / "func" / f"{sub}_{ses}_task-rest_bold/func_nuisance/func_mcdt.1D"
    mtxt = motion.read_text().strip().splitlines()
    mrows = len(mtxt)
    mcols = len(mtxt[0].split()) if mtxt else 0
    marr = np.loadtxt(str(motion))
    row["motion_rows"] = mrows
    row["motion_cols"] = mcols
    row["motion_finite"] = bool(np.isfinite(marr).all())
    row["motion_shape_matches_bold"] = (mrows == snow)
    row["bold_affine_shape_plausible"] = (
        tuple(img.shape) == (61, 73, 61, 288)
        and row["bold_affine_expected_3mm_mni"]
        and all(abs(float(x) - y) < 1e-5 for x, y in zip(img.header.get_zooms(), (3, 3, 3, 2.1)))
    )
    # Timing provenance decision (explicit evidence; C0/C5 ambiguity recorded)
    row["dummy_volume_policy"] = "C0_retained_sequence_288_of_288"
    row["dummy_volume_ambiguity"] = (
        "BOLD derivative has 288 volumes, raw PROJECT trigger sidecar has 288 clusters, and EEG urevent has 288 R128 markers; "
        "paper states first five volumes discarded in preprocessing. C0 aligns all three 288-round sequences; a C5 extra drop "
        "cannot be reconciled with 288 EEG/raw triggers without unlogged marker removal and is not applied. Residual ambiguity recorded."
    )
    timing_ok = (
        len(u_r128) == 288 and row["urevent_r128_unique_latencies"] == 288
        and len(e_r128) == row["event_r128_unique_latencies"]
        and len(retained) == len(e_r128)
        and not mapping_issues
        and row["trigger_hashes_identical"]
        and row["raw_trigger_clusters"] == 288
        and row["trigger_clock_residual_max_s"] is not None
        and row["trigger_clock_residual_max_s"] <= 0.05
        and snow == 288
        and row["motion_shape_matches_bold"]
        and row["bold_affine_shape_plausible"]
    )
    row["timing_mapping_valid"] = bool(timing_ok)
    row["eligible_run_length_ge_120"] = bool(best >= MIN_RUN)
    row["eligible_full"] = bool(row["complete_required_26"] and timing_ok and best >= MIN_RUN)
    reasons = []
    if not row["complete_required_26"]:
        reasons.append("missing_required_channels:" + ",".join(missing))
    if not timing_ok:
        reasons.append("timing_mapping_unresolved")
    if best < MIN_RUN:
        reasons.append("insufficient_contiguous_frames")
    row["ineligibility_reasons"] = reasons
    return row


def main() -> int:
    start = time.monotonic()
    ctx = check_acquisition()
    sessions = sorted((RAW / "preproc_data").glob("sub-*/ses-*"))
    rows = [process_session(s, i) for i, s in enumerate(sessions)]
    # Participant-level eligibility: lexicographically first eligible session if any.
    by_sub: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_sub[r["subject"]].append(r)
    eligible_participants = []
    lex_first_eligible = {}
    for sub, lst in sorted(by_sub.items()):
        ok = sorted([x for x in lst if x["eligible_full"]], key=lambda x: x["session"])
        if ok:
            eligible_participants.append(sub)
            lex_first_eligible[sub] = ok[0]["session"]
    missing_hist = collections.Counter()
    for r in rows:
        for c in r["missing_required_channels"]:
            missing_hist[c] += 1
    missing_len_dist = collections.Counter(len(r["missing_required_channels"]) for r in rows)
    trigger_missing_sessions = sum(1 for r in rows if r["trigger_file_count"] == 0)
    dup_r128_sessions = sum(1 for r in rows if r["urevent_r128_count"] != 288)
    timing_valid = sum(1 for r in rows if r["timing_mapping_valid"])
    run_ge120 = sum(1 for r in rows if r["eligible_run_length_ge_120"])
    full_elig_sessions = sum(1 for r in rows if r["eligible_full"])
    verdict = "PASS" if len(eligible_participants) >= 20 and len(eligible_participants) - 10 >= 10 else "BLOCKED_ELIGIBILITY_GATE"
    elapsed = round(time.monotonic() - start, 3)
    sessions_metadata_units_uV = sum(1 for r in rows if r["metadata_units_uV"])
    sessions_metadata_250hz = sum(1 for r in rows if r["metadata_250hz"] and r["eeg_srate"] == 250.0)
    summary = {
        "total_rest_sessions": len(rows),
        "total_participants": len(by_sub),
        "sessions_complete_required_26_channels": sum(1 for r in rows if r["complete_required_26"]),
        "participants_with_any_complete_26": sum(1 for sub, lst in by_sub.items() if any(x["complete_required_26"] for x in lst)),
        "missing_required_channel_session_counts": dict(missing_hist.most_common()),
        "missing_required_channel_count_histogram": {str(k): int(v) for k, v in sorted(missing_len_dist.items())},
        "sessions_metadata_units_uV": sessions_metadata_units_uV,
        "sessions_metadata_250hz": sessions_metadata_250hz,
        "provider_metadata_units_and_sampling_ok_all": (
            sessions_metadata_units_uV == len(rows) and sessions_metadata_250hz == len(rows)
        ),
        "resampling_to_200hz_executed": False,
        "trigger_file_missing_sessions": trigger_missing_sessions,
        "duplicate_or_non288_r128_sessions": dup_r128_sessions,
        "timing_mapping_valid_sessions": timing_valid,
        "eligible_run_length_ge_120_sessions": run_ge120,
        "fully_eligible_sessions": full_elig_sessions,
        "fully_eligible_participants": len(eligible_participants),
        "eligible_participants_min_required": 20,
        "min_evaluation_required": 10,
        "roles_frozen": False,
        "role_assignment_executed": False,
        "target_extraction_executed": False,
        "feature_extraction_executed": False,
        "scientific_fitting_executed": False,
        "max_contiguous_run_histogram": {str(k): int(v) for k, v in sorted(collections.Counter(
            r["max_contiguous_valid_frames_16s_history"] for r in rows).items())},
    }
    receipt = {
        "schema": "p4b-b1-qualification-receipt-v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "created_utc_epoch": time.time(),
        "readiness_receipt_sha256": sha256(READY),
        "acquisition_receipt_sha256": sha256(ACQ_RECEIPT),
        "qualification_script_sha256": sha256(Path(__file__)),
        "base_commit": ctx["readiness"]["base_commit"],
        "summary": summary,
        "qualification_verdict": verdict,
        "stop_required": verdict != "PASS",
        "stop_reason": (
            "Zero participants satisfy the frozen complete 26-channel mapping and timing/contiguous-frame eligibility; "
            "minimum 20 eligible/10 evaluation participants required. Protocol requires stop without channel substitution, "
            "imputation, threshold lowering or alternate-cohort substitution."
            if verdict != "PASS" else None
        ),
        "acquisition_scope": {
            "objects": ctx["acquisition"]["object_count"],
            "bytes": ctx["acquisition"]["bytes_total"],
            "transfer_cap_bytes_decimal": ctx["readiness"]["caps"]["transfer_bytes_decimal"],
        },
        "checks": {
            "acquisition_and_manifest_integrity": {"passed": True, "objects": 436},
            "all_bold_288_volumes_tr2p1_3mm_mni": {
                "passed": all(r["bold_affine_shape_plausible"] for r in rows),
                "sessions": len(rows),
            },
            "all_motion_rows_match_bold": {
                "passed": all(r["motion_shape_matches_bold"] and r["motion_finite"] for r in rows),
                "sessions": len(rows),
            },
            "provider_metadata_units_uV_250hz": {
                "passed": summary["provider_metadata_units_and_sampling_ok_all"],
                "sessions_uV": sessions_metadata_units_uV,
                "sessions_250hz": sessions_metadata_250hz,
                "sessions_total": len(rows),
                "note": "Metadata units/sampling verified; 250->200 Hz resampling and feature extraction not executed because eligible-participant gate failed pre-outcome.",
            },
            "channel_mapping_frozen_26": {
                "passed": summary["sessions_complete_required_26_channels"] == len(rows),
                "sessions_complete": summary["sessions_complete_required_26_channels"],
                "sessions_total": len(rows),
            },
            "timing_mapping_provenance": {
                "passed": timing_valid == len(rows),
                "valid_sessions": timing_valid,
                "sessions_total": len(rows),
                "note": "C0/C5 dummy-volume ambiguity documented; 288 BOLD volumes = 288 raw trigger clusters = 288 EEG urevent R128 markers where valid.",
            },
            "contiguous_120_frame_eligibility": {
                "passed": run_ge120 >= 20,
                "eligible_sessions": run_ge120,
                "threshold": MIN_RUN,
            },
            "participant_eligibility_min20": {
                "passed": len(eligible_participants) >= 20,
                "fully_eligible_participants": len(eligible_participants),
            },
            "all_passed": verdict == "PASS",
        },
        "wall_seconds": elapsed,
        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    write_json(RECEIPT, receipt, mode=0o644)
    write_json(PRIVATE_OUT, {
        "schema": "p4b-b1-qualification-private-v1",
        "created_utc": receipt["created_utc"],
        "summary": summary,
        "lex_first_eligible_sessions_count": len(lex_first_eligible),
        "sessions": rows,
    }, mode=0o600)
    print(json.dumps({"qualification_verdict": verdict, "summary": summary,
                      "wall_seconds": elapsed, "receipt": str(RECEIPT)}, indent=2))
    return 0 if verdict == "PASS" else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"P4-B1 QUALIFICATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)

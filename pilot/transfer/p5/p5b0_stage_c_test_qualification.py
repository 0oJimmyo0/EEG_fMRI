"""P5-B0-R Stage C — locked-test EEG-only technical qualification/extraction.

Production path uses the dedicated p5b1_production_loader on authorized EEG
source objects only.  It never opens/decodes BOLD target sources, never creates
a target archive and never scores outcomes.  Production calls fail closed
without the future P5-B1 authorization/readiness/provenance chain.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

P5_DIR = Path(__file__).resolve().parent
if str(P5_DIR) not in sys.path:
    sys.path.insert(0, str(P5_DIR))

from p5b0_guard import (
    json_read,
    require_future_authorization,
    sha256_file,
    write_json,
)
from p5b0r_provenance import safe_private_file
from p5b1_production_loader import (
    ProductionLoaderError,
    extract_eeg_records,
)


class StageCQualificationError(RuntimeError):
    """Predeclared technical QA failure; no participant/scan substitution."""


def _write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> tuple[str, int]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial.npz")
    with temp.open("wb") as stream:
        np.savez(stream, **{k: np.asarray(v) for k, v in arrays.items()})
    os.chmod(temp, 0o400)
    os.replace(temp, path)
    os.chmod(path, 0o400)
    return sha256_file(path), int(path.stat().st_size)


def _feature_support(cfg: Mapping[str, Any]) -> list[int]:
    lo, hi = (int(x) for x in cfg["support_frames_inclusive"])
    return list(range(lo, hi + 1))


def validate_records(
    records: Sequence[Mapping[str, Any]],
    allowlist_scan_ids: Sequence[str],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate all 8 EEG-only records; reject any target material/fields."""
    allow = tuple(str(s) for s in allowlist_scan_ids)
    if len(allow) != 8 or len(set(allow)) != 8:
        raise PermissionError("allowlist must contain 8 unique locked-test scans")
    if len(records) != 8:
        raise StageCQualificationError("exactly 8 locked-test EEG records must be supplied")
    allowed_people = {s.split("-", 1)[0] for s in allow}
    if len(allowed_people) != 5:
        raise PermissionError("allowlist must contain 5 unique participants")
    expected_people = sorted(allowed_people)
    seen: set[str] = set()
    frame_count = int(cfg["frame_count_per_scan"])
    dims = {str(k): int(v) for k, v in cfg["feature_dimensions"].items()}
    support = _feature_support(cfg)
    if support and (min(support) < 0 or max(support) >= frame_count):
        raise StageCQualificationError("support indices outside frame count")
    channels_expected = [str(x) for x in cfg["source_contract"]["channels"]]
    channel_digest_expected = str(cfg["source_contract"]["channel_order_sha256"])
    trigger_step = int(cfg["source_contract"]["eeg_contract"].get("trigger_step_samples", 420))
    trigger_atol = int(cfg["source_contract"]["eeg_contract"].get("trigger_step_atol", 2))
    failures: list[str] = []
    scan_rows: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, Mapping):
            failures.append("record_not_mapping")
            continue
        # Stage C must never carry target/outcome material.
        if any(str(k).lower() in ("target", "bold", "outcome") for k in rec.keys()):
            failures.append("target_material_in_stage_c_record")
        scan_id = str(rec.get("scan_id", ""))
        person = str(rec.get("participant", ""))
        if scan_id not in allow:
            failures.append("scan_not_in_allowlist")
        if not scan_id or not scan_id.startswith(person + "-scan"):
            failures.append("scan_participant_identity_mismatch")
        if person not in allowed_people:
            failures.append("participant_not_in_allowlist")
        if scan_id in seen:
            failures.append("duplicate_scan")
        seen.add(scan_id)
        frames = np.asarray(rec.get("frames"))
        triggers = np.asarray(rec.get("triggers"))
        if frames.shape != (frame_count,) or triggers.shape != (frame_count,):
            failures.append("frame_or_trigger_length")
        elif not np.issubdtype(frames.dtype, np.integer) or not np.issubdtype(triggers.dtype, np.integer):
            failures.append("frame_trigger_noninteger")
        elif np.any(np.diff(frames) != 1) or not np.all(np.diff(triggers) > 0):
            failures.append("frame_trigger_order")
        elif not np.allclose(np.diff(triggers), trigger_step, atol=trigger_atol, rtol=0):
            failures.append("trigger_spacing")
        try:
            source_trigger_count = int(rec.get("source_trigger_count", -1))
        except Exception:
            source_trigger_count = -1
        if source_trigger_count < frame_count:
            failures.append("source_trigger_count_invalid")
        channels = [str(x) for x in rec.get("channels", [])] if isinstance(rec.get("channels"), (list, tuple)) else []
        if channels != channels_expected:
            failures.append("electrode_order_invalid")
        else:
            ch_digest = hashlib.sha256(
                json.dumps(channels, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            if ch_digest != channel_digest_expected:
                failures.append("electrode_order_digest_invalid")
        feats = rec.get("features", {})
        if not isinstance(feats, Mapping):
            failures.append("missing_features")
        else:
            for fam, dim in dims.items():
                if fam not in feats:
                    failures.append(f"missing_feature_{fam}")
                    continue
                arr = np.asarray(feats[fam])
                if arr.shape != (frame_count, dim) or not np.isfinite(arr).all():
                    failures.append(f"feature_shape_or_finite_{fam}")
        scan_rows.append({
            "scan_id": scan_id,
            "participant": person,
            "frames": frames,
            "triggers": triggers,
            "source_trigger_count": int(source_trigger_count),
            "channels": channels,
            "features": {fam: np.asarray(feats[fam]) for fam in dims}
            if isinstance(feats, Mapping) and all(fam in feats for fam in dims) else None,
        })
    if seen != set(allow):
        failures.append("allowlist_coverage_incomplete")
    if sorted({str(r.get("participant", "")) for r in records if r.get("participant")}) != expected_people:
        failures.append("participant_coverage_mismatch")
    if failures:
        codes = list(dict.fromkeys(failures))
        raise StageCQualificationError("Stage C EEG technical QA failed: " + ",".join(codes))
    return {
        "scan_rows": scan_rows,
        "counts": {
            "scans": len(scan_rows),
            "participants": 5,
            "frame_count_per_scan": frame_count,
            "support_frame_count": len(support),
        },
        "checks": {
            "technical_qa": True,
            "eeg_only_source_read": True,
            "target_source_opened": False,
            "target_values_decoded": False,
            "target_archive_created": False,
            "outcome_dependent_exclusions": False,
            "channel_order_locked": True,
            "trigger_spacing_verified": True,
            "frame_indices_verified": True,
            "support_bounds_verified": True,
        },
    }


def run_stage_c(
    config_path: Path | None = None,
    auth_path: Path | None = None,
    readiness_path: Path | None = None,
    allowlist_path: Path | None = None,
    private_root: Path | None = None,
    source_root: Path | None = None,
    release_metadata_path: Path | None = None,
    cbramod_source_root: Path | None = None,
    cbramod_checkpoint_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    guard = require_future_authorization(
        "C", config_path=config_path, auth_path=auth_path,
        readiness_path=readiness_path, allowlist_path=allowlist_path,
        private_root=private_root,
    )
    cfg = guard["config"]
    allowed_root = Path(guard["private_root"])
    if source_root is None or release_metadata_path is None or cbramod_source_root is None or cbramod_checkpoint_path is None:
        raise PermissionError("Stage C production loader requires source_root, release_metadata_path, cbramod_source_root, cbramod_checkpoint_path")
    release_metadata_path = Path(release_metadata_path)
    if not release_metadata_path.is_file() or release_metadata_path.is_symlink():
        raise PermissionError("Stage C release metadata file missing or symlinked")
    if not Path(source_root).is_dir():
        raise PermissionError("Stage C source root directory missing")
    if output_dir is None:
        out = allowed_root / "stage_c_qualification_output"
    else:
        out = Path(output_dir)
    out = out.resolve()
    if not out.is_relative_to(allowed_root):
        raise PermissionError("Stage C output outside allowed private root")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Stage C output directory must be fresh/empty")
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    trace: list[str] = []
    try:
        records, loader_provenance = extract_eeg_records(
            guard["allowlist_scan_ids"],
            source_root=Path(source_root),
            release_metadata_path=release_metadata_path,
            expected_metadata_sha256=guard["release_metadata_sha256"],
            cfg=cfg,
            cbramod_source_root=Path(cbramod_source_root),
            cbramod_checkpoint_path=Path(cbramod_checkpoint_path),
            trace_callback=lambda event: trace.append(str(event)),
        )
        validated = validate_records(records, guard["allowlist_scan_ids"], cfg)
    except Exception as exc:
        failure = {
            "schema": "p5b0r-stage-c-qualification-failed-private-v1",
            "stage": "C",
            "status": "TECHNICAL_QUALIFICATION_FAILED_OR_BLOCKED",
            "classification": "TECHNICAL_INVALID_OR_BLOCKED",
            "error": f"{type(exc).__name__}: {exc}",
            "config_sha256": guard["config_hash"],
            "allowlist_sha256": guard["allowlist_sha256"],
            "authorization_sha256": sha256_file(guard["authorization_path"]),
            "readiness_sha256": sha256_file(guard["readiness_path"]),
            "evaluation_code_freeze_digest": guard["evaluation_code_freeze_digest"],
            "outcome_dependent_exclusions": False,
            "no_substitution": True,
            "no_silent_rerun_or_replacement": True,
            "production_loader_invoked": True,
            "eeg_source_read_attempted": True,
            "target_source_opened": False,
            "target_values_decoded": False,
            "target_archive_created": False,
            "technical_failure_exposure_recorded": True,
            "role_scope": "locked_test_only",
            "execution_trace": trace,
        }
        write_json(out / "qualification_failed_private.json", failure, mode=0o600)
        raise
    feature_arrays: dict[str, np.ndarray] = {}
    scan_ids: list[str] = []
    participants: list[str] = []
    source_metadata: dict[str, Any] = {}
    records_by_id = {str(r["scan_id"]): r for r in records}
    for row in validated["scan_rows"]:
        sid = row["scan_id"]
        scan_ids.append(sid)
        participants.append(row["participant"])
        feature_arrays[f"frames|{sid}"] = np.asarray(row["frames"], dtype=np.int64)
        feature_arrays[f"triggers|{sid}"] = np.asarray(row["triggers"], dtype=np.int64)
        feature_arrays[f"source_trigger_count|{sid}"] = np.asarray(int(row["source_trigger_count"]), dtype=np.int64)
        for fam, arr in row["features"].items():
            feature_arrays[f"{fam}|{sid}"] = np.asarray(arr)
        rec_private = records_by_id[sid]
        source_metadata[sid] = {
            "eeg_source_checksums": dict(rec_private.get("eeg_source_checksums", {})),
            "source_trigger_count": int(row["source_trigger_count"]),
            "source_samples": int(rec_private.get("source_samples", -1)),
            "source_rate_hz": float(rec_private.get("source_rate_hz", -1.0)),
            "channels_sha256": hashlib.sha256(
                json.dumps(row["channels"], separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
        }
    feature_arrays["scan_ids"] = np.asarray(scan_ids)
    feature_arrays["participants"] = np.asarray(participants)
    feature_path = out / "qualified_test_eeg_features_private.npz"
    feat_sha, feat_bytes = _write_npz(feature_path, feature_arrays)
    receipt = {
        "schema": "p5b0r-stage-c-qualification-receipt-private-v1",
        "stage": "C",
        "status": "TECHNICAL_QUALIFICATION_PASSED_EEG_FEATURES_PACKAGED",
        "config_sha256": guard["config_hash"],
        "allowlist_sha256": guard["allowlist_sha256"],
        "authorization_sha256": sha256_file(guard["authorization_path"]),
        "readiness_sha256": sha256_file(guard["readiness_path"]),
        "evaluation_code_freeze_digest": guard["evaluation_code_freeze_digest"],
        "release_metadata_sha256": guard["release_metadata_sha256"],
        "source_revision": cfg["source_contract"]["dataset_revision"],
        "official_neurobolt_revision": cfg["source_contract"]["official_neurobolt_revision"],
        "channel_order_sha256": cfg["source_contract"]["channel_order_sha256"],
        "feature_archive": {
            "relative_path": feature_path.name,
            "sha256": feat_sha,
            "bytes": feat_bytes,
        },
        "counts": validated["counts"],
        "checks": validated["checks"],
        "feature_members": ["band_power", "pretrained_cbramod"],
        "target_members": [],
        "target_archive_present": False,
        "target_source_opened": False,
        "target_values_decoded": False,
        "production_loader_provenance": loader_provenance,
        "eeg_source_records": source_metadata,
        "execution_trace": trace,
        "role_scope": "locked_test_only",
        "outcome_dependent_exclusions": False,
        "no_substitution": True,
    }
    receipt_path = out / "qualification_receipt_private.json"
    write_json(receipt_path, receipt, mode=0o600)
    receipt = dict(receipt)
    receipt["_receipt_path"] = str(receipt_path.resolve())
    receipt["_receipt_sha256"] = sha256_file(receipt_path)
    return receipt

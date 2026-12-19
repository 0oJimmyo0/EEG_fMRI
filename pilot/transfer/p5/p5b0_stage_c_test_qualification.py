"""P5-B0 Stage C — future locked-test technical qualification and feature extraction.

Implemented and tested on synthetic fixtures only during P5-B0.  Production
calls fail closed before any data access unless a valid future P5-B1
authorization/readiness receipt and exact private locked-test allowlist exist.
This module never touches real locked-test/development data during P5-B0.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

import numpy as np

P5_DIR = Path(__file__).resolve().parent
if str(P5_DIR) not in sys.path:
    sys.path.insert(0, str(P5_DIR))

from p5b0_guard import (
    PRIVATE_ROOT,
    assert_private_path,
    json_read,
    require_future_authorization,
    sha256_file,
    write_json,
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
    if "support_frame_indices" in cfg:
        indices = [int(x) for x in cfg["support_frame_indices"]]
    else:
        lo, hi = (int(x) for x in cfg["support_frames_inclusive"])
        indices = list(range(lo, hi + 1))
    return indices


def validate_records(
    records: Sequence[Mapping[str, Any]],
    allowlist_scan_ids: Sequence[str],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate all 8 locked-test scans; fail closed on any invalid record."""
    allow = tuple(str(s) for s in allowlist_scan_ids)
    if len(allow) != 8 or len(set(allow)) != 8:
        raise PermissionError("allowlist must contain 8 unique locked-test scans")
    if len(records) != 8:
        raise StageCQualificationError("exactly 8 locked-test scans must be supplied")
    allowed_people = {s.split("-", 1)[0] for s in allow}
    if len(allowed_people) != 5:
        raise PermissionError("allowlist must contain 5 unique participants")
    seen: set[str] = set()
    frame_count = int(cfg["frame_count_per_scan"])
    roi_count = int(cfg["roi_count"])
    dims = {str(k): int(v) for k, v in cfg["feature_dimensions"].items()}
    support = _feature_support(cfg)
    if any(i < 0 or i >= frame_count for i in support):
        raise StageCQualificationError("support indices outside frame count")
    failures: list[str] = []
    scan_rows: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, Mapping):
            failures.append("record_not_mapping")
            continue
        scan_id = str(rec.get("scan_id", ""))
        person = str(rec.get("participant", ""))
        role = str(rec.get("role", ""))
        if scan_id not in allow:
            failures.append("scan_not_in_allowlist")
        if role != "locked_test":
            failures.append("role_not_locked_test")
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
        elif not np.allclose(np.diff(triggers), int(cfg.get("trigger_step_samples", 420)),
                             atol=int(cfg.get("trigger_step_atol", 2)), rtol=0):
            failures.append("trigger_spacing")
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
        target = np.asarray(rec.get("target"))
        if target.shape != (frame_count, roi_count) or not np.isfinite(target).all():
            failures.append("target_shape_or_finite")
        scan_rows.append({
            "scan_id": scan_id, "participant": person, "role": role,
            "frames": frames, "triggers": triggers,
            "features": {fam: np.asarray(feats[fam]) for fam in dims} if isinstance(feats, Mapping) and all(fam in feats for fam in dims) else None,
            "target": target,
        })
    if seen != set(allow):
        failures.append("allowlist_coverage_incomplete")
    if len({p for p in (str(r.get("participant", "")) for r in records) if p}) != 5:
        failures.append("participant_coverage_mismatch")
    if failures:
        # Deduplicate while preserving deterministic order for receipt.
        codes = list(dict.fromkeys(failures))
        raise StageCQualificationError("Stage C technical QA failed: " + ",".join(codes))
    return {"scan_rows": scan_rows, "counts": {"scans": len(scan_rows), "participants": 5},
            "checks": {"technical_qa": True, "outcome_dependent_exclusions": False}}


def run_stage_c(
    config_path: Path | None = None,
    auth_path: Path | None = None,
    readiness_path: Path | None = None,
    allowlist_path: Path | None = None,
    private_root: Path | None = None,
    data_loader: Callable[[Sequence[str]], Sequence[Mapping[str, Any]]] | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    guard = require_future_authorization(
        "C", config_path=config_path, auth_path=auth_path,
        readiness_path=readiness_path, allowlist_path=allowlist_path,
        private_root=private_root,
    )
    if data_loader is None:
        raise PermissionError("no locked-test data loader available in P5-B0; Stage C production access fails closed")
    cfg = json_read(guard["config_path"])
    allowed_root = Path(private_root) if private_root is not None else PRIVATE_ROOT
    if output_dir is None:
        out = allowed_root / "stage_c_synthetic_output"
    else:
        out = Path(output_dir)
    out = out.resolve()
    if not out.is_relative_to(allowed_root.resolve()):
        raise PermissionError("Stage C output outside allowed private root")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Stage C output directory must be fresh/empty")
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    loader_invoked = False
    try:
        loader_invoked = True
        records = data_loader(guard["allowlist_scan_ids"])
        validated = validate_records(records, guard["allowlist_scan_ids"], cfg)
    except Exception as exc:
        failure = {
            "schema": "p5b0-stage-c-qualification-failed-private-v1",
            "stage": "C",
            "status": "TECHNICAL_QUALIFICATION_FAILED_OR_BLOCKED",
            "error": f"{type(exc).__name__}: {exc}",
            "config_sha256": guard["config_hash"],
            "allowlist_sha256": guard["readiness"]["allowlist_sha256"],
            "outcome_dependent_exclusions": False,
            "no_substitution": True,
            "no_silent_rerun_or_replacement": True,
            "data_loader_invoked": bool(loader_invoked),
            "technical_failure_exposure_recorded": True,
            "role_scope": "locked_test_only",
        }
        write_json(out / "qualification_failed_private.json", failure, mode=0o600)
        raise
    features_arrays: dict[str, np.ndarray] = {}
    target_arrays: dict[str, np.ndarray] = {}
    scan_ids = []
    participants = []
    for row in validated["scan_rows"]:
        sid = row["scan_id"]
        scan_ids.append(sid)
        participants.append(row["participant"])
        features_arrays[f"frames|{sid}"] = np.asarray(row["frames"])
        features_arrays[f"triggers|{sid}"] = np.asarray(row["triggers"])
        for fam, arr in row["features"].items():
            features_arrays[f"{fam}|{sid}"] = np.asarray(arr)
        target_arrays[f"target|{sid}"] = np.asarray(row["target"])
    features_arrays["scan_ids"] = np.asarray(scan_ids)
    features_arrays["participants"] = np.asarray(participants)
    target_arrays["scan_ids"] = np.asarray(scan_ids)
    target_arrays["participants"] = np.asarray(participants)
    feature_path = out / "qualified_test_features_private.npz"
    target_path = out / "qualified_test_targets_private.npz"
    feat_sha, feat_bytes = _write_npz(feature_path, features_arrays)
    targ_sha, targ_bytes = _write_npz(target_path, target_arrays)
    receipt = {
        "schema": "p5b0-stage-c-qualification-receipt-private-v1",
        "stage": "C",
        "status": "TECHNICAL_QUALIFICATION_PASSED_FEATURES_AND_TARGETS_PACKAGED",
        "config_sha256": guard["config_hash"],
        "allowlist_sha256": guard["readiness"]["allowlist_sha256"],
        "authorization_sha256": sha256_file(guard["authorization_path"]),
        "readiness_sha256": sha256_file(guard["readiness_path"]),
        "feature_archive": {"path": str(feature_path.resolve()), "sha256": feat_sha, "bytes": feat_bytes},
        "target_archive": {"path": str(target_path.resolve()), "sha256": targ_sha, "bytes": targ_bytes},
        "counts": validated["counts"],
        "checks": validated["checks"],
        "feature_members": ["band_power", "pretrained_cbramod"],
        "target_members": ["target"],
        "role_scope": "locked_test_only",
        "outcome_dependent_exclusions": False,
        "no_substitution": True,
    }
    receipt_path = out / "qualification_receipt_private.json"
    write_json(receipt_path, receipt, mode=0o600)
    receipt["_receipt_path"] = str(receipt_path.resolve())
    receipt["_receipt_sha256"] = sha256_file(receipt_path)
    return receipt

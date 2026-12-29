"""P5-B0-R Stage D — frozen prediction generation and hash freeze.

Consumes only the accepted verified run_04 fitted artifacts and the Stage C
EEG-only feature archive/receipt.  It rejects target-bearing or unknown feature
archives, never opens target sources, never scores outcomes, and writes all 768
prediction files plus their hashes before Stage E may decode targets.  Production
calls fail closed without the future P5-B1 authorization/readiness/provenance
chain.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Mapping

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
from p5b0r_provenance import safe_child


def _resolve_private_file(path: Path, root: Path, label: str) -> Path:
    root = Path(root).resolve()
    candidate = Path(path)
    if candidate.is_symlink():
        raise PermissionError(f"{label} path is symlinked")
    if not candidate.is_absolute():
        candidate = root / candidate
    rel = candidate.resolve(strict=False).relative_to(root)
    return safe_child(root, rel, label)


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


def load_stage_c_feature_archive(
    feature_archive_path: Path,
    qualification_receipt: Mapping[str, Any],
    guard: Mapping[str, Any],
) -> dict[str, Any]:
    """Load and validate the exact Stage C EEG-only feature archive schema."""
    cfg = guard["config"]
    allow = list(guard["allowlist_scan_ids"])
    frame_count = int(cfg["frame_count_per_scan"])
    dims = {str(k): int(v) for k, v in cfg["feature_dimensions"].items()}
    expected_keys = {"scan_ids", "participants"}
    for sid in allow:
        expected_keys.update({
            f"frames|{sid}",
            f"triggers|{sid}",
            f"source_trigger_count|{sid}",
            f"band_power|{sid}",
            f"pretrained_cbramod|{sid}",
        })
    forbidden_keys = {"target", "bold", "outcome"}
    with np.load(feature_archive_path, allow_pickle=False) as z:
        keys = set(z.files)
        lowered = {k.lower() for k in keys}
        if any(any(tok in k for tok in forbidden_keys) for k in lowered):
            raise PermissionError("Stage D feature archive contains target/outcome material; refusing to consume")
        if keys != expected_keys:
            missing = sorted(expected_keys - keys)
            extra = sorted(keys - expected_keys)
            raise PermissionError(f"Stage C feature archive schema mismatch missing={len(missing)} extra={len(extra)}")
        scan_ids = [str(x) for x in z["scan_ids"].tolist()]
        participants = [str(x) for x in z["participants"].tolist()]
        if sorted(scan_ids) != sorted(allow) or len(set(scan_ids)) != 8:
            raise PermissionError("feature archive scan set differs from allowlist")
        expected_people = sorted({s.split("-", 1)[0] for s in allow})
        if sorted(set(participants)) != expected_people or len(participants) != 8:
            raise PermissionError("feature archive participant coverage differs from allowlist")
        for sid, person in zip(scan_ids, participants):
            if sid.split("-", 1)[0] != person:
                raise PermissionError("feature archive scan/participant identity mismatch")
        support = _feature_support(cfg)
        if min(support) < 0 or max(support) >= frame_count:
            raise PermissionError("support indices outside feature frame count")
        trigger_step = int(cfg["source_contract"]["eeg_contract"].get("trigger_step_samples", 420))
        trigger_atol = int(cfg["source_contract"]["eeg_contract"].get("trigger_step_atol", 2))
        per_scan_timing: dict[str, dict[str, Any]] = {}
        features: dict[tuple[str, str], np.ndarray] = {}
        for sid in scan_ids:
            frames = np.asarray(z[f"frames|{sid}"])
            triggers = np.asarray(z[f"triggers|{sid}"])
            if frames.shape != (frame_count,) or triggers.shape != (frame_count,):
                raise PermissionError("feature archive timing length mismatch")
            if not np.issubdtype(frames.dtype, np.integer) or not np.issubdtype(triggers.dtype, np.integer):
                raise PermissionError("feature archive timing dtype invalid")
            if np.any(np.diff(frames) != 1) or not np.all(np.diff(triggers) > 0):
                raise PermissionError("feature archive frame/trigger ordering invalid")
            if not np.allclose(np.diff(triggers), trigger_step, atol=trigger_atol, rtol=0):
                raise PermissionError("feature archive trigger spacing invalid")
            source_trigger_count = int(np.asarray(z[f"source_trigger_count|{sid}"]).reshape(-1)[0])
            if source_trigger_count < frame_count:
                raise PermissionError("feature archive source_trigger_count invalid")
            per_scan_timing[sid] = {
                "frames": frames.astype(np.int64),
                "triggers": triggers.astype(np.int64),
                "source_trigger_count": source_trigger_count,
            }
            for fam, dim in dims.items():
                arr = np.asarray(z[f"{fam}|{sid}"], dtype=np.float64)
                if arr.shape != (frame_count, dim) or not np.isfinite(arr).all():
                    raise PermissionError(f"feature array shape/finiteness invalid: {fam}")
                features[(fam, sid)] = arr
    return {
        "scan_ids": scan_ids,
        "participants": participants,
        "timing": per_scan_timing,
        "features": features,
        "support": support,
    }


def run_stage_d(
    config_path: Path | None = None,
    fit_manifest_path: Path | None = None,
    feature_archive_path: Path | None = None,
    qualification_receipt_path: Path | None = None,
    auth_path: Path | None = None,
    readiness_path: Path | None = None,
    allowlist_path: Path | None = None,
    private_root: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    guard = require_future_authorization(
        "D", config_path=config_path, auth_path=auth_path,
        readiness_path=readiness_path, allowlist_path=allowlist_path,
        private_root=private_root,
    )
    cfg = guard["config"]
    root = Path(guard["private_root"])
    provenance = guard["provenance"]
    resolved_fit_path = Path(provenance["fit_manifest_path"])
    if fit_manifest_path is not None:
        candidate = _resolve_private_file(Path(fit_manifest_path), root, "accepted fit manifest")
        if candidate != resolved_fit_path:
            raise PermissionError("Stage D fit manifest path must resolve to the accepted run_04 manifest")
    fit_manifest_path = resolved_fit_path
    fit_manifest = provenance["fit_manifest"]
    entries = provenance["fit_entries"]
    fit_manifest_sha = provenance["fit_manifest_sha256"]
    if not isinstance(entries, dict) or len(entries) != int(cfg["expected_frozen_fit_artifact_count"]):
        raise PermissionError("accepted fit artifact count mismatch")
    if qualification_receipt_path is None:
        raise PermissionError("Stage D requires Stage C qualification receipt")
    qualification_receipt_path = _resolve_private_file(
        Path(qualification_receipt_path), root, "Stage C qualification receipt"
    )
    qual_receipt = json_read(qualification_receipt_path)
    if qual_receipt.get("schema") != "p5b0r-stage-c-qualification-receipt-private-v1" or qual_receipt.get("status") != "TECHNICAL_QUALIFICATION_PASSED_EEG_FEATURES_PACKAGED":
        raise PermissionError("Stage C qualification receipt is not an EEG-only PASS")
    if (
        qual_receipt.get("config_sha256") != guard["config_hash"]
        or qual_receipt.get("allowlist_sha256") != guard["allowlist_sha256"]
        or qual_receipt.get("evaluation_code_freeze_digest") != guard["evaluation_code_freeze_digest"]
        or qual_receipt.get("release_metadata_sha256") != guard["release_metadata_sha256"]
    ):
        raise PermissionError("Stage C qualification receipt config/allowlist/code/source metadata mismatch")
    if qual_receipt.get("target_archive_present") is not False or qual_receipt.get("target_source_opened") is not False or qual_receipt.get("target_values_decoded") is not False:
        raise PermissionError("Stage C receipt does not certify EEG-only extraction")
    feat_meta = qual_receipt.get("feature_archive", {})
    rel = feat_meta.get("relative_path")
    if not isinstance(rel, str) or not rel:
        raise PermissionError("Stage C feature archive relative path missing")
    expected_feat_path = safe_child(qualification_receipt_path.parent, rel, "Stage C feature archive")
    if feature_archive_path is not None:
        candidate_feature = _resolve_private_file(Path(feature_archive_path), root, "Stage C feature archive")
        if candidate_feature != expected_feat_path:
            raise PermissionError("Stage D feature archive path differs from Stage C qualification receipt")
    feature_archive_path = expected_feat_path
    feat_sha = sha256_file(feature_archive_path)
    if feat_sha != feat_meta.get("sha256") or feature_archive_path.stat().st_size != int(feat_meta.get("bytes", -1)):
        raise PermissionError("Stage C feature archive hash/size mismatch")
    feature_data = load_stage_c_feature_archive(feature_archive_path, qual_receipt, guard)
    support = feature_data["support"]
    allow = list(guard["allowlist_scan_ids"])

    if output_dir is None:
        out = root / "stage_d_prediction_output"
    else:
        out = Path(output_dir)
    out = out.resolve()
    if not out.is_relative_to(root):
        raise PermissionError("Stage D output outside allowed private root")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Stage D output directory must be fresh/empty")
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    pred_dir = out / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(pred_dir, 0o700)
    pred_entries: dict[str, Any] = {}
    fit_root = Path(provenance["fit_root"])
    for artifact_id, meta in sorted(entries.items()):
        sha_expected = meta.get("artifact_sha256")
        bytes_expected = meta.get("artifact_bytes")
        if not isinstance(sha_expected, str) or not isinstance(bytes_expected, int) or isinstance(bytes_expected, bool):
            raise PermissionError("fit manifest mandatory artifact_sha256/artifact_bytes missing")
        artifact_path = safe_child(fit_root, str(meta.get("artifact_file")), "accepted fit artifact")
        if sha256_file(artifact_path) != sha_expected or artifact_path.stat().st_size != bytes_expected:
            raise PermissionError("frozen fit artifact mandatory hash/size mismatch")
        with np.load(artifact_path, allow_pickle=False) as z:
            required = {"feature_mean", "feature_scale", "coef", "intercept"}
            if not required <= set(z.files):
                raise PermissionError("frozen fit artifact array keys incomplete")
            mean = np.asarray(z["feature_mean"], dtype=np.float64)
            scale = np.asarray(z["feature_scale"], dtype=np.float64)
            coef = np.asarray(z["coef"], dtype=np.float64)
            intercept = np.asarray(z["intercept"], dtype=np.float64)
        fam = str(meta["family"])
        expected_dim = int(cfg["feature_dimensions"][fam])
        if mean.shape != (expected_dim,) or scale.shape != (expected_dim,) or coef.shape != (expected_dim, 64) or intercept.shape != (64,):
            raise PermissionError("frozen fit artifact parameter shape mismatch")
        if not (np.isfinite(mean).all() and np.isfinite(scale).all() and np.all(scale > 0) and np.isfinite(coef).all() and np.isfinite(intercept).all()):
            raise PermissionError("invalid/non-finite frozen fit artifact parameters")
        arrays: dict[str, np.ndarray] = {"scan_ids": np.asarray(allow)}
        for sid in allow:
            x = feature_data["features"][(fam, sid)][support]
            x_scaled = (x - mean) / scale
            pred = x_scaled @ coef + intercept
            if pred.shape != (len(support), 64) or not np.isfinite(pred).all():
                raise PermissionError("non-finite/invalid Stage D prediction")
            arrays[f"pred|{sid}"] = np.asarray(pred, dtype=np.float64)
        pred_path = pred_dir / f"{artifact_id}.npz"
        pred_sha, pred_bytes = _write_npz(pred_path, arrays)
        pred_entries[artifact_id] = {
            "prediction_file": f"predictions/{artifact_id}.npz",
            "sha256": pred_sha,
            "bytes": pred_bytes,
            "config_id": meta.get("config_id"),
            "dataset_id": meta.get("dataset_id"),
            "universe": int(meta["universe"]),
            "draw": int(meta["draw"]),
            "budget": int(meta["budget"]),
            "n_participants": int(meta["n_participants"]),
            "family": fam,
            "arm": str(meta["arm"]),
            "allocation_key": meta.get("allocation_key"),
        }
    # Re-verify all prediction file hashes before writing the freeze manifest.
    for artifact_id, meta in pred_entries.items():
        pred_path = safe_child(out, meta["prediction_file"], "prediction file")
        if sha256_file(pred_path) != meta["sha256"] or pred_path.stat().st_size != int(meta["bytes"]):
            raise PermissionError("prediction file hash changed before freeze manifest write")
    manifest = {
        "schema": "p5b0r-stage-d-prediction-manifest-private-v1",
        "stage": "D",
        "status": "FROZEN_PREDICTIONS_ARCHIVED_BEFORE_ANY_TARGET_ACCESS",
        "config_sha256": guard["config_hash"],
        "allowlist_sha256": guard["allowlist_sha256"],
        "evaluation_code_freeze_digest": guard["evaluation_code_freeze_digest"],
        "release_metadata_sha256": guard["release_metadata_sha256"],
        "training_execution_receipt_sha256": provenance["training_receipt_sha256"],
        "private_execution_receipt_sha256": provenance["private_execution_receipt_sha256"],
        "frozen_fit_manifest_sha256": fit_manifest_sha,
        "independent_refit_report_sha256": provenance["independent_refit_report_sha256"],
        "frozen_reference_variances_sha256": provenance["reference_variances_sha256"],
        "feature_archive_sha256": feat_sha,
        "qualification_receipt_sha256": sha256_file(qualification_receipt_path),
        "target_source_opened": False,
        "target_values_decoded": False,
        "target_archive_created": False,
        "target_source_checksum_verified": False,
        "prediction_counts": {
            "artifacts": len(pred_entries),
            "scans_per_artifact": 8,
            "participants": 5,
            "support_frames": len(support),
            "roi_count": 64,
            "dtype": "float64",
        },
        "freeze_sequence": [
            "stage_d_generated_all_prediction_files",
            "stage_d_verified_all_prediction_file_sha256_and_sizes",
            "stage_d_wrote_prediction_manifest_hash_freeze",
        ],
        "entries": dict(sorted(pred_entries.items())),
        "locked_test_access": True,
        "role_scope": "locked_test_only",
        "one_shot_ready": True,
    }
    manifest_path = out / "prediction_manifest_private.json"
    write_json(manifest_path, manifest, mode=0o600)
    return {
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_bytes": int(manifest_path.stat().st_size),
        "prediction_file_count": len(pred_entries),
    }

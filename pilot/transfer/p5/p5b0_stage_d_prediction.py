"""P5-B0 Stage D — future frozen prediction generation before target decoding.

Implemented and tested on synthetic fixtures only during P5-B0.  Production
calls fail closed unless a valid future P5-B1 authorization/readiness receipt
and exact private allowlist exist.  This stage consumes frozen fitted artifacts
and a feature-only archive; it never reads target archives or scores outcomes.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

P5_DIR = Path(__file__).resolve().parent
if str(P5_DIR) not in sys.path:
    sys.path.insert(0, str(P5_DIR))

from p5b0_guard import (
    PRIVATE_ROOT,
    json_read,
    require_future_authorization,
    sha256_file,
    write_json,
)


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> tuple[str, int]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial.npz")
    with temp.open("wb") as stream:
        np.savez(stream, **{k: np.asarray(v) for k, v in arrays.items()})
    os.chmod(temp, 0o400)
    os.replace(temp, path)
    os.chmod(path, 0o400)
    return sha256_file(path), int(path.stat().st_size)


def _reject_target_material(keys: set[str], cfg: dict[str, Any]) -> None:
    forbidden = [k for k in keys if any(tok in k.lower() for tok in ("target", "bold", "outcome"))]
    if forbidden:
        raise PermissionError("Stage D feature archive contains target/outcome material; prediction stage must not read targets")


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
    cfg = json_read(guard["config_path"])
    auth = guard["authorization"]
    readiness = guard["readiness"]
    allowed_root = Path(private_root) if private_root is not None else PRIVATE_ROOT
    if fit_manifest_path is None:
        fit_manifest_path = allowed_root / "run_01" / "fit_manifest_private.json"
    fit_manifest_path = Path(fit_manifest_path)
    if not fit_manifest_path.is_file():
        raise PermissionError("frozen Stage A fit manifest missing; Stage D fails closed")
    fit_manifest_sha = sha256_file(fit_manifest_path)
    if fit_manifest_sha != auth.get("frozen_fit_manifest_sha256") or fit_manifest_sha != readiness.get("frozen_fit_manifest_sha256"):
        raise PermissionError("frozen fit manifest hash differs from P5-B1 authorization/readiness")
    fit_manifest = json_read(fit_manifest_path)
    if fit_manifest.get("schema") != "p5b0-fit-manifest-private-v1":
        raise PermissionError("unexpected frozen fit manifest schema")
    entries = fit_manifest.get("entries")
    if not isinstance(entries, dict) or len(entries) != int(cfg["expected_frozen_fit_artifact_count"]):
        raise PermissionError("frozen fit artifact count differs from evaluation freeze")
    if feature_archive_path is None or qualification_receipt_path is None:
        raise PermissionError("Stage D requires Stage C feature archive and qualification receipt")
    feature_archive_path = Path(feature_archive_path)
    qualification_receipt_path = Path(qualification_receipt_path)
    if not feature_archive_path.is_file() or not qualification_receipt_path.is_file():
        raise PermissionError("Stage C qualification receipt/feature archive missing")
    qual_receipt = json_read(qualification_receipt_path)
    if qual_receipt.get("schema") != "p5b0-stage-c-qualification-receipt-private-v1" or qual_receipt.get("status") != "TECHNICAL_QUALIFICATION_PASSED_FEATURES_AND_TARGETS_PACKAGED":
        raise PermissionError("Stage C qualification receipt is not a PASS")
    if qual_receipt.get("config_sha256") != guard["config_hash"] or qual_receipt.get("allowlist_sha256") != readiness.get("allowlist_sha256"):
        raise PermissionError("Stage C qualification receipt config/allowlist mismatch")
    feat_meta = qual_receipt.get("feature_archive", {})
    feat_sha = sha256_file(feature_archive_path)
    if feat_sha != feat_meta.get("sha256") or feature_archive_path.stat().st_size != int(feat_meta.get("bytes", -1)):
        raise PermissionError("Stage C feature archive hash/size mismatch")
    target_meta_path = qual_receipt.get("target_archive", {}).get("path")
    if target_meta_path and feature_archive_path.resolve() == Path(str(target_meta_path)).resolve():
        raise PermissionError("Stage D must not read the target archive")
    with np.load(feature_archive_path, allow_pickle=False) as z:
        keys = set(z.files)
        _reject_target_material(keys, cfg)
        scan_ids = [str(x) for x in z["scan_ids"].tolist()]
        participants = [str(x) for x in z["participants"].tolist()]
        features: dict[tuple[str, str], np.ndarray] = {}
        frames_by_scan: dict[str, np.ndarray] = {}
        triggers_by_scan: dict[str, np.ndarray] = {}
        dims = {str(k): int(v) for k, v in cfg["feature_dimensions"].items()}
        for sid in scan_ids:
            for fam, dim in dims.items():
                key = f"{fam}|{sid}"
                if key not in keys:
                    raise PermissionError(f"feature archive missing {key}")
                arr = np.asarray(z[key], dtype=np.float64)
                if arr.shape != (int(cfg["frame_count_per_scan"]), dim) or not np.isfinite(arr).all():
                    raise PermissionError("feature array shape/finiteness invalid")
                features[(fam, sid)] = arr
            if f"frames|{sid}" not in keys or f"triggers|{sid}" not in keys:
                raise PermissionError("feature archive missing frame/trigger provenance")
            frames_by_scan[sid] = np.asarray(z[f"frames|{sid}"])
            triggers_by_scan[sid] = np.asarray(z[f"triggers|{sid}"])
    allow = list(guard["allowlist_scan_ids"])
    if sorted(scan_ids) != sorted(allow) or len(set(scan_ids)) != 8:
        raise PermissionError("feature archive scan set differs from allowlist")
    if len(set(participants)) != 5 or set(participants) != {s.split("-", 1)[0] for s in allow}:
        raise PermissionError("feature archive participant set differs from allowlist")
    support = _feature_support(cfg)
    if any(i < 0 or i >= int(cfg["frame_count_per_scan"]) for i in support):
        raise PermissionError("support indices outside feature frame count")

    if output_dir is None:
        out = allowed_root / "stage_d_predictions"
    else:
        out = Path(output_dir)
    out = out.resolve()
    if not out.is_relative_to(allowed_root.resolve()):
        raise PermissionError("Stage D output outside allowed private root")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Stage D output directory must be fresh/empty")
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    pred_dir = out / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(pred_dir, 0o700)
    pred_entries: dict[str, Any] = {}
    fit_root = fit_manifest_path.parent
    for artifact_id, meta in sorted(entries.items()):
        artifact_rel = meta.get("artifact_file")
        if artifact_rel is None:
            artifact_path = fit_root / "fit_artifacts" / f"{artifact_id}.npz"
        else:
            artifact_path = fit_root / str(artifact_rel)
        if not artifact_path.is_file():
            raise PermissionError("frozen fit artifact missing")
        if meta.get("artifact_sha256") is not None and sha256_file(artifact_path) != meta["artifact_sha256"]:
            raise PermissionError("frozen fit artifact hash mismatch")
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
        if not (np.isfinite(mean).all() and np.isfinite(scale).all() and np.isfinite(coef).all() and np.isfinite(intercept).all()):
            raise PermissionError("non-finite frozen fit artifact parameters")
        arrays: dict[str, np.ndarray] = {"scan_ids": np.asarray(scan_ids)}
        for sid in sorted(scan_ids):
            x = features[(fam, sid)][support]
            x_scaled = (x - mean) / scale
            pred = x_scaled @ coef + intercept
            if pred.shape != (len(support), 64) or not np.isfinite(pred).all():
                raise PermissionError("non-finite/invalid prediction")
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
    manifest = {
        "schema": "p5b0-stage-d-prediction-manifest-private-v1",
        "stage": "D",
        "status": "FROZEN_PREDICTIONS_ARCHIVED_BEFORE_TARGET_DECODING",
        "config_sha256": guard["config_hash"],
        "allowlist_sha256": readiness["allowlist_sha256"],
        "authorization_sha256": sha256_file(guard["authorization_path"]),
        "readiness_sha256": sha256_file(guard["readiness_path"]),
        "frozen_fit_manifest_sha256": fit_manifest_sha,
        "feature_archive_sha256": feat_sha,
        "qualification_receipt_sha256": sha256_file(qualification_receipt_path),
        "target_read": False,
        "target_archive_read": False,
        "prediction_counts": {
            "artifacts": len(pred_entries),
            "scans_per_artifact": 8,
            "participants": 5,
            "support_frames": len(support),
            "roi_count": 64,
        },
        "entries": dict(sorted(pred_entries.items())),
        "locked_test_access": True,
        "role_scope": "locked_test_only",
        "one_shot_ready": True,
    }
    manifest_path = out / "prediction_manifest_private.json"
    write_json(manifest_path, manifest, mode=0o600)
    out_receipt = {
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_bytes": int(manifest_path.stat().st_size),
        "prediction_file_count": len(pred_entries),
    }
    return out_receipt


def _feature_support(cfg: dict[str, Any]) -> list[int]:
    if "support_frame_indices" in cfg:
        return [int(x) for x in cfg["support_frame_indices"]]
    lo, hi = (int(x) for x in cfg["support_frames_inclusive"])
    return list(range(lo, hi + 1))

"""Fail-closed read-only loader for the authorized NeuroBOLT training role.

This module validates role/provenance metadata and every expected cache path
before decoding the first array. Private identities and hashes are written
only beneath the project .work directory.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from core import Scan, array_manifest_hash, validate_scan_contract

P0_ROLE_MANIFEST_SHA256 = "dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120"
DATASET_REVISION = "dcec0d2c7fb2e8902b54f5b0245e847667937ea4"
BASE_FAMILIES = ("band_power", "covariance", "pretrained_cbramod",
                 "random_cbramod", "pretrained_labram")
EXPECTED_DIMS = {"band_power": 520, "covariance": 1404,
                 "pretrained_cbramod": 800, "random_cbramod": 800,
                 "pretrained_labram": 800}


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_sha256(path: Path, expected: str, label: str = "artifact") -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch")
    return actual


def validate_roi_order_digest(actual: tuple[str, ...] | list[str], expected_sha256: str) -> bool:
    actual = tuple(actual)
    if len(actual) != 64 or len(set(actual)) != 64:
        raise ValueError("ordered DiFuMo-64 identity mismatch")
    digest = hashlib.sha256(json.dumps(actual, separators=(",", ":"),
                             ensure_ascii=False).encode()).hexdigest()
    if digest != expected_sha256:
        raise ValueError("ordered DiFuMo-64 identity digest mismatch")
    return True


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _safe_path(root: Path, relative: str | Path, approved_root: Path) -> Path:
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise PermissionError("absolute or traversing cache path rejected")
    candidate = root / rel
    # Reject symlinks at every path component, including a symlinked cache file.
    cursor = root
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise PermissionError("symlinked cache path rejected")
    resolved = candidate.resolve(strict=True)
    allowed = approved_root.resolve(strict=True)
    if not resolved.is_relative_to(allowed):
        raise PermissionError("cache path escapes its approved data root")
    if not resolved.is_file():
        raise ValueError("cache path is not a regular file")
    return resolved


def validate_frame_trigger_order(frames: np.ndarray, triggers: np.ndarray) -> bool:
    """Validate ordered contiguous labels and the upstream ~420-sample TR.

    Frame labels are source-frame identifiers and need not start at zero; array
    positions, not the labels themselves, are the 567-row cache indices.
    """
    frames = np.asarray(frames)
    triggers = np.asarray(triggers)
    return bool(frames.shape == (567,) and triggers.shape == (567,)
                and np.issubdtype(frames.dtype, np.integer)
                and np.issubdtype(triggers.dtype, np.integer)
                and np.all(np.diff(frames) == 1)
                and np.all(np.diff(triggers) > 0)
                and np.allclose(np.diff(triggers), 420, rtol=0, atol=2))


def _role_preflight(root: Path, worktree: Path) -> tuple[dict, dict, tuple[str, ...], dict]:
    p0 = root / ".work/runs/primary-cohort-p0"
    manifest_path = p0 / "manifest.json"
    digest = sha256_file(manifest_path)
    if digest != P0_ROLE_MANIFEST_SHA256:
        raise ValueError("historical P0 role manifest digest mismatch")
    manifest = _json(manifest_path)
    if manifest.get("release") != DATASET_REVISION:
        raise ValueError("unexpected NeuroBOLT dataset revision")
    split_path = root / ".work/runs/neurobolt-round2/split.json"
    split = _json(split_path)
    if set(split) != {"train", "dev", "test"}:
        raise PermissionError("unexpected participant-role manifest")
    train = tuple(split["train"])
    dev, test = tuple(split["dev"]), tuple(split["test"])
    if (len(train) != 15 or len(set(train)) != 15
            or len({s.split("-", 1)[0] for s in train}) != 12
            or len(dev) != 6 or len(test) != 8):
        raise PermissionError("dataset role manifest has unexpected cohort counts")
    people = [{s.split("-", 1)[0] for s in role} for role in (train, dev, test)]
    if any(people[i] & people[j] for i in range(3) for j in range(i + 1, 3)):
        raise PermissionError("participant roles overlap")
    if set(manifest.get("roles", {}).get("train", ())) != set(train):
        raise PermissionError("training allowlist differs from sealed P0 manifest")
    if set(manifest.get("roles", {})) != {"train", "dev"}:
        raise PermissionError("unexpected role records in P0 manifest")

    # The P0 fold record is compared against the pinned deterministic guard
    # before any signal/cache array is opened.
    p0_source = str((worktree / "pilot/p0").resolve())
    if p0_source not in sys.path:
        sys.path.insert(0, p0_source)
    from guard import folds as p0_folds
    expected_folds = p0_folds(split)
    stored = manifest.get("folds", [])
    if len(stored) != 4:
        raise ValueError("P0 fold manifest is incomplete")
    normalized = tuple((tuple(x["train"]), tuple(x["validation"])) for x in stored)
    if normalized != expected_folds:
        raise ValueError("stored P0 folds differ from the pinned participant-grouped assignment")

    verification_path = p0 / "feature-verification.json"
    identity_path = p0 / "correction-v2/feature-identity-v2-private.json"
    seal_path = p0 / "correction-v2/baseline-code-seal-v9.json"
    s1cfg_path = root / ".work/icml-s0r/pilot/icml_privileged/S1_CONFIG_V1.json"
    s1cfg = _json(s1cfg_path)
    identity = _json(identity_path)
    expected_hashes = {
        verification_path: s1cfg["existing_feature_families"]["feature_verification_sha256"],
        identity_path: s1cfg["existing_feature_families"]["feature_identity_sha256"],
        seal_path: s1cfg["existing_feature_families"]["baseline_code_seal_sha256"],
    }
    for path, expected in expected_hashes.items():
        verify_sha256(path, expected, "P0 feature identity/provenance seal")
    if (identity.get("status") != "passed" or identity.get("locked_test_read")
            or identity.get("development_bold_read")):
        raise PermissionError("P0 feature identity receipt is not authorized for T1")
    cb_manifest = _json(root / ".work/runs/cbramod-pilot/manifest.json")
    validate_roi_order_digest(cb_manifest.get("roi_order", ()),
                              s1cfg["dataset"]["roi_order_sha256"])
    channel_hash = hashlib.sha256(json.dumps(
        cb_manifest["channels"], separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    roi_hash = hashlib.sha256(json.dumps(
        cb_manifest["roi_order"], separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    if (channel_hash != s1cfg["dataset"]["channel_order_sha256"]
            or roi_hash != s1cfg["dataset"]["roi_order_sha256"]):
        raise ValueError("historical channel or ROI ordering differs from the verified S1 registry")
    return manifest, _json(verification_path), train, {
        "p0_manifest_sha256": digest,
        "split_sha256": sha256_file(split_path),
        "feature_verification_sha256": sha256_file(verification_path),
        "feature_identity_sha256": sha256_file(identity_path),
        "baseline_seal_sha256": sha256_file(seal_path),
        "folds": normalized,
    }


def _cache_records(root: Path, worktree: Path, manifest: dict, feature_verification: dict,
                   train: tuple[str, ...]) -> dict[str, dict[str, tuple[Path, str]]]:
    """Resolve and hash every required path before any NPZ file is decoded."""
    work_root = root / ".work/runs"
    context_root = work_root / "neurobolt-round2/context"
    stage_root = work_root / "stage-d-v1"
    stage_manifest = _json(stage_root / "upstream-extraction.json")
    pretrained_manifest = _json(work_root / "unebolt-pilot/cbramod-upstream.json")
    random_fit_manifest = _json(work_root / "cbramod-pilot/random-calibration.json")
    random_dev_manifest = _json(work_root / "cbramod-pilot/random-development.json")
    cb_manifest = _json(work_root / "cbramod-pilot/manifest.json")
    covariance_root = work_root / "s1-rq1-v1/covariance-v1-repair5/features"
    covariance_manifest = _json(covariance_root / "manifest.json")
    if (covariance_manifest.get("status") != "passed"
            or covariance_manifest.get("mode") != "full"
            or covariance_manifest.get("p0_manifest_sha256") != P0_ROLE_MANIFEST_SHA256
            or covariance_manifest.get("scan_count") != 15
            or set(covariance_manifest.get("records", {})) != set(train)):
        raise ValueError("covariance cache receipt is not a complete authorized training run")
    p0_source = str((worktree / "pilot/p0").resolve())
    if p0_source not in sys.path:
        sys.path.insert(0, p0_source)
    from feature_registry import resolve_cbramod_feature
    cache: dict[str, dict[str, tuple[Path, str]]] = {f: {} for f in BASE_FAMILIES}
    contexts: dict[str, tuple[Path, str]] = {}
    for scan in train:
        if scan not in manifest["caches"] or scan not in manifest["sources"]:
            raise ValueError("authorized scan lacks sealed source/cache metadata")
        ctx = _safe_path(root, Path(".work/runs/neurobolt-round2/context") / f"{scan}.npz", context_root)
        context_hash = manifest["caches"][scan]["context_sha256"]
        verify_sha256(ctx, context_hash, "training source-context")
        contexts[scan] = (ctx, context_hash)

        entry = stage_manifest.get("runs", {}).get(scan)
        if not entry or entry.get("source") != context_hash:
            raise ValueError("Stage-D feature manifest lacks matching training source context")
        pooled = _safe_path(root, Path(".work/runs/stage-d-v1/upstream") / f"{scan}-pooled.npz",
                            stage_root / "upstream")
        verify_sha256(pooled, entry["pooled"], "Stage-D pooled feature")
        cache["band_power"][scan] = (pooled, entry["pooled"])
        cache["pretrained_labram"][scan] = (pooled, entry["pooled"])

        pre_root = work_root / "unebolt-pilot/cbramod-upstream"
        rand_root = work_root / "cbramod-pilot"
        new_root = work_root / "primary-cohort-p0/cbramod-missing-retry1"
        new_records = feature_verification.get("new_records", {})
        for family in ("pretrained_cbramod", "random_cbramod"):
            name = "frozen_cbramod_ridge" if family == "pretrained_cbramod" else "random_cbramod_ridge"
            path, rec = resolve_cbramod_feature(
                scan, name, pretrained_manifest["runs"], random_fit_manifest["runs"],
                random_dev_manifest["runs"], new_records, pre_root, rand_root,
                work_root / "primary-cohort-p0/cbramod-missing-retry1")
            approved_cache_root = next((candidate for candidate in (pre_root, rand_root, new_root)
                                        if path.resolve(strict=True).is_relative_to(candidate.resolve(strict=True))), None)
            if approved_cache_root is None:
                raise PermissionError("CBraMod cache resolved outside its registered model cache roots")
            safe = _safe_path(root, path.relative_to(root), approved_cache_root)
            if rec["source_context_sha256"] != context_hash:
                raise ValueError("CBraMod feature provenance or checksum mismatch")
            verify_sha256(safe, rec["sha256"], "CBraMod feature")
            cache[family][scan] = (safe, rec["sha256"])

        cov_entry = covariance_manifest["records"][scan]
        cov_path = _safe_path(root, covariance_root.relative_to(root) / f"{scan}.npz", covariance_root)
        if cov_entry["context_sha256"] != context_hash:
            raise ValueError("covariance source or feature checksum mismatch")
        verify_sha256(cov_path, cov_entry["feature_sha256"], "covariance feature")
        cache["covariance"][scan] = (cov_path, cov_entry["feature_sha256"])

    if any(set(cache[f]) != set(train) for f in BASE_FAMILIES) or set(contexts) != set(train):
        raise ValueError("one or more required feature families lack exact training coverage")
    return {"features": cache, "contexts": contexts,
            "source_records": {scan: manifest["sources"][scan] for scan in train},
            "roi_order": tuple(cb_manifest["roi_order"]),
            "covariance_manifest_sha256": sha256_file(covariance_root / "manifest.json"),
            "stage_d_manifest_sha256": sha256_file(stage_root / "upstream-extraction.json"),
            "cbramod_manifest_sha256": sha256_file(work_root / "cbramod-pilot/manifest.json")}


def build_private_manifest(root: Path, train: tuple[str, ...], provenance: dict,
                           resolved: dict, folds: tuple, output: Path) -> dict:
    records = {}
    for scan in train:
        families = {}
        for family in BASE_FAMILIES:
            path, digest = resolved["features"][family][scan]
            families[family] = {"sha256": digest, "bytes": path.stat().st_size,
                                "dtype_expected": "numeric", "shape_expected": [567, EXPECTED_DIMS[family]]}
        ctx, ctx_hash = resolved["contexts"][scan]
        records[scan] = {"context_sha256": ctx_hash, "features": families,
                         "source_provenance_private": resolved["source_records"][scan],
                         "target_source": "release-direct bold member of same checksummed context archive"}
    payload = {
        "schema": "t1-private-training-manifest-v1", "dataset_revision": DATASET_REVISION,
        "official_neurobolt_revision": "b51b966516a9b0c0a87e6ee6a7b997101a443394",
        "role": "training-only", "scan_count": 15, "participant_count": 12,
        "p0_provenance": provenance, "roi_order": list(resolved["roi_order"]),
        "roi_order_sha256": hashlib.sha256(json.dumps(resolved["roi_order"], separators=(",", ":")).encode()).hexdigest(),
        "source_manifest_hashes": {"stage_d": resolved["stage_d_manifest_sha256"],
                                   "cbramod": resolved["cbramod_manifest_sha256"],
                                   "covariance": resolved["covariance_manifest_sha256"]},
        "preprocessing_and_identity_receipts": {
            "feature_verification_sha256": provenance["feature_verification_sha256"],
            "feature_identity_sha256": provenance["feature_identity_sha256"],
            "baseline_code_seal_sha256": provenance["baseline_seal_sha256"],
            "covariance_definition": "sealed S1 Covariance provenance manifest",
            "target_definition": "release-direct ordered DiFuMo-64; no paper-native run normalization",
        },
        "feature_families": list(BASE_FAMILIES), "folds": [[list(a), list(b)] for a, b in folds],
        "records": records, "superseded_artifacts_excluded": ["development-role caches", "all locked-test data"],
        "access_flags": {"development": False, "locked_test": False},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + ".tmp")
    temp.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    os.chmod(temp, 0o600)
    os.replace(temp, output)
    return payload


def load_training_scans(root: Path, worktree: Path, manifest_output: Path) -> tuple[list[Scan], dict]:
    """Perform all metadata/path/hash checks, then decode training arrays only."""
    root, worktree = Path(root).resolve(), Path(worktree).resolve()
    manifest_output = Path(manifest_output)
    if manifest_output.exists() or manifest_output.with_suffix(manifest_output.suffix + ".tmp").exists():
        raise FileExistsError("refusing to overwrite an existing private training manifest")
    manifest, feature_verification, train, provenance = _role_preflight(root, worktree)
    p0_source = str((worktree / "pilot/p0").resolve())
    if p0_source not in sys.path:
        sys.path.insert(0, p0_source)
    from guard import participant as guard_participant
    scan_order = tuple(train)
    if any(guard_participant(s) != s.split("-", 1)[0] for s in scan_order):
        raise ValueError("scan/participant identity parse mismatch")
    from guard import folds as p0_folds
    folds = p0_folds({"train": list(train), "dev": list(manifest["roles"]["dev"]),
                      "test": list(_json(root / ".work/runs/neurobolt-round2/split.json")["test"])})
    resolved = _cache_records(root, worktree, manifest, feature_verification, train)
    private = build_private_manifest(root, train, provenance, resolved, folds, manifest_output)
    scans = []
    for scan_id in train:
        ctx_path, ctx_hash = resolved["contexts"][scan_id]
        with np.load(ctx_path, allow_pickle=False) as z:
            frames = np.asarray(z["frames"])
            triggers = np.asarray(z["trigger_samples"])
            target = np.asarray(z["bold"])
        if not validate_frame_trigger_order(frames, triggers):
            raise ValueError("training context frame/trigger alignment invalid")
        if target.shape != (567, 64) or not np.isfinite(target).all():
            raise ValueError("release-direct target shape or finiteness invalid")
        features = {}
        for family in BASE_FAMILIES:
            path, expected_hash = resolved["features"][family][scan_id]
            if sha256_file(path) != expected_hash:
                raise ValueError("cache changed after metadata preflight")
            with np.load(path, allow_pickle=False) as z:
                if family in ("band_power", "pretrained_labram"):
                    frames_f, triggers_f = z["frames"], z["trigger_samples"]
                    raw = z["spectral"] if family == "band_power" else z["temporal"]
                    x = (raw.transpose(0, 2, 1, 3).reshape(len(raw), -1)
                         if family == "band_power" else raw.reshape(len(raw), -1))
                elif family == "covariance":
                    frames_f, triggers_f = z["frames"], z["triggers"]
                    x = z["features"]
                elif family in ("pretrained_cbramod", "random_cbramod"):
                    frames_f, triggers_f = z["frames"], z["triggers"]
                    x = z["features"]
                else:
                    raise AssertionError(family)
            if not (np.array_equal(frames_f, frames) and np.array_equal(triggers_f, triggers)):
                raise ValueError("feature frame order/trigger alignment differs from source context")
            x = np.asarray(x)
            if x.shape != (567, EXPECTED_DIMS[family]) or not np.isfinite(x).all():
                raise ValueError("feature dimensions or numerical integrity invalid")
            features[family] = x.astype(np.float64, copy=False)
            private["records"][scan_id]["features"][family]["dtype"] = str(x.dtype)
            private["records"][scan_id]["features"][family]["shape"] = list(x.shape)
        private["records"][scan_id]["frame_order_sha256"] = hashlib.sha256(
            np.ascontiguousarray(frames).tobytes()).hexdigest()
        private["records"][scan_id]["trigger_order_sha256"] = hashlib.sha256(
            np.ascontiguousarray(triggers).tobytes()).hexdigest()
        private["records"][scan_id]["target_shape"] = list(target.shape)
        private["records"][scan_id]["target_dtype"] = str(target.dtype)
        scans.append(Scan(scan_id, scan_id.split("-", 1)[0], "train", features, target.astype(np.float64)))
    validate_scan_contract(scans)
    if len(scans) != 15 or len({s.participant for s in scans}) != 12:
        raise ValueError("real training scan/participant coverage incomplete")
    temp = manifest_output.with_suffix(manifest_output.suffix + ".tmp")
    temp.write_text(json.dumps(private, sort_keys=True, indent=2) + "\n")
    os.chmod(temp, 0o600)
    os.replace(temp, manifest_output)
    return scans, private

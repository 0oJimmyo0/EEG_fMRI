#!/usr/bin/env python3
"""Fresh fail-closed preflight and launch wrapper for S2D ISRUC extraction."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import numpy as np
import scipy
import sklearn
import torch

from pilot.icml_privileged.s2.audit_isruc_cache import EXPECTED_SPLIT_SHA256, build_allowlist
from pilot.icml_privileged.s2.s2c_acquisition import tree_bytes
from pilot.icml_privileged.s2.s2d_isruc_anomaly import _load_manifest
from pilot.icml_privileged.s2.s2d_isruc_extract import run as extract_features
from pilot.icml_privileged.s2.verify_cbramod import (
    EXPECTED_CHECKPOINT_BYTES,
    EXPECTED_CHECKPOINT_SHA256,
    EXPECTED_REVISION,
    sha256,
)


TEST_MODULES = (
    "pilot.icml_privileged.s2.test_s2d_isruc_anomaly",
    "pilot.icml_privileged.s2.test_s2d_erp_preprocessing",
    "pilot.icml_privileged.s2.test_s2d_preprocess_erp",
    "pilot.icml_privileged.s2.test_s2d_isruc_features",
    "pilot.icml_privileged.s2.test_s2d_isruc_extract",
    "pilot.icml_privileged.s2.test_s2d_reconcile_isruc_features",
    "pilot.icml_privileged.s2.test_s2d_isruc_classical",
    "pilot.icml_privileged.s2.test_s2d_run_isruc",
    "pilot.icml_privileged.s2.test_s2d_verify_isruc_results",
    "pilot.icml_privileged.s2.test_s2d_run_isruc_fit",
    "pilot.icml_privileged.s2.test_s2d_run_isruc_classical",
)
CODE_FILES = (
    "pilot/icml_privileged/s2/S2D_CONFIG_V1.json",
    "pilot/icml_privileged/s2/S2D_ISRUC_CLASSIFICATION_CONFIG_V1.json",
    "pilot/icml_privileged/s2/s2d_isruc_anomaly.py",
    "pilot/icml_privileged/s2/s2d_erp_preprocessing.py",
    "pilot/icml_privileged/s2/s2d_preprocess_erp.py",
    "pilot/icml_privileged/s2/s2d_isruc_features.py",
    "pilot/icml_privileged/s2/s2d_isruc_classical.py",
    "pilot/icml_privileged/s2/s2d_isruc_fit.py",
    "pilot/icml_privileged/s2/s2d_verify_isruc_results.py",
    "pilot/icml_privileged/s2/s2d_run_isruc_fit.py",
    "pilot/icml_privileged/s2/s2d_run_isruc_classical.py",
    "pilot/icml_privileged/s2/s2d_isruc_extract.py",
    "pilot/icml_privileged/s2/s2d_reconcile_isruc_features.py",
    "pilot/icml_privileged/s2/s2d_run_isruc.py",
    "pilot/icml_privileged/s2/audit_isruc_cache.py",
    "pilot/icml_privileged/s2/verify_cbramod.py",
    "pilot/icml_privileged/s2/s2c_acquisition.py",
    "pilot/icml_privileged/s2/test_s2d_isruc_anomaly.py",
    "pilot/icml_privileged/s2/test_s2d_erp_preprocessing.py",
    "pilot/icml_privileged/s2/test_s2d_preprocess_erp.py",
    "pilot/icml_privileged/s2/test_s2d_isruc_features.py",
    "pilot/icml_privileged/s2/test_s2d_isruc_extract.py",
    "pilot/icml_privileged/s2/test_s2d_reconcile_isruc_features.py",
    "pilot/icml_privileged/s2/test_s2d_isruc_classical.py",
    "pilot/icml_privileged/s2/test_s2d_run_isruc.py",
    "pilot/icml_privileged/s2/test_s2d_verify_isruc_results.py",
    "pilot/icml_privileged/s2/test_s2d_run_isruc_fit.py",
    "pilot/icml_privileged/s2/test_s2d_run_isruc_classical.py",
)


class PreflightError(RuntimeError):
    pass


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def _run_tests(project: Path, python: str, log_path: Path) -> dict:
    command = [python, "-m", "unittest", "-v", *TEST_MODULES]
    completed = subprocess.run(command, cwd=project, text=True, capture_output=True, check=False)
    combined = completed.stdout + completed.stderr
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(combined)
    match = re.search(r"Ran (\d+) tests? in [0-9.]+s", combined)
    count = int(match.group(1)) if match else 0
    if completed.returncode != 0 or count == 0 or "OK" not in combined:
        raise PreflightError("S2D synthetic regression suite did not complete cleanly")
    return {"command": command, "exit_code": completed.returncode,
            "test_count": count, "log_sha256": sha256(log_path)}


def extraction_args(args) -> SimpleNamespace:
    """Map launch CLI paths to the extractor's explicit output-root contract."""
    return SimpleNamespace(
        repo=args.repo,
        checkpoint=args.checkpoint,
        data_root=args.data_root,
        split=args.split,
        hash_manifest=args.hash_manifest,
        config=args.config,
        output_root=args.output_root,
        scope=args.scope,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        random_seed=args.random_seed,
        expected_split_sha256=EXPECTED_SPLIT_SHA256,
    )


def python_source_paths(project: Path) -> list[Path]:
    return [project / relative for relative in CODE_FILES if relative.endswith(".py")]


def _preflight(args) -> tuple[dict, dict, dict, bytes, bytes]:
    project = args.project.resolve()
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    if config.get("stage") != "ICML-S2D" or config.get("version") != "s2d-v1.1":
        raise PreflightError("S2D configuration is not the frozen v1.1 contract")
    if config.get("status") != "sealed_before_S2D_validation_signal_inspection":
        raise PreflightError("S2D configuration is not sealed")
    if config.get("locked_test_access") is not False or config.get("s3_execution") is not False:
        raise PreflightError("S2D configuration does not preserve the locked-test and S3 stops")

    split_bytes = args.split.read_bytes()
    if _sha_bytes(split_bytes) != EXPECTED_SPLIT_SHA256:
        raise PreflightError("ISRUC split identity mismatch")
    allowlist = build_allowlist(split_bytes)
    participants = {role: {PurePosixPath(path).parts[0] for path in allowlist[role]}
                    for role in ("train", "val")}
    if len(participants["train"]) != 70 or len(participants["val"]) != 15 or participants["train"] & participants["val"]:
        raise PreflightError("frozen ISRUC 70/15 participant roles are invalid")

    hash_manifest_bytes = args.hash_manifest.read_bytes()
    manifest = _load_manifest(hash_manifest_bytes)
    expected_entries = {(role, kind, rel) for role in ("train", "val")
                        for rel in allowlist[role] for kind in ("sequence", "label")}
    if set(manifest) != expected_entries:
        raise PreflightError("ISRUC cache hash manifest does not match exact frozen train/validation allowlist")
    if any(row.get("role") not in {"train", "val"} for row in json.loads(hash_manifest_bytes)):
        raise PreflightError("S2D cache manifest contains a role outside train/validation")

    anomaly_bytes = args.anomaly_report.read_bytes()
    anomaly = json.loads(anomaly_bytes)
    if anomaly.get("split_sha256") != _sha_bytes(split_bytes) or anomaly.get("private_s2c_hash_manifest_sha256") != _sha_bytes(hash_manifest_bytes):
        raise PreflightError("training-only anomaly receipt is stale")
    if (anomaly.get("roles_read") != ["train"] or anomaly.get("validation_arrays_read") is not False
            or anomaly.get("locked_test_paths_constructed") is not False or anomaly.get("anomaly_flag_counts")):
        raise PreflightError("training-only anomaly checks are incomplete or flagged")

    source_revision = subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip()
    if source_revision != EXPECTED_REVISION:
        raise PreflightError("CBraMod source is not the pinned official revision")
    if args.checkpoint.stat().st_size != EXPECTED_CHECKPOINT_BYTES or sha256(args.checkpoint) != EXPECTED_CHECKPOINT_SHA256:
        raise PreflightError("official CBraMod checkpoint identity mismatch")

    expected_rows = sum(len(allowlist[r]) for r in ("train", "val")) * 20
    bytes_per_row = 2 * 1200 * 4 + 8 + 2
    estimated_features = expected_rows * bytes_per_row
    storage_before = tree_bytes(args.s2c_budget_root) + tree_bytes(args.s2d_budget_root)
    cap = int(config["resources"]["total_new_local_bytes_cap"])
    if storage_before + estimated_features + 1_000_000 > cap:
        raise PreflightError("estimated S2D cache and metadata would exceed the 10 GiB cumulative cap")

    if args.scope == "profile":
        if args.max_batches < 1 or args.output_root.exists() or args.result.exists():
            raise PreflightError("profile batch count is invalid or output already exists")
        if args.max_batches * args.batch_size > 70 * 20:
            raise PreflightError("profile request exceeds available training-only input")
    else:
        if args.output_root.exists() and any(args.output_root.iterdir()):
            raise PreflightError("full feature namespace is not empty")
        if args.result.exists():
            raise PreflightError("refusing to overwrite the extraction result record")
        if args.output_root.resolve().is_relative_to(project) or args.result.resolve().is_relative_to(project):
            raise PreflightError("participant-derived features must remain outside Git worktrees")

    return config, allowlist, anomaly, config_bytes, hash_manifest_bytes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--hash-manifest", type=Path, required=True)
    parser.add_argument("--anomaly-report", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--test-log", type=Path, required=True)
    parser.add_argument("--launcher", type=Path, required=True)
    parser.add_argument("--s2c-budget-root", type=Path, required=True)
    parser.add_argument("--s2d-budget-root", type=Path, required=True)
    parser.add_argument("--scope", choices=("profile", "train-validation"), required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-batches", type=int, default=8)
    parser.add_argument("--random-seed", type=int, default=20261214)
    args = parser.parse_args()

    if args.receipt.exists():
        raise SystemExit("refusing to overwrite a prior S2D audit receipt")
    receipt = {
        "stage": "S2D_ISRUC", "scope": args.scope,
        "status": "PREFLIGHT_IN_PROGRESS",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "skills": {"source-driven-development": "manually applied",
                   "verification-before-completion": "manually applied",
                   "systematic-debugging": "manually applied"},
        "locked_test_access": False, "s3_execution": False,
    }
    _write_json(args.receipt, receipt)
    try:
        compile_cmd = [args.python, "-m", "py_compile", *map(str, python_source_paths(args.project))]
        compile_result = subprocess.run(compile_cmd, cwd=args.project, text=True, capture_output=True, check=False)
        if compile_result.returncode:
            raise PreflightError("S2D Python compilation failed")
        tests = _run_tests(args.project, args.python, args.test_log)
        config, allowlist, anomaly, config_bytes, hash_manifest_bytes = _preflight(args)
        input_hashes = {p: sha256(args.project / p) for p in CODE_FILES}
        input_hashes["slurm_launcher"] = sha256(args.launcher)
        input_hashes.update({
            "split_manifest": sha256(args.split),
            "S2C_cache_hash_manifest": _sha_bytes(hash_manifest_bytes),
            "training_only_anomaly_receipt": sha256(args.anomaly_report),
            "official_checkpoint": sha256(args.checkpoint),
        })
        receipt.update({
            "status": "PREFLIGHT_PASS_EXECUTION_PENDING",
            "config_sha256": _sha_bytes(config_bytes),
            "source_revision": EXPECTED_REVISION,
            "source_checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "split_sha256": EXPECTED_SPLIT_SHA256,
            "role_counts": {r: len({PurePosixPath(x).parts[0] for x in allowlist[r]}) for r in ("train", "val")},
            "anomaly_flags": anomaly.get("anomaly_flag_counts"),
            "input_hashes": input_hashes,
            "synthetic_tests": tests,
            "synthetic_test_log_sha256": tests["log_sha256"],
            "python": sys.version,
            "packages": {"numpy": np.__version__, "scipy": scipy.__version__,
                         "scikit_learn": sklearn.__version__, "torch": torch.__version__},
            "estimated_feature_bytes": sum(len(allowlist[r]) for r in ("train", "val")) * 20 * (2 * 1200 * 4 + 8 + 2),
            "current_s2c_s2d_bytes": tree_bytes(args.s2c_budget_root) + tree_bytes(args.s2d_budget_root),
            "execution_command": ["pilot/icml_privileged/s2/s2d_isruc_extract.py", args.scope,
                                  f"batch_size={args.batch_size}", f"max_batches={args.max_batches}"],
            "roles_to_read": ["train"] if args.scope == "profile" else ["train", "val"],
        })
        _write_json(args.receipt, receipt)

        result = extract_features(extraction_args(args))
        if args.scope == "profile":
            if result.get("status") != "PROFILE_ONLY" or result.get("windows", 0) <= 0:
                raise PreflightError("profile did not produce a valid training-only throughput result")
        else:
            if result.get("status") != "FEATURES_COMPLETE" or result.get("locked_test_files_opened") is not False or result.get("locked_test_paths_constructed") is not False:
                raise PreflightError("full feature extraction did not satisfy the authorized role gate")
            storage_after = tree_bytes(args.s2c_budget_root) + tree_bytes(args.s2d_budget_root)
            if storage_after > int(config["resources"]["total_new_local_bytes_cap"]):
                raise PreflightError("actual S2C/S2D storage exceeds the approved cap")
        args.result.parent.mkdir(parents=True, exist_ok=True)
        if args.result.exists():
            raise PreflightError("refusing to overwrite the S2D extraction output record")
        args.result.write_text(json.dumps(result, indent=2) + "\n")
        receipt.update({"status": "EXECUTION_COMPLETE",
                        "execution_output_sha256": sha256(args.result),
                        "execution_output_path_private": str(args.result),
                        "execution_result_status": result.get("status"),
                        "execution_windows": result.get("windows"),
                        "locked_test_files_opened": False,
                        "locked_test_paths_constructed": False})
        if args.scope == "train-validation":
            receipt["actual_s2c_s2d_bytes"] = tree_bytes(args.s2c_budget_root) + tree_bytes(args.s2d_budget_root)
        _write_json(args.receipt, receipt)
        safe = {k: v for k, v in receipt.items() if k not in {"input_hashes"}}
        print(json.dumps(safe, indent=2))
    except Exception as exc:
        receipt.update({"status": "FAILED", "error_class": type(exc).__name__, "error": str(exc)[:500]})
        _write_json(args.receipt, receipt)
        raise


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fresh receipt gate for cache-derived ISRUC conventional feature extraction."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

from pilot.icml_privileged.s2.audit_isruc_cache import EXPECTED_SPLIT_SHA256, build_allowlist
from pilot.icml_privileged.s2.s2c_acquisition import tree_bytes
from pilot.icml_privileged.s2.s2d_isruc_anomaly import _load_manifest
from pilot.icml_privileged.s2.s2d_isruc_classical import extract
from pilot.icml_privileged.s2.verify_cbramod import sha256


TEST_MODULES = (
    "pilot.icml_privileged.s2.test_s2d_isruc_anomaly",
    "pilot.icml_privileged.s2.test_s2d_isruc_classical",
    "pilot.icml_privileged.s2.test_s2d_run_isruc_classical",
)
CODE_FILES = (
    "pilot/icml_privileged/s2/S2D_CONFIG_V1.json",
    "pilot/icml_privileged/s2/S2D_ISRUC_CLASSIFICATION_CONFIG_V2.json",
    "pilot/icml_privileged/s2/audit_isruc_cache.py",
    "pilot/icml_privileged/s2/s2c_acquisition.py",
    "pilot/icml_privileged/s2/verify_cbramod.py",
    "pilot/icml_privileged/s2/s2d_isruc_anomaly.py",
    "pilot/icml_privileged/s2/s2d_isruc_classical.py",
    "pilot/icml_privileged/s2/s2d_run_isruc_classical.py",
    "pilot/icml_privileged/s2/test_s2d_isruc_anomaly.py",
    "pilot/icml_privileged/s2/test_s2d_isruc_classical.py",
    "pilot/icml_privileged/s2/test_s2d_run_isruc_classical.py",
)


class PreflightError(RuntimeError):
    pass


def validate_manifest_scope(rows: list[dict], expected: set[tuple[str, str, str]]) -> None:
    actual = {(row.get("role"), row.get("kind"), row.get("relative_path")) for row in rows}
    if actual != expected or any(row.get("role") not in {"train", "val"} for row in rows):
        raise PreflightError("cache manifest does not match exact train/validation allowlist")


def ensure_output_namespace_new(path: Path) -> None:
    if path.exists():
        raise PreflightError("refusing to overwrite a previous conventional extraction")


def validate_classification_contract(classifier: dict) -> None:
    if (classifier.get("status") != "sealed_before_validation_metric_inspection"
            or classifier.get("version") != "isruc-exploratory-v2"
            or classifier.get("locked_test_access") is not False
            or classifier.get("cache_input", {}).get("historical_loader_scaling") != "divide by 100 exactly once before all feature arms"):
        raise PreflightError("classification feature contract is not sealed")
    if classifier.get("conventional_features", {}).get("welch", {}).get("post_transform") != "log10(max(integrated_power, 1e-12))":
        raise PreflightError("classification feature contract lacks the sealed log-power transform")


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def _run_tests(project: Path, python: str, log_path: Path) -> dict:
    command = [python, "-m", "unittest", "-v", *TEST_MODULES]
    done = subprocess.run(command, cwd=project, text=True, capture_output=True, check=False)
    combined = done.stdout + done.stderr
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(combined)
    match = re.search(r"Ran (\d+) tests? in [0-9.]+s", combined)
    count = int(match.group(1)) if match else 0
    if done.returncode or count == 0 or "OK" not in combined:
        raise PreflightError("ISRUC conventional-feature regression tests failed")
    return {"exit_code": done.returncode, "test_count": count, "log_sha256": sha256(log_path)}


def preflight(args) -> dict:
    project = args.project.resolve()
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    if (config.get("stage") != "ICML-S2D" or config.get("version") != "s2d-v1.1"
            or config.get("status") != "sealed_before_S2D_validation_signal_inspection"
            or config.get("locked_test_access") is not False):
        raise PreflightError("parent S2D configuration identity or lock mismatch")
    classifier = json.loads(args.classification_config.read_text())
    validate_classification_contract(classifier)
    split_bytes = args.split.read_bytes()
    split_sha = hashlib.sha256(split_bytes).hexdigest()
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise PreflightError("frozen ISRUC split identity mismatch")
    allow = build_allowlist(split_bytes)
    if len({PurePosixPath(x).parts[0] for x in allow["train"]}) != 70 or len({PurePosixPath(x).parts[0] for x in allow["val"]}) != 15:
        raise PreflightError("frozen 70/15 train/validation roles differ")
    manifest_bytes = args.hash_manifest.read_bytes()
    manifest = _load_manifest(manifest_bytes)
    manifest_rows = json.loads(manifest_bytes)
    expected = {(role, kind, rel) for role in ("train", "val")
                for rel in allow[role] for kind in ("sequence", "label")}
    validate_manifest_scope(manifest_rows, expected)
    if set(manifest) != expected:
        raise PreflightError("cache manifest index does not match its row list")
    anomaly = json.loads(args.anomaly_report.read_text())
    if (anomaly.get("roles_read") != ["train"] or anomaly.get("validation_arrays_read") is not False
            or anomaly.get("locked_test_paths_constructed") is not False
            or anomaly.get("anomaly_flag_counts")
            or anomaly.get("private_s2c_hash_manifest_sha256") != hashlib.sha256(manifest_bytes).hexdigest()):
        raise PreflightError("training-only anomaly receipt is invalid or flagged")
    # main() creates the fresh in-progress receipt before calling preflight(); only
    # the participant-derived output namespace must still be absent here.
    ensure_output_namespace_new(args.output)
    if args.output.resolve().is_relative_to(project) or args.receipt.resolve().is_relative_to(project):
        raise PreflightError("participant-derived features/receipts must remain outside Git worktrees")
    row_count = sum(len(allow[role]) for role in ("train", "val")) * 20
    estimated_bytes = row_count * (30 * 4 + 21 * 4 + 8 + 2) + 1_000_000
    used_bytes = tree_bytes(args.s2c_budget_root) + tree_bytes(args.s2d_budget_root)
    if used_bytes + estimated_bytes > int(config["resources"]["total_new_local_bytes_cap"]):
        raise PreflightError("conventional features would exceed the cumulative storage cap")
    return {"config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "classification_config_sha256": sha256(args.classification_config),
            "split_sha256": split_sha,
            "cache_hash_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "anomaly_receipt_sha256": sha256(args.anomaly_report),
            "participants": {"train": 70, "validation": 15, "locked_test": 15},
            "expected_epochs": {"train": 60340, "validation": 14760},
            "estimated_output_bytes": estimated_bytes,
            "current_s2c_s2d_bytes": used_bytes,
            "locked_test_access": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("project", "python", "split", "hash-manifest", "anomaly-report", "config",
                 "classification-config", "data-root", "output", "receipt", "test-log",
                 "launcher", "s2c-budget-root", "s2d-budget-root"):
        parser.add_argument("--" + name, type=Path if name != "python" else str, required=True)
    args = parser.parse_args()
    receipt = {"stage": "ICML-S2D_ISRUC_CLASSICAL", "status": "PREFLIGHT_IN_PROGRESS",
               "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
               "locked_test_access": False, "s3_execution": False}
    if args.receipt.exists():
        raise SystemExit("refusing to overwrite a previous conventional-feature receipt")
    _write(args.receipt, receipt)
    try:
        sources = [args.project / p for p in CODE_FILES if p.endswith(".py")]
        compiled = subprocess.run([args.python, "-m", "py_compile", *map(str, sources)],
                                  cwd=args.project, text=True, capture_output=True, check=False)
        if compiled.returncode:
            raise PreflightError("conventional feature source compilation failed")
        tests = _run_tests(args.project, args.python, args.test_log)
        verified = preflight(args)
        input_hashes = {p: sha256(args.project / p) for p in CODE_FILES}
        input_hashes.update({"launcher": sha256(args.launcher), "split_manifest": sha256(args.split),
                             "cache_hash_manifest": sha256(args.hash_manifest),
                             "training_only_anomaly_receipt": sha256(args.anomaly_report)})
        receipt.update({"status": "PREFLIGHT_PASS_EXECUTION_PENDING", **verified,
                        "input_hashes": input_hashes, "synthetic_tests": tests,
                        "python": sys.version})
        _write(args.receipt, receipt)
        result = extract(SimpleNamespace(split=args.split, split_sha256=verified["split_sha256"],
                                         hash_manifest=args.hash_manifest, data_root=args.data_root,
                                         config=args.config, output=args.output))
        manifest = args.output / "conventional-features.private.json"
        if manifest.exists() or result.get("status") != "FEATURES_COMPLETE" or result.get("locked_test_paths_constructed") is not False:
            raise PreflightError("conventional feature extraction did not produce an isolated complete result")
        args.output.mkdir(parents=True, exist_ok=True)
        result["classification_config_sha256"] = verified["classification_config_sha256"]
        result["classification_config_version"] = "isruc-exploratory-v2"
        manifest.write_text(json.dumps(result, indent=2) + "\n")
        receipt.update({"status": "EXECUTION_COMPLETE", "output_manifest_sha256": sha256(manifest),
                        "locked_test_paths_constructed": False})
        _write(args.receipt, receipt)
        print(json.dumps({k: v for k, v in receipt.items() if k != "input_hashes"}, indent=2))
    except Exception as exc:
        receipt.update({"status": "FAILED", "error_class": type(exc).__name__, "error": str(exc)[:500]})
        _write(args.receipt, receipt)
        raise


if __name__ == "__main__":
    main()

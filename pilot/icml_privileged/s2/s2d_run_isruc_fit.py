#!/usr/bin/env python3
"""Receipt-gated CPU fitting and independent scoring for ISRUC S2D."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from pilot.icml_privileged.s2.s2d_isruc_fit import fit
from pilot.icml_privileged.s2.s2d_verify_isruc_results import verify
from pilot.icml_privileged.s2.verify_cbramod import (
    EXPECTED_CHECKPOINT_SHA256, EXPECTED_REVISION, sha256,
)


TEST_MODULES = (
    "pilot.icml_privileged.s2.test_s2d_isruc_anomaly",
    "pilot.icml_privileged.s2.test_s2d_erp_preprocessing",
    "pilot.icml_privileged.s2.test_s2d_preprocess_erp",
    "pilot.icml_privileged.s2.test_s2d_isruc_features",
    "pilot.icml_privileged.s2.test_s2d_isruc_extract",
    "pilot.icml_privileged.s2.test_s2d_reconcile_isruc_features",
    "pilot.icml_privileged.s2.test_s2d_isruc_fit",
    "pilot.icml_privileged.s2.test_s2d_isruc_classical",
    "pilot.icml_privileged.s2.test_s2d_run_isruc",
    "pilot.icml_privileged.s2.test_s2d_verify_isruc_results",
    "pilot.icml_privileged.s2.test_s2d_run_isruc_fit",
    "pilot.icml_privileged.s2.test_s2d_run_isruc_classical",
)
CODE_FILES = (
    "pilot/icml_privileged/s2/S2D_CONFIG_V1.json",
    "pilot/icml_privileged/s2/S2D_ISRUC_CLASSIFICATION_CONFIG_V2.json",
    "pilot/icml_privileged/s2/s2d_isruc_anomaly.py",
    "pilot/icml_privileged/s2/s2d_erp_preprocessing.py",
    "pilot/icml_privileged/s2/s2d_preprocess_erp.py",
    "pilot/icml_privileged/s2/s2d_isruc_features.py",
    "pilot/icml_privileged/s2/s2d_isruc_classical.py",
    "pilot/icml_privileged/s2/s2d_isruc_extract.py",
    "pilot/icml_privileged/s2/s2d_reconcile_isruc_features.py",
    "pilot/icml_privileged/s2/s2d_isruc_fit.py",
    "pilot/icml_privileged/s2/s2d_verify_isruc_results.py",
    "pilot/icml_privileged/s2/s2d_run_isruc.py",
    "pilot/icml_privileged/s2/s2d_run_isruc_fit.py",
    "pilot/icml_privileged/s2/s2d_run_isruc_classical.py",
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


def require_forward_parity(model: dict, extraction_receipt: dict,
                           model_manifest_sha256: str) -> None:
    parity = model.get("actual_input_forward_parity", {})
    max_abs = parity.get("max_abs_difference")
    receipt_ok = (
        extraction_receipt.get("status") == "EXECUTION_COMPLETE"
        and extraction_receipt.get("execution_result_status") == "FEATURES_COMPLETE"
        and extraction_receipt.get("execution_output_sha256") == model_manifest_sha256
        and extraction_receipt.get("source_revision") == EXPECTED_REVISION
        and extraction_receipt.get("source_checkpoint_sha256") == EXPECTED_CHECKPOINT_SHA256
        and extraction_receipt.get("locked_test_files_opened") is False
        and extraction_receipt.get("locked_test_paths_constructed") is False
        and extraction_receipt.get("roles_to_read") == ["train", "val"]
    )
    # The official extractor's compare_native_forward raises unless torch.allclose
    # succeeds. A measured max difference <= atol is sufficient for that same
    # fixed atol/rtol check and is bound to this manifest by the receipt hash.
    measured_ok = (isinstance(max_abs, (int, float)) and math.isfinite(max_abs)
                   and max_abs >= 0.0 and max_abs <= 1e-6
                   and parity.get("atol") == 1e-6 and parity.get("rtol") == 1e-5)
    if not receipt_ok or not measured_ok:
        raise PreflightError("CBraMod actual-input native forward parity is not verified")


def require_classical_config_binding(classical: dict, config_sha256: str) -> None:
    if (classical.get("classification_config_version") != "isruc-exploratory-v2"
            or classical.get("classification_config_sha256") != config_sha256):
        raise PreflightError("conventional features are not bound to the sealed V2 contract")


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def _run_tests(project: Path, python: str, path: Path) -> dict:
    cmd = [python, "-m", "unittest", "-v", *TEST_MODULES]
    done = subprocess.run(cmd, cwd=project, text=True, capture_output=True, check=False)
    text = done.stdout + done.stderr
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    import re
    match = re.search(r"Ran (\d+) tests? in [0-9.]+s", text)
    count = int(match.group(1)) if match else 0
    if done.returncode or count == 0 or "OK" not in text:
        raise PreflightError("S2D model/metric synthetic regression suite failed")
    return {"command": cmd, "exit_code": done.returncode,
            "test_count": count, "log_sha256": sha256(path)}


def _manifest_paths(manifest: dict, expected_roles: set[str], expected_keys: dict[str, set[str]], project: Path) -> dict[str, dict]:
    output_key = "role_outputs" if "role_outputs" in manifest else "outputs_private"
    outputs = manifest.get(output_key, {})
    if set(outputs) != expected_roles:
        raise PreflightError("feature manifest contains an unexpected data role")
    result = {}
    for role, keys in expected_keys.items():
        rows = outputs[role]
        if set(rows) != keys:
            raise PreflightError(f"unexpected feature families for {role}")
        result[role] = {}
        for key, record in rows.items():
            path = Path(record["path"]).resolve()
            if path.is_relative_to(project) or not path.is_file():
                raise PreflightError("feature output is missing or inside a Git worktree")
            if path.stat().st_size != int(record["bytes"]) or sha256(path) != record["sha256"]:
                raise PreflightError(f"feature output identity mismatch for {role}/{key}")
            result[role][key] = {"bytes": int(record["bytes"]), "sha256": record["sha256"]}
    return result


def preflight(args) -> dict:
    project = args.project.resolve()
    model = json.loads(args.model_manifest.read_text())
    classical = json.loads(args.classical_manifest.read_text())
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    if config.get("stage") != "ICML-S2D-ISRUC-classification" or config.get("version") != "isruc-exploratory-v2":
        raise PreflightError("classification configuration identity mismatch")
    if config.get("status") != "sealed_before_validation_metric_inspection" or config.get("locked_test_access") is not False:
        raise PreflightError("classification contract is not sealed or locked-test safe")
    scope = config.get("scope", {})
    if (scope.get("train_participants") != 70 or scope.get("validation_participants") != 15
            or scope.get("locked_test_participants") != 15 or scope.get("locked_test_access") is not False):
        raise PreflightError("classification participant roles differ from the frozen split")
    parent_path = args.config.parent / config.get("parent_config", "")
    if not parent_path.is_file():
        raise PreflightError("sealed parent S2D configuration is unavailable")
    parent_sha = sha256(parent_path)
    if model.get("status") != "FEATURES_COMPLETE" or model.get("scope") != "train-validation":
        raise PreflightError("CBraMod train/validation feature extraction is incomplete")
    if model.get("config_sha256") != parent_sha:
        raise PreflightError("CBraMod extraction used a different parent S2D configuration")
    if model.get("locked_test_files_opened") is not False or model.get("locked_test_paths_constructed") is not False:
        raise PreflightError("CBraMod feature record does not prove test isolation")
    model_receipt = json.loads(args.model_receipt.read_text())
    require_forward_parity(model, model_receipt, sha256(args.model_manifest))
    identity = model.get("model", {})
    if (identity.get("revision") != EXPECTED_REVISION
            or identity.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256
            or identity.get("strict_load") is not True
            or identity.get("all_pretrained_values_equal_checkpoint") is not True
            or identity.get("model_state_fingerprints_after") != [identity.get("pretrained_encoder_fingerprint"), identity.get("random_encoder_fingerprint")]):
        raise PreflightError("CBraMod pretrained/random model identity checks are incomplete")
    split_bytes = args.split.read_bytes()
    import hashlib
    split_sha = hashlib.sha256(split_bytes).hexdigest()
    if model.get("split_sha256") != split_sha or classical.get("split_sha256") != split_sha:
        raise PreflightError("feature manifests and frozen split differ")
    if model.get("cache_hash_manifest_sha256") != classical.get("cache_hash_manifest_sha256"):
        raise PreflightError("feature families used different source cache manifests")
    if classical.get("status") != "FEATURES_COMPLETE" or classical.get("locked_test_paths_constructed") is not False:
        raise PreflightError("conventional train/validation feature extraction is incomplete")
    require_classical_config_binding(classical, sha256(args.config))
    if (classical.get("train_participants") != 70 or classical.get("validation_participants") != 15
            or model.get("role_windows") != {"train": 60340, "val": 14760}):
        raise PreflightError("feature count does not match the frozen train/validation contract")
    if len(model.get("participant_index_private", {})) != 85 or model.get("participant_index_private") != classical.get("participant_index_private"):
        raise PreflightError("feature manifests disagree about the 85 authorized participant groups")
    model_files = _manifest_paths(model, {"train", "val"}, {
        "train": {"pretrained", "random", "labels", "groups"},
        "val": {"pretrained", "random", "labels", "groups"}}, project)
    classical_proxy = {"outputs_private": classical.get("outputs_private", {})}
    classical_files = _manifest_paths(classical_proxy, {"train", "val"}, {
        "train": {"band_power", "covariance", "labels", "groups"},
        "val": {"band_power", "covariance", "labels", "groups"}}, project)
    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise PreflightError("classification output directory is not empty")
    if args.output_root.resolve().is_relative_to(project) or args.receipt.resolve().is_relative_to(project):
        raise PreflightError("participant-derived metrics must remain outside Git worktrees")
    return {"config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "split_sha256": split_sha,
            "parent_config_sha256": parent_sha,
            "model_manifest_sha256": sha256(args.model_manifest),
            "model_extraction_receipt_sha256": sha256(args.model_receipt),
            "classical_manifest_sha256": sha256(args.classical_manifest),
            "cache_hash_manifest_sha256": model["cache_hash_manifest_sha256"],
            "model_feature_files": model_files, "classical_feature_files": classical_files,
            "participants": {"train": 70, "validation": 15, "locked_test": 15},
            "samples": {"train": 60340, "validation": 14760},
            "locked_test_opened": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("project", "python", "model-manifest", "model-receipt", "classical-manifest", "split", "config",
                 "output-root", "receipt", "test-log", "launcher"):
        parser.add_argument("--" + name, type=Path if name != "python" else str, required=True)
    args = parser.parse_args()
    if args.receipt.exists():
        raise SystemExit("refusing to overwrite a previous classification receipt")
    receipt = {"stage": "ICML-S2D_ISRUC_FIT", "status": "PREFLIGHT_IN_PROGRESS",
               "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
               "locked_test_access": False, "s3_execution": False}
    _write(args.receipt, receipt)
    try:
        source_paths = [args.project / rel for rel in CODE_FILES if rel.endswith(".py")]
        compiled = subprocess.run([args.python, "-m", "py_compile", *map(str, source_paths)],
                                  cwd=args.project, text=True, capture_output=True, check=False)
        if compiled.returncode:
            raise PreflightError("S2D classification source compilation failed")
        tests = _run_tests(args.project, args.python, args.test_log)
        verified_inputs = preflight(args)
        inputs = {rel: sha256(args.project / rel) for rel in CODE_FILES}
        inputs.update({"launcher": sha256(args.launcher),
                       "model_manifest": sha256(args.model_manifest),
                       "model_extraction_receipt": sha256(args.model_receipt),
                       "classical_manifest": sha256(args.classical_manifest),
                       "split_manifest": sha256(args.split)})
        receipt.update({"status": "PREFLIGHT_PASS_EXECUTION_PENDING", **verified_inputs,
                        "input_hashes": inputs, "synthetic_tests": tests,
                        "synthetic_test_log_sha256": tests["log_sha256"],
                        "python": sys.version})
        _write(args.receipt, receipt)
        result = fit(SimpleNamespace(model_manifest=args.model_manifest,
                                     classical_manifest=args.classical_manifest,
                                     split=args.split, config=args.config,
                                     output_root=args.output_root))
        metrics = args.output_root / "isruc-metrics.private.json"
        predictions = args.output_root / "isruc-validation-predictions.private.npz"
        independent = verify(metrics, predictions, args.model_manifest,
                             args.classical_manifest, args.config)
        independent_path = args.output_root / "independent-metric-verification.private.json"
        if independent_path.exists():
            raise PreflightError("refusing to overwrite independent metric verification")
        _write(independent_path, independent)
        receipt.update({"status": "EXECUTION_COMPLETE",
                        "metrics_sha256": sha256(metrics),
                        "predictions_sha256": sha256(predictions),
                        "independent_verification_sha256": sha256(independent_path),
                        "execution_status": result.get("status"),
                        "locked_test_opened": False})
        _write(args.receipt, receipt)
        print(json.dumps({k: v for k, v in receipt.items() if k != "input_hashes"}, indent=2))
    except Exception as exc:
        receipt.update({"status": "FAILED", "error_class": type(exc).__name__, "error": str(exc)[:500]})
        _write(args.receipt, receipt)
        raise


if __name__ == "__main__":
    main()

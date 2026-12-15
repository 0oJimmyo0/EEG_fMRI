#!/usr/bin/env python3
"""Independently reconstruct participant-macro ISRUC validation metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _confusion(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    if y.ndim != 1 or pred.shape != y.shape or len(y) == 0:
        raise ValueError("labels and predictions must be nonempty matching vectors")
    if (y < 0).any() or (y > 4).any() or (pred < 0).any() or (pred > 4).any():
        raise ValueError("class IDs must be in the frozen 0..4 range")
    return np.bincount(y.astype(np.int64) * 5 + pred.astype(np.int64), minlength=25).reshape(5, 5)


def participant_scores(y: np.ndarray, pred: np.ndarray) -> dict:
    cm = _confusion(y, pred)
    support = cm.sum(axis=1)
    present = support > 0
    recall = np.divide(cm.diagonal(), support, out=np.zeros(5, dtype=np.float64), where=support > 0)
    denom = support + cm.sum(axis=0)
    f1 = np.divide(2 * cm.diagonal(), denom, out=np.zeros(5, dtype=np.float64), where=denom > 0)
    n = int(cm.sum())
    observed = float(cm.trace() / n)
    expected = float(np.dot(support, cm.sum(axis=0)) / (n * n))
    kappa = None if np.isclose(1.0 - expected, 0.0, rtol=0.0, atol=1e-15) else float((observed - expected) / (1.0 - expected))
    return {
        "balanced_accuracy": float(recall[present].mean()),
        "macro_f1_present_true_classes": float(f1[present].mean()),
        "cohen_kappa": kappa,
        "n": n,
        "true_class_ids": np.flatnonzero(present).astype(int).tolist(),
        "class_counts": {str(int(i)): int(support[i]) for i in np.flatnonzero(present)},
        "confusion": cm,
    }


def _assert_number(actual, expected, name: str, atol: float = 1e-12) -> float:
    if expected is None or actual is None:
        if expected is not actual:
            raise RuntimeError(f"{name} null handling differs")
        return 0.0
    error = abs(float(actual) - float(expected))
    if not np.isclose(actual, expected, rtol=0.0, atol=atol):
        raise RuntimeError(f"{name} differs by {error:.3g} (absolute tolerance {atol})")
    return error


def validate_feature_contract(config: dict) -> None:
    if (config.get("version") != "isruc-exploratory-v2"
            or config.get("status") != "sealed_before_validation_metric_inspection"
            or config.get("locked_test_access") is not False
            or config.get("conventional_features", {}).get("welch", {}).get("post_transform")
            != "log10(max(integrated_power, 1e-12))"):
        raise RuntimeError("independent verifier requires the sealed V2 log-power contract")


def verify(metrics_path: Path, predictions_path: Path,
           model_manifest_path: Path, classical_manifest_path: Path,
           feature_config_path: Path) -> dict:
    report = json.loads(metrics_path.read_text())
    model_manifest = json.loads(model_manifest_path.read_text())
    classical_manifest = json.loads(classical_manifest_path.read_text())
    config = json.loads(feature_config_path.read_text())
    validate_feature_contract(config)
    if report.get("status") != "EXPLORATORY_VALIDATION_COMPLETE":
        raise RuntimeError("metrics artifact is not a completed exploratory validation result")
    if report.get("roles", {}).get("locked_test_opened") is not False:
        raise RuntimeError("locked-test status is not explicitly false")
    if report.get("config_sha256") != hashlib.sha256(feature_config_path.read_bytes()).hexdigest():
        raise RuntimeError("classification configuration hash mismatch")
    if report.get("model_feature_manifest_sha256") != hashlib.sha256(model_manifest_path.read_bytes()).hexdigest():
        raise RuntimeError("CBraMod feature manifest hash mismatch")
    if report.get("classical_feature_manifest_sha256") != hashlib.sha256(classical_manifest_path.read_bytes()).hexdigest():
        raise RuntimeError("conventional feature manifest hash mismatch")
    roles = model_manifest.get("role_outputs", {})
    val_label = roles.get("val", {}).get("labels")
    val_group = roles.get("val", {}).get("groups")
    if not val_label or not val_group:
        raise RuntimeError("validation label/group manifest entries are missing")

    def read_private(record):
        path = Path(record["path"])
        if not path.is_file() or path.stat().st_size != record["bytes"]:
            raise RuntimeError("validation label/group cache identity mismatch")
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise RuntimeError("validation label/group cache hash mismatch")
        return np.load(path, mmap_mode="r", allow_pickle=False)

    expected_y = np.asarray(read_private(val_label), dtype=np.int64)
    expected_groups = np.asarray(read_private(val_group), dtype=np.int64)
    with np.load(predictions_path, allow_pickle=False) as pred_npz:
        y = np.asarray(pred_npz["y_true"], dtype=np.int64)
        groups = np.asarray(pred_npz["groups"], dtype=np.int64)
        if not np.array_equal(y, expected_y) or not np.array_equal(groups, expected_groups):
            raise RuntimeError("saved evaluation labels/groups differ from sealed validation features")
        group_map = {int(i): sub for sub, i in model_manifest["participant_index_private"].items()}
        if len(group_map) != 85:
            raise RuntimeError("feature mapping does not contain exactly 85 train/validation participants")
        validation_groups = sorted(np.unique(groups).astype(int).tolist())
        if len(validation_groups) != 15 or any(i not in group_map for i in validation_groups):
            raise RuntimeError("prediction groups do not identify exactly 15 validation participants")
        arms = report.get("models", {})
        if set(arms) != set(config["feature_arms"]):
            raise RuntimeError("reported model arms differ from the sealed configuration")
        errors = []
        selected = {}
        for arm, arm_row in arms.items():
            candidates = arm_row.get("candidates", {})
            c_grid = [str(x) for x in config["readout"]["C_grid"]]
            if set(candidates) != set(c_grid):
                raise RuntimeError(f"candidate C grid differs for {arm}")
            recomputed = {}
            for c in c_grid:
                key = f"pred_{arm}_C{c}"
                if key not in pred_npz:
                    raise RuntimeError(f"saved candidate predictions are missing: {key}")
                pred = np.asarray(pred_npz[key], dtype=np.int64)
                if pred.shape != y.shape:
                    raise RuntimeError(f"prediction shape mismatch for {key}")
                participant_metrics = {}
                confusion = np.zeros((5, 5), dtype=np.int64)
                for gid in validation_groups:
                    participant = group_map[gid]
                    idx = groups == gid
                    score = participant_scores(y[idx], pred[idx])
                    participant_metrics[participant] = score
                    confusion += score["confusion"]
                ba = float(np.mean([x["balanced_accuracy"] for x in participant_metrics.values()]))
                mf1 = float(np.mean([x["macro_f1_present_true_classes"] for x in participant_metrics.values()]))
                kappas = [x["cohen_kappa"] for x in participant_metrics.values() if x["cohen_kappa"] is not None]
                kappa = float(np.mean(kappas)) if kappas else None
                saved = candidates[c]
                errors.append(_assert_number(saved["participant_macro_balanced_accuracy"], ba, f"{arm}/{c}/BA"))
                errors.append(_assert_number(saved["participant_macro_macro_f1"], mf1, f"{arm}/{c}/macro-F1"))
                errors.append(_assert_number(saved["participant_macro_cohen_kappa"], kappa, f"{arm}/{c}/kappa"))
                if saved["confusion_matrix_5x5_rows_true_cols_pred"] != confusion.tolist():
                    raise RuntimeError(f"confusion matrix differs for {arm}/{c}")
                recomputed[c] = ba
            selected_key = min(c_grid, key=lambda c: (-recomputed[c], float(c)))
            if str(arm_row.get("selected_C")) != selected_key:
                raise RuntimeError(f"validation selection cannot be independently reproduced for {arm}")
            selected[arm] = selected_key
    return {"status": "INDEPENDENT_METRIC_VERIFICATION_PASS",
            "participant_count": 15, "candidate_count": sum(len(row["candidates"]) for row in arms.values()),
            "max_absolute_metric_error": max(errors, default=0.0),
            "tolerance_absolute": 1e-12, "relative_tolerance": 0.0,
            "selected_C": selected, "locked_test_opened": False,
            "scope": "exploratory cache-derived validation only"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--classical-manifest", type=Path, required=True)
    parser.add_argument("--feature-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.metrics, args.predictions, args.model_manifest,
                    args.classical_manifest, args.feature_config)
    if args.output.exists():
        raise SystemExit("refusing to overwrite independent metric verification")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fit the sealed exploratory ISRUC probes and select C on validation participants."""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pilot.icml_privileged.s2.audit_isruc_cache import build_allowlist
from pilot.icml_privileged.s2.verify_cbramod import (
    EXPECTED_CHECKPOINT_SHA256, EXPECTED_REVISION, sha256,
)


LABELS = np.arange(5)


def _expected_feature_shape(role: str, key: str) -> tuple[int, ...]:
    n = 60340 if role == "train" else 14760 if role == "val" else None
    if n is None:
        raise ValueError("ISRUC fitting only accepts frozen train/validation roles")
    widths = {"pretrained": 1200, "random": 1200, "band_power": 30,
              "covariance": 21, "labels": None, "groups": None}
    if key not in widths:
        raise ValueError(f"unexpected feature family {key}")
    return (n,) if widths[key] is None else (n, widths[key])


def _load_array(path: Path, record: dict, shape: tuple[int, ...] | None = None):
    if not path.is_file() or path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
        raise RuntimeError(f"feature cache is absent or does not match its manifest: {path.name}")
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.dtype.hasobject or (shape is not None and arr.shape != shape) or not np.isfinite(arr).all():
        raise RuntimeError(f"invalid feature cache array: {path.name}")
    return arr


def _participant_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    present = np.unique(y)
    ba = float(balanced_accuracy_score(y, pred))
    mf1 = float(f1_score(y, pred, labels=present, average="macro", zero_division=0))
    kappa = float(cohen_kappa_score(y, pred))
    return {"balanced_accuracy": ba, "macro_f1_present_true_classes": mf1,
            "cohen_kappa": kappa if np.isfinite(kappa) else None,
            "n": int(len(y)), "true_class_ids": present.astype(int).tolist(),
            "class_counts": {str(int(c)): int((y == c).sum()) for c in present}}


def select_C_by_validation(candidates: dict[str, dict], C_grid: list[float]) -> float:
    return min(C_grid, key=lambda c: (-candidates[str(c)]["participant_macro_balanced_accuracy"], c))


def validate_cached_group_role(role: str, present_group_roles: set[str]) -> None:
    expected_role = {"train": "train", "val": "validation"}.get(role)
    if expected_role is None or present_group_roles != {expected_role}:
        raise RuntimeError(f"participant-role leakage in {role} feature cache")


def _evaluate(y: np.ndarray, pred: np.ndarray, groups: np.ndarray,
              group_to_participant: dict[int, str], split_role: dict[str, str]) -> dict:
    group_metrics = {}
    confusion = np.zeros((5, 5), dtype=np.int64)
    for group in sorted(np.unique(groups).astype(int).tolist()):
        participant = group_to_participant[group]
        if split_role.get(participant) not in {"val", "validation"}:
            continue
        mask = groups == group
        metrics = _participant_metrics(y[mask], pred[mask])
        group_metrics[participant] = metrics
        confusion += confusion_matrix(y[mask], pred[mask], labels=LABELS)
    if len(group_metrics) != 15:
        raise RuntimeError(f"expected 15 validation participants, found {len(group_metrics)}")
    kappas = [x["cohen_kappa"] for x in group_metrics.values() if x["cohen_kappa"] is not None]
    return {"participant_count": len(group_metrics),
            "participant_macro_balanced_accuracy": float(np.mean([x["balanced_accuracy"] for x in group_metrics.values()])),
            "participant_macro_macro_f1": float(np.mean([x["macro_f1_present_true_classes"] for x in group_metrics.values()])),
            "participant_macro_cohen_kappa": float(np.mean(kappas)) if kappas else None,
            "participant_level": group_metrics,
            "confusion_matrix_5x5_rows_true_cols_pred": confusion.tolist()}


def fit(args) -> dict:
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    if (config.get("version") != "isruc-exploratory-v2"
            or config.get("status") != "sealed_before_validation_metric_inspection"
            or config.get("locked_test_access") is not False):
        raise RuntimeError("classification configuration is not sealed or does not lock test")
    if config.get("conventional_features", {}).get("welch", {}).get("post_transform") != "log10(max(integrated_power, 1e-12))":
        raise RuntimeError("classification configuration lacks the sealed log-power transform")
    C_grid = config["readout"]["C_grid"]
    if C_grid != [0.01, 0.1, 1.0, 10.0]:
        raise RuntimeError("regularization grid differs from sealed protocol")
    model_manifest = json.loads(args.model_manifest.read_text())
    classical_manifest = json.loads(args.classical_manifest.read_text())
    if (model_manifest.get("status") != "FEATURES_COMPLETE"
            or model_manifest.get("scope") != "train-validation"
            or model_manifest.get("locked_test_files_opened") is not False
            or model_manifest.get("locked_test_paths_constructed") is not False):
        raise RuntimeError("CBraMod feature extraction is not complete")
    model_id = model_manifest.get("model", {})
    if (model_id.get("revision") != EXPECTED_REVISION
            or model_id.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256
            or model_id.get("strict_load") is not True
            or model_id.get("all_pretrained_values_equal_checkpoint") is not True):
        raise RuntimeError("CBraMod source/checkpoint lineage is not fully verified")
    if classical_manifest.get("status") != "FEATURES_COMPLETE" or classical_manifest.get("locked_test_paths_constructed") is not False:
        raise RuntimeError("conventional feature extraction is not complete")
    split_bytes = args.split.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != model_manifest["split_sha256"]:
        raise RuntimeError("split manifest does not match CBraMod feature cache")
    if hashlib.sha256(split_bytes).hexdigest() != classical_manifest.get("split_sha256"):
        raise RuntimeError("split manifest does not match conventional feature cache")
    if model_manifest.get("cache_hash_manifest_sha256") != classical_manifest.get("cache_hash_manifest_sha256"):
        raise RuntimeError("CBraMod and conventional arms used different cache hash manifests")
    if (classical_manifest.get("train_participants") != 70
            or classical_manifest.get("validation_participants") != 15
            or model_manifest.get("role_windows") != {"train": 60340, "val": 14760}):
        raise RuntimeError("model/cache participant or epoch counts differ from the frozen split")
    allow = build_allowlist(split_bytes)
    participant_role = {}
    for role, entries in allow.items():
        for rel in entries:
            # The frozen split uses `val`; downstream metric reports use the
            # full `validation` spelling. Normalize once at this boundary.
            participant_role[Path(rel).parts[0]] = (
                "validation" if role == "val" else role
            )
    group_to_participant = {int(idx): sub for sub, idx in model_manifest["participant_index_private"].items()}
    if len(group_to_participant) != 85:
        raise RuntimeError("frozen participant index is not the 70/15 training-validation partition")
    if set(participant_role) != set(model_manifest["participant_index_private"]):
        raise RuntimeError("feature-cache participants do not exactly match the frozen train/validation split")

    arrays: dict[str, dict[str, np.ndarray]] = {"train": {}, "val": {}}
    for role in ("train", "val"):
        for key, rec in model_manifest["role_outputs"][role].items():
            arrays[role][f"cbramod_{key}"] = _load_array(Path(rec["path"]), rec, _expected_feature_shape(role, key))
        for key, rec in classical_manifest["outputs_private"][role].items():
            arrays[role][f"classical_{key}"] = _load_array(Path(rec["path"]), rec, _expected_feature_shape(role, key))
        # Feature families must use the same exact sample and label sequence.
        if not np.array_equal(arrays[role]["cbramod_labels"], arrays[role]["classical_labels"]):
            raise RuntimeError(f"CBraMod/classical label order differs for {role}")
        if not np.array_equal(arrays[role]["cbramod_groups"], arrays[role]["classical_groups"]):
            raise RuntimeError(f"CBraMod/classical participant grouping differs for {role}")
        n_expected = 60340 if role == "train" else 14760
        if len(arrays[role]["cbramod_labels"]) != n_expected:
            raise RuntimeError(f"unexpected {role} sample count")
        present_group_roles = {participant_role[group_to_participant[int(g)]]
                               for g in np.unique(arrays[role]["cbramod_groups"])}
        validate_cached_group_role(role, present_group_roles)
        expected_group_count = 70 if role == "train" else 15
        if len(np.unique(arrays[role]["cbramod_groups"])) != expected_group_count:
            raise RuntimeError(f"wrong participant coverage in {role} feature cache")
        labels = arrays[role]["cbramod_labels"]
        if not np.array_equal(labels, np.rint(labels)) or not set(np.unique(labels).astype(int)) <= set(range(5)):
            raise RuntimeError(f"invalid cached class labels in {role}")
        expected_dims = {"cbramod_pretrained": 1200, "cbramod_random": 1200,
                         "classical_band_power": 30, "classical_covariance": 21}
        for name, dimension in expected_dims.items():
            if arrays[role][name].ndim != 2 or arrays[role][name].shape[1] != dimension:
                raise RuntimeError(f"unexpected feature dimension for {role}/{name}")

    model_arms = {
        "pretrained_cbramod": (arrays["train"]["cbramod_pretrained"], arrays["val"]["cbramod_pretrained"]),
        "random_cbramod": (arrays["train"]["cbramod_random"], arrays["val"]["cbramod_random"]),
    }
    bp_tr, bp_va = arrays["train"]["classical_band_power"], arrays["val"]["classical_band_power"]
    cov_tr, cov_va = arrays["train"]["classical_covariance"], arrays["val"]["classical_covariance"]
    model_arms.update({
        "band_power": (bp_tr, bp_va), "covariance": (cov_tr, cov_va),
        "band_power_plus_covariance": (np.concatenate((bp_tr, cov_tr), axis=1),
                                       np.concatenate((bp_va, cov_va), axis=1)),
    })
    y_train = np.asarray(arrays["train"]["cbramod_labels"], dtype=np.int64)
    y_val = np.asarray(arrays["val"]["cbramod_labels"], dtype=np.int64)
    g_train = np.asarray(arrays["train"]["cbramod_groups"], dtype=np.int64)
    g_val = np.asarray(arrays["val"]["cbramod_groups"], dtype=np.int64)
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    if ((output_root / "isruc-validation-predictions.private.npz").exists()
            or (output_root / "isruc-metrics.private.json").exists()):
        raise RuntimeError("refusing to overwrite existing S2D classification outputs")

    feature_diagnostics = {}
    train_features = {
        "pretrained_cbramod": arrays["train"]["cbramod_pretrained"],
        "random_cbramod": arrays["train"]["cbramod_random"],
        "band_power": bp_tr, "covariance": cov_tr,
        "band_power_plus_covariance": np.concatenate((bp_tr, cov_tr), axis=1),
    }
    for arm, values in train_features.items():
        std = np.std(np.asarray(values, dtype=np.float64), axis=0)
        if not np.isfinite(std).all() or float(std.max(initial=0.0)) <= 0.0:
            raise RuntimeError(f"training features are degenerate for {arm}")
        feature_diagnostics[arm] = {
            "feature_count": int(values.shape[1]),
            "nonfinite_features": int((~np.isfinite(std)).sum()),
            "constant_features": int((std == 0.0).sum()),
            "minimum_training_std": float(std.min()),
            "maximum_training_std": float(std.max()),
        }

    results = {}
    predictions = {}
    with threadpool_limits(limits=1):
        for arm, (x_train, x_val) in model_arms.items():
            scaler = StandardScaler(copy=True)
            z_train = scaler.fit_transform(np.asarray(x_train, dtype=np.float32))
            z_val = scaler.transform(np.asarray(x_val, dtype=np.float32))
            candidate_metrics = {}
            candidate_predictions = {}
            convergence = {}
            for C in C_grid:
                key = str(C)
                clf = LogisticRegression(
                    C=C, solver="saga", penalty="l2", fit_intercept=True,
                    max_iter=250, tol=0.001, class_weight="balanced",
                    random_state=20261214,
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    clf.fit(z_train, y_train)
                pred = clf.predict(z_val).astype(np.int64)
                metrics = _evaluate(y_val, pred, g_val, group_to_participant, participant_role)
                candidate_metrics[key] = metrics
                candidate_predictions[key] = pred
                convergence[key] = {
                    "n_iter_per_class": np.asarray(clf.n_iter_).astype(int).tolist(),
                    "max_iter": 250,
                    "convergence_warning": any(issubclass(w.category, ConvergenceWarning) for w in caught),
                }
            selected_C = select_C_by_validation(candidate_metrics, C_grid)
            selected_key = str(selected_C)
            results[arm] = {"feature_dim": int(x_train.shape[1]), "selected_C": selected_C,
                            "selection": "highest participant-macro validation balanced accuracy; ties to lower C",
                            "candidates": candidate_metrics, "convergence": convergence}
            predictions[arm] = candidate_predictions

    result = {"status": "EXPLORATORY_VALIDATION_COMPLETE", "config_sha256": sha256(args.config),
              "model_feature_manifest_sha256": sha256(args.model_manifest),
              "classical_feature_manifest_sha256": sha256(args.classical_manifest),
              "split_sha256": hashlib.sha256(split_bytes).hexdigest(),
              "roles": {"training_participants": 70, "validation_participants": 15,
                        "locked_test_participants": 15, "locked_test_opened": False},
              "training_samples": int(len(y_train)), "validation_samples": int(len(y_val)),
              "train_class_counts": {str(int(c)): int((y_train == c).sum()) for c in LABELS},
              "validation_class_counts": {str(int(c)): int((y_val == c).sum()) for c in LABELS},
              "models": results, "training_feature_diagnostics": feature_diagnostics,
              "primary_metric": "participant-macro balanced accuracy",
              "prediction_file": "isruc-validation-predictions.private.npz"}
    saved_predictions = {}
    for arm, by_c in predictions.items():
        for c_key, values in by_c.items():
            saved_predictions[f"pred_{arm}_C{c_key}"] = values
    np.savez(output_root / "isruc-validation-predictions.private.npz",
             y_true=y_val, groups=g_val, **saved_predictions)
    output_root.joinpath("isruc-metrics.private.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--classical-manifest", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(fit(args), indent=2))


if __name__ == "__main__":
    main()

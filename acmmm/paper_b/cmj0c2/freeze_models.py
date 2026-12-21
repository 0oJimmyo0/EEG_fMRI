#!/usr/bin/env python3
"""CMJ-0C2 Task 2 final freeze: hash fitted models/calibrations before Task 3 validation scoring."""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
sys.path.insert(0, str(_HERE))
import cmj0c2_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "CMJ_0C2_PROTOCOL_FROZEN.json"))
    ap.add_argument("--private-root", required=True)
    ap.add_argument("--public-output", default=str(_HERE / "CMJ_0C2_MODEL_FREEZE_RECEIPT.json"))
    ap.add_argument("--private-output", default=None)
    args = ap.parse_args()
    proto_path = Path(args.protocol); proto = json.loads(proto_path.read_text())
    if proto.get("status") != "FROZEN_BEFORE_SOURCE_FEATURE_EXTRACTION_AND_PREDICTOR_FITTING":
        raise RuntimeError("protocol not frozen")
    for rel, h in proto.get("code_hashes", {}).items():
        p = _REPO / rel
        if not p.is_file() or C.sha256_file(p) != h:
            raise RuntimeError(f"protocol code hash mismatch {rel}")
    priv = Path(args.private_root).resolve()
    models_dir = priv / "models"
    required = [
        "ridge_predictors.npz", "source_means.npz", "residual_calibration.npz", "quality_calibration.npz",
        "mlp_predictors_s2027.pt", "mlp_predictors_s2028.pt", "mlp_predictors_s2029.pt",
        "probes_s2027.pt", "probes_s2028.pt", "probes_s2029.pt",
        "remaining_classifiers_s2027.pt", "remaining_classifiers_s2028.pt", "remaining_classifiers_s2029.pt",
        "supervised_detectors_s2027.pt", "supervised_detectors_s2028.pt", "supervised_detectors_s2029.pt",
    ]
    for meta_name in ("fit_predictors_metadata_v1.json", "fit_supervised_detector_metadata_v1.json"):
        if not (priv / meta_name).is_file():
            raise RuntimeError(f"missing fit metadata {meta_name}")
    missing = [f for f in required if not (models_dir / f).is_file()]
    if missing:
        raise RuntimeError(f"missing fitted model/calibration files: {missing}")
    if (priv / "validation_scores_v1.npz").exists():
        raise RuntimeError("validation scoring output already exists before model freeze")
    hashes = {}
    for p in sorted(models_dir.rglob("*")):
        if p.is_file():
            hashes[str(p.relative_to(models_dir))] = {"sha256": C.sha256_file(p), "bytes": int(p.stat().st_size)}
    provenance = {}
    for rel in ("features/extraction_metadata_v1.json", "quality/quality_metadata_v1.json",
                "supervised_source/supervised_source_metadata_v1.json"):
        p = priv / rel
        if not p.is_file():
            raise RuntimeError(f"missing provenance metadata {rel}")
        provenance[rel] = {"sha256": C.sha256_file(p)}
    feature_files = sorted([p for p in (priv / "features").glob("*") if p.is_file()]
                           + [p for p in (priv / "quality").glob("*.npz") if p.is_file()]
                           + [p for p in (priv / "supervised_source").glob("*.npz") if p.is_file()])
    feature_hashes = {str(p.relative_to(priv)): {"sha256": C.sha256_file(p), "bytes": int(p.stat().st_size)}
                      for p in feature_files}
    # Verify roles/metadata status flags.
    fp = json.loads((priv / "fit_predictors_metadata_v1.json").read_text())
    fs = json.loads((priv / "fit_supervised_detector_metadata_v1.json").read_text())
    if fp.get("validation_features_or_labels_loaded") is not False or fs.get("validation_features_or_labels_loaded") is not False:
        raise RuntimeError("fit metadata reports validation access")
    if fp.get("role_manifest_sha256") != C.sha256_file(_HERE / "CMJ_0C2_ROLE_MANIFEST.json"):
        raise RuntimeError("role manifest hash mismatch in fit metadata")
    rec = {
        "schema": "cmj0c2-model-freeze-receipt-v1",
        "status": "FROZEN_BEFORE_VALIDATION_SCORING",
        "protocol_sha256": C.sha256_file(proto_path),
        "role_manifest_sha256": C.sha256_file(_HERE / "CMJ_0C2_ROLE_MANIFEST.json"),
        "frozen_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fitted_models_and_calibration_hashes": hashes,
        "required_files_present": required,
        "provenance_metadata_hashes": provenance,
        "fit_metadata_hashes": {"fit_predictors_metadata_v1.json": C.sha256_file(priv / "fit_predictors_metadata_v1.json"),
                                 "fit_supervised_detector_metadata_v1.json": C.sha256_file(priv / "fit_supervised_detector_metadata_v1.json")},
        "private_feature_hashes": feature_hashes,
        "validation_scored": False,
        "validation_features_or_labels_loaded_during_fit": False,
        "no_validation_tuning": True,
        "training_selection_roles": {"source_train_fit": 54, "source_train_select": 18, "source_train_calibrate": 18},
        "calibration_rule": "calibrate-role clean residual mean/population std; sqrt-mean standardized residual score; threshold=linear p99 per target/family/seed; quality calibration same on 9 indicators per modality; frozen before validation",
        "model_selection_summary": {
            "ridge": {k: {"selected_lambda": v["selected_lambda"], "best_select_metric": v["best_select_metric"]} for k, v in fp["ridge"].items()},
            "mlp_predictors": fp["mlp"],
            "remaining_classifiers": {k: {"best_epoch": v["best_epoch"], "best_select_metric": v["best_select_metric"],
                                          "selected_weight_decay": v["selected_weight_decay"]}
                                      for k, v in fp["remaining_classifiers"].items()},
            "supervised_detectors": fs["seeds"],
        },
    }
    pub = Path(args.public_output); pub.parent.mkdir(parents=True, exist_ok=True)
    pub.write_text(json.dumps(rec, indent=2) + "\n")
    if args.private_output:
        pp = Path(args.private_output); pp.parent.mkdir(parents=True, exist_ok=True)
        pp.write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({"status": rec["status"], "n_files_hashed": len(hashes),
                      "receipt_sha256": C.sha256_file(pub)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

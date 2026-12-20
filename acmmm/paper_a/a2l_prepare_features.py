"""A2-L source_train-only preprocessing and PCA projection preparation.

Reads existing A1-E1A frozen features for source_train/source_select only (never
opens assessment/development role feature files), verifies bitwise agreement of
source_train-only standardization with preserved E1C standardized features for
those roles, fits deterministic source_train-only per-modality PCA for D<512,
writes private source-role transformed features/stats/projections, and a
public-safe aggregate receipt. No official LSMI execution or scoring here.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2l_common as common  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"


def _load_a1e1a_role(feat_receipt: dict[str, Any], modality: str, role: str) -> tuple[np.ndarray, str, str]:
    info = feat_receipt["results"][modality]["roles"][role]
    rel = info["feature_file_path_namespace"]
    p = common.PROJECT_DATA_ROOT / rel
    if not p.is_file():
        raise FileNotFoundError(f"A1-E1A feature file missing: {p}")
    got = common.sha256_file(p)
    if got != info["feature_array_sha256"]:
        raise ValueError(f"A1-E1A feature hash mismatch {modality}/{role}: {got} != {info['feature_array_sha256']}")
    arr = np.asarray(np.load(p, allow_pickle=False), dtype=np.float64)
    expected_rows = common.ROLE_COUNTS[role]
    if arr.shape != (expected_rows, 512):
        raise ValueError(f"A1-E1A feature shape mismatch {modality}/{role}: {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Nonfinite A1-E1A feature values {modality}/{role}")
    return arr, got, rel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--feature-output", type=Path, default=STAGE_ROOT_DEFAULT / "features_v1/train_select_private_v1.npz")
    parser.add_argument("--stats-output", type=Path, default=STAGE_ROOT_DEFAULT / "features_v1/preprocessing_stats_projections_private_v1.npz")
    parser.add_argument("--manifest-output", type=Path, default=STAGE_ROOT_DEFAULT / "features_v1/feature_manifest_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2L_PREPROCESSING_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        freeze = common.require_freeze(stage)
        feat_receipt_path = PUBLIC_RECEIPT_DIR / "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json"
        if common.sha256_file(feat_receipt_path) != common.EXPECTED_E1A_FEATURE_RECEIPT_SHA:
            raise ValueError("A1E1A feature receipt hash mismatch")
        feat_receipt = json.loads(feat_receipt_path.read_text(encoding="utf-8"))
        if feat_receipt.get("status") != "FROZEN_512D_FEATURES_EXTRACTED_ALL_PROTOCOL_R_ROLES_VERIFIED":
            raise ValueError("Unexpected A1E1A feature receipt status")
        e1c_std_path = common.E1C_ROOT_DEFAULT / "lsmi_v1/standardized_features_private_v1.npz"
        if common.sha256_file(e1c_std_path) != common.EXPECTED_E1C_STANDARDIZED_NPZ_SHA:
            raise ValueError("E1C standardized features npz hash mismatch")
        e1c_std = np.load(e1c_std_path, allow_pickle=False)

        raw: dict[str, dict[str, np.ndarray]] = {}
        feature_hashes: dict[str, str] = {}
        feature_paths: dict[str, str] = {}
        for modality in ("video", "audio"):
            raw[modality] = {}
            for role in common.SELECTION_ROLES:
                arr, got, rel = _load_a1e1a_role(feat_receipt, modality, role)
                raw[modality][role] = arr
                feature_hashes[f"{modality}/{role}"] = got
                feature_paths[f"{modality}/{role}"] = rel

        # Source_train-only standardization (exact E1C formula) + bitwise E1C crosscheck.
        std_arrays: dict[str, np.ndarray] = {}
        stats: dict[str, Any] = {}
        e1c_parity: dict[str, Any] = {}
        for modality in ("video", "audio"):
            tr64 = raw[modality]["source_train"]
            mean = tr64.mean(axis=0)
            std = np.maximum(tr64.std(axis=0, ddof=0), common.STD_FLOOR)
            if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 0)):
                raise ValueError(f"Invalid standardization stats {modality}")
            stats[modality] = {
                "mean_sha256": common.sha256_bytes(np.ascontiguousarray(mean, dtype=np.float64).tobytes()),
                "std_sha256": common.sha256_bytes(np.ascontiguousarray(std, dtype=np.float64).tobytes()),
                "std_floor": common.STD_FLOOR,
                "ddof": 0,
                "fit_role": "source_train",
            }
            std_arrays[f"mean__{modality}"] = mean.astype(np.float64)
            std_arrays[f"std__{modality}"] = std.astype(np.float64)
            for role in common.SELECTION_ROLES:
                z64 = (raw[modality][role] - mean) / std
                z32 = z64.astype(np.float32)
                if not np.all(np.isfinite(z32)):
                    raise ValueError(f"Nonfinite standardized features {modality}/{role}")
                std_arrays[f"standardized_float32__{modality}__{role}"] = z32
                saved = np.asarray(e1c_std[f"{modality}__{role}"], dtype=np.float32)
                equal = bool(np.array_equal(z32, saved))
                maxdiff = float(np.max(np.abs(z32.astype(np.float64) - saved.astype(np.float64))))
                e1c_parity[f"{modality}/{role}"] = {
                    "bitwise_equal": equal,
                    "max_abs_diff": maxdiff,
                    "shape": list(z32.shape),
                    "e1c_array_sha256": common.sha256_bytes(np.ascontiguousarray(saved, dtype=np.float32).tobytes()),
                }
                if not equal:
                    raise ValueError(f"Standardized features differ from E1C preserved arrays {modality}/{role}: maxdiff={maxdiff}")

        # Source_train-only deterministic PCA for D<512; D=512 original standardized comparator.
        pca_center: dict[str, np.ndarray] = {}
        pca_vt: dict[str, np.ndarray] = {}
        pca_s: dict[str, np.ndarray] = {}
        for modality in ("video", "audio"):
            tr64 = std_arrays[f"standardized_float32__{modality}__source_train"].astype(np.float64)
            center = tr64.mean(axis=0)
            xc = tr64 - center
            _u, s, vt = np.linalg.svd(xc, full_matrices=False)
            vt = np.array(vt, copy=True)
            for i in range(vt.shape[0]):
                j = int(np.argmax(np.abs(vt[i])))
                if vt[i, j] < 0.0:
                    vt[i] = -vt[i]
            pca_center[modality] = center.astype(np.float64)
            pca_vt[modality] = vt.astype(np.float64)
            pca_s[modality] = np.asarray(s, dtype=np.float64)
            std_arrays[f"pca_center__{modality}"] = pca_center[modality]
            std_arrays[f"pca_Vt__{modality}"] = pca_vt[modality]
            std_arrays[f"pca_singular_values__{modality}"] = pca_s[modality]

        feature_arrays: dict[str, np.ndarray] = {}
        array_meta: dict[str, Any] = {}
        for D in common.DIMS:
            for modality in ("video", "audio"):
                for role in common.SELECTION_ROLES:
                    z32 = std_arrays[f"standardized_float32__{modality}__{role}"]
                    if D == 512:
                        out = z32
                    else:
                        z64 = z32.astype(np.float64)
                        out = ((z64 - pca_center[modality]) @ pca_vt[modality][:D].T).astype(np.float32)
                    if out.shape != (common.ROLE_COUNTS[role], D) or not np.all(np.isfinite(out)):
                        raise ValueError(f"Transformed feature invalid D={D} {modality}/{role}: {out.shape}")
                    key = f"D{D}__{modality}__{role}"
                    feature_arrays[key] = out
                    array_meta[key] = {
                        "shape": list(out.shape),
                        "dtype": "float32",
                        "sha256": common.sha256_bytes(np.ascontiguousarray(out, dtype=np.float32).tobytes()),
                        "all_finite": True,
                    }
                    if D == 512:
                        e1c_parity[f"D512_{modality}/{role}"] = e1c_parity[f"{modality}/{role}"]

        if args.feature_output.exists() or args.stats_output.exists() or args.manifest_output.exists():
            raise FileExistsError("Refusing to overwrite existing A2-L feature/preprocessing private artifacts")
        args.feature_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.feature_output, **feature_arrays)
        np.savez(args.stats_output, **std_arrays)
        manifest = {
            "schema_version": "paper_a_a2l_feature_preprocessing_private_v1",
            "status": "A2L_SOURCE_ROLE_PREPROCESSING_COMPLETED_ASSESSMENT_UNACCESSED",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"),
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "feature_receipt_sha256": common.EXPECTED_E1A_FEATURE_RECEIPT_SHA,
            "source_feature_hashes": feature_hashes,
            "roles_loaded": list(common.SELECTION_ROLES),
            "roles_not_loaded": list(common.ASSESSMENT_ROLES),
            "assessment_raw_feature_files_opened": 0,
            "standardization": "source_train_only per modality per feature mean/std ddof=0 floor=1e-6 -> float32",
            "standardization_stats_hashes": stats,
            "e1c_standardized_bitwise_crosscheck": e1c_parity,
            "pca_convention": "source_train-only centered SVD on standardized float64; Vt top D; deterministic sign row argmax(abs) positive; project ((z_float64-center)@Vt[:D].T).astype(float32); D=512 unprojected standardized",
            "pca_center_hashes": {m: common.sha256_bytes(np.ascontiguousarray(pca_center[m], dtype=np.float64).tobytes()) for m in ("video", "audio")},
            "pca_Vt_hashes": {m: common.sha256_bytes(np.ascontiguousarray(pca_vt[m], dtype=np.float64).tobytes()) for m in ("video", "audio")},
            "pca_singular_values_top5": {m: pca_s[m][:5].tolist() for m in ("video", "audio")},
            "array_meta": array_meta,
            "feature_npz_sha256": common.sha256_file(args.feature_output),
            "stats_npz_sha256": common.sha256_file(args.stats_output),
            "feature_npz_bytes": int(args.feature_output.stat().st_size),
            "stats_npz_bytes": int(args.stats_output.stat().st_size),
        }
        args.manifest_output.write_text(json.dumps(common.json_safe(manifest), indent=2), encoding="utf-8")
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        public = {
            "schema_version": "paper_a_a2l_preprocessing_receipt_v1",
            "status": "A2L_SOURCE_ROLE_PREPROCESSING_COMPLETED_ASSESSMENT_UNACCESSED",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": manifest["freeze_receipt_sha256"],
            "freeze_contract_sha256": manifest["freeze_contract_sha256"],
            "feature_receipt_sha256": common.EXPECTED_E1A_FEATURE_RECEIPT_SHA,
            "source_feature_hashes": feature_hashes,
            "roles_loaded": list(common.SELECTION_ROLES),
            "roles_not_loaded": list(common.ASSESSMENT_ROLES),
            "assessment_raw_feature_files_opened": 0,
            "standardization": manifest["standardization"],
            "standardization_stats_hashes": stats,
            "e1c_standardized_bitwise_crosscheck": e1c_parity,
            "pca_convention": manifest["pca_convention"],
            "pca_center_hashes": manifest["pca_center_hashes"],
            "pca_Vt_hashes": manifest["pca_Vt_hashes"],
            "pca_singular_values_top5": manifest["pca_singular_values_top5"],
            "array_meta": array_meta,
            "feature_npz_sha256": manifest["feature_npz_sha256"],
            "stats_npz_sha256": manifest["stats_npz_sha256"],
            "private_results_sha256": common.sha256_file(args.manifest_output),
            "private_artifact_namespace": "acmmm-data/paper_a-a2l/features_v1",
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing A2-L preprocessing public receipt")
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log = common.write_versioned_log(log_root, "a2l_prepare_features_formal_run", json.dumps({
            "status": public["status"],
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
        }, indent=2))
        print(json.dumps({
            "status": public["status"],
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "log": str(log),
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "a2l_prepare_features_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()

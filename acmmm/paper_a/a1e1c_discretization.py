"""A1-E1C C3 step 1: source_train-only frozen 512-D discretization.

Runs in the native analysis environment (sklearn available). Verifies pinned
A1-E1A feature provenance, fits source_train-only per-modality z-score
standardization and KMeans on the predeclared small resolution grid and seeds,
assigns every frozen role without refitting, and persists private cluster
labels/centers plus a public-safe aggregate receipt for the official PID
representation-level evaluation. Uses no target labels or assessment-role
fitting/selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a1e1c_common as common  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
E1A_ROOT_DEFAULT = common.E1A_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
MODALITIES = ("video", "audio")


def _load_role_rows(manifest_path: Path) -> dict[str, np.ndarray]:
    if common.sha256_file(manifest_path) != common.EXPECTED_PROTOCOL_SHA:
        raise ValueError("Protocol R manifest hash mismatch")
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = man["rows"]
    out = {}
    for role in common.ROLES:
        rr = sorted([x for x in rows if x["role"] == role], key=lambda z: int(z["row_index_in_role"]))
        if len(rr) != {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}[role]:
            raise ValueError(f"Role row count mismatch {role}")
        if [int(x["row_index_in_role"]) for x in rr] != list(range(len(rr))):
            raise ValueError(f"Role row index order mismatch {role}")
        out[role] = np.arange(len(rr), dtype=np.int64)
    if any("confirmation_assess" in set(x["role"] for x in rows) for _ in [0]):
        raise ValueError("Confirmation role present")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--a1e1a-root", type=Path, default=E1A_ROOT_DEFAULT)
    parser.add_argument("--e0r2-root", type=Path, default=common.E0R2_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "discretization_v1/discretized_labels_private_v1.npz")
    parser.add_argument("--private-json", type=Path, default=STAGE_ROOT_DEFAULT / "discretization_v1/discretization_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1C_DISCRETIZATION_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        freeze = common.require_pre_score_freeze(stage)
        manifest_path = Path(args.e0r2_root) / "role_dataset/protocol_r_role_manifest_private_v1.json"
        _load_role_rows(manifest_path)
        feat_receipt_path = PUBLIC_RECEIPT_DIR / "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json"
        if common.sha256_file(feat_receipt_path) != common.EXPECTED_FEATURE_RECEIPT_SHA:
            raise ValueError("A1E1A feature receipt hash mismatch")
        feat_receipt = json.loads(feat_receipt_path.read_text(encoding="utf-8"))
        if feat_receipt.get("status") != "FROZEN_512D_FEATURES_EXTRACTED_ALL_PROTOCOL_R_ROLES_VERIFIED":
            raise ValueError("Unexpected feature receipt status")
        features: dict[str, dict[str, np.ndarray]] = {m: {} for m in MODALITIES}
        feature_hashes: dict[str, str] = {}
        role_counts_expected = {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}
        for modality in MODALITIES:
            for role in common.ROLES:
                info = feat_receipt["results"][modality]["roles"][role]
                rel = info["feature_file_path_namespace"]
                p = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore") / rel
                if common.sha256_file(p) != info["feature_array_sha256"]:
                    raise ValueError(f"Feature array hash mismatch {modality}/{role}")
                arr = np.asarray(np.load(p, allow_pickle=False), dtype=np.float64)
                if arr.shape != (role_counts_expected[role], 512):
                    raise ValueError(f"Feature shape mismatch {modality}/{role}: {arr.shape}")
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"Nonfinite features {modality}/{role}")
                features[modality][role] = arr
                feature_hashes[f"{modality}/{role}"] = common.sha256_file(p)
        roles = {r: np.arange(role_counts_expected[r], dtype=np.int64) for r in common.ROLES}
        stds: dict[str, dict[str, Any]] = {}
        for modality in MODALITIES:
            tr = features[modality]["source_train"]
            mean = tr.mean(axis=0)
            std = tr.std(axis=0, ddof=0)
            std = np.maximum(std, common.C3_DISCRETIZATION_STD_FLOOR)
            if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 0)):
                raise ValueError(f"Invalid source_train standardization stats {modality}")
            stds[modality] = {
                "mean_sha256": common.sha256_bytes(np.ascontiguousarray(mean, dtype=np.float64).tobytes()),
                "std_sha256": common.sha256_bytes(np.ascontiguousarray(std, dtype=np.float64).tobytes()),
                "std_floor": common.C3_DISCRETIZATION_STD_FLOOR,
                "ddof": 0,
                "fit_role": "source_train",
            }
        npz_arrays: dict[str, np.ndarray] = {}
        config_records = []
        determinism_records = []
        for (k_video, k_audio) in common.C3_DISCRETIZATION_RESOLUTION_GRID:
            ks = {"video": int(k_video), "audio": int(k_audio)}
            for seed in common.C3_DISCRETIZATION_SEEDS:
                rec: dict[str, Any] = {"seed": int(seed), "K_video": int(k_video), "K_audio": int(k_audio), "per_modality": {}}
                for modality in MODALITIES:
                    K = ks[modality]
                    tr = features[modality]["source_train"]
                    mean = tr.mean(axis=0)
                    std = np.maximum(tr.std(axis=0, ddof=0), common.C3_DISCRETIZATION_STD_FLOOR)
                    z_tr = (tr - mean) / std
                    km = KMeans(n_clusters=K, random_state=int(seed), **common.C3_KMEANS_PARAMS)
                    km.fit(z_tr)
                    labels_train = np.asarray(km.labels_, dtype=np.int64)
                    centers = np.asarray(km.cluster_centers_, dtype=np.float64)
                    if labels_train.shape != (len(tr),) or centers.shape != (K, 512):
                        raise ValueError("KMeans output shape mismatch")
                    if not (np.all(np.isfinite(centers)) and np.all(np.isfinite(km.inertia_))):
                        raise ValueError("Nonfinite KMeans output")
                    role_labels = {}
                    for role in common.ROLES:
                        Xr = features[modality][role]
                        zr = (Xr - mean) / std
                        lab = np.asarray(km.predict(zr), dtype=np.int64)
                        if lab.shape != (len(Xr),) or int(lab.min()) < 0 or int(lab.max()) >= K:
                            raise ValueError(f"Invalid labels {modality}/{role}")
                        if role == "source_train" and not np.array_equal(lab, labels_train):
                            raise ValueError("KMeans predict vs fit labels mismatch on source_train")
                        counts = np.bincount(lab, minlength=K).astype(np.int64)
                        role_labels[role] = counts.tolist()
                        npz_arrays[f"{modality}__K{K}__s{seed}__{role}__labels"] = lab
                    npz_arrays[f"{modality}__K{K}__s{seed}__centers"] = centers
                    cluster_label_hash = common.sha256_bytes(np.ascontiguousarray(npz_arrays[f"{modality}__K{K}__s{seed}__source_train__labels"], dtype=np.int64).tobytes())
                    # Determinism gate: repeat KMeans fit for seed 0, K=2 only.
                    det = None
                    if int(seed) == 0 and int(K) == 2:
                        km_rep = KMeans(n_clusters=K, random_state=int(seed), **common.C3_KMEANS_PARAMS)
                        km_rep.fit(z_tr)
                        same = bool(np.array_equal(np.asarray(km_rep.labels_, dtype=np.int64), labels_train) and np.array_equal(np.asarray(km_rep.cluster_centers_), centers))
                        det = same
                        determinism_records.append({"modality": modality, "K": K, "seed": int(seed), "repeat_bitwise_equal": same})
                        if not same:
                            raise ValueError(f"KMeans determinism gate failed {modality} K={K} seed=0")
                    rec["per_modality"][modality] = {
                        "K": K,
                        "inertia": float(km.inertia_),
                        "n_iter": int(km.n_iter_),
                        "source_train_label_sha256": cluster_label_hash,
                        "centers_sha256": common.sha256_bytes(np.ascontiguousarray(centers, dtype=np.float64).tobytes()),
                        "cluster_counts_by_role": role_labels,
                        "all_clusters_occupied_all_roles": bool(all(all(c > 0 for c in role_labels[r]) for r in common.ROLES)),
                    }
                config_records.append(rec)
        if len(determinism_records) != 2 or not all(d["repeat_bitwise_equal"] for d in determinism_records):
            raise ValueError("Discretization determinism gate incomplete or failed")
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        if args.private_out.exists() or args.private_json.exists():
            raise FileExistsError("Refusing to overwrite existing discretization private artifact")
        np.savez(args.private_out, **npz_arrays)
        labels_file_sha = common.sha256_file(args.private_out)
        # Storage / CPU
        stage_bytes = 0
        for root, _dirs, files in os.walk(stage):
            for fn in files:
                try:
                    stage_bytes += (Path(root) / fn).stat().st_size
                except FileNotFoundError:
                    pass
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        private = {
            "schema_version": "paper_a_a1e1c_discretization_private_v1",
            "status": "SOURCE_TRAIN_ONLY_DISCRETIZATION_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A1E1C_PRE_SCORE_FREEZE_RECEIPT.json"),
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
            "feature_receipt_sha256": common.EXPECTED_FEATURE_RECEIPT_SHA,
            "feature_hashes": feature_hashes,
            "config": {
                "resolution_grid": [list(x) for x in common.C3_DISCRETIZATION_RESOLUTION_GRID],
                "seeds": list(common.C3_DISCRETIZATION_SEEDS),
                "kmeans_params": common.C3_KMEANS_PARAMS,
                "standardization": "source_train_only_per_modality_mean_std_ddof0_floor_1e-6",
                "fit_role": "source_train",
                "target_labels_used": False,
                "assessment_role_fitting_or_selection": False,
            },
            "standardization_stats_hashes": stds,
            "configs": config_records,
            "determinism_gate": determinism_records,
            "labels_private_npz_sha256": labels_file_sha,
            "labels_private_npz_keys_count": int(len(npz_arrays)),
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
            "stage_apparent_bytes_after": int(stage_bytes),
        }
        args.private_json.parent.mkdir(parents=True, exist_ok=True)
        if args.private_json.exists():
            raise FileExistsError("Refusing to overwrite discretization private JSON")
        args.private_json.write_text(json.dumps(common.json_safe(private), indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e1c_discretization_receipt_v1",
            "status": "SOURCE_TRAIN_ONLY_DISCRETIZATION_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.BASE_HEAD,
            "freeze_receipt_sha256": private["freeze_receipt_sha256"],
            "freeze_contract_sha256": private["freeze_contract_sha256"],
            "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
            "feature_receipt_sha256": common.EXPECTED_FEATURE_RECEIPT_SHA,
            "feature_hashes": feature_hashes,
            "config": private["config"],
            "standardization_stats_hashes": stds,
            "configs": config_records,
            "determinism_gate": determinism_records,
            "labels_private_npz_sha256": labels_file_sha,
            "labels_private_npz_keys_count": int(len(npz_arrays)),
            "private_results_sha256": common.sha256_file(args.private_json),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1c/discretization_v1",
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite discretization public receipt")
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log_path = common.write_versioned_log(
            log_root,
            "e1c_discretization_formal_run",
            json.dumps({
                "status": public["status"],
                "labels_private_npz_sha256": labels_file_sha,
                "public_receipt_sha256": common.sha256_file(args.public_receipt),
                "private_results_sha256": public["private_results_sha256"],
                "cpu_seconds_self": cpu_self,
                "cpu_seconds_children": cpu_child,
                "wall_seconds": wall,
            }, indent=2),
        )
        print(json.dumps({
            "status": public["status"],
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "labels_private_npz_sha256": labels_file_sha,
            "log": str(log_path),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "e1c_discretization_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()

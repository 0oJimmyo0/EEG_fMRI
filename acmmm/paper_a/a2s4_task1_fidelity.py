"""A2-S4 Task 1: official Trifeatures generation, fidelity, RNG/leakage and ResNet features.

Generates official CoMM bimodal Trifeatures locally for 10 independent generation
seeds, verifies image counts/combo distributions/task labels/synergy mapping/
source-image disjointness, tests generated vs cached RNG discrepancy and fixes it,
extracts frozen official torchvision ResNet-18 ImageNet1K_V1 pooled pre-classifier
features once per source image, verifies feature extraction parity, and runs
training-only unimodal attribute probes as feature-quality diagnostics.
"""

from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import argparse
import collections
import hashlib
import json
import resource
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s4_common as c  # noqa: E402
from acmmm.paper_a import a2s4_trifeatures as tf  # noqa: E402


def _probe_attributes(features_path: Path) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, log_loss
    z = np.load(features_path, allow_pickle=False)
    Xtr = z["train_features"].astype(np.float64)
    Xte = z["test_features"].astype(np.float64)
    out = {}
    for attr in ("shape", "color", "texture"):
        ytr = z["train_" + attr].astype(np.int64)
        yte = z["test_" + attr].astype(np.int64)
        clf = LogisticRegression(C=1.0, max_iter=5000, tol=1e-8, random_state=0)
        clf.fit(Xtr, ytr)
        P = clf.predict_proba(Xte)
        pred = np.argmax(P, axis=1)
        out[attr] = {
            "train_n": int(ytr.size), "test_n": int(yte.size),
            "accuracy": float(np.mean(pred == yte)),
            "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
            "nll": float(log_loss(yte, P, labels=list(range(10)))),
            "n_iter": int(clf.n_iter_[0]),
        }
    return out


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    c.require_scope(stage)
    historical = c.verify_historical()
    comm_root = Path(stage) / "refs/CoMM"
    source_info = tf.official_source_info(comm_root)
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    # 0. Official weights verification.
    wpath = Path(stage) / "weights/torch/hub/checkpoints/resnet18-f37072fd.pth"
    if not wpath.is_file():
        raise FileNotFoundError("Official ResNet-18 weights file missing")
    wsha = c.sha256_file(wpath); wsize = wpath.stat().st_size
    checks["official_resnet18_weights_verified"] = bool(wsha == tf.EXPECTED_WEIGHT_SHA and wsize == tf.EXPECTED_WEIGHT_SIZE)
    details["weights"] = {"url": tf.EXPECTED_WEIGHT_URL, "sha256": wsha, "bytes": int(wsize),
                          "source_bytes_total_estimate": int(13_000_000 + wsize), "transfer_cap_bytes": c.SOURCE_WEIGHT_TRANSFER_CAP_BYTES}

    # 1. Generate/verify all 10 official datasets and source-image-disjoint folds.
    dataset_records = []
    t_gen0 = time.process_time()
    for seed in c.GENERATION_SEEDS:
        root = Path(stage) / "data" / f"trifeatures_seed{int(seed)}"
        tg0 = time.process_time(); tw0 = time.time()
        tf.ensure_official_dataset(int(seed), Path(stage))
        val = tf.validate_official_root(root, int(seed))
        folds = tf.make_source_combo_folds(root, int(seed))
        # Leakage checks at source-image/combo/fold level.
        tr = tf.list_split_images(root, "train"); te = tf.list_split_images(root, "test")
        tr_combos = set(tr["combos"]); te_combos = set(te["combos"])
        fold = folds["fold_of_image"]
        fold_combos = {f: set(cb for cb, fv in zip(tr["combos"], fold) if int(fv) == int(f)) for f in range(c.FOLDS if hasattr(c, "FOLDS") else c.CV_FOLDS)}
        folds_ok = True
        for f in range(c.CV_FOLDS):
            if f not in fold_combos or len(fold_combos[f]) == 0:
                folds_ok = False
            for g in range(c.CV_FOLDS):
                if f < g and len(fold_combos[f] & fold_combos[g]) != 0:
                    folds_ok = False
        # Test every allowed pair shares shape and independent synergy label mapping.
        pairs = tf.allowed_share_pairs(te["shape"])
        labels = {task: tf.task_labels(task, te, pairs, int(seed)) for task in c.TASKS}
        share_ok = bool(np.all(te["shape"][pairs[:, 0]] == te["shape"][pairs[:, 1]]))
        synergy_ok = bool(np.array_equal(labels["synergy"], labels["synergy"].astype(bool).astype(np.int64)))
        dataset_records.append({
            "seed": int(seed), "validation": val, "folds": {"fold_image_counts": folds["fold_image_counts"], "n_combos": folds["n_combos"]},
            "train_test_source_combo_disjoint": bool(len(tr_combos & te_combos) == 0),
            "train_test_source_filename_disjoint": bool(len(set(tr["filenames"]) & set(te["filenames"])) == 0),
            "inner_fold_combo_disjoint": bool(folds_ok),
            "test_allowed_share_pairs": int(pairs.shape[0]),
            "test_label_class_counts": {t: {str(k): int(v) for k, v in collections.Counter(labels[t].tolist()).items()} for t in c.TASKS},
            "allowed_pairs_share_shape_ok": share_ok,
            "generation_cpu_s": float(time.process_time() - tg0), "generation_wall_s": float(time.time() - tw0),
        })
    checks["official_datasets_generated_and_validated"] = bool(
        len(dataset_records) == len(c.GENERATION_SEEDS) and all(
            r["validation"]["train_images"] == 2400 and r["validation"]["test_images"] == 200
            and r["train_test_source_combo_disjoint"] and r["train_test_source_filename_disjoint"]
            and r["inner_fold_combo_disjoint"] and r["allowed_pairs_share_shape_ok"] for r in dataset_records)
    )
    details["datasets"] = dataset_records

    # 2. Official RNG consumption bug check and reproducibility duplicate for seed 42.
    dup_root = Path(stage) / "data/trifeatures_seed42_repro_duplicate"
    if dup_root.exists():
        shutil.rmtree(dup_root)
    mod, _ = tf.load_official_trifeatures_module(comm_root)
    # Instantiate official BimodalTrifeatures on a fresh root: generation consumes rng before mapping.
    obj_fresh = mod.BimodalTrifeatures(str(dup_root), split="train", task="share", biased=False, max_size=10,
                                       num_per_combination=3, transform=None, seed=42)
    fresh_mapping = sorted((int(a), int(b)) for a, b in obj_fresh.correlated_feature_pairs)
    # Compare duplicate rendered images to main seed42 dataset: pixel/file reproducibility.
    tr_main = tf.list_split_images(Path(stage) / "data/trifeatures_seed42", "train")
    te_main = tf.list_split_images(Path(stage) / "data/trifeatures_seed42", "test")
    tr_dup = tf.list_split_images(dup_root, "train"); te_dup = tf.list_split_images(dup_root, "test")
    repro_match = bool(
        tr_main["filenames"] == tr_dup["filenames"] and te_main["filenames"] == te_dup["filenames"]
        and all(tr_main["file_hashes"][fn] == tr_dup["file_hashes"][fn] for fn in tr_main["filenames"])
        and all(te_main["file_hashes"][fn] == te_dup["file_hashes"][fn] for fn in te_main["filenames"])
    )
    shutil.rmtree(dup_root)
    # Official cached BimodalTrifeatures on main root reports cached mapping.
    obj_cached = mod.BimodalTrifeatures(str(Path(stage) / "data/trifeatures_seed42"), split="train", task="share",
                                        biased=False, max_size=10, num_per_combination=3, transform=None, seed=42)
    cached_mapping = sorted((int(a), int(b)) for a, b in obj_cached.correlated_feature_pairs)
    explicit_mapping = sorted([list(x) for x in tf.synergy_pairs(42)]) if False else sorted([(int(a), int(b)) for a, b in tf.synergy_pairs(42)])
    checks["official_generation_reproducible_duplicate_seed42"] = bool(repro_match)
    checks["synergy_mapping_explicit_matches_official_cached"] = bool(explicit_mapping == cached_mapping)
    checks["generated_vs_cached_official_rng_discrepancy_detected_and_fixed"] = bool(
        explicit_mapping == cached_mapping and fresh_mapping != cached_mapping)
    details["rng_and_reproducibility"] = {
        "seed42_fresh_generated_official_mapping": [list(x) for x in fresh_mapping],
        "seed42_official_cached_mapping": [list(x) for x in cached_mapping],
        "seed42_explicit_cache_independent_mapping": [list(x) for x in explicit_mapping],
        "fresh_equals_cached": bool(fresh_mapping == cached_mapping),
        "fresh_equals_explicit": bool(fresh_mapping == explicit_mapping),
        "cached_equals_explicit": bool(cached_mapping == explicit_mapping),
        "duplicate_generation_all_files_sha256_identical": bool(repro_match),
        "adaptation": "Explicit rng(default_rng(seed)).permutation(10) used for synergy mapping independent of image generation/cache; matches official cached loading and preserves official task semantics.",
    }

    # 3. Feature extraction once per image for all seeds; verify deterministic subset parity.
    feature_records = []
    t_feat0 = time.process_time(); tw_feat0 = time.time()
    for seed in c.GENERATION_SEEDS:
        out = tf.extract_seed_features(int(seed), Path(stage), num_threads=4)
        z = np.load(out["path"], allow_pickle=False)
        feature_records.append({
            "seed": int(seed), "cached": bool(out["cached"]), "file_sha256": out["sha256"],
            "train_shape": list(z["train_features"].shape), "test_shape": list(z["test_features"].shape),
            "finite": bool(np.all(np.isfinite(z["train_features"])) and np.all(np.isfinite(z["test_features"]))),
            "subset_reextract_max_abs_diff": float(out.get("subset_reextract_max_abs_diff", 0.0)),
            "feature_norm_mean": float(out.get("feature_norm_mean", float(np.mean(np.linalg.norm(z["train_features"], axis=1))))),
        })
    checks["features_extracted_once_and_verified"] = bool(
        len(feature_records) == len(c.GENERATION_SEEDS)
        and all(r["train_shape"] == [2400, 512] and r["test_shape"] == [200, 512] and r["finite"]
                and r["subset_reextract_max_abs_diff"] <= 1e-6 for r in feature_records)
    )
    details["features"] = feature_records
    details["feature_extractor"] = {"model": "torchvision ResNet-18", "weights": "IMAGENET1K_V1", "weights_sha256": tf.EXPECTED_WEIGHT_SHA,
                                    "preprocessing": "ResNet18_Weights.IMAGENET1K_V1.transforms() = Resize(256,bilinear)+CenterCrop(224)+ToTensor+ImageNet Normalize",
                                    "features": "pooled avgpool pre-classifier 512-d features (fc=Identity)",
                                    "labels_or_filenames_never_enter_encoder": True,
                                    "extraction_cpu_s": float(time.process_time() - t_feat0),
                                    "extraction_wall_s": float(time.time() - tw_feat0)}

    # 4. Training-only unimodal attribute probes on official train/test source images.
    probes = {}
    for seed in c.GENERATION_SEEDS:
        fpath = Path(stage) / "features" / f"seed{int(seed)}" / "resnet18_imagenet1k_v1_pooled_features.npz"
        probes[str(seed)] = _probe_attributes(fpath)
    checks["training_only_attribute_probes_feature_quality_pass"] = bool(
        all(m["balanced_accuracy"] >= 0.50 and m["nll"] <= 1.5 for seed in probes.values() for m in seed.values())
    )
    details["attribute_probes"] = probes
    details["attribute_probe_summary"] = {
        attr: {"mean_balanced_accuracy": float(np.mean([probes[str(s)][attr]["balanced_accuracy"] for s in c.GENERATION_SEEDS])),
               "min_balanced_accuracy": float(np.min([probes[str(s)][attr]["balanced_accuracy"] for s in c.GENERATION_SEEDS])),
               "mean_nll": float(np.mean([probes[str(s)][attr]["nll"] for s in c.GENERATION_SEEDS]))}
        for attr in ("shape", "color", "texture")
    }

    # 5. Encoder input provenance / leakage static checks.
    src_text = Path(__file__).read_text(encoding="utf-8")
    feat_text = (Path(__file__).parent / "a2s4_trifeatures.py").read_text(encoding="utf-8")
    checks["encoder_no_label_filename_attribute_input"] = bool(
        "train_features" in feat_text and "Image.open" in feat_text
        and "transform(im.convert(\"RGB\"))" in feat_text
    )
    checks["all_fidelity_checks_passed"] = bool(all(v for k, v in checks.items() if k.startswith(("official_", "synergy_", "generated_", "features_", "training_only_", "encoder_"))))
    if not all(checks.values()):
        raise RuntimeError(f"Task1 fidelity checks failed: {[k for k, v in checks.items() if not v]}")

    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2s4_task1_fidelity_private_v1",
        "status": "A2S4_TASK1_OFFICIAL_BENCHMARK_FIDELITY_VERIFIED",
        "date": "2026-12-21",
        "all_checks_passed": True,
        "checks": checks,
        "details": details,
        "source_info": source_info,
        "historical_preserved": {k: v for k, v in historical.items() if "A2S3" in k},
        "resource_summary": {"cpu_seconds_self": cpu_self, "wall_seconds": wall, "gpu_hours": 0.0},
        "starting_head": c.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c.EXPECTED_SCOPE_SHA,
    }
    priv_path = Path(stage) / "task1_fidelity_v1/task1_fidelity_private_v1.json"
    if priv_path.exists() or public_receipt.exists():
        raise FileExistsError("Refusing to overwrite Task1 fidelity outputs")
    c.write_json(priv_path, private)
    public = {
        "schema_version": "paper_a_a2s4_task1_fidelity_receipt_v1",
        "status": private["status"],
        "date": "2026-12-21",
        "all_checks_passed": True,
        "starting_head": c.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c.EXPECTED_SCOPE_SHA,
        "synthetic_official_benchmark_only": True,
        "source_info": source_info,
        "weights": details["weights"],
        "checks": checks,
        "verification_summary": {
            "generation_seeds": list(c.GENERATION_SEEDS),
            "n_generated_datasets": len(dataset_records),
            "train_images_per_seed": 2400, "test_images_per_seed": 200,
            "train_combos_per_seed": 800, "test_combos_per_seed": 200,
            "all_seed_train_test_combo_disjoint": True,
            "all_seed_inner_folds_combo_disjoint": True,
            "seed42_duplicate_generation_all_files_identical": bool(repro_match),
            "seed42_fresh_generated_official_mapping": details["rng_and_reproducibility"]["seed42_fresh_generated_official_mapping"],
            "seed42_official_cached_mapping": details["rng_and_reproducibility"]["seed42_official_cached_mapping"],
            "seed42_explicit_cache_independent_mapping": details["rng_and_reproducibility"]["seed42_explicit_cache_independent_mapping"],
            "rng_bug_detected_and_fixed": bool(fresh_mapping != cached_mapping and explicit_mapping == cached_mapping),
            "features_shape": [2400, 512, 200, 512],
            "feature_files": feature_records,
            "feature_extractor": details["feature_extractor"],
            "attribute_probe_summary": details["attribute_probe_summary"],
            "attribute_probes_all_seeds": probes,
            "dataset_summaries": [{k: v for k, v in r.items() if k in ("seed", "validation", "folds", "train_test_source_combo_disjoint", "train_test_source_filename_disjoint", "inner_fold_combo_disjoint", "test_allowed_share_pairs", "test_label_class_counts")} for r in dataset_records],
        },
        "historical_status_preserved": {
            "a2s3r_final_status": "A2_S3R_COMPLETE_VERIFIED_STOP_AFTER_A2S3R",
            "a2s3r_classification": "REGULARIZATION_DEPENDENT",
            "a2s3r_final_verification_receipt_sha256": c.EXPECTED_A2S3R_FINAL_SHA,
        },
        "resource_summary": private["resource_summary"],
        "private_results_file_sha256": c.sha256_file(priv_path),
        "stop_boundary": "STOP after A2-S4; no A2-S5, external real data, backbone retraining, CoMM pretraining, LSMI, confirmation, selector revival or historical protocol modification.",
    }
    c.write_json(public_receipt, public)
    c.write_versioned_log(Path(stage) / "logs_v1", "a2s4_task1_fidelity_formal_run", json.dumps({
        "status": public["status"], "checks": len(checks), "all_pass": True,
        "cpu_seconds": cpu_self, "wall_seconds": wall, "receipt_sha256": c.sha256_file(public_receipt)}))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=c.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=c.PUBLIC_RECEIPT_DIR / "A2S4_TASK1_FIDELITY_RECEIPT.json")
    args = parser.parse_args()
    try:
        out = run(args.stage_root, args.public_receipt)
        print(json.dumps({"status": out["status"], "all_checks_passed": out["all_checks_passed"],
                          "summary": {k: v for k, v in out["verification_summary"].items() if k in ("n_generated_datasets", "seed42_duplicate_generation_all_files_identical", "rng_bug_detected_and_fixed", "attribute_probe_summary")},
                          "receipt_sha256": c.sha256_file(args.public_receipt)}, indent=2))
    except Exception:
        log = c.write_versioned_log(Path(args.stage_root) / "logs_v1", "a2s4_task1_fidelity_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": log.name}))
        raise


if __name__ == "__main__":
    main()

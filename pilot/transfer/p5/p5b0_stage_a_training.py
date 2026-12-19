"""P5-B0 Stage A — training-only readiness and fitting.

Uses only the existing verified training-role caches for 12 discovery
participants/15 scans.  No locked-test/development signal, feature, target,
prediction, outcome or private test manifest is accessed.  Fits exactly the
768 prespecified outer configurations (Arm A + Arm C-fixed for 192 allocations
x 2 families) and archives private artifacts and hashes.  Refuses to run
without a fresh PASS readiness receipt.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from collections import Counter
import multiprocessing as mp
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

P5_DIR = Path(__file__).resolve().parent
if str(P5_DIR) not in sys.path:
    sys.path.insert(0, str(P5_DIR))

from p5b0_config import (
    BUDGETS,
    CONFIG_PATH,
    CPU_CORE_HOURS_MAX,
    DATASET_REVISION,
    EXPECTED_ARM_A_CONFIGS,
    EXPECTED_ARM_CF_CONFIGS,
    EXPECTED_CANONICAL_ALLOCATIONS,
    EXPECTED_DATASET_FAMILY,
    EXPECTED_INNER_PARTITIONS,
    EXPECTED_OUTER_FITS,
    FAMILIES,
    FAMILY_DIMS,
    N_PARTICIPANTS,
    P0_ROLE_MANIFEST_SHA256,
    PEAK_STORAGE_BYTES_MAX,
    PRIVATE_ROOT,
    RESOURCE_LIMITS,
    TOLERANCES,
    TRAINING_CODE_FILES,
    UNIVERSES,
    DRAWS,
)
from p5b0_common import (
    canonical_json_sha256,
    check_storage_cap,
    freeze_digest,
    json_read,
    load_training_scans_guarded,
    protocol_binding_hashes,
    require_readiness_receipt,
    save_npz_private,
    scan_records_sha256,
    sha256_file,
    training_code_hashes,
    training_manifest_public_summary,
    tree_bytes,
    write_json,
)
from p5b0_fitting import (
    expected_storage_estimate,
    fit_dataset_family,
    training_reference_variances,
)
from p5b0_guard import assert_private_path, make_private_dir, resolve_attempt_dir
from p5b0_sampling import (
    ARM_A,
    ARM_CF,
    ARMS,
    arm_config_ids,
    build_allocations,
    ordered_folds,
    verify_design,
)

_WORKER: dict[str, Any] = {}


def _worker_fit(task: tuple[str, str]) -> dict[str, Any]:
    dataset_id, family = task
    run_dir: Path = _WORKER["run_dir"]
    allocations = _WORKER["allocations"]
    scans_by_id = _WORKER["scans_by_id"]
    allowed_root: Path = _WORKER["allowed_root"]
    allocation = allocations[dataset_id]
    start_cpu = time.process_time()
    start_wall = time.monotonic()
    fitted = fit_dataset_family(scans_by_id, allocation, family)
    metas: list[dict[str, Any]] = []
    for arm in ARMS:
        arm_data = fitted["arms"][arm]
        artifact_id = f"{dataset_id}-{family}-{arm}"
        artifact_path = run_dir / "fit_artifacts" / f"{artifact_id}.npz"
        arrays = arm_data["arrays"]
        # Fixed key order and dtype for deterministic artifact hashes.
        ordered_arrays = {
            "feature_mean": np.asarray(arrays["feature_mean"], dtype=np.float64),
            "feature_scale": np.asarray(arrays["feature_scale"], dtype=np.float64),
            "coef": np.asarray(arrays["coef"], dtype=np.float64),
            "intercept": np.asarray(arrays["intercept"], dtype=np.float64),
            "outer_singular_values": np.asarray(arrays["outer_singular_values"], dtype=np.float64),
        }
        for key, value in ordered_arrays.items():
            if not np.isfinite(value).all():
                raise ValueError(f"non-finite archived array {key}")
        if ordered_arrays["coef"].shape != (FAMILY_DIMS[family], 64):
            raise ValueError("archived coefficient shape mismatch")
        artifact_sha, artifact_bytes = save_npz_private(artifact_path, ordered_arrays, allowed_root)
        meta = {
            "config_id": f"{dataset_id}|{family}|{arm}",
            "artifact_id": artifact_id,
            "dataset_id": dataset_id,
            "universe": int(fitted["universe"]),
            "draw": int(fitted["draw"]),
            "budget": int(fitted["budget"]),
            "n_participants": int(fitted["n_participants"]),
            "family": str(family),
            "arm": str(arm),
            "allocation_id": str(allocation["allocation_id"]),
            "allocation_key": str(fitted["allocation_key"]),
            "fit_frames": int(fitted["fit_frames"]),
            "n_features": int(fitted["n_features"]),
            "outer_rank": int(fitted["outer_rank"]),
            "artifact_file": f"fit_artifacts/{artifact_id}.npz",
            "artifact_sha256": str(artifact_sha),
            "artifact_bytes": int(artifact_bytes),
            "array_shapes": {k: list(v.shape) for k, v in ordered_arrays.items()},
            "array_dtypes": {k: str(v.dtype) for k, v in ordered_arrays.items()},
            **arm_data["meta"],
        }
        metas.append(meta)
    elapsed_wall = time.monotonic() - start_wall
    elapsed_cpu = time.process_time() - start_cpu
    return {
        "task": f"{dataset_id}|{family}",
        "metas": metas,
        "wall_seconds": float(elapsed_wall),
        "cpu_seconds": float(elapsed_cpu),
    }


def _build_public_receipt(
    manifest: dict[str, Any],
    resources: dict[str, Any],
    *,
    private_execution_receipt_sha256: str,
) -> dict[str, Any]:
    entries = manifest["entries"]
    alpha_counts = Counter(
        f"{float(e['alpha_normalized']):g}"
        for e in entries.values() if e["arm"] == ARM_A
    )
    target_df_counts = Counter(
        f"{float(e['target_df']):g}"
        for e in entries.values() if e["arm"] == ARM_CF
    )
    family_counts = Counter(e["family"] for e in entries.values())
    arm_counts = Counter(e["arm"] for e in entries.values())
    bn_counts = Counter(f"B{e['budget']}_N{e['n_participants']}_{e['family']}" for e in entries.values())
    return {
        "schema": "p5b0-training-execution-receipt-v1",
        "stage": "P5-B0",
        "status": "TRAINING_ONLY_FITS_COMPLETE",
        "verdict": "PASS_TRAINING_ONLY_EXECUTION",
        "starting_commit": manifest["starting_commit"],
        "dataset_revision": manifest["dataset_revision"],
        "p0_role_manifest_sha256": manifest["p0_role_manifest_sha256"],
        "config_sha256": manifest["config_sha256"],
        "freeze_digest": manifest["freeze_digest"],
        "readiness_receipt_sha256": manifest["readiness_receipt_sha256"],
        "training_execution_private_receipt_sha256": private_execution_receipt_sha256,
        "training_manifest_records_sha256": manifest["training_manifest_records_sha256"],
        "allocation_manifest_sha256": manifest["allocation_manifest_sha256"],
        "reference_variances_sha256": manifest["reference_variances_sha256"],
        "fit_manifest_sha256": manifest["fit_manifest_sha256"],
        "counts": {
            "training_participants": 12,
            "training_scans": 15,
            "universes": int(UNIVERSES),
            "draws": int(DRAWS),
            "canonical_allocations": int(EXPECTED_CANONICAL_ALLOCATIONS),
            "dataset_family_combinations": int(EXPECTED_DATASET_FAMILY),
            "outer_fit_configurations": int(EXPECTED_OUTER_FITS),
            "arm_a_configurations": int(EXPECTED_ARM_A_CONFIGS),
            "arm_c_fixed_configurations": int(EXPECTED_ARM_CF_CONFIGS),
            "arm_a_inner_fold_partitions": int(EXPECTED_INNER_PARTITIONS),
            "fit_artifact_count": len(entries),
            "fit_artifact_bytes_total": sum(int(e["artifact_bytes"]) for e in entries.values()),
            "fit_counts_by_family": dict(sorted(family_counts.items())),
            "fit_counts_by_arm": dict(sorted(arm_counts.items())),
            "fit_counts_by_budget_n_family": dict(sorted(bn_counts.items())),
            "arm_a_selected_alpha_normalized_counts": dict(sorted(alpha_counts.items())),
            "arm_c_fixed_target_df_counts": dict(sorted(target_df_counts.items())),
        },
        "resource": {
            "workers": int(resources["workers"]),
            "wall_seconds": float(resources["wall_seconds"]),
            "parent_cpu_seconds": float(resources["parent_cpu_seconds"]),
            "sum_worker_cpu_seconds": float(resources["sum_worker_cpu_seconds"]),
            "total_measured_cpu_seconds": float(resources["total_measured_cpu_seconds"]),
            "measured_cpu_core_hours": float(resources["measured_cpu_core_hours"]),
            "allocated_equivalent_cpu_core_hours": float(resources["allocated_equivalent_cpu_core_hours"]),
            "max_rss_kb_parent": int(resources["max_rss_kb_parent"]),
            "private_tree_bytes_after_fit": int(resources["private_tree_bytes_after_fit"]),
            "storage_cap_bytes": int(PEAK_STORAGE_BYTES_MAX),
            "storage_cap_pass": bool(resources["storage_cap_pass"]),
            "cpu_cap_core_hours": float(CPU_CORE_HOURS_MAX),
            "cpu_cap_pass": bool(resources["cpu_cap_pass"]),
        },
        "locked_test_access": False,
        "development_access": False,
        "gpu_hours": 0,
        "new_checkpoints": 0,
        "neural_training": False,
        "independent_refit_status": "REQUIRES_SEPARATE_STAGE_B",
    }


def run_stage_a(workers: int = 8, run_id: str = "run_01",
                readiness_receipt_path: Path | None = None,
                public_receipt_path: Path | None = None) -> dict[str, Any]:
    if int(workers) < 1 or int(workers) > 16:
        raise ValueError("workers must be 1..16")
    start_wall = time.monotonic()
    start_cpu = time.process_time()
    readiness = require_readiness_receipt(readiness_receipt_path)
    if readiness.get("training_only") is not True:
        raise PermissionError("readiness receipt is not training-only")
    PRIVATE_ROOT.mkdir(parents=True, exist_ok=True)
    os.chmod(PRIVATE_ROOT, 0o700)
    run_dir = resolve_attempt_dir(run_id, PRIVATE_ROOT)
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing P5-B0 run directory: {run_dir}")
    make_private_dir(run_dir, PRIVATE_ROOT)
    storage_estimate = expected_storage_estimate()
    ready_storage = readiness.get("storage_estimate", {})
    if not isinstance(ready_storage, dict) or int(ready_storage.get("planned_total_upper_bound_bytes", -1)) < int(storage_estimate["planned_total_upper_bound_bytes"]):
        raise PermissionError("readiness storage estimate is missing or smaller than frozen calculation")
    planned_storage = int(ready_storage["planned_total_upper_bound_bytes"])
    if planned_storage > PEAK_STORAGE_BYTES_MAX:
        raise MemoryError("planned storage upper bound exceeds 5,000,000,000-byte cap")
    storage_estimate = dict(storage_estimate)
    storage_estimate.update(ready_storage)
    storage_estimate["planned_total_upper_bound_bytes"] = planned_storage
    write_json(run_dir / "storage_estimate_private.json", storage_estimate, mode=0o600)
    check_storage_cap(PRIVATE_ROOT, planned_storage)

    scans, guarded = load_training_scans_guarded(run_dir / "training_manifest_private.json", allowed_root=PRIVATE_ROOT)
    manifest = guarded["manifest"]
    guard_info = guarded["guard"]
    if scan_records_sha256(manifest) != readiness["data_manifest"]["records_sha256"]:
        raise PermissionError("training manifest records hash differs from readiness receipt")
    scans_by_id = {str(s.scan_id): s for s in scans}
    folds = ordered_folds(scans)
    # Verify P0 stored fold participant partitions match P3/P5 sorted-scan semantics.
    p0_folds = manifest.get("folds", [])
    if len(p0_folds) != len(folds):
        raise ValueError("P0 fold count differs from P5 folds")
    for idx, ((fit_ids, held_ids), p0fold) in enumerate(zip(folds, p0_folds)):
        if isinstance(p0fold, dict):
            p0_train, p0_val = p0fold.get("train", []), p0fold.get("validation", [])
        else:
            p0_train, p0_val = p0fold[0], p0fold[1]
        if (
            {str(scans_by_id[s].participant) for s in fit_ids} != {str(scans_by_id[s].participant) for s in p0_train if s in scans_by_id}
            or {str(scans_by_id[s].participant) for s in held_ids} != {str(scans_by_id[s].participant) for s in p0_val if s in scans_by_id}
        ):
            raise ValueError(f"P0 fold participant partition differs from P3/P5 semantics in universe {idx}")
    design = verify_design(folds, scans)
    allocations = build_allocations(folds, scans)
    configs = arm_config_ids(allocations)
    config_by_id = {c["config_id"]: c for c in configs}
    tasks = [(dataset_id, family) for dataset_id in sorted(allocations) for family in FAMILIES]
    if len(tasks) != EXPECTED_DATASET_FAMILY:
        raise AssertionError("task count differs from frozen dataset-family count")

    alloc_payload = {
        "schema": "p5b0-allocations-private-v1",
        "config_sha256": sha256_file(CONFIG_PATH),
        "counts": {"canonical_allocations": len(allocations), "universes": int(UNIVERSES), "draws": int(DRAWS)},
        "allocations": allocations,
    }
    alloc_path = run_dir / "allocations_private.json"
    write_json(alloc_path, alloc_payload, mode=0o600)
    alloc_sha = sha256_file(alloc_path)
    alloc_bytes = int(alloc_path.stat().st_size)
    check_storage_cap(PRIVATE_ROOT, alloc_bytes)

    ref = training_reference_variances(scans_by_id, folds)
    ref_path = run_dir / "reference_variances_private.npz"
    ref_sha, ref_bytes = save_npz_private(ref_path, ref["arrays"], PRIVATE_ROOT)
    ref_summary = {"schema": "p5b0-reference-variances-v1", "arrays_sha256": ref_sha, "arrays_bytes": ref_bytes, "universes": ref["summary"]}
    ref_summary_path = run_dir / "reference_variances_private.json"
    write_json(ref_summary_path, ref_summary, mode=0o600)
    check_storage_cap(PRIVATE_ROOT, ref_bytes)

    global _WORKER
    _WORKER = {
        "scans_by_id": scans_by_id,
        "allocations": allocations,
        "run_dir": run_dir,
        "allowed_root": PRIVATE_ROOT,
    }
    results: list[dict[str, Any]] = []
    failed = None
    try:
        if int(workers) == 1:
            for index, task in enumerate(tasks, start=1):
                results.append(_worker_fit(task))
                if index % 32 == 0 or index == len(tasks):
                    print(f"P5-B0 fit progress {index}/{len(tasks)}", flush=True)
        else:
            with mp.get_context("fork").Pool(processes=int(workers)) as pool:
                for index, row in enumerate(pool.imap_unordered(_worker_fit, tasks, chunksize=1), start=1):
                    results.append(row)
                    if index % 32 == 0 or index == len(tasks):
                        print(f"P5-B0 fit progress {index}/{len(tasks)}", flush=True)
    except Exception as exc:  # preserve failure receipt and partial artifacts
        failed = f"{type(exc).__name__}: {exc}"
        failure_receipt = {
            "schema": "p5b0-training-execution-failed-v1",
            "stage": "P5-B0",
            "status": "TRAINING_EXECUTION_FAILED",
            "error": failed,
            "completed_tasks": len(results),
            "planned_tasks": len(tasks),
            "config_sha256": sha256_file(CONFIG_PATH),
            "readiness_receipt_sha256": readiness["_sha256"],
            "locked_test_access": False,
        }
        write_json(run_dir / "training_execution_failed_private.json", failure_receipt, mode=0o600)
        raise
    if len(results) != len(tasks):
        raise RuntimeError("not all fit tasks completed")

    entries: dict[str, Any] = {}
    for row in results:
        for meta in row["metas"]:
            artifact_id = str(meta["artifact_id"])
            if artifact_id in entries:
                raise ValueError("duplicate artifact id from workers")
            if meta["config_id"] not in config_by_id:
                raise ValueError("worker returned unknown configuration")
            cfg = config_by_id[meta["config_id"]]
            for key in ("dataset_id", "universe", "draw", "budget", "n_participants", "family", "arm", "allocation_key"):
                if meta[key] != cfg[key]:
                    raise ValueError(f"worker metadata mismatch for {key}")
            artifact_path = run_dir / meta["artifact_file"]
            if not artifact_path.is_file():
                raise FileNotFoundError("worker-reported artifact missing")
            if sha256_file(artifact_path) != meta["artifact_sha256"] or artifact_path.stat().st_size != meta["artifact_bytes"]:
                raise ValueError("artifact hash/size mismatch after worker return")
            entries[artifact_id] = meta
    if set(entries) != {c["artifact_id"] for c in configs} or len(entries) != EXPECTED_OUTER_FITS:
        raise ValueError("artifact coverage differs from frozen 768 configurations")
    fit_manifest = {
        "schema": "p5b0-fit-manifest-private-v1",
        "stage": "P5-B0",
        "starting_commit": manifest["starting_commit"] if "starting_commit" in manifest else "cd5684a846a9b398dfa64b26b62e82c152bb8228",
        "dataset_revision": DATASET_REVISION,
        "p0_role_manifest_sha256": P0_ROLE_MANIFEST_SHA256,
        "config_sha256": sha256_file(CONFIG_PATH),
        "freeze_digest": freeze_digest(training_code_hashes(), protocol_binding_hashes()),
        "readiness_receipt_sha256": readiness["_sha256"],
        "training_manifest_records_sha256": scan_records_sha256(manifest),
        "allocation_manifest_sha256": alloc_sha,
        "reference_variances_sha256": ref_sha,
        "design": design,
        "tolerances_predeclared": TOLERANCES,
        "entries": dict(sorted(entries.items())),
    }
    fit_manifest_path = run_dir / "fit_manifest_private.json"
    write_json(fit_manifest_path, fit_manifest, mode=0o600)
    fit_manifest_sha = sha256_file(fit_manifest_path)
    fit_manifest["fit_manifest_sha256"] = fit_manifest_sha
    # Keep manifest self-hash out of its own file body; hash recorded in receipts/report.

    wall_seconds = time.monotonic() - start_wall
    parent_cpu_seconds = time.process_time() - start_cpu
    sum_worker_cpu = sum(float(r["cpu_seconds"]) for r in results)
    sum_worker_wall = sum(float(r["wall_seconds"]) for r in results)
    total_cpu_seconds = parent_cpu_seconds + sum_worker_cpu
    measured_core_hours = total_cpu_seconds / 3600.0
    allocated_equiv = wall_seconds * int(workers) / 3600.0
    cpu_cap_pass = max(measured_core_hours, allocated_equiv) <= CPU_CORE_HOURS_MAX
    private_tree_bytes = tree_bytes(PRIVATE_ROOT)
    storage_cap_pass = private_tree_bytes <= PEAK_STORAGE_BYTES_MAX
    if not cpu_cap_pass:
        raise MemoryError("P5-B0 CPU core-hour cap exceeded")
    if not storage_cap_pass:
        raise MemoryError("P5-B0 peak private storage cap exceeded")
    resources = {
        "workers": int(workers),
        "wall_seconds": float(wall_seconds),
        "sum_unit_wall_seconds": float(sum_worker_wall),
        "parent_cpu_seconds": float(parent_cpu_seconds),
        "sum_worker_cpu_seconds": float(sum_worker_cpu),
        "total_measured_cpu_seconds": float(total_cpu_seconds),
        "measured_cpu_core_hours": float(measured_core_hours),
        "allocated_equivalent_cpu_core_hours": float(allocated_equiv),
        "max_rss_kb_parent": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "private_tree_bytes_after_fit": int(private_tree_bytes),
        "storage_cap_pass": bool(storage_cap_pass),
        "cpu_cap_pass": bool(cpu_cap_pass),
    }
    private_execution = {
        "schema": "p5b0-training-execution-private-v1",
        "stage": "P5-B0",
        "status": "TRAINING_ONLY_FITS_COMPLETE",
        "starting_commit": fit_manifest["starting_commit"],
        "dataset_revision": DATASET_REVISION,
        "config_sha256": fit_manifest["config_sha256"],
        "freeze_digest": fit_manifest["freeze_digest"],
        "readiness_receipt_path": readiness["_path"],
        "readiness_receipt_sha256": readiness["_sha256"],
        "training_manifest_records_sha256": fit_manifest["training_manifest_records_sha256"],
        "allocation_manifest_sha256": alloc_sha,
        "reference_variances_sha256": ref_sha,
        "fit_manifest_path": str(fit_manifest_path),
        "fit_manifest_sha256": fit_manifest_sha,
        "fit_artifact_count": len(entries),
        "fit_artifact_bytes_total": sum(int(e["artifact_bytes"]) for e in entries.values()),
        "resources": resources,
        "storage_estimate": storage_estimate,
        "design": design,
        "tolerances_predeclared": TOLERANCES,
        "locked_test_access": False,
        "development_access": False,
        "guard": guard_info,
    }
    private_exec_path = run_dir / "training_execution_private.json"
    write_json(private_exec_path, private_execution, mode=0o600)
    private_exec_sha = sha256_file(private_exec_path)
    public_receipt = _build_public_receipt(fit_manifest, resources, private_execution_receipt_sha256=private_exec_sha)
    public_path = Path(public_receipt_path) if public_receipt_path is not None else (P5_DIR / "P5B0_TRAINING_EXECUTION_RECEIPT.json")
    write_json(public_path, public_receipt, mode=0o644)
    return {
        "private_execution_receipt": str(private_exec_path),
        "private_execution_sha256": private_exec_sha,
        "fit_manifest_path": str(fit_manifest_path),
        "fit_manifest_sha256": fit_manifest_sha,
        "public_receipt_path": str(public_path),
        "public_receipt_sha256": sha256_file(public_path),
        "resources": resources,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run-id", default="run_01")
    parser.add_argument("--readiness-receipt", type=Path, default=None)
    parser.add_argument("--public-receipt", type=Path, default=None)
    args = parser.parse_args()
    out = run_stage_a(
        workers=args.workers,
        run_id=args.run_id,
        readiness_receipt_path=args.readiness_receipt,
        public_receipt_path=args.public_receipt,
    )
    print(
        f"P5-B0 Stage A complete: fit_manifest_sha256={out['fit_manifest_sha256']} "
        f"public_receipt_sha256={out['public_receipt_sha256']} "
        f"cpu_core_hours={out['resources']['measured_cpu_core_hours']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()

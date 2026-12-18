"""Execute the frozen P4-B0 B360 discovery-cohort bridge."""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path
import resource
import sys
import time
from typing import Any

import numpy as np

P4_DIR = Path(__file__).resolve().parent
if str(P4_DIR) not in sys.path:
    sys.path.insert(0, str(P4_DIR))

from p4b_common import (
    BRIDGE_ARMS,
    BRIDGE_EXECUTION_SCHEMA,
    BRIDGE_PRIVATE,
    BRIDGE_READINESS_SCHEMA,
    DATASET_REVISION,
    P0_ROLE_MANIFEST_SHA256,
    P4_DIR as P4_COMMON_DIR,
    dependency_versions,
    json_read,
    write_json,
    sha256_file,
    manifest_records_sha256,
    t1_modules,
    load_training_scans,
    ordered_folds,
    scans_by_id,
    BRIDGE_SUPPORT,
    BRIDGE_SUPPORT_FRAMES,
)
from p4b_bridge_sampling import build_unit_table, verify_design
from p4b_bridge_fitting import fit_unit

RESULTS_DIR = BRIDGE_PRIVATE / "results_private"
PREDICTIONS_DIR = BRIDGE_PRIVATE / "predictions"
READINESS_PATH = P4_DIR / "P4B_BRIDGE_READINESS_RECEIPT.json"
EXECUTION_PATH = P4_DIR / "P4B_BRIDGE_EXECUTION_RECEIPT.json"

REQUIRED_BOUND = {
    "p4b_common.py",
    "p4b_bridge_sampling.py",
    "p4b_bridge_fitting.py",
    "p4b_bridge_runner.py",
    "p4b_bridge_verify.py",
    "test_p4b_bridge.py",
    "P4B_CONFIG.json",
    "P4B_PROTOCOL_AMENDMENT_V1.md",
    "P4B_SOURCE_AUDIT.md",
    "P4B_STATISTICAL_AMENDMENT.md",
}


def require_readiness_receipt() -> dict[str, Any]:
    if not READINESS_PATH.is_file():
        raise PermissionError("P4-B bridge readiness receipt missing; refusing fit")
    receipt = json_read(READINESS_PATH)
    if receipt.get("schema") != BRIDGE_READINESS_SCHEMA:
        raise PermissionError("unexpected bridge readiness receipt schema")
    if receipt.get("readiness_verdict") != "PASS":
        raise PermissionError("bridge readiness verdict is not PASS")
    if receipt.get("scientific_outcomes_examined_for_gate") is not False:
        raise PermissionError("bridge readiness must not depend on bridge outcomes")
    bound = set()
    for key in ("code_sha256", "config_sha256"):
        section = receipt.get(key)
        if not isinstance(section, dict) or not section:
            raise PermissionError(f"bridge receipt missing {key}")
        for name, expected in section.items():
            path = P4_DIR / name
            if not path.is_file():
                raise PermissionError(f"bound file missing: {name}")
            if sha256_file(path) != expected:
                raise PermissionError(f"stale bridge readiness receipt for {name}")
            bound.add(name)
    if not REQUIRED_BOUND.issubset(bound):
        raise PermissionError(
            f"bridge receipt missing required bindings: {sorted(REQUIRED_BOUND - bound)}"
        )
    reused = receipt.get("reused_sha256", {})
    required_reused = {
        "pilot/transfer/p3/p3_config.py",
        "pilot/transfer/p3/p3_common.py",
        "pilot/transfer/p3/p3_sampling.py",
        "pilot/transfer/p3/p3_fitting.py",
        "pilot/transfer/t1/core.py",
        "pilot/transfer/t1/data.py",
    }
    if not required_reused.issubset(set(reused)):
        raise PermissionError("bridge receipt missing reused source bindings")
    for rel, expected in reused.items():
        path = P4_DIR.parents[2] / rel
        if not path.is_file() or sha256_file(path) != expected:
            raise PermissionError(f"reused source changed: {rel}")
    if receipt.get("dataset_revision") != DATASET_REVISION:
        raise PermissionError("bridge dataset revision mismatch")
    if receipt.get("p0_role_manifest_sha256") != P0_ROLE_MANIFEST_SHA256:
        raise PermissionError("bridge P0 role manifest mismatch")
    if receipt.get("dependencies") != dependency_versions():
        raise PermissionError("dependency versions differ from bridge receipt")
    if not receipt.get("checks", {}).get("all_passed"):
        raise PermissionError("bridge readiness checks did not all pass")
    return receipt


def write_archive(path: Path, predictions: dict[str, dict[str, np.ndarray]],
                  held_ids: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial.npz")
    arrays = {}
    for arm in BRIDGE_ARMS:
        for sid in held_ids:
            arrays[f"{arm}|{sid}"] = np.asarray(predictions[arm][sid], dtype=np.float32)
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays,
                            scan_ids=np.asarray(held_ids),
                            arms=np.asarray(list(BRIDGE_ARMS)))
    os.chmod(temp, 0o400)
    os.replace(temp, path)
    os.chmod(path, 0o400)
    return sha256_file(path)


_WORKER: dict[str, Any] = {}


def _worker_run(unit_id: str) -> dict[str, Any]:
    unit = _WORKER["units"][unit_id]
    archive_path = PREDICTIONS_DIR / f"{unit_id}.npz"
    result_path = RESULTS_DIR / f"{unit_id}.json"
    if archive_path.exists() or result_path.exists():
        if not (archive_path.exists() and result_path.exists()):
            raise RuntimeError(f"incomplete existing bridge output for {unit_id}")
        result = json_read(result_path)
        if sha256_file(archive_path) != result.get("predictions_sha256"):
            raise RuntimeError(f"existing bridge archive hash mismatch for {unit_id}")
        return {"unit_id": unit_id, "resumed": True,
                "wall_seconds": float(result["wall_seconds"]),
                "cpu_seconds": float(result["cpu_seconds"])}
    start_cpu = time.process_time()
    start_wall = time.monotonic()
    fi = int(unit["fold"])
    _, held_ids = _WORKER["folds"][fi]
    fitted = fit_unit(
        _WORKER["scans_by_id"], unit["allocation"], unit["family"],
        tuple(held_ids), _WORKER["common"][fi][0], _WORKER["common"][fi][1],
        _WORKER["t1"],
    )
    predictions = {arm: fitted["arms"][arm]["predictions"] for arm in BRIDGE_ARMS}
    for arm in BRIDGE_ARMS:
        fitted["arms"][arm].pop("predictions", None)
    archive_sha = write_archive(archive_path, predictions, list(held_ids))
    elapsed = time.monotonic() - start_wall
    cpu_elapsed = time.process_time() - start_cpu
    result = {
        "schema": "p4b-bridge-private-unit-result-v1",
        "unit_id": unit_id,
        "allocation_key": unit["allocation_key"],
        "family": unit["family"],
        "fold": fi,
        "budget": int(unit["budget"]),
        "n_participants": int(unit["n_participants"]),
        "allocation": unit["allocation"],
        "labels": unit["label_specs"],
        "label_count": len(unit["label_specs"]),
        "inner_folds": fitted["inner_folds"],
        "arms": fitted["arms"],
        "fit_frames": fitted["fit_frames"],
        "outer_singular_values": [float(x) for x in fitted["outer_singular_values"]],
        "outer_rank": fitted["outer_rank"],
        "common_mean": [float(x) for x in _WORKER["common"][fi][0]],
        "common_variance": [float(x) for x in _WORKER["common"][fi][1]],
        "local_mean": [float(x) for x in fitted["local_mean"]],
        "local_variance": [float(x) for x in fitted["local_variance"]],
        "predictions_file": f"predictions/{unit_id}.npz",
        "predictions_sha256": archive_sha,
        "wall_seconds": float(elapsed),
        "cpu_seconds": float(cpu_elapsed),
        "max_rss_kb_so_far": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    write_json(result_path, result, mode=0o600)
    return {
        "unit_id": unit_id,
        "resumed": False,
        "wall_seconds": float(elapsed),
        "cpu_seconds": float(cpu_elapsed),
        "nmse": {
            arm: float(fitted["arms"][arm]["participant_macro"]["normalized_mse"])
            for arm in BRIDGE_ARMS
        },
    }


def run_bridge(workers: int = 8) -> None:
    receipt = require_readiness_receipt()
    t1_core, _ = t1_modules()
    scans, manifest = load_training_scans()
    if manifest_records_sha256(manifest) != receipt.get("data_manifests", {}).get(
        "feature_records_sha256"
    ):
        raise PermissionError("bridge feature manifest differs from readiness receipt")
    folds = ordered_folds(scans)
    design = verify_design(folds, scans)
    if design["labeled_config_count"] != receipt.get("data_manifests", {}).get("labeled_config_count") \
            or design["unique_unit_count"] != receipt.get("data_manifests", {}).get("unique_unit_count"):
        raise PermissionError("bridge design counts differ from readiness receipt")
    if [int(BRIDGE_SUPPORT[0]), int(BRIDGE_SUPPORT[-1])] != receipt.get("data_manifests", {}).get(
        "bridge_support_frames_inclusive"
    ):
        raise PermissionError("bridge support differs from readiness receipt")
    table = build_unit_table(folds, scans)
    by_id = scans_by_id(scans)
    common = {}
    for fi, (fit_ids, _) in enumerate(folds):
        common[fi] = t1_core.training_scale(
            [by_id[sid].target for sid in fit_ids], BRIDGE_SUPPORT
        )
    BRIDGE_PRIVATE.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(BRIDGE_PRIVATE, 0o700)
    global _WORKER
    _WORKER = {
        "units": table["units"],
        "folds": folds,
        "scans_by_id": by_id,
        "common": common,
        "t1": t1_core,
    }
    unit_ids = list(table["units"].keys())
    workers = max(1, min(int(workers), len(unit_ids)))
    start_wall = time.monotonic()
    start_cpu = time.process_time()
    summaries = []
    if workers == 1:
        for i, uid in enumerate(unit_ids, 1):
            summaries.append(_worker_run(uid))
            if i % 25 == 0 or i == len(unit_ids):
                print(f"bridge progress {i}/{len(unit_ids)} wall={time.monotonic()-start_wall:.1f}s", flush=True)
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(processes=workers) as pool:
            for i, summary in enumerate(pool.imap_unordered(_worker_run, unit_ids, chunksize=1), 1):
                summaries.append(summary)
                if i % 25 == 0 or i == len(unit_ids):
                    print(f"bridge progress {i}/{len(unit_ids)} wall={time.monotonic()-start_wall:.1f}s", flush=True)
    wall = time.monotonic() - start_wall
    parent_cpu = time.process_time() - start_cpu
    archives = sorted(PREDICTIONS_DIR.glob("*.npz"))
    results = sorted(RESULTS_DIR.glob("*.json"))
    sum_unit_cpu = float(sum(r["cpu_seconds"] for r in summaries))
    sum_unit_wall = float(sum(r["wall_seconds"] for r in summaries))
    execution = {
        "schema": BRIDGE_EXECUTION_SCHEMA,
        "created_utc_epoch": time.time(),
        "readiness_receipt_sha256": sha256_file(READINESS_PATH),
        "labeled_config_count": table["labeled_config_count"],
        "unique_unit_count": len(table["units"]),
        "units_run_this_invocation": sum(1 for r in summaries if not r["resumed"]),
        "units_resumed_this_invocation": sum(1 for r in summaries if r["resumed"]),
        "worker_processes": int(workers),
        "prediction_archive_count": len(archives),
        "prediction_archive_bytes": int(sum(p.stat().st_size for p in archives)),
        "private_result_file_count": len(results),
        "support_frames_inclusive": [int(BRIDGE_SUPPORT[0]), int(BRIDGE_SUPPORT[-1])],
        "support_frame_count": int(BRIDGE_SUPPORT_FRAMES),
        "design_verification": {
            k: design[k] for k in (
                "passed", "labeled_config_count", "unique_unit_count",
                "allocations_checked", "held_overlap", "role_violations",
                "budget_mismatches", "support_violations",
                "temporal_nesting_checks", "inner_budget_checks",
            )
        },
        "total_wall_seconds_this_invocation": float(wall),
        "parent_cpu_seconds_this_invocation": float(parent_cpu),
        "sum_unit_wall_seconds": sum_unit_wall,
        "sum_unit_cpu_seconds": sum_unit_cpu,
        "allocated_cpu_core_seconds_estimate": float(sum_unit_cpu + parent_cpu),
        "allocated_cpu_core_hours_estimate": float((sum_unit_cpu + parent_cpu) / 3600.0),
        "max_rss_kb_parent": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    write_json(EXECUTION_PATH, execution, mode=0o644)
    write_json(BRIDGE_PRIVATE / "execution_receipt.json", execution, mode=0o600)
    print(
        f"P4-B0 bridge complete: {len(archives)} units, "
        f"{execution['prediction_archive_bytes']} bytes in {wall:.1f}s wall, "
        f"{execution['allocated_cpu_core_hours_estimate']:.4f} CPU core-h",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify-receipt-only", action="store_true")
    args = parser.parse_args()
    if args.verify_receipt_only:
        require_readiness_receipt()
        print("P4-B bridge readiness receipt verified")
    else:
        run_bridge(workers=args.workers)

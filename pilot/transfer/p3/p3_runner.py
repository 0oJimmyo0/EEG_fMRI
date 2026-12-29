"""Execute the frozen P3 unit matrix and archive private predictions.

Each unique canonical data configuration is fitted once; identical
configurations across allocation policies or at the maximal 480-frame window
across placements reuse the same inner partitions, fits and prediction archive.
"""
from __future__ import annotations

import argparse
import json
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

P3_DIR = Path(__file__).resolve().parent
if str(P3_DIR) not in sys.path:
    sys.path.insert(0, str(P3_DIR))

from p3_common import (
    DATASET_REVISION,
    P0_ROLE_MANIFEST_SHA256,
    PRIVATE,
    ROOT,
    WORKTREE,
    dependency_versions,
    json_read,
    load_training_scans,
    manifest_records_sha256,
    ordered_folds,
    scans_by_id,
    sha256_file,
    t1_modules,
    write_json,
)
from p3_config import (
    ALLOCATIONS,
    ARMS,
    BUDGETS,
    FAMILIES,
    N_PARTICIPANTS,
    P3_DRAWS,
    P3_READINESS_SCHEMA,
    PLACEMENTS,
    SUPPORT,
)
from p3_fitting import fit_unit
from p3_sampling import build_unit_table, verify_p3_design

PREDICTIONS_DIR = PRIVATE / "predictions"
PRIVATE_RESULTS_DIR = PRIVATE / "results_private"

REQUIRED_BOUND = {
    "p3_config.py",
    "p3_common.py",
    "p3_sampling.py",
    "p3_fitting.py",
    "p3_runner.py",
    "p3_audit.py",
    "p3_aggregate.py",
    "p3_verify.py",
    "test_p3.py",
    "P3_CONFIG.json",
    "P3_FROZEN_PROTOCOL.md",
    "P3_SOURCE_MAP.md",
}


def require_readiness_receipt() -> dict[str, Any]:
    path = P3_DIR / "P3_READINESS_RECEIPT.json"
    if not path.is_file():
        raise PermissionError("P3 readiness receipt missing; refusing real fitting")
    receipt = json_read(path)
    if receipt.get("schema") != P3_READINESS_SCHEMA:
        raise PermissionError("unexpected P3 readiness receipt schema")
    if receipt.get("readiness_verdict") != "PASS":
        raise PermissionError("P3 readiness verdict is not PASS")
    if receipt.get("scientific_outcomes_examined_for_gate") is not False:
        raise PermissionError("readiness receipt must not depend on scientific outcomes")
    bound: set[str] = set()
    for key in ("code_sha256", "config_sha256"):
        section = receipt.get(key)
        if not isinstance(section, dict) or not section:
            raise PermissionError(f"readiness receipt missing {key}")
        for name, expected in section.items():
            file_path = P3_DIR / name
            if not file_path.is_file():
                raise PermissionError(f"bound file missing: {name}")
            if sha256_file(file_path) != expected:
                raise PermissionError(f"stale P3 readiness receipt for {name}")
            bound.add(name)
    if not REQUIRED_BOUND.issubset(bound):
        missing = sorted(REQUIRED_BOUND - set(bound))
        raise PermissionError(f"readiness receipt does not bind required files: {missing}")
    audit = receipt.get("audit_sha256", {})
    for name, expected in audit.items():
        path_audit = P3_DIR / name
        if not path_audit.is_file() or sha256_file(path_audit) != expected:
            raise PermissionError(f"stale P3 audit artifact: {name}")
    if "P3_AUDIT.json" not in audit:
        raise PermissionError("readiness receipt does not bind P3_AUDIT.json")
    reused = receipt.get("reused_sha256", {})
    required_reused = {
        "pilot/transfer/t1/core.py",
        "pilot/transfer/t1/data.py",
        "pilot/transfer/p2/p2_config.py",
        "pilot/transfer/p2/p2_sampling.py",
        "pilot/transfer/p2/P2_RESULTS.json",
    }
    if not required_reused.issubset(set(reused)):
        raise PermissionError("readiness receipt missing reused-source bindings")
    for rel, expected in reused.items():
        path_reused = WORKTREE / rel
        if not path_reused.is_file() or sha256_file(path_reused) != expected:
            raise PermissionError(f"reused source changed: {rel}")
    if receipt.get("dataset_revision") != DATASET_REVISION:
        raise PermissionError("readiness dataset revision mismatch")
    if receipt.get("p0_role_manifest_sha256") != P0_ROLE_MANIFEST_SHA256:
        raise PermissionError("readiness P0 role manifest mismatch")
    if receipt.get("dependencies") != dependency_versions():
        raise PermissionError("dependency versions differ from readiness receipt")
    if not receipt.get("checks", {}).get("all_passed"):
        raise PermissionError("readiness checks did not all pass")
    return receipt


def write_archive(path: Path, predictions: dict[str, dict[str, np.ndarray]],
                  held_ids: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial.npz")
    arrays: dict[str, np.ndarray] = {}
    for arm in ARMS:
        for sid in held_ids:
            arrays[f"{arm}|{sid}"] = np.asarray(
                predictions[arm][sid], dtype=np.float32
            )
    with temp.open("wb") as stream:
        np.savez_compressed(
            stream,
            **arrays,
            scan_ids=np.asarray(held_ids),
            arms=np.asarray(list(ARMS)),
        )
    os.chmod(temp, 0o400)
    os.replace(temp, path)
    os.chmod(path, 0o400)
    return sha256_file(path)


_WORKER: dict[str, Any] = {}


def _worker_run(unit_id: str) -> dict[str, Any]:
    unit = _WORKER["units"][unit_id]
    archive_path = PREDICTIONS_DIR / f"{unit_id}.npz"
    result_path = PRIVATE_RESULTS_DIR / f"{unit_id}.json"
    if archive_path.exists() or result_path.exists():
        if not (archive_path.exists() and result_path.exists()):
            raise RuntimeError(f"incomplete existing P3 outputs for {unit_id}")
        result = json_read(result_path)
        if sha256_file(archive_path) != result.get("predictions_sha256"):
            raise RuntimeError(f"existing archive hash mismatch for {unit_id}")
        return {
            "unit_id": unit_id,
            "resumed": True,
            "family": unit["family"],
            "fold": int(unit["fold"]),
            "budget": int(unit["budget"]),
            "n_participants": int(unit["n_participants"]),
            "wall_seconds": float(result["wall_seconds"]),
            "cpu_seconds": float(result["cpu_seconds"]),
            "label_count": len(unit["labels"]),
        }
    start_cpu = time.process_time()
    start_wall = time.monotonic()
    fi = int(unit["fold"])
    _, held_ids = _WORKER["folds"][fi]
    common_mean, common_var = _WORKER["common"][fi]
    fitted = fit_unit(
        _WORKER["scans_by_id"], unit["allocation"], unit["family"],
        tuple(held_ids), common_mean, common_var, _WORKER["t1"],
    )
    arms_predictions = {
        arm: fitted["arms"][arm]["predictions"] for arm in ARMS
    }
    for arm in ARMS:
        fitted["arms"][arm].pop("predictions", None)
    archive_sha = write_archive(
        archive_path, arms_predictions, list(held_ids)
    )
    elapsed = time.monotonic() - start_wall
    cpu_elapsed = time.process_time() - start_cpu
    result = {
        "schema": "p3-private-unit-result-v1",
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
        "outer_singular_values": [
            float(x) for x in fitted["outer_singular_values"]
        ],
        "outer_rank": fitted["outer_rank"],
        "common_mean": [float(x) for x in common_mean],
        "common_variance": [float(x) for x in common_var],
        "local_mean": [float(x) for x in fitted["local_mean"]],
        "local_variance": [float(x) for x in fitted["local_variance"]],
        "predictions_file": f"predictions/{unit_id}.npz",
        "predictions_sha256": archive_sha,
        "wall_seconds": float(elapsed),
        "cpu_seconds": float(cpu_elapsed),
        "max_rss_kb_so_far": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    write_json(result_path, result, mode=0o600)
    nmse = {
        arm: float(fitted["arms"][arm]["participant_macro"]["normalized_mse"])
        for arm in ARMS
    }
    return {
        "unit_id": unit_id,
        "resumed": False,
        "family": unit["family"],
        "fold": fi,
        "budget": int(unit["budget"]),
        "n_participants": int(unit["n_participants"]),
        "wall_seconds": float(elapsed),
        "cpu_seconds": float(cpu_elapsed),
        "label_count": len(unit["label_specs"]),
        "nmse": nmse,
    }


def run_matrix(workers: int = 12) -> None:
    receipt = require_readiness_receipt()
    t1_core, _ = t1_modules()
    scans, manifest = load_training_scans()
    if manifest_records_sha256(manifest) != receipt.get("data_manifests", {}).get(
        "feature_records_sha256"
    ):
        raise PermissionError("feature manifest records differ from readiness receipt")
    folds = ordered_folds(scans)
    design = verify_p3_design(folds, scans)
    if design["labeled_config_count"] != receipt.get("data_manifests", {}).get(
        "labeled_config_count"
    ) or design["unique_unit_count"] != receipt.get("data_manifests", {}).get(
        "unique_unit_count"
    ):
        raise PermissionError("design counts differ from readiness receipt")
    table = build_unit_table(folds, scans)
    by_id = scans_by_id(scans)
    common = {}
    for fi, (fit_ids, _) in enumerate(folds):
        common[fi] = t1_core.training_scale(
            [by_id[sid].target for sid in fit_ids], SUPPORT
        )
    PRIVATE.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    PRIVATE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(PRIVATE, 0o700)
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
    total_wall_start = time.monotonic()
    total_cpu_start = time.process_time()
    summaries: list[dict[str, Any]] = []
    if workers == 1:
        for index, unit_id in enumerate(unit_ids, start=1):
            summary = _worker_run(unit_id)
            summaries.append(summary)
            if index % 25 == 0 or index == len(unit_ids):
                print(
                    f"progress {index}/{len(unit_ids)} "
                    f"wall={time.monotonic() - total_wall_start:.1f}s",
                    flush=True,
                )
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(processes=workers) as pool:
            for index, summary in enumerate(
                pool.imap_unordered(_worker_run, unit_ids, chunksize=1), start=1
            ):
                summaries.append(summary)
                if index % 25 == 0 or index == len(unit_ids):
                    print(
                        f"progress {index}/{len(unit_ids)} "
                        f"wall={time.monotonic() - total_wall_start:.1f}s",
                        flush=True,
                    )
    total_wall = time.monotonic() - total_wall_start
    total_cpu = time.process_time() - total_cpu_start
    archive_files = sorted(PREDICTIONS_DIR.glob("*.npz"))
    result_files = sorted(PRIVATE_RESULTS_DIR.glob("*.json"))
    execution = {
        "schema": "p3-execution-receipt-v1",
        "created_utc_epoch": time.time(),
        "readiness_receipt_sha256": sha256_file(P3_DIR / "P3_READINESS_RECEIPT.json"),
        "labeled_config_count": table["label_count"],
        "unique_unit_count": len(table["units"]),
        "units_run_this_invocation": sum(1 for r in summaries if not r["resumed"]),
        "units_resumed_this_invocation": sum(1 for r in summaries if r["resumed"]),
        "units_by_fold": {
            str(fi): sum(1 for u in table["units"].values() if int(u["fold"]) == fi)
            for fi in range(4)
        },
        "units_by_budget_n_family": {
            f"B{budget}_N{n}_{family}": sum(
                1 for u in table["units"].values()
                if int(u["budget"]) == budget and int(u["n_participants"]) == n
                and u["family"] == family
            )
            for budget in BUDGETS
            for n in N_PARTICIPANTS
            for family in FAMILIES
        },
        "worker_processes": int(workers),
        "prediction_archive_count": len(archive_files),
        "prediction_archive_bytes": int(sum(p.stat().st_size for p in archive_files)),
        "private_result_file_count": len(result_files),
        "design_verification": {
            k: design[k]
            for k in (
                "passed", "labeled_config_count", "unique_unit_count",
                "n9_allocation_policy_shared_labels",
                "anchor_fullsup_identical_at_L480",
                "temporal_nesting_checks",
                "matched_inner_budget_checks",
            )
        },
        "total_wall_seconds_this_invocation": float(total_wall),
        "total_cpu_seconds_this_invocation": float(total_cpu),
        "sum_unit_wall_seconds": float(sum(r["wall_seconds"] for r in summaries)),
        "sum_unit_cpu_seconds": float(sum(r["cpu_seconds"] for r in summaries)),
        "max_rss_kb_parent": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    write_json(PRIVATE / "execution_receipt.json", execution, mode=0o600)
    print(
        f"P3 matrix complete: {len(table['units'])} unique units / "
        f"{table['label_count']} labels, {len(archive_files)} archives, "
        f"{execution['prediction_archive_bytes'] / 1e6:.2f} MB in "
        f"{total_wall:.1f}s wall / {total_cpu:.1f}s parent CPU",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--verify-receipt-only", action="store_true")
    args = parser.parse_args()
    if args.verify_receipt_only:
        require_readiness_receipt()
        print("P3 readiness receipt verified")
        return
    run_matrix(workers=args.workers)


if __name__ == "__main__":
    main()

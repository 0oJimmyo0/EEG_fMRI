"""Execute the frozen P2-B and P2-C matrices and archive private predictions."""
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

from p2_common import (
    DATASET_REVISION,
    P0_ROLE_MANIFEST_SHA256,
    P1_DIR,
    P2_DIR,
    PRIVATE,
    ROOT,
    dependency_versions,
    json_read,
    load_training_scans,
    manifest_records_sha256,
    ordered_folds,
    scans_by_id,
    sha256_bytes,
    sha256_file,
    t1_modules,
    write_json,
)
from p2_config import (
    BUDGETS,
    FIXED_ALPHAS,
    FAMILIES,
    N_PARTICIPANTS,
    P1_DRAWS,
    P2C_DRAWS,
    PRIMARY_FAMILIES,
    SCHEMA,
    SUPPORT,
)
from p2_fitting import evaluate_predictions, fit_predict_outer, select_alpha_3fold
from p2_sampling import (
    build_p2c_allocation,
    p1_build_allocation,
    p2b_config_id,
    p2b_fixed_config_id,
    p2c_config_id,
    verify_p2c_balance,
    waveform_coverage,
)

PREDICTIONS_DIR = PRIVATE / "predictions"
PRIVATE_RESULTS_DIR = PRIVATE / "results_private"
REQUIRED_BOUND = {
    "p2_config.py",
    "p2_common.py",
    "p2_sampling.py",
    "p2_fitting.py",
    "p2_runner.py",
    "p2_audit.py",
    "p2_aggregate.py",
    "p2_verify.py",
    "test_p2.py",
    "P2_CONFIG.json",
    "P2_FROZEN_PROTOCOL.md",
    "P2_SOURCE_MAP.md",
}


def require_readiness_receipt() -> dict[str, Any]:
    path = P2_DIR / "P2_READINESS_RECEIPT.json"
    if not path.is_file():
        raise PermissionError("P2 readiness receipt missing; refusing real fitting")
    receipt = json_read(path)
    if receipt.get("schema") != "p2-readiness-receipt-v1":
        raise PermissionError("unexpected P2 readiness receipt schema")
    if receipt.get("readiness_verdict") != "PASS":
        raise PermissionError("P2 readiness verdict is not PASS")
    if receipt.get("scientific_outcomes_examined_for_gate") is not False:
        raise PermissionError("readiness receipt must not depend on scientific outcomes")
    bound = {}
    for key in ("code_sha256", "config_sha256"):
        section = receipt.get(key)
        if not isinstance(section, dict) or not section:
            raise PermissionError(f"readiness receipt missing {key}")
        for name, expected in section.items():
            if name in bound:
                continue
            file_path = P2_DIR / name
            if not file_path.is_file():
                raise PermissionError(f"bound file missing: {name}")
            actual = sha256_file(file_path)
            if actual != expected:
                raise PermissionError(f"stale P2 readiness receipt for {name}")
            bound[name] = actual
    if not REQUIRED_BOUND.issubset(bound):
        missing = sorted(REQUIRED_BOUND - set(bound))
        raise PermissionError(f"readiness receipt does not bind required files: {missing}")
    if receipt.get("dataset_revision") != DATASET_REVISION:
        raise PermissionError("readiness dataset revision mismatch")
    if receipt.get("p0_role_manifest_sha256") != P0_ROLE_MANIFEST_SHA256:
        raise PermissionError("readiness P0 role manifest mismatch")
    if receipt.get("dependencies") != dependency_versions():
        raise PermissionError("dependency versions differ from readiness receipt")
    if not receipt.get("checks", {}).get("all_passed"):
        raise PermissionError("readiness checks did not all pass")
    p1_receipt = receipt.get("p1_bound_sha256", {})
    for name, expected in p1_receipt.items():
        path = P1_DIR / name
        if not path.is_file() or sha256_file(path) != expected:
            raise PermissionError(f"P1 bound file changed: {name}")
    return receipt


def write_archive(path: Path, predictions: dict[str, np.ndarray],
                  scan_ids: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial.npz")
    with temp.open("wb") as stream:
        np.savez_compressed(
            stream,
            **{sid: np.asarray(pred, dtype=np.float32) for sid, pred in predictions.items()},
            scan_ids=np.asarray(scan_ids),
        )
    os.chmod(temp, 0o400)
    os.replace(temp, path)
    os.chmod(path, 0o400)
    return sha256_file(path)


def _run_or_resume(suite: str, cid: str, allocation: dict[str, Any],
                   family: str, held_ids: tuple[str, ...],
                   common_mean: np.ndarray, common_var: np.ndarray,
                   t1_core, fixed_alpha: float | None = None) -> dict[str, Any]:
    archive_path = PREDICTIONS_DIR / f"{cid}.npz"
    result_path = PRIVATE_RESULTS_DIR / f"{cid}.json"
    if archive_path.exists() or result_path.exists():
        if not (archive_path.exists() and result_path.exists()):
            raise RuntimeError(f"incomplete existing P2 outputs for {cid}")
        result = json_read(result_path)
        if sha256_file(archive_path) != result.get("predictions_sha256"):
            raise RuntimeError(f"existing archive hash mismatch for {cid}")
        return result
    start_cpu = time.process_time()
    start_wall = time.monotonic()
    if fixed_alpha is None:
        selection = select_alpha_3fold(scans_by_id_map, allocation, family, t1_core)
        alpha = selection["selected_alpha_normalized"]
    else:
        alpha = float(fixed_alpha)
        selection = {
            "selection_mode": "fixed-normalized-alpha",
            "selected_alpha_normalized": alpha,
            "alpha_curve": None,
            "alpha_curve_by_string": None,
            "inner_fold_count": 0,
            "inner_fit_frames_per_fold": None,
            "inner_val_frames_per_fold": None,
            "inner_folds": [],
        }
    outer = fit_predict_outer(
        scans_by_id_map, allocation, family, held_ids, alpha, t1_core,
    )
    evaluation = evaluate_predictions(
        scans_by_id_map, outer["predictions"], held_ids, common_mean, common_var,
        outer["local_mean"], outer["local_variance"], t1_core,
    )
    archive_sha = write_archive(archive_path, outer["predictions"], list(held_ids))
    elapsed = time.monotonic() - start_wall
    cpu_elapsed = time.process_time() - start_cpu
    result = {
        "schema": "p2-private-config-result-v1",
        "suite": suite,
        "config_id": cid,
        "family": family,
        "fold": int(allocation["fold"]),
        "draw": int(allocation["draw"]),
        "budget": int(allocation["budget"]),
        "n_participants": int(allocation["n_participants"]),
        "allocation": allocation,
        "waveform_coverage": waveform_coverage(allocation),
        "selection": selection,
        "selected_alpha_normalized": float(alpha),
        "fit_frames": outer["fit_frames"],
        "predictions_file": f"predictions/{cid}.npz",
        "predictions_sha256": archive_sha,
        "common_mean": common_mean.tolist(),
        "common_variance": common_var.tolist(),
        "local_mean": outer["local_mean"].tolist(),
        "local_variance": outer["local_variance"].tolist(),
        "per_scan": evaluation["per_scan"],
        "participant_macro": evaluation["participant_macro"],
        "participant_macro_budget_local": evaluation["participant_macro_budget_local"],
        "scan_count": evaluation["scan_count"],
        "participant_count": evaluation["participant_count"],
        "wall_seconds": float(elapsed),
        "cpu_seconds": float(cpu_elapsed),
        "max_rss_kb_so_far": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    write_json(result_path, result, mode=0o600)
    print(
        f"{cid} alpha={alpha:.3g} "
        f"nmse={evaluation['participant_macro']['normalized_mse']:.6f} "
        f"wall={elapsed:.2f}s",
        flush=True,
    )
    return result


scans_by_id_map: dict[str, Any] = {}
_WORKER_COMMON: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_WORKER_T1_CORE: Any = None


def _suite_jobs(suite: str, folds, scans) -> list[tuple[Any, ...]]:
    jobs: list[tuple[Any, ...]] = []
    for fi, (_, held_ids) in enumerate(folds):
        held = tuple(held_ids)
        draws = P1_DRAWS if suite in ("p2b", "p2b_fixed") else P2C_DRAWS
        for di in range(draws):
            for budget in BUDGETS:
                ns = N_PARTICIPANTS if suite != "p2b_fixed" else (3, 9)
                for n in ns:
                    if suite == "p2c":
                        allocation = build_p2c_allocation(fi, di, budget, n, folds, scans)
                    else:
                        allocation = p1_build_allocation(fi, di, budget, n, folds, scans)
                    families = FAMILIES if suite != "p2b_fixed" else PRIMARY_FAMILIES
                    for family in families:
                        if suite == "p2b":
                            cid = p2b_config_id(fi, di, budget, n, family)
                            jobs.append((suite, cid, allocation, family, held, None))
                        elif suite == "p2b_fixed":
                            for alpha in FIXED_ALPHAS:
                                cid = p2b_fixed_config_id(fi, di, budget, n, family, alpha)
                                jobs.append((suite, cid, allocation, family, held, alpha))
                        else:
                            cid = p2c_config_id(fi, di, budget, n, family)
                            jobs.append((suite, cid, allocation, family, held, None))
    return jobs


def _worker_run(job: tuple[Any, ...]) -> dict[str, Any]:
    suite, cid, allocation, family, held_ids, fixed_alpha = job
    fi = int(allocation["fold"])
    common_mean, common_var = _WORKER_COMMON[fi]
    result = _run_or_resume(
        suite, cid, allocation, family, tuple(held_ids),
        common_mean, common_var, _WORKER_T1_CORE, fixed_alpha=fixed_alpha,
    )
    return {
        "config_id": cid,
        "suite": suite,
        "wall_seconds": float(result["wall_seconds"]),
        "cpu_seconds": float(result["cpu_seconds"]),
        "selected_alpha_normalized": float(result["selected_alpha_normalized"]),
        "nmse": float(result["participant_macro"]["normalized_mse"]),
    }


def run_matrix(suites: tuple[str, ...] = ("b", "fixed", "c"), workers: int = 1) -> None:
    global scans_by_id_map
    receipt = require_readiness_receipt()
    t1_core, _ = t1_modules()
    scans, manifest = load_training_scans()
    global scans_by_id_map, _WORKER_COMMON, _WORKER_T1_CORE
    scans_by_id_map = scans_by_id(scans)
    _WORKER_T1_CORE = t1_core
    if manifest_records_sha256(manifest) != receipt.get("data_manifests", {}).get(
        "feature_records_sha256"
    ):
        raise PermissionError("feature manifest records differ from readiness receipt")
    folds = ordered_folds(scans)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    PRIVATE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(PRIVATE, 0o700)
    common_by_fold = {}
    for fi, (fit_ids, _) in enumerate(folds):
        common_by_fold[fi] = t1_core.training_scale(
            [scans_by_id_map[sid].target for sid in fit_ids], SUPPORT
        )
    if "c" in suites:
        balance = verify_p2c_balance(folds, scans)
    else:
        balance = None
    _WORKER_COMMON = dict(common_by_fold)
    suite_jobs: list[tuple[Any, ...]] = []
    suite_keys = {"b": "p2b", "fixed": "p2b_fixed", "c": "p2c"}
    for key in ("b", "fixed", "c"):
        if key in suites:
            suite_jobs.extend(_suite_jobs(suite_keys[key], folds, scans))
    total_wall_start = time.monotonic()
    total_cpu_start = time.process_time()
    counts = {"p2b": 0, "p2b_fixed": 0, "p2c": 0}
    workers = max(1, min(int(workers), len(suite_jobs) or 1))
    job_summaries = []
    if workers == 1:
        for index, job in enumerate(suite_jobs, start=1):
            summary = _worker_run(job)
            job_summaries.append(summary)
            counts[summary["suite"]] += 1
            if index % 25 == 0 or index == len(suite_jobs):
                print(
                    f"progress {index}/{len(suite_jobs)} "
                    f"wall={time.monotonic() - total_wall_start:.1f}s",
                    flush=True,
                )
    else:
        import multiprocessing as mp
        context = mp.get_context("fork")
        with context.Pool(processes=workers) as pool:
            for index, summary in enumerate(
                pool.imap_unordered(_worker_run, suite_jobs, chunksize=1), start=1
            ):
                job_summaries.append(summary)
                counts[summary["suite"]] += 1
                if index % 25 == 0 or index == len(suite_jobs):
                    print(
                        f"progress {index}/{len(suite_jobs)} "
                        f"wall={time.monotonic() - total_wall_start:.1f}s",
                        flush=True,
                    )
    counts = {k: v for k, v in counts.items() if v > 0}
    total_wall = time.monotonic() - total_wall_start
    total_cpu = time.process_time() - total_cpu_start
    archive_files = sorted(PREDICTIONS_DIR.glob("*.npz"))
    worker_wall = float(sum(row["wall_seconds"] for row in job_summaries))
    worker_cpu = float(sum(row["cpu_seconds"] for row in job_summaries))
    execution = {
        "schema": "p2-execution-receipt-v1",
        "created_utc_epoch": time.time(),
        "readiness_receipt_sha256": sha256_file(P2_DIR / "P2_READINESS_RECEIPT.json"),
        "suites": list(suites),
        "config_counts": counts,
        "worker_processes": int(workers),
        "prediction_archive_count": len(archive_files),
        "prediction_archive_bytes": int(sum(p.stat().st_size for p in archive_files)),
        "p2c_balance": balance,
        "total_wall_seconds_this_invocation": float(total_wall),
        "total_cpu_seconds_this_invocation": float(total_cpu),
        "sum_config_wall_seconds": worker_wall,
        "sum_config_cpu_seconds": worker_cpu,
        "max_rss_kb_child_or_parent": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    write_json(PRIVATE / "execution_receipt.json", execution, mode=0o600)
    print(
        f"P2 matrix complete: {counts}, {len(archive_files)} archives, "
        f"{execution['prediction_archive_bytes']/1e6:.2f} MB in "
        f"{total_wall:.1f}s wall / {total_cpu:.1f}s parent CPU "
        f"(work: {worker_wall:.1f}s config wall, {worker_cpu:.1f}s config CPU)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suites", default="b,fixed,c")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--verify-receipt-only", action="store_true")
    args = parser.parse_args()
    if args.verify_receipt_only:
        require_readiness_receipt()
        print("P2 readiness receipt verified")
        return
    suites = tuple(part.strip() for part in args.suites.split(",") if part.strip())
    if not suites or any(s not in ("b", "fixed", "c") for s in suites):
        raise ValueError("suites must be a subset of b,fixed,c")
    run_matrix(suites, workers=args.workers)


if __name__ == "__main__":
    main()

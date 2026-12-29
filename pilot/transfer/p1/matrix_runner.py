"""Execute the frozen P1 allocation matrix and archive private predictions."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any

import numpy as np

from fitting import evaluate_predictions, fit_predict_outer, select_alpha
from p1_common import (
    P0_ROLE_MANIFEST_SHA256,
    DATASET_REVISION,
    PRIVATE,
    ROOT,
    WORKTREE,
    json_read,
    sha256_bytes,
    sha256_file,
    t1_modules,
    write_json,
)
from p1_config import (
    BUDGETS,
    DRAWS,
    FAMILIES,
    N_PARTICIPANTS,
    SCHEMA,
    SUPPORT,
)
from sampling import (
    build_allocation,
    config_id,
    load_training_scans,
    ordered_folds,
    scans_by_id,
)

P1_DIR = Path(__file__).resolve().parent
REQUIRED_BOUND = {
    "p1_config.py",
    "p1_common.py",
    "sampling.py",
    "fitting.py",
    "matrix_runner.py",
    "replay.py",
    "verify_gates.py",
    "test_p1.py",
    "aggregate.py",
    "P1_CONFIG.json",
    "P1_FROZEN_PROTOCOL.md",
    "P1_SOURCE_MAP.md",
    "P1_NOVELTY_AND_HISTORICAL_AUDIT.md",
}
PREDICTIONS_DIR = PRIVATE / "predictions"
PRIVATE_RESULTS_DIR = PRIVATE / "results_private"


def manifest_records_sha256(manifest: dict[str, Any]) -> str:
    payload = json.dumps(
        manifest.get("records"), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(payload)


def dependency_versions() -> dict[str, str]:
    import scipy
    import sklearn

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "interpreter_lexical_path": str(ROOT / ".work/env/neurobolt-replication/bin/python"),
    }


def require_readiness_receipt() -> dict[str, Any]:
    path = P1_DIR / "P1_READINESS_RECEIPT.json"
    if not path.is_file():
        raise PermissionError("P1 readiness receipt missing; refusing real fitting")
    receipt = json_read(path)
    if receipt.get("schema") != "p1-readiness-receipt-v1":
        raise PermissionError("unexpected P1 readiness receipt schema")
    if receipt.get("readiness_verdict") != "PASS":
        raise PermissionError("P1 readiness verdict is not PASS")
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
            file_path = P1_DIR / name
            if not file_path.is_file():
                raise PermissionError(f"bound file missing: {name}")
            actual = sha256_file(file_path)
            if actual != expected:
                raise PermissionError(f"stale P1 readiness receipt for {name}")
            bound[name] = actual
    if not REQUIRED_BOUND.issubset(bound):
        missing = sorted(REQUIRED_BOUND - set(bound))
        raise PermissionError(f"readiness receipt does not bind required files: {missing}")
    if receipt.get("dataset_revision") != DATASET_REVISION:
        raise PermissionError("readiness dataset revision mismatch")
    if receipt.get("p0_role_manifest_sha256") != P0_ROLE_MANIFEST_SHA256:
        raise PermissionError("readiness P0 role manifest mismatch")
    deps = dependency_versions()
    if receipt.get("dependencies") != deps:
        raise PermissionError("dependency versions differ from readiness receipt")
    if not receipt.get("checks", {}).get("all_passed"):
        raise PermissionError("readiness checks did not all pass")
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


def _run_or_resume(fold_index: int, draw_index: int, budget: int, n: int,
                   family: str, allocation: dict[str, Any], by_id: dict[str, Any],
                   held_ids: tuple[str, ...], common_mean: np.ndarray,
                   common_var: np.ndarray, t1_core) -> dict[str, Any]:
    cid = config_id(fold_index, draw_index, budget, n, family)
    archive_path = PREDICTIONS_DIR / f"{cid}.npz"
    result_path = PRIVATE_RESULTS_DIR / f"{cid}.json"
    if archive_path.exists() or result_path.exists():
        if not (archive_path.exists() and result_path.exists()):
            raise RuntimeError(f"incomplete existing P1 outputs for {cid}")
        result = json_read(result_path)
        if sha256_file(archive_path) != result.get("predictions_sha256"):
            raise RuntimeError(f"existing archive hash mismatch for {cid}")
        return result
    start_cpu = time.process_time()
    start_wall = time.monotonic()
    selection = select_alpha(by_id, allocation, family, t1_core)
    outer = fit_predict_outer(
        by_id, allocation, family, held_ids,
        selection["selected_alpha_normalized"], t1_core,
    )
    evaluation = evaluate_predictions(
        by_id, outer["predictions"], held_ids, common_mean, common_var,
        outer["local_mean"], outer["local_variance"], t1_core,
    )
    archive_sha = write_archive(archive_path, outer["predictions"], list(held_ids))
    elapsed = time.monotonic() - start_wall
    cpu_elapsed = time.process_time() - start_cpu
    result = {
        "schema": "p1-private-config-result-v1",
        "config_id": cid,
        "family": family,
        "fold": fold_index,
        "draw": draw_index,
        "budget": budget,
        "n_participants": n,
        "allocation": allocation,
        "selection": selection,
        "selected_alpha_normalized": selection["selected_alpha_normalized"],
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
        f"{cid} alpha={selection['selected_alpha_normalized']:.3g} "
        f"nmse={evaluation['participant_macro']['normalized_mse']:.6f} "
        f"local_nmse={evaluation['participant_macro_budget_local']['normalized_mse']:.6f} "
        f"wall={elapsed:.2f}s",
        flush=True,
    )
    return result


def run_matrix(resume: bool = True) -> None:
    receipt = require_readiness_receipt()
    t1_core, _ = t1_modules()
    scans, manifest = load_training_scans()
    if manifest_records_sha256(manifest) != receipt.get("data_manifests", {}).get(
        "feature_records_sha256"
    ):
        raise PermissionError("feature manifest records differ from readiness receipt")
    by_id = scans_by_id(scans)
    folds = ordered_folds(scans)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    PRIVATE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(PRIVATE, 0o700)
    fold_common: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    fold_common_summary = {}
    for fi, (fit_ids, held_ids) in enumerate(folds):
        mean, var = t1_core.training_scale(
            [by_id[sid].target for sid in fit_ids], SUPPORT
        )
        fold_common[fi] = (mean, var)
        fold_common_summary[str(fi)] = {
            "outer_fit_scan_count": len(fit_ids),
            "outer_fit_participant_count": len({by_id[sid].participant for sid in fit_ids}),
            "outer_held_scan_count": len(held_ids),
            "outer_held_participant_count": len({by_id[sid].participant for sid in held_ids}),
            "common_reference_variance_sha256": sha256_bytes(
                np.asarray(var, dtype=np.float64).tobytes()
            ),
        }
    total_wall_start = time.monotonic()
    total_cpu_start = time.process_time()
    configs = []
    for fi, (fit_ids, held_ids) in enumerate(folds):
        common_mean, common_var = fold_common[fi]
        for di in range(DRAWS):
            for budget in BUDGETS:
                for n in N_PARTICIPANTS:
                    allocation = build_allocation(fi, di, budget, n, folds, scans)
                    for family in FAMILIES:
                        result = _run_or_resume(
                            fi, di, budget, n, family, allocation, by_id,
                            tuple(held_ids), common_mean, common_var, t1_core,
                        )
                        configs.append(result["config_id"])
    # Verify completeness against the frozen matrix.
    expected = {
        config_id(fi, di, budget, n, family)
        for fi in range(len(folds))
        for di in range(DRAWS)
        for budget in BUDGETS
        for n in N_PARTICIPANTS
        for family in FAMILIES
    }
    missing = sorted(expected - set(configs))
    if missing:
        raise RuntimeError(f"incomplete P1 matrix: missing {len(missing)} configs")
    total_wall = time.monotonic() - total_wall_start
    total_cpu = time.process_time() - total_cpu_start
    archive_files = sorted(PREDICTIONS_DIR.glob("*.npz"))
    archive_bytes = sum(p.stat().st_size for p in archive_files)
    execution = {
        "schema": "p1-execution-receipt-v1",
        "created_utc_epoch": time.time(),
        "readiness_receipt_sha256": sha256_file(P1_DIR / "P1_READINESS_RECEIPT.json"),
        "config_count": len(configs),
        "expected_config_count": len(expected),
        "prediction_archive_count": len(archive_files),
        "prediction_archive_bytes": int(archive_bytes),
        "folds": fold_common_summary,
        "total_wall_seconds_this_invocation": float(total_wall),
        "total_cpu_seconds_this_invocation": float(total_cpu),
        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "all_configs_complete": True,
    }
    write_json(PRIVATE / "execution_receipt.json", execution, mode=0o600)
    print(
        f"P1 matrix complete: {len(configs)} configs, {len(archive_files)} archives, "
        f"{archive_bytes/1e6:.2f} MB in {total_wall:.1f}s wall / {total_cpu:.1f}s CPU",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-receipt-only", action="store_true")
    args = parser.parse_args()
    if args.verify_receipt_only:
        require_readiness_receipt()
        print("P1 readiness receipt verified")
        return
    run_matrix()


if __name__ == "__main__":
    main()

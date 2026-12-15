"""Fail-closed T1-E launcher. Not invoked during T1-R."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from threadpoolctl import threadpool_info

from archive import _directory_bytes
from core import ALPHAS_NORMALIZED
from data import load_training_scans
from runner import FAMILY_BLOCKS, deterministic_gamma_candidates, run_experiment


CODE_INPUTS = ("core.py", "runner.py", "data.py", "archive.py", "verify_archive.py",
               "execute_real.py", "t1_execute.sbatch")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_digest(t1_dir: Path) -> str:
    h = hashlib.sha256()
    for name in CODE_INPUTS:
        path = t1_dir / name
        h.update(name.encode() + b"\0")
        h.update(path.read_bytes())
    return h.hexdigest()


def dependency_identity(root: Path, environment: dict[str, str]) -> dict:
    """Verify the tested local runtime and return a path-redacted fingerprint."""
    prefix = Path(sys.prefix).resolve()
    expected_prefix = (Path(root) / ".work/env/neurobolt-replication").resolve()
    if prefix != expected_prefix or platform.python_version() != "3.11.5":
        raise PermissionError("T1-E requires the verified isolated Python 3.11.5 environment")
    versions = {"numpy": "2.4.2+computecanada", "scipy": "1.17.0+computecanada",
                "scikit-learn": "1.8.0+computecanada",
                "threadpoolctl": "3.6.0+computecanada", "himalaya": "0.4.11"}
    for distribution, expected in list(versions.items())[:-1]:
        if importlib.metadata.version(distribution) != expected:
            raise PermissionError(f"unexpected T1-E dependency version: {distribution}")
    for module_name in ("numpy", "scipy", "sklearn", "threadpoolctl"):
        module = importlib.import_module(module_name)
        if not Path(module.__file__).resolve().is_relative_to(prefix):
            raise PermissionError(f"T1-E module is outside its verified environment: {module_name}")
    source = Path(environment.get("T1_HIMALAYA_SOURCE", "")).resolve()
    if not source.is_dir():
        raise PermissionError("pinned Himalaya source path is missing")
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip()
    if revision != "8d7a5218081c611ca56687f5d9e466845005744e" or dirty:
        raise PermissionError("T1-E requires clean pinned Himalaya v0.4.11 source")
    sys.path.insert(0, str(source))
    himalaya = importlib.import_module("himalaya")
    if himalaya.__version__ != versions["himalaya"]:
        raise PermissionError("unexpected Himalaya source version")
    if not Path(himalaya.__file__).resolve().is_relative_to(source):
        raise PermissionError("Himalaya did not import from the pinned source checkout")
    pools = threadpool_info()
    if any(int(pool.get("num_threads", 1)) != 1 for pool in pools):
        raise PermissionError("T1-E requires one-thread numerical backends")
    identity = {"python": platform.python_version(), "distributions": versions,
                "himalaya_commit": revision, "himalaya_clean": True,
                "numerical_threads": 1,
                "blas_backends": sorted({json.dumps({key: p.get(key) for key in
                                                      ("internal_api", "version", "threading_layer",
                                                       "architecture")}, sort_keys=True)
                                          for p in pools})}
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    identity["sha256"] = hashlib.sha256(encoded).hexdigest()
    return identity


def _slurm_wall_seconds(environment: Mapping[str, str]) -> int:
    """Resolve Slurm wall-clock limit from SLURM_TIMELIMIT or JOB_END/START_TIME."""
    timelimit = environment.get("SLURM_TIMELIMIT", "").strip()
    if timelimit:
        # Handle optional D-HH:MM:SS as well as HH:MM:SS or MM:SS.
        days = 0
        if "-" in timelimit:
            day_part, timelimit = timelimit.split("-", 1)
            days = int(day_part)
        parts = [int(part) for part in timelimit.split(":")]
        if not 1 <= len(parts) <= 3:
            raise ValueError("unexpected SLURM_TIMELIMIT format")
        return days * 86400 + sum(
            part * scale for part, scale in zip(parts, (3600, 60, 1)[-len(parts):])
        )
    start_s = environment.get("SLURM_JOB_START_TIME", "").strip()
    end_s = environment.get("SLURM_JOB_END_TIME", "").strip()
    if start_s and end_s:
        seconds = int(end_s) - int(start_s)
        if seconds > 0:
            return seconds
    raise ValueError("missing Slurm wall-clock metadata")


def _slurm_memory_mib(environment: Mapping[str, str], cpus: int) -> int:
    if environment.get("SLURM_MEM_PER_NODE", "").strip():
        return int(environment["SLURM_MEM_PER_NODE"])
    if environment.get("SLURM_MEM_PER_CPU", "").strip():
        return int(environment["SLURM_MEM_PER_CPU"]) * cpus
    raise ValueError("missing Slurm memory metadata")


def validate_execution_gate(readiness: dict, authorization: dict, *,
                            config_sha256: str, source_sha256: str,
                            dependency_sha256: str,
                            environment: dict[str, str],
                            config_role: str = "training only",
                            output_namespace: str = ".work/runs/t1-transfer/t1e-output") -> None:
    if readiness.get("schema") != "eeg-fmri.transfer.t1-readiness.v1":
        raise PermissionError("unexpected readiness receipt schema")
    if readiness.get("t1e_decision") != "GO":
        raise PermissionError("T1-E is blocked until the current readiness receipt says GO")
    impl = readiness.get("implementation_identity")
    if not isinstance(impl, dict):
        raise PermissionError("readiness receipt is missing implementation_identity")
    if (authorization.get("schema") != "eeg-fmri.transfer.t1-authorization.v1"
            or authorization.get("scope") != "T1-E"
            or authorization.get("status") != "authorized"):
        raise PermissionError("an explicit private T1-E authorization is required")
    if authorization.get("dataset_role") != "training only" or config_role != "training only":
        raise PermissionError("T1-E authorization requires training-only dataset role")
    if authorization.get("output_namespace") != output_namespace:
        raise PermissionError("T1-E output namespace does not match authorization")
    if (authorization.get("config_sha256") != config_sha256
            or authorization.get("source_sha256") != source_sha256
            or authorization.get("dependency_sha256") != dependency_sha256
            or impl.get("config_sha256") != config_sha256
            or impl.get("source_sha256") != source_sha256
            or impl.get("dependency_sha256") != dependency_sha256):
        raise PermissionError("authorization or readiness receipt is stale")
    try:
        cpus = int(environment.get("SLURM_CPUS_PER_TASK", "0"))
        seconds = _slurm_wall_seconds(environment)
        memory_mib = _slurm_memory_mib(environment, cpus)
        max_cpus = int(authorization.get("max_cpus_per_task", 0))
        max_seconds = int(authorization.get("max_wall_seconds", 0))
        min_mem_mib = int(authorization.get("min_memory_mib", 32768))
        max_cpu_hours = float(authorization.get("max_cpu_hours", 0.0))
    except (TypeError, ValueError) as exc:
        raise PermissionError("invalid Slurm resource metadata") from exc
    gpu_allowed = bool(authorization.get("gpu_allowed", False))
    if (max_cpus < 1 or max_seconds <= 0 or max_cpu_hours <= 0
            or not 1 <= cpus <= max_cpus or not 0 < seconds <= max_seconds
            or memory_mib < min_mem_mib):
        raise PermissionError("T1-E Slurm resource allocation is outside authorized bounds")
    if not gpu_allowed and (
            environment.get("CUDA_VISIBLE_DEVICES") != ""
            or environment.get("SLURM_JOB_GPUS", "") not in ("", "(null)")):
        raise PermissionError("T1-E requires CPU-only Slurm execution under this authorization")


def register_allocation(root: Path, environment: dict[str, str],
                        limit_cpu_hours: float = 128.0) -> dict:
    """Charge the full Slurm reservation against the authorized CPU-hour ledger."""
    job_id = environment.get("SLURM_JOB_ID")
    if not job_id:
        raise PermissionError("T1-E must run as a tracked Slurm allocation")
    try:
        restart_count = int(environment.get("SLURM_RESTART_COUNT", "0"))
    except ValueError as exc:
        raise PermissionError("invalid Slurm restart count") from exc
    if restart_count < 0:
        raise PermissionError("invalid Slurm restart count")
    allocation_id = f"{job_id}:restart-{restart_count}"
    cpus = int(environment["SLURM_CPUS_PER_TASK"])
    seconds = _slurm_wall_seconds(environment)
    charge = cpus * seconds / 3600
    ledger = Path(root) / ".work/runs/t1-transfer/t1e-allocation-ledger.json"
    ledger.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock_path = ledger.with_suffix(".lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        current = json.loads(ledger.read_text()) if ledger.exists() else {
            "schema": "t1-e-allocated-cpu-hours-v2",
            "limit_cpu_hours": float(limit_cpu_hours),
            "jobs": {},
        }
        if float(current.get("limit_cpu_hours", -1.0)) != float(limit_cpu_hours):
            raise PermissionError("unexpected T1-E aggregate resource cap")
        if allocation_id not in current["jobs"]:
            used = sum(float(item["allocated_cpu_hours"]) for item in current["jobs"].values())
            if used + charge > float(limit_cpu_hours) + 1e-9:
                raise PermissionError("T1-E aggregate allocation would exceed authorized CPU-hours")
            current["jobs"][allocation_id] = {"slurm_job_id": job_id,
                                               "restart_count": restart_count,
                                               "cpus": cpus, "wall_seconds": seconds,
                                               "allocated_cpu_hours": charge}
            tmp = ledger.with_name(ledger.name + f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(current, sort_keys=True, indent=2) + "\n")
            os.chmod(tmp, 0o600)
            os.replace(tmp, ledger)
        return current


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--worktree", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--max-workers", type=int, default=1)
    args = parser.parse_args(argv)
    root, worktree = args.root.resolve(), args.worktree.resolve()
    t1_dir = worktree / "pilot/transfer/t1"
    config = json.loads(args.config.read_text())
    readiness = json.loads(args.readiness.read_text())
    authorization = json.loads(args.authorization.read_text())
    config_digest, source_hash = sha256(args.config), source_digest(t1_dir)
    dependency = dependency_identity(root, dict(os.environ))
    requested_output = args.output.absolute()
    if requested_output.is_symlink():
        raise PermissionError("symlinked T1-E output path is forbidden")
    output = requested_output.resolve()
    allowed_output = (root / ".work/runs/t1-transfer/t1e-output").resolve()
    if output != allowed_output or requested_output.is_symlink():
        raise PermissionError("T1-E output must use the fixed private run directory")
    rel_output = os.path.relpath(output, root).replace(os.sep, "/")
    validate_execution_gate(
        readiness, authorization,
        config_sha256=config_digest, source_sha256=source_hash,
        dependency_sha256=dependency["sha256"],
        environment=dict(os.environ),
        config_role=config.get("dataset", {}).get("role", ""),
        output_namespace=rel_output,
    )
    if args.dry_run:
        print(json.dumps({
            "status": "dry_run_passed",
            "config_sha256": config_digest,
            "source_sha256": source_hash,
            "dependency_sha256": dependency["sha256"],
            "output_namespace": rel_output,
        }, sort_keys=True))
        return 0

    register_allocation(root, dict(os.environ),
                        limit_cpu_hours=float(authorization["max_cpu_hours"]))
    if output.exists() and not args.resume and args.folds is None:
        raise PermissionError("existing T1-E output requires explicit --resume")
    if not output.exists() and args.resume:
        raise FileNotFoundError("--resume requested but no private T1-E output exists")
    if output.exists() and ((output / "execution-complete.json").exists()
                            or (output / "summary.json").exists()):
        raise FileExistsError("existing summary/completion evidence is immutable; inspect before resuming")
    output.mkdir(parents=True, mode=0o700, exist_ok=True)
    manifest_path = root / ".work/runs/t1-transfer" / f"private-training-{config_digest[:12]}-{os.environ['SLURM_JOB_ID']}.json"
    scans, private = load_training_scans(root, worktree, manifest_path)
    if config.get("dataset", {}).get("role") != "training only":
        raise PermissionError("unexpected cohort role in sealed T1 configuration")
    gamma = {n: deterministic_gamma_candidates(n) for n in (2, 3)}
    result = run_experiment(
        scans, cutoffs_hz=config["target_operators"]["conditions_hz"],
        edge_guard=config["target_operators"]["edge_guard"]["guard_frames"],
        alphas=ALPHAS_NORMALIZED, families=tuple(FAMILY_BLOCKS),
        gamma_candidates=gamma, archive_dir=output,
        archive_identity={"config": config_digest, "source": source_hash,
                          "dependencies": dependency["sha256"],
                          "private_training_manifest": sha256(manifest_path)},
        roi_order=private["roi_order"],
        cache_hashes={"private_training_manifest": sha256(manifest_path),
                      "dependencies": dependency["sha256"]},
        max_workers=max(1, int(args.max_workers)),
        fold_indices=args.folds,
    )
    if args.folds is not None and set(args.folds) != {1, 2, 3, 4}:
        return 0
    result_path = output / "summary.json"
    result_path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    if _directory_bytes(output) > 2 * 1024**3:
        raise OSError("T1-E output exceeded the authorized 2-GiB cap")
    (output / "execution-complete.json").write_text(json.dumps({
        "status": "complete", "config_sha256": config_digest,
        "source_sha256": source_hash, "private_manifest_sha256": sha256(manifest_path),
        "completed_unix_time": time.time(), "gpu_hours": 0,
        "development_access": False, "locked_test_access": False,
    }, sort_keys=True, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

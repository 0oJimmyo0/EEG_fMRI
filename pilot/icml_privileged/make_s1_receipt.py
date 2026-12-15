"""Create a scoped S1 receipt after synthetic checks and source preflight."""

import argparse
import json
import os
from pathlib import Path
import re
import time

from s1_data import (
    S1_CODE_INPUTS,
    find_project_root,
    load_and_verify_preflight,
    sha256_file,
    s1_code_hashes,
    verify_runtime,
)


INPUTS = (
    ".work/data/neurobolt-release.json",
    ".work/runs/neurobolt-round2/split.json",
    ".work/runs/primary-cohort-p0/manifest.json",
    ".work/runs/primary-cohort-p0/feature-verification.json",
    ".work/runs/primary-cohort-p0/correction-v2/feature-identity-v2-private.json",
    ".work/runs/primary-cohort-p0/correction-v2/baseline-code-seal-v9.json",
    ".work/runs/cbramod-pilot/manifest.json",
    ".work/runs/neurobolt-scaling-12/scan-verification.json",
    ".work/env/package-versions.txt",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-log", type=Path, required=True)
    args = parser.parse_args()
    worktree = Path(__file__).resolve().parents[2]
    root = find_project_root()
    test_log = args.test_log if args.test_log.is_absolute() else root / args.test_log
    if not test_log.is_file():
        raise FileNotFoundError("Fresh S1 test output is required")
    text = test_log.read_text()
    match = re.search(r"Ran (\d+) tests? in [^\n]+\n\nOK\s*$", text)
    if not match or "FAILED" in text:
        raise RuntimeError("The complete S1 synthetic test suite did not pass")

    config_path = worktree / "pilot/icml_privileged/S1_CONFIG_V1.json"
    config_hash = sha256_file(config_path)
    sidecar = config_path.with_suffix(config_path.suffix + ".sha256")
    if not sidecar.is_file() or sidecar.read_text().strip() != config_hash:
        raise RuntimeError("S1 configuration seal is missing or stale")
    before = {relative: sha256_file(root / relative) for relative in INPUTS}
    code_before = s1_code_hashes(worktree)
    state = load_and_verify_preflight(worktree, root, verify_source_hashes=True)
    runtime = verify_runtime(root)
    after = {relative: sha256_file(root / relative) for relative in INPUTS}
    code_after = s1_code_hashes(worktree)
    if before != after or code_before != code_after:
        raise RuntimeError("An S1 audit input changed during verification")

    receipt = {
        "receipt_version": 1,
        "scope": "icml-privileged-S1-RQ1",
        "status": "passed",
        "created_utc_epoch": time.time(),
        "configuration_sha256": config_hash,
        "s1_code_sha256": code_after,
        "input_sha256": before,
        "test_log_sha256": sha256_file(test_log),
        "test_count": int(match.group(1)),
        "test_suite": "synthetic covariance, S1 role guards, and P0 preprocessing parity",
        "f0_receipt": "validated by pilot.audit.p0_contract.require_f0_receipt",
        "authorized_training_scans": len(state["train"]),
        "outer_fold_count": len(state["folds"]),
        "development_or_test_arrays_read": False,
        "checkpoint_loaded": False,
        "runtime": runtime,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
    }
    local_receipt = root / ".work/audit/s1-rq1-v1-audit-receipt.json"
    local_receipt.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    local_receipt.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    os.chmod(local_receipt, 0o600)

    public_receipt = {
        "receipt_version": receipt["receipt_version"],
        "scope": receipt["scope"],
        "status": receipt["status"],
        "configuration_sha256": config_hash,
        "s1_code_sha256": code_after,
        "input_sha256": before,
        "test_log_sha256": receipt["test_log_sha256"],
        "test_count": receipt["test_count"],
        "authorized_training_scans": len(state["train"]),
        "outer_fold_count": len(state["folds"]),
        "development_or_test_arrays_read": False,
        "checkpoint_loaded": False,
        "runtime_versions": runtime["versions"],
        "cpu_cores": runtime["slurm_cpus_per_task"],
        "gpu_visible": False,
    }
    (worktree / "pilot/icml_privileged/S1_AUDIT_RECEIPT.json").write_text(
        json.dumps(public_receipt, sort_keys=True, indent=2) + "\n"
    )
    print(f"S1 audit receipt created from {receipt['test_count']} passing synthetic tests and "
          f"{len(state['train'])} source-verified training scans.", flush=True)


if __name__ == "__main__":
    main()

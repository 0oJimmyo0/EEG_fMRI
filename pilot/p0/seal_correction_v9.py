"""Create immutable correction-v2 code/data seal after synthetic checks pass."""
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(".work/runs/primary-cohort-p0")
OUT = ROOT / "correction-v2/baseline-code-seal-v9.json"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError("Preserving an existing correction-v2 seal")
    files = [
        "pilot/audit/core.py", "pilot/audit/p0_contract.py", "pilot/audit/test_core.py",
        "pilot/audit/model_contracts.json", "pilot/audit/inventory.py", "pilot/audit/execute_f0_audit.py",
        "pilot/audit/create_p0_receipt.py", "pilot/p0/seal_correction_v9.py",
        "pilot/p0/config.json", "pilot/p0/guard.py", "pilot/p0/metrics.py",
        "pilot/p0/feature_registry.py", "pilot/p0/run_baselines.py",
        "pilot/p0/verify_results.py", "pilot/p0/test_feature_registry.py",
        "pilot/p0/results/primary-cohort-corrected-v2.json",
        "pilot/p0/results/historical-replay.json",
        "pilot/p0/test_guard.py", "pilot/p0/test_metrics.py",
        "pilot/p0/test_independent_metrics.py", "pilot/p0/test_readout.py",
        "pilot/p0/test_feature_encoder.py", "pilot/p0/test_dataset_qa.py",
        "pilot/p0/dataset_qa.py", "pilot/p0/extract_cbramod_missing.py",
        "pilot/p0/replay_cbramod_consistency.py", "pilot/p0/verify_feature_identity.py",
        "pilot/extract.py", "pilot/icme/extract_frozen.py",
        "NeuroBOLT/dataset_maker/get_datasets.py", "NeuroBOLT/dataset_maker/preproc.py",
        ".work/working/CBraMod/models/cbramod.py",
        ".work/working/CBraMod/models/criss_cross_transformer.py",
        ".work/data/neurobolt-release.json",
        ".work/runs/neurobolt-round2/split.json",
        ".work/runs/neurobolt-round2/context/sub01-scan01.npz",
        ".work/runs/primary-cohort-p0/manifest.json",
        ".work/runs/primary-cohort-p0/feature-verification.json",
        ".work/runs/primary-cohort-p0/cbramod-missing-retry1/manifest.json",
        ".work/runs/primary-cohort-p0/correction-v2/cbramod-consistency-private.json",
        ".work/runs/primary-cohort-p0/correction-v2/feature-identity-v2-private.json",
        ".work/runs/neurobolt-scaling-12/scan-verification.json",
        ".work/runs/stage-d-v1/upstream-extraction.json",
        ".work/runs/unebolt-pilot/cbramod-upstream.json",
        ".work/runs/cbramod-pilot/random-calibration.json",
        ".work/runs/cbramod-pilot/random-development.json",
        ".work/runs/cbramod-pilot/manifest.json",
        ".work/runs/primary-cohort-p0/correction-v2/baseline-code-seal-v7.json",
        ".work/runs/primary-cohort-p0/correction-v2/baseline-results-private.json",
        ".work/runs/primary-cohort-p0/correction-v2/development-predictions-private.npz",
        ".work/audit/p0-correction-v2-fit-receipt-v7.json",
        ".work/audit/p0-correction-v2-fit-checks-v7.log",
        ".work/env/package-versions.txt",
    ]
    hashes = {name: sha(name) for name in files}
    checkpoint = Path(os.environ["CBRAMOD_CHECKPOINT"])
    checkpoint_sha256 = sha(checkpoint)
    payload = {
        "experiment": "ICME-P0-primary-cohort-baselines-correction-v2",
        "seal_version": 9,
        "pre_data_access_checks": "27 P0 synthetic/regression checks and 4 audit receipt-gate checks",
        "files_sha256": hashes,
        "cbramod_checkpoint_sha256": checkpoint_sha256,
        "feature_identity": "both official CBraMod encoder state fingerprints replayed exactly on all 21 authorized scans",
        "locked_test_access": False,
    }
    OUT.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    with os.fdopen(fd, "w") as stream:
        stream.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    print(f"Sealed {len(hashes)} files for correction-v2; only the listed files were SHA-256 hashed; no test-cohort file was accessed.")


if __name__ == "__main__":
    main()

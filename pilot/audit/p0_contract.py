"""Dependency closure for the corrected, CPU-only P0 readout and scorer."""
from pilot.audit.core import require_receipt

SCOPE = "p0-correction-v2"
INPUTS = [
    "pilot/audit/core.py", "pilot/audit/p0_contract.py", "pilot/audit/execute_f0_audit.py",
    "pilot/audit/inventory.py", "pilot/audit/test_core.py", "pilot/audit/model_contracts.json",
    "pilot/audit/create_p0_receipt.py", "pilot/p0/seal_correction_v9.py",
    "pilot/p0/config.json", "pilot/p0/guard.py", "pilot/p0/metrics.py",
    "pilot/p0/feature_registry.py", "pilot/p0/run_baselines.py",
    "pilot/p0/verify_results.py", "pilot/p0/test_feature_registry.py",
    "pilot/p0/test_guard.py", "pilot/p0/test_metrics.py",
    "pilot/p0/test_independent_metrics.py", "pilot/p0/test_readout.py",
    "pilot/p0/test_feature_encoder.py", "pilot/p0/test_dataset_qa.py",
    "pilot/p0/dataset_qa.py", "pilot/p0/extract_cbramod_missing.py",
    "pilot/extract.py", "pilot/icme/extract_frozen.py",
    "CBraMod/README.md", "CBraMod/requirements.txt", "CBraMod/models/cbramod.py",
    "CBraMod/finetune_trainer.py",
    ".work/data/neurobolt-release.json",
    ".work/runs/primary-cohort-p0/manifest.json",
    ".work/runs/primary-cohort-p0/feature-verification.json",
    ".work/runs/primary-cohort-p0/correction-v2/baseline-code-seal-v9.json",
    ".work/runs/primary-cohort-p0/cbramod-missing-retry1/manifest.json",
    ".work/runs/primary-cohort-p0/correction-v2/cbramod-consistency-private.json",
    ".work/runs/primary-cohort-p0/correction-v2/feature-identity-v2-private.json",
    ".work/runs/neurobolt-round2/split.json",
    ".work/runs/neurobolt-round2/context/sub01-scan01.npz",
    ".work/runs/neurobolt-scaling-12/scan-verification.json",
    ".work/runs/stage-d-v1/upstream-extraction.json",
    ".work/runs/unebolt-pilot/cbramod-upstream.json",
    ".work/runs/cbramod-pilot/random-calibration.json",
    ".work/runs/cbramod-pilot/random-development.json",
    ".work/runs/cbramod-pilot/manifest.json",
    ".work/env/package-versions.txt",
    ".work/audit/p0-correction-v2-fit-receipt-v7.json",
    ".work/audit/p0-correction-v2-fit-checks-v7.log",
]


def require_f0_receipt():
    return require_receipt(SCOPE, INPUTS)

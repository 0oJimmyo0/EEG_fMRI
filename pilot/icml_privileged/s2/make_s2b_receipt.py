#!/usr/bin/env python3
"""Create a hash-bound S2B receipt after fresh synthetic and metadata checks."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


EXPECTED_MODEL_REVISION = "b9e961003214326972c567eff390e75b0287e32a"
EXPECTED_CHECKPOINT_SHA256 = "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"
PUBLIC_INPUTS = (
    "FAST_TRACK.md",
    "pilot/EXPERIMENT_ARTIFACT_INDEX.md",
    "pilot/S2B_FEASIBILITY_REPORT.md",
    "pilot/icml_privileged/PROPOSED_CONFIGURATION.json",
    "pilot/icml_privileged/SOURCE_REGISTRY.json",
    "pilot/icml_privileged/s2/S2B_CONFIG.json",
    "pilot/icml_privileged/s2/S2B_BASELINE_REGISTRY.json",
    "pilot/icml_privileged/s2/S2_DATASET_MANIFEST.json",
    "pilot/icml_privileged/s2/S3_MATCHED_PROTOCOL_CANDIDATE.json",
    "pilot/icml_privileged/s2/audit_erp_core_manifest.py",
    "pilot/icml_privileged/s2/make_s2b_receipt.py",
    "pilot/icml_privileged/s2/test_s2_adapter.py",
    "pilot/icml_privileged/s2/test_s2_registry.py",
    "pilot/icml_privileged/s2/test_s2b.py",
    "pilot/icml_privileged/s2/verify_cbramod.py",
    "pilot/icml_privileged/s2/verify_cbramod_downstream.py",
    "pilot/icml_privileged/s2/S2B_TEST_LOG.txt",
    "pilot/icml_privileged/s2/S2B_REPAIR_LEDGER.md",
)
ERP_SOURCE_HASH_FIELDS = {
    "P3/EEG_ERP_Processing/1_Import_Raw_EEG_Shift_DS_Reref_Hpfilt.m": (
        "author_preprocessing_evidence", "raw_script_sha256"
    ),
    "P3/EEG_ERP_Processing/5_Elist_Bin_Epoch.m": (
        "author_preprocessing_evidence", "epoch_script_sha256"
    ),
    "P3/EEG_ERP_Processing/BDF_P3.txt": (
        "p3_task_code_evidence", "source_sha256"
    ),
    "P3/EEG_ERP_Processing/Rereference_Add_Uncorrected_Bipolars_P3.txt": (
        "author_preprocessing_evidence", "reference_script_sha256"
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_erp_source_hash(source: dict, relative_path: str) -> str:
    """Read the expected source digest from its correct registry section."""
    try:
        section, field = ERP_SOURCE_HASH_FIELDS[relative_path]
        return source[section][field]
    except (KeyError, TypeError) as error:
        raise ValueError(f"missing ERP CORE source hash mapping for {relative_path}") from error


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    repo = root.parent / "upstream" / "CBraMod"
    erp_repo = root.parent / "upstream" / "ERP_CORE"
    checkpoint = root.parent / "weights" / "cbramod" / "pretrained_weights.pth"
    private_run = root.parent / "runs" / "s2b-feasibility"
    evidence_path = private_run / "cbramod-downstream-verification.json"
    dataset_manifest_path = root / "pilot/icml_privileged/s2/S2_DATASET_MANIFEST.json"
    manifest_path = private_run / "erp-core-v1.1.1-manifest.json"
    roles_path = private_run / "erp-core-p3-roles.tsv"
    trainval_path = private_run / "erp-core-p3-train-validation-files.json"
    metadata_audit_path = private_run / "erp-core-metadata-audit.json"

    before = {name: sha256(root / name) for name in PUBLIC_INPUTS}
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    checkpoint_hash = sha256(checkpoint)
    evidence = json.loads(evidence_path.read_text())
    audit = json.loads(metadata_audit_path.read_text())
    dataset_manifest = json.loads(dataset_manifest_path.read_text())
    erp_source = dataset_manifest["datasets"]["erp_core_p3"]
    trainval = json.loads(trainval_path.read_text())
    if revision != EXPECTED_MODEL_REVISION:
        raise SystemExit("CBraMod source revision mismatch")
    erp_revision = subprocess.check_output(["git", "-C", str(erp_repo), "rev-parse", "HEAD"], text=True).strip()
    if erp_revision != erp_source["author_code_revision"]:
        raise SystemExit("ERP CORE author source revision mismatch")
    if checkpoint_hash != EXPECTED_CHECKPOINT_SHA256:
        raise SystemExit("CBraMod checkpoint hash mismatch")
    if evidence.get("status") != "PASS" or not evidence["checkpoint"]["all_loaded_values_equal_checkpoint"]:
        raise SystemExit("official CBraMod downstream evidence is absent or failed")
    if sha256(repo / "README.md") != evidence["source_sha256"]["README.md"]:
        raise SystemExit("official README changed since the downstream check")
    if sha256(repo / "models" / "cbramod.py") != evidence["source_sha256"]["models/cbramod.py"]:
        raise SystemExit("official model source changed since the downstream check")
    for relative in ERP_SOURCE_HASH_FIELDS:
        expected = expected_erp_source_hash(erp_source, relative)
        if sha256(erp_repo / relative) != expected:
            raise SystemExit(f"ERP CORE author source file changed: {relative}")
    if audit["split_counts"] != {"train": 24, "validation": 8, "locked_test": 8}:
        raise SystemExit("ERP CORE role-count audit mismatch")
    if audit["train_validation_raw_eeg_bytes"] != 1_698_377_437:
        raise SystemExit("ERP CORE selective-payload audit mismatch")
    roles = {
        subject: role
        for subject, role in (line.split("\t") for line in roles_path.read_text().splitlines()[1:])
    }
    if len(trainval["files"]) != 160 or any(
        roles.get(row["path"].split("/", 1)[0]) not in ("train", "validation")
        for row in trainval["files"]
    ):
        raise SystemExit("locked-test or unexpected file entered the train/validation manifest")
    if trainval["manifest_sha256"] != sha256(manifest_path):
        raise SystemExit("ERP CORE manifest identity mismatch")
    test_log = (root / "pilot/icml_privileged/s2/S2B_TEST_LOG.txt").read_text()
    if "Ran 11 tests" not in test_log or "OK" not in test_log:
        raise SystemExit("fresh complete S2B test log not found")

    after = {name: sha256(root / name) for name in PUBLIC_INPUTS}
    if before != after:
        raise SystemExit("an S2B audit input changed while making the receipt")

    receipt = {
        "receipt_version": 1,
        "scope": "ICML-S2B-downstream-feasibility",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "partial: applicable synthetic and metadata checks passed; signal QA and fitting blocked pending explicit authorization and license resolution",
        "skill_usage": {"source-driven-development": "manually applied", "verification-before-completion": "manually applied", "systematic-debugging": "manually applied for numerical assertion failure"},
        "source": {"cbramod_revision": revision, "readme_sha256": evidence["source_sha256"]["README.md"], "model_sha256": evidence["source_sha256"]["models/cbramod.py"]},
        "runtime": {"python": sys.version.split()[0], "torch": __import__("torch").__version__},
        "checkpoint": {"sha256": checkpoint_hash, "bytes": checkpoint.stat().st_size, "all_loaded_values_equal": evidence["checkpoint"]["all_loaded_values_equal_checkpoint"], "loaded_tensors": evidence["checkpoint"]["loaded_tensors"], "loaded_elements": evidence["checkpoint"]["loaded_elements"]},
        "erp_core_metadata": {"author_code_revision": erp_revision, "manifest_sha256": audit["manifest_sha256"], "metadata_audit_sha256": sha256(metadata_audit_path), "participants": audit["eligible_participant_count"], "split_counts": audit["split_counts"], "train_validation_payload_bytes": audit["train_validation_raw_eeg_bytes"], "private_roles_sha256": sha256(roles_path), "private_train_validation_files_sha256": sha256(trainval_path), "train_validation_files_verified_against_private_roles": True, "locked_test_files_in_trainval_manifest": False},
        "verification": {"official_downstream_synthetic_check": "passed", "projection_removed": evidence["downstream_path"]["projection_module"] == "torch.nn.Identity", "direct_encoder_token_parity": all(row["exact_equal_to_direct_patch_embedding_then_encoder"] for row in evidence["downstream_path"]["native_forward"].values()), "adapter_and_head_checks": evidence["adapter"], "test_count": 11, "test_log_sha256": sha256(root / "pilot/icml_privileged/s2/S2B_TEST_LOG.txt"), "test_log": "pilot/icml_privileged/s2/S2B_TEST_LOG.txt", "gpu_hours": 0, "participant_data_downloads": 0, "downstream_fits": 0, "S3_updates": 0},
        "public_inputs_sha256": before,
        "public_input_hashes_unchanged_during_receipt": before == after,
        "blocked_or_not_run": ["ISRUC train/validation value QA", "ERP CORE participant channel/event QA", "dataset downloads", "downstream baseline fitting", "S3 adaptation", "all locked test access"],
    }
    output = root / "pilot/icml_privileged/S2B_AUDIT_RECEIPT.json"
    output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"receipt": str(output.relative_to(root)), "status": receipt["status"], "inputs": len(before), "sha256": sha256(output)}, indent=2))


if __name__ == "__main__":
    main()

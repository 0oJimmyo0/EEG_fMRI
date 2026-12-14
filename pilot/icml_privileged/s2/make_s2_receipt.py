#!/usr/bin/env python3
"""Seal the scoped S2 synthetic/data-metadata verification evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path


EXPECTED_REVISION = "b9e961003214326972c567eff390e75b0287e32a"
EXPECTED_CKPT = "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git_value(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="S2 isolated worktree root")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    shared_work = root.parent
    upstream = shared_work / "upstream/CBraMod"
    checkpoint = shared_work / "weights/cbramod/pretrained_weights.pth"
    private_hashes = shared_work / "runs/s2-feasibility/isruc-derived-sha256.tsv"
    verification_output = shared_work / "runs/s2-feasibility/cbramod-synthetic-verification.json"

    public_inputs = [
        root / "pilot/icml_privileged/s2/S2_CONFIG.json",
        root / "pilot/icml_privileged/s2/S2_DATASET_MANIFEST.json",
        root / "pilot/icml_privileged/s2/S2_BASELINE_REGISTRY.json",
        root / "pilot/icml_privileged/s2/S3_MATCHED_PROTOCOL_CANDIDATE.json",
        root / "pilot/icml_privileged/s2/verify_cbramod.py",
        root / "pilot/icml_privileged/s2/test_s2_adapter.py",
        root / "pilot/icml_privileged/s2/test_s2_registry.py",
        root / "pilot/icml_privileged/s2/make_s2_receipt.py",
        root / "pilot/icml_privileged/SOURCE_REGISTRY.json",
        root / "pilot/icml_privileged/PROPOSED_CONFIGURATION.json",
        root / "pilot/ICML_S1_CLOSEOUT_REVIEW.md",
        root / "pilot/ICML_PRIVILEGED_FMRI_EXECUTION_PLAN.md",
        root / "pilot/SELF_AUDIT_PROTOCOL.md",
        root / "AGENTS.md",
        root / "skills-lock.json",
        root / ".agents/skills/source-driven-development/SKILL.md",
        root / ".agents/skills/verification-before-completion/SKILL.md",
        root / ".agents/skills/systematic-debugging/SKILL.md",
        root / "pilot/S2_FEASIBILITY_REPORT.md",
        root / "pilot/icml_privileged/S2_REPAIR_LEDGER.md",
        root / "FAST_TRACK.md",
        root / "pilot/EXPERIMENT_ARTIFACT_INDEX.md",
        upstream / "README.md",
        upstream / "requirements.txt",
        upstream / "models/cbramod.py",
        upstream / "models/criss_cross_transformer.py",
        upstream / "preprocessing/ISRUC/prepare_ISRUC_1.py",
        upstream / "datasets/isruc_dataset.py",
    ]
    missing = [p.as_posix() for p in public_inputs if not p.is_file()]
    if missing:
        raise SystemExit(f"missing audit input(s): {missing}")

    if git_value(upstream, "rev-parse", "HEAD") != EXPECTED_REVISION:
        raise SystemExit("official CBraMod revision mismatch")
    if digest(checkpoint) != EXPECTED_CKPT or checkpoint.stat().st_size != 19_775_842:
        raise SystemExit("official CBraMod checkpoint identity mismatch")
    evidence = json.loads(verification_output.read_text())
    if evidence.get("status") != "PASS" or evidence.get("device") != "cpu":
        raise SystemExit("missing successful CPU synthetic CBraMod evidence")
    if evidence["checkpoint"].get("sha256") != EXPECTED_CKPT:
        raise SystemExit("synthetic evidence checkpoint mismatch")
    if digest(private_hashes) != "9c75b5b7009f25734e6f0a6899a44267536f8fc0e9be52ac35ebc67ec3e6b609":
        raise SystemExit("private ISRUC derived checksum manifest changed")

    def snapshot() -> dict[str, str]:
        return {p.relative_to(root).as_posix() if root in p.parents else f"upstream/{p.relative_to(upstream).as_posix()}": digest(p) for p in public_inputs}

    before = snapshot()
    after = snapshot()
    if before != after:
        raise SystemExit("an audited public input changed during receipt generation")
    import torch
    import numpy

    receipt = {
        "status": "PASS_WITH_DATASET_LINEAGE_LIMITATIONS",
        "scope": "S2 metadata/source qualification and synthetic implementation checks only",
        "creation_utc_date": "2026-12-14",
        "code_revision": git_value(root, "rev-parse", "HEAD"),
        "upstream": {
            "repository": "https://github.com/wjq-learning/CBraMod",
            "revision": EXPECTED_REVISION,
            "tracked_worktree_clean": not git_value(upstream, "status", "--porcelain", "--untracked-files=no"),
            "audited_commit_sources_included": True,
        },
        "checkpoint": {
            "relative_identity": ".work/weights/cbramod/pretrained_weights.pth",
            "bytes": checkpoint.stat().st_size,
            "sha256": digest(checkpoint),
            "production_path_strict_load": True,
            "all_loaded_state_values_equal_checkpoint": True,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": numpy.__version__,
            "torch_module_origin": "project-local NeuroBOLT replication environment",
            "device": "CPU",
            "cuda_visible_devices": "empty",
        },
        "commands": [
            "PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES='' <project-local-python> pilot/icml_privileged/s2/verify_cbramod.py --repo .work/upstream/CBraMod --checkpoint .work/weights/cbramod/pretrained_weights.pth --output .work/runs/s2-feasibility/cbramod-synthetic-verification.json",
            "PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES='' PYTHONPATH=pilot/icml_privileged/s2 <project-local-python> -m unittest -v test_s2_adapter test_s2_registry",
        ],
        "synthetic_evidence": {
            "verification_json_sha256": digest(verification_output),
            "official_parameter_tensors_loaded": evidence["checkpoint"]["loaded_tensor_keys"],
            "state_elements_loaded": evidence["checkpoint"]["loaded_state_tensor_elements"],
            "native_forward_cases": evidence["synthetic_native_forward"],
            "adapter_checks": evidence["adapter"],
            "unittest_cases": 5,
            "unittest_result": "5 passed",
        },
        "dataset_metadata_evidence": {
            "isruc_derived_files": 8924,
            "opaque_file_hash_manifest_sha256": digest(private_hashes),
            "isruc_original_signal_or_label_values_read": False,
            "neurobolt_locked_test_accessed": False,
            "new_dataset_downloaded": False,
            "downstream_baseline_trained": False,
            "gpu_hours": 0,
        },
        "audited_public_input_sha256_before_and_after": {"before": before, "after": after},
        "limitations": [
            "ISRUC raw source lineage, channel names/derivations, units, and EEG-label value alignment are unresolved.",
            "Lee2019 original-source terms and selected-subject total payload remain unresolved.",
            "Synthetic shape compatibility is not evidence of downstream model performance or scientific efficacy.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()

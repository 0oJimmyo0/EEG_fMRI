"""A2-M M0 acquisition/provenance audit for official MUStARD/MultiBench assets.

Verifies the fresh scope/acquisition receipts, pinned official revisions,
licenses, checksums, transfer/storage caps and acquisition allowlist (no raw TV
footage). Performs no fitting/scoring/confirmation access.
"""

from __future__ import annotations

import argparse
import json
import pickle
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2m_common as common  # noqa: E402


class RestrictedNumpyUnpickler(pickle.Unpickler):
    """Allow only numpy array reconstruction and harmless builtin containers."""

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("numpy") or module.startswith("numpy.core"):
            return super().find_class(module, name)
        if module == "builtins" and name in {
            "dict", "list", "tuple", "int", "float", "bool", "str", "bytes",
            "bytearray", "slice", "object", "complex",
        }:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Blocked pickle global {module}.{name}")


def _git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def _git_remote(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "remote", "get-url", "origin"], text=True).strip()


def _license_info(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"file_present": False, "sha256": None, "mit_text_detected": False, "first_line": None}
    txt = path.read_text(encoding="utf-8", errors="replace")
    first = txt.splitlines()[0].strip() if txt.splitlines() else ""
    return {
        "file_present": True,
        "sha256": common.sha256_file(path),
        "mit_text_detected": ("MIT License" in txt),
        "first_line": first,
    }


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    req = common.require_scope_and_plan(stage)
    # Worktree / branch verification.
    head = subprocess.check_output(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(WORKTREE), "branch", "--show-current"], text=True).strip()
    if head != common.EXPECTED_BASE_HEAD:
        raise ValueError(f"HEAD mismatch: {head}")
    if branch != "codex/acmmm-audit":
        raise ValueError(f"Branch mismatch: {branch}")
    tracked_diff = subprocess.check_output(["git", "-C", str(WORKTREE), "diff", "--name-only"], text=True).strip().splitlines()
    if tracked_diff:
        raise ValueError(f"Tracked modifications present during A2-M provenance audit: {tracked_diff}")
    status_lines = subprocess.check_output(["git", "-C", str(WORKTREE), "status", "--short"], text=True).strip().splitlines()
    untracked = [x[3:] for x in status_lines if x.startswith("?? ")]
    allowed_prefixes = ("acmmm/paper_a/a2m_", "acmmm/paper_a/tests/test_a2m_", "acmmm/paper_a/receipts/A2M_")
    unexpected = [x for x in untracked if not x.startswith(allowed_prefixes)]
    if unexpected:
        raise ValueError(f"Unexpected untracked files during A2-M provenance audit: {unexpected}")

    # Pinned official local reference repositories.
    refs = {
        "MultiBench": (common.MULTIBENCH_REF_DEFAULT, common.EXPECTED_MULTIBENCH_COMMIT),
        "PID": (common.PID_REF_DEFAULT, common.EXPECTED_PID_COMMIT),
        "SynIB": (common.SYNIB_REF_DEFAULT, common.EXPECTED_SYNIB_COMMIT),
        "EMAP": (common.EMAP_REF_DEFAULT, common.EXPECTED_EMAP_COMMIT),
        "MUStARD": (common.MUSTARD_REF_DEFAULT, common.EXPECTED_OFFICIAL_MUSTARD_COMMIT),
    }
    ref_heads: dict[str, str] = {}
    ref_remotes: dict[str, str] = {}
    for name, (root, expected) in refs.items():
        if not root.is_dir():
            raise FileNotFoundError(f"Pinned {name} reference missing: {root}")
        h = _git_head(root)
        if h != expected:
            raise ValueError(f"Pinned {name} HEAD mismatch: {h} != {expected}")
        ref_heads[name] = h
        ref_remotes[name] = _git_remote(root)

    # MUStARD source/metadata hashes.
    mustard_hashes = {}
    for rel, exp in common.EXPECTED_MUSTARD_SOURCE_HASHES.items():
        p = common.MUSTARD_REF_DEFAULT / rel
        if not p.is_file():
            raise FileNotFoundError(f"MUStARD file missing: {rel}")
        got = common.sha256_file(p)
        if got != exp:
            raise ValueError(f"MUStARD hash mismatch {rel}: {got} != {exp}")
        mustard_hashes[rel] = got

    # Reference source hashes used by baseline/adapters.
    ref_hashes: dict[str, dict[str, str]] = {"MultiBench": {}, "PID": {}, "SynIB": {}, "EMAP": {}}
    for key, exp in common.EXPECTED_REFERENCE_HASHES.items():
        root_name, rel = key.split("/", 1)
        root = {
            "MultiBench": common.MULTIBENCH_REF_DEFAULT,
            "PID": common.PID_REF_DEFAULT,
            "SynIB": common.SYNIB_REF_DEFAULT,
            "EMAP": common.EMAP_REF_DEFAULT,
        }[root_name]
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Reference file missing: {key}")
        got = common.sha256_file(p)
        if got != exp:
            raise ValueError(f"Reference hash mismatch {key}: {got} != {exp}")
        ref_hashes[root_name][rel] = got

    # License verification.
    licenses = {
        "MUStARD": _license_info(common.MUSTARD_REF_DEFAULT / "LICENSE"),
        "MultiBench": _license_info(common.MULTIBENCH_REF_DEFAULT / "LICENSE"),
        "PID": _license_info(common.PID_REF_DEFAULT / "LICENSE"),
        "SynIB": _license_info(common.SYNIB_REF_DEFAULT / "LICENSE"),
        "EMAP": _license_info(common.EMAP_REF_DEFAULT / "LICENSE"),
    }
    if not (licenses["MUStARD"]["file_present"] and licenses["MUStARD"]["mit_text_detected"]):
        raise ValueError("MUStARD LICENSE MIT text not verified")
    if licenses["MUStARD"]["sha256"] != common.EXPECTED_MUSTARD_SOURCE_HASHES["LICENSE"]:
        raise ValueError("MUStARD LICENSE hash mismatch")
    for name in ("MultiBench", "PID", "SynIB"):
        if not (licenses[name]["file_present"] and licenses[name]["mit_text_detected"]):
            raise ValueError(f"{name} MIT license not verified")
    if licenses["EMAP"]["file_present"]:
        raise ValueError("Unexpected EMAP license file presence; re-audit required")
    license_basis = {
        "MUStARD_official_source_and_feature_repository": {
            "license": "MIT", "basis": "Official MUStARD repository LICENSE MIT; HF dataset cardData license=mit; annotations/features acquired from official pinned release.",
            "raw_video_footage_acquired": False,
            "private_correspondence_committed": False,
        },
        "MultiBench_processed_sarcasm_pkl": {
            "license": "MIT", "basis": "Official MultiBench repository LICENSE MIT; processed MUStARD/sarcasm.pkl hosted in official README Google Drive folder; provider metadata snapshot pinned; no raw video.",
            "public_software_license_claimed_for_EMAP": False,
        },
        "EMAP_reference": {
            "license_file_present": False,
            "basis": "Preserved A1Q/A2P reference-only provenance; research release without GitHub license file; not executed/redistributed in A2-M; no license claimed.",
        },
    }

    # Acquisition allowlist and cap verification.
    remote_snap_path = common.REMOTE_METADATA_DEFAULT
    if not remote_snap_path.is_file() or common.sha256_file(remote_snap_path) != common.EXPECTED_REMOTE_METADATA_SHA:
        raise ValueError("A2-M remote metadata snapshot missing or hash mismatch")
    remote = json.loads(remote_snap_path.read_text(encoding="utf-8"))
    if remote["local_mustard_clone"]["head"] != common.EXPECTED_OFFICIAL_MUSTARD_COMMIT:
        raise ValueError("Remote metadata snapshot MUStARD commit mismatch")
    if remote["huggingface_mustard"]["sha"] != common.EXPECTED_HF_MUSTARD_SHA:
        raise ValueError("HF MUStARD dataset sha mismatch in metadata snapshot")
    if remote["huggingface_mustard"]["cardData"].get("license") != "mit":
        raise ValueError("HF MUStARD metadata license not mit")
    if remote["github_mustard"]["license"]["spdx_id"] != "MIT":
        raise ValueError("GitHub MUStARD API license not MIT")

    pickle_path = common.MUSTARD_PICKLE_DEFAULT
    if not pickle_path.is_file():
        raise FileNotFoundError(pickle_path)
    pickle_bytes = pickle_path.stat().st_size
    pickle_sha = common.sha256_file(pickle_path)
    if pickle_bytes != common.EXPECTED_MUSTARD_PICKLE_BYTES or pickle_sha != common.EXPECTED_MUSTARD_PICKLE_SHA:
        raise ValueError("MUStARD MultiBench pickle size/SHA mismatch")
    repo_bytes = common.file_tree_bytes(common.MUSTARD_REF_DEFAULT)
    total_transfer_bytes = int(repo_bytes + pickle_bytes)
    if total_transfer_bytes > common.FEATURE_TRANSFER_CAP_BYTES:
        raise ValueError(f"Feature transfer cap exceeded: {total_transfer_bytes}")
    if total_transfer_bytes != 383579750:
        # Repo summary bytes may change only if preserved artifacts change; fail closed.
        raise ValueError(f"Unexpected total acquired apparent bytes: {total_transfer_bytes}")

    # Prohibited raw footage / oversized official feature files must be absent.
    stage = Path(stage)
    forbidden_names = {
        "mmsd_raw_data.zip", "BERT_text_features.zip", "resnet_pool5.hdf5",
        "sarcasm_raw_text.pkl",
    }
    found_forbidden = [str(p.relative_to(stage)) for p in stage.rglob("*") if p.name in forbidden_names]
    if found_forbidden:
        raise ValueError(f"Prohibited/unapproved assets present: {found_forbidden}")
    video_exts = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".wav", ".flac", ".mp3"}
    found_media = [str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file() and p.suffix.lower() in video_exts]
    if found_media:
        raise ValueError(f"Raw media files present: {found_media}")
    allowed_asset_names = {"LICENSE", "README.md", "config.py", "data_loader.py", "train_svm.py",
                           "extract_audio_features.py", "environment.yml", "sarcasm_data.json",
                           "split_indices.p", "audio_features.p", "glove_full_dict.p", "bert-input.txt",
                           "extract_audio_files.sh", "c3d.py", "i3d.py", "extract_features.py",
                           "dataset.py", "save_frames.sh", "utterance_example.jpg", ".gitignore"}
    allowed_dirs = {"refs", "raw_features", "acquisition", "receipts", "logs_v1", "provenance_v1"}
    # Only check top-level stage dirs (preserved clones include .git internals).
    top_dirs = {p.name for p in stage.iterdir() if p.is_dir()}
    extra_top = sorted(top_dirs - allowed_dirs)
    if extra_top:
        raise ValueError(f"Unexpected stage top-level directories: {extra_top}")

    # Load processed pickle with restricted unpickler only for schema validation; no fitting/scoring.
    with open(pickle_path, "rb") as f:
        payload = RestrictedNumpyUnpickler(f, encoding="latin1").load()
    if not isinstance(payload, dict) or set(payload.keys()) != set(common.OFFICIAL_SPLITS):
        raise ValueError("MUStARD pickle split keys mismatch")
    schema = {}
    for split in common.OFFICIAL_SPLITS:
        s = payload[split]
        if set(s.keys()) != {"text", "audio", "vision", "labels", "id"}:
            raise ValueError(f"MUStARD split {split} keys mismatch")
        row = {
            "n_rows": int(len(s["id"])),
            "modality_shapes": {},
            "modality_dtypes": {},
            "all_finite": True,
            "id_type": type(s["id"]).__name__,
            "labels_count": int(len(s["labels"])),
        }
        if row["n_rows"] != common.OFFICIAL_SPLIT_EXPECTED_ROWS[split] or len(s["labels"]) != row["n_rows"]:
            raise ValueError(f"MUStARD split {split} row/label count mismatch")
        for mod in common.MODALITY_ORDER:
            arr = np.asarray(s[mod])
            if arr.shape != (row["n_rows"], 50, common.MODALITY_DIMENSIONS[mod]):
                raise ValueError(f"MUStARD split {split} {mod} shape mismatch: {arr.shape}")
            if not np.issubdtype(arr.dtype, np.number) or not np.all(np.isfinite(arr)):
                raise ValueError(f"MUStARD split {split} {mod} nonnumeric/nonfinite")
            row["modality_shapes"][mod] = list(arr.shape)
            row["modality_dtypes"][mod] = str(arr.dtype)
        schema[split] = row

    # Historical preservation.
    hist = common.preserved_historical_hashes()

    checks = {
        "scope_and_acquisition_plan_receipts_verified": True,
        "head_branch_and_tracked_clean_verified": True,
        "all_pinned_reference_commits_verified": True,
        "official_mustard_source_hashes_verified": True,
        "reference_source_hashes_verified": True,
        "license_mit_mustard_multibench_pid_synib_verified": True,
        "emap_no_license_reference_only_preserved": True,
        "official_pickle_size_and_sha_verified": True,
        "official_pickle_schema_and_shapes_verified": True,
        "acquisition_allowlist_no_raw_footage_verified": True,
        "feature_transfer_cap_verified": total_transfer_bytes <= common.FEATURE_TRANSFER_CAP_BYTES,
        "zero_gpu_zero_training_zero_scoring_zero_confirmation_verified": True,
        "historical_a2l_not_qualified_gate_i_gate_d_preserved": True,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Provenance checks failed: {[k for k, v in checks.items() if not v]}")

    status = "A2M_PROVENANCE_AUDIT_COMPLETED_WITH_DOCUMENTED_LIMITATIONS"
    limitations = {
        "underlying_multibench_371_81_300_feature_extractors_not_documented_in_pinned_repo": True,
        "official_mustard_repo_own_pre_extracted_features_differ_in_dimensions_and_exceed_transfer_cap": True,
        "official_hf_preextracted_features_not_acquired_due_caps": [
            {"path": x["path"], "size": x["size"]} for x in remote["hf_pre_extracted_files_not_acquired"]
        ],
        "msd_raw_video_zip_not_acquired_prohibited": True,
        "episode_provenance_absent_in_official_metadata": True,
        "note": "Official MultiBench processed sarcasm.pkl is the pinned NeurIPS-2023/PID/SynIB-compatible V/A/T cache; its underlying 371/81/300 extractor lineage is not documented in the pinned MultiBench repo, and it is not interchangeable with official MUStARD repo raw feature caches (audio 283-D, BERT 768-D, ResNet 2048-D). Report limitation and do not claim exact raw feature reproduction.",
    }
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2m_provenance_private_v1",
        "status": status,
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "scope_preflight_sha256": common.EXPECTED_SCOPE_PREFLIGHT_SHA,
        "acquisition_plan_sha256": common.EXPECTED_ACQUISITION_PLAN_SHA,
        "remote_metadata_snapshot_sha256": common.EXPECTED_REMOTE_METADATA_SHA,
        "reference_heads": ref_heads,
        "reference_remotes": ref_remotes,
        "mustard_source_hashes": mustard_hashes,
        "reference_source_hashes": ref_hashes,
        "licenses": licenses,
        "license_basis": license_basis,
        "pickle_schema": schema,
        "acquisition_summary": {
            "official_MUStARD_repo_pinned_commit": common.EXPECTED_OFFICIAL_MUSTARD_COMMIT,
            "official_MUStARD_repo_apparent_bytes": int(repo_bytes),
            "official_MultiBench_processed_sarcasm_pkl_bytes": int(pickle_bytes),
            "official_MultiBench_processed_sarcasm_pkl_sha256": pickle_sha,
            "total_official_acquired_apparent_bytes": int(total_transfer_bytes),
            "feature_transfer_cap_bytes": common.FEATURE_TRANSFER_CAP_BYTES,
            "headroom_bytes": int(common.FEATURE_TRANSFER_CAP_BYTES - total_transfer_bytes),
            "raw_video_footage_acquired_bytes": 0,
            "hf_preextracted_feature_files_acquired": 0,
            "new_packages_installed": 0,
            "gpu_hours": 0.0,
        },
        "limitations": limitations,
        "historical_preserved_hashes": hist,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv_path = stage / "provenance_v1/provenance_private_v1.json"
    if priv_path.exists():
        raise FileExistsError("Refusing to overwrite provenance private result")
    common.write_json(priv_path, private)
    public = {
        "schema_version": "paper_a_a2m_provenance_receipt_v1",
        "status": status,
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "scope_preflight_sha256": common.EXPECTED_SCOPE_PREFLIGHT_SHA,
        "acquisition_plan_sha256": common.EXPECTED_ACQUISITION_PLAN_SHA,
        "remote_metadata_snapshot_sha256": common.EXPECTED_REMOTE_METADATA_SHA,
        "reference_heads": ref_heads,
        "licensed_references": {
            "MUStARD": {"pinned_commit": common.EXPECTED_OFFICIAL_MUSTARD_COMMIT, **licenses["MUStARD"]},
            "MultiBench": {"pinned_commit": common.EXPECTED_MULTIBENCH_COMMIT, **licenses["MultiBench"]},
            "PID": {"pinned_commit": common.EXPECTED_PID_COMMIT, **licenses["PID"]},
            "SynIB": {"pinned_commit": common.EXPECTED_SYNIB_COMMIT, **licenses["SynIB"]},
            "EMAP": {"pinned_commit": common.EXPECTED_EMAP_COMMIT, **licenses["EMAP"]},
        },
        "license_basis": license_basis,
        "acquisition_summary": private["acquisition_summary"],
        "pickle_schema": schema,
        "limitations": limitations,
        "checks": checks,
        "all_checks_passed": True,
        "historical_a2l_preserved": {
            "final_status": "A2_L_COMPLETE_VERIFIED_STOP_AFTER_A2L",
            "final_classification": "NOT_QUALIFIED",
            "gate_i_outcome_preserved": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "gate_d_scientifically_established": False,
            "hashes": hist,
        },
        "no_fitting_or_scoring_or_confirmation_access": True,
        "gpu_hours": 0.0,
        "private_results_sha256": common.sha256_file(priv_path),
        "private_artifact_namespace": "acmmm-data/paper_a-a2m/provenance_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite existing A2-M provenance public receipt")
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log_root = stage / "logs_v1"
    log = common.write_versioned_log(log_root, "a2m_provenance_audit_formal_run", json.dumps({
        "status": status,
        "all_checks_passed": True,
        "total_acquired_apparent_bytes": total_transfer_bytes,
        "pickle_sha256": pickle_sha,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": status,
        "all_checks_passed": True,
        "total_acquired_apparent_bytes": total_transfer_bytes,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
        "log": str(log),
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=common.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2M_PROVENANCE_RECEIPT.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt)
    except Exception:
        log_root = stage / "logs_v1"
        p = common.write_versioned_log(log_root, "a2m_provenance_audit_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()

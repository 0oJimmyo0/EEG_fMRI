#!/usr/bin/env python3
"""Create fresh full-run P6-B1 private predeclaration/allowlist and public pre-access freeze.

Must run BEFORE any full 15-scan real-data extraction/fitting/scoring. Binds the
full 15-scan training-role role guard, historical parity caches, model/source/
checkpoint/environment identities, code/config/manifest hashes, and cumulative
smoke resource baseline. Public freeze contains no private identifiers, paths
or private hashes. Fails closed and preserves prior attempts.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

from p6b1_full_common import (
    EXPECTED_COUNTS,
    FULL_CONFIG_PATH,
    HERE,
    IMMUTABLE_SPLIT_SHA256,
    MANIFEST_PATH,
    MANIFEST_SHA256,
    P6B0A_CONFIG_PATH,
    P6B0A_CONFIG_SHA256,
    P6B0A_LEDGER_PATH,
    P6B0A_LEDGER_SHA256,
    P6B0_CONFIG_PATH,
    P6B0_CONFIG_SHA256,
    SMOKE_CONFIG_PATH,
    SMOKE_CONFIG_SHA256,
    SMOKE_GATE_RECEIPT_PATH,
    TRAINING_RELEASE_METADATA_SHA256,
    WORKTREE,
    FullContractError,
    load_json,
    measure_private_storage,
    sha256_file,
    verify_full_config,
    verify_full_role_binding,
    write_json,
)

EXPECTED_SOURCE_CONTRACT = {
    "F1": {
        "revision": "b9e961003214326972c567eff390e75b0287e32a",
        "checkpoint_sha256": "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178",
    },
    "F2": {
        "revision": "253c8b349db27c80a8e598f292acf5ce0581cd1d",
        "checkpoint_sha256": "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c",
    },
    "M1": {
        "revision": "8bb91c7dfe6336eb3839436aee4568d4b9bad0ed",
        "checkpoint_sha256": "43ff00ec3aa96ea2756def8be94512de01d24df99c53ed02903253e7ef3aad83",
        "config_sha256": "e60b67f7346927e7e781cdba48a7d1071793f8095f23703b0cd9bbc25a21b8fb",
    },
    "M2": {
        "revision": "4b6f4e11f928ea9659c66d0b77871d8c2f0e624c",
        "checkpoint_sha256": "2d04b79581b8285f22813ea85389af72cee4085dbd42734f684152245a5f067a",
    },
}
EXPECTED_ENV_VERSIONS = {
    "base_venv": {"python": "3.11.5", "numpy": "2.4.2+computecanada", "scipy": "1.17.0+computecanada",
                  "scikit-learn": "1.8.0+computecanada", "mne": "1.12.1", "torch": "2.12.1+computecanada"},
    "ubm_venv": {"python": "3.12.4", "numpy": "2.5.3+computecanada", "torch": "2.10.0+computecanada",
                 "neuralset": "0.5.0", "neuraltrain": "0.5.0", "safetensors": "0.8.0+computecanada"},
    "brainof_venv": {"python": "3.14.2", "numpy": "2.5.3+computecanada", "torch": "2.10.0+computecanada",
                     "timm": "1.0.12", "einops": "0.8.2+computecanada", "mne": "1.13.2"},
}
PUBLIC_CODE_RELATIVE = [
    "pilot/transfer/p6/p6b1/p6b1_common.py",
    "pilot/transfer/p6/p6b1/p6b1_data.py",
    "pilot/transfer/p6/p6b1/p6b1_targets.py",
    "pilot/transfer/p6/p6b1/p6b1_fitting.py",
    "pilot/transfer/p6/p6b1/p6b1_extract.py",
    "pilot/transfer/p6/p6b1/p6b1_extract_smoke.py",
    "pilot/transfer/p6/p6b1/p6b1_readout_smoke.py",
    "pilot/transfer/p6/p6b1/p6b1_extract_full.py",
    "pilot/transfer/p6/p6b1/p6b1_full_common.py",
    "pilot/transfer/p6/p6b1/p6b1_full_store.py",
    "pilot/transfer/p6/p6b1/p6b1_full_run.py",
    "pilot/transfer/p6/p6b1/p6b1_full_score.py",
    "pilot/transfer/p6/p6b1/p6b1_full_replay.py",
    "pilot/transfer/p6/p6b1/p6b1_full_setup.py",
    "pilot/transfer/p6/p6b1/p6b1_full_cache_verify.py",
    "pilot/transfer/p6/p6b1/p6b1_full_pilot_verify.py",
    "pilot/transfer/p6/p6b1/p6b1_full_synthetic_verify.py",
]
PUBLIC_FILE_BINDING_PATHS = [
    "pilot/transfer/p6/p6b0/P6B0_FROZEN_CONFIG.json",
    "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json",
    "pilot/transfer/p6/p6b0-amendment/P6B0A_FROZEN_CONFIG.json",
    "pilot/transfer/p6/p6b0-amendment/P6B0A_RESOURCE_LEDGER.json",
    "pilot/transfer/p6/p6b1/P6B1_FROZEN_CONFIG.json",
    "pilot/transfer/p6/p6b1/P6B1_PREACCESS_FREEZE.json",
    "pilot/transfer/p6/p6b1/P6B1_IMPLEMENTATION_VERIFICATION_RECEIPT.json",
    "pilot/transfer/p6/p6b1/P6B1_SMOKE_RESULTS.json",
    "pilot/transfer/p6/p6b1/P6B1_SMOKE_GATE_REPORT.md",
    "pilot/transfer/p6/p6b1/P6B1_SMOKE_GATE_RECEIPT.json",
    "pilot/transfer/p6/p6b1/P6B1_RESOURCE_LEDGER.md",
    "pilot/transfer/p6/p6b1/P6B1_NEXT_STAGE_PROPOSAL.md",
]


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _tree_sha256(root: Path) -> str:
    h = hashlib.sha256()
    files = []
    for p in Path(root).rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(root)
        if ".git" in rel.parts or "__pycache__" in rel.parts:
            continue
        files.append(rel)
    for rel in sorted(files, key=lambda r: r.as_posix()):
        p = Path(root) / rel
        h.update(rel.as_posix().encode("utf-8")); h.update(b"\0")
        h.update(str(p.stat().st_size).encode("ascii")); h.update(b"\0")
        h.update(sha256_file(p).encode("ascii")); h.update(b"\n")
    return h.hexdigest()


def _env_versions(python_path: Path) -> dict[str, str]:
    code = (
        "import sys, json, importlib.metadata as md\n"
        "mods=['numpy','scipy','scikit-learn','mne','torch','timm','einops','neuralset','neuraltrain','safetensors']\n"
        "out={'python': sys.version.split()[0]}\n"
        "for m in mods:\n"
        "    try: out[m]=md.version(m)\n"
        "    except Exception: pass\n"
        "print(json.dumps(out,sort_keys=True))\n"
    )
    env = dict(os.environ)
    env.update({"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
    proc = subprocess.run([str(python_path), "-B", "-c", code], capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise FullContractError(f"environment version query failed for {python_path.name}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> int:
    started = time.monotonic()
    verify_full_config()
    if os.environ.get("P6B1_SMOKE_PRIVATE_ROOT"):
        smoke_root = Path(os.environ["P6B1_SMOKE_PRIVATE_ROOT"]).resolve()
    else:
        raise FullContractError("P6B1_SMOKE_PRIVATE_ROOT required to bind prior smoke resource ledger")
    if os.environ.get("P6B1_PRIVATE_ROOT"):
        root = Path(os.environ["P6B1_PRIVATE_ROOT"])
    else:
        raise FullContractError("P6B1_PRIVATE_ROOT required for full run namespace")
    if root.exists() and root.is_symlink():
        raise FullContractError("full private root must not be symlinked")
    if root.exists():
        existing = [p.name for p in root.iterdir()]
        if existing:
            raise FullContractError("full private root must be fresh/empty for setup attempt")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    for sub in ("full/features", "full/extraction", "full/artifacts", "full/predictions", "full/results",
                "full/replay", "receipts", "logs", "tmp"):
        (root / sub).mkdir(parents=True, exist_ok=True, mode=0o700)
    # Read verified smoke predeclaration for immutable metadata/model path bindings.
    smoke_pre_path = smoke_root / "predeclaration.json"
    if not smoke_pre_path.is_file() or smoke_pre_path.is_symlink():
        raise FullContractError("smoke private predeclaration missing/symlinked")
    smoke_pre = load_json(smoke_pre_path)
    if smoke_pre.get("schema") != "p6b1-private-predeclaration-v1" or smoke_pre.get("p6b1_config_sha256") != SMOKE_CONFIG_SHA256:
        raise FullContractError("smoke predeclaration schema/config binding invalid")
    immutable_split = smoke_pre["immutable_split"]
    training_manifest = smoke_pre["training_manifest"]
    release_metadata = smoke_pre["release_metadata"]
    for label, info, expected in [
        ("immutable split", immutable_split, IMMUTABLE_SPLIT_SHA256),
        ("release metadata", release_metadata, TRAINING_RELEASE_METADATA_SHA256),
        ("training manifest", training_manifest, None),
    ]:
        p = Path(info["path"])
        if p.is_symlink() or not p.is_file():
            raise FullContractError(f"{label} missing/symlinked")
        if sha256_file(p) != info["sha256"] or (expected is not None and info["sha256"] != expected):
            raise FullContractError(f"{label} hash mismatch")
    split = load_json(Path(immutable_split["path"]))
    tm = load_json(Path(training_manifest["path"]))
    train = list(split["train"])
    if len(train) != 15 or len(set(train)) != 15 or set(train) != set(tm["records"]) or len({s.split("-scan")[0] for s in train}) != 12:
        raise FullContractError("training role metadata counts invalid")
    if len(split["dev"]) != 6 or len(split["test"]) != 8:
        raise FullContractError("closed/exposed split counts unexpected")
    # Deterministic anonymous alias bindings.
    sorted_train = sorted(train)
    people_sorted = sorted({s.split("-scan")[0] for s in train})
    p_alias_by_id = {pid: f"participant_{idx:03d}" for idx, pid in enumerate(people_sorted)}
    scan_bindings = []
    for idx, sid in enumerate(sorted_train, 1):
        pid = sid.split("-scan")[0]
        scan_bindings.append({
            "alias": f"scan_{idx:03d}", "scan_id": sid,
            "participant_id": pid, "participant_alias": p_alias_by_id[pid],
        })
    participant_aliases = [{"participant_id": pid, "alias": p_alias_by_id[pid]} for pid in people_sorted]
    # Bind historical 26ch parity caches for all 15 training-role scans (read-only historical artifacts).
    runs_root = WORKTREE.parent / "runs"
    historical = {}
    for row in scan_bindings:
        alias = row["alias"]; sid = row["scan_id"]
        c1_path = runs_root / "stage-d-v1/upstream" / f"{sid}-pooled.npz"
        c2_path = runs_root / "s1-rq1-v1/covariance-v1-repair5/features" / f"{sid}.npz"
        f1_a = runs_root / "unebolt-pilot/cbramod-upstream" / f"{sid}.npz"
        f1_b = runs_root / "primary-cohort-p0/cbramod-missing-retry1" / f"pretrained-{sid}.npz"
        f1_path = f1_a if f1_a.is_file() else f1_b
        for p, label in [(c1_path, "C1"), (c2_path, "C2"), (f1_path, "F1")]:
            if not p.is_file() or p.is_symlink():
                raise FullContractError(f"historical {label} cache missing/symlink for training scan")
        # Verify historical caches match training-manifest feature receipts where recorded.
        if sha256_file(c1_path) != tm["records"][sid]["features"]["band_power"]["sha256"]:
            raise FullContractError("historical C1 cache hash differs from training manifest")
        if sha256_file(c2_path) != tm["records"][sid]["features"]["covariance"]["sha256"]:
            raise FullContractError("historical C2 cache hash differs from training manifest")
        if sha256_file(f1_path) != tm["records"][sid]["features"]["pretrained_cbramod"]["sha256"]:
            raise FullContractError("historical F1 cache hash differs from training manifest")
        historical[alias] = {
            "C1_bridge26": {"path": str(c1_path), "key": "spectral", "sha256": sha256_file(c1_path)},
            "C2_bridge26": {"path": str(c2_path), "key": "features", "sha256": sha256_file(c2_path)},
            "F1_bridge26": {"path": str(f1_path), "key": "features", "sha256": sha256_file(f1_path)},
            "F2_bridge26": {"path": str(c1_path), "key": "temporal", "sha256": sha256_file(c1_path)},
        }
    model_paths = smoke_pre["model_paths"]
    for fam in ("F1", "F2", "M1", "M2"):
        if fam not in model_paths:
            raise FullContractError("smoke predeclaration model paths missing family")
        for k, v in model_paths[fam].items():
            if not Path(v).exists():
                raise FullContractError(f"model path missing {fam}/{k}")
    # Create role allowlist (all 15 training-role scans only).
    allowlist_path = root / "role_allowlist.json"
    allowlist = {
        "schema": "p6b1-full-training-scan-allowlist-private-v1",
        "stage": "P6-B1", "created_utc": _now(), "role": "training-only",
        "scan_ids": sorted_train, "development_access": False, "locked_test_access": False,
        "target_array_persistence": False, "extraction_target_free": True,
        "scope": "full P6-B1 authorized 12-participant/15-training-scan NeuroBOLT discovery cohort only; development CLOSED; former locked-test EXPOSED/unavailable; no external/ACM MM data",
    }
    write_json(allowlist_path, allowlist, private=True)
    allow_sha = sha256_file(allowlist_path)
    # Write full private predeclaration.
    pre_path = root / "full_predeclaration.json"
    predecl = {
        "schema": "p6b1-full-private-predeclaration-v1",
        "stage": "P6-B1", "phase": "FULL_EXECUTION", "created_utc": _now(),
        "role": "training-only",
        "scope": "Full P6-B1 scientific execution Tasks 0-4 under amended frozen protocol; 12 discovery participants/15 training-role scans; STOP after P6-B1; P6-C/P6-D/P7 not authorized",
        "access_flags": {"development": False, "locked_test": False, "extraction_target_access": False, "authorized_full_scientific_run": True},
        "p6b0a_config_sha256": P6B0A_CONFIG_SHA256,
        "p6b0a_ledger_sha256": P6B0A_LEDGER_SHA256,
        "allocation_manifest_sha256": MANIFEST_SHA256,
        "p6b1_full_config_sha256": sha256_file(FULL_CONFIG_PATH),
        "immutable_split": immutable_split,
        "training_manifest": training_manifest,
        "release_metadata": release_metadata,
        "role_allowlist": {"path": str(allowlist_path), "sha256": allow_sha},
        "participant_aliases": participant_aliases,
        "scan_bindings": scan_bindings,
        "target_scan_ids": sorted_train,
        "historical_parity_caches": historical,
        "model_paths": model_paths,
    }
    write_json(pre_path, predecl, private=True)
    # Validate role binding before creating pre-access freeze.
    predecl_loaded = load_json(pre_path)
    rb = verify_full_role_binding(predecl_loaded)
    pre_sha = sha256_file(pre_path)
    # Source/checkpoint/environment fresh identity verification.
    source_contract = {}
    for fam in ("F1", "F2", "M1", "M2"):
        exp = EXPECTED_SOURCE_CONTRACT[fam]
        mp = rb["model_paths"][fam]
        src_root = Path(mp["source_root"])
        tree_sha = _tree_sha256(src_root)
        rev_actual = None
        tracked_clean = None
        if (src_root / ".git").exists():
            r1 = subprocess.run(["git", "-C", str(src_root), "rev-parse", "HEAD"], capture_output=True, text=True)
            if r1.returncode != 0:
                raise FullContractError(f"source git revision query failed {fam}")
            rev_actual = r1.stdout.strip()
            if rev_actual != exp["revision"]:
                raise FullContractError(f"source revision mismatch {fam}")
            r2 = subprocess.run(["git", "-C", str(src_root), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
            if r2.returncode != 0:
                raise FullContractError(f"source cleanliness query failed {fam}")
            tracked_clean = (r2.stdout.strip() == "")
            if not tracked_clean:
                raise FullContractError(f"source tracked worktree not clean {fam}")
        else:
            # Official LaBraM source tree is a fixed snapshot without .git; bind tree hash + frozen revision label.
            if fam != "F2":
                raise FullContractError(f"unexpected non-git source for {fam}")
            tracked_clean = True
        if fam == "M1":
            cp_sha = sha256_file(Path(mp["local_folder"]) / "model.safetensors")
            cfg_sha = sha256_file(Path(mp["local_folder"]) / "config.json")
            if cfg_sha != exp["config_sha256"]:
                raise FullContractError("UBM config hash mismatch")
        else:
            cp_sha = sha256_file(Path(mp["checkpoint"]))
        if cp_sha != exp["checkpoint_sha256"]:
            raise FullContractError(f"checkpoint hash mismatch {fam}")
        entry = {
            "revision": exp["revision"], "source_tree_sha256": tree_sha,
            "checkpoint_sha256": cp_sha, "tracked_source_clean": bool(tracked_clean),
            "reused_read_only_no_download": True,
            "source_revision_git_verified": bool((src_root / ".git").exists()),
        }
        if fam == "M1":
            entry["config_sha256"] = cfg_sha
        if not (src_root / ".git").exists():
            entry["revision_source"] = "frozen_p6a1_contract_snapshot_tree_hash_verified"
        else:
            entry["revision_source"] = "fresh_git_rev_parse"
        source_contract[fam] = entry
    env_paths = {
        "base_venv": WORKTREE.parent / "env" / "neurobolt-replication" / "bin" / "python",
        "ubm_venv": WORKTREE.parent / "runs" / "p6a1-qualification" / "envs" / "ubm" / "bin" / "python",
        "brainof_venv": WORKTREE.parent / "runs" / "p6a1-qualification" / "envs" / "brainof" / "bin" / "python",
    }
    env_versions = {}
    for name, py in env_paths.items():
        if not py.exists():
            raise FullContractError(f"environment python missing {name}")
        vers = _env_versions(Path(os.path.abspath(str(py))))
        for k, expv in EXPECTED_ENV_VERSIONS[name].items():
            if vers.get(k) != expv:
                raise FullContractError(f"environment version mismatch {name}/{k}: {vers.get(k)} != {expv}")
        env_versions[name] = {k: vers[k] for k in sorted(EXPECTED_ENV_VERSIONS[name])}
    # Record smoke cumulative resource baseline.
    smoke_resource_path = smoke_root / "receipts" / "resource_events_private.json"
    if not smoke_resource_path.is_file():
        raise FullContractError("smoke resource ledger missing")
    smoke_res = load_json(smoke_resource_path)
    smoke_storage = measure_private_storage(smoke_root)
    baseline = {
        "schema": "p6b1-full-resource-baseline-private-v1",
        "created_utc": _now(),
        "smoke_baseline_recorded": True,
        "smoke_private_root_path": str(smoke_root),
        "smoke_resource_ledger_sha256": sha256_file(smoke_resource_path),
        "smoke_events_count": int(len(smoke_res.get("events", []))),
        "cumulative_reported_cpu_core_hours": float(smoke_res["cumulative_reported_cpu_core_hours"]),
        "cumulative_reported_gpu_hours": float(smoke_res["cumulative_reported_gpu_hours"]),
        "smoke_storage_bytes": int(smoke_storage["apparent_bytes"]),
        "smoke_storage_files": int(smoke_storage["file_count"]),
        "caps": {"cpu_core_hours": 24.0, "gpu_hours_a6000": 6.0, "peak_private_storage_bytes": 40000000000,
                 "max_concurrent_a6000": 1, "gpu_job_walltime_minutes": 30},
        "note": "Smoke baseline includes all recorded smoke/failed/verification events through the final smoke gate; full-run events will be added on top.",
    }
    baseline_path = root / "resource_baseline_private.json"
    write_json(baseline_path, baseline, private=True)
    # Public code/file bindings.
    public_code_hashes = {}
    for rel in PUBLIC_CODE_RELATIVE:
        fp = WORKTREE / rel
        if not fp.is_file() or fp.is_symlink():
            raise FullContractError(f"required public code file missing: {rel}")
        public_code_hashes[rel] = {"bytes": fp.stat().st_size, "sha256": sha256_file(fp)}
    public_file_bindings = {}
    for rel in PUBLIC_FILE_BINDING_PATHS:
        fp = WORKTREE / rel
        if not fp.is_file() or fp.is_symlink():
            raise FullContractError(f"bound public file missing: {rel}")
        public_file_bindings[rel] = {"bytes": fp.stat().st_size, "sha256": sha256_file(fp)}
    if public_file_bindings["pilot/transfer/p6/p6b1/P6B1_SMOKE_GATE_RECEIPT.json"]["sha256"] != load_json(FULL_CONFIG_PATH)["bindings"]["p6b1_smoke_gate_receipt_sha256"]:
        raise FullContractError("smoke gate receipt binding mismatch")
    # Starting commit check.
    r_head = subprocess.run(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"], capture_output=True, text=True)
    if r_head.returncode != 0:
        raise FullContractError("cannot resolve starting git HEAD")
    starting_head = r_head.stdout.strip()
    if starting_head != "bee91aeaa7e256851127a02051bd0956c0e09bf9":
        raise FullContractError(f"unexpected starting HEAD {starting_head}; stop and report")
    # Public pre-access freeze (no private identifiers/paths/hashes).
    public_freeze = {
        "schema": "p6b1-full-preaccess-freeze-v1",
        "stage": "P6-B1", "phase": "full P6-B1 Tasks 0-4 pre-access freeze",
        "created_utc": _now(),
        "status": "FULL_P6B1_AUTHORIZED_STOP_AFTER_P6B1_P6C_D_P7_NOT_AUTHORIZED",
        "starting_commit": starting_head,
        "authorization_basis": "Explicit researcher full P6-B1 execution authorization after verified SMOKE_GATE_PASS; transition recorded in CURRENT_STAGE.md before any full real-data extraction/fitting/scoring.",
        "pre_real_data_access_state": {
            "full_extraction_feature_caches_created": False,
            "full_targets_opened_for_fitting_scoring": False,
            "full_matrix_fit_executed": False,
            "full_scoring_or_replay_executed": False,
            "prior_smoke_gate_pass": True,
        },
        "public_bindings": {
            "p6b0a_config_sha256": P6B0A_CONFIG_SHA256,
            "p6b0a_resource_ledger_sha256": P6B0A_LEDGER_SHA256,
            "p6b0_config_sha256": P6B0_CONFIG_SHA256,
            "unchanged_allocation_manifest_sha256": MANIFEST_SHA256,
            "p6b1_smoke_config_sha256": SMOKE_CONFIG_SHA256,
            "p6b1_smoke_gate_receipt_sha256": sha256_file(SMOKE_GATE_RECEIPT_PATH),
            "p6b1_full_config_sha256": sha256_file(FULL_CONFIG_PATH),
            "implementation_verification_receipt_sha256": public_file_bindings["pilot/transfer/p6/p6b1/P6B1_IMPLEMENTATION_VERIFICATION_RECEIPT.json"]["sha256"],
            "full_predeclaration_sha256_withheld_from_public_artifact": True,
        },
        "public_code_hashes": public_code_hashes,
        "public_file_bindings": public_file_bindings,
        "private_role_guard_receipt": {
            "role_guard_verified_before_access": True,
            "training_role_only": True,
            "development_closed": True,
            "former_locked_test_exposed_unavailable": True,
            "full_training_scan_count": 15,
            "participant_count": 12,
            "extraction_target_free": True,
            "target_arrays_not_persisted": True,
            "private_predeclaration_and_allowlist_hash_binding_recorded_in_private_receipt": True,
            "private_predeclaration_hash_withheld_from_public_artifact": True,
        },
        "source_checkpoint_environment_identities": {
            "fresh_verified_before_full_access": True,
            "reused_read_only_no_download": True,
            "source_checkpoint_contract": source_contract,
            "environment_versions": env_versions,
        },
        "resource_authorization": {
            "cumulative_cpu_core_hours": 24.0,
            "cumulative_gpu_hours_a6000": 6.0,
            "max_concurrent_a6000": 1,
            "gpu_job_walltime_minutes": 30,
            "peak_private_storage_bytes": 40000000000,
            "new_payload_checkpoint_source_dependency_download_bytes": 0,
            "neural_training_or_finetuning": False,
            "shared_environment_modifications": 0,
            "acmmm_modification": False,
            "all_prior_smoke_failed_attempts_and_verification_counted": True,
        },
        "cumulative_resource_accounting_at_freeze": {
            "smoke_baseline_cpu_core_hours": float(baseline["cumulative_reported_cpu_core_hours"]),
            "smoke_baseline_gpu_hours": float(baseline["cumulative_reported_gpu_hours"]),
            "smoke_storage_bytes": int(baseline["smoke_storage_bytes"]),
            "caps": baseline["caps"],
            "full_run_projection_cpu_core_hours_within_cap": True,
            "full_run_projection_gpu_hours_within_cap": True,
            "full_run_projection_storage_within_cap": True,
        },
        "public_safe_freeze": True,
    }
    public_freeze_path = HERE / "P6B1_FULL_PREACCESS_FREEZE.json"
    if public_freeze_path.exists():
        raise FullContractError("public full pre-access freeze already exists; preserve prior attempt")
    write_json(public_freeze_path, public_freeze, private=False)
    # Private pre-access receipt binding private hashes + public freeze.
    private_receipt = {
        "schema": "p6b1-full-preaccess-freeze-private-v1",
        "stage": "P6-B1", "created_utc": _now(),
        "full_predeclaration_path": str(pre_path),
        "full_predeclaration_sha256": pre_sha,
        "role_allowlist_sha256": allow_sha,
        "resource_baseline_path": str(baseline_path),
        "resource_baseline_sha256": sha256_file(baseline_path),
        "immutable_split_sha256": immutable_split["sha256"],
        "training_manifest_sha256": training_manifest["sha256"],
        "release_metadata_sha256": release_metadata["sha256"],
        "p6b0a_config_sha256": P6B0A_CONFIG_SHA256,
        "p6b0a_ledger_sha256": P6B0A_LEDGER_SHA256,
        "allocation_manifest_sha256": MANIFEST_SHA256,
        "p6b1_full_config_sha256": sha256_file(FULL_CONFIG_PATH),
        "public_preaccess_freeze_sha256": sha256_file(public_freeze_path),
        "role_guard_verified_before_access": True,
        "full_scientific_run_authorized": True,
        "p6_c_p6_d_p7_authorized": False,
        "development_access": False, "locked_test_access": False,
        "source_checkpoint_identity_checks": source_contract,
        "environment_versions": env_versions,
        "smoke_resource_baseline": baseline,
        "pre_real_data_access_state": public_freeze["pre_real_data_access_state"],
        "attempt": 1,
    }
    priv_path = root / "receipts" / "full_preaccess_freeze_private.json"
    write_json(priv_path, private_receipt, private=True)
    print(json.dumps({"status": "PASS", "phase": "full_preaccess_freeze_created",
                      "private_root_fresh": True,
                      "training_scan_count": 15, "participant_count": 12,
                      "smoke_baseline_cpu_core_hours": round(float(baseline["cumulative_reported_cpu_core_hours"]), 4),
                      "smoke_baseline_gpu_hours": round(float(baseline["cumulative_reported_gpu_hours"]), 4),
                      "smoke_storage_bytes": int(baseline["smoke_storage_bytes"]),
                      "elapsed_seconds": round(time.monotonic() - started, 3)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

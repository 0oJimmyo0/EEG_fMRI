"""Shared P6-C configuration, role guards, random-cache validation and resource helpers.

Public-safe module: no participant/scan identifiers, raw arrays, target values,
private paths or private hashes are stored here. Private P6-C identities and
P6-B1 pretrained reuse bindings are loaded from the task-local private root via
P6C_PRIVATE_ROOT.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

HERE = Path(__file__).resolve().parent
P6_DIR = HERE.parent
WORKTREE = HERE.parents[3]
REPO_ROOT = WORKTREE.parents[1]
P6B0_DIR = WORKTREE / "pilot/transfer/p6/p6b0"
P6BOA_DIR = WORKTREE / "pilot/transfer/p6/p6b0-amendment"
P6A1_DIR = WORKTREE / "pilot/transfer/p6/p6a1"
P6B1_DIR = WORKTREE / "pilot/transfer/p6/p6b1"
P6C_CONFIG_PATH = HERE / "P6C_FROZEN_CONFIG.json"
P6C_PREACCESS_FREEZE_PATH = HERE / "P6C_PREACCESS_FREEZE.json"
P6C_CONFIG_SHA256 = "8b756135af0822361abe73dd50dd14c26ed57bc33cdfa0da1755c4820c8e77b8"
P6B0A_CONFIG_PATH = P6BOA_DIR / "P6B0A_FROZEN_CONFIG.json"
P6B0A_LEDGER_PATH = P6BOA_DIR / "P6B0A_RESOURCE_LEDGER.json"
P6B0_CONFIG_PATH = P6B0_DIR / "P6B0_FROZEN_CONFIG.json"
MANIFEST_PATH = P6B0_DIR / "P6B0_ALLOCATION_MANIFEST.json"
P6A1_CONFIG_PATH = P6A1_DIR / "P6A1_QUALIFICATION_CONFIG.json"
P6B1_FULL_CONFIG_PATH = P6B1_DIR / "P6B1_FULL_CONFIG.json"
P6B1_FULL_PREACCESS_FREEZE_PATH = P6B1_DIR / "P6B1_FULL_PREACCESS_FREEZE.json"
P6B1_EXECUTION_RECEIPT_PATH = P6B1_DIR / "P6B1_FULL_EXECUTION_RECEIPT.json"
P6B1_SCIENTIFIC_RESULTS_PATH = P6B1_DIR / "P6B1_SCIENTIFIC_RESULTS.json"
P6B1_SCIENTIFIC_DECISION_PATH = P6B1_DIR / "P6B1_SCIENTIFIC_DECISION.md"
P6B1_REPLAY_RECEIPT_PATH = P6B1_DIR / "P6B1_INDEPENDENT_REPLAY_RECEIPT.json"
P6B1_REPLAY_REPORT_PATH = P6B1_DIR / "P6B1_INDEPENDENT_REPLAY_REPORT.md"
P6B1_CACHE_RECEIPT_PATH = P6B1_DIR / "P6B1_FULL_CACHE_VERIFICATION_RECEIPT.json"
P6B1_PILOT_RECEIPT_PATH = P6B1_DIR / "P6B1_FULL_PILOT_VERIFICATION_RECEIPT.json"
P6B1_P6C_PROPOSAL_PATH = P6B1_DIR / "P6B1_P6C_SCOPE_PROPOSAL.md"
P6B1_REPAIR_RECEIPT_PATH = P6B1_DIR / "P6B1_FULL_REPAIR_RECEIPT.json"
P6B1_RESOURCE_LEDGER_PATH = P6B1_DIR / "P6B1_FULL_RESOURCE_LEDGER.md"

P6B0A_CONFIG_SHA256 = "94118b5733d1aa03c431898f80f2f19630c9e77dbc62718316bf26e98a95cb75"
P6B0A_LEDGER_SHA256 = "582805335c0c55e5f56f682aa9569a84604bff7bb3a3384795420cf0b04484f0"
P6B0_CONFIG_SHA256 = "3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92"
MANIFEST_SHA256 = "692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b"
P6A1_CONFIG_SHA256 = "983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b"
P6B1_FULL_CONFIG_SHA256 = "dac7aff7f8cedd6f83179c22afea812b41244ee72402c37817695ea522c25859"
P6B1_FULL_PREACCESS_FREEZE_SHA256 = "9db8403e8d51e7dda174b3ea3e732129733452ea4d4681537cff438ed873c249"
P6B1_EXECUTION_RECEIPT_SHA256 = "930707abdbfc30bec944eb6130e52b6cd501f903adabb566f0fc2290f42019d0"
P6B1_SCIENTIFIC_RESULTS_SHA256 = "a7f2b44cedba3e4fa786a40f18e9072d08cec35a9dbf86c26d83571c2cb48528"
P6B1_SCIENTIFIC_DECISION_SHA256 = "e8c948c8dd03783a1c4d05f75f19fcb711c752cef6b8c0378b17065446e97499"
P6B1_REPLAY_RECEIPT_SHA256 = "a491abf68db3ad080bc3db91f1c9f8c31a9fe4efeffaa8b2a4ab36ae052853ec"
P6B1_REPLAY_REPORT_SHA256 = "315e14a0d08b7a195c2bb504aac272847ea8222e5fd91c78468395b923a1bf4b"
P6B1_CACHE_RECEIPT_SHA256 = "fe14ed0f3e9206a818ff480f087366932022eac5dd27b7a4f58ae6b5649ab496"
P6B1_PILOT_RECEIPT_SHA256 = "ce5d043674d0ffc6e7033625668ead00cf3a2f5bd60f7d0607be7e5d231080a5"
P6B1_P6C_PROPOSAL_SHA256 = "93cff273555026ffee99156f1274f9d802625733e45732be5d0443da895bf1a0"
P6B1_REPAIR_RECEIPT_SHA256 = "f936f16a8a07ad44a1d52af38c6c734e08d6c728128a10ae16b32966e7df33fa"
P6B1_RESOURCE_LEDGER_SHA256 = "bbd0b8bb52a58b40167a1e0510ab1e0143565bafb85f2ae667d6232aac88c39f"

IMMUTABLE_SPLIT_SHA256 = "be6d8f1f6a51ea6dc1b5c65ec081ddd1750fc490f9a73b78c086ed24efe9f359"
TRAINING_RELEASE_METADATA_SHA256 = "9adac3fa04bc14e3005e3f4eb7945ace6e0cd728028ef55eabe962e31fdd781c"
ROI_ORDER_SHA256 = "4dfb892b76d3564ae72f39788dfc2d59d0952a3336ffc0089c94cd51664ea443"
SUPPORT_START, SUPPORT_STOP = 33, 533
SUPPORT_COUNT = 501
RANDOM_SEEDS = (11, 23, 47, 89, 137)
ARCHITECTURES = ("F1", "F2")
ARCH_VARIANT = {"F1": "F1_ordered", "F2": "F2_ordered"}
ENCODER_IDS = tuple(f"{a}_random_seed{s}" for a in ARCHITECTURES for s in RANDOM_SEEDS)
ENCODER_SPECS = {f"{a}_random_seed{s}": {"architecture": a, "seed": int(s), "variant": ARCH_VARIANT[a]} for a in ARCHITECTURES for s in RANDOM_SEEDS}
EXPECTED_COUNTS = {
    "encoders": 10,
    "allocations_per_encoder": 192,
    "total_encoder_allocations": 1920,
    "random_outer_fit_configurations": 3840,
    "random_inner_fit_partitions": 5760,
    "random_ridge_solves_or_equivalent": 78720,
    "random_condition_groups": 80,
    "pretrained_reused_condition_groups": 16,
    "analysis_condition_groups_total": 96,
    "task_universe_shards": 40,
    "records_per_shard": 96,
}
PUBLIC_PATTERNS = (
    "/" + "panfs/",
    "." + "work" + "/runs",
    r"\b(?:sub|Sub)" + r"-\d+\b",
    r"\b(?:sub|Sub)\d+" + r"(?:-scan\d+)?\b",
    "private" + "_allowlist",
    "private" + "_frozen",
    "BEGIN " + "PRIVATE KEY",
)


class P6CError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: Any, *, private: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.chmod(tmp, 0o600 if private else 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def verify_p6c_config() -> dict[str, Any]:
    if not P6C_CONFIG_PATH.is_file() or P6C_CONFIG_PATH.is_symlink():
        raise P6CError("P6-C config missing/symlinked")
    if sha256_file(P6C_CONFIG_PATH) != P6C_CONFIG_SHA256:
        raise P6CError("P6-C config SHA-256 mismatch")
    cfg = load_json(P6C_CONFIG_PATH)
    if cfg.get("schema") != "p6c-frozen-config-v1" or cfg.get("stage") != "P6-C":
        raise P6CError("unexpected P6-C config schema/stage")
    if cfg.get("status") != "P6C_BOUNDED_EXECUTION_AUTHORIZED_STOP_AFTER_P6C_P6D_P7_NOT_AUTHORIZED":
        raise P6CError("unexpected P6-C status")
    b = cfg.get("bindings", {})
    checks = [
        ("p6b0a_config_path", P6B0A_CONFIG_PATH, P6B0A_CONFIG_SHA256),
        ("p6b0a_resource_ledger_path", P6B0A_LEDGER_PATH, P6B0A_LEDGER_SHA256),
        ("p6b0_config_path", P6B0_CONFIG_PATH, P6B0_CONFIG_SHA256),
        ("unchanged_allocation_manifest_path", MANIFEST_PATH, MANIFEST_SHA256),
        ("p6a1_qualification_config_path", P6A1_CONFIG_PATH, P6A1_CONFIG_SHA256),
        ("p6b1_full_config_path", P6B1_FULL_CONFIG_PATH, P6B1_FULL_CONFIG_SHA256),
        ("p6b1_full_preaccess_freeze_path", P6B1_FULL_PREACCESS_FREEZE_PATH, P6B1_FULL_PREACCESS_FREEZE_SHA256),
        ("p6b1_full_execution_receipt_path", P6B1_EXECUTION_RECEIPT_PATH, P6B1_EXECUTION_RECEIPT_SHA256),
        ("p6b1_scientific_results_path", P6B1_SCIENTIFIC_RESULTS_PATH, P6B1_SCIENTIFIC_RESULTS_SHA256),
        ("p6b1_scientific_decision_path", P6B1_SCIENTIFIC_DECISION_PATH, P6B1_SCIENTIFIC_DECISION_SHA256),
        ("p6b1_independent_replay_receipt_path", P6B1_REPLAY_RECEIPT_PATH, P6B1_REPLAY_RECEIPT_SHA256),
        ("p6b1_independent_replay_report_path", P6B1_REPLAY_REPORT_PATH, P6B1_REPLAY_REPORT_SHA256),
        ("p6b1_cache_verification_receipt_path", P6B1_CACHE_RECEIPT_PATH, P6B1_CACHE_RECEIPT_SHA256),
        ("p6b1_pilot_verification_receipt_path", P6B1_PILOT_RECEIPT_PATH, P6B1_PILOT_RECEIPT_SHA256),
        ("p6b1_p6c_scope_proposal_path", P6B1_P6C_PROPOSAL_PATH, P6B1_P6C_PROPOSAL_SHA256),
        ("p6b1_repair_receipt_path", P6B1_REPAIR_RECEIPT_PATH, P6B1_REPAIR_RECEIPT_SHA256),
        ("p6b1_full_resource_ledger_path", P6B1_RESOURCE_LEDGER_PATH, P6B1_RESOURCE_LEDGER_SHA256),
    ]
    for key, path, expected in checks:
        if not path.is_relative_to(WORKTREE):
            raise P6CError(f"P6-C bound prerequisite outside worktree: {key}")
        rel = path.relative_to(WORKTREE).as_posix()
        if b.get(key) != rel:
            raise P6CError(f"P6-C config binding path mismatch: {key}")
        if b.get(f"{key}_sha256") != expected:
            raise P6CError(f"P6-C config binding hash mismatch in config: {key}")
        if not path.is_file() or path.is_symlink() or sha256_file(path) != expected:
            raise P6CError(f"bound P6-C prerequisite missing/changed: {path.name}")
    auth = cfg.get("authorization", {})
    if auth.get("p6_d_p7_authorized") is not False or auth.get("all_failed_attempts_and_verification_counted") is not True:
        raise P6CError("P6-C authorization flags invalid")
    caps = auth.get("cumulative_resource_caps", {})
    expected_caps = {"cpu_core_hours": 12.0, "gpu_hours_a6000": 4.0, "max_concurrent_a6000_gpus": 1,
                     "gpu_job_walltime_minutes": 30.0, "peak_new_p6c_private_storage_bytes": 10000000000,
                     "new_payload_checkpoint_source_dependency_download_bytes": 0, "new_checkpoints": 0,
                     "neural_training_or_finetuning": False, "shared_environment_modifications": 0,
                     "acmmm_modification": False}
    for k, v in expected_caps.items():
        if caps.get(k) != v:
            raise P6CError(f"P6-C cap mismatch: {k}")
    rc = cfg.get("random_encoder_contract", {})
    if tuple(rc.get("seeds", [])) != RANDOM_SEEDS or list(rc.get("architectures", {}).keys()) != list(ARCHITECTURES):
        raise P6CError("P6-C seed/architecture scope mismatch")
    counts = cfg.get("full_matrix_scope", {}).get("expected_counts", {})
    for k, v in EXPECTED_COUNTS.items():
        if counts.get(k) != v:
            raise P6CError(f"P6-C matrix count mismatch {k}")
    if cfg.get("bindings", {}).get("p6b1_full_execution_receipt_path_sha256") != P6B1_EXECUTION_RECEIPT_SHA256:
        raise P6CError("P6-B1 execution receipt binding mismatch")
    return cfg


def verify_p6c_preaccess_freeze() -> dict[str, Any]:
    path = P6C_PREACCESS_FREEZE_PATH
    if not path.is_file() or path.is_symlink():
        raise P6CError("P6-C pre-access freeze missing/symlinked")
    freeze = load_json(path)
    if freeze.get("schema") != "p6c-preaccess-freeze-v1":
        raise P6CError("P6-C pre-access freeze schema invalid")
    if freeze.get("stage") != "P6-C" or freeze.get("status") != "P6C_BOUNDED_EXECUTION_AUTHORIZED_STOP_AFTER_P6C_P6D_P7_NOT_AUTHORIZED":
        raise P6CError("P6-C pre-access freeze status invalid")
    if freeze.get("public_bindings", {}).get("p6c_frozen_config_sha256") != P6C_CONFIG_SHA256:
        raise P6CError("P6-C freeze config binding mismatch")
    if freeze.get("public_bindings", {}).get("unchanged_allocation_manifest_sha256") != MANIFEST_SHA256:
        raise P6CError("P6-C freeze manifest binding mismatch")
    if freeze.get("public_bindings", {}).get("p6b1_full_execution_receipt_sha256") != P6B1_EXECUTION_RECEIPT_SHA256:
        raise P6CError("P6-C freeze P6-B1 receipt binding mismatch")
    caps = freeze.get("resource_authorization", {})
    if (float(caps.get("cpu_core_hours", -1)) != 12.0 or float(caps.get("gpu_hours_a6000", -1)) != 4.0
            or int(caps.get("peak_new_p6c_private_storage_bytes", -1)) != 10000000000
            or int(caps.get("max_concurrent_a6000_gpus", -1)) != 1
            or float(caps.get("gpu_job_walltime_minutes", -1)) != 30.0):
        raise P6CError("P6-C freeze caps mismatch")
    code_hashes = freeze.get("public_code_hashes")
    if not isinstance(code_hashes, dict) or not code_hashes:
        raise P6CError("P6-C freeze code hashes missing")
    for rel, info in code_hashes.items():
        if not isinstance(rel, str) or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise P6CError("unsafe public code path in P6-C freeze")
        fp = WORKTREE / rel
        if not fp.is_file() or fp.is_symlink() or sha256_file(fp) != info.get("sha256") or int(info.get("bytes", -1)) != fp.stat().st_size:
            raise P6CError(f"P6-C code changed after pre-access freeze: {rel}")
    for rel, info in freeze.get("public_file_bindings", {}).items():
        if not isinstance(rel, str) or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise P6CError("unsafe public file path in P6-C freeze")
        fp = WORKTREE / rel
        if not fp.is_file() or fp.is_symlink() or sha256_file(fp) != info.get("sha256") or int(info.get("bytes", -1)) != fp.stat().st_size:
            raise P6CError(f"P6-C public file changed after pre-access freeze: {rel}")
    return freeze


def private_root_from_env(*, create: bool = False) -> Path:
    value = os.environ.get("P6C_PRIVATE_ROOT")
    if not value:
        raise P6CError("P6C_PRIVATE_ROOT environment variable required")
    root = Path(value)
    if root.exists() and root.is_symlink():
        raise P6CError("P6-C private root must not be symlinked")
    if create:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not root.is_dir():
        raise P6CError("P6-C private root unavailable")
    return root.resolve()


def load_p6c_predeclaration(root: Path | None = None) -> dict[str, Any]:
    root = private_root_from_env() if root is None else Path(root).resolve()
    path = root / "p6c_predeclaration.json"
    if not path.is_file() or path.is_symlink():
        raise P6CError("P6-C private predeclaration missing/symlinked")
    pre = load_json(path)
    if pre.get("schema") != "p6c-private-predeclaration-v1" or pre.get("stage") != "P6-C" or pre.get("phase") != "FULL_EXECUTION" or pre.get("role") != "training-only":
        raise P6CError("P6-C predeclaration schema/stage/role invalid")
    flags = pre.get("access_flags", {})
    if flags.get("development") is not False or flags.get("locked_test") is not False:
        raise P6CError("P6-C predeclaration access flags invalid")
    if pre.get("p6b0a_config_sha256") != P6B0A_CONFIG_SHA256 or pre.get("allocation_manifest_sha256") != MANIFEST_SHA256 or pre.get("p6c_frozen_config_sha256") != P6C_CONFIG_SHA256:
        raise P6CError("P6-C predeclaration frozen binding mismatch")
    return pre


def _safe_private_file(path_value: str | Path, label: str) -> Path:
    path = Path(path_value)
    if path.is_symlink() or not path.is_file():
        raise P6CError(f"{label} missing/symlinked")
    return path.resolve(strict=True)


def _allowed_scan_name(scan_id: str) -> bool:
    return bool(re.fullmatch(r"sub[^-]+-scan\d+", str(scan_id)))


def verify_p6c_role_binding(pre: Mapping[str, Any], *, verify_pretrained_reuse_hashes: bool = False) -> dict[str, Any]:
    if pre.get("stage") != "P6-C" or pre.get("role") != "training-only":
        raise P6CError("P6-C role binding stage/role invalid")
    if any(pre.get("access_flags", {}).get(k) is not False for k in ("development", "locked_test")):
        raise P6CError("P6-C access flags must be false")
    split_info = pre["immutable_split"]
    split_path = _safe_private_file(split_info["path"], "immutable split")
    if sha256_file(split_path) != split_info["sha256"] or split_info["sha256"] != IMMUTABLE_SPLIT_SHA256:
        raise P6CError("P6-C immutable split hash mismatch")
    split = load_json(split_path)
    if set(split) != {"train", "dev", "test"}:
        raise P6CError("split roles malformed")
    train = list(split["train"])
    if len(train) != 15 or len(set(train)) != 15 or len({s.split("-scan")[0] for s in train}) != 12:
        raise P6CError("P6-C training split counts invalid")
    forbidden = set(split["dev"]) | set(split["test"])
    if set(train) & forbidden:
        raise P6CError("training split intersects closed/exposed roles")
    tm_info = pre["training_manifest"]
    tm_path = _safe_private_file(tm_info["path"], "training manifest")
    if sha256_file(tm_path) != tm_info["sha256"]:
        raise P6CError("training manifest hash mismatch")
    tm = load_json(tm_path)
    if tm.get("role") != "training-only" or tm.get("participant_count") != 12 or tm.get("scan_count") != 15:
        raise P6CError("training manifest counts/role invalid")
    if set(tm.get("records", {})) != set(train):
        raise P6CError("training manifest records differ from split")
    roi_names = tm.get("roi_order")
    if not isinstance(roi_names, list) or len(roi_names) != 64 or len(set(map(str, roi_names))) != 64:
        raise P6CError("training manifest ROI order invalid")
    roi_ascii = sha256_bytes(json.dumps(roi_names, separators=(",", ":")).encode("utf-8"))
    roi_utf8 = sha256_bytes(json.dumps(roi_names, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    if tm.get("roi_order_sha256") != roi_ascii or roi_utf8 != ROI_ORDER_SHA256:
        raise P6CError("training manifest ROI digest mismatch")
    folds = tm.get("folds")
    if not isinstance(folds, list) or len(folds) != 4:
        raise P6CError("training manifest folds invalid")
    held_people_sets = []
    all_held = []
    for fold in folds:
        if not isinstance(fold, list) or len(fold) != 2:
            raise P6CError("fold entry invalid")
        fit_scans, held_scans = fold
        if set(fit_scans) & set(held_scans) or set(fit_scans) | set(held_scans) != set(train):
            raise P6CError("fold fit/held partition invalid")
        fit_people = {s.split("-scan")[0] for s in fit_scans}
        held_people = {s.split("-scan")[0] for s in held_scans}
        if len(fit_people) != 9 or len(held_people) != 3 or fit_people & held_people:
            raise P6CError("fold participant counts invalid")
        if set(held_scans) != {s for s in train if s.split("-scan")[0] in held_people}:
            raise P6CError("held scans must equal all training scans of held participants")
        if set(fit_scans) != {s for s in train if s.split("-scan")[0] in fit_people}:
            raise P6CError("fit scans must equal all training scans of fit participants")
        held_people_sets.append(held_people)
        all_held.extend(sorted(held_people))
    if len(all_held) != 12 or len(set(all_held)) != 12:
        raise P6CError("each participant must be outer-held exactly once")
    for i in range(4):
        for j in range(i + 1, 4):
            if held_people_sets[i] & held_people_sets[j]:
                raise P6CError("held participant groups must be disjoint")
    rm_info = pre["release_metadata"]
    rm_path = _safe_private_file(rm_info["path"], "release metadata")
    if sha256_file(rm_path) != rm_info["sha256"] or rm_info["sha256"] != TRAINING_RELEASE_METADATA_SHA256:
        raise P6CError("release metadata hash mismatch")
    rm = load_json(rm_path)
    if rm.get("sha") != "dcec0d2c7fb2e8902b54f5b0245e847667937ea4":
        raise P6CError("release metadata revision mismatch")
    train_set = set(train)
    for row in rm.get("siblings", []):
        if not isinstance(row, dict) or not isinstance(row.get("rfilename"), str):
            raise P6CError("release metadata sibling malformed")
        name = row["rfilename"]
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise P6CError("unsafe release metadata filename")
        m = re.search(r"(sub[^-]+-scan\d+)", name)
        if m is not None and m.group(1) not in train_set:
            raise P6CError("release metadata contains non-training scan")
    allow_info = pre["role_allowlist"]
    allow_path = _safe_private_file(allow_info["path"], "P6-C role allowlist")
    if sha256_file(allow_path) != allow_info["sha256"]:
        raise P6CError("P6-C role allowlist hash mismatch")
    allow = load_json(allow_path)
    if allow.get("schema") != "p6c-training-scan-allowlist-private-v1" or allow.get("role") != "training-only":
        raise P6CError("P6-C allowlist schema/role invalid")
    if allow.get("development_access") is not False or allow.get("locked_test_access") is not False:
        raise P6CError("P6-C allowlist access flags invalid")
    allow_scans = [str(x) for x in allow.get("scan_ids", [])]
    if len(allow_scans) != 15 or len(set(allow_scans)) != 15 or set(allow_scans) != train_set:
        raise P6CError("P6-C allowlist must equal all 15 training-role scans")
    if set(allow_scans) & forbidden:
        raise P6CError("P6-C allowlist intersects closed/exposed roles")
    target_ids = [str(x) for x in pre.get("target_scan_ids", [])]
    sorted_train = sorted(train)
    if target_ids != sorted_train or len(set(target_ids)) != 15:
        raise P6CError("P6-C target scan scope must equal all 15 training-role scans")
    if set(target_ids) & forbidden or not set(target_ids) <= train_set:
        raise P6CError("P6-C target scan scope includes non-training scan")

    scan_rows = pre.get("scan_bindings")
    if not isinstance(scan_rows, list) or len(scan_rows) != 15:
        raise P6CError("P6-C scan bindings must have 15 rows")
    by_real_scan = {str(r["scan_id"]): r for r in scan_rows}
    if set(by_real_scan) != train_set or len({r["alias"] for r in scan_rows}) != 15:
        raise P6CError("P6-C scan bindings do not cover exact training scans")
    people_sorted = sorted({s.split("-scan")[0] for s in train})
    p_alias_by_id = {pid: f"participant_{idx:03d}" for idx, pid in enumerate(people_sorted)}
    part_rows = pre.get("participant_aliases")
    if not isinstance(part_rows, list) or len(part_rows) != 12:
        raise P6CError("P6-C participant aliases missing")
    p_rows_by_id = {str(r["participant_id"]): str(r["alias"]) for r in part_rows}
    if set(p_rows_by_id) != set(people_sorted) or p_rows_by_id != p_alias_by_id:
        raise P6CError("P6-C participant aliases invalid")
    for idx, sid in enumerate(sorted_train, 1):
        r = by_real_scan[sid]
        if r["alias"] != f"scan_{idx:03d}":
            raise P6CError("P6-C scan alias must be deterministic sorted alias")
        if not _allowed_scan_name(sid):
            raise P6CError("malformed scan identity")
        pid = sid.split("-scan")[0]
        if str(r.get("participant_id")) != pid or str(r.get("participant_alias")) != p_alias_by_id[pid]:
            raise P6CError("P6-C scan/participant alias binding mismatch")
    scan_alias_to_id = {r["alias"]: str(r["scan_id"]) for r in scan_rows}
    id_to_scan_alias = {v: k for k, v in scan_alias_to_id.items()}
    scan_alias_to_participant_alias = {r["alias"]: p_alias_by_id[str(r["participant_id"])] for r in scan_rows}
    scan_alias_to_participant_id = {r["alias"]: str(r["participant_id"]) for r in scan_rows}
    participant_alias_to_scans = {p_alias_by_id[p]: sorted(a for a, sid in scan_alias_to_id.items() if sid.split("-scan")[0] == p) for p in people_sorted}
    participant_alias_to_id = {v: k for k, v in p_alias_by_id.items()}
    folds_by_universe = {}
    slot_by_universe = {}
    for u in range(4):
        fit_scans_u, held_scans_u = folds[u]
        fit_p_alias = sorted({p_alias_by_id[s.split("-scan")[0]] for s in fit_scans_u})
        held_p_alias = sorted({p_alias_by_id[s.split("-scan")[0]] for s in held_scans_u})
        held_scan_aliases = sorted(id_to_scan_alias[s] for s in held_scans_u)
        fit_scan_aliases = sorted(id_to_scan_alias[s] for s in fit_scans_u)
        folds_by_universe[str(u)] = {
            "universe": u, "held_participants": held_p_alias, "held_scans": held_scan_aliases,
            "fit_participants": fit_p_alias, "fit_scans": fit_scan_aliases,
        }
        slots = []
        for slot, pa in enumerate(fit_p_alias):
            pa_id = participant_alias_to_id[pa]
            first_real = sorted(s for s in train if s.split("-scan")[0] == pa_id)[0]
            first_alias = id_to_scan_alias[first_real]
            slots.append({"slot": int(slot), "participant_alias": pa, "fit_scan_alias": first_alias})
        if len(slots) != 9:
            raise P6CError("P6-C slot mapping invalid")
        slot_by_universe[str(u)] = slots

    if tuple(pre.get("random_seeds", [])) != RANDOM_SEEDS or tuple(pre.get("architectures", [])) != ARCHITECTURES:
        raise P6CError("P6-C predeclaration seed/architecture mismatch")
    fingerprints = pre.get("expected_encoder_fingerprints")
    if not isinstance(fingerprints, dict) or set(fingerprints) != set(ENCODER_IDS):
        raise P6CError("P6-C expected encoder fingerprints incomplete")
    for eid, fp in fingerprints.items():
        if not isinstance(fp, str) or not re.fullmatch(r"[0-9a-f]{64}", fp):
            raise P6CError(f"invalid expected encoder fingerprint {eid}")
    if len(set(fingerprints.values())) != len(ENCODER_IDS):
        raise P6CError("P6-C encoder fingerprints must be distinct across encoders")
    model_paths = pre.get("model_paths", {})
    for fam in ("F1", "F2"):
        if fam not in model_paths or not isinstance(model_paths[fam], dict):
            raise P6CError("P6-C model path binding missing")
        for k, v in model_paths[fam].items():
            if not Path(v).exists():
                raise P6CError(f"P6-C model path missing {fam}/{k}")
    reuse = pre.get("pretrained_reuse")
    if not isinstance(reuse, dict) or "p6b1_private_root" not in reuse:
        raise P6CError("P6-C pretrained reuse binding missing")
    reuse_errors = []
    if verify_pretrained_reuse_hashes:
        pre_path = Path(reuse["p6b1_private_root"]) / "full_predeclaration.json"
        if sha256_file(pre_path) != reuse["p6b1_predeclaration_sha256"]:
            reuse_errors.append("P6-B1 predeclaration hash mismatch")
        for alias, info in reuse.get("p6b1_feature_files", {}).items():
            if alias not in scan_alias_to_id:
                reuse_errors.append("unexpected P6-B1 feature alias")
            p = Path(info["path"])
            if not p.is_file() or p.is_symlink() or sha256_file(p) != info["sha256"]:
                reuse_errors.append(f"P6-B1 pretrained feature cache hash mismatch {alias}")
        for name in ("p6b1_extraction_receipt", "p6b1_production_run_receipt", "p6b1_scoring_results", "p6b1_scoring_arrays"):
            info = reuse.get(name, {})
            p = Path(info.get("path", ""))
            if not p.is_file() or p.is_symlink() or sha256_file(p) != info.get("sha256"):
                reuse_errors.append(f"P6-B1 reuse file mismatch {name}")
        for variant, universes in reuse.get("p6b1_pretrained_prediction_shards", {}).items():
            if variant not in ("F1_ordered", "F2_ordered") or set(universes) != {"0", "1", "2", "3"}:
                reuse_errors.append("P6-B1 prediction shard binding keys invalid")
                continue
            for u, info in universes.items():
                for key, hkey in (("index_path", "index_sha256"), ("pred_index_path", "prediction_index_sha256"),
                                  ("pred_bin_path", "prediction_bin_sha256")):
                    p = Path(info.get(key, ""))
                    if not p.is_file() or p.is_symlink() or sha256_file(p) != info.get(hkey):
                        reuse_errors.append(f"P6-B1 pretrained prediction shard mismatch {variant}/u{u}/{key}")
        p6b1_root = Path(reuse["p6b1_private_root"])
        for name in ("p6b1_extraction_receipt", "p6b1_production_run_receipt", "p6b1_scoring_results", "p6b1_scoring_arrays"):
            info = reuse.get(name, {})
            if not Path(info.get("path", "")).is_file():
                reuse_errors.append(f"P6-B1 reuse missing {name}")
        if reuse_errors:
            raise P6CError("P6-C pretrained reuse binding failure: " + "; ".join(reuse_errors[:8]))
    return {
        "split": split, "training_manifest": tm, "release_metadata": rm,
        "allowlist_scans": allow_scans, "train_scans": train, "scan_bindings": scan_rows,
        "participant_aliases": part_rows, "scan_alias_to_id": scan_alias_to_id,
        "id_to_scan_alias": id_to_scan_alias, "participant_alias_to_id": participant_alias_to_id,
        "id_to_participant_alias": p_alias_by_id,
        "participant_alias_to_scans": participant_alias_to_scans,
        "scan_alias_to_participant_alias": scan_alias_to_participant_alias,
        "scan_alias_to_participant_id": scan_alias_to_participant_id,
        "folds_by_universe": folds_by_universe, "slot_by_universe": slot_by_universe,
        "all_scan_aliases": sorted(scan_alias_to_id),
        "target_scan_ids": sorted(target_ids),
        "expected_encoder_fingerprints": fingerprints,
        "model_paths": model_paths, "pretrained_reuse": reuse,
    }


def validate_random_feature_caches(private_root: Path, predecl: Mapping[str, Any], rb: Mapping[str, Any], *, encoders: list[str] | None = None) -> dict[str, Any]:
    feat_root = Path(private_root) / "features"
    aliases = rb["all_scan_aliases"]
    if len(aliases) != 15:
        raise P6CError("P6-C feature validation requires all 15 aliases")
    enc_list = list(ENCODER_IDS) if encoders is None else list(encoders)
    if any(e not in ENCODER_SPECS for e in enc_list):
        raise P6CError("unknown P6-C encoder id")
    full_requested = encoders is None
    summary: dict[str, Any] = {"scan_count": len(aliases), "encoder_count": len(enc_list), "files": [], "total_bytes": 0, "encoders": {}}
    expected_fp = rb["expected_encoder_fingerprints"]
    for encoder_id in enc_list:
        spec = ENCODER_SPECS[encoder_id]
        variant = spec["variant"]
        global_hashes = set()
        for alias in aliases:
            d = feat_root / alias
            if not d.is_dir() or d.is_symlink():
                raise P6CError(f"P6-C feature directory missing/symlinked for {alias}")
            npz_path = d / f"{encoder_id}.npz"
            meta_path = d / f"{encoder_id}.meta.json"
            if not npz_path.is_file() or npz_path.is_symlink() or not meta_path.is_file() or meta_path.is_symlink():
                raise P6CError(f"P6-C feature cache/meta missing/symlinked {alias}/{encoder_id}")
            m = load_json(meta_path)
            if m.get("schema") != "p6c-random-feature-cache-v1" or m.get("alias") != alias or m.get("encoder_id") != encoder_id:
                raise P6CError("P6-C feature meta schema/identity invalid")
            if m.get("architecture") != spec["architecture"] or int(m.get("seed", -1)) != spec["seed"] or m.get("variant") != variant:
                raise P6CError("P6-C feature meta architecture/seed/variant invalid")
            if m.get("state_fingerprint_sha256") != expected_fp[encoder_id] or m.get("checkpoint_loaded") is not False or m.get("target_source_opened") is not False:
                raise P6CError("P6-C feature meta model-state/target-free binding invalid")
            if m.get("bytes") != npz_path.stat().st_size or m.get("sha256") != sha256_file(npz_path):
                raise P6CError("P6-C feature cache hash/bytes mismatch")
            global_hashes.add(m["sha256"])
            with np.load(npz_path, allow_pickle=False) as z:
                if set(z.files) != {"support_frames", "features"}:
                    raise P6CError("P6-C feature npz key set invalid")
                if not np.array_equal(z["support_frames"], np.arange(SUPPORT_START, SUPPORT_STOP + 1, dtype=np.int64)):
                    raise P6CError("P6-C support_frames invalid")
                arr = np.asarray(z["features"])
                if arr.shape != (SUPPORT_COUNT, 800) or arr.dtype != np.float32 or not np.isfinite(arr).all():
                    raise P6CError("P6-C feature shape/dtype/finiteness invalid")
            summary["files"].append({"alias": alias, "encoder_id": encoder_id, "bytes": npz_path.stat().st_size, "sha256": m["sha256"]})
            summary["total_bytes"] += int(npz_path.stat().st_size)
        if len(global_hashes) != len(aliases):
            raise P6CError("P6-C duplicate cache hash across aliases indicates copy/reuse failure")
        summary["encoders"][encoder_id] = {"architecture": spec["architecture"], "seed": spec["seed"], "variant": variant,
                                           "state_fingerprint_sha256": expected_fp[encoder_id], "feature_files": len(aliases)}
    if full_requested and (summary["encoder_count"] != 10 or len(summary["files"]) != 150):
        raise P6CError("P6-C complete cache coverage mismatch")
    return summary


def load_random_feature_arrays(private_root: Path, rb: Mapping[str, Any], *, encoders: list[str] | None = None) -> dict[str, dict[str, np.ndarray]]:
    validate_random_feature_caches(private_root, {}, rb, encoders=encoders)
    root = Path(private_root) / "features"
    enc_list = list(ENCODER_IDS) if encoders is None else list(encoders)
    out: dict[str, dict[str, np.ndarray]] = {}
    for encoder_id in enc_list:
        by_alias = {}
        for alias in rb["all_scan_aliases"]:
            p = root / alias / f"{encoder_id}.npz"
            if p.is_symlink():
                raise P6CError("P6-C feature symlink rejected")
            with np.load(p, allow_pickle=False) as z:
                arr = np.asarray(z["features"])
                if arr.shape != (SUPPORT_COUNT, 800) or arr.dtype != np.float32 or not np.isfinite(arr).all():
                    raise P6CError("P6-C feature array invalid")
                by_alias[alias] = arr
        out[encoder_id] = by_alias
    return out


def measure_p6c_storage(root: Path) -> dict[str, Any]:
    total = 0
    files = 0
    for p in Path(root).rglob("*"):
        if p.is_file() and not p.is_symlink():
            files += 1
            total += p.stat().st_size
    return {"apparent_bytes": int(total), "file_count": int(files)}


def append_p6c_resource_event(private_root: Path, event: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(private_root)
    path = root / "receipts" / "resource_events_p6c.json"
    if path.is_file() and not path.is_symlink():
        payload = load_json(path)
        events = list(payload.get("events", []))
    else:
        events = []
    events.append(dict(event))
    cpu = float(sum(float(e.get("allocated_cpu_core_hours", 0.0)) for e in events))
    gpu = float(sum(float(e.get("allocated_gpu_hours", 0.0)) for e in events))
    storage = measure_p6c_storage(root)
    payload = {
        "schema": "p6c-resource-events-private-v1",
        "stage": "P6-C",
        "events": events,
        "cumulative_allocated_cpu_core_hours": cpu,
        "cumulative_allocated_gpu_hours": gpu,
        "storage_current_p6c_root": storage,
        "caps": {"cpu_core_hours": 12.0, "gpu_hours_a6000": 4.0, "peak_new_p6c_private_storage_bytes": 10000000000},
        "within_cpu_cap": cpu <= 12.0,
        "within_gpu_cap": gpu <= 4.0,
        "within_storage_cap": storage["apparent_bytes"] <= 10000000000,
    }
    write_json(path, payload, private=True)
    return payload


def assert_public_safe_text(text: str) -> None:
    for pat in PUBLIC_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            raise P6CError(f"public-safety pattern matched: {pat[:18]}")


def assert_public_safe_path(path: str | Path) -> None:
    assert_public_safe_text(Path(path).read_text(encoding="utf-8", errors="replace"))

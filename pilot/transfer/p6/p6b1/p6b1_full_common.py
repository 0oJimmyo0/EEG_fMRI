"""Shared full P6-B1 configuration, private role guards, cache validation and resource helpers.

Public-safe module: no participant/scan identifiers, raw arrays, target values,
private paths or private hashes are stored here. Private full-run identities are
loaded from the task-local private root via P6B1_PRIVATE_ROOT.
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
WORKTREE = HERE.parents[3]
REPO_ROOT = WORKTREE.parents[1]
P6B0_DIR = WORKTREE / "pilot/transfer/p6/p6b0"
P6BOA_DIR = WORKTREE / "pilot/transfer/p6/p6b0-amendment"
P6A1_DIR = WORKTREE / "pilot/transfer/p6/p6a1"
P6B1_DIR = HERE
FULL_CONFIG_PATH = HERE / "P6B1_FULL_CONFIG.json"
FULL_PREACCESS_FREEZE_PATH = HERE / "P6B1_FULL_PREACCESS_FREEZE.json"
FULL_CONFIG_SHA256 = "dac7aff7f8cedd6f83179c22afea812b41244ee72402c37817695ea522c25859"
P6B0A_CONFIG_PATH = P6BOA_DIR / "P6B0A_FROZEN_CONFIG.json"
P6B0A_LEDGER_PATH = P6BOA_DIR / "P6B0A_RESOURCE_LEDGER.json"
P6B0_CONFIG_PATH = P6B0_DIR / "P6B0_FROZEN_CONFIG.json"
MANIFEST_PATH = P6B0_DIR / "P6B0_ALLOCATION_MANIFEST.json"
SMOKE_GATE_RECEIPT_PATH = HERE / "P6B1_SMOKE_GATE_RECEIPT.json"
SMOKE_CONFIG_PATH = HERE / "P6B1_FROZEN_CONFIG.json"
P6B0A_CONFIG_SHA256 = "94118b5733d1aa03c431898f80f2f19630c9e77dbc62718316bf26e98a95cb75"
P6B0A_LEDGER_SHA256 = "582805335c0c55e5f56f682aa9569a84604bff7bb3a3384795420cf0b04484f0"
P6B0_CONFIG_SHA256 = "3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92"
MANIFEST_SHA256 = "692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b"
SMOKE_CONFIG_SHA256 = "5877eff773b5bbb6aa0bb39c2e228de0762d500c760a5e9698d0413878d93ade"
IMMUTABLE_SPLIT_SHA256 = "be6d8f1f6a51ea6dc1b5c65ec081ddd1750fc490f9a73b78c086ed24efe9f359"
TRAINING_RELEASE_METADATA_SHA256 = "9adac3fa04bc14e3005e3f4eb7945ace6e0cd728028ef55eabe962e31fdd781c"
ROI_ORDER_SHA256 = "4dfb892b76d3564ae72f39788dfc2d59d0952a3336ffc0089c94cd51664ea443"
SUPPORT_START, SUPPORT_STOP = 33, 533
SUPPORT_COUNT = 501

PRIMARY_VARIANTS = {
    "C1_ordered": ("C1", "primary", 380), "C2_ordered": ("C2", "primary", 1140),
    "F1_ordered": ("F1", "primary", 800), "F2_ordered": ("F2", "primary", 800),
    "M1_ordered": ("M1", "primary", 1536), "M2_native": ("M2", "primary", 256),
}
GLOBAL_VARIANTS = {
    "C1_global": ("C1", "global", 95), "C2_global": ("C2", "global", 285),
    "F1_global": ("F1", "global", 200), "F2_global": ("F2", "global", 200),
    "M1_global": ("M1", "global", 768),
}
BRIDGE_VARIANTS = {
    "C1_bridge26": ("C1", "bridge26", 520), "C2_bridge26": ("C2", "bridge26", 1924),
    "F1_bridge26": ("F1", "bridge26", 800), "F2_bridge26": ("F2", "bridge26", 800),
}
ALL_VARIANTS = {**PRIMARY_VARIANTS, **GLOBAL_VARIANTS, **BRIDGE_VARIANTS}
TASK_SPECS: list[dict[str, Any]] = []
for _v in PRIMARY_VARIANTS:
    TASK_SPECS.append({"task_id": _v, "variant": _v, "group": "primary", "arms": ["A", "H", "C"], "pca_ranks": []})
for _v in GLOBAL_VARIANTS:
    TASK_SPECS.append({"task_id": _v, "variant": _v, "group": "global", "arms": ["A", "C"], "pca_ranks": []})
for _v in BRIDGE_VARIANTS:
    TASK_SPECS.append({"task_id": _v, "variant": _v, "group": "bridge26", "arms": ["A", "C"], "pca_ranks": []})
for _fam in ("C1", "C2", "F1", "F2", "M1", "M2"):
    _v = next(k for k, val in PRIMARY_VARIANTS.items() if val[0] == _fam)
    TASK_SPECS.append({"task_id": f"{_v}_pca", "variant": _v, "group": "pca", "arms": ["A"], "pca_ranks": [64, 128]})
TASK_BY_ID = {t["task_id"]: t for t in TASK_SPECS}
EXPECTED_COUNTS = {
    "outer_fit_configurations": 20736,
    "inner_fit_partitions": 34992,
    "ridge_solves_or_equivalent": 475632,
    "prediction_condition_groups": 432,
    "task_universe_shards": 84,
    "allocation_count": 432,
    "unique_inner_partitions": 100,
}


class FullContractError(RuntimeError):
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


def verify_full_config() -> dict[str, Any]:
    if not FULL_CONFIG_PATH.is_file() or FULL_CONFIG_PATH.is_symlink():
        raise FullContractError("full config missing/symlinked")
    if sha256_file(FULL_CONFIG_PATH) != FULL_CONFIG_SHA256:
        raise FullContractError("full config SHA-256 mismatch")
    cfg = load_json(FULL_CONFIG_PATH)
    if cfg.get("schema") != "p6b1-full-config-v1" or cfg.get("status") != "FULL_P6B1_AUTHORIZED_STOP_AFTER_P6B1_P6C_D_P7_NOT_AUTHORIZED":
        raise FullContractError("unexpected full config schema/status")
    b = cfg["bindings"]
    if b["p6b0a_config_sha256"] != P6B0A_CONFIG_SHA256 or b["p6b0a_resource_ledger_sha256"] != P6B0A_LEDGER_SHA256 or b["unchanged_allocation_manifest_sha256"] != MANIFEST_SHA256:
        raise FullContractError("full config frozen binding mismatch")
    if b.get("p6b1_smoke_config_sha256") != SMOKE_CONFIG_SHA256:
        raise FullContractError("full config smoke config binding mismatch")
    for p, exp in [(P6B0A_CONFIG_PATH, P6B0A_CONFIG_SHA256), (P6B0A_LEDGER_PATH, P6B0A_LEDGER_SHA256),
                   (MANIFEST_PATH, MANIFEST_SHA256), (SMOKE_CONFIG_PATH, SMOKE_CONFIG_SHA256)]:
        if not p.is_file() or p.is_symlink() or sha256_file(p) != exp:
            raise FullContractError(f"bound historical artifact missing/changed: {p.name}")
    smoke = load_json(SMOKE_GATE_RECEIPT_PATH)
    if smoke.get("verification_passed") is not True or smoke.get("decision") != "SMOKE_GATE_PASS":
        raise FullContractError("SMOKE_GATE_PASS receipt not verified")
    if b["p6b1_smoke_gate_receipt_sha256"] != sha256_file(SMOKE_GATE_RECEIPT_PATH):
        raise FullContractError("smoke gate receipt hash mismatch")
    auth = cfg.get("authorization", {})
    if auth.get("p6_c_p6_d_p7_authorized") is not False or auth.get("smoke_usage_included_in_caps") is not True:
        raise FullContractError("full config authorization flags invalid")
    caps = auth.get("cumulative_resource_caps", {})
    if (float(caps.get("cpu_core_hours", -1)) != 24.0 or float(caps.get("gpu_hours_a6000", -1)) != 6.0
            or int(caps.get("max_concurrent_a6000_gpus", -1)) != 1
            or float(caps.get("gpu_job_walltime_minutes", -1)) != 30.0
            or int(caps.get("peak_private_storage_bytes", -1)) != 40000000000):
        raise FullContractError("full config cumulative caps mismatch")
    if cfg.get("full_matrix_scope", {}).get("expected_counts", {}).get("outer_fit_configurations") != 20736:
        raise FullContractError("full config matrix scope mismatch")
    return cfg


def verify_full_preaccess_freeze() -> dict[str, Any]:
    """Verify the public pre-access freeze exists and still binds current public files."""
    path = FULL_PREACCESS_FREEZE_PATH
    if not path.is_file() or path.is_symlink():
        raise FullContractError("full pre-access freeze missing/symlinked")
    freeze = load_json(path)
    if freeze.get("schema") != "p6b1-full-preaccess-freeze-v1":
        raise FullContractError("full pre-access freeze schema invalid")
    if freeze.get("stage") != "P6-B1" or freeze.get("status") != "FULL_P6B1_AUTHORIZED_STOP_AFTER_P6B1_P6C_D_P7_NOT_AUTHORIZED":
        raise FullContractError("full pre-access freeze status invalid")
    if freeze.get("public_bindings", {}).get("p6b1_full_config_sha256") != FULL_CONFIG_SHA256:
        raise FullContractError("full pre-access freeze config binding mismatch")
    if freeze.get("public_bindings", {}).get("unchanged_allocation_manifest_sha256") != MANIFEST_SHA256:
        raise FullContractError("full pre-access freeze manifest binding mismatch")
    if freeze.get("public_bindings", {}).get("p6b0a_config_sha256") != P6B0A_CONFIG_SHA256:
        raise FullContractError("full pre-access freeze P6-B0-A binding mismatch")
    if freeze.get("resource_authorization", {}).get("cumulative_cpu_core_hours") != 24.0 or freeze.get("resource_authorization", {}).get("cumulative_gpu_hours_a6000") != 6.0 or freeze.get("resource_authorization", {}).get("peak_private_storage_bytes") != 40000000000:
        raise FullContractError("full pre-access freeze caps mismatch")
    code_hashes = freeze.get("public_code_hashes")
    if not isinstance(code_hashes, dict) or not code_hashes:
        raise FullContractError("full pre-access freeze public code hashes missing")
    for rel, info in code_hashes.items():
        if not isinstance(rel, str) or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise FullContractError("unsafe public code path in freeze")
        fp = WORKTREE / rel
        if not fp.is_file() or fp.is_symlink() or sha256_file(fp) != info.get("sha256") or int(info.get("bytes", -1)) != fp.stat().st_size:
            raise FullContractError(f"code changed after full pre-access freeze: {rel}")
    # Verify bound public data/config files listed in bindings with optional expected paths.
    for rel, info in freeze.get("public_file_bindings", {}).items():
        if not isinstance(rel, str) or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise FullContractError("unsafe public file path in freeze")
        fp = WORKTREE / rel
        if not fp.is_file() or fp.is_symlink() or sha256_file(fp) != info.get("sha256") or int(info.get("bytes", -1)) != fp.stat().st_size:
            raise FullContractError(f"public file changed after full pre-access freeze: {rel}")
    return freeze


def full_private_root_from_env(*, create: bool = False) -> Path:
    value = os.environ.get("P6B1_PRIVATE_ROOT")
    if not value:
        raise FullContractError("P6B1_PRIVATE_ROOT environment variable required")
    root = Path(value)
    if root.exists() and root.is_symlink():
        raise FullContractError("private root must not be symlinked")
    if create:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not root.is_dir():
        raise FullContractError("private root unavailable")
    return root.resolve()


def load_full_predeclaration(private_root: Path | None = None) -> dict[str, Any]:
    root = full_private_root_from_env() if private_root is None else Path(private_root).resolve()
    path = root / "full_predeclaration.json"
    if not path.is_file() or path.is_symlink():
        raise FullContractError("full private predeclaration missing/symlinked")
    pre = load_json(path)
    if pre.get("schema") != "p6b1-full-private-predeclaration-v1" or pre.get("stage") != "P6-B1" or pre.get("phase") != "FULL_EXECUTION" or pre.get("role") != "training-only":
        raise FullContractError("full predeclaration schema/stage/role invalid")
    flags = pre.get("access_flags", {})
    if flags.get("development") is not False or flags.get("locked_test") is not False:
        raise FullContractError("full predeclaration access flags invalid")
    if pre.get("p6b0a_config_sha256") != P6B0A_CONFIG_SHA256 or pre.get("allocation_manifest_sha256") != MANIFEST_SHA256 or pre.get("p6b1_full_config_sha256") != FULL_CONFIG_SHA256:
        raise FullContractError("full predeclaration frozen binding mismatch")
    return pre


def _safe_private_file(path_value: str | Path, label: str) -> Path:
    path = Path(path_value)
    if path.is_symlink() or not path.is_file():
        raise FullContractError(f"{label} missing/symlinked")
    return path.resolve(strict=True)


def _allowed_scan_name(scan_id: str) -> bool:
    return bool(re.fullmatch(r"sub[^-]+-scan\d+", str(scan_id)))


def verify_full_role_binding(pre: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed verification of full 15-scan training-role binding and aliases."""
    if pre.get("stage") != "P6-B1" or pre.get("role") != "training-only":
        raise FullContractError("full role binding stage/role invalid")
    if any(pre.get("access_flags", {}).get(k) is not False for k in ("development", "locked_test")):
        raise FullContractError("full access flags must be false")
    split_info = pre["immutable_split"]
    split_path = _safe_private_file(split_info["path"], "immutable split")
    if sha256_file(split_path) != split_info["sha256"] or split_info["sha256"] != IMMUTABLE_SPLIT_SHA256:
        raise FullContractError("immutable split hash mismatch")
    split = load_json(split_path)
    if set(split) != {"train", "dev", "test"}:
        raise FullContractError("split roles malformed")
    train = list(split["train"])
    if len(train) != 15 or len(set(train)) != 15 or len({s.split("-scan")[0] for s in train}) != 12:
        raise FullContractError("training split counts invalid")
    forbidden = set(split["dev"]) | set(split["test"])
    if set(train) & forbidden:
        raise FullContractError("training split intersects closed/exposed roles")

    tm_info = pre["training_manifest"]
    tm_path = _safe_private_file(tm_info["path"], "training manifest")
    if sha256_file(tm_path) != tm_info["sha256"]:
        raise FullContractError("training manifest hash mismatch")
    tm = load_json(tm_path)
    if tm.get("role") != "training-only" or tm.get("participant_count") != 12 or tm.get("scan_count") != 15:
        raise FullContractError("training manifest counts/role invalid")
    if set(tm.get("records", {})) != set(train):
        raise FullContractError("training manifest records differ from split")
    roi_names = tm.get("roi_order")
    if not isinstance(roi_names, list) or len(roi_names) != 64 or len(set(map(str, roi_names))) != 64:
        raise FullContractError("training manifest ROI order list invalid")
    roi_ascii_digest = sha256_bytes(json.dumps(roi_names, separators=(",", ":")).encode("utf-8"))
    roi_utf8_digest = sha256_bytes(json.dumps(roi_names, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    if tm.get("roi_order_sha256") != roi_ascii_digest or roi_utf8_digest != ROI_ORDER_SHA256:
        raise FullContractError("training manifest ROI order digest mismatch")
    folds = tm.get("folds")
    if not isinstance(folds, list) or len(folds) != 4:
        raise FullContractError("training manifest folds invalid")
    for fold in folds:
        if not isinstance(fold, list) or len(fold) != 2:
            raise FullContractError("fold entry invalid")
        fit_scans, held_scans = fold
        if set(fit_scans) & set(held_scans) or set(fit_scans) | set(held_scans) != set(train):
            raise FullContractError("fold fit/held partition invalid")
        fit_people = {s.split("-scan")[0] for s in fit_scans}
        held_people = {s.split("-scan")[0] for s in held_scans}
        if len(fit_people) != 9 or len(held_people) != 3 or fit_people & held_people:
            raise FullContractError("fold participant counts invalid")
        if set(held_scans) != {s for s in train if s.split("-scan")[0] in held_people}:
            raise FullContractError("held scans must equal all training scans of held participants")
        if set(fit_scans) != {s for s in train if s.split("-scan")[0] in fit_people}:
            raise FullContractError("fit scans must equal all training scans of fit participants")
    all_held_participants = []
    held_people_sets = []
    for fold in folds:
        hp = sorted({s.split("-scan")[0] for s in fold[1]})
        held_people_sets.append(set(hp))
        all_held_participants.extend(hp)
    if len(all_held_participants) != 12 or len(set(all_held_participants)) != 12:
        raise FullContractError("each participant must be outer-held exactly once")
    if set(all_held_participants) != {s.split("-scan")[0] for s in train}:
        raise FullContractError("held participants must cover all 12 training participants")
    for i in range(4):
        for j in range(i + 1, 4):
            if held_people_sets[i] & held_people_sets[j]:
                raise FullContractError("held participant groups must be disjoint across folds")
    rm_info = pre["release_metadata"]
    rm_path = _safe_private_file(rm_info["path"], "release metadata")
    if sha256_file(rm_path) != rm_info["sha256"] or rm_info["sha256"] != TRAINING_RELEASE_METADATA_SHA256:
        raise FullContractError("release metadata hash mismatch")
    rm = load_json(rm_path)
    if rm.get("sha") != "dcec0d2c7fb2e8902b54f5b0245e847667937ea4":
        raise FullContractError("release metadata revision mismatch")
    siblings = rm.get("siblings")
    if not isinstance(siblings, list) or not siblings:
        raise FullContractError("release metadata siblings missing")
    train_set = set(train)
    for row in siblings:
        if not isinstance(row, dict) or not isinstance(row.get("rfilename"), str):
            raise FullContractError("release metadata sibling malformed")
        name = row["rfilename"]
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise FullContractError("unsafe release metadata filename")
        m = re.search(r"(sub[^-]+-scan\d+)", name)
        if m is not None and m.group(1) not in train_set:
            raise FullContractError("release metadata contains non-training scan")

    allow_info = pre["role_allowlist"]
    allow_path = _safe_private_file(allow_info["path"], "full role allowlist")
    if sha256_file(allow_path) != allow_info["sha256"]:
        raise FullContractError("full role allowlist hash mismatch")
    allow = load_json(allow_path)
    if allow.get("schema") != "p6b1-full-training-scan-allowlist-private-v1" or allow.get("role") != "training-only":
        raise FullContractError("full allowlist schema/role invalid")
    if allow.get("development_access") is not False or allow.get("locked_test_access") is not False:
        raise FullContractError("full allowlist access flags invalid")
    allow_scans = [str(x) for x in allow.get("scan_ids", [])]
    if len(allow_scans) != 15 or len(set(allow_scans)) != 15 or set(allow_scans) != train_set:
        raise FullContractError("full allowlist must equal all 15 training-role scans")
    if set(allow_scans) & forbidden:
        raise FullContractError("full allowlist intersects closed/exposed roles")

    scan_rows = pre.get("scan_bindings")
    if not isinstance(scan_rows, list) or len(scan_rows) != 15:
        raise FullContractError("full scan bindings must have 15 rows")
    by_real_scan = {str(r["scan_id"]): r for r in scan_rows}
    if set(by_real_scan) != train_set or len({r["alias"] for r in scan_rows}) != 15:
        raise FullContractError("full scan bindings do not cover exact training scans")
    sorted_train = sorted(train)
    for idx, sid in enumerate(sorted_train, 1):
        r = by_real_scan[sid]
        if r["alias"] != f"scan_{idx:03d}":
            raise FullContractError("scan alias must be deterministic sorted alias")
        if not _allowed_scan_name(sid):
            raise FullContractError("malformed scan identity")
        pid = sid.split("-scan")[0]
        if str(r.get("participant_id")) != pid:
            raise FullContractError("scan binding participant identity mismatch")
    part_rows = pre.get("participant_aliases")
    if not isinstance(part_rows, list) or len(part_rows) != 12:
        raise FullContractError("participant alias mapping must have 12 rows")
    people_sorted = sorted({s.split("-scan")[0] for s in train})
    p_alias_by_id = {str(r["participant_id"]): str(r["alias"]) for r in part_rows}
    if set(p_alias_by_id) != set(people_sorted) or len(set(p_alias_by_id.values())) != 12:
        raise FullContractError("participant alias mapping invalid")
    for idx, pid in enumerate(people_sorted):
        if p_alias_by_id[pid] != f"participant_{idx:03d}":
            raise FullContractError("participant alias must be deterministic sorted alias")
    for r in scan_rows:
        if str(r.get("participant_alias")) != p_alias_by_id[str(r["participant_id"])]:
            raise FullContractError("scan binding participant alias mismatch")
    scan_alias_to_id = {r["alias"]: str(r["scan_id"]) for r in scan_rows}
    id_to_scan_alias = {v: k for k, v in scan_alias_to_id.items()}
    scan_alias_to_participant_alias = {r["alias"]: p_alias_by_id[str(r["participant_id"])] for r in scan_rows}
    scan_alias_to_participant_id = {r["alias"]: str(r["participant_id"]) for r in scan_rows}
    participant_alias_to_scans = {p_alias_by_id[p]: sorted(a for a, sid in scan_alias_to_id.items() if sid.split("-scan")[0] == p) for p in people_sorted}
    participant_alias_to_id = {v: k for k, v in p_alias_by_id.items()}

    target_ids = [str(x) for x in pre.get("target_scan_ids", [])]
    if sorted(target_ids) != sorted_train or len(target_ids) != len(set(target_ids)):
        raise FullContractError("full target scan scope must equal all training-role scans")
    if set(target_ids) & forbidden or not set(target_ids) <= train_set:
        raise FullContractError("target scan scope includes non-training/closed/exposed scan")

    folds_by_universe: dict[str, Any] = {}
    slot_by_universe: dict[str, Any] = {}
    for u in range(4):
        fit_scans_u, held_scans_u = folds[u]
        fit_p_alias = sorted({p_alias_by_id[s.split("-scan")[0]] for s in fit_scans_u})
        held_p_alias = sorted({p_alias_by_id[s.split("-scan")[0]] for s in held_scans_u})
        held_scan_aliases = sorted(id_to_scan_alias[s] for s in held_scans_u)
        fit_scan_aliases = sorted(id_to_scan_alias[s] for s in fit_scans_u)
        folds_by_universe[str(u)] = {
            "universe": u,
            "held_participants": held_p_alias,
            "held_scans": held_scan_aliases,
            "fit_participants": fit_p_alias,
            "fit_scans": fit_scan_aliases,
        }
        # Slot rank = rank in sorted outer-fit participant alias list; each allocation
        # uses the lexicographically first authorized training scan per participant.
        slots = []
        for slot, pa in enumerate(fit_p_alias):
            pa_id = participant_alias_to_id[pa]
            first_real = sorted(s for s in train if s.split("-scan")[0] == pa_id)[0]
            first_alias = id_to_scan_alias[first_real]
            if participant_alias_to_scans[pa][0] != first_alias:
                raise FullContractError("participant first training scan alias mismatch")
            slots.append({"slot": int(slot), "participant_alias": pa, "fit_scan_alias": first_alias})
        if len(slots) != 9:
            raise FullContractError("slot mapping must have 9 outer-fit slots")
        slot_by_universe[str(u)] = slots

    hist = pre.get("historical_parity_caches")
    expected_aliases = {r["alias"] for r in scan_rows}
    if not isinstance(hist, dict) or set(hist) != expected_aliases:
        raise FullContractError("historical parity cache bindings must cover all scan aliases")
    expected_hist_shapes = {"C1_bridge26": (567, 26, 4, 5), "C2_bridge26": (567, 1404), "F1_bridge26": (567, 800), "F2_bridge26": (567, 800)}
    for alias in expected_aliases:
        row = hist[alias]
        if set(row) != set(expected_hist_shapes):
            raise FullContractError("historical parity cache variants invalid")
        for var, info in row.items():
            path = _safe_private_file(info["path"], f"historical cache {alias}/{var}")
            if sha256_file(path) != info["sha256"]:
                raise FullContractError(f"historical cache hash mismatch {alias}/{var}")
            if not isinstance(info.get("key"), str) or not info["key"]:
                raise FullContractError("historical cache key missing")
    mpaths = pre.get("model_paths", {})
    for fam in ("F1", "F2", "M1", "M2"):
        if fam not in mpaths or not isinstance(mpaths[fam], dict):
            raise FullContractError("model path binding missing")
        for k, v in mpaths[fam].items():
            if not Path(v).is_dir() and not Path(v).is_file():
                raise FullContractError(f"model path missing {fam}/{k}")
    return {
        "split": split, "training_manifest": tm, "release_metadata": rm,
        "allowlist_scans": allow_scans, "train_scans": train, "scan_bindings": scan_rows,
        "participant_aliases": part_rows, "scan_alias_to_id": scan_alias_to_id,
        "id_to_scan_alias": id_to_scan_alias, "id_to_participant_alias": p_alias_by_id,
        "participant_alias_to_id": participant_alias_to_id,
        "participant_alias_to_scans": participant_alias_to_scans,
        "scan_alias_to_participant_alias": scan_alias_to_participant_alias,
        "scan_alias_to_participant_id": scan_alias_to_participant_id,
        "folds_by_universe": folds_by_universe, "slot_by_universe": slot_by_universe,
        "historical_parity_caches": hist, "model_paths": mpaths,
        "all_scan_aliases": sorted(expected_aliases),
        "target_scan_ids": sorted(target_ids),
    }


def validate_full_feature_caches(private_root: Path, predecl: Mapping[str, Any], rb: Mapping[str, Any]) -> dict[str, Any]:
    """Validate complete 15-scan full feature caches and metadata; return summary."""
    feat_root = Path(private_root) / "full" / "features"
    aliases = rb["all_scan_aliases"]
    if len(aliases) != 15:
        raise FullContractError("full feature cache validation requires all 15 training-scan aliases")
    summary: dict[str, Any] = {"scan_count": 0, "variants": {}, "files": [], "total_bytes": 0, "job_sets": {}}
    seen_variants: set[str] = set()
    for alias in aliases:
        d = feat_root / alias
        if not d.is_dir() or d.is_symlink():
            raise FullContractError(f"full feature directory missing/symlinked for {alias}")
        npz_files = sorted(p for p in d.glob("*.npz"))
        meta_files = sorted(p for p in d.glob("*.meta.json"))
        if len(npz_files) != 4 or len(meta_files) != 4:
            raise FullContractError(f"full feature partial files/metadata must have 4 jobs for {alias}")
        merged: dict[str, tuple[int, ...]] = {}
        jobs_seen: set[str] = set()
        for p in npz_files:
            if p.is_symlink():
                raise FullContractError("full feature cache symlink rejected")
            meta_path = p.with_suffix(".meta.json")
            if not meta_path.is_file() or meta_path.is_symlink():
                raise FullContractError("full feature metadata missing/symlinked")
            m = load_json(meta_path)
            if m.get("schema") != "p6b1-full-feature-partial-v1" or m.get("alias") != alias or m.get("job") not in {"conventional", "f1f2", "m1", "m2"}:
                raise FullContractError("full feature metadata schema/alias/job invalid")
            if m.get("sha256") != sha256_file(p) or int(m.get("bytes", -1)) != p.stat().st_size:
                raise FullContractError("full feature metadata/hash mismatch")
            if m.get("target_source_opened") is not False:
                raise FullContractError("full extraction target-free flag invalid")
            if jobs_seen & {m["job"]}:
                raise FullContractError("duplicate full extraction job metadata")
            jobs_seen.add(m["job"])
            with np.load(p, allow_pickle=False) as z:
                if "support_frames" not in z.files or not np.array_equal(z["support_frames"], np.arange(SUPPORT_START, SUPPORT_STOP + 1, dtype=np.int64)):
                    raise FullContractError("full feature support_frames invalid")
                keys = sorted(k for k in z.files if k != "support_frames")
                if keys != sorted(m.get("variant_keys", [])):
                    raise FullContractError("full feature metadata variant_keys mismatch")
                for k in keys:
                    if k not in ALL_VARIANTS:
                        raise FullContractError(f"unknown full feature variant {k}")
                    if k in merged or k in seen_variants:
                        # variants may repeat across aliases (same variant for different scans) but not within alias
                        if k in merged:
                            raise FullContractError(f"duplicate variant {k} within alias {alias}")
                    a = np.asarray(z[k])
                    dim = ALL_VARIANTS[k][2]
                    if a.shape != (SUPPORT_COUNT, dim) or a.dtype != np.float32 or not np.isfinite(a).all():
                        raise FullContractError(f"full feature contract invalid {alias}/{k}")
                    merged[k] = (SUPPORT_COUNT, dim)
                    if k not in seen_variants:
                        seen_variants.add(k)
            summary["files"].append({"alias": alias, "job": m["job"], "bytes": p.stat().st_size, "sha256": m["sha256"]})
            summary["total_bytes"] += int(p.stat().st_size)
        if jobs_seen != {"conventional", "f1f2", "m1", "m2"}:
            raise FullContractError(f"incomplete full extraction job set for {alias}")
        if set(merged) != set(ALL_VARIANTS):
            raise FullContractError(f"incomplete full feature variants for {alias}: {sorted(set(ALL_VARIANTS)-set(merged))}")
        summary["job_sets"][alias] = sorted(jobs_seen)
        summary["scan_count"] += 1
    if seen_variants != set(ALL_VARIANTS):
        raise FullContractError("full variant coverage incomplete across caches")
    summary["variants"] = {k: {"shape": [SUPPORT_COUNT, v[2]], "dtype": "float32"} for k, v in sorted(ALL_VARIANTS.items())}
    summary["variant_count"] = len(ALL_VARIANTS)
    return summary


def load_full_feature_arrays(private_root: Path, predecl: Mapping[str, Any], rb: Mapping[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    """Validate and load complete full feature cache into memory (all 15 aliases x all variants)."""
    validate_full_feature_caches(private_root, predecl, rb)
    feat_root = Path(private_root) / "full" / "features"
    out: dict[str, dict[str, np.ndarray]] = {}
    for alias in rb["all_scan_aliases"]:
        merged: dict[str, np.ndarray] = {}
        for p in sorted((feat_root / alias).glob("*.npz")):
            if p.is_symlink():
                raise FullContractError("feature cache symlink rejected")
            with np.load(p, allow_pickle=False) as z:
                for k in z.files:
                    if k == "support_frames":
                        continue
                    if k in merged or k not in ALL_VARIANTS:
                        raise FullContractError(f"duplicate/unknown variant {k}")
                    arr = np.asarray(z[k])
                    if arr.shape != (SUPPORT_COUNT, ALL_VARIANTS[k][2]) or arr.dtype != np.float32 or not np.isfinite(arr).all():
                        raise FullContractError(f"feature array contract invalid {alias}/{k}")
                    merged[k] = arr
        if set(merged) != set(ALL_VARIANTS):
            raise FullContractError(f"incomplete feature variants {alias}")
        out[alias] = merged
    return out


def measure_private_storage(root: Path) -> dict[str, Any]:
    total = 0; files = 0
    for p in Path(root).rglob("*"):
        if p.is_file() and not p.is_symlink():
            files += 1; total += p.stat().st_size
    return {"apparent_bytes": int(total), "file_count": int(files)}


def load_resource_baseline_private(private_root: Path) -> dict[str, Any]:
    path = Path(private_root) / "resource_baseline_private.json"
    if path.is_file() and not path.is_symlink():
        return load_json(path)
    return {"smoke_baseline_recorded": False, "cumulative_reported_cpu_core_hours": 0.0, "cumulative_reported_gpu_hours": 0.0, "private_storage_bytes_at_smoke": 0}


def load_resource_events_private(path: Path) -> dict[str, Any]:
    if path.is_file() and not path.is_symlink():
        return load_json(path)
    return {"schema": "p6b1-full-resource-events-private-v1", "events": [],
            "full_only_cpu_core_hours": 0.0, "full_only_gpu_hours": 0.0}


def append_full_resource_event(private_root: Path, event: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(private_root)
    path = root / "receipts" / "resource_events_full.json"
    payload = load_resource_events_private(path)
    events = list(payload.get("events", []))
    events.append(dict(event))
    base = load_resource_baseline_private(root)
    full_cpu = float(sum(float(e.get("allocated_cpu_core_hours", 0.0)) for e in events))
    full_gpu = float(sum(float(e.get("allocated_gpu_hours", 0.0)) for e in events))
    payload = {
        "schema": "p6b1-full-resource-events-private-v1",
        "events": events,
        "full_only_cpu_core_hours": full_cpu,
        "full_only_gpu_hours": full_gpu,
        "smoke_baseline_cpu_core_hours": float(base.get("cumulative_reported_cpu_core_hours", 0.0)),
        "smoke_baseline_gpu_hours": float(base.get("cumulative_reported_gpu_hours", 0.0)),
        "cumulative_reported_cpu_core_hours": float(base.get("cumulative_reported_cpu_core_hours", 0.0)) + full_cpu,
        "cumulative_reported_gpu_hours": float(base.get("cumulative_reported_gpu_hours", 0.0)) + full_gpu,
        "storage_current_full_root": measure_private_storage(root),
        "cumulative_cpu_core_hours_within_cap_24": (float(base.get("cumulative_reported_cpu_core_hours", 0.0)) + full_cpu) <= 24.0,
        "cumulative_gpu_hours_within_cap_6": (float(base.get("cumulative_reported_gpu_hours", 0.0)) + full_gpu) <= 6.0,
    }
    write_json(path, payload, private=True)
    return payload

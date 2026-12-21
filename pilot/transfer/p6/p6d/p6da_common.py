"""Shared P6-D-A configuration, role/reuse guards, loaders, shard store and resource helpers."""
from __future__ import annotations

import datetime
import fcntl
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
P6B1_DIR = WORKTREE / "pilot/transfer/p6/p6b1"
P6C_DIR = WORKTREE / "pilot/transfer/p6/p6c"
P6A1_DIR = WORKTREE / "pilot/transfer/p6/p6a1"
P6B0_DIR = WORKTREE / "pilot/transfer/p6/p6b0"
P6BOA_DIR = WORKTREE / "pilot/transfer/p6/p6b0-amendment"
for _d in (str(HERE), str(P6B1_DIR), str(P6C_DIR), str(P6A1_DIR)):
    if _d not in __import__("sys").path:
        __import__("sys").path.insert(0, _d)

P6DA_CONFIG_PATH = HERE / "P6DA_FROZEN_CONFIG.json"
P6DA_PREACCESS_FREEZE_PATH = HERE / "P6DA_PREACCESS_FREEZE.json"
P6DA_CONFIG_SHA256 = "ffae21913da637da48822d0f45faf3dc9c1819b22f17b94f7e6f492c9247706b"
MANIFEST_PATH = P6B0_DIR / "P6B0_ALLOCATION_MANIFEST.json"
MANIFEST_SHA256 = "692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b"
IMMUTABLE_SPLIT_SHA256 = "be6d8f1f6a51ea6dc1b5c65ec081ddd1750fc490f9a73b78c086ed24efe9f359"
TRAINING_RELEASE_METADATA_SHA256 = "9adac3fa04bc14e3005e3f4eb7945ace6e0cd728028ef55eabe962e31fdd781c"
ROI_ORDER_SHA256 = "4dfb892b76d3564ae72f39788dfc2d59d0952a3336ffc0089c94cd51664ea443"
SUPPORT_START, SUPPORT_STOP, SUPPORT_COUNT = 33, 533, 501
PRIMARY_VARIANTS = ("C1_ordered", "C2_ordered", "F1_ordered", "F2_ordered", "M1_ordered", "M2_native")
PRIMARY_DIMS = {"C1_ordered": 380, "C2_ordered": 1140, "F1_ordered": 800, "F2_ordered": 800, "M1_ordered": 1536, "M2_native": 256}
PRIMARY_FAMILY = {"C1_ordered": "C1", "C2_ordered": "C2", "F1_ordered": "F1", "F2_ordered": "F2", "M1_ordered": "M1", "M2_native": "M2"}
RANDOM_IDS = tuple(f"{a}_random_seed{s}" for a in ("F1", "F2") for s in (11, 23, 47, 89, 137))
ALL_REPS = PRIMARY_VARIANTS + RANDOM_IDS
BUDGETS = (1440, 720)
NS = (3, 9)
ARMS = ("A", "C")
REP_DIMS = {**PRIMARY_DIMS, **{r: 800 for r in RANDOM_IDS}}
P6_B1_TASKS = PRIMARY_VARIANTS
P6_B1_FEATURE_JOBS_PER_FAMILY = {"C1_ordered": "conventional", "C2_ordered": "conventional", "F1_ordered": "f1f2", "F2_ordered": "f1f2", "M1_ordered": "m1", "M2_native": "m2"}
CAPS = {"cpu_core_hours": 24.0, "gpu_hours_a6000": 3.0, "max_concurrent_a6000_gpus": 1,
        "gpu_job_walltime_minutes": 30, "peak_new_p6d_private_storage_bytes": 20000000000,
        "new_payload_checkpoint_source_dependency_download_bytes": 0, "new_checkpoints": 0,
        "neural_training_or_finetuning": False, "shared_environment_modifications": 0, "acmmm_modification": False}
PUBLIC_PATTERNS = ("/" + "panfs/", "." + "work" + "/runs", r"\b(?:sub|Sub)-\d+\b",
                   r"\b(?:sub|Sub)\d+(?:-scan\d+)?\b", "private" + "_allowlist", "private" + "_frozen", "BEGIN " + "PRIVATE KEY")


class P6DAError(RuntimeError):
    pass


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_bytes(data: bytes) -> str:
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
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.chmod(tmp, 0o600 if private else 0o644); os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def assert_public_safe_text(text: str) -> None:
    for pat in PUBLIC_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            raise P6DAError(f"public-safety pattern matched: {pat[:18]}")


def verify_p6da_config() -> dict[str, Any]:
    if not P6DA_CONFIG_PATH.is_file() or P6DA_CONFIG_PATH.is_symlink() or sha256_file(P6DA_CONFIG_PATH) != P6DA_CONFIG_SHA256:
        raise P6DAError("P6-D-A config missing/symlinked/hash mismatch")
    cfg = load_json(P6DA_CONFIG_PATH)
    if cfg.get("schema") != "p6da-frozen-config-v1" or cfg.get("stage") != "P6-D-A":
        raise P6DAError("P6-D-A config schema/stage invalid")
    if cfg.get("status") != "P6DA_AUTHORIZED_EXECUTION_FROZEN_STOP_AFTER_P6D_P7_NOT_AUTHORIZED":
        raise P6DAError("P6-D-A config status invalid")
    auth = cfg.get("authorization", {})
    if auth.get("p7_authorized") is not False or auth.get("all_failed_attempts_and_verification_counted") is not True:
        raise P6DAError("P6-D-A authorization flags invalid")
    caps = auth.get("cumulative_caps", {})
    for k, v in CAPS.items():
        if caps.get(k) != v:
            raise P6DAError(f"P6-D-A cap mismatch {k}")
    # verify all public artifact bindings by known relative paths
    b = cfg.get("bindings", {})
    path_by_key = {
        "p6d_task0_frozen_config_sha256": "pilot/transfer/p6/p6d/P6D_FROZEN_CONFIG.json",
        "p6d_task0_feasibility_receipt_sha256": "pilot/transfer/p6/p6d/P6D_FEASIBILITY_RECEIPT.json",
        "p6d_task0_feasibility_blocker_report_sha256": "pilot/transfer/p6/p6d/P6D_FEASIBILITY_BLOCKER_REPORT.md",
        "p6d_task0_resource_ledger_sha256": "pilot/transfer/p6/p6d/P6D_FULL_RESOURCE_LEDGER.md",
        "p6d_task0_source_audit_sha256": "pilot/transfer/p6/p6d/P6D_SOURCE_IMPLEMENTATION_AUDIT.md",
        "p6d_task0_status_receipt_sha256": "pilot/transfer/p6/p6d/P6D_TASK0_STATUS_RECEIPT.json",
        "p6b0a_frozen_config_sha256": "pilot/transfer/p6/p6b0-amendment/P6B0A_FROZEN_CONFIG.json",
        "p6b0a_mechanistic_plan_sha256": "pilot/transfer/p6/p6b0-amendment/P6B0A_MECHANISTIC_ANALYSIS_PLAN.md",
        "p6b0a_resource_ledger_sha256": "pilot/transfer/p6/p6b0-amendment/P6B0A_RESOURCE_LEDGER.json",
        "p6b0_allocation_manifest_sha256": "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json",
        "p6a1_qualification_config_sha256": "pilot/transfer/p6/p6a1/P6A1_QUALIFICATION_CONFIG.json",
        "p6b1_full_config_sha256": "pilot/transfer/p6/p6b1/P6B1_FULL_CONFIG.json",
        "p6b1_full_preaccess_freeze_sha256": "pilot/transfer/p6/p6b1/P6B1_FULL_PREACCESS_FREEZE.json",
        "p6b1_final_execution_receipt_sha256": "pilot/transfer/p6/p6b1/P6B1_FULL_EXECUTION_RECEIPT.json",
        "p6b1_scientific_results_sha256": "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json",
        "p6c_frozen_config_sha256": "pilot/transfer/p6/p6c/P6C_FROZEN_CONFIG.json",
        "p6c_preaccess_freeze_sha256": "pilot/transfer/p6/p6c/P6C_PREACCESS_FREEZE.json",
        "p6c_final_execution_receipt_sha256": "pilot/transfer/p6/p6c/P6C_FINAL_EXECUTION_RECEIPT.json",
        "p6c_scientific_results_sha256": "pilot/transfer/p6/p6c/P6C_SCIENTIFIC_RESULTS.json",
    }
    for k, rel in path_by_key.items():
        p = WORKTREE / rel
        if not p.is_file() or p.is_symlink() or sha256_file(p) != b.get(k):
            raise P6DAError(f"P6-D-A bound public prerequisite mismatch: {k}")
    if sha256_file(MANIFEST_PATH) != MANIFEST_SHA256:
        raise P6DAError("P6-D-A manifest mismatch")
    return cfg


def verify_p6da_preaccess_freeze() -> dict[str, Any]:
    p = P6DA_PREACCESS_FREEZE_PATH
    if not p.is_file() or p.is_symlink():
        raise P6DAError("P6-D-A pre-access freeze missing/symlinked")
    fr = load_json(p)
    if fr.get("schema") != "p6da-preaccess-freeze-v1" or fr.get("stage") != "P6-D-A":
        raise P6DAError("P6-D-A pre-access freeze schema/stage invalid")
    if fr.get("status") != "P6DA_AUTHORIZED_EXECUTION_FROZEN_STOP_AFTER_P6D_P7_NOT_AUTHORIZED":
        raise P6DAError("P6-D-A pre-access freeze status invalid")
    pb = fr.get("public_bindings", {})
    if pb.get("p6da_frozen_config_sha256") != P6DA_CONFIG_SHA256 or pb.get("unchanged_allocation_manifest_sha256") != MANIFEST_SHA256:
        raise P6DAError("P6-D-A pre-access freeze public bindings invalid")
    caps = fr.get("resource_authorization", {})
    for k, v in CAPS.items():
        if caps.get(k) != v:
            raise P6DAError(f"P6-D-A freeze cap mismatch {k}")
    code = fr.get("public_code_hashes")
    if not isinstance(code, dict) or not code:
        raise P6DAError("P6-D-A freeze code hashes missing")
    for rel, info in code.items():
        if not isinstance(rel, str) or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise P6DAError("unsafe code path in P6-D-A freeze")
        fp = WORKTREE / rel
        if not fp.is_file() or fp.is_symlink() or sha256_file(fp) != info.get("sha256") or int(info.get("bytes", -1)) != fp.stat().st_size:
            raise P6DAError(f"P6-D-A code changed after freeze: {rel}")
    for rel, info in fr.get("public_file_bindings", {}).items():
        if not isinstance(rel, str) or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise P6DAError("unsafe file path in P6-D-A freeze")
        fp = WORKTREE / rel
        if not fp.is_file() or fp.is_symlink() or sha256_file(fp) != info.get("sha256") or int(info.get("bytes", -1)) != fp.stat().st_size:
            raise P6DAError(f"P6-D-A public file changed after freeze: {rel}")
    return fr


def private_root_from_env() -> Path:
    val = os.environ.get("P6DA_PRIVATE_ROOT") or os.environ.get("P6D_PRIVATE_ROOT")
    if not val:
        raise P6DAError("P6DA_PRIVATE_ROOT required")
    root = Path(val)
    if root.exists() and root.is_symlink():
        raise P6DAError("P6-D private root must not be symlinked")
    if not root.is_dir():
        raise P6DAError("P6-D private root unavailable")
    return root.resolve()


def load_p6da_predeclaration(root: Path | None = None) -> dict[str, Any]:
    root = private_root_from_env() if root is None else Path(root).resolve()
    p = root / "p6da_predeclaration.json"
    if not p.is_file() or p.is_symlink():
        raise P6DAError("P6-D-A private predeclaration missing/symlinked")
    pre = load_json(p)
    if pre.get("schema") != "p6da-private-predeclaration-v1" or pre.get("stage") != "P6-D-A" or pre.get("phase") != "FULL_EXECUTION" or pre.get("role") != "training-only":
        raise P6DAError("P6-D-A predeclaration schema/stage/role invalid")
    if pre.get("access_flags", {}).get("development") is not False or pre.get("access_flags", {}).get("locked_test") is not False:
        raise P6DAError("P6-D-A predeclaration access flags invalid")
    if pre.get("p6da_frozen_config_sha256") != P6DA_CONFIG_SHA256 or pre.get("allocation_manifest_sha256") != MANIFEST_SHA256:
        raise P6DAError("P6-D-A predeclaration frozen binding mismatch")
    return pre


def _safe_file(path_value: str | Path, label: str) -> Path:
    p = Path(path_value)
    if p.is_symlink() or not p.is_file():
        raise P6DAError(f"{label} missing/symlinked")
    return p.resolve(strict=True)


def verify_p6da_role_binding(pre: Mapping[str, Any], *, verify_reuse_hashes: bool = False) -> dict[str, Any]:
    if pre.get("stage") != "P6-D-A" or pre.get("role") != "training-only":
        raise P6DAError("P6-D-A role binding stage/role invalid")
    if pre.get("access_flags", {}).get("development") is not False or pre.get("access_flags", {}).get("locked_test") is not False:
        raise P6DAError("P6-D-A access flags invalid")
    sp = _safe_file(pre["immutable_split"]["path"], "immutable split")
    if sha256_file(sp) != IMMUTABLE_SPLIT_SHA256 or pre["immutable_split"]["sha256"] != IMMUTABLE_SPLIT_SHA256:
        raise P6DAError("immutable split hash mismatch")
    split = load_json(sp)
    train = list(split["train"]); forbidden = set(split["dev"]) | set(split["test"])
    if len(train) != 15 or len(set(train)) != 15 or len({s.split("-scan")[0] for s in train}) != 12:
        raise P6DAError("training split counts invalid")
    if set(train) & forbidden:
        raise P6DAError("training split intersects closed/exposed roles")
    tmp = _safe_file(pre["training_manifest"]["path"], "training manifest")
    if sha256_file(tmp) != pre["training_manifest"]["sha256"]:
        raise P6DAError("training manifest hash mismatch")
    tm = load_json(tmp)
    if tm.get("role") != "training-only" or tm.get("participant_count") != 12 or tm.get("scan_count") != 15 or set(tm.get("records", {})) != set(train):
        raise P6DAError("training manifest counts/role invalid")
    roi_names = tm.get("roi_order")
    if not isinstance(roi_names, list) or len(roi_names) != 64 or len(set(map(str, roi_names))) != 64:
        raise P6DAError("training manifest ROI order invalid")
    roi_ascii = sha_bytes(json.dumps(roi_names, separators=(",", ":")).encode("utf-8"))
    roi_utf8 = sha_bytes(json.dumps(roi_names, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    if tm.get("roi_order_sha256") != roi_ascii or roi_utf8 != ROI_ORDER_SHA256:
        raise P6DAError("training manifest ROI digest mismatch")
    folds = tm.get("folds")
    if not isinstance(folds, list) or len(folds) != 4:
        raise P6DAError("training manifest folds invalid")
    all_held = []
    for fold in folds:
        if not isinstance(fold, list) or len(fold) != 2:
            raise P6DAError("fold entry invalid")
        fit_scans, held_scans = fold
        if set(fit_scans) & set(held_scans) or set(fit_scans) | set(held_scans) != set(train):
            raise P6DAError("fold partition invalid")
        fit_people = {s.split("-scan")[0] for s in fit_scans}; held_people = {s.split("-scan")[0] for s in held_scans}
        if len(fit_people) != 9 or len(held_people) != 3 or fit_people & held_people:
            raise P6DAError("fold participant counts invalid")
        if set(held_scans) != {s for s in train if s.split("-scan")[0] in held_people} or set(fit_scans) != {s for s in train if s.split("-scan")[0] in fit_people}:
            raise P6DAError("fold scan sets invalid")
        all_held.extend(sorted(held_people))
    if len(all_held) != 12 or len(set(all_held)) != 12 or set(all_held) != {s.split("-scan")[0] for s in train}:
        raise P6DAError("outer held participants must cover all 12 participants exactly once")
    rmp = _safe_file(pre["release_metadata"]["path"], "release metadata")
    if sha256_file(rmp) != TRAINING_RELEASE_METADATA_SHA256 or pre["release_metadata"]["sha256"] != TRAINING_RELEASE_METADATA_SHA256:
        raise P6DAError("release metadata hash mismatch")
    rm = load_json(rmp)
    if rm.get("sha") != "dcec0d2c7fb2e8902b54f5b0245e847667937ea4":
        raise P6DAError("release metadata revision mismatch")
    train_set = set(train)
    for row in rm.get("siblings", []):
        if not isinstance(row, dict) or not isinstance(row.get("rfilename"), str):
            raise P6DAError("release metadata sibling malformed")
        name = row["rfilename"]
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise P6DAError("unsafe release metadata filename")
        m = re.search(r"(sub[^-]+-scan\d+)", name)
        if m is not None and m.group(1) not in train_set:
            raise P6DAError("release metadata contains non-training scan")
    allow_p = _safe_file(pre["role_allowlist"]["path"], "role allowlist")
    if sha256_file(allow_p) != pre["role_allowlist"]["sha256"]:
        raise P6DAError("role allowlist hash mismatch")
    allow = load_json(allow_p)
    if allow.get("schema") != "p6da-training-scan-allowlist-private-v1" or allow.get("role") != "training-only":
        raise P6DAError("role allowlist schema/role invalid")
    if allow.get("development_access") is not False or allow.get("locked_test_access") is not False:
        raise P6DAError("role allowlist access flags invalid")
    allow_scans = [str(x) for x in allow.get("scan_ids", [])]
    if len(allow_scans) != 15 or len(set(allow_scans)) != 15 or set(allow_scans) != train_set or set(allow_scans) & forbidden:
        raise P6DAError("role allowlist coverage invalid")
    scan_rows = pre.get("scan_bindings")
    if not isinstance(scan_rows, list) or len(scan_rows) != 15:
        raise P6DAError("scan bindings invalid")
    by_real = {str(r["scan_id"]): r for r in scan_rows}
    if set(by_real) != train_set or len({r["alias"] for r in scan_rows}) != 15:
        raise P6DAError("scan bindings coverage invalid")
    sorted_train = sorted(train)
    for idx, sid in enumerate(sorted_train, 1):
        r = by_real[sid]
        if r["alias"] != f"scan_{idx:03d}" or not re.fullmatch(r"sub[^-]+-scan\d+", str(sid)):
            raise P6DAError("scan alias mapping invalid")
        if str(r.get("participant_id")) != sid.split("-scan")[0]:
            raise P6DAError("scan binding participant mismatch")
    part_rows = pre.get("participant_aliases")
    people_sorted = sorted({s.split("-scan")[0] for s in train})
    p_alias_by_id = {pid: f"participant_{idx:03d}" for idx, pid in enumerate(people_sorted)}
    if not isinstance(part_rows, list) or len(part_rows) != 12:
        raise P6DAError("participant aliases invalid")
    p_rows_by_id = {str(r["participant_id"]): str(r["alias"]) for r in part_rows}
    if p_rows_by_id != p_alias_by_id:
        raise P6DAError("participant alias deterministic mapping mismatch")
    for r in scan_rows:
        if str(r.get("participant_alias")) != p_alias_by_id[str(r["participant_id"])]:
            raise P6DAError("scan binding participant alias mismatch")
    target_ids = [str(x) for x in pre.get("target_scan_ids", [])]
    if target_ids != sorted_train or len(set(target_ids)) != 15 or set(target_ids) & forbidden or not set(target_ids) <= train_set:
        raise P6DAError("target scan scope invalid")
    scan_alias_to_id = {r["alias"]: str(r["scan_id"]) for r in scan_rows}
    id_to_scan_alias = {v: k for k, v in scan_alias_to_id.items()}
    scan_alias_to_participant_alias = {r["alias"]: p_alias_by_id[str(r["participant_id"])] for r in scan_rows}
    participant_alias_to_scans = {p_alias_by_id[p]: sorted(a for a, sid in scan_alias_to_id.items() if sid.split("-scan")[0] == p) for p in people_sorted}
    participant_alias_to_id = {v: k for k, v in p_alias_by_id.items()}
    folds_by_u = {}; slots_by_u = {}
    for u in range(4):
        fit_scans_u, held_scans_u = folds[u]
        fit_p = sorted({p_alias_by_id[s.split("-scan")[0]] for s in fit_scans_u})
        held_p = sorted({p_alias_by_id[s.split("-scan")[0]] for s in held_scans_u})
        folds_by_u[str(u)] = {"universe": u, "held_participants": held_p,
                              "held_scans": sorted(id_to_scan_alias[s] for s in held_scans_u),
                              "fit_participants": fit_p,
                              "fit_scans": sorted(id_to_scan_alias[s] for s in fit_scans_u)}
        slots = []
        for slot, pa in enumerate(fit_p):
            pa_id = participant_alias_to_id[pa]
            first_real = sorted(s for s in train if s.split("-scan")[0] == pa_id)[0]
            slots.append({"slot": int(slot), "participant_alias": pa, "fit_scan_alias": id_to_scan_alias[first_real]})
        slots_by_u[str(u)] = slots
    mps = pre.get("model_paths", {})
    if not {"F1", "F2", "M1", "M2"} <= set(mps):
        raise P6DAError("model path binding incomplete")
    for fam, d in mps.items():
        for k, v in d.items():
            if not Path(v).exists():
                raise P6DAError(f"model path missing {fam}/{k}")
    reuse = pre.get("pretrained_reuse", {})
    reuse_errors = []
    if verify_reuse_hashes:
        for role, info in reuse.get("files", {}).items():
            p = Path(info.get("path", ""))
            if not p.is_file() or p.is_symlink() or sha256_file(p) != info.get("sha256"):
                reuse_errors.append(f"reuse file mismatch {role}")
        for role, info in reuse.get("files", {}).items():
            if not Path(info.get("path", "")).is_file():
                reuse_errors.append(f"reuse file missing {role}")
        if reuse_errors:
            raise P6DAError("P6-D-A reuse binding failure: " + "; ".join(reuse_errors[:8]))
    return {"split": split, "training_manifest": tm, "release_metadata": rm, "allowlist_scans": allow_scans,
            "expected_p6c_encoder_fingerprints": dict(pre.get("expected_p6c_encoder_fingerprints", {})),
            "train_scans": train, "scan_bindings": scan_rows, "participant_aliases": part_rows,
            "scan_alias_to_id": scan_alias_to_id, "id_to_scan_alias": id_to_scan_alias,
            "scan_alias_to_participant_alias": scan_alias_to_participant_alias,
            "participant_alias_to_scans": participant_alias_to_scans,
            "participant_alias_to_id": participant_alias_to_id,
            "folds_by_universe": folds_by_u, "slot_by_universe": slots_by_u,
            "all_scan_aliases": sorted(scan_alias_to_id), "target_scan_ids": sorted(target_ids),
            "model_paths": mps, "reuse": reuse}


def verify_reuse_file(pre: Mapping[str, Any], role: str) -> Path:
    info = pre["pretrained_reuse"]["files"].get(role)
    if not isinstance(info, dict):
        raise P6DAError(f"reuse role missing: {role}")
    p = Path(info["path"])
    if not p.is_file() or p.is_symlink() or sha256_file(p) != info["sha256"]:
        raise P6DAError(f"reuse hash mismatch role={role}")
    return p


def p6b1_primary_features_root(pre: Mapping[str, Any]) -> Path:
    return Path(pre["pretrained_reuse"]["p6b1_feature_root"])


def p6c_features_root(pre: Mapping[str, Any]) -> Path:
    return Path(pre["pretrained_reuse"]["p6c_feature_root"])


def load_p6b1_primary_features(pre: Mapping[str, Any], rb: Mapping[str, Any], variants=PRIMARY_VARIANTS) -> dict[str, dict[str, np.ndarray]]:
    """Load verified P6-B1 primary ordered/native 19ch feature arrays by alias/variant (501 x d float32)."""
    root = p6b1_primary_features_root(pre)
    out: dict[str, dict[str, np.ndarray]] = {a: {} for a in rb["all_scan_aliases"]}
    for alias in rb["all_scan_aliases"]:
        for job in ("conventional", "f1f2", "m1", "m2"):
            info = pre["pretrained_reuse"]["files"].get(f"p6b1_feature:{alias}:{job}")
            if not isinstance(info, dict):
                raise P6DAError(f"missing P6-B1 feature file binding {alias}/{job}")
            p = Path(info["path"])
            if p.is_symlink() or not p.is_file() or sha256_file(p) != info["sha256"]:
                raise P6DAError(f"P6-B1 feature cache hash mismatch {alias}/{job}")
            expected_path = root / alias / f"{job}.npz"
            if p.resolve() != expected_path.resolve():
                raise P6DAError(f"P6-B1 feature path/layout mismatch {alias}/{job}")
            mp = p.with_suffix(".meta.json")
            if not mp.is_file() or mp.is_symlink():
                raise P6DAError("P6-B1 feature meta missing")
            meta = load_json(mp)
            if (meta.get("alias") != alias or meta.get("job") != job or int(meta.get("bytes", -1)) != p.stat().st_size
                    or meta.get("sha256") != info["sha256"] or meta.get("target_source_opened") is not False):
                raise P6DAError("P6-B1 feature meta binding invalid")
            with np.load(p, allow_pickle=False) as z:
                if "support_frames" not in z.files or not np.array_equal(z["support_frames"], np.arange(SUPPORT_START, SUPPORT_STOP + 1, dtype=np.int64)):
                    raise P6DAError("P6-B1 support_frames invalid")
                for v in variants:
                    if v not in z.files:
                        continue
                    arr = np.asarray(z[v])
                    if arr.ndim != 2 or arr.shape[0] != SUPPORT_COUNT or arr.shape[1] != PRIMARY_DIMS[v] or arr.dtype != np.float32 or not np.isfinite(arr).all():
                        raise P6DAError(f"P6-B1 feature array invalid {alias}/{v}")
                    if v in out[alias]:
                        raise P6DAError(f"duplicate P6-B1 variant {alias}/{v}")
                    out[alias][v] = arr
    for alias in rb["all_scan_aliases"]:
        for v in variants:
            if v not in out[alias]:
                raise P6DAError(f"missing P6-B1 variant {alias}/{v}")
    return out


def load_p6c_random_features(pre: Mapping[str, Any], rb: Mapping[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {a: {} for a in rb["all_scan_aliases"]}
    expected_fp = pre.get("expected_p6c_encoder_fingerprints", {})
    for alias in rb["all_scan_aliases"]:
        for eid in RANDOM_IDS:
            info = pre["pretrained_reuse"]["files"].get(f"p6c_feature:{alias}:{eid}")
            if not isinstance(info, dict):
                raise P6DAError("missing P6-C feature binding")
            p = Path(info["path"])
            if p.is_symlink() or not p.is_file() or sha256_file(p) != info["sha256"]:
                raise P6DAError(f"P6-C feature hash mismatch {alias}/{eid}")
            root = p6c_features_root(pre)
            if p.resolve() != (root / alias / f"{eid}.npz").resolve():
                raise P6DAError(f"P6-C feature path/layout mismatch {alias}/{eid}")
            mp = p.with_suffix(".meta.json")
            if not mp.is_file() or mp.is_symlink():
                raise P6DAError("P6-C feature meta missing")
            meta = load_json(mp)
            arch, _, seed_text = eid.partition("_random_seed")
            if (meta.get("schema") != "p6c-random-feature-cache-v1" or meta.get("alias") != alias
                    or meta.get("encoder_id") != eid or meta.get("architecture") != arch
                    or int(meta.get("seed", -1)) != int(seed_text) or meta.get("variant") != f"{arch}_ordered"
                    or meta.get("checkpoint_loaded") is not False or meta.get("pretrained_state_loaded") is not False
                    or meta.get("target_source_opened") is not False or int(meta.get("bytes", -1)) != p.stat().st_size
                    or meta.get("sha256") != info["sha256"] or meta.get("shape") != [SUPPORT_COUNT, 800]):
                raise P6DAError(f"P6-C feature meta binding invalid {alias}/{eid}")
            if expected_fp and meta.get("state_fingerprint_sha256") != expected_fp.get(eid):
                raise P6DAError(f"P6-C encoder fingerprint mismatch {alias}/{eid}")
            with np.load(p, allow_pickle=False) as z:
                if set(z.files) != {"support_frames", "features"} or not np.array_equal(z["support_frames"], np.arange(SUPPORT_START, SUPPORT_STOP + 1, dtype=np.int64)):
                    raise P6DAError("P6-C support_frames/keys invalid")
                arr = np.asarray(z["features"])
                if arr.shape != (SUPPORT_COUNT, 800) or arr.dtype != np.float32 or not np.isfinite(arr).all():
                    raise P6DAError("P6-C feature array invalid")
                out[alias][eid] = arr
    return out


def load_all_features(pre: Mapping[str, Any], rb: Mapping[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    b1 = load_p6b1_primary_features(pre, rb)
    c = load_p6c_random_features(pre, rb)
    out = {}
    for alias in rb["all_scan_aliases"]:
        out[alias] = {**b1[alias], **c[alias]}
    return out


def p6b1_shard_paths(pre: Mapping[str, Any], task_id: str, u: int) -> dict[str, Path]:
    out = {}
    for key in ("artifact_index", "artifact_bin", "pred_index", "pred_bin"):
        out[key] = verify_reuse_file(pre, f"p6b1_shard:{task_id}:{u}:{key}")
    return out


def p6c_shard_paths(pre: Mapping[str, Any], encoder_id: str, u: int) -> dict[str, Path]:
    out = {}
    for key in ("artifact_index", "artifact_bin", "pred_index", "pred_bin"):
        out[key] = verify_reuse_file(pre, f"p6c_shard:{encoder_id}:{u}:{key}")
    return out


def load_p6b1_selected_alpha_A(pre: Mapping[str, Any], variant: str, u: int) -> dict[str, float]:
    """Read frozen P6-B1 Arm A selected normalized alpha per allocation for one variant/universe."""
    paths = p6b1_shard_paths(pre, variant, u)
    idx = load_json(paths["artifact_index"])
    out: dict[str, float] = {}
    for rec in idx.get("records", []):
        if str(rec.get("arm")) != "A" or rec.get("pca_rank") is not None:
            continue
        if str(rec.get("variant")) != variant:
            continue
        if rec.get("group") is not None and str(rec.get("group")) != "primary":
            continue
        aid = str(rec["allocation_id"])
        if aid in out:
            raise P6DAError(f"duplicate P6-B1 Arm A record {variant}/u{u}/{aid}")
        sel_a = float(rec["selected_alpha_A"])
        sel_n = float(rec["selected_alpha_normalized"])
        if not (np.isfinite(sel_a) and np.isfinite(sel_n)) or sel_a != sel_n or sel_a <= 0.0:
            raise P6DAError(f"P6-B1 Arm A selected alpha invalid {variant}/u{u}/{aid}")
        out[aid] = sel_n
    if len(out) != 108:
        raise P6DAError(f"P6-B1 Arm A selected alpha count {len(out)} != 108 for {variant}/u{u}")
    return out


def _view(mm: np.memmap, entry: Mapping[str, Any], label: str) -> np.ndarray:
    dtype = np.dtype(entry["dtype"]); shape = tuple(int(x) for x in entry["shape"])
    off = int(entry["offset"]); nb = int(entry["nbytes"])
    if off < 0 or nb <= 0 or off + nb > mm.shape[0] or int(np.prod(shape)) * dtype.itemsize != nb:
        raise P6DAError(f"invalid array view {label}")
    return np.frombuffer(mm[off:off + nb], dtype=dtype, count=int(np.prod(shape))).reshape(shape)


def read_record_array(mm: np.memmap, rec: Mapping[str, Any], key: str | None = None) -> np.ndarray:
    if key is None:
        entry = rec["prediction"]
    else:
        entry = rec["artifact_arrays"][key]
    return _view(mm, entry, key or "prediction")


def load_targets(pre: Mapping[str, Any], rb: Mapping[str, Any], aliases: list[str] | None = None) -> dict[str, np.ndarray]:
    from p6b1_targets import load_training_target_support
    target_role = {"target_scan_ids": rb["allowlist_scans"], "split": rb["split"], "release_metadata": rb["release_metadata"]}
    out = {}
    for alias in (rb["all_scan_aliases"] if aliases is None else aliases):
        sid = rb["scan_alias_to_id"][alias]
        rec = load_training_target_support(pre, role_binding=target_role, scan_id=sid, timing=None)
        qa = rec["qa"]
        if not (qa["source_checksum_verified_before_decode"] and qa["roi_order_digest_verified"] and qa["support_rows_verified"]
                and qa["target_values_finite"] and qa["target_array_persisted"] is False and qa["support_frame_labels_first_last"] == [41, 541]):
            raise P6DAError("target QA failed")
        arr = np.asarray(rec["support_target"], dtype=np.float64)
        if arr.shape != (SUPPORT_COUNT, 64) or not np.isfinite(arr).all():
            raise P6DAError("target array invalid")
        out[alias] = arr
    return out


def p6d_allocations(manifest: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    if manifest is None:
        manifest = load_json(MANIFEST_PATH)
    allocs = [a for a in manifest["allocations"] if int(a["budget"]) in BUDGETS and int(a["n_participants"]) in NS]
    if len(allocs) != 192:
        raise P6DAError("P6-D allocation subset != 192")
    return sorted(allocs, key=lambda a: a["allocation_id"])


def measure_storage(root: Path) -> dict[str, Any]:
    total = 0; files = 0
    for p in Path(root).rglob("*"):
        if p.is_file() and not p.is_symlink():
            files += 1; total += p.stat().st_size
    return {"apparent_bytes": int(total), "file_count": int(files)}


def append_p6da_resource_event(root: Path, event: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(root)
    rec_dir = root / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock_path = rec_dir / ".resource_events_p6da.lock"
    path = rec_dir / "resource_events_p6da.json"
    with lock_path.open("a+") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        try:
            if path.is_file() and not path.is_symlink():
                payload = load_json(path); events = list(payload.get("events", []))
            else:
                oldp = rec_dir / "resource_events_p6d.json"
                events = list(load_json(oldp).get("events", [])) if oldp.is_file() else []
            events.append(dict(event))
            cpu = float(sum(float(e.get("allocated_cpu_core_hours", 0.0)) for e in events))
            gpu = float(sum(float(e.get("allocated_gpu_hours", 0.0)) for e in events))
            storage = measure_storage(root)
            payload = {"schema": "p6da-resource-events-private-v1", "stage": "P6-D-A", "events": events,
                       "cumulative_allocated_cpu_core_hours": cpu, "cumulative_allocated_gpu_hours": gpu,
                       "storage_current_p6da_root": storage, "caps": CAPS,
                       "within_cpu_cap": cpu <= 24.0, "within_gpu_cap": gpu <= 3.0,
                       "within_storage_cap": storage["apparent_bytes"] <= 20000000000,
                       "prior_p6d_profiling_events_included": True}
            write_json(path, payload, private=True)
            return payload
        finally:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)


class P6DAShardWriter:
    def __init__(self, private_root: Path, subkind: str, variant_or_encoder: str, universe: int):
        self.root = Path(private_root); self.subkind = str(subkind); self.variant = str(variant_or_encoder); self.u = int(universe)
        adir = self.root / "artifacts" / self.subkind / self.variant
        pdir = self.root / "predictions" / self.subkind / self.variant
        adir.mkdir(parents=True, exist_ok=True, mode=0o700); pdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.ap = adir / f"u{self.u}.bin"; self.pp = pdir / f"u{self.u}.bin"
        self.aip = adir / f"u{self.u}.index.json"; self.pip = pdir / f"u{self.u}.index.json"
        for p in (self.ap, self.pp, self.aip, self.pip):
            if p.exists() or p.is_symlink():
                raise FileExistsError(f"refusing overwrite P6-D-A shard {p.name}")
        self._af = self.ap.open("wb"); self._pf = self.pp.open("wb"); self._ao = 0; self._po = 0; self.records = []

    def add_record(self, metadata: Mapping[str, Any], arrays: Mapping[str, np.ndarray], predictions: np.ndarray) -> None:
        ae = {}
        for key, arr in arrays.items():
            a = np.ascontiguousarray(np.asarray(arr))
            if not np.isfinite(a).all():
                raise P6DAError(f"non-finite artifact {key}")
            dt = a.dtype.newbyteorder("<"); a = a.astype(dt, copy=False); raw = a.tobytes(order="C")
            self._af.write(raw); ae[str(key)] = {"offset": int(self._ao), "nbytes": int(len(raw)), "shape": [int(x) for x in a.shape], "dtype": str(dt)}; self._ao += len(raw)
        pred = np.ascontiguousarray(np.asarray(predictions, dtype=np.float32))
        if pred.ndim == 3:
            if pred.shape[1:] != (SUPPORT_COUNT, 64): raise P6DAError("prediction shape invalid")
        elif pred.ndim == 2:
            if pred.shape != (SUPPORT_COUNT, 64): raise P6DAError("scan prediction shape invalid")
        else:
            raise P6DAError("prediction ndim invalid")
        if not np.isfinite(pred).all(): raise P6DAError("nonfinite prediction")
        rawp = pred.astype(np.dtype("<f4"), copy=False).tobytes(order="C")
        self._pf.write(rawp); rec = dict(metadata); rec["artifact_arrays"] = ae
        rec["prediction"] = {"offset": int(self._po), "nbytes": int(len(rawp)), "shape": [int(x) for x in pred.shape], "dtype": "<f4"}
        self.records.append(rec); self._po += len(rawp)

    def finalize(self) -> dict[str, Any]:
        self._af.flush(); self._af.close(); self._pf.flush(); self._pf.close()
        os.chmod(self.ap, 0o600); os.chmod(self.pp, 0o600)
        ai = {"schema": "p6da-fit-artifact-shard-index-v1", "subkind": self.subkind, "variant": self.variant, "universe": self.u,
              "artifact_file": self.ap.name, "artifact_sha256": sha256_file(self.ap), "artifact_bytes": int(self._ao),
              "prediction_binary_name": self.pp.name, "record_count": len(self.records), "records": self.records}
        pi = {"schema": "p6da-prediction-shard-index-v1", "subkind": self.subkind, "variant": self.variant, "universe": self.u,
              "prediction_file": self.pp.name, "prediction_sha256": sha256_file(self.pp), "prediction_bytes": int(self._po), "record_count": len(self.records)}
        self.aip.write_text(json.dumps(ai, indent=2) + "\n"); self.pip.write_text(json.dumps(pi, indent=2) + "\n")
        os.chmod(self.aip, 0o600); os.chmod(self.pip, 0o600)
        return {"schema": "p6da-shard-receipt-v1", "subkind": self.subkind, "variant": self.variant, "universe": self.u,
                "record_count": len(self.records),
                "artifact_index_relative": str(self.aip.relative_to(self.root)), "artifact_bin_relative": str(self.ap.relative_to(self.root)),
                "artifact_bytes": int(self._ao), "artifact_sha256": ai["artifact_sha256"], "index_sha256": sha256_file(self.aip),
                "prediction_index_relative": str(self.pip.relative_to(self.root)), "prediction_bin_relative": str(self.pp.relative_to(self.root)),
                "prediction_bytes": int(self._po), "prediction_sha256": pi["prediction_sha256"], "prediction_index_sha256": sha256_file(self.pip)}

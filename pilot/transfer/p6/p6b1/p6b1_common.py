"""Shared constants, frozen bindings, hashing and fail-closed role guards for P6-B1.

Public-safe module: no participant identifiers, scan identifiers, raw signals,
targets, private absolute paths, private hashes or credentials are stored here.
Private runtime paths/identities are loaded from a task-local private root
declared by environment variable `P6B1_PRIVATE_ROOT`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

P6B1_DIR = Path(__file__).resolve().parent
WORKTREE = P6B1_DIR.parents[3]
REPO_ROOT = WORKTREE.parents[1]
P6B0_DIR = WORKTREE / "pilot/transfer/p6/p6b0"
P6BOA_DIR = WORKTREE / "pilot/transfer/p6/p6b0-amendment"
P6A1_DIR = WORKTREE / "pilot/transfer/p6/p6a1"

CONFIG_PATH = P6B1_DIR / "P6B1_FROZEN_CONFIG.json"
P6B0A_CONFIG_PATH = P6BOA_DIR / "P6B0A_FROZEN_CONFIG.json"
P6B0A_LEDGER_PATH = P6BOA_DIR / "P6B0A_RESOURCE_LEDGER.json"
P6B0_CONFIG_PATH = P6B0_DIR / "P6B0_FROZEN_CONFIG.json"
MANIFEST_PATH = P6B0_DIR / "P6B0_ALLOCATION_MANIFEST.json"

P6B1_CONFIG_SHA256 = "5877eff773b5bbb6aa0bb39c2e228de0762d500c760a5e9698d0413878d93ade"
P6B0A_CONFIG_SHA256 = "94118b5733d1aa03c431898f80f2f19630c9e77dbc62718316bf26e98a95cb75"
P6B0A_LEDGER_SHA256 = "582805335c0c55e5f56f682aa9569a84604bff7bb3a3384795420cf0b04484f0"
P6B0_CONFIG_SHA256 = "3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92"
MANIFEST_SHA256 = "692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b"
IMMUTABLE_SPLIT_SHA256 = "be6d8f1f6a51ea6dc1b5c65ec081ddd1750fc490f9a73b78c086ed24efe9f359"
TRAINING_RELEASE_METADATA_SHA256 = "9adac3fa04bc14e3005e3f4eb7945ace6e0cd728028ef55eabe962e31fdd781c"
ROLE_MANIFEST_SHA256 = "dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120"
ROI_ORDER_SHA256 = "4dfb892b76d3564ae72f39788dfc2d59d0952a3336ffc0089c94cd51664ea443"

CHANNELS_19 = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
    "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
)
CHANNEL_SOURCE_NAMES_19 = (
    "FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T7", "C3", "CZ",
    "C4", "T8", "P7", "P3", "PZ", "P4", "P8", "O1", "O2",
)
CHANNELS_26 = (
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8", "FPZ", "FZ", "CZ", "PZ",
    "POZ", "OZ", "FT9", "FT10", "TP9", "TP10",
)
CHANNEL_ORDER_26_SHA256 = "0a805ee4bbaeece87d75d63e8726e03159737b29f4b09f6014849a0bd56da66d"
SEED_SOURCE_HZ = 250.0
FS_HZ = 200.0
WINDOW_SAMPLES = 3200
EXTENDED_SAMPLES = 3201
FRAMES_PER_SCAN = 567
SUPPORT_START = 33
SUPPORT_STOP = 533
SUPPORT_COUNT = 501
SUPPORT = tuple(range(SUPPORT_START, SUPPORT_STOP + 1))
TR_SAMPLES = 420
TR_SECONDS = 2.1

PRIMARY_19CH_VARIANTS = {
    "C1": ("C1_ordered", 380),
    "C2": ("C2_ordered", 1140),
    "F1": ("F1_ordered", 800),
    "F2": ("F2_ordered", 800),
    "M1": ("M1_ordered", 1536),
    "M2": ("M2_native", 256),
}
GLOBAL_19CH_VARIANTS = {
    "C1": ("C1_global", 95),
    "C2": ("C2_global", 285),
    "F1": ("F1_global", 200),
    "F2": ("F2_global", 200),
    "M1": ("M1_global", 768),
}
BRIDGE_26CH_VARIANTS = {
    "C1": ("C1_bridge26", 520),
    "C2": ("C2_bridge26", 1924),
    "F1": ("F1_bridge26", 800),
    "F2": ("F2_bridge26", 800),
}
ALL_REQUIRED_VARIANTS = {
    **{v[0]: v[1] for v in PRIMARY_19CH_VARIANTS.values()},
    **{v[0]: v[1] for v in GLOBAL_19CH_VARIANTS.values()},
    **{v[0]: v[1] for v in BRIDGE_26CH_VARIANTS.values()},
}
REPRESENTATION_SPECS = {
    "C1": {"order": "C1_ordered", "global": "C1_global", "bridge26": "C1_bridge26"},
    "C2": {"order": "C2_ordered", "global": "C2_global", "bridge26": "C2_bridge26"},
    "F1": {"order": "F1_ordered", "global": "F1_global", "bridge26": "F1_bridge26"},
    "F2": {"order": "F2_ordered", "global": "F2_global", "bridge26": "F2_bridge26"},
    "M1": {"order": "M1_ordered", "global": "M1_global", "bridge26": None},
    "M2": {"order": "M2_native", "global": None, "bridge26": None},
}
ALPHA_GRID_EXTENDED = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
ALPHA_GRID_HISTORICAL = ALPHA_GRID_EXTENDED[:11]
PCA_RANKS = (64, 128)
FIXED_DF_RHO = 0.01
TRAINING_ONLY_ROLE = "train"

PUBLIC_PATTERNS = (
    "/" + "panfs/",
    "." + "work" + "/runs",
    r"\b(?:sub|Sub)" + r"-\d+\b",
    r"\b(?:sub|Sub)\d+" + r"(?:-scan\d+)?\b",
    "private" + "_allowlist",
    "private" + "_frozen",
    "BEGIN " + "PRIVATE KEY",
)


class P6B1Error(RuntimeError):
    """Fail-closed P6-B1 contract/role/hash/verification error."""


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
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.chmod(tmp_name, 0o600 if private else 0o644)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def verify_public_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file() or CONFIG_PATH.is_symlink():
        raise P6B1Error("P6-B1 frozen config missing or symlinked")
    actual = sha256_file(CONFIG_PATH)
    if actual != P6B1_CONFIG_SHA256:
        raise P6B1Error(f"P6-B1 config SHA-256 mismatch: {actual}")
    cfg = load_json(CONFIG_PATH)
    if cfg.get("schema") != "p6b1-frozen-config-v1" or cfg.get("stage") != "P6-B1":
        raise P6B1Error("unexpected P6-B1 config schema/stage")
    if cfg.get("status") != "TASKS_0_2_SMOKE_ONLY_AUTHORIZED_FULL_SCIENTIFIC_RUN_NOT_AUTHORIZED":
        raise P6B1Error("unexpected P6-B1 stage status")
    bindings = cfg.get("bindings", {})
    if bindings.get("p6b0a_config_sha256") != P6B0A_CONFIG_SHA256:
        raise P6B1Error("P6-B0-A config binding mismatch")
    if bindings.get("p6b0a_resource_ledger_sha256") != P6B0A_LEDGER_SHA256:
        raise P6B1Error("P6-B0-A ledger binding mismatch")
    if bindings.get("unchanged_allocation_manifest_sha256") != MANIFEST_SHA256:
        raise P6B1Error("unchanged manifest binding mismatch")
    if bindings.get("p6b0_config_sha256") != P6B0_CONFIG_SHA256:
        raise P6B1Error("P6-B0 config binding mismatch")
    for path, expected in [
        (P6B0A_CONFIG_PATH, P6B0A_CONFIG_SHA256),
        (P6B0A_LEDGER_PATH, P6B0A_LEDGER_SHA256),
        (P6B0_CONFIG_PATH, P6B0_CONFIG_SHA256),
        (MANIFEST_PATH, MANIFEST_SHA256),
    ]:
        if not path.is_file() or path.is_symlink() or sha256_file(path) != expected:
            raise P6B1Error(f"bound historical artifact missing/changed: {path.name}")
    return cfg


def load_p6b0a_config() -> dict[str, Any]:
    if sha256_file(P6B0A_CONFIG_PATH) != P6B0A_CONFIG_SHA256:
        raise P6B1Error("P6-B0-A config changed")
    return load_json(P6B0A_CONFIG_PATH)


def load_manifest(verify: bool = True) -> dict[str, Any]:
    if verify:
        if not MANIFEST_PATH.is_file() or MANIFEST_PATH.is_symlink() or sha256_file(MANIFEST_PATH) != MANIFEST_SHA256:
            raise P6B1Error("unchanged P6-B0 allocation manifest missing/changed")
    manifest = load_json(MANIFEST_PATH)
    if manifest.get("schema") != "p6b0-allocation-manifest-v1":
        raise P6B1Error("unexpected allocation manifest schema")
    allocations = manifest.get("allocations")
    inner = manifest.get("inner_partitions")
    if not isinstance(allocations, list) or len(allocations) != 432 or len({a["allocation_id"] for a in allocations}) != 432:
        raise P6B1Error("allocation manifest must contain 432 unique allocations")
    if not isinstance(inner, dict) or len(inner) != 100:
        raise P6B1Error("allocation manifest must contain 100 unique inner partition definitions")
    return manifest


def allocation_by_id(manifest: Mapping[str, Any], allocation_id: str) -> dict[str, Any]:
    matches = [a for a in manifest["allocations"] if a["allocation_id"] == allocation_id]
    if len(matches) != 1:
        raise P6B1Error(f"allocation_id must exist exactly once: {allocation_id}")
    return matches[0]


def private_root_from_env(*, create: bool = False) -> Path:
    value = os.environ.get("P6B1_PRIVATE_ROOT")
    if not value:
        raise P6B1Error("P6B1_PRIVATE_ROOT environment variable is required for private operations")
    root = Path(value)
    if root.exists() and root.is_symlink():
        raise P6B1Error("private root must not be a symlink")
    if create:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not root.is_dir():
        raise P6B1Error("private root directory unavailable")
    return root.resolve()


def _safe_private_file(path_value: str | Path, label: str) -> Path:
    path = Path(path_value)
    if path.is_symlink():
        raise P6B1Error(f"{label} must not be symlinked")
    if not path.is_file():
        raise P6B1Error(f"{label} missing")
    return path.resolve(strict=True)


def _allowed_scan_name(scan_id: str) -> bool:
    return bool(re.fullmatch(r"sub[^-]+-scan\d+", str(scan_id)))


def load_private_predeclaration(private_root: Path | None = None) -> dict[str, Any]:
    root = private_root_from_env() if private_root is None else Path(private_root).resolve()
    path = root / "predeclaration.json"
    if not path.is_file() or path.is_symlink():
        raise P6B1Error("private predeclaration missing or symlinked")
    pre = load_json(path)
    if pre.get("schema") != "p6b1-private-predeclaration-v1":
        raise P6B1Error("unexpected private predeclaration schema")
    if pre.get("stage") != "P6-B1" or pre.get("role") != "training-only":
        raise P6B1Error("private predeclaration stage/role invalid")
    flags = pre.get("access_flags", {})
    if flags.get("development") is not False or flags.get("locked_test") is not False or flags.get("full_scientific_run") is not False:
        raise P6B1Error("private predeclaration access flags invalid")
    if pre.get("p6b0a_config_sha256") != P6B0A_CONFIG_SHA256 or pre.get("allocation_manifest_sha256") != MANIFEST_SHA256:
        raise P6B1Error("private predeclaration frozen binding mismatch")
    if pre.get("p6b1_config_sha256") != P6B1_CONFIG_SHA256:
        raise P6B1Error("private predeclaration P6-B1 config hash mismatch")
    pre["_private_root"] = str(root)
    return pre


def verify_private_role_binding(pre: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed verification of role split, training manifest, allowlist and allocation binding."""
    if pre.get("role") != "training-only":
        raise P6B1Error("predeclaration role must be training-only")
    flags = pre.get("access_flags", {})
    if any(flags.get(k) is not False for k in ("development", "locked_test", "full_scientific_run")):
        raise P6B1Error("access flags must be false for Tasks 0-2 smoke")

    split_info = pre.get("immutable_split")
    split_path = _safe_private_file(split_info["path"], "immutable split")
    if sha256_file(split_path) != split_info["sha256"] or split_info["sha256"] != IMMUTABLE_SPLIT_SHA256:
        raise P6B1Error("immutable split hash mismatch")
    split = load_json(split_path)
    if set(split) != {"train", "dev", "test"}:
        raise P6B1Error("immutable split roles malformed")
    train_scans = list(split["train"])
    if len(train_scans) != 15 or len(set(train_scans)) != 15:
        raise P6B1Error("training split must have 15 unique scans")
    train_participants = sorted({s.split("-scan")[0] for s in train_scans})
    if len(train_participants) != 12:
        raise P6B1Error("training split must have 12 participants")
    forbidden_scans = set(split["dev"]) | set(split["test"])
    if set(train_scans) & forbidden_scans:
        raise P6B1Error("training split intersects dev/test")

    tm_info = pre.get("training_manifest")
    tm_path = _safe_private_file(tm_info["path"], "training manifest")
    if sha256_file(tm_path) != tm_info["sha256"]:
        raise P6B1Error("training manifest hash mismatch")
    tm = load_json(tm_path)
    if tm.get("role") != "training-only" or tm.get("participant_count") != 12 or tm.get("scan_count") != 15:
        raise P6B1Error("training manifest role/counts invalid")
    records = tm.get("records")
    if not isinstance(records, dict) or set(records) != set(train_scans):
        raise P6B1Error("training manifest records differ from immutable training split")
    if any(not _allowed_scan_name(s) for s in records):
        raise P6B1Error("malformed scan identity in training manifest")
    roi_names = tm.get("roi_order")
    if not isinstance(roi_names, list) or len(roi_names) != 64 or len(set(map(str, roi_names))) != 64:
        raise P6B1Error("training manifest ROI order identity invalid")
    roi_ascii_digest = hashlib.sha256(json.dumps(roi_names, separators=(",", ":")).encode("utf-8")).hexdigest()
    roi_utf8_digest = hashlib.sha256(json.dumps(roi_names, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
    if tm.get("roi_order_sha256") not in (roi_ascii_digest, roi_utf8_digest):
        raise P6B1Error("training manifest ROI order digest mismatch")
    if roi_utf8_digest != ROI_ORDER_SHA256:
        raise P6B1Error("training manifest ROI order differs from frozen target ROI contract")
    folds = tm.get("folds")
    if not isinstance(folds, list) or len(folds) != 4:
        raise P6B1Error("training manifest folds invalid")
    for fold in folds:
        if not isinstance(fold, list) or len(fold) != 2:
            raise P6B1Error("fold entry invalid")
        fit_scans, held_scans = fold
        if set(fit_scans) & set(held_scans) or set(fit_scans) | set(held_scans) != set(train_scans):
            raise P6B1Error("fold fit/held partition invalid")
        if len({s.split("-scan")[0] for s in fit_scans}) != 9 or len({s.split("-scan")[0] for s in held_scans}) != 3:
            raise P6B1Error("fold participant counts invalid")

    rm_info = pre.get("release_metadata")
    rm_path = _safe_private_file(rm_info["path"], "release metadata")
    if sha256_file(rm_path) != rm_info["sha256"] or rm_info["sha256"] != TRAINING_RELEASE_METADATA_SHA256:
        raise P6B1Error("training release metadata hash mismatch")
    rm = load_json(rm_path)
    if rm.get("sha") != "dcec0d2c7fb2e8902b54f5b0245e847667937ea4":
        raise P6B1Error("release metadata revision mismatch")
    siblings = rm.get("siblings")
    if not isinstance(siblings, list) or not siblings:
        raise P6B1Error("release metadata siblings missing")
    train_set = set(train_scans)
    for row in siblings:
        if not isinstance(row, dict) or not isinstance(row.get("rfilename"), str):
            raise P6B1Error("release metadata sibling malformed")
        name = row["rfilename"]
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise P6B1Error("unsafe sibling filename")
        m = re.search(r"(sub[^-]+-scan\d+)", name)
        if m is not None and m.group(1) not in train_set:
            raise P6B1Error("release metadata contains non-training scan")

    manifest = load_manifest()
    cfg = verify_public_config()
    pub_alloc = cfg["smoke_predeclaration"]["allocation"]
    alloc = allocation_by_id(manifest, cfg["smoke_predeclaration"]["allocation_id"])
    if alloc != pub_alloc:
        raise P6B1Error("public predeclared allocation differs from unchanged manifest")
    inner = manifest["inner_partitions"][alloc["inner_partition_key"]]
    if inner != cfg["smoke_predeclaration"]["inner_partition"]:
        raise P6B1Error("public inner partition differs from unchanged manifest")

    bindings = pre.get("smoke_scan_bindings")
    if not isinstance(bindings, list) or len(bindings) != 3:
        raise P6B1Error("exactly three smoke scan bindings required")
    universe = int(alloc["universe"])
    if universe not in range(4):
        raise P6B1Error("allocation universe invalid")
    fit_scans_universe = [str(x) for x in folds[universe][0]]
    fit_people_sorted = sorted({s.split("-scan")[0] for s in fit_scans_universe})
    sorted_slots = [int(x) for x in alloc["sorted_slots"]]
    seen_aliases, seen_slots, seen_scans, seen_people = set(), set(), set(), set()
    for row in bindings:
        alias = str(row["alias"])
        slot = int(row["slot"])
        pid = str(row["participant"])
        scan_id = str(row["scan_id"])
        if not _allowed_scan_name(scan_id) or scan_id.split("-scan")[0] != pid:
            raise P6B1Error("predeclared scan/participant binding malformed")
        if scan_id not in train_set or scan_id in forbidden_scans:
            raise P6B1Error("predeclared scan is not an authorized training-role scan")
        if scan_id not in records:
            raise P6B1Error("predeclared scan absent from training manifest")
        # Allocation uses lexicographically first authorized training scan per participant.
        all_person_scans = sorted(s for s in train_scans if s.split("-scan")[0] == pid)
        if scan_id != all_person_scans[0]:
            raise P6B1Error("allocation must use lexicographically first training scan per participant")
        if slot not in sorted_slots or slot not in range(9):
            raise P6B1Error("predeclared slot not part of predeclared allocation")
        if pid not in fit_people_sorted or fit_people_sorted[slot] != pid:
            raise P6B1Error("slot rank does not match sorted outer-fit participant binding")
        if alias in seen_aliases or slot in seen_slots or scan_id in seen_scans or pid in seen_people:
            raise P6B1Error("duplicate alias/slot/scan/participant binding")
        seen_aliases.add(alias); seen_slots.add(slot); seen_scans.add(scan_id); seen_people.add(pid)
    expected_aliases = {f"smoke_{i}" for i in range(1, 4)}
    expected_slots = set(sorted_slots)
    if seen_aliases != expected_aliases or seen_slots != expected_slots:
        raise P6B1Error("smoke alias/slot coverage differs from predeclared allocation")
    bindings_by_slot = {int(r["slot"]): dict(r) for r in bindings}
    bindings_by_alias = {str(r["alias"]): dict(r) for r in bindings}
    for row in bindings:
        if int(row["slot"]) not in [seg["slot"] for seg in alloc["slot_segments"]]:
            raise P6B1Error("predeclared slot missing from allocation segments")

    # Target scan scope is exactly all scans of the nine outer-fit participants of the predeclared universe.
    target_ids = [str(x) for x in pre.get("readout_target_scan_ids", [])]
    if target_ids != sorted(fit_scans_universe) or len(target_ids) != len(set(target_ids)):
        raise P6B1Error("target scan scope must equal all outer-fit participant scans of predeclared universe")
    if set(target_ids) & forbidden_scans or not set(target_ids) <= train_set:
        raise P6B1Error("target scan scope includes non-training/closed/exposed scan")

    allow_info = pre.get("role_allowlist")
    allow_path = _safe_private_file(allow_info["path"], "private allowlist")
    if sha256_file(allow_path) != allow_info["sha256"]:
        raise P6B1Error("private allowlist hash mismatch")
    allow = load_json(allow_path)
    if allow.get("schema") != "p6b1-training-scan-allowlist-private-v1":
        raise P6B1Error("unexpected private allowlist schema")
    if allow.get("role") != "training-only" or allow.get("development_access") is not False or allow.get("locked_test_access") is not False:
        raise P6B1Error("private allowlist role/access flags invalid")
    allow_scans = [str(x) for x in allow.get("scan_ids", [])]
    if len(allow_scans) != len(set(allow_scans)) or set(allow_scans) != set(target_ids):
        raise P6B1Error("private allowlist must exactly equal predeclared training-role target scan scope")
    if set(allow_scans) & forbidden_scans or not set(allow_scans) <= train_set:
        raise P6B1Error("private allowlist intersects closed/exposed role")
    allow["_resolved_scan_ids"] = tuple(allow_scans)
    if tuple(sorted(seen_scans)) != tuple(sorted(b["scan_id"] for b in bindings)):
        raise P6B1Error("extraction scan binding mismatch")

    # Historical parity cache binding verification (private paths/hashes bound in private predeclaration).
    hist = pre.get("historical_parity_caches")
    if not isinstance(hist, dict) or set(hist) != expected_aliases:
        raise P6B1Error("historical parity cache bindings must cover smoke aliases")
    for alias in expected_aliases:
        row = hist[alias]
        if set(row) != {"C1_bridge26", "C2_bridge26", "F1_bridge26", "F2_bridge26"}:
            raise P6B1Error("historical parity cache binding variants invalid")
        for variant, info in row.items():
            path = _safe_private_file(info["path"], f"historical cache {alias}/{variant}")
            if sha256_file(path) != info["sha256"]:
                raise P6B1Error(f"historical parity cache hash mismatch: {alias}/{variant}")

    # Model path bindings required for smoke must exist privately (source/checkpoint verified further by adapters).
    model_paths = pre.get("model_paths", {})
    for fam in ("F1", "F2", "M1", "M2"):
        if fam not in model_paths or not isinstance(model_paths[fam], dict):
            raise P6B1Error(f"model path binding missing for {fam}")

    return {
        "split": split,
        "train_scans": train_scans,
        "train_participants": train_participants,
        "training_manifest": tm,
        "release_metadata": rm,
        "manifest": manifest,
        "allocation": alloc,
        "inner_partition": inner,
        "bindings_by_slot": bindings_by_slot,
        "bindings_by_alias": bindings_by_alias,
        "target_scan_ids": target_ids,
        "allowlist_scans": allow_scans,
        "historical_parity_caches": hist,
        "model_paths": model_paths,
        "universe_fit_scans": fit_scans_universe,
        "universe_held_scans": list(folds[universe][1]),
    }



def measure_private_storage(root: Path) -> dict[str, Any]:
    total = 0
    files = 0
    for p in Path(root).rglob("*"):
        if p.is_file() and not p.is_symlink():
            files += 1
            total += p.stat().st_size
    return {"apparent_bytes": int(total), "file_count": int(files)}


def append_private_resource_event(root: Path, event: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(root) / "receipts" / "resource_events_private.json"
    if path.is_file() and not path.is_symlink():
        payload = load_json(path)
        events = list(payload.get("events", []))
    else:
        events = []
    events.append(dict(event))
    summary = {
        "schema": "p6b1-private-resource-events-v1",
        "events": events,
        "cumulative_reported_cpu_core_hours": float(sum(float(e.get("allocated_cpu_core_hours", 0.0)) for e in events)),
        "cumulative_reported_gpu_hours": float(sum(float(e.get("allocated_gpu_hours", 0.0)) for e in events)),
        "storage_current": measure_private_storage(root),
    }
    write_json(path, summary, private=True)
    return summary

def assert_public_safe_text(text: str) -> None:
    for pat in PUBLIC_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            raise P6B1Error(f"public-safety pattern matched: {pat[:18]}")


def assert_public_safe_path(path: str | Path) -> None:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    assert_public_safe_text(text)

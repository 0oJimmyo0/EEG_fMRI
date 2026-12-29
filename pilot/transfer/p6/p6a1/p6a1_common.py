"""Shared constants, hashing and fail-closed role guards for P6-A1.

Public-safe module: no participant/scan identifiers, no raw signals, no private
absolute paths and no credentials are stored here. Private runtime paths are
derived relative to the repository worktree / project root.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

P6A1_DIR = Path(__file__).resolve().parent
WORKTREE = P6A1_DIR.parents[3]
ROOT = WORKTREE.parents[1]
PRIVATE_ROOT = ROOT / ".work/runs/p6a1-qualification"
CONFIG_PATH = P6A1_DIR / "P6A1_QUALIFICATION_CONFIG.json"
PROTOCOL_PATH = P6A1_DIR / "P6A1_QUALIFICATION_PROTOCOL.md"
PRIVATE_ALLOWLIST_PATH = PRIVATE_ROOT / "private_scan_allowlist.json"

CONFIG_SHA256 = "983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b"
PROTOCOL_SHA256 = "cb92ebf6aa3573ea35dbcbf01f14b9f7c05187f795313ce79dd4ab57da460bcd"
PRIVATE_ALLOWLIST_SHA256 = "c605cdf83f842fd144577c80afe476918c031a8719903aff50cef1d9d340033d"

DATASET_REVISION = "dcec0d2c7fb2e8902b54f5b0245e847667937ea4"
OFFICIAL_NEUROBOLT_REVISION = "b51b966516a9b0c0a87e6ee6a7b997101a443394"
IMMUTABLE_SPLIT_RELATIVE = ".work/runs/neurobolt-round2/split.json"
IMMUTABLE_SPLIT_SHA256 = "be6d8f1f6a51ea6dc1b5c65ec081ddd1750fc490f9a73b78c086ed24efe9f359"
IMMUTABLE_SPLIT_FINGERPRINT = "606675d33a92936de7dad8a3d37747253e075b1b434314e66be706337ae1e33d"
P5B0Q_SELECTION_RELATIVE = ".work/runs/p5b0-confirmatory/p5b0q/training_scan_selection_private.json"
P5B0Q_SELECTION_SHA256 = "35fb66f98397bf936cb14be0bdb9d46d5315082d1f5dfaaaf6623487db3171f2"
ROLE_MANIFEST_SHA256 = "dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120"
TRAINING_RELEASE_METADATA_RELATIVE = ".work/runs/p5b0-confirmatory/p5b0q/release_metadata_training_only_15_private.json"
TRAINING_RELEASE_METADATA_SHA256 = "9adac3fa04bc14e3005e3f4eb7945ace6e0cd728028ef55eabe962e31fdd781c"
PRE_ACCESS_FREEZE_PRIVATE_RELATIVE = ".work/runs/p6a1-qualification/receipts/pre_real_scan_freeze_private.json"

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
BANDS_HZ = ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path | str, payload: Any, *, private: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600 if private else 0o644)
    tmp.replace(path)


def verify_config_frozen() -> dict[str, Any]:
    cfg = load_json(CONFIG_PATH)
    actual = sha256_file(CONFIG_PATH)
    if actual != CONFIG_SHA256:
        raise RuntimeError(f"qualification config hash changed: {actual} != {CONFIG_SHA256}")
    if cfg.get("status") != "FROZEN_BEFORE_REAL_SCAN_INFERENCE":
        raise RuntimeError("qualification config is not marked frozen")
    return cfg


def verify_protocol_frozen() -> None:
    actual = sha256_file(PROTOCOL_PATH)
    if actual != PROTOCOL_SHA256:
        raise RuntimeError(f"qualification protocol hash changed: {actual} != {PROTOCOL_SHA256}")


def load_private_allowlist(*, verify_freeze: bool = True) -> dict[str, Any]:
    if verify_freeze:
        verify_config_frozen()
        verify_protocol_frozen()
    path = PRIVATE_ALLOWLIST_PATH
    if not path.is_file() or path.is_symlink():
        raise PermissionError("private P6-A1 scan allowlist missing or symlinked")
    actual = sha256_file(path)
    if actual != PRIVATE_ALLOWLIST_SHA256:
        raise PermissionError("private P6-A1 scan allowlist SHA-256 mismatch")
    allow = load_json(path)
    if allow.get("schema") != "p6a1-training-scan-allowlist-private-v1":
        raise PermissionError("unexpected private allowlist schema")
    if allow.get("role") != "training-only" or allow.get("scope") != "bounded-real-scan-qualification-only":
        raise PermissionError("private allowlist role/scope invalid")
    if allow.get("development_access") is not False or allow.get("locked_test_access") is not False:
        raise PermissionError("private allowlist access flags invalid")
    scans = allow.get("scan_ids")
    if not isinstance(scans, list) or len(scans) != 3 or len(set(scans)) != 3:
        raise PermissionError("private allowlist must contain exactly three unique scans")
    if len({str(s).split("-", 1)[0] for s in scans}) != 3:
        raise PermissionError("private allowlist must contain three distinct participants")
    split_path = ROOT / IMMUTABLE_SPLIT_RELATIVE
    if sha256_file(split_path) != IMMUTABLE_SPLIT_SHA256:
        raise PermissionError("immutable split SHA-256 mismatch")
    split = load_json(split_path)
    if set(split) != {"train", "dev", "test"}:
        raise PermissionError("immutable split roles invalid")
    if not set(scans) <= set(split["train"]):
        raise PermissionError("allowlist scan outside training role")
    if set(scans) & (set(split["dev"]) | set(split["test"])):
        raise PermissionError("allowlist intersects closed dev/exposed test roles")
    sel_path = ROOT / P5B0Q_SELECTION_RELATIVE
    if sha256_file(sel_path) != P5B0Q_SELECTION_SHA256:
        raise PermissionError("P5-B0-Q selection SHA-256 mismatch")
    sel = load_json(sel_path)
    if [row["scan_id"] for row in sel["selected_scans"]] != scans:
        raise PermissionError("allowlist does not reconcile with frozen P5-B0-Q selection")
    allow["_resolved_scan_ids"] = tuple(scans)
    allow["_split"] = split
    return allow


def authorized_scan_ids(*, verify_freeze: bool = True) -> tuple[str, ...]:
    return tuple(load_private_allowlist(verify_freeze=verify_freeze)["_resolved_scan_ids"])


def assert_authorized_scan(scan_id: str, *, verify_freeze: bool = True) -> str:
    scan_id = str(scan_id)
    allowed = authorized_scan_ids(verify_freeze=verify_freeze)
    if scan_id not in allowed:
        raise PermissionError("scan is not in the frozen P6-A1 training-role allowlist")
    if scan_id in set(load_json(ROOT / IMMUTABLE_SPLIT_RELATIVE)["dev"]) | set(
        load_json(ROOT / IMMUTABLE_SPLIT_RELATIVE)["test"]
    ):
        raise PermissionError("scan belongs to a closed/exposed role")
    return scan_id


def scan_role(scan_id: str) -> str:
    split = load_json(ROOT / IMMUTABLE_SPLIT_RELATIVE)
    for role, scans in split.items():
        if scan_id in set(scans):
            return role
    raise ValueError("unknown scan identity")


def alias_for_scan(scan_id: str) -> str:
    """Return a public-safe opaque slot label for a private scan ID."""
    allowed = authorized_scan_ids(verify_freeze=False)
    if scan_id not in allowed:
        raise PermissionError("scan outside allowlist")
    return f"slot_{allowed.index(scan_id) + 1}"


def status_counts() -> dict[str, int]:
    return {
        "support_frames_inclusive": [SUPPORT_START, SUPPORT_STOP],
        "support_frame_count": SUPPORT_COUNT,
        "frames_per_scan": FRAMES_PER_SCAN,
    }


def sanitize_public_text(text: str) -> str:
    """Fail closed if a candidate public artifact contains private scan IDs."""
    try:
        scans = authorized_scan_ids(verify_freeze=False)
    except Exception:
        scans = ()
    for scan_id in scans:
        if scan_id in text:
            raise ValueError("public artifact contains a private scan identifier")
        participant = scan_id.split("-", 1)[0]
        if participant in text:
            raise ValueError("public artifact contains a private participant identifier")
    return text

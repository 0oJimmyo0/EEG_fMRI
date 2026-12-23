#!/usr/bin/env python3
"""ICME-R11D shared helpers: frozen config check, hashes, private/public roots."""
from __future__ import annotations
import hashlib, json, os, pathlib, time

HERE = pathlib.Path(__file__).resolve().parent
WORKTREE = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R11D_PRIVATE_ROOT", WORKTREE.parent / "runs/icme-r11d-internal"))
META_R11B = WORKTREE.parent / "runs/icme-r11b-internal/metadata/ds002338"
CONFIG_PATH = HERE / "R11D_FROZEN_CONFIG.json"
MANIFEST_PATH = HERE / "R11D_FREEZE_MANIFEST.json"
STD19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
         "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
STD_IDX = [0, 1, 10, 2, 16, 3, 11, 12, 4, 17, 5, 13, 14, 6, 18, 7, 15, 8, 9]
CANDIDATE_IDS = [10, 12, 17, 28, 34, 44, 50, 63]
CANDIDATE_IDX = [x - 1 for x in CANDIDATE_IDS]


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(chunk), b""):
            h.update(c)
    return h.hexdigest()


def md5_file(p, chunk=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(chunk), b""):
            h.update(c)
    return h.hexdigest()


def load_config():
    return json.loads(CONFIG_PATH.read_text())


def check_freeze():
    cfg = load_config()
    man = json.loads(MANIFEST_PATH.read_text())
    if man.get("status") != "FROZEN_BEFORE_PILOT_SIGNAL_PAYLOAD_ACCESS":
        raise RuntimeError("R11D freeze manifest not in frozen status")
    for rel, expected in man.get("frozen_files", {}).items():
        p = WORKTREE / rel
        got = sha256_file(p)
        if got != expected:
            raise RuntimeError(f"FROZEN_FILE_HASH_MISMATCH {rel} {got} != {expected}")
    for rel, expected in man.get("script_hashes", {}).items():
        p = WORKTREE / rel
        got = sha256_file(p)
        if got != expected:
            raise RuntimeError(f"FROZEN_SCRIPT_HASH_MISMATCH {rel} {got} != {expected}")
    return cfg, man

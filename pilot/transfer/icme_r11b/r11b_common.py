#!/usr/bin/env python3
"""ICME-R11B shared helpers: frozen config, hashes, paths, private/public guards."""
from __future__ import annotations
import hashlib, json, os, pathlib, time
HERE = pathlib.Path(__file__).resolve().parent
WORKTREE = HERE.parents[2]
REPO = WORKTREE.parent.parent
PRIV = pathlib.Path(os.environ.get("ICME_R11B_PRIVATE_ROOT", WORKTREE.parent / "runs/icme-r11b-internal"))
CONFIG_PATH = HERE / "R11B_FROZEN_CONFIG.json"
STD19 = ["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
STD_IDX = [0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]
TASKS = ["classicalMusic","genMusic01","genMusic02","genMusic03","washout"]

def load_config():
    return json.loads(CONFIG_PATH.read_text())

def sha256_file(p, chunk=1<<20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(chunk), b""):
            h.update(c)
    return h.hexdigest()

def md5_file(p, chunk=1<<20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(chunk), b""):
            h.update(c)
    return h.hexdigest()

def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def check_freeze():
    cfg = load_config()
    man = json.loads((HERE / "R11B_FREEZE_MANIFEST.json").read_text())
    for rel, expected in man["frozen_files"].items():
        p = WORKTREE / rel
        got = sha256_file(p)
        if got != expected:
            raise RuntimeError(f"FROZEN_FILE_HASH_MISMATCH {rel} {got} != {expected}")
    for rel, meta in man.get("amendments", {}).items():
        p = HERE / rel
        got = sha256_file(p)
        if got != meta["sha256"]:
            raise RuntimeError(f"AMENDMENT_HASH_MISMATCH {rel} {got} != {meta['sha256']}")
    return cfg, man

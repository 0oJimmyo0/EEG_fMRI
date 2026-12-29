"""A3-10B-U uniform AdamW(fused=True) trainer for the 214 missing FUSE2 runs only.

Reuses a3_10b_train.py identically (exact schedules, init, features, AdamW fused=True, 20 epochs),
writing new runs into paper_a-a3_10b_u/runs so historical paper_a-a3_10b/runs remain unmodified.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import torch

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
if P not in sys.path:
    sys.path.insert(0, P)
import a3_10b_train as T  # exact historical trainer with fused=True

R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_10BU = os.path.join(DATA, "paper_a-a3_10b_u")
MAN_PATH = os.path.join(PRIV_10BU, "reusable_manifest_v1.json")
PROTO_PATH = os.path.join(P, "A3_10B_U_FROZEN_PROTOCOL.json")
FREEZE_PATH = os.path.join(R, "A3_10B_U_FREEZE_RECEIPT.json")


def sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    fr = json.load(open(FREEZE_PATH))
    assert sha_file(PROTO_PATH) == fr["protocol_sha256"]
    assert sha_file(MAN_PATH) == fr["reusable_manifest_sha256"]

    # Confirm exact fused=True in imported trainer source
    src = open(os.path.join(P, "a3_10b_train.py")).read()
    assert "fused=True" in src, "Expected fused=True in a3_10b_train.py"

    # Redirect output to separate A3-10B-U directory (preserve historical paper_a-a3_10b/runs)
    T.RUN_DIR = os.path.join(PRIV_10BU, "runs")
    os.makedirs(T.RUN_DIR, exist_ok=True)

    man = json.load(open(MAN_PATH))
    tasks = [
        {k: r[k] for k in ("variant", "arm", "target", "direction", "alpha", "k", "seed", "assignment")}
        for r in man["to_train_fused_true"]
    ]
    assert len(tasks) == 214

    ctx = T.load_context()
    t0 = time.time()
    c0 = time.process_time()
    n_run = 0
    n_skip = 0
    for spec in tasks:
        res = T.train_one(spec, ctx)
        if res["skipped"]:
            n_skip += 1
        else:
            n_run += 1
    print(
        f"[A3-10B-U worker] total={len(tasks)} run={n_run} skipped={n_skip} "
        f"wall={time.time()-t0:.1f}s cpu={time.process_time()-c0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

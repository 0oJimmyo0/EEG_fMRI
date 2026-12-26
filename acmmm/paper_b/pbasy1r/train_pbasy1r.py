#!/usr/bin/env python3
"""PB-ASY1R training for new arms R1-R6 on original backbone-training groups."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PB = os.path.abspath(os.path.join(HERE, ".."))
for rel in ("pbasy", "pbasy1"):
    p = os.path.abspath(os.path.join(PB, rel))
    if p not in sys.path:
        sys.path.insert(0, p)

from pbasy_common import SEEDS, set_determinism  # noqa: E402
from pbn3b_data import WearDevRepository  # noqa: E402
from pbasy1_core import load_training_participants  # noqa: E402
from pbasy1r_common import NEW_ARMS, verify_protocol  # noqa: E402
from pbasy1r_core import (  # noqa: E402
    new_checkpoint_path, save_new_checkpoint, train_new_arm,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arms", default=",".join(NEW_ARMS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--chunk-size", type=int, default=128)
    args = ap.parse_args()
    verify_protocol()
    if args.rotation not in (0, 1, 2, 3) or args.seed not in SEEDS:
        raise SystemExit("invalid rotation/seed")
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    for a in arms:
        if a not in NEW_ARMS:
            raise SystemExit(f"invalid arm {a}")
    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    torch.set_num_threads(4)
    set_determinism()
    repo = WearDevRepository()
    t0 = time.perf_counter()
    data = None
    for arm in arms:
        path = new_checkpoint_path(arm, args.rotation, args.seed)
        meta_path = path.replace(".pt", "_meta.json")
        if os.path.isfile(path) and os.path.isfile(meta_path) and not args.overwrite and int(args.max_epochs) == 20:
            print(f"ASY1R_SKIP arm={arm} rot={args.rotation} seed={args.seed} exists", flush=True)
            continue
        if data is None:
            data = load_training_participants(args.rotation, repo, device)
        print(f"ASY1R_TRAIN_START arm={arm} rot={args.rotation} seed={args.seed} "
              f"participants={sorted(data.keys())} device={device}", flush=True)
        meta = train_new_arm(arm, args.rotation, args.seed, data,
                             epochs=int(args.max_epochs), chunk_size=int(args.chunk_size),
                             device=device, verbose=True)
        meta["max_epochs_requested"] = int(args.max_epochs)
        meta["final_protocol_epochs"] = (int(args.max_epochs) == 20)
        save_new_checkpoint(meta, path)
        print(f"ASY1R_SAVED arm={arm} rot={args.rotation} seed={args.seed} "
              f"params={meta['parameter_count']} updates={meta['updates']} "
              f"elapsed={meta['elapsed_seconds']:.1f}s", flush=True)
    print(f"ASY1R_TASK_DONE rot={args.rotation} seed={args.seed} elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

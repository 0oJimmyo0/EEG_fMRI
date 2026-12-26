#!/usr/bin/env python3
"""PB-ASY1 training for methods 1-5 on original backbone-training groups."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PBL = os.path.abspath(os.path.join(HERE, "..", "pbasy"))
for p in (HERE, PBL):
    if p not in sys.path:
        sys.path.insert(0, p)

from pbasy_common import (  # noqa: E402
    PRIVATE_ROOT, PROTOCOL_SHA256, SEEDS, verify_protocol, set_determinism,
)
from pbn3b_data import WearDevRepository  # noqa: E402
from pbasy1_core import (  # noqa: E402
    checkpoint_path, load_training_participants, save_checkpoint, train_one_model,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--methods", default="1,2,3,4,5")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--chunk-size", type=int, default=128)
    args = ap.parse_args()
    verify_protocol()
    if args.rotation not in (0, 1, 2, 3) or args.seed not in SEEDS:
        raise SystemExit("invalid rotation/seed")
    methods = [int(x) for x in args.methods.split(",") if x]
    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    torch.set_num_threads(4)
    repo = WearDevRepository()
    t0 = time.perf_counter()
    data = None
    for method in methods:
        path = checkpoint_path(method, args.rotation, args.seed)
        meta_path = path.replace(".pt", "_meta.json")
        if os.path.isfile(path) and os.path.isfile(meta_path) and not args.overwrite and int(args.max_epochs) == 20:
            print(f"ASY1_SKIP method={method} rot={args.rotation} seed={args.seed} exists", flush=True)
            continue
        if data is None:
            data = load_training_participants(args.rotation, repo, device)
        print(f"ASY1_TRAIN_START method={method} rot={args.rotation} seed={args.seed} "
              f"participants={sorted(data.keys())} device={device}", flush=True)
        meta = train_one_model(method, args.rotation, args.seed, data,
                               epochs=int(args.max_epochs), chunk_size=int(args.chunk_size),
                               device=device, verbose=True)
        meta["max_epochs_requested"] = int(args.max_epochs)
        meta["final_protocol_epochs"] = (int(args.max_epochs) == 20)
        save_checkpoint(meta, path)
        print(f"ASY1_SAVED method={method} rot={args.rotation} seed={args.seed} "
              f"params={meta['parameter_count']} updates={meta['updates']} "
              f"elapsed={meta['elapsed_seconds']:.1f}s", flush=True)
    print(f"ASY1_TASK_DONE rot={args.rotation} seed={args.seed} elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

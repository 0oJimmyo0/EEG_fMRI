#!/usr/bin/env python3
"""Deterministically recompute arm B (orthogonal Procrustes) metrics using canonical
nullspace completion for rank-deficient SVD; preserves all other arms/results."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp_core as C

PROTO = json.load(open(C.PROTOCOL_PATH, encoding="utf-8"))
CONDITIONS = PROTO["PB_P1_controlled_synthetic_feasibility"]["conditions"]
VERSION = "canonical_nullspace_v2"


def path_for(cond, seed, draw):
    return os.path.join(C.PRIVATE_ROOT, "pbp1", "systems",
                        f"{cond}_seed{seed}_draw{draw}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir-unused", default="")
    args = ap.parse_args()
    C.verify_protocol()
    if args.condition not in CONDITIONS:
        raise SystemExit("bad condition")
    if args.seed not in C.SEEDS:
        raise SystemExit("bad seed")
    cfg = CONDITIONS[args.condition]
    torch.set_num_threads(1)
    n_updated = 0
    t0 = time.perf_counter()
    for draw in range(C.DRAWS_PER_SEED):
        p = path_for(args.condition, args.seed, draw)
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        doc = json.load(open(p, encoding="utf-8"))
        if doc.get("procrustes_completion_version") == VERSION:
            continue
        base = C.make_base_system(args.condition, cfg, args.seed, draw)
        sysp = C.preprocess_system(base)
        L = sysp["L"]
        for m in [int(x) for x in cfg["m_values"]]:
            Xr, Yr = sysp["anchors_std"][m]
            W = C.fit_procrustes(Xr, Yr)
            K0 = C.build_anchor_normal_matrix(Xr.T, L)
            md = C.compute_metrics(W, None, sysp, Xr, Yr,
                                   sysp["ops_std_x"], sysp["ops_std_y"],
                                   None, None, None, K0)
            doc["results"][str(m)]["B"] = {k: (None if v is None else float(v)) for k, v in md.items()}
        doc["procrustes_completion_version"] = VERSION
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        os.replace(tmp, p)
        n_updated += 1
    print(f"RECOMPUTE_B_DONE condition={args.condition} seed={args.seed} updated={n_updated} "
          f"elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

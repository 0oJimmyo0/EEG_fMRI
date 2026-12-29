"""CLI for D1 CBraMod arms C1-C4 inner selection and outer evaluation."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

from common import PRIVATE
from d1_config import NEURAL_ARMS, SEEDS
from neural import (
    load_arm_data,
    run_inner_selection,
    run_outer_arm,
    selection_path,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", default=",".join(NEURAL_ARMS))
    parser.add_argument("--stage", choices=("select", "outer", "all"), default="all")
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=PRIVATE / "results/neural")
    parser.add_argument("--verify-hashes", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    arms = args.arms.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    for arm in arms:
        if arm not in NEURAL_ARMS:
            raise ValueError(f"unsupported neural arm {arm}")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    for arm in arms:
        arm_dir = args.out / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        selection = None
        if args.stage in ("select", "all"):
            selection_data = load_arm_data(
                arm, 12345, torch.device(args.device), verify_hashes=args.verify_hashes
            )
            selection = run_inner_selection(arm, selection_data, arm_dir)
            del selection_data
        if args.stage == "outer":
            if not selection_path(arm, args.out).exists():
                raise FileNotFoundError("selection file missing; run select first")
            selection = __import__("common").json_read(
                selection_path(arm, args.out)
            )
        if selection is not None and args.stage in ("outer", "all"):
            for seed in seeds:
                selected_data = load_arm_data(
                    arm, seed, torch.device(args.device),
                    verify_hashes=args.verify_hashes and seed == 12345,
                )
                run_outer_arm(
                    arm, selected_data, arm_dir, selection, seed
                )
                del selected_data
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

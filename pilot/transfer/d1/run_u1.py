"""CLI for U1 official-source UnEBOLT inner selection and outer evaluation."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from common import PRIVATE, json_read
from d1_config import SEEDS
from u1 import load_u1_data, run_inner_selection_u1, run_outer_u1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "outer", "all"), default="all")
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=PRIVATE / "results/neural/U1")
    parser.add_argument("--verify-hashes", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",")]
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    data = load_u1_data(torch.device(args.device), verify_hashes=args.verify_hashes)
    selection_path = args.out / "U1-selection.json"
    selection = None
    if args.stage in ("select", "all"):
        selection = run_inner_selection_u1(data, args.out)
    if args.stage == "outer":
        if not selection_path.exists():
            raise FileNotFoundError("U1-selection.json missing; run select first")
        selection = json_read(selection_path)
    if selection is not None and args.stage in ("outer", "all"):
        for seed in seeds:
            run_outer_u1(
                data, args.out, selection, seed
            )


if __name__ == "__main__":
    main()

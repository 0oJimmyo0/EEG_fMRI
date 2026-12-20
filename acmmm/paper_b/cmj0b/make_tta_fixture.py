#!/usr/bin/env python3
"""Create production TTA parity fixture for independent replay (CPU deterministic synthetic tensors)."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import tta

PINNED_TENT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/refs/cmj0p/reference_implementations/tent/tent.py")


class Tiny2d(nn.Module):
    def __init__(self):
        super().__init__(); self.bn = nn.BatchNorm2d(3); self.fc = nn.Linear(3 * 8, 5)
    def forward(self, x):
        return self.fc(self.bn(x).flatten(1))


class Tiny1d(nn.Module):
    def __init__(self):
        super().__init__(); self.bn = nn.BatchNorm1d(3); self.fc = nn.Linear(3 * 8, 5)
    def forward(self, x):
        return self.fc(self.bn(x).flatten(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-npz", required=True)
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("pinned_tent_fixture", PINNED_TENT)
    official = importlib.util.module_from_spec(spec); spec.loader.exec_module(official)
    torch.manual_seed(2027)
    m2 = Tiny2d(); init_state = copy.deepcopy(m2.state_dict())
    m1 = Tiny1d(); m1.load_state_dict(copy.deepcopy(init_state), strict=True)
    torch.manual_seed(11)
    x1 = torch.randn(6, 3, 8, dtype=torch.float64)
    x2 = x1.unsqueeze(2)
    arrays = {"x1": x1.numpy(), "x2": x2.numpy()}
    meta = {"schema": "cmj0b-tta-production-fixture-v1", "pinned_tent_sha256": hashlib.sha256(PINNED_TENT.read_bytes()).hexdigest(),
            "initial_state_keys": list(init_state.keys()), "cases": {}}
    # save initial state as npz separately? include inside npz keys init__*
    arrays.update({f"init__{k}": v.numpy() for k, v in init_state.items()})
    for steps in (1, 3):
        # official BN2d
        o2 = Tiny2d().double(); o2.load_state_dict({k: v.double() for k, v in init_state.items()})
        official.configure_model(o2)
        params2, _ = official.collect_params(o2)
        opt2 = torch.optim.Adam(params2, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        out2 = official.Tent(o2, opt2, steps=steps, episodic=False)(x2)
        # production BN1d official-style output
        p1 = Tiny1d().double(); p1.load_state_dict({k: v.double() for k, v in init_state.items()})
        p1, opt1 = tta.configure_tent_with_optimizer(p1, {k: v.double() for k, v in init_state.items()}, lr=1e-2)
        out1 = tta.tent_official_bn1d_forward(p1, opt1, x1, steps=steps)
        # production Tent-PU output/state/loss
        pu = Tiny1d().double(); pu.load_state_dict({k: v.double() for k, v in init_state.items()})
        pu, optpu = tta.configure_tent_with_optimizer(pu, {k: v.double() for k, v in init_state.items()}, lr=1e-2)
        score_pu, losses = tta.tent_pu_block(pu, optpu, x1, steps=steps)
        arrays[f"steps{steps}__official2d_output"] = out2.detach().numpy()
        arrays[f"steps{steps}__official2d_bn_weight"] = o2.bn.weight.detach().numpy()
        arrays[f"steps{steps}__official2d_bn_bias"] = o2.bn.bias.detach().numpy()
        arrays[f"steps{steps}__prod_bn1d_officialstyle_output"] = out1.detach().numpy()
        arrays[f"steps{steps}__prod_bn1d_officialstyle_bn_weight"] = p1.bn.weight.detach().numpy()
        arrays[f"steps{steps}__prod_bn1d_officialstyle_bn_bias"] = p1.bn.bias.detach().numpy()
        arrays[f"steps{steps}__prod_tentpu_score"] = score_pu.detach().numpy()
        arrays[f"steps{steps}__prod_tentpu_bn_weight"] = pu.bn.weight.detach().numpy()
        arrays[f"steps{steps}__prod_tentpu_bn_bias"] = pu.bn.bias.detach().numpy()
        arrays[f"steps{steps}__prod_tentpu_losses"] = np.asarray(losses, dtype=np.float64)
        meta["cases"][str(steps)] = {"official2d_vs_prod_bn1d_output_maxabs": float((out1 - out2).abs().max().detach()),
                                     "tentpu_vs_first_forward_note": "Tent-PU timing independently replayed by replay script"}
    # BN-Adapt fixture output/state
    bn1 = Tiny1d().double(); bn1.load_state_dict({k: v.double() for k, v in init_state.items()})
    tta.configure_bn_adapt(bn1)
    with torch.no_grad():
        out_bn = tta.model_logits(bn1, x1)
    arrays["bn_adapt_output"] = out_bn.detach().numpy()
    arrays["bn_adapt_bn_weight"] = bn1.bn.weight.detach().numpy()
    arrays["bn_adapt_bn_bias"] = bn1.bn.bias.detach().numpy()
    Path(args.output_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_npz, **arrays)
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"status": "SAVED", "npz": args.output_npz, "cases": meta["cases"]}, indent=2))


if __name__ == "__main__":
    main()

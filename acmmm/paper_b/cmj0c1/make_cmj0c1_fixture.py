#!/usr/bin/env python3
"""Create deterministic CMJ-0C1 synthetic fixture for production tests/independent replay (CPU only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_CMJ0B = _HERE.parent / "cmj0b"
for _p in (str(_CMJ0B), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import normalization as N  # noqa: E402
import stream_engine as SE  # noqa: E402
import tta as B_tta  # noqa: E402
from model import CMJ0BModel  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--output-npz", required=True)
    args = ap.parse_args()
    device = torch.device("cpu")
    # 1) BN1d layer fixture for independent replay recomputation.
    torch.manual_seed(123)
    ref_bn = nn.BatchNorm1d(3, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
    with torch.no_grad():
        ref_bn.running_mean.copy_(torch.tensor([0.2, -0.5, 1.3], dtype=torch.float32))
        ref_bn.running_var.copy_(torch.tensor([0.8, 1.5, 2.2], dtype=torch.float32))
        ref_bn.weight.copy_(torch.tensor([1.1, 0.7, -0.3], dtype=torch.float32))
        ref_bn.bias.copy_(torch.tensor([0.05, -0.2, 0.4], dtype=torch.float32))
    torch.manual_seed(456)
    x_bn = torch.randn(5, 3, 7, dtype=torch.float32)
    fixture_npz = {
        "x_bn": x_bn.numpy(), "mu_s": ref_bn.running_mean.detach().numpy(),
        "var_s": ref_bn.running_var.detach().numpy(), "weight": ref_bn.weight.detach().numpy(),
        "bias": ref_bn.bias.detach().numpy(), "eps": np.array(ref_bn.eps, dtype=np.float64),
    }
    bn_results = {}
    for a in (0.0, 0.1, 0.25, 0.5, 1.0):
        cust = N.CMJ0C1BatchNorm1d(ref_bn, "mixture", a, 0, "fixture_bn", None)
        with torch.no_grad():
            y = cust(x_bn)
        key = f"alpha_{a:g}".replace(".", "p")
        fixture_npz[f"y_{key}"] = y.detach().numpy()
        bn_results[key] = {"alpha": a, "max_abs": float(y.abs().max())}
    # Gradient semantics for mixture alpha=0.25.
    cust = N.CMJ0C1BatchNorm1d(ref_bn, "mixture", 0.25, 0, "fixture_bn", None)
    cust.weight.requires_grad_(True); cust.bias.requires_grad_(True)
    torch.manual_seed(789)
    coef = torch.randn_like(x_bn)
    xin = x_bn.clone().requires_grad_(True)
    loss = (cust(xin) * coef).sum()
    gx, gw, gb = torch.autograd.grad(loss, [xin, cust.weight, cust.bias])
    fixture_npz["coef_grad"] = coef.numpy()
    fixture_npz["grad_x"] = gx.detach().numpy()
    fixture_npz["grad_weight"] = gw.detach().numpy()
    fixture_npz["grad_bias"] = gb.detach().numpy()
    # 2) Full CMJ0BModel parity/endpoints on deterministic CPU tensors (length 3000, 7 epochs).
    torch.manual_seed(2027)
    base = CMJ0BModel()
    state = {k: v.detach().clone() for k, v in base.state_dict().items()}
    torch.manual_seed(11)
    x = torch.randn(7, 8, 3000, dtype=torch.float32)
    blocks = [np.array([0, 2, 4, 6], dtype=np.int64), np.array([1, 3, 5], dtype=np.int64)]
    ref0 = SE.predict_static(x, blocks, "source_only", state, device)
    out0, disp0, loss0, _ = N.evaluate_subject_stream(x, blocks, "C0", state, 1e-4, device)
    ref1 = SE.predict_static(x, blocks, "bn_adapt", state, device)
    out1, disp1, loss1, _ = N.evaluate_subject_stream(x, blocks, "C1", state, 1e-4, device)
    ref3, disp3, losses3 = SE.predict_tent_pu(x, blocks, state, 1e-4, 1, device)
    out3, disp3n, losses3n, _ = N.evaluate_subject_stream(x, blocks, "C3", state, 1e-4, device)
    # Forward endpoints: mixture alpha=0 equals C0; alpha=1 equals C1.
    def model_dict(cand_dict):
        m = CMJ0BModel(); m.load_state_dict(state, strict=True); m.eval(); m.requires_grad_(False)
        N.replace_bn1d_with_cmj0c1(m, cand_dict, None)
        return m
    with torch.no_grad():
        l0 = B_tta.model_logits(model_dict({"bn_stats": "source", "alpha": None}), x[:2])
        l1 = B_tta.model_logits(model_dict({"bn_stats": "block", "alpha": None}), x[:2])
        la0 = B_tta.model_logits(model_dict({"bn_stats": "mixture", "alpha": 0.0}), x[:2])
        la1 = B_tta.model_logits(model_dict({"bn_stats": "mixture", "alpha": 1.0}), x[:2])
    meta = {
        "schema": "cmj0c1-production-fixture-v1",
        "layer_fixture": bn_results,
        "parity": {
            "C0_vs_cmj0b_source_only_maxabs": float((out0 - ref0).abs().max()),
            "C1_vs_cmj0b_bn_adapt_maxabs": float((out1 - ref1).abs().max()),
            "C3_vs_cmj0b_tent_pu_maxabs": float((out3 - ref3).abs().max()),
            "C3_displacement_absdiff": float(abs(disp3n - disp3)),
            "C3_loss_maxabs": float(np.max(np.abs(np.asarray(losses3n) - np.asarray(losses3)))),
            "mixture_alpha0_vs_C0_maxabs": float((la0 - l0).abs().max()),
            "mixture_alpha1_vs_C1_maxabs": float((la1 - l1).abs().max()),
            "C0_displacement": float(disp0),
            "C1_displacement": float(disp1),
        },
        "thresholds": {"parity_maxabs": 1e-5, "loss_maxabs": 1e-5, "displacement_absdiff": 1e-5},
        "device": "cpu",
        "note": "Deterministic synthetic CPU fixture; no real participant data/labels.",
    }
    out_j = Path(args.output_json); out_j.parent.mkdir(parents=True, exist_ok=True)
    out_npz = Path(args.output_npz); out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **fixture_npz)
    meta["npz_sha256"] = sha256_file(out_npz)
    meta["json_self_note"] = "NPZ hash computed before JSON write; JSON hash recorded in protocol."
    out_j.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"status": "FIXTURE_COMPLETE", "json_sha256": sha256_file(out_j),
                      "npz_sha256": meta["npz_sha256"], "parity": meta["parity"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

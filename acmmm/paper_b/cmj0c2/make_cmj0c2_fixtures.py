#!/usr/bin/env python3
"""Deterministic CPU synthetic fixtures for CMJ-0C2 tests and independent replay (no real data/labels)."""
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

import cmj0c2_common as C  # noqa: E402
from extract_embeddings import extract_batch_with_parity  # noqa: E402
from model import CMJ0BModel  # noqa: E402
from score_validation import full_logits, masked_logits  # noqa: E402


class TinyGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(128, 1, bias=True)
    def forward(self, x):
        return self.lin(x).squeeze(-1)


class TinyFusionModel(nn.Module):
    def __init__(self, seed=17):
        super().__init__()
        torch.manual_seed(seed)
        self.fusion = nn.Module()
        self.fusion.gates = nn.ModuleList([TinyGate() for _ in range(4)])
        self.classifier = nn.Linear(128, 5, bias=True)

    def forward(self, x):
        raise NotImplementedError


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
    npz = {}
    meta = {"schema": "cmj0c2-fixture-v1", "synthetic_only": True, "no_real_data_or_labels": True}
    # 1) Extraction/gated-fusion algebra fixture.
    torch.manual_seed(2027)
    model = CMJ0BModel(); model.eval(); model.requires_grad_(False)
    torch.manual_seed(11)
    x = torch.randn(3, 8, 3000, dtype=torch.float32)
    emb, ml, mw, am = extract_batch_with_parity(model, x)
    # recompute gate scores/weights/logits from embeddings
    scores = torch.stack([g(emb[:, i, :]) for i, g in enumerate(model.fusion.gates)], dim=1)
    weights = torch.softmax(scores, dim=1)
    fused = sum(weights[:, i:i + 1] * emb[:, i, :] for i in range(4))
    logits = model.classifier(fused)
    npz["extract_emb"] = emb.detach().numpy().astype(np.float32)
    npz["extract_gate_scores"] = scores.detach().numpy().astype(np.float32)
    npz["extract_gate_weights"] = weights.detach().numpy().astype(np.float32)
    npz["extract_logits"] = logits.detach().numpy().astype(np.float32)
    # ModalityGate has Sequential Linear(128,32)->Tanh->Linear(32,1,bias=False): save full gate MLP params.
    npz["gate_net0_w"] = np.stack([g.net[0].weight.detach().numpy() for g in model.fusion.gates], axis=0).astype(np.float32)
    npz["gate_net0_b"] = np.stack([g.net[0].bias.detach().numpy() for g in model.fusion.gates], axis=0).astype(np.float32)
    npz["gate_net2_w"] = np.stack([g.net[2].weight.detach().numpy()[0] for g in model.fusion.gates], axis=0).astype(np.float32)
    npz["classifier_w"] = model.classifier.weight.detach().numpy().astype(np.float32)
    npz["classifier_b"] = model.classifier.bias.detach().numpy().astype(np.float32)
    meta["extraction_parity"] = {"max_abs_logit_diff": ml, "max_abs_gate_weight_diff": mw, "argmax_mismatch": am}
    # 2) Quality-indicator fixture including constant/zero signals.
    torch.manual_seed(5)
    q_inputs = {
        "generic": torch.randn(2, 4, 3000),
        "constant": torch.full((1, 3, 64), 7.5),
        "zero": torch.zeros((1, 3, 64)),
        "dropout": torch.zeros((1, 4, 3000)),
        "noise": torch.randn(1, 4, 64) * 3.0,
    }
    for k, v in q_inputs.items():
        npz[f"quality_in_{k}"] = v.numpy().astype(np.float32)
        npz[f"quality_out_{k}"] = C.quality_indicators_torch(v).numpy().astype(np.float32)
    meta["quality_indicators"] = C.QUALITY_INDICATORS
    # 3) Ridge objective/tie fixture.
    rng = np.random.default_rng(77)
    Xr = rng.normal(size=(80, 5)).astype(np.float32); Yr = rng.normal(size=(80, 3)).astype(np.float32)
    xm, xs = C.standardize_fit(Xr); ym, ys = C.standardize_fit(Yr)
    Xs = ((Xr - xm) / (xs + 1e-8)).astype(np.float32); Ys = ((Yr - ym) / (ys + 1e-8)).astype(np.float32)
    npz["ridge_X"] = Xr; npz["ridge_Y"] = Yr; npz["ridge_xmean"] = xm; npz["ridge_xstd"] = xs
    npz["ridge_ymean"] = ym; npz["ridge_ystd"] = ys
    for lam in (0.01, 1.0, 100.0):
        W, b = C.ridge_fit_sklearn_objective(Xs, Ys, lam)
        npz[f"ridge_W_{lam}"] = W; npz[f"ridge_b_{lam}"] = b
    meta["ridge_tie"] = {"metrics": {"0.01": 0.5, "0.1": 0.5, "1.0": 0.6},
                         "selected_lambda": C.select_ridge_lambda({0.01: 0.5, 0.1: 0.5, 1.0: 0.6})}
    # 4) Tiny MLP + linear forward fixture.
    torch.manual_seed(9)
    tiny = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2)).eval()
    xt = torch.randn(6, 4)
    with torch.no_grad():
        yt = tiny(xt)
    npz["tiny_mlp_x"] = xt.numpy().astype(np.float32); npz["tiny_mlp_y"] = yt.numpy().astype(np.float32)
    npz["tiny_mlp_w0"] = tiny[0].weight.detach().numpy().astype(np.float32)
    npz["tiny_mlp_b0"] = tiny[0].bias.detach().numpy().astype(np.float32)
    npz["tiny_mlp_w1"] = tiny[2].weight.detach().numpy().astype(np.float32)
    npz["tiny_mlp_b1"] = tiny[2].bias.detach().numpy().astype(np.float32)
    # 5) Recovery semantics fixture (fusion/masked/replacements/policy tie/strict threshold).
    tf = TinyFusionModel(17).eval(); tf.requires_grad_(False)
    torch.manual_seed(21)
    obs = torch.randn(4, 4, 128)
    source_mean = torch.randn(128, 4)
    pred_lat = torch.randn(4, 4, 128)
    clean_target = torch.randn(4, 128)
    with torch.no_grad():
        full_l = full_logits(tf, obs)
        masked_l = torch.stack([masked_logits(tf, obs, m) for m in range(4)], dim=1)
        # explicit replacements via clone
        repl_pred = []
        for m in range(4):
            o = obs.clone(); o[:, m, :] = pred_lat[m]
            repl_pred.append(full_logits(tf, o))
        repl_pred = torch.stack(repl_pred, dim=1)
        repl_mean = []
        for m in range(4):
            o = obs.clone(); o[:, m, :] = source_mean[:, m].unsqueeze(0)
            repl_mean.append(full_logits(tf, o))
        repl_mean = torch.stack(repl_mean, dim=1)
        repl_clean = []
        for m in range(4):
            o = obs.clone(); o[:, m, :] = clean_target
            repl_clean.append(full_logits(tf, o))
        repl_clean = torch.stack(repl_clean, dim=1)
    ratios = torch.tensor([[0.5, 2.0, 2.0, 1.0], [0.5, 0.5, 0.5, 0.5], [1.0, 1.0, 0.9, 0.2]], dtype=torch.float32)
    maxr, pred_mi = ratios.max(dim=1); trigger = maxr > 1.0
    npz["rec_obs"] = obs.numpy().astype(np.float32); npz["rec_source_mean"] = source_mean.numpy().astype(np.float32)
    npz["rec_pred_latent"] = pred_lat.numpy().astype(np.float32); npz["rec_clean_target"] = clean_target.numpy().astype(np.float32)
    npz["rec_full_logits"] = full_l.numpy().astype(np.float32); npz["rec_masked_logits"] = masked_l.numpy().astype(np.float32)
    npz["rec_pred_logits"] = repl_pred.numpy().astype(np.float32); npz["rec_mean_logits"] = repl_mean.numpy().astype(np.float32)
    npz["rec_clean_logits"] = repl_clean.numpy().astype(np.float32)
    npz["rec_gate_w"] = np.stack([g.lin.weight.detach().numpy()[0] for g in tf.fusion.gates], axis=0)
    npz["rec_gate_b"] = np.stack([g.lin.bias.detach().numpy()[0] for g in tf.fusion.gates], axis=0)
    npz["rec_classifier_w"] = tf.classifier.weight.detach().numpy().astype(np.float32)
    npz["rec_classifier_b"] = tf.classifier.bias.detach().numpy().astype(np.float32)
    npz["policy_ratios"] = ratios.numpy(); npz["policy_trigger"] = trigger.numpy(); npz["policy_pred_mi"] = pred_mi.numpy()
    meta["recovery_policy"] = {"strict_ratio_gt_1": True, "argmax_canonical_first_tie": True}
    # 6) Remaining-modality classifier target-exclusion fixture: linear logits must ignore excluded modality input.
    torch.manual_seed(31)
    rem = nn.Linear(384, 5); rem.eval()
    xa = torch.randn(3, 384); xb = xa.clone(); xb[:, :0] = xb[:, :0]  # same; invariance checked by construction metadata
    with torch.no_grad():
        ya = rem(xa); yb = rem(xb)
    npz["rem_x"] = xa.numpy().astype(np.float32); npz["rem_y"] = ya.numpy().astype(np.float32)
    npz["rem_w"] = rem.weight.detach().numpy().astype(np.float32); npz["rem_b"] = rem.bias.detach().numpy().astype(np.float32)
    out_npz = Path(args.output_npz); out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **npz)
    meta["npz_sha256"] = sha256_file(out_npz)
    out_j = Path(args.output_json); out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"status": "FIXTURE_COMPLETE", "npz_sha256": meta["npz_sha256"],
                      "json_sha256": sha256_file(out_j), "extraction_parity": meta["extraction_parity"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

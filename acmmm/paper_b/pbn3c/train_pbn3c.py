#!/usr/bin/env python3
"""PB-N3C temporal backbone training (frozen 20-epoch final-checkpoint protocol)."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import hashlib
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from pbn3c_model import TemporalBackbone, state_dict_cpu  # noqa: E402
from pbn3c_data import (  # noqa: E402
    PBN3C_PRIV, TRAINING_REGIMES, age_inputs_from_mask, load_normalization,
    load_standardized, make_training_mask, rotations,
)
from pbn3b_data import CAMPAIGN_SPEC, EXPECTED_T, load_campaign_spec, sha256_file  # noqa: E402


def set_determinism():
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.rotation not in (0, 1, 2, 3) or args.seed not in (2027, 2028, 2029):
        raise ValueError("invalid rotation/seed")
    set_determinism()
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    spec = load_campaign_spec()
    rot = rotations()[args.rotation]
    ids = sorted(rot["backbone_train"], key=lambda s: int(s.split("_")[1]))
    norm = load_normalization(args.rotation)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    model = TemporalBackbone().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, foreach=False)
    # Load standardized arrays onto device once for backbone-training participants.
    data = {}
    for p in ids:
        ai = load_standardized(args.rotation, p, "inertial")
        av = load_standardized(args.rotation, p, "visual")
        from pbn3b_data import WearDevRepository
        lab = WearDevRepository().get_labels(p).astype(np.int64, copy=True)
        data[p] = {
            "inertial": torch.as_tensor(ai, dtype=torch.float32, device=dev),
            "visual": torch.as_tensor(av, dtype=torch.float32, device=dev),
            "labels": torch.as_tensor(lab, dtype=torch.long, device=dev),
        }
    rng = np.random.default_rng(np.random.SeedSequence([int(args.seed), int(args.rotation), 0x3C]))
    epoch_losses = []
    updates = 0
    t0 = time.time()
    max_epochs = int(args.max_epochs)
    for epoch in range(1, max_epochs + 1):
        order_idx = rng.permutation(len(ids))
        order = [ids[int(i)] for i in order_idx]
        ep_loss_sum = 0.0
        ep_rows = 0
        for p in order:
            regime_idx = int(rng.integers(0, len(TRAINING_REGIMES)))
            regime = TRAINING_REGIMES[regime_idx]
            T = EXPECTED_T[int(p.split("_")[1])]
            mask_np = make_training_mask(regime, T, rng)
            age_np = age_inputs_from_mask(mask_np).astype(np.float32)
            mask_t = torch.as_tensor(mask_np, dtype=torch.float32, device=dev)
            age_t = torch.as_tensor(age_np, dtype=torch.float32, device=dev)
            d = data[p]
            hidden = torch.zeros((1, 1, model.hidden_dim), dtype=torch.float32, device=dev)
            for s in range(0, T, 128):
                e = min(T, s + 128)
                L = e - s
                x = d["inertial"][s:e].unsqueeze(1)
                v = d["visual"][s:e].unsqueeze(1)
                # Training visual payloads are indexed only when mask=1 inside model.
                if regime == "full_visual":
                    v_input = v
                else:
                    v_input = v
                m = mask_t[s:e].unsqueeze(1)
                ag = age_t[s:e].unsqueeze(1)
                logits, h_new = model(x, v_input, m, ag, hidden)
                loss = F.cross_entropy(logits[:, 0, :], d["labels"][s:e], reduction="mean")
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss epoch {epoch} participant {p} chunk {s}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError("non-finite grad norm")
                opt.step()
                updates += 1
                hidden = h_new.detach()
                ep_loss_sum += float(loss.detach().cpu().item()) * L
                ep_rows += L
        epoch_losses.append(ep_loss_sum / ep_rows)
        print(f"epoch {epoch}/{max_epochs} loss {epoch_losses[-1]:.6f} updates {updates} elapsed {time.time()-t0:.1f}s", flush=True)
    elapsed = time.time() - t0
    if args.smoke:
        print("SMOKE_COMPLETE", {"updates": updates, "elapsed_s": elapsed, "epoch_losses": epoch_losses})
        return
    model_dir = os.path.join(PBN3C_PRIV, "models")
    os.makedirs(model_dir, exist_ok=True)
    ckpt_path = os.path.join(model_dir, f"rotation{args.rotation}_seed{args.seed}.pt")
    payload = {
        "schema": "cmj-pbn3c-model-checkpoint-v1",
        "state_dict": state_dict_cpu(model),
        "model_config": {"inertial_dim": 600, "visual_dim": 2048, "proj_dim": 128, "hidden_dim": 128, "num_classes": 19},
        "rotation": int(args.rotation), "seed": int(args.seed),
        "campaign_spec_sha256": sha256_file(CAMPAIGN_SPEC),
        "normalization_sha256": norm["sha256"],
        "epochs": max_epochs, "updates": int(updates),
        "final_epoch_loss": float(epoch_losses[-1]), "epoch_losses": [float(x) for x in epoch_losses],
        "backbone_train_participants": ids,
        "torch_version": torch.__version__,
        "device": str(dev),
        "cuda_device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
        "deterministic_algorithms": True,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "elapsed_seconds": float(elapsed),
        "regime_order_rng": "PCG64 SeedSequence([seed,rotation,60])",
    }
    torch.save(payload, ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)
    meta = {k: v for k, v in payload.items() if k != "state_dict"}
    meta["checkpoint_sha256"] = ckpt_sha
    meta["checkpoint_bytes"] = os.path.getsize(ckpt_path)
    with open(os.path.join(model_dir, f"rotation{args.rotation}_seed{args.seed}_meta.json"), "w") as f:
        json.dump(meta, f, indent=2); f.write("\n")
    print("SAVED", ckpt_path, "sha", ckpt_sha, "bytes", os.path.getsize(ckpt_path), "elapsed", elapsed, flush=True)


if __name__ == "__main__":
    main()

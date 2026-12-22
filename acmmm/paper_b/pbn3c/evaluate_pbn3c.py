#!/usr/bin/env python3
"""Evaluate frozen PB-N3C checkpoint on rotation evaluation group (inertial-only/full-visual)."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import json
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from pbn3c_model import TemporalBackbone  # noqa: E402
from pbn3c_rollout import forward_sequence_no_delay  # noqa: E402
from pbn3c_metrics import evaluate_logits  # noqa: E402
from pbn3c_data import PBN3C_PRIV, load_standardized, make_full_visual_mask, make_inertial_only_mask, rotations  # noqa: E402
from pbn3b_data import EXPECTED_T, WearDevRepository, sha256_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ckpt_path = os.path.join(PBN3C_PRIV, "models", f"rotation{args.rotation}_seed{args.seed}.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = TemporalBackbone(**ckpt["model_config"]).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    rot = rotations()[args.rotation]
    repo = WearDevRepository()
    per_participant = {}
    t0 = time.time()
    for schedule in ("inertial_only", "full_visual"):
        for p in rot["evaluation"]:
            T = EXPECTED_T[int(p.split("_")[1])]
            inertial = load_standardized(args.rotation, p, "inertial")
            visual = load_standardized(args.rotation, p, "visual")
            labels = repo.get_labels(p)
            mask = make_inertial_only_mask(T) if schedule == "inertial_only" else make_full_visual_mask(T)
            tp0 = time.time()
            logits, _ = forward_sequence_no_delay(model, inertial, visual, mask, chunk_rows=128)
            rollout_s = max(1e-9, time.time() - tp0)
            logit_dir = os.path.join(PBN3C_PRIV, "metrics", "logits")
            os.makedirs(logit_dir, exist_ok=True)
            np.save(os.path.join(logit_dir, f"rotation{args.rotation}_seed{args.seed}_{schedule}_{p}.npy"), logits.astype(np.float32, copy=False))
            met = evaluate_logits(logits, labels, keep_len=T)
            visual_count = int(mask.sum())
            met.update({
                "participant": p, "rotation": args.rotation, "seed": args.seed, "schedule": schedule,
                "T": T, "visual_count": visual_count,
                "visual_reads_per_1000_rows": 1000.0 * visual_count / T,
                "visual_acquisition_rate": visual_count / T,
                "throughput_rows_per_second": T / rollout_s,
            })
            per_participant[(schedule, p)] = met
    out_dir = os.path.join(PBN3C_PRIV, "metrics")
    os.makedirs(out_dir, exist_ok=True)
    agg = {}
    for schedule in ("inertial_only", "full_visual"):
        mets = [per_participant[(schedule, p)] for p in rot["evaluation"]]
        agg[schedule] = {
            "participant_mean_macro_f1_19": float(np.mean([m["macro_f1_19"] for m in mets])),
            "participant_mean_foreground_macro_f1_18": float(np.mean([m["foreground_macro_f1_18"] for m in mets])),
            "participant_mean_ce": float(np.mean([m["ce"] for m in mets])),
            "participant_mean_accuracy": float(np.mean([m["accuracy"] for m in mets])),
            "participant_mean_visual_reads_per_1000_rows": float(np.mean([m["visual_reads_per_1000_rows"] for m in mets])),
            "n_eval_participants": len(mets),
        }
    private = {
        "schema": "cmj-pbn3c-eval-private-v1", "rotation": args.rotation, "seed": args.seed,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "evaluation_group": rot["evaluation"], "per_participant": list(per_participant.values()),
        "aggregate": agg, "elapsed_seconds": time.time() - t0,
        "device": str(dev), "cuda_device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
    }
    with open(os.path.join(out_dir, f"eval_rotation{args.rotation}_seed{args.seed}.json"), "w") as f:
        json.dump(private, f, indent=2); f.write("\n")
    print("EVAL_DONE", args.rotation, args.seed, agg, "elapsed", private["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()

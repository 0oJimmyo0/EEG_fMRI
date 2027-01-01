#!/usr/bin/env python3
"""PB-NEURO-1B Task 1/2 matched fixed linear readouts (sharded by run)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_1A = _HERE.parent / "pbneuro1a"
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import pbneuro1b_common as B  # noqa: E402
import pbneuro1a_common as A  # noqa: E402


def predict_logits(model, device, feats, batch_size=2048):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, feats.shape[0], batch_size):
            z = model(feats[i:i + batch_size].to(device))
            outs.append(z.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO1B_PROTOCOL_FROZEN.json"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    t0 = time.time()
    B.verify_protocol_1b(Path(args.protocol))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("PB-NEURO-1B linear training requires CUDA GPU job")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    ids = A.split_subject_ids()
    splits = ("source_train", "validation", "dev_test")
    offsets = {sp: A.load_offsets_and_counts(sp, ids[sp])[2] for sp in splits}
    labels_src = A.load_concat_labels("source_train", ids["source_train"]).astype(np.int64)
    labels_val = A.load_concat_labels("validation", ids["validation"]).astype(np.int64)
    disc = {sp: A.load_discontinuity_concat(sp, ids[sp]) for sp in splits}
    out_root = B.PRIVATE_OUT / "runs"
    (B.PRIVATE_OUT / "receipts").mkdir(parents=True, exist_ok=True)
    records = []
    Ns = int(labels_src.shape[0])
    bs = int(B.LINEAR_CFG["batch_size"])
    for ck in B.CHECKPOINT_SEEDS:
        tc = time.time()
        # Base 1A-style history components (lags 1-2 and 3-8) for task 1
        stdx = {sp: B.load_std_embeddings(ck, sp) for sp in splits}
        base = {}
        for sp in splits:
            f = A.build_history_features(stdx[sp], disc[sp], offsets[sp])
            base[sp] = {
                "current": torch.from_numpy(stdx[sp].reshape(-1, 512).astype(np.float32)).to(device),
                "summaries": torch.from_numpy(f["summaries"].astype(np.float32)).to(device),
                "avail": torch.from_numpy(f["avail"].astype(np.float32)).to(device),
            }
            del f
        # Cumulative bases for task 2
        cum_bases = {}
        for sp in splits:
            cum_bases[sp] = B.build_cumulative_bases(stdx[sp], disc[sp], offsets[sp], ks=B.TASK2_K)
        labels_src_t = torch.from_numpy(labels_src).to(device)
        torch.cuda.empty_cache()
        for arm_idx, arm in enumerate(B.LINEAR_ARMS):
            if arm_idx % args.num_shards != args.shard:
                continue
            # assemble features for this arm and checkpoint
            if arm in B.T1_ARMS:
                mask = B.task1_mask_array(arm)
                feats = {sp: B.apply_mask_features_torch(base[sp]["current"], base[sp]["summaries"],
                                                          base[sp]["avail"], mask, device) for sp in splits}
            elif arm in B.T2_ARMS:
                mask = B.task2_mask_array(arm)
                k = int(arm.split("_")[0][1:])
                feats = {sp: B.assemble_cumulative_feature_torch(base[sp]["current"], cum_bases[sp][k], mask, device)
                         for sp in splits}
            else:
                raise RuntimeError(f"unknown arm {arm}")
            for ps in B.PROBE_SEEDS:
                run_dir = out_root / f"ckpt_{ck}" / f"probe_seed_{ps}" / arm
                done = all((run_dir / n).is_file() for n in ("model.pt", "predictions.npz", "meta.json"))
                if done:
                    meta = json.loads((run_dir / "meta.json").read_text())
                    if meta.get("arm") == arm and meta.get("checkpoint_seed") == ck and meta.get("probe_seed") == ps:
                        records.append({"arm": arm, "checkpoint_seed": ck, "probe_seed": ps,
                                        "skipped_existing": True, "selected_epoch": meta["selected_epoch"],
                                        "best_val_primary_f1": meta["best_val_primary_f1"]})
                        continue
                tr = time.time()
                torch.manual_seed(int(ps))
                model = B.LinearProbe().to(device)
                if B.param_count_module(model) != 7765:
                    raise RuntimeError("unexpected linear parameter count")
                opt = torch.optim.AdamW(model.parameters(), lr=float(B.LINEAR_CFG["lr"]),
                                        betas=tuple(B.LINEAR_CFG["betas"]), eps=float(B.LINEAR_CFG["eps"]),
                                        weight_decay=float(B.LINEAR_CFG["weight_decay"]))
                epoch_scores = []
                best_score = -1.0
                best_epoch = -1
                best_state = None
                for epoch in range(1, int(B.LINEAR_CFG["max_epochs"]) + 1):
                    rng = np.random.Generator(np.random.PCG64(int(ps) * 1000 + epoch))
                    perm = rng.permutation(Ns).astype(np.int64)
                    model.train()
                    for start in range(0, Ns, bs):
                        idx = torch.from_numpy(perm[start:start + bs]).to(device)
                        logits = model(feats["source_train"][idx])
                        loss = F.cross_entropy(logits, labels_src_t[idx])
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    val_logits = predict_logits(model, device, feats["validation"])
                    val_probs = A.softmax_np(val_logits)
                    score = B.primary_val_score(val_probs, labels_val, offsets["validation"])
                    epoch_scores.append(float(score))
                    if score > best_score:
                        best_score = float(score)
                        best_epoch = int(epoch)
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(best_state, strict=True)
                model.eval()
                val_probs = A.softmax_np(predict_logits(model, device, feats["validation"]))
                dev_probs = A.softmax_np(predict_logits(model, device, feats["dev_test"]))
                run_dir.mkdir(parents=True, exist_ok=True)
                payload = {"arm": arm, "checkpoint_seed": int(ck), "probe_seed": int(ps),
                           "selected_epoch": int(best_epoch), "best_val_primary_f1": float(best_score),
                           "state_dict": best_state, "param_count": 7765,
                           "feature_kind": "task1_masked_fixed" if arm in B.T1_ARMS else "task2_cumulative",
                           "mask": [float(x) for x in (B.task1_mask_array(arm) if arm in B.T1_ARMS else B.task2_mask_array(arm))]}
                if arm in B.T2_ARMS:
                    payload["K"] = int(arm.split("_")[0][1:])
                    payload["mode"] = arm.split("_")[1]
                torch.save(payload, run_dir / "model.pt")
                np.savez(run_dir / "predictions.npz", val_probs=val_probs, dev_probs=dev_probs)
                meta = {"arm": arm, "checkpoint_seed": int(ck), "probe_seed": int(ps),
                        "selected_epoch": int(best_epoch), "best_val_primary_f1": float(best_score),
                        "epoch_val_primary_f1": epoch_scores, "param_count": 7765,
                        "elapsed_s": float(time.time() - tr)}
                (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
                records.append({"arm": arm, "checkpoint_seed": ck, "probe_seed": ps,
                                "skipped_existing": False, "selected_epoch": int(best_epoch),
                                "best_val_primary_f1": float(best_score),
                                "model_sha256": B.sha256_file(run_dir / "model.pt"),
                                "pred_sha256": B.sha256_file(run_dir / "predictions.npz")})
                print(f"[linear shard {args.shard} ck {ck} seed {ps} {arm}] ep={best_epoch} val={best_score:.6f} {time.time()-tr:.1f}s", flush=True)
            del feats
            torch.cuda.empty_cache()
        print(f"[linear shard {args.shard} checkpoint {ck}] elapsed={time.time()-tc:.1f}s", flush=True)
        del base, cum_bases, stdx, labels_src_t
        torch.cuda.empty_cache()
    rec = {
        "schema": "pbneuro1b-linear-training-shard-receipt-v1",
        "shard": int(args.shard), "num_shards": int(args.num_shards),
        "generated_utc": B.utcnow(), "elapsed_s": float(time.time() - t0),
        "device": torch.cuda.get_device_name(0),
        "gpu_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "refreshed_runs": len(records), "records": records,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in B.LINEAR_CFG.items()},
    }
    (B.PRIVATE_OUT / "receipts" / f"linear_shard_{args.shard}_receipt.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({"status": "LINEAR_SHARD_COMPLETE", "shard": args.shard,
                      "runs": len(records), "elapsed_s": rec["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()

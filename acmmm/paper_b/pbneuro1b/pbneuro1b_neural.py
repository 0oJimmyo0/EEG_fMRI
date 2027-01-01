#!/usr/bin/env python3
"""PB-NEURO-1B Task 3 compact causal neural baselines + current-only MLP control."""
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
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import pbneuro1b_common as B  # noqa: E402
import pbneuro1a_common as A  # noqa: E402


def eval_sequence_probs(model, device, std_x_t, lag_idx_t, lag_avail_t, batch_size=512):
    model.eval()
    N = int(std_x_t.shape[0])
    outs = []
    with torch.no_grad():
        for i in range(0, N, batch_size):
            idx = torch.arange(i, min(i + batch_size, N), device=device, dtype=torch.long)
            seq = B.gather_sequences_torch(std_x_t, lag_idx_t, lag_avail_t, idx)
            outs.append(model(seq).detach().cpu().numpy().astype(np.float32))
    return A.softmax_np(np.concatenate(outs, axis=0))


def eval_mlp_probs(model, device, cur_t, batch_size=2048):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, int(cur_t.shape[0]), batch_size):
            outs.append(model(cur_t[i:i + batch_size]).detach().cpu().numpy().astype(np.float32))
    return A.softmax_np(np.concatenate(outs, axis=0))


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
        raise RuntimeError("PB-NEURO-1B neural training requires CUDA GPU job")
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
    lag_idx = {}
    lag_avail = {}
    for sp in splits:
        li, la = B.build_lag_index_availability(disc[sp], offsets[sp], max_lag=B.MAX_LAG)
        lag_idx[sp] = torch.from_numpy(li).to(device)
        lag_avail[sp] = torch.from_numpy(la.astype(np.bool_)).to(device)
    out_root = B.PRIVATE_OUT / "runs"
    (B.PRIVATE_OUT / "receipts").mkdir(parents=True, exist_ok=True)
    records = []
    Ns = int(labels_src.shape[0])
    bs = int(B.NEURAL_CFG["batch_size"])
    for ck_idx, ck in enumerate(B.CHECKPOINT_SEEDS):
        stdx_np = {sp: B.load_std_embeddings(ck, sp) for sp in splits}
        stdx_t = {sp: torch.from_numpy(stdx_np[sp].astype(np.float32)).to(device) for sp in splits}
        cur_t = {sp: stdx_t[sp].reshape(stdx_t[sp].shape[0], 512) for sp in splits}
        labels_src_t = torch.from_numpy(labels_src).to(device)
        for ps_idx, ps in enumerate(B.PROBE_SEEDS):
            for name_idx, name in enumerate(B.NEW_NEURAL_ARMS):
                global_idx = ck_idx * (len(B.PROBE_SEEDS) * len(B.NEW_NEURAL_ARMS)) + \
                             ps_idx * len(B.NEW_NEURAL_ARMS) + name_idx
                if global_idx % args.num_shards != args.shard:
                    continue
                run_dir = out_root / f"ckpt_{ck}" / f"probe_seed_{ps}" / name
                if all((run_dir / n).is_file() for n in ("model.pt", "predictions.npz", "meta.json")):
                    meta = json.loads((run_dir / "meta.json").read_text())
                    if meta.get("arm") == name and meta.get("checkpoint_seed") == ck and meta.get("probe_seed") == ps:
                        records.append({"arm": name, "checkpoint_seed": ck, "probe_seed": ps,
                                        "skipped_existing": True, "selected_epoch": meta["selected_epoch"],
                                        "best_val_primary_f1": meta["best_val_primary_f1"],
                                        "param_count": meta.get("param_count")})
                        continue
                tr = time.time()
                torch.manual_seed(int(ps))
                model = B.model_for_name(name).to(device)
                pc = B.param_count_module(model)
                opt = torch.optim.AdamW(model.parameters(), lr=float(B.NEURAL_CFG["lr"]),
                                        betas=tuple(B.NEURAL_CFG["betas"]), eps=float(B.NEURAL_CFG["eps"]),
                                        weight_decay=float(B.NEURAL_CFG["weight_decay"]))
                epoch_scores = []
                best_score = -1.0
                best_epoch = -1
                best_state = None
                for epoch in range(1, int(B.NEURAL_CFG["max_epochs"]) + 1):
                    rng = np.random.Generator(np.random.PCG64(int(ps) * 1000 + epoch))
                    perm = rng.permutation(Ns).astype(np.int64)
                    model.train()
                    for start in range(0, Ns, bs):
                        idx = torch.from_numpy(perm[start:start + bs]).to(device)
                        if name == "MLP":
                            logits = model(cur_t["source_train"][idx])
                        else:
                            seq = B.gather_sequences_torch(stdx_t["source_train"], lag_idx["source_train"],
                                                           lag_avail["source_train"], idx)
                            logits = model(seq)
                        loss = F.cross_entropy(logits, labels_src_t[idx])
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    if name == "MLP":
                        val_probs = eval_mlp_probs(model, device, cur_t["validation"])
                    else:
                        val_probs = eval_sequence_probs(model, device, stdx_t["validation"],
                                                        lag_idx["validation"], lag_avail["validation"])
                    score = B.primary_val_score(val_probs, labels_val, offsets["validation"])
                    epoch_scores.append(float(score))
                    if score > best_score:
                        best_score = float(score)
                        best_epoch = int(epoch)
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(best_state, strict=True)
                model.eval()
                if name == "MLP":
                    val_probs = eval_mlp_probs(model, device, cur_t["validation"])
                    dev_probs = eval_mlp_probs(model, device, cur_t["dev_test"])
                else:
                    val_probs = eval_sequence_probs(model, device, stdx_t["validation"],
                                                    lag_idx["validation"], lag_avail["validation"])
                    dev_probs = eval_sequence_probs(model, device, stdx_t["dev_test"],
                                                    lag_idx["dev_test"], lag_avail["dev_test"])
                run_dir.mkdir(parents=True, exist_ok=True)
                payload = {"arm": name, "checkpoint_seed": int(ck), "probe_seed": int(ps),
                           "selected_epoch": int(best_epoch), "best_val_primary_f1": float(best_score),
                           "state_dict": best_state, "param_count": int(pc),
                           "input_kind": "current_flat_512" if name == "MLP" else "sequence_516_len33"}
                torch.save(payload, run_dir / "model.pt")
                np.savez(run_dir / "predictions.npz", val_probs=val_probs, dev_probs=dev_probs)
                meta = {"arm": name, "checkpoint_seed": int(ck), "probe_seed": int(ps),
                        "selected_epoch": int(best_epoch), "best_val_primary_f1": float(best_score),
                        "epoch_val_primary_f1": epoch_scores, "param_count": int(pc),
                        "input_kind": payload["input_kind"], "elapsed_s": float(time.time() - tr)}
                (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
                records.append({"arm": name, "checkpoint_seed": ck, "probe_seed": ps,
                                "skipped_existing": False, "selected_epoch": int(best_epoch),
                                "best_val_primary_f1": float(best_score), "param_count": int(pc),
                                "model_sha256": B.sha256_file(run_dir / "model.pt"),
                                "pred_sha256": B.sha256_file(run_dir / "predictions.npz")})
                print(f"[neural shard {args.shard} {name} ck {ck} seed {ps}] ep={best_epoch} val={best_score:.6f} params={pc} {time.time()-tr:.1f}s", flush=True)
                del model, best_state
                torch.cuda.empty_cache()
        del stdx_np, stdx_t, cur_t, labels_src_t
        torch.cuda.empty_cache()
    rec = {
        "schema": "pbneuro1b-neural-training-shard-receipt-v1",
        "shard": int(args.shard), "num_shards": int(args.num_shards),
        "generated_utc": B.utcnow(), "elapsed_s": float(time.time() - t0),
        "device": torch.cuda.get_device_name(0),
        "gpu_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "records": records,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in B.NEURAL_CFG.items()},
        "param_counts": {"GRU": 143925, "TCN": 138165, "Attention": 130965, "MLP": 132613},
    }
    (B.PRIVATE_OUT / "receipts" / f"neural_shard_{args.shard}_receipt.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({"status": "NEURAL_SHARD_COMPLETE", "shard": args.shard, "runs": len(records),
                      "elapsed_s": rec["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""PB-NEURO-1A frozen probe training and validation-only selection."""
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
_CMJ0B = _HERE.parent / "cmj0b"
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if str(_CMJ0B) not in sys.path:
    sys.path.insert(0, str(_CMJ0B))

import pbneuro1a_common as C  # noqa: E402


def primary_val_score(probs: np.ndarray, labels: np.ndarray, offsets: np.ndarray) -> float:
    pred = probs.argmax(1).astype(np.int64)
    vals = []
    for si in range(len(offsets) - 1):
        a, b = int(offsets[si]), int(offsets[si + 1])
        vals.append(C.subject_metrics_bundle(labels[a:b], pred[a:b], probs[a:b])["primary_subject_macro_f1"])
    return float(np.mean(vals))


def predict_logits(model, tensors, batch_size=2048):
    current_flat, summaries_flat, avail, eeg_current = tensors
    model.eval()
    outs = []
    N = int(current_flat.shape[0])
    with torch.no_grad():
        for i in range(0, N, batch_size):
            logits = model(current_flat[i:i + batch_size], summaries_flat[i:i + batch_size],
                           avail[i:i + batch_size], eeg_current[i:i + batch_size])
            outs.append(logits.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def make_tensors(feats, device):
    current = feats["current"]
    N = int(current.shape[0])
    return (
        torch.from_numpy(current.reshape(N, 512)).to(device),
        torch.from_numpy(feats["summaries"].reshape(N, 1024)).to(device),
        torch.from_numpy(feats["avail"]).to(device),
        torch.from_numpy(current[:, 0, :]).to(device),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO1A_PROTOCOL_FROZEN.json"))
    ap.add_argument("--emb-dir", default=str(C.PRIVATE_OUT / "embeddings"))
    ap.add_argument("--out-dir", default=str(C.PRIVATE_OUT / "runs"))
    args = ap.parse_args()
    t0 = time.time()
    C.verify_protocol(Path(args.protocol))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("PB-NEURO-1A training requires CUDA GPU job")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()

    ids = C.split_subject_ids()
    splits = ("source_train", "validation", "dev_test")
    offsets = {sp: C.load_offsets_and_counts(sp, ids[sp])[2] for sp in splits}
    labels_src = C.load_concat_labels("source_train", ids["source_train"]).astype(np.int64)
    labels_val = C.load_concat_labels("validation", ids["validation"]).astype(np.int64)
    disc = {sp: C.load_discontinuity_concat(sp, ids[sp]) for sp in splits}
    disc_any = {sp: np.any(disc[sp] > 0, axis=1).astype(bool) for sp in splits}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    param_counts = {arm: C.model_param_count(arm) for arm in C.LEARNED_ARMS}
    run_records = []

    for ckpt_seed in C.CHECKPOINT_SEEDS:
        tc = time.time()
        ck_npz = np.load(Path(args.emb_dir) / f"checkpoint_{ckpt_seed}.npz")
        stats = np.load(Path(args.emb_dir) / f"standardization_{ckpt_seed}.npz")
        mean, std = stats["mean"], stats["std"]
        feats_t = {}
        tensors = {}
        for sp in splits:
            emb = ck_npz[f"emb_{sp}"]
            std_x = C.standardize(emb, mean, std)
            feats = C.build_history_features(std_x, disc[sp], offsets[sp])
            tensors[sp] = make_tensors(feats, device)
            del emb, std_x, feats
            torch.cuda.empty_cache()
        labels_src_t = torch.from_numpy(labels_src).to(device)
        Ns = int(labels_src.shape[0])
        for probe_seed in C.PROBE_SEEDS:
            for arm in C.LEARNED_ARMS:
                tr = time.time()
                torch.manual_seed(int(probe_seed))
                model = C.ProbeModel(arm).to(device)
                if sum(p.numel() for p in model.parameters()) != param_counts[arm]:
                    raise RuntimeError("parameter count mismatch")
                opt = torch.optim.AdamW(model.parameters(), lr=float(C.TRAIN_CFG["lr"]),
                                        betas=tuple(C.TRAIN_CFG["betas"]), eps=float(C.TRAIN_CFG["eps"]),
                                        weight_decay=float(C.TRAIN_CFG["weight_decay"]))
                bs = int(C.TRAIN_CFG["batch_size"])
                epoch_scores = []
                best_score = -1.0
                best_epoch = -1
                best_state = None
                for epoch in range(1, int(C.TRAIN_CFG["max_epochs"]) + 1):
                    rng = np.random.Generator(np.random.PCG64(int(probe_seed) * 1000 + epoch))
                    perm = rng.permutation(Ns).astype(np.int64)
                    model.train()
                    for start in range(0, Ns, bs):
                        idx = torch.from_numpy(perm[start:start + bs]).to(device)
                        logits = model(tensors["source_train"][0][idx], tensors["source_train"][1][idx],
                                       tensors["source_train"][2][idx], tensors["source_train"][3][idx])
                        loss = F.cross_entropy(logits, labels_src_t[idx])
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    val_logits = predict_logits(model, tensors["validation"])
                    val_probs = C.softmax_np(val_logits)
                    score = primary_val_score(val_probs, labels_val, offsets["validation"])
                    epoch_scores.append(float(score))
                    if score > best_score:
                        best_score = float(score)
                        best_epoch = int(epoch)
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(best_state, strict=True)
                model.eval()
                val_probs = C.softmax_np(predict_logits(model, tensors["validation"]))
                dev_probs = C.softmax_np(predict_logits(model, tensors["dev_test"]))
                run_dir = out_dir / f"ckpt_{ckpt_seed}" / f"probe_seed_{probe_seed}" / arm
                run_dir.mkdir(parents=True, exist_ok=True)
                model_payload = {
                    "arm": arm, "checkpoint_seed": int(ckpt_seed), "probe_seed": int(probe_seed),
                    "selected_epoch": int(best_epoch), "best_val_primary_f1": float(best_score),
                    "state_dict": best_state, "param_count": int(param_counts[arm]),
                }
                torch.save(model_payload, run_dir / "model.pt")
                np.savez(run_dir / "predictions.npz", val_probs=val_probs, dev_probs=dev_probs)
                meta = {
                    "arm": arm, "checkpoint_seed": int(ckpt_seed), "probe_seed": int(probe_seed),
                    "selected_epoch": int(best_epoch), "best_val_primary_f1": float(best_score),
                    "epoch_val_primary_f1": epoch_scores, "param_count": int(param_counts[arm]),
                    "elapsed_s": float(time.time() - tr),
                }
                (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
                run_records.append({"checkpoint_seed": int(ckpt_seed), "probe_seed": int(probe_seed),
                                    "arm": arm, "selected_epoch": int(best_epoch),
                                    "best_val_primary_f1": float(best_score),
                                    "param_count": int(param_counts[arm]),
                                    "model_sha256": C.sha256_file(run_dir / "model.pt"),
                                    "pred_sha256": C.sha256_file(run_dir / "predictions.npz")})
                if arm == "C":
                    # P arm: causal probability EMA with validation-selected current weight.
                    best_alpha = None
                    best_alpha_score = -1.0
                    alpha_scores = {}
                    for alpha in C.ALPHAS:
                        vp = C.apply_ema(val_probs, offsets["validation"], disc_any["validation"], float(alpha))
                        sc = primary_val_score(vp, labels_val, offsets["validation"])
                        alpha_scores[str(alpha)] = float(sc)
                        if sc >= best_alpha_score:
                            best_alpha_score = float(sc)
                            best_alpha = float(alpha)
                    p_val = C.apply_ema(val_probs, offsets["validation"], disc_any["validation"], best_alpha)
                    p_dev = C.apply_ema(dev_probs, offsets["dev_test"], disc_any["dev_test"], best_alpha)
                    p_dir = out_dir / f"ckpt_{ckpt_seed}" / f"probe_seed_{probe_seed}" / "P"
                    p_dir.mkdir(parents=True, exist_ok=True)
                    np.savez(p_dir / "predictions.npz", val_probs=p_val, dev_probs=p_dev)
                    pmeta = {
                        "arm": "P", "checkpoint_seed": int(ckpt_seed), "probe_seed": int(probe_seed),
                        "base_arm": "C", "selected_epoch": int(best_epoch),
                        "selected_alpha": float(best_alpha),
                        "best_val_primary_f1": float(best_alpha_score),
                        "alpha_val_primary_f1": alpha_scores,
                        "param_count": int(param_counts["C"]),
                        "elapsed_s": float(time.time() - tr),
                    }
                    (p_dir / "meta.json").write_text(json.dumps(pmeta, indent=2))
                    run_records.append({"checkpoint_seed": int(ckpt_seed), "probe_seed": int(probe_seed),
                                        "arm": "P", "selected_epoch": int(best_epoch),
                                        "selected_alpha": float(best_alpha),
                                        "best_val_primary_f1": float(best_alpha_score),
                                        "param_count": int(param_counts["C"]),
                                        "pred_sha256": C.sha256_file(p_dir / "predictions.npz")})
                print(f"[ckpt {ckpt_seed} seed {probe_seed} arm {arm}] best_ep={best_epoch} val_f1={best_score:.6f} elapsed={time.time()-tr:.1f}s", flush=True)
        print(f"[checkpoint {ckpt_seed}] completed elapsed={time.time()-tc:.1f}s", flush=True)
        del tensors, labels_src_t
        torch.cuda.empty_cache()

    public_receipt = {
        "schema": "pbneuro1a-training-public-receipt-v1",
        "generated_utc": C.utcnow(),
        "elapsed_s": float(time.time() - t0),
        "device": torch.cuda.get_device_name(0),
        "gpu_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "training_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in C.TRAIN_CFG.items()},
        "checkpoint_seeds": list(C.CHECKPOINT_SEEDS),
        "probe_seeds": list(C.PROBE_SEEDS),
        "learned_arms": list(C.LEARNED_ARMS),
        "arms_evaluated": list(C.ARMS),
        "param_counts": {k: int(v) for k, v in param_counts.items()},
        "P_rule": "reuse selected C readout; causal probability EMA; validation-select current weight from [0.25,0.5,0.75,1], ties to larger alpha",
        "selection_rule": "best validation primary subject-macro F1 across 30 epochs; earliest epoch wins exact ties",
        "validation_only_selection": True,
        "dev_test_labels_loaded": False,
        "dev_test_predictions_saved": True,
        "n_runs": len(run_records),
        "selected_epoch_summary_by_arm": {
            arm: {
                "mean": float(np.mean([r["selected_epoch"] for r in run_records if r["arm"] == arm])),
                "min": int(min(r["selected_epoch"] for r in run_records if r["arm"] == arm)),
                "max": int(max(r["selected_epoch"] for r in run_records if r["arm"] == arm)),
            } for arm in (*C.LEARNED_ARMS, "P")
        },
        "best_val_f1_mean_by_arm": {
            arm: float(np.mean([r["best_val_primary_f1"] for r in run_records if r["arm"] == arm]))
            for arm in (*C.LEARNED_ARMS, "P")
        },
        "sealed_subjects_accessed": 0,
    }
    (C.PRIVATE_OUT / "receipts").mkdir(parents=True, exist_ok=True)
    private_receipt = {**public_receipt, "run_records": run_records}
    (C.PRIVATE_OUT / "receipts" / "training_private_receipt.json").write_text(json.dumps(private_receipt, indent=2))
    (C.PUBLIC_OUT / "PB_NEURO1A_TRAINING_RECEIPT.json").write_text(json.dumps(public_receipt, indent=2))
    print(json.dumps({"status": "TRAINING_COMPLETE", "n_runs": len(run_records), "elapsed_s": public_receipt["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()

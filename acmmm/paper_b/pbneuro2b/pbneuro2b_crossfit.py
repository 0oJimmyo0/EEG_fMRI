#!/usr/bin/env python3
"""PB-NEURO-2B Part 2: Symmetric 3-fold participant cross-fitting + full-source refit.

Head-level cross-fitting ONLY: frozen upstream CMJ-0B encoders saw the 90 source_train
participants during historical training (disclosed in protocol and report).
No held-out-fold early stopping or selection is used anywhere in this script.
"""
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
import pbneuro2b_common as C  # noqa: E402
import pbneuro1b_common as B  # noqa: E402
import pbneuro1a_common as A  # noqa: E402


def _eval_mlp(model, device, cur_t, batch_size=2048):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, int(cur_t.shape[0]), batch_size):
            outs.append(model(cur_t[i:i + batch_size]).detach().cpu().numpy().astype(np.float32))
    return A.softmax_np(np.concatenate(outs, axis=0))


def _eval_seq(model, device, std_x_t, lag_idx_t, lag_avail_t, eval_idx_np, batch_size=512):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(eval_idx_np), batch_size):
            idx = torch.from_numpy(eval_idx_np[i:i + batch_size]).to(device)
            seq = B.gather_sequences_torch(std_x_t, lag_idx_t, lag_avail_t, idx)
            outs.append(model(seq).detach().cpu().numpy().astype(np.float32))
    return A.softmax_np(np.concatenate(outs, axis=0))


def _train_neural_fixed(name: str, seed_tag: int, device, std_x_t, cur_t, lag_idx_t, lag_avail_t,
                        labels_t, train_idx_np: np.ndarray):
    cfg = C.EXPERT_NEURAL_CFG
    bs = int(cfg["batch_size"])
    epochs = int(cfg["epochs"])
    torch.manual_seed(int(seed_tag))
    model = B.model_for_name(name).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["lr"]),
        betas=tuple(cfg["betas"]),
        eps=float(cfg["eps"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    n_tr = len(train_idx_np)
    for ep in range(1, epochs + 1):
        rng = np.random.Generator(np.random.PCG64(int(seed_tag) * 1000 + ep))
        perm = train_idx_np[rng.permutation(n_tr)]
        model.train()
        for start in range(0, n_tr, bs):
            idx = torch.from_numpy(perm[start:start + bs]).to(device)
            if name == "MLP":
                logits = model(cur_t[idx])
            else:
                seq = B.gather_sequences_torch(std_x_t, lag_idx_t, lag_avail_t, idx)
                logits = model(seq)
            loss = F.cross_entropy(logits, labels_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model


def _train_linear_mod_fixed(mod_idx: int, seed_tag: int, device, std_x_t, labels_t, train_idx_np: np.ndarray):
    cfg = C.EXPERT_LINEAR_CFG
    bs = int(cfg["batch_size"])
    epochs = int(cfg["epochs"])
    torch.manual_seed(int(seed_tag))
    model = C.LinearModalityHead(in_dim=128, n_classes=5).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["lr"]),
        betas=tuple(cfg["betas"]),
        eps=float(cfg["eps"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    xm = std_x_t[:, mod_idx, :]  # (N, 128)
    n_tr = len(train_idx_np)
    for ep in range(1, epochs + 1):
        rng = np.random.Generator(np.random.PCG64(int(seed_tag) * 1000 + ep))
        perm = train_idx_np[rng.permutation(n_tr)]
        model.train()
        for start in range(0, n_tr, bs):
            idx = torch.from_numpy(perm[start:start + bs]).to(device)
            logits = model(xm[idx])
            loss = F.cross_entropy(logits, labels_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model


def _eval_linear_mod(model, device, std_x_t, mod_idx: int, eval_idx_np: np.ndarray, batch_size=4096):
    model.eval()
    xm = std_x_t[:, mod_idx, :]
    outs = []
    with torch.no_grad():
        for i in range(0, len(eval_idx_np), batch_size):
            idx = torch.from_numpy(eval_idx_np[i:i + batch_size]).to(device)
            outs.append(model(xm[idx]).detach().cpu().numpy().astype(np.float32))
    return A.softmax_np(np.concatenate(outs, axis=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO2B_PROTOCOL_FROZEN.json"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    t0 = time.time()
    C.verify_protocol_2b(Path(args.protocol))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("PB-NEURO-2B cross-fitting requires CUDA GPU job")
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
    disc = {sp: A.load_discontinuity_concat(sp, ids[sp]) for sp in splits}
    lag_idx = {}
    lag_avail = {}
    for sp in splits:
        li, la = B.build_lag_index_availability(disc[sp], offsets[sp], max_lag=C.MAX_LAG)
        lag_idx[sp] = torch.from_numpy(li).to(device)
        lag_avail[sp] = torch.from_numpy(la.astype(np.bool_)).to(device)

    folds = C.make_source_folds(ids["source_train"], num_folds=C.NUM_FOLDS, seed=C.FOLD_SPLIT_SEED)
    fold_ep = C.fold_epoch_ids(ids["source_train"], offsets["source_train"], folds)
    Ns = int(labels_src.shape[0])
    Nv = int(offsets["validation"][-1])
    Nd = int(offsets["dev_test"][-1])
    all_src_idx = np.arange(Ns, dtype=np.int64)
    all_val_idx = np.arange(Nv, dtype=np.int64)
    all_dev_idx = np.arange(Nd, dtype=np.int64)

    out_root = C.PRIVATE_OUT / "crossfit"
    out_root.mkdir(parents=True, exist_ok=True)
    (C.PRIVATE_OUT / "receipts").mkdir(parents=True, exist_ok=True)
    folds_path = out_root / "folds.json"
    if not folds_path.is_file():
        folds_path.write_text(json.dumps({
            "schema": "pbneuro2b-source-folds-v1",
            "num_folds": C.NUM_FOLDS,
            "seed": C.FOLD_SPLIT_SEED,
            "fold_sizes": {str(f): len(v) for f, v in folds.items()},
            "folds": {str(f): v for f, v in folds.items()},
            "head_level_crossfit_only_disclosure": (
                "Frozen upstream CMJ-0B encoders saw source_train participants during historical training; "
                "cross-fitting is strictly at the downstream expert-head and standardization level."
            ),
        }, indent=2))

    labels_src_t = torch.from_numpy(labels_src).to(device)
    records = []

    for ck_idx, ck in enumerate(C.CHECKPOINT_SEEDS):
        emb_npz = np.load(C.ONEA_PRIVATE / "embeddings" / f"checkpoint_{ck}.npz")
        raw_src = emb_npz["emb_source_train"].astype(np.float32)
        raw_val = emb_npz["emb_validation"].astype(np.float32)
        raw_dev = emb_npz["emb_dev_test"].astype(np.float32)
        for ps_idx, ps in enumerate(C.PROBE_SEEDS):
            gidx = ck_idx * len(C.PROBE_SEEDS) + ps_idx
            if gidx % args.num_shards != args.shard:
                continue
            bdir = out_root / f"ckpt_{ck}" / f"probe_seed_{ps}"
            preds_path = bdir / "expert_preds.npz"
            meta_path = bdir / "meta.json"
            if preds_path.is_file() and meta_path.is_file():
                meta = json.loads(meta_path.read_text())
                if meta.get("checkpoint_seed") == ck and meta.get("probe_seed") == ps:
                    records.append({"checkpoint_seed": ck, "probe_seed": ps, "skipped_existing": True})
                    continue

            tb = time.time()
            bdir.mkdir(parents=True, exist_ok=True)
            oof_C = np.zeros((Ns, 5), dtype=np.float32)
            oof_GRU = np.zeros((Ns, 5), dtype=np.float32)
            oof_TCN = np.zeros((Ns, 5), dtype=np.float32)
            oof_mod = np.zeros((Ns, 4, 5), dtype=np.float32)

            # Symmetric 3-fold OOF training & prediction
            for f in range(C.NUM_FOLDS):
                fdir = bdir / f"fold_{f}"
                fdir.mkdir(parents=True, exist_ok=True)
                tr_idx = np.flatnonzero(fold_ep != f).astype(np.int64)
                va_idx = np.flatnonzero(fold_ep == f).astype(np.int64)

                # Fold-local standardization strictly on in-fold training epochs
                mean_f, std_f = A.compute_source_stats(raw_src[tr_idx])
                np.savez(fdir / "std_stats.npz", mean=mean_f, std=std_f, fold=int(f), n_train=int(len(tr_idx)))
                std_src_f = A.standardize(raw_src, mean_f, std_f)
                std_src_t = torch.from_numpy(std_src_f).to(device)
                cur_src_t = std_src_t.reshape(Ns, 512)

                seed_base = int(ps) * 10 + int(f)
                states = {}
                for name, oof_arr, offset_s in (
                    ("MLP", oof_C, 0),
                    ("GRU", oof_GRU, 1),
                    ("TCN", oof_TCN, 2),
                ):
                    m = _train_neural_fixed(
                        name, seed_base * 10 + offset_s, device,
                        std_src_t, cur_src_t, lag_idx["source_train"], lag_avail["source_train"],
                        labels_src_t, tr_idx,
                    )
                    if name == "MLP":
                        oof_arr[va_idx] = _eval_mlp(m, device, cur_src_t[torch.from_numpy(va_idx).to(device)])
                    else:
                        oof_arr[va_idx] = _eval_seq(m, device, std_src_t, lag_idx["source_train"],
                                                    lag_avail["source_train"], va_idx)
                    states[name] = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                    del m

                for mi, mname in enumerate(C.MODALITY_HEADS):
                    mh = _train_linear_mod_fixed(mi, seed_base * 10 + 3 + mi, device, std_src_t, labels_src_t, tr_idx)
                    oof_mod[va_idx, mi, :] = _eval_linear_mod(mh, device, std_src_t, mi, va_idx)
                    states[f"MOD_{mname}"] = {k: v.detach().cpu().clone() for k, v in mh.state_dict().items()}
                    del mh

                torch.save({"checkpoint_seed": int(ck), "probe_seed": int(ps), "fold": int(f),
                            "n_train": int(len(tr_idx)), "n_oof": int(len(va_idx)), "states": states},
                           fdir / "experts.pt")
                del std_src_t, cur_src_t, states
                torch.cuda.empty_cache()

            # Full-source refit for validation and dev_test inference (same fixed schedules)
            rdir = bdir / "refit_full"
            rdir.mkdir(parents=True, exist_ok=True)
            mean_full, std_full = A.compute_source_stats(raw_src)
            np.savez(rdir / "std_stats.npz", mean=mean_full, std=std_full, fold=-1, n_train=Ns)
            std_src_full = torch.from_numpy(A.standardize(raw_src, mean_full, std_full)).to(device)
            std_val_full = torch.from_numpy(A.standardize(raw_val, mean_full, std_full)).to(device)
            std_dev_full = torch.from_numpy(A.standardize(raw_dev, mean_full, std_full)).to(device)
            cur_src_full = std_src_full.reshape(Ns, 512)
            cur_val_full = std_val_full.reshape(Nv, 512)
            cur_dev_full = std_dev_full.reshape(Nd, 512)

            val_out = {}
            dev_out = {}
            states_refit = {}
            refit_seed_base = int(ps) * 10 + 9
            for name, offset_s in (("MLP", 0), ("GRU", 1), ("TCN", 2)):
                m = _train_neural_fixed(
                    name, refit_seed_base * 10 + offset_s, device,
                    std_src_full, cur_src_full, lag_idx["source_train"], lag_avail["source_train"],
                    labels_src_t, all_src_idx,
                )
                if name == "MLP":
                    val_out[name] = _eval_mlp(m, device, cur_val_full)
                    dev_out[name] = _eval_mlp(m, device, cur_dev_full)
                else:
                    val_out[name] = _eval_seq(m, device, std_val_full, lag_idx["validation"],
                                              lag_avail["validation"], all_val_idx)
                    dev_out[name] = _eval_seq(m, device, std_dev_full, lag_idx["dev_test"],
                                              lag_avail["dev_test"], all_dev_idx)
                states_refit[name] = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                del m

            val_mod = np.zeros((Nv, 4, 5), dtype=np.float32)
            dev_mod = np.zeros((Nd, 4, 5), dtype=np.float32)
            for mi, mname in enumerate(C.MODALITY_HEADS):
                mh = _train_linear_mod_fixed(mi, refit_seed_base * 10 + 3 + mi, device,
                                             std_src_full, labels_src_t, all_src_idx)
                val_mod[:, mi, :] = _eval_linear_mod(mh, device, std_val_full, mi, all_val_idx)
                dev_mod[:, mi, :] = _eval_linear_mod(mh, device, std_dev_full, mi, all_dev_idx)
                states_refit[f"MOD_{mname}"] = {k: v.detach().cpu().clone() for k, v in mh.state_dict().items()}
                del mh

            torch.save({"checkpoint_seed": int(ck), "probe_seed": int(ps), "fold": -1,
                        "n_train": Ns, "states": states_refit}, rdir / "experts.pt")

            # Save aligned OOF + refit expert probabilities atomically
            tmp_preds = bdir / "expert_preds.tmp.npz"
            np.savez(
                tmp_preds,
                fold_id=fold_ep,
                oof_C=oof_C, oof_GRU=oof_GRU, oof_TCN=oof_TCN, oof_mod=oof_mod,
                val_C=val_out["MLP"], val_GRU=val_out["GRU"], val_TCN=val_out["TCN"], val_mod=val_mod,
                dev_C=dev_out["MLP"], dev_GRU=dev_out["GRU"], dev_TCN=dev_out["TCN"], dev_mod=dev_mod,
            )
            tmp_preds.replace(preds_path)

            # Quick OOF & val F1 diagnostics (for receipts only, NOT used for selection)
            meta = {
                "checkpoint_seed": int(ck),
                "probe_seed": int(ps),
                "oof_acc": {
                    "C": float(np.mean(oof_C.argmax(1) == labels_src)),
                    "GRU": float(np.mean(oof_GRU.argmax(1) == labels_src)),
                    "TCN": float(np.mean(oof_TCN.argmax(1) == labels_src)),
                    **{f"MOD_{m}": float(np.mean(oof_mod[:, i].argmax(1) == labels_src))
                       for i, m in enumerate(C.MODALITY_HEADS)},
                },
                "preds_sha256": C.sha256_file(preds_path),
                "refit_pt_sha256": C.sha256_file(rdir / "experts.pt"),
                "elapsed_s": float(time.time() - tb),
            }
            meta_path.write_text(json.dumps(meta, indent=2))
            records.append({"checkpoint_seed": ck, "probe_seed": ps, "skipped_existing": False,
                            "oof_acc": meta["oof_acc"], "elapsed_s": meta["elapsed_s"]})
            print(
                f"[crossfit shard {args.shard} ck {ck} seed {ps}] "
                f"oof_acc C={meta['oof_acc']['C']:.4f} GRU={meta['oof_acc']['GRU']:.4f} "
                f"TCN={meta['oof_acc']['TCN']:.4f} EEG={meta['oof_acc']['MOD_EEG']:.4f} "
                f"({meta['elapsed_s']:.1f}s)",
                flush=True,
            )
            del std_src_full, std_val_full, std_dev_full, cur_src_full, cur_val_full, cur_dev_full, states_refit
            torch.cuda.empty_cache()

    rec = {
        "schema": "pbneuro2b-crossfit-shard-receipt-v1",
        "shard": int(args.shard),
        "num_shards": int(args.num_shards),
        "generated_utc": C.utcnow(),
        "elapsed_s": float(time.time() - t0),
        "device": torch.cuda.get_device_name(0),
        "gpu_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "records": records,
    }
    (C.PRIVATE_OUT / "receipts" / f"crossfit_shard_{args.shard}_receipt.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({"status": "CROSSFIT_SHARD_COMPLETE", "shard": args.shard,
                      "bundles": len(records), "elapsed_s": rec["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()

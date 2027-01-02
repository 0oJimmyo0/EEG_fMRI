#!/usr/bin/env python3
"""PB-NEURO-2C Part 1: Strong expert training with early stopping & nested 3-fold OOF.

Outer 3-fold split (30/30/30) matches 2B.
Within each outer training fold (60 participants), an inner participant-disjoint
45/15 split selects training duration (selected_epoch) by inner-val primary macro-F1,
then the expert is refit on the full 60 outer-train participants for selected_epoch epochs.
Outer held-out participants are NEVER used for selection.
Final experts are trained on all 90 source_train participants and early-stopped on validation 20.
Raw logits (not only probabilities) are saved for downstream temperature scaling.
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
import pbneuro2c_common as C  # noqa: E402
import pbneuro2b_common as P2B  # noqa: E402
import pbneuro1b_common as B  # noqa: E402
import pbneuro1a_common as A  # noqa: E402


def _eval_mlp_logits(model, device, cur_t, eval_idx_np, batch_size=2048):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(eval_idx_np), batch_size):
            idx = torch.from_numpy(eval_idx_np[i:i + batch_size]).to(device)
            outs.append(model(cur_t[idx]).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def _eval_seq_logits(model, device, std_x_t, lag_idx_t, lag_avail_t, eval_idx_np, batch_size=512):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(eval_idx_np), batch_size):
            idx = torch.from_numpy(eval_idx_np[i:i + batch_size]).to(device)
            seq = B.gather_sequences_torch(std_x_t, lag_idx_t, lag_avail_t, idx)
            outs.append(model(seq).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def _eval_mod_logits(model, device, std_x_t, mod_idx: int, eval_idx_np, batch_size=4096):
    model.eval()
    xm = std_x_t[:, mod_idx, :]
    outs = []
    with torch.no_grad():
        for i in range(0, len(eval_idx_np), batch_size):
            idx = torch.from_numpy(eval_idx_np[i:i + batch_size]).to(device)
            outs.append(model(xm[idx]).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def _val_primary_f1_subset(logits, labels_all, eval_idx_np, offsets_all):
    probs = A.softmax_np(logits)
    pred = probs.argmax(1).astype(np.int64)
    # Build participant groups matching canonical order
    pos_map = {int(g): p for p, g in enumerate(eval_idx_np)}
    vals = []
    for si in range(len(offsets_all) - 1):
        a, b = int(offsets_all[si]), int(offsets_all[si + 1])
        if a in pos_map:
            p0 = pos_map[a]
            p1 = p0 + (b - a)
            vals.append(A.subject_metrics_bundle(labels_all[a:b], pred[p0:p1], probs[p0:p1])["primary_subject_macro_f1"])
    return float(np.mean(vals))


def _train_neural_select(name: str, seed: int, device, std_x_t, cur_t, lag_idx_t, lag_avail_t,
                         labels_t, train_idx, val_idx, labels_val_all, offsets_val_all,
                         max_epochs: int | None = None, select_on_val: bool = True,
                         eval_std_x_t=None, eval_cur_t=None, eval_lag_idx_t=None, eval_lag_avail_t=None):
    cfg = C.EXPERT_NEURAL_CFG
    bs = int(cfg["batch_size"])
    epochs = int(max_epochs if max_epochs is not None else cfg["max_epochs"])
    torch.manual_seed(int(seed))
    model = B.model_for_name(name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), betas=tuple(cfg["betas"]),
                            eps=float(cfg["eps"]), weight_decay=float(cfg["weight_decay"]))
    ex = std_x_t if eval_std_x_t is None else eval_std_x_t
    ec = cur_t if eval_cur_t is None else eval_cur_t
    eli = lag_idx_t if eval_lag_idx_t is None else eval_lag_idx_t
    ela = lag_avail_t if eval_lag_avail_t is None else eval_lag_avail_t
    n_tr = len(train_idx)
    best_score = -1.0
    best_ep = epochs
    best_state = None
    curve = []
    for ep in range(1, epochs + 1):
        rng = np.random.Generator(np.random.PCG64(int(seed) * 1000 + ep))
        perm = train_idx[rng.permutation(n_tr)]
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
        if select_on_val:
            if name == "MLP":
                vl = _eval_mlp_logits(model, device, ec, val_idx)
            else:
                vl = _eval_seq_logits(model, device, ex, eli, ela, val_idx)
            sc = _val_primary_f1_subset(vl, labels_val_all, val_idx, offsets_val_all)
            curve.append(float(sc))
            if sc > best_score:
                best_score = float(sc)
                best_ep = int(ep)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if select_on_val:
        model.load_state_dict(best_state, strict=True)
    else:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.eval()
    return model, best_state, int(best_ep), float(best_score), curve


def _train_mod_select(mod_idx: int, seed: int, device, std_x_t, labels_t, train_idx, val_idx,
                      labels_val_all, offsets_val_all, max_epochs: int | None = None,
                      select_on_val: bool = True, eval_std_x_t=None):
    cfg = C.EXPERT_LINEAR_CFG
    bs = int(cfg["batch_size"])
    epochs = int(max_epochs if max_epochs is not None else cfg["max_epochs"])
    torch.manual_seed(int(seed))
    model = P2B.LinearModalityHead(128, 5).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), betas=tuple(cfg["betas"]),
                            eps=float(cfg["eps"]), weight_decay=float(cfg["weight_decay"]))
    xm = std_x_t[:, mod_idx, :]
    ex = std_x_t if eval_std_x_t is None else eval_std_x_t
    n_tr = len(train_idx)
    best_score = -1.0
    best_ep = epochs
    best_state = None
    curve = []
    for ep in range(1, epochs + 1):
        rng = np.random.Generator(np.random.PCG64(int(seed) * 1000 + ep))
        perm = train_idx[rng.permutation(n_tr)]
        model.train()
        for start in range(0, n_tr, bs):
            idx = torch.from_numpy(perm[start:start + bs]).to(device)
            logits = model(xm[idx])
            loss = F.cross_entropy(logits, labels_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if select_on_val:
            vl = _eval_mod_logits(model, device, ex, mod_idx, val_idx)
            sc = _val_primary_f1_subset(vl, labels_val_all, val_idx, offsets_val_all)
            curve.append(float(sc))
            if sc > best_score:
                best_score = float(sc)
                best_ep = int(ep)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if select_on_val:
        model.load_state_dict(best_state, strict=True)
    else:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.eval()
    return model, best_state, int(best_ep), float(best_score), curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO2C_PROTOCOL_FROZEN.json"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="Run only first bundle (ck=2027, seed=42) to verify shapes/timing")
    args = ap.parse_args()
    t0 = time.time()
    if not args.smoke:
        C.verify_protocol_2c(Path(args.protocol))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()

    ids = A.split_subject_ids()
    splits = ("source_train", "validation", "dev_test")
    offsets = {sp: A.load_offsets_and_counts(sp, ids[sp])[2] for sp in splits}
    labels = {sp: A.load_concat_labels(sp, ids[sp]).astype(np.int64) for sp in splits}
    disc = {sp: A.load_discontinuity_concat(sp, ids[sp]) for sp in splits}
    lag_idx, lag_avail = {}, {}
    for sp in splits:
        li, la = B.build_lag_index_availability(disc[sp], offsets[sp], max_lag=B.MAX_LAG)
        lag_idx[sp] = torch.from_numpy(li).to(device)
        lag_avail[sp] = torch.from_numpy(la.astype(np.bool_)).to(device)

    outer_folds, nested = C.make_nested_folds(ids["source_train"])
    fold_ep = P2B.fold_epoch_ids(ids["source_train"], offsets["source_train"], outer_folds)
    Ns = int(labels["source_train"].shape[0])
    Nv = int(offsets["validation"][-1])
    Nd = int(offsets["dev_test"][-1])
    all_src_idx = np.arange(Ns, dtype=np.int64)
    all_val_idx = np.arange(Nv, dtype=np.int64)
    all_dev_idx = np.arange(Nd, dtype=np.int64)

    out_root = C.PRIVATE_OUT / "experts"
    out_root.mkdir(parents=True, exist_ok=True)
    (C.PRIVATE_OUT / "receipts").mkdir(parents=True, exist_ok=True)
    folds_path = out_root / "nested_folds.json"
    if not folds_path.is_file():
        folds_path.write_text(json.dumps({
            "schema": "pbneuro2c-nested-folds-v1",
            "outer_seed": C.OUTER_FOLD_SEED,
            "inner_seed_base": C.INNER_SPLIT_SEED_BASE,
            "outer_folds": {str(f): v for f, v in outer_folds.items()},
            "nested": {str(f): v for f, v in nested.items()},
            "head_level_crossfit_only_disclosure": (
                "Frozen upstream CMJ-0B encoders saw source_train participants during historical training; "
                "validation informed historical checkpoint selection. Cross-fitting is head-level only."
            ),
        }, indent=2))

    labels_src_t = torch.from_numpy(labels["source_train"]).to(device)
    records = []
    pairs = [(ck, ps) for ck in C.CHECKPOINT_SEEDS for ps in C.PROBE_SEEDS]
    if args.smoke:
        pairs = pairs[:1]

    for gidx, (ck, ps) in enumerate(pairs):
        if gidx % args.num_shards != args.shard:
            continue
        bdir = out_root / f"ckpt_{ck}" / f"probe_seed_{ps}"
        logits_path = bdir / "expert_logits.npz"
        meta_path = bdir / "meta.json"
        if not args.smoke and logits_path.is_file() and meta_path.is_file():
            records.append({"checkpoint_seed": ck, "probe_seed": ps, "skipped_existing": True})
            continue

        tb = time.time()
        bdir.mkdir(parents=True, exist_ok=True)
        emb_npz = np.load(C.ONEA_PRIVATE / "embeddings" / f"checkpoint_{ck}.npz")
        raw_src = emb_npz["emb_source_train"].astype(np.float32)
        raw_val = emb_npz["emb_validation"].astype(np.float32)
        raw_dev = emb_npz["emb_dev_test"].astype(np.float32)

        oof_lC = np.zeros((Ns, 5), dtype=np.float32)
        oof_lGRU = np.zeros((Ns, 5), dtype=np.float32)
        oof_lTCN = np.zeros((Ns, 5), dtype=np.float32)
        oof_lmod = np.zeros((Ns, 4, 5), dtype=np.float32)
        inner_sel = {}
        inner_curves = {}

        # Nested outer 3-fold OOF
        for f in range(C.NUM_FOLDS):
            fdir = bdir / f"fold_{f}"
            fdir.mkdir(parents=True, exist_ok=True)
            in_tr = C.epoch_mask_for_subjects(ids["source_train"], offsets["source_train"], nested[f]["inner_train"])
            in_va = C.epoch_mask_for_subjects(ids["source_train"], offsets["source_train"], nested[f]["inner_val"])
            out_tr = C.epoch_mask_for_subjects(ids["source_train"], offsets["source_train"], nested[f]["outer_train"])
            out_va = C.epoch_mask_for_subjects(ids["source_train"], offsets["source_train"], nested[f]["outer_val"])

            # Inner-train-only standardization for duration selection
            m_in, s_in = A.compute_source_stats(raw_src[in_tr])
            np.savez(fdir / "std_inner.npz", mean=m_in, std=s_in, n_train=int(len(in_tr)))
            std_in_t = torch.from_numpy(A.standardize(raw_src, m_in, s_in)).to(device)
            cur_in_t = std_in_t.reshape(Ns, 512)

            # Outer-train-only standardization for outer refit & OOF inference
            m_out, s_out = A.compute_source_stats(raw_src[out_tr])
            np.savez(fdir / "std_outer.npz", mean=m_out, std=s_out, n_train=int(len(out_tr)))
            std_out_t = torch.from_numpy(A.standardize(raw_src, m_out, s_out)).to(device)
            cur_out_t = std_out_t.reshape(Ns, 512)

            seed_base = int(ps) * 10 + int(f)
            f_sel = {}
            f_curves = {}
            states = {}
            for name, oof_arr, soff in (("MLP", oof_lC, 0), ("GRU", oof_lGRU, 1), ("TCN", oof_lTCN, 2)):
                sd = seed_base * 10 + soff
                m_tmp, _, sel_ep, sel_sc, crv = _train_neural_select(
                    name, sd, device, std_in_t, cur_in_t, lag_idx["source_train"], lag_avail["source_train"],
                    labels_src_t, in_tr, in_va, labels["source_train"], offsets["source_train"],
                    select_on_val=True,
                )
                del m_tmp
                f_sel[name] = {"selected_epoch": sel_ep, "inner_val_f1": sel_sc}
                f_curves[name] = crv
                # Refit on complete outer training fold (60 subjects) for EXACTLY sel_ep epochs
                m_ref, st_ref, _, _, _ = _train_neural_select(
                    name, sd, device, std_out_t, cur_out_t, lag_idx["source_train"], lag_avail["source_train"],
                    labels_src_t, out_tr, out_va, labels["source_train"], offsets["source_train"],
                    max_epochs=sel_ep, select_on_val=False,
                )
                if name == "MLP":
                    oof_arr[out_va] = _eval_mlp_logits(m_ref, device, cur_out_t, out_va)
                else:
                    oof_arr[out_va] = _eval_seq_logits(m_ref, device, std_out_t, lag_idx["source_train"],
                                                       lag_avail["source_train"], out_va)
                states[name] = st_ref
                del m_ref

            for mi, mn in enumerate(C.MODALITY_HEADS):
                sd = seed_base * 10 + 3 + mi
                m_tmp, _, sel_ep, sel_sc, crv = _train_mod_select(
                    mi, sd, device, std_in_t, labels_src_t, in_tr, in_va,
                    labels["source_train"], offsets["source_train"], select_on_val=True,
                )
                del m_tmp
                f_sel[f"MOD_{mn}"] = {"selected_epoch": sel_ep, "inner_val_f1": sel_sc}
                f_curves[f"MOD_{mn}"] = crv
                m_ref, st_ref, _, _, _ = _train_mod_select(
                    mi, sd, device, std_out_t, labels_src_t, out_tr, out_va,
                    labels["source_train"], offsets["source_train"], max_epochs=sel_ep, select_on_val=False,
                )
                oof_lmod[out_va, mi, :] = _eval_mod_logits(m_ref, device, std_out_t, mi, out_va)
                states[f"MOD_{mn}"] = st_ref
                del m_ref

            inner_sel[str(f)] = f_sel
            inner_curves[str(f)] = f_curves
            torch.save({"checkpoint_seed": int(ck), "probe_seed": int(ps), "fold": int(f),
                        "inner_selected": f_sel, "states": states}, fdir / "experts.pt")
            del std_in_t, cur_in_t, std_out_t, cur_out_t, states
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Final experts: train on 90 source_train, select epoch on validation 20 (matches 1B recipe!)
        rdir = bdir / "final_full"
        rdir.mkdir(parents=True, exist_ok=True)
        m_full, s_full = A.compute_source_stats(raw_src)
        np.savez(rdir / "std_full.npz", mean=m_full, std=s_full, n_train=Ns)
        std_src_f = torch.from_numpy(A.standardize(raw_src, m_full, s_full)).to(device)
        std_val_f = torch.from_numpy(A.standardize(raw_val, m_full, s_full)).to(device)
        std_dev_f = torch.from_numpy(A.standardize(raw_dev, m_full, s_full)).to(device)
        cur_src_f = std_src_f.reshape(Ns, 512)
        cur_val_f = std_val_f.reshape(Nv, 512)
        cur_dev_f = std_dev_f.reshape(Nd, 512)

        final_sel = {}
        final_curves = {}
        states_final = {}
        val_l, dev_l = {}, {}
        for name in ("MLP", "GRU", "TCN"):
            # Use exact 1B paired seed (ps) for MLP/GRU/TCN parity verification against 1B!
            m_fin, st_fin, sel_ep, sel_sc, crv = _train_neural_select(
                name, int(ps), device, std_src_f, cur_src_f, lag_idx["source_train"], lag_avail["source_train"],
                labels_src_t, all_src_idx, all_val_idx, labels["validation"], offsets["validation"],
                select_on_val=True, eval_std_x_t=std_val_f, eval_cur_t=cur_val_f,
                eval_lag_idx_t=lag_idx["validation"], eval_lag_avail_t=lag_avail["validation"],
            )
            final_sel[name] = {"selected_epoch": sel_ep, "val_primary_f1": sel_sc}
            final_curves[name] = crv
            states_final[name] = st_fin
            if name == "MLP":
                val_l[name] = _eval_mlp_logits(m_fin, device, cur_val_f, all_val_idx)
                dev_l[name] = _eval_mlp_logits(m_fin, device, cur_dev_f, all_dev_idx)
            else:
                val_l[name] = _eval_seq_logits(m_fin, device, std_val_f, lag_idx["validation"],
                                               lag_avail["validation"], all_val_idx)
                dev_l[name] = _eval_seq_logits(m_fin, device, std_dev_f, lag_idx["dev_test"],
                                               lag_avail["dev_test"], all_dev_idx)
            del m_fin

        val_lmod = np.zeros((Nv, 4, 5), dtype=np.float32)
        dev_lmod = np.zeros((Nd, 4, 5), dtype=np.float32)
        for mi, mn in enumerate(C.MODALITY_HEADS):
            m_fin, st_fin, sel_ep, sel_sc, crv = _train_mod_select(
                mi, int(ps) * 10 + mi, device, std_src_f, labels_src_t, all_src_idx, all_val_idx,
                labels["validation"], offsets["validation"], select_on_val=True, eval_std_x_t=std_val_f,
            )
            final_sel[f"MOD_{mn}"] = {"selected_epoch": sel_ep, "val_primary_f1": sel_sc}
            final_curves[f"MOD_{mn}"] = crv
            states_final[f"MOD_{mn}"] = st_fin
            val_lmod[:, mi, :] = _eval_mod_logits(m_fin, device, std_val_f, mi, all_val_idx)
            dev_lmod[:, mi, :] = _eval_mod_logits(m_fin, device, std_dev_f, mi, all_dev_idx)
            del m_fin

        torch.save({"checkpoint_seed": int(ck), "probe_seed": int(ps),
                    "final_selected": final_sel, "states": states_final}, rdir / "experts.pt")

        tmp = bdir / "expert_logits.tmp.npz"
        np.savez(
            tmp,
            fold_id=fold_ep,
            oof_logits_C=oof_lC, oof_logits_GRU=oof_lGRU, oof_logits_TCN=oof_lTCN, oof_logits_mod=oof_lmod,
            val_logits_C=val_l["MLP"], val_logits_GRU=val_l["GRU"], val_logits_TCN=val_l["TCN"], val_logits_mod=val_lmod,
            dev_logits_C=dev_l["MLP"], dev_logits_GRU=dev_l["GRU"], dev_logits_TCN=dev_l["TCN"], dev_logits_mod=dev_lmod,
        )
        tmp.replace(logits_path)

        meta = {
            "checkpoint_seed": int(ck), "probe_seed": int(ps),
            "inner_selected": inner_sel, "inner_curves": inner_curves,
            "final_selected": final_sel, "final_curves": final_curves,
            "logits_sha256": C.sha256_file(logits_path),
            "elapsed_s": float(time.time() - tb),
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        records.append({"checkpoint_seed": ck, "probe_seed": ps, "skipped_existing": False,
                        "final_selected": final_sel, "elapsed_s": meta["elapsed_s"]})
        print(
            f"[2c-experts sh{args.shard} ck{ck} s{ps}] "
            f"val_f1 C={final_sel['MLP']['val_primary_f1']:.4f}(ep{final_sel['MLP']['selected_epoch']}) "
            f"GRU={final_sel['GRU']['val_primary_f1']:.4f}(ep{final_sel['GRU']['selected_epoch']}) "
            f"TCN={final_sel['TCN']['val_primary_f1']:.4f}(ep{final_sel['TCN']['selected_epoch']}) "
            f"({meta['elapsed_s']:.1f}s)",
            flush=True,
        )
        del std_src_f, std_val_f, std_dev_f, cur_src_f, cur_val_f, cur_dev_f, states_final
        if device.type == "cuda":
            torch.cuda.empty_cache()

    rec = {
        "schema": "pbneuro2c-experts-shard-receipt-v1",
        "shard": int(args.shard), "num_shards": int(args.num_shards),
        "smoke": bool(args.smoke), "generated_utc": C.utcnow(),
        "elapsed_s": float(time.time() - t0),
        "records": records,
    }
    if not args.smoke:
        (C.PRIVATE_OUT / "receipts" / f"experts_shard_{args.shard}_receipt.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({"status": "EXPERTS_SHARD_COMPLETE", "shard": args.shard,
                      "bundles": len(records), "elapsed_s": rec["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()

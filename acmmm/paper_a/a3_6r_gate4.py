"""A3-6R Gate 4: controlled noise-sensitivity audit (preserve original A3-4R).

Modes:
  train --seed S --device cuda:0 --shard-idx i --num-shards n
  analyze : CPU aggregate/inference for all noise conditions (via a3_6r_analyze)

Design frozen in A3_6R_FROZEN_PROTOCOL.json:
  HIST_REPLAY : seed42, M0/M1, sigma {0,1,2}, Task_A/B, NL_ADD/CONCAT (24 cells x 2 lr)
  OCC_SHARED  : occurrence i.i.d. Gaussian, base tensors shared across sigma,
                x_noisy = x_clean + sigma*z (historical marginal variance inflation)
  IMG_SHARED  : image-level base N(0,1) vector per image id, shared across
                occurrences/modalities/sigma; x_noisy(row)=x_clean(row)+sigma*z_img[id]
  STDVAR      : OCC_SHARED / sqrt(1+sigma^2), standardized marginal variance
  all new conditions: CoMM B8190, mappings M0/M1, tasks A/B, models NL_ADD/CONCAT,
                sigmas {0,1,2}, all five frozen SEEDS.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(WORKTREE, "acmmm/paper_a") not in sys.path:
    sys.path.insert(0, os.path.join(WORKTREE, "acmmm/paper_a"))
import a3_6r_common as COM  # noqa: E402

STAGE = COM.A36R_STAGE
G4_DIR = os.path.join(STAGE, "gate4")
WEIGHT_DIR = os.path.join(STAGE, "weights_gate4")
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
PROTO_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_6R_FROZEN_PROTOCOL.json")

LR_GRID = [1e-3, 3e-3]
G4_SIGMAS = [0.0, 1.0, 2.0]
NEW_CONDS = ("OCC_SHARED", "IMG_SHARED", "STDVAR")
MAPPINGS = ("M0_contig", "M1_strided")
TASKS = ("Task_A", "Task_B")
MODELS = ("NL_ADD", "CONCAT")


def build_model(d_in: int, h: int, n_cls: int, method: str):
    """Exact A3-4R architecture/constructor."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    def enc():
        return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, h), nn.GELU())

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.method = method
            self.e1 = enc()
            self.e2 = enc()
            if method == "NL_ADD":
                self.h1 = nn.Linear(h, n_cls)
                self.h2 = nn.Linear(h, n_cls)
            else:
                self.trunk = nn.Sequential(nn.Linear(2 * h, h), nn.GELU())
                self.cls_head = nn.Linear(h, n_cls)
                if method in ("MASKED_GKL", "INTACT_GKL"):
                    self.logvar_head = nn.Linear(h, n_cls)

        def forward_logits(self, x1, x2):
            z1 = F.layer_norm(self.e1(x1), (self.e1[-2].out_features,))
            z2 = F.layer_norm(self.e2(x2), (self.e2[-2].out_features,))
            if self.method == "NL_ADD":
                return self.h1(z1) + self.h2(z2)
            return self.cls_head(self.trunk(torch.cat([z1, z2], dim=-1)))

        def training_loss(self, x1, x2, y, pen_w: float, p_destroy: float, mask_gen):
            if self.method in ("NL_ADD", "CONCAT") or pen_w == 0.0:
                return F.cross_entropy(self.forward_logits(x1, x2), y)
            raise ValueError(self.method)

    return M()


def load_comm_clean(seed: int, mp: str):
    pool = COM.POOL_MAP[seed]
    feat = np.load(os.path.join(COM.COMM_FEAT, pool, "resnet18_imagenet1k_v1_pooled_features.npz"))
    tr_x = feat["train_features"].astype(np.float32)
    te_x = feat["test_features"].astype(np.float32)
    mf = np.load(os.path.join(COM.COMM_MAN, f"perm_no_self_{pool}_{mp}.npz"))
    fit_imgs = mf["fit_imgs"]
    mu = tr_x[fit_imgs].mean(axis=0, keepdims=True)
    sd = np.maximum(tr_x[fit_imgs].std(axis=0, keepdims=True), 1e-6)
    Ztr_c = ((tr_x - mu) / sd).astype(np.float32)
    Zev_c = ((te_x - mu) / sd).astype(np.float32)
    idx = mf["idx_B8190"]
    clean = {
        "x1_tr": Ztr_c[mf["f1"][idx]],
        "x2_tr": Ztr_c[mf["f2"][idx]],
        "x1_vs": Ztr_c[mf["v1"]],
        "x2_vs": Ztr_c[mf["v2"]],
        "x1_ev": Zev_c[mf["e1"]],
        "x2_ev": Zev_c[mf["e2"]],
    }
    meta = {"mf": mf, "idx": idx, "Ztr_c": Ztr_c, "Zev_c": Zev_c,
            "n_train_images": tr_x.shape[0], "n_test_images": te_x.shape[0],
            "d_in": tr_x.shape[1]}
    return clean, meta


def task_labels(mf, idx, task):
    tm = COM.TASK_MATS[task]
    return (tm[mf["fb1"][idx], mf["fb2"][idx]],
            tm[mf["vb1"], mf["vb2"]],
            tm[mf["eb1"], mf["eb2"]])


def corrupt_hist(clean, mp: str, sigma: float):
    """Exact historical A3-4R occurrence-level RNG sequence."""
    rng = np.random.default_rng(20263500 + 42 * 97 + int(sigma * 100) + (0 if mp == "M0_contig" else 5000))
    def corrupt(X):
        return X if sigma == 0.0 else (X + rng.normal(0.0, sigma, size=X.shape).astype(np.float32))
    return {
        "x1_tr": corrupt(clean["x1_tr"]), "x2_tr": corrupt(clean["x2_tr"]),
        "x1_vs": corrupt(clean["x1_vs"]), "x2_vs": corrupt(clean["x2_vs"]),
        "x1_ev": corrupt(clean["x1_ev"]), "x2_ev": corrupt(clean["x2_ev"]),
    }


def shared_occ_bases(seed: int, mp: str, clean):
    rng = np.random.default_rng(20263600 + seed * 101 + (0 if mp == "M0_contig" else 5000))
    order = ("x1_tr", "x2_tr", "x1_vs", "x2_vs", "x1_ev", "x2_ev")
    return {k: rng.standard_normal(size=clean[k].shape).astype(np.float32) for k in order}


def corrupt_occ_stdvar(clean, bases, sigma: float, stdvar: bool):
    if sigma == 0.0:
        return {k: clean[k] for k in clean}
    s = np.float32(sigma)
    if not stdvar:
        return {k: (clean[k] + s * bases[k]).astype(np.float32) for k in clean}
    scale = np.float32(1.0 / math.sqrt(1.0 + sigma * sigma))
    return {k: ((clean[k] + s * bases[k]) * scale).astype(np.float32) for k in clean}


def image_bases(seed: int, mp: str, meta):
    rng = np.random.default_rng(20263700 + seed * 103 + (0 if mp == "M0_contig" else 7000))
    z_tr = rng.standard_normal((meta["n_train_images"], meta["d_in"])).astype(np.float32)
    z_te = rng.standard_normal((meta["n_test_images"], meta["d_in"])).astype(np.float32)
    return z_tr, z_te


def corrupt_img(meta, z_tr, z_te, sigma: float):
    if sigma == 0.0:
        mf, idx, Ztr_c, Zev_c = meta["mf"], meta["idx"], meta["Ztr_c"], meta["Zev_c"]
        return {
            "x1_tr": Ztr_c[mf["f1"][idx]], "x2_tr": Ztr_c[mf["f2"][idx]],
            "x1_vs": Ztr_c[mf["v1"]], "x2_vs": Ztr_c[mf["v2"]],
            "x1_ev": Zev_c[mf["e1"]], "x2_ev": Zev_c[mf["e2"]],
        }
    mf, idx, Ztr_c, Zev_c = meta["mf"], meta["idx"], meta["Ztr_c"], meta["Zev_c"]
    s = np.float32(sigma)
    f1i, f2i = mf["f1"][idx], mf["f2"][idx]
    v1, v2 = mf["v1"], mf["v2"]
    e1, e2 = mf["e1"], mf["e2"]
    return {
        "x1_tr": (Ztr_c[f1i] + s * z_tr[f1i]).astype(np.float32),
        "x2_tr": (Ztr_c[f2i] + s * z_tr[f2i]).astype(np.float32),
        "x1_vs": (Ztr_c[v1] + s * z_tr[v1]).astype(np.float32),
        "x2_vs": (Ztr_c[v2] + s * z_tr[v2]).astype(np.float32),
        "x1_ev": (Zev_c[e1] + s * z_te[e1]).astype(np.float32),
        "x2_ev": (Zev_c[e2] + s * z_te[e2]).astype(np.float32),
    }


def train_noise_cell(method: str, arrays, y_tr, y_vs, y_ev, run_seed: int, device,
                     record_history: bool = True):
    """Replicate A3-4R train_cell with identical RNG/optimizer/early-stop.

    Returns selected logits/scalars, selected-candidate per-epoch train/val
    curves, per-candidate summaries, and selected model state_dict.
    """
    import torch
    from torch.nn import functional as F

    x1_tr_t = torch.as_tensor(arrays["x1_tr"], dtype=torch.float32, device=device)
    x2_tr_t = torch.as_tensor(arrays["x2_tr"], dtype=torch.float32, device=device)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    x1_vs_t = torch.as_tensor(arrays["x1_vs"], dtype=torch.float32, device=device)
    x2_vs_t = torch.as_tensor(arrays["x2_vs"], dtype=torch.float32, device=device)
    y_vs_t = torch.as_tensor(y_vs, dtype=torch.long, device=device)
    x1_ev_t = torch.as_tensor(arrays["x1_ev"], dtype=torch.float32, device=device)
    x2_ev_t = torch.as_tensor(arrays["x2_ev"], dtype=torch.float32, device=device)
    n = x1_tr_t.shape[0]

    best_overall = float("inf")
    best_meta = {}
    best_state_disk = None
    best_history = []
    best_lev = None
    candidate_summaries = []
    for lr in LR_GRID:
        torch.manual_seed(run_seed)
        np.random.seed(run_seed)
        bgen = torch.Generator(device=device).manual_seed(run_seed + 100003)
        mgen = torch.Generator(device=device).manual_seed(run_seed + 200003)
        model = build_model(arrays["x1_tr"].shape[1], 64, 3, method=method).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
        best_va = float("inf"); best_state = None; best_ep = 0; bad = 0
        hist = []
        best_val_acc = 0.0
        for ep in range(1, 101):
            model.train()
            perm = torch.randperm(n, generator=bgen, device=device)
            for s in range(0, n, 256):
                idx = perm[s:s + 256]
                opt.zero_grad(set_to_none=True)
                loss = model.training_loss(x1_tr_t[idx], x2_tr_t[idx], y_tr_t[idx], 0.0, 0.20, mgen)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                va_logits = model.forward_logits(x1_vs_t, x2_vs_t)
                va_loss = float(F.cross_entropy(va_logits, y_vs_t).item())
                va_acc = float((va_logits.argmax(1) == y_vs_t).float().mean().item())
                if record_history:
                    tr_logits = model.forward_logits(x1_tr_t, x2_tr_t)
                    tr_loss = float(F.cross_entropy(tr_logits, y_tr_t).item())
                    tr_acc = float((tr_logits.argmax(1) == y_tr_t).float().mean().item())
                    hist.append({"epoch": ep, "train_nll": tr_loss, "train_acc": tr_acc,
                                 "val_sel_nll": va_loss, "val_sel_acc": va_acc})
            if va_loss < best_va - 1e-6:
                best_va = va_loss; best_ep = ep; best_val_acc = va_acc
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= 20:
                    break
        sel_row = hist[best_ep - 1] if record_history and 0 < best_ep <= len(hist) else {}
        candidate_summaries.append({
            "lr": float(lr), "pen": 0.0, "val_nll": float(best_va), "epoch": int(best_ep),
            "val_sel_acc": float(best_val_acc),
            "train_nll_at_selected": float(sel_row.get("train_nll", float("nan"))),
            "train_acc_at_selected": float(sel_row.get("train_acc", float("nan"))),
            "n_epochs_run": len(hist),
        })
        if best_va < best_overall:
            best_overall = best_va
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                best_lev = model.forward_logits(x1_ev_t, x2_ev_t).cpu().numpy().astype(np.float64)
            best_meta = {"lr": float(lr), "pen": 0.0, "epoch": int(best_ep), "val_nll": float(best_va),
                         "val_sel_acc": float(best_val_acc),
                         "train_nll_at_selected": float(sel_row.get("train_nll", float("nan"))),
                         "train_acc_at_selected": float(sel_row.get("train_acc", float("nan")))}
            best_state_disk = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_history = list(hist)
    raw = COM.eval_metrics_np(best_lev, y_ev)
    out = {
        "logits_ev": best_lev, "y_ev": y_ev,
        "raw_nll": float(raw["nll"]), "raw_acc": float(raw["acc"]),
        "raw_macro_f1": float(raw["macro_f1"]), "raw_ece": float(raw["ece"]),
        "lr": best_meta["lr"], "pen": 0.0, "epoch": best_meta["epoch"],
        "val_nll": best_meta["val_nll"], "val_sel_acc": best_meta["val_sel_acc"],
        "train_nll_at_selected": best_meta["train_nll_at_selected"],
        "train_acc_at_selected": best_meta["train_acc_at_selected"],
        "history_json": np.asarray(json.dumps(best_history)),
        "candidate_summary_json": np.asarray(json.dumps(candidate_summaries)),
    }
    return out, best_state_disk


def save_cell(path: str, extra: dict[str, Any], r: dict[str, Any], state=None, state_path: str | None = None):
    data = {**extra, **r}
    COM.save_npz_atomic(path, data)
    if state is not None and state_path is not None:
        import torch
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        tmp = state_path + ".tmp"
        torch.save({k: v.cpu() for k, v in state.items()}, tmp)
        os.replace(tmp, state_path)


def parity_cells():
    return [(mp, sigma, task, model) for mp in MAPPINGS for sigma in G4_SIGMAS
            for task in TASKS for model in MODELS]


def new_cells():
    return [(cond, s, mp, sigma, task, model)
            for cond in NEW_CONDS for s in COM.SEEDS for mp in MAPPINGS
            for sigma in G4_SIGMAS for task in TASKS for model in MODELS]


def mode_train(seed: int, device_str: str, shard_idx: int, num_shards: int):
    import torch
    device = torch.device(device_str)
    t0 = time.time()
    # 1) historical replay parity only for seed 42
    if seed == 42:
        pdir = os.path.join(G4_DIR, "parity", "seed42")
        wdir = os.path.join(WEIGHT_DIR, "seed42")
        clean_by_mp = {mp: load_comm_clean(42, mp) for mp in MAPPINGS}
        for i, (mp, sigma, task, model) in enumerate(parity_cells()):
            if i % num_shards != shard_idx:
                continue
            stag = f"s{str(sigma).replace('.', 'p')}"
            cp = os.path.join(pdir, f"{mp}_{stag}_{task}_{model}.npz")
            if os.path.exists(cp):
                continue
            clean, meta = clean_by_mp[mp]
            arrays = corrupt_hist(clean, mp, sigma)
            y_tr, y_vs, y_ev = task_labels(meta["mf"], meta["idx"], task)
            r, state = train_noise_cell(model, arrays, y_tr, y_vs, y_ev, 42, device)
            save_cell(cp, {"mapping": np.asarray(mp), "sigma": np.asarray(float(sigma)),
                           "task": np.asarray(task), "model": np.asarray(model),
                           "condition": np.asarray("HIST_REPLAY"), "seed": np.asarray(42)},
                      r, state, os.path.join(wdir, f"{mp}_{stag}_{task}_{model}.pt"))
            print(f"[G4 parity seed42 {mp} {stag} {task} {model}] lr={r['lr']} ep={r['epoch']} raw={r['raw_nll']:.6f} elapsed={time.time()-t0:.1f}s", flush=True)

    # 2) new controlled noise conditions for this seed
    clean_by_mp = {mp: load_comm_clean(seed, mp) for mp in MAPPINGS}
    occ_bases = {mp: shared_occ_bases(seed, mp, clean_by_mp[mp][0]) for mp in MAPPINGS}
    img_bases = {mp: image_bases(seed, mp, clean_by_mp[mp][1]) for mp in MAPPINGS}
    cells = [(cond, s, mp, sigma, task, model) for (cond, s, mp, sigma, task, model) in new_cells() if s == seed]
    for i, (cond, s, mp, sigma, task, model) in enumerate(cells):
        if i % num_shards != shard_idx:
            continue
        stag = f"s{str(sigma).replace('.', 'p')}"
        cp = os.path.join(G4_DIR, "new", cond, f"seed{s}", f"{mp}_{stag}_{task}_{model}.npz")
        if os.path.exists(cp):
            continue
        clean, meta = clean_by_mp[mp]
        if cond in ("OCC_SHARED", "STDVAR"):
            arrays = corrupt_occ_stdvar(clean, occ_bases[mp], sigma, stdvar=(cond == "STDVAR"))
        else:
            z_tr, z_te = img_bases[mp]
            arrays = corrupt_img(meta, z_tr, z_te, sigma)
        y_tr, y_vs, y_ev = task_labels(meta["mf"], meta["idx"], task)
        r, state = train_noise_cell(model, arrays, y_tr, y_vs, y_ev, int(seed), device)
        wdir = os.path.join(WEIGHT_DIR, f"seed{seed}")
        save_cell(cp, {"mapping": np.asarray(mp), "sigma": np.asarray(float(sigma)),
                       "task": np.asarray(task), "model": np.asarray(model),
                       "condition": np.asarray(cond), "seed": np.asarray(int(seed))},
                  r, state if s == 42 else None,
                  os.path.join(wdir, f"{cond}_{mp}_{stag}_{task}_{model}.pt") if s == 42 else None)
        print(f"[G4 new seed{s} {cond} {mp} {stag} {task} {model}] lr={r['lr']} ep={r['epoch']} raw={r['raw_nll']:.6f} elapsed={time.time()-t0:.1f}s", flush=True)
    print(f"[G4 seed{seed} shard{shard_idx}/{num_shards}] COMPLETE elapsed={time.time()-t0:.1f}s", flush=True)


def sha_arr(a):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def mode_probe():
    """Record hash probe of exact corrupted arrays (seed42, M0/M1, sigma 0/1/2)
    so the independent verifier can regenerate semantics bit-for-bit."""
    out = {"schema": "paper_a_a3_6r_gate4_noise_probe_v1", "seed": 42, "cells": {}}
    for mp in MAPPINGS:
        clean, meta = load_comm_clean(42, mp)
        bases = shared_occ_bases(42, mp, clean)
        z_tr, z_te = image_bases(42, mp, meta)
        out["cells"][mp] = {
            "occurrence_bases_sha256": {k: sha_arr(v) for k, v in bases.items()},
            "image_bases_sha256": {"z_train": sha_arr(z_tr), "z_test": sha_arr(z_te)},
            "corruptions": {},
        }
        for sigma in G4_SIGMAS:
            stag = f"s{str(sigma).replace('.', 'p')}"
            variants = {
                "HIST_REPLAY": corrupt_hist(clean, mp, sigma),
                "OCC_SHARED": corrupt_occ_stdvar(clean, bases, sigma, stdvar=False),
                "IMG_SHARED": corrupt_img(meta, z_tr, z_te, sigma),
                "STDVAR": corrupt_occ_stdvar(clean, bases, sigma, stdvar=True),
            }
            out["cells"][mp]["corruptions"][stag] = {
                cond: {k: sha_arr(v) for k, v in arrs.items()} for cond, arrs in variants.items()
            }
    p = os.path.join(G4_DIR, "noise_probe_hashes.json")
    os.makedirs(G4_DIR, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2, sort_keys=True)
    print("wrote", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("train", "probe", "analyze"), required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    if args.mode == "train":
        import torch
        torch.set_num_threads(2)
        mode_train(args.seed, args.device, args.shard_idx, args.num_shards)
    elif args.mode == "probe":
        mode_probe()
    else:
        import a3_6r_analyze as A
        A.analyze_gate4()


if __name__ == "__main__":
    main()

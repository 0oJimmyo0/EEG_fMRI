"""A3-6R Gate 3: bounded controlled recovery training.

Modes:
  train   --seed S --device cuda:0 --shard-idx i --num-shards n : train assigned new cells
  analyze : CPU aggregate/inference/decision receipt + tables
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import torch

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(WORKTREE, "acmmm/paper_a") not in sys.path:
    sys.path.insert(0, os.path.join(WORKTREE, "acmmm/paper_a"))
import a3_6r_common as COM  # noqa: E402
import a3_6r_core as CORE  # noqa: E402
from a3_5_mscr_core import MSCRModel, mscr_terms_permuted  # noqa: E402

STAGE = COM.A36R_STAGE
G3_DIR = os.path.join(STAGE, "gate3")
WEIGHT_DIR = os.path.join(STAGE, "weights_gate3")
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
PROTO_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_6R_FROZEN_PROTOCOL.json")
NEW_ARMS = ("MSCR_UNGATED", "MSCR_RELEASED", "MSCR_EXT", "L2_FUSION_EP", "L2_FUSION_ALL")
HIST_ARMS = ("VANILLA", "MSCR_FULL", "INTACT_L2")
ALL_ARMS = HIST_ARMS + NEW_ARMS
LR_GRID = [1e-3, 3e-3]


def all_new_cells():
    cells = []
    for s in COM.SEEDS:
        for arm in NEW_ARMS:
            for mp in COM.MAPPINGS_COMM:
                for b in ("B1026", "B8190"):
                    for t in COM.TASKS:
                        cells.append((s, arm, "comm", mp, b, t))
            for mp in COM.MAPPINGS_CREMAD:
                for t in COM.TASKS:
                    cells.append((s, arm, "cremad", mp, "B_full", t))
    return cells


def eval_at_state(model, data, seed, arm):
    model.eval()
    with torch.no_grad():
        x1_vc = torch.as_tensor(data["x1_vc"], dtype=torch.float32, device=next(model.parameters()).device)
        x2_vc = torch.as_tensor(data["x2_vc"], dtype=torch.float32, device=x1_vc.device)
        x1_ev = torch.as_tensor(data["x1_ev"], dtype=torch.float32, device=x1_vc.device)
        x2_ev = torch.as_tensor(data["x2_ev"], dtype=torch.float32, device=x1_vc.device)
        lvc = model.forward_logits(x1_vc, x2_vc).cpu().numpy().astype(np.float64)
        lev = model.forward_logits(x1_ev, x2_ev).cpu().numpy().astype(np.float64)
        z1e, z2e = model.encode(x1_ev, x2_ev)
        u1e, u2e = model.unimodal_logits(z1e, z2e)
        u1n, u2n = u1e.cpu().numpy().astype(np.float64), u2e.cpu().numpy().astype(np.float64)
        diag = {k: 0.0 for k in ("diag_dom", "diag_syn", "diag_s1", "diag_s2", "diag_gate", "diag_l12", "diag_lref")}
        if arm in CORE.ARM_CONFIGS:
            cfg = CORE.ARM_CONFIGS[arm]
            gen = torch.Generator(device=x1_vc.device).manual_seed(int(seed) + 400003)
            ye = torch.as_tensor(data["y_ev"], dtype=torch.long, device=x1_vc.device)
            dt = mscr_terms_permuted(z1e.detach(), z2e.detach(), u1e.detach(), u2e.detach(), ye,
                                     model.fuse, cfg, gen)
            diag = {"diag_dom": float(dt["fsr_dom"].item()), "diag_syn": float(dt["fsr_syn"].item()),
                    "diag_s1": float(dt["fsr_s1"].item()), "diag_s2": float(dt["fsr_s2"].item()),
                    "diag_gate": float(dt["fsr_gate"].item()), "diag_l12": float(dt["fsr_l12"].item()),
                    "diag_lref": float(dt["fsr_lref"].item())}
    temp = COM.fit_temperature(lvc, data["y_vc"])
    raw_m = COM.eval_metrics_np(lev, data["y_ev"])
    cal_m = COM.eval_metrics_np(lev / temp, data["y_ev"])
    out = {
        "logits_ca": lvc, "y_ca": data["y_vc"], "logits_ev": lev, "y_ev": data["y_ev"],
        "logits_ev_u1": u1n, "logits_ev_u2": u2n, "temp": float(temp),
        "raw_nll": float(raw_m["nll"]), "cal_nll": float(cal_m["nll"]),
        "raw_acc": float(raw_m["acc"]), "cal_acc": float(cal_m["acc"]),
        "raw_macro_f1": float(raw_m["macro_f1"]), "cal_macro_f1": float(cal_m["macro_f1"]),
        "raw_ece": float(raw_m["ece"]), "cal_ece": float(cal_m["ece"]),
        "logit_norm": float(raw_m["logit_norm"]), **diag,
    }
    return out


def train_cell_new(seed: int, arm: str, dom: str, mp: str, budget: str, task: str, device_str: str):
    device = torch.device(device_str)
    data = COM.get_cell_arrays(seed, dom, mp, budget, task)
    x1_tr = torch.as_tensor(data["x1_tr"], dtype=torch.float32, device=device)
    x2_tr = torch.as_tensor(data["x2_tr"], dtype=torch.float32, device=device)
    y_tr = torch.as_tensor(data["y_tr"], dtype=torch.long, device=device)
    x1_vs = torch.as_tensor(data["x1_vs"], dtype=torch.float32, device=device)
    x2_vs = torch.as_tensor(data["x2_vs"], dtype=torch.float32, device=device)
    y_vs = torch.as_tensor(data["y_vs"], dtype=torch.long, device=device)
    n = x1_tr.shape[0]
    cfg = CORE.ARM_CONFIGS.get(arm)
    pen_grid = CORE.PENALTY_GRIDS[arm]
    is_ext = (arm == "MSCR_EXT")
    cand_lr, cand_pen, cand_val, cand_ep, cand_vacc = [], [], [], [], []
    best_overall = float("inf"); best_meta = {}; best_state = None
    # restricted-7 selection tracking for MSCR_EXT (first 7 penalties = historical grid)
    best_r7 = float("inf"); best_meta_r7 = {}; best_state_r7 = None
    for lr in LR_GRID:
        for p_idx, pen in enumerate(pen_grid):
            torch.manual_seed(int(seed)); np.random.seed(int(seed))
            batch_gen = torch.Generator(device=device).manual_seed(int(seed) + 100003)
            shuffle_gen = torch.Generator(device=device).manual_seed(int(seed) + 300003)
            model = MSCRModel(d_in=x1_tr.shape[1], h=64, n_cls=3).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
            best_va = float("inf"); best_ep = 0; best_cand_state = None; bad = 0
            best_vacc = 0.0
            for ep in range(1, 101):
                model.train()
                perm = torch.randperm(n, generator=batch_gen, device=device)
                for s in range(0, n, 256):
                    idx = perm[s:s + 256]
                    opt.zero_grad(set_to_none=True)
                    loss, _ = CORE.arm_loss_components(model, x1_tr[idx], x2_tr[idx], y_tr[idx],
                                                       epoch=ep, arm=arm, pen=float(pen), shuffle_gen=shuffle_gen)
                    loss.backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    va_logits = model.forward_logits(x1_vs, x2_vs)
                    va_loss = float(torch.nn.functional.cross_entropy(va_logits, y_vs).item())
                    va_acc = float((va_logits.argmax(1) == y_vs).float().mean().item())
                if va_loss < best_va - 1e-6:
                    best_va = va_loss; best_ep = ep; best_vacc = va_acc
                    best_cand_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= 20:
                        break
            cand_lr.append(float(lr)); cand_pen.append(float(pen)); cand_val.append(float(best_va))
            cand_ep.append(int(best_ep)); cand_vacc.append(float(best_vacc))
            if best_va < best_overall:
                best_overall = best_va
                best_meta = {"lr": float(lr), "pen": float(pen), "pen_index": int(p_idx),
                             "epoch": int(best_ep), "val_nll": float(best_va), "val_acc": float(best_vacc),
                             "selected_scale_ge_32": bool(arm.startswith("MSCR") and float(pen) >= 32.0)}
                best_state = best_cand_state
            if is_ext and p_idx < 7 and best_va < best_r7:
                best_r7 = best_va
                best_meta_r7 = {"lr": float(lr), "pen": float(pen), "pen_index": int(p_idx),
                                "epoch": int(best_ep), "val_nll": float(best_va), "val_acc": float(best_vacc)}
                best_state_r7 = best_cand_state
    # final selection output
    model = MSCRModel(d_in=x1_tr.shape[1], h=64, n_cls=3).to(device)
    model.load_state_dict(best_state)
    out = eval_at_state(model, data, seed, arm)
    out.update({"lr": best_meta["lr"], "pen": best_meta["pen"], "pen_index": best_meta["pen_index"],
                "epoch": best_meta["epoch"], "val_nll": best_meta["val_nll"],
                "val_sel_acc_selected": best_meta["val_acc"], "selected_scale_ge_32": best_meta["selected_scale_ge_32"],
                "candidate_lr": np.asarray(cand_lr), "candidate_pen": np.asarray(cand_pen),
                "candidate_val_nll": np.asarray(cand_val), "candidate_epoch": np.asarray(cand_ep),
                "candidate_val_acc": np.asarray(cand_vacc),
                "mapping": np.asarray(mp), "budget": np.asarray(budget), "task": np.asarray(task),
                "arm": np.asarray(arm), "domain": np.asarray(dom), "seed": np.asarray(int(seed))})
    if dom == "comm":
        sp = np.load(os.path.join(COM.A35_STAGE, "prepared", f"comm_seed{seed}_{mp}.npz"))
        out.update({"n_vs": np.asarray(len(sp["vs_idx"])), "n_vc": np.asarray(len(sp["vc_idx"])),
                    "img_overlap": np.asarray(int(sp["img_overlap"]))})
    else:
        out["ev_sp"] = data["ev_sp"]
    if is_ext:
        model_r7 = MSCRModel(d_in=x1_tr.shape[1], h=64, n_cls=3).to(device)
        model_r7.load_state_dict(best_state_r7)
        o7 = eval_at_state(model_r7, data, seed, arm)
        for k, v in o7.items():
            if isinstance(v, np.ndarray) and k not in ("y_ca", "y_ev"):
                out[k + "_r7"] = v
        out.update({"lr_r7": best_meta_r7["lr"], "pen_r7": best_meta_r7["pen"],
                    "pen_index_r7": best_meta_r7["pen_index"], "epoch_r7": best_meta_r7["epoch"],
                    "val_nll_r7": best_meta_r7["val_nll"]})
    return out, best_state, (best_state_r7 if is_ext else None)


def mode_train(seed: int, device_str: str, shard_idx: int, num_shards: int):
    cells = all_new_cells()
    idx_map = {c: i for i, c in enumerate(cells)}
    out_dir = os.path.join(G3_DIR, "runs", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    todo = [c for c in cells if c[0] == seed and idx_map[c] % num_shards == shard_idx]
    for (s, arm, dom, mp, budget, task) in todo:
        cp = os.path.join(out_dir, f"{dom}_{mp}_{budget}_{task}_{arm}.npz")
        if os.path.exists(cp):
            continue
        r, state, state_r7 = train_cell_new(seed, arm, dom, mp, budget, task, device_str)
        COM.save_npz_atomic(cp, r)
        if seed == 42:
            wdir = os.path.join(WEIGHT_DIR, f"seed{seed}")
            os.makedirs(wdir, exist_ok=True)
            wp = os.path.join(wdir, f"{dom}_{mp}_{budget}_{task}_{arm}.pt")
            torch.save({k: v.cpu() for k, v in state.items()}, wp + ".tmp"); os.replace(wp + ".tmp", wp)
            if state_r7 is not None:
                wp7 = os.path.join(wdir, f"{dom}_{mp}_{budget}_{task}_{arm}_r7.pt")
                torch.save({k: v.cpu() for k, v in state_r7.items()}, wp7 + ".tmp"); os.replace(wp7 + ".tmp", wp7)
        print(f"[G3 seed{seed} {arm} {dom} {mp} {budget} {task}] lr={r['lr']} pen={r['pen']} ep={r['epoch']} val={r['val_nll']:.5f} raw={r['raw_nll']:.5f} elapsed={time.time()-t0:.1f}s", flush=True)
    print(f"[G3 seed{seed}] COMPLETE elapsed={time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("train", "analyze"), required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    if args.mode == "train":
        torch.set_num_threads(2)
        mode_train(args.seed, args.device, args.shard_idx, args.num_shards)
    else:
        import a3_6r_analyze as A
        A.analyze_gate3()


if __name__ == "__main__":
    main()

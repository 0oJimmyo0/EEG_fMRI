"""A3-6R Gate 2: Actual utilization diagnostics.

Modes (run per --seed on GPU):
  plain     : unmodified historical selected-candidate replay parity (production loss path)
  replay    : instrumented historical selected-candidate replay (per-batch/epoch diagnostics)
  response  : penalty-response curves at scales [0,.25,.5,1,2,4,8,16,32,64], fixed historical lr
  batch     : seed42 batch-order/batch-size diagnostic variants
  analyze   : CPU summary / parity verification / tables
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import sys
WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(WORKTREE, "acmmm/paper_a") not in sys.path:
    sys.path.insert(0, os.path.join(WORKTREE, "acmmm/paper_a"))
import a3_6r_common as COM  # noqa: E402
import a3_6r_core as CORE  # noqa: E402
from a3_5_mscr_core import MSCRModel, js_divergence, mscr_terms_permuted  # noqa: E402

STAGE = COM.A36R_STAGE
G2_DIR = os.path.join(STAGE, "gate2")
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
PROTO_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_6R_FROZEN_PROTOCOL.json")

CELLS_G2 = []
for s in COM.SEEDS:
    CELLS_G2.append((s, "comm", "M0_contig", "B1026", "Task_A"))
    CELLS_G2.append((s, "comm", "M0_contig", "B1026", "Task_B"))
    CELLS_G2.append((s, "cremad", "G0_valence_arousal", "B_full", "Task_A"))
    CELLS_G2.append((s, "cremad", "G0_valence_arousal", "B_full", "Task_B"))
RESPONSE_SCALES = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
HIST_GRID7 = {0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0}


def hist_meta(seed: int, dom: str, mp: str, budget: str, task: str, arm: str = "MSCR_FULL"):
    z = np.load(os.path.join(COM.A35_STAGE, "runs", f"seed{seed}", f"{dom}_{mp}_{budget}_{task}_{arm}.npz"))
    return {"lr": float(z["lr"]), "pen": float(z["pen"]), "epoch": int(z["epoch"]),
            "val_nll": float(z["val_nll"]), "temp": float(z["temp"]), "raw_nll": float(z["raw_nll"]),
            "cal_nll": float(z["cal_nll"]), "raw_acc": float(z["raw_acc"])}


def mscr_terms_permuted_diag(z1_det, z2_det, u1_logits, u2_logits, labels, fuse_fn, cfg, perm_gen, need_diag=True):
    """Exact loss arithmetic copy of production operator + detached per-sample diagnostics."""
    n = z1_det.shape[0]
    joint_d = fuse_fn(z1_det, z2_det)
    acc: dict[str, torch.Tensor] = {}
    diag_sum = defaultdict(float)
    K = int(cfg.num_samples)
    for _ in range(K):
        perm = torch.randperm(n, generator=perm_gen, device=z1_det.device)
        shufa = fuse_fn(z1_det[perm], z2_det)
        shufv = fuse_fn(z1_det, z2_det[perm])
        # Exact copy of a3_5_mscr_core.mscr_terms_from_logits arithmetic
        c_logits = u1_logits.detach()
        g_logits = u2_logits.detach()
        y = labels.long()
        s1 = js_divergence(joint_d, shufa)
        s2 = js_divergence(joint_d, shufv)
        dom_raw = torch.logsumexp(torch.stack([cfg.tau_dom * s1, cfg.tau_dom * s2], dim=0), dim=0) / cfg.tau_dom
        ref_logits = 0.5 * (c_logits + g_logits)
        l12 = F.cross_entropy(joint_d, y, reduction="none")
        lref = F.cross_entropy(ref_logits, y, reduction="none")
        if cfg.use_gate:
            lc = F.cross_entropy(c_logits, y, reduction="none")
            lg = F.cross_entropy(g_logits, y, reduction="none")
            gate = torch.sigmoid(cfg.gate_kappa * (torch.minimum(lc, lg) - cfg.gate_tau))
        else:
            gate = torch.ones_like(l12)
        gate = gate.detach()
        syn_raw = F.relu(cfg.margin + l12 - lref)
        terms = {
            "fsr_dom": (gate * dom_raw).mean(),
            "fsr_syn": (gate * syn_raw).mean(),
            "fsr_s1": s1.mean(), "fsr_s2": s2.mean(),
            "fsr_l12": l12.mean(), "fsr_lref": lref.mean(),
            "fsr_gate": gate.mean(),
        }
        for k, v in terms.items():
            acc[k] = v if k not in acc else acc[k] + v
        if need_diag:
            g = gate.detach()
            diag_sum["gate_sum"] += float(g.sum().item())
            diag_sum["gate_sq_sum"] += float((g * g).sum().item())
            diag_sum["gate_gt_half"] += float((g > 0.5).sum().item())
            diag_sum["syn_active"] += float((syn_raw.detach() > 0).sum().item())
            diag_sum["dom_max"] += float(dom_raw.detach().sum().item())
            diag_sum["s1_sum"] += float(s1.detach().sum().item())
            diag_sum["s2_sum"] += float(s2.detach().sum().item())
            diag_sum["l12_sum"] += float(l12.detach().sum().item())
            diag_sum["lref_sum"] += float(lref.detach().sum().item())
            diag_sum["count"] += float(n)
    out = {k: v / float(K) for k, v in acc.items()}
    if need_diag:
        tot = max(1.0, diag_sum["count"])
        gate_mean = diag_sum["gate_sum"] / tot
        gate_var = max(0.0, diag_sum["gate_sq_sum"] / tot - gate_mean * gate_mean)
        out["_diag"] = {
            "gate_mean": gate_mean, "gate_std": math.sqrt(gate_var),
            "gate_gt_half_frac": diag_sum["gate_gt_half"] / tot,
            "syn_active_frac": diag_sum["syn_active"] / tot,
            "s1_mean": diag_sum["s1_sum"] / tot, "s2_mean": diag_sum["s2_sum"] / tot,
            "l12_mean": diag_sum["l12_sum"] / tot, "lref_mean": diag_sum["lref_sum"] / tot,
        }
    return out


def train_candidate(seed: int, dom: str, mp: str, budget: str, task: str, arm: str,
                    lr: float, pen: float, device_str: str, mode: str = "plain",
                    batch_size: int = 256, batch_seed_offset: int = 0,
                    save_history: bool = False) -> dict[str, Any]:
    device = torch.device(device_str)
    d = COM.get_cell_arrays(seed, dom, mp, budget, task)
    x1_tr = torch.as_tensor(d["x1_tr"], dtype=torch.float32, device=device)
    x2_tr = torch.as_tensor(d["x2_tr"], dtype=torch.float32, device=device)
    y_tr = torch.as_tensor(d["y_tr"], dtype=torch.long, device=device)
    x1_vs = torch.as_tensor(d["x1_vs"], dtype=torch.float32, device=device)
    x2_vs = torch.as_tensor(d["x2_vs"], dtype=torch.float32, device=device)
    y_vs = torch.as_tensor(d["y_vs"], dtype=torch.long, device=device)
    x1_vc = torch.as_tensor(d["x1_vc"], dtype=torch.float32, device=device)
    x2_vc = torch.as_tensor(d["x2_vc"], dtype=torch.float32, device=device)
    x1_ev = torch.as_tensor(d["x1_ev"], dtype=torch.float32, device=device)
    x2_ev = torch.as_tensor(d["x2_ev"], dtype=torch.float32, device=device)
    n = x1_tr.shape[0]
    run_seed = int(seed)
    torch.manual_seed(run_seed)
    np.random.seed(run_seed)
    batch_gen = torch.Generator(device=device).manual_seed(run_seed + 100003 + int(batch_seed_offset))
    shuffle_gen = torch.Generator(device=device).manual_seed(run_seed + 300003)
    model = MSCRModel(d_in=x1_tr.shape[1], h=64, n_cls=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    cfg = CORE.ARM_CONFIGS[arm]
    lam_dom = float(cfg.lambda_dom) * float(pen)
    lam_syn = float(cfg.lambda_syn) * float(pen)
    params = list(model.parameters())
    pnames = [nme for nme, _ in model.named_parameters()]
    fusion_slices = []
    offset = 0
    for nme, p in model.named_parameters():
        sz = p.numel()
        if nme.startswith("trunk.") or nme.startswith("cls_head."):
            fusion_slices.append((offset, offset + sz))
        offset += sz
    def fusion_vector(v):
        return torch.cat([v[a:b] for a, b in fusion_slices]) if fusion_slices else v.new_zeros(0)
    def other_norm(v):
        idx = set()
        for a, b in fusion_slices:
            idx.update(range(a, b))
        if not idx:
            return float(v.norm().item())
        keep = [i for i in range(v.numel()) if i not in idx]
        return float(v[keep].norm().item()) if keep else 0.0
    def flat_grad(loss):
        gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        parts = []
        for p, g in zip(params, gs):
            parts.append(torch.zeros_like(p).reshape(-1) if g is None else g.detach().reshape(-1))
        return torch.cat(parts)
    history = []
    batch_records = []
    best_va = float("inf"); best_state = None; best_ep = 0; bad = 0
    for ep in range(1, 101):
        model.train()
        perm = torch.randperm(n, generator=batch_gen, device=device)
        ep_train_loss = 0.0; ep_task = 0.0; ep_fsr = 0.0; ep_seen = 0
        ep_diag = defaultdict(float)
        ep_grad = defaultdict(list)
        for b_idx, s in enumerate(range(0, n, batch_size)):
            idx = perm[s:s + batch_size]
            bs = int(idx.numel())
            opt.zero_grad(set_to_none=True)
            joint, u1, u2, z1, z2 = model.forward_components(x1_tr[idx], x2_tr[idx])
            yb = y_tr[idx]
            task = model.task_loss(joint, u1, u2, yb)
            loss_diag = None
            if mode == "plain":
                z1d, z2d = z1.detach(), z2.detach()
                terms = mscr_terms_permuted(z1d, z2d, u1.detach(), u2.detach(), yb, model.fuse, cfg, shuffle_gen)
                active = bool(1 <= ep <= 20 and (lam_dom != 0.0 or lam_syn != 0.0))
                if active:
                    fsr = lam_dom * terms["fsr_dom"] + lam_syn * terms["fsr_syn"]
                    loss = task + fsr
                else:
                    fsr = task.new_zeros(())
                    loss = task
            else:
                z1d, z2d = z1.detach(), z2.detach()
                terms = mscr_terms_permuted_diag(z1d, z2d, u1.detach(), u2.detach(), yb, model.fuse, cfg,
                                                 shuffle_gen, need_diag=True)
                loss_diag = terms.pop("_diag")
                active = bool(1 <= ep <= 20 and (lam_dom != 0.0 or lam_syn != 0.0))
                if active:
                    fdom = lam_dom * terms["fsr_dom"]; fsyn = lam_syn * terms["fsr_syn"]
                    fsr = fdom + fsyn
                    loss = task + fsr
                else:
                    fdom = task.new_zeros(()); fsyn = task.new_zeros(()); fsr = task.new_zeros(())
                    loss = task
                if mode == "full":
                    g_task = flat_grad(task)
                    if active:
                        g_dom = flat_grad(fdom); g_syn = flat_grad(fsyn)
                    else:
                        g_dom = torch.zeros_like(g_task); g_syn = torch.zeros_like(g_task)
                    g_total = g_task + g_dom + g_syn
                    gt_f = fusion_vector(g_task); gd_f = fusion_vector(g_dom); gs_f = fusion_vector(g_syn)
                    gt_all = g_task; gd_all = g_dom; gs_all = g_syn
                    nt = float(gt_f.norm().item()) if gt_f.numel() else 0.0
                    nd = float(gd_f.norm().item()) if gd_f.numel() else 0.0
                    ns = float(gs_f.norm().item()) if gs_f.numel() else 0.0
                    def cos(a, b):
                        if a.numel() == 0:
                            return 0.0
                        na = float(a.norm().item()); nb = float(b.norm().item())
                        if na <= 1e-30 or nb <= 1e-30:
                            return 0.0
                        return float(torch.dot(a, b).item() / (na * nb))
                    # outside-fusion FSR gradient leakage
                    leak = max(other_norm(g_dom), other_norm(g_syn))
                    before = torch.cat([p.detach().reshape(-1).clone() for p in params])
                    opt_snapshot = before
                    # record pre-step gradient diagnostics
                    ep_grad["task_f"].append(nt); ep_grad["dom_f"].append(nd); ep_grad["syn_f"].append(ns)
                    ep_grad["total_f"].append(float(fusion_vector(g_total).norm().item()) if gt_f.numel() else 0.0)
                    ep_grad["task_all"].append(float(gt_all.norm().item())); ep_grad["dom_all"].append(float(gd_all.norm().item()))
                    ep_grad["syn_all"].append(float(gs_all.norm().item()))
                    ep_grad["cos_td"].append(cos(gt_f, gd_f)); ep_grad["cos_ts"].append(cos(gt_f, gs_f))
                    ep_grad["cos_ds"].append(cos(gd_f, gs_f)); ep_grad["leak"].append(leak)
            loss.backward()
            if mode == "full":
                opt.step()
                after = torch.cat([p.detach().reshape(-1) for p in params])
                delta = after - opt_snapshot
                ep_grad["upd_f"].append(float(fusion_vector(delta).norm().item()) if gt_f.numel() else 0.0)
                ep_grad["upd_other"].append(other_norm(delta))
                ep_grad["upd_total"].append(float(delta.norm().item()))
            else:
                opt.step()
            bs_w = bs
            ep_train_loss += float(loss.item()) * bs_w; ep_task += float(task.item()) * bs_w; ep_fsr += float(fsr.item()) * bs_w
            ep_seen += bs_w
            if mode != "plain":
                for k, v in loss_diag.items():
                    ep_diag[k] += v * bs_w
            if mode == "full":
                batch_records.append({
                    "epoch": ep, "batch_idx": b_idx, "batch_size": bs,
                    "train_total_loss": float(loss.item()), "task_loss": float(task.item()),
                    "weighted_dom": float(fdom.item()), "weighted_syn": float(fsyn.item()),
                    "gate_mean": loss_diag["gate_mean"], "gate_gt_0.5_frac": loss_diag["gate_gt_half_frac"],
                    "syn_active_frac": loss_diag["syn_active_frac"],
                    "grad_task_fusion_norm": ep_grad["task_f"].pop() if False else float(gt_f.norm().item()),
                    "grad_dom_fusion_norm": float(gd_f.norm().item()) if gd_f.numel() else 0.0,
                    "grad_syn_fusion_norm": float(gs_f.norm().item()) if gs_f.numel() else 0.0,
                    "cos_task_dom_fusion": ep_grad["cos_td"][-1], "cos_task_syn_fusion": ep_grad["cos_ts"][-1],
                    "param_update_fusion_norm": ep_grad["upd_f"][-1], "param_update_other_norm": ep_grad["upd_other"][-1],
                })
        model.eval()
        with torch.no_grad():
            va_logits = model.forward_logits(x1_vs, x2_vs)
            va_loss = float(F.cross_entropy(va_logits, y_vs).item())
            va_acc = float((va_logits.argmax(1) == y_vs).float().mean().item())
        row = {
            "epoch": ep, "lr": float(lr), "pen": float(pen),
            "train_total_loss": ep_train_loss / ep_seen, "train_task_loss": ep_task / ep_seen,
            "train_fsr_weighted": ep_fsr / ep_seen,
            "val_sel_nll": va_loss, "val_sel_acc": va_acc,
        }
        if mode != "plain":
            for k in ("gate_mean", "gate_std", "gate_gt_half_frac", "syn_active_frac", "s1_mean", "s2_mean", "l12_mean", "lref_mean"):
                row["train_" + k] = ep_diag[k] / ep_seen
        if mode == "full":
            for k, key in (("task_f", "grad_task_fusion_norm"), ("dom_f", "grad_dom_fusion_norm"),
                           ("syn_f", "grad_syn_fusion_norm"), ("total_f", "grad_total_fusion_norm"),
                           ("task_all", "grad_task_all_norm"), ("dom_all", "grad_dom_all_norm"),
                           ("syn_all", "grad_syn_all_norm"), ("cos_td", "cos_task_dom_fusion"),
                           ("cos_ts", "cos_task_syn_fusion"), ("cos_ds", "cos_dom_syn_fusion"),
                           ("leak", "fsr_grad_outside_fusion_max"), ("upd_f", "param_update_fusion_norm"),
                           ("upd_other", "param_update_other_norm"), ("upd_total", "param_update_total_norm")):
                vals = ep_grad[k]
                row[key] = float(np.mean(vals)) if vals else 0.0
            row["ratio_dom_to_task_fusion"] = row["grad_dom_fusion_norm"] / max(row["grad_task_fusion_norm"], 1e-12)
            row["ratio_syn_to_task_fusion"] = row["grad_syn_fusion_norm"] / max(row["grad_task_fusion_norm"], 1e-12)
        if save_history:
            history.append(row)
        if va_loss < best_va - 1e-6:
            best_va = va_loss; best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 20:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        lvc = model.forward_logits(x1_vc, x2_vc).cpu().numpy().astype(np.float64)
        lev = model.forward_logits(x1_ev, x2_ev).cpu().numpy().astype(np.float64)
        z1e, z2e = model.encode(x1_ev, x2_ev)
        u1e, u2e = model.unimodal_logits(z1e, z2e)
        u1n, u2n = u1e.cpu().numpy().astype(np.float64), u2e.cpu().numpy().astype(np.float64)
        # checkpoint diagnostic terms (separate from training diagnostics)
        dgen = torch.Generator(device=device).manual_seed(int(seed) + 400003)
        dterms = mscr_terms_permuted(z1e.detach(), z2e.detach(), u1e.detach(), u2e.detach(),
                                     torch.as_tensor(d["y_ev"], dtype=torch.long, device=device),
                                     model.fuse, cfg, dgen)
        diag_ckpt = {"diag_dom": float(dterms["fsr_dom"].item()), "diag_syn": float(dterms["fsr_syn"].item()),
                     "diag_s1": float(dterms["fsr_s1"].item()), "diag_s2": float(dterms["fsr_s2"].item()),
                     "diag_gate": float(dterms["fsr_gate"].item()), "diag_l12": float(dterms["fsr_l12"].item()),
                     "diag_lref": float(dterms["fsr_lref"].item())}
    temp = COM.fit_temperature(lvc, d["y_vc"])
    raw_m = COM.eval_metrics_np(lev, d["y_ev"])
    cal_m = COM.eval_metrics_np(lev / temp, d["y_ev"])
    # train/val at selected checkpoint on training set and val_sel reported via history[best_ep-1]
    sel_hist = history[best_ep - 1] if history else {}
    out = {
        "logits_ca": lvc, "y_ca": d["y_vc"], "logits_ev": lev, "y_ev": d["y_ev"],
        "logits_ev_u1": u1n, "logits_ev_u2": u2n, "temp": float(temp),
        "lr": float(lr), "pen": float(pen), "epoch": int(best_ep),
        "val_nll": float(best_va),
        "raw_nll": float(raw_m["nll"]), "cal_nll": float(cal_m["nll"]),
        "raw_acc": float(raw_m["acc"]), "cal_acc": float(cal_m["acc"]),
        "raw_macro_f1": float(raw_m["macro_f1"]), "cal_macro_f1": float(cal_m["macro_f1"]),
        "raw_ece": float(raw_m["ece"]), "cal_ece": float(cal_m["ece"]),
        "logit_norm": float(raw_m["logit_norm"]),
        "train_nll_selected": float(sel_hist.get("train_total_loss", float("nan"))),
        "train_task_loss_selected": float(sel_hist.get("train_task_loss", float("nan"))),
        "train_total_loss_selected": float(sel_hist.get("train_total_loss", float("nan"))),
        "val_sel_acc_selected": float(sel_hist.get("val_sel_acc", float("nan"))),
        **diag_ckpt,
        "_state_dict": best_state,
        "_history": history, "_batch_records": batch_records,
    }
    return out


def store_result(path: str, r: dict[str, Any], save_state: bool = False, state_path: str | None = None,
                 keep_history: bool = False):
    a = {k: v for k, v in r.items() if not k.startswith("_")}
    if keep_history:
        a["history_json"] = np.asarray(json.dumps(r.get("_history", [])))
    if r.get("_batch_records"):
        a["batch_records_json"] = np.asarray(json.dumps(r["_batch_records"]))
    COM.save_npz_atomic(path, a)
    if save_state and state_path:
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        torch.save({k: v.cpu() for k, v in r["_state_dict"].items()}, state_path)
        tmp = state_path + ".tmp"
        torch.save({k: v.cpu() for k, v in r["_state_dict"].items()}, tmp)
        os.replace(tmp, state_path)


def do_plain(seed: int, device: str):
    out_dir = os.path.join(G2_DIR, "plain", f"seed{seed}")
    for (s, dom, mp, budget, task) in [c for c in CELLS_G2 if c[0] == seed]:
        hm = hist_meta(seed, dom, mp, budget, task)
        fp = os.path.join(out_dir, f"{dom}_{mp}_{budget}_{task}.npz")
        if os.path.exists(fp):
            continue
        r = train_candidate(seed, dom, mp, budget, task, "MSCR_FULL", hm["lr"], hm["pen"], device, mode="plain", save_history=False)
        store_result(fp, r)
        print(f"[G2 plain seed{seed} {dom} {task}] done", flush=True)


def do_replay(seed: int, device: str):
    out_dir = os.path.join(G2_DIR, "replay", f"seed{seed}")
    w_dir = os.path.join(STAGE, "weights_gate2", f"seed{seed}")
    for (s, dom, mp, budget, task) in [c for c in CELLS_G2 if c[0] == seed]:
        hm = hist_meta(seed, dom, mp, budget, task)
        fp = os.path.join(out_dir, f"{dom}_{mp}_{budget}_{task}.npz")
        if os.path.exists(fp):
            continue
        r = train_candidate(seed, dom, mp, budget, task, "MSCR_FULL", hm["lr"], hm["pen"], device, mode="full", save_history=True)
        sp = os.path.join(w_dir, f"{dom}_{mp}_{budget}_{task}.pt") if seed == 42 else None
        store_result(fp, r, save_state=(seed == 42), state_path=sp, keep_history=True)
        print(f"[G2 replay seed{seed} {dom} {task}] done epoch={r['epoch']} raw_nll={r['raw_nll']:.6f}", flush=True)


def do_response(seed: int, device: str):
    out_dir = os.path.join(G2_DIR, "response", f"seed{seed}")
    for (s, dom, mp, budget, task) in [c for c in CELLS_G2 if c[0] == seed]:
        hm = hist_meta(seed, dom, mp, budget, task)
        for scale in RESPONSE_SCALES:
            stag = f"scale{str(scale).replace('.', 'p')}"
            fp = os.path.join(out_dir, f"{dom}_{mp}_{budget}_{task}_{stag}.npz")
            if os.path.exists(fp):
                continue
            r = train_candidate(seed, dom, mp, budget, task, "MSCR_FULL", hm["lr"], float(scale), device,
                                mode="light", save_history=True)
            store_result(fp, r, keep_history=True)
        print(f"[G2 response seed{seed} {dom} {task}] done", flush=True)


def do_batch(seed: int, device: str):
    # protocol: seed42 only
    out_dir = os.path.join(G2_DIR, "batch", f"seed{seed}")
    variants = [("batch_order_alt1", 256, 10000), ("batch_order_alt2", 256, 20000),
                ("batch_size_128", 128, 0), ("batch_size_512", 512, 0)]
    for (s, dom, mp, budget, task) in [c for c in CELLS_G2 if c[0] == seed]:
        hm = hist_meta(seed, dom, mp, budget, task)
        for vname, bs, offset in variants:
            fp = os.path.join(out_dir, f"{dom}_{mp}_{budget}_{task}_{vname}.npz")
            if os.path.exists(fp):
                continue
            r = train_candidate(seed, dom, mp, budget, task, "MSCR_FULL", hm["lr"], hm["pen"], device,
                                mode="light", batch_size=bs, batch_seed_offset=offset, save_history=True)
            store_result(fp, r, keep_history=True)
        print(f"[G2 batch seed{seed} {dom} {task}] done", flush=True)


def cmd_analyze():
    # parity + aggregate curves summaries
    cells = [(s, dom, mp, b, t) for (s, dom, mp, b, t) in CELLS_G2]
    parity = {}
    max_plain_err = 0.0; max_replay_err = 0.0; max_par_ep_mismatch = 0
    for (s, dom, mp, b, t) in cells:
        key = f"seed{s}_{dom}_{t}"
        hz = np.load(os.path.join(COM.A35_STAGE, "runs", f"seed{s}", f"{dom}_{mp}_{b}_{t}_MSCR_FULL.npz"))
        reference = {"logits_ev": hz["logits_ev"].astype(np.float64), "logits_ca": hz["logits_ca"].astype(np.float64),
                     "epoch": int(hz["epoch"]), "lr": float(hz["lr"]), "pen": float(hz["pen"]),
                     "val_nll": float(hz["val_nll"]), "raw_nll": float(hz["raw_nll"]), "cal_nll": float(hz["cal_nll"]),
                     "temp": float(hz["temp"])}
        p_plain = os.path.join(G2_DIR, "plain", f"seed{s}", f"{dom}_{mp}_{b}_{t}.npz")
        p_rep = os.path.join(G2_DIR, "replay", f"seed{s}", f"{dom}_{mp}_{b}_{t}.npz")
        row = {}
        for tag, pp in (("plain", p_plain), ("replay", p_rep)):
            z = np.load(pp)
            err = {
                "epoch": int(z["epoch"]) - reference["epoch"], "lr_diff": abs(float(z["lr"]) - reference["lr"]),
                "pen_diff": abs(float(z["pen"]) - reference["pen"]),
                "logits_ev_max_diff": float(np.max(np.abs(z["logits_ev"].astype(np.float64) - reference["logits_ev"]))),
                "logits_ca_max_diff": float(np.max(np.abs(z["logits_ca"].astype(np.float64) - reference["logits_ca"]))),
                "val_nll_diff": abs(float(z["val_nll"]) - reference["val_nll"]),
                "raw_nll_diff": abs(float(z["raw_nll"]) - reference["raw_nll"]),
                "cal_nll_diff": abs(float(z["cal_nll"]) - reference["cal_nll"]),
                "temp_diff": abs(float(z["temp"]) - reference["temp"]),
            }
            row[tag] = err
            if tag == "plain":
                max_plain_err = max(max_plain_err, err["logits_ev_max_diff"], err["logits_ca_max_diff"], err["raw_nll_diff"], err["cal_nll_diff"])
            else:
                max_replay_err = max(max_replay_err, err["logits_ev_max_diff"], err["logits_ca_max_diff"], err["raw_nll_diff"], err["cal_nll_diff"])
            if err["epoch"] != 0 or err["lr_diff"] > 1e-12 or err["pen_diff"] > 1e-12:
                max_par_ep_mismatch += 1
        parity[key] = row
    # response parity at scale equal historical pen
    resp_par = {"n_checked": 0, "max_err": 0.0, "mismatches": []}
    for (s, dom, mp, b, t) in cells:
        hm = hist_meta(s, dom, mp, b, t)
        stag = f"scale{str(hm['pen']).replace('.', 'p')}"
        fp = os.path.join(G2_DIR, "response", f"seed{s}", f"{dom}_{mp}_{b}_{t}_{stag}.npz")
        if not os.path.exists(fp):
            continue
        resp_par["n_checked"] += 1
        z = np.load(fp); hz = np.load(os.path.join(COM.A35_STAGE, "runs", f"seed{s}", f"{dom}_{mp}_{b}_{t}_MSCR_FULL.npz"))
        e = {"epoch": int(z["epoch"]) - int(hz["epoch"]),
             "logits_ev_max_diff": float(np.max(np.abs(z["logits_ev"].astype(np.float64) - hz["logits_ev"].astype(np.float64)))),
             "val_nll_diff": abs(float(z["val_nll"]) - float(hz["val_nll"]))}
        resp_par["max_err"] = max(resp_par["max_err"], e["logits_ev_max_diff"], e["val_nll_diff"])
        if e["epoch"] != 0 or e["logits_ev_max_diff"] > 1e-5 or e["val_nll_diff"] > 1e-6:
            resp_par["mismatches"].append({"cell": [s, dom, mp, b, t], **e})
    # penalty response summary: per domain/task/scale mean val_sel_nll, train loss, gate, hinge, selected epoch
    resp_rows = []
    for dom in ("comm", "cremad"):
        mpc = "M0_contig" if dom == "comm" else "G0_valence_arousal"
        bud = "B1026" if dom == "comm" else "B_full"
        for task in ("Task_A", "Task_B"):
            for scale in RESPONSE_SCALES:
                stag = f"scale{str(scale).replace('.', 'p')}"
                vals = {"val_nll": [], "raw_nll": [], "acc": [], "epoch": [], "gate": [], "hinge": [], "train_total": [], "train_task": []}
                for s in COM.SEEDS:
                    fp = os.path.join(G2_DIR, "response", f"seed{s}", f"{dom}_{mpc}_{bud}_{task}_{stag}.npz")
                    if not os.path.exists(fp):
                        continue
                    z = np.load(fp)
                    vals["val_nll"].append(float(z["val_nll"])); vals["raw_nll"].append(float(z["raw_nll"]))
                    vals["acc"].append(float(z["raw_acc"])); vals["epoch"].append(int(z["epoch"]))
                    if "history_json" in z.files:
                        hist = json.loads(str(z["history_json"]))
                        epi = int(z["epoch"]) - 1
                        if 0 <= epi < len(hist):
                            vals["train_total"].append(hist[epi].get("train_total_loss", float("nan")))
                            vals["train_task"].append(hist[epi].get("train_task_loss", float("nan")))
                            vals["gate"].append(hist[epi].get("train_gate_mean", float("nan")))
                            vals["hinge"].append(hist[epi].get("train_syn_active_frac", float("nan")))
                if vals["val_nll"]:
                    resp_rows.append({"domain": dom, "task": task, "scale": scale,
                                      "n": len(vals["val_nll"]),
                                      "mean_val_nll": float(np.mean(vals["val_nll"])),
                                      "mean_raw_nll": float(np.mean(vals["raw_nll"])),
                                      "mean_acc": float(np.mean(vals["acc"])),
                                      "mean_epoch": float(np.mean(vals["epoch"])),
                                      "epoch1_frac": float(np.mean(np.array(vals["epoch"]) == 1)),
                                      "mean_gate": float(np.nanmean(vals["gate"])),
                                      "mean_hinge_active_frac": float(np.nanmean(vals["hinge"])),
                                      "mean_train_total_loss": float(np.nanmean(vals["train_total"])) if vals["train_total"] else None})
    # per-epoch diagnostics summary of replay (selected epoch and first epochs)
    replay_summary = {}
    for (s, dom, mp, b, t) in cells:
        fp = os.path.join(G2_DIR, "replay", f"seed{s}", f"{dom}_{mp}_{b}_{t}.npz")
        if not os.path.exists(fp):
            continue
        z = np.load(fp); hist = json.loads(str(z["history_json"]))
        sel = int(z["epoch"])
        key = f"seed{s}_{dom}_{t}"
        replay_summary[key] = {
            "selected_epoch": sel, "n_epochs_run": len(hist),
            "selected_row": hist[sel - 1] if 0 < sel <= len(hist) else None,
            "epoch1_row": hist[0] if hist else None,
            "last_row": hist[-1] if hist else None,
        }
    # batch variant summary
    batch_summary = {}
    for (s, dom, mp, b, t) in [c for c in cells if c[0] == 42]:
        base = np.load(os.path.join(G2_DIR, "replay", f"seed42", f"{dom}_{mp}_{b}_{t}.npz"))
        for vname in ("batch_order_alt1", "batch_order_alt2", "batch_size_128", "batch_size_512"):
            fp = os.path.join(G2_DIR, "batch", "seed42", f"{dom}_{mp}_{b}_{t}_{vname}.npz")
            if not os.path.exists(fp):
                continue
            z = np.load(fp)
            batch_summary[f"seed42_{dom}_{t}_{vname}"] = {
                "epoch": int(z["epoch"]), "raw_nll": float(z["raw_nll"]), "raw_acc": float(z["raw_acc"]),
                "val_nll": float(z["val_nll"]),
                "delta_raw_nll_vs_fixed_lr_pen_replay": float(z["raw_nll"]) - float(base["raw_nll"]),
            }
    # per-batch dispersion from replay selected-epoch? batch_records stored; aggregate over all epoch batches, selected epoch batches
    batch_disp = {}
    for (s, dom, mp, b, t) in cells:
        fp = os.path.join(G2_DIR, "replay", f"seed{s}", f"{dom}_{mp}_{b}_{t}.npz")
        if not os.path.exists(fp):
            continue
        z = np.load(fp)
        if "batch_records_json" not in z.files:
            continue
        br = json.loads(str(z["batch_records_json"]))
        if not br:
            continue
        def cv(key):
            arr = np.array([x[key] for x in br if x.get(key) is not None], dtype=float)
            return float(np.std(arr) / max(abs(np.mean(arr)), 1e-12)) if arr.size else None
        batch_disp[f"seed{s}_{dom}_{t}"] = {"n_batches": len(br),
            "cv_train_total_loss": cv("train_total_loss"), "cv_gate_mean": cv("gate_mean"),
            "cv_grad_task_fusion_norm": cv("grad_task_fusion_norm"),
            "cv_grad_dom_fusion_norm": cv("grad_dom_fusion_norm"),
            "cv_grad_syn_fusion_norm": cv("grad_syn_fusion_norm"),
            "cv_param_update_fusion_norm": cv("param_update_fusion_norm")}
    status = "A3_6R_GATE2_DIAGNOSTICS_VERIFIED" if (
        max_plain_err <= 1e-5 and max_replay_err <= 1e-5 and max_par_ep_mismatch == 0
        and resp_par["n_checked"] == 20 and resp_par["max_err"] <= 1e-5 and len(resp_par["mismatches"]) == 0
    ) else "A3_6R_GATE2_DIAGNOSTICS_FAILED"
    rec = {"schema_version": "paper_a_a3_6r_gate2_diagnostics_v1", "status": status,
           "parity": {"n_cells": len(cells), "max_plain_metric_err": max_plain_err,
                      "max_replay_metric_err": max_replay_err, "n_epoch_lr_pen_mismatches": max_par_ep_mismatch,
                      "per_cell": parity, "response_scale_parity": resp_par},
           "penalty_response_curves": resp_rows, "replay_summary": replay_summary,
           "batch_variants": batch_summary, "per_batch_dispersion": batch_disp}
    json.dump(rec, open(os.path.join(RECEIPTS, "A3_6R_GATE2_DIAGNOSTICS_RECEIPT.json"), "w"), indent=2, sort_keys=True, default=str)
    print(json.dumps({"status": status, "parity": {k: v for k, v in rec["parity"].items() if k != "per_cell"},
                      "n_response_rows": len(resp_rows), "n_batch_variants": len(batch_summary)}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("plain", "replay", "response", "batch", "analyze"), required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()
    if args.mode != "analyze":
        torch.set_num_threads(2)
    if args.mode == "plain":
        do_plain(args.seed, args.device)
    elif args.mode == "replay":
        do_replay(args.seed, args.device)
    elif args.mode == "response":
        do_response(args.seed, args.device)
    elif args.mode == "batch":
        do_batch(args.seed, args.device)
    else:
        cmd_analyze()


if __name__ == "__main__":
    main()

"""A3-3A Gate 1 & Gate 2: Source-Faithful SynIB Evaluation on A3-2R CONCAT.

Implements exact official mechanics from kkontras/SynIB (3f3d3b86...):
  - `src/synib/models/vlm/synib_mask_model.py`:
      * LayerNorm(z1), LayerNorm(z2) before fusion (line 1221-1222)
      * Batch-permutation fill eps = z[torch.randperm(z.size(0))] (line 724-726)
      * Destroy probability p_destroy = 0.20 (keep = rand < p)
      * Gaussian KL: 0.5 * sum(exp(logvar) + mu^2 - 1 - logvar, dim=1).mean() (line 634-635)
      * Unimodal-anchor KL: F.kl_div(log_softmax(pred_masked), softmax(target.detach()), reduction="batchmean") (line 1353-1356)
      * Official anchor indexing: randmask0 (z2 masked) -> uni_pred_2; randmask1 (z1 masked) -> uni_pred_1 (line 1299-1300)

Modes:
  --mode fidelity : Fixed-fixture checks (zero-penalty vanilla parity, KL math,
                    batch-perm distribution, gradient finiteness & detach routing).
  --mode train    : Run 1 seed across both mappings, 3 budgets, 2 tasks, 5 methods, 2 inits.
  --mode analyze  : Aggregate 10-seed paired inference (df=9, Bonferroni M=6).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.special import logsumexp
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROTO_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_3A_FROZEN_PROTOCOL.json")
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
COMM_DIR = os.path.join(DATA_ROOT, "paper_a-a2s4/features")
MAN_DIR = os.path.join(DATA_ROOT, "paper_a-a3_2r/manifests")
STAGE = os.path.join(DATA_ROOT, "paper_a-a3_3a")


def load_proto() -> dict[str, Any]:
    with open(PROTO_PATH, "r", encoding="utf-8") as fp:
        return json.load(fp)


def eval_metrics_np(logits: np.ndarray, y: np.ndarray, n_cls: int = 3) -> dict[str, float]:
    lse = logsumexp(logits, axis=1)
    nll = float(np.mean(lse - logits[np.arange(len(y)), y]))
    pred = np.argmax(logits, axis=1)
    acc = float(np.mean(pred == y))
    f1s = []
    for k in range(n_cls):
        tp = float(np.sum((pred == k) & (y == k)))
        fp = float(np.sum((pred == k) & (y != k)))
        fn = float(np.sum((pred != k) & (y == k)))
        d = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / d) if d > 0.0 else 0.0)
    # 10-bin ECE
    probs = np.exp(logits - lse[:, None])
    conf = np.max(probs, axis=1)
    corr = (pred == y).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= b0) & (conf <= b1)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(corr[m])) - float(np.mean(conf[m])))
    return {"nll": nll, "acc": acc, "macro_f1": float(np.mean(f1s)), "ece": ece}


def build_synib_concat(d_in: int = 512, h: int = 64, n_cls: int = 3, method: str = "VANILLA"):
    import torch
    from torch import nn
    from torch.nn import functional as F

    def enc():
        return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, h), nn.GELU())

    class SynIBConcat(nn.Module):
        def __init__(self):
            super().__init__()
            self.method = method
            self.e1 = enc()
            self.e2 = enc()
            self.trunk = nn.Sequential(nn.Linear(2 * h, h), nn.GELU())
            self.cls_head = nn.Linear(h, n_cls)
            if method in ("SYNIB_RAND_GAUSS", "CTRL_CONF_PEN"):
                # Official SynIB logvar_head mapping fusion feature -> class log-variance
                self.logvar_head = nn.Linear(h, n_cls)
            if method == "SYNIB_RAND_U":
                self.u1_head = nn.Linear(h, n_cls)
                self.u2_head = nn.Linear(h, n_cls)

        def encode(self, x1, x2):
            z1 = F.layer_norm(self.e1(x1), (self.e1[-2].out_features,))
            z2 = F.layer_norm(self.e2(x2), (self.e2[-2].out_features,))
            return z1, z2

        def fuse(self, z1, z2):
            feat = self.trunk(torch.cat([z1, z2], dim=-1))
            return self.cls_head(feat), feat

        @staticmethod
        def rand_perm_mask(z, p_destroy: float):
            keep = (torch.rand_like(z) < p_destroy).to(z.dtype)
            eps = z[torch.randperm(z.size(0), device=z.device)]
            return (1.0 - keep) * z + keep * eps

        @staticmethod
        def gaussian_kl(mu, logvar):
            # Official synib_mask_model.py:634-635
            return 0.5 * torch.sum(torch.exp(logvar) + mu ** 2 - 1.0 - logvar, dim=1).mean()

        @staticmethod
        def uni_anchor_kl(pred_masked, target_uni):
            # Official synib_mask_model.py:1353-1356
            return F.kl_div(
                F.log_softmax(pred_masked, dim=-1),
                F.softmax(target_uni.detach(), dim=-1),
                reduction="batchmean",
            )

        def forward_logits(self, x1, x2):
            z1, z2 = self.encode(x1, x2)
            logits, _ = self.fuse(z1, z2)
            return logits

        def training_loss(self, x1, x2, y, pen_w: float, p_destroy: float = 0.20):
            z1, z2 = self.encode(x1, x2)
            logits, feat = self.fuse(z1, z2)
            loss = F.cross_entropy(logits, y)
            if pen_w == 0.0 or self.method == "VANILLA":
                return loss, {"ce": float(loss.item()), "reg": 0.0}

            if self.method == "SYNIB_RAND_GAUSS":
                tz1 = self.rand_perm_mask(z1, p_destroy)
                tz2 = self.rand_perm_mask(z2, p_destroy)
                lm0, fm0 = self.fuse(z1, tz2)  # randmask0: z2 destroyed
                lm1, fm1 = self.fuse(tz1, z2)  # randmask1: z1 destroyed
                kl1 = self.gaussian_kl(lm0, self.logvar_head(fm0))
                kl2 = self.gaussian_kl(lm1, self.logvar_head(fm1))
                reg = pen_w * (kl1 + kl2)
                return loss + reg, {"ce": float(loss.item()), "reg": float(reg.item())}

            if self.method == "SYNIB_RAND_U":
                u1 = self.u1_head(z1)
                u2 = self.u2_head(z2)
                ce_u = F.cross_entropy(u1, y) + F.cross_entropy(u2, y)
                tz1 = self.rand_perm_mask(z1, p_destroy)
                tz2 = self.rand_perm_mask(z2, p_destroy)
                lm0, _ = self.fuse(z1, tz2)  # randmask0: z2 destroyed
                lm1, _ = self.fuse(tz1, z2)  # randmask1: z1 destroyed
                # Exact official indexing (synib_mask_model.py:1299-1300):
                # randmask0 -> uni_pred_2.detach(), randmask1 -> uni_pred_1.detach()
                kl1 = self.uni_anchor_kl(lm0, u2)
                kl2 = self.uni_anchor_kl(lm1, u1)
                reg = pen_w * (kl1 + kl2)
                return loss + ce_u + reg, {"ce": float(loss.item()), "reg": float(reg.item())}

            if self.method == "CTRL_MASK_CE":
                tz1 = self.rand_perm_mask(z1, p_destroy)
                tz2 = self.rand_perm_mask(z2, p_destroy)
                lm0, _ = self.fuse(z1, tz2)
                lm1, _ = self.fuse(tz1, z2)
                reg = pen_w * 0.5 * (F.cross_entropy(lm0, y) + F.cross_entropy(lm1, y))
                return loss + reg, {"ce": float(loss.item()), "reg": float(reg.item())}

            if self.method == "CTRL_CONF_PEN":
                kl = self.gaussian_kl(logits, self.logvar_head(feat))
                reg = pen_w * kl
                return loss + reg, {"ce": float(loss.item()), "reg": float(reg.item())}

            raise ValueError(self.method)

    return SynIBConcat()


def mode_fidelity() -> None:
    import torch
    from torch.nn import functional as F

    torch.manual_seed(123)
    x1 = torch.randn(32, 512)
    x2 = torch.randn(32, 512)
    y = torch.randint(0, 3, (32,))

    # 1. Zero-penalty parity across ALL methods against VANILLA
    m_van = build_synib_concat(method="VANILLA")
    sd_van = {k: v.clone() for k, v in m_van.state_dict().items()}
    l_van, _ = m_van.training_loss(x1, x2, y, pen_w=0.0)
    zero_parity = {}
    for meth in ("SYNIB_RAND_GAUSS", "SYNIB_RAND_U", "CTRL_MASK_CE", "CTRL_CONF_PEN"):
        m = build_synib_concat(method=meth)
        m.load_state_dict(sd_van, strict=False)
        lv, _ = m.training_loss(x1, x2, y, pen_w=0.0)
        zero_parity[meth] = float(abs(lv.item() - l_van.item()))

    # 2. Exact Gaussian KL closed-form check
    mu = torch.tensor([[1.0, -0.5, 0.25], [0.0, 2.0, -1.0]])
    logvar = torch.tensor([[0.2, -0.3, 0.0], [0.5, -0.1, 0.4]])
    kl_got = float(build_synib_concat().gaussian_kl(mu, logvar).item())
    kl_ref = float((0.5 * (np.exp(logvar.numpy()) + mu.numpy() ** 2 - 1.0 - logvar.numpy()).sum(axis=1)).mean())

    # 3. Exact uni_anchor_kl detach routing & value check
    pm = torch.randn(8, 3, requires_grad=True)
    tu = torch.randn(8, 3, requires_grad=True)
    kl_u = build_synib_concat().uni_anchor_kl(pm, tu)
    kl_u.backward()
    detach_ok = (tu.grad is None) and (pm.grad is not None) and bool(torch.isfinite(pm.grad).all())
    # Verify exact forward KL formula
    p_t = F.softmax(tu.detach(), dim=-1).numpy()
    p_m = F.softmax(pm.detach(), dim=-1).numpy()
    kl_u_ref = float(np.sum(p_t * (np.log(p_t) - np.log(p_m))) / 8.0)

    # 4. Batch-perm fill empirical destroy rate check
    z = torch.arange(1000 * 64, dtype=torch.float32).reshape(1000, 64)
    tz = build_synib_concat().rand_perm_mask(z, 0.20)
    destroy_rate = float((tz != z).float().mean().item())

    # 5. Gradient finiteness for all 5 methods at pen_w=1.0
    grad_ok = {}
    for meth in ("VANILLA", "SYNIB_RAND_GAUSS", "SYNIB_RAND_U", "CTRL_MASK_CE", "CTRL_CONF_PEN"):
        m = build_synib_concat(method=meth)
        loss, _ = m.training_loss(x1, x2, y, pen_w=1.0)
        loss.backward()
        grad_ok[meth] = bool(torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    checks = {
        "zero_penalty_vanilla_parity": bool(max(zero_parity.values()) == 0.0),
        "gaussian_kl_exact": bool(abs(kl_got - kl_ref) <= 1e-6),
        "uni_anchor_kl_exact_and_detached": bool(detach_ok and abs(float(kl_u.item()) - kl_u_ref) <= 1e-6),
        "batch_perm_destroy_rate_near_0p20": bool(abs(destroy_rate - 0.20) <= 0.015),
        "all_methods_finite_grads": bool(all(grad_ok.values())),
    }
    receipt = {
        "schema_version": "paper_a_a3_3a_fidelity_v1",
        "status": "A3_3A_FIDELITY_VERIFIED" if all(checks.values()) else "A3_3A_FIDELITY_FAILED",
        "checks": checks,
        "zero_parity_diff": zero_parity,
        "gaussian_kl_diff": abs(kl_got - kl_ref),
        "uni_anchor_kl_diff": abs(float(kl_u.item()) - kl_u_ref),
        "empirical_destroy_rate": destroy_rate,
        "grad_ok": grad_ok,
    }
    os.makedirs(RECEIPTS, exist_ok=True)
    with open(os.path.join(RECEIPTS, "A3_3A_GATE1_FIDELITY_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps(receipt, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


def train_eval_cell(method, x1_tr, x2_tr, y_tr, x1_va, x2_va, y_va, x1_ev, x2_ev, y_ev,
                    lr_grid, pen_grid, wd, p_destroy, init_seed, max_epochs, patience, batch_size, device):
    import torch
    from torch.nn import functional as F

    x1_tr_t = torch.as_tensor(x1_tr, dtype=torch.float32, device=device)
    x2_tr_t = torch.as_tensor(x2_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    x1_va_t = torch.as_tensor(x1_va, dtype=torch.float32, device=device)
    x2_va_t = torch.as_tensor(x2_va, dtype=torch.float32, device=device)
    y_va_t = torch.as_tensor(y_va, dtype=torch.long, device=device)
    x1_ev_t = torch.as_tensor(x1_ev, dtype=torch.float32, device=device)
    x2_ev_t = torch.as_tensor(x2_ev, dtype=torch.float32, device=device)

    n = x1_tr_t.shape[0]
    best_overall = float("inf")
    best_logits_ev = None
    best_meta = {}

    for lr in lr_grid:
        for pen in pen_grid:
            torch.manual_seed(init_seed)
            np.random.seed(init_seed)
            model = build_synib_concat(x1_tr.shape[1], 64, 3, method=method).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(wd))
            best_va = float("inf"); best_state = None; best_ep = 0; bad = 0
            for ep in range(1, max_epochs + 1):
                model.train()
                perm = torch.randperm(n, device=device)
                for s in range(0, n, batch_size):
                    idx = perm[s:s + batch_size]
                    opt.zero_grad(set_to_none=True)
                    loss, _ = model.training_loss(x1_tr_t[idx], x2_tr_t[idx], y_tr_t[idx], float(pen), p_destroy)
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    va_loss = float(F.cross_entropy(model.forward_logits(x1_va_t, x2_va_t), y_va_t).item())
                if va_loss < best_va - 1e-6:
                    best_va = va_loss; best_ep = ep
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
            if best_va < best_overall:
                best_overall = best_va
                model.load_state_dict(best_state)
                model.eval()
                with torch.no_grad():
                    best_logits_ev = model.forward_logits(x1_ev_t, x2_ev_t).cpu().numpy().astype(np.float64)
                best_meta = {"lr": float(lr), "pen": float(pen), "epoch": int(best_ep), "val_nll": float(best_va)}
    return {"metrics": eval_metrics_np(best_logits_ev, y_ev, 3), "meta": best_meta, "logits_ev": best_logits_ev}


def mode_train(proto: dict[str, Any], seed: int, device_str: str) -> None:
    import torch
    t0 = time.time()
    device = torch.device(device_str)
    out_dir = os.path.join(STAGE, "runs", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    feat = np.load(os.path.join(COMM_DIR, f"seed{seed}", "resnet18_imagenet1k_v1_pooled_features.npz"))
    tr_x = feat["train_features"].astype(np.float32)
    te_x = feat["test_features"].astype(np.float32)
    tr_cfg = proto["training_recipe"]
    methods = ("VANILLA", "SYNIB_RAND_GAUSS", "SYNIB_RAND_U", "CTRL_MASK_CE", "CTRL_CONF_PEN")
    rows = []

    for mname in proto["data_and_manifests"]["mappings"]:
        mf = np.load(os.path.join(MAN_DIR, f"perm_no_self_seed{seed}_{mname}.npz"))
        f1, f2, fb1, fb2 = mf["f1"], mf["f2"], mf["fb1"], mf["fb2"]
        v1, v2, vb1, vb2 = mf["v1"], mf["v2"], mf["vb1"], mf["vb2"]
        e1, e2, eb1, eb2 = mf["e1"], mf["e2"], mf["eb1"], mf["eb2"]
        fit_imgs = mf["fit_imgs"]
        mu = tr_x[fit_imgs].mean(axis=0, keepdims=True)
        sd = np.maximum(tr_x[fit_imgs].std(axis=0, keepdims=True), 1e-6)
        Ztr = ((tr_x - mu) / sd).astype(np.float32)
        Zev = ((te_x - mu) / sd).astype(np.float32)
        x1_va, x2_va = Ztr[v1], Ztr[v2]
        x1_ev, x2_ev = Zev[e1], Zev[e2]
        for bname in ("B1026", "B4095", "B8190"):
            idx = mf[f"idx_{bname}"]
            x1_tr, x2_tr = Ztr[f1[idx]], Ztr[f2[idx]]
            for tname in ("Task_A", "Task_B"):
                # Reuse exact task matrices from A3_2R protocol
                tmat = [[2, 2, 1], [2, 1, 0], [1, 0, 0]] if tname == "Task_A" else [[2, 2, 1], [2, 1, 0], [0, 0, 1]]
                tm = np.asarray(tmat, dtype=np.int64)
                y_tr, y_va, y_ev = tm[fb1[idx], fb2[idx]], tm[vb1, vb2], tm[eb1, eb2]
                for meth in methods:
                    for iseed in proto["data_and_manifests"]["init_seeds"]:
                        cp = os.path.join(out_dir, f"{mname}_{bname}_{tname}_{meth}_init{iseed}.npz")
                        if not os.path.exists(cp):
                            r = train_eval_cell(
                                meth, x1_tr, x2_tr, y_tr, x1_va, x2_va, y_va, x1_ev, x2_ev, y_ev,
                                tr_cfg["lr_grid"], tr_cfg["penalty_grid"][meth], tr_cfg["wd"], tr_cfg["p_destroy"],
                                int(iseed) + seed * 10, tr_cfg["max_epochs"], tr_cfg["patience"], tr_cfg["batch_size"], device,
                            )
                            np.savez(cp, logits_ev=r["logits_ev"], y_ev=y_ev,
                                     nll=r["metrics"]["nll"], acc=r["metrics"]["acc"],
                                     macro_f1=r["metrics"]["macro_f1"], ece=r["metrics"]["ece"],
                                     lr=r["meta"]["lr"], pen=r["meta"]["pen"], epoch=r["meta"]["epoch"], val_nll=r["meta"]["val_nll"])
                        zc = np.load(cp)
                        rows.append({"seed": seed, "mapping": mname, "budget": bname, "task": tname,
                                     "method": meth, "init_seed": int(iseed),
                                     "nll": float(zc["nll"]), "acc": float(zc["acc"]),
                                     "macro_f1": float(zc["macro_f1"]), "ece": float(zc["ece"]),
                                     "pen": float(zc["pen"])})
        print(f"[A3-3A seed{seed} {mname}] done elapsed={time.time()-t0:.1f}s", flush=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump({"seed": seed, "elapsed_s": float(time.time() - t0), "rows": rows}, fp, indent=2)
    print(f"[A3-3A seed{seed}] COMPLETE elapsed={time.time()-t0:.1f}s rows={len(rows)}", flush=True)


def paired_ci(vals: list[float] | np.ndarray, m_bonf: int = 1) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    n = a.size
    m = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = sd / math.sqrt(n)
    tc = float(student_t.ppf(1.0 - 0.05 / (2.0 * m_bonf), df=n - 1))
    return {"mean": m, "sd": sd, "se": se, "ci_lo": m - tc * se, "ci_hi": m + tc * se, "n": int(n)}


def mode_analyze(proto: dict[str, Any]) -> None:
    seeds = proto["data_and_manifests"]["seeds"]
    methods = ("VANILLA", "SYNIB_RAND_GAUSS", "SYNIB_RAND_U", "CTRL_MASK_CE", "CTRL_CONF_PEN")
    grp: dict[tuple, list[dict]] = defaultdict(list)
    for s in seeds:
        with open(os.path.join(STAGE, "runs", f"seed{s}", "summary.json"), "r", encoding="utf-8") as fp:
            for r in json.load(fp)["rows"]:
                grp[(r["seed"], r["mapping"], r["budget"], r["task"], r["method"])].append(r)

    def mm(s, m, b, t, meth, k="nll"):
        return float(np.mean([x[k] for x in grp[(s, m, b, t, meth)]]))

    agg: dict[str, Any] = {}
    for b in ("B1026", "B4095", "B8190"):
        agg[b] = {}
        for t in ("Task_A", "Task_B"):
            agg[b][t] = {}
            for meth in methods:
                nlls = [float(np.mean([mm(s, m, b, t, meth, "nll") for m in ("M0_contig", "M1_strided")])) for s in seeds]
                accs = [float(np.mean([mm(s, m, b, t, meth, "acc") for m in ("M0_contig", "M1_strided")])) for s in seeds]
                eces = [float(np.mean([mm(s, m, b, t, meth, "ece") for m in ("M0_contig", "M1_strided")])) for s in seeds]
                agg[b][t][meth] = {"nll_mean": float(np.mean(nlls)), "acc_mean": float(np.mean(accs)), "ece_mean": float(np.mean(eces))}

    contrasts: dict[str, Any] = {}
    for b in ("B1026", "B4095", "B8190"):
        contrasts[b] = {}
        for meth in ("SYNIB_RAND_GAUSS", "SYNIB_RAND_U", "CTRL_MASK_CE", "CTRL_CONF_PEN"):
            gA, gB, D = [], [], []
            for s in seeds:
                ga = float(np.mean([mm(s, m, b, "Task_A", "VANILLA") - mm(s, m, b, "Task_A", meth) for m in ("M0_contig", "M1_strided")]))
                gb = float(np.mean([mm(s, m, b, "Task_B", "VANILLA") - mm(s, m, b, "Task_B", meth) for m in ("M0_contig", "M1_strided")]))
                gA.append(ga); gB.append(gb); D.append(gb - ga)
            contrasts[b][meth] = {
                "G_A_ci95": paired_ci(gA, 1),
                "G_B_ci95": paired_ci(gB, 1),
                "D_syn_ci95": paired_ci(D, 1),
                "D_syn_bonf6": paired_ci(D, 6),
                "G_B_bonf6": paired_ci(gB, 6),
                "seeds_D": D,
            }

    receipt = {
        "schema_version": "paper_a_a3_3a_results_v1",
        "status": "A3_3A_RESULTS_COMPUTED",
        "date": "2026-12-26",
        "aggregate": agg,
        "contrasts": contrasts,
    }
    with open(os.path.join(RECEIPTS, "A3_3A_GATE2_RESULTS_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps({
        "B1026_GAUSS": contrasts["B1026"]["SYNIB_RAND_GAUSS"]["D_syn_ci95"],
        "B1026_U": contrasts["B1026"]["SYNIB_RAND_U"]["D_syn_ci95"],
        "B1026_MASK_CE": contrasts["B1026"]["CTRL_MASK_CE"]["D_syn_ci95"],
        "B1026_CONF_PEN": contrasts["B1026"]["CTRL_CONF_PEN"]["D_syn_ci95"],
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("fidelity", "train", "analyze"), required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()
    proto = load_proto()
    if args.mode == "fidelity":
        mode_fidelity()
    elif args.mode == "train":
        mode_train(proto, args.seed, args.device)
    else:
        mode_analyze(proto)


if __name__ == "__main__":
    main()

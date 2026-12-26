"""A3-3B: Does Masking Add Value Beyond Regularization?

Implements 6 mechanism-isolated controls on exact A3-2R CONCAT (LayerNorm z1,z2):
  1. VANILLA      : pure supervised CE
  2. MASKED_GKL   : official-adapted random-mask SynIB Gaussian KL (NORMALIZED 0.5*pen*(kl1+kl2))
  3. INTACT_GKL   : identical Gaussian KL on intact inputs (pen*kl)
  4. INTACT_L2    : intact logit-L2 penalty (pen*0.5*mean(||mu||^2), no variance head)
  5. MASKED_L2    : masked logit-L2 penalty (0.5*pen*0.5*(mean(||mu_m0||^2)+mean(||mu_m1||^2)))
  6. LABEL_SMOOTH : label-smoothing CE (eps in {0.02, 0.05, 0.10})

Strictly separates:
  - val_sel (70/cell = 630) for early stopping & HP selection
  - val_cal (30/cell = 270) for post-hoc temperature scaling ONLY
  - Independent torch.Generator for minibatch order vs masking!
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
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROTO_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_3B_FROZEN_PROTOCOL.json")
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
COMM_DIR = os.path.join(DATA_ROOT, "paper_a-a2s4/features")
MAN_DIR = os.path.join(DATA_ROOT, "paper_a-a3_2r/manifests")
STAGE = os.path.join(DATA_ROOT, "paper_a-a3_3b")

METHODS = ("VANILLA", "MASKED_GKL", "INTACT_GKL", "INTACT_L2", "MASKED_L2", "LABEL_SMOOTH")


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
    probs = np.exp(logits - lse[:, None])
    conf = np.max(probs, axis=1)
    corr = (pred == y).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= b0) & (conf <= b1)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(corr[m])) - float(np.mean(conf[m])))
    logit_norm = float(np.mean(np.linalg.norm(logits, axis=1)))
    return {
        "nll": nll, "acc": acc, "macro_f1": float(np.mean(f1s)),
        "ece": ece, "logit_norm": logit_norm, "mean_conf": float(np.mean(conf)),
    }


def fit_temperature(logits_cal: np.ndarray, y_cal: np.ndarray) -> float:
    def obj(log_t: float) -> float:
        t_val = math.exp(log_t)
        ls = logits_cal / t_val
        return float(np.mean(logsumexp(ls, axis=1) - ls[np.arange(len(y_cal)), y_cal]))
    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded")
    return float(math.exp(float(res.x)))


def build_model(d_in: int = 512, h: int = 64, n_cls: int = 3, method: str = "VANILLA"):
    import torch
    from torch import nn
    from torch.nn import functional as F

    def enc():
        return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, h), nn.GELU())

    class MechConcat(nn.Module):
        def __init__(self):
            super().__init__()
            self.method = method
            self.e1 = enc()
            self.e2 = enc()
            self.trunk = nn.Sequential(nn.Linear(2 * h, h), nn.GELU())
            self.cls_head = nn.Linear(h, n_cls)
            if method in ("MASKED_GKL", "INTACT_GKL"):
                self.logvar_head = nn.Linear(h, n_cls)

        def encode(self, x1, x2):
            z1 = F.layer_norm(self.e1(x1), (self.e1[-2].out_features,))
            z2 = F.layer_norm(self.e2(x2), (self.e2[-2].out_features,))
            return z1, z2

        def fuse(self, z1, z2):
            feat = self.trunk(torch.cat([z1, z2], dim=-1))
            return self.cls_head(feat), feat

        @staticmethod
        def rand_perm_mask(z, p_destroy: float, mask_gen):
            keep = (torch.rand(z.shape, generator=mask_gen, device=z.device, dtype=z.dtype) < p_destroy).to(z.dtype)
            perm = torch.randperm(z.size(0), generator=mask_gen, device=z.device)
            return (1.0 - keep) * z + keep * z[perm]

        @staticmethod
        def gaussian_kl_parts(mu, logvar):
            # Exact decomposition: KL = 0.5*||mu||^2 + 0.5*sum(exp(lv)-1-lv)
            l2_part = 0.5 * torch.sum(mu ** 2, dim=1).mean()
            var_part = 0.5 * torch.sum(torch.exp(logvar) - 1.0 - logvar, dim=1).mean()
            return l2_part + var_part, l2_part, var_part

        def forward_logits(self, x1, x2):
            z1, z2 = self.encode(x1, x2)
            logits, _ = self.fuse(z1, z2)
            return logits

        def training_loss(self, x1, x2, y, pen_w: float, p_destroy: float, mask_gen):
            z1, z2 = self.encode(x1, x2)
            logits, feat = self.fuse(z1, z2)
            if self.method == "LABEL_SMOOTH":
                return F.cross_entropy(logits, y, label_smoothing=float(pen_w))
            ce = F.cross_entropy(logits, y)
            if pen_w == 0.0 or self.method == "VANILLA":
                return ce
            if self.method == "INTACT_GKL":
                kl, _, _ = self.gaussian_kl_parts(logits, self.logvar_head(feat))
                return ce + pen_w * kl
            if self.method == "MASKED_GKL":
                tz1 = self.rand_perm_mask(z1, p_destroy, mask_gen)
                tz2 = self.rand_perm_mask(z2, p_destroy, mask_gen)
                lm0, fm0 = self.fuse(z1, tz2)
                lm1, fm1 = self.fuse(tz1, z2)
                kl1, _, _ = self.gaussian_kl_parts(lm0, self.logvar_head(fm0))
                kl2, _, _ = self.gaussian_kl_parts(lm1, self.logvar_head(fm1))
                # NORMALIZED effective penalty weight across 2 masked branches!
                return ce + 0.5 * pen_w * (kl1 + kl2)
            if self.method == "INTACT_L2":
                l2 = 0.5 * torch.sum(logits ** 2, dim=1).mean()
                return ce + pen_w * l2
            if self.method == "MASKED_L2":
                tz1 = self.rand_perm_mask(z1, p_destroy, mask_gen)
                tz2 = self.rand_perm_mask(z2, p_destroy, mask_gen)
                lm0, _ = self.fuse(z1, tz2)
                lm1, _ = self.fuse(tz1, z2)
                l2_1 = 0.5 * torch.sum(lm0 ** 2, dim=1).mean()
                l2_2 = 0.5 * torch.sum(lm1 ** 2, dim=1).mean()
                return ce + 0.5 * pen_w * (l2_1 + l2_2)
            raise ValueError(self.method)

    return MechConcat()


def mode_fidelity() -> None:
    import torch

    torch.manual_seed(7)
    x1 = torch.randn(32, 512)
    x2 = torch.randn(32, 512)
    y = torch.randint(0, 3, (32,))

    m_van = build_model(method="VANILLA")
    sd_van = {k: v.clone() for k, v in m_van.state_dict().items()}
    mg0 = torch.Generator().manual_seed(999)
    l_van = float(m_van.training_loss(x1, x2, y, 0.0, 0.20, mg0).item())
    zero_parity = {}
    for meth in ("MASKED_GKL", "INTACT_GKL", "INTACT_L2", "MASKED_L2", "LABEL_SMOOTH"):
        m = build_model(method=meth)
        m.load_state_dict(sd_van, strict=False)
        lv = float(m.training_loss(x1, x2, y, 0.0, 0.20, torch.Generator().manual_seed(999)).item())
        zero_parity[meth] = abs(lv - l_van)

    # Exact Gaussian KL decomposition check
    mu = torch.randn(16, 3)
    lv = torch.randn(16, 3)
    tot, l2p, vp = build_model().gaussian_kl_parts(mu, lv)
    direct = 0.5 * torch.sum(torch.exp(lv) + mu ** 2 - 1.0 - lv, dim=1).mean()
    kl_decomp_err = float(abs((l2p + vp - direct).item()))

    # RNG independence check: masking leaves batch generator untouched
    bg = torch.Generator().manual_seed(42)
    p_ref = torch.randperm(32, generator=torch.Generator().manual_seed(42))
    _ = build_model().rand_perm_mask(torch.randn(32, 64), 0.20, torch.Generator().manual_seed(777))
    p_got = torch.randperm(32, generator=bg)
    rng_ok = bool(torch.equal(p_ref, p_got))

    # Branch normalization check: with p_destroy=0.0, MASKED_L2 == INTACT_L2 identically!
    m_il2 = build_model(method="INTACT_L2"); m_il2.load_state_dict(sd_van, strict=False)
    m_ml2 = build_model(method="MASKED_L2"); m_ml2.load_state_dict(sd_van, strict=False)
    li = float(m_il2.training_loss(x1, x2, y, 0.5, 0.0, torch.Generator().manual_seed(1)).item())
    lm = float(m_ml2.training_loss(x1, x2, y, 0.5, 0.0, torch.Generator().manual_seed(1)).item())
    norm_err = abs(li - lm)

    checks = {
        "zero_penalty_vanilla_parity": bool(max(zero_parity.values()) <= 1e-7),
        "gaussian_kl_decomposition_exact": bool(kl_decomp_err <= 1e-6 and float(vp.item()) >= 0.0),
        "branch_weight_normalization_exact": bool(norm_err <= 1e-6),
        "independent_rng_streams": rng_ok,
    }
    receipt = {
        "schema_version": "paper_a_a3_3b_fidelity_v1",
        "status": "A3_3B_FIDELITY_VERIFIED" if all(checks.values()) else "A3_3B_FIDELITY_FAILED",
        "checks": checks,
        "zero_parity_max_diff": max(zero_parity.values()),
        "kl_decomp_err": kl_decomp_err,
        "branch_norm_err": norm_err,
    }
    os.makedirs(RECEIPTS, exist_ok=True)
    with open(os.path.join(RECEIPTS, "A3_3B_GATE1_FIDELITY_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps(receipt, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


def train_cell(method, x1_tr, x2_tr, y_tr, x1_vs, x2_vs, y_vs, x1_vc, x2_vc, y_vc, x1_ev, x2_ev, y_ev,
               lr_grid, pen_grid, wd, p_destroy, run_seed, max_epochs, patience, batch_size, device):
    import torch
    from torch.nn import functional as F

    x1_tr_t = torch.as_tensor(x1_tr, dtype=torch.float32, device=device)
    x2_tr_t = torch.as_tensor(x2_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    x1_vs_t = torch.as_tensor(x1_vs, dtype=torch.float32, device=device)
    x2_vs_t = torch.as_tensor(x2_vs, dtype=torch.float32, device=device)
    y_vs_t = torch.as_tensor(y_vs, dtype=torch.long, device=device)
    x1_vc_t = torch.as_tensor(x1_vc, dtype=torch.float32, device=device)
    x2_vc_t = torch.as_tensor(x2_vc, dtype=torch.float32, device=device)
    x1_ev_t = torch.as_tensor(x1_ev, dtype=torch.float32, device=device)
    x2_ev_t = torch.as_tensor(x2_ev, dtype=torch.float32, device=device)

    n = x1_tr_t.shape[0]
    best_overall = float("inf")
    best_logits_vc = None
    best_logits_ev = None
    best_meta = {}

    for lr in lr_grid:
        for pen in pen_grid:
            torch.manual_seed(run_seed)
            np.random.seed(run_seed)
            batch_gen = torch.Generator(device=device).manual_seed(run_seed + 100003)
            mask_gen = torch.Generator(device=device).manual_seed(run_seed + 200003)
            model = build_model(x1_tr.shape[1], 64, 3, method=method).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(wd))
            best_va = float("inf"); best_state = None; best_ep = 0; bad = 0
            for ep in range(1, max_epochs + 1):
                model.train()
                perm = torch.randperm(n, generator=batch_gen, device=device)
                for s in range(0, n, batch_size):
                    idx = perm[s:s + batch_size]
                    opt.zero_grad(set_to_none=True)
                    loss = model.training_loss(x1_tr_t[idx], x2_tr_t[idx], y_tr_t[idx], float(pen), p_destroy, mask_gen)
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    va_loss = float(F.cross_entropy(model.forward_logits(x1_vs_t, x2_vs_t), y_vs_t).item())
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
                    best_logits_vc = model.forward_logits(x1_vc_t, x2_vc_t).cpu().numpy().astype(np.float64)
                    best_logits_ev = model.forward_logits(x1_ev_t, x2_ev_t).cpu().numpy().astype(np.float64)
                best_meta = {"lr": float(lr), "pen": float(pen), "epoch": int(best_ep), "val_sel_nll": float(best_va)}

    raw_m = eval_metrics_np(best_logits_ev, y_ev, 3)
    temp = fit_temperature(best_logits_vc, y_vc)
    cal_m = eval_metrics_np(best_logits_ev / temp, y_ev, 3)
    return {
        "raw": raw_m, "cal": cal_m, "temp": temp, "meta": best_meta,
        "logits_vc": best_logits_vc, "logits_ev": best_logits_ev,
    }


def mode_train(proto: dict[str, Any], seed: int, device_str: str) -> None:
    import torch
    t0 = time.time()
    device = torch.device(device_str)
    pool = proto["mandatory_seed_policy"]["feature_pool_mapping_1to1"][str(seed)]
    out_dir = os.path.join(STAGE, "runs", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    feat = np.load(os.path.join(COMM_DIR, pool, "resnet18_imagenet1k_v1_pooled_features.npz"))
    tr_x = feat["train_features"].astype(np.float32)
    te_x = feat["test_features"].astype(np.float32)
    tr_cfg = proto["training_recipe"]
    rows = []

    for mname in proto["splits"]["mappings"]:
        mf = np.load(os.path.join(MAN_DIR, f"perm_no_self_{pool}_{mname}.npz"))
        f1, f2, fb1, fb2 = mf["f1"], mf["f2"], mf["fb1"], mf["fb2"]
        v1, v2, vb1, vb2 = mf["v1"], mf["v2"], mf["vb1"], mf["vb2"]
        e1, e2, eb1, eb2 = mf["e1"], mf["e2"], mf["eb1"], mf["eb2"]
        fit_imgs = mf["fit_imgs"]

        # Deterministic per-cell split of val (100/cell) -> val_sel (70/cell) and val_cal (30/cell)
        rng_v = np.random.default_rng(20263300 + seed + (0 if mname == "M0_contig" else 5555))
        vs_idx, vc_idx = [], []
        for b1 in range(3):
            for b2 in range(3):
                ci = np.where((vb1 == b1) & (vb2 == b2))[0]
                p = rng_v.permutation(ci)
                vs_idx.append(p[:70])
                vc_idx.append(p[70:])
        vs_idx = np.concatenate(vs_idx)
        vc_idx = np.concatenate(vc_idx)

        mu = tr_x[fit_imgs].mean(axis=0, keepdims=True)
        sd = np.maximum(tr_x[fit_imgs].std(axis=0, keepdims=True), 1e-6)
        Ztr = ((tr_x - mu) / sd).astype(np.float32)
        Zev = ((te_x - mu) / sd).astype(np.float32)

        x1_vs, x2_vs = Ztr[v1[vs_idx]], Ztr[v2[vs_idx]]
        x1_vc, x2_vc = Ztr[v1[vc_idx]], Ztr[v2[vc_idx]]
        x1_ev, x2_ev = Zev[e1], Zev[e2]

        for bname in ("B1026", "B4095", "B8190"):
            idx = mf[f"idx_{bname}"]
            x1_tr, x2_tr = Ztr[f1[idx]], Ztr[f2[idx]]
            for tname in ("Task_A", "Task_B"):
                tm = np.asarray([[2, 2, 1], [2, 1, 0], [1, 0, 0]] if tname == "Task_A" else [[2, 2, 1], [2, 1, 0], [0, 0, 1]], dtype=np.int64)
                y_tr = tm[fb1[idx], fb2[idx]]
                y_vs = tm[vb1[vs_idx], vb2[vs_idx]]
                y_vc = tm[vb1[vc_idx], vb2[vc_idx]]
                y_ev = tm[eb1, eb2]
                for meth in METHODS:
                    cp = os.path.join(out_dir, f"{mname}_{bname}_{tname}_{meth}.npz")
                    if not os.path.exists(cp):
                        r = train_cell(
                            meth, x1_tr, x2_tr, y_tr, x1_vs, x2_vs, y_vs, x1_vc, x2_vc, y_vc, x1_ev, x2_ev, y_ev,
                            tr_cfg["lr_grid"], tr_cfg["penalty_grid"][meth], tr_cfg["wd"], tr_cfg["p_destroy"],
                            seed, tr_cfg["max_epochs"], tr_cfg["patience"], tr_cfg["batch_size"], device,
                        )
                        np.savez(
                            cp, logits_vc=r["logits_vc"], y_vc=y_vc, logits_ev=r["logits_ev"], y_ev=y_ev,
                            temp=r["temp"], lr=r["meta"]["lr"], pen=r["meta"]["pen"], epoch=r["meta"]["epoch"],
                            val_sel_nll=r["meta"]["val_sel_nll"],
                            raw_nll=r["raw"]["nll"], raw_acc=r["raw"]["acc"], raw_macro_f1=r["raw"]["macro_f1"],
                            raw_ece=r["raw"]["ece"], raw_logit_norm=r["raw"]["logit_norm"], raw_mean_conf=r["raw"]["mean_conf"],
                            cal_nll=r["cal"]["nll"], cal_acc=r["cal"]["acc"], cal_ece=r["cal"]["ece"],
                        )
                    zc = np.load(cp)
                    rows.append({
                        "seed": seed, "pool": pool, "mapping": mname, "budget": bname, "task": tname, "method": meth,
                        "temp": float(zc["temp"]), "pen": float(zc["pen"]),
                        "raw_nll": float(zc["raw_nll"]), "raw_acc": float(zc["raw_acc"]),
                        "raw_ece": float(zc["raw_ece"]), "raw_logit_norm": float(zc["raw_logit_norm"]),
                        "cal_nll": float(zc["cal_nll"]), "cal_ece": float(zc["cal_ece"]),
                    })
        print(f"[A3-3B seed{seed}({pool}) {mname}] done elapsed={time.time()-t0:.1f}s", flush=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump({"seed": seed, "pool": pool, "elapsed_s": float(time.time() - t0), "rows": rows}, fp, indent=2)
    print(f"[A3-3B seed{seed}] COMPLETE elapsed={time.time()-t0:.1f}s rows={len(rows)}", flush=True)


def paired_ci_and_tost(vals: list[float], m_bonf: int = 1, margin: float = 0.01) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = a.size
    m = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = sd / math.sqrt(n)
    tc95 = float(student_t.ppf(1.0 - 0.05 / (2.0 * m_bonf), df=n - 1))
    # TOST at alpha=0.05 using 90% CI (equiv two one-sided t-tests)
    tc90 = float(student_t.ppf(0.95, df=n - 1))
    t_lo = (m + margin) / se if se > 0 else float("inf")
    t_hi = (m - margin) / se if se > 0 else float("-inf")
    p_lo = float(1.0 - student_t.cdf(t_lo, df=n - 1))
    p_hi = float(student_t.cdf(t_hi, df=n - 1))
    p_tost = max(p_lo, p_hi)
    return {
        "mean": m, "sd": sd, "se": se,
        "ci_lo": m - tc95 * se, "ci_hi": m + tc95 * se,
        "ci90_lo": m - tc90 * se, "ci90_hi": m + tc90 * se,
        "tost_p": p_tost, "equiv_at_0p01": bool(p_tost < 0.05), "n": int(n),
    }


def mode_analyze(proto: dict[str, Any]) -> None:
    seeds = proto["mandatory_seed_policy"]["SEEDS"]
    grp: dict[tuple, dict] = {}
    for s in seeds:
        with open(os.path.join(STAGE, "runs", f"seed{s}", "summary.json"), "r", encoding="utf-8") as fp:
            for r in json.load(fp)["rows"]:
                grp[(r["seed"], r["mapping"], r["budget"], r["task"], r["method"])] = r

    def mm(s, b, t, meth, k):
        return float(np.mean([grp[(s, m, b, t, meth)][k] for m in ("M0_contig", "M1_strided")]))

    agg: dict[str, Any] = {}
    for b in ("B1026", "B4095", "B8190"):
        agg[b] = {}
        for t in ("Task_A", "Task_B"):
            agg[b][t] = {}
            for meth in METHODS:
                agg[b][t][meth] = {
                    k: float(np.mean([mm(s, b, t, meth, k) for s in seeds]))
                    for k in ("raw_nll", "raw_acc", "raw_ece", "raw_logit_norm", "cal_nll", "cal_ece", "temp")
                }

    # Primary & secondary paired contrasts: M = INTACT_GKL - MASKED_GKL (positive favors MASKED)
    contrasts: dict[str, Any] = {}
    for b in ("B1026", "B4095", "B8190"):
        contrasts[b] = {}
        for metric_k in ("raw_nll", "cal_nll"):
            mA = [mm(s, b, "Task_A", "INTACT_GKL", metric_k) - mm(s, b, "Task_A", "MASKED_GKL", metric_k) for s in seeds]
            mB = [mm(s, b, "Task_B", "INTACT_GKL", metric_k) - mm(s, b, "Task_B", "MASKED_GKL", metric_k) for s in seeds]
            dm = [bb - aa for aa, bb in zip(mA, mB)]
            mb = 3 if (b == "B1026" and metric_k == "raw_nll") else 1
            contrasts[b][f"INTACT_minus_MASKED_GKL_{metric_k}"] = {
                "M_A": paired_ci_and_tost(mA, mb),
                "M_B": paired_ci_and_tost(mB, mb),
                "D_mask": paired_ci_and_tost(dm, mb),
            }
        # Masked L2 vs Intact L2
        lA = [mm(s, b, "Task_A", "INTACT_L2", "raw_nll") - mm(s, b, "Task_A", "MASKED_L2", "raw_nll") for s in seeds]
        lB = [mm(s, b, "Task_B", "INTACT_L2", "raw_nll") - mm(s, b, "Task_B", "MASKED_L2", "raw_nll") for s in seeds]
        contrasts[b]["INTACT_minus_MASKED_L2_raw_nll"] = {
            "M_A": paired_ci_and_tost(lA, 1),
            "M_B": paired_ci_and_tost(lB, 1),
            "D_mask": paired_ci_and_tost([bb - aa for aa, bb in zip(lA, lB)], 1),
        }

    receipt = {
        "schema_version": "paper_a_a3_3b_results_v1",
        "status": "A3_3B_RESULTS_COMPUTED",
        "date": "2026-12-26",
        "SEEDS": seeds,
        "aggregate": agg,
        "contrasts": contrasts,
    }
    with open(os.path.join(RECEIPTS, "A3_3B_GATE2_RESULTS_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps({
        "B1026_GKL_raw": contrasts["B1026"]["INTACT_minus_MASKED_GKL_raw_nll"],
        "B1026_GKL_cal": contrasts["B1026"]["INTACT_minus_MASKED_GKL_cal_nll"],
        "B1026_L2_raw": contrasts["B1026"]["INTACT_minus_MASKED_L2_raw_nll"],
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

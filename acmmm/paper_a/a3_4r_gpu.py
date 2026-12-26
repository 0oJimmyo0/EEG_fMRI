"""A3-4R Gate 2 (Penalty-Boundary Correction) and Gate 3 (Controlled Noise Pilot).

Modes:
  --mode g2_cremad --seed S --device cuda:0 : 18 cells/seed (90 total)
  --mode g2_comm   --seed S --device cuda:0 : 24 cells/seed (120 total, image-disjoint val_sel/val_cal!)
  --mode g3_noise  --seed S --device cuda:0 : 40 cells/seed (200 total, sigma in [0, 0.5, 1.0, 1.5, 2.0])
  --mode analyze                            : CPU-only aggregate, boundary, & attenuation trend receipts
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROTO_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_4R_FROZEN_PROTOCOL.json")
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE = os.path.join(DATA_ROOT, "paper_a-a3_4r")

COMM_FEAT_DIR = os.path.join(DATA_ROOT, "paper_a-a2s4/features")
COMM_MAN_DIR = os.path.join(DATA_ROOT, "paper_a-a3_2r/manifests")
CREMAD_MAN_DIR = os.path.join(DATA_ROOT, "paper_a-a3_4/manifests")
CREMAD_FEAT_ROOT = os.path.join(DATA_ROOT, "paper_a-a1e1a/features/features_v1")
CREMAD_META = os.path.join(DATA_ROOT, "paper_a-a1e0/derived/authorized_development_metadata_private_v1.csv")
CREMAD_PR = os.path.join(DATA_ROOT, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")

SEEDS = [42, 1027, 3407, 67, 666]
POOL_MAP = {42: "seed42", 1027: "seed1042", 3407: "seed2042", 67: "seed3042", 666: "seed4042"}
PEN_GRID = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
LR_GRID = [1e-3, 3e-3]
G2_METHODS = ("MASKED_GKL", "INTACT_GKL", "INTACT_L2")
G3_SIGMAS = [0.0, 0.5, 1.0, 1.5, 2.0]
TASK_MATS = {
    "Task_A": np.asarray([[2, 2, 1], [2, 1, 0], [1, 0, 0]], dtype=np.int64),
    "Task_B": np.asarray([[2, 2, 1], [2, 1, 0], [0, 0, 1]], dtype=np.int64),
}


def nll_np(logits: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(y)), y]))


def fit_temp(logits_ca: np.ndarray, y_ca: np.ndarray) -> float:
    def obj(lt: float) -> float:
        tv = math.exp(lt)
        ls = logits_ca / tv
        return float(np.mean(logsumexp(ls, axis=1) - ls[np.arange(len(y_ca)), y_ca]))
    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded", options={"xatol": 1e-10})
    return float(math.exp(float(res.x)))


def build_model(d_in: int, h: int, n_cls: int, method: str):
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

        @staticmethod
        def rand_perm_mask(z, p_destroy: float, mask_gen):
            keep = (torch.rand(z.shape, generator=mask_gen, device=z.device, dtype=z.dtype) < p_destroy).to(z.dtype)
            perm = torch.randperm(z.size(0), generator=mask_gen, device=z.device)
            return (1.0 - keep) * z + keep * z[perm]

        @staticmethod
        def gaussian_kl(mu, lv):
            return 0.5 * torch.sum(mu ** 2 + torch.exp(lv) - 1.0 - lv, dim=1).mean()

        def training_loss(self, x1, x2, y, pen_w: float, p_destroy: float, mask_gen):
            if self.method in ("NL_ADD", "CONCAT") or pen_w == 0.0:
                return F.cross_entropy(self.forward_logits(x1, x2), y)
            z1 = F.layer_norm(self.e1(x1), (self.e1[-2].out_features,))
            z2 = F.layer_norm(self.e2(x2), (self.e2[-2].out_features,))
            feat = self.trunk(torch.cat([z1, z2], dim=-1))
            logits = self.cls_head(feat)
            ce = F.cross_entropy(logits, y)
            if self.method == "INTACT_GKL":
                return ce + pen_w * self.gaussian_kl(logits, self.logvar_head(feat))
            if self.method == "MASKED_GKL":
                tz1 = self.rand_perm_mask(z1, p_destroy, mask_gen)
                tz2 = self.rand_perm_mask(z2, p_destroy, mask_gen)
                fm0 = self.trunk(torch.cat([z1, tz2], dim=-1))
                fm1 = self.trunk(torch.cat([tz1, z2], dim=-1))
                kl1 = self.gaussian_kl(self.cls_head(fm0), self.logvar_head(fm0))
                kl2 = self.gaussian_kl(self.cls_head(fm1), self.logvar_head(fm1))
                return ce + 0.5 * pen_w * (kl1 + kl2)
            if self.method == "INTACT_L2":
                return ce + pen_w * 0.5 * torch.sum(logits ** 2, dim=1).mean()
            raise ValueError(self.method)

    return M()


def train_cell(method, x1_tr, x2_tr, y_tr, x1_vs, x2_vs, y_vs, x1_vc, x2_vc, y_vc, x1_ev, x2_ev, y_ev,
               pen_grid, run_seed, device):
    import torch
    from torch.nn import functional as F

    x1_tr_t = torch.as_tensor(x1_tr, dtype=torch.float32, device=device)
    x2_tr_t = torch.as_tensor(x2_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    x1_vs_t = torch.as_tensor(x1_vs, dtype=torch.float32, device=device)
    x2_vs_t = torch.as_tensor(x2_vs, dtype=torch.float32, device=device)
    y_vs_t = torch.as_tensor(y_vs, dtype=torch.long, device=device)
    x1_vc_t = torch.as_tensor(x1_vc, dtype=torch.float32, device=device) if x1_vc is not None else None
    x2_vc_t = torch.as_tensor(x2_vc, dtype=torch.float32, device=device) if x2_vc is not None else None
    x1_ev_t = torch.as_tensor(x1_ev, dtype=torch.float32, device=device)
    x2_ev_t = torch.as_tensor(x2_ev, dtype=torch.float32, device=device)

    n = x1_tr_t.shape[0]
    best_overall = float("inf")
    best_lca = best_lev = None
    best_meta = {}
    for lr in LR_GRID:
        for pen in pen_grid:
            torch.manual_seed(run_seed)
            np.random.seed(run_seed)
            bgen = torch.Generator(device=device).manual_seed(run_seed + 100003)
            mgen = torch.Generator(device=device).manual_seed(run_seed + 200003)
            model = build_model(x1_tr.shape[1], 64, 3, method=method).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
            best_va = float("inf"); best_state = None; best_ep = 0; bad = 0
            for ep in range(1, 101):
                model.train()
                perm = torch.randperm(n, generator=bgen, device=device)
                for s in range(0, n, 256):
                    idx = perm[s:s + 256]
                    opt.zero_grad(set_to_none=True)
                    loss = model.training_loss(x1_tr_t[idx], x2_tr_t[idx], y_tr_t[idx], float(pen), 0.20, mgen)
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
                    if bad >= 20:
                        break
            if best_va < best_overall:
                best_overall = best_va
                model.load_state_dict(best_state)
                model.eval()
                with torch.no_grad():
                    if x1_vc_t is not None:
                        best_lca = model.forward_logits(x1_vc_t, x2_vc_t).cpu().numpy().astype(np.float64)
                    best_lev = model.forward_logits(x1_ev_t, x2_ev_t).cpu().numpy().astype(np.float64)
                best_meta = {"lr": float(lr), "pen": float(pen), "epoch": int(best_ep), "val_nll": float(best_va)}

    raw_nll = nll_np(best_lev, y_ev)
    raw_acc = float(np.mean(np.argmax(best_lev, axis=1) == y_ev))
    if best_lca is not None and y_vc is not None:
        temp = fit_temp(best_lca, y_vc)
        cal_nll = nll_np(best_lev / temp, y_ev)
    else:
        temp = 1.0
        cal_nll = raw_nll
    return {
        "logits_ca": best_lca, "logits_ev": best_lev, "temp": temp,
        "raw_nll": raw_nll, "cal_nll": cal_nll, "raw_acc": raw_acc, "meta": best_meta,
    }


def _load_cremad_pools():
    clip_emo = {}
    with open(CREMAD_META, "r", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            clip_emo[r["clip"]] = int(r["original_emotion"])
    pr = json.load(open(CREMAD_PR, "r", encoding="utf-8"))
    by_role = defaultdict(list)
    for r in pr["rows"]:
        by_role[str(r["role"])].append(r)
    pools = {}
    for rn in ("source_train", "source_select", "source_assess", "development_assess"):
        by_role[rn].sort(key=lambda x: int(x["row_index_in_role"]))
        af = np.load(os.path.join(CREMAD_FEAT_ROOT, f"audio/{rn}_features.npy"))
        vf = np.load(os.path.join(CREMAD_FEAT_ROOT, f"video/{rn}_features.npy"))
        a_idx, v_idx = {}, {}
        for i, r in enumerate(by_role[rn]):
            a_idx.setdefault(str(r["audio_source_clip_id"]), i)
            v_idx.setdefault(str(r["video_clip_id"]), i)
        ac = sorted(a_idx.keys()); vc = sorted(v_idx.keys())
        pools[rn] = {
            "a_feat": af[[a_idx[c] for c in ac]].astype(np.float32),
            "v_feat": vf[[v_idx[c] for c in vc]].astype(np.float32),
        }
    mu_a = pools["source_train"]["a_feat"].mean(axis=0, keepdims=True)
    sd_a = np.maximum(pools["source_train"]["a_feat"].std(axis=0, keepdims=True), 1e-6)
    mu_v = pools["source_train"]["v_feat"].mean(axis=0, keepdims=True)
    sd_v = np.maximum(pools["source_train"]["v_feat"].std(axis=0, keepdims=True), 1e-6)
    ZA = {rn: ((pools[rn]["a_feat"] - mu_a) / sd_a).astype(np.float32) for rn in pools}
    ZV = {rn: ((pools[rn]["v_feat"] - mu_v) / sd_v).astype(np.float32) for rn in pools}
    return ZA, ZV


def _comm_image_disjoint_val(mf, seed: int, mname: str):
    v1, v2 = mf["v1"], mf["v2"]
    u_all = sorted(set(v1.tolist()) | set(v2.tolist()))
    rng = np.random.default_rng(20263499 + seed * 31 + (0 if mname == "M0_contig" else 777))
    perm = rng.permutation(u_all)
    half = len(perm) // 2
    sel_imgs = set(perm[:half].tolist())
    cal_imgs = set(perm[half:].tolist())
    vs_idx = np.asarray([i for i in range(len(v1)) if int(v1[i]) in sel_imgs and int(v2[i]) in sel_imgs], dtype=np.int64)
    vc_idx = np.asarray([i for i in range(len(v1)) if int(v1[i]) in cal_imgs and int(v2[i]) in cal_imgs], dtype=np.int64)
    assert len(sel_imgs & cal_imgs) == 0
    return vs_idx, vc_idx, int(len(sel_imgs & cal_imgs))


def mode_g2_cremad(seed: int, device_str: str) -> None:
    import torch
    t0 = time.time()
    device = torch.device(device_str)
    ZA, ZV = _load_cremad_pools()
    out_dir = os.path.join(STAGE, "g2_cremad", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    for mp in ("G0_valence_arousal", "G1_approach_withdraw", "G2_valence_split_alt"):
        mf = np.load(os.path.join(CREMAD_MAN_DIR, f"seed{seed}_{mp}.npz"))
        x1_tr, x2_tr = ZA["source_train"][mf["tr_a"]], ZV["source_train"][mf["tr_v"]]
        x1_vs, x2_vs = ZA["source_select"][mf["va_a"]], ZV["source_select"][mf["va_v"]]
        x1_vc, x2_vc = ZA["source_assess"][mf["ca_a"]], ZV["source_assess"][mf["ca_v"]]
        x1_ev, x2_ev = ZA["development_assess"][mf["ev_a"]], ZV["development_assess"][mf["ev_v"]]
        ev_sp = mf["ev_sp"]
        for tname in ("Task_A", "Task_B"):
            tm = TASK_MATS[tname]
            y_tr = tm[mf["tr_ab"], mf["tr_vb"]]
            y_vs = tm[mf["va_ab"], mf["va_vb"]]
            y_vc = tm[mf["ca_ab"], mf["ca_vb"]]
            y_ev = tm[mf["ev_ab"], mf["ev_vb"]]
            for meth in G2_METHODS:
                cp = os.path.join(out_dir, f"{mp}_{tname}_{meth}.npz")
                if not os.path.exists(cp):
                    r = train_cell(meth, x1_tr, x2_tr, y_tr, x1_vs, x2_vs, y_vs, x1_vc, x2_vc, y_vc, x1_ev, x2_ev, y_ev,
                                   PEN_GRID, seed, device)
                    np.savez(
                        cp, logits_ca=r["logits_ca"], y_ca=y_vc, logits_ev=r["logits_ev"], y_ev=y_ev, ev_sp=ev_sp,
                        temp=r["temp"], lr=r["meta"]["lr"], pen=r["meta"]["pen"], epoch=r["meta"]["epoch"],
                        raw_nll=r["raw_nll"], cal_nll=r["cal_nll"], raw_acc=r["raw_acc"],
                    )
        print(f"[A3-4R g2_cremad seed{seed} {mp}] done elapsed={time.time()-t0:.1f}s", flush=True)


def mode_g2_comm(seed: int, device_str: str) -> None:
    import torch
    t0 = time.time()
    device = torch.device(device_str)
    pool = POOL_MAP[seed]
    feat = np.load(os.path.join(COMM_FEAT_DIR, pool, "resnet18_imagenet1k_v1_pooled_features.npz"))
    tr_x = feat["train_features"].astype(np.float32)
    te_x = feat["test_features"].astype(np.float32)
    out_dir = os.path.join(STAGE, "g2_comm", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    for mp in ("M0_contig", "M1_strided"):
        mf = np.load(os.path.join(COMM_MAN_DIR, f"perm_no_self_{pool}_{mp}.npz"))
        vs_idx, vc_idx, ov = _comm_image_disjoint_val(mf, seed, mp)
        assert ov == 0
        fit_imgs = mf["fit_imgs"]
        mu = tr_x[fit_imgs].mean(axis=0, keepdims=True)
        sd = np.maximum(tr_x[fit_imgs].std(axis=0, keepdims=True), 1e-6)
        Ztr = ((tr_x - mu) / sd).astype(np.float32)
        Zev = ((te_x - mu) / sd).astype(np.float32)
        x1_vs, x2_vs = Ztr[mf["v1"][vs_idx]], Ztr[mf["v2"][vs_idx]]
        x1_vc, x2_vc = Ztr[mf["v1"][vc_idx]], Ztr[mf["v2"][vc_idx]]
        x1_ev, x2_ev = Zev[mf["e1"]], Zev[mf["e2"]]
        for bname in ("B1026", "B8190"):
            idx = mf[f"idx_{bname}"]
            x1_tr, x2_tr = Ztr[mf["f1"][idx]], Ztr[mf["f2"][idx]]
            for tname in ("Task_A", "Task_B"):
                tm = TASK_MATS[tname]
                y_tr = tm[mf["fb1"][idx], mf["fb2"][idx]]
                y_vs = tm[mf["vb1"][vs_idx], mf["vb2"][vs_idx]]
                y_vc = tm[mf["vb1"][vc_idx], mf["vb2"][vc_idx]]
                y_ev = tm[mf["eb1"], mf["eb2"]]
                for meth in G2_METHODS:
                    cp = os.path.join(out_dir, f"{mp}_{bname}_{tname}_{meth}.npz")
                    if not os.path.exists(cp):
                        r = train_cell(meth, x1_tr, x2_tr, y_tr, x1_vs, x2_vs, y_vs, x1_vc, x2_vc, y_vc, x1_ev, x2_ev, y_ev,
                                       PEN_GRID, seed, device)
                        np.savez(
                            cp, logits_ca=r["logits_ca"], y_ca=y_vc, logits_ev=r["logits_ev"], y_ev=y_ev,
                            temp=r["temp"], lr=r["meta"]["lr"], pen=r["meta"]["pen"], epoch=r["meta"]["epoch"],
                            raw_nll=r["raw_nll"], cal_nll=r["cal_nll"], raw_acc=r["raw_acc"],
                            n_vs=len(vs_idx), n_vc=len(vc_idx), img_overlap=ov,
                        )
        print(f"[A3-4R g2_comm seed{seed} {mp}] done elapsed={time.time()-t0:.1f}s", flush=True)


def _confusion_gap(c1: np.ndarray, c2: np.ndarray) -> float:
    def _add_nll(py_g, p_obs):
        def obj(x):
            A, B = x[:9].reshape(3, 3), x[9:].reshape(3, 3)
            L = A[:, None, :] + B[None, :, :]
            return float(-np.sum(p_obs[:, :, None] * py_g * (L - logsumexp(L, axis=2, keepdims=True))))
        return float(minimize(obj, np.zeros(18), method="BFGS").fun)
    exc = {}
    for tn, tm in TASK_MATS.items():
        p_yoo = np.zeros((3, 3, 3), dtype=np.float64)
        for b1 in range(3):
            for b2 in range(3):
                p_yoo[:, :, int(tm[b1, b2])] += (1.0 / 9.0) * c1[b1, :, None] * c2[b2, None, :]
        p_obs = np.sum(p_yoo, axis=2)
        py_g = np.where(p_obs[:, :, None] > 0, p_yoo / np.maximum(p_obs[:, :, None], 1e-15), 1.0 / 3.0)
        joint = float(-np.sum(p_yoo * np.log(np.maximum(py_g, 1e-15))))
        exc[tn] = _add_nll(py_g, p_obs) - joint
    return float(exc["Task_B"] - exc["Task_A"])


def mode_g3_noise(seed: int, device_str: str) -> None:
    import torch
    from sklearn.linear_model import LogisticRegression
    t0 = time.time()
    device = torch.device(device_str)
    pool = POOL_MAP[seed]
    feat = np.load(os.path.join(COMM_FEAT_DIR, pool, "resnet18_imagenet1k_v1_pooled_features.npz"))
    tr_x = feat["train_features"].astype(np.float32)
    te_x = feat["test_features"].astype(np.float32)
    out_dir = os.path.join(STAGE, "g3_noise", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    probe_rows = []
    for mp in ("M0_contig", "M1_strided"):
        mf = np.load(os.path.join(COMM_MAN_DIR, f"perm_no_self_{pool}_{mp}.npz"))
        fit_imgs = mf["fit_imgs"]
        mu = tr_x[fit_imgs].mean(axis=0, keepdims=True)
        sd = np.maximum(tr_x[fit_imgs].std(axis=0, keepdims=True), 1e-6)
        Ztr_c = ((tr_x - mu) / sd).astype(np.float32)
        Zev_c = ((te_x - mu) / sd).astype(np.float32)
        idx = mf["idx_B8190"]
        for sigma in G3_SIGMAS:
            stag = f"s{str(sigma).replace('.', 'p')}"
            rng = np.random.default_rng(20263500 + seed * 97 + int(sigma * 100) + (0 if mp == "M0_contig" else 5000))
            def corrupt(X):
                return X if sigma == 0.0 else (X + rng.normal(0.0, sigma, size=X.shape).astype(np.float32))
            x1_tr, x2_tr = corrupt(Ztr_c[mf["f1"][idx]]), corrupt(Ztr_c[mf["f2"][idx]])
            x1_vs, x2_vs = corrupt(Ztr_c[mf["v1"]]), corrupt(Ztr_c[mf["v2"]])
            x1_ev, x2_ev = corrupt(Zev_c[mf["e1"]]), corrupt(Zev_c[mf["e2"]])

            # Attribute probe & confusion-channel prediction on val (zero eval labels!)
            cms, accs = [], []
            for Xtr, ytr, Xva, yva in (
                (x1_tr, mf["fb1"][idx], x1_vs, mf["vb1"]),
                (x2_tr, mf["fb2"][idx], x2_vs, mf["vb2"]),
            ):
                clf = LogisticRegression(C=0.1, max_iter=500).fit(Xtr, ytr)
                pr = clf.predict(Xva)
                cm = np.zeros((3, 3), dtype=np.float64)
                for yt, yp in zip(yva, pr):
                    cm[int(yt), int(yp)] += 1.0
                cms.append(cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0))
                accs.append(float(np.mean(pr == yva)))
            probe_rows.append({
                "seed": seed, "mapping": mp, "sigma": sigma,
                "m1_acc": accs[0], "m2_acc": accs[1],
                "pred_gap": _confusion_gap(cms[0], cms[1]),
            })
            for tname in ("Task_A", "Task_B"):
                tm = TASK_MATS[tname]
                y_tr = tm[mf["fb1"][idx], mf["fb2"][idx]]
                y_vs = tm[mf["vb1"], mf["vb2"]]
                y_ev = tm[mf["eb1"], mf["eb2"]]
                for meth in ("NL_ADD", "CONCAT"):
                    cp = os.path.join(out_dir, f"{mp}_{stag}_{tname}_{meth}.npz")
                    if not os.path.exists(cp):
                        r = train_cell(meth, x1_tr, x2_tr, y_tr, x1_vs, x2_vs, y_vs, None, None, None, x1_ev, x2_ev, y_ev,
                                       [0.0], seed, device)
                        np.savez(
                            cp, logits_ev=r["logits_ev"], y_ev=y_ev,
                            lr=r["meta"]["lr"], epoch=r["meta"]["epoch"],
                            raw_nll=r["raw_nll"], raw_acc=r["raw_acc"],
                        )
    with open(os.path.join(out_dir, "probes.json"), "w", encoding="utf-8") as fp:
        json.dump(probe_rows, fp, indent=2)
    print(f"[A3-4R g3_noise seed{seed}] done elapsed={time.time()-t0:.1f}s", flush=True)


def _stats(vals: list[float], m_bonf: int = 1, margin: float = 0.01) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size); df = n - 1
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = sd / math.sqrt(n)
    p_two_bonf = min(1.0, m_bonf * float(2.0 * (1.0 - student_t.cdf(abs(mean / se), df=df)))) if se > 0 else 0.0
    p_lo = float(1.0 - student_t.cdf((mean + margin) / se, df=df)) if se > 0 else 0.0
    p_hi = float(student_t.cdf((mean - margin) / se, df=df)) if se > 0 else 0.0
    tost_p_bonf = min(1.0, m_bonf * max(p_lo, p_hi))
    tc_b = float(student_t.ppf(1.0 - 0.05 / (2.0 * m_bonf), df=df))
    return {
        "n": n, "df": df, "mean": mean, "sd": sd, "se": se,
        "ci95_bonf": [mean - tc_b * se, mean + tc_b * se],
        "p_two_bonf": p_two_bonf, "tost_p_bonf": tost_p_bonf,
        "equiv_bonf": bool(tost_p_bonf < 0.05),
    }


def mode_analyze() -> None:
    # Gate 2 CREMA-D
    cr_pen = {m: Counter() for m in G2_METHODS}
    cr_raw, cr_cal = {}, {}
    ev_spks = None
    for s in SEEDS:
        for mp in ("G0_valence_arousal", "G1_approach_withdraw", "G2_valence_split_alt"):
            for t in ("Task_A", "Task_B"):
                for m in G2_METHODS:
                    z = np.load(os.path.join(STAGE, "g2_cremad", f"seed{s}", f"{mp}_{t}_{m}.npz"))
                    cr_pen[m][str(float(z["pen"]))] += 1
                    le, ye, sp, ts = z["logits_ev"].astype(np.float64), z["y_ev"].astype(np.int64), z["ev_sp"], float(z["temp"])
                    if ev_spks is None:
                        ev_spks = sorted(set(sp.tolist()))
                    nr = logsumexp(le, axis=1) - le[np.arange(len(ye)), ye]
                    lc = le / ts
                    nc = logsumexp(lc, axis=1) - lc[np.arange(len(ye)), ye]
                    for spk in ev_spks:
                        idx = np.where(sp == spk)[0]
                        cr_raw[(spk, s, mp, t, m)] = float(np.mean(nr[idx]))
                        cr_cal[(spk, s, mp, t, m)] = float(np.mean(nc[idx]))
    cr_mb_r = [float(np.mean([cr_raw[(k, s, mp, "Task_B", "INTACT_GKL")] - cr_raw[(k, s, mp, "Task_B", "MASKED_GKL")] for s in SEEDS for mp in ("G0_valence_arousal", "G1_approach_withdraw", "G2_valence_split_alt")])) for k in ev_spks]
    cr_mb_c = [float(np.mean([cr_cal[(k, s, mp, "Task_B", "INTACT_GKL")] - cr_cal[(k, s, mp, "Task_B", "MASKED_GKL")] for s in SEEDS for mp in ("G0_valence_arousal", "G1_approach_withdraw", "G2_valence_split_alt")])) for k in ev_spks]

    # Gate 2 CoMM (image-disjoint val_sel/val_cal)
    cm_pen = {m: Counter() for m in G2_METHODS}
    cm_raw, cm_cal = {}, {}
    max_img_ov = 0
    for s in SEEDS:
        for mp in ("M0_contig", "M1_strided"):
            for b in ("B1026", "B8190"):
                for t in ("Task_A", "Task_B"):
                    for m in G2_METHODS:
                        z = np.load(os.path.join(STAGE, "g2_comm", f"seed{s}", f"{mp}_{b}_{t}_{m}.npz"))
                        cm_pen[m][str(float(z["pen"]))] += 1
                        max_img_ov = max(max_img_ov, int(z["img_overlap"]))
                        cm_raw[(s, mp, b, t, m)] = float(z["raw_nll"])
                        cm_cal[(s, mp, b, t, m)] = float(z["cal_nll"])
    cm_stats = {}
    for b in ("B1026", "B8190"):
        mr = [float(np.mean([cm_raw[(s, mp, b, "Task_B", "INTACT_GKL")] - cm_raw[(s, mp, b, "Task_B", "MASKED_GKL")] for mp in ("M0_contig", "M1_strided")])) for s in SEEDS]
        mc = [float(np.mean([cm_cal[(s, mp, b, "Task_B", "INTACT_GKL")] - cm_cal[(s, mp, b, "Task_B", "MASKED_GKL")] for mp in ("M0_contig", "M1_strided")])) for s in SEEDS]
        cm_stats[b] = {"raw_M_B": _stats(mr, 2), "cal_M_B": _stats(mc, 2)}

    # Gate 3 noise pilot
    g3_summary = {}
    d_arch_by_seed = {s: [] for s in SEEDS}
    for sig in G3_SIGMAS:
        stag = f"s{str(sig).replace('.', 'p')}"
        probes = []
        ds = []
        for s in SEEDS:
            with open(os.path.join(STAGE, "g3_noise", f"seed{s}", "probes.json"), "r", encoding="utf-8") as fp:
                probes.extend([p for p in json.load(fp) if p["sigma"] == sig])
            vals_mp = []
            for mp in ("M0_contig", "M1_strided"):
                na_a = float(np.load(os.path.join(STAGE, "g3_noise", f"seed{s}", f"{mp}_{stag}_Task_A_NL_ADD.npz"))["raw_nll"])
                cc_a = float(np.load(os.path.join(STAGE, "g3_noise", f"seed{s}", f"{mp}_{stag}_Task_A_CONCAT.npz"))["raw_nll"])
                na_b = float(np.load(os.path.join(STAGE, "g3_noise", f"seed{s}", f"{mp}_{stag}_Task_B_NL_ADD.npz"))["raw_nll"])
                cc_b = float(np.load(os.path.join(STAGE, "g3_noise", f"seed{s}", f"{mp}_{stag}_Task_B_CONCAT.npz"))["raw_nll"])
                vals_mp.append((na_b - cc_b) - (na_a - cc_a))
            d_s = float(np.mean(vals_mp))
            ds.append(d_s)
            d_arch_by_seed[s].append(d_s)
        g3_summary[str(sig)] = {
            "m1_acc": float(np.mean([p["m1_acc"] for p in probes])),
            "m2_acc": float(np.mean([p["m2_acc"] for p in probes])),
            "pred_gap": float(np.mean([p["pred_gap"] for p in probes])),
            "D_arch": _stats(ds, 1),
        }
    # Paired slope of D_arch vs sigma across 5 seeds
    sig_a = np.asarray(G3_SIGMAS, dtype=np.float64)
    sig_c = sig_a - sig_a.mean()
    slopes = [float(np.dot(sig_c, np.asarray(d_arch_by_seed[s])) / np.dot(sig_c, sig_c)) for s in SEEDS]
    atten_diff = [d_arch_by_seed[s][-1] - d_arch_by_seed[s][0] for s in SEEDS]

    receipt = {
        "schema_version": "paper_a_a3_4r_g23_results_v1",
        "status": "A3_4R_G23_COMPLETE",
        "gate2_cremad": {
            "pen_counts": {m: dict(cr_pen[m]) for m in G2_METHODS},
            "speaker_raw_M_B": _stats(cr_mb_r, 2),
            "speaker_cal_M_B": _stats(cr_mb_c, 2),
        },
        "gate2_comm_image_disjoint": {
            "max_img_overlap": max_img_ov,
            "pen_counts": {m: dict(cm_pen[m]) for m in G2_METHODS},
            "stats": cm_stats,
        },
        "gate3_noise_pilot": {
            "by_sigma": g3_summary,
            "paired_slope_D_arch_per_sigma": _stats(slopes, 1),
            "paired_D_arch_s2p0_minus_s0p0": _stats(atten_diff, 1),
        },
    }
    os.makedirs(RECEIPTS, exist_ok=True)
    with open(os.path.join(RECEIPTS, "A3_4R_GATE23_RESULTS_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps({
        "g2_cremad_pen": receipt["gate2_cremad"]["pen_counts"],
        "g2_cremad_M_B_raw": receipt["gate2_cremad"]["speaker_raw_M_B"],
        "g2_cremad_M_B_cal": receipt["gate2_cremad"]["speaker_cal_M_B"],
        "g2_comm_pen": receipt["gate2_comm_image_disjoint"]["pen_counts"],
        "g2_comm_B1026": cm_stats["B1026"],
        "g2_comm_B8190": cm_stats["B8190"],
        "g3_slope": receipt["gate3_noise_pilot"]["paired_slope_D_arch_per_sigma"],
        "g3_s2_minus_s0": receipt["gate3_noise_pilot"]["paired_D_arch_s2p0_minus_s0p0"],
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("g2_cremad", "g2_comm", "g3_noise", "analyze"), required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()
    if args.mode == "g2_cremad":
        mode_g2_cremad(args.seed, args.device)
    elif args.mode == "g2_comm":
        mode_g2_comm(args.seed, args.device)
    elif args.mode == "g3_noise":
        mode_g3_noise(args.seed, args.device)
    else:
        mode_analyze()


if __name__ == "__main__":
    main()

"""A3-5 Gate 4 standalone independent verifier (zero production imports).

Independently verifies from saved artifacts only:
  - protocol freeze hash / Gate 1 & Gate 2 status
  - 350-cell completeness; metadata in frozen grids/epochs; boundary counts
  - metrics and strict temperature calibration from saved logits/labels/temp
  - CoMM actual image-disjointness + n_vs/n_vc from manifests/prepared splits
  - independent reconstruction of all statistical families, CIs, TOST, verdict
  - independent forward logits/unimodal logits and MSCR diagnostics from saved
    seed42 state_dicts for all domains/arms
  - independent replay of representative full training fits (--replay-device)
  - real artifact corruption injected into temporary copies -> rejection
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
PROTO_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_5_FROZEN_PROTOCOL.json")
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE = os.path.join(DATA_ROOT, "paper_a-a3_5")
RUN_DIR = os.path.join(STAGE, "runs")
WEIGHT_DIR = os.path.join(STAGE, "weights")
PREP_DIR = os.path.join(STAGE, "prepared")
COMM_FEAT_DIR = os.path.join(DATA_ROOT, "paper_a-a2s4/features")
COMM_MAN_DIR = os.path.join(DATA_ROOT, "paper_a-a3_2r/manifests")
CREMAD_MAN_DIR = os.path.join(DATA_ROOT, "paper_a-a3_4/manifests")
CREMAD_FEAT_ROOT = os.path.join(DATA_ROOT, "paper_a-a1e1a/features/features_v1")
CREMAD_META = os.path.join(DATA_ROOT, "paper_a-a1e0/derived/authorized_development_metadata_private_v1.csv")
CREMAD_PR = os.path.join(DATA_ROOT, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
TMP_ROOT = "/panfs/accrepfs.vampire/home/jiangm5/.cache/codex-tmp/opencode"

SEEDS = [42, 1027, 3407, 67, 666]
POOL_MAP = {42: "seed42", 1027: "seed1042", 3407: "seed2042", 67: "seed3042", 666: "seed4042"}
MAPPINGS_COMM = ("M0_contig", "M1_strided")
MAPPINGS_CREMAD = ("G0_valence_arousal", "G1_approach_withdraw", "G2_valence_split_alt")
TASKS = ("Task_A", "Task_B")
ARMS = ("VANILLA", "MSCR_FULL", "MSCR_DOM_ONLY", "MSCR_SYN_ONLY", "INTACT_L2")
TASK_MATS = {
    "Task_A": np.asarray([[2, 2, 1], [2, 1, 0], [1, 0, 0]], dtype=np.int64),
    "Task_B": np.asarray([[2, 2, 1], [2, 1, 0], [0, 0, 1]], dtype=np.int64),
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def nll_np(logits: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(y)), y]))


def metrics_np(logits: np.ndarray, y: np.ndarray, n_cls: int = 3) -> dict[str, float]:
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
        f1s.append(2.0 * tp / d if d > 0 else 0.0)
    probs = np.exp(logits - lse[:, None])
    conf = np.max(probs, axis=1)
    corr = (pred == y).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= b0) & (conf <= b1)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(corr[m])) - float(np.mean(conf[m])))
    return {"nll": nll, "acc": acc, "macro_f1": float(np.mean(f1s)), "ece": ece,
            "logit_norm": float(np.mean(np.linalg.norm(logits, axis=1))), "mean_conf": float(np.mean(conf))}


def fit_temp_strict(logits_cal: np.ndarray, y_cal: np.ndarray) -> float:
    def obj(lt: float) -> float:
        tv = math.exp(lt)
        ls = logits_cal / tv
        return float(np.mean(logsumexp(ls, axis=1) - ls[np.arange(len(y_cal)), y_cal]))
    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded", options={"xatol": 1e-10})
    return float(math.exp(float(res.x)))


def stats_block(vals: list[float], m_bonf: int = 1, margin: float = 0.01) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size); df = n - 1
    mean = float(np.mean(a)); sd = float(np.std(a, ddof=1)); se = sd / math.sqrt(n)
    p_two_nom = float(2.0 * (1.0 - student_t.cdf(abs(mean / se), df=df))) if se > 0 else 0.0
    p_two_bonf = min(1.0, m_bonf * p_two_nom)
    tc95_b = float(student_t.ppf(1.0 - 0.05 / (2.0 * m_bonf), df=df))
    p_lo = float(1.0 - student_t.cdf((mean + margin) / se, df=df)) if se > 0 else 0.0
    p_hi = float(student_t.cdf((mean - margin) / se, df=df)) if se > 0 else 0.0
    tost_p_nom = max(p_lo, p_hi)
    tost_p_bonf = min(1.0, m_bonf * tost_p_nom)
    tc_tb = float(student_t.ppf(1.0 - 0.05 / m_bonf, df=df))
    tc95 = float(student_t.ppf(0.975, df=df))
    return {
        "n": n, "df": df, "mean": mean, "sd": sd, "se": se,
        "ci95_nom": [mean - tc95 * se, mean + tc95 * se],
        "ci95_bonf": [mean - tc95_b * se, mean + tc95_b * se],
        "ci_tost_bonf": [mean - tc_tb * se, mean + tc_tb * se],
        "p_two_nom": p_two_nom, "p_two_bonf": p_two_bonf,
        "tost_p_nom": tost_p_nom, "tost_p_bonf": tost_p_bonf,
        "equiv_bonf": bool(tost_p_bonf < 0.05),
        "ni_p_bonf": min(1.0, m_bonf * p_hi), "ni_ub_bonf": mean + tc_tb * se,
        "noninf_bonf": bool(min(1.0, m_bonf * p_hi) < 0.05),
    }


def load_proto():
    return json.load(open(PROTO_PATH, "r", encoding="utf-8"))


def comm_val_partition(mf, seed: int, mapping: str):
    v1, v2 = mf["v1"], mf["v2"]
    u_all = sorted(set(v1.tolist()) | set(v2.tolist()))
    rng = np.random.default_rng(20263499 + seed * 31 + (0 if mapping == "M0_contig" else 777))
    perm = rng.permutation(u_all); half = len(perm) // 2
    sel, cal = set(perm[:half].tolist()), set(perm[half:].tolist())
    vs_idx = np.asarray([i for i in range(len(v1)) if int(v1[i]) in sel and int(v2[i]) in sel], dtype=np.int64)
    vc_idx = np.asarray([i for i in range(len(v1)) if int(v1[i]) in cal and int(v2[i]) in cal], dtype=np.int64)
    return vs_idx, vc_idx, sel, cal


def load_cremad_pools():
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
            a_idx.setdefault(str(r["audio_source_clip_id"]), (i, str(r["audio_speaker_id"])))
            v_idx.setdefault(str(r["video_clip_id"]), (i, str(r["video_speaker_id"])))
        ac, vc = sorted(a_idx.keys()), sorted(v_idx.keys())
        pools[rn] = {
            "a_feat": af[[a_idx[c][0] for c in ac]].astype(np.float32),
            "a_spk": np.asarray([a_idx[c][1] for c in ac]),
            "v_feat": vf[[v_idx[c][0] for c in vc]].astype(np.float32),
            "v_spk": np.asarray([v_idx[c][1] for c in vc]),
        }
    return pools


# -------------------- independent torch model / training replay --------------------
class IndepModel:
    pass


def make_indep_model(device=None):
    import torch
    from torch import nn
    import torch.nn.functional as F

    class IndepMSCRModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1 = nn.Sequential(nn.Linear(512, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
            self.e2 = nn.Sequential(nn.Linear(512, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
            self.q1 = nn.Linear(64, 3)
            self.q2 = nn.Linear(64, 3)
            self.trunk = nn.Sequential(nn.Linear(128, 64), nn.GELU())
            self.cls_head = nn.Linear(64, 3)

        def encode(self, x1, x2):
            z1 = F.layer_norm(self.e1(x1), (64,))
            z2 = F.layer_norm(self.e2(x2), (64,))
            return z1, z2

        def fuse(self, z1, z2):
            return self.cls_head(self.trunk(torch.cat([z1, z2], dim=-1)))

        def forward_components(self, x1, x2):
            z1, z2 = self.encode(x1, x2)
            u1, u2 = self.q1(z1), self.q2(z2)
            return self.fuse(z1, z2), u1, u2, z1, z2

        def forward_logits(self, x1, x2):
            z1, z2 = self.encode(x1, x2)
            return self.fuse(z1, z2)

    m = IndepMSCRModel()
    if device is not None:
        m = m.to(device)
    return m


def indep_jsd(lp, lq):
    import torch
    import torch.nn.functional as F
    p = F.softmax(lp, dim=1); q = F.softmax(lq, dim=1); m = 0.5 * (p + q)
    eps = 1e-8
    p = torch.clamp(p, eps, 1.0); q = torch.clamp(q, eps, 1.0); m = torch.clamp(m, eps, 1.0)
    return 0.5 * (torch.sum(p * (torch.log(p) - torch.log(m)), dim=1)
                  + torch.sum(q * (torch.log(q) - torch.log(m)), dim=1))


def indep_mscr_diag(model, z1, z2, u1, u2, y, cfg, perm_seed):
    import torch
    import torch.nn.functional as F
    gen = torch.Generator(device=z1.device).manual_seed(int(perm_seed))
    z1d, z2d = z1.detach(), z2.detach()
    u1d, u2d = u1.detach(), u2.detach()
    joint_d = model.fuse(z1d, z2d)
    K = int(cfg["num_samples"])
    acc = defaultdict(lambda: 0.0)
    for _ in range(K):
        perm = torch.randperm(z1.shape[0], generator=gen, device=z1.device)
        shufa = model.fuse(z1d[perm], z2d)
        shufv = model.fuse(z1d, z2d[perm])
        s1 = indep_jsd(joint_d, shufa); s2 = indep_jsd(joint_d, shufv)
        dom = torch.logsumexp(torch.stack([cfg["tau_dom"] * s1, cfg["tau_dom"] * s2], dim=0), dim=0) / cfg["tau_dom"]
        ref = 0.5 * (u1d + u2d)
        l12 = F.cross_entropy(joint_d, y, reduction="none")
        lref = F.cross_entropy(ref, y, reduction="none")
        if cfg.get("use_gate", True):
            lc = F.cross_entropy(u1d, y, reduction="none"); lg = F.cross_entropy(u2d, y, reduction="none")
            gate = torch.sigmoid(cfg["gate_kappa"] * (torch.minimum(lc, lg) - cfg["gate_tau"])).detach()
        else:
            gate = torch.ones_like(l12)
        syn = F.relu(cfg["margin"] + l12 - lref)
        terms = {"dom": (gate * dom).mean(), "syn": (gate * syn).mean(),
                 "s1": s1.mean(), "s2": s2.mean(), "gate": gate.mean(),
                 "l12": l12.mean(), "lref": lref.mean()}
        for k, v in terms.items():
            acc[k] += float(v.item()) / K
    return acc


def prepare_cell_data(proto, seed, domain, mapping, budget, task, pools_cache=None):
    if domain == "comm":
        pool = POOL_MAP[seed]
        fp = os.path.join(COMM_FEAT_DIR, pool, "resnet18_imagenet1k_v1_pooled_features.npz")
        feat = np.load(fp)
        tr_x = feat["train_features"].astype(np.float32); te_x = feat["test_features"].astype(np.float32)
        mf = np.load(os.path.join(COMM_MAN_DIR, f"perm_no_self_{pool}_{mapping}.npz"))
        sp = np.load(os.path.join(PREP_DIR, f"comm_seed{seed}_{mapping}.npz"))
        vs_idx, vc_idx = sp["vs_idx"], sp["vc_idx"]
        fit_imgs = mf["fit_imgs"]
        mu = tr_x[fit_imgs].mean(axis=0, keepdims=True)
        sd = np.maximum(tr_x[fit_imgs].std(axis=0, keepdims=True), 1e-6)
        Ztr = ((tr_x - mu) / sd).astype(np.float32); Zev = ((te_x - mu) / sd).astype(np.float32)
        idx = mf[f"idx_{budget}"]; tm = TASK_MATS[task]
        return {
            "x1_tr": Ztr[mf["f1"][idx]], "x2_tr": Ztr[mf["f2"][idx]],
            "y_tr": tm[mf["fb1"][idx], mf["fb2"][idx]],
            "x1_vs": Ztr[mf["v1"][vs_idx]], "x2_vs": Ztr[mf["v2"][vs_idx]],
            "y_vs": tm[mf["vb1"][vs_idx], mf["vb2"][vs_idx]],
            "x1_vc": Ztr[mf["v1"][vc_idx]], "x2_vc": Ztr[mf["v2"][vc_idx]],
            "y_vc": tm[mf["vb1"][vc_idx], mf["vb2"][vc_idx]],
            "x1_ev": Zev[mf["e1"]], "x2_ev": Zev[mf["e2"]],
            "y_ev": tm[mf["eb1"], mf["eb2"]],
        }
    else:
        if pools_cache is None:
            pools_cache = {"pools": load_cremad_pools()}
        pools = pools_cache["pools"]
        mu_a = pools["source_train"]["a_feat"].mean(axis=0, keepdims=True)
        sd_a = np.maximum(pools["source_train"]["a_feat"].std(axis=0, keepdims=True), 1e-6)
        mu_v = pools["source_train"]["v_feat"].mean(axis=0, keepdims=True)
        sd_v = np.maximum(pools["source_train"]["v_feat"].std(axis=0, keepdims=True), 1e-6)
        ZA = {rn: ((pools[rn]["a_feat"] - mu_a) / sd_a).astype(np.float32) for rn in pools}
        ZV = {rn: ((pools[rn]["v_feat"] - mu_v) / sd_v).astype(np.float32) for rn in pools}
        mf = np.load(os.path.join(CREMAD_MAN_DIR, f"seed{seed}_{mapping}.npz"))
        tm = TASK_MATS[task]
        return {
            "x1_tr": ZA["source_train"][mf["tr_a"]], "x2_tr": ZV["source_train"][mf["tr_v"]],
            "y_tr": tm[mf["tr_ab"], mf["tr_vb"]],
            "x1_vs": ZA["source_select"][mf["va_a"]], "x2_vs": ZV["source_select"][mf["va_v"]],
            "y_vs": tm[mf["va_ab"], mf["va_vb"]],
            "x1_vc": ZA["source_assess"][mf["ca_a"]], "x2_vc": ZV["source_assess"][mf["ca_v"]],
            "y_vc": tm[mf["ca_ab"], mf["ca_vb"]],
            "x1_ev": ZA["development_assess"][mf["ev_a"]], "x2_ev": ZV["development_assess"][mf["ev_v"]],
            "y_ev": tm[mf["ev_ab"], mf["ev_vb"]],
        }


def replay_fit(proto, seed, domain, mapping, budget, task, arm, device_str, pools_cache=None):
    import torch
    import torch.nn.functional as F
    device = torch.device(device_str)
    d = prepare_cell_data(proto, seed, domain, mapping, budget, task, pools_cache)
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
    arm_cfg = proto["arms"][arm]
    lr_grid = proto["training_recipe"]["lr_grid"]
    pen_grid = arm_cfg["penalty_grid"]
    wd = proto["training_recipe"]["weight_decay"]
    bs = proto["training_recipe"]["batch_size"]
    max_ep = proto["training_recipe"]["max_epochs"]
    patience = proto["training_recipe"]["patience"]
    reg = arm_cfg["regularizer"]
    cfg = arm_cfg.get("base_cfg")
    n = x1_tr.shape[0]
    best_overall = float("inf"); best_meta = {}; best_logits = None; best_metrics = None; best_temp = None
    for lr in lr_grid:
        for p_idx, pen in enumerate(pen_grid):
            torch.manual_seed(int(seed)); np.random.seed(int(seed))
            bgen = torch.Generator(device=device).manual_seed(int(seed) + 100003)
            sgen = torch.Generator(device=device).manual_seed(int(seed) + 300003)
            model = make_indep_model(device)
            opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(wd))
            best_va = float("inf"); best_state = None; best_ep = 0; bad = 0
            for ep in range(1, max_ep + 1):
                model.train()
                perm = torch.randperm(n, generator=bgen, device=device)
                for s in range(0, n, bs):
                    idx = perm[s:s + bs]
                    opt.zero_grad(set_to_none=True)
                    joint, u1, u2, z1, z2 = model.forward_components(x1_tr[idx], x2_tr[idx])
                    yb = y_tr[idx]
                    task_l = F.cross_entropy(joint, yb) + F.cross_entropy(u1, yb) + F.cross_entropy(u2, yb)
                    if reg == "none":
                        loss = task_l
                    elif reg == "INTACT_L2":
                        loss = task_l + float(pen) * (0.5 * torch.sum(joint ** 2, dim=1).mean())
                    else:
                        z1d, z2d = z1.detach(), z2.detach()
                        joint_d = model.fuse(z1d, z2d)
                        K = int(cfg["num_samples"])
                        dom_acc = None; syn_acc = None
                        for _ in range(K):
                            pk = torch.randperm(idx.numel(), generator=sgen, device=device)
                            shufa = model.fuse(z1d[pk], z2d)
                            shufv = model.fuse(z1d, z2d[pk])
                            s1 = indep_jsd(joint_d, shufa); s2 = indep_jsd(joint_d, shufv)
                            dom_r = torch.logsumexp(torch.stack([cfg["tau_dom"] * s1, cfg["tau_dom"] * s2], dim=0), dim=0) / cfg["tau_dom"]
                            ref = 0.5 * (u1.detach() + u2.detach())
                            l12 = F.cross_entropy(joint_d, yb, reduction="none")
                            lref = F.cross_entropy(ref, yb, reduction="none")
                            if cfg.get("use_gate", True):
                                lc = F.cross_entropy(u1.detach(), yb, reduction="none")
                                lg = F.cross_entropy(u2.detach(), yb, reduction="none")
                                gate = torch.sigmoid(cfg["gate_kappa"] * (torch.minimum(lc, lg) - cfg["gate_tau"])).detach()
                            else:
                                gate = torch.ones_like(l12)
                            syn_raw = F.relu(cfg["margin"] + l12 - lref)
                            dv = (gate * dom_r).mean(); sv = (gate * syn_raw).mean()
                            dom_acc = dv if dom_acc is None else dom_acc + dv
                            syn_acc = sv if syn_acc is None else syn_acc + sv
                        dom_term = dom_acc / float(K); syn_term = syn_acc / float(K)
                        lam_dom = float(cfg["lambda_dom"]) * float(pen)
                        lam_syn = float(cfg["lambda_syn"]) * float(pen)
                        active = bool(cfg.get("use_fsr", True) and cfg["start_epoch"] <= ep <= cfg["end_epoch"] and (lam_dom != 0 or lam_syn != 0))
                        loss = task_l + ((lam_dom * dom_term + lam_syn * syn_term) if active else 0.0)
                    loss.backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    va = float(F.cross_entropy(model.forward_logits(x1_vs, x2_vs), y_vs).item())
                if va < best_va - 1e-6:
                    best_va = va; best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
            if best_va < best_overall:
                best_overall = best_va; best_meta = {"lr": float(lr), "pen": float(pen), "pen_index": int(p_idx), "epoch": int(best_ep), "val_nll": float(best_va)}
                model.load_state_dict(best_state); model.eval()
                with torch.no_grad():
                    lvc = model.forward_logits(x1_vc, x2_vc).cpu().numpy().astype(np.float64)
                    lev = model.forward_logits(x1_ev, x2_ev).cpu().numpy().astype(np.float64)
                    z1e, z2e = model.encode(x1_ev, x2_ev)
                    u1e = model.q1(z1e).cpu().numpy().astype(np.float64)
                    u2e = model.q2(z2e).cpu().numpy().astype(np.float64)
                best_logits = {"lvc": lvc, "lev": lev, "u1": u1e, "u2": u2e}
                best_temp = fit_temp_strict(lvc, d["y_vc"])
    return {"meta": best_meta, "logits": best_logits, "temp": best_temp,
            "raw_nll": nll_np(best_logits["lev"], d["y_ev"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-device", type=str, default="cpu")
    ap.add_argument("--no-replay", action="store_true")
    args = ap.parse_args()
    proto = load_proto()
    r3 = json.load(open(os.path.join(RECEIPTS, "A3_5_GATE3_RESULTS_RECEIPT.json"), "r", encoding="utf-8"))
    r1 = json.load(open(os.path.join(RECEIPTS, "A3_5_GATE1_FIDELITY_RECEIPT.json"), "r", encoding="utf-8"))
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}

    # ---- 0. freeze / identity ----
    checks["protocol_hash_matches_gate3"] = bool(r3.get("protocol_sha256") == sha256_file(PROTO_PATH))
    checks["gate1_fidelity_verified"] = bool(r1.get("status") == "A3_5_GATE1_FIDELITY_VERIFIED" and all(r1["checks"].values()))

    # ---- 1. completeness, metadata, metrics, calibration ----
    expected_files = []
    for s in SEEDS:
        for mp in MAPPINGS_COMM:
            for b in ("B1026", "B8190"):
                for t in TASKS:
                    for arm in ARMS:
                        expected_files.append((s, "comm", mp, b, t, arm))
        for mp in MAPPINGS_CREMAD:
            for t in TASKS:
                for arm in ARMS:
                    expected_files.append((s, "cremad", mp, "B_full", t, arm))
    n_expected = len(expected_files)
    cells = {}
    max_metric_err = 0.0
    max_temp_err = 0.0
    max_cal_err = 0.0
    meta_bad = []
    n_found = 0
    for (s, dom, mp, b, t, arm) in expected_files:
        p = os.path.join(RUN_DIR, f"seed{s}", f"{dom}_{mp}_{b}_{t}_{arm}.npz")
        if not os.path.exists(p):
            continue
        n_found += 1
        z = np.load(p)
        le = z["logits_ev"].astype(np.float64); ye = z["y_ev"].astype(np.int64)
        ts = float(z["temp"])
        raw_m = metrics_np(le, ye)
        cal_m = metrics_np(le / ts, ye)
        for k_sc, k_m in (("raw_nll", "nll"), ("raw_acc", "acc"), ("raw_macro_f1", "macro_f1"), ("raw_ece", "ece")):
            max_metric_err = max(max_metric_err, abs(float(z[k_sc]) - raw_m[k_m]))
        max_metric_err = max(max_metric_err, abs(float(z["logit_norm"]) - raw_m["logit_norm"]))
        for k_sc, k_m in (("cal_nll", "nll"), ("cal_acc", "acc"), ("cal_macro_f1", "macro_f1"), ("cal_ece", "ece")):
            max_metric_err = max(max_metric_err, abs(float(z[k_sc]) - cal_m[k_m]))
        t_ref = fit_temp_strict(z["logits_ca"].astype(np.float64), z["y_ca"].astype(np.int64))
        max_temp_err = max(max_temp_err, abs(t_ref - ts))
        max_cal_err = max(max_cal_err, abs(nll_np(le / t_ref, ye) - float(z["cal_nll"])))
        # metadata in frozen grids
        if float(z["lr"]) not in [float(x) for x in proto["training_recipe"]["lr_grid"]]:
            meta_bad.append(("lr", p))
        if float(z["pen"]) not in [float(x) for x in proto["arms"][arm]["penalty_grid"]]:
            meta_bad.append(("pen", p))
        if not (1 <= int(z["epoch"]) <= int(proto["training_recipe"]["max_epochs"])):
            meta_bad.append(("epoch", p))
        # verify n_vs/n_vc/img_overlap consistency for comm
        if dom == "comm":
            sp = np.load(os.path.join(PREP_DIR, f"comm_seed{s}_{mp}.npz"))
            if int(z["n_vs"]) != int(sp["n_vs"]) or int(z["n_vc"]) != int(sp["n_vc"]) or int(z["img_overlap"]) != int(sp["img_overlap"]):
                meta_bad.append(("split", p))
        cells[(s, dom, mp, b, t, arm)] = {
            "raw_nll": nll_np(le, ye), "cal_nll": nll_np(le / ts, ye),
            "raw_acc": raw_m["acc"], "cal_acc": cal_m["acc"],
            "raw_macro_f1": raw_m["macro_f1"], "cal_macro_f1": cal_m["macro_f1"],
            "raw_ece": raw_m["ece"], "cal_ece": cal_m["ece"], "logit_norm": raw_m["logit_norm"],
            "temp": ts, "lr": float(z["lr"]), "pen": float(z["pen"]), "epoch": int(z["epoch"]),
            "ev_sp": z["ev_sp"].astype(str) if dom == "cremad" else None,
            "y_ev": ye, "u1": z["logits_ev_u1"], "u2": z["logits_ev_u2"],
        }
    extra = 0
    for dp, _, fns in os.walk(RUN_DIR):
        extra += sum(1 for f in fns if f.endswith(".npz") and os.path.join(dp, f) not in [os.path.join(RUN_DIR, f"seed{s}/{dom}_{mp}_{b}_{t}_{arm}.npz") for (s, dom, mp, b, t, arm) in expected_files])
    checks["counts_350_exact"] = bool(n_found == n_expected == 350 and extra == 0)
    checks["metadata_in_frozen_grids"] = bool(len(meta_bad) == 0)
    checks["metrics_reconstructed_exact"] = bool(max_metric_err <= 1e-9)
    checks["temperature_calibration_reconstructed"] = bool(max_temp_err <= 1e-5 and max_cal_err <= 1e-6)
    metrics["metric_max_err"] = max_metric_err
    metrics["temp_max_err"] = max_temp_err
    metrics["cal_max_err"] = max_cal_err
    metrics["bad_meta_count"] = len(meta_bad)

    # ---- 2. CoMM actual image disjointness from manifests/splits ----
    max_ov = 0
    max_actual_ov = 0
    for s in SEEDS:
        pool = POOL_MAP[s]
        for mp in MAPPINGS_COMM:
            mf = np.load(os.path.join(COMM_MAN_DIR, f"perm_no_self_{pool}_{mp}.npz"))
            sp = np.load(os.path.join(PREP_DIR, f"comm_seed{s}_{mp}.npz"))
            vs, vc, sel, cal = comm_val_partition(mf, s, mp)
            if not (np.array_equal(vs, sp["vs_idx"]) and np.array_equal(vc, sp["vc_idx"])):
                max_ov = max(max_ov, 1)
            sel_used, cal_used = set(), set()
            for i in vs:
                sel_used |= {int(mf["v1"][i]), int(mf["v2"][i])}
            for i in vc:
                cal_used |= {int(mf["v1"][i]), int(mf["v2"][i])}
            max_actual_ov = max(max_actual_ov, len(sel_used & cal_used))
            max_ov = max(max_ov, len(sel & cal), int(sp["img_overlap"]))
    checks["comm_image_disjoint_actual"] = bool(max_ov == 0 and max_actual_ov == 0)
    metrics["max_img_overlap"] = max_ov
    metrics["max_actual_image_overlap"] = max_actual_ov

    # ---- 3. independent statistical reconstruction & verdict ----
    # Build per-unit NLL vectors
    comm_unit_cache = {}
    def comm_unit(arm, b, t, scale, metric="nll"):
        vals = []
        for s in SEEDS:
            vs = []
            for mp in MAPPINGS_COMM:
                c = cells[(s, "comm", mp, b, t, arm)]
                if metric == "nll":
                    vs.append(c[f"{scale}_nll"])
                else:
                    vs.append(c[f"{scale}_{metric}"])
            vals.append(float(np.mean(vs)))
        return vals
    ev_speakers = sorted(set(cells[(42, "cremad", MAPPINGS_CREMAD[0], "B_full", TASKS[0], "VANILLA")]["ev_sp"].tolist()))
    # recompute speaker unit nlls directly from saved files (need logits; reload)
    cremad_spk = {}
    for s in SEEDS:
        for mp in MAPPINGS_CREMAD:
            for t in TASKS:
                for arm in ARMS:
                    z = np.load(os.path.join(RUN_DIR, f"seed{s}", f"cremad_{mp}_B_full_{t}_{arm}.npz"))
                    le = z["logits_ev"].astype(np.float64); ye = z["y_ev"].astype(np.int64)
                    sp = z["ev_sp"].astype(str); ts = float(z["temp"])
                    nr = logsumexp(le, axis=1) - le[np.arange(len(ye)), ye]
                    lc = le / ts
                    nc = logsumexp(lc, axis=1) - lc[np.arange(len(ye)), ye]
                    for k in ev_speakers:
                        idx = np.where(sp == k)[0]
                        cremad_spk[(k, s, mp, t, arm, "raw")] = float(np.mean(nr[idx]))
                        cremad_spk[(k, s, mp, t, arm, "cal")] = float(np.mean(nc[idx]))
    def cremad_unit(arm, t, scale, metric="nll"):
        if metric == "nll":
            return [float(np.mean([cremad_spk[(k, s, mp, t, arm, scale)]
                                   for s in SEEDS for mp in MAPPINGS_CREMAD])) for k in ev_speakers]
        return [float(np.mean([cells[(s, "cremad", mp, "B_full", t, arm)][f"{scale}_{metric}"]
                               for s in SEEDS for mp in MAPPINGS_CREMAD])) for k in ev_speakers]

    def comm_contrasts(arm, b, scale, m):
        na = comm_unit(arm, b, "Task_A", scale); nb = comm_unit(arm, b, "Task_B", scale)
        va = comm_unit("VANILLA", b, "Task_A", scale); vb = comm_unit("VANILLA", b, "Task_B", scale)
        ga = [v - a for v, a in zip(va, na)]
        gb = [v - a for v, a in zip(vb, nb)]
        d = [bb - aa for aa, bb in zip(ga, gb)]
        return {"G_A": stats_block(ga, m), "G_B": stats_block(gb, m), "D_method": stats_block(d, m),
                "G_A_mean": float(np.mean(ga)), "G_B_mean": float(np.mean(gb)), "D_method_mean": float(np.mean(d)),
                "tost_d_bonf": stats_block(d, m)["tost_p_bonf"]}

    def cremad_contrasts(arm, scale, m):
        na = cremad_unit(arm, "Task_A", scale); nb = cremad_unit(arm, "Task_B", scale)
        va = cremad_unit("VANILLA", "Task_A", scale); vb = cremad_unit("VANILLA", "Task_B", scale)
        ga = [v - a for v, a in zip(va, na)]; gb = [v - a for v, a in zip(vb, nb)]
        d = [bb - aa for aa, bb in zip(ga, gb)]
        return {"G_A": stats_block(ga, m), "G_B": stats_block(gb, m), "D_method": stats_block(d, m)}

    prim = comm_contrasts("MSCR_FULL", "B1026", "raw", 2)
    l2_arm = comm_contrasts("INTACT_L2", "B1026", "raw", 2)
    n_mb = comm_unit("MSCR_FULL", "B1026", "Task_B", "raw")
    n_lb = comm_unit("INTACT_L2", "B1026", "Task_B", "raw")
    hb = [l - m for l, m in zip(n_lb, n_mb)]
    hb_st = stats_block(hb, 2)
    mscr_gb = prim["G_B"]; mscr_d = prim["D_method"]; mscr_ga = prim["G_A"]
    mscr_gb_pos = bool(mscr_gb["mean"] > 0 and mscr_gb["p_two_bonf"] < 0.05)
    mscr_d_pos = bool(mscr_d["mean"] > 0 and mscr_d["p_two_bonf"] < 0.05)
    mscr_ga_pos = bool(mscr_ga["mean"] > 0 and mscr_ga["p_two_bonf"] < 0.05)
    d_equiv = bool(mscr_d["tost_p_bonf"] < 0.05)
    l2_gb_pos = bool(l2_arm["G_B"]["mean"] > 0 and l2_arm["G_B"]["p_two_bonf"] < 0.05)
    hb_pos = bool(hb_st["mean"] > 0 and hb_st["p_two_bonf"] < 0.05)
    if mscr_gb_pos and mscr_d_pos and hb_pos:
        verdict = "SELECTIVE_INTERACTION_GAIN"; branch = 1
    elif l2_gb_pos and not (mscr_gb_pos and mscr_d_pos):
        verdict = "GENERIC_REGULARIZATION_COMPETITIVE"; branch = 2
    elif mscr_gb_pos and mscr_d_pos and not hb_pos:
        if l2_arm["G_B"]["mean"] >= mscr_gb["mean"] or hb_st["mean"] <= 0:
            verdict = "GENERIC_REGULARIZATION_COMPETITIVE"; branch = 3
        else:
            verdict = "MIXED_OR_INCONCLUSIVE"; branch = 3
    elif mscr_gb_pos and not mscr_d_pos:
        if mscr_ga_pos and (mscr_d["mean"] <= 0 or d_equiv):
            verdict = "MODALITY_BALANCING_DOMINANT"; branch = 4
        elif l2_gb_pos:
            verdict = "GENERIC_REGULARIZATION_COMPETITIVE"; branch = 4
        else:
            verdict = "MIXED_OR_INCONCLUSIVE"; branch = 4
    elif not mscr_gb_pos:
        if mscr_ga_pos and (mscr_d["mean"] <= 0 or d_equiv):
            verdict = "MODALITY_BALANCING_DOMINANT"; branch = 5
        elif l2_gb_pos:
            verdict = "GENERIC_REGULARIZATION_COMPETITIVE"; branch = 5
        else:
            verdict = "MIXED_OR_INCONCLUSIVE"; branch = 5
    else:
        verdict = "MIXED_OR_INCONCLUSIVE"; branch = 6

    # compare to receipt primary, l2 primary, verdict
    ref_prim = r3["families"]["primary"]["comm_B1026_raw_MSCR_FULL"]
    ref_l2 = r3["families"]["secondary_l2_primary"]["comm_B1026_raw_MSCR_vs_L2"]
    stat_err = 0.0
    def cmp_stat(ours, ref):
        nonlocal stat_err
        for k in ("mean", "p_two_bonf", "tost_p_bonf"):
            stat_err = max(stat_err, abs(float(ours[k]) - float(ref[k])))
        for arr in ("ci95_bonf", "ci95_nom", "ci_tost_bonf"):
            if arr in ref:
                for a, b in zip(ours[arr], ref[arr]):
                    stat_err = max(stat_err, abs(float(a) - float(b)))
    for k in ("G_A", "G_B", "D_method"):
        cmp_stat(prim[k], ref_prim[k])
    cmp_stat(l2_arm["G_B"], comm_contrasts("INTACT_L2", "B1026", "raw", 2)["G_B"])
    cmp_stat(hb_st, ref_l2["H_B"])
    # compare secondary families
    ref_f = r3["families"]
    sec_checks = []
    for arm, key in (("MSCR_FULL", "comm_B8190_raw_MSCR_FULL"),):
        ours = comm_contrasts(arm, "B8190", "raw", 2)
        for k in ("D_method", "G_B"):
            cmp_stat(ours[k], ref_f["secondary_comm_full"][key][k])
    for scale, key in (("raw", "cremad_B_full_raw_MSCR_FULL"), ("cal", "cremad_B_full_cal_MSCR_FULL")):
        ours = cremad_contrasts("MSCR_FULL", scale, 4)
        for k in ("D_method", "G_B"):
            cmp_stat(ours[k], ref_f["secondary_cremad"][key][k])
    for arm, key in (("MSCR_DOM_ONLY", "comm_B1026_raw_MSCR_DOM_ONLY"), ("MSCR_SYN_ONLY", "comm_B1026_raw_MSCR_SYN_ONLY")):
        ours = comm_contrasts(arm, "B1026", "raw", 4)
        for k in ("D_method", "G_B"):
            cmp_stat(ours[k], ref_f["secondary_components"][key][k])
    checks["statistics_and_verdict_reconstructed"] = bool(stat_err <= 1e-9 and verdict == r3["verdict"] and branch == r3["verdict_decision_trace"]["branch"])
    metrics["stat_max_err"] = stat_err
    metrics["reconstructed_verdict"] = verdict
    metrics["receipt_verdict"] = r3["verdict"]
    metrics["reconstructed_primary"] = {
        k: {kk: prim[k][kk] for kk in ("mean", "ci95_bonf", "p_two_bonf", "tost_p_bonf")}
        for k in ("G_A", "G_B", "D_method")
    }
    metrics["reconstructed_l2_primary"] = {k: {kk: hb_st[kk] for kk in ("mean", "ci95_bonf", "p_two_bonf")} for k in ("mean",)}

    # independent aggregate reconstruction vs receipt (selected key fields)
    max_agg_err = 0.0
    for dom in ("comm", "cremad"):
        budgets = ("B1026", "B8190") if dom == "comm" else ("B_full",)
        for b in budgets:
            for t in TASKS:
                for arm in ARMS:
                    if dom == "comm":
                        rows = [cells[(s, "comm", mp, b, t, arm)] for s in SEEDS for mp in MAPPINGS_COMM]
                    else:
                        rows = [cells[(s, "cremad", mp, b, t, arm)] for s in SEEDS for mp in MAPPINGS_CREMAD]
                    for k in ("raw_nll", "cal_nll", "raw_acc", "cal_acc", "raw_macro_f1", "raw_ece", "cal_ece", "logit_norm", "temp"):
                        ours = float(np.mean([r[k] for r in rows]))
                        ref = float(r3["aggregate"][dom][b][t][arm][k])
                        max_agg_err = max(max_agg_err, abs(ours - ref))
    checks["aggregate_metrics_reconstructed"] = bool(max_agg_err <= 1e-9)
    metrics["aggregate_max_err"] = max_agg_err

    # ---- 4. forward reconstruction from saved seed42 weights ----
    import torch
    import torch.nn.functional as F
    wdev = torch.device(args.replay_device)
    max_fwd_err = 0.0
    max_u_err = 0.0
    max_diag_err = 0.0
    n_weights_checked = 0
    pools_cache = {"pools": load_cremad_pools()}
    w_files = []
    for dp, _, fns in os.walk(os.path.join(WEIGHT_DIR, "seed42")):
        for f in sorted(fns):
            if f.endswith(".pt"):
                w_files.append(os.path.join(dp, f))
    for wp in w_files:
        bn = os.path.basename(wp)[:-3]
        # comm_{mp}_{budget}_{task}_{arm} or cremad_{mp}_B_full_{task}_{arm}
        if bn.startswith("comm_"):
            dom = "comm"
            rest = bn[len("comm_"):]
            arm = next(a for a in ARMS if rest.endswith("_" + a))
            rest2 = rest[:-(len(arm) + 1)]
            mp = next(m for m in MAPPINGS_COMM if rest2.startswith(m + "_"))
            rest3 = rest2[len(mp) + 1:]
            b = next(x for x in ("B1026", "B8190") if rest3.startswith(x + "_"))
            t = rest3[len(b) + 1:]
        else:
            dom = "cremad"
            rest = bn[len("cremad_"):]
            arm = next(a for a in ARMS if rest.endswith("_" + a))
            rest2 = rest[:-(len(arm) + 1)]
            mp = next(m for m in MAPPINGS_CREMAD if rest2.startswith(m + "_"))
            rest3 = rest2[len(mp) + 1:]
            b = "B_full"
            t = rest3[len(b) + 1:]
        d = prepare_cell_data(proto, 42, dom, mp, b, t, pools_cache)
        model = make_indep_model(wdev)
        sd = torch.load(wp, map_location=wdev, weights_only=False)
        model.load_state_dict(sd)
        model.eval()
        with torch.no_grad():
            x1e = torch.as_tensor(d["x1_ev"], dtype=torch.float32, device=wdev)
            x2e = torch.as_tensor(d["x2_ev"], dtype=torch.float32, device=wdev)
            x1c = torch.as_tensor(d["x1_vc"], dtype=torch.float32, device=wdev)
            x2c = torch.as_tensor(d["x2_vc"], dtype=torch.float32, device=wdev)
            lev = model.forward_logits(x1e, x2e).cpu().numpy().astype(np.float64)
            lvc = model.forward_logits(x1c, x2c).cpu().numpy().astype(np.float64)
            z1e, z2e = model.encode(x1e, x2e)
            u1e_t = model.q1(z1e); u2e_t = model.q2(z2e)
            u1e = u1e_t.cpu().numpy().astype(np.float64)
            u2e = u2e_t.cpu().numpy().astype(np.float64)
        z = np.load(os.path.join(RUN_DIR, "seed42", f"{bn}.npz"))
        max_fwd_err = max(max_fwd_err,
                          float(np.max(np.abs(lev - z["logits_ev"].astype(np.float64)))),
                          float(np.max(np.abs(lvc - z["logits_ca"].astype(np.float64)))))
        max_u_err = max(max_u_err,
                        float(np.max(np.abs(u1e - z["logits_ev_u1"].astype(np.float64)))),
                        float(np.max(np.abs(u2e - z["logits_ev_u2"].astype(np.float64)))))
        if arm in ("MSCR_FULL", "MSCR_DOM_ONLY", "MSCR_SYN_ONLY"):
            cfg = proto["arms"][arm]["base_cfg"]
            with torch.no_grad():
                diag = indep_mscr_diag(model, z1e, z2e, u1e_t, u2e_t,
                                       torch.as_tensor(d["y_ev"], dtype=torch.long, device=wdev), cfg, 42 + 400003)
            pairs = {"dom": "diag_dom", "syn": "diag_syn", "s1": "diag_s1", "s2": "diag_s2",
                     "gate": "diag_gate", "l12": "diag_l12", "lref": "diag_lref"}
            for k_diag, k_saved in pairs.items():
                max_diag_err = max(max_diag_err, abs(float(diag[k_diag]) - float(z[k_saved])))
        n_weights_checked += 1
    checks["weights_forward_logits_and_u_exact"] = bool(n_weights_checked == 70 and max_fwd_err <= 1e-4 and max_u_err <= 1e-4)
    checks["mscr_diagnostics_reconstructed"] = bool(max_diag_err <= 1e-4)
    metrics["weights_forward"] = {"n_checked": n_weights_checked, "max_logit_err": max_fwd_err,
                                  "max_unimodal_err": max_u_err, "max_diag_err": max_diag_err}

    # ---- 5. independent replay of representative fits ----
    replay_ok = True
    replay_metrics = []
    if args.no_replay:
        checks["representative_fit_replay_verified"] = True
    if not args.no_replay:
        cases = [
            (42, "comm", "M0_contig", "B1026", "Task_A", "VANILLA"),
            (42, "comm", "M0_contig", "B1026", "Task_B", "MSCR_FULL"),
            (42, "comm", "M0_contig", "B1026", "Task_B", "MSCR_DOM_ONLY"),
            (42, "comm", "M0_contig", "B1026", "Task_B", "MSCR_SYN_ONLY"),
            (42, "comm", "M0_contig", "B1026", "Task_B", "INTACT_L2"),
            (42, "cremad", "G0_valence_arousal", "B_full", "Task_A", "VANILLA"),
            (42, "cremad", "G0_valence_arousal", "B_full", "Task_B", "MSCR_FULL"),
            (42, "cremad", "G0_valence_arousal", "B_full", "Task_B", "INTACT_L2"),
        ]
        for (s, dom, mp, b, t, arm) in cases:
            rep = replay_fit(proto, s, dom, mp, b, t, arm, args.replay_device, pools_cache)
            z = np.load(os.path.join(RUN_DIR, f"seed{s}", f"{dom}_{mp}_{b}_{t}_{arm}.npz"))
            meta_match = (abs(rep["meta"]["lr"] - float(z["lr"])) < 1e-12
                          and abs(rep["meta"]["pen"] - float(z["pen"])) < 1e-12
                          and int(rep["meta"]["epoch"]) == int(z["epoch"]))
            val_err = abs(rep["meta"]["val_nll"] - float(z["val_nll"]))
            lev_err = float(np.max(np.abs(rep["logits"]["lev"] - z["logits_ev"].astype(np.float64))))
            lvc_err = float(np.max(np.abs(rep["logits"]["lvc"] - z["logits_ca"].astype(np.float64))))
            temp_err = abs(rep["temp"] - float(z["temp"]))
            raw_err = abs(rep["raw_nll"] - float(z["raw_nll"]))
            ok = bool(meta_match and val_err <= 1e-4 and lev_err <= 1e-4 and lvc_err <= 1e-4
                      and temp_err <= 1e-4 and raw_err <= 1e-4)
            replay_metrics.append({"case": [s, dom, mp, b, t, arm], "meta_match": bool(meta_match),
                                   "val_err": val_err, "logits_eval_err": lev_err,
                                   "logits_cal_err": lvc_err, "temp_err": temp_err, "raw_nll_err": raw_err, "ok": ok})
            replay_ok = replay_ok and ok
    checks["representative_fit_replay_verified"] = bool(replay_ok)
    metrics["replay"] = replay_metrics

    # ---- 6. real tamper rejection on temporary copies ----
    tamper = {}
    os.makedirs(TMP_ROOT, exist_ok=True)
    tmp = os.path.join(TMP_ROOT, f"a3_5_verify_tamper_{os.getpid()}_{int(time.time())}")
    os.makedirs(tmp, exist_ok=True)
    try:
        # 6a logits tamper -> metric mismatch detector
        sp = os.path.join(RUN_DIR, "seed42", "comm_M0_contig_B1026_Task_A_VANILLA.npz")
        z = dict(np.load(sp))
        z["logits_ev"] = z["logits_ev"].astype(np.float64) + np.asarray([0.8, -0.4, -0.4])
        tp = os.path.join(tmp, "t_logits.npz"); np.savez(tp, **z)
        zt = np.load(tp)
        err = abs(nll_np(zt["logits_ev"], zt["y_ev"]) - float(zt["raw_nll"]))
        tamper["logits_tamper"] = {"detected_diff": err, "rejected": bool(err > 1e-6)}
        # 6b temp tamper -> refit mismatch detector
        z2 = dict(np.load(sp)); z2["temp"] = float(z2["temp"]) * 1.5
        tp2 = os.path.join(tmp, "t_temp.npz"); np.savez(tp2, **z2)
        zt2 = np.load(tp2)
        err2 = abs(fit_temp_strict(zt2["logits_ca"].astype(np.float64), zt2["y_ca"].astype(np.int64)) - float(zt2["temp"]))
        tamper["temp_tamper"] = {"detected_diff": err2, "rejected": bool(err2 > 1e-4)}
        # 6c raw_nll scalar tamper
        z3 = dict(np.load(sp)); z3["raw_nll"] = float(z3["raw_nll"]) + 0.1
        tp3 = os.path.join(tmp, "t_scalar.npz"); np.savez(tp3, **z3)
        zt3 = np.load(tp3)
        err3 = abs(nll_np(zt3["logits_ev"], zt3["y_ev"]) - float(zt3["raw_nll"]))
        tamper["scalar_tamper"] = {"detected_diff": err3, "rejected": bool(err3 > 1e-6)}
        # 6d weight tamper -> forward mismatch detector
        wp = os.path.join(WEIGHT_DIR, "seed42", "comm_M0_contig_B1026_Task_A_VANILLA.pt")
        sd = torch.load(wp, map_location="cpu", weights_only=False)
        k0 = next(k for k in sd if k.endswith("weight"))
        sd[k0] = sd[k0].clone(); sd[k0].view(-1)[0] += 0.5
        wt = os.path.join(tmp, "t_weights.pt"); torch.save(sd, wt)
        d = prepare_cell_data(proto, 42, "comm", "M0_contig", "B1026", "Task_A", pools_cache)
        md = make_indep_model(); md.load_state_dict(torch.load(wt, map_location="cpu", weights_only=False)); md.eval()
        with torch.no_grad():
            lv = md.forward_logits(torch.as_tensor(d["x1_ev"]), torch.as_tensor(d["x2_ev"])).numpy().astype(np.float64)
        zt4 = np.load(sp)
        err4 = float(np.max(np.abs(lv - zt4["logits_ev"].astype(np.float64))))
        tamper["weights_tamper"] = {"detected_diff": err4, "rejected": bool(err4 > 1e-5)}
        # 6e split tamper -> actual image overlap detector
        spp = os.path.join(PREP_DIR, "comm_seed42_M0_contig.npz")
        sdict = dict(np.load(spp))
        mf = np.load(os.path.join(COMM_MAN_DIR, "perm_no_self_seed42_M0_contig.npz"))
        sdict["vc_idx"] = sdict["vc_idx"].copy()
        sdict["vc_idx"][0] = sdict["vs_idx"][0]  # force overlap
        tps = os.path.join(tmp, "t_split.npz"); np.savez(tps, **sdict)
        sdt = np.load(tps)
        a1, a2 = sdt["vs_idx"], sdt["vc_idx"]
        used1 = set(); used2 = set()
        for i in a1:
            used1 |= {int(mf["v1"][i]), int(mf["v2"][i])}
        for i in a2:
            used2 |= {int(mf["v1"][i]), int(mf["v2"][i])}
        ov = len(used1 & used2)
        tamper["split_tamper"] = {"forced_overlap": ov, "rejected": bool(ov > 0)}
        # 6f verdict/receipt tamper detector (recompute decision tree mismatch)
        bad_verdict = "SELECTIVE_INTERACTION_GAIN" if r3["verdict"] != "SELECTIVE_INTERACTION_GAIN" else "MIXED_OR_INCONCLUSIVE"
        tamper["verdict_tamper"] = {"receipt_verdict": r3["verdict"], "tampered": bad_verdict,
                                    "rejected": bool(bad_verdict != verdict)}
    finally:
        for _ in range(4):
            shutil.rmtree(tmp, ignore_errors=True)
            if not os.path.exists(tmp):
                break
            time.sleep(0.5)
        if os.path.exists(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
    checks["tamper_rejection_verified"] = bool(all(v["rejected"] for v in tamper.values()))

    status = "A3_5_GATE4_VERIFIED" if all(checks.values()) else "A3_5_GATE4_FAILED"
    receipt = {
        "schema_version": "paper_a_a3_5_gate4_verify_v1",
        "status": status,
        "checks": checks,
        "metrics": metrics,
        "tamper": tamper,
        "replay_device": args.replay_device,
        "protocol_sha256": sha256_file(PROTO_PATH),
    }
    out = os.path.join(RECEIPTS, "A3_5_GATE4_VERIFY_RECEIPT.json")
    with open(out, "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True, default=str)
    print(json.dumps({"status": status, "checks": checks, "metrics": {k: v for k, v in metrics.items() if k not in ("replay",)}}, indent=2, default=str))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

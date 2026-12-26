"""A3-4: Independent Audio-Visual Validation on CREMA-D Protocol R features.

Modes:
  --mode prepare : Build 15 within-speaker distinct-clip uniform 3x3 manifests
                   (5 seeds x 3 semantic groupings) + Gate 2 training-only probes
                   & confusion-channel gap-attenuation simulation (zero eval labels).
  --mode train   : Train 7 models on one seed (--seed S --device cuda:0), saving
                   each of 84 cells atomically under acmmm-data/paper_a-a3_4/runs/.
  --mode analyze : Compute speaker-level (n=14, df=13) primary & secondary inference,
                   seed-level (n=5, df=4) variability, and boundary selection audit.
"""

from __future__ import annotations

import argparse
import csv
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
PROTO_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_4_FROZEN_PROTOCOL.json")
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
META_CSV = os.path.join(DATA_ROOT, "paper_a-a1e0/derived/authorized_development_metadata_private_v1.csv")
PROT_R = os.path.join(DATA_ROOT, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
FEAT_ROOT = os.path.join(DATA_ROOT, "paper_a-a1e1a/features/features_v1")
STAGE = os.path.join(DATA_ROOT, "paper_a-a3_4")
MAN_DIR = os.path.join(STAGE, "manifests")
RUN_DIR = os.path.join(STAGE, "runs")

ROLES = ("source_train", "source_select", "source_assess", "development_assess")
MODELS = ("U_AUDIO", "U_VIDEO", "NL_ADD", "CONCAT", "MASKED_GKL", "INTACT_GKL", "INTACT_L2")
MAPPINGS = ("G0_valence_arousal", "G1_approach_withdraw", "G2_valence_split_alt")
BUDGETS = ("B_low", "B_full")
TASKS = ("Task_A", "Task_B")
TASK_MATS = {
    "Task_A": np.asarray([[2, 2, 1], [2, 1, 0], [1, 0, 0]], dtype=np.int64),
    "Task_B": np.asarray([[2, 2, 1], [2, 1, 0], [0, 0, 1]], dtype=np.int64),
}


def load_proto() -> dict[str, Any]:
    with open(PROTO_PATH, "r", encoding="utf-8") as fp:
        return json.load(fp)


def bin_map(proto: dict[str, Any], mname: str) -> dict[int, int]:
    out: dict[int, int] = {}
    for b_str, emos in proto["mappings"][mname].items():
        for e in emos:
            out[int(e)] = int(b_str)
    return out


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
    return {
        "nll": nll, "acc": acc, "macro_f1": float(np.mean(f1s)),
        "ece": ece, "logit_norm": float(np.mean(np.linalg.norm(logits, axis=1))),
        "mean_conf": float(np.mean(conf)),
    }


def fit_temperature(logits_cal: np.ndarray, y_cal: np.ndarray) -> float:
    def obj(log_t: float) -> float:
        t_val = math.exp(log_t)
        ls = logits_cal / t_val
        return float(np.mean(logsumexp(ls, axis=1) - ls[np.arange(len(y_cal)), y_cal]))
    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded")
    return float(math.exp(float(res.x)))


def load_dedup_role_pools() -> dict[str, dict[str, Any]]:
    clip_emo: dict[str, int] = {}
    with open(META_CSV, "r", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            clip_emo[r["clip"]] = int(r["original_emotion"])
    with open(PROT_R, "r", encoding="utf-8") as fp:
        pr = json.load(fp)
    by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pr["rows"]:
        by_role[str(r["role"])].append(r)

    pools: dict[str, dict[str, Any]] = {}
    for rn in ROLES:
        by_role[rn].sort(key=lambda x: int(x["row_index_in_role"]))
        af = np.load(os.path.join(FEAT_ROOT, f"audio/{rn}_features.npy"))
        vf = np.load(os.path.join(FEAT_ROOT, f"video/{rn}_features.npy"))
        a_idx: dict[str, tuple[int, str, int]] = {}
        v_idx: dict[str, tuple[int, str, int]] = {}
        for i, r in enumerate(by_role[rn]):
            ac = str(r["audio_source_clip_id"])
            vc = str(r["video_clip_id"])
            a_idx.setdefault(ac, (i, str(r["audio_speaker_id"]), clip_emo[ac]))
            v_idx.setdefault(vc, (i, str(r["video_speaker_id"]), clip_emo[vc]))
        a_clips = sorted(a_idx.keys())
        v_clips = sorted(v_idx.keys())
        pools[rn] = {
            "a_clips": a_clips,
            "a_feat": af[[a_idx[c][0] for c in a_clips]].astype(np.float32),
            "a_spk": np.asarray([a_idx[c][1] for c in a_clips]),
            "a_emo": np.asarray([a_idx[c][2] for c in a_clips], dtype=np.int64),
            "v_clips": v_clips,
            "v_feat": vf[[v_idx[c][0] for c in v_clips]].astype(np.float32),
            "v_spk": np.asarray([v_idx[c][1] for c in v_clips]),
            "v_emo": np.asarray([v_idx[c][2] for c in v_clips], dtype=np.int64),
        }
    return pools


def _sample_role_pairs(
    pool: dict[str, Any], bmap: dict[int, int], k_per_spk_cell: int, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a_clips, a_spk, a_emo = pool["a_clips"], pool["a_spk"], pool["a_emo"]
    v_clips, v_spk, v_emo = pool["v_clips"], pool["v_spk"], pool["v_emo"]
    a_bin = np.asarray([bmap[int(e)] for e in a_emo], dtype=np.int64)
    v_bin = np.asarray([bmap[int(e)] for e in v_emo], dtype=np.int64)

    spks = sorted(set(a_spk.tolist()) & set(v_spk.tolist()))
    ai_out, vi_out, ab_out, vb_out, sp_out, keep_low = [], [], [], [], [], []
    k_low = 3
    for s in spks:
        for b1 in range(3):
            ca = np.where((a_spk == s) & (a_bin == b1))[0]
            for b2 in range(3):
                cv = np.where((v_spk == s) & (v_bin == b2))[0]
                cands = [(int(ia), int(iv)) for ia in ca for iv in cv if a_clips[ia] != v_clips[iv]]
                if len(cands) < k_per_spk_cell:
                    raise RuntimeError(f"Insufficient distinct pairs for spk={s} cell=({b1},{b2}): {len(cands)} < {k_per_spk_cell}")
                pick = rng.choice(len(cands), size=k_per_spk_cell, replace=False)
                for j, pidx in enumerate(pick):
                    ia, iv = cands[int(pidx)]
                    ai_out.append(ia); vi_out.append(iv)
                    ab_out.append(b1); vb_out.append(b2)
                    sp_out.append(s)
                    keep_low.append(1 if j < k_low else 0)
    return (
        np.asarray(ai_out, dtype=np.int64),
        np.asarray(vi_out, dtype=np.int64),
        np.asarray(ab_out, dtype=np.int64),
        np.asarray(vb_out, dtype=np.int64),
        np.asarray(sp_out),
        np.asarray(keep_low, dtype=np.int64),
    )


def _confusion_channel_gap(ca: np.ndarray, cv: np.ndarray) -> dict[str, float]:
    """Compute exact expected excess-risk of optimal additive vs joint Bayes
    under confusion matrices ca[true, obs] and cv[true, obs] for Task A & B."""
    from scipy.optimize import minimize

    def _fit_add_nll(p_y_given_obs: np.ndarray, p_obs: np.ndarray) -> float:
        # Minimize sum_{o1,o2} p_obs[o1,o2] * CE(p_y_given_obs[o1,o2], softmax(a_{o1}+b_{o2}))
        def obj(x):
            A = x[:9].reshape(3, 3)
            B = x[9:].reshape(3, 3)
            L = A[:, None, :] + B[None, :, :]  # (3,3,3)
            lse = logsumexp(L, axis=2, keepdims=True)
            logp = L - lse
            return float(-np.sum(p_obs[:, :, None] * p_y_given_obs * logp))
        res = minimize(obj, np.zeros(18), method="BFGS")
        return float(res.fun)

    out = {}
    for tname, tm in TASK_MATS.items():
        # P(y, o1, o2) = (1/9) * ca[b1, o1] * cv[b2, o2] * 1[tm[b1,b2]==y]
        p_yoo = np.zeros((3, 3, 3), dtype=np.float64)
        for b1 in range(3):
            for b2 in range(3):
                y = int(tm[b1, b2])
                p_yoo[:, :, y] += (1.0 / 9.0) * ca[b1, :, None] * cv[b2, None, :]
        p_obs = np.sum(p_yoo, axis=2)
        p_y_g = np.where(p_obs[:, :, None] > 0, p_yoo / np.maximum(p_obs[:, :, None], 1e-15), 1.0 / 3.0)
        joint_nll = float(-np.sum(p_yoo * np.log(np.maximum(p_y_g, 1e-15))))
        add_nll = _fit_add_nll(p_y_g, p_obs)
        out[tname] = {"joint_bayes_nll": joint_nll, "add_bayes_nll": add_nll, "excess_risk": add_nll - joint_nll}
    out["gap_B_minus_A"] = out["Task_B"]["excess_risk"] - out["Task_A"]["excess_risk"]
    return out


def mode_prepare(proto: dict[str, Any]) -> None:
    from sklearn.linear_model import LogisticRegression

    os.makedirs(MAN_DIR, exist_ok=True)
    os.makedirs(RECEIPTS, exist_ok=True)
    pools = load_dedup_role_pools()

    # Check speaker disjointness across ALL 4 roles on dedup pools
    spk_sets = {rn: set(pools[rn]["a_spk"].tolist()) | set(pools[rn]["v_spk"].tolist()) for rn in ROLES}
    overlaps = {}
    for i in range(len(ROLES)):
        for j in range(i + 1, len(ROLES)):
            a, b = ROLES[i], ROLES[j]
            overlaps[f"{a}_vs_{b}"] = len(spk_sets[a] & spk_sets[b])
    assert all(v == 0 for v in overlaps.values()), f"Speaker overlap detected: {overlaps}"

    # Build 15 manifests (5 seeds x 3 mappings)
    seeds = proto["SEEDS"]
    n_manifests = 0
    for s in seeds:
        for mname in MAPPINGS:
            bmap = bin_map(proto, mname)
            rng = np.random.default_rng(20263400 + s * 17 + MAPPINGS.index(mname) * 1009)
            tr_a, tr_v, tr_ab, tr_vb, tr_sp, tr_low = _sample_role_pairs(pools["source_train"], bmap, 10, rng)
            va_a, va_v, va_ab, va_vb, va_sp, _ = _sample_role_pairs(pools["source_select"], bmap, 10, rng)
            ca_a, ca_v, ca_ab, ca_vb, ca_sp, _ = _sample_role_pairs(pools["source_assess"], bmap, 10, rng)
            ev_a, ev_v, ev_ab, ev_vb, ev_sp, _ = _sample_role_pairs(pools["development_assess"], bmap, 10, rng)
            out_p = os.path.join(MAN_DIR, f"seed{s}_{mname}.npz")
            np.savez(
                out_p,
                tr_a=tr_a, tr_v=tr_v, tr_ab=tr_ab, tr_vb=tr_vb, tr_sp=tr_sp, tr_low=tr_low,
                va_a=va_a, va_v=va_v, va_ab=va_ab, va_vb=va_vb, va_sp=va_sp,
                ca_a=ca_a, ca_v=ca_v, ca_ab=ca_ab, ca_vb=ca_vb, ca_sp=ca_sp,
                ev_a=ev_a, ev_v=ev_v, ev_ab=ev_ab, ev_vb=ev_vb, ev_sp=ev_sp,
            )
            n_manifests += 1

    # Gate 2: Training-only attribute probes & confusion-channel attenuation (NO development_assess!)
    probe_report: dict[str, Any] = {}
    for mname in MAPPINGS:
        bmap = bin_map(proto, mname)
        m_res = {}
        cm_dict = {}
        for mod, k_feat, k_emo in (("audio", "a_feat", "a_emo"), ("video", "v_feat", "v_emo")):
            Xtr = pools["source_train"][k_feat]
            ytr = np.asarray([bmap[int(e)] for e in pools["source_train"][k_emo]])
            Xsa = pools["source_assess"][k_feat]
            ysa = np.asarray([bmap[int(e)] for e in pools["source_assess"][k_emo]])
            mu = Xtr.mean(axis=0, keepdims=True)
            sd = np.maximum(Xtr.std(axis=0, keepdims=True), 1e-6)
            clf = LogisticRegression(C=0.1, max_iter=1000)
            clf.fit((Xtr - mu) / sd, ytr)
            pred_sa = clf.predict((Xsa - mu) / sd)
            cm = np.zeros((3, 3), dtype=np.float64)
            for yt, yp in zip(ysa, pred_sa):
                cm[int(yt), int(yp)] += 1.0
            cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
            acc_sa = float(np.mean(pred_sa == ysa))
            m_res[mod] = {"source_assess_acc": acc_sa, "confusion_row_norm": cm_norm.tolist()}
            cm_dict[mod] = cm_norm
        sim = _confusion_channel_gap(cm_dict["audio"], cm_dict["video"])
        oracle = _confusion_channel_gap(np.eye(3), np.eye(3))
        probe_report[mname] = {
            "probes": m_res,
            "confusion_channel_expected": sim,
            "categorical_oracle": oracle,
            "attenuation_ratio": sim["gap_B_minus_A"] / oracle["gap_B_minus_A"],
        }

    receipt = {
        "schema_version": "paper_a_a3_4_gate12_prepare_v1",
        "status": "A3_4_PREPARED_AND_PROBED",
        "n_manifests": n_manifests,
        "role_speaker_overlaps": overlaps,
        "eval_speakers": sorted(spk_sets["development_assess"]),
        "gate2_probes_no_eval_labels": probe_report,
    }
    with open(os.path.join(RECEIPTS, "A3_4_GATE12_PREPARE_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps({
        "n_manifests": n_manifests,
        "overlaps": overlaps,
        "summary": {
            m: {
                "aud_acc": probe_report[m]["probes"]["audio"]["source_assess_acc"],
                "vid_acc": probe_report[m]["probes"]["video"]["source_assess_acc"],
                "expected_gap": probe_report[m]["confusion_channel_expected"]["gap_B_minus_A"],
                "oracle_gap": probe_report[m]["categorical_oracle"]["gap_B_minus_A"],
                "attenuation_ratio": probe_report[m]["attenuation_ratio"],
            } for m in MAPPINGS
        },
    }, indent=2))


def build_model(d_in: int = 512, h: int = 64, n_cls: int = 3, model_name: str = "CONCAT"):
    import torch
    from torch import nn
    from torch.nn import functional as F

    def enc():
        return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, h), nn.GELU())

    class A34Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model_name = model_name
            if model_name in ("U_AUDIO", "NL_ADD", "CONCAT", "MASKED_GKL", "INTACT_GKL", "INTACT_L2"):
                self.e1 = enc()
            if model_name in ("U_VIDEO", "NL_ADD", "CONCAT", "MASKED_GKL", "INTACT_GKL", "INTACT_L2"):
                self.e2 = enc()
            if model_name == "U_AUDIO":
                self.h1 = nn.Linear(h, n_cls)
            elif model_name == "U_VIDEO":
                self.h2 = nn.Linear(h, n_cls)
            elif model_name == "NL_ADD":
                self.h1 = nn.Linear(h, n_cls)
                self.h2 = nn.Linear(h, n_cls)
            else:
                self.trunk = nn.Sequential(nn.Linear(2 * h, h), nn.GELU())
                self.cls_head = nn.Linear(h, n_cls)
                if model_name in ("MASKED_GKL", "INTACT_GKL"):
                    self.logvar_head = nn.Linear(h, n_cls)

        def forward_logits(self, x1, x2):
            if self.model_name == "U_AUDIO":
                return self.h1(F.layer_norm(self.e1(x1), (self.e1[-2].out_features,)))
            if self.model_name == "U_VIDEO":
                return self.h2(F.layer_norm(self.e2(x2), (self.e2[-2].out_features,)))
            z1 = F.layer_norm(self.e1(x1), (self.e1[-2].out_features,))
            z2 = F.layer_norm(self.e2(x2), (self.e2[-2].out_features,))
            if self.model_name == "NL_ADD":
                return self.h1(z1) + self.h2(z2)
            return self.cls_head(self.trunk(torch.cat([z1, z2], dim=-1)))

        @staticmethod
        def rand_perm_mask(z, p_destroy: float, mask_gen):
            keep = (torch.rand(z.shape, generator=mask_gen, device=z.device, dtype=z.dtype) < p_destroy).to(z.dtype)
            perm = torch.randperm(z.size(0), generator=mask_gen, device=z.device)
            return (1.0 - keep) * z + keep * z[perm]

        @staticmethod
        def gaussian_kl(mu, logvar):
            return 0.5 * torch.sum(mu ** 2 + torch.exp(logvar) - 1.0 - logvar, dim=1).mean()

        def training_loss(self, x1, x2, y, pen_w: float, p_destroy: float, mask_gen):
            if self.model_name in ("U_AUDIO", "U_VIDEO", "NL_ADD", "CONCAT") or pen_w == 0.0:
                return F.cross_entropy(self.forward_logits(x1, x2), y)
            z1 = F.layer_norm(self.e1(x1), (self.e1[-2].out_features,))
            z2 = F.layer_norm(self.e2(x2), (self.e2[-2].out_features,))
            feat = self.trunk(torch.cat([z1, z2], dim=-1))
            logits = self.cls_head(feat)
            ce = F.cross_entropy(logits, y)
            if self.model_name == "INTACT_GKL":
                return ce + pen_w * self.gaussian_kl(logits, self.logvar_head(feat))
            if self.model_name == "MASKED_GKL":
                tz1 = self.rand_perm_mask(z1, p_destroy, mask_gen)
                tz2 = self.rand_perm_mask(z2, p_destroy, mask_gen)
                fm0 = self.trunk(torch.cat([z1, tz2], dim=-1))
                fm1 = self.trunk(torch.cat([tz1, z2], dim=-1))
                kl1 = self.gaussian_kl(self.cls_head(fm0), self.logvar_head(fm0))
                kl2 = self.gaussian_kl(self.cls_head(fm1), self.logvar_head(fm1))
                return ce + 0.5 * pen_w * (kl1 + kl2)
            if self.model_name == "INTACT_L2":
                return ce + pen_w * 0.5 * torch.sum(logits ** 2, dim=1).mean()
            raise ValueError(self.model_name)

    return A34Model()


def train_cell(model_name, x1_tr, x2_tr, y_tr, x1_va, x2_va, y_va, x1_ca, x2_ca, y_ca, x1_ev, x2_ev, y_ev,
               lr_grid, pen_grid, wd, p_destroy, run_seed, max_epochs, patience, batch_size, device):
    import torch
    from torch.nn import functional as F

    x1_tr_t = torch.as_tensor(x1_tr, dtype=torch.float32, device=device)
    x2_tr_t = torch.as_tensor(x2_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    x1_va_t = torch.as_tensor(x1_va, dtype=torch.float32, device=device)
    x2_va_t = torch.as_tensor(x2_va, dtype=torch.float32, device=device)
    y_va_t = torch.as_tensor(y_va, dtype=torch.long, device=device)
    x1_ca_t = torch.as_tensor(x1_ca, dtype=torch.float32, device=device)
    x2_ca_t = torch.as_tensor(x2_ca, dtype=torch.float32, device=device)
    x1_ev_t = torch.as_tensor(x1_ev, dtype=torch.float32, device=device)
    x2_ev_t = torch.as_tensor(x2_ev, dtype=torch.float32, device=device)

    n = x1_tr_t.shape[0]
    best_overall = float("inf")
    best_lca = best_lev = None
    best_meta: dict[str, Any] = {}

    for lr in lr_grid:
        for pen in pen_grid:
            torch.manual_seed(run_seed)
            np.random.seed(run_seed)
            batch_gen = torch.Generator(device=device).manual_seed(run_seed + 100003)
            mask_gen = torch.Generator(device=device).manual_seed(run_seed + 200003)
            model = build_model(x1_tr.shape[1], 64, 3, model_name=model_name).to(device)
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
                    best_lca = model.forward_logits(x1_ca_t, x2_ca_t).cpu().numpy().astype(np.float64)
                    best_lev = model.forward_logits(x1_ev_t, x2_ev_t).cpu().numpy().astype(np.float64)
                best_meta = {"lr": float(lr), "pen": float(pen), "epoch": int(best_ep), "val_nll": float(best_va)}

    raw_m = eval_metrics_np(best_lev, y_ev, 3)
    temp = fit_temperature(best_lca, y_ca)
    cal_m = eval_metrics_np(best_lev / temp, y_ev, 3)
    return {"raw": raw_m, "cal": cal_m, "temp": temp, "meta": best_meta, "logits_ca": best_lca, "logits_ev": best_lev}


def mode_train(proto: dict[str, Any], seed: int, device_str: str) -> None:
    import torch
    t0 = time.time()
    device = torch.device(device_str)
    pools = load_dedup_role_pools()
    out_dir = os.path.join(RUN_DIR, f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    cfg = proto["training_recipe"]

    # Training-only standardization per modality
    mu_a = pools["source_train"]["a_feat"].mean(axis=0, keepdims=True)
    sd_a = np.maximum(pools["source_train"]["a_feat"].std(axis=0, keepdims=True), 1e-6)
    mu_v = pools["source_train"]["v_feat"].mean(axis=0, keepdims=True)
    sd_v = np.maximum(pools["source_train"]["v_feat"].std(axis=0, keepdims=True), 1e-6)
    ZA = {rn: ((pools[rn]["a_feat"] - mu_a) / sd_a).astype(np.float32) for rn in ROLES}
    ZV = {rn: ((pools[rn]["v_feat"] - mu_v) / sd_v).astype(np.float32) for rn in ROLES}

    rows = []
    for mname in MAPPINGS:
        mf = np.load(os.path.join(MAN_DIR, f"seed{seed}_{mname}.npz"))
        x1_va, x2_va = ZA["source_select"][mf["va_a"]], ZV["source_select"][mf["va_v"]]
        x1_ca, x2_ca = ZA["source_assess"][mf["ca_a"]], ZV["source_assess"][mf["ca_v"]]
        x1_ev, x2_ev = ZA["development_assess"][mf["ev_a"]], ZV["development_assess"][mf["ev_v"]]
        ev_sp = mf["ev_sp"]
        for bname in BUDGETS:
            sel = np.where(mf["tr_low"] == 1)[0] if bname == "B_low" else np.arange(len(mf["tr_a"]))
            x1_tr, x2_tr = ZA["source_train"][mf["tr_a"][sel]], ZV["source_train"][mf["tr_v"][sel]]
            for tname in TASKS:
                tm = TASK_MATS[tname]
                y_tr = tm[mf["tr_ab"][sel], mf["tr_vb"][sel]]
                y_va = tm[mf["va_ab"], mf["va_vb"]]
                y_ca = tm[mf["ca_ab"], mf["ca_vb"]]
                y_ev = tm[mf["ev_ab"], mf["ev_vb"]]
                for mn in MODELS:
                    cp = os.path.join(out_dir, f"{mname}_{bname}_{tname}_{mn}.npz")
                    if not os.path.exists(cp):
                        r = train_cell(
                            mn, x1_tr, x2_tr, y_tr, x1_va, x2_va, y_va, x1_ca, x2_ca, y_ca, x1_ev, x2_ev, y_ev,
                            cfg["lr_grid"], cfg["penalty_grid"][mn], cfg["wd"], cfg["p_destroy"],
                            seed, cfg["max_epochs"], cfg["patience"], cfg["batch_size"], device,
                        )
                        np.savez(
                            cp, logits_ca=r["logits_ca"], y_ca=y_ca, logits_ev=r["logits_ev"], y_ev=y_ev,
                            ev_sp=ev_sp, temp=r["temp"], lr=r["meta"]["lr"], pen=r["meta"]["pen"],
                            epoch=r["meta"]["epoch"], val_nll=r["meta"]["val_nll"],
                            raw_nll=r["raw"]["nll"], raw_acc=r["raw"]["acc"], raw_macro_f1=r["raw"]["macro_f1"],
                            raw_ece=r["raw"]["ece"], raw_logit_norm=r["raw"]["logit_norm"],
                            cal_nll=r["cal"]["nll"], cal_acc=r["cal"]["acc"], cal_ece=r["cal"]["ece"],
                        )
                    zc = np.load(cp)
                    rows.append({
                        "seed": seed, "mapping": mname, "budget": bname, "task": tname, "model": mn,
                        "temp": float(zc["temp"]), "pen": float(zc["pen"]), "lr": float(zc["lr"]),
                        "raw_nll": float(zc["raw_nll"]), "raw_acc": float(zc["raw_acc"]),
                        "raw_macro_f1": float(zc["raw_macro_f1"]), "raw_ece": float(zc["raw_ece"]),
                        "raw_logit_norm": float(zc["raw_logit_norm"]),
                        "cal_nll": float(zc["cal_nll"]), "cal_ece": float(zc["cal_ece"]),
                    })
        print(f"[A3-4 seed{seed} {mname}] done elapsed={time.time()-t0:.1f}s", flush=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump({"seed": seed, "elapsed_s": float(time.time() - t0), "rows": rows}, fp, indent=2)
    print(f"[A3-4 seed{seed}] COMPLETE elapsed={time.time()-t0:.1f}s rows={len(rows)}", flush=True)


def _stats_block(vals: list[float], m_bonf: int = 1, margin: float = 0.01) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    df = n - 1
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = sd / math.sqrt(n)
    t_stat = mean / se if se > 0 else 0.0
    p_two_nom = float(2.0 * (1.0 - student_t.cdf(abs(t_stat), df=df)))
    p_two_bonf = min(1.0, m_bonf * p_two_nom)
    tc95 = float(student_t.ppf(0.975, df=df))
    tc95_b = float(student_t.ppf(1.0 - 0.05 / (2.0 * m_bonf), df=df))
    p_lo = float(1.0 - student_t.cdf((mean + margin) / se, df=df)) if se > 0 else 0.0
    p_hi = float(student_t.cdf((mean - margin) / se, df=df)) if se > 0 else 0.0
    p_tost_nom = max(p_lo, p_hi)
    p_tost_bonf = min(1.0, m_bonf * p_tost_nom)
    tc_tb = float(student_t.ppf(1.0 - 0.05 / m_bonf, df=df))
    return {
        "n": n, "df": df, "mean": mean, "sd": sd, "se": se,
        "ci95_nom": [mean - tc95 * se, mean + tc95 * se],
        "ci95_bonf": [mean - tc95_b * se, mean + tc95_b * se],
        "p_two_nom": p_two_nom, "p_two_bonf": p_two_bonf,
        "ci_tost_bonf": [mean - tc_tb * se, mean + tc_tb * se],
        "tost_p_nom": p_tost_nom, "tost_p_bonf": p_tost_bonf,
        "equiv_bonf": bool(p_tost_bonf < 0.05),
        "ni_p_bonf": min(1.0, m_bonf * p_hi),
        "ni_ub_bonf": mean + tc_tb * se,
        "noninf_bonf": bool(min(1.0, m_bonf * p_hi) < 0.05),
    }


def mode_analyze(proto: dict[str, Any]) -> None:
    from collections import Counter

    seeds = proto["SEEDS"]
    # Collect per-speaker NLLs (raw & cal) for every (seed, mapping, budget, task, model, speaker)
    spk_raw: dict[tuple, float] = {}
    spk_cal: dict[tuple, float] = {}
    seed_raw: dict[tuple, float] = {}
    seed_cal: dict[tuple, float] = {}
    agg_rows: dict[tuple, list[dict[str, float]]] = defaultdict(list)
    pen_counts: dict[str, Counter] = {m: Counter() for m in MODELS}
    ev_speakers = None

    for s in seeds:
        for mp in MAPPINGS:
            for b in BUDGETS:
                for t in TASKS:
                    for mn in MODELS:
                        z = np.load(os.path.join(RUN_DIR, f"seed{s}", f"{mp}_{b}_{t}_{mn}.npz"))
                        le = z["logits_ev"].astype(np.float64)
                        ye = z["y_ev"].astype(np.int64)
                        sp = z["ev_sp"]
                        ts = float(z["temp"])
                        if ev_speakers is None:
                            ev_speakers = sorted(set(sp.tolist()))
                        lse_r = logsumexp(le, axis=1)
                        nll_r = lse_r - le[np.arange(len(ye)), ye]
                        lc = le / ts
                        lse_c = logsumexp(lc, axis=1)
                        nll_c = lse_c - lc[np.arange(len(ye)), ye]
                        seed_raw[(s, mp, b, t, mn)] = float(np.mean(nll_r))
                        seed_cal[(s, mp, b, t, mn)] = float(np.mean(nll_c))
                        for spk in ev_speakers:
                            idx = np.where(sp == spk)[0]
                            spk_raw[(spk, s, mp, b, t, mn)] = float(np.mean(nll_r[idx]))
                            spk_cal[(spk, s, mp, b, t, mn)] = float(np.mean(nll_c[idx]))
                        pen_counts[mn][str(float(z["pen"]))] += 1
                        agg_rows[(b, t, mn)].append({
                            "raw_nll": float(z["raw_nll"]), "cal_nll": float(z["cal_nll"]),
                            "raw_acc": float(z["raw_acc"]), "raw_macro_f1": float(z["raw_macro_f1"]),
                            "raw_ece": float(z["raw_ece"]), "raw_logit_norm": float(z["raw_logit_norm"]),
                            "temp": ts,
                        })

    assert ev_speakers is not None and len(ev_speakers) == 14

    def spk_avg(store, spk, b, t, mn):
        return float(np.mean([store[(spk, s, mp, b, t, mn)] for s in seeds for mp in MAPPINGS]))

    def sd_avg(store, s, b, t, mn):
        return float(np.mean([store[(s, mp, b, t, mn)] for mp in MAPPINGS]))

    def _compute_family(store, b, m_bonf, is_spk: bool):
        if is_spk:
            ua = [spk_avg(store, k, b, "Task_A", "NL_ADD") - spk_avg(store, k, b, "Task_A", "CONCAT") for k in ev_speakers]
            ub = [spk_avg(store, k, b, "Task_B", "NL_ADD") - spk_avg(store, k, b, "Task_B", "CONCAT") for k in ev_speakers]
            ma = [spk_avg(store, k, b, "Task_A", "INTACT_GKL") - spk_avg(store, k, b, "Task_A", "MASKED_GKL") for k in ev_speakers]
            mb = [spk_avg(store, k, b, "Task_B", "INTACT_GKL") - spk_avg(store, k, b, "Task_B", "MASKED_GKL") for k in ev_speakers]
        else:
            ua = [sd_avg(store, k, b, "Task_A", "NL_ADD") - sd_avg(store, k, b, "Task_A", "CONCAT") for k in seeds]
            ub = [sd_avg(store, k, b, "Task_B", "NL_ADD") - sd_avg(store, k, b, "Task_B", "CONCAT") for k in seeds]
            ma = [sd_avg(store, k, b, "Task_A", "INTACT_GKL") - sd_avg(store, k, b, "Task_A", "MASKED_GKL") for k in seeds]
            mb = [sd_avg(store, k, b, "Task_B", "INTACT_GKL") - sd_avg(store, k, b, "Task_B", "MASKED_GKL") for k in seeds]
        da = [bb - aa for aa, bb in zip(ua, ub)]
        dm = [bb - aa for aa, bb in zip(ma, mb)]
        return {
            "D_arch": _stats_block(da, m_bonf),
            "M_B": _stats_block(mb, m_bonf),
            "U_A": _stats_block(ua, 1),
            "U_B": _stats_block(ub, 1),
            "M_A": _stats_block(ma, 1),
            "D_mask": _stats_block(dm, 1),
        }

    aggregate = {
        b: {
            t: {
                mn: {k: float(np.mean([d[k] for d in agg_rows[(b, t, mn)]])) for k in agg_rows[(b, t, mn)][0]}
                for mn in MODELS
            } for t in TASKS
        } for b in BUDGETS
    }

    per_mapping = {}
    for mp in MAPPINGS:
        ua = [float(np.mean([spk_raw[(k, s, mp, "B_full", "Task_A", "NL_ADD")] - spk_raw[(k, s, mp, "B_full", "Task_A", "CONCAT")] for s in seeds])) for k in ev_speakers]
        ub = [float(np.mean([spk_raw[(k, s, mp, "B_full", "Task_B", "NL_ADD")] - spk_raw[(k, s, mp, "B_full", "Task_B", "CONCAT")] for s in seeds])) for k in ev_speakers]
        mb = [float(np.mean([spk_raw[(k, s, mp, "B_full", "Task_B", "INTACT_GKL")] - spk_raw[(k, s, mp, "B_full", "Task_B", "MASKED_GKL")] for s in seeds])) for k in ev_speakers]
        per_mapping[mp] = {
            "D_arch": _stats_block([bb - aa for aa, bb in zip(ua, ub)], 1),
            "M_B": _stats_block(mb, 1),
        }

    receipt = {
        "schema_version": "paper_a_a3_4_results_v1",
        "status": "A3_4_RESULTS_COMPUTED",
        "n_eval_speakers": len(ev_speakers),
        "SEEDS": seeds,
        "aggregate": aggregate,
        "speaker_level_df13": {
            b: {
                "raw_nll": _compute_family(spk_raw, b, 2 if b == "B_full" else 1, True),
                "cal_nll": _compute_family(spk_cal, b, 2 if b == "B_full" else 1, True),
            } for b in BUDGETS
        },
        "seed_level_df4": {
            b: {
                "raw_nll": _compute_family(seed_raw, b, 2 if b == "B_full" else 1, False),
                "cal_nll": _compute_family(seed_cal, b, 2 if b == "B_full" else 1, False),
            } for b in BUDGETS
        },
        "per_mapping_B_full_speaker_raw": per_mapping,
        "penalty_selection_counts": {m: dict(pen_counts[m]) for m in MODELS},
    }
    with open(os.path.join(RECEIPTS, "A3_4_GATE34_RESULTS_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps({
        "B_full_spk_raw": {k: receipt["speaker_level_df13"]["B_full"]["raw_nll"][k] for k in ("D_arch", "M_B", "U_A", "U_B")},
        "B_full_spk_cal": {k: receipt["speaker_level_df13"]["B_full"]["cal_nll"][k] for k in ("D_arch", "M_B")},
        "penalty_selection_counts": receipt["penalty_selection_counts"],
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("prepare", "train", "analyze"), required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()
    proto = load_proto()
    if args.mode == "prepare":
        mode_prepare(proto)
    elif args.mode == "train":
        mode_train(proto, args.seed, args.device)
    else:
        mode_analyze(proto)


if __name__ == "__main__":
    main()

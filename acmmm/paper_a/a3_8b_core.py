"""A3-8B core: cached-CREMA-D loading, matched models, losses, probabilities, metrics."""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE = os.path.join(DATA, "paper_a-a3_8b")
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
ARMS = ["ADD2", "ADD7", "ADD7_BIN", "FUSE2", "FUSE7"]
LR_GRID = [1e-3, 3e-3]
SEEDS = [42, 1027, 3407, 67, 666]
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE = 20
WD = 1e-4
NLL_EPS = 1e-12


class Encoder(nn.Module):
    def __init__(self, d_in=512, h=64):
        super().__init__()
        self.lin1 = nn.Linear(d_in, h)
        self.lin2 = nn.Linear(h, h)

    def forward(self, x):
        h = F.gelu(self.lin1(x))
        h = F.gelu(self.lin2(h))
        return F.layer_norm(h, (h.shape[-1],))


class ArmModel(nn.Module):
    def __init__(self, arm: str, d_in=512, h=64):
        super().__init__()
        self.arm = arm
        # encoders created first in identical order across arms for init parity
        self.e_v = Encoder(d_in, h)
        self.e_a = Encoder(d_in, h)
        if arm in ("ADD2", "ADD7", "ADD7_BIN"):
            K = 2 if arm == "ADD2" else 7
            self.q_v = nn.Linear(h, K)
            self.q_a = nn.Linear(h, K)
        elif arm in ("FUSE2", "FUSE7"):
            K = 2 if arm == "FUSE2" else 7
            self.trunk = nn.Linear(2 * h, h)
            self.head = nn.Linear(h, K)
        else:
            raise ValueError(arm)

    def forward(self, x_v, x_a):
        z_v = self.e_v(x_v); z_a = self.e_a(x_a)
        if self.arm in ("ADD2", "ADD7", "ADD7_BIN"):
            return self.q_v(z_v) + self.q_a(z_a)
        return self.head(F.gelu(self.trunk(torch.cat([z_v, z_a], dim=-1))))


def binary_logit(arm: str, logits: torch.Tensor) -> torch.Tensor:
    if arm in ("ADD2", "FUSE2"):
        return logits[:, 1] - logits[:, 0]
    # ADD7, ADD7_BIN, FUSE7
    return logits[:, 6] - torch.logsumexp(logits[:, :6], dim=1)


def binary_probability(arm: str, logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(binary_logit(arm, logits))


def loss_for_arm(arm: str, logits: torch.Tensor, y7: torch.Tensor, y_bin: torch.Tensor) -> torch.Tensor:
    if arm in ("ADD2", "FUSE2"):
        return F.cross_entropy(logits, y_bin.long())
    if arm in ("ADD7", "FUSE7"):
        return F.cross_entropy(logits, y7.long())
    if arm == "ADD7_BIN":
        s = binary_logit(arm, logits)
        return F.binary_cross_entropy_with_logits(s, y_bin.float())
    raise ValueError(arm)


def load_cremad_data():
    """Load cached CREMA-D roles, standardize with source_train stats, return dict."""
    man = json.load(open(os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")))
    rows = man["rows"]
    role_rows = {rr: sorted([r for r in rows if r["role"] == rr], key=lambda x: int(x["row_index_in_role"])) for rr in ROLES}
    # clip -> clip information from video entries
    clip_info = {}
    for r in rows:
        clip_info[str(r["video_clip_id"])] = {
            "speaker": str(r["video_speaker_id"]), "emotion": int(r["original_emotion"]), "role": r["role"]}
    raw = {}
    for rr in ROLES:
        a = np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/audio/{rr}_features.npy")).astype(np.float32)
        v = np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/video/{rr}_features.npy")).astype(np.float32)
        rr_rows = role_rows[rr]
        assert len(rr_rows) == a.shape[0] == v.shape[0]
        raw[rr] = {
            "audio": a, "video": v,
            "y7": np.asarray([int(r["label"]) for r in rr_rows], dtype=np.int64),
            "y_bin": np.asarray([1 if int(r["label"]) == 6 else 0 for r in rr_rows], dtype=np.int64),
            "video_speaker": np.asarray([str(r["video_speaker_id"]) for r in rr_rows]),
            "audio_speaker": np.asarray([str(r["audio_speaker_id"]) for r in rr_rows]),
            "donor_clip": np.asarray([str(r["audio_source_clip_id"]) for r in rr_rows]),
            "video_clip": np.asarray([str(r["video_clip_id"]) for r in rr_rows]),
            "original_emotion": np.asarray([int(r["original_emotion"]) for r in rr_rows], dtype=np.int64),
            "donor_emotion": np.asarray([clip_info[str(r["audio_source_clip_id"])]["emotion"] for r in rr_rows], dtype=np.int64),
            "is_ironic": np.asarray([bool(r["is_ironic"]) for r in rr_rows], dtype=bool),
            "row_index": np.asarray([int(r["row_index_in_role"]) for r in rr_rows], dtype=np.int64),
        }
    # source_train-fit standardization only
    mu_a = raw["source_train"]["audio"].mean(axis=0, keepdims=True)
    sd_a = np.maximum(raw["source_train"]["audio"].std(axis=0, keepdims=True), 1e-6)
    mu_v = raw["source_train"]["video"].mean(axis=0, keepdims=True)
    sd_v = np.maximum(raw["source_train"]["video"].std(axis=0, keepdims=True), 1e-6)
    data = {"standardization": {"mu_audio": mu_a.ravel(), "sd_audio": sd_a.ravel(),
                                "mu_video": mu_v.ravel(), "sd_video": sd_v.ravel()}}
    for rr in ROLES:
        d = raw[rr]
        data[rr] = {
            **{k: v for k, v in d.items() if k not in ("audio", "video")},
            "audio": ((d["audio"] - mu_a) / sd_a).astype(np.float32),
            "video": ((d["video"] - mu_v) / sd_v).astype(np.float32),
        }
        # support cell id and neutral-base flag
        cell = np.asarray([f"{int(i)}_{int(j)}" for i, j in zip(d["original_emotion"], d["donor_emotion"])])
        data[rr]["cell"] = cell
        data[rr]["neutral_base_cell"] = np.asarray([(int(i) == 0 and int(j) != 0) for i, j in zip(d["original_emotion"], d["donor_emotion"])])
    return data


def binary_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    pc = np.clip(p, NLL_EPS, 1.0 - NLL_EPS)
    nll = float(np.mean(-(y * np.log(pc) + (1 - y) * np.log(1 - pc))))
    pred = (p >= 0.5).astype(np.int64)
    acc = float(np.mean(pred == y))
    pos = y == 1; neg = y == 0
    tpr = float(np.mean(pred[pos] == 1)) if np.any(pos) else float("nan")
    tnr = float(np.mean(pred[neg] == 0)) if np.any(neg) else float("nan")
    bal_acc = float(0.5 * (tpr + tnr)) if not (math.isnan(tpr) or math.isnan(tnr)) else float("nan")
    f1s = []
    for k in (0, 1):
        tp = float(np.sum((pred == k) & (y == k)))
        fp = float(np.sum((pred == k) & (y != k)))
        fn = float(np.sum((pred != k) & (y == k)))
        den = 2 * tp + fp + fn
        f1s.append(2 * tp / den if den > 0 else 0.0)
    macro_f1 = float(np.mean(f1s))
    if np.any(pos) and np.any(neg):
        ranks = rankdata(p, method="average")
        n1 = int(np.sum(pos)); n0 = int(np.sum(neg))
        auroc = float((np.sum(ranks[pos]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))
    else:
        auroc = float("nan")
    brier = float(np.mean((p - y) ** 2))
    # ECE 10 equal-width bins
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        if b0 == 0.0:
            m = (p >= b0) & (p <= b1)
        else:
            m = (p > b0) & (p <= b1)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return {"raw_nll": nll, "acc": acc, "balanced_acc": bal_acc, "macro_f1": macro_f1,
            "auroc": auroc, "brier": brier, "ece": ece,
            "tpr": tpr, "tnr": tnr, "n": int(len(y)),
            "clipped_count": int(np.sum((p < NLL_EPS) | (p > 1 - NLL_EPS)))}


def hard_collapse_metrics(y: np.ndarray, pred_hard: np.ndarray) -> dict:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    pred = np.asarray(pred_hard, dtype=np.int64).reshape(-1)
    acc = float(np.mean(pred == y))
    pos = y == 1; neg = y == 0
    tpr = float(np.mean(pred[pos] == 1)) if np.any(pos) else float("nan")
    tnr = float(np.mean(pred[neg] == 0)) if np.any(neg) else float("nan")
    bal_acc = float(0.5 * (tpr + tnr)) if not (math.isnan(tpr) or math.isnan(tnr)) else float("nan")
    f1s = []
    for k in (0, 1):
        tp = float(np.sum((pred == k) & (y == k)))
        fp = float(np.sum((pred == k) & (y != k)))
        fn = float(np.sum((pred != k) & (y == k)))
        den = 2 * tp + fp + fn
        f1s.append(2 * tp / den if den > 0 else 0.0)
    return {"acc": acc, "balanced_acc": bal_acc, "macro_f1": float(np.mean(f1s)), "n": int(len(y)),
            "note": "hard argmax decisions only; no NLL/AUROC computed"}


def fit_temperature_binary(s_cal: np.ndarray, y_cal: np.ndarray) -> dict:
    s = np.asarray(s_cal, dtype=np.float64); y = np.asarray(y_cal, dtype=np.float64)
    def obj(log_t):
        T = math.exp(float(log_t))
        z = s / T
        # binary NLL stable: log(1+exp(z)) - y*z
        nll = np.mean(np.logaddexp(0.0, z) - y * z)
        return float(nll)
    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded", options={"xatol": 1e-10})
    return {"T": float(math.exp(float(res.x))), "logT": float(res.x),
            "success": bool(res.success), "cal_nll_at_T": obj(res.x),
            "cal_nll_T1": obj(0.0)}


def prob_from_logit(s: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = np.asarray(s, dtype=np.float64) / float(T)
    return 1.0 / (1.0 + np.exp(-z))

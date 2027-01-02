#!/usr/bin/env python3
"""PB-NEURO-3A frozen constants, selective-correction features, model, and helpers."""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_PB = _HERE.parent
_REPO = _HERE.parents[2]
_1A = _PB / "pbneuro1a"
_1B = _PB / "pbneuro1b"
_2B = _PB / "pbneuro2b"
_2C = _PB / "pbneuro2c"
_CMJ0A = _PB / "cmj0a"
_CMJ0B = _PB / "cmj0b"
for _p in (str(_1A), str(_1B), str(_2B), str(_2C), str(_CMJ0A), str(_CMJ0B)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pbneuro1a_common as A1  # noqa: E402
import pbneuro1b_common as B1  # noqa: E402
import pbneuro2b_common as P2B  # noqa: E402
import pbneuro2c_common as P2C  # noqa: E402

PRIVATE_BASE = A1.PRIVATE_BASE
PRIVATE_OUT = PRIVATE_BASE / "pbneuro3a"
TWOC_PRIVATE = P2C.PRIVATE_OUT
TWOC_PUBLIC = P2C.PUBLIC_OUT
PUBLIC_OUT = _HERE

CHECKPOINT_SEEDS = P2C.CHECKPOINT_SEEDS  # (2027, 2028, 2029)
PROBE_SEEDS = P2C.PROBE_SEEDS            # (42, 1027, 3407, 67, 666)
MODALITIES = P2C.MODALITIES
STAGE_CODES = P2C.STAGE_CODES
EXPERT_FAMILIES = ("GRU", "TCN")
CANDIDATES = ("A", "C")
NUM_FOLDS = 3

# Exact padded selective-correction feature dims
# Fused: pB(5)+pJ(5)+pC(5)+pH(5) + mar(4)+ent(4)+conf(4) + tv_pairs(6)+arg_pairs(6)
#        + ohB(5)+ohJ(5) + causal_prev(7) = 61
SEL_FUSED_DIM = 61
# Multimodal extra: exact 2C dis_conf slice [56:77] = 21 dims
SEL_MM_DIM = 21
SEL_TOTAL_DIM = SEL_FUSED_DIM + SEL_MM_DIM  # 82
SEL_H1 = 64
SEL_H2 = 32
SEL_PARAM_COUNT = (
    (SEL_TOTAL_DIM * SEL_H1 + SEL_H1)
    + (SEL_H1 * SEL_H2 + SEL_H2)
    + (SEL_H2 * 3 + 3)
)  # 7491

SEL_TRAIN_CFG = {
    "optimizer": "AdamW",
    "lr": 1e-3,
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "weight_decay": 1e-4,
    "batch_size": 256,
    "max_epochs": 25,
    "loss": "cross_entropy_3class",
    "amp_tf32": False,
}

# Predeclared lambda and threshold grids (validation-only selection)
PRIMARY_LAMBDA = 1.0
SENSITIVITY_LAMBDAS = (1.5, 2.0)
ALL_LAMBDAS = (PRIMARY_LAMBDA,) + SENSITIVITY_LAMBDAS
# -2.01 guarantees always-switch even when lambda=2.0 (s >= -2.0 > -2.01); 1.01 guarantees never-switch (s <= 1.0 < 1.01)
SCORE_THRESHOLDS = (-2.01, -1.0, -0.75, -0.5, -0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.01)
CONF_THRESHOLDS = (-1.01, -0.5, -0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.01)

# Arms
ARMS = (
    "H", "C", "B", "A",
    "CONF_A", "SEL_F_A", "SEL_M_A", "SEL_M_A_l15", "SEL_M_A_l20",
    "CONF_C", "SEL_F_C", "SEL_M_C", "SEL_M_C_l15", "SEL_M_C_l20",
)

PRIMARY_CONTRAST = ("SEL_M_A", "B")
KEY_CONTRASTS = (
    ("SEL_M_A", "A"),
    ("SEL_M_A", "SEL_F_A"),
    ("SEL_M_C", "B"),
    ("SEL_M_A", "SEL_M_C"),
)
SECONDARY_CONTRASTS = (
    ("SEL_M_A", "CONF_A"),
    ("SEL_M_C", "CONF_C"),
    ("SEL_M_C", "SEL_F_C"),
    ("SEL_F_A", "B"),
    ("SEL_F_C", "B"),
    ("A", "B"),
    ("C", "B"),
    ("SEL_M_A", "H"),
    ("SEL_M_A_l15", "B"),
    ("SEL_M_A_l20", "B"),
    ("SEL_M_C_l15", "B"),
    ("SEL_M_C_l20", "B"),
)
ALL_CONTRASTS = (PRIMARY_CONTRAST,) + KEY_CONTRASTS + SECONDARY_CONTRASTS

BOOTSTRAP_SEED = A1.BOOTSTRAP_SEED
BOOTSTRAP_REPS = A1.BOOTSTRAP_REPS
MAIN_METRICS = B1.MAIN_METRICS


def utcnow() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for ch in iter(lambda: fp.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_protocol_3a(proto_path: Path | None = None) -> dict:
    pp = Path(proto_path) if proto_path is not None else (PUBLIC_OUT / "PB_NEURO3A_PROTOCOL_FROZEN.json")
    proto = json.loads(pp.read_text())
    if proto.get("schema") != "pbneuro3a-protocol-frozen-v1":
        raise RuntimeError("unexpected 3A protocol schema")
    if proto.get("status") != "FROZEN_BEFORE_TRAINING_SELECTION_SCORING":
        raise RuntimeError("3A protocol not frozen before execution")
    for rel, exp in proto.get("code_hashes", {}).items():
        p = _REPO / rel
        if not p.is_file() or sha256_file(p) != exp:
            raise RuntimeError(f"frozen 3A code hash mismatch: {rel}")
    return proto


class SelectiveCorrectorMLP(nn.Module):
    """Matched-capacity compact 3-class MLP predicting [q-, q0, q+] on disagreement epochs."""

    def __init__(self, in_dim: int = SEL_TOTAL_DIM, h1: int = SEL_H1, h2: int = SEL_H2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1, bias=True)
        self.fc2 = nn.Linear(h1, h2, bias=True)
        self.out = nn.Linear(h2, 3, bias=True)

    def forward(self, x):
        return self.out(F.relu(self.fc2(F.relu(self.fc1(x)))))


def disagreement_labels(pJ: np.ndarray, pB: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (disagree_mask, cls3) where cls3 is 0 (-: B ok, J err), 1 (0: both err), 2 (+: J ok, B err)."""
    prJ = np.argmax(pJ, axis=1)
    prB = np.argmax(pB, axis=1)
    dis = (prJ != prB)
    j_ok = (prJ == y)
    b_ok = (prB == y)
    cls3 = np.full(len(y), 1, dtype=np.int64)  # default 1 = both wrong
    cls3[b_ok & (~j_ok)] = 0  # -
    cls3[j_ok & (~b_ok)] = 2  # +
    return dis, cls3


def build_selective_features(
    pB: np.ndarray,
    pJ: np.ndarray,
    pC: np.ndarray,
    pH: np.ndarray,
    dis_conf_2c: np.ndarray,
    offsets: np.ndarray,
    disc_mod: np.ndarray,
) -> np.ndarray:
    """Strictly causal padded 82-d features for selective correction.

    Fused [0:61]: pB/pJ/pC/pH(20), margins(4), norm_ent(4), conf(4),
                  pairwise TV(6), pairwise argmax disagree(6),
                  one-hot argmax(B)(5), one-hot argmax(J)(5),
                  causal prev [has_prev, tvB_p, tvJ_p, chgB, chgJ, durB_log, durJ_log](7).
    Multimodal [61:82]: exact 2C dis_conf slice [56:77] (21 dims).
    No raw modality probs, no signal quality, no extra temporal modality features.
    """
    pB = np.asarray(pB, dtype=np.float32)
    pJ = np.asarray(pJ, dtype=np.float32)
    pC = np.asarray(pC, dtype=np.float32)
    pH = np.asarray(pH, dtype=np.float32)
    dc = np.asarray(dis_conf_2c, dtype=np.float32)
    N = pB.shape[0]
    assert pJ.shape == (N, 5) and pC.shape == (N, 5) and pH.shape == (N, 5) and dc.shape == (N, SEL_MM_DIM)

    probs_l = (pB, pJ, pC, pH)
    prs = [np.argmax(p, axis=1) for p in probs_l]
    confs = np.stack([np.max(p, axis=1) for p in probs_l], axis=1)
    ents = np.stack([P2B._norm_entropy(p) for p in probs_l], axis=1)
    mars = np.stack([P2B._top2_margin(p) for p in probs_l], axis=1)

    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    tv_p = np.stack([P2B._tv_dist(probs_l[i], probs_l[j]) for i, j in pairs], axis=1)
    ag_p = np.stack([(prs[i] != prs[j]).astype(np.float32) for i, j in pairs], axis=1)

    ohB = np.zeros((N, 5), dtype=np.float32)
    ohJ = np.zeros((N, 5), dtype=np.float32)
    ohB[np.arange(N), prs[0]] = 1.0
    ohJ[np.arange(N), prs[1]] = 1.0

    disc_any = np.any(np.asarray(disc_mod, dtype=bool), axis=1)
    has_p = np.zeros(N, dtype=np.float32)
    tvBp = np.zeros(N, dtype=np.float32)
    tvJp = np.zeros(N, dtype=np.float32)
    chgB = np.zeros(N, dtype=np.float32)
    chgJ = np.zeros(N, dtype=np.float32)
    durB = np.ones(N, dtype=np.float32)
    durJ = np.ones(N, dtype=np.float32)
    prB, prJ = prs[0], prs[1]
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        db = 1; dj = 1
        for t in range(s + 1, e):
            if not disc_any[t]:
                has_p[t] = 1.0
                tvBp[t] = float(0.5 * np.sum(np.abs(pB[t] - pB[t - 1])))
                tvJp[t] = float(0.5 * np.sum(np.abs(pJ[t] - pJ[t - 1])))
                chgB[t] = float(prB[t] != prB[t - 1])
                chgJ[t] = float(prJ[t] != prJ[t - 1])
                db = db + 1 if prB[t] == prB[t - 1] else 1
                dj = dj + 1 if prJ[t] == prJ[t - 1] else 1
            else:
                db = 1; dj = 1
            durB[t] = float(db)
            durJ[t] = float(dj)
    dd = math.log1p(64.0)
    prev_blk = np.stack([
        has_p, tvBp, tvJp, chgB, chgJ,
        np.clip(np.log1p(durB) / dd, 0.0, 2.0).astype(np.float32),
        np.clip(np.log1p(durJ) / dd, 0.0, 2.0).astype(np.float32),
    ], axis=1)

    fused = np.concatenate([pB, pJ, pC, pH, mars, ents, confs, tv_p, ag_p, ohB, ohJ, prev_blk], axis=1)
    assert fused.shape == (N, SEL_FUSED_DIM)
    out = np.concatenate([fused, dc], axis=1).astype(np.float32)
    assert out.shape == (N, SEL_TOTAL_DIM) and np.all(np.isfinite(out))
    return out


def apply_sel_mask(feats: np.ndarray, use_multimodal: bool) -> np.ndarray:
    if use_multimodal:
        return feats
    out = feats.copy()
    out[:, SEL_FUSED_DIM:] = 0.0
    return out


def apply_switch(pB: np.ndarray, pJ: np.ndarray, score: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Switch from B to J ONLY where argmax(J) != argmax(B) AND score > tau."""
    dis = (np.argmax(pJ, axis=1) != np.argmax(pB, axis=1))
    sw = dis & (np.asarray(score, dtype=np.float64) > float(tau))
    out = np.where(sw[:, None], pJ, pB).astype(np.float32)
    return out, sw


def select_threshold_val(pB_val, pJ_val, score_val, labels_val, offsets_val, grid) -> tuple[float, float, float]:
    """Select tau maximizing validation participant macro-F1; ties favor fewer interventions (higher tau)."""
    best_f1 = -1.0
    best_tau = float(grid[-1])
    best_sw_rate = 0.0
    for tau in sorted(float(t) for t in grid):
        p_out, sw = apply_switch(pB_val, pJ_val, score_val, tau)
        f1 = B1.primary_val_score(p_out, labels_val, offsets_val)
        sw_r = float(np.mean(sw))
        if f1 > best_f1 + 1e-15:
            best_f1 = float(f1)
            best_tau = float(tau)
            best_sw_rate = sw_r
        elif abs(f1 - best_f1) <= 1e-15 and sw_r < best_sw_rate - 1e-15:
            best_tau = float(tau)
            best_sw_rate = sw_r
        elif abs(f1 - best_f1) <= 1e-15 and abs(sw_r - best_sw_rate) <= 1e-15 and tau > best_tau:
            best_tau = float(tau)
    return best_tau, best_f1, best_sw_rate


def switch_metrics(pred_out, pred_B, pred_J, labels, onsets, offsets) -> dict:
    """Comprehensive switch/correction diagnostics relative to reference B."""
    dis = (pred_J != pred_B)
    sw = (pred_out != pred_B)
    b_ok = (pred_B == labels)
    o_ok = (pred_out == labels)
    j_ok = (pred_J == labels)
    trans, stable, valid_prev = P2B.epoch_stability_masks(labels, onsets, offsets)
    N = len(labels)
    prev_y = np.full(N, -1, dtype=np.int64)
    prev_y[1:] = labels[:-1]

    out = {}
    for scope, m in (("overall", np.ones(N, dtype=bool)), ("stable", stable), ("transition", trans), ("other_boundary", (~stable) & (~trans))):
        dm = dis & m
        sm = sw & m
        corr = int(np.sum((~b_ok) & o_ok & sm))
        intro = int(np.sum(b_ok & (~o_ok) & sm))
        bwc = int(np.sum((~b_ok) & (~o_ok) & sm))
        ora_tot = int(np.sum((~b_ok) & j_ok & dm))
        ora_cap = int(np.sum((~b_ok) & j_ok & o_ok & sm))
        out[scope] = {
            "n_epochs": int(np.sum(m)),
            "disagree": int(np.sum(dm)),
            "switched": int(np.sum(sm)),
            "corrected": corr,
            "introduced": intro,
            "both_wrong_changes": bwc,
            "net_corrections": corr - intro,
            "oracle_total": ora_tot,
            "oracle_captured": ora_cap,
            "switch_correct": int(np.sum(o_ok & sm)),
        }
    t_idx = trans & valid_prev
    out["transition"]["b_ip"] = int(np.sum(t_idx & (pred_B == prev_y)))
    out["transition"]["out_ip"] = int(np.sum(t_idx & (pred_out == prev_y)))
    return out

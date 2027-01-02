#!/usr/bin/env python3
"""PB-NEURO-2B frozen constants, fold split, causal features, models, and metrics."""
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
_CMJ0A = _PB / "cmj0a"
_CMJ0B = _PB / "cmj0b"
for _p in (str(_1A), str(_1B), str(_CMJ0A), str(_CMJ0B)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pbneuro1a_common as A  # noqa: E402
import pbneuro1b_common as B  # noqa: E402

# --- Frozen paths ---
PRIVATE_BASE = A.PRIVATE_BASE
PRIVATE_OUT = PRIVATE_BASE / "pbneuro2b"
ONEA_PRIVATE = A.PRIVATE_OUT
ONEB_PRIVATE = B.PRIVATE_OUT
PUBLIC_OUT = _HERE

# --- Frozen experiment constants ---
MODALITIES = A.MODALITIES  # ("EEG", "EOG", "EMG", "ECG")
MODALITY_CHANNEL_SLICES = A.MODALITY_CHANNEL_SLICES
EXPECTED_CHANNELS = A.EXPECTED_CHANNELS
CHECKPOINT_SEEDS = A.CHECKPOINT_SEEDS  # (2027, 2028, 2029)
PROBE_SEEDS = A.PROBE_SEEDS  # (42, 1027, 3407, 67, 666)
STAGE_CODES = A.STAGE_CODES  # ("W", "N1", "N2", "N3", "R")
NORM_EPS = A.NORM_EPS
MAX_LAG = B.MAX_LAG  # 32
SEQ_LEN = B.SEQ_LEN  # 33
SEQ_DIM = B.SEQ_DIM  # 516

NUM_FOLDS = 3
FOLD_SPLIT_SEED = 20270202
EXPERT_FAMILIES = ("GRU", "TCN")
CURRENT_EXPERT = "MLP"
MODALITY_HEADS = MODALITIES  # ("EEG", "EOG", "EMG", "ECG")

# Fixed training schedules (NO held-out-fold selection inside cross-fitting)
EXPERT_NEURAL_CFG = {
    "optimizer": "AdamW",
    "lr": 1e-3,
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "weight_decay": 1e-4,
    "batch_size": 256,
    "epochs": 20,
    "loss": "cross_entropy",
    "amp_tf32": False,
}
EXPERT_LINEAR_CFG = {
    "optimizer": "AdamW",
    "lr": 1e-3,
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "weight_decay": 1e-4,
    "batch_size": 512,
    "epochs": 30,
    "loss": "cross_entropy",
    "amp_tf32": False,
}

# Correction gate feature dimensions (padded mask law for matched capacity)
FUSED_DIM = 36
MM_EXTRA_DIM = 65
TOTAL_FEAT_DIM = FUSED_DIM + MM_EXTRA_DIM  # 101
GATE_HIDDEN_1 = 64
GATE_HIDDEN_2 = 32
GATE_PARAM_COUNT = (
    (TOTAL_FEAT_DIM * GATE_HIDDEN_1 + GATE_HIDDEN_1)
    + (GATE_HIDDEN_1 * GATE_HIDDEN_2 + GATE_HIDDEN_2)
    + (GATE_HIDDEN_2 * 1 + 1)
    + (GATE_HIDDEN_2 * 1 + 1)
)  # 8674

# Correction arms
CORRECTION_ARMS = ("H", "C", "AVG", "CONF", "BND", "G", "U", "MG", "MU", "MU+B")
LEARNED_CORR_ARMS = ("BND", "G", "U", "MG", "MU", "MU+B")
FUSED_ONLY_ARMS = ("BND", "G", "U")
MULTIMODAL_ARMS = ("MG", "MU", "MU+B")

CORR_TRAIN_CFG = {
    "optimizer": "AdamW",
    "lr": 1e-3,
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "weight_decay": 1e-4,
    "batch_size": 512,
    "max_epochs": 20,
    "amp_tf32": False,
    "prob_clip": 1e-7,
}

# Predeclared small loss-weight grid: (lambda_u, lambda_b)
LOSS_GRID = {
    "G": ((0.0, 0.0),),
    "MG": ((0.0, 0.0),),
    "U": ((0.1, 0.0), (0.25, 0.0), (0.5, 0.0), (1.0, 0.0)),
    "MU": ((0.1, 0.0), (0.25, 0.0), (0.5, 0.0), (1.0, 0.0)),
    "BND": ((0.0, 0.1), (0.0, 0.25), (0.0, 0.5)),
    "MU+B": (
        (0.25, 0.1),
        (0.25, 0.25),
        (0.5, 0.1),
        (0.5, 0.25),
        (1.0, 0.1),
        (1.0, 0.25),
    ),
}

PRIMARY_CONTRAST = ("MU", "H")
MECHANISM_CONTRASTS = (
    ("MU", "U"),
    ("MU", "MG"),
    ("U", "G"),
    ("MU+B", "MU"),
)
SECONDARY_CONTRASTS = (
    ("MU", "AVG"),
    ("MU", "CONF"),
    ("MU", "C"),
    ("MU", "BND"),
    ("G", "H"),
    ("U", "H"),
    ("MG", "H"),
    ("MU+B", "H"),
    ("BND", "H"),
    ("AVG", "H"),
    ("CONF", "H"),
    ("C", "H"),
)
ALL_CONTRASTS = (PRIMARY_CONTRAST,) + MECHANISM_CONTRASTS + SECONDARY_CONTRASTS

# Reuse 1B operating-point targets and hysteresis grid verbatim
ONEB_OPERATING_TARGETS = (
    2.4735632188967074,
    3.1514890401041002,
    3.780991588368108,
    4.894726866065968,
    5.814769051990286,
)
HYSTERESIS_GRID = B.HYSTERESIS_GRID
OPERATING_TARGET_TOL = B.OPERATING_TARGET_TOL
BOOTSTRAP_SEED = A.BOOTSTRAP_SEED
BOOTSTRAP_REPS = A.BOOTSTRAP_REPS
MAIN_METRICS = B.MAIN_METRICS
COUNT_KEYS = B.COUNT_KEYS
TRANS_METRICS = B.TRANS_METRICS


def utcnow() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_protocol_2b(proto_path: Path | None = None) -> dict:
    path = Path(proto_path) if proto_path is not None else (PUBLIC_OUT / "PB_NEURO2B_PROTOCOL_FROZEN.json")
    proto = json.loads(path.read_text())
    if proto.get("schema") != "pbneuro2b-protocol-frozen-v1":
        raise RuntimeError("unexpected 2B protocol schema")
    if proto.get("status") != "FROZEN_BEFORE_TRAINING_SELECTION_SCORING":
        raise RuntimeError("2B protocol not frozen before execution")
    for rel, expected in proto.get("code_hashes", {}).items():
        p = _REPO / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise RuntimeError(f"frozen 2B code hash mismatch: {rel}")
    return proto


def make_source_folds(source_ids: list[str], num_folds: int = NUM_FOLDS, seed: int = FOLD_SPLIT_SEED):
    """Symmetric deterministic participant-level fold assignment within source_train."""
    sids = sorted(source_ids)
    n = len(sids)
    if n % num_folds != 0:
        raise RuntimeError(f"source_train count {n} not divisible by {num_folds}")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    perm = rng.permutation(n)
    fold_size = n // num_folds
    folds = {}
    for f in range(num_folds):
        f_idx = perm[f * fold_size:(f + 1) * fold_size]
        folds[f] = sorted([sids[int(i)] for i in f_idx])
    return folds


def fold_epoch_ids(source_ids: list[str], offsets: np.ndarray, folds: dict[int, list[str]]) -> np.ndarray:
    """Return (N_source,) int64 array mapping each epoch to its held-out fold id."""
    sid_to_fold = {}
    for f, fids in folds.items():
        for sid in fids:
            sid_to_fold[sid] = int(f)
    out = np.full(int(offsets[-1]), -1, dtype=np.int64)
    for si, sid in enumerate(source_ids):
        out[int(offsets[si]):int(offsets[si + 1])] = sid_to_fold[sid]
    if np.any(out < 0):
        raise RuntimeError("unassigned fold epoch")
    return out


def load_signal_quality_concat(split: str, ids=None, qa_private_path: Path | None = None) -> np.ndarray:
    """Per-epoch per-modality observable signal-quality features (N, 16) float32.

    For each modality m in (EEG, EOG, EMG, ECG):
      [0:4]   disc_mod[t, m]                 in {0, 1}
      [4:8]   max_high_clip_mod[t, m]        in {0, 1}
      [8:12]  max_clip_frac_mod[t, m]        in [0, 1]
      [12:16] clip(log1p(max_jump_ratio),0,5)/5 in [0, 1]
    Uses strictly epoch-local observable metadata from HDF5 cache and source/subject
    physmax-physmin header range (no labels, no future epochs).
    """
    import h5py
    if ids is None:
        ids = A.split_subject_ids()[split]
    qa = json.loads(Path(qa_private_path or A.QA_PRIVATE_PATH).read_text())
    rec = {r["subject_id"]: r for r in qa["records"]}
    out = []
    for sid in ids:
        channels = rec[sid]["channels"]
        ranges = np.array(
            [channels[c]["physmax"] - channels[c]["physmin"] for c in EXPECTED_CHANNELS],
            dtype=np.float64,
        )
        ranges = np.maximum(ranges, 1e-12)
        with h5py.File(A.CACHE_ROOT / split / "signals" / f"{sid}.h5", "r") as f:
            jump = f["raw_max_adjacent_jump"][:].astype(np.float64)
            clip_frac = f["raw_clipped_fraction"][:].astype(np.float64)
            high_clip = f["high_clipping_flag"][:].astype(np.float64)
        n = jump.shape[0]
        jump_ratio = jump / ranges[None, :]
        disc_ch = (jump_ratio > 0.5).astype(np.float32)
        q = np.zeros((n, 16), dtype=np.float32)
        for mi, m in enumerate(MODALITIES):
            a, b = MODALITY_CHANNEL_SLICES[m]
            q[:, mi] = np.any(disc_ch[:, a:b] > 0.5, axis=1).astype(np.float32)
            q[:, 4 + mi] = np.max(high_clip[:, a:b], axis=1).astype(np.float32)
            q[:, 8 + mi] = np.clip(np.max(clip_frac[:, a:b], axis=1), 0.0, 1.0).astype(np.float32)
            jr = np.max(np.maximum(jump_ratio[:, a:b], 0.0), axis=1)
            q[:, 12 + mi] = np.clip(np.log1p(jr), 0.0, 5.0).astype(np.float32) / 5.0
        out.append(q)
    return np.concatenate(out, axis=0)


def _norm_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return (-np.sum(p * np.log(p), axis=-1) / math.log(5.0)).astype(np.float32)


def _top2_margin(probs: np.ndarray) -> np.ndarray:
    s = np.sort(probs, axis=-1)
    return (s[..., -1] - s[..., -2]).astype(np.float32)


def _tv_dist(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return (0.5 * np.sum(np.abs(p - q), axis=-1)).astype(np.float32)


def _norm_js(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    pp = np.clip(p, 1e-12, 1.0)
    qq = np.clip(q, 1e-12, 1.0)
    m = 0.5 * (pp + qq)
    kl_pm = np.sum(pp * (np.log(pp) - np.log(m)), axis=-1)
    kl_qm = np.sum(qq * (np.log(qq) - np.log(m)), axis=-1)
    return np.clip(0.5 * (kl_pm + kl_qm) / math.log(2.0), 0.0, 1.0).astype(np.float32)


def build_correction_features(
    pC: np.ndarray,
    pH: np.ndarray,
    pM: np.ndarray,
    sigq: np.ndarray,
    offsets: np.ndarray,
    disc_mod: np.ndarray,
) -> np.ndarray:
    """Strictly causal padded correction features (N, 101) float32.

    Fused block [0:36]:
      pC(5), pH(5), confC(1), confH(1), entC(1), entH(1), marginC(1), marginH(1),
      tv(C,H)(1), disagree_argmax(C,H)(1), js(C,H)(1), has_prev(1),
      prev_pC(5), prev_pH(5), tv(C_t,C_{t-1})(1), tv(H_t,H_{t-1})(1),
      chgC(1), chgH(1), durC_log(1), durH_log(1).
    Multimodal block [36:101]:
      pM flat(20), confM(4), entM(4), tv(M,C)(4), tv(M,H)(4),
      cross-modal agreement(5): [mean_pair_tv, mean_mod_var_sum, frac_agree_C,
                                 frac_agree_H, pair_argmax_agree],
      recent modality changes(8): [tv(M_t,M_{t-1})(4), delta_conf_M(4)],
      observable signal quality(16): sigq.
    All history resets at participant start or discontinuity. Zero labels/future.
    """
    pC = np.asarray(pC, dtype=np.float32)
    pH = np.asarray(pH, dtype=np.float32)
    pM = np.asarray(pM, dtype=np.float32)  # (N, 4, 5)
    sigq = np.asarray(sigq, dtype=np.float32)  # (N, 16)
    disc_mod = np.asarray(disc_mod, dtype=bool)  # (N, 4)
    N = pC.shape[0]
    assert pH.shape == (N, 5) and pM.shape == (N, 4, 5) and sigq.shape == (N, 16)
    assert disc_mod.shape == (N, 4)

    disc_any = np.any(disc_mod, axis=1)
    predC = np.argmax(pC, axis=1)
    predH = np.argmax(pH, axis=1)
    predM = np.argmax(pM, axis=2)  # (N, 4)

    confC = np.max(pC, axis=1)
    confH = np.max(pH, axis=1)
    entC = _norm_entropy(pC)
    entH = _norm_entropy(pH)
    marC = _top2_margin(pC)
    marH = _top2_margin(pH)
    tvCH = _tv_dist(pC, pH)
    disCH = (predC != predH).astype(np.float32)
    jsCH = _norm_js(pC, pH)

    has_prev = np.zeros(N, dtype=np.float32)
    prev_pC = np.zeros((N, 5), dtype=np.float32)
    prev_pH = np.zeros((N, 5), dtype=np.float32)
    tvC_prev = np.zeros(N, dtype=np.float32)
    tvH_prev = np.zeros(N, dtype=np.float32)
    chgC = np.zeros(N, dtype=np.float32)
    chgH = np.zeros(N, dtype=np.float32)
    durC = np.ones(N, dtype=np.float32)
    durH = np.ones(N, dtype=np.float32)

    tvM_prev = np.zeros((N, 4), dtype=np.float32)
    dconfM = np.zeros((N, 4), dtype=np.float32)
    confM = np.max(pM, axis=2)  # (N, 4)

    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        if e <= s:
            continue
        dc = 1
        dh = 1
        durC[s] = 1.0
        durH[s] = 1.0
        for t in range(s + 1, e):
            if not disc_any[t]:
                has_prev[t] = 1.0
                prev_pC[t] = pC[t - 1]
                prev_pH[t] = pH[t - 1]
                tvC_prev[t] = float(0.5 * np.sum(np.abs(pC[t] - pC[t - 1])))
                tvH_prev[t] = float(0.5 * np.sum(np.abs(pH[t] - pH[t - 1])))
                chgC[t] = 1.0 if predC[t] != predC[t - 1] else 0.0
                chgH[t] = 1.0 if predH[t] != predH[t - 1] else 0.0
                dc = (dc + 1) if (predC[t] == predC[t - 1]) else 1
                dh = (dh + 1) if (predH[t] == predH[t - 1]) else 1
            else:
                dc = 1
                dh = 1
            durC[t] = float(dc)
            durH[t] = float(dh)
            # Modality-specific causal delta (respects both participant boundary and disc_mod/disc_any)
            if not disc_any[t]:
                for m in range(4):
                    if not disc_mod[t, m]:
                        tvM_prev[t, m] = float(0.5 * np.sum(np.abs(pM[t, m] - pM[t - 1, m])))
                        dconfM[t, m] = float(confM[t, m] - confM[t - 1, m])

    denom_dur = math.log1p(64.0)
    durC_log = np.clip(np.log1p(durC) / denom_dur, 0.0, 2.0).astype(np.float32)
    durH_log = np.clip(np.log1p(durH) / denom_dur, 0.0, 2.0).astype(np.float32)

    fused = np.concatenate([
        pC, pH,
        confC[:, None], confH[:, None],
        entC[:, None], entH[:, None],
        marC[:, None], marH[:, None],
        tvCH[:, None], disCH[:, None], jsCH[:, None],
        has_prev[:, None],
        prev_pC, prev_pH,
        tvC_prev[:, None], tvH_prev[:, None],
        chgC[:, None], chgH[:, None],
        durC_log[:, None], durH_log[:, None],
    ], axis=1)
    assert fused.shape == (N, FUSED_DIM)

    entM = _norm_entropy(pM)  # (N, 4)
    tvMC = _tv_dist(pM, pC[:, None, :])  # (N, 4)
    tvMH = _tv_dist(pM, pH[:, None, :])  # (N, 4)

    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    pair_tvs = np.stack([_tv_dist(pM[:, i, :], pM[:, j, :]) for i, j in pairs], axis=1)
    mean_pair_tv = np.mean(pair_tvs, axis=1)
    mod_var_sum = np.sum(np.var(pM, axis=1), axis=1)
    frac_agree_C = np.mean((predM == predC[:, None]).astype(np.float32), axis=1)
    frac_agree_H = np.mean((predM == predH[:, None]).astype(np.float32), axis=1)
    pair_ag_agree = np.mean(
        np.stack([(predM[:, i] == predM[:, j]).astype(np.float32) for i, j in pairs], axis=1),
        axis=1,
    )
    cross_agree = np.stack(
        [mean_pair_tv, mod_var_sum, frac_agree_C, frac_agree_H, pair_ag_agree],
        axis=1,
    ).astype(np.float32)

    mm_extra = np.concatenate([
        pM.reshape(N, 20),
        confM,
        entM,
        tvMC,
        tvMH,
        cross_agree,
        tvM_prev,
        dconfM,
        sigq,
    ], axis=1)
    assert mm_extra.shape == (N, MM_EXTRA_DIM)

    out = np.concatenate([fused, mm_extra], axis=1).astype(np.float32)
    assert out.shape == (N, TOTAL_FEAT_DIM)
    if not np.all(np.isfinite(out)):
        raise RuntimeError("non-finite value in correction features")
    return out


def apply_feature_mask_np(feats: np.ndarray, use_multimodal: bool) -> np.ndarray:
    if use_multimodal:
        return feats
    out = feats.copy()
    out[:, FUSED_DIM:] = 0.0
    return out


def utility_target(pC: np.ndarray, pH: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """u_t = I(C correct) - I(H correct) in {-1, 0, +1}."""
    y = np.asarray(labels, dtype=np.int64)
    c_ok = (np.argmax(pC, axis=1) == y).astype(np.float32)
    h_ok = (np.argmax(pH, axis=1) == y).astype(np.float32)
    return (c_ok - h_ok).astype(np.float32)


def transition_target_and_mask(labels: np.ndarray, onsets: np.ndarray, offsets: np.ndarray):
    """b_t = I(y_t != y_{t-1}) for valid contiguous 30s edges; mask=0 at starts/gaps."""
    y = np.asarray(labels, dtype=np.int64)
    on = np.asarray(onsets, dtype=np.float64)
    N = y.shape[0]
    b = np.zeros(N, dtype=np.float32)
    m = np.zeros(N, dtype=np.float32)
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        if e - s <= 1:
            continue
        valid = np.abs(np.diff(on[s:e]) - 30.0) <= 1e-6
        b[s + 1:e] = ((y[s + 1:e] != y[s:e - 1]) & valid).astype(np.float32)
        m[s + 1:e] = valid.astype(np.float32)
    return b, m


class LinearModalityHead(nn.Module):
    def __init__(self, in_dim: int = 128, n_classes: int = 5):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes, bias=True)

    def forward(self, x):
        return self.fc(x)


class CorrectionGate(nn.Module):
    """Matched-capacity shared-trunk MLP with gate head and auxiliary transition head."""

    def __init__(self, in_dim: int = TOTAL_FEAT_DIM, h1: int = GATE_HIDDEN_1, h2: int = GATE_HIDDEN_2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1, bias=True)
        self.fc2 = nn.Linear(h1, h2, bias=True)
        self.gate_head = nn.Linear(h2, 1, bias=True)
        self.bnd_head = nn.Linear(h2, 1, bias=True)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        alpha = torch.sigmoid(self.gate_head(h)).squeeze(-1)
        logit_b = self.bnd_head(h).squeeze(-1)
        return alpha, logit_b


def mixture_probs_np(pC: np.ndarray, pH: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = np.asarray(alpha, dtype=np.float32)[:, None]
    p = (1.0 - a) * np.asarray(pH, dtype=np.float32) + a * np.asarray(pC, dtype=np.float32)
    return p.astype(np.float32)


def epoch_stability_masks(labels: np.ndarray, onsets: np.ndarray, offsets: np.ndarray):
    """Return boolean masks (trans_mask, stable_mask, valid_edge_prev) matching 1A/1B convention.

    trans_mask[t]: valid 30s edge from t-1 and y[t] != y[t-1].
    stable_mask[t]: interior stable epoch (valid 30s edges on both sides with y[t-1]==y[t]==y[t+1]).
    """
    y = np.asarray(labels, dtype=np.int64)
    on = np.asarray(onsets, dtype=np.float64)
    N = y.shape[0]
    trans = np.zeros(N, dtype=bool)
    stable = np.zeros(N, dtype=bool)
    valid_prev = np.zeros(N, dtype=bool)
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        if e - s <= 1:
            continue
        vp = np.abs(np.diff(on[s:e]) - 30.0) <= 1e-6
        valid_prev[s + 1:e] = vp
        trans[s + 1:e] = vp & (y[s + 1:e] != y[s:e - 1])
        if e - s >= 3:
            vn = vp[1:]
            vp_l = vp[:-1]
            stable[s + 1:e - 1] = vp_l & vn & (y[s:e - 2] == y[s + 1:e - 1]) & (y[s + 1:e - 1] == y[s + 2:e])
    return trans, stable, valid_prev


def error_correction_counts(
    pred_arm: np.ndarray,
    pred_H: np.ndarray,
    pred_C: np.ndarray,
    labels: np.ndarray,
    onsets: np.ndarray,
    offsets: np.ndarray,
) -> dict:
    """Compute corrected/introduced/net/capture/override/persistence counts overall, stable, transition."""
    pa = np.asarray(pred_arm, dtype=np.int64)
    ph = np.asarray(pred_H, dtype=np.int64)
    pc = np.asarray(pred_C, dtype=np.int64)
    y = np.asarray(labels, dtype=np.int64)
    trans, stable, valid_prev = epoch_stability_masks(y, onsets, offsets)
    N = y.shape[0]
    all_mask = np.ones(N, dtype=bool)
    out = {}
    for name, mask in (("overall", all_mask), ("stable", stable), ("transition", trans)):
        h_ok = (ph == y) & mask
        a_ok = (pa == y) & mask
        c_ok = (pc == y) & mask
        h_err = (ph != y) & mask
        a_err = (pa != y) & mask
        rec = h_err & c_ok
        ovr = (pa != ph) & mask
        corrected = int(np.sum(h_err & a_ok))
        introduced = int(np.sum(h_ok & a_err))
        net = corrected - introduced
        rec_total = int(np.sum(rec))
        rec_cap = int(np.sum(rec & a_ok))
        ovr_total = int(np.sum(ovr))
        ovr_ok = int(np.sum(ovr & a_ok))
        out[name] = {
            "n_epochs": int(np.sum(mask)),
            "h_errors": int(np.sum(h_err)),
            "arm_errors": int(np.sum(a_err)),
            "corrected_errors": corrected,
            "introduced_errors": introduced,
            "net_corrections": net,
            "recoverable_total": rec_total,
            "recoverable_captured": rec_cap,
            "override_total": ovr_total,
            "override_correct": ovr_ok,
        }
    # Remaining incorrect persistence on stage-change epochs
    prev_y = np.full(N, -1, dtype=np.int64)
    prev_y[1:] = y[:-1]
    t_idx = trans & valid_prev
    out["transition"]["remaining_incorrect_persistence"] = int(np.sum(t_idx & (pa == prev_y)))
    out["transition"]["h_incorrect_persistence"] = int(np.sum(t_idx & (ph == prev_y)))
    out["transition"]["recoverable_incorrect_persistence"] = int(
        np.sum(t_idx & (ph == prev_y) & (pc == y))
    )
    out["transition"]["recovered_incorrect_persistence"] = int(
        np.sum(t_idx & (ph == prev_y) & (pc == y) & (pa == y))
    )
    return out


def summarize_correction_counts(run_counts: list[dict]) -> dict:
    """Average counts per run and compute ratios from totals."""
    n_runs = len(run_counts)
    out = {}
    for scope in ("overall", "stable", "transition"):
        keys = sorted(run_counts[0][scope].keys())
        agg = {k: sum(rc[scope][k] for rc in run_counts) for k in keys}
        mean_per_run = {k: float(v / n_runs) for k, v in agg.items()}
        rec_t = agg["recoverable_total"]
        ovr_t = agg["override_total"]
        d = {
            "mean_per_run": mean_per_run,
            "recoverable_error_capture": float(agg["recoverable_captured"] / rec_t) if rec_t > 0 else None,
            "override_precision": float(agg["override_correct"] / ovr_t) if ovr_t > 0 else None,
            "override_rate": float(ovr_t / agg["n_epochs"]) if agg["n_epochs"] > 0 else None,
        }
        if scope == "transition":
            nt = agg["n_epochs"]
            rip = agg["recoverable_incorrect_persistence"]
            d["remaining_incorrect_persistence_rate"] = float(agg["remaining_incorrect_persistence"] / nt) if nt > 0 else None
            d["h_incorrect_persistence_rate"] = float(agg["h_incorrect_persistence"] / nt) if nt > 0 else None
            d["recoverable_persistence_capture_rate"] = (
                float(agg["recovered_incorrect_persistence"] / rip) if rip > 0 else None
            )
        out[scope] = d
    return out


def select_validation_delta(val_fcr_grid: np.ndarray, target: float, deltas_grid=HYSTERESIS_GRID) -> tuple[int, float, float]:
    """Select delta index minimizing |val_fcr - target|, tie-breaking toward smaller delta."""
    res = np.abs(np.asarray(val_fcr_grid, dtype=np.float64) - float(target))
    best_i = int(np.argmin(res))
    signed_res = float(val_fcr_grid[best_i] - target)
    return best_i, float(deltas_grid[best_i]), signed_res

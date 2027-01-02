#!/usr/bin/env python3
"""PB-NEURO-1B frozen constants, feature builders, models and metrics."""
from __future__ import annotations

import datetime
import hashlib
import json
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
_CMJ0A = _PB / "cmj0a"
_CMJ0B = _PB / "cmj0b"
for _p in (str(_1A), str(_CMJ0A), str(_CMJ0B)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pbneuro1a_common as A  # noqa: E402

PRIVATE_BASE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b")
PRIVATE_OUT = PRIVATE_BASE / "pbneuro1b"
ONEA_PRIVATE = PRIVATE_BASE / "pbneuro1a"
PUBLIC_OUT = _HERE

MODALITIES = A.MODALITIES
CHECKPOINT_SEEDS = A.CHECKPOINT_SEEDS
PROBE_SEEDS = A.PROBE_SEEDS
BANDS = A.BANDS
MODALITY_ORDER = A.MODALITIES
STAGE_CODES = A.STAGE_CODES
PERM_SEED_LAW = "numpy.random.Generator(numpy.random.PCG64(probe_seed*1000+epoch)).permutation(N_source)"
MAX_LAG = 32
SEQ_LEN = 33
SEQ_DIM = 516
TASK2_K = (1, 2, 4, 8, 16, 32)
TASK2_MODES = ("joint", "EEG", "EOG", "EMG", "ECG")
LINEAR_CFG = dict(A.TRAIN_CFG)
NEURAL_CFG = {
    "optimizer": "AdamW", "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8,
    "weight_decay": 1e-4, "batch_size": 256, "max_epochs": 20,
    "loss": "cross_entropy", "grad_clip": None, "amp_tf32": False,
}
T1_ARMS = ("T1_none", "T1_EEG", "T1_EOG", "T1_EMG", "T1_ECG", "T1_all",
           "T1_noEEG", "T1_noEOG", "T1_noEMG", "T1_noECG")
T1_MASKS = {
    "T1_none": (0, 0, 0, 0),
    "T1_EEG": (1, 0, 0, 0),
    "T1_EOG": (0, 1, 0, 0),
    "T1_EMG": (0, 0, 1, 0),
    "T1_ECG": (0, 0, 0, 1),
    "T1_all": (1, 1, 1, 1),
    "T1_noEEG": (0, 1, 1, 1),
    "T1_noEOG": (1, 0, 1, 1),
    "T1_noEMG": (1, 1, 0, 1),
    "T1_noECG": (1, 1, 1, 0),
}
T2_ARMS = tuple(f"K{k}_{m}" for k in TASK2_K for m in TASK2_MODES)
LINEAR_ARMS = T1_ARMS + T2_ARMS  # 10 + 30 = 40 unique trained arms
ONEA_ARMS = ("legacy", "E", "C", "P", "H", "F", "S", "M")
NEW_NEURAL_ARMS = ("GRU", "TCN", "Attention", "MLP")
MARKOV_ARM = "Markov"
NEW_BASELINE_ARMS = ("GRU", "TCN", "Attention", "Markov")
NEW_ALL_ARMS = ("GRU", "TCN", "Attention", "Markov", "MLP")
PRINCIPAL_ARMS = ("legacy", "E", "C", "P", "H", "F", "S", "M",
                  "GRU", "TCN", "Attention", "Markov", "MLP", "T1_all", "T1_EEG")
HYSTERESIS_GRID = tuple(float(x) for x in np.round(np.arange(0.0, 0.9500001, 0.05), 2))
HYSTERESIS_GRID = tuple(0.0 if abs(x) < 1e-12 else x for x in HYSTERESIS_GRID)
OPERATING_TARGET_TOL = 0.25
OPERATING_MAX_TARGETS = 5
BOOTSTRAP_SEED = A.BOOTSTRAP_SEED
BOOTSTRAP_REPS = A.BOOTSTRAP_REPS
ATTRIBUTION_CONTRASTS = (
    ("T1_EEG", "T1_none"), ("T1_EOG", "T1_none"), ("T1_EMG", "T1_none"), ("T1_ECG", "T1_none"),
    ("T1_noEEG", "T1_all"), ("T1_noEOG", "T1_all"), ("T1_noEMG", "T1_all"), ("T1_noECG", "T1_all"),
)
PRIMARY_MECHANISM_CONTRAST = ("T1_all", "T1_EEG")
MARKOV_SMOOTH_ALPHA = 1.0
MASK_SLOT_MODALITY = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_probs_for_arm(arm: str, ck, ps, split: str):
    if split not in ("validation", "dev_test"):
        raise ValueError(split)
    key = "val_probs" if split == "validation" else "dev_probs"
    arm = resolve_arm(arm)
    if arm in ONEA_ARMS:
        if arm == "legacy":
            z = np.load(ONEA_PRIVATE / "embeddings" / f"checkpoint_{ck}.npz")
            return A.softmax_np(z["logits_validation" if split == "validation" else "logits_dev_test"])
        p = ONEA_PRIVATE / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / arm / "predictions.npz"
        return np.load(p)[key].astype(np.float32)
    p = PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / arm / "predictions.npz"
    return np.load(p)[key].astype(np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_protocol_1b(proto_path: Path | None = None):
    path = Path(proto_path) if proto_path is not None else (PUBLIC_OUT / "PB_NEURO1B_PROTOCOL_FROZEN.json")
    proto = json.loads(path.read_text())
    if proto.get("schema") != "pbneuro1b-protocol-frozen-v1":
        raise RuntimeError("unexpected 1B protocol schema")
    if proto.get("status") != "FROZEN_BEFORE_TRAINING_SELECTION_SCORING":
        raise RuntimeError("1B protocol not frozen before execution")
    for rel, expected in proto.get("code_hashes", {}).items():
        p = _REPO / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise RuntimeError(f"frozen 1B code hash mismatch: {rel}")
    return proto


def load_std_embeddings(ckpt_seed: int, split: str):
    z = np.load(ONEA_PRIVATE / "embeddings" / f"checkpoint_{ckpt_seed}.npz")
    st = np.load(ONEA_PRIVATE / "embeddings" / f"standardization_{ckpt_seed}.npz")
    emb = z[f"emb_{split}"]
    return A.standardize(emb, st["mean"], st["std"])


def resolve_arm(arm: str) -> str:
    if arm in ("K0", "T2_K0", "T2_K0_joint"):
        return "T1_none"
    if arm not in LINEAR_ARMS and arm not in ONEA_ARMS and arm not in (*NEW_NEURAL_ARMS, MARKOV_ARM):
        raise ValueError(f"unknown arm {arm}")
    return arm


def task1_mask_array(arm: str):
    if arm.startswith("T1_"):
        return np.asarray(T1_MASKS[arm], dtype=np.float32)
    raise ValueError(arm)


def task2_mask_array(arm: str):
    if arm in ("K0", "T2_K0"):
        return np.zeros(4, dtype=np.float32)
    if not arm.startswith("K"):
        raise ValueError(arm)
    parts = arm.split("_")
    mode = parts[1]
    if mode == "joint":
        return np.ones(4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    out[MODALITIES.index(mode)] = 1.0
    return out


def apply_mask_features_np(current, summaries, avail, mask):
    """Fixed padded 1552 features with modality mask applied to summaries and all availability paths."""
    N = current.shape[0]
    m = np.asarray(mask, dtype=np.float32)
    if m.shape != (4,):
        raise ValueError("bad mask")
    sm = np.asarray(summaries, dtype=np.float32) * m[None, :, None, None]
    av = np.asarray(avail, dtype=np.float32).copy()
    av3 = av.reshape(N, 2, 8)
    av3[:, :, :] = av3[:, :, :] * m[MASK_SLOT_MODALITY][None, None, :]
    return np.concatenate([current.reshape(N, 512).astype(np.float32), sm.reshape(N, 1024), av3.reshape(N, 16)], axis=1)


def apply_mask_features_torch(current_flat, summaries, avail, mask, device=None):
    """Torch equivalent on base tensors: current_flat (N,512), summaries (N,4,2,128), avail (N,16)."""
    N = current_flat.shape[0]
    if device is None:
        device = current_flat.device
    mt = torch.as_tensor(np.asarray(mask, dtype=np.float32), device=device, dtype=torch.float32)
    sm = summaries * mt[None, :, None, None]
    av = avail.clone()
    av3 = av.reshape(N, 2, 8)
    slot = torch.as_tensor(MASK_SLOT_MODALITY, device=device, dtype=torch.long)
    av3 = av3 * mt[slot][None, None, :]
    return torch.cat([current_flat, sm.reshape(N, 1024), av3.reshape(N, 16)], dim=1)


def build_cumulative_bases(std_x, disc_mod, offsets, ks=TASK2_K):
    """Cumulative past-only mean over available lags 1..K per modality.

    Returns dict k -> {'summary': (N,4,128) f32, 'count': (N,4) i16, 'frac': (N,4) f32, 'mask': (N,4) f32}.
    """
    N = int(std_x.shape[0])
    ks = tuple(int(k) for k in ks)
    kset = set(ks)
    max_k = max(ks)
    out = {k: {"summary": np.zeros((N, 4, 128), dtype=np.float32),
               "count": np.zeros((N, 4), dtype=np.int16),
               "frac": np.zeros((N, 4), dtype=np.float32),
               "mask": np.zeros((N, 4), dtype=np.float32)} for k in ks}
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        n = e - s
        if n <= 0:
            continue
        x = np.asarray(std_x[s:e], dtype=np.float32)
        dm = np.asarray(disc_mod[s:e], dtype=bool)
        reset = dm.copy()
        reset[0, :] = True
        seg = np.cumsum(reset, axis=0).astype(np.int32) - 1
        acc = np.zeros((n, 4, 128), dtype=np.float64)
        cnt = np.zeros((n, 4), dtype=np.int16)
        for lag in range(1, max_k + 1):
            if lag < n:
                avail = (seg[lag:] == seg[:-lag])
                cnt[lag:] += avail.astype(np.int16)
                acc[lag:] += x[:-lag].astype(np.float64) * avail[:, :, None].astype(np.float64)
            if lag in kset:
                mean = (acc / np.maximum(cnt.astype(np.float64), 1.0)[:, :, None]).astype(np.float32)
                d = out[lag]
                d["summary"][s:e] = mean
                d["count"][s:e] = cnt
                d["frac"][s:e] = cnt.astype(np.float32) / float(lag)
                d["mask"][s:e] = (cnt > 0).astype(np.float32)
    return out


def assemble_cumulative_feature_torch(current_flat, base_k, mask, device=None):
    """Assemble 1552 feature: current512 + [band0=masked cumulative summary, band1=0]1024 + avail16."""
    N = current_flat.shape[0]
    if device is None:
        device = current_flat.device
    mt = torch.as_tensor(np.asarray(mask, dtype=np.float32), device=device, dtype=torch.float32)
    sm = torch.from_numpy(base_k["summary"].astype(np.float32)).to(device) * mt[None, :, None]
    frac = torch.from_numpy(base_k["frac"].astype(np.float32)).to(device) * mt[None, :]
    msk = torch.from_numpy(base_k["mask"].astype(np.float32)).to(device) * mt[None, :]
    summ_pad = torch.zeros((N, 4, 2, 128), device=device, dtype=torch.float32)
    summ_pad[:, :, 0, :] = sm
    av = torch.zeros((N, 16), device=device, dtype=torch.float32)
    for mi in range(4):
        av[:, mi * 2] = frac[:, mi]
        av[:, 8 + mi * 2] = msk[:, mi]
    return torch.cat([current_flat, summ_pad.reshape(N, 1024), av], dim=1)


def build_lag_index_availability(disc_mod, offsets, max_lag=MAX_LAG):
    """Window columns ordered oldest->current: column k has lag=max_lag-k; index -1 if before subject start."""
    N = int(np.asarray(disc_mod).shape[0])
    L = int(max_lag) + 1
    lag_idx = np.full((N, L), -1, dtype=np.int64)
    lag_avail = np.zeros((N, L, 4), dtype=np.uint8)
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        n = e - s
        if n <= 0:
            continue
        dm = np.asarray(disc_mod[s:e], dtype=bool)
        reset = dm.copy()
        reset[0, :] = True
        seg = np.cumsum(reset, axis=0).astype(np.int32) - 1
        for col, lag in enumerate(range(max_lag, -1, -1)):
            if lag == 0:
                lag_idx[s:e, col] = np.arange(s, e, dtype=np.int64)
                lag_avail[s:e, col, :] = 1
            elif lag < n:
                lag_idx[s + lag:e, col] = np.arange(s, e - lag, dtype=np.int64)
                avail = (seg[lag:] == seg[:-lag]).astype(np.uint8)
                lag_avail[s + lag:e, col, :] = avail
    return lag_idx, lag_avail


def common_support_mask(std_x, disc_mod, offsets):
    """Dev/split epochs where all four modalities have 32 contiguous predecessors available."""
    bases = build_cumulative_bases(std_x, disc_mod, offsets, ks=(32,))
    counts = bases[32]["count"]
    return (counts == 32).all(axis=1), counts


def gather_sequences_torch(std_x_t, lag_idx_t, lag_avail_t, idx_batch):
    """Return (B,L,516) float32: masked standardized embeddings + per-modality availability bits."""
    lag_i = lag_idx_t[idx_batch]  # (B,L)
    av = lag_avail_t[idx_batch]   # (B,L,4) bool/uint8
    valid = lag_i >= 0
    safe = lag_i.clamp(min=0)
    x = std_x_t[safe]             # (B,L,4,128)
    m = av.to(torch.bool)
    x = x * m.to(torch.float32)[..., None]
    seq = torch.cat([x.reshape(x.shape[0], x.shape[1], 512), m.to(torch.float32)], dim=2)
    return seq


class LinearProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(5, 1552))
        self.bias = nn.Parameter(torch.empty(5))
        # deterministic init matching nn.Linear(1552,5) under torch.manual_seed
        nn.init.kaiming_uniform_(self.weight, a=math_sqrt5())
        bound = 1.0 / math_sqrt(1552)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


def math_sqrt5():
    return 5 ** 0.5


def math_sqrt(x):
    return x ** 0.5


class GRUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(SEQ_DIM, 80, batch_first=True)
        self.classifier = nn.Linear(80, 5, bias=True)

    def forward(self, seq):
        h, _ = self.gru(seq)
        return self.classifier(h[:, -1, :])


class TCNNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Conv1d(SEQ_DIM, 80, kernel_size=1, bias=True)
        self.convs = nn.ModuleList([nn.Conv1d(80, 80, kernel_size=3, dilation=d, bias=True)
                                    for d in (1, 2, 4, 8, 16)])
        self.classifier = nn.Linear(80, 5, bias=True)

    def forward(self, seq):
        h = self.inp(seq.transpose(1, 2))
        for conv, d in zip(self.convs, (1, 2, 4, 8, 16)):
            hp = F.pad(h, (2 * d, 0))
            h = F.relu(conv(hp)) + h
        return self.classifier(h[:, :, -1])


class AttentionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(SEQ_DIM, 80, bias=True)
        self.k_proj = nn.Linear(SEQ_DIM, 80, bias=True)
        self.v_proj = nn.Linear(SEQ_DIM, 80, bias=True)
        self.out_proj = nn.Linear(80, 80, bias=True)
        self.classifier = nn.Linear(80, 5, bias=True)

    def forward(self, seq):
        q = self.q_proj(seq[:, -1, :]).unsqueeze(1)  # query only current timestep
        k = self.k_proj(seq)
        v = self.v_proj(seq)
        scores = (q * k).sum(dim=-1) / math_sqrt(80.0)
        valid = seq[:, :, 512:].sum(dim=-1) > 0
        scores = scores.masked_fill(~valid, -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = (attn.unsqueeze(-1) * v).sum(dim=1)
        ctx = F.relu(self.out_proj(ctx))
        return self.classifier(ctx)


class MLPNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(512, 256, bias=True)
        self.fc2 = nn.Linear(256, 5, bias=True)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def model_for_name(name: str):
    if name == "GRU":
        return GRUNet()
    if name == "TCN":
        return TCNNet()
    if name == "Attention":
        return AttentionNet()
    if name == "MLP":
        return MLPNet()
    raise ValueError(name)


def param_count_module(m) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def fit_markov_source(labels: np.ndarray, offsets: np.ndarray, onsets: np.ndarray, alpha=MARKOV_SMOOTH_ALPHA):
    labels = np.asarray(labels, dtype=np.int64)
    onsets = np.asarray(onsets, dtype=np.float64)
    counts_trans = np.zeros((5, 5), dtype=np.float64)  # [next, prev]
    marginal = np.zeros(5, dtype=np.float64)
    for si in range(len(offsets) - 1):
        a, b = int(offsets[si]), int(offsets[si + 1])
        if b <= a:
            continue
        y = labels[a:b]
        on = onsets[a:b]
        marginal += np.bincount(y, minlength=5).astype(np.float64)
        if b - a > 1:
            valid = np.abs(np.diff(on) - 30.0) <= 1e-6
            prev = y[:-1][valid]
            nxt = y[1:][valid]
            for p, nx in zip(prev, nxt):
                counts_trans[int(nx), int(p)] += 1.0
    T = (counts_trans + alpha) / (counts_trans.sum(axis=0, keepdims=True) + 5.0 * alpha)
    prior = (marginal + alpha) / (marginal.sum() + 5.0 * alpha)
    return {"T": T.astype(np.float64), "prior": prior.astype(np.float64),
            "counts_trans": counts_trans.astype(np.int64), "alpha": float(alpha)}


def apply_markov_filter(emission_probs, T, prior, offsets, disc_any):
    """First-order causal Markov filter with source transition/prior and emission-prior de-duplication.

    At reset: posterior = emission q_t (no extra transition/prior multiply).
    Otherwise: prior_t = T @ posterior_{t-1}; posterior_t ∝ prior_t * (q_t / source_prior), normalized.
    """
    q = np.asarray(emission_probs, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    prior_src = np.asarray(prior, dtype=np.float64)
    disc = np.asarray(disc_any, dtype=bool)
    out = np.empty_like(q)
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        if e <= s:
            continue
        post = q[s].copy()
        out[s] = post
        for t in range(s + 1, e):
            if disc[t]:
                post = q[t].copy()
            else:
                pri = T @ post
                like = np.clip(q[t], 1e-12, 1.0) / np.clip(prior_src, 1e-12, 1.0)
                z = pri * like
                sz = z.sum()
                if not np.isfinite(sz) or sz <= 0:
                    raise RuntimeError("Markov filter invalid normalization")
                post = z / sz
            out[t] = post
    return out.astype(np.float32)


def hysteresis_grid_predictions(probs, offsets, disc_any, deltas=HYSTERESIS_GRID):
    """Vectorized causal hysteresis over a delta grid; returns int8 (D,N)."""
    p = np.asarray(probs, dtype=np.float64)
    d = np.asarray(deltas, dtype=np.float64)
    D = len(d)
    out = np.empty((D, p.shape[0]), dtype=np.int8)
    disc = np.asarray(disc_any, dtype=bool)
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        if e <= s:
            continue
        states = np.full(D, int(np.argmax(p[s])), dtype=np.int64)
        out[:, s] = states
        for t in range(s + 1, e):
            c = int(np.argmax(p[t]))
            if disc[t]:
                states[:] = c
            else:
                diff = p[t, c] - p[t, states]
                sw = (c != states) & (diff >= d)
                states = np.where(sw, c, states)
            out[:, t] = states
    return out


def exact_two_sided_bootstrap_p(draws: np.ndarray) -> float:
    B = len(draws)
    lo = (np.sum(draws <= 0.0) + 1.0) / (B + 1.0)
    hi = (np.sum(draws >= 0.0) + 1.0) / (B + 1.0)
    return float(min(1.0, 2.0 * min(lo, hi)))


def fcr_fast_from_pred(y_true, y_pred, onsets):
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    p = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    on = np.asarray(onsets, dtype=np.float64).reshape(-1)
    n = len(y)
    if n == 0:
        return 0.0
    valid_edges = np.abs(np.diff(on) - 30.0) <= 1e-6
    tc = np.zeros(n, dtype=bool)
    pc = np.zeros(n, dtype=bool)
    tc[1:] = valid_edges & (y[1:] != y[:-1])
    pc[1:] = valid_edges & (p[1:] != p[:-1])
    true_pos = np.flatnonzero(tc).tolist()
    pred_pos = np.flatnonzero(pc).tolist()
    pred_set = set(pred_pos)
    cands = []
    for t in true_pos:
        for q in (t - 1, t, t + 1):
            if q in pred_set and p[q] == y[t]:
                cands.append((abs(q - t), q - t, t, q))
    cands.sort()
    mt = set(); mp = set()
    for _, _, t, q in cands:
        if t in mt or q in mp:
            continue
        mt.add(t); mp.add(q)
    false = len(pred_pos) - len(mt)
    return float(false / (n * 30.0 / 3600.0))


def holm_adjust(pvals: dict):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    prev = 0.0
    for rank, (k, p) in enumerate(items, start=1):
        adj = min(1.0, max(prev, (m - rank + 1) * float(p)))
        out[k] = float(adj)
        prev = adj
    return out


TRANS_METRICS = (
    "transition_epoch_accuracy",
    "stable_interior_accuracy",
    "stable_interior_state_agreement",
    "exact_transition_recall",
    "exact_transition_precision",
    "one_to_one_recall",
    "pm1_transition_precision",
    "missed_transition_rate",
    "false_changes_per_hour",
    "signed_delay_mean",
    "signed_delay_median",
    "run1_epoch_recall",
    "run1_exact_preservation",
    "run2_epoch_recall",
    "run2_exact_preservation",
)
COUNT_KEYS = (
    "n_epochs", "hours", "true_transitions", "predicted_changes", "matched_events",
    "missed_events", "false_changes", "exact_correct_transitions",
    "stable_interior_count", "run1_count", "run2_count", "delay_minus1", "delay_0", "delay_plus1",
)
MAIN_METRICS = (
    "primary_subject_macro_f1", "fixed5_subject_macro_f1", "balanced_accuracy", "accuracy", "nll",
    "per_stage_f1_W", "per_stage_f1_N1", "per_stage_f1_N2", "per_stage_f1_N3", "per_stage_f1_R",
) + TRANS_METRICS


def transition_metrics_from_match(tr: dict):
    pred_changes = int(tr["predicted_changes"])
    exact = int(tr["exact_correct_transitions"])
    matched = int(tr["matched_events"])
    out = dict(tr)
    out["exact_transition_precision"] = float(exact / pred_changes) if pred_changes > 0 else float("nan")
    out["pm1_transition_precision"] = float(matched / pred_changes) if pred_changes > 0 else float("nan")
    return out


def primary_val_score(probs, labels, offsets):
    pred = np.asarray(probs).argmax(1).astype(np.int64)
    vals = []
    for si in range(len(offsets) - 1):
        a, b = int(offsets[si]), int(offsets[si + 1])
        vals.append(A.subject_metrics_bundle(labels[a:b], pred[a:b], probs[a:b])["primary_subject_macro_f1"])
    return float(np.mean(vals))


def per_participant_metrics(probs, labels, offsets, onsets):
    npart = len(offsets) - 1
    pred = np.asarray(probs).argmax(axis=1).astype(np.int64)
    metric_arr = {m: np.full(npart, np.nan, dtype=np.float64) for m in MAIN_METRICS}
    count_arr = {m: np.zeros(npart, dtype=np.float64) for m in COUNT_KEYS}
    for i in range(npart):
        a, b = int(offsets[i]), int(offsets[i + 1])
        y = labels[a:b].astype(np.int64)
        p = pred[a:b]
        pr = probs[a:b]
        bundle = A.subject_metrics_bundle(y, p, pr)
        metric_arr["primary_subject_macro_f1"][i] = bundle["primary_subject_macro_f1"]
        metric_arr["fixed5_subject_macro_f1"][i] = bundle["fixed5_subject_macro_f1"]
        metric_arr["balanced_accuracy"][i] = bundle["balanced_accuracy"]
        metric_arr["accuracy"][i] = bundle["accuracy"]
        metric_arr["nll"][i] = bundle["nll"]
        for c, code in enumerate(STAGE_CODES):
            metric_arr[f"per_stage_f1_{code}"][i] = (
                bundle["per_class_f1"][c] if c in bundle["eligible_classes"] else np.nan)
        tr = transition_metrics_from_match(A.match_transitions(y, p, onsets[a:b]))
        for k in TRANS_METRICS:
            metric_arr[k][i] = float(tr[k]) if tr[k] is not None else np.nan
        for k in COUNT_KEYS:
            count_arr[k][i] = float(tr[k])
    return metric_arr, count_arr


def per_participant_hard_metrics(pred, probs_for_nll, labels, offsets, onsets):
    npart = len(offsets) - 1
    out = {m: np.full(npart, np.nan, dtype=np.float64) for m in MAIN_METRICS}
    counts = {m: np.zeros(npart, dtype=np.float64) for m in COUNT_KEYS}
    for i in range(npart):
        a, b = int(offsets[i]), int(offsets[i + 1])
        y = labels[a:b].astype(np.int64)
        p = pred[a:b].astype(np.int64)
        bundle = A.subject_metrics_bundle(y, p, probs_for_nll[a:b])
        out["primary_subject_macro_f1"][i] = bundle["primary_subject_macro_f1"]
        out["fixed5_subject_macro_f1"][i] = bundle["fixed5_subject_macro_f1"]
        out["balanced_accuracy"][i] = bundle["balanced_accuracy"]
        out["accuracy"][i] = bundle["accuracy"]
        out["nll"][i] = bundle["nll"]
        for c, code in enumerate(STAGE_CODES):
            out[f"per_stage_f1_{code}"][i] = bundle["per_class_f1"][c] if c in bundle["eligible_classes"] else np.nan
        tr = transition_metrics_from_match(A.match_transitions(y, p, onsets[a:b]))
        for k in TRANS_METRICS:
            out[k][i] = float(tr[k]) if tr[k] is not None else np.nan
        for k in COUNT_KEYS:
            counts[k][i] = float(tr[k])
    return out, counts


def bootstrap_ci_and_draws(vec, boot_idx):
    vec = np.asarray(vec, dtype=np.float64)
    if np.all(np.isnan(vec)):
        return None, None, np.full(len(boot_idx), np.nan)
    if not np.any(np.isnan(vec)):
        draws = vec[boot_idx].mean(axis=1)
    else:
        mask = ~np.isnan(vec)
        vals = np.where(mask, vec, 0.0)
        cnt = mask.astype(np.float64)
        s = vals[boot_idx].sum(axis=1)
        c = cnt[boot_idx].sum(axis=1)
        draws = np.where(c > 0, s / np.maximum(c, 1.0), np.nan)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(lo), float(hi), draws


def summarize_values(run_keys, arr_by_run, boot_idx):
    mat = np.stack([arr_by_run[r] for r in run_keys], axis=0)
    with np.errstate(all="ignore"):
        pmean = np.nanmean(mat, axis=0)
        point = float(np.nanmean(pmean)) if not np.all(np.isnan(pmean)) else None
        lo, hi, draws = bootstrap_ci_and_draws(pmean, boot_idx)
        fin = pmean[~np.isnan(pmean)]
        pos = int(np.sum(fin > 1e-12))
        neg = int(np.sum(fin < -1e-12))
        tie = int(np.sum(np.abs(fin) <= 1e-12))
        q = None
        if len(fin) > 0:
            q = {"min": float(np.min(fin)), "q25": float(np.percentile(fin, 25)),
                 "median": float(np.median(fin)), "q75": float(np.percentile(fin, 75)),
                 "max": float(np.max(fin))}
        seed_vals = {}
        for ps in PROBE_SEEDS:
            rows = [i for i, r in enumerate(run_keys) if r[1] == ps]
            sub = mat[rows]
            seed_vals[str(ps)] = float(np.nanmean(sub)) if not np.all(np.isnan(sub)) else None
        ckpt_vals = {}
        for ck in CHECKPOINT_SEEDS:
            rows = [i for i, r in enumerate(run_keys) if r[0] == ck]
            sub = mat[rows]
            ckpt_vals[str(ck)] = float(np.nanmean(sub)) if not np.all(np.isnan(sub)) else None
    fs = [v for v in seed_vals.values() if v is not None]
    fc = [v for v in ckpt_vals.values() if v is not None]
    return {
        "point": point, "ci_low": lo, "ci_high": hi,
        "positive_participants": pos, "negative_participants": neg, "tie_participants": tie,
        "participant_quantiles": q,
        "seed_values": seed_vals, "checkpoint_values": ckpt_vals,
        "seed_min": float(min(fs)) if fs else None, "seed_max": float(max(fs)) if fs else None,
        "checkpoint_min": float(min(fc)) if fc else None, "checkpoint_max": float(max(fc)) if fc else None,
    }


def summarize_contrast(run_keys, arr_a, arr_b, boot_idx):
    mat = np.stack([arr_a[r] - arr_b[r] for r in run_keys], axis=0)
    with np.errstate(all="ignore"):
        pmean = np.nanmean(mat, axis=0)
        point = float(np.nanmean(pmean)) if not np.all(np.isnan(pmean)) else None
        lo, hi, draws = bootstrap_ci_and_draws(pmean, boot_idx)
        fin = pmean[~np.isnan(pmean)]
        pos = int(np.sum(fin > 1e-12))
        neg = int(np.sum(fin < -1e-12))
        tie = int(np.sum(np.abs(fin) <= 1e-12))
        q = None
        if len(fin) > 0:
            q = {"min": float(np.min(fin)), "q25": float(np.percentile(fin, 25)),
                 "median": float(np.median(fin)), "q75": float(np.percentile(fin, 75)),
                 "max": float(np.max(fin))}
        p_two = exact_two_sided_bootstrap_p(draws[~np.isnan(draws)]) if np.any(~np.isnan(draws)) else None
        seed_vals = {}
        for ps in PROBE_SEEDS:
            rows = [i for i, r in enumerate(run_keys) if r[1] == ps]
            sub = mat[rows]
            seed_vals[str(ps)] = float(np.nanmean(sub)) if not np.all(np.isnan(sub)) else None
        ckpt_vals = {}
        for ck in CHECKPOINT_SEEDS:
            rows = [i for i, r in enumerate(run_keys) if r[0] == ck]
            sub = mat[rows]
            ckpt_vals[str(ck)] = float(np.nanmean(sub)) if not np.all(np.isnan(sub)) else None
    fs = [v for v in seed_vals.values() if v is not None]
    fc = [v for v in ckpt_vals.values() if v is not None]
    return {
        "delta": point, "ci_low": lo, "ci_high": hi,
        "positive_participants": pos, "negative_participants": neg, "tie_participants": tie,
        "participant_quantiles": q, "p_two_sided_bootstrap": p_two,
        "seed_values": seed_vals, "checkpoint_values": ckpt_vals,
        "seed_min": float(min(fs)) if fs else None, "seed_max": float(max(fs)) if fs else None,
        "checkpoint_min": float(min(fc)) if fc else None, "checkpoint_max": float(max(fc)) if fc else None,
    }


def transition_error_decomposition(y_true, y_pred, onsets):
    """Counts by ordered previous->current true stage pair; correct vs incorrect persistence vs other."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    on = np.asarray(onsets, dtype=np.float64).reshape(-1)
    res = {}
    for a in range(5):
        for b in range(5):
            res[f"{STAGE_CODES[a]}->{STAGE_CODES[b]}"] = {"total": 0, "correct": 0,
                                                           "incorrect_persistence": 0, "other_error": 0}
    n = len(yt)
    if n <= 1:
        return res
    valid = np.abs(np.diff(on) - 30.0) <= 1e-6
    for t in np.flatnonzero(valid):
        a = int(yt[t]); b = int(yt[t + 1]); p = int(yp[t + 1])
        key = f"{STAGE_CODES[a]}->{STAGE_CODES[b]}"
        d = res[key]
        d["total"] += 1
        if p == b:
            d["correct"] += 1
        elif a != b and p == a:
            d["incorrect_persistence"] += 1
        else:
            d["other_error"] += 1
    return res

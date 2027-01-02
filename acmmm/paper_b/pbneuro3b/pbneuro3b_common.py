#!/usr/bin/env python3
"""PB-NEURO-3B frozen constants, causal latent predictors, relative geometry, and probe helpers."""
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
_3A = _PB / "pbneuro3a"
_CMJ0A = _PB / "cmj0a"
_CMJ0B = _PB / "cmj0b"
for _p in (str(_1A), str(_1B), str(_2B), str(_2C), str(_3A), str(_CMJ0A), str(_CMJ0B)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pbneuro1a_common as A1  # noqa: E402
import pbneuro1b_common as B1  # noqa: E402
import pbneuro2b_common as P2B  # noqa: E402
import pbneuro2c_common as P2C  # noqa: E402
import pbneuro3a_common as P3A  # noqa: E402

PRIVATE_BASE = A1.PRIVATE_BASE
PRIVATE_OUT = PRIVATE_BASE / "pbneuro3b"
ONEA_PRIVATE = A1.PRIVATE_OUT
TWOC_PRIVATE = P2C.PRIVATE_OUT
THREEA_PRIVATE = P3A.PRIVATE_OUT
PUBLIC_OUT = _HERE

CHECKPOINT_SEEDS = P2C.CHECKPOINT_SEEDS  # (2027, 2028, 2029)
PROBE_SEEDS = P2C.PROBE_SEEDS            # (42, 1027, 3407, 67, 666)
MODALITIES = P2C.MODALITIES              # ("EEG", "EOG", "EMG", "ECG")
STAGE_CODES = P2C.STAGE_CODES            # ("W", "N1", "N2", "N3", "R")
EXPERT_FAMILIES = ("GRU", "TCN")
NUM_MODS = 4
EMB_DIM = 128
NUM_FOLDS = 3

# Stage 1 causal latent prediction constants
K_LIST = (1, 4, 8, 16)
PRIMARY_K = 8
MAX_K = 16
PREDICTOR_NAMES = ("P0_persistence", "P1_hist_mean", "P2_ridge", "P3_mod_gru", "P4_shared_gru")
RIDGE_ALPHAS = (10.0, 100.0, 1000.0, 10000.0)
P3_HIDDEN = 64   # 4 * (3*(129*64 + 64*64 + 128) + 64*128 + 128) = 183,040
P4_HIDDEN = 80   # 3*(516*80 + 80*80 + 160) + 4*(80*128 + 128) = 184,992
P3_PARAM_COUNT = 4 * (3 * (129 * P3_HIDDEN + P3_HIDDEN * P3_HIDDEN + 2 * P3_HIDDEN) + (P3_HIDDEN * EMB_DIM + EMB_DIM))
P4_PARAM_COUNT = (3 * (516 * P4_HIDDEN + P4_HIDDEN * P4_HIDDEN + 2 * P4_HIDDEN) + 4 * (P4_HIDDEN * EMB_DIM + EMB_DIM))
PRED_TRAIN_CFG = {
    "optimizer": "AdamW",
    "lr": 1e-3,
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "weight_decay": 1e-4,
    "batch_size": 512,
    "max_epochs": 15,
    "loss": "smooth_l1_beta_1.0",
    "beta": 1.0,
    "amp_tf32": False,
}
NORM_EPS = 1e-6
COS_EPS = 1e-8

# Stage 3 paired relative geometry constants
NUM_ANCHORS = 128
ANCHOR_DRAW_SEEDS = (1001, 1002, 1003)
PRIMARY_ANCHOR_SEED = 1001
SHUFFLE_ANCHOR_SEED = 2001
STAGE_PERM_SEED = 3001
MOD_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
MOD_PAIR_NAMES = ("EEG_EOG", "EEG_EMG", "EEG_ECG", "EOG_EMG", "EOG_ECG", "EMG_ECG")

# Stage 4 downstream probe feature layout (padded to 140 dims for exact capacity matching)
FUSED_CONF_DIM = 61       # [0:61]   exact 3A fused confidence block
DIS_CONF_DIM = 21         # [61:82]  exact 2C dis_conf slice [56:77]
DIFF_NORM_DIM = 20        # [82:102] diff(16) + curr_norm(4)
INNOV_DIM = 16            # [102:118] predictive innovation(16)
REL_AGREE_DIM = 6         # [118:124] paired delta_r (F3) or shuffled-anchor (F4)
SIGNED_PCA_DIM = 16       # [124:140] source-only PCA-16 of signed residuals (F5)
PROBE_TOTAL_DIM = FUSED_CONF_DIM + DIS_CONF_DIM + DIFF_NORM_DIM + INNOV_DIM + REL_AGREE_DIM + SIGNED_PCA_DIM  # 140

SLICE_F0 = slice(0, 82)
SLICE_DIFF = slice(82, 102)
SLICE_INNOV = slice(102, 118)
SLICE_REL = slice(118, 124)
SLICE_SIGNED = slice(124, 140)

PROBE_H1 = 64
PROBE_H2 = 32
PROBE_STAGE_PARAMS = (PROBE_TOTAL_DIM * PROBE_H1 + PROBE_H1) + (PROBE_H1 * PROBE_H2 + PROBE_H2) + (PROBE_H2 * 5 + 5)
PROBE_BIN_PARAMS = (PROBE_TOTAL_DIM * PROBE_H1 + PROBE_H1) + (PROBE_H1 * PROBE_H2 + PROBE_H2) + (PROBE_H2 * 1 + 1)

PROBE_ARMS = ("F0", "F1", "F2", "F3", "F4", "F5")
PROBE_TRAIN_CFG = {
    "optimizer": "AdamW",
    "lr": 1e-3,
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "weight_decay": 1e-4,
    "batch_size": 512,
    "max_epochs": 20,
    "amp_tf32": False,
}

PRIMARY_CONTRAST = ("F3", "F1")
KEY_CONTRASTS = (("F2", "F1"), ("F3", "F2"), ("F3", "F4"))
SECONDARY_CONTRASTS = (("F1", "F0"), ("F5", "F1"), ("F3", "F5"), ("F3", "F0"), ("F4", "F2"))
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


def verify_protocol_3b(proto_path: Path | None = None) -> dict:
    pp = Path(proto_path) if proto_path is not None else (PUBLIC_OUT / "PB_NEURO3B_PROTOCOL_FROZEN.json")
    proto = json.loads(pp.read_text())
    if proto.get("schema") != "pbneuro3b-protocol-frozen-v1":
        raise RuntimeError("unexpected 3B protocol schema")
    if proto.get("status") != "FROZEN_BEFORE_TRAINING_SELECTION_SCORING":
        raise RuntimeError("3B protocol not frozen before execution")
    for rel, exp in proto.get("code_hashes", {}).items():
        p = _REPO / rel
        if not p.is_file() or sha256_file(p) != exp:
            raise RuntimeError(f"frozen 3B code hash mismatch: {rel}")
    return proto


def fit_mod_std(emb: np.ndarray, idx: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Source-only standardization stats (4, 128) float64."""
    x = emb if idx is None else emb[idx]
    xf = np.asarray(x, dtype=np.float64)
    mean = np.mean(xf, axis=0)
    std = np.sqrt(np.mean((xf - mean[None, :, :]) ** 2, axis=0))
    std = np.maximum(std, NORM_EPS)
    return mean, std


def apply_mod_std(emb: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((np.asarray(emb, dtype=np.float64) - mean[None, :, :]) / np.maximum(std, NORM_EPS)[None, :, :]).astype(np.float32)


def build_causal_history_arrays(
    z: np.ndarray,
    offsets: np.ndarray,
    disc_mod: np.ndarray,
    K: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal past-only lag sequences t-K:t-1 for each epoch t.

    Returns:
      hist_z: (N, K, 4, 128) float32, ordered chronologically [t-K, ..., t-1]
      hist_avail: (N, K, 4) float32, 1.0 iff lag is valid and contiguous without discontinuity
      has_any_hist: (N, 4) uint8, 1 iff lag t-1 is valid (at least 1 contiguous past epoch)
    Rule: at epoch t, modality m discontinuity disc_mod[t, m]==1 breaks continuity with t-1,
    so modality m has cold start at t (all lags unavailable). Future epochs never touched.
    """
    N = z.shape[0]
    assert z.shape == (N, NUM_MODS, EMB_DIM)
    hist_z = np.zeros((N, K, NUM_MODS, EMB_DIM), dtype=np.float32)
    hist_avail = np.zeros((N, K, NUM_MODS), dtype=np.float32)
    disc_b = np.asarray(disc_mod, dtype=bool)
    n_subj = len(offsets) - 1
    for si in range(n_subj):
        s, e = int(offsets[si]), int(offsets[si + 1])
        run_start = np.full(NUM_MODS, s, dtype=np.int64)
        for t in range(s, e):
            for m in range(NUM_MODS):
                if t == s or disc_b[t, m]:
                    run_start[m] = t
                # Available past epochs are [run_start[m], ..., t-1]
                n_prev = t - int(run_start[m])
                use = min(n_prev, K)
                if use > 0:
                    # place lag use..1 into slots K-use..K-1 (chronological)
                    hist_z[t, K - use:K, m, :] = z[t - use:t, m, :]
                    hist_avail[t, K - use:K, m] = 1.0
    has_any_hist = (hist_avail[:, K - 1, :] > 0.5).astype(np.uint8)
    return hist_z, hist_avail, has_any_hist


def build_common_support_mask(offsets: np.ndarray, disc_mod: np.ndarray, K: int = MAX_K) -> np.ndarray:
    """True iff all K contiguous predecessors exist in all 4 modalities."""
    N = int(offsets[-1])
    disc_b = np.asarray(disc_mod, dtype=bool)
    ok = np.zeros(N, dtype=bool)
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        run_start = np.full(NUM_MODS, s, dtype=np.int64)
        for t in range(s, e):
            min_prev = K + 1
            for m in range(NUM_MODS):
                if t == s or disc_b[t, m]:
                    run_start[m] = t
                n_prev = t - int(run_start[m])
                if n_prev < min_prev:
                    min_prev = n_prev
            if min_prev >= K:
                ok[t] = True
    return ok


def predict_p0_persistence(hist_z: np.ndarray, hist_avail: np.ndarray) -> np.ndarray:
    """P0: previous-epoch persistence z_m(t-1)."""
    K = hist_z.shape[1]
    return (hist_z[:, K - 1, :, :] * hist_avail[:, K - 1, :, None]).astype(np.float32)


def predict_p1_hist_mean(hist_z: np.ndarray, hist_avail: np.ndarray) -> np.ndarray:
    """P1: historical mean over available contiguous lags in t-K:t-1."""
    w = hist_avail[:, :, :, None]
    num = np.sum(hist_z * w, axis=1)
    den = np.sum(w, axis=1)
    return np.where(den > 0.5, num / np.maximum(den, 1.0), 0.0).astype(np.float32)


def fit_ridge_mod(X: np.ndarray, Y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form Ridge regression with intercept: Y ~= X @ W + b."""
    Xf = np.asarray(X, dtype=np.float64)
    Yf = np.asarray(Y, dtype=np.float64)
    xm = Xf.mean(axis=0)
    ym = Yf.mean(axis=0)
    Xc = Xf - xm
    Yc = Yf - ym
    d = Xc.shape[1]
    A = Xc.T @ Xc
    A[np.arange(d), np.arange(d)] += float(alpha)
    B = Xc.T @ Yc
    W = np.linalg.solve(A, B)
    b = ym - xm @ W
    return W.astype(np.float32), b.astype(np.float32)


def eval_ridge_mod(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (X @ W + b[None, :]).astype(np.float32)


class ModalityCausalGRU(nn.Module):
    """P3: 4 independent modality-specific causal GRUs predicting z_m(t) from t-K:t-1."""

    def __init__(self, hidden: int = P3_HIDDEN):
        super().__init__()
        self.grus = nn.ModuleList([nn.GRU(EMB_DIM + 1, hidden, num_layers=1, batch_first=True) for _ in range(NUM_MODS)])
        self.heads = nn.ModuleList([nn.Linear(hidden, EMB_DIM) for _ in range(NUM_MODS)])

    def forward(self, hist_z: torch.Tensor, hist_avail: torch.Tensor) -> torch.Tensor:
        # hist_z: (B, K, 4, 128), hist_avail: (B, K, 4)
        outs = []
        for m in range(NUM_MODS):
            xm = torch.cat([hist_z[:, :, m, :], hist_avail[:, :, m:m + 1]], dim=-1)
            h, _ = self.grus[m](xm)
            outs.append(self.heads[m](h[:, -1, :]))
        return torch.stack(outs, dim=1)  # (B, 4, 128)


class SharedMultimodalCausalGRU(nn.Module):
    """P4: Shared multimodal causal GRU with separate modality heads."""

    def __init__(self, hidden: int = P4_HIDDEN):
        super().__init__()
        self.gru = nn.GRU(NUM_MODS * (EMB_DIM + 1), hidden, num_layers=1, batch_first=True)
        self.heads = nn.ModuleList([nn.Linear(hidden, EMB_DIM) for _ in range(NUM_MODS)])

    def forward(self, hist_z: torch.Tensor, hist_avail: torch.Tensor) -> torch.Tensor:
        B, K, _, _ = hist_z.shape
        x = torch.cat([hist_z, hist_avail.unsqueeze(-1)], dim=-1).reshape(B, K, NUM_MODS * (EMB_DIM + 1))
        h, _ = self.gru(x)
        last = h[:, -1, :]
        outs = [self.heads[m](last) for m in range(NUM_MODS)]
        return torch.stack(outs, dim=1)  # (B, 4, 128)


def effective_rank(X: np.ndarray) -> float:
    """Roy-Vetterli effective rank exp(entropy(normalized singular values))."""
    Xf = np.asarray(X, dtype=np.float64)
    Xf = Xf - Xf.mean(axis=0, keepdims=True)
    if Xf.shape[0] < 2:
        return 0.0
    s = np.linalg.svd(Xf, compute_uv=False)
    s = s[s > 1e-12]
    if s.size == 0:
        return 0.0
    p = s / np.sum(s)
    ent = -np.sum(p * np.log(p))
    return float(math.exp(ent))


def cosine_rows(a: np.ndarray, b: np.ndarray, eps: float = COS_EPS) -> np.ndarray:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    den = na * nb
    dot = np.sum(a * b, axis=-1)
    return np.where(den > eps, dot / np.maximum(den, eps), 0.0).astype(np.float32)


def compute_innovation_stats(e_tr: np.ndarray, mask_tr: np.ndarray) -> dict[str, np.ndarray]:
    """Training-only residual statistics per modality."""
    mu_norm = np.zeros(NUM_MODS, dtype=np.float64)
    std_norm = np.ones(NUM_MODS, dtype=np.float64)
    mu_e = np.zeros((NUM_MODS, EMB_DIM), dtype=np.float64)
    var_e = np.ones((NUM_MODS, EMB_DIM), dtype=np.float64)
    for m in range(NUM_MODS):
        ok = mask_tr[:, m].astype(bool)
        em = e_tr[ok, m, :].astype(np.float64)
        norms = np.linalg.norm(em, axis=1)
        mu_norm[m] = float(np.mean(norms))
        std_norm[m] = max(float(np.std(norms)), NORM_EPS)
        mu_e[m] = np.mean(em, axis=0)
        var_e[m] = np.maximum(np.var(em, axis=0), NORM_EPS ** 2)
    return {"mu_norm": mu_norm, "std_norm": std_norm, "mu_e": mu_e, "var_e": var_e}


def compute_innovation_features(
    z: np.ndarray,
    zhat: np.ndarray,
    mask: np.ndarray,
    stats: dict[str, np.ndarray],
) -> np.ndarray:
    """Compute 16-d innovation features: 4 mods x [res_norm, cos_disc, norm_z, std_mse_z]."""
    N = z.shape[0]
    out = np.zeros((N, NUM_MODS * 4), dtype=np.float32)
    for m in range(NUM_MODS):
        ok = mask[:, m].astype(np.float32)
        em = (z[:, m, :] - zhat[:, m, :]).astype(np.float64)
        rn = np.linalg.norm(em, axis=1)
        cos_sim = cosine_rows(z[:, m, :], zhat[:, m, :]).astype(np.float64)
        cos_disc = 1.0 - cos_sim
        nz = (rn - stats["mu_norm"][m]) / stats["std_norm"][m]
        std_mse = np.mean(((em - stats["mu_e"][m][None, :]) ** 2) / stats["var_e"][m][None, :], axis=1)
        smz = np.log1p(np.maximum(std_mse, 0.0))
        base = m * 4
        out[:, base + 0] = (rn * ok).astype(np.float32)
        out[:, base + 1] = (cos_disc * ok).astype(np.float32)
        out[:, base + 2] = (np.clip(nz, -10.0, 10.0) * ok).astype(np.float32)
        out[:, base + 3] = (np.clip(smz, 0.0, 10.0) * ok).astype(np.float32)
    return out


def select_paired_anchors(
    subject_ids: list[str],
    offsets: np.ndarray,
    valid_mask: np.ndarray,
    allowed_subjects: list[str],
    n_anchors: int = NUM_ANCHORS,
    seed: int = PRIMARY_ANCHOR_SEED,
) -> np.ndarray:
    """Select n_anchors deterministic, approximately participant-balanced, outcome-independent epoch indices.

    Identical anchor epoch identities across all 4 modalities. Strictly inside allowed_subjects.
    """
    allowed = sorted(set(allowed_subjects))
    sid_to_idx = {sid: i for i, sid in enumerate(subject_ids)}
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    perm_sids = [allowed[int(i)] for i in rng.permutation(len(allowed))]

    # Collect valid epochs per allowed participant
    cand_by_sid = {}
    for sid in perm_sids:
        si = sid_to_idx[sid]
        a, b = int(offsets[si]), int(offsets[si + 1])
        v = np.where(valid_mask[a:b])[0] + a
        if len(v) > 0:
            cand_by_sid[sid] = v

    elig_sids = [s for s in perm_sids if s in cand_by_sid]
    if len(elig_sids) == 0:
        raise RuntimeError("no eligible anchor participants")

    base = n_anchors // len(elig_sids)
    rem = n_anchors % len(elig_sids)
    chosen = []
    for k, sid in enumerate(elig_sids):
        need = base + (1 if k < rem else 0)
        if need == 0:
            continue
        v = cand_by_sid[sid]
        if need >= len(v):
            chosen.append(v)
        else:
            # Deterministic evenly spaced + seeded phase offset
            phase = int(rng.integers(0, len(v)))
            pos = np.round(np.linspace(0, len(v) - 1, need, endpoint=False)).astype(np.int64)
            pos = (pos + phase) % len(v)
            chosen.append(np.sort(v[pos]))
    idx = np.sort(np.concatenate(chosen).astype(np.int64))
    if len(idx) > n_anchors:
        idx = idx[:n_anchors]
    return idx


def compute_relative_repr(z: np.ndarray, anchors_z: np.ndarray) -> np.ndarray:
    """Compute r_m(z) = [cos(z, a_m1), ..., cos(z, a_mA)] for all 4 modalities.

    z: (N, 4, 128), anchors_z: (A, 4, 128) -> (N, 4, A) float32
    """
    N = z.shape[0]
    A = anchors_z.shape[0]
    out = np.zeros((N, NUM_MODS, A), dtype=np.float32)
    for m in range(NUM_MODS):
        zm = z[:, m, :].astype(np.float32)
        am = anchors_z[:, m, :].astype(np.float32)
        zn = np.linalg.norm(zm, axis=1, keepdims=True)
        an = np.linalg.norm(am, axis=1, keepdims=True)
        zu = np.where(zn > COS_EPS, zm / np.maximum(zn, COS_EPS), 0.0)
        au = np.where(an > COS_EPS, am / np.maximum(an, COS_EPS), 0.0)
        out[:, m, :] = (zu @ au.T).astype(np.float32)
    return out


def compute_pairwise_rel_agreement(
    delta_r: np.ndarray,
    eps: float = COS_EPS,
) -> tuple[np.ndarray, int]:
    """Compute 6 pairwise cross-modal cosine agreements between delta_r vectors.

    delta_r: (N, 4, A) -> (N, 6) float32, plus count of near-zero pair norms.
    """
    N = delta_r.shape[0]
    out = np.zeros((N, len(MOD_PAIRS)), dtype=np.float32)
    norms = np.linalg.norm(delta_r, axis=2)  # (N, 4)
    near_zero = 0
    for pi, (i, j) in enumerate(MOD_PAIRS):
        den = norms[:, i] * norms[:, j]
        dot = np.sum(delta_r[:, i, :] * delta_r[:, j, :], axis=1)
        bad = den <= eps
        near_zero += int(np.sum(bad))
        out[:, pi] = np.where(bad, 0.0, dot / np.maximum(den, eps)).astype(np.float32)
    return out, near_zero


def compute_shuffled_anchor_agreement(
    r_z: np.ndarray,
    r_zhat: np.ndarray,
    seed: int = SHUFFLE_ANCHOR_SEED,
    eps: float = COS_EPS,
) -> np.ndarray:
    """Independently permute anchor correspondence per modality before computing pairwise cosine."""
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    A = r_z.shape[2]
    dr_shuf = np.zeros_like(r_z)
    for m in range(NUM_MODS):
        perm = rng.permutation(A)
        dr_shuf[:, m, :] = (r_z[:, m, perm] - r_zhat[:, m, perm]).astype(np.float32)
    agree, _ = compute_pairwise_rel_agreement(dr_shuf, eps=eps)
    return agree


def fit_signed_pca(e_tr: np.ndarray, valid_tr: np.ndarray, n_comp: int = SIGNED_PCA_DIM) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Source-only SVD/PCA projection of flattened signed residuals (N, 512) -> (N, n_comp)."""
    ok = np.all(valid_tr.astype(bool), axis=1)
    X = e_tr[ok].reshape(-1, NUM_MODS * EMB_DIM).astype(np.float64)
    mu = X.mean(axis=0)
    Xc = X - mu
    std = np.maximum(Xc.std(axis=0), NORM_EPS)
    Xs = Xc / std
    _, _, vt = np.linalg.svd(Xs, full_matrices=False)
    V = vt[:n_comp].T.astype(np.float32)  # (512, n_comp)
    return mu.astype(np.float32), std.astype(np.float32), V


def apply_signed_pca(e: np.ndarray, mu: np.ndarray, std: np.ndarray, V: np.ndarray) -> np.ndarray:
    X = e.reshape(e.shape[0], NUM_MODS * EMB_DIM).astype(np.float32)
    Xs = (X - mu[None, :]) / std[None, :]
    return np.clip(Xs @ V, -10.0, 10.0).astype(np.float32)


def build_probe_features(
    fused_conf: np.ndarray,
    dis_conf_2c: np.ndarray,
    diff_norm_feats: np.ndarray,
    innov_feats: np.ndarray,
    rel_agree_paired: np.ndarray,
    rel_agree_shuf: np.ndarray,
    signed_pca_feats: np.ndarray,
    arm: str,
) -> np.ndarray:
    """Build padded 140-d probe features with strict arm masking."""
    N = fused_conf.shape[0]
    x = np.zeros((N, PROBE_TOTAL_DIM), dtype=np.float32)
    x[:, 0:61] = fused_conf
    x[:, 61:82] = dis_conf_2c
    if arm in ("F1", "F2", "F3", "F4", "F5"):
        x[:, SLICE_DIFF] = diff_norm_feats
    if arm in ("F2", "F3", "F4"):
        x[:, SLICE_INNOV] = innov_feats
    if arm == "F3":
        x[:, SLICE_REL] = rel_agree_paired
    elif arm == "F4":
        x[:, SLICE_REL] = rel_agree_shuf
    elif arm == "F5":
        x[:, SLICE_SIGNED] = signed_pca_feats
    return x


class ProbeMLP(nn.Module):
    """Compact matched-capacity lightweight probe for F0..F5."""

    def __init__(self, in_dim: int = PROBE_TOTAL_DIM, out_dim: int = 5, h1: int = PROBE_H1, h2: int = PROBE_H2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1, bias=True)
        self.fc2 = nn.Linear(h1, h2, bias=True)
        self.out = nn.Linear(h2, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(F.relu(self.fc2(F.relu(self.fc1(x)))))


def binary_metrics(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    """Compute AUROC, AUPRC, Brier, NLL for binary diagnostics (pure numpy)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    n = len(y)
    n_pos = int(np.sum(y == 1))
    n_neg = n - n_pos
    brier = float(np.mean((p - y) ** 2))
    nll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1.0 - p)))
    if n_pos == 0 or n_neg == 0:
        return {"auroc": float("nan"), "auprc": float("nan"), "brier": brier, "nll": nll, "pos_rate": float(n_pos / max(n, 1)), "n": n}
    # AUROC via rank statistic
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    # Handle ties with average rank
    p_sorted = p[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and p_sorted[j] == p_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    u = float(np.sum(ranks[y == 1])) - n_pos * (n_pos + 1) / 2.0
    auroc = u / (n_pos * n_neg)
    # AUPRC via step-wise average precision
    desc = np.argsort(-p, kind="mergesort")
    y_desc = y[desc]
    tp = np.cumsum(y_desc)
    prec = tp / np.arange(1, n + 1, dtype=np.float64)
    auprc = float(np.sum(prec * y_desc) / n_pos)
    return {"auroc": float(auroc), "auprc": float(auprc), "brier": brier, "nll": nll, "pos_rate": float(n_pos / n), "n": n}

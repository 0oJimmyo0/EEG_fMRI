#!/usr/bin/env python3
"""PB-NEURO-2C frozen constants, nested splits, temperature scaling, feature masks, and helpers."""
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
_CMJ0A = _PB / "cmj0a"
_CMJ0B = _PB / "cmj0b"
for _p in (str(_1A), str(_1B), str(_2B), str(_CMJ0A), str(_CMJ0B)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pbneuro1a_common as A  # noqa: E402
import pbneuro1b_common as B  # noqa: E402
import pbneuro2b_common as P2B  # noqa: E402

# --- Paths ---
PRIVATE_BASE = A.PRIVATE_BASE
PRIVATE_OUT = PRIVATE_BASE / "pbneuro2c"
ONEA_PRIVATE = A.PRIVATE_OUT
PUBLIC_OUT = _HERE

# --- Constants ---
MODALITIES = P2B.MODALITIES  # ("EEG", "EOG", "EMG", "ECG")
CHECKPOINT_SEEDS = P2B.CHECKPOINT_SEEDS  # (2027, 2028, 2029)
PROBE_SEEDS = P2B.PROBE_SEEDS  # (42, 1027, 3407, 67, 666)
STAGE_CODES = P2B.STAGE_CODES
EXPERT_FAMILIES = ("GRU", "TCN")
MODALITY_HEADS = MODALITIES
NUM_FOLDS = 3
OUTER_FOLD_SEED = P2B.FOLD_SPLIT_SEED  # 20270202 (matches 2B outer split)
INNER_SPLIT_SEED_BASE = 20270300
INNER_VAL_COUNT = 15  # 45 inner-train / 15 inner-val within each 60-participant outer train fold

# Reuse 1B expert optimizer & max-epoch recipes (early stopping restored!)
EXPERT_NEURAL_CFG = dict(B.NEURAL_CFG)  # AdamW lr=1e-3 wd=1e-4 bs=256 max_epochs=20
EXPERT_LINEAR_CFG = dict(A.TRAIN_CFG)   # AdamW lr=1e-3 wd=1e-4 bs=512 max_epochs=30

# Gate & feature dimensions (exact 2B parity)
FUSED_DIM = P2B.FUSED_DIM  # 36
MM_EXTRA_DIM = P2B.MM_EXTRA_DIM  # 65
TOTAL_FEAT_DIM = P2B.TOTAL_FEAT_DIM  # 101
GATE_PARAM_COUNT = P2B.GATE_PARAM_COUNT  # 8674
CORR_TRAIN_CFG = dict(P2B.CORR_TRAIN_CFG)

# Feature ownership slices inside the 101-d vector
SLICE_FUSED = slice(0, 36)
SLICE_PROBS = slice(36, 56)       # 20: pM (4x5)
SLICE_CONF_M = slice(56, 60)      # 4: confM
SLICE_ENT_M = slice(60, 64)       # 4: entM
SLICE_TV_MC = slice(64, 68)       # 4: tv(M, C)
SLICE_TV_MH = slice(68, 72)       # 4: tv(M, H)
SLICE_CROSS = slice(72, 77)       # 5: [mean_pair_tv, mod_var_sum, frac_agree_C, frac_agree_H, pair_argmax_agree]
SLICE_TV_MPREV = slice(77, 81)    # 4: tv(M_t, M_{t-1})
SLICE_DCONF_M = slice(81, 85)     # 4: delta_conf_M
SLICE_SIGQ = slice(85, 101)       # 16: [disc(4), high_clip(4), clip_frac(4), jump_log(4)]

FEATURE_GROUPS = {
    "probs": list(range(36, 56)),
    "dis_conf": list(range(56, 77)),
    "temporal": list(range(77, 85)),
    "sigq": list(range(85, 101)),
}

# Arms & grids
MAIN_ARMS = ("C", "H", "AVG", "WAVG", "G", "U", "MG", "MU")
LEARNED_MAIN_ARMS = ("G", "U", "MG", "MU")
WAVG_ALPHA_GRID = tuple(float(x) for x in np.round(np.arange(0.0, 1.0000001, 0.05), 2))
LOSS_GRID = {
    "G": (0.0,),
    "MG": (0.0,),
    "U": (0.1, 0.25, 0.5, 1.0),
    "MU": (0.1, 0.25, 0.5, 1.0),
}

# Predeclared multiplicity families (Holm-Bonferroni)
PRIMARY_CONTRAST = ("MG", "WAVG")
KEY_CONTRASTS = (("MG", "H"), ("MG", "G"), ("MU", "MG"), ("MU", "WAVG"))
SECONDARY_CONTRASTS = (
    ("MG", "AVG"), ("MU", "H"), ("MU", "G"), ("MU", "U"), ("U", "G"), ("WAVG", "H"), ("WAVG", "AVG"), ("MG", "C"),
)
ALL_CONTRASTS = (PRIMARY_CONTRAST,) + KEY_CONTRASTS + SECONDARY_CONTRASTS

# Deduplicated calibrated multimodal mechanism ablations (G and MG_full reused from main matrix)
ABLATION_GROUP_ADD = ("add_probs", "add_dis_conf", "add_temporal", "add_sigq")
ABLATION_GROUP_LOO = ("no_probs", "no_dis_conf", "no_temporal", "no_sigq")
ABLATION_MOD_LOO = ("no_EEG", "no_EOG", "no_EMG", "no_ECG")
ABLATION_NEW_CONFIGS = ABLATION_GROUP_ADD + ABLATION_GROUP_LOO + ABLATION_MOD_LOO  # 12 unique new trainings per (family, obj)

# Diagnostic bins (predefined before outcomes)
MARGIN_BINS = ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01))
GATE_BINS = ((0.0, 0.2), (0.2, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.8), (0.8, 1.01))
SELECTIVITY_THRESHOLDS = (0.0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.01)  # 1.01 = never-override
SELECTIVITY_TARGET_RATES = (0.0, 0.02, 0.05, 0.10, 0.20, 1.0)

# Reuse 1B operating-point targets and hysteresis grid
ONEB_OPERATING_TARGETS = P2B.ONEB_OPERATING_TARGETS
HYSTERESIS_GRID = P2B.HYSTERESIS_GRID
OPERATING_TARGET_TOL = P2B.OPERATING_TARGET_TOL
BOOTSTRAP_SEED = A.BOOTSTRAP_SEED
BOOTSTRAP_REPS = A.BOOTSTRAP_REPS
MAIN_METRICS = B.MAIN_METRICS
COUNT_KEYS = B.COUNT_KEYS
ECE_BINS = 15

# Temperature fitting range
LOG_T_MIN = -3.0
LOG_T_MAX = 3.0


def utcnow() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_protocol_2c(proto_path: Path | None = None) -> dict:
    path = Path(proto_path) if proto_path is not None else (PUBLIC_OUT / "PB_NEURO2C_PROTOCOL_FROZEN.json")
    proto = json.loads(path.read_text())
    if proto.get("schema") != "pbneuro2c-protocol-frozen-v1":
        raise RuntimeError("unexpected 2C protocol schema")
    if proto.get("status") != "FROZEN_BEFORE_TRAINING_SELECTION_SCORING":
        raise RuntimeError("2C protocol not frozen before execution")
    for rel, expected in proto.get("code_hashes", {}).items():
        p = _REPO / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise RuntimeError(f"frozen 2C code hash mismatch: {rel}")
    return proto


def make_nested_folds(source_ids: list[str]):
    """Symmetric 3-fold outer split (30/30/30) + deterministic 45/15 inner split inside each outer train."""
    outer = P2B.make_source_folds(source_ids, num_folds=NUM_FOLDS, seed=OUTER_FOLD_SEED)
    nested = {}
    for f in range(NUM_FOLDS):
        outer_val = outer[f]
        outer_train = sorted(sid for k in range(NUM_FOLDS) if k != f for sid in outer[k])
        rng = np.random.Generator(np.random.PCG64(INNER_SPLIT_SEED_BASE + f))
        perm = rng.permutation(len(outer_train))
        inner_val = sorted(outer_train[int(i)] for i in perm[:INNER_VAL_COUNT])
        inner_train = sorted(outer_train[int(i)] for i in perm[INNER_VAL_COUNT:])
        nested[f] = {
            "outer_train": outer_train,
            "outer_val": outer_val,
            "inner_train": inner_train,
            "inner_val": inner_val,
        }
    return outer, nested


def epoch_mask_for_subjects(source_ids: list[str], offsets: np.ndarray, subset: list[str]) -> np.ndarray:
    ss = set(subset)
    idx = []
    for si, sid in enumerate(source_ids):
        if sid in ss:
            idx.append(np.arange(int(offsets[si]), int(offsets[si + 1]), dtype=np.int64))
    return np.concatenate(idx) if idx else np.empty(0, dtype=np.int64)


def softmax_scaled(logits: np.ndarray, temp: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(temp)
    z = z - np.max(z, axis=-1, keepdims=True)
    ez = np.exp(z)
    return (ez / np.sum(ez, axis=-1, keepdims=True)).astype(np.float32)


def nll_from_logits_temp(logits: np.ndarray, labels: np.ndarray, log_t: float) -> float:
    t = math.exp(float(log_t))
    z = np.asarray(logits, dtype=np.float64) / t
    z = z - np.max(z, axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(z), axis=-1))
    y = np.asarray(labels, dtype=np.int64)
    return float(np.mean(lse - z[np.arange(len(y)), y]))


def fit_temperature_nll(logits: np.ndarray, labels: np.ndarray, lo: float = LOG_T_MIN, hi: float = LOG_T_MAX) -> float:
    """Exact deterministic 1D golden-section minimization of NLL over log(T) in [lo, hi]."""
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = float(lo), float(hi)
    # Coarse 41-point grid first to guarantee global bracket
    grid = np.linspace(a, b, 41)
    vals = [nll_from_logits_temp(logits, labels, float(g)) for g in grid]
    best_i = int(np.argmin(vals))
    a = float(grid[max(0, best_i - 1)])
    b = float(grid[min(len(grid) - 1, best_i + 1)])
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc = nll_from_logits_temp(logits, labels, c)
    fd = nll_from_logits_temp(logits, labels, d)
    for _ in range(50):
        if abs(b - a) < 1e-7:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = nll_from_logits_temp(logits, labels, c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = nll_from_logits_temp(logits, labels, d)
    best_log_t = 0.5 * (a + b)
    return float(math.exp(best_log_t))


def brier_multiclass(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - oh) ** 2, axis=1)))


def ece_multiclass(probs: np.ndarray, labels: np.ndarray, n_bins: int = ECE_BINS) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    conf = np.max(p, axis=1)
    corr = (np.argmax(p, axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            m = (conf >= edges[i]) & (conf <= edges[i + 1])
        else:
            m = (conf >= edges[i]) & (conf < edges[i + 1])
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(corr[m])) - float(np.mean(conf[m])))
    return float(ece)


def apply_ablation_mask(feats_full: np.ndarray, pC: np.ndarray, pH: np.ndarray, pM: np.ndarray, cfg: str) -> np.ndarray:
    """Return masked 101-d feature matrix with exact ownership and indirect-path recomputation.

    Common fused block [0:36] is preserved identically in every ablation.
    Leave-one-modality-out removes ALL direct and indirect derived paths of the excluded
    modality and recomputes all 5 cross-modal agreement features strictly over the 3 remaining modalities.
    """
    x = np.asarray(feats_full, dtype=np.float32).copy()
    if cfg == "MG_full":
        return x
    if cfg == "G":
        x[:, 36:] = 0.0
        return x
    if cfg in ABLATION_GROUP_ADD:
        grp = cfg[len("add_"):]
        keep = set(FEATURE_GROUPS[grp])
        for col in range(36, TOTAL_FEAT_DIM):
            if col not in keep:
                x[:, col] = 0.0
        return x
    if cfg in ABLATION_GROUP_LOO:
        grp = cfg[len("no_"):]
        for col in FEATURE_GROUPS[grp]:
            x[:, col] = 0.0
        return x
    if cfg in ABLATION_MOD_LOO:
        m_name = cfg[len("no_"):]
        mi = MODALITIES.index(m_name)
        keep_m = [k for k in range(4) if k != mi]
        # Direct per-modality probability slice (5 dims)
        x[:, 36 + mi * 5:36 + (mi + 1) * 5] = 0.0
        # confM, entM, tvMC, tvMH, tvM_prev, dconfM
        for base in (56, 60, 64, 68, 77, 81):
            x[:, base + mi] = 0.0
        # sigq: disc, high_clip, clip_frac, jump_log
        for base in (85, 89, 93, 97):
            x[:, base + mi] = 0.0
        # Recompute ALL 5 cross-modal agreement features [72:77] strictly over remaining 3 modalities
        pM_sub = pM[:, keep_m, :]  # (N, 3, 5)
        prM_sub = np.argmax(pM_sub, axis=2)  # (N, 3)
        prC = np.argmax(pC, axis=1)
        prH = np.argmax(pH, axis=1)
        pairs = [(0, 1), (0, 2), (1, 2)]
        pair_tvs = np.stack([P2B._tv_dist(pM_sub[:, i, :], pM_sub[:, j, :]) for i, j in pairs], axis=1)
        x[:, 72] = np.mean(pair_tvs, axis=1)
        x[:, 73] = np.sum(np.var(pM_sub, axis=1), axis=1)
        x[:, 74] = np.mean((prM_sub == prC[:, None]).astype(np.float32), axis=1)
        x[:, 75] = np.mean((prM_sub == prH[:, None]).astype(np.float32), axis=1)
        x[:, 76] = np.mean(
            np.stack([(prM_sub[:, i] == prM_sub[:, j]).astype(np.float32) for i, j in pairs], axis=1),
            axis=1,
        )
        return x
    raise ValueError(f"unknown ablation config: {cfg}")


def select_wavg_alpha(pC_val: np.ndarray, pH_val: np.ndarray, labels_val: np.ndarray, offsets_val: np.ndarray) -> tuple[float, float]:
    """Select static alpha in WAVG_ALPHA_GRID on validation by primary_subject_macro_f1.

    Deterministic tie-break: closest to 0.5, then smaller alpha.
    """
    best_score = -1.0
    best_alpha = 0.5
    for a in WAVG_ALPHA_GRID:
        p = (1.0 - a) * pH_val + a * pC_val
        sc = B.primary_val_score(p, labels_val, offsets_val)
        if sc > best_score + 1e-15:
            best_score = float(sc)
            best_alpha = float(a)
        elif abs(sc - best_score) <= 1e-15:
            if (abs(a - 0.5), a) < (abs(best_alpha - 0.5), best_alpha):
                best_alpha = float(a)
    return best_alpha, best_score


def harmful_correction_bucket(pred_arm, pred_H, pred_C, labels, mask):
    n = int(np.sum(mask))
    if n == 0:
        return {"n_epochs": 0, "corrected": 0, "introduced": 0, "both_wrong_changes": 0,
                "net_corrections": 0, "override_total": 0, "override_correct": 0,
                "recoverable_total": 0, "recoverable_captured": 0}
    h_ok = (pred_H == labels) & mask
    a_ok = (pred_arm == labels) & mask
    c_ok = (pred_C == labels) & mask
    h_err = (pred_H != labels) & mask
    a_err = (pred_arm != labels) & mask
    ovr = (pred_arm != pred_H) & mask
    corr = int(np.sum(h_err & a_ok))
    intro = int(np.sum(h_ok & a_err))
    bwc = int(np.sum(ovr & h_err & a_err))
    return {
        "n_epochs": n,
        "corrected": corr,
        "introduced": intro,
        "both_wrong_changes": bwc,
        "net_corrections": corr - intro,
        "override_total": int(np.sum(ovr)),
        "override_correct": int(np.sum(ovr & a_ok)),
        "recoverable_total": int(np.sum(h_err & c_ok)),
        "recoverable_captured": int(np.sum(h_err & c_ok & a_ok)),
    }


def select_threshold_for_target_rate(alpha_val: np.ndarray, target_rate: float) -> float:
    """Pick validation threshold tau in [0, 1.01] so mean(alpha_val >= tau) is closest to target_rate."""
    if target_rate <= 0.0:
        return 1.01
    if target_rate >= 1.0:
        return 0.0
    q = float(np.quantile(alpha_val, 1.0 - target_rate))
    return q

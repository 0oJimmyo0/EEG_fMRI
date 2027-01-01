#!/usr/bin/env python3
"""PB-NEURO-1A frozen constants, feature builder, models and metrics (production)."""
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
_CMJ0A = _PB / "cmj0a"
_CMJ0B = _PB / "cmj0b"
for _p in (str(_CMJ0A), str(_CMJ0B)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sealed_guard import SealedGuard, default_manifest_path  # noqa: E402

# --- Frozen paths ---
PRIVATE_BASE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b")
CMJ0A_ROOT = PRIVATE_BASE / "cmj0a"
CMJ0B_ROOT = PRIVATE_BASE / "cmj0b"
CACHE_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b/cache")
QA_PRIVATE_PATH = CMJ0A_ROOT / "qa" / "qa_private_results_v1.json"
CHECKPOINT_DIR = CMJ0B_ROOT / "checkpoints"
CMJ0B_DEV_PREDS = CMJ0B_ROOT / "evaluation" / "dev_eval_predictions_v1.npz"
CMJ0C2_FEATURES = PRIVATE_BASE / "cmj0c2" / "features"
PRIVATE_OUT = PRIVATE_BASE / "pbneuro1a"
PUBLIC_OUT = Path(__file__).resolve().parent

# --- Frozen experiment constants ---
MODALITIES = ("EEG", "EOG", "EMG", "ECG")
MODALITY_CHANNEL_SLICES = {"EEG": (0, 4), "EOG": (4, 6), "EMG": (6, 7), "ECG": (7, 8)}
EXPECTED_CHANNELS = ["EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2",
                     "EOG E1-M2", "EOG E2-M2", "EMG chin", "ECG"]
BANDS = ((1, 2), (3, 8))
BAND_LENGTHS = np.array([b - a + 1 for a, b in BANDS], dtype=np.float32)  # [2, 6]
CHECKPOINT_SEEDS = (2027, 2028, 2029)
PROBE_SEEDS = (42, 1027, 3407, 67, 666)
ARMS = ("legacy", "E", "C", "P", "H", "F", "S", "M")
LEARNED_ARMS = ("E", "C", "H", "F", "S", "M")
ALPHAS = (0.25, 0.5, 0.75, 1.0)
PLANNED_CONTRASTS = (("M", "S"), ("M", "F"), ("M", "P"), ("M", "H"), ("F", "C"), ("C", "E"))
CHECKPOINT_HASHES = {
    2027: {"sha256": "f52546cd276b7593f51df1f42967afce87d5e3d904e87f7cb26624f847173771", "bytes": 3019247},
    2028: {"sha256": "72ee2b0371ec97706025e100ca8af340ba42f1ec041bf90ad0409771e4cb8152", "bytes": 3019695},
    2029: {"sha256": "84fac1c000ac6eeffc9948d1494da03a87e8b8f7096fad7c0b0f157e93c2c260", "bytes": 3019247},
}
SOURCE_STATS_SHA256 = "768e7395f078d718a4c1a2467240154ef7284bf7a5ee710d9dc64add3b27e2d3"
PARTITION_MANIFEST_SHA256 = "d530c490162761aaccf1cd9abd71f9613f639dc1848527a1f9aed5c63e5c9d07"
STAGE_CODES = ("W", "N1", "N2", "N3", "R")
NORM_EPS = 1e-6

TRAIN_CFG = {
    "optimizer": "AdamW",
    "lr": 1e-3,
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "weight_decay": 1e-4,
    "batch_size": 512,
    "max_epochs": 30,
    "loss": "cross_entropy",
    "grad_clip": None,
    "amp_tf32": False,
    "gate_hidden_dim": 64,
}
BOOTSTRAP_SEED = 20270101
BOOTSTRAP_REPS = 10000
HYSTERESIS_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
LAG_EMA_RESET_RULE = "reset at subject start and any modality discontinuity epoch"
NLL_CLIP = 1e-12


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_protocol(proto_path: Path | None = None):
    path = Path(proto_path) if proto_path is not None else (PUBLIC_OUT / "PB_NEURO1A_PROTOCOL_FROZEN.json")
    proto = json.loads(path.read_text())
    if proto.get("schema") != "pbneuro1a-protocol-frozen-v1":
        raise RuntimeError("unexpected protocol schema")
    if proto.get("status") != "FROZEN_BEFORE_EXTRACTION_TRAINING_SCORING":
        raise RuntimeError("protocol not frozen before execution")
    for rel, expected in proto.get("code_hashes", {}).items():
        p = _REPO / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise RuntimeError(f"frozen code hash mismatch: {rel}")
    return proto


def load_manifest():
    path = default_manifest_path()
    if sha256_file(path) != PARTITION_MANIFEST_SHA256:
        raise RuntimeError("partition manifest hash mismatch")
    guard = SealedGuard(path)
    return guard, json.loads(path.read_text())


def split_subject_ids():
    guard, manifest = load_manifest()
    out = {}
    for split in ("source_train", "validation", "dev_test"):
        ids = sorted(manifest["partitions"][split]["subject_ids"])
        if len(ids) != int(manifest["partitions"][split]["count"]):
            raise RuntimeError(f"bad count {split}")
        if set(ids) & guard.sealed_subjects:
            raise RuntimeError("sealed subject in authorized partition")
        out[split] = ids
    return out


def load_concat_labels(split: str, ids=None):
    from cmj0b_access import read_labels
    if ids is None:
        ids = split_subject_ids()[split]
    allow = (split == "dev_test")
    arrs = [read_labels(CACHE_ROOT, split, sid, allow_dev_test_labels=allow) for sid in ids]
    return np.concatenate(arrs).astype(np.int8)


def load_offsets_and_counts(split: str, ids=None):
    import h5py
    if ids is None:
        ids = split_subject_ids()[split]
    counts = []
    for sid in ids:
        p = CACHE_ROOT / split / "signals" / f"{sid}.h5"
        with h5py.File(p, "r") as f:
            n = int(f["signals"].shape[0])
        counts.append(n)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return ids, counts, offsets


def load_onsets_concat(split: str, ids=None):
    import h5py
    if ids is None:
        ids = split_subject_ids()[split]
    out = []
    for sid in ids:
        with h5py.File(CACHE_ROOT / split / "signals" / f"{sid}.h5", "r") as f:
            out.append(f["epoch_onsets_seconds"][:].astype(np.float64))
    return np.concatenate(out)


def load_discontinuity_concat(split: str, ids=None, qa_private_path: Path | None = None):
    """Per-epoch per-modality discontinuity flags (N,4) uint8.

    Rule: modality m is discontinuous at epoch t if any channel in m has
    raw_max_adjacent_jump > 0.5*(physmax - physmin).
    """
    import h5py
    if ids is None:
        ids = split_subject_ids()[split]
    qa = json.loads(Path(qa_private_path or QA_PRIVATE_PATH).read_text())
    rec = {r["subject_id"]: r for r in qa["records"]}
    out = []
    for sid in ids:
        channels = rec[sid]["channels"]
        ranges = np.array([channels[c]["physmax"] - channels[c]["physmin"] for c in EXPECTED_CHANNELS],
                          dtype=np.float64)
        with h5py.File(CACHE_ROOT / split / "signals" / f"{sid}.h5", "r") as f:
            jump = f["raw_max_adjacent_jump"][:].astype(np.float64)
        if jump.shape[1] != 8:
            raise RuntimeError(f"bad jump shape {sid}")
        disc_ch = jump > 0.5 * ranges[None, :]
        dm = np.zeros((jump.shape[0], 4), dtype=np.uint8)
        for mi, m in enumerate(MODALITIES):
            a, b = MODALITY_CHANNEL_SLICES[m]
            dm[:, mi] = np.any(disc_ch[:, a:b], axis=1).astype(np.uint8)
        out.append(dm)
    return np.concatenate(out, axis=0)


def compute_source_stats(emb: np.ndarray):
    if emb.ndim != 3 or emb.shape[1:] != (4, 128):
        raise RuntimeError(f"bad embedding shape {emb.shape}")
    x = emb.astype(np.float64)
    mean = x.mean(axis=0)
    var = np.mean((x - mean[None, :, :]) ** 2, axis=0)
    std = np.sqrt(var)
    return mean.astype(np.float64), std.astype(np.float64)


def standardize(emb: np.ndarray, mean: np.ndarray, std: np.ndarray):
    x = emb.astype(np.float64)
    z = (x - mean[None, :, :]) / np.maximum(std[None, :, :], NORM_EPS)
    return z.astype(np.float32)


def build_history_features(std_x: np.ndarray, disc_mod: np.ndarray, offsets: np.ndarray):
    """Causal lag 1-2 and 3-8 past means with per-modality discontinuity resets.

    Returns dict of arrays:
      current (N,4,128) float32, summaries (N,4,2,128) float32,
      counts (N,4,2) int16, masks (N,4,2) uint8, avail (N,16) float32.
    """
    N = int(std_x.shape[0])
    if std_x.shape != (N, 4, 128) or disc_mod.shape != (N, 4):
        raise RuntimeError("bad feature input shapes")
    if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != N:
        raise RuntimeError("bad offsets")
    summaries = np.zeros((N, 4, 2, 128), dtype=np.float32)
    counts_out = np.zeros((N, 4, 2), dtype=np.int16)
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        n = e - s
        if n <= 0:
            continue
        x = std_x[s:e].astype(np.float32)
        dm = disc_mod[s:e].astype(bool)
        reset = dm.copy()
        reset[0, :] = True
        seg = np.cumsum(reset, axis=0).astype(np.int32) - 1  # (n,4)
        counts = np.zeros((n, 4, 2), dtype=np.int16)
        for bi, (lo, hi) in enumerate(BANDS):
            total = np.zeros((n, 4, 128), dtype=np.float64)
            cnt = np.zeros((n, 4), dtype=np.int16)
            for lag in range(lo, hi + 1):
                if n <= lag:
                    continue
                avail = (seg[lag:] == seg[:-lag])  # (n-lag,4)
                cnt[lag:] += avail.astype(np.int16)
                contrib = x[:-lag].astype(np.float64) * avail[:, :, None].astype(np.float64)
                total[lag:] += contrib
            counts[:, :, bi] = cnt
            denom = np.maximum(cnt.astype(np.float64), 1.0)[:, :, None]
            summaries[s:e, :, bi, :] = (total / denom).astype(np.float32)
        counts_out[s:e] = counts
    masks = (counts_out > 0).astype(np.uint8)
    counts_norm = counts_out.astype(np.float32) / BAND_LENGTHS[None, None, :]
    avail = np.concatenate([counts_norm.reshape(N, 8), masks.astype(np.float32).reshape(N, 8)], axis=1)
    return {
        "current": std_x.astype(np.float32),
        "summaries": summaries,
        "counts": counts_out,
        "masks": masks,
        "avail": avail.astype(np.float32),
    }


class ProbeModel(nn.Module):
    """Frozen small readout family and shared S/M gate architecture."""

    def __init__(self, arm: str):
        super().__init__()
        if arm not in LEARNED_ARMS:
            raise ValueError(f"not a learned arm: {arm}")
        self.arm = arm
        if arm == "E":
            in_dim = 128
        elif arm == "C":
            in_dim = 512
        elif arm == "H":
            in_dim = 784
        else:
            in_dim = 1552
        self.classifier = nn.Linear(in_dim, 5, bias=True)
        if arm in ("S", "M"):
            h = int(TRAIN_CFG["gate_hidden_dim"])
            self.gate = nn.Sequential(
                nn.Linear(1552, h, bias=True),
                nn.ReLU(),
                nn.Linear(h, 8, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.gate = None

    def forward(self, current_flat, summaries_flat, avail, eeg_current):
        N = current_flat.shape[0]
        if self.arm == "E":
            z = eeg_current
        elif self.arm == "C":
            z = current_flat
        elif self.arm == "H":
            eeg_summaries = summaries_flat[:, :2 * 128]  # order: modality*2+band, EEG first
            z = torch.cat([current_flat, eeg_summaries, avail], dim=1)
        elif self.arm == "F":
            z = torch.cat([current_flat, summaries_flat, avail], dim=1)
        elif self.arm in ("S", "M"):
            gate_in = torch.cat([current_flat, summaries_flat, avail], dim=1)
            w_raw = self.gate(gate_in).reshape(N, 4, 2)
            if self.arm == "S":
                w_eff = w_raw.mean(dim=1, keepdim=True).expand(N, 4, 2)
            else:
                w_eff = w_raw
            sum3 = summaries_flat.reshape(N, 4, 2, 128)
            weighted = (sum3 * w_eff[:, :, :, None]).reshape(N, 1024)
            z = torch.cat([current_flat, weighted, avail], dim=1)
        else:
            raise ValueError(self.arm)
        return self.classifier(z)


def model_param_count(arm: str) -> int:
    if arm not in LEARNED_ARMS:
        return 0
    m = ProbeModel(arm)
    return int(sum(p.numel() for p in m.parameters()))


def softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max(axis=1, keepdims=True)
    ex = np.exp(x)
    return (ex / ex.sum(axis=1, keepdims=True)).astype(np.float32)


def apply_ema(probs: np.ndarray, offsets: np.ndarray, disc_any: np.ndarray, alpha: float) -> np.ndarray:
    """Causal probability EMA, reset at subject start and any discontinuity epoch."""
    p = np.asarray(probs, dtype=np.float64)
    disc = np.asarray(disc_any, dtype=bool)
    out = np.empty_like(p)
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        if e <= s:
            continue
        ema = p[s].copy()
        out[s] = ema
        for t in range(s + 1, e):
            if disc[t]:
                ema = p[t].copy()
            else:
                ema = alpha * p[t] + (1.0 - alpha) * ema
            out[t] = ema
    return out.astype(np.float32)


def apply_hysteresis(probs: np.ndarray, offsets: np.ndarray, disc_any: np.ndarray, delta: float) -> np.ndarray:
    """Causal class hysteresis, reset at subject start and any discontinuity epoch."""
    p = np.asarray(probs, dtype=np.float64)
    disc = np.asarray(disc_any, dtype=bool)
    out = np.zeros(p.shape[0], dtype=np.int8)
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        if e <= s:
            continue
        state = int(np.argmax(p[s]))
        out[s] = state
        for t in range(s + 1, e):
            c = int(np.argmax(p[t]))
            if disc[t]:
                state = c
            elif c != state:
                if float(p[t, c] - p[t, state]) >= float(delta):
                    state = c
            out[t] = state
    return out


# --- Metrics (legacy macro definitions) ---
def binary_f1(y_true, y_pred, cls):
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    tp = int(np.sum((yt == cls) & (yp == cls)))
    fp = int(np.sum((yt != cls) & (yp == cls)))
    fn = int(np.sum((yt == cls) & (yp != cls)))
    den = 2 * tp + fp + fn
    return float(2.0 * tp / den) if den > 0 else 0.0


def subject_metrics_bundle(y_true, y_pred, probs):
    yt = np.asarray(y_true).astype(np.int64).reshape(-1)
    yp = np.asarray(y_pred).astype(np.int64).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError("shape mismatch")
    present = sorted(int(c) for c in np.unique(yt))
    if not present:
        raise ValueError("no true labels")
    per_class = [binary_f1(yt, yp, c) for c in range(5)]
    primary = float(np.mean([per_class[c] for c in present]))
    fixed5 = float(np.mean(per_class))
    recalls = []
    for c in present:
        denom = int(np.sum(yt == c))
        tp = int(np.sum((yt == c) & (yp == c)))
        recalls.append(tp / denom)
    pr = np.asarray(probs, dtype=np.float64)
    ptrue = pr[np.arange(len(yt)), yt]
    nll = float(-np.mean(np.log(np.clip(ptrue, NLL_CLIP, 1.0))))
    out = {
        "primary_subject_macro_f1": primary,
        "fixed5_subject_macro_f1": fixed5,
        "balanced_accuracy": float(np.mean(recalls)),
        "accuracy": float(np.mean(yt == yp)),
        "nll": nll,
        "eligible_classes": present,
        "per_class_f1": per_class,
    }
    return out


def match_transitions(y_true, y_pred, onsets):
    """Deterministic one-to-one onset matching within +/-1 epoch with correct destination."""
    yt = np.asarray(y_true).astype(np.int64).reshape(-1)
    yp = np.asarray(y_pred).astype(np.int64).reshape(-1)
    on = np.asarray(onsets, dtype=np.float64).reshape(-1)
    n = len(yt)
    if n == 0:
        return {}
    valid = np.ones(n, dtype=bool)
    if n > 1:
        valid[1:] = np.abs(np.diff(on) - 30.0) <= 1e-6
    true_T = [t for t in range(1, n) if valid[t] and yt[t] != yt[t - 1]]
    pred_T = [p for p in range(1, n) if valid[p] and yp[p] != yp[p - 1]]
    pred_set = set(pred_T)
    # candidate pairs |p-t|<=1 and predicted destination at p equals true destination
    cands = []
    for t in true_T:
        for p in (t - 1, t, t + 1):
            if p in pred_set and yp[p] == yt[t]:
                cands.append((abs(p - t), p - t, t, p))
    cands.sort()
    matched_t = set()
    matched_p = set()
    pairs = []
    for _, delay, t, p in cands:
        if t in matched_t or p in matched_p:
            continue
        matched_t.add(t)
        matched_p.add(p)
        pairs.append((t, p, int(delay)))
    exact_correct = sum(1 for t in true_T if valid[t] and yp[t] != yp[t - 1] and yp[t] == yt[t])
    # stable interiors: t in 1..n-2 with y[t-1]==y[t]==y[t+1] and valid edges
    stable = [t for t in range(1, n - 1) if valid[t] and valid[t + 1] and yt[t - 1] == yt[t] == yt[t + 1]]
    stable_acc = float(np.mean([yp[t] == yt[t] for t in stable])) if stable else float("nan")
    stable_agree = float(np.mean([yp[t] == yp[t - 1] for t in stable])) if stable else float("nan")
    trans_acc = float(np.mean([yp[t] == yt[t] for t in true_T])) if true_T else float("nan")
    delays = [d for _, _, d in pairs]
    # true runs (contiguous segments split by invalid gaps)
    runs = []
    seg_start = 0
    for t in range(1, n + 1):
        if t == n or not valid[t] or yt[t] != yt[t - 1]:
            if t > seg_start:
                runs.append((seg_start, t, int(yt[seg_start])))
            seg_start = t
    short = {}
    for k in (1, 2):
        rk = [r for r in runs if (r[1] - r[0]) == k]
        n_ep = k * len(rk)
        ep_correct = 0
        exact_runs = 0
        for s0, e0, lab in rk:
            ec = sum(1 for t in range(s0, e0) if yp[t] == lab)
            ep_correct += ec
            if ec == k:
                exact_runs += 1
        short[f"run{k}_count"] = int(len(rk))
        short[f"run{k}_epoch_recall"] = float(ep_correct / n_ep) if n_ep > 0 else float("nan")
        short[f"run{k}_exact_preservation"] = float(exact_runs / len(rk)) if rk else float("nan")
    return {
        "n_epochs": int(n),
        "hours": float(n * 30.0 / 3600.0),
        "true_transitions": int(len(true_T)),
        "predicted_changes": int(len(pred_T)),
        "matched_events": int(len(pairs)),
        "missed_events": int(len(true_T) - len(pairs)),
        "false_changes": int(len(pred_T) - len(pairs)),
        "exact_correct_transitions": int(exact_correct),
        "transition_epoch_accuracy": trans_acc,
        "stable_interior_count": int(len(stable)),
        "stable_interior_accuracy": stable_acc,
        "stable_interior_state_agreement": stable_agree,
        "exact_transition_recall": float(exact_correct / len(true_T)) if true_T else float("nan"),
        "one_to_one_recall": float(len(pairs) / len(true_T)) if true_T else float("nan"),
        "missed_transition_rate": float((len(true_T) - len(pairs)) / len(true_T)) if true_T else float("nan"),
        "false_changes_per_hour": float((len(pred_T) - len(pairs)) / (n * 30.0 / 3600.0)) if n > 0 else float("nan"),
        "signed_delay_mean": float(np.mean(delays)) if delays else float("nan"),
        "signed_delay_median": float(np.median(delays)) if delays else float("nan"),
        "delay_minus1": int(sum(1 for d in delays if d == -1)),
        "delay_0": int(sum(1 for d in delays if d == 0)),
        "delay_plus1": int(sum(1 for d in delays if d == 1)),
        **short,
    }


def participant_transition_metrics(y_true, y_pred, onsets):
    return match_transitions(y_true, y_pred, onsets)


def make_bootstrap_indices(n=20, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED):
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.integers(0, n, size=(reps, n), dtype=np.int16)

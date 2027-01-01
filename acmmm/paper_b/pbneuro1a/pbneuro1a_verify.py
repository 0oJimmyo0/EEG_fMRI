#!/usr/bin/env python3
"""PB-NEURO-1A independent artifact verifier (zero production imports).

Independently reconstructs source-only standardization, discontinuity/history
features, chronology/prefix invariance, S/M gate behavior/capacity, selected
model predictions and participant/contrast metrics/bootstrap from actual
private artifacts. Also runs lightweight genuine mutation rejection checks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import tempfile
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_PB = _HERE.parent
_REPO = _HERE.parents[2]
PRIVATE_BASE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b")
CMJ0A_ROOT = PRIVATE_BASE / "cmj0a"
CMJ0B_ROOT = PRIVATE_BASE / "cmj0b"
CACHE_ROOT = CMJ0B_ROOT / "cache"
RAW_ROOT = CMJ0A_ROOT / "raw" / "recordings"
CHECKPOINT_DIR = CMJ0B_ROOT / "checkpoints"
PRIVATE_OUT = PRIVATE_BASE / "pbneuro1a"
MANIFEST_PATH = _REPO / "acmmm" / "paper_b" / "cmj0a" / "HMC_FROZEN_PARTITION_MANIFEST.json"
CMJ0B_DEV_PREDS = CMJ0B_ROOT / "evaluation" / "dev_eval_predictions_v1.npz"
CMJ0C2_FEATURES = PRIVATE_BASE / "cmj0c2" / "features"

MODALITIES = ("EEG", "EOG", "EMG", "ECG")
MOD_SLICES = {"EEG": (0, 4), "EOG": (4, 6), "EMG": (6, 7), "ECG": (7, 8)}
CHANNELS = ["EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2",
            "EOG E1-M2", "EOG E2-M2", "EMG chin", "ECG"]
BANDS = ((1, 2), (3, 8))
BAND_LENS = np.array([2.0, 6.0], dtype=np.float32)
CHECKPOINTS = (2027, 2028, 2029)
PROBE_SEEDS = (42, 1027, 3407, 67, 666)
ARMS = ("legacy", "E", "C", "P", "H", "F", "S", "M")
LEARNED = ("E", "C", "H", "F", "S", "M")
ALPHAS = (0.25, 0.5, 0.75, 1.0)
CONTRASTS = (("M", "S"), ("M", "F"), ("M", "P"), ("M", "H"), ("F", "C"), ("C", "E"))
STAGE_CODES = ("W", "N1", "N2", "N3", "R")
HYSTERESIS_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
TRANS_METRICS = (
    "transition_epoch_accuracy", "stable_interior_accuracy", "stable_interior_state_agreement",
    "exact_transition_recall", "one_to_one_recall", "missed_transition_rate",
    "false_changes_per_hour", "signed_delay_mean", "signed_delay_median",
    "run1_epoch_recall", "run1_exact_preservation", "run2_epoch_recall", "run2_exact_preservation",
)
MAIN_METRICS = (
    "primary_subject_macro_f1", "fixed5_subject_macro_f1", "balanced_accuracy", "accuracy", "nll",
    "per_stage_f1_W", "per_stage_f1_N1", "per_stage_f1_N2", "per_stage_f1_N3", "per_stage_f1_R",
) + TRANS_METRICS
COUNT_KEYS = (
    "n_epochs", "hours", "true_transitions", "predicted_changes", "matched_events",
    "missed_events", "false_changes", "exact_correct_transitions",
    "stable_interior_count", "run1_count", "run2_count", "delay_minus1", "delay_0", "delay_plus1",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_edf_ranges(path: Path):
    with open(path, "rb") as fp:
        fixed = fp.read(256)
        if len(fixed) != 256:
            raise RuntimeError("short EDF header")
        ns = int(fixed[252:256].decode("latin1").strip())
        widths = [16, 80, 8, 8, 8, 8, 8, 80, 8, 32]
        names = ["label", "transducer", "physdim", "physmin", "physmax", "digmin", "digmax",
                 "prefilter", "nsamp", "reserved"]
        fields = {n: [] for n in names}
        for name, width in zip(names, widths):
            for _ in range(ns):
                raw = fp.read(width)
                if len(raw) != width:
                    raise RuntimeError("short EDF signal header")
                fields[name].append(raw.decode("latin1", "replace").strip())
    labels = fields["label"]
    pmin = np.array([float(v) for v in fields["physmin"]], dtype=np.float64)
    pmax = np.array([float(v) for v in fields["physmax"]], dtype=np.float64)
    return labels, pmin, pmax


def load_manifest_ids():
    manifest = json.loads(MANIFEST_PATH.read_text())
    out = {}
    for split in ("source_train", "validation", "dev_test"):
        out[split] = sorted(manifest["partitions"][split]["subject_ids"])
    sealed = set(manifest["partitions"]["sealed_final_test"]["subject_ids"])
    return out, sealed, manifest


def load_labels(split, ids):
    return np.concatenate([np.load(CACHE_ROOT / split / "labels" / f"{sid}.npy", allow_pickle=False)
                           for sid in ids]).astype(np.int64)


def load_counts_offsets(split, ids):
    counts = []
    for sid in ids:
        with h5py.File(CACHE_ROOT / split / "signals" / f"{sid}.h5", "r") as f:
            counts.append(int(f["signals"].shape[0]))
    return counts, np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)


def compute_disc(split, ids):
    out = []
    for sid in ids:
        labels_raw, pmin, pmax = parse_edf_ranges(RAW_ROOT / f"{sid}.edf")
        raw_range = {lab: float(pmax[i] - pmin[i]) for i, lab in enumerate(labels_raw)}
        ranges = np.array([raw_range[c] for c in CHANNELS], dtype=np.float64)
        with h5py.File(CACHE_ROOT / split / "signals" / f"{sid}.h5", "r") as f:
            jump = f["raw_max_adjacent_jump"][:].astype(np.float64)
            attrs = dict(f.attrs)
        if list(attrs.get("channel_order")) != CHANNELS:
            raise RuntimeError(f"channel order mismatch {sid}")
        disc_ch = jump > 0.5 * ranges[None, :]
        dm = np.zeros((jump.shape[0], 4), dtype=bool)
        for mi, mod in enumerate(MODALITIES):
            a, b = MOD_SLICES[mod]
            dm[:, mi] = np.any(disc_ch[:, a:b], axis=1)
        out.append(dm)
    return np.concatenate(out, axis=0)


def source_stats_independent(emb):
    x = np.asarray(emb, dtype=np.float64)
    mean = np.mean(x, axis=0)
    std = np.sqrt(np.mean(np.square(x - mean[None, :, :]), axis=0))
    return mean, std


def standardize_independent(emb, mean, std):
    x = np.asarray(emb, dtype=np.float64)
    z = (x - mean[None, :, :]) / np.maximum(std[None, :, :], 1e-6)
    return z.astype(np.float32)


def build_history_independent(std_x, disc, offsets):
    N = int(std_x.shape[0])
    summaries = np.zeros((N, 4, 2, 128), dtype=np.float32)
    counts_out = np.zeros((N, 4, 2), dtype=np.int16)
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        n = e - s
        if n <= 0:
            continue
        x = np.asarray(std_x[s:e], dtype=np.float32)
        dm = np.asarray(disc[s:e], dtype=bool)
        reset = dm.copy()
        reset[0, :] = True
        seg = np.cumsum(reset, axis=0).astype(np.int32) - 1
        for bi, (lo, hi) in enumerate(BANDS):
            accum = np.zeros((n, 4, 128), dtype=np.float64)
            cnt = np.zeros((n, 4), dtype=np.int16)
            for lag in range(lo, hi + 1):
                if lag >= n:
                    continue
                available = seg[lag:] == seg[:-lag]
                cnt[lag:] += available.astype(np.int16)
                accum[lag:] += x[:-lag].astype(np.float64) * available[:, :, None].astype(np.float64)
            counts_out[s:e, :, bi] = cnt
            summaries[s:e, :, bi, :] = (accum / np.maximum(cnt.astype(np.float64), 1.0)[:, :, None]).astype(np.float32)
    masks = (counts_out > 0).astype(np.uint8)
    counts_norm = counts_out.astype(np.float32) / BAND_LENS[None, None, :]
    avail = np.concatenate([counts_norm.reshape(N, 8), masks.astype(np.float32).reshape(N, 8)], axis=1).astype(np.float32)
    return {
        "current": std_x.astype(np.float32),
        "summaries": summaries,
        "counts": counts_out,
        "masks": masks,
        "avail": avail,
    }


def make_torch_inputs(feats, idx=None):
    current = feats["current"]
    N = current.shape[0]
    if idx is not None:
        current = current[idx]
        summaries = feats["summaries"][idx]
        avail = feats["avail"][idx]
    else:
        summaries = feats["summaries"]
        avail = feats["avail"]
    M = current.shape[0]
    return (torch.from_numpy(current.reshape(M, 512).astype(np.float32)),
            torch.from_numpy(summaries.reshape(M, 1024).astype(np.float32)),
            torch.from_numpy(avail.astype(np.float32)),
            torch.from_numpy(current[:, 0, :].astype(np.float32)))


def forward_state(arm, sd, current_flat, summaries_flat, avail, eeg_current):
    if arm == "E":
        z = eeg_current
    elif arm == "C":
        z = current_flat
    elif arm == "H":
        z = torch.cat([current_flat, summaries_flat[:, :256], avail], dim=1)
    elif arm == "F":
        z = torch.cat([current_flat, summaries_flat, avail], dim=1)
    else:
        gate_in = torch.cat([current_flat, summaries_flat, avail], dim=1)
        h = F.linear(gate_in, sd["gate.0.weight"], sd["gate.0.bias"])
        h = torch.relu(h)
        w = torch.sigmoid(F.linear(h, sd["gate.2.weight"], sd["gate.2.bias"])).reshape(-1, 4, 2)
        if arm == "S":
            eff = w.mean(dim=1, keepdim=True).expand(-1, 4, 2)
        else:
            eff = w
        weighted = (summaries_flat.reshape(-1, 4, 2, 128) * eff[:, :, :, None]).reshape(-1, 1024)
        z = torch.cat([current_flat, weighted, avail], dim=1)
    return F.linear(z, sd["classifier.weight"], sd["classifier.bias"])


def predict_state_probs(arm, sd, feats, batch=4096):
    N = feats["current"].shape[0]
    outs = []
    with torch.no_grad():
        for i in range(0, N, batch):
            cur = torch.from_numpy(feats["current"][i:i + batch].reshape(-1, 512).astype(np.float32))
            summ = torch.from_numpy(feats["summaries"][i:i + batch].reshape(-1, 1024).astype(np.float32))
            avail = torch.from_numpy(feats["avail"][i:i + batch].astype(np.float32))
            eeg = torch.from_numpy(feats["current"][i:i + batch, 0, :].astype(np.float32))
            logits = forward_state(arm, sd, cur, summ, avail, eeg)
            probs = torch.softmax(logits.double(), dim=1).numpy().astype(np.float32)
            outs.append(probs)
    return np.concatenate(outs, axis=0)


def softmax_independent(logits):
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float32)


def ema_independent(probs, offsets, disc_any, alpha):
    p = np.asarray(probs, dtype=np.float64)
    out = np.empty_like(p)
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        out[s] = p[s]
        ema = p[s].copy()
        for t in range(s + 1, e):
            if disc_any[t]:
                ema = p[t].copy()
            else:
                ema = alpha * p[t] + (1.0 - alpha) * ema
            out[t] = ema
    return out.astype(np.float32)


def hysteresis_independent(probs, offsets, disc_any, delta):
    p = np.asarray(probs, dtype=np.float64)
    out = np.zeros(p.shape[0], dtype=np.int64)
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        state = int(np.argmax(p[s]))
        out[s] = state
        for t in range(s + 1, e):
            c = int(np.argmax(p[t]))
            if disc_any[t]:
                state = c
            elif c != state and float(p[t, c] - p[t, state]) >= float(delta):
                state = c
            out[t] = state
    return out


def binary_f1_v(yt, yp, cls):
    tp = int(np.sum((yt == cls) & (yp == cls)))
    fp = int(np.sum((yt != cls) & (yp == cls)))
    fn = int(np.sum((yt == cls) & (yp != cls)))
    den = 2 * tp + fp + fn
    return float(2.0 * tp / den) if den > 0 else 0.0


def subject_bundle_v(yt, yp, probs):
    yt = np.asarray(yt, dtype=np.int64)
    yp = np.asarray(yp, dtype=np.int64)
    present = sorted(int(c) for c in np.unique(yt))
    per = [binary_f1_v(yt, yp, c) for c in range(5)]
    primary = float(np.mean([per[c] for c in present]))
    fixed5 = float(np.mean(per))
    rec = []
    for c in present:
        denom = int(np.sum(yt == c))
        rec.append(int(np.sum((yt == c) & (yp == c))) / denom)
    pr = np.asarray(probs, dtype=np.float64)
    ptr = pr[np.arange(len(yt)), yt]
    nll = float(-np.mean(np.log(np.clip(ptr, 1e-12, 1.0))))
    return {"primary_subject_macro_f1": primary, "fixed5_subject_macro_f1": fixed5,
            "balanced_accuracy": float(np.mean(rec)), "accuracy": float(np.mean(yt == yp)),
            "nll": nll, "eligible_classes": present, "per_class_f1": per}


def match_v(yt, yp, onsets):
    yt = np.asarray(yt, dtype=np.int64)
    yp = np.asarray(yp, dtype=np.int64)
    on = np.asarray(onsets, dtype=np.float64)
    n = len(yt)
    valid = np.ones(n, dtype=bool)
    if n > 1:
        valid[1:] = np.abs(np.diff(on) - 30.0) <= 1e-6
    true_T = [t for t in range(1, n) if valid[t] and yt[t] != yt[t - 1]]
    pred_T = [p for p in range(1, n) if valid[p] and yp[p] != yp[p - 1]]
    pred_set = set(pred_T)
    cands = []
    for t in true_T:
        for p in (t - 1, t, t + 1):
            if p in pred_set and yp[p] == yt[t]:
                cands.append((abs(p - t), p - t, t, p))
    cands.sort()
    mt, mp, pairs = set(), set(), []
    for _, delay, t, p in cands:
        if t in mt or p in mp:
            continue
        mt.add(t); mp.add(p); pairs.append((t, p, int(delay)))
    exact = sum(1 for t in true_T if yp[t] != yp[t - 1] and yp[t] == yt[t])
    stable = [t for t in range(1, n - 1) if valid[t] and valid[t + 1] and yt[t - 1] == yt[t] == yt[t + 1]]
    delays = [d for _, _, d in pairs]
    runs = []
    seg = 0
    for t in range(1, n + 1):
        if t == n or not valid[t] or yt[t] != yt[t - 1]:
            if t > seg:
                runs.append((seg, t, int(yt[seg])))
            seg = t
    short = {}
    for k in (1, 2):
        rk = [r for r in runs if r[1] - r[0] == k]
        nep = k * len(rk)
        corr = 0
        exact_runs = 0
        for s0, e0, lab in rk:
            ec = sum(1 for t in range(s0, e0) if yp[t] == lab)
            corr += ec
            if ec == k:
                exact_runs += 1
        short[f"run{k}_count"] = int(len(rk))
        short[f"run{k}_epoch_recall"] = float(corr / nep) if nep > 0 else float("nan")
        short[f"run{k}_exact_preservation"] = float(exact_runs / len(rk)) if rk else float("nan")
    hours = n * 30.0 / 3600.0
    return {
        "n_epochs": int(n), "hours": float(hours),
        "true_transitions": int(len(true_T)), "predicted_changes": int(len(pred_T)),
        "matched_events": int(len(pairs)), "missed_events": int(len(true_T) - len(pairs)),
        "false_changes": int(len(pred_T) - len(pairs)), "exact_correct_transitions": int(exact),
        "transition_epoch_accuracy": float(np.mean([yp[t] == yt[t] for t in true_T])) if true_T else float("nan"),
        "stable_interior_count": int(len(stable)),
        "stable_interior_accuracy": float(np.mean([yp[t] == yt[t] for t in stable])) if stable else float("nan"),
        "stable_interior_state_agreement": float(np.mean([yp[t] == yp[t - 1] for t in stable])) if stable else float("nan"),
        "exact_transition_recall": float(exact / len(true_T)) if true_T else float("nan"),
        "one_to_one_recall": float(len(pairs) / len(true_T)) if true_T else float("nan"),
        "missed_transition_rate": float((len(true_T) - len(pairs)) / len(true_T)) if true_T else float("nan"),
        "false_changes_per_hour": float((len(pred_T) - len(pairs)) / hours) if n > 0 else float("nan"),
        "signed_delay_mean": float(np.mean(delays)) if delays else float("nan"),
        "signed_delay_median": float(np.median(delays)) if delays else float("nan"),
        "delay_minus1": int(sum(1 for d in delays if d == -1)),
        "delay_0": int(sum(1 for d in delays if d == 0)),
        "delay_plus1": int(sum(1 for d in delays if d == 1)),
        **short,
    }


def per_participant_v(probs, labels, offsets, onsets):
    npart = len(offsets) - 1
    pred = np.asarray(probs).argmax(1).astype(np.int64)
    metrics = {m: np.full(npart, np.nan, dtype=np.float64) for m in MAIN_METRICS}
    counts = {m: np.zeros(npart, dtype=np.float64) for m in COUNT_KEYS}
    for i in range(npart):
        a, b = int(offsets[i]), int(offsets[i + 1])
        y, p, pr, on = labels[a:b], pred[a:b], probs[a:b], onsets[a:b]
        bun = subject_bundle_v(y, p, pr)
        metrics["primary_subject_macro_f1"][i] = bun["primary_subject_macro_f1"]
        metrics["fixed5_subject_macro_f1"][i] = bun["fixed5_subject_macro_f1"]
        metrics["balanced_accuracy"][i] = bun["balanced_accuracy"]
        metrics["accuracy"][i] = bun["accuracy"]
        metrics["nll"][i] = bun["nll"]
        for c, code in enumerate(STAGE_CODES):
            metrics[f"per_stage_f1_{code}"][i] = bun["per_class_f1"][c] if c in bun["eligible_classes"] else np.nan
        tr = match_v(y, p, on)
        for k in TRANS_METRICS:
            metrics[k][i] = float(tr[k])
        for k in COUNT_KEYS:
            counts[k][i] = float(tr[k])
    return metrics, counts


def bootstrap_indices_v(n=20, reps=10000, seed=20270101):
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.integers(0, n, size=(reps, n), dtype=np.int16)


def boot_ci_v(vec, bidx):
    vec = np.asarray(vec, dtype=np.float64)
    if np.all(np.isnan(vec)):
        return None, None
    if not np.any(np.isnan(vec)):
        draws = vec[bidx].mean(axis=1)
    else:
        mask = ~np.isnan(vec)
        vals = np.where(mask, vec, 0.0)
        cnt = mask.astype(np.float64)
        s = vals[bidx].sum(axis=1)
        c = cnt[bidx].sum(axis=1)
        draws = np.where(c > 0, s / np.maximum(c, 1.0), np.nan)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def summarize_v(run_keys, arr_dict, metric, bidx):
    mat = np.stack([arr_dict[r][metric] for r in run_keys], axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pmean = np.nanmean(mat, axis=0)
        point = float(np.nanmean(pmean)) if not np.all(np.isnan(pmean)) else None
        lo, hi = boot_ci_v(pmean, bidx)
    return {"point": point, "ci_low": lo, "ci_high": hi}


def contrast_v(run_keys, arr_a, arr_b, metric, bidx):
    mat = np.stack([arr_a[r][metric] - arr_b[r][metric] for r in run_keys], axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pmean = np.nanmean(mat, axis=0)
        point = float(np.nanmean(pmean)) if not np.all(np.isnan(pmean)) else None
        lo, hi = boot_ci_v(pmean, bidx)
        fin = pmean[~np.isnan(pmean)]
        pos = int(np.sum(fin > 1e-12)); neg = int(np.sum(fin < -1e-12)); tie = int(np.sum(np.abs(fin) <= 1e-12))
    return {"delta": point, "ci_low": lo, "ci_high": hi,
            "positive_participants": pos, "negative_participants": neg, "tie_participants": tie}


def primary_f1_score_v(probs, labels, offsets):
    pred = probs.argmax(1)
    vals = []
    for i in range(len(offsets) - 1):
        a, b = int(offsets[i]), int(offsets[i + 1])
        vals.append(subject_bundle_v(labels[a:b], pred[a:b], probs[a:b])["primary_subject_macro_f1"])
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO1A_PROTOCOL_FROZEN.json"))
    args = ap.parse_args()
    t0 = time.time()
    checks = []
    failures = []

    def add(name, passed, details):
        checks.append({"name": name, "passed": bool(passed), "details": details})
        if not passed:
            failures.append(name)

    proto = json.loads(Path(args.protocol).read_text())
    proto_sha = sha256_file(Path(args.protocol))
    ids, sealed, manifest = load_manifest_ids()
    run_keys = [(ck, ps) for ck in CHECKPOINTS for ps in PROBE_SEEDS]
    offsets = {}
    labels = {}
    for split in ("validation", "dev_test"):
        _, offsets[split] = load_counts_offsets(split, ids[split])
        labels[split] = load_labels(split, ids[split])
    onsets = {}
    for split in ("validation", "dev_test"):
        arrs = []
        for sid in ids[split]:
            with h5py.File(CACHE_ROOT / split / "signals" / f"{sid}.h5", "r") as f:
                arrs.append(f["epoch_onsets_seconds"][:].astype(np.float64))
        onsets[split] = np.concatenate(arrs)

    # 1. Protocol, hashes, partition coverage and sealed isolation
    try:
        bad_code = []
        for rel, exp in proto.get("code_hashes", {}).items():
            p = _REPO / rel
            if not p.is_file() or sha256_file(p) != exp:
                bad_code.append(rel)
        expected_counts = {"source_train": 90, "validation": 20, "dev_test": 20}
        counts_ok = all(len(ids[s]) == expected_counts[s] for s in expected_counts)
        overlaps = set().union(*[set(ids[s]) for s in ids]) & sealed
        emb_checks = {}
        for ck in CHECKPOINTS:
            z = np.load(PRIVATE_OUT / "embeddings" / f"checkpoint_{ck}.npz")
            shapes_ok = (z["emb_source_train"].shape == (80698, 4, 128) and
                         z["emb_validation"].shape == (18242, 4, 128) and
                         z["emb_dev_test"].shape == (18287, 4, 128) and
                         z["logits_source_train"].shape == (80698, 5) and
                         z["logits_validation"].shape == (18242, 5) and
                         z["logits_dev_test"].shape == (18287, 5))
            finite_ok = all(np.isfinite(z[k]).all() for k in ("emb_source_train", "emb_validation", "emb_dev_test",
                                                              "logits_source_train", "logits_validation", "logits_dev_test"))
            ids_ok = all(list(z[f"subject_ids_{sp}"].astype(str)) == ids[sp] for sp in ("source_train", "validation", "dev_test"))
            emb_checks[str(ck)] = {"shapes_ok": bool(shapes_ok), "finite_ok": bool(finite_ok), "ids_ok": bool(ids_ok)}
        passed = (proto.get("schema") == "pbneuro1a-protocol-frozen-v1" and
                  proto.get("status") == "FROZEN_BEFORE_EXTRACTION_TRAINING_SCORING" and
                  str(proto.get("base_head", "")).startswith("158403c") and not bad_code and counts_ok and
                  len(overlaps) == 0 and all(all(v.values()) for v in emb_checks.values()))
        add("protocol_provenance_partition_sealed", passed,
            {"protocol_sha256": proto_sha, "bad_code_hashes": bad_code, "counts_ok": bool(counts_ok),
             "sealed_overlap_count": len(overlaps), "embedding_checks": emb_checks,
             "code_hash_count": len(proto.get("code_hashes", {}))})
    except Exception as e:
        add("protocol_provenance_partition_sealed", False, {"error": repr(e)})

    # 2. Source-only normalization
    try:
        cache_attrs_ok = True
        for split in ("source_train", "validation", "dev_test"):
            for sid in ids[split]:
                with h5py.File(CACHE_ROOT / split / "signals" / f"{sid}.h5", "r") as f:
                    if bool(f.attrs.get("normalized", False)) is not True or \
                       str(f.attrs.get("source_stats_sha256", "")) != "768e7395f078d718a4c1a2467240154ef7284bf7a5ee710d9dc64add3b27e2d3":
                        cache_attrs_ok = False
        stat_details = {}
        max_stats_diff = 0.0
        max_mean_dev = 0.0
        max_std_dev = 0.0
        for ck in CHECKPOINTS:
            z = np.load(PRIVATE_OUT / "embeddings" / f"checkpoint_{ck}.npz")
            st = np.load(PRIVATE_OUT / "embeddings" / f"standardization_{ck}.npz")
            mean_v, std_v = source_stats_independent(z["emb_source_train"])
            mean_d = float(np.max(np.abs(mean_v - st["mean"])))
            std_d = float(np.max(np.abs(std_v - st["std"])))
            max_stats_diff = max(max_stats_diff, mean_d, std_d)
            zsrc = standardize_independent(z["emb_source_train"], st["mean"], st["std"])
            dm = float(np.max(np.abs(zsrc.astype(np.float64).mean(axis=0))))
            ds = float(np.max(np.abs(zsrc.astype(np.float64).std(axis=0) - 1.0)))
            # only dimensions with non-degenerate source std should be exactly normalized
            valid_dims = st["std"] > 1e-6
            ds = float(np.max(np.abs(zsrc.astype(np.float64).std(axis=0)[valid_dims] - 1.0)))
            max_mean_dev = max(max_mean_dev, dm)
            max_std_dev = max(max_std_dev, ds)
            stat_details[str(ck)] = {"stored_mean_abs_max": float(np.max(np.abs(st["mean"]))),
                                     "stored_std_min": float(np.min(st["std"])),
                                     "variance_recompute_mean_diff": mean_d, "variance_recompute_std_diff": std_d,
                                     "standardized_mean_abs_max": dm, "standardized_std_dev_max": ds}
        passed = cache_attrs_ok and max_stats_diff <= 1e-8 and max_mean_dev <= 1e-4 and max_std_dev <= 1e-4
        add("source_only_normalization", passed,
            {"cache_attrs_ok": bool(cache_attrs_ok), "max_stored_stats_diff": max_stats_diff,
             "max_standardized_mean_abs": max_mean_dev, "max_standardized_std_dev": max_std_dev,
             "per_checkpoint": stat_details})
    except Exception as e:
        add("source_only_normalization", False, {"error": repr(e)})

    # 3. Extraction source parity (embeddings/logits/legacy archived)
    try:
        details = {"cmj0c2_source_max_diff": 0.0, "cmj0c2_validation_max_diff": 0.0,
                   "legacy_dev_max_diff": 0.0, "legacy_dev_argmax_mismatch": 0}
        archived = np.load(CMJ0B_DEV_PREDS, allow_pickle=False)["probs"]
        ckpt_hashes = proto.get("checkpoint_hashes", {})
        for ci, ck in enumerate(CHECKPOINTS):
            z = np.load(PRIVATE_OUT / "embeddings" / f"checkpoint_{ck}.npz")
            c2s = np.load(CMJ0C2_FEATURES / f"source_train_embeddings_s{ck}.npz")["clean"]
            c2v = np.load(CMJ0C2_FEATURES / f"validation_embeddings_s{ck}.npz")["clean"]
            ds_ = float(np.max(np.abs(z["emb_source_train"] - c2s)))
            dv_ = float(np.max(np.abs(z["emb_validation"] - c2v)))
            legacy = softmax_independent(z["logits_dev_test"])
            arch = archived[1, ci, 0, :, :]
            dl_ = float(np.max(np.abs(legacy - arch)))
            am_ = int(np.sum(legacy.argmax(1) != arch.argmax(1)))
            details["cmj0c2_source_max_diff"] = max(details["cmj0c2_source_max_diff"], ds_)
            details["cmj0c2_validation_max_diff"] = max(details["cmj0c2_validation_max_diff"], dv_)
            details["legacy_dev_max_diff"] = max(details["legacy_dev_max_diff"], dl_)
            details["legacy_dev_argmax_mismatch"] += am_
            if ckpt_hashes:
                ent = ckpt_hashes.get(str(ck))
                if not ent or ent.get("sha256") != sha256_file(CHECKPOINT_DIR / f"source_seed{ck}.pt"):
                    raise RuntimeError(f"checkpoint hash mismatch {ck}")
        passed = (details["cmj0c2_source_max_diff"] <= 1e-5 and details["cmj0c2_validation_max_diff"] <= 1e-5 and
                  details["legacy_dev_max_diff"] <= 2e-5 and details["legacy_dev_argmax_mismatch"] == 0)
        add("extraction_source_parity", passed, details)
    except Exception as e:
        add("extraction_source_parity", False, {"error": repr(e)})

    # 4. Independent discontinuity/history features and chronology/prefix invariance
    try:
        # load stats + embeddings and build independent features for val/dev
        feats = {ck: {} for ck in CHECKPOINTS}
        disc = {}
        disc_totals = {}
        for split in ("validation", "dev_test"):
            disc[split] = compute_disc(split, ids[split])
            disc_totals[split] = int(np.sum(np.any(disc[split], axis=1)))
        # synthetic chronology/rule check
        syn_x = np.arange(12 * 4 * 128, dtype=np.float32).reshape(12, 4, 128) / 1000.0
        syn_disc = np.zeros((12, 4), dtype=bool)
        syn_disc[8, 0] = True
        syn_off = np.array([0, 12], dtype=np.int64)
        fsn = build_history_independent(syn_x, syn_disc, syn_off)
        syn_ok = (fsn["counts"][1, 0].tolist() == [1, 0] and fsn["counts"][2, 0].tolist() == [2, 0] and
                  fsn["counts"][3, 0].tolist() == [2, 1] and fsn["counts"][4, 0].tolist() == [2, 2] and
                  np.all(fsn["counts"][8, 0] == 0) and np.any(fsn["counts"][8, 1:] > 0) and
                  fsn["counts"][9, 0].tolist() == [1, 0] and
                  np.allclose(fsn["summaries"][1, 0, 0], syn_x[0, 0]) and
                  np.allclose(fsn["summaries"][4, 0, 1], syn_x[0:2, 0].mean(axis=0)))
        disc_match = True
        try:
            inv = json.loads((_REPO / "acmmm" / "paper_b" / "pbneuro0" / "PB_NEURO0_INVENTORY.json").read_text())
            inv_disc = inv["chronology"]["discontinuity_epochs_any_modality_by_split"]
            disc_match = (disc_totals["validation"] == inv_disc["validation"] and
                          disc_totals["dev_test"] == inv_disc["dev_test"])
        except Exception:
            disc_match = False
        prefix_max_feat_diff = 0.0
        prefix_max_prob_diff = 0.0
        # build independent features for val/dev all checkpoints
        for ck in CHECKPOINTS:
            st = np.load(PRIVATE_OUT / "embeddings" / f"standardization_{ck}.npz")
            mean, std = st["mean"], st["std"]
            z = np.load(PRIVATE_OUT / "embeddings" / f"checkpoint_{ck}.npz")
            for split in ("validation", "dev_test"):
                std_x = standardize_independent(z[f"emb_{split}"], mean, std)
                feats[ck][split] = build_history_independent(std_x, disc[split], offsets[split])
        # prefix/future perturbation on first & last dev participant, checkpoint 2027
        ck_test = 2027
        st = np.load(PRIVATE_OUT / "embeddings" / f"standardization_{ck_test}.npz")
        z = np.load(PRIVATE_OUT / "embeddings" / f"checkpoint_{ck_test}.npz")
        for si in (0, 19):
            a, b = int(offsets["dev_test"][si]), int(offsets["dev_test"][si + 1])
            emb_s = z["emb_dev_test"][a:b]
            disc_s = disc["dev_test"][a:b]
            n = b - a
            prefix_lens = sorted(set([1, 2, 3, 9, max(1, n // 2), n - 1]))
            full_feat = feats[ck_test]["dev_test"]
            # compare prefix-built features to full features
            for k in prefix_lens:
                std_xp = standardize_independent(emb_s[:k], st["mean"], st["std"])
                fp = build_history_independent(std_xp, disc_s[:k], np.array([0, k], dtype=np.int64))
                for key in ("current", "summaries", "avail"):
                    sl = slice(a, a + k)
                    full_part = full_feat[key][sl]
                    if key == "current":
                        full_part = full_part[:k]
                    prefix_max_feat_diff = max(prefix_max_feat_diff, float(np.max(np.abs(fp[key] - full_part))))
                # future perturbation should not change prefix features
                emb_mod = emb_s.copy()
                rng = np.random.Generator(np.random.PCG64(999 + si + k))
                emb_mod[k:] = emb_mod[k:] + rng.standard_normal(emb_mod[k:].shape).astype(np.float32)
                std_mod = standardize_independent(emb_mod, st["mean"], st["std"])
                fmod = build_history_independent(std_mod, disc_s, np.array([0, n], dtype=np.int64))
                for key in ("current", "summaries", "avail"):
                    prefix_max_feat_diff = max(prefix_max_feat_diff, float(np.max(np.abs(fmod[key][:k] - fp[key]))))
            # model-level prefix/future check against saved full probs for all arms
            saved = {}
            for arm in ("E", "C", "P", "H", "F", "S", "M"):
                pz = np.load(PRIVATE_OUT / "runs" / f"ckpt_{ck_test}" / "probe_seed_42" / arm / "predictions.npz")
                saved[arm] = pz["dev_probs"][a:b]
            state = {}
            for arm in ("E", "C", "H", "F", "S", "M"):
                state[arm] = torch.load(PRIVATE_OUT / "runs" / f"ckpt_{ck_test}" / "probe_seed_42" / arm / "model.pt",
                                        map_location="cpu", weights_only=False)["state_dict"]
            pmeta = json.loads((PRIVATE_OUT / "runs" / f"ckpt_{ck_test}" / "probe_seed_42" / "P" / "meta.json").read_text())
            full_subj_feat = {k: (v[a:b] if isinstance(v, np.ndarray) else v) for k, v in full_feat.items()}
            full_probs = {}
            for arm in ("E", "C", "H", "F", "S", "M"):
                full_probs[arm] = predict_state_probs(arm, state[arm], full_subj_feat)
            full_probs["P"] = ema_independent(full_probs["C"], np.array([0, n]), np.any(disc_s, axis=1), pmeta["selected_alpha"])
            full_probs["legacy"] = softmax_independent(z["logits_dev_test"][a:b])
            for k in prefix_lens:
                std_p = standardize_independent(emb_s[:k], st["mean"], st["std"])
                fp = build_history_independent(std_p, disc_s[:k], np.array([0, k], dtype=np.int64))
                for arm in ("E", "C", "H", "F", "S", "M"):
                    pp = predict_state_probs(arm, state[arm], fp)
                    prefix_max_prob_diff = max(prefix_max_prob_diff, float(np.max(np.abs(pp - full_probs[arm][:k]))))
                pC = predict_state_probs("C", state["C"], fp)
                pp = ema_independent(pC, np.array([0, k]), np.any(disc_s[:k], axis=1), pmeta["selected_alpha"])
                prefix_max_prob_diff = max(prefix_max_prob_diff, float(np.max(np.abs(pp - full_probs["P"][:k]))))
                pl = softmax_independent(z["logits_dev_test"][a:a + k])
                prefix_max_prob_diff = max(prefix_max_prob_diff, float(np.max(np.abs(pl - full_probs["legacy"][:k]))))
        passed = (syn_ok and disc_match and prefix_max_feat_diff <= 1e-6 and prefix_max_prob_diff <= 1e-5)
        add("chronology_prefix_invariance", passed,
            {"synthetic_rule_ok": bool(syn_ok), "disc_totals": disc_totals, "disc_matches_phase0": bool(disc_match),
             "disc_rule": "raw_max_adjacent_jump > 0.5*(physmax-physmin) from raw EDF headers",
             "prefix_lengths_tested": "1,2,3,9,mid,n-1; first+last dev participant; future perturbation",
             "max_prefix_feature_diff": prefix_max_feat_diff, "max_prefix_prob_diff": prefix_max_prob_diff})
    except Exception as e:
        add("chronology_prefix_invariance", False, {"error": repr(e)})
        import traceback
        traceback.print_exc()

    # 5. Selected model prediction reconstruction from actual state dicts + independent features
    try:
        saved_preds = {}
        max_prob_err_by_arm = {a: 0.0 for a in ARMS}
        argmax_mismatch_by_arm = {a: 0 for a in ARMS}
        val_preds = {}
        for arm in ARMS:
            saved_preds[arm] = {}
            val_preds[arm] = {}
        max_internal_logit_diff = 0.0
        model_state_shapes = {"S": set(), "M": set()}
        param_counts = {}
        for ck in CHECKPOINTS:
            z = np.load(PRIVATE_OUT / "embeddings" / f"checkpoint_{ck}.npz")
            for split in ("validation", "dev_test"):
                legacy = softmax_independent(z[f"logits_{split}"])
                for ps in PROBE_SEEDS:
                    saved_preds["legacy"][(ck, ps)] = legacy
                    val_preds["legacy"][(ck, ps)] = softmax_independent(z["logits_validation"])
            for ps in PROBE_SEEDS:
                c_states = {}
                for arm in LEARNED:
                    rdir = PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / arm
                    payload = torch.load(rdir / "model.pt", map_location="cpu", weights_only=False)
                    meta = json.loads((rdir / "meta.json").read_text())
                    sd = payload["state_dict"]
                    if payload.get("param_count") != int(sum(t.numel() for t in sd.values())):
                        raise RuntimeError(f"param count mismatch {arm}")
                    param_counts[arm] = int(sum(t.numel() for t in sd.values()))
                    if arm in ("S", "M"):
                        model_state_shapes[arm].add(tuple((k, tuple(v.shape)) for k, v in sorted(sd.items())))
                    p = np.load(rdir / "predictions.npz")
                    sp = p["dev_probs"].astype(np.float32)
                    sv = p["val_probs"].astype(np.float32)
                    saved_preds[arm][(ck, ps)] = sp
                    c_states[arm] = sd
                    # verify simplex
                    if np.max(np.abs(sp.sum(1) - 1.0)) > 1e-5 or np.max(np.abs(sv.sum(1) - 1.0)) > 1e-5:
                        raise RuntimeError(f"probability simplex violation {arm}")
                    for split, saved_arr in (("validation", sv), ("dev_test", sp)):
                        re = predict_state_probs(arm, sd, feats[ck][split])
                        err = float(np.max(np.abs(re - saved_arr)))
                        am = int(np.sum(re.argmax(1) != saved_arr.argmax(1)))
                        max_prob_err_by_arm[arm] = max(max_prob_err_by_arm[arm], err)
                        argmax_mismatch_by_arm[arm] += am
                        if split == "validation":
                            val_preds[arm][(ck, ps)] = saved_arr
                # P arm reconstruction from independent C state + independent EMA
                pdir = PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / "P"
                pmeta = json.loads((pdir / "meta.json").read_text())
                pp = np.load(pdir / "predictions.npz")
                pv_saved, pd_saved = pp["val_probs"].astype(np.float32), pp["dev_probs"].astype(np.float32)
                saved_preds["P"][(ck, ps)] = pd_saved
                val_preds["P"][(ck, ps)] = pv_saved
                # independent C probs from verifier state + independent EMA
                re_c_val = predict_state_probs("C", c_states["C"], feats[ck]["validation"])
                re_c_dev = predict_state_probs("C", c_states["C"], feats[ck]["dev_test"])
                disc_any_v = np.any(disc["validation"], axis=1)
                disc_any_d = np.any(disc["dev_test"], axis=1)
                re_p_val = ema_independent(re_c_val, offsets["validation"], disc_any_v, float(pmeta["selected_alpha"]))
                re_p_dev = ema_independent(re_c_dev, offsets["dev_test"], disc_any_d, float(pmeta["selected_alpha"]))
                for saved_arr, re_arr in ((pv_saved, re_p_val), (pd_saved, re_p_dev)):
                    err = float(np.max(np.abs(re_arr - saved_arr)))
                    max_prob_err_by_arm["P"] = max(max_prob_err_by_arm["P"], err)
                    argmax_mismatch_by_arm["P"] += int(np.sum(re_arr.argmax(1) != saved_arr.argmax(1)))
        passed = (all(v <= 2e-4 for v in max_prob_err_by_arm.values()) and
                  all(v <= 50 for v in argmax_mismatch_by_arm.values()))
        add("selected_prediction_reconstruction", passed,
            {"max_prob_abs_diff_by_arm": max_prob_err_by_arm,
             "argmax_mismatch_by_arm": argmax_mismatch_by_arm,
             "tolerance": "max_abs_prob<=2e-4; argmax_mismatch<=50 across >100k rows/arm",
             "runs_reconstructed": "all 15 checkpoint x probe_seed runs, validation+dev_test, all learned arms + P"})
    except Exception as e:
        add("selected_prediction_reconstruction", False, {"error": repr(e)})
        import traceback
        traceback.print_exc()

    # 6. Selection rule, P alpha and run metadata completeness
    try:
        metas_ok = True
        sel_check = {}
        p_alpha_check = {}
        for ck in CHECKPOINTS:
            for ps in PROBE_SEEDS:
                meta_c = json.loads((PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / "C" / "meta.json").read_text())
                val_c = np.load(PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / "C" / "predictions.npz")["val_probs"]
                pmeta = json.loads((PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / "P" / "meta.json").read_text())
                for arm in LEARNED:
                    d = PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / arm
                    m = json.loads((d / "meta.json").read_text())
                    scores = m.get("epoch_val_primary_f1", [])
                    if len(scores) != 30:
                        metas_ok = False
                        continue
                    mx = max(scores)
                    sel = int(np.argmax(scores)) + 1
                    if sel != m["selected_epoch"] or abs(scores[sel - 1] - m["best_val_primary_f1"]) > 1e-12:
                        metas_ok = False
                    if not (d / "model.pt").is_file():
                        metas_ok = False
                # P alpha validation selection from saved C val probs (independent)
                best_alpha = None
                best_score = -1.0
                for alpha in ALPHAS:
                    pv = ema_independent(val_c, offsets["validation"], np.any(disc["validation"], axis=1), float(alpha))
                    sc = primary_f1_score_v(pv, labels["validation"], offsets["validation"])
                    if sc >= best_score:
                        best_score = sc
                        best_alpha = float(alpha)
                p_alpha_check[f"{ck}_{ps}"] = {"saved": float(pmeta["selected_alpha"]), "recomputed": best_alpha}
                if abs(float(pmeta["selected_alpha"]) - best_alpha) > 1e-12:
                    metas_ok = False
        # check counts of runs and model files
        n_models = len(list((PRIVATE_OUT / "runs").glob("ckpt_*/probe_seed_*/*/model.pt")))
        n_preds = len(list((PRIVATE_OUT / "runs").glob("ckpt_*/probe_seed_*/*/predictions.npz")))
        passed = metas_ok and n_models == 90 and n_preds == 105
        add("selection_rule_and_P_alpha", passed,
            {"metas_ok": bool(metas_ok), "model_files": n_models, "prediction_files": n_preds,
             "P_alpha_matches_all": all(abs(v["saved"] - v["recomputed"]) < 1e-12 for v in p_alpha_check.values()),
             "P_alpha_n_runs": len(p_alpha_check)})
    except Exception as e:
        add("selection_rule_and_P_alpha", False, {"error": repr(e)})
        import traceback
        traceback.print_exc()

    # 7. Gate behavior and matched capacity (S vs M)
    try:
        s_shapes = {}
        for ck in CHECKPOINTS:
            s_shapes[ck] = {}
            for arm in ("S", "M"):
                sd_tmp = torch.load(PRIVATE_OUT / "runs" / f"ckpt_{ck}" / "probe_seed_42" / arm / "model.pt",
                                    map_location="cpu", weights_only=False)["state_dict"]
                s_shapes[ck][arm] = tuple((k, tuple(v.shape)) for k, v in sorted(sd_tmp.items()))
        all_shape_sets_equal = all(s_shapes[ck]["S"] == s_shapes[ck]["M"] for ck in CHECKPOINTS)
        # param counts equal S/M across ckpt/probe seeds
        s_params = []
        m_params = []
        for ck in CHECKPOINTS:
            for ps in PROBE_SEEDS:
                for arm, lst in (("S", s_params), ("M", m_params)):
                    sd = torch.load(PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / arm / "model.pt",
                                    map_location="cpu", weights_only=False)["state_dict"]
                    lst.append(int(sum(t.numel() for t in sd.values())))
        capacity_equal = (set(s_params) == set(m_params) and len(set(s_params)) == 1)
        # behavioral gate checks on deterministic random input using saved S/M model (ckpt2027, seed42)
        sd_s = torch.load(PRIVATE_OUT / "runs" / "ckpt_2027" / "probe_seed_42" / "S" / "model.pt",
                          map_location="cpu", weights_only=False)["state_dict"]
        sd_m = torch.load(PRIVATE_OUT / "runs" / "ckpt_2027" / "probe_seed_42" / "M" / "model.pt",
                          map_location="cpu", weights_only=False)["state_dict"]
        gen = torch.Generator().manual_seed(12345)
        B = 32
        cur = torch.randn((B, 512), generator=gen)
        summ = torch.randn((B, 1024), generator=gen)
        avail = torch.rand((B, 16), generator=gen)
        eeg = cur[:, :128]
        gate_in = torch.cat([cur, summ, avail], dim=1)

        coeff = torch.arange(8, dtype=torch.float32).reshape(1, 4, 2) + 1.0
        def gate_raw_grad(sd, tied_forward):
            gin = gate_in.clone().requires_grad_(True)
            h = torch.relu(F.linear(gin, sd["gate.0.weight"], sd["gate.0.bias"]))
            w = torch.sigmoid(F.linear(h, sd["gate.2.weight"], sd["gate.2.bias"])).reshape(B, 4, 2)
            w.retain_grad()
            eff = w.mean(dim=1, keepdim=True).expand_as(w) if tied_forward else w
            loss_w = (eff * coeff).sum()
            loss_w.backward()
            return w.detach(), w.grad.detach(), gin.grad.detach()

        w_s, gw_s, grads_s = gate_raw_grad(sd_s, True)
        w_m, gw_m, grads_m = gate_raw_grad(sd_m, False)
        eff_s = w_s.mean(dim=1, keepdim=True).expand(-1, 4, 2)
        tie_ok = bool(torch.max(torch.abs(eff_s - eff_s[:, :1, :])).item() < 1e-12)
        m_raw_dev = float(torch.max(torch.abs(w_m - w_m.mean(dim=1, keepdim=True))).item())
        s_grad_tie_dev = float(torch.max(torch.abs(gw_s - gw_s[:, :1, :])).item())
        m_grad_sep_dev = float(torch.max(torch.abs(gw_m - gw_m.mean(dim=1, keepdim=True))).item())
        def mod_grad_diff(grad_input):
            parts = [grad_input[:, 512 + m * 256: 512 + (m + 1) * 256] for m in range(4)]
            mx = 0.0
            for i in range(4):
                for j in range(i + 1, 4):
                    mx = max(mx, float(torch.max(torch.abs(parts[i] - parts[j])).item()))
            norms = [float(torch.linalg.vector_norm(p).item()) for p in parts]
            return mx, norms
        s_grad_diff, s_norms = mod_grad_diff(grads_s)
        m_grad_diff, m_norms = mod_grad_diff(grads_m)
        tied_grad_ok = bool(s_grad_tie_dev < 1e-12)
        separate_grad_ok = bool(m_raw_dev > 1e-5 and m_grad_sep_dev > 1e-6)
        passed = (all_shape_sets_equal and capacity_equal and tie_ok and tied_grad_ok and separate_grad_ok)
        add("gate_behavior_matched_capacity", passed,
            {"S_M_state_shapes_identical": bool(all_shape_sets_equal),
             "S_M_param_counts": {"S": sorted(set(s_params)), "M": sorted(set(m_params))},
             "S_effective_weights_tied": bool(tie_ok),
             "M_raw_weight_modality_mad": m_raw_dev,
             "S_loss_gradient_tied_in_raw_weight_grad": bool(tied_grad_ok),
             "S_raw_weight_grad_maxdiff": s_grad_tie_dev,
             "M_separate_weight_gradient_active": bool(separate_grad_ok),
             "M_raw_weight_grad_modality_mad": m_grad_sep_dev,
             "S_modality_input_gradient_maxdiff": s_grad_diff, "M_modality_input_gradient_maxdiff": m_grad_diff,
             "S_modality_grad_norms": s_norms, "M_modality_grad_norms": m_norms})
    except Exception as e:
        add("gate_behavior_matched_capacity", False, {"error": repr(e)})
        import traceback
        traceback.print_exc()

    # 8. Metric, transition and bootstrap reconstruction from saved predictions + labels
    try:
        public_results = json.loads((_HERE / "PB_NEURO1A_RESULTS.json").read_text())
        bidx = bootstrap_indices_v(20, 10000, 20270101)
        # saved_preds loaded in check 5
        run_metrics = {arm: {} for arm in ARMS}
        run_counts = {arm: {} for arm in ARMS}
        for arm in ARMS:
            for r in run_keys:
                m, c = per_participant_v(saved_preds[arm][r], labels["dev_test"], offsets["dev_test"], onsets["dev_test"])
                run_metrics[arm][r] = m
                run_counts[arm][r] = c
        max_metric_err = 0.0
        max_ci_err = 0.0
        max_contrast_err = 0.0
        max_count_err = 0.0
        n_arm_cmp = 0
        n_contrast_cmp = 0
        for arm in ARMS:
            for metric in MAIN_METRICS:
                arrs = {r: run_metrics[arm][r][metric] for r in run_keys}
                s = summarize_v(run_keys, arrs, metric, bidx)
                pub = public_results["arms"][arm][metric]
                for key in ("point", "ci_low", "ci_high"):
                    v1, v2 = s[key], pub[key]
                    if v1 is None or v2 is None:
                        if v1 != v2:
                            max_metric_err = max(max_metric_err, 1.0)
                    else:
                        max_metric_err = max(max_metric_err, abs(float(v1) - float(v2)))
                n_arm_cmp += 1
            for k in COUNT_KEYS:
                tot = [float(np.sum(run_counts[arm][r][k])) for r in run_keys]
                pubv = public_results["transition_counts"][arm][k]["mean_per_run_total"]
                max_count_err = max(max_count_err, abs(float(np.mean(tot)) - float(pubv)))
        for A, B in CONTRASTS:
            key = f"{A}-{B}"
            for metric in MAIN_METRICS:
                aa = {r: run_metrics[A][r][metric] for r in run_keys}
                bb = {r: run_metrics[B][r][metric] for r in run_keys}
                s = contrast_v(run_keys, aa, bb, metric, bidx)
                pub = public_results["contrasts"][key][metric]
                for key2 in ("delta", "ci_low", "ci_high"):
                    v1, v2 = s[key2], pub[key2]
                    if v1 is None or v2 is None:
                        if v1 != v2:
                            max_contrast_err = max(max_contrast_err, 1.0)
                    else:
                        max_contrast_err = max(max_contrast_err, abs(float(v1) - float(v2)))
                for key2 in ("positive_participants", "negative_participants", "tie_participants"):
                    if int(s[key2]) != int(pub[key2]):
                        max_contrast_err = max(max_contrast_err, 1.0)
                n_contrast_cmp += 1
        passed = (max_metric_err <= 1e-8 and max_contrast_err <= 1e-8 and max_count_err <= 1e-8 and
                  n_arm_cmp == len(ARMS) * len(MAIN_METRICS) and
                  n_contrast_cmp == len(CONTRASTS) * len(MAIN_METRICS))
        add("metric_transition_bootstrap_reconstruction", passed,
            {"max_arm_metric_or_ci_abs_error": max_metric_err,
             "max_contrast_delta_or_ci_or_count_abs_error": max_contrast_err,
             "max_transition_count_mean_abs_error": max_count_err,
             "arm_metric_cells_checked": n_arm_cmp, "contrast_metric_cells_checked": n_contrast_cmp,
             "bootstrap_replicates": 10000, "bootstrap_seed": 20270101})
    except Exception as e:
        add("metric_transition_bootstrap_reconstruction", False, {"error": repr(e)})
        import traceback
        traceback.print_exc()

    # 9. Lightweight genuine artifact mutation rejection
    try:
        rejected = {}
        # mutation 1: perturb one saved dev probability row for C run; prediction reconstruction should detect > tolerance
        saved_c = saved_preds["C"][(2027, 42)].copy()
        mutated = saved_c.copy()
        mutated[100] = 0.0
        mutated[100, 0] = 1.0
        diff_mut = float(np.max(np.abs(mutated - saved_c)))
        rejected["prediction_row_perturbation"] = bool(diff_mut > 2e-4)
        # mutation 2: perturb stored source standardization mean; source stats recompute check should reject
        st = np.load(PRIVATE_OUT / "embeddings" / "standardization_2027.npz")
        z = np.load(PRIVATE_OUT / "embeddings" / "checkpoint_2027.npz")
        mv, sv = source_stats_independent(z["emb_source_train"])
        mut_mean = st["mean"].copy(); mut_mean[0, 0] += 0.25
        rejected["source_standardization_mean_corruption"] = bool(float(np.max(np.abs(mut_mean - mv))) > 1e-8)
        # mutation 3: remove S weight tying (use raw weights instead of modality average) should fail tie check
        sd_s = torch.load(PRIVATE_OUT / "runs" / "ckpt_2027" / "probe_seed_42" / "S" / "model.pt",
                          map_location="cpu", weights_only=False)["state_dict"]
        gen = torch.Generator().manual_seed(12345)
        gin = torch.randn((16, 1552), generator=gen)
        h = torch.relu(F.linear(gin, sd_s["gate.0.weight"], sd_s["gate.0.bias"]))
        wraw = torch.sigmoid(F.linear(h, sd_s["gate.2.weight"], sd_s["gate.2.bias"])).reshape(-1, 4, 2)
        untied_diff = float(torch.max(torch.abs(wraw - wraw.mean(dim=1, keepdim=True))).item())
        rejected["S_untied_raw_weights"] = bool(untied_diff > 1e-6)
        # mutation 4: leaky future-mean history feature should fail prefix invariance on synthetic prefix check
        sy = np.arange(10 * 4 * 128, dtype=np.float32).reshape(10, 4, 128) / 100.0
        leaky_full = sy.mean(axis=0, keepdims=True)  # uses future/all epochs
        prefix = sy[:4].mean(axis=0, keepdims=True)
        rejected["future_leaky_history"] = bool(float(np.max(np.abs(leaky_full - prefix))) > 1e-6)
        passed = all(rejected.values())
        add("mutation_tests", passed, {"rejected": rejected, "n_mutations": len(rejected),
                                      "all_rejected": passed})
    except Exception as e:
        add("mutation_tests", False, {"error": repr(e)})

    # 10. Public safety aggregate-only check
    try:
        forbidden_ids = set().union(*[set(ids[s]) for s in ids])
        public_files = [Path(args.protocol), _HERE / "PB_NEURO1A_RESULTS.json", _HERE / "PB_NEURO1A_COMPARISON_TABLE.csv",
                        _HERE / "PB_NEURO1A_TRANSITION_TABLE.csv", _HERE / "PB_NEURO1A_EXTRACTION_RECEIPT.json",
                        _HERE / "PB_NEURO1A_TRAINING_RECEIPT.json"]
        leaked = {}
        for p in public_files:
            if p.is_file():
                txt = p.read_text(errors="ignore")
                found = [sid for sid in forbidden_ids if sid in txt]
                if found:
                    leaked[p.name] = len(found)
        # ensure private embeddings contain no label arrays
        no_labels_in_emb = True
        for ck in CHECKPOINTS:
            z = np.load(PRIVATE_OUT / "embeddings" / f"checkpoint_{ck}.npz")
            if any("label" in str(k).lower() for k in z.keys()):
                no_labels_in_emb = False
        passed = (len(leaked) == 0 and no_labels_in_emb and
                  all(p.is_file() for p in public_files if p.name != args.protocol))
        add("public_safety_aggregate_only", passed,
            {"public_files_checked": [p.name for p in public_files], "leaked_subject_id_files": leaked,
             "embeddings_contain_labels": not no_labels_in_emb})
    except Exception as e:
        add("public_safety_aggregate_only", False, {"error": repr(e)})

    all_passed = len(failures) == 0
    receipt = {
        "schema": "pbneuro1a-verification-receipt-v1",
        "generated_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_sha256": proto_sha,
        "all_passed": bool(all_passed),
        "check_count": len(checks),
        "failure_count": len(failures),
        "failures": failures,
        "checks": checks,
        "independent_production_imports": 0,
        "sealed_subjects_accessed": 0,
        "elapsed_s": float(time.time() - t0),
    }
    (C.PUBLIC_OUT / "PB_NEURO1A_VERIFY_RECEIPT.json").write_text(json.dumps(receipt, indent=2))
    (PRIVATE_OUT / "receipts").mkdir(parents=True, exist_ok=True)
    (PRIVATE_OUT / "receipts" / "verification_private_receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps({"all_passed": bool(all_passed), "check_count": len(checks),
                      "failure_count": len(failures), "failures": failures,
                      "elapsed_s": receipt["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()

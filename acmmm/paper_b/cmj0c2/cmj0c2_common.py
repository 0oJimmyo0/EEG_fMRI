#!/usr/bin/env python3
"""CMJ-0C2 shared constants/formulas for production pipeline (not imported by independent replay)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_CMJ0B = _HERE.parent / "cmj0b"
if str(_CMJ0B) not in sys.path:
    sys.path.insert(0, str(_CMJ0B))

SEEDS = [2027, 2028, 2029]
MODALITIES = ["EEG", "EOG", "EMG", "ECG"]
MODALITY_SLICES = {"EEG": (0, 4), "EOG": (4, 6), "EMG": (6, 7), "ECG": (7, 8)}
CONDITIONS = [
    "EEG_dropout", "EOG_dropout", "EMG_dropout", "ECG_dropout",
    "EEG_noise", "EOG_noise", "EMG_noise", "ECG_noise",
]
STREAMS = ["clean"] + CONDITIONS
STREAM_INDEX = {s: i for i, s in enumerate(STREAMS)}
CONDITION_INDEX = {c: i for i, c in enumerate(CONDITIONS)}
CONDITION_TARGET = {
    "clean": None,
    "EEG_dropout": "EEG", "EOG_dropout": "EOG", "EMG_dropout": "EMG", "ECG_dropout": "ECG",
    "EEG_noise": "EEG", "EOG_noise": "EOG", "EMG_noise": "EMG", "ECG_noise": "ECG",
}
CONDITION_MODALITY_INDEX = {s: (-1 if CONDITION_TARGET[s] is None else MODALITIES.index(CONDITION_TARGET[s])) for s in STREAMS}
QUALITY_INDICATORS = [
    "zero_fraction", "mean", "std", "mean_abs", "rms", "max_abs",
    "excess_kurtosis", "line_length", "clipped_fraction_abs_ge_20",
]
ROLE_SPLIT_SEED = 2041
BOOTSTRAP_SEED = 2030
BOOTSTRAP_REPLICATES = 10000
PRIMARY_FAMILY = "ridge"
RIDGE_LAMBDAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
MLP_PREDICTOR_WD = 1e-4
CLASSIFIER_WD_GRID = [1e-4, 1e-2]
DETECTOR_WD_GRID = [1e-4, 1e-2, 1e-1]
TRAIN_LR = 1e-3
TRAIN_BETAS = (0.9, 0.999)
TRAIN_EPS = 1e-8
BATCH_SIZE = 256
MAX_EPOCHS = 30
PATIENCE = 5
TIE_TOL = 1e-12
CAL_EPS = 1e-6
RESIDUAL_STD_EPS = 1e-6
THRESHOLD_QUANTILE = 0.99
R2_EPS = 1e-12


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_seed(label: str) -> int:
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "little")


def make_roles(source_train_ids):
    ids = sorted(source_train_ids)
    assert len(ids) == 90
    perm = np.random.Generator(np.random.PCG64(ROLE_SPLIT_SEED)).permutation(np.array(ids, dtype=object))
    return {
        "algorithm": "PCG64(2041).permutation(sorted source_train subject IDs)",
        "split_seed": ROLE_SPLIT_SEED,
        "fit": [str(x) for x in perm[:54]],
        "select": [str(x) for x in perm[54:72]],
        "calibrate": [str(x) for x in perm[72:90]],
        "validation": "separate 20 validation participants from frozen CMJ-0A partition",
    }


def corrupt_modality(clean_mod: torch.Tensor, subject_id: str, condition: str) -> torch.Tensor:
    """Exact CMJ-0B operator applied to a single modality tensor (n,C_mod,3000)."""
    modality, op = condition.split("_", 1)
    if modality != CONDITION_TARGET[condition]:
        raise ValueError(f"condition/modality mismatch {condition}")
    if op == "dropout":
        return torch.zeros_like(clean_mod)
    if op == "noise":
        n, c, l = clean_mod.shape
        seed = sha_seed(f"cmj0b_noise_v1|{subject_id}|{modality}")
        rng = np.random.Generator(np.random.PCG64(seed))
        noise = rng.standard_normal((n, c, l), dtype=np.float32) * 3.0
        noise_t = torch.from_numpy(noise).to(device=clean_mod.device, dtype=clean_mod.dtype)
        return torch.clamp(clean_mod + noise_t, -20.0, 20.0)
    raise ValueError(condition)


def quality_indicators_torch(x: torch.Tensor) -> torch.Tensor:
    """x: (B,C,L) normalized modality input -> (B,9) finite quality indicators, in QUALITY_INDICATORS order."""
    x = x.to(torch.float32)
    B, C, L = x.shape
    xf = x.reshape(B, C * L)
    mean = xf.mean(dim=1)
    var = ((xf - mean[:, None]) ** 2).mean(dim=1)
    std = torch.sqrt(var)
    mean_abs = xf.abs().mean(dim=1)
    rms = torch.sqrt((xf * xf).mean(dim=1))
    max_abs = xf.abs().amax(dim=1)
    zero_fraction = (xf.abs() <= 1e-8).to(torch.float32).mean(dim=1)
    clipped = (xf.abs() >= 20.0).to(torch.float32).mean(dim=1)
    centered = xf - mean[:, None]
    fourth = (centered ** 4).mean(dim=1)
    kurt_mask = var > 1e-12
    kurt_denom = torch.where(kurt_mask, var * var, torch.ones_like(var))
    excess_kurtosis = torch.where(kurt_mask, fourth / kurt_denom - 3.0, torch.zeros_like(var))
    line_length = (x[:, :, 1:] - x[:, :, :-1]).abs().mean(dim=(1, 2))
    out = torch.stack([zero_fraction, mean, std, mean_abs, rms, max_abs,
                       excess_kurtosis, line_length, clipped], dim=1)
    if not bool(torch.isfinite(out).all()):
        raise RuntimeError("non-finite quality indicator encountered")
    return out


def standardize_fit(x: np.ndarray):
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.sqrt(np.mean((x.astype(np.float64) - mean.astype(np.float64)) ** 2, axis=0) + 1e-16).astype(np.float32)
    return mean, std


def calibration_score(residuals: np.ndarray, mean: np.ndarray, std: np.ndarray, eps: float = RESIDUAL_STD_EPS) -> np.ndarray:
    z = (NP_FLOAT64(residuals) - NP_FLOAT64(mean)) / (NP_FLOAT64(std) + eps)
    return np.sqrt(np.mean(z * z, axis=-1)).astype(np.float32)


def NP_FLOAT64(x):
    return np.asarray(x, dtype=np.float64)


def ridge_fit_sklearn_objective(X: np.ndarray, Y: np.ndarray, lam: float):
    """Fit sklearn Ridge objective semantics in standardized space: minimize ||Yc-XcW||^2 + lam||W||^2 with unpenalized intercept.

    X/Y expected already fit-role standardized. Xc=X-mean_X, Yc=Y-mean_Y; W solves (Xc^T Xc + lam I) W = Xc^T Yc in float64;
    returns W, intercept in standardized target space.
    """
    Xd = np.asarray(X, dtype=np.float64); Yd = np.asarray(Y, dtype=np.float64)
    mx = Xd.mean(axis=0); my = Yd.mean(axis=0)
    Xc = Xd - mx; Yc = Yd - my
    d = Xc.shape[1]
    XtX = Xc.T @ Xc
    XtY = Xc.T @ Yc
    W = np.linalg.solve(XtX + float(lam) * np.eye(d), XtY)
    b = my - mx @ W
    return W.astype(np.float32), b.astype(np.float32)


def ridge_predict_standardized(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.asarray(X, dtype=np.float32) @ W + b).astype(np.float32)


def temporal_mismatch_indices(subject_lengths, offset: int = 64):
    """Return per-epoch donor indices for synchronized circular ±offset within each participant."""
    idx = np.zeros(sum(subject_lengths), dtype=np.int64)
    start = 0
    for n in subject_lengths:
        n = int(n)
        if n <= abs(offset):
            raise RuntimeError(f"subject length {n} too short for ±{offset} circular mismatch")
        t = np.arange(n, dtype=np.int64)
        idx[start:start + n] = start + ((t + offset) % n)
        start += n
    return idx


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)


def f1_binary_np(y_true: np.ndarray, y_pred: np.ndarray, cls: int) -> float:
    y_true = np.asarray(y_true).reshape(-1); y_pred = np.asarray(y_pred).reshape(-1)
    tp = int(np.sum((y_true == cls) & (y_pred == cls)))
    fp = int(np.sum((y_true != cls) & (y_pred == cls)))
    fn = int(np.sum((y_true == cls) & (y_pred != cls)))
    den = 2 * tp + fp + fn
    return float(2.0 * tp / den) if den > 0 else 0.0


def subject_macro_f1_n(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    y_true = np.asarray(y_true).reshape(-1); y_pred = np.asarray(y_pred).reshape(-1)
    present = sorted(int(c) for c in np.unique(y_true))
    if not present:
        raise ValueError("empty ground truth")
    per = [f1_binary_np(y_true, y_pred, c) for c in range(int(n_classes))]
    return float(np.mean([per[c] for c in present if c < int(n_classes)]))


def subject_primary_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return subject_macro_f1_n(y_true, y_pred, 5)


def ridge_predict_raw(X: np.ndarray, npz, prefix: str) -> np.ndarray:
    """Predict raw target embeddings from fitted standardized-space ridge model."""
    xmean = npz[f"{prefix}_xmean"]; xstd = npz[f"{prefix}_xstd"]
    ymean = npz[f"{prefix}_ymean"]; ystd = npz[f"{prefix}_ystd"]
    W = npz[f"{prefix}_W"]; b = npz[f"{prefix}_b"]
    Xs = ((np.asarray(X, dtype=np.float32) - xmean[None, :]) / (xstd[None, :] + np.float32(1e-8))).astype(np.float32)
    pred_std = Xs @ W + b
    return (pred_std * ystd[None, :] + ymean[None, :]).astype(np.float32)


def residual_score_for_target(Y_true: np.ndarray, pred: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    resid = np.asarray(Y_true, dtype=np.float32) - np.asarray(pred, dtype=np.float32)
    return calibration_score(resid, mu, sd).astype(np.float32)


ORACLE_ARMS = [
    "source_only",
    "masked_fusion_oracle",
    "mean_imputation_oracle",
    "predicted_latent_ridge_oracle",
    "predicted_latent_mlp_oracle",
    "remaining_modality_linear_oracle",
    "remaining_modality_mlp_oracle",
    "clean_latent_replacement_oracle",
]
GUIDED_POLICIES = ["residual_ridge", "residual_mlp", "quality"]
GUIDED_ARM_TYPES = [
    "masked_fusion", "mean_imputation", "predicted_latent_ridge",
    "predicted_latent_mlp", "remaining_modality_linear", "remaining_modality_mlp",
]
GUIDED_ARMS = [f"{a}_{p}_guided" for p in GUIDED_POLICIES for a in GUIDED_ARM_TYPES]
ALL_ARMS = ORACLE_ARMS + GUIDED_ARMS
DETECTOR_POLICIES = ["residual_ridge", "residual_mlp", "quality"]
SUPERVISED_FEATURE_SETS = ["residual", "quality"]
PROBE_INPUT_TYPES = ["observed", "predicted_ridge", "predicted_mlp"]


def select_ridge_lambda(metrics_by_lambda):
    """Select minimum selection metric; ties within TIE_TOL favor larger lambda."""
    best = min(float(v) for v in metrics_by_lambda.values())
    tied = [float(lam) for lam, v in metrics_by_lambda.items() if abs(float(v) - best) <= TIE_TOL]
    return float(max(tied))

"""Conventional C1/C2 feature implementations and independent numerical references."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import eigh, logm
from scipy.signal import welch
from sklearn.covariance import LedoitWolf

from p6a1_data import DataContractError, band_power_from_waves
from p6a1_common import BANDS_HZ, FS_HZ, WINDOW_SAMPLES

EIGENVALUE_FLOOR_RELATIVE = 1e-12


def covariance_log_matrix(samples: np.ndarray, *, n_channels: int) -> np.ndarray:
    """Sklearn Ledoit-Wolf covariance -> symmetric matrix log with relative floor."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != n_channels or x.shape[0] != 4 * int(FS_HZ):
        raise DataContractError("covariance bin must have shape (800 time points, channels)")
    if not np.isfinite(x).all():
        raise DataContractError("covariance input contains nonfinite values")
    covariance = LedoitWolf(assume_centered=False).fit(x).covariance_
    covariance = (covariance + covariance.T) * 0.5
    values, vectors = eigh(covariance, check_finite=True)
    largest = float(values[-1])
    if not np.isfinite(largest) or largest <= 0:
        raise DataContractError("covariance bin has no positive variance")
    floor = largest * EIGENVALUE_FLOOR_RELATIVE
    logged = (vectors * np.log(np.maximum(values, floor))[None, :]) @ vectors.T
    logged = (logged + logged.T) * 0.5
    if not np.isfinite(logged).all():
        raise DataContractError("matrix-log covariance contains nonfinite values")
    return logged


def covariance_log_vector(matrix: np.ndarray, *, n_channels: int) -> np.ndarray:
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != (n_channels, n_channels) or not np.isfinite(value).all():
        raise DataContractError("covariance matrix shape/finiteness invalid")
    if not np.allclose(value, value.T, rtol=0, atol=1e-10):
        raise DataContractError("covariance matrix not symmetric")
    rows, cols = np.triu_indices(n_channels)
    vector = value[rows, cols].copy()
    vector[rows != cols] *= np.sqrt(2.0)
    return vector


def extract_logcovariance_batch(windows: np.ndarray, *, n_channels: int) -> np.ndarray:
    x = np.asarray(windows)
    if x.ndim != 3 or x.shape[1:] != (n_channels, WINDOW_SAMPLES):
        raise DataContractError("expected waveform batch (n, channels, 3200)")
    if len(x) == 0 or not np.isfinite(x).all():
        raise DataContractError("invalid log-covariance waveform batch")
    rows: list[np.ndarray] = []
    for window in x:
        parts = []
        for index in range(4):
            start = index * (4 * int(FS_HZ))
            stop = start + 4 * int(FS_HZ)
            logged = covariance_log_matrix(window[:, start:stop].T, n_channels=n_channels)
            parts.append(covariance_log_vector(logged, n_channels=n_channels))
        rows.append(np.concatenate(parts))
    out = np.stack(rows).astype(np.float32, copy=False)
    expected_dim = 4 * n_channels * (n_channels + 1) // 2
    if out.shape != (len(x), expected_dim) or not np.isfinite(out).all():
        raise DataContractError("log-covariance feature shape/finiteness invalid")
    return out


def extract_c1(waves: np.ndarray, *, n_channels: int = 19) -> np.ndarray:
    return band_power_from_waves(waves, n_channels=n_channels)


def extract_c2(waves: np.ndarray, *, n_channels: int = 19) -> np.ndarray:
    band = extract_c1(waves, n_channels=n_channels)
    logcov = extract_logcovariance_batch(waves, n_channels=n_channels)
    out = np.concatenate([band, logcov], axis=1).astype(np.float32, copy=False)
    expected = band.shape[1] + logcov.shape[1]
    if out.shape != (len(waves), expected) or not np.isfinite(out).all():
        raise DataContractError("C2 feature shape/finiteness invalid")
    return out


def global_c1(features_ordered: np.ndarray, *, n_channels: int) -> np.ndarray:
    arr = np.asarray(features_ordered)
    if arr.ndim != 2 or arr.shape[1] != 4 * n_channels * len(BANDS_HZ):
        raise DataContractError("C1 ordered feature shape invalid")
    return arr.reshape(len(arr), 4, n_channels * len(BANDS_HZ)).mean(axis=1).astype(np.float32)


def global_c2(features_ordered: np.ndarray, *, n_channels: int) -> np.ndarray:
    arr = np.asarray(features_ordered)
    band_dim = 4 * n_channels * len(BANDS_HZ)
    cov_dim = 4 * n_channels * (n_channels + 1) // 2
    if arr.ndim != 2 or arr.shape[1] != band_dim + cov_dim:
        raise DataContractError("C2 ordered feature shape invalid")
    band = arr[:, :band_dim].reshape(len(arr), 4, -1).mean(axis=1)
    cov = arr[:, band_dim:].reshape(len(arr), 4, -1).mean(axis=1)
    return np.concatenate([band, cov], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# Independent numerical references (do not call the production functions above)
# ---------------------------------------------------------------------------

def independent_ledoit_wolf_covariance(samples: np.ndarray) -> np.ndarray:
    """Non-blocked Ledoit-Wolf formula implemented from the published estimator."""
    x = np.asarray(samples, dtype=np.float64)
    n_samples, n_features = x.shape
    xc = x - x.mean(axis=0, keepdims=True)
    x2 = xc ** 2
    emp_cov_trace = np.sum(x2, axis=0) / n_samples
    mu = float(np.sum(emp_cov_trace) / n_features)
    delta_ = float(np.sum((xc.T @ xc) ** 2))
    beta_ = float(np.sum(x2.T @ x2))
    delta_ /= n_samples ** 2
    beta = (1.0 / (n_features * n_samples)) * (beta_ / n_samples - delta_)
    delta = delta_ - 2.0 * mu * float(emp_cov_trace.sum()) + n_features * mu ** 2
    delta /= n_features
    beta = min(beta, delta)
    shrinkage = 0.0 if beta == 0 else beta / delta
    emp_cov = (xc.T @ xc) / n_samples
    cov = (1.0 - shrinkage) * emp_cov + shrinkage * mu * np.eye(n_features)
    return (cov + cov.T) * 0.5


def independent_logcov_vector(samples: np.ndarray) -> np.ndarray:
    """Independent covariance -> eig log -> scipy.linalg.logm check -> vectorization."""
    x = np.asarray(samples, dtype=np.float64)
    cov = independent_ledoit_wolf_covariance(x)
    values, vectors = np.linalg.eigh((cov + cov.T) * 0.5)
    largest = float(values[-1])
    if largest <= 0:
        raise DataContractError("independent covariance has no positive variance")
    floor = largest * 1e-12
    logged = (vectors * np.log(np.maximum(values, floor))[None, :]) @ vectors.T
    logged = (logged + logged.T) * 0.5
    cov_dim = cov.shape[0]
    rows, cols = np.triu_indices(cov_dim)
    vec = logged[rows, cols].copy()
    vec[rows != cols] *= np.sqrt(2.0)
    return vec


def independent_logm_reference(samples: np.ndarray) -> np.ndarray:
    """Use scipy.linalg.logm on an SPD matrix after relative floor eig-cleaning."""
    x = np.asarray(samples, dtype=np.float64)
    cov = independent_ledoit_wolf_covariance(x)
    values, vectors = np.linalg.eigh((cov + cov.T) * 0.5)
    floor = float(values[-1]) * 1e-12
    cleaned = (vectors * np.maximum(values, floor)[None, :]) @ vectors.T
    cleaned = (cleaned + cleaned.T) * 0.5
    logged = logm(cleaned)
    if isinstance(logged, tuple):
        logged = logged[0]
    return (logged + logged.T) * 0.5


def independent_c1_reference(waves: np.ndarray, *, n_channels: int) -> np.ndarray:
    """Loop-based Welch/log-power reference for C1."""
    waves = np.asarray(waves, dtype=np.float64)
    expected = (waves.shape[0], 4 * n_channels * len(BANDS_HZ))
    out = np.empty(expected, dtype=np.float64)
    for n in range(len(waves)):
        blocks = waves[n].reshape(n_channels, 4, 4 * int(FS_HZ))
        col = []
        for block in range(4):
            for ch in range(n_channels):
                freq, density = welch(blocks[ch, block], fs=FS_HZ, nperseg=400)
                bands = []
                for lo, hi in BANDS_HZ:
                    mask = (freq >= lo) & (freq < hi)
                    bands.append(np.log(max(float(density[mask].sum()), 1e-12)))
                col.extend(bands)
        out[n] = np.asarray(col)
    return out

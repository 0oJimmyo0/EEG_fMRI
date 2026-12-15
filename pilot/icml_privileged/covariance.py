"""Fixed four-bin Ledoit-Wolf log-covariance features for S1."""

import numpy as np
from scipy.linalg import eigh
from sklearn.covariance import LedoitWolf


CHANNELS = 26
WINDOW_SAMPLES = 3200
BIN_SAMPLES = 800
N_BINS = 4
EIGENVALUE_FLOOR_RELATIVE = 1e-12


def covariance_log_matrix(samples, eigenvalue_floor_relative=EIGENVALUE_FLOOR_RELATIVE):
    """Estimate and matrix-log one (time, channel) bin.

    The estimator uses microvolt samples and sklearn's centered Ledoit-Wolf
    implementation. A relative eigenvalue floor stabilizes constant channels;
    an entirely constant bin is rejected because a relative floor is undefined.
    """
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != CHANNELS or x.shape[0] != BIN_SAMPLES:
        raise ValueError("A covariance bin must have shape (800 time points, 26 channels)")
    if not np.isfinite(x).all():
        raise ValueError("Covariance input contains nonfinite values")
    if not np.isfinite(eigenvalue_floor_relative) or not 0 < eigenvalue_floor_relative < 1:
        raise ValueError("Relative eigenvalue floor must be finite and between zero and one")

    covariance = LedoitWolf(assume_centered=False).fit(x).covariance_
    covariance = (covariance + covariance.T) * 0.5
    values, vectors = eigh(covariance, check_finite=True)
    largest = float(values[-1])
    if not np.isfinite(largest) or largest <= 0:
        raise ValueError("Covariance bin has no positive variance")
    floor = largest * eigenvalue_floor_relative
    logged = (vectors * np.log(np.maximum(values, floor))[None, :]) @ vectors.T
    logged = (logged + logged.T) * 0.5
    if not np.isfinite(logged).all():
        raise ValueError("Matrix-log covariance contains nonfinite values")
    return logged


def covariance_log_vector(matrix):
    """Isometric row-major upper-triangle vectorization of a symmetric matrix."""
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != (CHANNELS, CHANNELS) or not np.isfinite(value).all():
        raise ValueError("Expected a finite 26 by 26 matrix")
    if not np.allclose(value, value.T, rtol=0, atol=1e-10):
        raise ValueError("Matrix must be symmetric before vectorization")
    rows, cols = np.triu_indices(CHANNELS)
    vector = value[rows, cols].copy()
    vector[rows != cols] *= np.sqrt(2.0)
    return vector


def extract_covariance_features(window):
    """Return 1,404 features for one channel-first 16-second EEG window."""
    x = np.asarray(window, dtype=np.float64)
    if x.shape != (CHANNELS, WINDOW_SAMPLES) or not np.isfinite(x).all():
        raise ValueError("A finite EEG window must have shape (26 channels, 3,200 samples)")
    features = []
    for index in range(N_BINS):
        start = index * BIN_SAMPLES
        stop = start + BIN_SAMPLES
        logged = covariance_log_matrix(x[:, start:stop].T)
        features.append(covariance_log_vector(logged))
    return np.concatenate(features)


def extract_covariance_batch(windows):
    """Extract a chronological feature matrix from (windows, 26, 3,200)."""
    x = np.asarray(windows)
    if x.ndim != 3 or x.shape[1:] != (CHANNELS, WINDOW_SAMPLES):
        raise ValueError("Expected windows with shape (n, 26, 3,200)")
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite window batch")
    return np.stack([extract_covariance_features(window) for window in x]).astype(np.float32)

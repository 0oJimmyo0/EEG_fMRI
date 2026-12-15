"""MM-5A temporal-token preservation and prespecified readout contract for CBraMod and SwiFT."""

from __future__ import annotations

from typing import Literal

import numpy as np

from acmmm.qa.mm4b_diagnostics import canonical_hrf_weights_20frames, hamming_weights_20frames


ReadoutMode = Literal["global_avg", "ordered_bins", "hrf_or_task_weighted", "hamming_control"]


def validate_cbramod_unpooled(tokens: np.ndarray) -> np.ndarray:
    """Validate native unpooled CBraMod encoder/projection tensor [N, 19, 30, 200]."""
    arr = np.asarray(tokens)
    if arr.ndim != 4 or arr.shape[1:] != (19, 30, 200):
        raise ValueError(f"CBraMod unpooled tokens must have shape [N, 19, 30, 200], got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr).all():
        raise ValueError("CBraMod unpooled tokens must be numeric and finite")
    return arr.astype(np.float32, copy=False)


def validate_swift_unpooled(tokens: np.ndarray) -> np.ndarray:
    """Validate native unpooled SwiFT tensor [N, 288, 2, 2, 2, 20]."""
    arr = np.asarray(tokens)
    if arr.ndim != 6 or arr.shape[1:] != (288, 2, 2, 2, 20):
        raise ValueError(f"SwiFT unpooled tokens must have shape [N, 288, 2, 2, 2, 20], got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr).all():
        raise ValueError("SwiFT unpooled tokens must be numeric and finite")
    return arr.astype(np.float32, copy=False)


def cbramod_temporal_readout(tokens: np.ndarray, mode: ReadoutMode) -> np.ndarray:
    """Apply one prespecified temporal readout to unpooled CBraMod [N, 19, 30, 200]."""
    arr = validate_cbramod_unpooled(tokens).astype(np.float64)
    ch_mean = arr.mean(axis=1)  # [N, 30, 200]
    if mode == "global_avg":
        return ch_mean.mean(axis=1)
    if mode == "ordered_bins":
        # 3 x 10-s ordered bins -> [N, 600] (requires train-only PCA for capacity parity)
        return ch_mean.reshape(arr.shape[0], 3, 10, 200).mean(axis=2).reshape(arr.shape[0], 600)
    if mode == "hrf_or_task_weighted":
        # Late-window / task-response emphasis (linearly increasing over 30 s, sum=1)
        w = np.arange(1, 31, dtype=np.float64)
        w = w / np.sum(w)
        return np.tensordot(ch_mean, w, axes=([1], [0]))
    if mode == "hamming_control":
        w = np.hamming(30).astype(np.float64)
        w = w / np.sum(w)
        return np.tensordot(ch_mean, w, axes=([1], [0]))
    raise ValueError(f"unsupported readout mode: {mode}")


def swift_temporal_readout(tokens: np.ndarray, mode: ReadoutMode, *, tr_s: float = 0.8) -> np.ndarray:
    """Apply one prespecified temporal readout to unpooled SwiFT [N, 288, 2, 2, 2, 20]."""
    arr = validate_swift_unpooled(tokens).astype(np.float64)
    sp_mean = arr.mean(axis=(2, 3, 4))  # [N, 288, 20]
    if mode == "global_avg":
        return sp_mean.mean(axis=2)
    if mode == "ordered_bins":
        # 4 x 5-frame ordered bins -> [N, 1152] (requires train-only PCA for capacity parity)
        return sp_mean.reshape(arr.shape[0], 288, 4, 5).mean(axis=3).reshape(arr.shape[0], 1152)
    if mode == "hrf_or_task_weighted":
        w = canonical_hrf_weights_20frames(tr=tr_s)
        return np.tensordot(sp_mean, w, axes=([2], [0]))
    if mode == "hamming_control":
        w = hamming_weights_20frames()
        return np.tensordot(sp_mean, w, axes=([2], [0]))
    raise ValueError(f"unsupported readout mode: {mode}")

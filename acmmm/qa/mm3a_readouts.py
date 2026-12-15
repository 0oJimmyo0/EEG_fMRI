"""Frozen MM-3A feature readouts for the pinned encoder output contracts."""

from __future__ import annotations

import numpy as np


def pool_cbramod_tokens(tokens: np.ndarray) -> np.ndarray:
    """Mean-pool CBraMod `[batch,19,30,200]` over channel and token axes."""
    values = np.asarray(tokens)
    if values.ndim != 4 or values.shape[1:] != (19, 30, 200):
        raise ValueError("CBraMod output must have axes [B,19,30,200]")
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError("CBraMod output must be numeric and finite")
    pooled = values.astype(np.float32, copy=False).mean(axis=(1, 2))
    if pooled.shape != (values.shape[0], 200) or not np.isfinite(pooled).all():
        raise ValueError("CBraMod pooled feature axes or values are invalid")
    return pooled


def aggregate_cbramod_contexts(tokens: np.ndarray) -> np.ndarray:
    """Uniformly average pooled CBraMod contexts `[N,2,19,30,200]`."""
    values = np.asarray(tokens)
    if values.ndim != 5 or values.shape[1:] != (2, 19, 30, 200):
        raise ValueError("multi-context CBraMod output must have axes [N,2,19,30,200]")
    pooled_each = pool_cbramod_tokens(values.reshape(-1, 19, 30, 200))
    result = pooled_each.reshape(values.shape[0], 2, 200).mean(axis=1)
    if not np.isfinite(result).all():
        raise ValueError("aggregated CBraMod representation is nonfinite")
    return result


def pool_swift_tokens(tokens: np.ndarray) -> np.ndarray:
    """Mean-pool SwiFT `[batch,288,2,2,2,20]` over all output tokens."""
    values = np.asarray(tokens)
    if values.ndim != 6 or values.shape[1:] != (288, 2, 2, 2, 20):
        raise ValueError("SwiFT output must have axes [B,288,2,2,2,20]")
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError("SwiFT output must be numeric and finite")
    pooled = values.astype(np.float32, copy=False).mean(axis=(2, 3, 4, 5))
    if pooled.shape != (values.shape[0], 288) or not np.isfinite(pooled).all():
        raise ValueError("SwiFT pooled feature axes or values are invalid")
    return pooled


def pool_roi_windows(
    roi_time_series: np.ndarray,
    starts: tuple[int, ...] | list[int],
    *,
    frame_count: int = 20,
) -> np.ndarray:
    """Mean each frozen 20-frame BOLD window into its 450-ROI feature vector."""
    values = np.asarray(roi_time_series)
    indices = tuple(int(x) for x in starts)
    if values.ndim != 2 or values.shape[0] != 450 or not indices:
        raise ValueError("ROI time series must have axes [450,time] and nonempty windows")
    if frame_count != 20 or len(set(indices)) != len(indices) or any(x < 0 for x in indices):
        raise ValueError("ROI windows must use unique nonnegative starts and 20 frames")
    if any(start + frame_count > values.shape[1] for start in indices):
        raise ValueError("ROI window extends beyond the available BOLD recording")
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError("ROI time series must be numeric and finite")
    result = np.stack(
        [values[:, start:start + frame_count].mean(axis=1) for start in indices]
    ).astype(np.float32, copy=False)
    if result.shape != (len(indices), 450) or not np.isfinite(result).all():
        raise ValueError("pooled ROI feature axes or values are invalid")
    return result

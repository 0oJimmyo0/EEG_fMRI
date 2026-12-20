"""Temporal-pooling implementations and independent reference transforms."""
from __future__ import annotations

from typing import Any

import numpy as np

from p6a1_data import DataContractError


def _as_np(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def cbra_mod_poolings(tokens: Any) -> dict[str, np.ndarray]:
    """CBraMod native tokens (B,C=19,T=16,D=200) -> ordered4 800 and global 200."""
    x = _as_np(tokens).astype(np.float32, copy=False)
    if x.ndim != 4 or x.shape[1:] != (19, 16, 200):
        raise DataContractError(f"unexpected CBraMod token shape {x.shape}")
    if not np.isfinite(x).all():
        raise DataContractError("nonfinite CBraMod tokens")
    channel_mean = x.mean(axis=1)
    ordered = channel_mean.reshape(len(x), 4, 4, 200).mean(axis=2).reshape(len(x), 800)
    glob = x.mean(axis=(1, 2))
    return {"ordered4": ordered.astype(np.float32), "global": glob.astype(np.float32)}


def labram_poolings(tokens: Any) -> dict[str, np.ndarray]:
    """LaBraM patch tokens (B,C=19,T=16,D=200) or flattened (B,C*T,200)."""
    x = _as_np(tokens).astype(np.float32, copy=False)
    if x.ndim == 3 and x.shape[1] == 19 * 16 and x.shape[2] == 200:
        x = x.reshape(len(x), 19, 16, 200)
    if x.ndim != 4 or x.shape[1:] != (19, 16, 200):
        raise DataContractError(f"unexpected LaBraM token shape {x.shape}")
    if not np.isfinite(x).all():
        raise DataContractError("nonfinite LaBraM tokens")
    channel_mean = x.mean(axis=1)
    ordered = channel_mean.reshape(len(x), 4, 4, 200).mean(axis=2).reshape(len(x), 800)
    glob = x.mean(axis=(1, 2))
    return {"ordered4": ordered.astype(np.float32), "global": glob.astype(np.float32)}


def reve_bin_assignment() -> dict[str, Any]:
    """Patch-center assignment for REVE patch_size=200, overlap=20, step=180."""
    starts = list(range(0, 3200 - 200 + 1, 180))
    centers = [start + 100 for start in starts]
    bins = [center // 800 for center in centers]
    counts = {bin_id: bins.count(bin_id) for bin_id in range(4)}
    if len(starts) != 17 or counts != {0: 4, 1: 5, 2: 4, 3: 4}:
        raise DataContractError("REVE patch assignment changed unexpectedly")
    return {
        "starts": starts,
        "centers": centers,
        "bins": bins,
        "counts": counts,
        "patch_size": 200,
        "overlap": 20,
        "step": 180,
        "last_patch_end": starts[-1] + 200,
        "uncovered_tail_samples": 3200 - (starts[-1] + 200),
    }


def reve_poolings(tokens: Any) -> dict[str, np.ndarray]:
    """REVE native tokens (B,C=19,H=17,D=512) -> ordered4 2048 and global 512."""
    x = _as_np(tokens).astype(np.float32, copy=False)
    if x.ndim != 4 or x.shape[1:] != (19, 17, 512):
        raise DataContractError(f"unexpected REVE token shape {x.shape}")
    if not np.isfinite(x).all():
        raise DataContractError("nonfinite REVE tokens")
    mapping = reve_bin_assignment()
    ordered_parts = []
    for bin_id in range(4):
        indices = [i for i, b in enumerate(mapping["bins"]) if b == bin_id]
        if not indices:
            raise DataContractError("empty REVE temporal bin")
        ordered_parts.append(x[:, :, indices, :].mean(axis=(1, 2)))
    ordered = np.concatenate(ordered_parts, axis=1)
    glob = x.mean(axis=(1, 2))
    return {"ordered4": ordered.astype(np.float32), "global": glob.astype(np.float32)}


def ubm_poolings(half0_tokens: Any, half1_tokens: Any) -> dict[str, np.ndarray]:
    """UBM native half-window tokens (B,304,768) -> ordered2 1536 and global 768.

    Each half representation is the mean over the 19x16=304 patch tokens of its
    native 8-s forward; both variants use the identical half representations.
    """
    h0 = _as_np(half0_tokens).astype(np.float32, copy=False)
    h1 = _as_np(half1_tokens).astype(np.float32, copy=False)
    if h0.ndim != 3 or h1.ndim != 3 or h0.shape[1:] != (304, 768) or h1.shape != h0.shape:
        raise DataContractError(f"unexpected UBM half-token shapes {h0.shape}, {h1.shape}")
    if not (np.isfinite(h0).all() and np.isfinite(h1).all()):
        raise DataContractError("nonfinite UBM half tokens")
    v0 = h0.mean(axis=1)
    v1 = h1.mean(axis=1)
    ordered = np.concatenate([v0, v1], axis=1)
    glob = (v0 + v1) * 0.5
    return {"ordered2": ordered.astype(np.float32), "global": glob.astype(np.float32)}


def eegpt_poolings(time_patch_tokens: Any) -> dict[str, np.ndarray]:
    """EEGPT source-layout tokens (B,N=64,summary=4,512) -> ordered4 8192, global 2048.

    Summary slots are learned query slots, not chronological temporal bins; the
    ordered variant partitions the chronological time-patch axis only.
    """
    x = _as_np(time_patch_tokens).astype(np.float32, copy=False)
    if x.ndim != 4 or x.shape[1:] != (64, 4, 512):
        raise DataContractError(f"unexpected EEGPT token shape {x.shape}")
    if not np.isfinite(x).all():
        raise DataContractError("nonfinite EEGPT tokens")
    ordered = x.reshape(len(x), 4, 16, 4, 512).mean(axis=2).reshape(len(x), 4 * 4 * 512)
    glob = x.mean(axis=1).reshape(len(x), 4 * 512)
    return {"ordered4": ordered.astype(np.float32), "global": glob.astype(np.float32)}


def brainof_pooling(output: Any) -> np.ndarray:
    x = _as_np(output).astype(np.float32, copy=False)
    if x.ndim != 2 or x.shape[1] != 256 or not np.isfinite(x).all():
        raise DataContractError(f"unexpected Brain-OF native output {x.shape}")
    return x


# ---------------------------------------------------------------------------
# Independent loop-based reference transforms (separate from production code)
# ---------------------------------------------------------------------------

def independent_ordered4_channel_tokens(tokens: np.ndarray) -> np.ndarray:
    x = _as_np(tokens).astype(np.float64)
    b, c, t, d = x.shape
    if (c, t, d) != (19, 16, 200):
        raise DataContractError("reference expects (B,19,16,200)")
    out = np.zeros((b, 4 * d), dtype=np.float64)
    for bi in range(b):
        for ch in range(c):
            for ti in range(t):
                bin_id = ti // 4
                for di in range(d):
                    out[bi, bin_id * d + di] += x[bi, ch, ti, di] / (c * 4)
    return out.astype(np.float32)


def independent_global_channel_tokens(tokens: np.ndarray) -> np.ndarray:
    x = _as_np(tokens).astype(np.float64)
    b, c, t, d = x.shape
    if (c, t, d) != (19, 16, 200):
        raise DataContractError("reference expects (B,19,16,200)")
    return (x.sum(axis=(1, 2)) / (c * t)).astype(np.float32)


def independent_reve_ordered4(tokens: np.ndarray) -> np.ndarray:
    x = _as_np(tokens).astype(np.float64)
    mapping = reve_bin_assignment()
    b, c, h, d = x.shape
    if (c, h, d) != (19, 17, 512):
        raise DataContractError("reference expects (B,19,17,512)")
    out = np.zeros((b, 4 * d), dtype=np.float64)
    for bin_id in range(4):
        inds = [i for i, b_id in enumerate(mapping["bins"]) if b_id == bin_id]
        for bi in range(b):
            for ch in range(c):
                for pi in inds:
                    for di in range(d):
                        out[bi, bin_id * d + di] += x[bi, ch, pi, di] / (c * len(inds))
    return out.astype(np.float32)


def independent_ubm_ordered2(half0: np.ndarray, half1: np.ndarray) -> np.ndarray:
    h0 = _as_np(half0).astype(np.float64)
    h1 = _as_np(half1).astype(np.float64)
    v0 = h0.sum(axis=1) / 304.0
    v1 = h1.sum(axis=1) / 304.0
    return np.concatenate([v0, v1], axis=1).astype(np.float32)


def independent_ubm_global(half0: np.ndarray, half1: np.ndarray) -> np.ndarray:
    h0 = _as_np(half0).astype(np.float64)
    h1 = _as_np(half1).astype(np.float64)
    v0 = h0.sum(axis=1) / 304.0
    v1 = h1.sum(axis=1) / 304.0
    return ((v0 + v1) / 2.0).astype(np.float32)


def permutation_fixture() -> dict[str, Any]:
    """Controlled bin-level permutation fixture for ordered vs global pooling."""
    bins = np.array([[[[1.0] * 200], [[10.0] * 200], [[100.0] * 200], [[1000.0] * 200]]], dtype=np.float32)
    # shape (B=1, bin=4, token=1, D=200) -> expand to (1,1,4,200) and build (1,19,16,200)
    base = np.zeros((1, 19, 16, 200), dtype=np.float32)
    vals = [1.0, 10.0, 100.0, 1000.0]
    for b in range(4):
        base[:, :, 4 * b : 4 * (b + 1), :] = vals[b]
    return {"ordered_bins": vals, "tokens": base, "permutation_bin_order": [2, 0, 3, 1]}

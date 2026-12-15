"""Fail-closed OpenNeuro ds002725 qualification, synchronization, and preprocessing helpers.

Sources:
- Dataset paper (Daly et al., Scientific Data 2020, PMC7295758):
  https://www.nature.com/articles/s41597-020-0507-6
- CBraMod official pretraining & downstream scaling (/100, proj_out=nn.Identity()):
  https://github.com/wjq-learning/CBraMod/tree/b9e961003214326972c567eff390e75b0287e32a
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
from scipy.signal import resample_poly, welch

from acmmm.qa.cbramod_input import CBRAMOD_TUEG_REF_CHANNELS
from acmmm.qa.mm3a_features import _BANDS_HZ, _integrated_band_power
from acmmm.qa.mm3a_protocol import validate_trigger_timeline


def parse_ds002725_ttl10_events(
    events_tsv_text: str,
    *,
    tr_seconds: float = 2.0,
    tolerance_seconds: float = 0.01,
) -> tuple[float, ...]:
    """Extract and validate direct scanner TTL (code 10) timestamps, excluding code 47."""
    lines = [line.strip() for line in events_tsv_text.splitlines() if line.strip()]
    if len(lines) < 2:
        raise ValueError("events.tsv must contain header and event rows")
    header = lines[0].split("\t")
    if "onset" not in header or "trial_type" not in header:
        raise ValueError("events.tsv missing onset or trial_type column")
    onset_idx = header.index("onset")
    type_idx = header.index("trial_type")

    ttl10: list[float] = []
    for row in lines[1:]:
        cols = row.split("\t")
        if len(cols) <= max(onset_idx, type_idx):
            continue
        if cols[type_idx].strip() == "10":
            onset = float(cols[onset_idx])
            if not math.isfinite(onset) or onset < 0:
                raise ValueError("nonfinite or negative TTL10 onset")
            ttl10.append(onset)
    if not ttl10:
        raise ValueError("no direct scanner TTL (code 10) events found")
    return validate_trigger_timeline(ttl10, tr_seconds=tr_seconds, tolerance_seconds=tolerance_seconds)


def reconcile_bold_volumes_and_dummy_offset(
    n_bold_volumes: int,
    n_ttl10: int,
    vol_to_vol_rms: Sequence[float],
) -> int:
    """Verify single-modality MR T1-saturation transient to resolve 0 vs 4 pre-TTL dummy scans."""
    diffs = np.asarray(vol_to_vol_rms, dtype=np.float64)
    if n_bold_volumes <= 20 or n_ttl10 <= 20:
        raise ValueError("recording too short for volume reconciliation")
    if diffs.ndim != 1 or diffs.size != n_bold_volumes - 1 or not np.isfinite(diffs).all():
        raise ValueError("vol_to_vol_rms must be finite length n_bold_volumes - 1")

    if n_bold_volumes == n_ttl10:
        steady_med = float(np.median(diffs[4:20]))
        if steady_med <= 0 or float(np.max(diffs[:4])) > 1.5 * steady_med:
            raise ValueError("unexpected initial transient when n_bold_volumes == n_ttl10")
        return 0

    if n_bold_volumes == n_ttl10 + 4:
        initial_min = float(np.min(diffs[:4]))
        steady_max = float(np.max(diffs[4:12]))
        if steady_max <= 0 or initial_min <= 1.25 * steady_max:
            raise ValueError("4 extra volumes lack verified initial T1-saturation transient")
        return 4

    raise ValueError(f"cannot reconcile n_bold_volumes={n_bold_volumes} with n_ttl10={n_ttl10}")


def prepare_ds002725_eeg_1000hz_to_200hz(
    eeg_19_volts: np.ndarray,
    *,
    source_rate_hz: float = 1000.0,
    l_freq: float = 0.3,
    h_freq: float = 75.0,
    notch_hz: float = 50.0,
) -> np.ndarray:
    """Convert 19-ch EEG from Volts to uV, filter (0.3-75 Hz + 50 Hz notch), and resample 1000->200 Hz."""
    import mne

    arr = np.asarray(eeg_19_volts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != len(CBRAMOD_TUEG_REF_CHANNELS):
        raise ValueError("EEG must have shape [19, n_samples]")
    if source_rate_hz != 1000.0:
        raise ValueError("ds002725 EEG must be 1000 Hz")
    if not np.isfinite(arr).all():
        raise ValueError("EEG contains nonfinite samples")

    uv = arr * 1_000_000.0
    bp = mne.filter.filter_data(uv, sfreq=source_rate_hz, l_freq=l_freq, h_freq=h_freq, verbose=False)
    bp = mne.filter.notch_filter(bp, Fs=source_rate_hz, freqs=[notch_hz], verbose=False)
    resampled = resample_poly(bp, up=1, down=5, axis=-1)
    if not np.isfinite(resampled).all():
        raise ValueError("resampled EEG contains nonfinite samples")
    return resampled.astype(np.float32, copy=False)


def scale_cbramod_uv(patches_uv: np.ndarray) -> np.ndarray:
    """Apply official CBraMod input scaling (uV / 100.0) per pretrain_trainer.py and dataset loaders."""
    arr = np.asarray(patches_uv, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("CBraMod input contains nonfinite values")
    return (arr / np.float32(100.0)).astype(np.float32, copy=False)


def conventional_eeg_features_40s(interval_200hz_uv: np.ndarray) -> dict[str, np.ndarray]:
    """Compute log band power (95-D) + 0.9/0.1 shrinkage log-Euclidean covariance (190-D) on [19, 8000] uV."""
    values = np.asarray(interval_200hz_uv)
    if values.shape != (19, 40 * 200) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError("conventional ds002725 EEG input must be finite float32 [19, 8000] uV")
    frequencies, psd = welch(
        values,
        fs=200.0,
        window="hamming",
        nperseg=400,
        noverlap=200,
        detrend="constant",
        return_onesided=True,
        scaling="density",
        axis=-1,
    )
    band_power = np.stack(
        [_integrated_band_power(psd, frequencies, low, high) for low, high in _BANDS_HZ],
        axis=1,
    )
    log_band_power = np.log(np.maximum(band_power, 1e-12)).astype(np.float32)
    centered = values.astype(np.float64) - values.mean(axis=1, keepdims=True, dtype=np.float64)
    covariance = centered @ centered.T / (values.shape[1] - 1)
    trace_mean = float(np.trace(covariance) / 19.0)
    if not math.isfinite(trace_mean) or trace_mean <= 0:
        raise ValueError("EEG covariance has nonpositive trace")
    shrunk = 0.9 * covariance + 0.1 * trace_mean * np.eye(19, dtype=np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(shrunk)
    if not np.isfinite(eigenvalues).all() or np.any(eigenvalues <= 0):
        raise ValueError("shrunken EEG covariance is not positive definite")
    matrix_log = (eigenvectors * np.log(eigenvalues)) @ eigenvectors.T
    log_covariance = matrix_log[np.triu_indices(19)].astype(np.float32)
    return {
        "log_band_power": log_band_power.reshape(-1),
        "log_covariance": log_covariance,
        "log_band_power_plus_covariance": np.concatenate((log_band_power.reshape(-1), log_covariance)),
    }


def extract_cbramod_both_readouts(model: Any, x_scaled: Any, *, torch_module: Any) -> tuple[Any, Any]:
    """Capture encoder embeddings (equivalent to proj_out=nn.Identity()) and proj_out outputs from one forward."""
    with torch_module.inference_mode():
        patch_emb = model.patch_embedding(x_scaled, None)
        encoder_feats = model.encoder(patch_emb)
        proj_outputs = model.proj_out(encoder_feats)
    return encoder_feats, proj_outputs

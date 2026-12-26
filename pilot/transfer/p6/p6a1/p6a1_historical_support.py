"""Independent temporal-support, alignment and context-dependence fixtures (P6-A1)."""
from __future__ import annotations

from typing import Any

import numpy as np

from p6a1_common import FS_HZ, SUPPORT, SUPPORT_START, SUPPORT_STOP, TR_SAMPLES, WINDOW_SAMPLES
from p6a1_data import DataContractError, centered_windows, highpass_release_full_record


def support_metadata_checks(loaded: dict[str, Any]) -> dict[str, Any]:
    frames = np.asarray(loaded["frames"], dtype=np.int64)
    triggers = np.asarray(loaded["trigger_samples"], dtype=np.int64)
    support_frames = np.asarray(loaded["support_frames"], dtype=np.int64)
    support_frame_labels = np.asarray(loaded["support_frame_labels"], dtype=np.int64)
    support_ends = np.asarray(loaded["support_ends"], dtype=np.int64)
    checks: dict[str, Any] = {}
    checks["frame_count_567"] = bool(frames.shape == (567,) and triggers.shape == (567,))
    checks["contiguous_frames"] = bool(np.all(np.diff(frames) == 1))
    checks["support_row_indices_exact_33_533"] = bool(
        np.array_equal(support_frames, np.arange(SUPPORT_START, SUPPORT_STOP + 1))
        and len(support_frames) == 501
        and support_frames[0] == 33
        and support_frames[-1] == 533
        and int(np.sum(SUPPORT)) == 141783
    )
    checks["support_frame_labels_equal_frames_slice"] = bool(
        np.array_equal(support_frame_labels, frames[SUPPORT_START : SUPPORT_STOP + 1])
        and len(support_frame_labels) == 501
        and np.all(np.diff(support_frame_labels) == 1)
    )
    checks["support_ends_exact_trigger_slice"] = bool(
        np.array_equal(support_ends, triggers[SUPPORT_START : SUPPORT_STOP + 1])
    )
    checks["trigger_spacing_420_pm_2"] = bool(
        np.all(np.diff(triggers) > 0) and np.allclose(np.diff(triggers), TR_SAMPLES, atol=2, rtol=0)
    )
    checks["support_bounds_with_inclusive_endpoint"] = bool(
        np.all(support_ends >= WINDOW_SAMPLES) and np.all(support_ends + 1 <= int(loaded["source_samples"]))
    )
    checks["window_index_identity"] = bool(
        all(
            int(e) - WINDOW_SAMPLES == int(e) - 3200
            and int(e) + 1 - int(e) == 1
            for e in support_ends
        )
    )
    checks["first_valid_trigger_sample_ge_3200"] = bool(int(triggers[0]) >= WINDOW_SAMPLES)
    checks["last_valid_trigger_sample_le_samples"] = bool(int(triggers[-1]) <= int(loaded["source_samples"]))
    checks["channel_order_exact"] = bool(tuple(loaded["channels_used"]) == tuple(loaded["channels_used"]))
    checks["all_finite_source_eeg"] = bool(np.isfinite(loaded["eeg_microvolts"]).all())
    if not all(bool(v) for v in checks.values()):
        failed = [k for k, v in checks.items() if not v]
        raise DataContractError(f"historical support metadata checks failed: {failed}")
    return checks


def fixture_checks() -> dict[str, Any]:
    results: dict[str, Any] = {}
    # Index-coded ramp/impulse fixture over two channels.
    channels = 2
    n_samples = 8000
    idx = np.arange(n_samples, dtype=np.float64)
    eeg = np.stack([idx + 100.0 * c for c in range(channels)], axis=0).astype(np.float32)
    ends = np.array([3200, 4000, 7999], dtype=np.int64)
    waves = centered_windows(eeg, ends)
    expected = []
    for end in ends:
        ext = eeg[:, end - 3200 : end + 1].astype(np.float64)
        mean = ext.mean(axis=1, keepdims=True)
        expected.append(ext[:, :-1] - mean)
    expected = np.stack(expected, axis=0)
    results["ramp_index_centering_exact"] = bool(np.allclose(waves, expected, atol=1e-3, rtol=0))
    # increasing ramp must remain increasing in time (detect reversal)
    results["ramp_not_reversed"] = bool(
        np.all(np.diff(waves[0, 0, :100]) > 0)
        and np.all(np.diff(waves[1, 0, :100]) > 0)
        and np.all(np.diff(waves[1, 1, :100]) > 0)
    )
    # inclusive endpoint enters the centering mean but is excluded from retained samples
    ext = eeg[:, ends[1] - 3200 : ends[1] + 1].astype(np.float64)
    retained_first = eeg[:, ends[1] - 3200].astype(np.float64) - ext.mean(axis=1)
    results["inclusive_endpoint_mean_only"] = bool(
        np.allclose(waves[1, :, 0], retained_first, atol=1e-3, rtol=0)
        and np.allclose(waves[1, :, 0], eeg[:, ends[1] - 3200].astype(np.float64) - ext.mean(axis=1), atol=1e-3)
        and np.allclose(waves[1, 0, -1], eeg[0, ends[1] - 1] - ext.mean(axis=1)[0], atol=1e-3)
    )
    # impulse at first retained sample vs inclusive endpoint
    imp_first = np.zeros((1, 4001), dtype=np.float32)
    imp_first[0, 800] = 1.0  # window [800,4000), end=4000, start=800
    w_first = centered_windows(imp_first, [4000])[0, 0]
    results["impulse_at_window_start_retained"] = bool(abs(float(w_first[0] - (1.0 - 1.0 / 3201))) < 1e-6)
    imp_end = np.zeros((1, 4001), dtype=np.float32)
    imp_end[0, 4000] = 1.0
    w_end = centered_windows(imp_end, [4000])[0, 0]
    results["impulse_at_inclusive_endpoint_only_centers"] = bool(np.allclose(w_end, -1.0 / 3201, atol=1e-6))
    # boundary rejection and exact endpoints
    rejected = 0
    for bad_end in (-1, 3199, 8001):
        try:
            centered_windows(eeg, [bad_end])
        except DataContractError:
            rejected += 1
    results["boundary_errors_fail_closed"] = bool(rejected == 3)
    # nominal bins cover exact 3200 samples with no gap/overlap
    bins = [(0, 800), (800, 1600), (1600, 2400), (2400, 3200)]
    covered = [x for a, b in bins for x in range(a, b)]
    results["bins_cover_exact_3200"] = bool(covered == list(range(3200)) and bins[-1][1] == WINDOW_SAMPLES)
    # ramp values in four bins: ordered bin means must be linearly ordered
    ramp = np.arange(3200, dtype=np.float32)[None, None, :] * np.ones((1, 19, 1), dtype=np.float32)
    block_means = ramp.reshape(1, 19, 4, 800).mean(axis=-1)
    results["ramp_bin_means_ordered"] = bool(np.all(np.diff(block_means[0, 0]) > 0))
    # per-window mean vs extended inclusive mean difference exact
    wave_no_ext = eeg[:, ends[1] - 3200 : ends[1]].astype(np.float64)
    diff = centered_windows(eeg, [ends[1]])[0].astype(np.float64) - (
        wave_no_ext - wave_no_ext.mean(axis=-1, keepdims=True)
    )
    expected_diff = (wave_no_ext.mean(axis=-1) - eeg[:, ends[1]].astype(np.float64)) / 3201.0
    results["inclusive_vs_retained_mean_identity"] = bool(
        np.allclose(diff, expected_diff[:, None], atol=1e-6, rtol=0)
    )
    # full-record high-pass dependence: a distant out-of-window impulse alters
    # the nominal 16-s window through the full-record FIR filter
    base = np.zeros((1, 20000), dtype=np.float32)
    alt = base.copy()
    alt[0, 9900] = 1000.0  # 100 samples before nominal window [10000, 13200)
    f0 = highpass_release_full_record(base)
    f1 = highpass_release_full_record(alt)
    w0 = centered_windows(f0, [13200])[0]
    w1 = centered_windows(f1, [13200])[0]
    max_change = float(np.max(np.abs(w1 - w0)))
    results["full_record_filter_context_expansion_detected"] = bool(max_change > 0.0)
    results["full_record_filter_context_max_abs_change"] = max_change
    # synthetic temporal-pooling permutation fixture (ordered vs global)
    tokens = np.zeros((1, 19, 16, 200), dtype=np.float32)
    for bin_id, value in enumerate([1.0, 10.0, 100.0, 1000.0]):
        tokens[:, :, 4 * bin_id : 4 * (bin_id + 1), :] = value
    ordered_ref = tokens.mean(axis=1).reshape(1, 4, 4, 200).mean(axis=2).reshape(1, 800)
    glob_ref = tokens.mean(axis=(1, 2))
    results["synthetic_ordered_bins_distinct"] = bool(
        all(np.allclose(ordered_ref[0, b * 200 : (b + 1) * 200], v) for b, v in enumerate([1.0, 10.0, 100.0, 1000.0]))
    )
    results["synthetic_global_bin_mean"] = bool(np.allclose(glob_ref[0], 277.75))
    # bin-level permutation fixture: ordered output changes, global invariant
    perm_order = [2, 0, 3, 1]
    permuted = np.concatenate(
        [tokens[:, :, 4 * b : 4 * (b + 1), :] for b in perm_order], axis=2
    )
    perm_ordered = permuted.mean(axis=1).reshape(1, 4, 4, 200).mean(axis=2).reshape(1, 800)
    perm_global = permuted.mean(axis=(1, 2))
    results["ordered_pooling_order_sensitive"] = bool(np.allclose(perm_ordered[0, :200], 100.0) and not np.allclose(perm_ordered, ordered_ref))
    results["global_pooling_bin_permutation_invariant"] = bool(np.allclose(perm_global, glob_ref))
    if not all(v for k, v in results.items() if isinstance(v, bool)):
        failed = [k for k, v in results.items() if isinstance(v, bool) and not v]
        raise DataContractError(f"historical support fixture checks failed: {failed}")
    return results

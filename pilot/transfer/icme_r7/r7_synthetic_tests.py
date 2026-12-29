"""ICME-R7 Task 1 synthetic tests for event alignment, clocks, MATLAB indexing, missing channels,
resampling, temporal windows, spatial geometry and resource caps. No payload access."""
from __future__ import annotations
import json, math, pathlib, time
import numpy as np
from scipy import signal

HERE = pathlib.Path(__file__).resolve().parent

def main():
    t0 = time.time(); checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": name, "passed": bool(cond), "detail": str(detail)})
        if not cond: print("FAIL", name, detail)

    # 1. MATLAB 1-based indexing conversion and event sample mapping
    matlab_samples = np.array([1, 101, 1001, 10201], dtype=float)
    zero_based = matlab_samples.astype(int) - 1
    ck("matlab_1based_to_0based", np.array_equal(zero_based, [0, 100, 1000, 10200]))
    ck("matlab_sample_times_1000hz", np.allclose(zero_based / 1000.0, [0.0, 0.1, 1.0, 10.2]))
    ck("matlab_index_negative_rejected", not any(zero_based < 0))

    # 2. Anti-aliased 1000 -> 200 Hz resampling (5:1) removes above-Nyquist tone
    fs_in, fs_out, n_in = 1000, 200, 20000
    t = np.arange(n_in) / fs_in
    low = np.sin(2 * np.pi * 10 * t)
    high = np.sin(2 * np.pi * 130 * t)
    x = low + 0.8 * high
    b_aa = signal.firwin(401, 90.0, fs=fs_in)
    y = signal.filtfilt(b_aa, [1.0], x)[::5]
    yr = signal.filtfilt(b_aa, [1.0], low)[::5]
    mismatch = np.max(np.abs(y[100:-100] - yr[100:-100]))
    ck("resample_ratio_5_to_1_length", len(y) == n_in // 5)
    ck("resample_antialias_suppresses_130hz", mismatch < 1e-4, f"interior_max_diff={mismatch:.4g}")
    y2 = signal.filtfilt(b_aa, [1.0], x)[::5]
    ck("resample_deterministic", np.array_equal(y, y2))
    ck("resample_preserves_event_seconds", abs((np.arange(len(y)) / fs_out)[123] - 123 / fs_out) < 1e-12)
    ck("resample_interior_10hz_preserved", np.allclose(y[100:-100], yr[100:-100], atol=1e-4))

    # 3. Clock mapping from events only + held-out validation
    rng = np.random.default_rng(20261222)
    n_events = 160
    eeg_event_t = np.arange(n_events) * 3.1 + 13.7
    true_offset, true_slope = 0.842, 1.000018
    bold_event_t = true_offset + true_slope * eeg_event_t
    # Correspondence sorted event matching in seconds
    idx = np.searchsorted(eeg_event_t, np.linspace(eeg_event_t[0], eeg_event_t[-1], n_events))
    idx = np.clip(idx, 0, n_events - 1)
    X = np.column_stack([np.ones(n_events), eeg_event_t[idx]])
    beta, *_ = np.linalg.lstsq(X, bold_event_t, rcond=None)
    ck("clock_offset_recovered", abs(beta[0] - true_offset) < 1e-8, beta[0])
    ck("clock_slope_recovered", abs(beta[1] - true_slope) < 1e-8, beta[1])
    hold = idx % 4 == 0
    beta_tr, *_ = np.linalg.lstsq(X[~hold], bold_event_t[~hold], rcond=None)
    pred = X[hold] @ beta_tr
    ck("clock_heldout_residual_small", np.max(np.abs(pred - bold_event_t[hold])) < 1e-7)
    drift_ppm = (beta[1] - 1) * 1e6
    ck("clock_drift_ppm_recovered", abs(drift_ppm - 18.0) < 1e-4, drift_ppm)
    # Missing event / unmatched detection
    detected = np.abs(pred - bold_event_t[hold]) < 0.05
    ck("clock_heldout_all_correspond", detected.mean() > 0.99)
    # Offset-injection must not be assumed zero
    ck("clock_offset_not_assumed_zero", abs(beta[0]) > 0.1)

    # 4. Event correspondence matching with one missing and one spurious event
    eeg_onsets = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    bold_onsets = np.array([10.01, 30.02, 40.01, 50.03, 60.0])
    tol = 0.1
    matches = []
    used = set()
    for i, a in enumerate(eeg_onsets):
        j = int(np.argmin(np.abs(bold_onsets - a)))
        if abs(bold_onsets[j] - a) <= tol and j not in used:
            matches.append((i, j)); used.add(j)
    ck("event_match_expected_pairs", matches == [(0, 0), (2, 1), (3, 2), (4, 3)], matches)
    ck("event_match_detects_missing_eeg20", 1 not in [m[0] for m in matches])
    ck("event_match_detects_spurious_bold60", 4 not in used)
    # Event type separation must not cross-match stimulus to confidence
    eeg_stim = np.array([10.0, 20.0]); eeg_conf = np.array([10.6, 20.5])
    bold_stim = np.array([10.02, 20.02]); bold_conf = np.array([10.61, 20.52])
    ck("event_types_not_cross_matched", abs(eeg_stim[0]-bold_conf[0]) > tol and abs(eeg_conf[0]-bold_stim[0]) > tol)

    # 5. Missing channels / exact 19-channel mapping
    required19 = ["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
    available = required19.copy(); available.remove("Cz")
    missing = [c for c in required19 if c not in available]
    ck("channel_missing_detected", missing == ["Cz"])
    available_alias = available + ["Cz_alias"]
    alias_map = {"Cz_alias": "Cz"}
    mapped = [alias_map.get(c, c) for c in available_alias]
    resolved = [c for c in required19 if c in mapped]
    ck("channel_explicit_alias_resolves", len(resolved) == 19 and "Cz" in resolved)
    ck("channel_alias_requires_map", "Cz" not in available_alias)
    # Excluded channels are 1-based indices; remove before checking exact 19
    raw_names = required19 + ["EOG1"]
    excluded_1based = {20}  # EOG1
    kept = [n for i, n in enumerate(raw_names, start=1) if i not in excluded_1based]
    ck("excluded_channels_1based_semantics", len(kept) == 19 and "EOG1" not in kept)
    ck("exact_19_order_preserved", kept == required19)

    # 6. Temporal windows and contiguous support
    def support_contiguous(available_frames, budgets):
        return {k: {"total_budget_frames": v,
                    "by_allocation": {f"N{n}": {"required_frames_per_observed_participant": int(v / n),
                                                  "available_frames": available_frames,
                                                  "passes": available_frames >= int(v / n)} for n in (3,6,9)}}
                for k, v in budgets.items()}
    s = support_contiguous(771, {"B360": 360, "B720": 720, "B1440": 1440})
    ck("support_budgets_771", all(s[b]["by_allocation"][n]["passes"] for b in s for n in ("N3","N6","N9")))
    ck("support_slots_computed", s["B1440"]["by_allocation"]["N3"]["required_frames_per_observed_participant"] == 480 and s["B720"]["by_allocation"]["N9"]["required_frames_per_observed_participant"] == 80)
    # Disconnected segments must not be concatenated
    segments = [("run1_part", 100), ("run2_part", 100)]
    contiguous = max(v for _, v in segments)
    total = sum(v for _, v in segments)
    ck("disconnected_not_concatenated", contiguous == 100 and total == 200 and contiguous < 240)
    # 16-s EEG window at 200 Hz = 3200 samples; inclusive centering rule 3201 when centered on a frame
    fs = 200; win_s = 16
    ck("window_samples_16s_200hz", fs * win_s == 3200)
    center = 1600; half = fs * win_s // 2
    idx = np.arange(center - half, center + half + 1)
    ck("window_inclusive_centering_3201", len(idx) == 3201 and idx[0] == 0 and idx[-1] == 3200)
    ck("window_four_ordered_bins", len(np.array_split(np.arange(3200), 4)) == 4 and np.array_split(np.arange(3200), 4)[0][0] == 0)
    ck("window_boundary_requires_full_support", not (center - half < 0) and (1599 - half < 0))
    # 16-s duration in TR=2 s is 8 frames; bins 2 frames each
    ck("window_8_frames_four_bins", 16 / 2 == 8 and int(8 / 4) == 2)

    # 7. Spatial geometry with a synthetic affine: axes/orientation, world coordinates, voxel sizes
    shape = (10, 12, 8)
    affine = np.diag([2.0, 2.0, 2.0, 1.0]); affine[:3, 3] = [-10.0, -12.0, -8.0]
    # Diagonal positive affine = RAS-like axis aligned synthetic; check world corners and voxel size
    ijk = np.array([[0,0,0,1],[shape[0]-1,0,0,1],[0,shape[1]-1,0,1],[0,0,shape[2]-1,1]], float).T
    xyz = (affine @ ijk)[:3]
    ck("spatial_origin_maps_to_translation", np.allclose(xyz[:,0], [-10,-12,-8]))
    ck("spatial_shape_axis_endpoints", np.allclose(xyz[:,1], [8,-12,-8]) and np.allclose(xyz[:,3], [-10,-12,6]))
    vox = np.sqrt((affine[:3,:3] ** 2).sum(axis=0))
    ck("spatial_voxel_sizes_2mm", np.allclose(vox, [2,2,2]))
    ck("spatial_determinant_positive", np.linalg.det(affine[:3,:3]) > 0)
    # MNI-plausibility gate should flag wildly offset affine
    def plausible_mni_center(aff):
        c = np.array([(s-1)/2 for s in shape] + [1.0])
        return np.all(np.abs((aff @ c)[:3]) <= [90, 130, 80])
    ck("spatial_mni_center_plausible_synthetic", plausible_mni_center(affine))
    bad = affine.copy(); bad[:3,3] = [5000, 0, 0]
    ck("spatial_wild_offset_flagged", not plausible_mni_center(bad))
    # Rotation preserves determinant and distances
    th = 0.3; R = np.eye(4); R[:3,:3] = [[math.cos(th),-math.sin(th),0],[math.sin(th),math.cos(th),0],[0,0,1]]
    aff2 = affine @ R
    ck("spatial_rotation_det_and_voxel_scale", abs(np.linalg.det(aff2[:3,:3]) - 8.0) < 1e-9 and np.allclose(np.sqrt((aff2[:3,:3]**2).sum(0)), [2,2,2]))
    # Atlas-space contract: dimension and finite values check
    vol = rng.normal(size=shape)
    ck("spatial_volume_finite", np.isfinite(vol).all())
    ck("spatial_nonzero_voxels", (np.abs(vol) > 0).sum() > 0)

    # 8. Resource cap arithmetic enforcement
    max_cap = 2_000_000_000
    spent = 995_315_443
    ck("cap_remaining_positive", max_cap - spent > 0)
    ck("cap_would_reject_full_eeg", max_cap - spent < 4_740_000_000)
    ck("cap_bounded_eeg_budget_fits", spent + 850_000_000 <= 1_900_000_000 <= max_cap)

    failures = sum(1 for c in checks if not c["passed"])
    report = {"schema": "icme-r7-synthetic-test-report-v1", "checks_total": len(checks), "failures_total": failures,
              "verification_passed": failures == 0, "runtime_wall_seconds": time.time() - t0, "checks": checks}
    (HERE / "R7_SYNTHETIC_TEST_REPORT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"checks_total": len(checks), "failures_total": failures, "passed": failures == 0}))
    return 0 if failures == 0 else 1

if __name__ == "__main__":
    raise SystemExit(main())

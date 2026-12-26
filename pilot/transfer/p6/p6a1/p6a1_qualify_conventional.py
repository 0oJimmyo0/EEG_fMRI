"""P6-A1 conventional C1/C2 qualification, historical parity and synthetic checks.

Run inside the existing verified project-local environment (Python 3.11.5,
mne 1.12.1, scikit-learn 1.8.0) after the pre-real-scan config freeze.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np

from p6a1_common import (
    CHANNELS_19,
    CHANNELS_26,
    CONFIG_PATH,
    FS_HZ,
    PRIVATE_ROOT,
    ROOT,
    SUPPORT,
    WINDOW_SAMPLES,
    authorized_scan_ids,
    load_json,
    load_private_allowlist,
    verify_config_frozen,
    sha256_file,
    write_json,
)
from p6a1_conventional import (
    EIGENVALUE_FLOOR_RELATIVE,
    covariance_log_matrix,
    covariance_log_vector,
    extract_c1,
    extract_c2,
    extract_logcovariance_batch,
    global_c1,
    global_c2,
    independent_c1_reference,
    independent_ledoit_wolf_covariance,
    independent_logcov_vector,
    independent_logm_reference,
)
from p6a1_data import (
    DataContractError,
    band_power_from_waves,
    centered_windows,
    highpass_release_full_record,
    load_raw_eeg_only,
    release_centered_waveforms,
)
from p6a1_historical_support import fixture_checks, support_metadata_checks

S1_CONFIG_REL = ".work/icml-s0r/pilot/icml_privileged/S1_CONFIG_V1.json"
STAGE_D_MANIFEST_REL = ".work/runs/stage-d-v1/upstream-extraction.json"
COV_ROOT_REL = ".work/runs/s1-rq1-v1/covariance-v1-repair5/features"


def metric_parity(actual: np.ndarray, reference: np.ndarray, atol: float, rtol: float) -> dict[str, Any]:
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if a.shape != r.shape or not (np.isfinite(a).all() and np.isfinite(r).all()):
        raise DataContractError("parity arrays shape/finiteness invalid")
    diff = a - r
    max_abs = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    rel_rmse = float(np.linalg.norm(diff) / max(float(np.linalg.norm(r)), 1e-12))
    denom = float(np.linalg.norm(a) * np.linalg.norm(r))
    cosine = float(np.sum(a * r) / denom) if denom > 0 else 1.0
    tol_fail = int(np.sum(~np.isclose(a, r, atol=atol, rtol=rtol)))
    return {
        "shape": list(a.shape),
        "max_abs_diff": max_abs,
        "rmse": rmse,
        "relative_rmse": rel_rmse,
        "cosine": cosine,
        "tolerance": {"atol": atol, "rtol": rtol},
        "tolerance_fail_elements": tol_fail,
        "within_tolerance": bool(tol_fail == 0),
    }


def synthetic_conventional_checks() -> dict[str, Any]:
    rng = np.random.default_rng(20261219)
    waves = rng.normal(scale=20.0, size=(2, 19, WINDOW_SAMPLES)).astype(np.float32)
    waves[1] = waves[1] * 0.5 + 5.0
    out: dict[str, Any] = {}
    # C1 production vs independent loop reference
    c1 = extract_c1(waves, n_channels=19)
    c1_ref = independent_c1_reference(waves, n_channels=19).astype(np.float32)
    out["c1_vs_independent_reference"] = metric_parity(c1, c1_ref, atol=1e-10, rtol=1e-10)
    out["c1_shape"] = list(c1.shape)
    out["c1_global_shape"] = list(global_c1(c1, n_channels=19).shape)
    # C2 production vs independent reference (manual Ledoit-Wolf + eigen log + sqrt2 vector)
    c2 = extract_c2(waves, n_channels=19)
    reference_rows = []
    for w in waves:
        parts = [independent_logcov_vector(w[:, b * 800 : (b + 1) * 800].T) for b in range(4)]
        reference_rows.append(np.concatenate(parts))
    c2_logcov = c2[:, 380:]
    c2_ref_logcov = np.stack(reference_rows).astype(np.float32)
    out["c2_logcov_vs_independent_reference"] = metric_parity(
        c2_logcov, c2_ref_logcov, atol=1e-8, rtol=1e-8
    )
    out["c2_shape"] = list(c2.shape)
    out["c2_global_shape"] = list(global_c2(c2, n_channels=19).shape)
    # direct matrix checks: symmetry, positive eigenvalues, manual sklearn formula
    samples = waves[0, :, :800].T.astype(np.float64)
    cov_sklearn = __import__("sklearn.covariance", fromlist=["LedoitWolf"]).LedoitWolf(assume_centered=False).fit(samples).covariance_
    cov_ref = independent_ledoit_wolf_covariance(samples)
    out["ledoit_wolf_manual_vs_sklearn_max_abs_diff"] = float(np.max(np.abs(cov_sklearn - cov_ref)))
    logged = covariance_log_matrix(samples, n_channels=19)
    vec = covariance_log_vector(logged, n_channels=19)
    out["logcov_symmetry_max_abs_diff"] = float(np.max(np.abs(logged - logged.T)))
    out["logcov_vector_shape"] = list(vec.shape)
    out["logcov_vector_norm_identity_max_abs_diff"] = float(
        abs(float(np.dot(vec, vec)) - float(np.sum(logged * logged)))
    )
    # scipy.linalg.logm independent check on a synthetic SPD matrix
    spd = cov_ref + 0.1 * np.eye(19)
    eigvals, eigvecs = np.linalg.eigh((spd + spd.T) / 2)
    eig_log = (eigvecs * np.log(np.maximum(eigvals, eigvals[-1] * EIGENVALUE_FLOOR_RELATIVE))[None, :]) @ eigvecs.T
    from scipy.linalg import logm
    logm_out = logm(spd)
    out["eig_log_vs_scipy_logm_max_abs_diff"] = float(np.max(np.abs(eig_log - logm_out)))
    # constant / rank-deficient / near-singular behavior
    const = np.zeros((800, 19), dtype=np.float64)
    const_error = False
    try:
        covariance_log_matrix(const, n_channels=19)
    except DataContractError:
        const_error = True
    rank_def = rng.normal(size=(800, 10)).astype(np.float64)
    rank_def = np.concatenate([rank_def, rank_def[:, :9]], axis=1)  # 19 cols rank <=10
    rank_log = covariance_log_matrix(rank_def, n_channels=19)
    near_sing = rng.normal(size=(800, 19)).astype(np.float64) * 1e-8
    near_log = covariance_log_matrix(near_sing, n_channels=19)
    one_const = rng.normal(size=(800, 19)).astype(np.float64)
    one_const[:, 0] = 3.0
    one_const_log = covariance_log_matrix(one_const, n_channels=19)
    out["constant_input_fails_closed"] = bool(const_error)
    out["rank_deficient_finite"] = bool(np.isfinite(rank_log).all())
    out["near_singular_finite"] = bool(np.isfinite(near_log).all())
    out["single_constant_channel_finite"] = bool(np.isfinite(one_const_log).all())
    # channel permutation equivariance of covariance vector: permuted matrix
    perm = list(reversed(range(19)))
    cov_perm = independent_ledoit_wolf_covariance(samples[:, perm])
    out["covariance_permutation_equivariance"] = bool(
        np.allclose(cov_perm, cov_ref[np.ix_(perm, perm)], atol=1e-10, rtol=1e-10)
    )
    # channel order matters in flattened feature vector
    w_perm = waves[:, perm, :]
    c1_perm = extract_c1(w_perm, n_channels=19)
    out["band_power_channel_permutation_changes_flattened_order"] = bool(not np.allclose(c1_perm, c1))
    bool_items = [v for k, v in out.items() if isinstance(v, bool)]
    if not all(bool_items):
        raise DataContractError("synthetic conventional checks failed: " + str([k for k, v in out.items() if isinstance(v, bool) and not v]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PRIVATE_ROOT / "qualification" / "conventional")
    args = parser.parse_args()
    started = time.monotonic()
    cpu_start = time.process_time()
    verify_config_frozen()
    allow = load_private_allowlist()
    scan_ids = list(authorized_scan_ids())
    if scan_ids != list(allow["_resolved_scan_ids"]):
        raise DataContractError("allowlist order mismatch")
    args.output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    receipt: dict[str, Any] = {
        "schema": "p6a1-conventional-qualification-v1",
        "stage": "P6-A1",
        "role": "training-only-bounded-qualification",
        "scan_count": len(scan_ids),
        "slot_count": len(scan_ids),
        "target_source_opened": False,
        "target_values_decoded": False,
        "development_access": False,
        "locked_test_access": False,
        "config_sha256": sha256_file(CONFIG_PATH),
        "historical_support_fixture_checks": fixture_checks(),
        "synthetic_conventional_checks": synthetic_conventional_checks(),
        "slots": {},
        "runtime": {},
    }
    feature_arrays: dict[str, np.ndarray] = {}
    # Resolve and verify historical parity files once.
    stage_manifest_path = ROOT / STAGE_D_MANIFEST_REL
    if sha256_file(stage_manifest_path) != "a7b1558b969158b4268c4c72480e4a7449362b16742d6e051ad63773ce37f9ee":
        raise DataContractError("historical Stage-D upstream manifest SHA-256 mismatch")
    stage_manifest = load_json(stage_manifest_path)
    cov_root = ROOT / COV_ROOT_REL
    cov_manifest_path = cov_root / "manifest.json"
    cov_manifest = load_json(cov_manifest_path)
    if cov_manifest.get("status") != "passed" or cov_manifest.get("mode") != "full":
        raise DataContractError("historical S1 covariance manifest not accepted full run")
    split = load_json(ROOT / ".work/runs/neurobolt-round2/split.json")
    if not set(scan_ids) <= set(split["train"]):
        raise DataContractError("scan outside training role")
    for slot_index, scan_id in enumerate(scan_ids, 1):
        slot = f"slot_{slot_index}"
        slot_started = time.monotonic()
        loaded19 = load_raw_eeg_only(scan_id, channels="19")
        support_checks = support_metadata_checks(loaded19)
        waves19 = release_centered_waveforms(loaded19["eeg_microvolts"], loaded19["support_ends"])
        if waves19.shape != (501, 19, WINDOW_SAMPLES) or not np.isfinite(waves19).all():
            raise DataContractError("19ch support waves invalid")
        c1 = extract_c1(waves19, n_channels=19)
        c1g = global_c1(c1, n_channels=19)
        c2 = extract_c2(waves19, n_channels=19)
        c2g = global_c2(c2, n_channels=19)
        if c1.shape != (501, 380) or c1g.shape != (501, 95) or c2.shape != (501, 1140) or c2g.shape != (501, 285):
            raise DataContractError("19ch conventional feature dimensions mismatch")
        variance = {
            "c1_min_std": float(np.min(c1.astype(np.float64).std(axis=0))),
            "c2_min_std": float(np.min(c2.astype(np.float64).std(axis=0))),
            "c1_finite": bool(np.isfinite(c1).all()),
            "c2_finite": bool(np.isfinite(c2).all()),
        }
        if min(variance["c1_min_std"], variance["c2_min_std"]) <= 0:
            raise DataContractError("non-degenerate feature check failed")
        feature_arrays[f"{slot}_c1_ordered"] = c1
        feature_arrays[f"{slot}_c1_global"] = c1g
        feature_arrays[f"{slot}_c2_ordered"] = c2
        feature_arrays[f"{slot}_c2_global"] = c2g
        # 26-channel historical parity, read-only caches; no cache modified.
        loaded26 = load_raw_eeg_only(scan_id, channels="26")
        waves26 = release_centered_waveforms(loaded26["eeg_microvolts"], loaded26["trigger_samples"])
        if waves26.shape != (567, 26, WINDOW_SAMPLES):
            raise DataContractError("26ch historical waveform shape mismatch")
        c1_26 = extract_c1(waves26, n_channels=26)
        entry = stage_manifest["runs"][scan_id]
        pooled_path = ROOT / ".work/runs/stage-d-v1/upstream" / f"{scan_id}-pooled.npz"
        if sha256_file(pooled_path) != entry["pooled"]:
            raise DataContractError("historical Stage-D pooled cache checksum mismatch")
        with np.load(pooled_path, allow_pickle=False) as z:
            raw_spectral = np.asarray(z["spectral"])
            hist_c1 = raw_spectral.transpose(0, 2, 1, 3).reshape(len(raw_spectral), -1)
            if raw_spectral.shape != (567, 26, 4, 5) or hist_c1.shape != (567, 520):
                raise DataContractError("historical band-power cache shape mismatch")
        c1_parity = metric_parity(c1_26, hist_c1, atol=2e-5, rtol=0.0)
        cov_path = cov_root / f"{scan_id}.npz"
        cov_entry = cov_manifest["records"][scan_id]
        if sha256_file(cov_path) != cov_entry["feature_sha256"]:
            raise DataContractError("historical S1 covariance file checksum mismatch")
        with np.load(cov_path, allow_pickle=False) as z:
            hist_cov = np.asarray(z["features"])
            if hist_cov.shape != (567, 1404):
                raise DataContractError("historical covariance cache shape mismatch")
        fresh_cov = extract_logcovariance_batch(waves26, n_channels=26)
        cov_parity = metric_parity(fresh_cov, hist_cov, atol=2e-5, rtol=2e-4)
        c2_26_full = np.concatenate([c1_26, fresh_cov], axis=1)
        if c2_26_full.shape != (567, 1924) or not np.isfinite(c2_26_full).all():
            raise DataContractError("26ch C2 combined dimension/finiteness invalid")
        if not (c1_parity["within_tolerance"] and cov_parity["within_tolerance"]):
            raise DataContractError(f"historical 26ch parity tolerance failure in {slot}")
        # Repeated extraction consistency on fresh source decode for first slot.
        repeated = None
        if slot_index == 1:
            loaded_again = load_raw_eeg_only(scan_id, channels="19")
            waves_again = release_centered_waveforms(loaded_again["eeg_microvolts"], loaded_again["support_ends"])
            c1_again = extract_c1(waves_again, n_channels=19)
            c2_again = extract_c2(waves_again, n_channels=19)
            repeated = {
                "c1_max_abs_diff": float(np.max(np.abs(c1_again.astype(np.float64) - c1.astype(np.float64)))),
                "c2_max_abs_diff": float(np.max(np.abs(c2_again.astype(np.float64) - c2.astype(np.float64)))),
                "exact_equal": bool(np.array_equal(c1_again, c1) and np.array_equal(c2_again, c2)),
            }
            if repeated["c1_max_abs_diff"] > 0 or repeated["c2_max_abs_diff"] > 0:
                raise DataContractError("repeated extraction consistency failed")
        receipt["slots"][slot] = {
            "support_checks": support_checks,
            "audit_frame_counts": {
                "all_frames": int(len(loaded19["frames"])),
                "support_frames": int(len(loaded19["support_frames"])),
                "first_frame_label": int(loaded19["frames"][0]),
                "last_frame_label": int(loaded19["frames"][-1]),
                "support_row_indices_first_last": [
                    int(loaded19["support_frames"][0]),
                    int(loaded19["support_frames"][-1]),
                ],
                "support_frame_labels_first_last": [
                    int(loaded19["support_frame_labels"][0]),
                    int(loaded19["support_frame_labels"][-1]),
                ],
                "support_trigger_samples_first_last": [
                    int(loaded19["support_ends"][0]),
                    int(loaded19["support_ends"][-1]),
                ],
            },
            "shapes": {
                "c1_ordered_19ch": list(c1.shape),
                "c1_global_19ch": list(c1g.shape),
                "c2_ordered_19ch": list(c2.shape),
                "c2_global_19ch": list(c2g.shape),
                "c1_26ch_full": list(c1_26.shape),
                "c2_26ch_full": list(c2_26_full.shape),
                "historical_band_power_26ch": list(hist_c1.shape),
                "historical_covariance_26ch": list(hist_cov.shape),
            },
            "variance_sanity": variance,
            "historical_band_power_26ch_parity": c1_parity,
            "historical_covariance_26ch_parity": cov_parity,
            "repeated_extraction_consistency": repeated,
            "source_checksums_verified_before_decode": True,
            "target_source_opened": False,
            "elapsed_seconds": time.monotonic() - slot_started,
        }
        print(f"conventional qualified {slot} ({slot_index}/3)", flush=True)
    feature_arrays["support_frames"] = np.arange(33, 534, dtype=np.int64)
    feature_path = args.output_dir / "features.npz"
    with feature_path.open("wb") as stream:
        np.savez_compressed(stream, **feature_arrays)
    receipt["feature_file"] = {
        "relative_path": str(feature_path.relative_to(PRIVATE_ROOT)),
        "bytes": feature_path.stat().st_size,
        "sha256": sha256_file(feature_path),
        "keys": sorted(feature_arrays),
    }
    usage = resource.getrusage(resource.RUSAGE_SELF)
    receipt["runtime"] = {
        "wall_seconds": time.monotonic() - started,
        "process_cpu_seconds": time.process_time() - cpu_start,
        "user_cpu_seconds": usage.ru_utime,
        "sys_cpu_seconds": usage.ru_stime,
        "max_rss_kb": int(usage.ru_maxrss),
        "cpu_cores_allocated_for_accounting": 1,
        "gpu_hours": 0.0,
    }
    write_json(args.output_dir / "receipt.json", receipt, private=True)
    print(json.dumps({"status": "PASS", "runtime": receipt["runtime"], "feature_sha256": receipt["feature_file"]["sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

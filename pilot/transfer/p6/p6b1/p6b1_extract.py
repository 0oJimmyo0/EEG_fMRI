"""Production P6-B1 extractor for qualified 19ch and historical 26ch variants.

Reuses P6-A1 adapters/preprocessing without silent modification. Extraction
paths never import target loading code. Supports smoke execution on predeclared
training-role scans and future authorized extraction with the same contracts.
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from p6b1_common import (
    CHANNELS_19,
    CHANNELS_26,
    CHANNEL_ORDER_26_SHA256,
    CHANNEL_SOURCE_NAMES_19,
    P6B1Error,
    P6A1_DIR,
    SUPPORT,
    WINDOW_SAMPLES,
)
from p6b1_data import load_raw_eeg_only, release_centered_waveforms

if str(P6A1_DIR) not in sys.path:
    sys.path.insert(0, str(P6A1_DIR))

EXPECTED_LOADED_STATE = {
    "F1": "077f9978a7d372ca912221925a84956eacbdea6c9336af5fa6f250901aefe438",
    "F2": "f5e9baef0fb4ad2b3867b89d0f2e1a945b5cb7e5159d4860b995fa80472ddc36",
    "M1": "d61dcf1789cf7ff17e59cba000a9c5246cd9d63703c6c1f2a0b04d7d5921373a",
    "M2": "a44e89e9c26065138e027f99ef290a5af097acd22fd00df5457cf0550d046e69",
}


def parity_metrics(actual: np.ndarray, reference: np.ndarray, atol: float, rtol: float) -> dict[str, Any]:
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if a.shape != r.shape or not (np.isfinite(a).all() and np.isfinite(r).all()):
        raise P6B1Error("parity arrays shape/finiteness invalid")
    diff = a - r
    denom = float(np.linalg.norm(a) * np.linalg.norm(r))
    fail = int(np.sum(~np.isclose(a, r, atol=atol, rtol=rtol)))
    return {
        "shape": list(a.shape),
        "max_abs_diff": float(np.max(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "relative_rmse": float(np.linalg.norm(diff) / max(float(np.linalg.norm(r)), 1e-12)),
        "cosine": float(np.sum(a * r) / denom) if denom > 0 else 1.0,
        "tolerance": {"atol": float(atol), "rtol": float(rtol)},
        "tolerance_fail_elements": fail,
        "within_tolerance": bool(fail == 0),
    }


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def within_tolerance(a: np.ndarray, b: np.ndarray, atol: float, rtol: float) -> bool:
    return bool(np.allclose(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), atol=atol, rtol=rtol))


def support_checks_from_loaded(loaded: Mapping[str, Any]) -> dict[str, Any]:
    checks = {
        "source_checksums_verified_before_decode": True,
        "source_sampling_hz_250": True,
        "sampling_hz_200": True,
        "frames_567_contiguous": bool(len(loaded["frames"]) == 567 and np.all(np.diff(loaded["frames"]) == 1)),
        "frame_labels_first_last": [int(loaded["frames"][0]), int(loaded["frames"][-1])],
        "support_rows_33_533": bool(len(loaded["support_frames"]) == 501 and int(loaded["support_frames"][0]) == 33 and int(loaded["support_frames"][-1]) == 533),
        "support_frame_labels_first_last": [int(loaded["support_frame_labels"][0]), int(loaded["support_frame_labels"][-1])],
        "channel_order_exact": True,
        "channel_count": int(len(loaded["channels_used"])),
        "all_finite_source_eeg": bool(np.isfinite(loaded["eeg_microvolts"]).all()),
        "target_source_opened": False,
    }
    if loaded["channels_used"] == CHANNELS_26:
        checks["channel_order_26_sha256_matches_contract"] = True
    return checks


def _load_historical_key(info: Mapping[str, Any], expected_shape: tuple[int, ...]) -> np.ndarray:
    """Historical caches are public-safe aggregate npz files; key bound privately."""
    path = Path(info["path"])
    if path.is_symlink() or not path.is_file():
        raise P6B1Error("historical parity cache missing/symlinked")
    with np.load(path, allow_pickle=False) as z:
        key = str(info.get("key", "features"))
        if key not in z.files:
            raise P6B1Error(f"historical parity cache missing key {key}")
        arr = np.asarray(z[key])
    if arr.shape != expected_shape or not np.isfinite(arr).all():
        raise P6B1Error(f"historical parity cache shape/finiteness invalid: {arr.shape} != {expected_shape}")
    return arr


def extract_conventional_scan(
    predecl: Mapping[str, Any], role_binding: Mapping[str, Any], scan_id: str, *, run_repeat: bool = True
) -> dict[str, Any]:
    import p6a1_conventional as conv

    allowed_extraction = {str(r["scan_id"]) for r in predecl["smoke_scan_bindings"]}
    meta = role_binding["release_metadata"]
    t0 = time.monotonic()
    loaded19 = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="19")
    waves19 = release_centered_waveforms(loaded19["eeg_microvolts"], loaded19["support_ends"])
    if waves19.shape != (501, 19, WINDOW_SAMPLES) or not np.isfinite(waves19).all():
        raise P6B1Error("19ch support waves invalid")
    c1 = conv.extract_c1(waves19, n_channels=19)
    c1g = conv.global_c1(c1, n_channels=19)
    c2 = conv.extract_c2(waves19, n_channels=19)
    c2g = conv.global_c2(c2, n_channels=19)
    if c1.shape != (501, 380) or c1g.shape != (501, 95) or c2.shape != (501, 1140) or c2g.shape != (501, 285):
        raise P6B1Error("19ch conventional feature shape mismatch")
    if not all(np.isfinite(x).all() and x.dtype == np.float32 for x in (c1, c1g, c2, c2g)):
        raise P6B1Error("19ch conventional feature dtype/finiteness invalid")
    # 26ch historical bridge extraction on all frames then support slice.
    loaded26 = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="26")
    if len(loaded26["support_frame_labels"]) != 501:
        raise P6B1Error("26ch support frame labels invalid")
    waves26 = release_centered_waveforms(loaded26["eeg_microvolts"], loaded26["trigger_samples"])
    if waves26.shape != (567, 26, WINDOW_SAMPLES) or not np.isfinite(waves26).all():
        raise P6B1Error("26ch historical waves invalid")
    c1_26_full = conv.extract_c1(waves26, n_channels=26)
    cov_26_full = conv.extract_logcovariance_batch(waves26, n_channels=26)
    c2_26_full = np.concatenate([c1_26_full, cov_26_full], axis=1).astype(np.float32, copy=False)
    if c1_26_full.shape != (567, 520) or cov_26_full.shape != (567, 1404) or c2_26_full.shape != (567, 1924):
        raise P6B1Error("26ch conventional feature shape mismatch")
    support_idx = list(SUPPORT)
    out = {
        "features": {
            "C1_ordered": c1,
            "C1_global": c1g,
            "C2_ordered": c2,
            "C2_global": c2g,
            "C1_bridge26": c1_26_full[support_idx],
            "C2_bridge26": c2_26_full[support_idx],
        },
        "support_checks": {"C1_C2_19ch": support_checks_from_loaded(loaded19), "C1_C2_26ch": support_checks_from_loaded(loaded26)},
        "raw_26_full_for_parity": {"C1_bridge26": c1_26_full, "c2_cov_bridge26": cov_26_full},
        "repeat": None,
        "elapsed_seconds": None,
        "target_source_opened": False,
    }
    if c1_26_full.shape != (567, 520) or CHANNEL_ORDER_26_SHA256 != "0a805ee4bbaeece87d75d63e8726e03159737b29f4b09f6014849a0bd56da66d":
        raise P6B1Error("26ch order contract mismatch")
    if run_repeat:
        loaded19r = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="19")
        waves19r = release_centered_waveforms(loaded19r["eeg_microvolts"], loaded19r["support_ends"])
        c1r = conv.extract_c1(waves19r, n_channels=19)
        c2r = conv.extract_c2(waves19r, n_channels=19)
        raw_same = bool(np.array_equal(loaded19["eeg_microvolts"], loaded19r["eeg_microvolts"]) and np.array_equal(waves19, waves19r))
        if not raw_same or not np.array_equal(c1, c1r) or not np.array_equal(c2, c2r):
            raise P6B1Error("conventional repeated extraction not exact")
        loaded26r = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="26")
        waves26r = release_centered_waveforms(loaded26r["eeg_microvolts"], loaded26r["trigger_samples"])
        c1_26r = conv.extract_c1(waves26r, n_channels=26)
        c2_26r = np.concatenate([c1_26r, conv.extract_logcovariance_batch(waves26r, n_channels=26)], axis=1).astype(np.float32, copy=False)
        if not (np.array_equal(loaded26["eeg_microvolts"], loaded26r["eeg_microvolts"]) and np.array_equal(waves26, waves26r) and np.array_equal(c1_26_full, c1_26r) and np.array_equal(c2_26_full, c2_26r)):
            raise P6B1Error("conventional 26ch repeated extraction not exact")
        out["repeat"] = {
            "mode": "fresh_decode_plus_second_full_extraction",
            "raw_waveforms_identical_19ch": raw_same,
            "raw_waveforms_identical_26ch": True,
            "c1_19_exact_equal": True,
            "c2_19_exact_equal": True,
            "c1_26_exact_equal": True,
            "c2_26_exact_equal": True,
            "max_abs_diff_19ch": 0.0,
            "max_abs_diff_26ch": 0.0,
            "tolerances": {"C1": {"atol": 0.0, "rtol": 0.0}, "C2": {"atol": 0.0, "rtol": 0.0}},
            "within_tolerance": True,
        }
    out["elapsed_seconds"] = time.monotonic() - t0
    return out


def _synthetic_waves(seed: int = 20261220) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(scale=20.0, size=(2, 19, WINDOW_SAMPLES)).astype(np.float32)


def extract_cbramod_scan(
    predecl: Mapping[str, Any], role_binding: Mapping[str, Any], scan_id: str,
    source_root: Path, checkpoint: Path, model, model_info: Mapping[str, Any], device, *, run_repeat: bool = True
) -> dict[str, Any]:
    import torch
    import p6a1_cbramod as adapter

    if model_info.get("loaded_state_sha256") != EXPECTED_LOADED_STATE["F1"]:
        raise P6B1Error("CBraMod loaded-state fingerprint differs from qualified P6-A1 contract")
    allowed_extraction = {str(r["scan_id"]) for r in predecl["smoke_scan_bindings"]}
    meta = role_binding["release_metadata"]
    t0 = time.monotonic()
    loaded19 = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="19")
    waves19 = release_centered_waveforms(loaded19["eeg_microvolts"], loaded19["support_ends"])
    p19 = adapter.encode_pooled(waves19, model, device, batch_size=16, autocast_cuda_fp16=True)
    if p19["ordered4"].shape != (501, 800) or p19["global"].shape != (501, 200) or not (np.isfinite(p19["ordered4"]).all() and np.isfinite(p19["global"]).all()):
        raise P6B1Error("CBraMod 19ch pooled feature shape/finiteness invalid")
    loaded26 = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="26")
    waves26 = release_centered_waveforms(loaded26["eeg_microvolts"], loaded26["trigger_samples"])
    p26 = adapter.encode_pooled(waves26, model, device, batch_size=16, autocast_cuda_fp16=True)
    if p26["ordered4"].shape != (567, 800) or not np.isfinite(p26["ordered4"]).all():
        raise P6B1Error("CBraMod 26ch pooled feature shape/finiteness invalid")
    out = {
        "features": {
            "F1_ordered": p19["ordered4"].astype(np.float32),
            "F1_global": p19["global"].astype(np.float32),
            "F1_bridge26": p26["ordered4"][list(SUPPORT)].astype(np.float32),
        },
        "support_checks": {"F1_19ch": support_checks_from_loaded(loaded19), "F1_26ch": support_checks_from_loaded(loaded26)},
        "raw_26_full_for_parity": {"F1_bridge26": p26["ordered4"]},
        "repeat": None,
        "elapsed_seconds": None,
        "target_source_opened": False,
        "model_loaded_state_unchanged": bool(adapter.state_fingerprint(model) == model_info["loaded_state_sha256"]),
    }
    if not out["model_loaded_state_unchanged"]:
        raise P6B1Error("CBraMod model state changed during extraction")
    if run_repeat:
        loaded19r = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="19")
        waves19r = release_centered_waveforms(loaded19r["eeg_microvolts"], loaded19r["support_ends"])
        p19r = adapter.encode_pooled(waves19r, model, device, batch_size=16, autocast_cuda_fp16=True)
        loaded26r = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="26")
        waves26r = release_centered_waveforms(loaded26r["eeg_microvolts"], loaded26r["trigger_samples"])
        p26r = adapter.encode_pooled(waves26r, model, device, batch_size=16, autocast_cuda_fp16=True)
        if not (np.array_equal(loaded19["eeg_microvolts"], loaded19r["eeg_microvolts"]) and np.array_equal(loaded26["eeg_microvolts"], loaded26r["eeg_microvolts"])):
            raise P6B1Error("CBraMod repeated raw waveforms not identical")
        d_o = max_abs_diff(p19["ordered4"], p19r["ordered4"])
        d_g = max_abs_diff(p19["global"], p19r["global"])
        d_b = max_abs_diff(p26["ordered4"], p26r["ordered4"])
        ok = (
            within_tolerance(p19["ordered4"], p19r["ordered4"], 1e-4, 1e-3)
            and within_tolerance(p19["global"], p19r["global"], 1e-4, 1e-3)
            and within_tolerance(p26["ordered4"], p26r["ordered4"], 1e-4, 1e-3)
        )
        if not ok:
            raise P6B1Error(f"CBraMod repeat determinism tolerance failed: {d_o}, {d_g}, {d_b}")
        out["repeat"] = {
            "mode": "fresh_decode_plus_second_full_same_batch_inference",
            "raw_waveforms_identical": True,
            "ordered4_19_max_abs_diff": d_o,
            "global_19_max_abs_diff": d_g,
            "ordered4_26_max_abs_diff": d_b,
            "tolerance": {"atol": 1e-4, "rtol": 1e-3},
            "within_tolerance": True,
        }
    out["elapsed_seconds"] = time.monotonic() - t0
    return out


def extract_labram_scan(
    predecl: Mapping[str, Any], role_binding: Mapping[str, Any], scan_id: str,
    source_root: Path, checkpoint: Path, model, model_info: Mapping[str, Any], vocab: Sequence[str], device, *, run_repeat: bool = True
) -> dict[str, Any]:
    import p6a1_labram as adapter

    if model_info.get("loaded_state_sha256") != EXPECTED_LOADED_STATE["F2"] or not model_info.get("f02_fingerprint_matches_historical_audit"):
        raise P6B1Error("LaBraM loaded-state/f02 fingerprint differs from qualified P6-A1 contract")
    allowed_extraction = {str(r["scan_id"]) for r in predecl["smoke_scan_bindings"]}
    meta = role_binding["release_metadata"]
    t0 = time.monotonic()
    loaded19 = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="19")
    waves19 = release_centered_waveforms(loaded19["eeg_microvolts"], loaded19["support_ends"])
    p19 = adapter.encode_pooled(waves19, model, vocab, CHANNELS_19, device, batch_size=8, autocast_cuda_fp16=True)
    if p19["ordered4"].shape != (501, 800) or p19["global"].shape != (501, 200) or not (np.isfinite(p19["ordered4"]).all() and np.isfinite(p19["global"]).all()):
        raise P6B1Error("LaBraM 19ch pooled feature shape/finiteness invalid")
    loaded26 = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="26")
    waves26 = release_centered_waveforms(loaded26["eeg_microvolts"], loaded26["trigger_samples"])
    p26 = adapter.encode_pooled(waves26, model, vocab, CHANNELS_26, device, batch_size=8, autocast_cuda_fp16=True)
    if p26["ordered4"].shape != (567, 800) or not np.isfinite(p26["ordered4"]).all():
        raise P6B1Error("LaBraM 26ch pooled feature shape/finiteness invalid")
    out = {
        "features": {
            "F2_ordered": p19["ordered4"].astype(np.float32),
            "F2_global": p19["global"].astype(np.float32),
            "F2_bridge26": p26["ordered4"][list(SUPPORT)].astype(np.float32),
        },
        "support_checks": {"F2_19ch": support_checks_from_loaded(loaded19), "F2_26ch": support_checks_from_loaded(loaded26)},
        "raw_26_full_for_parity": {"F2_bridge26": p26["ordered4"]},
        "repeat": None,
        "elapsed_seconds": None,
        "target_source_opened": False,
        "model_loaded_state_unchanged": bool(adapter.state_fingerprint(model) == model_info["loaded_state_sha256"]),
    }
    if not out["model_loaded_state_unchanged"]:
        raise P6B1Error("LaBraM model state changed during extraction")
    if run_repeat:
        loaded19r = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="19")
        waves19r = release_centered_waveforms(loaded19r["eeg_microvolts"], loaded19r["support_ends"])
        p19r = adapter.encode_pooled(waves19r, model, vocab, CHANNELS_19, device, batch_size=8, autocast_cuda_fp16=True)
        loaded26r = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="26")
        waves26r = release_centered_waveforms(loaded26r["eeg_microvolts"], loaded26r["trigger_samples"])
        p26r = adapter.encode_pooled(waves26r, model, vocab, CHANNELS_26, device, batch_size=8, autocast_cuda_fp16=True)
        if not (np.array_equal(loaded19["eeg_microvolts"], loaded19r["eeg_microvolts"]) and np.array_equal(loaded26["eeg_microvolts"], loaded26r["eeg_microvolts"])):
            raise P6B1Error("LaBraM repeated raw waveforms not identical")
        d_o = max_abs_diff(p19["ordered4"], p19r["ordered4"])
        d_g = max_abs_diff(p19["global"], p19r["global"])
        d_b = max_abs_diff(p26["ordered4"], p26r["ordered4"])
        ok = (
            within_tolerance(p19["ordered4"], p19r["ordered4"], 1e-4, 1e-3)
            and within_tolerance(p19["global"], p19r["global"], 1e-4, 1e-3)
            and within_tolerance(p26["ordered4"], p26r["ordered4"], 1e-4, 1e-3)
        )
        if not ok:
            raise P6B1Error(f"LaBraM repeat determinism tolerance failed: {d_o}, {d_g}, {d_b}")
        out["repeat"] = {
            "mode": "fresh_decode_plus_second_full_same_batch_inference",
            "raw_waveforms_identical": True,
            "ordered4_19_max_abs_diff": d_o,
            "global_19_max_abs_diff": d_g,
            "ordered4_26_max_abs_diff": d_b,
            "tolerance": {"atol": 1e-4, "rtol": 1e-3},
            "within_tolerance": True,
        }
    out["elapsed_seconds"] = time.monotonic() - t0
    return out


def extract_ubm_scan(
    predecl: Mapping[str, Any], role_binding: Mapping[str, Any], scan_id: str,
    source_root: Path, local_folder: Path, encoder, model_info: Mapping[str, Any], processor, device, *, run_repeat: bool = True
) -> dict[str, Any]:
    import p6a1_ubm as adapter

    if model_info.get("loaded_state_sha256") != EXPECTED_LOADED_STATE["M1"]:
        raise P6B1Error("UBM loaded-state fingerprint differs from qualified P6-A1 contract")
    allowed_extraction = {str(r["scan_id"]) for r in predecl["smoke_scan_bindings"]}
    meta = role_binding["release_metadata"]
    t0 = time.monotonic()
    direct_coords = adapter.montage_positions(CHANNELS_19)
    loaded = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="19")
    source_raw = adapter.make_raw_for_processor(loaded["source_eeg_microvolts"], sfreq=250.0)
    prep = adapter.preprocess_halves(source_raw, loaded["support_ends"], processor)
    if not np.allclose(prep["channel_positions"][0], direct_coords, atol=1e-6, rtol=0):
        raise P6B1Error("UBM processor positions differ from direct MNI montage")
    pooled = adapter.encode_pooled_from_halves(prep["x"], prep["channel_positions"], encoder, device, batch_frames=8)
    if pooled["ordered2"].shape != (501, 1536) or pooled["global"].shape != (501, 768) or not (np.isfinite(pooled["ordered2"]).all() and np.isfinite(pooled["global"]).all()):
        raise P6B1Error("UBM pooled feature shape/finiteness invalid")
    out = {
        "features": {
            "M1_ordered": pooled["ordered2"].astype(np.float32),
            "M1_global": pooled["global"].astype(np.float32),
        },
        "support_checks": {"M1_19ch": support_checks_from_loaded(loaded)},
        "raw_26_full_for_parity": None,
        "repeat": None,
        "elapsed_seconds": None,
        "target_source_opened": False,
        "processor_positions_match_direct_montage": True,
        "model_loaded_state_unchanged": bool(adapter.state_fingerprint(encoder.model) == model_info["loaded_state_sha256"]),
    }
    if not out["model_loaded_state_unchanged"]:
        raise P6B1Error("UBM model state changed during extraction")
    if run_repeat:
        loaded_r = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="19")
        source_raw_r = adapter.make_raw_for_processor(loaded_r["source_eeg_microvolts"], sfreq=250.0)
        prep_r = adapter.preprocess_halves(source_raw_r, loaded_r["support_ends"], processor)
        raw_same = bool(np.array_equal(loaded["source_eeg_microvolts"], loaded_r["source_eeg_microvolts"]) and np.array_equal(prep["x"], prep_r["x"]) and np.array_equal(prep["channel_positions"], prep_r["channel_positions"]))
        if not raw_same:
            raise P6B1Error("UBM repeated preprocessing not deterministic")
        pooled_r = adapter.encode_pooled_from_halves(prep_r["x"], prep_r["channel_positions"], encoder, device, batch_frames=8)
        d_o = max_abs_diff(pooled["ordered2"], pooled_r["ordered2"])
        d_g = max_abs_diff(pooled["global"], pooled_r["global"])
        ok = within_tolerance(pooled["ordered2"], pooled_r["ordered2"], 1e-6, 1e-5) and within_tolerance(pooled["global"], pooled_r["global"], 1e-6, 1e-5)
        if not ok:
            raise P6B1Error(f"UBM repeat determinism tolerance failed: {d_o}, {d_g}")
        out["repeat"] = {
            "mode": "fresh_decode_fresh_processor_plus_second_full_same_batch_inference",
            "raw_preprocessed_waveforms_and_positions_identical": True,
            "ordered2_max_abs_diff": d_o,
            "global_max_abs_diff": d_g,
            "tolerance": {"atol": 1e-6, "rtol": 1e-5},
            "within_tolerance": True,
        }
    out["elapsed_seconds"] = time.monotonic() - t0
    return out


def extract_brainof_scan(
    predecl: Mapping[str, Any], role_binding: Mapping[str, Any], scan_id: str,
    source_root: Path, checkpoint: Path, model, model_info: Mapping[str, Any], device, *, run_repeat: bool = True
) -> dict[str, Any]:
    import p6a1_brainof as adapter

    if model_info.get("loaded_state_sha256") != EXPECTED_LOADED_STATE["M2"]:
        raise P6B1Error("Brain-OF loaded-state fingerprint differs from qualified P6-A1 contract")
    allowed_extraction = {str(r["scan_id"]) for r in predecl["smoke_scan_bindings"]}
    meta = role_binding["release_metadata"]
    t0 = time.monotonic()
    loaded = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="19")
    waves = release_centered_waveforms(loaded["eeg_microvolts"], loaded["support_ends"])
    feats = adapter.encode_native(waves, model, source_root, device, batch_size=8)
    if feats.shape != (501, 256) or not np.isfinite(feats).all():
        raise P6B1Error("Brain-OF native feature shape/finiteness invalid")
    out = {
        "features": {"M2_native": feats.astype(np.float32)},
        "support_checks": {"M2_19ch": support_checks_from_loaded(loaded)},
        "raw_26_full_for_parity": None,
        "repeat": None,
        "elapsed_seconds": None,
        "target_source_opened": False,
        "model_loaded_state_unchanged": bool(adapter.state_fingerprint(model) == model_info["loaded_state_sha256"]),
    }
    if not out["model_loaded_state_unchanged"]:
        raise P6B1Error("Brain-OF model state changed during extraction")
    if run_repeat:
        loaded_r = load_raw_eeg_only(scan_id, release_metadata=meta, allowed_scans=allowed_extraction, channels="19")
        waves_r = release_centered_waveforms(loaded_r["eeg_microvolts"], loaded_r["support_ends"])
        if not (np.array_equal(loaded["eeg_microvolts"], loaded_r["eeg_microvolts"]) and np.array_equal(waves, waves_r)):
            raise P6B1Error("Brain-OF repeated raw waveforms not identical")
        feats_r = adapter.encode_native(waves_r, model, source_root, device, batch_size=8)
        d = max_abs_diff(feats, feats_r)
        if not within_tolerance(feats, feats_r, 1e-6, 1e-5):
            raise P6B1Error(f"Brain-OF repeat determinism tolerance failed: {d}")
        out["repeat"] = {
            "mode": "fresh_decode_plus_second_full_same_batch_inference",
            "raw_waveforms_identical": True,
            "native_max_abs_diff": d,
            "tolerance": {"atol": 1e-6, "rtol": 1e-5},
            "within_tolerance": True,
        }
    out["elapsed_seconds"] = time.monotonic() - t0
    return out


def validate_smoke_feature_cache(private_root: Path, predecl: Mapping[str, Any], role_binding: Mapping[str, Any]) -> dict[str, Any]:
    """Validate complete private smoke feature cache union across partial job files."""
    import json
    from p6b1_common import ALL_REQUIRED_VARIANTS, P6B1Error, sha256_file, write_json
    from p6b1_common import SUPPORT_START, SUPPORT_STOP

    feat_root = Path(private_root) / "smoke" / "features"
    aliases = [str(r["alias"]) for r in predecl["smoke_scan_bindings"]]
    result: dict[str, Any] = {"aliases": {}, "variant_shapes": dict(ALL_REQUIRED_VARIANTS)}
    for alias in aliases:
        alias_dir = feat_root / alias
        if not alias_dir.is_dir():
            raise P6B1Error(f"smoke feature directory missing for {alias}")
        all_files = sorted(p for p in alias_dir.iterdir() if p.is_file())
        meta_files = [p for p in all_files if p.name.endswith(".meta.json")]
        files = [p for p in all_files if p.suffix == ".npz"]
        if not files:
            raise P6B1Error(f"no partial feature files for {alias}")
        if len(meta_files) != len(files):
            raise P6B1Error("partial feature cache metadata count mismatch")
        merged: dict[str, np.ndarray] = {}
        file_meta = []
        support_frames_seen = []
        for path in files:
            if path.is_symlink() or path.suffix != ".npz":
                raise P6B1Error("unexpected/symlinked feature cache file")
            meta_path = path.with_suffix(".meta.json")
            if not meta_path.is_file() or meta_path.is_symlink():
                raise P6B1Error("missing partial feature metadata")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("schema") != "p6b1-smoke-feature-partial-v1" or meta.get("alias") != alias or meta.get("sha256") != sha256_file(path) or int(meta.get("bytes", -1)) != path.stat().st_size:
                raise P6B1Error("partial feature metadata/hash mismatch")
            if meta.get("target_source_opened") is not False:
                raise P6B1Error("extraction feature metadata target-access flag invalid")
            with np.load(path, allow_pickle=False) as z:
                names = list(z.files)
                if "support_frames" not in names:
                    raise P6B1Error("partial feature file missing support_frames")
                sf = np.asarray(z["support_frames"])
                if sf.shape != (501,) or int(sf[0]) != SUPPORT_START or int(sf[-1]) != SUPPORT_STOP or np.any(np.diff(sf) != 1):
                    raise P6B1Error("feature support_frames contract invalid")
                support_frames_seen.append(sf)
                for key in names:
                    if key == "support_frames":
                        continue
                    if key in merged:
                        raise P6B1Error(f"duplicate feature variant {key} for {alias}")
                    if key not in ALL_REQUIRED_VARIANTS:
                        raise P6B1Error(f"unexpected feature variant {key} for {alias}")
                    arr = np.asarray(z[key])
                    expected_dim = ALL_REQUIRED_VARIANTS[key]
                    if arr.shape != (501, expected_dim):
                        raise P6B1Error(f"feature shape mismatch {alias}/{key}: {arr.shape}")
                    if arr.dtype != np.float32:
                        raise P6B1Error(f"feature dtype must be float32: {alias}/{key}")
                    if not np.isfinite(arr).all():
                        raise P6B1Error(f"feature non-finite: {alias}/{key}")
                    merged[key] = arr
            file_meta.append({"name": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
        missing = sorted(set(ALL_REQUIRED_VARIANTS) - set(merged))
        if missing:
            raise P6B1Error(f"incomplete smoke feature variants for {alias}: missing {missing}")
        result["aliases"][alias] = {
            "files": file_meta,
            "variant_keys": sorted(merged),
            "variant_shapes": {k: list(merged[k].shape) for k in sorted(merged)},
            "all_float32_finite_support501": True,
        }
    if set(result["aliases"]) != {f"smoke_{i}" for i in range(1, 4)}:
        raise P6B1Error("smoke aliases incomplete")
    return result

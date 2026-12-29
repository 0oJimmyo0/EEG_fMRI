"""P5-B0-Q bounded training-only real-data production fidelity qualification.

This module is a separate training-only qualification entry point.  It never
creates a production PredictionFreezeToken, never opens locked-test or
development role sources/features/targets/predictions/outcomes, never scores
scientific outcomes and never refits or modifies accepted run_04 artifacts.
It reuses the actual production extraction primitives from
p5b1_production_loader and performs four bounded steps:

* ``gpu_extract`` (scheduler-compliant one-A6000 isolated job): real EEGLAB
  .set/.fdt parsing, source checksum verification, production preprocessing,
  band-power and historical CUDA-autocast pretrained CBraMod features for the
  three metadata-frozen training scans.
* ``parser_targets_reference`` (CPU): real parser/filter/centering/band-power
  comparison against historical reference code paths, training-only
  release-direct target parser/QA on all 15 training targets, and 192-allocation
  budget-local reference archive construction + independent verification.
* ``feature_parity`` (CPU): fresh versus accepted historical feature comparison
  over all 567 frames and 501 support frames with predeclared tolerances,
  per-dimension metrics, cosine, training-role standardization and pass/fail.
* ``prediction_parity`` (CPU): numerical parity of predictions from accepted
  historical versus fresh features for all 768 accepted run_04 frozen
  configurations (all families/budgets/arms); no targets or outcomes.

Public-safe reports contain only aggregate metrics/hashes and anonymized index
hashes; scan identifiers remain in private receipts under
``.work/runs/p5b0-confirmatory/p5b0q/``.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

P5_DIR = Path(__file__).resolve().parent
if str(P5_DIR) not in sys.path:
    sys.path.insert(0, str(P5_DIR))
WORKTREE = P5_DIR.parents[2]
ROOT = P5_DIR.parents[4]
PRIVATE_ROOT = ROOT / ".work/runs/p5b0-confirmatory"
P5B0Q_PRIVATE = PRIVATE_ROOT / "p5b0q"
P5B0Q_CONFIG_PATH = P5_DIR / "P5B0Q_CONFIG.json"
P5B0R_CONFIG_PATH = P5_DIR / "P5B0R_EVALUATION_CONFIG.json"
P0_MANIFEST_PATH = ROOT / ".work/runs/primary-cohort-p0/manifest.json"
P0_FEATURE_VERIFICATION_PATH = ROOT / ".work/runs/primary-cohort-p0/feature-verification.json"
P0_RETRY_MANIFEST_PATH = ROOT / ".work/runs/primary-cohort-p0/cbramod-missing-retry1/manifest.json"
HIST_PRETRAINED_MANIFEST_PATH = ROOT / ".work/runs/unebolt-pilot/cbramod-upstream.json"
HIST_STAGE_D_MANIFEST_PATH = ROOT / ".work/runs/stage-d-v1/upstream-extraction.json"
HIST_CBRAMOD_REPLAY_RECEIPT_PATH = ROOT / ".work/runs/primary-cohort-p0/correction-v2/cbramod-consistency-private.json"
DATA_ROOT = Path("/data/neurogroup/somasum/NeuroBOLT/data")
CBRA_MOD_ROOT = ROOT / ".work/working/CBraMod"
CBRA_MOD_CHECKPOINT = ROOT / ".work/weights/cbramod/pretrained_weights.pth"
P0_ROLE_MANIFEST_SHA256 = "dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120"
P5B0R_CONFIG_SHA256 = "055adc75dabf7f5ece58106a8c030530feaaaaa46f217e12b65c9985fa4c7698"

TOLERANCES = {
    "feature": {
        "band_power": {"atol": 2e-5, "rtol": 0.0, "max_abs": 2e-5, "relative_rmse": 2e-4, "cosine_min": 0.999999, "standardized_rmse": 2e-4},
        "pretrained_cbramod": {"atol": 2e-5, "rtol": 2e-4, "max_abs": 2e-5, "relative_rmse": 2e-4, "cosine_min": 0.999999, "standardized_rmse": 2e-4},
    },
    "prediction": {"max_abs": 1e-5, "max_rel": 1e-5, "relative_rmse": 1e-5, "failures_allowed": 0},
    "reference": {"max_abs": 1e-10, "max_rel": 1e-10, "variance_floor": 1e-12},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_private_json(path: Path, payload: Any, *, mode: int = 0o600) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(temp, mode)
    os.replace(temp, path)
    os.chmod(path, mode)


def write_private_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> tuple[str, int]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    temp = path.with_suffix(path.suffix + ".partial.npz")
    with temp.open("wb") as stream:
        np.savez(stream, **{str(k): np.asarray(v) for k, v in arrays.items()})
    os.chmod(temp, 0o400)
    os.replace(temp, path)
    os.chmod(path, 0o400)
    return sha256_file(path), int(path.stat().st_size)


def _safe_private_exists(relative: str, label: str) -> Path:
    root = PRIVATE_ROOT.resolve()
    rel = Path(relative)
    if rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise PermissionError(f"{label} relative path rejected")
    cursor = root
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise PermissionError(f"{label} symlinked path rejected")
    if not cursor.is_file():
        raise PermissionError(f"{label} missing")
    resolved = cursor.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise PermissionError(f"{label} escapes private root")
    return resolved


def load_freeze() -> tuple[dict[str, Any], dict[str, Any], list[str], Path, dict[str, Any]]:
    """Load frozen P5-B0-Q config and verify private selection/metadata binding."""
    cfg = read_json(P5B0Q_CONFIG_PATH)
    if cfg.get("schema") != "p5b0q-pre-execution-freeze-v1" or cfg.get("stage") != "P5-B0-Q":
        raise PermissionError("unexpected P5-B0-Q freeze config schema/stage")
    if cfg.get("status") != "FROZEN_BEFORE_FRESH_EXTRACTION_TRAINING_ROLE_ONLY":
        raise PermissionError("unexpected P5-B0-Q freeze status")
    if cfg.get("scope", {}).get("training_role_only") is not True or cfg.get("scope", {}).get("locked_test_access") is not False or cfg.get("scope", {}).get("development_access") is not False:
        raise PermissionError("P5-B0-Q scope is not strictly training-only")
    sel = cfg["selection_freeze"]
    sel_path = _safe_private_exists(sel["private_selection_relative_path"], "training scan selection")
    if sha256_file(sel_path) != sel["private_selection_sha256"]:
        raise PermissionError("training scan selection SHA-256 mismatch")
    meta_path = _safe_private_exists(sel["training_only_release_metadata_relative_path"], "training-only release metadata")
    if sha256_file(meta_path) != sel["training_only_release_metadata_sha256"]:
        raise PermissionError("training-only release metadata SHA-256 mismatch")
    selection = read_json(sel_path)
    if selection.get("schema") != "p5b0q-training-scan-selection-private-v1" or selection.get("locked_test_access") is not False or selection.get("development_access") is not False:
        raise PermissionError("unexpected selection record schema/scope")
    if selection.get("training_only_release_metadata", {}).get("sha256") != sel["training_only_release_metadata_sha256"]:
        raise PermissionError("selection record release-metadata hash mismatch")
    selected_ids = [str(x["scan_id"]) for x in selection.get("selected_scans", [])]
    if len(selected_ids) != 3 or len(set(selected_ids)) != 3:
        raise PermissionError("selection must contain exactly 3 unique training scans")
    if len({s.split("-", 1)[0] for s in selected_ids}) != 3:
        raise PermissionError("selection must contain 3 distinct participants")
    if sha256_file(P0_MANIFEST_PATH) != P0_ROLE_MANIFEST_SHA256:
        raise PermissionError("P0 role manifest SHA-256 mismatch")
    p0 = read_json(P0_MANIFEST_PATH)
    train_ids = [str(x) for x in p0.get("roles", {}).get("train", [])]
    if len(train_ids) != 15 or len(set(train_ids)) != 15 or len({s.split("-", 1)[0] for s in train_ids}) != 12:
        raise PermissionError("P0 training role counts mismatch")
    if not set(selected_ids) <= set(train_ids):
        raise PermissionError("selected scan is not in sealed training role")
    # Verify selected source checksum records against P0 manifest sources.
    for rec in selection["selected_scans"]:
        sid = str(rec["scan_id"])
        if rec.get("participant") != sid.split("-", 1)[0]:
            raise PermissionError("selection participant/scan mismatch")
        p0_src = p0["sources"][sid]
        for name in ("eeg_set", "eeg_data", "bold"):
            if rec["source_checksums"][name]["sha256"] != p0_src[name]["sha256"] or int(rec["source_checksums"][name]["size_bytes"]) != int(p0_src[name]["size_bytes"]):
                raise PermissionError("selection source checksum differs from sealed P0 source record")
    return cfg, selection, selected_ids, meta_path, p0


def build_training_contract() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[str]]:
    freeze, selection, selected_ids, meta_path, p0 = load_freeze()
    if sha256_file(P5B0R_CONFIG_PATH) != P5B0R_CONFIG_SHA256:
        raise PermissionError("preserved P5-B0-R evaluation config SHA-256 mismatch")
    base = read_json(P5B0R_CONFIG_PATH)
    cfg = {
        "schema": "p5b0q-training-only-contract-v1",
        "stage": "P5-B0-Q",
        "status": "P5B0Q_TRAINING_ONLY_QUALIFICATION_NOT_PRODUCTION_AUTHORIZATION",
        "frame_count_per_scan": int(base["frame_count_per_scan"]),
        "roi_count": int(base["roi_count"]),
        "support_frames_inclusive": [int(x) for x in base["support_frames_inclusive"]],
        "support_frame_count": int(base["support_frame_count"]),
        "feature_dimensions": {"band_power": 520, "pretrained_cbramod": 800},
        "source_contract": copy.deepcopy(base["source_contract"]),
    }
    cb = cfg["source_contract"]["cbramod"]
    cb.update({
        "inference_device": "cuda",
        "inference_backend": "torch.cuda",
        "inference_device_count_required": 1,
        "inference_device_name_contains": "A6000",
        "inference_mode": True,
        "eval_mode": True,
        "requires_grad": False,
        "proj_out": "Identity",
        "load_weights_only": True,
        "strict_state_dict": True,
        "autocast": {
            "call": 'torch.autocast("cuda")',
            "device_type": "cuda",
            "dtype": "float16",
            "default_dtype": True,
            "enabled": True,
        },
        "batch_size": 16,
        "python_version": "3.11.5",
        "torch_version": "2.12.1",
        "torch_distribution_version": "2.12.1+computecanada",
        "cuda_runtime": "13.2",
        "numpy_module_version": "2.4.2",
        "numpy_distribution_version": "2.4.2+computecanada",
        "scipy_module_version": "1.17.0",
        "scipy_distribution_version": "1.17.0+computecanada",
        "pandas_module_version": "2.3.3",
        "pandas_distribution_version": "2.3.3+computecanada",
        "mne_version": "1.12.1",
        "expected_loaded_state_sha256": freeze["historical_feature_audit"]["historical_pretrained_encoder_state_sha256"],
    })
    return cfg, freeze, selection, selected_ids


def _code_hashes_at_runtime() -> dict[str, str]:
    names = (
        "p5b1_production_loader.py", "p5b0q_qualification.py", "P5B0Q_CONFIG.json",
        "P5B0R_EVALUATION_CONFIG.json",
    )
    return {name: sha256_file(P5_DIR / name) for name in names}


def _historical_modules() -> tuple[Any, Any, Any]:
    paths = [P5_DIR.parents[1] / "stage_c", P5_DIR.parents[1] / "stage_d", P5_DIR.parents[1], P5_DIR.parents[1] / "icme"]
    for p in reversed(paths):
        text = str(Path(p).resolve())
        if text not in sys.path:
            sys.path.insert(0, text)
    import tokens  # type: ignore
    import extract  # type: ignore
    import extract_frozen  # type: ignore
    expected = {
        "tokens": (Path(WORKTREE / "pilot/stage_d/tokens.py").resolve(), "3bd52c41ce6c3de979179aad68e315f58e7461cf6d2f86e005a0b28861359729"),
        "extract": (Path(WORKTREE / "pilot/extract.py").resolve(), "5ad9002f73870b0774d44ad1bb9aec217327b83c84a48a3738c42b94a458c3a5"),
        "extract_frozen": (Path(WORKTREE / "pilot/icme/extract_frozen.py").resolve(), "f5ffcc58dccf2589c40a62e522a666cd7be69f7ecaf8bbdec0c710e5a25904b0"),
    }
    for name, mod in (("tokens", tokens), ("extract", extract), ("extract_frozen", extract_frozen)):
        path = Path(mod.__file__).resolve()
        if path != expected[name][0] or sha256_file(path) != expected[name][1]:
            raise RuntimeError(f"historical reference module hash/path mismatch: {name}")
    return tokens, extract, extract_frozen


def _hash_arrays(arrays: Mapping[str, np.ndarray]) -> dict[str, str]:
    out = {}
    for key in sorted(arrays):
        arr = np.ascontiguousarray(arrays[key])
        out[key] = hashlib.sha256(arr.tobytes()).hexdigest()
    return out


# ---------------------------------------------------------------------------
# Stage 1: parser + target + budget-local reference (CPU)
# ---------------------------------------------------------------------------
def run_parser_targets_reference() -> dict[str, Any]:
    from p5b1_production_loader import (
        ProductionLoaderError,
        _centered_windows,
        _extract_raw_eeg,
        _frame_indices,
        _raw_from_eeglab,
        _verify_source_checksum,
        band_power_features,
        compute_budget_local_variances,
        decode_verified_target_source,
        resolve_source_paths,
        verify_release_metadata,
    )
    from p5b0r_provenance import verify_training_provenance

    start_wall = time.monotonic()
    start_cpu = time.process_time()
    cfg, freeze, selection, selected_ids = build_training_contract()
    selected_set = set(selected_ids)
    tokens, extract_mod, extract_frozen = _historical_modules()
    meta_sel_path = _safe_private_exists(
        freeze["selection_freeze"]["training_only_release_metadata_relative_path"],
        "selected training-only release metadata",
    )
    meta_sel = read_json(meta_sel_path)
    files_sel = {row["rfilename"]: row for row in meta_sel["siblings"]}
    metadata_sel, verified_files_sel = verify_release_metadata(
        meta_sel_path,
        expected_metadata_sha256=freeze["selection_freeze"]["training_only_release_metadata_sha256"],
        cfg=cfg,
    )
    # ---- (A) Real EEGLAB parser + reference extraction on the 3 selected training scans
    parser_scans: dict[str, Any] = {}
    production_timing: dict[str, dict[str, Any]] = {}
    historical_code_band_power_max_abs = 0.0
    historical_code_band_power_exact = True
    historical_code_waves_max_abs = 0.0
    historical_code_waves_exact = True
    for sid in selected_ids:
        paths = resolve_source_paths(sid, DATA_ROOT, verified_files_sel, cfg, include_target=False)
        eeg_checksums = {}
        for part in ("eeg_set", "eeg_fdt"):
            info = paths[part]
            eeg_checksums[info["virtual_key"]] = _verify_source_checksum(
                info["path"], info["expected_sha256"], part, phase="eeg_source_checksum"
            )
        raw_prod = _raw_from_eeglab(paths["eeg_set"]["path"], paths["eeg_fdt"]["path"])
        prod_extracted = _extract_raw_eeg(raw_prod, sid, cfg)
        # Independent historical reference path from sealed pilot/extract.py + stage_d/tokens.py +
        # icme/extract_frozen.py functions (same raw parse boundary, independent processing code).
        raw_ref = _raw_from_eeglab(paths["eeg_set"]["path"], paths["eeg_fdt"]["path"])
        names = [name.upper().rstrip("'") for name in raw_ref.ch_names]
        channels_locked = [str(x) for x in cfg["source_contract"]["channels"]]
        picks = [i for i, name in enumerate(names) if name in set(channels_locked)]
        ref_channels = [names[i] for i in picks]
        if ref_channels != channels_locked or len(set(ref_channels)) != 26:
            raise RuntimeError("historical reference channel order mismatch")
        import mne
        events, labels = mne.events_from_annotations(raw_ref, verbose="ERROR")
        if "R149" not in labels:
            raise RuntimeError("historical reference missing R149")
        events = events[events[:, 2] == labels["R149"]]
        source_rate = float(raw_ref.info["sfreq"])
        if not np.isclose(source_rate, 250.0, rtol=0, atol=1e-9):
            raise RuntimeError("historical reference source rate mismatch")
        raw_ref_resampled, events_resampled = raw_ref.resample(200, events=events, verbose="ERROR")
        ref_trigger_all = np.asarray(events_resampled[:, 0] - raw_ref_resampled.first_samp, dtype=np.int64)
        ref_eeg = raw_ref_resampled.get_data(picks=picks, units="uV").astype(np.float32)
        ref_frames = _frame_indices(ref_trigger_all, int(ref_eeg.shape[1]), 3200, 420, 2).astype(np.int64)
        ref_triggers = ref_trigger_all[ref_frames]
        if ref_frames.shape != (567,) or np.any(np.diff(ref_frames) != 1) or not np.allclose(np.diff(ref_triggers), 420, atol=2, rtol=0):
            raise RuntimeError("historical reference frame/trigger check failed")
        ref_signal = extract_frozen.preprocess(ref_eeg, "upstream")
        ref_waves = extract_frozen.epochs(ref_signal, ref_triggers, "upstream")
        ref_band_raw = tokens.band_power(ref_waves)
        ref_band = ref_band_raw.transpose(0, 2, 1, 3).reshape(len(ref_band_raw), -1).astype(np.float32)
        prod_band = band_power_features(prod_extracted["waves"])
        if prod_band.dtype != ref_band.dtype or prod_band.shape != ref_band.shape:
            raise RuntimeError("band-power output dtype/shape differs from historical reference")
        band_diff = np.asarray(prod_band, dtype=np.float64) - np.asarray(ref_band, dtype=np.float64)
        band_max_abs = float(np.max(np.abs(band_diff))) if band_diff.size else 0.0
        band_exact = bool(np.array_equal(prod_band, ref_band))
        wave_diff = np.asarray(prod_extracted["waves"], dtype=np.float64) - np.asarray(ref_waves, dtype=np.float64)
        wave_max_abs = float(np.max(np.abs(wave_diff))) if wave_diff.size else 0.0
        wave_exact = bool(np.array_equal(prod_extracted["waves"], ref_waves))
        raw_equal = bool(np.array_equal(prod_extracted["frames"], ref_frames)
                         and np.array_equal(prod_extracted["triggers"], ref_triggers)
                         and prod_extracted["source_trigger_count"] == int(len(ref_trigger_all))
                         and prod_extracted["source_samples"] == int(ref_eeg.shape[1])
                         and prod_extracted["channels"] == ref_channels)
        if not raw_equal:
            raise RuntimeError("production parser/frame/trigger/channel disagreement with historical reference")
        if not (band_exact or band_max_abs <= 2e-5) or not (wave_exact or wave_max_abs <= 2e-5):
            raise RuntimeError("production filter/centering/band-power differs beyond historical tolerance")
        historical_code_band_power_exact = historical_code_band_power_exact and band_exact
        historical_code_band_power_max_abs = max(historical_code_band_power_max_abs, band_max_abs)
        historical_code_waves_exact = historical_code_waves_exact and wave_exact
        historical_code_waves_max_abs = max(historical_code_waves_max_abs, wave_max_abs)
        production_timing[sid] = {
            "frames": np.asarray(prod_extracted["frames"], dtype=np.int64),
            "triggers": np.asarray(prod_extracted["triggers"], dtype=np.int64),
            "source_trigger_count": int(prod_extracted["source_trigger_count"]),
        }
        parser_scans[sid] = {
            "source_object_checksums": eeg_checksums,
            "channels": prod_extracted["channels"],
            "channel_order_sha256": hashlib.sha256(
                json.dumps(prod_extracted["channels"], separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
            "source_sampling_hz": float(prod_extracted["source_rate_hz"]),
            "target_sampling_hz": 200.0,
            "source_trigger_count": int(prod_extracted["source_trigger_count"]),
            "source_samples": int(prod_extracted["source_samples"]),
            "selected_frame_indices": prod_extracted["frames"].tolist()[:2] + prod_extracted["frames"].tolist()[-2:],
            "selected_frame_count": int(len(prod_extracted["frames"])),
            "selected_trigger_first_last": [int(prod_extracted["triggers"][0]), int(prod_extracted["triggers"][-1])],
            "raw_metadata_frames_triggers_channels_equal_historical": raw_equal,
            "waves_exact_equal_historical_reference": wave_exact,
            "waves_max_abs_diff": wave_max_abs,
            "band_power_from_waves_exact_equal_historical_reference": band_exact,
            "band_power_exact_max_abs_diff": band_max_abs,
            "waves_shape": list(prod_extracted["waves"].shape),
            "band_power_shape": list(prod_band.shape),
            "band_power_dtype": str(prod_band.dtype),
            "waves_arrays_sha256": {
                "fresh_waves": hashlib.sha256(np.ascontiguousarray(prod_extracted["waves"]).tobytes()).hexdigest(),
                "historical_reference_waves": hashlib.sha256(np.ascontiguousarray(ref_waves).tobytes()).hexdigest(),
            },
        }
    # ---- (B) Release-direct target parser/QA on all 15 training-role targets only
    meta_all_path = _safe_private_exists(
        freeze["selection_freeze"]["training_only_release_metadata_all15_relative_path"],
        "all-15 training-only release metadata",
    )
    if sha256_file(meta_all_path) != freeze["selection_freeze"]["training_only_release_metadata_all15_sha256"]:
        raise PermissionError("all-15 training-only release metadata SHA-256 mismatch")
    metadata_all, files_all = verify_release_metadata(
        meta_all_path,
        expected_metadata_sha256=freeze["selection_freeze"]["training_only_release_metadata_all15_sha256"],
        cfg=cfg,
    )
    p0 = read_json(P0_MANIFEST_PATH)
    train_ids = sorted(str(x) for x in p0["roles"]["train"])
    if len(train_ids) != 15 or len(set(train_ids)) != 15:
        raise PermissionError("training role target verification requires exact 15 scans")
    target_arrays: dict[str, np.ndarray] = {}
    target_checks: dict[str, Any] = {}
    target_trace: list[str] = []
    target_source_checksums: dict[str, str] = {}
    target_cast_exact_all = True
    target_max_abs_f64_vs_hist = 0.0
    for sid in train_ids:
        if sid in production_timing:
            timing = production_timing[sid]
        else:
            ctx_path = ROOT / ".work/runs/neurobolt-round2/context" / f"{sid}.npz"
            if not ctx_path.is_file() or ctx_path.is_symlink():
                raise PermissionError("historical training context cache missing/symlinked")
            ctx_sha = sha256_file(ctx_path)
            if ctx_sha != p0["caches"][sid]["context_sha256"]:
                raise PermissionError("historical training context cache checksum mismatch")
            with np.load(ctx_path, allow_pickle=False) as z:
                frames_ctx = np.asarray(z["frames"], dtype=np.int64)
                triggers_ctx = np.asarray(z["trigger_samples"], dtype=np.int64)
                qc_ctx = json.loads(str(z["qc"]))
            timing = {"frames": frames_ctx, "triggers": triggers_ctx, "source_trigger_count": int(qc_ctx["triggers"])}
        # Verify production parser timing equals historical context timing for selected 3 too.
        ctx_path = ROOT / ".work/runs/neurobolt-round2/context" / f"{sid}.npz"
        if sha256_file(ctx_path) != p0["caches"][sid]["context_sha256"]:
            raise PermissionError("historical context cache checksum mismatch during target QA")
        with np.load(ctx_path, allow_pickle=False) as z:
            frames_ctx = np.asarray(z["frames"], dtype=np.int64)
            triggers_ctx = np.asarray(z["trigger_samples"], dtype=np.int64)
            historical_bold_float32 = np.asarray(z["bold"])
            qc_ctx = json.loads(str(z["qc"]))
        if not (np.array_equal(timing["frames"], frames_ctx) and np.array_equal(timing["triggers"], triggers_ctx)
                and int(timing["source_trigger_count"]) == int(qc_ctx["triggers"])):
            raise RuntimeError("production timing differs from historical accepted timing")
        selected, checksum, qa, virtual_key = decode_verified_target_source(
            sid, timing, source_root=DATA_ROOT, files=files_all, cfg=cfg,
            trace_callback=lambda event: target_trace.append(str(event)),
        )
        target_source_checksums[virtual_key] = checksum
        cast_equal = bool(np.array_equal(selected.astype(np.float32), historical_bold_float32))
        direct_diff = np.asarray(selected, dtype=np.float64) - np.asarray(historical_bold_float32, dtype=np.float64)
        max_abs_f64 = float(np.max(np.abs(direct_diff))) if direct_diff.size else 0.0
        if not cast_equal:
            raise RuntimeError("production decoded target cast float32 differs from historical accepted target")
        target_cast_exact_all = target_cast_exact_all and cast_equal
        target_max_abs_f64_vs_hist = max(target_max_abs_f64_vs_hist, max_abs_f64)
        target_arrays[sid] = selected
        target_checks[sid] = {
            "source_checksum_sha256": checksum,
            "row_count": qa["row_count"],
            "selected_frames": qa["selected_frames"],
            "roi_count": qa["roi_count"],
            "selected_shape": list(selected.shape),
            "production_float64_cast_float32_bitwise_equal_historical": cast_equal,
            "float64_vs_historical_float32_max_abs_diff": max_abs_f64,
            "dataframe_structure_roi_order_row_alignment_qa": True,
            "production_timing_equals_historical_context_timing": True,
            "historical_context_cache_sha256": p0["caches"][sid]["context_sha256"],
        }
    # Verify target trace order checksum-before-decode for every scan.
    expected_trace_per_scan = ["target_source_read_started", "target_source_checksum_verified", "target_values_decode_started", "target_values_decode_completed"]
    if target_trace != expected_trace_per_scan * len(train_ids):
        raise RuntimeError("target parser trace order unexpectedly differs from checksum-before-decode sequence")
    # ---- (C) Accepted allocations + 192 budget-local reference archive
    base_cfg = read_json(P5B0R_CONFIG_PATH)
    provenance = verify_training_provenance(PRIVATE_ROOT, base_cfg)
    alloc_path = Path(provenance["allocations_path"])
    alloc_doc = read_json(alloc_path)
    allocations = alloc_doc["allocations"]
    support_lo, support_hi = (int(x) for x in cfg["support_frames_inclusive"])
    support = np.arange(support_lo, support_hi + 1, dtype=np.int64)
    expected_grid = {
        f"p5b0-u{u}-d{d:02d}-b{b}-n{n}"
        for u in range(4) for d in range(12) for b in (720, 1440) for n in (3, 9)
    }
    if set(allocations) != expected_grid or len(allocations) != 192:
        raise PermissionError("accepted allocation grid/coverage mismatch")
    helper = compute_budget_local_variances(
        allocations, target_arrays, support_frames_inclusive=[support_lo, support_hi]
    )
    dataset_ids = sorted(expected_grid)
    indep_mean = np.zeros((len(dataset_ids), 64), dtype=np.float64)
    indep_var = np.zeros((len(dataset_ids), 64), dtype=np.float64)
    for idx, ds in enumerate(dataset_ids):
        alloc = allocations[ds]
        if str(alloc.get("dataset_id")) != ds or str(alloc.get("allocation_id")) != ds:
            raise PermissionError("allocation identity mismatch")
        if int(alloc["budget"]) != sum(int(e["length"]) for e in alloc["entries"]):
            raise PermissionError("allocation budget sum mismatch")
        if int(alloc["budget"]) != (720 if "-b720-" in ds else 1440) or int(alloc["n_participants"]) != (3 if ds.endswith("-n3") else 9):
            raise PermissionError("allocation budget/N metadata mismatch")
        pieces = []
        total = 0
        for entry in alloc["entries"]:
            sid = str(entry["scan_id"])
            if sid not in selected_set and sid not in train_ids:
                raise PermissionError("allocation references non-training scan")
            if str(entry["participant"]) != sid.split("-", 1)[0]:
                raise PermissionError("allocation participant identity mismatch")
            start, end = int(entry["segment_start"]), int(entry["segment_end"])
            length = int(entry["length"])
            if not (0 <= start < end <= len(support) and end - start == length):
                raise PermissionError("allocation segment bounds mismatch")
            target = np.asarray(target_arrays[sid], dtype=np.float64)
            if target.shape != (567, 64) or not np.isfinite(target).all():
                raise PermissionError("verified training target shape/finiteness mismatch")
            rows = support[start:end]
            pieces.append(target[rows])
            total += length
        if total != int(alloc["budget"]):
            raise PermissionError("allocation total length mismatch")
        joined = np.concatenate(pieces, axis=0)
        if joined.shape[0] != int(alloc["budget"]) or joined.shape[1] != 64:
            raise PermissionError("budget-local concatenated fit segment shape mismatch")
        m = np.sum(joined, axis=0, dtype=np.float64) / float(joined.shape[0])
        v = np.sum((joined - m) ** 2, axis=0, dtype=np.float64) / float(joined.shape[0])
        if not (np.isfinite(m).all() and np.isfinite(v).all()) or np.any(v <= TOLERANCES["reference"]["variance_floor"]):
            raise PermissionError("independent budget-local reference value invalid")
        indep_mean[idx] = m
        indep_var[idx] = v
        helper_m = np.asarray(helper[ds]["mean"], dtype=np.float64)
        helper_v = np.asarray(helper[ds]["variance"], dtype=np.float64)
        if helper_m.shape != (64,) or helper_v.shape != (64,):
            raise PermissionError("helper budget-local reference shape mismatch")
        denom_m = np.maximum(np.abs(indep_mean[idx]), 1e-12)
        denom_v = np.maximum(np.abs(indep_var[idx]), 1e-12)
        if float(np.max(np.abs(helper_m - indep_mean[idx]))) > TOLERANCES["reference"]["max_abs"] or float(np.max(np.abs(helper_m - indep_mean[idx]) / denom_m)) > TOLERANCES["reference"]["max_rel"]:
            raise PermissionError("helper budget-local mean differs beyond tolerance")
        if float(np.max(np.abs(helper_v - indep_var[idx]))) > TOLERANCES["reference"]["max_abs"] or float(np.max(np.abs(helper_v - indep_var[idx]) / denom_v)) > TOLERANCES["reference"]["max_rel"]:
            raise PermissionError("helper budget-local variance differs beyond tolerance")
    max_ref_abs = 0.0
    max_ref_rel = 0.0
    for idx, ds in enumerate(dataset_ids):
        hm = np.asarray(helper[ds]["mean"], dtype=np.float64)
        hv = np.asarray(helper[ds]["variance"], dtype=np.float64)
        max_ref_abs = max(max_ref_abs, float(np.max(np.abs(hm - indep_mean[idx]))), float(np.max(np.abs(hv - indep_var[idx]))))
        max_ref_rel = max(
            max_ref_rel,
            float(np.max(np.abs(hm - indep_mean[idx]) / np.maximum(np.abs(indep_mean[idx]), 1e-12))),
            float(np.max(np.abs(hv - indep_var[idx]) / np.maximum(np.abs(indep_var[idx]), 1e-12))),
        )
    archive_path = P5B0Q_PRIVATE / "budget_local_reference_archive_private.npz"
    archive_sha, archive_bytes = write_private_npz(
        archive_path,
        {
            "dataset_ids": np.asarray(dataset_ids),
            "mean": indep_mean,
            "variance": indep_var,
        },
    )
    metadata_path = P5B0Q_PRIVATE / "budget_local_reference_archive_private.json"
    metadata_payload = {
        "schema": "p5b0q-budget-local-reference-archive-v1",
        "stage": "P5-B0-Q",
        "status": "FROZEN_TRAINING_ONLY_AUXILIARY_REFERENCE",
        "archive_relative_path": archive_path.name,
        "archive_sha256": archive_sha,
        "archive_bytes": archive_bytes,
        "source_allocations_sha256": provenance["allocations_sha256"],
        "source_p0_role_manifest_sha256": P0_ROLE_MANIFEST_SHA256,
        "source_training_target_checksums_sha256": canonical_json_sha256(target_source_checksums),
        "support_frames_inclusive": [support_lo, support_hi],
        "allocation_count": 192,
        "roi_count": 64,
        "dtype": "float64",
        "dataset_ids_sha256": hashlib.sha256(
            json.dumps(dataset_ids, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "formula": "population mean and variance (ddof=0) over concatenated allocated fit-segment training target rows from support[segment_start:segment_end] in accepted allocation entry order; sum(length)==allocation.budget",
        "uses": ["secondary_budget_local_nmse_only"],
        "forbidden_uses": ["fitting", "model_selection", "primary_common_reference_endpoint"],
        "training_role_only": True,
        "prediction_token_created": False,
        "locked_test_access": False,
        "development_access": False,
        "scientific_scoring": False,
    }
    write_private_json(metadata_path, metadata_payload, mode=0o400)
    metadata_sha = sha256_file(metadata_path)
    # Verify persisted archive via shared production verifier helper.
    from p5b1_production_loader import verify_budget_local_reference_archive
    reloaded = verify_budget_local_reference_archive(
        archive_path,
        expected_archive_sha256=archive_sha,
        expected_archive_bytes=archive_bytes,
        metadata_path=metadata_path,
        expected_metadata_sha256=metadata_sha,
        allocations_document=alloc_doc,
        expected_allocations_sha256=provenance["allocations_sha256"],
        support_frames_inclusive=[support_lo, support_hi],
        expected_allocation_count=192,
    )
    for ds in dataset_ids:
        if not np.array_equal(reloaded[ds]["mean"], indep_mean[dataset_ids.index(ds)]) or not np.array_equal(reloaded[ds]["variance"], indep_var[dataset_ids.index(ds)]):
            raise RuntimeError("persisted archive reload differs from independent arrays")
    parser_receipt = {
        "schema": "p5b0q-real-parser-reference-receipt-private-v1",
        "stage": "P5-B0-Q",
        "status": "REAL_TRAINING_ONLY_PARSER_AND_REFERENCE_PASS",
        "training_only": True,
        "locked_test_access": False,
        "development_access": False,
        "selected_scan_count": 3,
        "selected_scan_index_hashes": [hashlib.sha256(s.encode()).hexdigest()[:12] for s in selected_ids],
        "release_metadata_sha256": freeze["selection_freeze"]["training_only_release_metadata_sha256"],
        "role_manifest_sha256": P0_ROLE_MANIFEST_SHA256,
        "historical_code_paths": ["pilot/extract.py", "pilot/icme/extract_frozen.py", "pilot/stage_d/tokens.py"],
        "historical_code_band_power_exact_equal_all": historical_code_band_power_exact,
        "historical_code_band_power_max_abs_diff": historical_code_band_power_max_abs,
        "historical_code_waves_exact_equal_all": historical_code_waves_exact,
        "historical_code_waves_max_abs_diff": historical_code_waves_max_abs,
        "selected_scan_details": parser_scans,
        "target_parser": {
            "training_scan_count": 15,
            "trace_order_checksum_before_decode_all": True,
            "production_float64_cast_float32_bitwise_equal_historical_all": target_cast_exact_all,
            "float64_vs_historical_float32_max_abs_diff": target_max_abs_f64_vs_hist,
            "prediction_freeze_token_created": False,
            "per_scan": target_checks,
        },
        "budget_local_reference": {
            "allocation_count": 192,
            "roi_dimension": 64,
            "dataset_ids_exact_accepted_keys_sorted": True,
            "allocation_correspondence_verified": True,
            "allocation_budget_and_bounds_verified": True,
            "allocation_entry_order_preserved": True,
            "helper_vs_independent_max_abs_diff": max_ref_abs,
            "helper_vs_independent_max_rel_diff": max_ref_rel,
            "within_tolerance": max_ref_abs <= TOLERANCES["reference"]["max_abs"] and max_ref_rel <= TOLERANCES["reference"]["max_rel"],
            "means_finite": True,
            "variances_finite": True,
            "variance_floor": TOLERANCES["reference"]["variance_floor"],
            "archive_relative_path": archive_path.name,
            "archive_sha256": archive_sha,
            "archive_bytes": archive_bytes,
            "metadata_relative_path": metadata_path.name,
            "metadata_sha256": metadata_sha,
            "metadata_bytes": int(metadata_path.stat().st_size),
            "source_allocations_sha256": provenance["allocations_sha256"],
            "source_training_target_checksums_sha256": target_source_checksums,
            "used_for_fitting_or_selection_or_primary_endpoint": False,
        },
        "resource": {
            "wall_seconds": time.monotonic() - start_wall,
            "cpu_seconds": time.process_time() - start_cpu,
        },
        "runtime_code_hashes": _code_hashes_at_runtime(),
    }
    write_private_json(P5B0Q_PRIVATE / "parser_targets_reference_receipt_private.json", parser_receipt, mode=0o600)
    return parser_receipt


# ---------------------------------------------------------------------------
# Stage 2: GPU historical CUDA-autocast extraction (scheduler isolated A6000)
# ---------------------------------------------------------------------------
def run_gpu_extract() -> dict[str, Any]:
    import importlib.metadata as importlib_metadata
    import torch

    from p5b1_production_loader import (
        _extract_raw_eeg,
        _raw_from_eeglab,
        _verify_source_checksum,
        band_power_features,
        encode_cbramod_features_historical_cuda,
        load_official_cbramod,
        resolve_source_paths,
        verify_release_metadata,
    )

    start_wall = time.monotonic()
    start_cpu = time.process_time()
    cfg, freeze, selection, selected_ids = build_training_contract()
    freeze_sha = sha256_file(P5B0Q_CONFIG_PATH)
    if str(os.environ.get("SLURM_JOB_ID", "")) == "":
        raise PermissionError("GPU extraction must run inside a scheduler-compliant isolated Slurm job")
    metadata_sel_path = _safe_private_exists(
        freeze["selection_freeze"]["training_only_release_metadata_relative_path"],
        "selected training-only release metadata",
    )
    metadata, files = verify_release_metadata(
        metadata_sel_path,
        expected_metadata_sha256=freeze["selection_freeze"]["training_only_release_metadata_sha256"],
        cfg=cfg,
    )
    model, cb_prov = load_official_cbramod(CBRA_MOD_ROOT, CBRA_MOD_CHECKPOINT, cfg)
    state_before = cb_prov["loaded_state_sha256"]
    frames_map: dict[str, np.ndarray] = {}
    triggers_map: dict[str, np.ndarray] = {}
    source_counts: dict[str, int] = {}
    bp_map: dict[str, np.ndarray] = {}
    cb_map: dict[str, np.ndarray] = {}
    scan_receipts: dict[str, Any] = {}
    for sid in selected_ids:
        paths = resolve_source_paths(sid, DATA_ROOT, files, cfg, include_target=False)
        eeg_checksums = {}
        for part in ("eeg_set", "eeg_fdt"):
            info = paths[part]
            eeg_checksums[info["virtual_key"]] = _verify_source_checksum(
                info["path"], info["expected_sha256"], part, phase="eeg_source_checksum"
            )
        raw = _raw_from_eeglab(paths["eeg_set"]["path"], paths["eeg_fdt"]["path"])
        extracted = _extract_raw_eeg(raw, sid, cfg)
        bp = band_power_features(extracted["waves"])
        if bp.shape != (567, 520) or not np.isfinite(bp).all():
            raise RuntimeError("fresh band-power shape/finiteness invalid")
        bp32 = np.asarray(bp, dtype=np.float32)
        cb = encode_cbramod_features_historical_cuda(extracted["waves"], model, batch_size=16)
        if cb.shape != (567, 800) or cb.dtype != np.float32 or not np.isfinite(cb).all():
            raise RuntimeError("fresh CBraMod shape/dtype/finiteness invalid")
        frames_map[sid] = np.asarray(extracted["frames"], dtype=np.int64)
        triggers_map[sid] = np.asarray(extracted["triggers"], dtype=np.int64)
        source_counts[sid] = int(extracted["source_trigger_count"])
        bp_map[sid] = bp32
        cb_map[sid] = cb
        scan_receipts[sid] = {
            "source_object_checksums": eeg_checksums,
            "channels": extracted["channels"],
            "source_trigger_count": int(extracted["source_trigger_count"]),
            "source_samples": int(extracted["source_samples"]),
            "source_rate_hz": float(extracted["source_rate_hz"]),
            "frames_sha256": hashlib.sha256(np.ascontiguousarray(extracted["frames"]).tobytes()).hexdigest(),
            "triggers_sha256": hashlib.sha256(np.ascontiguousarray(extracted["triggers"]).tobytes()).hexdigest(),
            "band_power_shape": list(bp32.shape),
            "band_power_dtype": str(bp32.dtype),
            "pretrained_cbramod_shape": list(cb.shape),
            "pretrained_cbramod_dtype": str(cb.dtype),
            "features_sha256": _hash_arrays({"band_power": bp32, "pretrained_cbramod": cb}),
        }
    # Post-extraction state fingerprint must equal initial loaded state.
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    state_after = digest.hexdigest()
    if state_after != state_before:
        raise RuntimeError("CBraMod encoder state changed during extraction")
    arrays: dict[str, np.ndarray] = {}
    for sid in selected_ids:
        arrays[f"frames|{sid}"] = frames_map[sid]
        arrays[f"triggers|{sid}"] = triggers_map[sid]
        arrays[f"source_trigger_count|{sid}"] = np.asarray(source_counts[sid], dtype=np.int64)
        arrays[f"band_power|{sid}"] = bp_map[sid]
        arrays[f"pretrained_cbramod|{sid}"] = cb_map[sid]
    arrays["scan_ids"] = np.asarray(selected_ids)
    fresh_path = P5B0Q_PRIVATE / "fresh_features_private.npz"
    fresh_sha, fresh_bytes = write_private_npz(fresh_path, arrays)
    runtime = {
        "slurm_job_id": str(os.environ.get("SLURM_JOB_ID")),
        "slurm_submit_dir": str(os.environ.get("SLURM_SUBMIT_DIR", "")),
        "python_version": sys.version.split()[0],
        "torch_module_version": str(torch.__version__),
        "torch_distribution_version": importlib_metadata.version("torch"),
        "torch_cuda_version": str(torch.version.cuda),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "cuda_device_name": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None,
        "torch_get_autocast_dtype_cuda": str(torch.get_autocast_dtype("cuda")) if hasattr(torch, "get_autocast_dtype") else None,
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "numpy_module_version": str(np.__version__),
        "numpy_distribution_version": importlib_metadata.version("numpy"),
        "scipy_module_version": str(__import__("scipy").__version__),
        "scipy_distribution_version": importlib_metadata.version("scipy"),
        "pandas_module_version": str(__import__("pandas").__version__),
        "pandas_distribution_version": importlib_metadata.version("pandas"),
        "mne_version": str(__import__("mne").__version__),
    }
    receipt = {
        "schema": "p5b0q-gpu-extraction-receipt-private-v1",
        "stage": "P5-B0-Q",
        "status": "FRESH_TRAINING_ONLY_GPU_AUTOCAST_EXTRACTION_COMPLETE",
        "training_only": True,
        "locked_test_access": False,
        "development_access": False,
        "target_source_opened": False,
        "target_values_decoded": False,
        "scientific_scoring": False,
        "freeze_config_sha256": freeze_sha,
        "selection_private_sha256": freeze["selection_freeze"]["private_selection_sha256"],
        "training_only_release_metadata_sha256": freeze["selection_freeze"]["training_only_release_metadata_sha256"],
        "role_manifest_sha256": P0_ROLE_MANIFEST_SHA256,
        "selected_scan_count": 3,
        "selected_scan_index_hashes": [hashlib.sha256(s.encode()).hexdigest()[:12] for s in selected_ids],
        "runtime": runtime,
        "cbramod_provenance": cb_prov,
        "cbramod_state_sha256_before": state_before,
        "cbramod_state_sha256_after": state_after,
        "fresh_features_relative_path": fresh_path.name,
        "fresh_features_sha256": fresh_sha,
        "fresh_features_bytes": fresh_bytes,
        "per_scan": scan_receipts,
        "resource": {
            "wall_seconds": time.monotonic() - start_wall,
            "cpu_seconds": time.process_time() - start_cpu,
            "torch_cuda_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
            "requested_gpu_count": 1,
            "requested_gpu_hours_upper_bound": 0.1667,
            "allocated_gpu_hours_cap": 0.25,
            "requested_cpu_cores": 1,
            "requested_walltime_max_seconds": 600,
        },
        "runtime_code_hashes": _code_hashes_at_runtime(),
    }
    write_private_json(P5B0Q_PRIVATE / "gpu_extraction_receipt_private.json", receipt, mode=0o600)
    return receipt


# ---------------------------------------------------------------------------
# Shared historical cache loaders / feature parity (CPU)
# ---------------------------------------------------------------------------
def _load_fresh_features(freeze: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    receipt_path = P5B0Q_PRIVATE / "gpu_extraction_receipt_private.json"
    receipt = read_json(receipt_path)
    if receipt.get("schema") != "p5b0q-gpu-extraction-receipt-private-v1" or receipt.get("status") != "FRESH_TRAINING_ONLY_GPU_AUTOCAST_EXTRACTION_COMPLETE":
        raise PermissionError("unexpected fresh GPU extraction receipt schema/status")
    if receipt.get("training_only") is not True or receipt.get("locked_test_access") is not False or receipt.get("development_access") is not False:
        raise PermissionError("fresh extraction receipt is not training-only")
    if receipt.get("freeze_config_sha256") != sha256_file(P5B0Q_CONFIG_PATH):
        raise PermissionError("fresh extraction receipt freeze config hash mismatch")
    if receipt.get("selection_private_sha256") != freeze["selection_freeze"]["private_selection_sha256"]:
        raise PermissionError("fresh extraction selection binding mismatch")
    if receipt.get("training_only_release_metadata_sha256") != freeze["selection_freeze"]["training_only_release_metadata_sha256"]:
        raise PermissionError("fresh extraction metadata binding mismatch")
    fresh_path = P5B0Q_PRIVATE / receipt["fresh_features_relative_path"]
    if not fresh_path.is_file() or fresh_path.is_symlink():
        raise PermissionError("fresh features archive missing/symlinked")
    if sha256_file(fresh_path) != receipt["fresh_features_sha256"] or fresh_path.stat().st_size != int(receipt["fresh_features_bytes"]):
        raise PermissionError("fresh features archive hash/size mismatch")
    with np.load(fresh_path, allow_pickle=False) as z:
        data = {k: np.asarray(z[k]) for k in z.files}
    if [str(x) for x in data["scan_ids"].tolist()] != [str(x) for x in receipt["per_scan"].keys()]:
        # preserve sorted selection order; receipt keys follow selected_ids order but JSON sort rewrites keys.
        if sorted(str(x) for x in data["scan_ids"].tolist()) != sorted(str(x) for x in receipt["per_scan"].keys()):
            raise PermissionError("fresh features scan coverage mismatch")
    return data, receipt, {}


def _verify_context_cache(sid: str, p0: dict[str, Any]) -> tuple[Path, str]:
    ctx_path = ROOT / ".work/runs/neurobolt-round2/context" / f"{sid}.npz"
    if not ctx_path.is_file() or ctx_path.is_symlink():
        raise PermissionError("historical training context cache missing/symlinked")
    ctx_sha = sha256_file(ctx_path)
    if ctx_sha != p0["caches"][sid]["context_sha256"]:
        raise PermissionError("historical context checksum differs from sealed P0 manifest")
    return ctx_path, ctx_sha


def _load_historical_band_power(sid: str, p0: dict[str, Any], freeze: dict[str, Any]) -> np.ndarray:
    sd_path = HIST_STAGE_D_MANIFEST_PATH
    if sha256_file(sd_path) != freeze["historical_feature_audit"]["historical_band_power_manifest"]["sha256"]:
        raise PermissionError("historical Stage-D manifest hash mismatch")
    sd = read_json(sd_path)
    entry = sd["runs"][sid]
    ctx_path, ctx_sha = _verify_context_cache(sid, p0)
    if entry.get("source") != ctx_sha:
        raise PermissionError("historical Stage-D source context provenance mismatch")
    pooled = ROOT / ".work/runs/stage-d-v1/upstream" / f"{sid}-pooled.npz"
    if not pooled.is_file() or pooled.is_symlink() or sha256_file(pooled) != entry["pooled"]:
        raise PermissionError("historical Stage-D pooled feature hash mismatch")
    with np.load(pooled, allow_pickle=False) as z:
        spectral = np.asarray(z["spectral"])
        frames = np.asarray(z["frames"])
        triggers = np.asarray(z["trigger_samples"])
    with np.load(ctx_path, allow_pickle=False) as z:
        if not (np.array_equal(frames, z["frames"]) and np.array_equal(triggers, z["trigger_samples"])):
            raise PermissionError("historical band-power frame/trigger alignment mismatch")
    if spectral.shape != (567, 26, 4, 5) or spectral.dtype != np.float32 or not np.isfinite(spectral).all():
        raise PermissionError("historical band-power raw shape/dtype/finiteness invalid")
    flat = spectral.transpose(0, 2, 1, 3).reshape(567, 520)
    return np.ascontiguousarray(flat, dtype=np.float32)


def _load_historical_cbramod(sid: str, p0: dict[str, Any], freeze: dict[str, Any]) -> np.ndarray:
    fv_path = P0_FEATURE_VERIFICATION_PATH
    if sha256_file(fv_path) != freeze["historical_feature_audit"]["p0_feature_verification_sha256"]:
        raise PermissionError("P0 feature-verification manifest hash mismatch")
    fv = read_json(fv_path)
    retry_path = P0_RETRY_MANIFEST_PATH
    if sha256_file(retry_path) != freeze["historical_feature_audit"]["p0_retry_manifest_sha256"]:
        raise PermissionError("P0 CBraMod retry manifest hash mismatch")
    retry = read_json(retry_path)
    pre_path = HIST_PRETRAINED_MANIFEST_PATH
    if sha256_file(pre_path) != freeze["historical_feature_audit"]["historical_upstream_manifest_sha256"]:
        raise PermissionError("historical CBraMod upstream manifest hash mismatch")
    pre = read_json(pre_path)
    p0_fs = str((WORKTREE / "pilot/p0").resolve())
    if p0_fs not in sys.path:
        sys.path.insert(0, p0_fs)
    from feature_registry import resolve_cbramod_feature
    path, entry = resolve_cbramod_feature(
        sid, "frozen_cbramod_ridge", pre["runs"], {}, {}, fv["new_records"],
        ROOT / ".work/runs/unebolt-pilot/cbramod-upstream",
        ROOT / ".work/runs/cbramod-pilot",
        ROOT / ".work/runs/primary-cohort-p0/cbramod-missing-retry1",
    )
    ctx_path, ctx_sha = _verify_context_cache(sid, p0)
    if entry.get("source_context_sha256") != ctx_sha:
        raise PermissionError("historical CBraMod source context provenance mismatch")
    if not path.is_file() or path.is_symlink() or sha256_file(path) != entry["sha256"]:
        raise PermissionError("historical CBraMod feature hash mismatch")
    with np.load(path, allow_pickle=False) as z:
        features = np.asarray(z["features"])
        frames = np.asarray(z["frames"])
        triggers = np.asarray(z["triggers"])
    with np.load(ctx_path, allow_pickle=False) as z:
        if not (np.array_equal(frames, z["frames"]) and np.array_equal(triggers, z["trigger_samples"])):
            raise PermissionError("historical CBraMod frame/trigger alignment mismatch")
    if features.shape != (567, 800) or features.dtype != np.float32 or not np.isfinite(features).all():
        raise PermissionError("historical CBraMod shape/dtype/finiteness invalid")
    return np.ascontiguousarray(features, dtype=np.float32)


def _parity_metrics(fresh: np.ndarray, historical: np.ndarray, sd: np.ndarray, *, atol: float, rtol: float, max_abs_tol: float, rel_rmse_tol: float, cosine_min: float, std_rmse_tol: float) -> tuple[dict[str, Any], dict[str, Any]]:
    f = np.asarray(fresh, dtype=np.float64)
    h = np.asarray(historical, dtype=np.float64)
    if f.shape != h.shape or sd.shape != (f.shape[1],):
        raise RuntimeError("parity shape mismatch")
    diff = f - h
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    mean_abs = float(np.mean(np.abs(diff))) if diff.size else 0.0
    rmse = float(np.sqrt(np.mean(diff ** 2))) if diff.size else 0.0
    norm_h = float(np.linalg.norm(h))
    norm_d = float(np.linalg.norm(diff))
    rel_rmse = float(norm_d / max(norm_h, 1e-12))
    dot = float(np.sum(f * h))
    cos = float(dot / max(float(np.linalg.norm(f) * np.linalg.norm(h)), 1e-12))
    std_diff = diff / sd[None, :]
    std_max = float(np.max(np.abs(std_diff))) if std_diff.size else 0.0
    std_mean = float(np.mean(np.abs(std_diff))) if std_diff.size else 0.0
    std_rmse = float(np.sqrt(np.mean(std_diff ** 2))) if std_diff.size else 0.0
    elementwise_pass = bool(np.allclose(f, h, atol=atol, rtol=rtol))
    failures = []
    if not elementwise_pass:
        failures.append("elementwise_allclose")
    if max_abs > max_abs_tol:
        failures.append("max_abs_diff")
    if rel_rmse > rel_rmse_tol:
        failures.append("relative_rmse")
    if cos < cosine_min:
        failures.append("cosine")
    if std_rmse > std_rmse_tol:
        failures.append("standardized_rmse")
    # Per-dimension discrepancies.
    dim_max = np.max(np.abs(diff), axis=0)
    dim_mean = np.mean(np.abs(diff), axis=0)
    dim_rmse = np.sqrt(np.mean(diff ** 2, axis=0))
    dim_rel = np.linalg.norm(diff, axis=0) / np.maximum(np.linalg.norm(h, axis=0), 1e-12)
    dim_dot = np.sum(f * h, axis=0)
    dim_cos = dim_dot / np.maximum(np.linalg.norm(f, axis=0) * np.linalg.norm(h, axis=0), 1e-12)
    dim_std_rmse = np.sqrt(np.mean(std_diff ** 2, axis=0))
    dim_within = np.all(np.abs(diff) <= atol + rtol * np.abs(h), axis=0)
    if not dim_within.all():
        failures.append("per_dimension_elementwise")
    if not (np.isfinite(dim_max).all() and np.isfinite(dim_rmse).all() and np.isfinite(dim_rel).all()):
        failures.append("per_dimension_nonfinite")
    summary = {
        "shape": list(f.shape),
        "dtype_fresh": str(np.asarray(fresh).dtype),
        "dtype_historical": str(np.asarray(historical).dtype),
        "finite_fresh": bool(np.isfinite(fresh).all()),
        "finite_historical": bool(np.isfinite(historical).all()),
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "rmse": rmse,
        "relative_rmse": rel_rmse,
        "cosine": cos,
        "standardized_max_abs_diff": std_max,
        "standardized_mean_abs_diff": std_mean,
        "standardized_rmse": std_rmse,
        "dimension_count": int(f.shape[1]),
        "per_dimension_all_elementwise_pass": bool(dim_within.all()),
        "tolerance_pass": len(failures) == 0,
        "tolerance_failures": failures,
    }
    per_dim = {
        "max_abs_diff": [float(x) for x in dim_max],
        "mean_abs_diff": [float(x) for x in dim_mean],
        "rmse": [float(x) for x in dim_rmse],
        "relative_rmse": [float(x) for x in dim_rel],
        "cosine": [float(x) for x in dim_cos],
        "standardized_rmse": [float(x) for x in dim_std_rmse],
        "elementwise_pass": [bool(x) for x in dim_within],
    }
    return summary, per_dim


def run_feature_parity() -> dict[str, Any]:
    start_wall = time.monotonic()
    start_cpu = time.process_time()
    cfg, freeze, selection, selected_ids = build_training_contract()
    fresh_data, fresh_receipt, _ = _load_fresh_features(freeze)
    p0 = read_json(P0_MANIFEST_PATH)
    train_ids = sorted(str(x) for x in p0["roles"]["train"])
    if len(train_ids) != 15:
        raise PermissionError("training role count mismatch for standardization")
    # Training-role per-dimension standardization from accepted historical caches,
    # all 15 scans x 501 support frames (ddof=0).  No dev/test data accessed.
    support_slice = slice(int(cfg["support_frames_inclusive"][0]), int(cfg["support_frames_inclusive"][1]) + 1)
    std_stats = {}
    for fam in ("band_power", "pretrained_cbramod"):
        n_rows = 0
        s1 = None
        s2 = None
        for sid in train_ids:
            if fam == "band_power":
                arr = _load_historical_band_power(sid, p0, freeze)[support_slice]
            else:
                arr = _load_historical_cbramod(sid, p0, freeze)[support_slice]
            x = np.asarray(arr, dtype=np.float64)
            if s1 is None:
                s1 = np.zeros(x.shape[1], dtype=np.float64)
                s2 = np.zeros(x.shape[1], dtype=np.float64)
            s1 += x.sum(axis=0)
            s2 += np.sum(x * x, axis=0)
            n_rows += x.shape[0]
        if n_rows != 15 * 501:
            raise RuntimeError("unexpected standardization row count")
        mean = s1 / float(n_rows)
        var = s2 / float(n_rows) - mean * mean
        sd = np.sqrt(np.maximum(var, 0.0))
        if np.any(~np.isfinite(mean)) or np.any(~np.isfinite(sd)) or np.any(sd <= 1e-12):
            raise RuntimeError(f"invalid training-role standardization statistics for {fam}")
        std_stats[fam] = {"rows": int(n_rows), "mean": mean, "sd": sd}
    # Load selected historical features once (verified against sealed caches).
    selected_historical = {
        "band_power": {sid: _load_historical_band_power(sid, p0, freeze) for sid in selected_ids},
        "pretrained_cbramod": {sid: _load_historical_cbramod(sid, p0, freeze) for sid in selected_ids},
    }
    features_private: dict[str, Any] = {}
    per_dim_public: dict[str, Any] = {}
    all_pass = True
    failures_all: list[str] = []
    for fam in ("band_power", "pretrained_cbramod"):
        key = f"{fam}|"
        # concatenate fresh/historical across 3 scans in selected order for aggregate metrics
        fresh_parts = []
        hist_parts = []
        per_scan_metrics = {}
        for sid in selected_ids:
            fresh_arr = np.asarray(fresh_data[f"{key}{sid}"])
            hist_arr = selected_historical[fam][sid]
            expected_shape = (567, 520 if fam == "band_power" else 800)
            if fresh_arr.shape != expected_shape or hist_arr.shape != expected_shape:
                raise RuntimeError(f"feature shape mismatch for {fam}")
            if fresh_arr.dtype != np.float32 or hist_arr.dtype != np.float32:
                raise RuntimeError(f"feature dtype mismatch for {fam}")
            if not (np.isfinite(fresh_arr).all() and np.isfinite(hist_arr).all()):
                raise RuntimeError(f"nonfinite feature values for {fam}")
            fresh_parts.append(fresh_arr)
            hist_parts.append(hist_arr)
            scan_metrics = {}
            for frame_name, sl in (("all_frames", slice(0, 567)), ("support_frames", support_slice)):
                tol = TOLERANCES["feature"][fam]
                summary, _ = _parity_metrics(
                    fresh_arr[sl], hist_arr[sl], std_stats[fam]["sd"],
                    atol=tol["atol"], rtol=tol["rtol"], max_abs_tol=tol["max_abs"],
                    rel_rmse_tol=tol["relative_rmse"], cosine_min=tol["cosine_min"],
                    std_rmse_tol=tol["standardized_rmse"],
                )
                scan_metrics[frame_name] = summary
                if not summary["tolerance_pass"]:
                    all_pass = False
                    failures_all.append(f"{fam}:{sid[:0]}{frame_name}:{','.join(summary['tolerance_failures'])}")
            per_scan_metrics[sid] = scan_metrics
        fresh_cat = np.concatenate(fresh_parts, axis=0)
        hist_cat = np.concatenate(hist_parts, axis=0)
        family_metrics = {}
        family_per_dim = {}
        # all-frames aggregate (3 * 567 rows)
        tol = TOLERANCES["feature"][fam]
        summary_all, dim_all = _parity_metrics(
            fresh_cat, hist_cat, std_stats[fam]["sd"],
            atol=tol["atol"], rtol=tol["rtol"], max_abs_tol=tol["max_abs"],
            rel_rmse_tol=tol["relative_rmse"], cosine_min=tol["cosine_min"],
            std_rmse_tol=tol["standardized_rmse"],
        )
        family_metrics["all_frames"] = summary_all
        family_per_dim["all_frames"] = dim_all
        if not summary_all["tolerance_pass"]:
            all_pass = False
            failures_all.extend([f"{fam}:all_frames:{x}" for x in summary_all["tolerance_failures"]])
        # support aggregate (3 * 501 rows)
        fresh_sup = np.concatenate([arr[support_slice] for arr in fresh_parts], axis=0)
        hist_sup = np.concatenate([arr[support_slice] for arr in hist_parts], axis=0)
        summary_sup, dim_sup = _parity_metrics(
            fresh_sup, hist_sup, std_stats[fam]["sd"],
            atol=tol["atol"], rtol=tol["rtol"], max_abs_tol=tol["max_abs"],
            rel_rmse_tol=tol["relative_rmse"], cosine_min=tol["cosine_min"],
            std_rmse_tol=tol["standardized_rmse"],
        )
        family_metrics["support_frames"] = summary_sup
        family_per_dim["support_frames"] = dim_sup
        if not summary_sup["tolerance_pass"]:
            all_pass = False
            failures_all.extend([f"{fam}:support_frames:{x}" for x in summary_sup["tolerance_failures"]])
        features_private[fam] = {
            "per_scan": per_scan_metrics,
            "aggregate": family_metrics,
            "standardization_rows": int(std_stats[fam]["rows"]),
            "standardization_mean_sha256": hashlib.sha256(np.ascontiguousarray(std_stats[fam]["mean"]).tobytes()).hexdigest(),
            "standardization_sd_sha256": hashlib.sha256(np.ascontiguousarray(std_stats[fam]["sd"]).tobytes()).hexdigest(),
            "historical_feature_sha256_per_selected_scan": {
                sid: hashlib.sha256(np.ascontiguousarray(selected_historical[fam][sid]).tobytes()).hexdigest()
                for sid in selected_ids
            },
            "fresh_feature_sha256_per_selected_scan": {
                sid: hashlib.sha256(np.ascontiguousarray(fresh_data[f"{fam}|{sid}"]).tobytes()).hexdigest()
                for sid in selected_ids
            },
        }
        # Per-dimension public-safe aggregate summary (no scan IDs).
        dim_public = {}
        for frame_name in ("all_frames", "support_frames"):
            dims = family_per_dim[frame_name]
            worst_max_idx = int(np.argmax(dims["max_abs_diff"]))
            worst_rmse_idx = int(np.argmax(dims["rmse"]))
            worst_rel_idx = int(np.argmax(dims["relative_rmse"]))
            worst_cos_idx = int(np.argmin(dims["cosine"]))
            dim_public[frame_name] = {
                "dimension_count": len(dims["max_abs_diff"]),
                "all_dimensions_elementwise_within_tolerance": bool(all(dims["elementwise_pass"])),
                "dimension_with_largest_max_abs_diff": worst_max_idx,
                "dimension_with_largest_rmse": worst_rmse_idx,
                "dimension_with_largest_relative_rmse": worst_rel_idx,
                "dimension_with_smallest_cosine": worst_cos_idx,
                "worst_max_abs_diff": float(dims["max_abs_diff"][worst_max_idx]),
                "worst_rmse": float(dims["rmse"][worst_rmse_idx]),
                "worst_relative_rmse": float(dims["relative_rmse"][worst_rel_idx]),
                "minimum_cosine": float(dims["cosine"][worst_cos_idx]),
                "per_dimension": {
                    "index": list(range(len(dims["max_abs_diff"]))),
                    "max_abs_diff": dims["max_abs_diff"],
                    "mean_abs_diff": dims["mean_abs_diff"],
                    "rmse": dims["rmse"],
                    "relative_rmse": dims["relative_rmse"],
                    "cosine": dims["cosine"],
                    "standardized_rmse": dims["standardized_rmse"],
                    "elementwise_pass": dims["elementwise_pass"],
                },
            }
        per_dim_public[fam] = dim_public
    private_receipt = {
        "schema": "p5b0q-feature-parity-receipt-private-v1",
        "stage": "P5-B0-Q",
        "status": "FEATURE_PARITY_PASS" if all_pass else "FEATURE_PARITY_FAIL",
        "all_pass": all_pass,
        "tolerance_failures": failures_all,
        "tolerances": TOLERANCES["feature"],
        "selected_scan_count": 3,
        "selected_scan_index_hashes": [hashlib.sha256(s.encode()).hexdigest()[:12] for s in selected_ids],
        "fresh_features_sha256": fresh_receipt["fresh_features_sha256"],
        "gpu_receipt_runtime": fresh_receipt.get("runtime"),
        "cbramod_state_sha256_before": fresh_receipt.get("cbramod_state_sha256_before"),
        "cbramod_state_sha256_after": fresh_receipt.get("cbramod_state_sha256_after"),
        "families": features_private,
        "per_dimension_public": per_dim_public,
        "resource": {"wall_seconds": time.monotonic() - start_wall, "cpu_seconds": time.process_time() - start_cpu},
        "runtime_code_hashes": _code_hashes_at_runtime(),
        "target_access": False,
        "scientific_scoring": False,
    }
    write_private_json(P5B0Q_PRIVATE / "feature_parity_receipt_private.json", private_receipt, mode=0o600)
    if not all_pass:
        raise RuntimeError("feature parity failed frozen tolerance criteria")
    return private_receipt


# ---------------------------------------------------------------------------
# Stage 3: all-768 frozen-configuration prediction parity (CPU)
# ---------------------------------------------------------------------------
def run_prediction_parity() -> dict[str, Any]:
    from p5b0r_provenance import verify_training_provenance

    start_wall = time.monotonic()
    start_cpu = time.process_time()
    cfg, freeze, selection, selected_ids = build_training_contract()
    fresh_data, fresh_receipt, _ = _load_fresh_features(freeze)
    p0 = read_json(P0_MANIFEST_PATH)
    # Historical selected features, verified against accepted caches.
    hist_feats = {
        "band_power": {sid: _load_historical_band_power(sid, p0, freeze) for sid in selected_ids},
        "pretrained_cbramod": {sid: _load_historical_cbramod(sid, p0, freeze) for sid in selected_ids},
    }
    fresh_feats = {
        "band_power": {sid: np.asarray(fresh_data[f"band_power|{sid}"], dtype=np.float32) for sid in selected_ids},
        "pretrained_cbramod": {sid: np.asarray(fresh_data[f"pretrained_cbramod|{sid}"], dtype=np.float32) for sid in selected_ids},
    }
    base_cfg = read_json(P5B0R_CONFIG_PATH)
    provenance = verify_training_provenance(PRIVATE_ROOT, base_cfg)
    entries = provenance["fit_entries"]
    fit_root = Path(provenance["fit_root"])
    if len(entries) != 768:
        raise PermissionError("accepted fit artifact count must be 768")
    support_slice = slice(int(cfg["support_frames_inclusive"][0]), int(cfg["support_frames_inclusive"][1]) + 1)
    aggregate = {
        "artifact_count": 0,
        "families": {"band_power": 0, "pretrained_cbramod": 0},
        "budgets": {"720": 0, "1440": 0},
        "arms": {"A_selected_alpha": 0, "C_fixed_complexity": 0},
        "all_frames": {"max_abs_diff": 0.0, "max_rmse": 0.0, "max_relative_rmse": 0.0, "max_relative_elementwise": 0.0, "failure_count": 0},
        "support_frames": {"max_abs_diff": 0.0, "max_rmse": 0.0, "max_relative_rmse": 0.0, "max_relative_elementwise": 0.0, "failure_count": 0},
    }
    per_artifact: dict[str, Any] = {}
    failure_records: list[dict[str, Any]] = []
    tol = TOLERANCES["prediction"]
    for artifact_id, meta in sorted(entries.items()):
        fam = str(meta["family"])
        if fam not in hist_feats:
            raise PermissionError("unexpected feature family in fit manifest")
        artifact_path = fit_root / str(meta["artifact_file"])
        with np.load(artifact_path, allow_pickle=False) as z:
            mean = np.asarray(z["feature_mean"], dtype=np.float64)
            scale = np.asarray(z["feature_scale"], dtype=np.float64)
            coef = np.asarray(z["coef"], dtype=np.float64)
            intercept = np.asarray(z["intercept"], dtype=np.float64)
        expected_dim = 520 if fam == "band_power" else 800
        if mean.shape != (expected_dim,) or scale.shape != (expected_dim,) or coef.shape != (expected_dim, 64) or intercept.shape != (64,):
            raise PermissionError("frozen fit artifact parameter shape mismatch")
        if not (np.isfinite(mean).all() and np.isfinite(scale).all() and np.all(scale > 0) and np.isfinite(coef).all() and np.isfinite(intercept).all()):
            raise PermissionError("invalid frozen fit artifact parameters")
        artifact_metrics = {"family": fam, "budget": int(meta["budget"]), "arm": str(meta["arm"]), "n_participants": int(meta["n_participants"]), "universe": int(meta["universe"]), "draw": int(meta["draw"]), "frame_sets": {}}
        for frame_name, sl in (("all_frames", slice(0, 567)), ("support_frames", support_slice)):
            max_abs = 0.0
            max_rmse = 0.0
            max_rel_rmse = 0.0
            max_rel_elem = 0.0
            failures = 0
            for sid in selected_ids:
                xh = np.asarray(hist_feats[fam][sid], dtype=np.float64)[sl]
                xf = np.asarray(fresh_feats[fam][sid], dtype=np.float64)[sl]
                pred_h = ((xh - mean) / scale) @ coef + intercept
                pred_f = ((xf - mean) / scale) @ coef + intercept
                if pred_h.shape != (xh.shape[0], 64) or pred_f.shape != pred_h.shape or not (np.isfinite(pred_h).all() and np.isfinite(pred_f).all()):
                    raise PermissionError("nonfinite prediction parity values")
                diff = pred_f - pred_h
                a = float(np.max(np.abs(diff))) if diff.size else 0.0
                r = float(np.sqrt(np.mean(diff ** 2))) if diff.size else 0.0
                rel = float(np.linalg.norm(diff) / max(np.linalg.norm(pred_h), 1e-12))
                rel_elem = float(np.max(np.abs(diff) / np.maximum(1.0, np.abs(pred_h)))) if diff.size else 0.0
                max_abs = max(max_abs, a)
                max_rmse = max(max_rmse, r)
                max_rel_rmse = max(max_rel_rmse, rel)
                max_rel_elem = max(max_rel_elem, rel_elem)
                if a > tol["max_abs"] or rel_elem > tol["max_rel"] or rel > tol["relative_rmse"]:
                    failures += 1
                    failure_records.append({
                        "artifact_id": artifact_id, "family": fam, "budget": int(meta["budget"]),
                        "arm": str(meta["arm"]), "frame_set": frame_name,
                        "scan_index_hash": hashlib.sha256(sid.encode()).hexdigest()[:12],
                        "max_abs_diff": a, "rmse": r, "relative_rmse": rel,
                        "max_relative_elementwise": rel_elem,
                    })
            artifact_metrics["frame_sets"][frame_name] = {
                "max_abs_diff": max_abs, "rmse_max_over_scans": max_rmse,
                "relative_rmse_max_over_scans": max_rel_rmse,
                "max_relative_elementwise": max_rel_elem,
                "tolerance_failures": failures,
                "tolerance_pass": failures == 0,
            }
            agg = aggregate[frame_name]
            agg["max_abs_diff"] = max(agg["max_abs_diff"], max_abs)
            agg["max_rmse"] = max(agg["max_rmse"], max_rmse)
            agg["max_relative_rmse"] = max(agg["max_relative_rmse"], max_rel_rmse)
            agg["max_relative_elementwise"] = max(agg["max_relative_elementwise"], max_rel_elem)
            agg["failure_count"] += failures
        per_artifact[artifact_id] = artifact_metrics
        aggregate["artifact_count"] += 1
        aggregate["families"][fam] += 1
        aggregate["budgets"][str(int(meta["budget"]))] += 1
        aggregate["arms"][str(meta["arm"])] += 1
    if aggregate["artifact_count"] != 768 or aggregate["families"] != {"band_power": 384, "pretrained_cbramod": 384} or aggregate["budgets"] != {"720": 384, "1440": 384} or aggregate["arms"] != {"A_selected_alpha": 384, "C_fixed_complexity": 384}:
        raise PermissionError("prediction parity artifact coverage mismatch")
    all_pass = all(aggregate[fs]["failure_count"] == 0 for fs in ("all_frames", "support_frames"))
    private_receipt = {
        "schema": "p5b0q-prediction-parity-receipt-private-v1",
        "stage": "P5-B0-Q",
        "status": "PREDICTION_PARITY_PASS" if all_pass else "PREDICTION_PARITY_FAIL",
        "all_pass": all_pass,
        "tolerances": TOLERANCES["prediction"],
        "selected_scan_count": 3,
        "selected_scan_index_hashes": [hashlib.sha256(s.encode()).hexdigest()[:12] for s in selected_ids],
        "fresh_features_sha256": fresh_receipt["fresh_features_sha256"],
        "fit_manifest_sha256": provenance["fit_manifest_sha256"],
        "aggregate": aggregate,
        "failure_records_count": len(failure_records),
        "failure_records": failure_records[:100],
        "per_artifact_metrics": per_artifact,
        "target_access": False,
        "scientific_scoring": False,
        "accuracy_or_nmse_computed": False,
        "refit_performed": False,
        "resource": {"wall_seconds": time.monotonic() - start_wall, "cpu_seconds": time.process_time() - start_cpu},
        "runtime_code_hashes": _code_hashes_at_runtime(),
    }
    write_private_json(P5B0Q_PRIVATE / "prediction_parity_receipt_private.json", private_receipt, mode=0o600)
    if not all_pass:
        raise RuntimeError("prediction parity failed frozen tolerance criteria")
    return private_receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("parser_targets_reference", "gpu_extract", "feature_parity", "prediction_parity"))
    args = parser.parse_args()
    if args.stage == "parser_targets_reference":
        receipt = run_parser_targets_reference()
        print(json.dumps({
            "stage": args.stage,
            "status": receipt["status"],
            "target_scan_count": receipt["target_parser"]["training_scan_count"],
            "allocation_count": receipt["budget_local_reference"]["allocation_count"],
            "archive_sha256": receipt["budget_local_reference"]["archive_sha256"],
            "metadata_sha256": receipt["budget_local_reference"]["metadata_sha256"],
        }, sort_keys=True))
    elif args.stage == "gpu_extract":
        receipt = run_gpu_extract()
        print(json.dumps({
            "stage": args.stage,
            "status": receipt["status"],
            "fresh_features_sha256": receipt["fresh_features_sha256"],
            "device": receipt["runtime"]["cuda_device_name"],
            "torch": receipt["runtime"]["torch_module_version"],
        }, sort_keys=True))
    elif args.stage == "feature_parity":
        receipt = run_feature_parity()
        print(json.dumps({
            "stage": args.stage,
            "status": receipt["status"],
            "all_pass": receipt["all_pass"],
        }, sort_keys=True))
    elif args.stage == "prediction_parity":
        receipt = run_prediction_parity()
        print(json.dumps({
            "stage": args.stage,
            "status": receipt["status"],
            "all_pass": receipt["all_pass"],
            "artifact_count": receipt["aggregate"]["artifact_count"],
        }, sort_keys=True))


if __name__ == "__main__":
    main()

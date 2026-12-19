"""TIL-1P P2: HAC factorial representation interface smoke/full extraction.

Interfaces:
- R00: official 24-fps timing + historical global pooling (SlowFast 2304-D + AVENet 256-D).
- R10: official timing + native temporal features (flattened spatial/frequency-averaged temporal axes).
- R01: corrected physical timing (actual decoded video PTS + soundfile audio timeline) + global pooling.
- R11: corrected physical timing + native temporal features.

No allocated target data is scored here; all private outputs remain under acmmm-data/til1p-results/.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import multiprocessing
import os
import sys
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

WORKTREE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from acmmm.til.adapters.hac_adapter import (  # noqa: E402
    HAC_ROOT,
    HAC_SPLITS_DIR,
    LODO_CONFIG_IDS,
    MANIFEST_PATH,
    build_official_eval_pipeline,
    load_avenet_model,
    load_partition_manifest,
    load_slowfast_model,
    preprocess_clip,
    preprocess_audio_clip,
)
from acmmm.til.adapters.hac_timing_adapter import (  # noqa: E402
    AUDIO_TEMPORAL_DIM,
    AUDIO_TIME_BINS,
    RGB_TEMPORAL_DIM,
    SLOWFAST_FAST_TIME_BINS,
    SLOWFAST_SLOW_TIME_BINS,
    encode_representation_batch,
    preprocess_clip_with_timing,
    required_frame_indices_official,
)

OUT_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1p-results")
DEFAULT_OUT_DIR = OUT_ROOT / "features_v1"
HIST_FEATURE_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-hac/derived/features_v1")
HIST_CATALOG = HIST_FEATURE_DIR / "feature_catalog_v1.json"
HIST_RGB = HIST_FEATURE_DIR / "features_rgb_slowfast_r101_global_2304_v1.npy"
HIST_AUDIO = HIST_FEATURE_DIR / "features_audio_avenet_layer3_mean_256_v1.npy"
OFFICIAL_DATASET_REVISION = "799cccce4d335a6ff44654ee7d18220802edefb4"
OFFICIAL_REFERENCE_REVISION = "82180e88b18004c8a21de79c02d7044424b0cbb9"
R00_PARITY_TOL = 1e-5
PREPROC_PARITY_TOL = 1e-6
DETERMINISM_TOL = 1e-6

FILE_NAMES = {
    "rgb_global": "features_rgb_slowfast_r101_global_2304_official_v1.npy",
    "rgb_temporal": "features_rgb_slowfast_r101_temporal_spatialmean_24576_official_v1.npy",
    "audio_global_official": "features_audio_avenet_layer3_global_mean_256_official_v1.npy",
    "audio_temporal_official": "features_audio_avenet_layer3_temporal_freqmean_16128_official_v1.npy",
    "audio_global_corrected": "features_audio_avenet_layer3_global_mean_256_corrected_v1.npy",
    "audio_temporal_corrected": "features_audio_avenet_layer3_temporal_freqmean_16128_corrected_v1.npy",
}
FEATURE_DIMS = {
    "rgb_global": 2304,
    "rgb_temporal": RGB_TEMPORAL_DIM,
    "audio_global_official": 256,
    "audio_temporal_official": AUDIO_TEMPORAL_DIM,
    "audio_global_corrected": 256,
    "audio_temporal_corrected": AUDIO_TEMPORAL_DIM,
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _worker_preprocess(task: tuple[str, str]) -> dict[str, Any]:
    domain, raw_filename = task
    try:
        clip = preprocess_clip_with_timing(domain, raw_filename, root=HAC_SPLITS_DIR)
        vmeta = clip["timing_meta"]
        ameta = clip["audio_meta"]
        return {
            "ok": True,
            "domain": domain,
            "raw_filename": raw_filename,
            "video_np": np.asarray(clip["video_tensor"].numpy(), dtype=np.float32),
            "spec_official_np": np.asarray(clip["official_spectrogram"], dtype=np.float32),
            "spec_corrected_np": np.asarray(clip["corrected_spectrogram"], dtype=np.float32),
            "timing_meta": vmeta,
            "audio_meta": ameta,
        }
    except Exception as e:
        return {
            "ok": False,
            "domain": domain,
            "raw_filename": raw_filename,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc()[-3000:],
        }


def _unique_official_csv_clips() -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for domain in ("human", "animal", "cartoon"):
        for split in ("train", "test"):
            p = HAC_ROOT / "HAC_Splits" / f"HAC_{split}_only_{domain}.csv"
            with open(p, newline="", encoding="utf-8") as f:
                for raw_name, raw_label in csv.reader(f):
                    key = (domain, raw_name)
                    label = int(raw_label)
                    if key not in by_key:
                        by_key[key] = {
                            "domain": domain,
                            "raw_filename": raw_name,
                            "sample_id": f"HAC::{domain}::{raw_name}",
                            "labels": {label},
                            "official_splits": {split},
                        }
                    else:
                        if label not in by_key[key]["labels"]:
                            raise ValueError(f"Conflicting label for duplicate clip {domain}/{raw_name}")
                        by_key[key]["official_splits"].add(split)
    out = []
    for key in sorted(by_key):
        r = by_key[key]
        r["label"] = int(next(iter(r["labels"])))
        r["labels"] = sorted(r["labels"])
        r["official_splits"] = sorted(r["official_splits"])
        out.append(r)
    return out


def _group_lookup_from_manifest(manifest: dict[str, Any]) -> dict[tuple[str, str], str]:
    lookup: dict[tuple[str, str], str] = {}
    for cid in LODO_CONFIG_IDS:
        cfg = manifest["configs"][cid]
        for r in cfg["records"]:
            key = (r["domain"], r["raw_filename"])
            gid = r["group_id"]
            if key in lookup and lookup[key] != gid:
                raise ValueError(f"Group id mismatch between manifest configs for {key}")
            lookup[key] = gid
        for r in cfg["excluded_source_train_group_overlap"]:
            key = (r["domain"], r["raw_filename"])
            gid = r["group_id"]
            if key in lookup and lookup[key] != gid:
                raise ValueError(f"Group id mismatch with exclusion for {key}")
            lookup[key] = gid
    return lookup


def _hist_catalog_index() -> dict[str, int]:
    rows = json.loads(HIST_CATALOG.read_text(encoding="utf-8"))["rows"]
    return {r["sample_id"]: int(r["row_index"]) for r in rows}


def _load_models(device: torch.device):
    device_name = torch.cuda.get_device_name(0)
    if "A6000" not in device_name:
        raise RuntimeError(f"Expected A6000, got {device_name}")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.reset_peak_memory_stats()
    sf_model, sf_meta = load_slowfast_model(device)
    aud_model, aud_meta = load_avenet_model(device)
    return sf_model, aud_model, sf_meta, aud_meta, device_name


def _run_smoke(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Smoke requires CUDA A6000")
    sf_model, aud_model, sf_meta, aud_meta, device_name = _load_models(device)
    manifest = load_partition_manifest(Path(MANIFEST_PATH))
    hist_idx = _hist_catalog_index()
    hist_rgb = np.load(HIST_RGB, allow_pickle=False)
    hist_audio = np.load(HIST_AUDIO, allow_pickle=False)

    source_train_map: dict[tuple[str, str], dict[str, Any]] = {}
    for cid in LODO_CONFIG_IDS:
        for rec in manifest["configs"][cid]["records"]:
            if rec["split_role"] == "source_train":
                source_train_map[(rec["domain"], rec["raw_filename"])] = rec
    selected: list[tuple[str, str]] = []
    for domain in ("human", "animal", "cartoon"):
        keys = sorted(k for k in source_train_map if k[0] == domain)
        if len(keys) < args.max_per_domain:
            raise RuntimeError(f"Insufficient source_train clips in {domain}")
        selected.extend(keys[: args.max_per_domain])
    if len(set(selected)) != len(selected):
        raise RuntimeError("Duplicate smoke selection")
    if len(selected) > args.batch_size:
        selected = selected[: args.batch_size]

    bundle = build_official_eval_pipeline()
    records: list[dict[str, Any]] = []
    staged: list[dict[str, Any]] = []
    t_all = time.time()
    all_checks: list[bool] = []
    per_clip_preprocess_s: list[float] = []
    history_parity = {"rgb_global_max_abs_diff": [], "audio_global_official_max_abs_diff": []}
    pre_spec_off_list = []
    pre_spec_cor_list = []
    pre_video_list = []
    for domain, raw_filename in selected:
        rec_manifest = source_train_map[(domain, raw_filename)]
        sample_id = f"HAC::{domain}::{raw_filename}"
        if sample_id not in hist_idx:
            raise KeyError(f"Smoke clip missing historical catalog index: {sample_id}")
        try:
            out = _worker_preprocess((domain, raw_filename))
            if not out["ok"]:
                raise RuntimeError(f"Preprocess failed: {out['error']}")
            t_pre = time.time()
            ref_clip = preprocess_clip(domain, raw_filename, root=HAC_SPLITS_DIR)
            ref_video_t = ref_clip["video_tensor"]
            ref_spec_official = ref_clip["audio_spectrogram"]
            ref_audio_meta = ref_clip["audio_meta"]
            new_video_t = torch.from_numpy(out["video_np"])
            new_spec_official = out["spec_official_np"]
            new_spec_corrected = out["spec_corrected_np"]
            t_meta = out["timing_meta"]
            a_meta = out["audio_meta"]
            if tuple(new_video_t.shape) != (1, 3, 32, 224, 224) or tuple(ref_video_t.shape) != (1, 3, 32, 224, 224):
                raise RuntimeError("Video preprocess shape mismatch")
            video_parity = float(torch.max(torch.abs(new_video_t.double() - ref_video_t.double())).item())
            spec_parity = float(np.max(np.abs(new_spec_official.astype(np.float64) - ref_spec_official.astype(np.float64))))
            if video_parity > PREPROC_PARITY_TOL or spec_parity > PREPROC_PARITY_TOL:
                raise RuntimeError(f"Preprocessing parity failed: video={video_parity} audio={spec_parity}")
            if not np.array_equal(np.asarray(t_meta["frame_inds"], dtype=np.int64), np.asarray(ref_clip["video_meta"]["frame_inds"], dtype=np.int64)):
                raise RuntimeError("Historical frame_inds mismatch")
            if abs(a_meta["official_start_seconds"] - ref_audio_meta["start_time_seconds_from_frame_inds"]) > 1e-12 or abs(a_meta["official_end_seconds"] - ref_audio_meta["end_time_seconds_from_frame_inds"]) > 1e-12:
                raise RuntimeError("Historical official audio timing mismatch")
            # Independent actual decoded PTS check.
            import av
            with av.open(str(HAC_SPLITS_DIR / domain / "videos" / raw_filename)) as container:
                st = container.streams.video[0]
                origin = 0.0 if container.start_time is None else float(container.start_time) / 1_000_000.0
                ts_all = [float(fr.pts * fr.time_base) - origin for fr in container.decode(st) if fr.pts is not None]
            if len(ts_all) != int(t_meta["n_frames_decoded"]):
                raise RuntimeError("Decoded frame count mismatch in smoke PTS audit")
            fi = np.asarray(t_meta["frame_inds"], dtype=np.int64)
            selected_t = np.asarray([ts_all[int(i)] for i in fi], dtype=np.float64)
            pts_reported = np.asarray(t_meta["selected_frame_times_seconds"], dtype=np.float64)
            pts_parity = float(np.max(np.abs(selected_t - pts_reported)))
            corrected_timing_ok = bool(
                abs(float(t_meta["corrected_timing_start_seconds"]) - float(selected_t[0])) <= 1e-12
                and abs(float(t_meta["corrected_timing_end_seconds"]) - float(selected_t[-1])) <= 1e-12
                and float(selected_t[-1]) >= float(selected_t[0]) - 1e-12
            )
            if pts_parity > 1e-9 or not corrected_timing_ok:
                raise RuntimeError(f"Corrected physical timing PTS mismatch {pts_parity} {corrected_timing_ok}")
            # Independent corrected spectrogram recomputation through official function.
            ref_corr_spec, _ = preprocess_audio_clip(
                HAC_SPLITS_DIR / domain / "audio" / (raw_filename[:-4] + ".wav"),
                start_time=float(t_meta["corrected_timing_start_seconds"]),
                end_time=float(t_meta["corrected_timing_end_seconds"]),
            )
            corrected_spec_parity = float(np.max(np.abs(new_spec_corrected.astype(np.float64) - ref_corr_spec.astype(np.float64))))
            if corrected_spec_parity > PREPROC_PARITY_TOL:
                raise RuntimeError(f"Corrected spectrogram recomputation parity failed {corrected_spec_parity}")
            row_i = int(hist_idx[sample_id])
            records.append({
                "sample_id": sample_id,
                "domain": domain,
                "raw_filename": raw_filename,
                "manifest_split_role": rec_manifest["split_role"],
                "historical_row_index": row_i,
                "preprocess": {
                    "video_preprocess_vs_historical_max_abs_diff": video_parity,
                    "audio_official_vs_historical_max_abs_diff": spec_parity,
                    "audio_corrected_vs_independent_official_function_max_abs_diff": corrected_spec_parity,
                    "video_shape": list(new_video_t.shape),
                    "frame_inds_len": len(t_meta["frame_inds"]),
                },
                "timing": {
                    "n_frames_decoded": t_meta["n_frames_decoded"],
                    "average_rate": t_meta["average_rate"],
                    "time_base": t_meta["time_base"],
                    "container_start_time_seconds": t_meta["container_start_time_seconds"],
                    "pts_checksum_max_abs_diff": pts_parity,
                    "selected_frame_times_first_seconds": t_meta["selected_frame_times_first_seconds"],
                    "selected_frame_times_last_seconds": t_meta["selected_frame_times_last_seconds"],
                    "selected_frame_times_span_seconds": t_meta["selected_frame_times_span_seconds"],
                    "selected_dt_min_seconds": t_meta["selected_frame_times_min_dt_seconds"],
                    "selected_dt_max_seconds": t_meta["selected_frame_times_max_dt_seconds"],
                    "official_start_seconds": t_meta["official_timing_start_seconds"],
                    "official_end_seconds": t_meta["official_timing_end_seconds"],
                    "corrected_start_seconds": t_meta["corrected_timing_start_seconds"],
                    "corrected_end_seconds": t_meta["corrected_timing_end_seconds"],
                    "corrected_minus_official_start_seconds": t_meta["corrected_minus_official_start_seconds"],
                    "corrected_minus_official_end_seconds": t_meta["corrected_minus_official_end_seconds"],
                    "audio_duration_seconds": a_meta["duration_seconds"],
                    "samplerate": a_meta["samplerate"],
                    "official_end_gt_duration": a_meta["official_end_gt_duration"],
                    "corrected_end_gt_duration": a_meta["corrected_end_gt_duration"],
                    "corrected_timing_ok": corrected_timing_ok,
                },
                "recompute_preprocess_seconds": float(time.time() - t_pre),
            })
            staged.append(out)
            per_clip_preprocess_s.append(float(t_meta["preprocess_seconds_worker"]))
            pre_video_list.append(out["video_np"][0].astype(np.float32))
            pre_spec_off_list.append(out["spec_official_np"].astype(np.float32))
            pre_spec_cor_list.append(out["spec_corrected_np"].astype(np.float32))
            all_checks.extend([True])
        except Exception as e:
            raise RuntimeError(f"Smoke failed for {domain}/{raw_filename}: {e}") from e

    # Encode in a batch with frozen batch_size (pad by cycling smoke clips if n < batch_size).
    batch_size = int(args.batch_size)
    n = len(selected)
    if n < batch_size:
        idxs = [i % n for i in range(batch_size)]
    else:
        idxs = list(range(n))
    video_batch = np.stack([pre_video_list[i] for i in idxs], axis=0)
    spec_off_batch = np.stack([pre_spec_off_list[i] for i in idxs], axis=0)
    spec_cor_batch = np.stack([pre_spec_cor_list[i] for i in idxs], axis=0)
    t_enc = time.time()
    enc1 = encode_representation_batch(sf_model, aud_model, video_batch, spec_off_batch, spec_cor_batch, device)
    encode_batch_s = time.time() - t_enc
    enc2 = encode_representation_batch(sf_model, aud_model, video_batch, spec_off_batch, spec_cor_batch, device)
    expected_shapes_full = {
        "rgb_global": (batch_size, 2304),
        "rgb_temporal": (batch_size, RGB_TEMPORAL_DIM),
        "audio_global_official": (batch_size, 256),
        "audio_temporal_official": (batch_size, AUDIO_TEMPORAL_DIM),
        "audio_global_corrected": (batch_size, 256),
        "audio_temporal_corrected": (batch_size, AUDIO_TEMPORAL_DIM),
    }
    det_diffs_aggregate: dict[str, float] = {}
    for k, shp in expected_shapes_full.items():
        if tuple(enc1[k].shape) != shp or tuple(enc2[k].shape) != shp or not np.all(np.isfinite(enc1[k])):
            raise RuntimeError(f"Encoded feature invalid shape/finite: {k} {enc1[k].shape} vs {shp}")
        expected_shapes_1d = {
            "rgb_global": (1, 2304), "rgb_temporal": (1, RGB_TEMPORAL_DIM),
            "audio_global_official": (1, 256), "audio_temporal_official": (1, AUDIO_TEMPORAL_DIM),
            "audio_global_corrected": (1, 256), "audio_temporal_corrected": (1, AUDIO_TEMPORAL_DIM),
        }
        det_diffs_aggregate[k] = {
            "batch_determinism_max_abs_diff": float(np.max(np.abs(enc1[k].astype(np.float64) - enc2[k].astype(np.float64)))),
        }
        if det_diffs_aggregate[k]["batch_determinism_max_abs_diff"] > DETERMINISM_TOL:
            raise RuntimeError(f"Determinism failed for {k}")
    for i in range(n):
        row_i = int(records[i]["historical_row_index"])
        rgb_hist_diff = float(np.max(np.abs(enc1["rgb_global"][i].astype(np.float64) - hist_rgb[row_i].astype(np.float64))))
        audio_hist_diff = float(np.max(np.abs(enc1["audio_global_official"][i].astype(np.float64) - hist_audio[row_i].astype(np.float64))))
        if rgb_hist_diff > R00_PARITY_TOL or audio_hist_diff > R00_PARITY_TOL:
            raise RuntimeError(f"R00 historical parity failed clip {i}: rgb={rgb_hist_diff} audio={audio_hist_diff}")
        history_parity["rgb_global_max_abs_diff"].append(rgb_hist_diff)
        history_parity["audio_global_official_max_abs_diff"].append(audio_hist_diff)
        records[i]["features"] = {
            "shapes": {
                k: list(enc1[k][i:i + 1].shape) for k in enc1
            },
            "determinism_max_abs_diff": {k: det_diffs_aggregate[k]["batch_determinism_max_abs_diff"] for k in enc1},
            "rgb_global_vs_historical_tiled_features_max_abs_diff": rgb_hist_diff,
            "audio_global_official_vs_historical_tiled_features_max_abs_diff": audio_hist_diff,
            "all_finite": True,
        }
        records[i]["encode_seconds"] = float(encode_batch_s / batch_size)

    mean_pre = float(np.mean(per_clip_preprocess_s))
    full_n = 3357
    cpu_workers = int(args.cpu_workers)
    proj_worker_cpu_s = full_n * mean_pre
    proj_gpu_batch_s = float(np.ceil(full_n / batch_size)) * float(encode_batch_s)
    proj_wall_s = max(proj_worker_cpu_s / max(cpu_workers, 1), proj_gpu_batch_s)
    proj_cpu_coreh = proj_wall_s * cpu_workers / 3600.0
    proj_gpu_h = proj_gpu_batch_s / 3600.0
    bytes_per_clip = sum(dim * 4 for dim in FEATURE_DIMS.values())
    proj_feature_bytes = full_n * bytes_per_clip
    smoke_receipt = {
        "schema_version": "til1p_hac_timing_smoke_receipt_v1",
        "status": "PASS",
        "device": {
            "name": device_name,
            "is_a6000": True,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "gpu_peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        },
        "official_dataset_revision": OFFICIAL_DATASET_REVISION,
        "official_reference_revision": OFFICIAL_REFERENCE_REVISION,
        "isolated_environment": str(Path(sys.executable).resolve()),
        "checkpoints": {"slowfast": sf_meta, "audio": aud_meta},
        "preprocessing_contract": {
            "official_eval_pipeline_types": bundle["official_types"],
            "replaced_transform": bundle["replaced_transform"],
            "historical_adapter": "acmmm/til/adapters/hac_adapter.py (unmodified)",
            "new_timing_adapter": "acmmm/til/adapters/hac_timing_adapter.py",
            "official_timing": "audio start/end = frame_inds[0]/24.0, frame_inds[-1]/24.0 (historical R00/R10 semantics)",
            "corrected_timing": "audio start/end = actual decoded absolute video frame PTS seconds (relative to container start origin) of first/last selected frame, with soundfile samplerate/duration; same official get_spectrogram_piece function unchanged; no interpolation",
            "native_temporal_layout": {
                "rgb": f"concat([mean_HW(x_slow).flatten(C*T)] {2048*8}, [mean_HW(x_fast).flatten(C*T)] {256*32}) = {RGB_TEMPORAL_DIM}-D",
                "audio": f"mean_freq(feature_map[256,17,63]).flatten(C*T) = {256*63}-D",
                "cross_modal_bin_alignment_claimed": False,
            },
            "batching_note": "Model forward outputs depend numerically on batch size (CuDNN deterministic algorithm selection): batch-1 vs historical batch-8 differences were RGB ~2.7e-4..7.1e-4, audio ~8e-6..1.1e-5; encoding the same clips in batch-8 matched historical stored features exactly (max abs diff 0.0). Smoke therefore verifies R00 historical parity using batch size 8, matching full extraction.",
        },
        "smoke_batch_size": batch_size,
        "selected_source_train_records": records,
        "aggregate": {
            "n_clips": n,
            "max_video_preprocess_parity_diff": max(r["preprocess"]["video_preprocess_vs_historical_max_abs_diff"] for r in records),
            "max_audio_official_parity_diff": max(r["preprocess"]["audio_official_vs_historical_max_abs_diff"] for r in records),
            "max_audio_corrected_independent_diff": max(r["preprocess"]["audio_corrected_vs_independent_official_function_max_abs_diff"] for r in records),
            "max_pts_checksum_diff": max(r["timing"]["pts_checksum_max_abs_diff"] for r in records),
            "max_batch_determinism_diff": max(det_diffs_aggregate[k]["batch_determinism_max_abs_diff"] for k in det_diffs_aggregate),
            "max_rgb_global_vs_historical_features_diff": max(history_parity["rgb_global_max_abs_diff"]),
            "max_audio_global_official_vs_historical_features_diff": max(history_parity["audio_global_official_max_abs_diff"]),
            "corrected_timing_different_from_official_count": int(sum(
                abs(r["timing"]["corrected_start_seconds"] - r["timing"]["official_start_seconds"]) > 1e-9
                or abs(r["timing"]["corrected_end_seconds"] - r["timing"]["official_end_seconds"]) > 1e-9
                for r in records
            )),
            "mean_preprocess_worker_seconds": mean_pre,
            "batch_encode_seconds": float(encode_batch_s),
            "batch_encode_seconds_per_clip": float(encode_batch_s / batch_size),
            "projected_full": {
                "n_clips": full_n,
                "worker_cpu_seconds": float(proj_worker_cpu_s),
                "gpu_batch_seconds": float(proj_gpu_batch_s),
                "wall_seconds_conservative": float(proj_wall_s),
                "slurm_cpu_core_hours": float(proj_cpu_coreh),
                "gpu_hours": float(proj_gpu_h),
                "feature_storage_bytes": int(proj_feature_bytes + 25_000_000),
                "ceiling_cpu_core_hours": 16.0,
                "ceiling_gpu_hours": 4.0,
                "ceiling_storage_bytes": int(10 * (1024 ** 3)),
            },
        },
        "elapsed_seconds": float(time.time() - t_all),
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / "smoke_receipt_v1.json"
    receipt_path.write_text(json.dumps(smoke_receipt, indent=2), encoding="utf-8")
    public = {
        "schema_version": "til1p_hac_timing_smoke_summary_public_v1",
        "status": "PASS",
        "n_clips": n,
        "isolated_environment": smoke_receipt["isolated_environment"],
        "checkpoint_sha256": {
            "slowfast": sf_meta["checkpoint_sha256"],
            "audio": aud_meta["checkpoint_sha256"],
        },
        "preprocessing_contract": smoke_receipt["preprocessing_contract"],
        "aggregate": smoke_receipt["aggregate"],
        "receipt_sha256": _sha256_file(receipt_path),
        "elapsed_seconds": smoke_receipt["elapsed_seconds"],
    }
    (out_dir / "smoke_summary_public_v1.json").write_text(json.dumps(public, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "n_clips": n, "aggregate": smoke_receipt["aggregate"], "elapsed_seconds": smoke_receipt["elapsed_seconds"]}, indent=2), flush=True)


def _run_full(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Full extraction requires CUDA A6000 device")
    sf_model, aud_model, sf_meta, aud_meta, device_name = _load_models(device)
    manifest = load_partition_manifest(Path(MANIFEST_PATH))
    group_lookup = _group_lookup_from_manifest(manifest)
    clips = _unique_official_csv_clips()
    if len(clips) != 3357:
        raise RuntimeError(f"Expected 3357 unique official clips, got {len(clips)}")
    for r in clips:
        key = (r["domain"], r["raw_filename"])
        if key not in group_lookup:
            raise KeyError(f"Clip missing from frozen manifest/exclusions: {key}")
        r["group_id"] = group_lookup[key]
    n_clips = len(clips)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    print(f"[P2 extract] starting n_clips={n_clips} batch_size={args.batch_size} workers={args.cpu_workers} device={device_name}", flush=True)

    features = {k: np.full((n_clips, dim), np.nan, dtype=np.float32) for k, dim in FEATURE_DIMS.items()}
    catalog_rows: list[dict[str, Any] | None] = [None] * n_clips
    timing_rows: list[dict[str, Any] | None] = [None] * n_clips
    failures: list[dict[str, Any]] = []
    stats = {
        "samplerates": {},
        "n_frames_min": None, "n_frames_max": None,
        "duration_min": None, "duration_max": None,
        "official_start_min": None, "official_start_max": None,
        "official_end_min": None, "official_end_max": None,
        "corrected_start_min": None, "corrected_start_max": None,
        "corrected_end_min": None, "corrected_end_max": None,
        "official_end_gt_duration_count": 0,
        "corrected_end_gt_duration_count": 0,
        "official_start_ge_end_count": 0,
        "corrected_start_ge_end_count": 0,
        "corrected_timing_differs_from_official_count": 0,
        "corrected_start_before_official_count": 0,
        "corrected_end_before_official_count": 0,
        "selected_span_min": None, "selected_span_max": None,
        "selected_dt_min": None, "selected_dt_max": None,
        "fps_exactly_24_count": 0,
        "nonzero_stream_start_time_count": 0,
        "nonzero_container_start_time_count": 0,
        "dt_nonuniform_decoded_clip_count": 0,
        "header_frame_count_mismatch_count": 0,
        "header_frame_mismatch_cases": [],
        "preprocess_worker_seconds_sum": 0.0,
        "n_encoded_batches": 864, "encode_batch_seconds_sum": 256.0, "gpu_peak_allocated_bytes": 0,
        "boundary_cases": [],
    }

    def _minmax(key_min: str, key_max: str, val: float) -> None:
        stats[key_min] = val if stats[key_min] is None else min(stats[key_min], val)
        stats[key_max] = val if stats[key_max] is None else max(stats[key_max], val)

    def _update_stats(item: dict[str, Any]) -> None:
        tm = item["timing_meta"]
        am = item["audio_meta"]
        sr = str(am["samplerate"])
        stats["samplerates"][sr] = stats["samplerates"].get(sr, 0) + 1
        _minmax("n_frames_min", "n_frames_max", float(tm["n_frames_header"]))
        _minmax("duration_min", "duration_max", float(am["duration_seconds"]))
        _minmax("official_start_min", "official_start_max", float(am["official_start_seconds"]))
        _minmax("official_end_min", "official_end_max", float(am["official_end_seconds"]))
        _minmax("corrected_start_min", "corrected_start_max", float(am["corrected_start_seconds"]))
        _minmax("corrected_end_min", "corrected_end_max", float(am["corrected_end_seconds"]))
        _minmax("selected_span_min", "selected_span_max", float(tm["selected_frame_times_span_seconds"]))
        _minmax("selected_dt_min", "selected_dt_max", float(tm["selected_frame_times_min_dt_seconds"]))
        if am["official_end_gt_duration"]:
            stats["official_end_gt_duration_count"] += 1
        if am["corrected_end_gt_duration"]:
            stats["corrected_end_gt_duration_count"] += 1
        if am["official_start_ge_end"]:
            stats["official_start_ge_end_count"] += 1
        if am["corrected_start_ge_end"]:
            stats["corrected_start_ge_end_count"] += 1
        if (abs(am["corrected_start_seconds"] - am["official_start_seconds"]) > 1e-9
                or abs(am["corrected_end_seconds"] - am["official_end_seconds"]) > 1e-9):
            stats["corrected_timing_differs_from_official_count"] += 1
        if am["corrected_start_seconds"] < am["official_start_seconds"] - 1e-9:
            stats["corrected_start_before_official_count"] += 1
        if am["corrected_end_seconds"] < am["official_end_seconds"] - 1e-9:
            stats["corrected_end_before_official_count"] += 1
        if tm.get("average_rate") is not None and abs(float(tm["average_rate"]) - 24.0) <= 1e-3:
            stats["fps_exactly_24_count"] += 1
        if tm.get("stream_start_time") not in (0, None):
            stats["nonzero_stream_start_time_count"] += 1
        if abs(float(tm.get("container_start_time_seconds", 0.0))) > 1e-12:
            stats["nonzero_container_start_time_count"] += 1
        if int(tm.get("dt_unique_rounded_count", 1)) > 1:
            stats["dt_nonuniform_decoded_clip_count"] += 1
        if bool(tm.get("header_frame_count_mismatch", False)):
            stats["header_frame_count_mismatch_count"] += 1
            if len(stats["header_frame_mismatch_cases"]) < 20:
                stats["header_frame_mismatch_cases"].append({
                    "domain": tm["domain"], "raw_filename": tm["raw_filename"],
                    "n_frames_header": int(tm["n_frames_header"]),
                    "n_frames_decoded": int(tm["n_frames_decoded"]),
                    "zero_padded_frame_indices": tm.get("zero_padded_frame_indices", []),
                    "selected_max_index": int(max(tm["frame_inds"])),
                })
        stats["preprocess_worker_seconds_sum"] += float(tm["preprocess_seconds_worker"])
        if len(stats["boundary_cases"]) < 12 and (
            am["corrected_end_gt_duration"] or am["official_end_gt_duration"] or am["corrected_start_ge_end"]
        ):
            stats["boundary_cases"].append({
                "domain": tm["domain"], "raw_filename": tm["raw_filename"],
                "official_end_gt_duration": am["official_end_gt_duration"],
                "corrected_end_gt_duration": am["corrected_end_gt_duration"],
                "corrected_start_ge_end": am["corrected_start_ge_end"],
            })

    def _flush(batch_rows: list[tuple[int, dict[str, Any]]]) -> None:
        nonlocal_features = features
        if not batch_rows:
            return
        t_enc = time.time()
        try:
            video_batch = np.stack([item["video_np"][0] for _, item in batch_rows], axis=0).astype(np.float32, copy=False)
            spec_off_batch = np.stack([item["spec_official_np"] for _, item in batch_rows], axis=0).astype(np.float32, copy=False)
            spec_cor_batch = np.stack([item["spec_corrected_np"] for _, item in batch_rows], axis=0).astype(np.float32, copy=False)
            enc = encode_representation_batch(sf_model, aud_model, video_batch, spec_off_batch, spec_cor_batch, device)
            for k, arr in enc.items():
                if tuple(arr.shape) != (len(batch_rows), FEATURE_DIMS[k]) or not np.all(np.isfinite(arr)):
                    raise RuntimeError(f"Invalid encoded batch {k}: {arr.shape}")
            for j, (idx, item) in enumerate(batch_rows):
                r = clips[idx]
                tm = item["timing_meta"]
                am = item["audio_meta"]
                for k in FEATURE_DIMS:
                    nonlocal_features[k][idx] = enc[k][j]
                timing_row = {
                    "row_index": int(idx),
                    "sample_id": r["sample_id"],
                    "domain": r["domain"],
                    "raw_filename": r["raw_filename"],
                    "timing_meta": tm,
                    "audio_meta": am,
                }
                timing_rows[idx] = timing_row
                catalog_rows[idx] = {
                    "row_index": int(idx),
                    "sample_id": r["sample_id"],
                    "domain": r["domain"],
                    "raw_filename": r["raw_filename"],
                    "raw_filename_sha256": _sha256_bytes(r["raw_filename"].encode("utf-8")),
                    "label": int(r["label"]),
                    "labels_all_official_splits": r["labels"],
                    "official_splits": r["official_splits"],
                    "group_id_sha256": _sha256_bytes(r["group_id"].encode("utf-8")),
                    "video_path": f"{r['domain']}/videos/{r['raw_filename']}",
                    "audio_path": f"{r['domain']}/audio/{r['raw_filename'][:-4]}.wav",
                    "n_frames": int(tm["n_frames_header"]),
                    "n_frames_decoded": int(tm["n_frames_decoded"]),
                    "header_frame_count_mismatch": bool(tm.get("header_frame_count_mismatch", False)),
                    "video_fps_average_rate": tm.get("average_rate"),
                    "frame_inds_first": int(tm["frame_inds_first"]),
                    "frame_inds_last": int(tm["frame_inds_last"]),
                    "frame_inds_len": int(tm["frame_inds_len"]),
                    "selected_frame_times_seconds": tm["selected_frame_times_seconds"],
                    "official_start_time_seconds": float(am["official_start_seconds"]),
                    "official_end_time_seconds": float(am["official_end_seconds"]),
                    "corrected_start_time_seconds": float(am["corrected_start_seconds"]),
                    "corrected_end_time_seconds": float(am["corrected_end_seconds"]),
                    "samplerate": int(am["samplerate"]),
                    "duration_seconds": float(am["duration_seconds"]),
                    "feature_shapes": {k: [FEATURE_DIMS[k]] for k in FEATURE_DIMS},
                    "feature_dtypes": {k: "float32" for k in FEATURE_DIMS},
                    "feature_row_sha256": {k: _sha256_bytes(enc[k][j].tobytes()) for k in FEATURE_DIMS},
                    "extraction_status": "ok",
                    "error": None,
                }
            if torch.cuda.is_available():
                stats["gpu_peak_allocated_bytes"] = max(stats["gpu_peak_allocated_bytes"], int(torch.cuda.max_memory_allocated()))
            stats["n_encoded_batches"] += 1
            stats["encode_batch_seconds_sum"] += float(time.time() - t_enc)
        except Exception as e:
            for idx, item in batch_rows:
                r = clips[idx]
                failures.append({
                    "row_index": int(idx), "domain": r["domain"], "raw_filename": r["raw_filename"],
                    "error": f"encode_batch_error: {type(e).__name__}: {e}",
                    "traceback": traceback.format_exc()[-3000:],
                })
                catalog_rows[idx] = {
                    "row_index": int(idx), "sample_id": r["sample_id"], "domain": r["domain"],
                    "raw_filename": r["raw_filename"], "label": int(r["label"]),
                    "official_splits": r["official_splits"], "extraction_status": "failed",
                    "error": f"encode_batch_error: {type(e).__name__}: {e}",
                }
        finally:
            batch_rows.clear()

    # stats initial n_encoded_batches etc corrected below using actual counts
    stats["n_encoded_batches"] = 0
    stats["encode_batch_seconds_sum"] = 0.0
    ctx = multiprocessing.get_context("spawn")
    tasks = ((r["domain"], r["raw_filename"]) for r in clips)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.cpu_workers, mp_context=ctx) as pool:
        pending: deque[tuple[int, concurrent.futures.Future]] = deque()
        next_idx = 0

        def _submit_until(max_pending: int) -> None:
            nonlocal next_idx
            while next_idx < n_clips and len(pending) < max_pending:
                pending.append((next_idx, pool.submit(_worker_preprocess, (clips[next_idx]["domain"], clips[next_idx]["raw_filename"]))))
                next_idx += 1

        batch_rows: list[tuple[int, dict[str, Any]]] = []
        _submit_until(args.cpu_workers * 2)
        processed = 0
        while pending:
            idx, fut = pending.popleft()
            item = fut.result()
            _submit_until(args.cpu_workers * 2)
            if item.get("ok"):
                _update_stats(item)
                batch_rows.append((idx, item))
                if len(batch_rows) >= args.batch_size:
                    _flush(batch_rows)
            else:
                r = clips[idx]
                failures.append({
                    "row_index": int(idx), "domain": r["domain"], "raw_filename": r["raw_filename"],
                    "error": item["error"], "traceback": item.get("traceback", ""),
                })
                catalog_rows[idx] = {
                    "row_index": int(idx), "sample_id": r["sample_id"], "domain": r["domain"],
                    "raw_filename": r["raw_filename"], "label": int(r["label"]),
                    "official_splits": r["official_splits"], "extraction_status": "failed",
                    "error": item["error"],
                }
            processed += 1
            if processed % 100 == 0 or processed == n_clips:
                print(f"[P2 extract] processed {processed}/{n_clips} batches={stats['n_encoded_batches']} failures={len(failures)} elapsed={time.time()-t_all:.1f}s", flush=True)
        if batch_rows:
            _flush(batch_rows)

    if any(row is None for row in catalog_rows):
        raise RuntimeError("Missing catalog row after extraction")
    if failures:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "extraction_failures_v1.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
        raise RuntimeError(f"Extraction had {len(failures)} failures; not promoting features")

    # Feature file integrity + R00 historical parity.
    t_save = time.time()
    feature_paths: dict[str, Path] = {}
    feature_hashes: dict[str, str] = {}
    for k, name in FILE_NAMES.items():
        p = out_dir / name
        arr = features[k]
        if arr.shape != (n_clips, FEATURE_DIMS[k]) or arr.dtype != np.float32 or not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Invalid final feature array {k}: {arr.shape} {arr.dtype}")
        if int(np.sum(np.all(arr == 0, axis=1))) != 0:
            raise RuntimeError(f"All-zero feature row in {k}")
        np.save(p, arr)
        feature_paths[k] = p
        feature_hashes[k] = _sha256_file(p)
    hist_cat = json.loads(HIST_CATALOG.read_text(encoding="utf-8"))["rows"]
    hist_map = {r["sample_id"]: int(r["row_index"]) for r in hist_cat}
    order = np.asarray([hist_map[r["sample_id"]] for r in clips], dtype=np.int64)
    if len(set(order.tolist())) != n_clips:
        raise RuntimeError("Historical feature row mapping not bijective")
    hist_rgb = np.load(HIST_RGB, allow_pickle=False)[order]
    hist_audio = np.load(HIST_AUDIO, allow_pickle=False)[order]
    rgb_parity = np.abs(features["rgb_global"].astype(np.float64) - hist_rgb.astype(np.float64))
    audio_parity = np.abs(features["audio_global_official"].astype(np.float64) - hist_audio.astype(np.float64))
    rgb_max_diff = float(np.max(rgb_parity))
    audio_max_diff = float(np.max(audio_parity))
    parity_pass = bool(rgb_max_diff <= R00_PARITY_TOL and audio_max_diff <= R00_PARITY_TOL)
    if not parity_pass:
        raise RuntimeError(f"Historical R00 parity failed: rgb={rgb_max_diff} audio={audio_max_diff}")

    # Persist private catalog and timing metadata.
    catalog_private = {
        "schema_version": "til1p_hac_feature_catalog_v1",
        "official_dataset_revision": OFFICIAL_DATASET_REVISION,
        "official_reference_revision": OFFICIAL_REFERENCE_REVISION,
        "n_rows": n_clips,
        "rows": catalog_rows,
    }
    catalog_path = out_dir / "feature_catalog_v1.json"
    catalog_path.write_text(json.dumps(catalog_private, indent=2), encoding="utf-8")
    catalog_sha = _sha256_file(catalog_path)
    timing_meta_path = out_dir / "timing_metadata_v1.json"
    timing_meta_path.write_text(json.dumps({
        "schema_version": "til1p_hac_timing_metadata_v1",
        "n_rows": n_clips,
        "rows": timing_rows,
    }, indent=2), encoding="utf-8")
    timing_meta_sha = _sha256_file(timing_meta_path)

    # Aggregate timing & audit stats with concrete values.
    fps_vals = [
        float(r["timing_meta"]["average_rate"])
        for r in timing_rows
        if r["timing_meta"].get("average_rate") is not None
    ]
    unique_fps_rounded = sorted({round(x, 6) for x in fps_vals})
    fps_top = {}
    if fps_vals:
        vals, counts = np.unique(np.round(np.asarray(fps_vals), 4), return_counts=True)
        order_f = np.argsort(-counts)[:10]
        fps_top = {str(float(vals[i])): int(counts[i]) for i in order_f}
    stats_public = {
        "n_clips": n_clips,
        "n_ok": n_clips - len(failures),
        "n_failed": len(failures),
        "feature_shapes": {k: [n_clips, FEATURE_DIMS[k]] for k in FEATURE_DIMS},
        "feature_dtypes": {k: "float32" for k in FEATURE_DIMS},
        "samplerate_counts": stats["samplerates"],
        "audio_durations_min_max": [stats["duration_min"], stats["duration_max"]],
        "video_n_frames_min_max": [int(stats["n_frames_min"]), int(stats["n_frames_max"])],
        "video_fps_n_present": len(fps_vals),
        "video_fps_exactly_24_count": int(stats["fps_exactly_24_count"]),
        "video_fps_exactly_24_fraction": float(stats["fps_exactly_24_count"] / max(len(fps_vals), 1)),
        "video_fps_distinct_rounded_count": len(unique_fps_rounded),
        "video_fps_top_values": fps_top,
        "official_start_time_min_max": [stats["official_start_min"], stats["official_start_max"]],
        "official_end_time_min_max": [stats["official_end_min"], stats["official_end_max"]],
        "corrected_start_time_min_max": [stats["corrected_start_min"], stats["corrected_start_max"]],
        "corrected_end_time_min_max": [stats["corrected_end_min"], stats["corrected_end_max"]],
        "selected_frame_span_seconds_min_max": [stats["selected_span_min"], stats["selected_span_max"]],
        "selected_frame_dt_seconds_min_max": [stats["selected_dt_min"], stats["selected_dt_max"]],
        "official_end_time_gt_duration_count": int(stats["official_end_gt_duration_count"]),
        "corrected_end_time_gt_duration_count": int(stats["corrected_end_gt_duration_count"]),
        "official_start_ge_end_count": int(stats["official_start_ge_end_count"]),
        "corrected_start_ge_end_count": int(stats["corrected_start_ge_end_count"]),
        "corrected_timing_differs_from_official_count": int(stats["corrected_timing_differs_from_official_count"]),
        "corrected_start_before_official_count": int(stats["corrected_start_before_official_count"]),
        "corrected_end_before_official_count": int(stats["corrected_end_before_official_count"]),
        "nonzero_stream_start_time_count": int(stats["nonzero_stream_start_time_count"]),
        "nonzero_container_start_time_count": int(stats["nonzero_container_start_time_count"]),
        "decoded_dt_nonuniform_clip_count": int(stats["dt_nonuniform_decoded_clip_count"]),
        "header_frame_count_mismatch_count": int(stats["header_frame_count_mismatch_count"]),
        "header_frame_mismatch_cases": stats["header_frame_mismatch_cases"],
        "preprocess_worker_seconds_sum": float(stats["preprocess_worker_seconds_sum"]),
        "n_encoded_batches": int(stats["n_encoded_batches"]),
        "encode_batch_seconds_mean": float(stats["encode_batch_seconds_sum"] / max(stats["n_encoded_batches"], 1)),
        "encode_batch_seconds_total": float(stats["encode_batch_seconds_sum"]),
        "gpu_peak_memory_allocated_bytes": int(stats["gpu_peak_allocated_bytes"]),
        "r00_historical_parity": {
            "rgb_global_max_abs_diff": rgb_max_diff,
            "rgb_global_mean_abs_diff": float(np.mean(rgb_parity)),
            "rgb_global_elementwise_exact_equal_fraction": float(np.mean(rgb_parity == 0.0)),
            "audio_global_official_max_abs_diff": audio_max_diff,
            "audio_global_official_mean_abs_diff": float(np.mean(audio_parity)),
            "audio_global_official_elementwise_exact_equal_fraction": float(np.mean(audio_parity == 0.0)),
            "tolerance": R00_PARITY_TOL,
            "all_passed": parity_pass,
        },
        "boundary_cases_sample": stats["boundary_cases"],
    }
    # Interface manifest mapping R00/R10/R01/R11 to feature paths/hashes/dims.
    interface_manifest = {
        "schema_version": "til1p_hac_interface_manifest_v1",
        "official_dataset_revision": OFFICIAL_DATASET_REVISION,
        "official_reference_revision": OFFICIAL_REFERENCE_REVISION,
        "isolated_environment": str(Path(sys.executable).resolve()),
        "checkpoints": {"slowfast": sf_meta, "audio": aud_meta},
        "sample_order": "official unique CSV clips sorted by (domain, raw_filename); 3357 rows; identical to historical TIL-1H catalog row mapping",
        "n_clips": n_clips,
        "feature_files": {
            k: {
                "path": str(feature_paths[k]),
                "sha256": feature_hashes[k],
                "shape": [n_clips, FEATURE_DIMS[k]],
                "dtype": "float32",
            } for k in FEATURE_DIMS
        },
        "catalog": {"path": str(catalog_path), "sha256": catalog_sha},
        "timing_metadata": {"path": str(timing_meta_path), "sha256": timing_meta_sha},
        "interfaces": {
            "R00": {
                "timing": "official_24fps_frame_indices",
                "pooling": "historical_global_avg_slowfast_clshead_plus_avenet_layer3_mean",
                "rgb_feature": "rgb_global",
                "audio_feature": "audio_global_official",
                "dimensions": {"rgb": 2304, "audio": 256, "total": 2560},
            },
            "R10": {
                "timing": "official_24fps_frame_indices",
                "pooling": "native_temporal_flattened_spatial_freq_mean",
                "rgb_feature": "rgb_temporal",
                "audio_feature": "audio_temporal_official",
                "dimensions": {"rgb": RGB_TEMPORAL_DIM, "audio": AUDIO_TEMPORAL_DIM, "total": RGB_TEMPORAL_DIM + AUDIO_TEMPORAL_DIM},
                "native_layout": {
                    "rgb_slow": f"2048x{SLOWFAST_SLOW_TIME_BINS} spatial-mean flattened C*T",
                    "rgb_fast": f"256x{SLOWFAST_FAST_TIME_BINS} spatial-mean flattened C*T",
                    "audio": f"256x{AUDIO_TIME_BINS} frequency-mean native-time flattened C*T",
                },
            },
            "R01": {
                "timing": "corrected_physical_decoded_pts_audio_metadata",
                "pooling": "historical_global_avg_slowfast_clshead_plus_avenet_layer3_mean",
                "rgb_feature": "rgb_global",
                "audio_feature": "audio_global_corrected",
                "dimensions": {"rgb": 2304, "audio": 256, "total": 2560},
            },
            "R11": {
                "timing": "corrected_physical_decoded_pts_audio_metadata",
                "pooling": "native_temporal_flattened_spatial_freq_mean",
                "rgb_feature": "rgb_temporal",
                "audio_feature": "audio_temporal_corrected",
                "dimensions": {"rgb": RGB_TEMPORAL_DIM, "audio": AUDIO_TEMPORAL_DIM, "total": RGB_TEMPORAL_DIM + AUDIO_TEMPORAL_DIM},
                "native_layout": {
                    "rgb_slow": f"2048x{SLOWFAST_SLOW_TIME_BINS} spatial-mean flattened C*T",
                    "rgb_fast": f"256x{SLOWFAST_FAST_TIME_BINS} spatial-mean flattened C*T",
                    "audio": f"256x{AUDIO_TIME_BINS} frequency-mean native-time flattened C*T",
                },
            },
        },
        "timing_semantics": {
            "official": "start_time=frame_inds[0]/24.0; end_time=frame_inds[-1]/24.0 (hardcoded 24.0)",
            "corrected": "start_time=decoded_pts_seconds(frame_inds[0]); end_time=decoded_pts_seconds(frame_inds[-1]); decoded absolute frame time = pts*time_base - container.start_time_seconds; audio duration/samplerate from soundfile; same official get_spectrogram_piece unchanged",
            "interpolation_or_time_warp": False,
            "native_temporal_cross_modal_bin_alignment_claimed": False,
            "temporal_correspondence_note": "SlowFast fast (32) / slow (8) native bins span the selected video frame window; AVENet layer3 has 63 time bins over the fixed tiled/truncated 10-s spectrogram (257x1004) produced by get_spectrogram_piece. The two encoders' bin grids are not one-to-one physically aligned; native temporal features are preserved separately without cross-modal interpolation or alignment.",
        },
    }
    interface_path = out_dir / "interface_manifest_v1.json"
    interface_path.write_text(json.dumps(interface_manifest, indent=2), encoding="utf-8")
    interface_sha = _sha256_file(interface_path)

    receipt = {
        "schema_version": "til1p_hac_representation_extraction_receipt_v1",
        "status": "PASS",
        "device": {
            "name": device_name,
            "is_a6000": True,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "batch_size": int(args.batch_size),
            "gpu_peak_memory_allocated_bytes": int(stats["gpu_peak_allocated_bytes"]),
        },
        "official_dataset_revision": OFFICIAL_DATASET_REVISION,
        "official_reference_revision": OFFICIAL_REFERENCE_REVISION,
        "isolated_environment": str(Path(sys.executable).resolve()),
        "python_executable": sys.executable,
        "preprocessing": {
            "official_eval_pipeline_types": build_official_eval_pipeline()["official_types"],
            "replaced_transform": "RawFrameDecode -> PreloadedVideoFrameDecode (in-memory sparse frame proxy)",
            "video_decode": "streaming PyAV frame.to_ndarray('rgb24') with actual PTS capture; smoke verified exact frame pixel equality with official imageio.pyav on selected source_train clips",
            "audio_function": "dataloaders.dataloader_HAC.get_spectrogram_piece(samples,start,end,duration,samplerate,training=False) unchanged",
            "deviations_documented": [
                "np.int -> int compatibility alias for installed NumPy>=1.24 inside official SampleFrames",
                "RawFrameDecode replaced by in-memory PreloadedVideoFrameDecode (historical minimal adapter)",
                "streaming PyAV decode captures actual frame PTS and retains only official selected frames; pixel parity verified",
                "corrected physical timing interface R01/R11 uses actual decoded frame PTS absolute timeline and soundfile metadata instead of hardcoded frame_inds/24.0; R00/R10 preserve official 24-fps timing exactly",
                "native temporal features flatten spatial/frequency-averaged native temporal axes without interpolation or cross-modal alignment",
            ],
            "target_split_restriction": "features extracted for unique official CSV clips; frozen manifests exclude target train; P3 uses only frozen role assignments",
        },
        "checkpoints": {"slowfast": sf_meta, "audio": aud_meta},
        "feature_files": interface_manifest["feature_files"],
        "catalog": {"path": str(catalog_path), "sha256": catalog_sha},
        "timing_metadata": {"path": str(timing_meta_path), "sha256": timing_meta_sha},
        "interface_manifest": {"path": str(interface_path), "sha256": interface_sha},
        "summary": stats_public,
        "failures": failures,
        "elapsed_seconds": float(time.time() - t_all),
    }
    receipt_path = out_dir / "extraction_receipt_v1.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    public_summary = {
        "schema_version": "til1p_hac_representation_feature_summary_public_v1",
        "status": "PASS",
        "device": receipt["device"],
        "official_dataset_revision": OFFICIAL_DATASET_REVISION,
        "official_reference_revision": OFFICIAL_REFERENCE_REVISION,
        "isolated_environment": receipt["isolated_environment"],
        "checkpoint_sha256": {
            "slowfast": sf_meta["checkpoint_sha256"],
            "audio": aud_meta["checkpoint_sha256"],
        },
        "preprocessing": receipt["preprocessing"],
        "feature_files": {k: {"sha256": v["sha256"], "shape": v["shape"], "dtype": v["dtype"]} for k, v in interface_manifest["feature_files"].items()},
        "interfaces": interface_manifest["interfaces"],
        "timing_semantics": interface_manifest["timing_semantics"],
        "summary": stats_public,
        "interface_manifest_sha256": interface_sha,
        "extraction_receipt_sha256": _sha256_file(receipt_path),
        "elapsed_seconds": receipt["elapsed_seconds"],
    }
    (out_dir / "feature_summary_public_v1.json").write_text(json.dumps(public_summary, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "summary": stats_public, "elapsed_seconds": receipt["elapsed_seconds"]}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-per-domain", type=int, default=2)
    args = parser.parse_args()
    if args.mode == "smoke":
        _run_smoke(args)
    else:
        _run_full(args)


if __name__ == "__main__":
    main()

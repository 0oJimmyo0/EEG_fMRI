"""TIL-1H H1.3: Full frozen primary feature extraction for authorized HAC recordings.

Extracts each unique official CSV clip once using adapted official preprocessing + frozen primary encoders:
- RGB: SlowFast R101 global pooled 2304-D (verification checkpoint sha 0dd54025...)
- Audio: AVENet pretrained layer3 feature map mean pooled over spectrotemporal dims 256-D (sha 6d89897c...)

Persists private features/catalog/receipt under acmmm-data/til1h-hac/derived/features_v1/; writes public-safe summary.
No zeros substituted for failures; failures are recorded explicitly as NaN rows + failed status and nonzero exit.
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
    PRIMARY_AUDIO_DIM,
    PRIMARY_SLOWFAST_DIM,
    build_official_eval_pipeline,
    encode_audio_primary,
    encode_slowfast_primary,
    load_avenet_model,
    load_partition_manifest,
    load_slowfast_model,
    preprocess_clip,
)

DEFAULT_OUT_DIR = HAC_ROOT / "derived/features_v1"
PUBLIC_SUMMARY_OUT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results/hac_feature_extraction_summary_v1.json")
OFFICIAL_REVISION = "799cccce4d335a6ff44654ee7d18220802edefb4"
REFERENCE_REVISION = "82180e88b18004c8a21de79c02d7044424b0cbb9"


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
    t0 = time.time()
    try:
        clip_data = preprocess_clip(domain, raw_filename, root=HAC_SPLITS_DIR)
        vmeta = clip_data["video_meta"]
        ameta = clip_data["audio_meta"]
        # Header-only container fps metadata for synchronization audit (does not alter preprocessing).
        fps = None
        try:
            import av
            c = av.open(str(HAC_SPLITS_DIR / domain / "videos" / raw_filename))
            vs = c.streams.video[0]
            fps = float(vs.average_rate) if vs.average_rate is not None else None
            c.close()
        except Exception:
            fps = None
        return {
            "ok": True,
            "domain": domain,
            "raw_filename": raw_filename,
            "video_np": np.asarray(clip_data["video_tensor"].numpy(), dtype=np.float32),
            "audio_np": np.asarray(clip_data["audio_spectrogram"], dtype=np.float32),
            "n_frames": int(vmeta["n_frames"]),
            "video_fps_average_rate": fps,
            "frame_inds_first": int(vmeta["frame_inds"][0]),
            "frame_inds_last": int(vmeta["frame_inds"][-1]),
            "frame_inds_len": int(len(vmeta["frame_inds"])),
            "preprocessed_video_shape": list(vmeta["preprocessed_shape"]),
            "preprocessed_video_dtype": str(vmeta["preprocessed_dtype"]),
            "samplerate": int(ameta["samplerate"]),
            "n_samples": int(ameta["n_samples"]),
            "duration_seconds": float(ameta["duration_seconds"]),
            "start_time_seconds": float(ameta["start_time_seconds_from_frame_inds"]),
            "end_time_seconds": float(ameta["end_time_seconds_from_frame_inds"]),
            "raw_waveform_min": float(ameta["raw_waveform_min"]),
            "raw_waveform_max": float(ameta["raw_waveform_max"]),
            "spectrogram_shape": list(ameta["spectrogram_shape"]),
            "spectrogram_dtype": str(ameta["spectrogram_dtype"]),
            "training_noise": bool(ameta["training_noise"]),
            "preprocess_seconds_worker": float(time.time() - t0),
        }
    except Exception as e:
        return {
            "ok": False,
            "domain": domain,
            "raw_filename": raw_filename,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc()[-3000:],
            "preprocess_seconds_worker": float(time.time() - t0),
        }


def _unique_official_csv_clips(root: Path) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for domain in ("human", "animal", "cartoon"):
        for split in ("train", "test"):
            p = root / "HAC_Splits" / f"HAC_{split}_only_{domain}.csv"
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--public-summary", default=str(PUBLIC_SUMMARY_OUT))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Full HAC feature extraction requires CUDA A6000 device")
    device_name = torch.cuda.get_device_name(0)
    if "A6000" not in device_name:
        raise RuntimeError(f"Expected A6000, got {device_name}")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.reset_peak_memory_stats()

    manifest = load_partition_manifest(Path(MANIFEST_PATH))
    group_lookup = _group_lookup_from_manifest(manifest)
    clips = _unique_official_csv_clips(HAC_ROOT)
    if args.limit:
        clips = clips[: args.limit]
    for r in clips:
        key = (r["domain"], r["raw_filename"])
        if key not in group_lookup:
            # Excluded official-train rows or unlisted files: ensure manifest either includes or explicitly excludes.
            raise KeyError(f"Clip missing from manifest/exclusions: {key}")
        r["group_id"] = group_lookup[key]
    n_clips = len(clips)
    print(f"Starting extraction: {n_clips} unique official CSV clips, batch_size={args.batch_size}, workers={args.cpu_workers}, device={device_name}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sf_model, sf_meta = load_slowfast_model(device)
    aud_model, aud_meta = load_avenet_model(device)
    pipeline_bundle = build_official_eval_pipeline()

    rgb_features = np.full((n_clips, PRIMARY_SLOWFAST_DIM), np.nan, dtype=np.float32)
    audio_features = np.full((n_clips, PRIMARY_AUDIO_DIM), np.nan, dtype=np.float32)
    catalog_rows: list[dict[str, Any] | None] = [None] * n_clips
    failures: list[dict[str, Any]] = []

    per_clip_stats = {
        "samplerates": {},
        "video_fps_values": [],
        "n_frames_min": None,
        "n_frames_max": None,
        "duration_min": None,
        "duration_max": None,
        "start_time_min": None,
        "start_time_max": None,
        "end_time_min": None,
        "end_time_max": None,
        "end_gt_duration_count": 0,
        "raw_waveform_min": None,
        "raw_waveform_max": None,
        "video_fps_missing": 0,
        "frame_inds_len_values": set(),
        "preprocessed_video_shape_values": set(),
        "spectrogram_shape_values": set(),
        "training_noise_true_count": 0,
        "preprocess_worker_seconds_sum": 0.0,
    }

    def _update_stats(res: dict[str, Any]) -> None:
        st = per_clip_stats
        sr = str(res["samplerate"])
        st["samplerates"][sr] = st["samplerates"].get(sr, 0) + 1
        if res.get("video_fps_average_rate") is None:
            st["video_fps_missing"] += 1
        else:
            st["video_fps_values"].append(float(res["video_fps_average_rate"]))
        nf = int(res["n_frames"])
        st["n_frames_min"] = nf if st["n_frames_min"] is None else min(st["n_frames_min"], nf)
        st["n_frames_max"] = nf if st["n_frames_max"] is None else max(st["n_frames_max"], nf)
        dur = float(res["duration_seconds"])
        st["duration_min"] = dur if st["duration_min"] is None else min(st["duration_min"], dur)
        st["duration_max"] = dur if st["duration_max"] is None else max(st["duration_max"], dur)
        stt, ent = float(res["start_time_seconds"]), float(res["end_time_seconds"])
        st["start_time_min"] = stt if st["start_time_min"] is None else min(st["start_time_min"], stt)
        st["start_time_max"] = stt if st["start_time_max"] is None else max(st["start_time_max"], stt)
        st["end_time_min"] = ent if st["end_time_min"] is None else min(st["end_time_min"], ent)
        st["end_time_max"] = ent if st["end_time_max"] is None else max(st["end_time_max"], ent)
        if ent > dur + 1e-12:
            st["end_gt_duration_count"] += 1
        wmin, wmax = float(res["raw_waveform_min"]), float(res["raw_waveform_max"])
        st["raw_waveform_min"] = wmin if st["raw_waveform_min"] is None else min(st["raw_waveform_min"], wmin)
        st["raw_waveform_max"] = wmax if st["raw_waveform_max"] is None else max(st["raw_waveform_max"], wmax)
        st["frame_inds_len_values"].add(int(res["frame_inds_len"]))
        st["preprocessed_video_shape_values"].add(tuple(res["preprocessed_video_shape"]))
        st["spectrogram_shape_values"].add(tuple(res["spectrogram_shape"]))
        if res["training_noise"]:
            st["training_noise_true_count"] += 1
        st["preprocess_worker_seconds_sum"] += float(res["preprocess_seconds_worker"])

    t_all = time.time()
    ctx = multiprocessing.get_context("spawn")
    tasks = ((r["domain"], r["raw_filename"]) for r in clips)
    n_encoded_batches = 0
    encode_times: list[float] = []
    gpu_peak_alloc = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.cpu_workers, mp_context=ctx) as pool:
        pending: deque[tuple[int, concurrent.futures.Future]] = deque()
        next_idx = 0

        def _submit_until(max_pending: int) -> None:
            nonlocal next_idx
            while next_idx < n_clips and len(pending) < max_pending:
                dom, fn = clips[next_idx]["domain"], clips[next_idx]["raw_filename"]
                fut = pool.submit(_worker_preprocess, (dom, fn))
                pending.append((next_idx, fut))
                next_idx += 1

        batch_rows: list[tuple[int, dict[str, Any]]] = []

        def _flush_batch() -> None:
            nonlocal n_encoded_batches, gpu_peak_alloc
            if not batch_rows:
                return
            t_enc = time.time()
            try:
                video_batch = np.stack([item["video_np"][0] for _, item in batch_rows], axis=0).astype(np.float32, copy=False)
                spec_batch_np = np.stack([item["audio_np"] for _, item in batch_rows], axis=0).astype(np.float32, copy=False)
                video_t = torch.from_numpy(video_batch).to(device, non_blocking=False).contiguous()
                spec_t = torch.from_numpy(spec_batch_np).to(device, non_blocking=False).unsqueeze(1).contiguous()
                out_sf = encode_slowfast_primary(sf_model, video_t)
                out_au = encode_audio_primary(aud_model, spec_t)
                rgb_batch = out_sf["pooled"].detach().cpu().numpy().astype(np.float32, copy=True)
                aud_batch = out_au["pooled"].detach().cpu().numpy().astype(np.float32, copy=True)
                if rgb_batch.shape != (len(batch_rows), PRIMARY_SLOWFAST_DIM) or aud_batch.shape != (len(batch_rows), PRIMARY_AUDIO_DIM):
                    raise RuntimeError(f"Unexpected batch feature shapes {rgb_batch.shape} {aud_batch.shape}")
                if not np.all(np.isfinite(rgb_batch)) or not np.all(np.isfinite(aud_batch)):
                    raise RuntimeError("Non-finite feature outputs in batch")
                for j, (idx, item) in enumerate(batch_rows):
                    rgb_features[idx] = rgb_batch[j]
                    audio_features[idx] = aud_batch[j]
                    catalog_rows[idx] = {
                        "row_index": int(idx),
                        "sample_id": f"HAC::{item['domain']}::{item['raw_filename']}",
                        "domain": item["domain"],
                        "raw_filename": item["raw_filename"],
                        "raw_filename_sha256": _sha256_bytes(item["raw_filename"].encode("utf-8")),
                        "label": int(clips[idx]["label"]),
                        "labels_all_official_splits": clips[idx]["labels"],
                        "official_splits": clips[idx]["official_splits"],
                        "group_id_sha256": _sha256_bytes(clips[idx]["group_id"].encode("utf-8")),
                        "video_path": f"{item['domain']}/videos/{item['raw_filename']}",
                        "audio_path": f"{item['domain']}/audio/{item['raw_filename'][:-4]}.wav",
                        "n_frames": int(item["n_frames"]),
                        "video_fps_average_rate": item["video_fps_average_rate"],
                        "frame_inds_first": int(item["frame_inds_first"]),
                        "frame_inds_last": int(item["frame_inds_last"]),
                        "frame_inds_len": int(item["frame_inds_len"]),
                        "samplerate": int(item["samplerate"]),
                        "duration_seconds": float(item["duration_seconds"]),
                        "start_time_seconds": float(item["start_time_seconds"]),
                        "end_time_seconds": float(item["end_time_seconds"]),
                        "rgb_shape": [PRIMARY_SLOWFAST_DIM],
                        "rgb_dtype": "float32",
                        "audio_shape": [PRIMARY_AUDIO_DIM],
                        "audio_dtype": "float32",
                        "rgb_feature_row_sha256": _sha256_bytes(rgb_batch[j].tobytes()),
                        "audio_feature_row_sha256": _sha256_bytes(aud_batch[j].tobytes()),
                        "extraction_status": "ok",
                        "error": None,
                    }
                if torch.cuda.is_available():
                    gpu_peak_alloc = max(gpu_peak_alloc, int(torch.cuda.max_memory_allocated()))
                n_encoded_batches += 1
            except Exception as e:
                # Record batch failure for every affected clip; do not substitute zeros.
                for idx, item in batch_rows:
                    failures.append({
                        "row_index": int(idx),
                        "domain": item["domain"],
                        "raw_filename": item["raw_filename"],
                        "error": f"encode_batch_error: {type(e).__name__}: {e}",
                        "traceback": traceback.format_exc()[-3000:],
                    })
                    catalog_rows[idx] = {
                        "row_index": int(idx),
                        "sample_id": f"HAC::{item['domain']}::{item['raw_filename']}",
                        "domain": item["domain"],
                        "raw_filename": item["raw_filename"],
                        "label": int(clips[idx]["label"]),
                        "official_splits": clips[idx]["official_splits"],
                        "extraction_status": "failed",
                        "error": f"encode_batch_error: {type(e).__name__}: {e}",
                        "rgb_shape": [PRIMARY_SLOWFAST_DIM],
                        "rgb_dtype": "float32",
                        "audio_shape": [PRIMARY_AUDIO_DIM],
                        "audio_dtype": "float32",
                    }
            finally:
                encode_times.append(time.time() - t_enc)
                batch_rows.clear()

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
                    _flush_batch()
            else:
                failures.append({
                    "row_index": int(idx),
                    "domain": item["domain"],
                    "raw_filename": item["raw_filename"],
                    "error": item["error"],
                    "traceback": item.get("traceback", ""),
                })
                catalog_rows[idx] = {
                    "row_index": int(idx),
                    "sample_id": f"HAC::{item['domain']}::{item['raw_filename']}",
                    "domain": item["domain"],
                    "raw_filename": item["raw_filename"],
                    "label": int(clips[idx]["label"]),
                    "official_splits": clips[idx]["official_splits"],
                    "extraction_status": "failed",
                    "error": item["error"],
                    "rgb_shape": [PRIMARY_SLOWFAST_DIM],
                    "rgb_dtype": "float32",
                    "audio_shape": [PRIMARY_AUDIO_DIM],
                    "audio_dtype": "float32",
                }
            processed += 1
            if processed % 50 == 0 or processed == n_clips:
                print(
                    f"[extract] processed {processed}/{n_clips} ok_batches={n_encoded_batches} failures={len(failures)} "
                    f"elapsed={time.time()-t_all:.1f}s",
                    flush=True,
                )
        _flush_batch()

    if len(failures) != 0:
        # Ensure NaN rows remain NaN (never zero-substituted)
        pass

    t_save = time.time()
    rgb_path = out_dir / "features_rgb_slowfast_r101_global_2304_v1.npy"
    aud_path = out_dir / "features_audio_avenet_layer3_mean_256_v1.npy"
    np.save(rgb_path, rgb_features)
    np.save(aud_path, audio_features)
    rgb_sha = _sha256_file(rgb_path)
    aud_sha = _sha256_file(aud_path)

    # Public-safe catalog uses hashed identifiers only; private catalog retains sample ids for manifest mapping.
    public_catalog_rows = []
    for row in catalog_rows:
        if row is None:
            raise RuntimeError("Missing catalog row after extraction")
        public_row = {
            "row_index": row["row_index"],
            "sample_id_sha256": _sha256_bytes(str(row["sample_id"]).encode("utf-8")),
            "domain": row["domain"],
            "label": row.get("label"),
            "group_id_sha256": row.get("group_id_sha256"),
            "rgb_feature_row_sha256": row.get("rgb_feature_row_sha256"),
            "audio_feature_row_sha256": row.get("audio_feature_row_sha256"),
            "extraction_status": row["extraction_status"],
        }
        public_catalog_rows.append(public_row)
    catalog_private = {
        "schema_version": "til1h_hac_feature_catalog_v1",
        "rows": catalog_rows,
    }
    catalog_public = {
        "schema_version": "til1h_hac_feature_catalog_public_v1",
        "rows": public_catalog_rows,
    }
    catalog_path = out_dir / "feature_catalog_v1.json"
    catalog_public_path = out_dir / "feature_catalog_public_v1.json"
    catalog_path.write_text(json.dumps(catalog_private, indent=2), encoding="utf-8")
    catalog_public_path.write_text(json.dumps(catalog_public, indent=2), encoding="utf-8")
    catalog_sha = _sha256_file(catalog_path)

    fps_vals = per_clip_stats["video_fps_values"]
    unique_fps_rounded = sorted({round(x, 6) for x in fps_vals})
    fps24_count = sum(1 for x in fps_vals if abs(x - 24.0) <= 1e-3)
    fps_dist_top = {}
    if fps_vals:
        vals, counts = np.unique(np.round(np.asarray(fps_vals, dtype=np.float64), 4), return_counts=True)
        order = np.argsort(-counts)[:10]
        fps_dist_top = {str(float(vals[i])): int(counts[i]) for i in order}
    stats_public = {
        "n_clips": n_clips,
        "n_ok": int(n_clips - len(failures)),
        "n_failed": len(failures),
        "rgb_feature_shape": [n_clips, PRIMARY_SLOWFAST_DIM],
        "rgb_feature_dtype": "float32",
        "audio_feature_shape": [n_clips, PRIMARY_AUDIO_DIM],
        "audio_feature_dtype": "float32",
        "samplerate_counts": per_clip_stats["samplerates"],
        "audio_durations_min_max": [per_clip_stats["duration_min"], per_clip_stats["duration_max"]],
        "video_n_frames_min_max": [per_clip_stats["n_frames_min"], per_clip_stats["n_frames_max"]],
        "video_fps_n_present": len(fps_vals),
        "video_fps_n_missing": per_clip_stats["video_fps_missing"],
        "video_fps_exactly_24_count": fps24_count,
        "video_fps_exactly_24_fraction": float(fps24_count / max(len(fps_vals), 1)),
        "video_fps_distinct_rounded_count": len(unique_fps_rounded),
        "video_fps_top_values": fps_dist_top,
        "audio_start_time_min_max": [per_clip_stats["start_time_min"], per_clip_stats["start_time_max"]],
        "audio_end_time_min_max": [per_clip_stats["end_time_min"], per_clip_stats["end_time_max"]],
        "audio_end_time_gt_duration_count": int(per_clip_stats["end_gt_duration_count"]),
        "raw_waveform_min_max": [per_clip_stats["raw_waveform_min"], per_clip_stats["raw_waveform_max"]],
        "frame_inds_len_values": sorted(int(x) for x in per_clip_stats["frame_inds_len_values"]),
        "preprocessed_video_shape_values": sorted([list(x) for x in per_clip_stats["preprocessed_video_shape_values"]]),
        "spectrogram_shape_values": sorted([list(x) for x in per_clip_stats["spectrogram_shape_values"]]),
        "training_noise_true_count": int(per_clip_stats["training_noise_true_count"]),
        "preprocess_worker_seconds_sum": float(per_clip_stats["preprocess_worker_seconds_sum"]),
        "n_encoded_batches": int(n_encoded_batches),
        "encode_batch_seconds_mean": float(np.mean(encode_times)) if encode_times else None,
        "encode_batch_seconds_total": float(np.sum(encode_times)) if encode_times else None,
        "gpu_peak_memory_allocated_bytes": int(gpu_peak_alloc),
    }
    receipt_private = {
        "schema_version": "til1h_hac_extraction_receipt_v1",
        "status": "PASS" if len(failures) == 0 else "FAILED_WITH_FAILURES",
        "official_dataset_revision": OFFICIAL_REVISION,
        "official_reference_revision": REFERENCE_REVISION,
        "isolated_environment": str(Path(sys.executable).resolve()),
        "python_executable": sys.executable,
        "device": {
            "name": device_name,
            "is_a6000": True,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "batch_size": args.batch_size,
        },
        "preprocessing_config": {
            "official_eval_pipeline_types": pipeline_bundle["official_types"],
            "adapted_val_pipeline": pipeline_bundle["adapted_val_pipeline"],
            "replaced_transform": pipeline_bundle["replaced_transform"],
            "audio_function": "dataloaders.dataloader_HAC.get_spectrogram_piece(samples,start_time,end_time,duration,samplerate,training=False)",
            "video_loading": "imageio.v3.imread(..., plugin='pyav') full frame decode following official dataloader_HAC",
            "official_timing_assumption": "start_time=frame_inds[0]/24.0, end_time=frame_inds[-1]/24.0; NOTE native video frame rates vary and official code hardcodes 24.0",
            "training_noise": False,
            "target_split_restriction": "features extracted for unique official CSV clips; frozen manifests exclude target train and source-train overlap rows",
        },
        "models": {"slowfast": sf_meta, "audio": aud_meta},
        "feature_files": {
            "rgb_npy_path": str(rgb_path),
            "rgb_npy_sha256": rgb_sha,
            "audio_npy_path": str(aud_path),
            "audio_npy_sha256": aud_sha,
            "catalog_path": str(catalog_path),
            "catalog_sha256": catalog_sha,
        },
        "summary": stats_public,
        "failures": failures,
        "elapsed_seconds": float(time.time() - t_all),
    }
    receipt_path = out_dir / "extraction_receipt_v1.json"
    receipt_path.write_text(json.dumps(receipt_private, indent=2), encoding="utf-8")
    public_summary = {
        "schema_version": "til1h_hac_feature_extraction_summary_v1",
        "status": receipt_private["status"],
        "official_dataset_revision": OFFICIAL_REVISION,
        "official_reference_revision": REFERENCE_REVISION,
        **stats_public,
        "rgb_npy_sha256": rgb_sha,
        "audio_npy_sha256": aud_sha,
        "slowfast_checkpoint_sha256": sf_meta["checkpoint_sha256"],
        "audio_checkpoint_sha256": aud_meta["checkpoint_sha256"],
        "elapsed_seconds": float(time.time() - t_all),
    }
    Path(args.public_summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.public_summary).write_text(json.dumps(public_summary, indent=2), encoding="utf-8")
    print(json.dumps({"status": receipt_private["status"], "n_ok": n_clips - len(failures), "n_failed": len(failures), "elapsed": receipt_private["elapsed_seconds"], "summary": stats_public}, indent=2), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

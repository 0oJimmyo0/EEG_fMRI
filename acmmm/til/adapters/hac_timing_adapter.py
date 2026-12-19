"""TIL-1P P2 versioned HAC timing and native-temporal representation adapter.

Reuses the pinned official HAC preprocessing/encoders and the historical minimal compatibility
adapter (`hac_adapter.py`) without modifying historical files. New behavior is isolated here:
- Decode actual video frame presentation timestamps (PTS) in one streaming PyAV pass.
- Official timing (R00/R10): audio slice times = frame_inds / 24.0 exactly historical semantics.
- Corrected physical timing (R01/R11): audio slice times = actual decoded absolute PTS seconds of
  the first and last selected video frames relative to the container timeline origin, with real
  audio samplerate/duration from soundfile; same official get_spectrogram_piece function unchanged.
- Native temporal features (R10/R11): spatial/frequency-averaged native encoder temporal axes
  flattened without any temporal interpolation or cross-modal alignment.
"""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from acmmm.til.adapters import hac_adapter as base

HAC_SPLITS_DIR = base.HAC_SPLITS_DIR
MMDG_ACT_ROOT = base.MMDG_ACT_ROOT
PRIMARY_SLOWFAST_DIM = base.PRIMARY_SLOWFAST_DIM
PRIMARY_AUDIO_DIM = base.PRIMARY_AUDIO_DIM
RGB_TEMPORAL_DIM = 24576  # 2048*8 slow + 256*32 fast
AUDIO_TEMPORAL_DIM = 16128  # 256*63 (frequency averaged, native time axis preserved)
SLOWFAST_SLOW_TIME_BINS = 8
SLOWFAST_FAST_TIME_BINS = 32
AUDIO_TIME_BINS = 63
AUDIO_FREQ_BINS = 17


class SparseFramesProxy:
    """Map-like frame accessor for the official PreloadedVideoFrameDecode transform."""

    def __init__(self, frames_by_index: dict[int, np.ndarray]) -> None:
        self._frames = frames_by_index

    def __getitem__(self, index: int) -> np.ndarray:
        return self._frames[int(index)]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def required_frame_indices_official(frame_num: int) -> np.ndarray:
    """Deterministic official SampleFrames test-mode indices (clip_len=32, interval=2, num_clips=1)."""
    if frame_num < 2:
        raise ValueError(f"Invalid frame count {frame_num}")
    total_frames = (frame_num - 1) - 0
    ori_clip_len = 32 * 2
    if total_frames > ori_clip_len - 1:
        avg_interval = (total_frames - ori_clip_len + 1) / 1.0
        offset = int(avg_interval / 2.0)
    else:
        offset = 0
    inds = offset + np.arange(32, dtype=np.int64) * 2
    return np.mod(inds, total_frames).astype(np.int64)


def _open_header(video_path: Path) -> dict[str, Any]:
    import av

    with av.open(str(video_path)) as container:
        if len(container.streams.video) != 1:
            raise RuntimeError(f"Expected exactly one video stream: {video_path}")
        st = container.streams.video[0]
        header_frames = int(st.frames) if st.frames is not None else None
        if not header_frames or header_frames < 2:
            raise RuntimeError(f"Missing/invalid header frame count {header_frames} for {video_path}")
        container_origin = 0.0 if container.start_time is None else float(container.start_time) / 1_000_000.0
        return {
            "header_frames": header_frames,
            "average_rate": float(st.average_rate) if st.average_rate is not None else None,
            "base_rate": float(st.base_rate) if st.base_rate is not None else None,
            "guessed_rate": float(st.guessed_rate) if st.guessed_rate is not None else None,
            "time_base": str(st.time_base),
            "stream_start_time": int(st.start_time) if st.start_time is not None else None,
            "container_start_time_seconds": float(container_origin),
            "container_duration_microseconds": int(container.duration) if container.duration is not None else None,
            "n_streams": len(container.streams),
        }


def decode_video_selected_frames(video_path: Path, needed_indices: np.ndarray) -> tuple[dict[int, np.ndarray], np.ndarray, dict[str, Any]]:
    """Streaming PyAV decode: capture actual PTS for every frame and RGB arrays only for needed indices."""
    import av

    needed = {int(x) for x in needed_indices.tolist()}
    with av.open(str(video_path)) as container:
        if len(container.streams.video) != 1:
            raise RuntimeError(f"Expected exactly one video stream: {video_path}")
        st = container.streams.video[0]
        header_frames = int(st.frames) if st.frames is not None else None
        if not header_frames or header_frames < 2:
            raise RuntimeError(f"Missing/invalid header frame count for {video_path}")
        predicted = required_frame_indices_official(header_frames)
        if not set(predicted.tolist()).issubset(needed):
            raise RuntimeError("Needed frame indices do not cover official selected frames")
        origin = 0.0 if container.start_time is None else float(container.start_time) / 1_000_000.0
        st_time_base_str = str(st.time_base)
        st_start_time = int(st.start_time) if st.start_time is not None else None
        st_avg_rate = float(st.average_rate) if st.average_rate is not None else None
        st_base_rate = float(st.base_rate) if st.base_rate is not None else None
        st_guessed_rate = float(st.guessed_rate) if st.guessed_rate is not None else None
        n_streams = len(container.streams)
        frames_by_idx: dict[int, np.ndarray] = {}
        times: list[float] = []
        pts_list: list[int] = []
        n_decoded = 0
        for frame in container.decode(st):
            if frame.pts is None:
                raise RuntimeError(f"Decoded frame without PTS in {video_path}")
            pts = int(frame.pts)
            t = float(pts * frame.time_base) - origin
            pts_list.append(pts)
            times.append(t)
            if n_decoded in needed:
                arr = frame.to_ndarray(format="rgb24")
                if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
                    raise RuntimeError(f"Unexpected decoded frame array {arr.shape} {arr.dtype}")
                frames_by_idx[n_decoded] = arr
            n_decoded += 1
    if len(times) < 2:
        raise RuntimeError(f"Insufficient decoded frames for {video_path}")
    times_arr = np.asarray(times, dtype=np.float64)
    if not np.all(np.isfinite(times_arr)):
        raise RuntimeError(f"Non-finite decoded timestamps for {video_path}")
    diffs = np.diff(times_arr)
    if float(np.min(diffs)) < -1e-9:
        raise RuntimeError(f"Non-monotonic video frame timestamps for {video_path}: min dt {np.min(diffs)}")
    missing = needed - set(frames_by_idx.keys())
    zero_padded_indices: list[int] = []
    if missing:
        # imageio.v3 pyav plugin allocates an output array sized by stream header frames; when the
        # decoder yields fewer frames, trailing entries remain zero-filled (observed deterministically
        # on e.g. animal/drinking_105.mp4: header 322, decoded 320, two trailing zero frames). Match
        # that exact historical R00 frame array contract when selected indices fall on trailing slots.
        if n_decoded != header_frames:
            template_shape = None
            if frames_by_idx:
                template_shape = next(iter(frames_by_idx.values())).shape
            else:
                # Convert first decoded frame shape from stream metadata (not available here if not stored);
                # all current official selections are central and use decoded frames, so fail if no template.
                raise RuntimeError(f"Zero-padding needed for {video_path} but no decoded frame template available")
            for idx in sorted(missing):
                if idx < 0 or idx >= header_frames:
                    raise RuntimeError(f"Needed frame index out of header range: {idx} for {video_path}")
                frames_by_idx[int(idx)] = np.zeros(template_shape, dtype=np.uint8)
                zero_padded_indices.append(int(idx))
        else:
            raise RuntimeError(f"Missing needed decoded frames {sorted(missing)[:5]} for {video_path}")
    meta = {
        "video_path": str(video_path),
        "n_frames_decoded": int(n_decoded),
        "n_frames_header": int(header_frames),
        "header_frame_count_mismatch": bool(n_decoded != header_frames),
        "zero_padded_frame_indices": zero_padded_indices,
        "pts_first": int(pts_list[0]),
        "pts_last": int(pts_list[-1]),
        "decoded_time_first_seconds": float(times_arr[0]),
        "decoded_time_last_seconds": float(times_arr[-1]),
        "dt_min_seconds": float(np.min(diffs)),
        "dt_max_seconds": float(np.max(diffs)),
        "dt_unique_rounded_count": int(len(np.unique(np.round(diffs, 6)))),
        "time_base": st_time_base_str,
        "stream_start_time": st_start_time,
        "container_start_time_seconds": float(origin),
        "average_rate": st_avg_rate,
        "base_rate": st_base_rate,
        "guessed_rate": st_guessed_rate,
        "n_streams": n_streams,
    }
    return frames_by_idx, times_arr, meta


def preprocess_clip_with_timing(
    domain: str,
    raw_filename: str,
    *,
    root: Path = HAC_SPLITS_DIR,
) -> dict[str, Any]:
    """Prepare official video tensor plus official/corrected audio spectrograms with private timing metadata."""
    t0 = time.time()
    video_path = root / domain / "videos" / raw_filename
    audio_path = root / domain / "audio" / (raw_filename[:-4] + ".wav")
    header = _open_header(video_path)
    frame_num = header["header_frames"]
    predicted_inds = required_frame_indices_official(frame_num)
    frames_by_idx, times_arr, vmeta = decode_video_selected_frames(video_path, np.unique(predicted_inds))

    bundle = base.build_official_eval_pipeline()
    cfg = bundle["cfg"]
    start_frame = 0
    end_frame = frame_num - 1
    data = dict(
        frame_dir=str(video_path),
        total_frames=end_frame - start_frame,
        label=-1,
        start_index=cfg.data.val.get("start_index", start_frame),
        video=SparseFramesProxy(frames_by_idx),
        frame_num=frame_num,
        filename_tmpl=cfg.data.val.get("filename_tmpl", "{:06}.jpg"),
        modality=cfg.data.val.get("modality", "RGB"),
    )
    out, frame_inds_captured = base._run_transforms(bundle["transforms"], data, capture_frame_inds=True)
    if frame_inds_captured is None:
        raise RuntimeError(f"Official SampleFrames did not produce frame_inds for {raw_filename}")
    frame_inds = np.asarray(frame_inds_captured, dtype=np.int64)
    if not np.array_equal(frame_inds, predicted_inds):
        raise RuntimeError(f"Frame index prediction mismatch for {raw_filename}: {frame_inds[:5]} vs {predicted_inds[:5]}")
    imgs = out["imgs"]
    if tuple(imgs.shape) != (1, 3, 32, 224, 224):
        raise RuntimeError(f"Unexpected preprocessed video tensor shape {tuple(imgs.shape)}")
    if not bool(torch.all(torch.isfinite(imgs)).item()):
        raise RuntimeError(f"Non-finite preprocessed video tensor for {raw_filename}")

    # Timing semantics: selected frame indices and actual decoded timestamps.
    official_start = float(frame_inds[0] / 24.0)
    official_end = float(frame_inds[-1] / 24.0)
    if int(np.max(frame_inds)) >= len(times_arr):
        raise RuntimeError(
            f"Selected frame index {int(np.max(frame_inds))} exceeds decoded timestamp count {len(times_arr)} for {raw_filename}"
        )
    selected_times = times_arr[frame_inds]
    corrected_start = float(selected_times[0])
    corrected_end = float(selected_times[-1])
    if abs(corrected_start) < 1e-12:
        corrected_start = 0.0
    if not (np.isfinite(corrected_start) and np.isfinite(corrected_end)):
        raise RuntimeError(f"Non-finite corrected timing for {raw_filename}")
    if corrected_start < -1e-9 or corrected_end < corrected_start - 1e-9:
        raise RuntimeError(
            f"Invalid corrected timing for {raw_filename}: start={corrected_start} end={corrected_end}"
        )

    # Audio: read actual samples/samplerate once; reuse official get_spectrogram_piece unchanged.
    if str(MMDG_ACT_ROOT) not in sys.path:
        sys.path.insert(0, str(MMDG_ACT_ROOT))
    import soundfile as sf
    from dataloaders.dataloader_HAC import get_spectrogram_piece

    samples, samplerate = sf.read(str(audio_path))
    if samples.ndim != 1:
        raise RuntimeError(f"Expected mono audio for {raw_filename}, got shape {samples.shape}")
    n_samples = int(len(samples))
    samplerate = int(samplerate)
    duration = float(n_samples / float(samplerate))
    official_spec = get_spectrogram_piece(samples, official_start, official_end, duration, samplerate, training=False)
    corrected_spec = get_spectrogram_piece(samples, corrected_start, corrected_end, duration, samplerate, training=False)
    official_spec = np.asarray(official_spec, dtype=np.float32)
    corrected_spec = np.asarray(corrected_spec, dtype=np.float32)
    if official_spec.shape != (257, 1004) or corrected_spec.shape != (257, 1004):
        raise RuntimeError(f"Unexpected spectrogram shapes {official_spec.shape} {corrected_spec.shape}")
    if not np.all(np.isfinite(official_spec)) or not np.all(np.isfinite(corrected_spec)):
        raise RuntimeError(f"Non-finite spectrogram for {raw_filename}")

    def _sample_idx(t: float) -> int:
        return int(np.round(t / duration * n_samples))

    audio_meta = {
        "audio_path": str(audio_path),
        "samplerate": int(samplerate),
        "n_samples": int(n_samples),
        "duration_seconds": float(duration),
        "official_start_seconds": float(official_start),
        "official_end_seconds": float(official_end),
        "corrected_start_seconds": float(corrected_start),
        "corrected_end_seconds": float(corrected_end),
        "official_start_sample_idx": _sample_idx(official_start),
        "official_end_sample_idx": _sample_idx(official_end),
        "corrected_start_sample_idx": _sample_idx(corrected_start),
        "corrected_end_sample_idx": _sample_idx(corrected_end),
        "official_end_gt_duration": bool(official_end > duration + 1e-12),
        "corrected_end_gt_duration": bool(corrected_end > duration + 1e-12),
        "corrected_start_ge_end": bool(corrected_start >= corrected_end),
        "official_start_ge_end": bool(official_start >= official_end),
        "spectrogram_dtype": str(official_spec.dtype),
        "spectrogram_shape": list(official_spec.shape),
        "training_noise": False,
    }
    timing_meta = {
        **header,
        **vmeta,
        "domain": domain,
        "raw_filename": raw_filename,
        "video_path": str(video_path),
        "frame_inds": [int(x) for x in frame_inds.tolist()],
        "frame_inds_first": int(frame_inds[0]),
        "frame_inds_last": int(frame_inds[-1]),
        "frame_inds_len": int(len(frame_inds)),
        "selected_frame_times_seconds": [float(x) for x in selected_times.tolist()],
        "selected_frame_times_first_seconds": float(selected_times[0]),
        "selected_frame_times_last_seconds": float(selected_times[-1]),
        "selected_frame_times_span_seconds": float(selected_times[-1] - selected_times[0]),
        "selected_frame_times_min_dt_seconds": float(np.min(np.diff(selected_times))) if len(selected_times) > 1 else 0.0,
        "selected_frame_times_max_dt_seconds": float(np.max(np.diff(selected_times))) if len(selected_times) > 1 else 0.0,
        "official_timing_start_seconds": float(official_start),
        "official_timing_end_seconds": float(official_end),
        "corrected_timing_start_seconds": float(corrected_start),
        "corrected_timing_end_seconds": float(corrected_end),
        "corrected_minus_official_start_seconds": float(corrected_start - official_start),
        "corrected_minus_official_end_seconds": float(corrected_end - official_end),
        "preprocess_seconds_worker": float(time.time() - t0),
    }
    return {
        "video_tensor": imgs,
        "official_spectrogram": official_spec,
        "corrected_spectrogram": corrected_spec,
        "timing_meta": timing_meta,
        "audio_meta": audio_meta,
    }


def encode_representation_batch(
    sf_model: Any,
    aud_model: Any,
    video_batch_np: np.ndarray,
    spec_official_batch_np: np.ndarray,
    spec_corrected_batch_np: np.ndarray,
    device: Any,
) -> dict[str, np.ndarray]:
    """Frozen deterministic forward producing global and native-temporal R00/R10/R01/R11 features."""
    B = int(video_batch_np.shape[0])
    if tuple(video_batch_np.shape) != (B, 3, 32, 224, 224):
        raise RuntimeError(f"Unexpected video batch shape {video_batch_np.shape}")
    if tuple(spec_official_batch_np.shape) != (B, 257, 1004):
        raise RuntimeError(f"Unexpected official spectrogram batch shape {spec_official_batch_np.shape}")
    if tuple(spec_corrected_batch_np.shape) != (B, 257, 1004):
        raise RuntimeError(f"Unexpected corrected spectrogram batch shape {spec_corrected_batch_np.shape}")
    video_t = torch.from_numpy(video_batch_np).to(device).contiguous()
    spec_off_t = torch.from_numpy(spec_official_batch_np).to(device).contiguous().unsqueeze(1)
    spec_cor_t = torch.from_numpy(spec_corrected_batch_np).to(device).contiguous().unsqueeze(1)
    with torch.no_grad():
        x_slow, x_fast = sf_model.backbone(video_t)
        if tuple(x_slow.shape) != (B, 2048, SLOWFAST_SLOW_TIME_BINS, 7, 7):
            raise RuntimeError(f"Unexpected SlowFast x_slow shape {tuple(x_slow.shape)}")
        if tuple(x_fast.shape) != (B, 256, SLOWFAST_FAST_TIME_BINS, 7, 7):
            raise RuntimeError(f"Unexpected SlowFast x_fast shape {tuple(x_fast.shape)}")
        rgb_global = torch.cat(
            [sf_model.cls_head.avg_pool(x_slow).flatten(1), sf_model.cls_head.avg_pool(x_fast).flatten(1)],
            dim=1,
        )
        slow_spatial_mean = x_slow.mean(dim=(3, 4)).reshape(B, -1)
        fast_spatial_mean = x_fast.mean(dim=(3, 4)).reshape(B, -1)
        rgb_temporal = torch.cat([slow_spatial_mean, fast_spatial_mean], dim=1)
        if tuple(rgb_global.shape) != (B, PRIMARY_SLOWFAST_DIM):
            raise RuntimeError(f"Unexpected RGB global shape {tuple(rgb_global.shape)}")
        if tuple(rgb_temporal.shape) != (B, RGB_TEMPORAL_DIM):
            raise RuntimeError(f"Unexpected RGB temporal shape {tuple(rgb_temporal.shape)}")
        # Provenance identities: global pooling is mean over native temporal axes.
        global_vs_mean_slow = float(torch.max(torch.abs(rgb_global[:, :2048] - x_slow.mean(dim=(2, 3, 4)))).item())
        global_vs_mean_fast = float(torch.max(torch.abs(rgb_global[:, 2048:] - x_fast.mean(dim=(2, 3, 4)))).item())
        if max(global_vs_mean_slow, global_vs_mean_fast) > 1e-4:
            raise RuntimeError(f"RGB global/native-temporal pooling identity mismatch {global_vs_mean_slow} {global_vs_mean_fast}")

        _, fmap_off, _ = aud_model(spec_off_t)
        _, fmap_cor, _ = aud_model(spec_cor_t)
        for fm in (fmap_off, fmap_cor):
            if tuple(fm.shape) != (B, 256, AUDIO_FREQ_BINS, AUDIO_TIME_BINS):
                raise RuntimeError(f"Unexpected AVENet feature map shape {tuple(fm.shape)}")
        au_global_off = fmap_off.mean(dim=(2, 3))
        au_global_cor = fmap_cor.mean(dim=(2, 3))
        au_temporal_off = fmap_off.mean(dim=2).reshape(B, -1)
        au_temporal_cor = fmap_cor.mean(dim=2).reshape(B, -1)
        if tuple(au_global_off.shape) != (B, PRIMARY_AUDIO_DIM) or tuple(au_global_cor.shape) != (B, PRIMARY_AUDIO_DIM):
            raise RuntimeError("Unexpected audio global shape")
        if tuple(au_temporal_off.shape) != (B, AUDIO_TEMPORAL_DIM) or tuple(au_temporal_cor.shape) != (B, AUDIO_TEMPORAL_DIM):
            raise RuntimeError("Unexpected audio temporal shape")
        # Identity: global audio is mean over frequency×time; temporal feature means over time.
        for glob, temp in ((au_global_off, au_temporal_off), (au_global_cor, au_temporal_cor)):
            d = float(torch.max(torch.abs(glob - temp.reshape(B, 256, AUDIO_TIME_BINS).mean(dim=2))).item())
            if d > 1e-4:
                raise RuntimeError(f"Audio global/native-temporal pooling identity mismatch {d}")
        outputs = {
            "rgb_global": rgb_global,
            "rgb_temporal": rgb_temporal,
            "audio_global_official": au_global_off,
            "audio_temporal_official": au_temporal_off,
            "audio_global_corrected": au_global_cor,
            "audio_temporal_corrected": au_temporal_cor,
        }
        result = {}
        for k, t in outputs.items():
            arr = t.detach().cpu().numpy().astype(np.float32, copy=True)
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Non-finite encoded representation {k}")
            result[k] = arr
    return result

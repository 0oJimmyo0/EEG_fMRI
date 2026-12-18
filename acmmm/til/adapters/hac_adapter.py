"""TIL-1H H1.2/H1.3 HAC adapter: minimal documented wrapper around official MMDG_Benchmark HAC preprocessing/encoders.

Pinned official reference: https://github.com/lihongzhao99/MMDG_Benchmark @ 82180e88b18004c8a21de79c02d7044424b0cbb9
- Official audio function reused directly: `dataloaders.dataloader_HAC.get_spectrogram_piece`.
- Official video evaluation pipeline transforms reused directly from `configs/recognition/slowfast/slowfast_r101_8x8x1_256e_kinetics400_rgb.py`
  (`SampleFrames`, `Resize`, `CenterCrop`, `Flip`, `Normalize`, `FormatShape`, `Collect`, `ToTensor`).
- Minimal adapter only replaces `RawFrameDecode` (installed mmaction==0.13.0 reads disk frames and ignores the in-memory
  `video` array passed by official `dataloader_HAC.py`) with a transform selecting `results['video'][frame_inds]`, captures the
  official `frame_inds` before `Collect` removes meta keys, and avoids `np.int` removed in NumPy>=1.24 inside `SampleFrames`.
- Frozen protocol restriction: target official train rows are never included by this adapter; manifests declare roles explicitly.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HAC_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-hac")
HAC_SPLITS_DIR = HAC_ROOT / "HAC_Splits"
MANIFEST_PATH = HAC_ROOT / "derived/partition_manifest_v1.json"
MMDG_ACT_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/MMDG_Benchmark/Action recognition")
SLOWFAST_CONFIG = MMDG_ACT_ROOT / "configs/recognition/slowfast/slowfast_r101_8x8x1_256e_kinetics400_rgb.py"
CKPT_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1r-hac-preflight/checkpoints")
SLOWFAST_CKPT = CKPT_DIR / "slowfast_r101_8x8x1_256e_kinetics400_rgb_20210218-0dd54025.pth"
VGGSOUND_CKPT = CKPT_DIR / "vggsound_avgpool.pth.tar"
EXPECTED_SLOWFAST_SHA256 = "0dd540259c38edd49879c2d1995417a708212bd86c460022e836ab01330dda34"
EXPECTED_VGGSOUND_SHA256 = "6d89897c2e9be11ff296799137eedc7bbfbedae0cce2d7e70a7aab83f379535f"
LODO_CONFIG_IDS = (
    "HAC_LODO_AC_TO_HUMAN",
    "HAC_LODO_HC_TO_ANIMAL",
    "HAC_LODO_HA_TO_CARTOON",
)
PRIMARY_SLOWFAST_DIM = 2304
PRIMARY_AUDIO_DIM = 256
OFFICIAL_EVAL_PIPELINE_TYPES = [
    "SampleFrames",
    "RawFrameDecode",
    "Resize",
    "CenterCrop",
    "Flip",
    "Normalize",
    "FormatShape",
    "Collect",
    "ToTensor",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class PreloadedVideoFrameDecode:
    """Select RGB frames from the in-memory pyav-decoded video array passed by official dataloader_HAC."""

    def __call__(self, results: dict[str, Any]) -> dict[str, Any]:
        vid = results["video"]
        inds = np.asarray(results["frame_inds"], dtype=np.int64)
        imgs = [np.ascontiguousarray(vid[int(i)]).copy() for i in inds]
        results["imgs"] = imgs
        results["original_shape"] = imgs[0].shape[:2]
        results["img_shape"] = imgs[0].shape[:2]
        return results


_PIPELINE_CACHE: dict[str, Any] | None = None


def build_official_eval_pipeline() -> dict[str, Any]:
    """Build official val pipeline transforms with the minimal in-memory decoder adapter."""
    global _PIPELINE_CACHE
    if _PIPELINE_CACHE is not None:
        return _PIPELINE_CACHE
    # NumPy 1.24 compatibility: installed mmaction SampleFrames uses deprecated np.int alias.
    if not hasattr(np, "int"):
        np.int = int  # type: ignore[attr-defined]
    if str(MMDG_ACT_ROOT) not in sys.path:
        sys.path.insert(0, str(MMDG_ACT_ROOT))
    import mmcv
    from mmcv.utils import build_from_cfg
    from mmaction.datasets.registry import PIPELINES

    cfg = mmcv.Config.fromfile(str(SLOWFAST_CONFIG))
    official_types = [str(d["type"]) for d in cfg.data.val.pipeline]
    if official_types != OFFICIAL_EVAL_PIPELINE_TYPES:
        raise RuntimeError(f"Unexpected official val pipeline types: {official_types}")
    PIPELINES.register_module(name="PreloadedVideoFrameDecode", module=PreloadedVideoFrameDecode, force=True)
    adapted_dicts = []
    n_replaced = 0
    for d in cfg.data.val.pipeline:
        dd = dict(d)
        if dd["type"] == "RawFrameDecode":
            dd["type"] = "PreloadedVideoFrameDecode"
            n_replaced += 1
        adapted_dicts.append(dd)
    if n_replaced != 1:
        raise RuntimeError(f"Expected exactly one RawFrameDecode replacement, got {n_replaced}")
    transforms = [build_from_cfg(dict(d), PIPELINES) for d in adapted_dicts]
    _PIPELINE_CACHE = {
        "cfg": cfg,
        "transforms": transforms,
        "official_types": official_types,
        "official_val_pipeline": [dict(d) for d in cfg.data.val.pipeline],
        "adapted_val_pipeline": adapted_dicts,
        "replaced_transform": "RawFrameDecode -> PreloadedVideoFrameDecode",
    }
    return _PIPELINE_CACHE


def _run_transforms(transforms: list[Any], data: dict[str, Any], capture_frame_inds: bool) -> tuple[dict[str, Any], np.ndarray | None]:
    frame_inds: np.ndarray | None = None
    for t in transforms:
        data = t(data)
        if data is None:
            raise RuntimeError("Official HAC transform pipeline returned None")
        if capture_frame_inds and frame_inds is None and "frame_inds" in data:
            frame_inds = np.asarray(data["frame_inds"], dtype=np.int64).copy()
    return data, frame_inds


def video_total_frames_official(frame_num: int) -> int:
    """Official dataloader_HAC sets end_frame=frame_num-1, start_frame=0, total_frames=end_frame-start_frame."""
    if frame_num < 2:
        raise ValueError(f"Invalid frame_num={frame_num}")
    return (frame_num - 1) - 0


def preprocess_video_clip(video_path: Path) -> tuple[Any, dict[str, Any]]:
    """Decode via official imageio pyav path and run official eval pipeline transforms."""
    import imageio.v3 as iio

    bundle = build_official_eval_pipeline()
    cfg = bundle["cfg"]
    vid = iio.imread(str(video_path), plugin="pyav")
    if vid.ndim != 4 or vid.shape[-1] != 3 or vid.dtype != np.uint8:
        raise ValueError(f"Unexpected pyav video array {vid.shape} {vid.dtype} for {video_path}")
    frame_num = int(vid.shape[0])
    start_frame = 0
    end_frame = frame_num - 1
    filename_tmpl = cfg.data.val.get("filename_tmpl", "{:06}.jpg")
    modality = cfg.data.val.get("modality", "RGB")
    start_index = cfg.data.val.get("start_index", start_frame)
    data = dict(
        frame_dir=str(video_path),
        total_frames=end_frame - start_frame,
        label=-1,
        start_index=start_index,
        video=vid,
        frame_num=frame_num,
        filename_tmpl=filename_tmpl,
        modality=modality,
    )
    out, frame_inds = _run_transforms(bundle["transforms"], data, capture_frame_inds=True)
    if frame_inds is None:
        raise RuntimeError("Official SampleFrames did not produce frame_inds")
    imgs = out["imgs"]
    if tuple(imgs.shape) != (1, 3, 32, 224, 224):
        raise ValueError(f"Unexpected preprocessed video tensor shape {tuple(imgs.shape)}")
    meta = {
        "n_frames": frame_num,
        "total_frames_official": int(end_frame - start_frame),
        "frame_inds": [int(x) for x in frame_inds.tolist()],
        "preprocessed_shape": list(imgs.shape),
        "preprocessed_dtype": str(imgs.dtype),
        "video_path": str(video_path),
    }
    return imgs, meta


def preprocess_audio_clip(audio_path: Path, *, start_time: float, end_time: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Reuse official get_spectrogram_piece with official sf.read/timing arguments (training=False)."""
    if str(MMDG_ACT_ROOT) not in sys.path:
        sys.path.insert(0, str(MMDG_ACT_ROOT))
    import soundfile as sf
    from dataloaders.dataloader_HAC import get_spectrogram_piece

    samples, samplerate = sf.read(str(audio_path))
    if samples.ndim != 1:
        raise ValueError(f"Expected mono audio for HAC {audio_path}, got shape {samples.shape}")
    duration = len(samples) / float(samplerate)
    spectrogram = get_spectrogram_piece(
        samples, start_time, end_time, duration, samplerate, training=False
    )
    if spectrogram.shape != (257, 1004):
        raise ValueError(f"Unexpected HAC spectrogram shape {spectrogram.shape} for {audio_path}")
    meta = {
        "samplerate": int(samplerate),
        "n_samples": int(len(samples)),
        "duration_seconds": float(duration),
        "start_time_seconds_from_frame_inds": float(start_time),
        "end_time_seconds_from_frame_inds": float(end_time),
        "raw_waveform_min": float(np.min(samples)),
        "raw_waveform_max": float(np.max(samples)),
        "spectrogram_shape": list(spectrogram.shape),
        "spectrogram_dtype": str(spectrogram.dtype),
        "training_noise": False,
        "audio_path": str(audio_path),
    }
    return spectrogram.astype(np.float32), meta


def preprocess_clip(
    domain: str, raw_filename: str, *, root: Path = HAC_SPLITS_DIR
) -> dict[str, Any]:
    video_path = root / domain / "videos" / raw_filename
    audio_path = root / domain / "audio" / (raw_filename[:-4] + ".wav")
    imgs, vmeta = preprocess_video_clip(video_path)
    # Official dataloader_HAC derives audio start/end from frame_inds / 24.0 (seconds)
    frame_inds = vmeta["frame_inds"]
    start_time = frame_inds[0] / 24.0
    end_time = frame_inds[-1] / 24.0
    spec, ameta = preprocess_audio_clip(audio_path, start_time=start_time, end_time=end_time)
    return {
        "video_tensor": imgs,
        "audio_spectrogram": spec,
        "video_meta": vmeta,
        "audio_meta": ameta,
        "domain": domain,
        "raw_filename": raw_filename,
    }


def _reconcile_strict_load(model: Any, ckpt_state: dict[str, Any], name: str, primary_prefixes: tuple[str, ...]) -> dict[str, Any]:
    import torch

    model_sd = model.state_dict()
    model_keys = set(model_sd.keys())
    ckpt_keys = set(ckpt_state.keys())
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)
    shape_mismatches = [
        {"key": k, "model": list(model_sd[k].shape), "checkpoint": list(ckpt_state[k].shape)}
        for k in sorted(model_keys & ckpt_keys)
        if tuple(model_sd[k].shape) != tuple(ckpt_state[k].shape)
    ]
    if missing or unexpected or shape_mismatches:
        raise RuntimeError(
            f"{name} checkpoint reconciliation failed: missing={missing[:5]} unexpected={unexpected[:5]} "
            f"shape={shape_mismatches[:5]}"
        )
    model.load_state_dict(ckpt_state, strict=True)
    max_diff = 0.0
    for k in sorted(model_keys):
        a = model.state_dict()[k].detach().cpu()
        b = ckpt_state[k].detach().cpu()
        if not torch.equal(a, b):
            if a.is_floating_point():
                max_diff = max(max_diff, float(torch.max(torch.abs(a.double() - b.double())).item()))
            else:
                raise RuntimeError(f"{name} non-floating tensor mismatch after load: {k}")
    if max_diff != 0.0:
        raise RuntimeError(f"{name} loaded tensor mismatch max_diff={max_diff}")
    primary_names = [k for k in model_keys if any(k.startswith(p) for p in primary_prefixes)]
    if not primary_names or any(k not in ckpt_keys for k in primary_names):
        raise RuntimeError(f"{name} primary entries missing from checkpoint")
    return {
        "name": name,
        "n_model_keys": len(model_keys),
        "n_checkpoint_keys": len(ckpt_keys),
        "n_primary_state_entries": len(primary_names),
        "primary_prefixes": list(primary_prefixes),
        "max_abs_tensor_diff_after_load": max_diff,
        "strict_load_exact": True,
    }


def load_slowfast_model(device: Any) -> tuple[Any, dict[str, Any]]:
    import torch
    from mmaction.apis import init_recognizer

    if str(MMDG_ACT_ROOT) not in sys.path:
        sys.path.insert(0, str(MMDG_ACT_ROOT))
    sha = _sha256_file(SLOWFAST_CKPT)
    if sha != EXPECTED_SLOWFAST_SHA256:
        raise RuntimeError(f"SlowFast checkpoint SHA256 mismatch: {sha}")
    model = init_recognizer(str(SLOWFAST_CONFIG), None, device="cpu", use_frames=True)
    ckpt = torch.load(str(SLOWFAST_CKPT), map_location="cpu")
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    rec = _reconcile_strict_load(model, sd, "slowfast_r101_rgb", ("backbone.",))
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if model.training or any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("SlowFast model not frozen eval")
    rec.update({
        "checkpoint_path": str(SLOWFAST_CKPT),
        "checkpoint_sha256": sha,
        "frozen_eval": True,
        "configured_num_classes": 400,
        "primary_pooling": "cls_head.avg_pool concat slow+fast global average -> 2304-D",
    })
    return model, rec


def load_avenet_model(device: Any) -> tuple[Any, dict[str, Any]]:
    import torch
    from VGGSound.model import AVENet
    from VGGSound.test import get_arguments

    if str(MMDG_ACT_ROOT) not in sys.path:
        sys.path.insert(0, str(MMDG_ACT_ROOT))
    sha = _sha256_file(VGGSOUND_CKPT)
    if sha != EXPECTED_VGGSOUND_SHA256:
        raise RuntimeError(f"VGGSound checkpoint SHA256 mismatch: {sha}")
    model = AVENet(get_arguments())
    ckpt = torch.load(str(VGGSOUND_CKPT), map_location="cpu")
    sd = ckpt["model_state_dict"]
    rec = _reconcile_strict_load(
        model, sd, "vggsound_avenet", ("audnet.conv1", "audnet.bn1", "audnet.layer1", "audnet.layer2", "audnet.layer3")
    )
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if model.training or any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("AVENet model not frozen eval")
    rec.update({
        "checkpoint_path": str(VGGSOUND_CKPT),
        "checkpoint_sha256": sha,
        "frozen_eval": True,
        "primary_pooling": "AVENet layer3 feature map mean over spectrotemporal dims (2,3) -> 256-D",
    })
    return model, rec


def encode_slowfast_primary(model: Any, clip_batch: Any) -> dict[str, Any]:
    import torch

    with torch.no_grad():
        x_slow, x_fast = model.backbone(clip_batch)
        pooled = torch.cat(
            [model.cls_head.avg_pool(x_slow).flatten(1), model.cls_head.avg_pool(x_fast).flatten(1)], dim=1
        )
    if tuple(pooled.shape) != (clip_batch.shape[0], PRIMARY_SLOWFAST_DIM):
        raise RuntimeError(f"Unexpected SlowFast primary shape {tuple(pooled.shape)}")
    return {"pooled": pooled, "x_slow": x_slow, "x_fast": x_fast}


def encode_audio_primary(model: Any, spec_batch: Any) -> dict[str, Any]:
    if spec_batch.ndim == 3:
        spec_batch = spec_batch.unsqueeze(0)
    import torch

    with torch.no_grad():
        _, feature_map, _ = model(spec_batch)
        pooled = feature_map.mean(dim=(2, 3))
    if tuple(feature_map.shape[-3:]) != (256, 17, 63):
        raise RuntimeError(f"Unexpected AVENet feature map shape {tuple(feature_map.shape)}")
    if tuple(pooled.shape) != (spec_batch.shape[0], PRIMARY_AUDIO_DIM):
        raise RuntimeError(f"Unexpected AVENet primary shape {tuple(pooled.shape)}")
    return {"pooled": pooled, "feature_map": feature_map}


def load_partition_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"HAC partition manifest missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

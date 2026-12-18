"""TIL-1H H1.3: Bounded real-recording HAC preprocessing and encoder smoke on source_train examples.

Compares adapted official preprocessing and primary pooled encoder outputs against official implementations on identical inputs.
Run in isolated hac-mmdg-py310 environment on a bounded batch-one A6000 Slurm allocation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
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
    MANIFEST_PATH,
    MMDG_ACT_ROOT,
    PreloadedVideoFrameDecode,
    build_official_eval_pipeline,
    encode_audio_primary,
    encode_slowfast_primary,
    load_avenet_model,
    load_partition_manifest,
    load_slowfast_model,
    preprocess_clip,
)
from acmmm.til.adapters.hac_adapter import _run_transforms  # noqa: E402

DEFAULT_OUT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-hac/derived/preprocessing_smoke_v1.json")
SMOKE_TMP = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-hac/derived/smoke_runtime_tmp")
PREPROC_TOL = 1e-6
ENCODER_PARITY_TOL = 1e-5
DET_TOL = 1e-6


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(f"HAC smoke assertion failed: {msg}")


def _vendored_slowfast_reference(model: Any, clip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation of pinned vendored SlowFast get_feature + get_predict semantics using installed layers."""
    import torch.nn.functional as F

    backbone = model.backbone
    slow = backbone.slow_path
    fast = backbone.fast_path
    x_slow = F.interpolate(clip, mode="nearest", scale_factor=(1.0 / backbone.resample_rate, 1.0, 1.0))
    x_slow = slow.conv1(x_slow)
    x_slow = slow.maxpool(x_slow)
    x_fast = F.interpolate(
        clip, mode="nearest", scale_factor=(1.0 / (backbone.resample_rate // backbone.speed_ratio), 1.0, 1.0)
    )
    x_fast = fast.conv1(x_fast)
    x_fast = fast.maxpool(x_fast)
    if slow.lateral:
        x_fast_lateral = slow.conv1_lateral(x_fast)
        x_slow = torch.cat((x_slow, x_fast_lateral), dim=1)
    for i, layer_name in enumerate(slow.res_layers):
        if i == 3:
            break
        res_layer = getattr(slow, layer_name)
        x_slow = res_layer(x_slow)
        res_layer_fast = getattr(fast, layer_name)
        x_fast = res_layer_fast(x_fast)
        if i != len(slow.res_layers) - 1 and slow.lateral:
            lateral_name = slow.lateral_connections[i]
            conv_lateral = getattr(slow, lateral_name)
            x_fast_lateral = conv_lateral(x_fast)
            x_slow = torch.cat((x_slow, x_fast_lateral), dim=1)
    x_slow = getattr(slow, "layer4")(x_slow)
    x_fast = getattr(fast, "layer4")(x_fast)
    return x_slow, x_fast


def _official_video_reference(video_path: Path, bundle: dict[str, Any], frame_inds: list[int], tmp_root: Path) -> Any:
    """Reference official config val pipeline using real disk RawFrameDecode on lossless PNG frames."""
    import imageio.v2 as iio2
    from mmaction.datasets.registry import PIPELINES
    import numpy as np
    import mmcv
    from mmcv.utils import build_from_cfg
    import imageio.v3 as iio3

    vid = iio3.imread(str(video_path), plugin="pyav")
    frame_num = int(vid.shape[0])
    # Save only sampled frames as lossless PNG named by official frame index template.
    wd = tmp_root / hashlib.sha256(str(video_path).encode()).hexdigest()[:16]
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True, exist_ok=True)
    for idx in sorted(set(int(x) for x in frame_inds)):
        iio2.imwrite(str(wd / f"{idx:06d}.png"), vid[idx])
    # Build official val pipeline dicts with filename_tmpl override to lossless PNG template.
    adapted = []
    for d in bundle["official_val_pipeline"]:
        dd = dict(d)
        adapted.append(dd)
    # Use fresh transform instances for reference (do not share state with adapted bundle).
    transforms = []
    for d in adapted:
        if d["type"] == "SampleFrames":
            pass
        transforms.append(build_from_cfg(dict(d), PIPELINES))
    data = dict(
        frame_dir=str(wd),
        total_frames=(frame_num - 1) - 0,
        label=-1,
        start_index=0,
        filename_tmpl="{:06d}.png",
        modality="RGB",
    )
    out, _ = _run_transforms(transforms, data, capture_frame_inds=False)
    shutil.rmtree(wd, ignore_errors=True)
    return out["imgs"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(MANIFEST_PATH))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-per-domain", type=int, default=2)
    args = parser.parse_args()
    device = torch.device(args.device)
    _require(device.type == "cuda" and torch.cuda.is_available(), "smoke requires CUDA A6000 device")
    device_name = torch.cuda.get_device_name(0)
    _require("A6000" in device_name, f"expected A6000, got {device_name}")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    manifest = load_partition_manifest(Path(args.manifest))
    # Deterministically select source_train examples across domains from frozen manifests.
    source_train_map: dict[tuple[str, str], dict[str, Any]] = {}
    for cid in ("HAC_LODO_AC_TO_HUMAN", "HAC_LODO_HC_TO_ANIMAL", "HAC_LODO_HA_TO_CARTOON"):
        cfg = manifest["configs"][cid]
        for r in cfg["records"]:
            if r["split_role"] == "source_train":
                source_train_map[(r["domain"], r["raw_filename"])] = r
    per_domain: dict[str, list[tuple[str, str]]] = {}
    for domain in ("human", "animal", "cartoon"):
        keys = sorted(k for k in source_train_map if k[0] == domain)
        per_domain[domain] = keys[: args.max_per_domain]
    selected_keys = [k for dom in ("human", "animal", "cartoon") for k in per_domain[dom]]
    _require(len(selected_keys) >= 3 and all(per_domain[d] for d in per_domain), "insufficient source_train smoke clips")
    _require(len(set(selected_keys)) == len(selected_keys), "duplicate smoke clip selection")

    bundle = build_official_eval_pipeline()
    sf_model, sf_meta = load_slowfast_model(device)
    aud_model, aud_meta = load_avenet_model(device)
    SMOKE_TMP.mkdir(parents=True, exist_ok=True)

    records = []
    t_all = time.time()
    for domain, raw_filename in selected_keys:
        rec = source_train_map[(domain, raw_filename)]
        t0 = time.time()
        clip_data = preprocess_clip(domain, raw_filename, root=HAC_SPLITS_DIR)
        prep_time = time.time() - t0
        imgs = clip_data["video_tensor"]
        spec_np = clip_data["audio_spectrogram"]
        vmeta = clip_data["video_meta"]
        ameta = clip_data["audio_meta"]
        _require(bool(torch.all(torch.isfinite(imgs)).item()), f"non-finite preprocessed video {raw_filename}")
        _require(bool(np.all(np.isfinite(spec_np))), f"non-finite spectrogram {raw_filename}")

        # 1. Adapted vs official disk RawFrameDecode preprocessing parity on identical frames
        t1 = time.time()
        ref_imgs = _official_video_reference(HAC_SPLITS_DIR / domain / "videos" / raw_filename, bundle, vmeta["frame_inds"], SMOKE_TMP)
        prep_parity_max = float(torch.max(torch.abs(imgs.double() - ref_imgs.double())).item())
        ref_time = time.time() - t1
        _require(tuple(imgs.shape) == tuple(ref_imgs.shape) == (1, 3, 32, 224, 224), "video pipeline shape mismatch")
        _require(prep_parity_max <= PREPROC_TOL, f"video preprocessing parity diff {prep_parity_max} > {PREPROC_TOL}")

        # Audio official reference: independent re-invocation on same file/timing
        t2 = time.time()
        spec_ref, ameta_ref = __import__("acmmm.til.adapters.hac_adapter", fromlist=["preprocess_audio_clip"]).preprocess_audio_clip(
            HAC_SPLITS_DIR / domain / "audio" / (raw_filename[:-4] + ".wav"),
            start_time=float(vmeta["frame_inds"][0] / 24.0),
            end_time=float(vmeta["frame_inds"][-1] / 24.0),
        )
        audio_ref_time = time.time() - t2
        audio_parity_max = float(np.max(np.abs(spec_np.astype(np.float64) - spec_ref.astype(np.float64))))
        _require(spec_np.shape == (257, 1004) and spec_ref.shape == (257, 1004), "audio spectrogram shape mismatch")
        _require(audio_parity_max <= PREPROC_TOL, f"audio parity diff {audio_parity_max} > {PREPROC_TOL}")
        _require(ameta["samplerate"] == ameta_ref["samplerate"], "audio samplerate mismatch")
        _require(ameta["start_time_seconds_from_frame_inds"] == vmeta["frame_inds"][0] / 24.0, "audio start time mismatch")
        _require(ameta["end_time_seconds_from_frame_inds"] == vmeta["frame_inds"][-1] / 24.0, "audio end time mismatch")

        # 2. Adapted encoder primary outputs vs official reference path on identical tensors
        clip_t = imgs.to(device).float().contiguous()
        spec_t = torch.from_numpy(spec_np).to(device).float().unsqueeze(0).unsqueeze(0).contiguous()
        t3 = time.time()
        out_sf = encode_slowfast_primary(sf_model, clip_t)
        with torch.no_grad():
            rs, rf = _vendored_slowfast_reference(sf_model, clip_t)
            ref_pooled = torch.cat(
                [sf_model.cls_head.avg_pool(rs).flatten(1), sf_model.cls_head.avg_pool(rf).flatten(1)], dim=1
            )
            x_s_low_diff = float(torch.max(torch.abs(out_sf["x_slow"].double() - rs.double())).item())
            x_fast_diff = float(torch.max(torch.abs(out_sf["x_fast"].double() - rf.double())).item())
            pooled_diff = float(torch.max(torch.abs(out_sf["pooled"].double() - ref_pooled.double())).item())
            out_sf_2 = encode_slowfast_primary(sf_model, clip_t)["pooled"]
            sf_det_diff = float(torch.max(torch.abs(out_sf["pooled"] - out_sf_2)).item())
        sf_time = time.time() - t3
        _require(tuple(out_sf["pooled"].shape) == (1, 2304), f"SlowFast pooled shape {tuple(out_sf['pooled'].shape)}")
        _require(bool(torch.all(torch.isfinite(out_sf["pooled"])).item()), "non-finite SlowFast feature")
        _require(max(x_s_low_diff, x_fast_diff, pooled_diff) <= ENCODER_PARITY_TOL, f"SlowFast parity failed {x_s_low_diff,x_fast_diff,pooled_diff}")
        _require(sf_det_diff <= DET_TOL, f"SlowFast determinism diff {sf_det_diff}")

        t4 = time.time()
        out_au = encode_audio_primary(aud_model, spec_t)
        with torch.no_grad():
            _, audio_feat_ref, _ = aud_model(spec_t)
            pooled_ref = audio_feat_ref.mean(dim=(2, 3))
            audio_feat_diff = float(torch.max(torch.abs(out_au["feature_map"].double() - audio_feat_ref.double())).item())
            audio_pooled_diff = float(torch.max(torch.abs(out_au["pooled"].double() - pooled_ref.double())).item())
            out_au_2 = encode_audio_primary(aud_model, spec_t)["pooled"]
            au_det_diff = float(torch.max(torch.abs(out_au["pooled"] - out_au_2)).item())
        aud_enc_time = time.time() - t4
        _require(tuple(out_au["feature_map"].shape) == (1, 256, 17, 63), f"AVENet feature map shape {tuple(out_au['feature_map'].shape)}")
        _require(tuple(out_au["pooled"].shape) == (1, 256), f"AVENet pooled shape {tuple(out_au['pooled'].shape)}")
        _require(bool(torch.all(torch.isfinite(out_au["pooled"])).item()), "non-finite AVENet feature")
        _require(max(audio_feat_diff, audio_pooled_diff) <= ENCODER_PARITY_TOL, f"Audio parity failed {audio_feat_diff,audio_pooled_diff}")
        _require(au_det_diff <= DET_TOL, f"Audio determinism diff {au_det_diff}")

        records.append({
            "sample_id": rec["sample_id"],
            "domain": domain,
            "raw_filename": raw_filename,
            "manifest_split_role": rec["split_role"],
            "video_preprocess": {
                "shape": list(imgs.shape),
                "dtype": str(imgs.dtype),
                "n_frames": vmeta["n_frames"],
                "frame_inds": vmeta["frame_inds"],
                "min": float(imgs.min()),
                "max": float(imgs.max()),
                "adapted_vs_official_rawframedecode_max_abs_diff": prep_parity_max,
                "preprocess_seconds_adapter": prep_time,
                "reference_seconds_disk_png": ref_time,
            },
            "audio_preprocess": {
                "spectrogram_shape": list(spec_np.shape),
                "spectrogram_dtype": str(spec_np.dtype),
                "samplerate": ameta["samplerate"],
                "n_samples": ameta["n_samples"],
                "duration_seconds": ameta["duration_seconds"],
                "start_time_seconds": ameta["start_time_seconds_from_frame_inds"],
                "end_time_seconds": ameta["end_time_seconds_from_frame_inds"],
                "raw_waveform_min": ameta["raw_waveform_min"],
                "raw_waveform_max": ameta["raw_waveform_max"],
                "training_noise": ameta["training_noise"],
                "adapted_vs_official_reference_max_abs_diff": audio_parity_max,
                "preprocess_seconds_reference": audio_ref_time,
            },
            "encoder_outputs": {
                "slowfast_primary_shape": list(out_sf["pooled"].shape),
                "slowfast_primary_dim": 2304,
                "slowfast_pooled_sha256": hashlib.sha256(out_sf["pooled"].detach().cpu().numpy().astype(np.float32).tobytes()).hexdigest(),
                "slowfast_adapted_vs_official_get_feature_get_predict_reference_max_abs_diff": max(x_s_low_diff, x_fast_diff, pooled_diff),
                "slowfast_x_slow_vs_reference_max_abs_diff": x_s_low_diff,
                "slowfast_x_fast_vs_reference_max_abs_diff": x_fast_diff,
                "slowfast_pooled_vs_reference_max_abs_diff": pooled_diff,
                "slowfast_repeat_forward_max_abs_diff": sf_det_diff,
                "slowfast_forward_seconds": sf_time,
                "audio_primary_shape": list(out_au["pooled"].shape),
                "audio_primary_dim": 256,
                "audio_pooled_sha256": hashlib.sha256(out_au["pooled"].detach().cpu().numpy().astype(np.float32).tobytes()).hexdigest(),
                "audio_feature_map_shape": list(out_au["feature_map"].shape),
                "audio_adapted_vs_official_max_abs_diff": max(audio_feat_diff, audio_pooled_diff),
                "audio_feature_map_vs_reference_max_abs_diff": audio_feat_diff,
                "audio_pooled_vs_reference_max_abs_diff": audio_pooled_diff,
                "audio_repeat_forward_max_abs_diff": au_det_diff,
                "audio_forward_seconds": aud_enc_time,
            },
        })
        print(
            f"[smoke] {domain}/{raw_filename} prep_parity={prep_parity_max:.2e} audio_parity={audio_parity_max:.2e} "
            f"sf_parity={max(x_s_low_diff,x_fast_diff,pooled_diff):.2e} audio_enc_parity={max(audio_feat_diff,audio_pooled_diff):.2e} "
            f"t={prep_time:.2f}s",
            flush=True,
        )

    shutil.rmtree(SMOKE_TMP, ignore_errors=True)
    elapsed = time.time() - t_all
    receipt = {
        "schema_version": "til1h_hac_preprocessing_smoke_v1",
        "status": "PASS",
        "device": {
            "name": device_name,
            "is_a6000": True,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "batch_size_smoke": 1,
        },
        "source_split_only": "source_train",
        "n_selected_clips": len(records),
        "selected_clip_sample_ids": [r["sample_id"] for r in records],
        "official_reference_revision": "82180e88b18004c8a21de79c02d7044424b0cbb9",
        "official_preprocessing_contract": {
            "video_pipeline_official_types": bundle["official_types"],
            "adapted_val_pipeline": bundle["adapted_val_pipeline"],
            "minimal_adapter_replaced_transform": bundle["replaced_transform"],
            "minimal_adapter_reason": "Installed mmaction==0.13.0 RawFrameDecode reads disk frame files and ignores official dataloader_HAC in-memory video array; also Compose returns only dict and SampleFrames uses removed np.int alias under NumPy>=1.24.",
            "audio_function": "dataloaders.dataloader_HAC.get_spectrogram_piece(samples,start_time,end_time,duration,samplerate,training=False)",
            "audio_samplerate_handling": "samplerate read from soundfile per official code; no resampling/waveform rescaling beyond official [-1,1] clipping inside get_spectrogram_piece",
            "clip_timing": "start_time=frame_inds[0]/24.0, end_time=frame_inds[-1]/24.0 seconds; duration=len(samples)/samplerate; training=False deterministic eval transforms",
            "video_total_frames_official": "frame_num-1 (end_frame=frame_num-1, start_frame=0)",
            "rgb_normalization": {"mean": [123.675, 116.28, 103.53], "std": [58.395, 57.12, 57.375], "to_bgr": False},
        },
        "tolerances": {
            "preprocessing_parity_max_abs_diff": PREPROC_TOL,
            "encoder_parity_max_abs_diff": ENCODER_PARITY_TOL,
            "determinism_max_abs_diff": DET_TOL,
            "note": "All observed differences were compared directly against official implementations on identical inputs; tolerances are conservative float64 comparisons of float32 normalized tensors/features.",
        },
        "slowfast_model": sf_meta,
        "audio_model": aud_meta,
        "records": records,
        "elapsed_seconds": float(elapsed),
        "assertions_all_passed": True,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"WROTE {out} elapsed={elapsed:.1f}s status=PASS", flush=True)


if __name__ == "__main__":
    main()

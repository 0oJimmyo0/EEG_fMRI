"""TIL-1H H2.2: Bounded official HAC RGB+Audio ERM recipe audit and throughput measurement (no full training).

Measures one official training batch update and one official eval batch on real source_train clips, plus official
training-pipeline CPU preprocessing per clip, then extrapolates the exact 20-epoch official train_ERM.py loop over the
three LODO configurations. Does not score assessment partitions and does not launch full official baseline training.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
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
    EXPECTED_SLOWFAST_SHA256,
    EXPECTED_VGGSOUND_SHA256,
    HAC_ROOT,
    HAC_SPLITS_DIR,
    MANIFEST_PATH,
    MMDG_ACT_ROOT,
    SLOWFAST_CKPT,
    SLOWFAST_CONFIG,
    VGGSOUND_CKPT,
    PreloadedVideoFrameDecode,
    _run_transforms,
    _sha256_file,
    load_partition_manifest,
)
from acmmm.til.diagnostics.til1h_hac_extract import (  # noqa: E402
    OFFICIAL_REVISION,
    REFERENCE_REVISION,
)

DEFAULT_OUT = HAC_ROOT / "derived/official_erm_throughput_v1.json"
PUBLIC_OUT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results/hac_official_erm_baseline_audit_v1.json")

# Reported reference in official benchmark paper Table 1 (HAC, ERM video+audio, accuracy %)
PAPER_REFERENCE = {
    "source": "https://arxiv.org/html/2605.06643 Table 1, ERM Video+Audio HAC row",
    "HAC_LODO_AC_TO_HUMAN": 75.91,
    "HAC_LODO_HC_TO_ANIMAL": 77.48,
    "HAC_LODO_HA_TO_CARTOON": 53.40,
    "mean": 68.93,
    "note": "Official benchmark Table 1 result under paper hyperparameter-selection/3-seed protocol; not a reproduction claim.",
}


def _build_official_train_pipeline() -> dict[str, Any]:
    if not hasattr(np, "int"):
        np.int = int  # type: ignore[attr-defined]
    if str(MMDG_ACT_ROOT) not in sys.path:
        sys.path.insert(0, str(MMDG_ACT_ROOT))
    import mmcv
    from mmcv.utils import build_from_cfg
    from mmaction.datasets.registry import PIPELINES

    cfg = mmcv.Config.fromfile(str(SLOWFAST_CONFIG))
    types = [str(d["type"]) for d in cfg.data.train.pipeline]
    PIPELINES.register_module(name="PreloadedVideoFrameDecode", module=PreloadedVideoFrameDecode, force=True)
    transforms = []
    n_repl = 0
    for d in cfg.data.train.pipeline:
        dd = dict(d)
        if dd["type"] == "RawFrameDecode":
            dd["type"] = "PreloadedVideoFrameDecode"
            n_repl += 1
        transforms.append(build_from_cfg(dd, PIPELINES))
    if n_repl != 1:
        raise RuntimeError(f"expected 1 RawFrameDecode in train pipeline, got {n_repl}")
    return {"cfg": cfg, "transforms": transforms, "official_types": types}


def preprocess_train_clip(domain: str, raw_filename: str, pipeline: dict[str, Any]) -> dict[str, Any]:
    import imageio.v3 as iio3
    import soundfile as sf
    from dataloaders.dataloader_HAC import get_spectrogram_piece

    t0 = time.time()
    video_path = HAC_SPLITS_DIR / domain / "videos" / raw_filename
    audio_path = HAC_SPLITS_DIR / domain / "audio" / (raw_filename[:-4] + ".wav")
    cfg = pipeline["cfg"]
    vid = iio3.imread(str(video_path), plugin="pyav")
    frame_num = int(vid.shape[0])
    start_frame = 0
    end_frame = frame_num - 1
    data = dict(
        frame_dir=str(video_path),
        total_frames=end_frame - start_frame,
        label=-1,
        start_index=cfg.data.train.get("start_index", start_frame),
        video=vid,
        frame_num=frame_num,
        filename_tmpl=cfg.data.train.get("filename_tmpl", "{:06}.jpg"),
        modality=cfg.data.train.get("modality", "RGB"),
    )
    out, frame_inds = _run_transforms(pipeline["transforms"], data, capture_frame_inds=True)
    if frame_inds is None:
        raise RuntimeError("train SampleFrames did not produce frame_inds")
    imgs = out["imgs"]
    if tuple(imgs.shape) != (1, 3, 32, 224, 224):
        raise RuntimeError(f"unexpected official train video tensor shape {tuple(imgs.shape)}")
    start_time = frame_inds[0] / 24.0
    end_time = frame_inds[-1] / 24.0
    samples, samplerate = sf.read(str(audio_path))
    duration = len(samples) / float(samplerate)
    spec = get_spectrogram_piece(samples, start_time, end_time, duration, samplerate, training=True)
    if spec.shape != (257, 1004):
        raise RuntimeError(f"unexpected train spectrogram shape {spec.shape}")
    return {
        "video": imgs.squeeze(0).numpy().astype(np.float32, copy=False),
        "audio": spec.astype(np.float32, copy=True),
        "preprocess_seconds": float(time.time() - t0),
    }


def _slowfast_get_feature_no_grad(backbone: Any, clip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    import torch.nn.functional as F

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
        x_slow = getattr(slow, layer_name)(x_slow)
        x_fast = getattr(fast, layer_name)(x_fast)
        if i != len(slow.res_layers) - 1 and slow.lateral:
            conv_lateral = getattr(slow, slow.lateral_connections[i])
            x_slow = torch.cat((x_slow, conv_lateral(x_fast)), dim=1)
    return x_slow, x_fast


def _official_head(backbone: Any, head: Any, clip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        xs, xf = _slowfast_get_feature_no_grad(backbone, clip)
    xs = getattr(backbone.slow_path, "layer4")(xs)
    xf = getattr(backbone.fast_path, "layer4")(xf)
    # Exact pinned vendored SlowFastHead forward variable/concatenation order:
    x_fast_var, x_slow_var = xs, xf
    x_fast_var = head.avg_pool(x_fast_var)
    x_slow_var = head.avg_pool(x_slow_var)
    x = torch.cat((x_slow_var, x_fast_var), dim=1)
    if head.dropout is not None:
        x = head.dropout(x)
    x = x.view(x.size(0), -1)
    cls_score = head.fc_cls(x)
    return cls_score, x, xs, xf


class OfficialEncoder(torch.nn.Module):
    def __init__(self, input_dim: int = 2816, out_dim: int = 7, hidden: int = 512) -> None:
        super().__init__()
        self.enc_net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.5),
            torch.nn.Linear(hidden, out_dim),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.enc_net(feat)


def build_official_erm_components(device: torch.device) -> dict[str, Any]:
    if str(MMDG_ACT_ROOT) not in sys.path:
        sys.path.insert(0, str(MMDG_ACT_ROOT))
    import torch.nn as nn
    from mmaction.apis import init_recognizer
    from mmaction.models import build_recognizer
    from VGGSound.model import AVENet
    from VGGSound.models.resnet import AudioAttGenModule
    from VGGSound.test import get_arguments
    import mmcv

    np.random.seed(0)
    torch.manual_seed(0)
    import random
    random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    sf_sha = _sha256_file(SLOWFAST_CKPT)
    aud_sha = _sha256_file(VGGSOUND_CKPT)
    if sf_sha != EXPECTED_SLOWFAST_SHA256 or aud_sha != EXPECTED_VGGSOUND_SHA256:
        raise RuntimeError("checkpoint digest mismatch")
    model = init_recognizer(str(SLOWFAST_CONFIG), str(SLOWFAST_CKPT), device=device, use_frames=True)
    model.cls_head.fc_cls = nn.Linear(2304, 7).to(device)
    cfg = model.cfg

    audio_args = get_arguments()
    audio_model = AVENet(audio_args)
    ckpt_aud = torch.load(str(VGGSOUND_CKPT), map_location="cpu")
    audio_model.load_state_dict(ckpt_aud["model_state_dict"])
    audio_model = audio_model.to(device)
    audio_model.eval()
    audio_cls_model = AudioAttGenModule()
    missing, unexpected = audio_cls_model.load_state_dict(ckpt_aud["model_state_dict"], strict=False)
    audio_cls_model.fc = nn.Linear(512, 7)
    audio_cls_model = audio_cls_model.to(device)
    mlp_cls = OfficialEncoder(input_dim=2816, out_dim=7, hidden=512).to(device)

    params = list(mlp_cls.parameters())
    params = params + list(model.backbone.fast_path.layer4.parameters()) + list(
        model.backbone.slow_path.layer4.parameters()
    ) + list(model.cls_head.parameters())
    params = params + list(audio_cls_model.parameters())
    optim = torch.optim.Adam(params, lr=1e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss().to(device)
    param_counts = {
        "mlp_cls": int(sum(p.numel() for p in mlp_cls.parameters())),
        "slowfast_slow_path_layer4": int(sum(p.numel() for p in model.backbone.slow_path.layer4.parameters())),
        "slowfast_fast_path_layer4": int(sum(p.numel() for p in model.backbone.fast_path.layer4.parameters())),
        "slowfast_cls_head": int(sum(p.numel() for p in model.cls_head.parameters())),
        "audio_attgen_module": int(sum(p.numel() for p in audio_cls_model.parameters())),
        "optimizer_total": int(sum(p.numel() for p in params)),
    }
    optimizer_unique = sum(p.numel() for p in {id(p): p for p in params}.values())
    if optimizer_unique != param_counts["optimizer_total"]:
        raise RuntimeError(f"duplicate params passed to official optimizer: {optimizer_unique} vs {param_counts['optimizer_total']}")
    init_info = {
        "slowfast_config_official_types": [str(d["type"]) for d in cfg.data.train.pipeline],
        "slowfast_checkpoint_sha256": sf_sha,
        "slowfast_fc_cls_replaced_with": "nn.Linear(2304, 7) newly/random initialized (official line 318)",
        "slowfast_other_backbone_layers_requires_grad_default": "all params default requires_grad=True; only layer4 fast/slow + cls_head passed to Adam; layers1-3 forward under torch.no_grad",
        "audio_avenet_checkpoint_sha256": aud_sha,
        "audio_avenet_strict_load": True,
        "audio_avenet_trainable_via_optimizer": False,
        "audio_attgen_module_strict_false_missing_keys_count": len(missing),
        "audio_attgen_module_missing_keys": list(missing),
        "audio_attgen_module_unexpected_keys_count": len(unexpected),
        "audio_attgen_module_fc_replaced_with": "nn.Linear(512, 7) (official line 342)",
        "audio_attgen_randomly_initialized_components": "layer4.* (25 tensors from strict=False missing) + newly initialized fc",
        "trainable_parameter_counts": param_counts,
        "optimizer": {"type": "Adam", "lr": 1e-4, "weight_decay": 1e-4, "scheduler": None},
        "criterion": "torch.nn.CrossEntropyLoss()",
        "batch_size_default": 16,
        "epochs_default": 20,
        "seed_default": 0,
        "num_workers_default": 4,
        "input_dim": 2816,
        "modality": "video+audio (RGB SlowFast R101 + AVENet/AudioAttGenModule 512-D; no optical flow)",
        "data_protocol_official": "train uses official train split of source domains with train pipeline augmentation and audio training=True noise; val uses official test split of source domains (source=True); test uses target official test + target official train concatenated because HACDOMAIN source=False appends train CSV; not the frozen TIL partition",
        "checkpoint_selection_official": "Best source-domain val accuracy (>= updates BestAcc/BestEpoch); save_best optional; test loop evaluates every epoch",
        "official_code_compatibility_notes": [
            "train_ERM.py requires vendored backbone.get_feature/get_predict and tuple-returning SlowFastHead absent from installed mmaction==0.13.0; throughput harness reproduces those pinned methods exactly using installed layers.",
            "Official HACDOMAIN pipeline fails under installed mmaction/NumPy>=1.24 without the minimal adapter (np.int, in-memory decoder, Compose frame_inds capture); official target test source=False appends target train.",
            "DataParallel omitted in single-GPU throughput harness; parameter groups and forward/backward compute preserved.",
        ],
    }
    return {
        "model": model,
        "audio_model": audio_model,
        "audio_cls_model": audio_cls_model,
        "mlp_cls": mlp_cls,
        "optim": optim,
        "criterion": criterion,
        "param_counts": param_counts,
        "init_info": init_info,
    }


def run_train_step(comp: dict[str, Any], clip: torch.Tensor, spec: torch.Tensor, labels: torch.Tensor) -> None:
    model, audio_model, audio_cls_model, mlp_cls = comp["model"], comp["audio_model"], comp["audio_cls_model"], comp["mlp_cls"]
    optim, criterion = comp["optim"], comp["criterion"]
    model.train(True)
    audio_cls_model.train(True)
    mlp_cls.train(True)
    audio_model.eval()
    with torch.no_grad():
        _, audio_feat, _ = audio_model(spec)
    _, v_emd, _, _ = _official_head(model.backbone, model.cls_head, clip)
    _, a_emd = audio_cls_model(audio_feat.detach())
    feat = torch.cat((v_emd, a_emd), dim=1)
    predict = mlp_cls(feat)
    loss = criterion(predict, labels)
    optim.zero_grad()
    loss.backward()
    optim.step()


def run_eval_step(comp: dict[str, Any], clip: torch.Tensor, spec: torch.Tensor, labels: torch.Tensor) -> None:
    model, audio_model, audio_cls_model, mlp_cls = comp["model"], comp["audio_model"], comp["audio_cls_model"], comp["mlp_cls"]
    criterion = comp["criterion"]
    model.train(False)
    audio_cls_model.train(False)
    mlp_cls.train(False)
    audio_model.eval()
    with torch.no_grad():
        _, audio_feat, _ = audio_model(spec)
        _, v_emd, _, _ = _official_head(model.backbone, model.cls_head, clip)
        _, a_emd = audio_cls_model(audio_feat.detach())
        feat = torch.cat((v_emd, a_emd), dim=1)
        predict = mlp_cls(feat)
        _ = criterion(predict, labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--public-out", default=str(PUBLIC_OUT))
    parser.add_argument("--train-timing-steps", type=int, default=3)
    parser.add_argument("--eval-timing-steps", type=int, default=3)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or "A6000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("official ERM throughput measurement requires A6000 CUDA")
    torch.use_deterministic_algorithms(True)
    torch.cuda.reset_peak_memory_stats()

    manifest = load_partition_manifest(Path(MANIFEST_PATH))
    # Deterministic 16 source_train clips spread across domains from frozen manifest (no assessment partitions).
    source_train_keys: dict[tuple[str, str], dict[str, Any]] = {}
    for cid, cfg in manifest["configs"].items():
        for r in cfg["records"]:
            if r["split_role"] == "source_train":
                source_train_keys[(r["domain"], r["raw_filename"])] = r
    keys = sorted(source_train_keys)
    idxs = np.linspace(0, len(keys) - 1, 16, dtype=int)
    selected = [keys[int(i)] for i in idxs]
    train_pipe = _build_official_train_pipeline()
    items = []
    t0 = time.time()
    for dom, fn in selected:
        items.append((dom, fn, preprocess_train_clip(dom, fn, train_pipe)))
    prep_total = time.time() - t0
    preprocess_seconds_mean = float(np.mean([it[2]["preprocess_seconds"] for it in items]))
    domains = sorted({it[0] for it in items})

    video_batch_np = np.stack([it[2]["video"] for it in items], axis=0).astype(np.float32, copy=False)
    audio_batch_np = np.stack([it[2]["audio"] for it in items], axis=0).astype(np.float32, copy=False)
    clip_b = torch.from_numpy(video_batch_np).to(device).contiguous()
    spec_b = torch.from_numpy(audio_batch_np).to(device).unsqueeze(1).contiguous()
    labels_b = torch.zeros(len(items), dtype=torch.long, device=device)  # loss-only timing; source_train labels not scored
    if tuple(clip_b.shape) != (16, 3, 32, 224, 224) or tuple(spec_b.shape) != (16, 1, 257, 1004):
        raise RuntimeError(f"unexpected timing batch shapes {clip_b.shape} {spec_b.shape}")

    comp = build_official_erm_components(device)
    # Warmup one train step
    run_train_step(comp, clip_b, spec_b, labels_b)
    torch.cuda.synchronize()
    train_times = []
    mem_train_peak = 0
    for _ in range(args.train_timing_steps):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t = time.time()
        run_train_step(comp, clip_b, spec_b, labels_b)
        torch.cuda.synchronize()
        train_times.append(float(time.time() - t))
        mem_train_peak = max(mem_train_peak, int(torch.cuda.max_memory_allocated()))
    # Warmup one eval step
    run_eval_step(comp, clip_b, spec_b, labels_b)
    torch.cuda.synchronize()
    eval_times = []
    mem_eval_peak = 0
    for _ in range(args.eval_timing_steps):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t = time.time()
        run_eval_step(comp, clip_b, spec_b, labels_b)
        torch.cuda.synchronize()
        eval_times.append(float(time.time() - t))
        mem_eval_peak = max(mem_eval_peak, int(torch.cuda.max_memory_allocated()))

    train_step_s = float(np.mean(train_times))
    eval_step_s = float(np.mean(eval_times))
    # Official CSV row counts per config: source train, source val (official test), target test (official test+train).
    raw_counts: dict[str, dict[str, int]] = {}
    for domain in ("human", "animal", "cartoon"):
        counts = {}
        for split in ("train", "test"):
            with open(HAC_SPLITS_DIR / f"HAC_{split}_only_{domain}.csv", newline="", encoding="utf-8") as f:
                counts[split] = sum(1 for _ in csv.reader(f))
        raw_counts[domain] = counts
    configs = {
        "HAC_LODO_AC_TO_HUMAN": {"sources": ["animal", "cartoon"], "target": "human"},
        "HAC_LODO_HC_TO_ANIMAL": {"sources": ["human", "cartoon"], "target": "animal"},
        "HAC_LODO_HA_TO_CARTOON": {"sources": ["human", "animal"], "target": "cartoon"},
    }
    batch = 16
    epochs = 20
    cpu_workers = 4
    config_estimates = {}
    total_gpu_h = 0.0
    total_cpu_h = 0.0
    total_wall_s = 0.0
    for cid, cfg in configs.items():
        n_train = sum(raw_counts[d]["train"] for d in cfg["sources"])
        n_val = sum(raw_counts[d]["test"] for d in cfg["sources"])
        tgt = cfg["target"]
        n_test = raw_counts[tgt]["test"] + raw_counts[tgt]["train"]  # official source=False appends train CSV
        train_steps = n_train // batch  # drop_last=True
        val_steps = int(np.ceil(n_val / batch))
        test_steps = int(np.ceil(n_test / batch))
        eval_steps = val_steps + test_steps
        samples_per_epoch = n_train + n_val + n_test
        gpu_s = epochs * (train_steps * train_step_s + eval_steps * eval_step_s)
        cpu_s = epochs * samples_per_epoch * preprocess_seconds_mean
        wall_data_s = cpu_s / cpu_workers
        wall_est_s = max(gpu_s, wall_data_s)
        config_estimates[cid] = {
            "official_source_train_rows": n_train,
            "official_source_val_rows": n_val,
            "official_target_test_rows_including_train": n_test,
            "official_samples_per_epoch": samples_per_epoch,
            "train_steps_per_epoch_drop_last": train_steps,
            "val_steps_per_epoch": val_steps,
            "target_test_steps_per_epoch": test_steps,
            "eval_steps_per_epoch_total": eval_steps,
            "epochs": epochs,
            "estimated_gpu_compute_seconds": float(gpu_s),
            "estimated_gpu_hours": float(gpu_s / 3600.0),
            "estimated_cpu_core_seconds_loading": float(cpu_s),
            "estimated_cpu_core_hours_loading": float(cpu_s / 3600.0),
            "estimated_wall_seconds_assuming_4_workers_overlap": float(wall_est_s),
            "estimated_wall_hours_assuming_4_workers_overlap": float(wall_est_s / 3600.0),
        }
        total_gpu_h += gpu_s / 3600.0
        total_cpu_h += cpu_s / 3600.0
        total_wall_s += wall_est_s
    remaining_gpu_h = 4.0 - (0.0091667 + 0.0033333 + 0.0130556 + 0.1147222)  # H0 + H1 failed/smoke/extract accounted
    remaining_cpu_h = 8.0 - 1.1
    exceeds_gpu = bool(total_gpu_h > remaining_gpu_h)
    exceeds_cpu = bool(total_cpu_h > remaining_cpu_h)
    decision = "EXCEEDS_REMAINING_BUDGET_NOT_LAUNCHED" if (exceeds_gpu or exceeds_cpu) else "WITHIN_BUDGET_LAUNCH_DECISION_PENDING"
    summary = {
        "schema_version": "til1h_hac_official_erm_baseline_audit_v1",
        "status": decision,
        "official_dataset_revision": OFFICIAL_REVISION,
        "official_reference_revision": REFERENCE_REVISION,
        "paper_reference_performance": PAPER_REFERENCE,
        "sampled_source_train_clips_for_timing": len(selected),
        "timing_clip_domains": domains,
        "cpu_preprocessing_train_pipeline": {
            "official_train_pipeline_types": train_pipe["official_types"],
            "n_clips_timed": 16,
            "wall_seconds_total": float(prep_total),
            "cpu_seconds_per_clip_mean": preprocess_seconds_mean,
            "cpu_seconds_per_clip_max": float(max(it[2]["preprocess_seconds"] for it in items)),
            "note": "Single-process sequential timing; includes pyav video decode, official train transforms, soundfile read, official training=True spectrogram.",
        },
        "gpu_step_timing_batch16": {
            "train_step_seconds_values": train_times,
            "train_step_seconds_mean": train_step_s,
            "eval_step_seconds_values": eval_times,
            "eval_step_seconds_mean": eval_step_s,
            "gpu_train_peak_memory_bytes": int(mem_train_peak),
            "gpu_eval_peak_memory_bytes": int(mem_eval_peak),
            "device": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "note": "Single-GPU official parameter groups and forward/backward reproduced; DataParallel omitted; loss-only dummy labels for timing.",
        },
        "config_estimates": config_estimates,
        "totals_three_configs": {
            "estimated_gpu_hours": float(total_gpu_h),
            "estimated_cpu_core_hours_loading": float(total_cpu_h),
            "estimated_wall_hours_assuming_4_workers_overlap": float(total_wall_s / 3600.0),
        },
        "remaining_budget_at_measurement": {
            "gpu_hours_remaining_approx": float(remaining_gpu_h),
            "cpu_core_hours_remaining_approx": float(remaining_cpu_h),
        },
        "exceeds_gpu_budget": exceeds_gpu,
        "exceeds_cpu_budget": exceeds_cpu,
        "full_official_baseline_launched": False,
        "proposed_bounded_alternative": "Not launched. Proposal only (requires researcher approval): do not claim release-protocol reproduction; either raise CPU/GPU budget for faithful official ERM, or separately qualify a frozen-feature ERM-style linear/MLP positive control on verified frozen features and label it explicitly as an adapted frozen-feature baseline distinct from published end-to-end ERM.",
    }
    private_receipt = {
        "schema_version": "til1h_hac_official_erm_throughput_private_v1",
        "status": decision,
        "init_info": comp["init_info"],
        "summary": summary,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(private_receipt, indent=2), encoding="utf-8")
    Path(args.public_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.public_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

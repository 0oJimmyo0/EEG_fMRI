"""TIL-1R Task D: HAC SlowFast RGB & VGGSound Audio strict checkpoint & batch-one forward smoke."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

MMDG_ACT_ROOT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/MMDG_Benchmark/Action recognition"
)
CKPT_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1r-hac-preflight/checkpoints")
OUT_JSON = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1r-hac-preflight/hac_encoder_smoke.json")


def main() -> None:
    sys.path.insert(0, str(MMDG_ACT_ROOT))
    from mmaction.apis import init_recognizer
    from VGGSound.model import AVENet
    from VGGSound.models.resnet import AudioAttGenModule
    from VGGSound.test import get_arguments

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # 1. SlowFast R101 RGB
    cfg_path = str(MMDG_ACT_ROOT / "configs/recognition/slowfast/slowfast_r101_8x8x1_256e_kinetics400_rgb.py")
    sf_ckpt = str(CKPT_DIR / "slowfast_r101_8x8x1_256e_kinetics400_rgb_20210218-0dd54025.pth")
    sf_model = init_recognizer(cfg_path, sf_ckpt, device=device, use_frames=True)
    sf_model.eval()
    for p in sf_model.parameters():
        p.requires_grad_(False)

    # Note: vendored MMDG_Benchmark/Action recognition/mmaction lacks __init__.py & datasets/,
    # so site-packages mmaction2==0.13.0 is loaded unless mmaction.__path__ is extended.
    # Test standard mmaction2 backbone(clip) -> (x_slow, x_fast) and cls_head.avg_pool -> 2304-D.
    torch.manual_seed(0)
    clip = torch.randn(1, 3, 32, 224, 224, device=device)
    with torch.no_grad():
        x_slow_1, x_fast_1 = sf_model.backbone(clip)
        v_pooled_1 = torch.cat(
            [
                sf_model.cls_head.avg_pool(x_slow_1).flatten(1),
                sf_model.cls_head.avg_pool(x_fast_1).flatten(1),
            ],
            dim=1,
        )
        logits_v_1 = sf_model.cls_head((x_slow_1, x_fast_1))

        x_slow_2, x_fast_2 = sf_model.backbone(clip)
        v_pooled_2 = torch.cat(
            [
                sf_model.cls_head.avg_pool(x_slow_2).flatten(1),
                sf_model.cls_head.avg_pool(x_fast_2).flatten(1),
            ],
            dim=1,
        )

    sf_det_diff = float(torch.max(torch.abs(v_pooled_1 - v_pooled_2)).item())
    sf_finite = bool(torch.all(torch.isfinite(v_pooled_1)).item())

    # 2. VGGSound Audio (AVENet + AudioAttGenModule)
    aud_ckpt = torch.load(str(CKPT_DIR / "vggsound_avgpool.pth.tar"), map_location="cpu")
    aud_args = get_arguments()
    aud_model = AVENet(aud_args)
    aud_model.load_state_dict(aud_ckpt["model_state_dict"], strict=True)
    aud_model = aud_model.to(device).eval()
    for p in aud_model.parameters():
        p.requires_grad_(False)

    aud_cls = AudioAttGenModule()
    missing_cls, unexpected_cls = aud_cls.load_state_dict(aud_ckpt["model_state_dict"], strict=False)
    aud_cls.fc = torch.nn.Linear(512, 7)
    aud_cls = aud_cls.to(device).eval()
    for p in aud_cls.parameters():
        p.requires_grad_(False)

    torch.manual_seed(1)
    spec = torch.randn(1, 1, 257, 1004, device=device)
    with torch.no_grad():
        _, a_feat_1, _ = aud_model(spec)
        logits_a_1, a_emd_1 = aud_cls(a_feat_1)

        _, a_feat_2, _ = aud_model(spec)
        _, a_emd_2 = aud_cls(a_feat_2)

    aud_det_diff = float(torch.max(torch.abs(a_emd_1 - a_emd_2)).item())
    aud_finite = bool(torch.all(torch.isfinite(a_emd_1)).item())

    summary = {
        "device": device,
        "slowfast": {
            "x_slow_shape": list(x_slow_1.shape),
            "x_fast_shape": list(x_fast_1.shape),
            "v_emd_shape": list(v_pooled_1.shape),
            "logits_shape": list(logits_v_1.shape),
            "finite": sf_finite,
            "deterministic_max_diff": sf_det_diff,
            "exposes_spatiotemporal_tokens_before_head": True,
        },
        "vggsound": {
            "audio_feat_shape": list(a_feat_1.shape),
            "a_emd_shape": list(a_emd_1.shape),
            "logits_shape": list(logits_a_1.shape),
            "cls_missing_keys": list(missing_cls),
            "cls_unexpected_keys_count": len(unexpected_cls),
            "finite": aud_finite,
            "deterministic_max_diff": aud_det_diff,
            "exposes_spectrotemporal_tokens_before_head": True,
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

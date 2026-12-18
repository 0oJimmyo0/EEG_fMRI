"""TIL-1H H0.3: Corrected HAC frozen encoder fidelity smoke (SlowFast R101 2304-D RGB + AVENet 256-D Audio).

Runs a bounded batch-one A6000 smoke. Records checkpoint key/shape reconciliation, actual imported MMAction
module paths and vendored-vs-installed differences, strict load tensor equality, frozen eval mode, actual
primary pooled representations, finite checks, and deterministic-forward assertions.

Official reference: https://github.com/lihongzhao99/MMDG_Benchmark @ 82180e88b18004c8a21de79c02d7044424b0cbb9
Checkpoint sources: OpenMMLab SlowFast R101 Kinetics-400; VGGSound AVENet (H.pth.tar).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

MMDG_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/MMDG_Benchmark")
MMDG_ACT_ROOT = MMDG_ROOT / "Action recognition"
CKPT_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1r-hac-preflight/checkpoints")
SLOWFAST_CKPT = CKPT_DIR / "slowfast_r101_8x8x1_256e_kinetics400_rgb_20210218-0dd54025.pth"
VGGSOUND_CKPT = CKPT_DIR / "vggsound_avgpool.pth.tar"
OUT_JSON = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results/hac_encoder_smoke_v1.json")
EXPECTED_SHA256 = {
    "slowfast": "0dd540259c38edd49879c2d1995417a708212bd86c460022e836ab01330dda34",
    "vggsound": "6d89897c2e9be11ff296799137eedc7bbfbedae0cce2d7e70a7aab83f379535f",
}
DET_TOL = 1e-6


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(f"Encoder fidelity assertion failed: {msg}")


def _reconcile_state_dict(model_sd: dict[str, torch.Tensor], ckpt_sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    model_keys = list(model_sd.keys())
    ckpt_keys = list(ckpt_sd.keys())
    missing = sorted(set(model_keys) - set(ckpt_keys))
    unexpected = sorted(set(ckpt_keys) - set(model_keys))
    shape_mismatches = []
    dtype_mismatches = []
    max_abs_diff = 0.0
    exact_all = True
    for k in sorted(set(model_keys) & set(ckpt_keys)):
        a, b = model_sd[k], ckpt_sd[k]
        if tuple(a.shape) != tuple(b.shape):
            shape_mismatches.append({"key": k, "model": list(a.shape), "checkpoint": list(b.shape)})
            exact_all = False
            continue
        if a.dtype != b.dtype:
            dtype_mismatches.append({"key": k, "model": str(a.dtype), "checkpoint": str(b.dtype)})
            exact_all = False
        ac, bc = a.detach().cpu(), b.detach().cpu()
        if not torch.equal(ac, bc):
            exact_all = False
            if ac.is_floating_point() and bc.is_floating_point():
                max_abs_diff = max(max_abs_diff, float(torch.max(torch.abs(ac.double() - bc.double())).item()))
    return {
        "n_model_keys": len(model_keys),
        "n_checkpoint_keys": len(ckpt_keys),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "n_missing_keys": len(missing),
        "n_unexpected_keys": len(unexpected),
        "shape_mismatches": shape_mismatches,
        "dtype_mismatches": dtype_mismatches,
        "exact_loaded_tensors_equal": bool(exact_all and not missing and not unexpected and not shape_mismatches and not dtype_mismatches),
        "max_abs_tensor_diff_after_load": float(max_abs_diff),
    }


def _checkpoint_primary_coverage(
    model: torch.nn.Module, ckpt_sd: dict[str, torch.Tensor], primary_prefixes: tuple[str, ...]
) -> dict[str, Any]:
    state = model.state_dict()
    primary_names = [k for k in state if any(k.startswith(p) for p in primary_prefixes)]
    missing = sorted(set(primary_names) - set(ckpt_sd))
    unequal = []
    max_abs = 0.0
    for k in primary_names:
        if k in ckpt_sd and tuple(state[k].shape) == tuple(ckpt_sd[k].shape):
            if not torch.equal(state[k].detach().cpu(), ckpt_sd[k].detach().cpu()):
                unequal.append(k)
                if state[k].is_floating_point():
                    max_abs = max(max_abs, float(torch.max(torch.abs(state[k].detach().cpu().double() - ckpt_sd[k].detach().cpu().double())).item()))
        else:
            unequal.append(k)
    return {
        "primary_prefixes": list(primary_prefixes),
        "primary_state_entries": len(primary_names),
        "primary_missing_from_checkpoint": missing,
        "primary_n_unequal": len(unequal),
        "primary_max_abs_diff": float(max_abs),
        "primary_all_from_checkpoint_exact": bool(len(primary_names) > 0 and not missing and not unequal and max_abs == 0.0),
    }


def _freeze_eval(model: torch.nn.Module) -> dict[str, Any]:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    training_modules = [n for n, m in model.named_modules() if m.training]
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    return {
        "model_training_flag": bool(model.training),
        "n_modules_in_training_mode": len(training_modules),
        "n_requires_grad_parameters": len(trainable),
        "frozen_eval_verified": bool(
            (not model.training) and len(training_modules) == 0 and len(trainable) == 0
        ),
    }


def _mmaction_paths_and_diff() -> dict[str, Any]:
    import mmaction

    module_names = (
        "mmaction",
        "mmaction.apis.inference",
        "mmaction.models",
        "mmaction.models.backbones.resnet3d_slowfast",
        "mmaction.models.heads.slowfast_head",
        "mmaction.datasets.pipelines",
    )
    module_files = {}
    for name in module_names:
        mod = importlib.import_module(name)
        module_files[name] = str(Path(mod.__file__).resolve())

    installed_root = Path(mmaction.__file__).resolve().parent
    vendored_root = MMDG_ACT_ROOT / "mmaction"

    def _py_files(root: Path) -> set[str]:
        if not root.exists():
            return set()
        return {str(p.relative_to(root)) for p in root.rglob("*.py") if "__pycache__" not in p.parts}

    vendored = _py_files(vendored_root)
    installed = _py_files(installed_root)
    changed = []
    for rel in sorted(vendored & installed):
        if (vendored_root / rel).read_bytes() != (installed_root / rel).read_bytes():
            changed.append(rel)
    only_vendored = sorted(vendored - installed)
    only_installed = sorted(installed - vendored)
    vendored_version_file = vendored_root / "version.py"
    vendored_version = None
    if vendored_version_file.exists():
        for line in vendored_version_file.read_text(errors="replace").splitlines():
            if line.strip().startswith("__version__"):
                vendored_version = line.split("=", 1)[1].strip().strip("'\"")
                break
    sf_head_vendored_text = (vendored_root / "models/heads/slowfast_head.py").read_text(errors="replace") if (vendored_root / "models/heads/slowfast_head.py").exists() else ""
    sf_bb_vendored_text = (vendored_root / "models/backbones/resnet3d_slowfast.py").read_text(errors="replace") if (vendored_root / "models/backbones/resnet3d_slowfast.py").exists() else ""
    installed_resolved = str(Path(mmaction.__file__).resolve())
    return {
        "actual_imported_module_files": module_files,
        "actual_installed_mmaction_version": getattr(mmaction, "__version__", None),
        "actual_module_is_from_isolated_site_packages": bool("envs/hac-mmdg-py310" in installed_resolved),
        "actual_module_is_vendored_mmdg_mmaction": bool(str(vendored_root.resolve()) in installed_resolved),
        "vendored_mmaction_root": str(vendored_root),
        "installed_mmaction_root": str(installed_root),
        "vendored_version": vendored_version,
        "vendored_has_init_py": bool((vendored_root / "__init__.py").exists()),
        "installed_has_init_py": bool((installed_root / "__init__.py").exists()),
        "vendored_py_file_count": len(vendored),
        "installed_py_file_count": len(installed),
        "only_in_vendored": only_vendored,
        "n_only_in_installed": len(only_installed),
        "only_in_installed_sample": only_installed[:30],
        "changed_py_files": changed,
        "n_changed_py_files": len(changed),
        "notes": [
            "Vendored MMDG_Benchmark/Action recognition/mmaction lacks __init__.py and datasets/, so Python resolves the isolated mmaction==0.13.0 package from site-packages; actual imported paths are recorded above.",
            "Vendored SlowFastHead always defines extra fc_reduce/fc_cls(512) branch; installed 0.13.0 standard SlowFastHead has fc_cls(2304) matching the official Kinetics-400 checkpoint keys (1254 keys).",
            "Vendored SlowFast/resnet3d expose custom get_feature/get_predict helpers absent from installed 0.13.0; primary representation uses the standard backbone() and cls_head.avg_pool path.",
        ],
        "vendored_slowfast_head_has_fc_reduce_branch": bool("self.fc_reduce = nn.Linear(in_channels, self.reduce_channel_num)" in sf_head_vendored_text),
        "vendored_slowfast_backbone_has_get_feature": bool("def get_feature" in sf_bb_vendored_text),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default=str(OUT_JSON))
    args = parser.parse_args()
    device = torch.device(args.device)
    _require(device.type == "cuda" and torch.cuda.is_available(), "bounded A6000 smoke requires CUDA device")
    device_name = torch.cuda.get_device_name(0)
    _require("A6000" in device_name, f"expected A6000 device, got {device_name}")

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    sys.path.insert(0, str(MMDG_ACT_ROOT))
    from mmaction.apis import init_recognizer
    from VGGSound.model import AVENet
    from VGGSound.models.resnet import AudioAttGenModule
    from VGGSound.test import get_arguments
    from dataloaders.dataloader_HAC import get_spectrogram_piece

    paths_info = _mmaction_paths_and_diff()
    _require(paths_info["actual_module_is_from_isolated_site_packages"], "MMAction not imported from isolated env")
    _require(not paths_info["actual_module_is_vendored_mmdg_mmaction"], "MMAction unexpectedly imported vendored tree")

    sf_sha = _sha256_file(SLOWFAST_CKPT)
    aud_sha = _sha256_file(VGGSOUND_CKPT)
    _require(sf_sha == EXPECTED_SHA256["slowfast"], f"SlowFast checkpoint SHA mismatch: {sf_sha}")
    _require(aud_sha == EXPECTED_SHA256["vggsound"], f"VGGSound checkpoint SHA mismatch: {aud_sha}")

    # ---------------- SlowFast R101 RGB (approved primary 2304-D globally pooled) ----------------
    cfg_path = str(MMDG_ACT_ROOT / "configs/recognition/slowfast/slowfast_r101_8x8x1_256e_kinetics400_rgb.py")
    sf_model = init_recognizer(cfg_path, None, device="cpu", use_frames=True)
    sf_ckpt = torch.load(str(SLOWFAST_CKPT), map_location="cpu")
    sf_sd = sf_ckpt["state_dict"] if isinstance(sf_ckpt, dict) and "state_dict" in sf_ckpt else sf_ckpt
    _require(isinstance(sf_sd, dict), "SlowFast checkpoint has no state_dict mapping")
    sf_reconcile = _reconcile_state_dict(sf_model.state_dict(), sf_sd)
    _require(sf_reconcile["n_missing_keys"] == 0, f"SlowFast missing keys: {sf_reconcile['missing_keys'][:5]}")
    _require(sf_reconcile["n_unexpected_keys"] == 0, f"SlowFast unexpected keys: {sf_reconcile['unexpected_keys'][:5]}")
    _require(len(sf_reconcile["shape_mismatches"]) == 0, f"SlowFast shape mismatches: {sf_reconcile['shape_mismatches'][:5]}")
    _require(len(sf_reconcile["dtype_mismatches"]) == 0, f"SlowFast dtype mismatches: {sf_reconcile['dtype_mismatches'][:5]}")
    sf_model.load_state_dict(sf_sd, strict=True)
    sf_reconcile = _reconcile_state_dict(sf_model.state_dict(), sf_sd)
    _require(sf_reconcile["exact_loaded_tensors_equal"], "SlowFast loaded tensors not exactly equal to checkpoint")
    sf_primary_cov = _checkpoint_primary_coverage(sf_model, sf_sd, ("backbone.",))
    _require(sf_primary_cov["primary_all_from_checkpoint_exact"], "SlowFast primary backbone params not all exact from checkpoint")
    sf_prefix_counts: dict[str, int] = {}
    for k in sf_sd:
        pref = k.split(".", 1)[0]
        sf_prefix_counts[pref] = sf_prefix_counts.get(pref, 0) + 1

    sf_model = sf_model.to(device).eval()
    sf_frozen = _freeze_eval(sf_model)
    _require(sf_frozen["frozen_eval_verified"], "SlowFast frozen eval mode not verified")

    torch.manual_seed(0)
    clip_cpu = torch.randn(1, 3, 32, 224, 224, dtype=torch.float32)
    clip = clip_cpu.to(device)
    with torch.no_grad():
        x_slow_1, x_fast_1 = sf_model.backbone(clip)
        v_pool_1 = torch.cat(
            [sf_model.cls_head.avg_pool(x_slow_1).flatten(1), sf_model.cls_head.avg_pool(x_fast_1).flatten(1)], dim=1
        )
        logits_v_1 = sf_model.cls_head((x_slow_1, x_fast_1))
        x_slow_2, x_fast_2 = sf_model.backbone(clip)
        v_pool_2 = torch.cat(
            [sf_model.cls_head.avg_pool(x_slow_2).flatten(1), sf_model.cls_head.avg_pool(x_fast_2).flatten(1)], dim=1
        )
        logits_v_2 = sf_model.cls_head((x_slow_2, x_fast_2))
    sf_pool_manual = torch.cat([x_slow_1.mean(dim=(2, 3, 4)), x_fast_1.mean(dim=(2, 3, 4))], dim=1)
    sf_pool_def_diff = float(torch.max(torch.abs(v_pool_1 - sf_pool_manual)).item())
    sf_det_diff = float(torch.max(torch.abs(v_pool_1 - v_pool_2)).item())
    sf_logits_det_diff = float(torch.max(torch.abs(logits_v_1 - logits_v_2)).item())
    sf_finite = bool(torch.all(torch.isfinite(v_pool_1)).item() and torch.all(torch.isfinite(v_pool_2)).item() and torch.all(torch.isfinite(logits_v_1)).item())
    _require(list(v_pool_1.shape) == [1, 2304], f"SlowFast primary pooled shape != [1,2304]: {list(v_pool_1.shape)}")
    _require(list(x_slow_1.shape) == [1, 2048, 8, 7, 7] and list(x_fast_1.shape) == [1, 256, 32, 7, 7], "SlowFast intermediate shapes unexpected")
    _require(list(logits_v_1.shape) == [1, 400], f"SlowFast logits shape unexpected: {list(logits_v_1.shape)}")
    _require(sf_finite, "SlowFast non-finite forward output")
    _require(sf_det_diff <= DET_TOL, f"SlowFast non-deterministic forward diff {sf_det_diff}")
    _require(sf_logits_det_diff <= DET_TOL, f"SlowFast non-deterministic logits diff {sf_logits_det_diff}")
    _require(sf_pool_def_diff <= 1e-5, f"SlowFast cls_head.avg_pool differs from explicit global mean: {sf_pool_def_diff}")

    # ---------------- VGGSound AVENet Audio (approved primary 256-D layer3 feature mean pooled) ----------------
    aud_ckpt = torch.load(str(VGGSOUND_CKPT), map_location="cpu")
    _require(isinstance(aud_ckpt, dict) and "model_state_dict" in aud_ckpt, "VGGSound checkpoint missing model_state_dict")
    aud_sd = aud_ckpt["model_state_dict"]
    aud_model = AVENet(get_arguments())
    aud_reconcile = _reconcile_state_dict(aud_model.state_dict(), aud_sd)
    _require(aud_reconcile["n_missing_keys"] == 0, f"AVENet missing keys: {aud_reconcile['missing_keys'][:5]}")
    _require(aud_reconcile["n_unexpected_keys"] == 0, f"AVENet unexpected keys: {aud_reconcile['unexpected_keys'][:5]}")
    _require(len(aud_reconcile["shape_mismatches"]) == 0, f"AVENet shape mismatches: {aud_reconcile['shape_mismatches'][:5]}")
    _require(len(aud_reconcile["dtype_mismatches"]) == 0, f"AVENet dtype mismatches: {aud_reconcile['dtype_mismatches'][:5]}")
    aud_model.load_state_dict(aud_sd, strict=True)
    aud_reconcile = _reconcile_state_dict(aud_model.state_dict(), aud_sd)
    _require(aud_reconcile["exact_loaded_tensors_equal"], "AVENet loaded tensors not exactly equal to checkpoint")
    aud_primary_cov = _checkpoint_primary_coverage(
        aud_model, aud_sd, ("audnet.conv1", "audnet.bn1", "audnet.layer1", "audnet.layer2", "audnet.layer3")
    )
    _require(aud_primary_cov["primary_all_from_checkpoint_exact"], "AVENet primary layers not all exact from checkpoint")

    aud_model = aud_model.to(device).eval()
    aud_frozen = _freeze_eval(aud_model)
    _require(aud_frozen["frozen_eval_verified"], "AVENet frozen eval mode not verified")

    official_spec = get_spectrogram_piece(
        np.zeros(160000, dtype=np.float64), 0.0, 10.0, 10.0, 16000, training=False
    )
    official_spec_shape = list(official_spec.shape)
    _require(official_spec_shape == [257, 1004], f"Unexpected official HAC spectrogram shape: {official_spec_shape}")
    torch.manual_seed(1)
    spec_cpu = torch.randn(1, 1, 257, 1004, dtype=torch.float32)
    spec = spec_cpu.to(device)
    with torch.no_grad():
        _, a_feat_1, _ = aud_model(spec)
        a_pool_1 = a_feat_1.mean(dim=(2, 3))
        _, a_feat_2, _ = aud_model(spec)
        a_pool_2 = a_feat_2.mean(dim=(2, 3))
    aud_det_diff = float(torch.max(torch.abs(a_pool_1 - a_pool_2)).item())
    aud_feat_det_diff = float(torch.max(torch.abs(a_feat_1 - a_feat_2)).item())
    aud_finite = bool(torch.all(torch.isfinite(a_feat_1)).item() and torch.all(torch.isfinite(a_pool_1)).item())
    _require(list(a_feat_1.shape) == [1, 256, 17, 63], f"AVENet primary feature map shape unexpected: {list(a_feat_1.shape)}")
    _require(list(a_pool_1.shape) == [1, 256], f"AVENet primary pooled shape != [1,256]: {list(a_pool_1.shape)}")
    _require(aud_finite, "AVENet non-finite forward output")
    _require(aud_det_diff <= DET_TOL, f"AVENet non-deterministic pooled forward diff {aud_det_diff}")
    _require(aud_feat_det_diff <= DET_TOL, f"AVENet non-deterministic feature diff {aud_feat_det_diff}")

    # Explicitly excluded 512-D AudioAttGenModule diagnostic: partial initialization, never a primary frozen feature.
    aud_cls_excluded = AudioAttGenModule()
    cls_missing, cls_unexpected = aud_cls_excluded.load_state_dict(aud_sd, strict=False)
    excluded_attgen = {
        "approved_primary": False,
        "used_in_primary_representation": False,
        "reason": "Partially initialized under strict=False (layer4/fc missing); deterministic random initialization is not pretrained fidelity.",
        "n_missing_keys": len(cls_missing),
        "missing_keys": list(cls_missing),
        "n_missing_layer4_keys": int(sum(str(k).startswith("layer4.") for k in cls_missing)),
        "n_unexpected_keys": len(cls_unexpected),
    }

    sf_assertions = {
        "checkpoint_sha256_matches": True,
        "state_dict_exact_key_and_shape_reconciliation": True,
        "all_loaded_tensors_exact_equal_checkpoint": True,
        "primary_backbone_all_from_checkpoint_exact": True,
        "frozen_eval_verified": True,
        "primary_pooled_shape_2304": bool(list(v_pool_1.shape) == [1, 2304]),
        "finite_outputs": sf_finite,
        "deterministic_forward_within_1e-6": bool(sf_det_diff <= DET_TOL and sf_logits_det_diff <= DET_TOL),
        "cls_head_avg_pool_equals_global_mean": bool(sf_pool_def_diff <= 1e-10),
    }
    aud_assertions = {
        "checkpoint_sha256_matches": True,
        "state_dict_exact_key_and_shape_reconciliation": True,
        "all_loaded_tensors_exact_equal_checkpoint": True,
        "primary_layers_all_from_checkpoint_exact": True,
        "frozen_eval_verified": True,
        "primary_feature_map_shape_256x17x63": bool(list(a_feat_1.shape) == [1, 256, 17, 63]),
        "primary_pooled_shape_256": bool(list(a_pool_1.shape) == [1, 256]),
        "finite_outputs": aud_finite,
        "deterministic_forward_within_1e-6": bool(aud_det_diff <= DET_TOL and aud_feat_det_diff <= DET_TOL),
    }
    _require(all(sf_assertions.values()), f"SlowFast assertions marked failed: {[k for k,v in sf_assertions.items() if not v]}")
    _require(all(aud_assertions.values()), f"Audio assertions marked failed: {[k for k,v in aud_assertions.items() if not v]}")

    summary = {
        "schema_version": "til1h_hac_encoder_smoke_v1",
        "status": "PASS",
        "device": {
            "requested": args.device,
            "name": device_name,
            "is_a6000": bool("A6000" in device_name),
            "batch_size": 1,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "deterministic_tolerance": DET_TOL,
        },
        "checkpoints": {
            "slowfast": {"path": str(SLOWFAST_CKPT), "sha256": sf_sha, "expected_sha256": EXPECTED_SHA256["slowfast"], "sha256_matches": True},
            "vggsound": {"path": str(VGGSOUND_CKPT), "sha256": aud_sha, "expected_sha256": EXPECTED_SHA256["vggsound"], "sha256_matches": True},
        },
        "mmaction": paths_info,
        "slowfast": {
            "checkpoint_key_reconciliation": {
                **sf_reconcile,
                "checkpoint_key_prefix_counts": sf_prefix_counts,
            },
            "primary_checkpoint_coverage": sf_primary_cov,
            "frozen_eval": sf_frozen,
            "primary_representation": {
                "approved_definition": "SlowFast R101, globally pooled, 2304-D",
                "x_slow_shape": list(x_slow_1.shape),
                "x_fast_shape": list(x_fast_1.shape),
                "pooled_shape": list(v_pool_1.shape),
                "pooled_dim": int(v_pool_1.shape[1]),
                "logits_shape": list(logits_v_1.shape),
                "finite": sf_finite,
                "deterministic_pooled_max_abs_diff": sf_det_diff,
                "deterministic_logits_max_abs_diff": sf_logits_det_diff,
                "cls_head_avg_pool_vs_global_mean_max_abs_diff": sf_pool_def_diff,
            },
            "assertions": sf_assertions,
        },
        "audio": {
            "official_spectrogram_shape": official_spec_shape,
            "checkpoint_key_reconciliation": aud_reconcile,
            "primary_checkpoint_coverage": aud_primary_cov,
            "frozen_eval": aud_frozen,
            "primary_representation": {
                "approved_definition": "AVENet pretrained feature map, mean pooled over spectrotemporal dimensions, 256-D",
                "feature_map_shape": list(a_feat_1.shape),
                "pooled_shape": list(a_pool_1.shape),
                "pooled_dim": int(a_pool_1.shape[1]),
                "finite": aud_finite,
                "deterministic_feature_max_abs_diff": aud_feat_det_diff,
                "deterministic_pooled_max_abs_diff": aud_det_diff,
            },
            "excluded_audio_attgen_512d": excluded_attgen,
            "assertions": aud_assertions,
        },
        "assertions_all_passed": bool(all(sf_assertions.values()) and all(aud_assertions.values())),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"WROTE {out_path}")
    print(json.dumps({
        "status": summary["status"],
        "device": summary["device"],
        "slowfast_pooled_shape": list(v_pool_1.shape),
        "slowfast_det_diff": sf_det_diff,
        "audio_pooled_shape": list(a_pool_1.shape),
        "audio_det_diff": aud_det_diff,
        "assertions_all_passed": summary["assertions_all_passed"],
    }, indent=2))


if __name__ == "__main__":
    main()

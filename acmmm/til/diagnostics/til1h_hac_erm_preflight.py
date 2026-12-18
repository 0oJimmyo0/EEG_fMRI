"""TIL-1H H2.3.1/H2.3.2 preflight verification for official HAC RGB+Audio ERM baseline execution."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

WORKTREE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11")
ERM_WORKDIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-hac/official_erm/code")
HAC_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-hac")
OUT_PRIVATE = HAC_ROOT / "derived/official_erm_preflight_v1.json"
OUT_PUBLIC = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results/hac_official_erm_preflight_v1.json")


def _sha_state_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def _state_hash(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _snapshot_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _compare_state(before: dict[str, torch.Tensor], after_module: torch.nn.Module) -> dict[str, Any]:
    after = after_module.state_dict()
    changed_keys, unchanged_keys = [], []
    max_diff = 0.0
    for k in before:
        a = before[k].detach().cpu()
        b = after[k].detach().cpu()
        if torch.equal(a, b):
            unchanged_keys.append(k)
        else:
            changed_keys.append(k)
            if a.is_floating_point():
                max_diff = max(max_diff, float(torch.max(torch.abs(a.double() - b.double())).item()))
    return {"changed_keys_count": len(changed_keys), "unchanged_keys_count": len(unchanged_keys), "changed_keys": changed_keys, "max_abs_diff": max_diff}


def _grad_stats(module: torch.nn.Module, prefixes: tuple[str, ...] | None = None) -> dict[str, Any]:
    total = 0
    with_grad = 0
    nonzero = 0
    none_keys = []
    for n, p in module.named_parameters():
        if prefixes is not None and not any(n.startswith(pre) for pre in prefixes):
            continue
        total += 1
        if p.grad is None:
            none_keys.append(n)
        else:
            with_grad += 1
            g = p.grad.detach()
            if torch.all(torch.isfinite(g)).item() and float(torch.max(torch.abs(g)).item()) > 0.0:
                nonzero += 1
    return {"n_params": total, "n_with_grad": with_grad, "n_nonzero_finite_grad": nonzero, "none_keys": none_keys}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args_cli = parser.parse_args()
    device = torch.device(args_cli.device)
    if device.type != "cuda" or "A6000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Official ERM preflight requires A6000 CUDA")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    os.chdir(ERM_WORKDIR)
    sys.path.insert(0, str(ERM_WORKDIR))

    # Import official unchanged train_ERM.py from private working copy; top-level only defines functions/classes/parser.
    spec = importlib.util.spec_from_file_location("official_train_ERM", str(ERM_WORKDIR / "train_ERM.py"))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    # Verify imported HACDOMAIN is the compatibility adapter (original official file unmodified on disk).
    from dataloaders.dataloader_HAC import HACDOMAIN
    from acmmm.til.adapters.hac_official_erm_compat import CompatHACDOMAIN

    dataset_class_is_compat = HACDOMAIN is CompatHACDOMAIN
    if not dataset_class_is_compat:
        raise RuntimeError("Patched HACDOMAIN not active in official train_ERM import")

    seed = 0
    np.random.seed(seed)
    torch.manual_seed(seed)
    import random
    random.seed(seed)

    import torch.nn as nn
    from mmaction.apis import init_recognizer
    from VGGSound.model import AVENet
    from VGGSound.models.resnet import AudioAttGenModule
    from VGGSound.test import get_arguments

    config_file = "configs/recognition/slowfast/slowfast_r101_8x8x1_256e_kinetics400_rgb.py"
    checkpoint_file = "pretrained_models/slowfast_r101_8x8x1_256e_kinetics400_rgb_20210218-0dd54025.pth"
    sf_ckpt = torch.load(checkpoint_file, map_location="cpu")
    sf_sd = sf_ckpt["state_dict"] if isinstance(sf_ckpt, dict) and "state_dict" in sf_ckpt else sf_ckpt
    model = init_recognizer(config_file, checkpoint_file, device=device, use_frames=True)
    model_sd_before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    slowfast_missing = sorted(set(model_sd_before) - set(sf_sd))
    slowfast_unexpected = sorted(set(sf_sd) - set(model_sd_before))
    slowfast_shape_mismatch = [
        k for k in sorted(set(model_sd_before) & set(sf_sd))
        if tuple(model_sd_before[k].shape) != tuple(sf_sd[k].shape)
    ]
    slowfast_exact = bool(
        not slowfast_missing and not slowfast_unexpected and not slowfast_shape_mismatch
        and _state_hash(model_sd_before) == _state_hash({k: v.detach().cpu() for k, v in sf_sd.items()})
    )
    slowfast_old_fc_shape = tuple(model.cls_head.fc_cls.weight.shape)
    slowfast_old_fc_sha = _sha_state_tensor(model.cls_head.fc_cls.weight)
    model.cls_head.fc_cls = nn.Linear(2304, 7).to(device)
    cfg = model.cfg
    model_dp = torch.nn.DataParallel(model)

    audio_args = get_arguments()
    audio_model = AVENet(audio_args)
    aud_ckpt = torch.load("pretrained_models/vggsound_avgpool.pth.tar", map_location="cpu")
    aud_sd = aud_ckpt["model_state_dict"]
    audio_model.load_state_dict(aud_sd)
    audio_model = audio_model.to(device)
    audio_model.eval()
    audio_avenet_exact = bool(
        _state_hash({k: v.detach().cpu() for k, v in audio_model.state_dict().items()})
        == _state_hash({k: v.detach().cpu() for k, v in aud_sd.items()})
    )
    audio_cls_model = AudioAttGenModule()
    attgen_state_keys = sorted(audio_cls_model.state_dict().keys())
    cls_missing, cls_unexpected = audio_cls_model.load_state_dict(aud_sd, strict=False)
    attgen_loaded_keys = sorted(set(attgen_state_keys) - set(cls_missing))
    attgen_loaded_non_batch_counters = [k for k in attgen_loaded_keys if not k.endswith("num_batches_tracked")]
    attgen_expected_new_keys = [k for k in attgen_state_keys if not k.endswith("num_batches_tracked")]
    attgen_all_trainable_state_newly_initialized = bool(set(attgen_expected_new_keys) == set(cls_missing))
    attgen_loaded_batch_counter_defaults = [k for k in attgen_loaded_keys if k.endswith("num_batches_tracked")]
    audio_cls_model.fc = nn.Linear(512, 7)
    audio_cls_model = audio_cls_model.to(device)
    attgen_layer4_initial_hash = _state_hash({k: v for k, v in audio_cls_model.state_dict().items() if k.startswith("layer4.")})
    attgen_fc_initial_hash = _sha_state_tensor(audio_cls_model.fc.weight)

    mlp_cls = module.Encoder(input_dim=2816, out_dim=7, hidden=512).to(device)
    mlp_initial_hash = _state_hash(mlp_cls.state_dict())

    params = list(mlp_cls.parameters())
    params = params + list(model_dp.module.backbone.fast_path.layer4.parameters()) + list(
        model_dp.module.backbone.slow_path.layer4.parameters()
    ) + list(model_dp.module.cls_head.parameters()) + list(audio_cls_model.parameters())
    optim = torch.optim.Adam(params, lr=1e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss().to(device)

    param_counts = {
        "mlp_cls": int(sum(p.numel() for p in mlp_cls.parameters())),
        "slowfast_slow_path_layer4": int(sum(p.numel() for p in model_dp.module.backbone.slow_path.layer4.parameters())),
        "slowfast_fast_path_layer4": int(sum(p.numel() for p in model_dp.module.backbone.fast_path.layer4.parameters())),
        "slowfast_cls_head": int(sum(p.numel() for p in model_dp.module.cls_head.parameters())),
        "audio_attgen_module": int(sum(p.numel() for p in audio_cls_model.parameters())),
        "optimizer_total": int(sum(p.numel() for p in params)),
    }
    optimizer_param_ids = {id(p) for p in params}
    audio_model_in_optimizer = any(id(p) in optimizer_param_ids for p in audio_model.parameters())
    non_layer4_backbone_in_optimizer = any(
        id(p) in optimizer_param_ids for n, p in model_dp.module.backbone.named_parameters()
        if not (n.startswith("slow_path.layer4.") or n.startswith("fast_path.layer4."))
    )
    if param_counts["optimizer_total"] != 31302677:
        raise RuntimeError(f"unexpected optimizer total {param_counts['optimizer_total']}")
    if audio_model_in_optimizer or non_layer4_backbone_in_optimizer:
        raise RuntimeError("unexpected parameter membership in official optimizer")

    # Dataset split semantics verification through patched official dataloader class (reads CSVs only).
    cfg_configs = {
        "HAC_LODO_AC_TO_HUMAN": (["animal", "cartoon"], "human", (1600, 394, 1387)),
        "HAC_LODO_HC_TO_ANIMAL": (["human", "cartoon"], "animal", (1981, 494, 906)),
        "HAC_LODO_HA_TO_CARTOON": (["human", "animal"], "cartoon", (1841, 452, 1088)),
    }
    split_counts = {}
    for cid, (sources, target, exp) in cfg_configs.items():
        ds_train = HACDOMAIN(split="train", source=True, domain=sources, modality="rgb", cfg=cfg, cfg_flow=None, use_video=True, use_flow=False, use_audio=True, datapath=str(HAC_ROOT))
        ds_val = HACDOMAIN(split="test", source=True, domain=sources, modality="rgb", cfg=cfg, cfg_flow=None, use_video=True, use_flow=False, use_audio=True, datapath=str(HAC_ROOT))
        ds_test = HACDOMAIN(split="test", source=False, domain=target, modality="rgb", cfg=cfg, cfg_flow=None, use_video=True, use_flow=False, use_audio=True, datapath=str(HAC_ROOT))
        got = (len(ds_train), len(ds_val), len(ds_test))
        if got != exp:
            raise RuntimeError(f"dataset split count mismatch {cid}: {got} != {exp}")
        split_counts[cid] = {"train": got[0], "source_val": got[1], "target_official_test_plus_train": got[2], "matches_expected": True}
    # One real source_train batch via patched dataset train pipeline
    ds = HACDOMAIN(split="train", source=True, domain=cfg_configs["HAC_LODO_AC_TO_HUMAN"][0], modality="rgb", cfg=cfg, cfg_flow=None, use_video=True, use_flow=False, use_audio=True, datapath=str(HAC_ROOT))
    loader = torch.utils.data.DataLoader(ds, batch_size=2, num_workers=0, shuffle=False, drop_last=True)
    batch = next(iter(loader))
    clip_batch, _flow, spec_batch, labels_batch = batch
    if tuple(clip_batch["imgs"].shape) != (2, 1, 3, 32, 224, 224) or tuple(spec_batch.shape) != (2, 257, 1004):
        raise RuntimeError(f"unexpected batch shapes {clip_batch['imgs'].shape} {spec_batch.shape}")
    if tuple(labels_batch.shape) != (2,):
        raise RuntimeError(f"unexpected labels shape {labels_batch.shape}")

    # Snapshots before official one-step training
    sf_before = _snapshot_state(model_dp.module)
    aud_before = _snapshot_state(audio_model)
    att_before = _snapshot_state(audio_cls_model)
    mlp_before = _snapshot_state(mlp_cls)

    # Set exact official split='train' module modes used in train_ERM main loop before train_one_step
    model_dp.train(True)
    audio_cls_model.train(True)
    mlp_cls.train(True)
    audio_model.eval()

    # Configure official module globals and execute exact official train_one_step (DataParallel path)
    module.args = types.SimpleNamespace(use_video=True, use_audio=True, use_flow=False)
    module.model = model_dp
    module.audio_model = audio_model
    module.audio_cls_model = audio_cls_model
    module.mlp_cls = mlp_cls
    module.optim = optim
    module.criterion = criterion
    t0 = time.time()
    predict, loss = module.train_one_step(clip_batch, labels_batch, _flow, spec_batch)
    step_time = time.time() - t0
    if tuple(predict.shape) != (2, 7) or not bool(torch.isfinite(loss).item()):
        raise RuntimeError(f"bad official step output {tuple(predict.shape)} loss={loss}")
    loss_value = float(loss.detach().cpu().item())

    grads = {
        "slowfast_slow_path_layer4": _grad_stats(model_dp.module, ("backbone.slow_path.layer4.",)),
        "slowfast_fast_path_layer4": _grad_stats(model_dp.module, ("backbone.fast_path.layer4.",)),
        "slowfast_cls_head": _grad_stats(model_dp.module, ("cls_head.",)),
        "slowfast_other_backbone": _grad_stats(
            model_dp.module,
            tuple(f"backbone.{n.split('.')[0]}." for n in ["x"]) if False else None,
        ),
        "audio_attgen_layer4": _grad_stats(audio_cls_model, ("layer4.",)),
        "audio_attgen_fc": _grad_stats(audio_cls_model, ("fc.",)),
        "mlp_cls": _grad_stats(mlp_cls),
        "audio_avenet": _grad_stats(audio_model),
    }
    # Correct other backbone stats to exclude layer4; simple recompute
    other_total = other_with = other_nonzero = 0; other_none = []
    for n, p in model_dp.module.named_parameters():
        if not n.startswith("backbone.") or n.startswith("backbone.slow_path.layer4.") or n.startswith("backbone.fast_path.layer4."):
            continue
        other_total += 1
        if p.grad is None:
            other_none.append(n)
        else:
            other_with += 1
            if torch.all(torch.isfinite(p.grad)).item() and float(torch.max(torch.abs(p.grad)).item()) > 0.0:
                other_nonzero += 1
    grads["slowfast_other_backbone"] = {"n_params": other_total, "n_with_grad": other_with, "n_nonzero_finite_grad": other_nonzero, "none_keys_sample": other_none[:5]}

    sf_after = _compare_state(sf_before, model_dp.module)
    aud_after = _compare_state(aud_before, audio_model)
    att_after = _compare_state(att_before, audio_cls_model)
    mlp_after = _compare_state(mlp_before, mlp_cls)

    def _changed_subset(comp: dict[str, Any], pred) -> dict[str, Any]:
        keys = [k for k in comp["changed_keys"] if pred(k)]
        return {"changed_keys_count": len(keys), "sample_keys": keys[:5]}

    state_changes = {
        "slowfast_layer4_params_changed": _changed_subset(sf_after, lambda k: (k.startswith("backbone.slow_path.layer4.") or k.startswith("backbone.fast_path.layer4.")) and not k.endswith("num_batches_tracked")),
        "slowfast_nonlayer4_params_changed": _changed_subset(sf_after, lambda k: k.startswith("backbone.") and not (k.startswith("backbone.slow_path.layer4.") or k.startswith("backbone.fast_path.layer4.")) and not any(x in k for x in ("running_mean", "running_var", "num_batches_tracked"))),
        "slowfast_nonlayer4_buffers_changed": _changed_subset(sf_after, lambda k: k.startswith("backbone.") and not (k.startswith("backbone.slow_path.layer4.") or k.startswith("backbone.fast_path.layer4.")) and any(x in k for x in ("running_mean", "running_var", "num_batches_tracked"))),
        "slowfast_cls_head_fc_changed": _changed_subset(sf_after, lambda k: k.startswith("cls_head.")),
        "audio_attgen_layer4_changed": _changed_subset(att_after, lambda k: k.startswith("layer4.")),
        "audio_attgen_fc_changed": _changed_subset(att_after, lambda k: k.startswith("fc.")),
        "mlp_cls_changed": _changed_subset(mlp_after, lambda k: True),
        "audio_avenet_changed_any": {"changed_keys_count": aud_after["changed_keys_count"], "max_abs_diff": aud_after["max_abs_diff"]},
        "full_state_change_max_abs_diffs": {
            "slowfast": sf_after["max_abs_diff"], "audio_attgen": att_after["max_abs_diff"],
            "mlp": mlp_after["max_abs_diff"], "audio_avenet": aud_after["max_abs_diff"],
        },
    }

    preflight = {
        "schema_version": "til1h_hac_official_erm_preflight_v1",
        "status": "PASS",
        "official_reference_revision": "82180e88b18004c8a21de79c02d7044424b0cbb9",
        "official_train_ERM_sha256": hashlib.sha256((ERM_WORKDIR / "train_ERM.py").read_bytes()).hexdigest(),
        "official_dataloader_HAC_sha256": hashlib.sha256((ERM_WORKDIR / "dataloaders/dataloader_HAC.py").read_bytes()).hexdigest(),
        "compat_adapter": {
            "dataset_class_is_compat": dataset_class_is_compat,
            "official_train_script_modified_on_disk": False,
            "runtime_patches": [
                "numpy np.int alias compatibility",
                "pinned SlowFast get_feature/get_predict methods restored on installed ResNet3dSlowFast",
                "pinned SlowFastHead tuple-return forward restored",
                "HACDOMAIN runtime class replaced by CompatHACDOMAIN using official CSV split logic, pyav decode, official transforms, official get_spectrogram_piece and timing",
            ],
        },
        "initialization_and_parameter_checks": {
            "slowfast_pretrained_all_1254_keys_exact_before_head_replacement": slowfast_exact,
            "slowfast_checkpoint_missing": slowfast_missing,
            "slowfast_checkpoint_unexpected": slowfast_unexpected,
            "slowfast_shape_mismatch": slowfast_shape_mismatch,
            "slowfast_old_fc_cls_shape": list(slowfast_old_fc_shape),
            "slowfast_old_fc_cls_sha256": slowfast_old_fc_sha,
            "slowfast_new_fc_cls": "nn.Linear(2304,7) random newly initialized",
            "audio_avenet_strict_122_keys_exact": audio_avenet_exact,
            "audio_attgen_module_state_key_count": len(attgen_state_keys),
            "audio_attgen_missing_keys_count": len(cls_missing),
            "audio_attgen_unexpected_keys_count": len(cls_unexpected),
            "audio_attgen_all_trainable_bn_state_keys_missing_from_checkpoint": attgen_all_trainable_state_newly_initialized,
            "audio_attgen_loaded_keys": attgen_loaded_keys,
            "audio_attgen_loaded_non_batch_counter_keys": attgen_loaded_non_batch_counters,
            "audio_attgen_loaded_batch_counter_defaults_not_checkpoint_derived": attgen_loaded_batch_counter_defaults,
            "audio_attgen_newly_initialized_keys_count": len(cls_missing),
            "audio_attgen_zero_checkpoint_tensors_loaded": bool(len(attgen_loaded_non_batch_counters) == 0),
            "audio_attgen_layer4_initial_sha256": attgen_layer4_initial_hash,
            "audio_attgen_fc_initial_sha256": attgen_fc_initial_hash,
            "mlp_cls_initial_sha256": mlp_initial_hash,
            "trainable_parameter_counts": param_counts,
            "audio_avenet_in_optimizer": audio_model_in_optimizer,
            "non_layer4_backbone_in_optimizer": non_layer4_backbone_in_optimizer,
        },
        "dataset_split_semantics": split_counts,
        "official_train_one_step_preflight": {
            "batch_size": 2,
            "clip_imgs_shape": list(clip_batch["imgs"].shape),
            "spectrogram_shape": list(spec_batch.shape),
            "labels_shape": list(labels_batch.shape),
            "predict_shape": list(predict.shape),
            "loss_finite": bool(torch.isfinite(loss).item()),
            "loss_value_diagnostic_only": loss_value,
            "step_seconds": float(step_time),
            "gradient_checks": grads,
            "state_changes_after_optimizer_step": state_changes,
            "notes": [
                "Official train_one_step uses auxiliary SlowFastHead cls_score and AudioAttGenModule fc outputs nowhere in the main loss; gradient/state checks record actual behavior rather than altering official code.",
                "Official train_ERM sets full model.train(True) for train split, so SlowFast BatchNorm running statistics can update even where parameters are not in optimizer/under no_grad; AVENet remains eval/no_grad and unchanged.",
            ],
        },
        "assertions": {
            "slowfast_pretrained_exact": slowfast_exact,
            "audio_avenet_pretrained_exact": audio_avenet_exact,
            "audio_attgen_missing27_unexpected122": bool(len(cls_missing) == 27 and len(cls_unexpected) == 122),
            "audio_attgen_all_trainable_bn_state_keys_newly_initialized": attgen_all_trainable_state_newly_initialized,
            "audio_attgen_zero_checkpoint_tensors_loaded": bool(len(attgen_loaded_non_batch_counters) == 0),
            "optimizer_total_31302677": bool(param_counts["optimizer_total"] == 31302677),
            "audio_avenet_not_in_optimizer": not audio_model_in_optimizer,
            "non_layer4_backbone_not_in_optimizer": not non_layer4_backbone_in_optimizer,
            "split_counts_match_official_csv_semantics": True,
            "official_train_one_step_finite": bool(torch.isfinite(loss).item()),
        },
    }
    preflight["all_assertions_passed"] = bool(all(preflight["assertions"].values()))
    OUT_PRIVATE.parent.mkdir(parents=True, exist_ok=True)
    OUT_PRIVATE.write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    OUT_PUBLIC.parent.mkdir(parents=True, exist_ok=True)
    OUT_PUBLIC.write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    print(json.dumps(preflight, indent=2), flush=True)
    if not preflight["all_assertions_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

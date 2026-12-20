"""A1-E0R2 R3 bounded GPU throughput probes for official SynIB unimodal backbones.

Executes at most 100 optimizer steps each for Audio_ResNet and Video_ResNet on
Protocol-R source_train only, seed 0, official batch size 64, official Adam
learning rates/weight decay/eps, official datasets/preprocessing and candidate
scheduler. Uses the pinned official model/dataloader/scheduler source unchanged
with an explicit bounded probe loop (no full training, no assessment scoring).
Saves temporary probe checkpoints only to an explicitly quarantined private
namespace marked NOT QUALIFIED; full training must restart from approved init.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
import resource
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from easydict import EasyDict

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2"
)
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
SYNIB_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
E0R_KNOWN_HASHES = {
    "src/synib/models/crema_d/crema_backbone_fusion_models.py": "077bad63289011118c8e937bf24eea3d65d131316ae67e1e0c4be3a0b89aea99",
    "src/synib/models/model_utils/backbone.py": "27416fffc1e0a9bca8e1e9b5ea2c8fd3ffe0919980d4d386816a1555ab4eb322",
    "src/synib/models/model_utils/fusion_gates.py": "a39f8942e240fce7869cc1b8fe11310d85bdbc29c8c31cc0751d213e9fb955e1",
    "src/synib/models/vlm/synib_mask_model.py": "5d40c11f8440ba0426440a77c7792b24cb2d70440f8c82e426f40821a6efee49",
    "src/synib/mydatasets/Irony_Cremad/dataloader.py": "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16",
    "src/synib/utils/schedulers/warmup_scheduler.py": "d99a9b872c7fc44c54fbd53b7de5f0517e17998ae02bd632457ca629165a1c4f",
    "src/synib/utils/system/deterministic.py": "08aef890c074fcd71441f18bdbb602a538b287e158c8791436254d4509cbbc05",
    "run/configs/cremad/default.json": "2d012e7f11ea1aca74b1f4554925fc6194f89e32b650fd326c7d2c698ea8d890",
    "run/configs/cremad/uni_audio.json": "ea23d3e3a89da7b83a5d3652138ca011ad994842e18cbcf4fafae5853093515a",
    "run/configs/cremad/uni_video.json": "89f683daa5f8b9b3a446afc9e2b816c1cca002c5dab785961cabdd8e4a78d0ad",
}
MODALITY_SETTINGS = {
    "audio": {
        "model_class": "Audio_ResNet",
        "config": "run/configs/cremad/uni_audio.json",
        "lr": 0.001,
        "head_key_prefix": "aclassifier",
    },
    "video": {
        "model_class": "Video_ResNet",
        "config": "run/configs/cremad/uni_video.json",
        "lr": 0.0001,
        "head_key_prefix": "vclassifier",
    },
}
MAX_STEPS = 100
BATCH_SIZE = 64
SEED = 0
WARMUP_STEPS = 780
MAX_EPOCHS = 1500
EARLY_STOP_PATIENCE_EPOCHS = 100


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_dict_sha256(model_or_sd) -> str:
    sd = model_or_sd.state_dict() if isinstance(model_or_sd, torch.nn.Module) else model_or_sd
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(np.asarray(t.numpy()).tobytes())
    return h.hexdigest()


def write_versioned_log(log_dir: Path, base_name: str, text: str) -> Path:
    root = Path(log_dir)
    root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = root / f"{base_name}__v{n:04d}.log"
        if not p.exists():
            with open(p, "x", encoding="utf-8") as f:
                f.write(text)
            return p
        n += 1


def install_import_stubs() -> dict[str, str]:
    stubs: dict[str, str] = {}
    if importlib.util.find_spec("wandb") is None:
        m = types.ModuleType("wandb")

        class _W:
            class Image:
                def __init__(self, *a, **k):
                    pass

        def _noop(*a, **k):
            return None

        m.log = _noop
        m.init = _noop
        m.finish = _noop
        m.watch = _noop
        m.Image = _W.Image
        sys.modules["wandb"] = m
        stubs["wandb"] = "import-only no-op stub; no wandb IO"
    if importlib.util.find_spec("peft") is None:
        m = types.ModuleType("peft")

        class LoraConfig:
            pass

        class TaskType:
            pass

        m.LoraConfig = LoraConfig
        m.TaskType = TaskType
        m.get_peft_model = lambda model, *a, **k: model
        sys.modules["peft"] = m
        stubs["peft"] = "import-only stub; LoRA unused"
    if importlib.util.find_spec("transformers") is None:
        m = types.ModuleType("transformers")

        class _Dummy:
            def __init__(self, *a, **k):
                pass

        for n in ("AutoModel", "AutoTokenizer", "AutoConfig", "BertModel", "BertConfig"):
            setattr(m, n, _Dummy)
        sys.modules["transformers"] = m
        stubs["transformers"] = "import-only stub; CREMA ResNet path unaffected"
    if importlib.util.find_spec("accelerate") is None:
        m = types.ModuleType("accelerate")
        um = types.ModuleType("accelerate.utils")
        um.set_seed = lambda seed: None
        m.utils = um
        sys.modules["accelerate"] = m
        sys.modules["accelerate.utils"] = um
        stubs["accelerate"] = "minimal stub for official deterministic.py import"
    if importlib.util.find_spec("matplotlib") is None:
        mm = types.ModuleType("matplotlib")
        mm.__path__ = []
        mm.__file__ = "<import-only-matplotlib-stub>"
        mp = types.ModuleType("matplotlib.pyplot")
        mp.__file__ = "<import-only-matplotlib-pyplot-stub>"
        mm.pyplot = mp
        sys.modules["matplotlib"] = mm
        sys.modules["matplotlib.pyplot"] = mp
        stubs["matplotlib"] = "import-only stub for official warmup_scheduler unused plt import"
    return stubs


def load_official_crema(synib_root: Path):
    src = synib_root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    base = src / "synib"
    for pkg, rel in (
        ("synib", ""),
        ("synib.models", "models"),
        ("synib.models.model_utils", "models/model_utils"),
        ("synib.models.vlm", "models/vlm"),
        ("synib.models.crema_d", "models/crema_d"),
    ):
        p = base / rel if rel else base
        m = types.ModuleType(pkg)
        m.__path__ = [str(p)]
        m.__package__ = pkg
        sys.modules[pkg] = m
    for mn in (
        "synib.models.model_utils.backbone",
        "synib.models.model_utils.fusion_gates",
        "synib.models.vlm.synib_mask_model",
        "synib.models.crema_d.crema_backbone_fusion_models",
    ):
        sys.modules.pop(mn, None)
    crema = importlib.import_module("synib.models.crema_d.crema_backbone_fusion_models")
    if Path(crema.__file__).resolve() != (synib_root / "src/synib/models/crema_d/crema_backbone_fusion_models.py").resolve():
        raise RuntimeError("Wrong official CREMA model module")
    return crema


def load_official_dataloader(synib_root: Path):
    p = (synib_root / "src/synib/mydatasets/Irony_Cremad/dataloader.py").resolve()
    if sha256_file(p) != E0R_KNOWN_HASHES["src/synib/mydatasets/Irony_Cremad/dataloader.py"]:
        raise ValueError("Official dataloader hash mismatch")
    mod = types.ModuleType("official_irony_dataloader_e0r2_probe")
    mod.__file__ = str(p)
    sys.modules["official_irony_dataloader_e0r2_probe"] = mod
    exec(compile(p.read_text(encoding="utf-8"), str(p), "exec"), mod.__dict__)
    return mod, p


def load_official_deterministic(synib_root: Path):
    p = (synib_root / "src/synib/utils/system/deterministic.py").resolve()
    if sha256_file(p) != E0R_KNOWN_HASHES["src/synib/utils/system/deterministic.py"]:
        raise ValueError("Official deterministic hash mismatch")
    mod = types.ModuleType("official_deterministic_e0r2_probe")
    mod.__file__ = str(p)
    sys.modules["official_deterministic_e0r2_probe"] = mod
    exec(compile(p.read_text(encoding="utf-8"), str(p), "exec"), mod.__dict__)
    return mod.deterministic, p


def load_official_warmup_scheduler(synib_root: Path):
    p = (synib_root / "src/synib/utils/schedulers/warmup_scheduler.py").resolve()
    if sha256_file(p) != E0R_KNOWN_HASHES["src/synib/utils/schedulers/warmup_scheduler.py"]:
        raise ValueError("Official warmup scheduler hash mismatch")
    mod = types.ModuleType("official_warmup_e0r2_probe")
    mod.__file__ = str(p)
    sys.modules["official_warmup_e0r2_probe"] = mod
    exec(compile(p.read_text(encoding="utf-8"), str(p), "exec"), mod.__dict__)
    return mod.WarmupScheduler, p


def merge_configs(default: dict[str, Any], method: dict[str, Any]) -> dict[str, Any]:
    import copy

    out = copy.deepcopy(default)
    for k, v in method.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = merge_configs(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def pct_stats(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "min": float(a.min()),
        "max": float(a.max()),
        "p95": float(np.percentile(a, 95)),
        "sum": float(a.sum()),
    }


def move_data_to_device(data: dict[int, Any], device: torch.device) -> dict[int, Any]:
    return {k: v.to(device, non_blocking=False) if torch.is_tensor(v) else v for k, v in data.items()}


def model_args_from_config(cfg_model: dict[str, Any], num_classes: int) -> EasyDict:
    return EasyDict({
        "d_model": int(cfg_model["args"]["d_model"]),
        "num_classes": int(num_classes),
        "fc_inner": int(cfg_model["args"]["fc_inner"]),
        "dropout": float(cfg_model["args"]["dropout"]),
        "clip_grad": bool(cfg_model["args"].get("clip_grad", False)),
        "bias_infusion": {"method": False},
        "multi_loss": {"multi_supervised_w": {"combined": 1, "c": 0, "g": 0}},
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_ROOT_DEFAULT)
    parser.add_argument("--modalities", nargs="+", default=["audio", "video"], choices=["audio", "video"])
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--loader-only-batches", type=int, default=10)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "training/probe_results_private_v1.json")
    parser.add_argument("--quarantine-dir", type=Path, default=STAGE_ROOT_DEFAULT / "training/probe_quarantine_v1")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0R2_BACKBONE_PROBE_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    log_root = Path(args.log_root)
    try:
        stage = Path(args.stage_root)
        synib_root = Path(args.synib_root)
        stubs = install_import_stubs()
        crema = load_official_crema(synib_root)
        official_mod, official_dl_path = load_official_dataloader(synib_root)
        deterministic, det_path = load_official_deterministic(synib_root)
        WarmupScheduler, warmup_path = load_official_warmup_scheduler(synib_root)
        # Verify pinned source hashes.
        source_hashes = {}
        for rel in E0R_KNOWN_HASHES:
            p = synib_root / rel
            if not p.exists() or sha256_file(p) != E0R_KNOWN_HASHES[rel]:
                raise ValueError(f"Source hash mismatch {rel}")
            source_hashes[rel] = E0R_KNOWN_HASHES[rel]
        for rel in (
            "src/synib/entrypoints/train.py",
            "src/synib/training/pipeline/helpers/Trainer.py",
            "src/synib/training/pipeline/helpers/Loader.py",
            "src/synib/training/pipeline/helpers/Monitor_n_Save.py",
        ):
            source_hashes[rel] = sha256_file(synib_root / rel)
        default_cfg = json.loads((synib_root / "run/configs/cremad/default.json").read_text())
        # Verify GPU is actually present/allocated; probes require A6000.
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; throughput probe must run on allocated GPU")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        props = torch.cuda.get_device_properties(0)
        gpu_name = str(props.name)
        if "A6000" not in gpu_name.upper():
            raise RuntimeError(f"Expected A6000 GPU allocation, got {gpu_name}")
        gpu_total_memory = int(props.total_memory)
        # Verify materialization/protocol public/private artifacts before access.
        protocol_pub = json.loads((PUBLIC_RECEIPT_DIR / "A1E0R2_PROTOCOL_R_RECEIPT.json").read_text())
        data_pub = json.loads((PUBLIC_RECEIPT_DIR / "A1E0R2_PROBE_DATA_RECEIPT.json").read_text())
        data_priv_path = stage / "reference_v1/probe_data_materialization_private_v1.json"
        data_priv = json.loads(data_priv_path.read_text())
        if protocol_pub["status"] != "COMPLETED_PROTOCOL_R_FROZEN_AND_VERIFIED" or not protocol_pub["all_gates_passed"]:
            raise ValueError("Protocol R receipt not verified")
        if data_pub["status"] != "MATERIALIZED_SOURCE_TRAIN_SOURCE_SELECT_ONLY":
            raise ValueError("Probe data receipt not verified")
        if sha256_file(data_priv_path) != data_pub["private_results_sha256"]:
            raise ValueError("Probe data private hash mismatch")
        if data_pub["protocol_role_manifest_sha256"] != protocol_pub["private_role_manifest_sha256"]:
            raise ValueError("Probe data protocol manifest mismatch")
        if data_pub["roles_materialized"] != ["source_train", "source_select"] or data_pub["source_train_rows"] != 2753:
            raise ValueError("Probe data scope mismatch")
        media_root = Path(data_priv["media_root"])
        assets_root = Path(data_priv["assets_root"])
        norm_path = Path(data_priv["source_train_only_wav_norm_path"])
        if sha256_file(norm_path) != data_priv["source_train_only_wav_norm_sha256"]:
            raise ValueError("Source-train-only norm hash mismatch")
        qdir = Path(args.quarantine_dir)
        if qdir.exists() and any(qdir.iterdir()):
            raise ValueError(f"Quarantine dir not empty; refusing overwrite {qdir}")
        qdir.mkdir(parents=True, exist_ok=True)

        results: dict[str, Any] = {}
        for modality in args.modalities:
            setting = MODALITY_SETTINGS[modality]
            cfg_model = merge_configs(default_cfg, json.loads((synib_root / setting["config"]).read_text()))["model"]
            if cfg_model["args"]["num_classes"] != 7:
                raise ValueError("Official config num_classes expected 7 before explicit 6 adaptation")
            args6 = model_args_from_config(cfg_model, 6)
            model_cls = getattr(crema, setting["model_class"])
            # Official dataset/loader: source_train only, official preprocessing/transforms.
            cfg = EasyDict({
                "training_params": {"seed": SEED},
                "dataset": {
                    "assets_root": str(assets_root),
                    "data_roots": str(media_root),
                    "norm_wav_path": str(norm_path),
                    "norm": False,
                    "return_data": {"video": True, "spectrogram": True, "audio": False, "face": False},
                    "data_split": {"method": "non_inclusive", "fold": 0},
                    "fps": 1,
                    "sampling_rate": 22050,
                    "num_frame": 3,
                    "ironic_rate": 0.0,
                    "ironic_label_name": "SARCASM",
                    "ironic_modes": ["train"],
                },
            })
            deterministic(SEED)
            ds = official_mod.IronyCremadDataset(config=cfg, mode="train")
            if len(ds) != 2753:
                raise ValueError(f"Probe dataset must be source_train 2753 rows only, got {len(ds)}")
            if set(int(x) for x in ds.label) != set(range(6)):
                raise ValueError("Probe source_train six-class labels incomplete")
            if int(ds.ironic_mask.sum()) != 0 or not np.array_equal(ds.audio_src_index, np.arange(len(ds), dtype=np.int64)):
                raise ValueError("Probe source_train unexpectedly contains irony/donor swap")
            loader_gen = torch.Generator()
            loader_gen.manual_seed(SEED)
            train_loader = torch.utils.data.DataLoader(
                ds,
                batch_size=BATCH_SIZE,
                shuffle=True,
                num_workers=int(args.num_workers),
                pin_memory=False,
                generator=loader_gen,
                collate_fn=official_mod.collate_fn_padd,
                worker_init_fn=official_mod._seed_worker,
            )
            # Model initialized with official deterministic seed0 (probe seed per task).
            deterministic(SEED)
            model = model_cls(args=args6, encs=[]).to(device)
            if len(model.state_dict()) != 122:
                raise ValueError("Probe model state key count mismatch")
            init_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_state_sha = state_dict_sha256(init_state_cpu)
            optimizer = optim.Adam(
                [p for p in model.parameters() if p.requires_grad],
                lr=float(setting["lr"]),
                betas=(0.9, 0.999),
                eps=1e-07,
                weight_decay=0.0001,
            )
            after_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer=optimizer, T_0=4, T_mult=2)
            scheduler = WarmupScheduler(
                optimizer=optimizer,
                base_lr=float(setting["lr"]),
                n_warmup_steps=WARMUP_STEPS,
                after_scheduler=after_scheduler,
            )
            if len(optimizer.param_groups) != 1 or abs(float(optimizer.param_groups[0]["lr"]) - float(setting["lr"])) > 0:
                raise ValueError("Optimizer lr mismatch")
            if float(optimizer.param_groups[0]["betas"][0]) != 0.9 or float(optimizer.param_groups[0]["betas"][1]) != 0.999 or float(optimizer.param_groups[0]["eps"]) != 1e-07 or float(optimizer.param_groups[0]["weight_decay"]) != 0.0001:
                raise ValueError("Optimizer hyperparameter mismatch")
            if int(scheduler.n_warmup_steps) != WARMUP_STEPS or float(scheduler.base_lr) != float(setting["lr"]):
                raise ValueError("Scheduler configuration mismatch")
            criterion = nn.CrossEntropyLoss()
            model.train()
            cuda_baseline_allocated = int(torch.cuda.memory_allocated(device))
            cuda_baseline_reserved = int(torch.cuda.memory_reserved(device))
            torch.cuda.reset_peak_memory_stats(device)
            wait_times: list[float] = []
            prep_times: list[float] = []
            compute_times: list[float] = []
            wall_times: list[float] = []
            first_step_each_epoch_wall: list[float] = []
            epoch_boundaries: list[int] = []
            batch_sizes: list[int] = []
            loss_finite_all = True
            grad_params_nonzero_min = None
            grad_params_total = sum(1 for p in model.parameters() if p.requires_grad)
            rusage_start = resource.getrusage(resource.RUSAGE_SELF)
            rusage_children_start = resource.getrusage(resource.RUSAGE_CHILDREN)
            wall_start = time.perf_counter()
            global_step = 0
            epoch = 0
            iterator = None
            while global_step < MAX_STEPS:
                if iterator is None:
                    iterator = iter(train_loader)
                    epoch_boundaries.append(global_step)
                t_fetch0 = time.perf_counter()
                try:
                    served = next(iterator)
                except StopIteration:
                    epoch += 1
                    iterator = iter(train_loader)
                    epoch_boundaries.append(global_step)
                    served = next(iterator)
                t_fetch1 = time.perf_counter()
                is_first_in_epoch = len(wall_times) in epoch_boundaries
                bs = int(served["label"].shape[0])
                if bs <= 0 or bs > BATCH_SIZE:
                    raise ValueError(f"Unexpected batch size {bs}")
                batch_sizes.append(bs)
                data = move_data_to_device(served["data"], device)
                label = served["label"].to(device, non_blocking=False)
                torch.cuda.synchronize(device)
                t_prep_end = time.perf_counter()
                optimizer.zero_grad(set_to_none=False)
                output = model(data, label=label, return_features=True, current_step=global_step, current_epoch=epoch)
                preds = output["preds"]["combined"]
                if tuple(preds.shape) != (bs, 6):
                    raise ValueError(f"Unexpected probe logits shape {tuple(preds.shape)}")
                loss = criterion(preds, label)
                if not bool(torch.isfinite(loss).item()):
                    loss_finite_all = False
                    raise ValueError("Nonfinite probe loss")
                loss.backward()
                if global_step == 0:
                    nonzero = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None and bool(torch.isfinite(p.grad).all().item()) and float(p.grad.detach().abs().sum().item()) > 0.0)
                    grad_params_nonzero_min = nonzero
                optimizer.step()
                scheduler.step(step=global_step + 1, loss=float(loss.detach().item()))
                torch.cuda.synchronize(device)
                t_end = time.perf_counter()
                fetch = t_fetch1 - t_fetch0
                prep = t_prep_end - t_fetch1
                comp = t_end - t_prep_end
                wall = t_end - t_fetch0
                wait_times.append(fetch)
                prep_times.append(prep)
                compute_times.append(comp)
                wall_times.append(wall)
                if is_first_in_epoch:
                    first_step_each_epoch_wall.append(wall)
                global_step += 1
                del served, data, label, output, preds, loss
            wall_end = time.perf_counter()
            rusage_end = resource.getrusage(resource.RUSAGE_SELF)
            rusage_children_end = resource.getrusage(resource.RUSAGE_CHILDREN)
            if global_step != MAX_STEPS:
                raise ValueError(f"Probe step count mismatch {global_step}")
            if int(scheduler.n_steps) != MAX_STEPS:
                raise ValueError(f"Scheduler steps mismatch {scheduler.n_steps}")
            final_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            final_state_sha = state_dict_sha256(final_state_cpu)
            changed_tensors = sum(1 for k in init_state_cpu if not torch.equal(init_state_cpu[k], final_state_cpu[k]))
            param_delta_l1 = float(sum((final_state_cpu[k].to(torch.float32) - init_state_cpu[k].to(torch.float32)).abs().sum().item() for k in init_state_cpu))
            finite_final = all(bool(torch.isfinite(v).all().item()) for v in final_state_cpu.values() if v.is_floating_point())
            if final_state_sha == init_state_sha or changed_tensors == 0 or param_delta_l1 <= 0.0 or not finite_final:
                raise ValueError("Probe optimizer steps did not update parameters finitely")
            peak_allocated = int(torch.cuda.max_memory_allocated(device))
            peak_reserved = int(torch.cuda.max_memory_reserved(device))
            optimizer_step_counts = set()
            for st in optimizer.state.values():
                if "step" in st:
                    s = st["step"]
                    optimizer_step_counts.add(int(s.item()) if torch.is_tensor(s) else int(s))
            if optimizer_step_counts != {MAX_STEPS}:
                raise ValueError(f"Optimizer state step counts mismatch: {optimizer_step_counts}")
            # Save quarantined probe checkpoint (strict reload verified; never qualified).
            qpath = qdir / f"{modality}_probe_seed{SEED}_steps{MAX_STEPS}_QUARANTINED_NOT_QUALIFIED.pth.tar"
            if qpath.exists():
                raise FileExistsError(qpath)
            quarantine_obj = {
                "probe_only_quarantined_not_qualified": True,
                "do_not_use_for_feature_extraction": True,
                "full_training_must_restart_from_approved_initialization": True,
                "modality": modality,
                "official_class": setting["model_class"],
                "num_classes": 6,
                "seed": SEED,
                "optimizer_steps": MAX_STEPS,
                "batch_size": BATCH_SIZE,
                "source_train_rows": 2753,
                "dataset_role": "source_train_only",
                "source_hashes": source_hashes,
                "model_state_dict": final_state_cpu,
            }
            torch.save(quarantine_obj, qpath)
            qbytes = qpath.stat().st_size
            qsha = sha256_file(qpath)
            reloaded = torch.load(qpath, map_location="cpu", weights_only=False)
            check_model = model_cls(args=args6, encs=[])
            res = check_model.load_state_dict(reloaded["model_state_dict"], strict=True)
            if list(res.missing_keys) or list(res.unexpected_keys):
                raise ValueError("Quarantined probe checkpoint strict reload had missing/unexpected keys")
            reloaded_equal = all(torch.equal(reloaded["model_state_dict"][k], final_state_cpu[k]) for k in final_state_cpu)
            if not reloaded_equal:
                raise ValueError("Quarantined probe checkpoint reload tensor equality failed")
            del check_model
            # Preserve exact public-safe state hashes only; quarantined checkpoint itself remains private external.
            # Loader-only timing with same official dataset/settings (separate DataLoader, seed0).
            gc.collect()
            torch.cuda.empty_cache()
            loader_gen2 = torch.Generator()
            loader_gen2.manual_seed(SEED)
            loader_only = torch.utils.data.DataLoader(
                ds,
                batch_size=BATCH_SIZE,
                shuffle=True,
                num_workers=int(args.num_workers),
                pin_memory=False,
                generator=loader_gen2,
                collate_fn=official_mod.collate_fn_padd,
                worker_init_fn=official_mod._seed_worker,
            )
            loader_batch_times: list[float] = []
            rusage_l0 = resource.getrusage(resource.RUSAGE_SELF)
            rusage_lc0 = resource.getrusage(resource.RUSAGE_CHILDREN)
            it_l = iter(loader_only)
            for _ in range(int(args.loader_only_batches)):
                tl0 = time.perf_counter()
                b = next(it_l)
                tl1 = time.perf_counter()
                loader_batch_times.append(tl1 - tl0)
                if modality == "audio" and tuple(b["data"][0].shape[1:]) != (257, 188):
                    raise ValueError("Unexpected loader-only audio spec shape")
                if modality == "video" and tuple(b["data"][1].shape[1:]) != (3, 3, 224, 224):
                    raise ValueError("Unexpected loader-only video frame shape")
                del b
            rusage_l1 = resource.getrusage(resource.RUSAGE_SELF)
            rusage_lc1 = resource.getrusage(resource.RUSAGE_CHILDREN)
            del it_l, loader_only
            gc.collect()
            torch.cuda.empty_cache()
            cpu_seconds_train_self = (rusage_end.ru_utime + rusage_end.ru_stime) - (rusage_start.ru_utime + rusage_start.ru_stime)
            cpu_seconds_train_children = (rusage_children_end.ru_utime + rusage_children_end.ru_stime) - (rusage_children_start.ru_utime + rusage_children_start.ru_stime)
            loader_cpu_self = (rusage_l1.ru_utime + rusage_l1.ru_stime) - (rusage_l0.ru_utime + rusage_l0.ru_stime)
            loader_cpu_children = (rusage_lc1.ru_utime + rusage_lc1.ru_stime) - (rusage_lc0.ru_utime + rusage_lc0.ru_stime)
            batches_per_epoch = int(math.ceil(2753 / BATCH_SIZE))
            max_steps_projection = batches_per_epoch * MAX_EPOCHS
            mean_wall = float(np.mean(wall_times))
            mean_prep = float(np.mean(prep_times))
            mean_comp = float(np.mean(compute_times))
            # Conservative projection uses measured mean full step wall (includes loader wait).
            projected_hours_per_run = mean_wall * max_steps_projection / 3600.0
            projected_epoch_hours = mean_wall * batches_per_epoch / 3600.0
            projected_gpu_compute_hours_per_run = mean_comp * max_steps_projection / 3600.0
            projected_cpu_core_hours_per_run = (cpu_seconds_train_self + cpu_seconds_train_children) / MAX_STEPS * max_steps_projection / 3600.0
            results[modality] = {
                "status": "COMPLETED_BOUNDED_PROBE_100_STEPS",
                "executed": True,
                "official_class": setting["model_class"],
                "official_module_file": str(Path(crema.__file__).resolve()),
                "official_config_sha256": source_hashes[setting["config"]],
                "official_dataloader_sha256": source_hashes["src/synib/mydatasets/Irony_Cremad/dataloader.py"],
                "official_scheduler_sha256": source_hashes["src/synib/utils/schedulers/warmup_scheduler.py"],
                "official_deterministic_sha256": source_hashes["src/synib/utils/system/deterministic.py"],
                "optimizer_steps": MAX_STEPS,
                "seed": SEED,
                "batch_size": BATCH_SIZE,
                "dataset_rows": 2753,
                "dataset_role": "source_train_only",
                "num_classes": 6,
                "epochs_containing_probe_steps": len(epoch_boundaries),
                "epoch_boundaries": epoch_boundaries,
                "batch_sizes_observed": {"min": int(min(batch_sizes)), "max": int(max(batch_sizes)), "unique": sorted(set(batch_sizes))},
                "optimizer": {
                    "type": "Adam",
                    "learning_rate": float(setting["lr"]),
                    "betas": [0.9, 0.999],
                    "eps": 1e-07,
                    "weight_decay": 0.0001,
                },
                "scheduler": {
                    "type": "WarmupScheduler(CosineAnnealingWarmRestarts(T_0=4,T_mult=2))",
                    "n_warmup_steps": WARMUP_STEPS,
                    "n_steps_after_probe": int(scheduler.n_steps),
                    "lr_values_during_probe_unique": sorted({float(x) for x in scheduler.lr_history}),
                    "lr_after_probe": float(optimizer.param_groups[0]["lr"]),
                },
                "loss_finite_all_steps": True,
                "optimizer_state_steps_unique": sorted(optimizer_step_counts),
                "grad_params_total": int(grad_params_total),
                "grad_params_nonzero_first_step": int(grad_params_nonzero_min or 0),
                "parameter_tensors_changed": int(changed_tensors),
                "parameter_delta_l1": param_delta_l1,
                "final_parameters_finite": bool(finite_final),
                "initial_state_sha256": init_state_sha,
                "final_state_sha256": final_state_sha,
                "measured_wall_seconds_total": float(wall_end - wall_start),
                "step_timing": {
                    "wall_seconds": pct_stats(wall_times),
                    "data_fetch_wait_seconds": pct_stats(wait_times),
                    "prep_transfer_seconds": pct_stats(prep_times),
                    "compute_fwd_bwd_opt_seconds": pct_stats(compute_times),
                    "first_step_each_epoch_wall_seconds": pct_stats(first_step_each_epoch_wall),
                    "note": "wall = fetch wait + host-to-device prep/sync + synced forward/backward/optimizer/scheduler; loader_only measures standalone CPU data-loading latency",
                },
                "samples_per_second_using_mean_wall": float(BATCH_SIZE / mean_wall),
                "effective_training_samples_per_second": float(sum(batch_sizes) / float(wall_end - wall_start)),
                "gpu": {
                    "name": gpu_name,
                    "total_memory_bytes": gpu_total_memory,
                    "baseline_allocated_bytes": cuda_baseline_allocated,
                    "baseline_reserved_bytes": cuda_baseline_reserved,
                    "peak_allocated_bytes": peak_allocated,
                    "peak_reserved_bytes": peak_reserved,
                },
                "cpu": {
                    "self_seconds_training": float(cpu_seconds_train_self),
                    "children_seconds_training": float(cpu_seconds_train_children),
                    "total_process_cpu_seconds_training": float(cpu_seconds_train_self + cpu_seconds_train_children),
                    "loader_only_batch_times_seconds": pct_stats(loader_batch_times),
                    "loader_only_self_seconds": float(loader_cpu_self),
                    "loader_only_children_seconds": float(loader_cpu_children),
                    "loader_only_total_cpu_seconds": float(loader_cpu_self + loader_cpu_children),
                    "num_workers": int(args.num_workers),
                    "loader_only_batches": int(args.loader_only_batches),
                },
                "quarantined_probe_checkpoint": {
                    "quarantined": True,
                    "not_qualified_pretrained_checkpoint": True,
                    "do_not_use_for_feature_extraction": True,
                    "private_path_namespace": "acmmm-data/paper_a-a1e0r2/training/probe_quarantine_v1",
                    "filename": qpath.name,
                    "bytes": int(qbytes),
                    "sha256": qsha,
                    "strict_reload_missing": 0,
                    "strict_reload_unexpected": 0,
                    "strict_reload_tensor_values_exact_equal": True,
                    "full_training_restart_from_approved_init_required": True,
                },
                "projected_full_training_resources_from_probe": {
                    "status": "PROJECTION_FROM_100_STEP_PROBE_NOT_FULL_TRAINING",
                    "source_train_rows": 2753,
                    "batch_size": 64,
                    "batches_per_epoch": batches_per_epoch,
                    "last_batch_size_per_epoch": 1,
                    "max_epochs": MAX_EPOCHS,
                    "patience_epochs": EARLY_STOP_PATIENCE_EPOCHS,
                    "max_steps_projection": max_steps_projection,
                    "formula": "max_steps = ceil(2753/64)*1500 = 66000; projected hours = mean measured probe step wall * 66000 / 3600; excludes validation/test forward cost and early-stop reduction",
                    "mean_step_wall_seconds": mean_wall,
                    "mean_step_compute_seconds": mean_comp,
                    "projected_hours_per_epoch_wall": projected_epoch_hours,
                    "projected_max_epoch_wall_hours_per_run": projected_hours_per_run,
                    "projected_max_epoch_gpu_compute_hours_per_run": projected_gpu_compute_hours_per_run,
                    "projected_max_epoch_process_cpu_core_hours_per_run": float(projected_cpu_core_hours_per_run),
                    "projected_pairs_max_epoch_wall_hours_by_seed_count": {
                        "one_seed_audio_plus_video": None,
                        "three_seeds_audio_plus_video": None,
                        "five_seeds_audio_plus_video": None,
                    },
                    "limitations": [
                        "100-step bounded probe only; not full training",
                        "max-epoch upper bound; official early stopping patience 100 validation epochs may stop earlier",
                        "excludes per-epoch source_select validation and final test/selection cost",
                        "seed0 probe only; does not measure seed variance",
                        "probe checkpoints quarantined, not qualified representations",
                    ],
                },
                "script_measured_node_wall_seconds_including_setup": None,
            }
            del model, optimizer, scheduler, criterion, train_loader, ds
            gc.collect()
            torch.cuda.empty_cache()
        # Combine projections across modalities and fill seed-count sums.
        total_pair_hours = float(sum(results[m]["projected_full_training_resources_from_probe"]["projected_max_epoch_wall_hours_per_run"] for m in results))
        for m in results:
            p = results[m]["projected_full_training_resources_from_probe"]
            p["projected_pairs_max_epoch_wall_hours_by_seed_count"] = {
                "one_seed_audio_plus_video": total_pair_hours if set(results) == {"audio", "video"} else None,
                "three_seeds_audio_plus_video": 3.0 * total_pair_hours if set(results) == {"audio", "video"} else None,
                "five_seeds_audio_plus_video": 5.0 * total_pair_hours if set(results) == {"audio", "video"} else None,
            }
        total_script_wall = float(time.time() - t0)
        for m in results:
            results[m]["script_measured_node_wall_seconds_including_setup"] = total_script_wall
        job_meta = {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_node": os.environ.get("SLURMD_NODENAME"),
            "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
            "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
            "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "hostname": os.environ.get("HOSTNAME"),
        }
        private = {
            "schema_version": "paper_a_a1e0r2_backbone_probe_private_v1",
            "status": "COMPLETED_SOURCE_TRAIN_ONLY_BOUNDED_GPU_PROBES",
            "max_steps_per_backbone": MAX_STEPS,
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "source_hashes": source_hashes,
            "environment": {
                "python": sys.executable,
                "torch": torch.__version__,
                "cuda_version": torch.version.cuda,
                "numpy": np.__version__,
                "import_stubs": stubs,
                "gpu_name": gpu_name,
            },
            "job": job_meta,
            "protocol_role_manifest_sha256": protocol_pub["private_role_manifest_sha256"],
            "probe_data_private_results_sha256": sha256_file(data_priv_path),
            "results": results,
            "script_wall_seconds_including_setup": total_script_wall,
            "quarantine_manifest": {
                "quarantined": True,
                "not_qualified_pretrained_checkpoint": True,
                "do_not_use_for_feature_extraction": True,
                "checkpoints": {m: results[m]["quarantined_probe_checkpoint"] for m in results},
            },
            "cuda_available_all_execution": True,
            "gpu_hours_script_measured_wall": float(total_script_wall / 3600.0),
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(private, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e0r2_backbone_probe_receipt_v1",
            "status": "COMPLETED_SOURCE_TRAIN_ONLY_BOUNDED_GPU_PROBES",
            "max_steps_per_backbone": MAX_STEPS,
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "source_hashes": source_hashes,
            "environment": private["environment"],
            "job": job_meta,
            "protocol_role_manifest_sha256": protocol_pub["private_role_manifest_sha256"],
            "probe_data_receipt_sha256": sha256_file(PUBLIC_RECEIPT_DIR / "A1E0R2_PROBE_DATA_RECEIPT.json"),
            "results": results,
            "script_wall_seconds_including_setup": total_script_wall,
            "quarantine_manifest": {
                "quarantined": True,
                "not_qualified_pretrained_checkpoint": True,
                "do_not_use_for_feature_extraction": True,
                "n_checkpoints": len(results),
                "private_manifest_sha256": sha256_file(args.private_out),
            },
            "private_artifact_namespace": "acmmm-data/paper_a-a1e0r2/training",
            "private_results_sha256": sha256_file(args.private_out),
            "script_wall_seconds_including_setup_recorded": True,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "e0r2_r3_backbone_probe_formal_run",
            json.dumps(
                {
                    "status": public["status"],
                    "job": job_meta,
                    "script_wall_seconds": total_script_wall,
                    "results": {
                        m: {
                            "steps": results[m]["optimizer_steps"],
                            "mean_wall_s": results[m]["step_timing"]["wall_seconds"]["mean"],
                            "compute_mean_s": results[m]["step_timing"]["compute_fwd_bwd_opt_seconds"]["mean"],
                            "gpu_peak_allocated_bytes": results[m]["gpu"]["peak_allocated_bytes"],
                            "projected_max_epoch_wall_hours_per_run": results[m]["projected_full_training_resources_from_probe"]["projected_max_epoch_wall_hours_per_run"],
                            "quarantined_checkpoint_sha256": results[m]["quarantined_probe_checkpoint"]["sha256"],
                        }
                        for m in results
                    },
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": public["status"], "script_wall_seconds": total_script_wall, "log": str(log_path)}, indent=2))
    except Exception:
        import traceback

        path = write_versioned_log(log_root, "e0r2_r3_backbone_probe_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()

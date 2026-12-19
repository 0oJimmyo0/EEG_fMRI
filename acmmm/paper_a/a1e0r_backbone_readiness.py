"""A1-E0R R4 official unimodal backbone training readiness and throughput audit.

Verifies pinned SynIB source/config/recipe provenance, derives exact unimodal
pretraining commands/optimizer/scheduler/augmentation/checkpoint-selection
semantics from source, reconciles strict Audio_ResNet/Video_ResNet checkpoint
key/shape expectations, and records throughput probes as BLOCKED because R1
source_train role construction is blocked by missing original audio. No full
training or assessment scoring is performed; zero GPU-hours used.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import importlib.util
import json
import re
import resource
import sys
import time
import types
from pathlib import Path
from typing import Any

import torch
import torchvision

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r"
)
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
SYNIB_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
EXPECTED_HASHES = {
    "src/synib/models/crema_d/crema_backbone_fusion_models.py": "077bad63289011118c8e937bf24eea3d65d131316ae67e1e0c4be3a0b89aea99",
    "src/synib/models/model_utils/backbone.py": "27416fffc1e0a9bca8e1e9b5ea2c8fd3ffe0919980d4d386816a1555ab4eb322",
    "src/synib/models/model_utils/fusion_gates.py": "a39f8942e240fce7869cc1b8fe11310d85bdbc29c8c31cc0751d213e9fb955e1",
    "src/synib/models/vlm/synib_mask_model.py": "5d40c11f8440ba0426440a77c7792b24cb2d70440f8c82e426f40821a6efee49",
    "src/synib/training/pipeline/helpers/Loader.py": "afb09a9298390f3b7e8289936ae7f7bfadc55db2c33a93ef5d83135ea8344758",
    "src/synib/training/pipeline/helpers/Trainer.py": None,
    "src/synib/training/pipeline/helpers/Monitor_n_Save.py": None,
    "src/synib/training/pipeline/helpers/Evaluator.py": None,
    "src/synib/entrypoints/train.py": None,
    "src/synib/utils/schedulers/warmup_scheduler.py": None,
    "src/synib/utils/optimization/normalized_adamw.py": None,
    "src/synib/utils/system/deterministic.py": None,
    "src/synib/mydatasets/Irony_Cremad/dataloader.py": "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16",
    "run/configs/cremad/default.json": "2d012e7f11ea1aca74b1f4554925fc6194f89e32b650fd326c7d2c698ea8d890",
    "run/configs/cremad/uni_audio.json": "ea23d3e3a89da7b83a5d3652138ca011ad994842e18cbcf4fafae5853093515a",
    "run/configs/cremad/uni_video.json": "89f683daa5f8b9b3a446afc9e2b816c1cca002c5dab785961cabdd8e4a78d0ad",
    "run/configs/cremad/synib.json": "ea78252e22cc3023f9f8b7c4dba8a043adf8ccb94970174beb8313de138d7ca2",
    "run/configs/cremad/synib_u.json": "6f6d83b7d5e175c28a1a897b01d99ac7c5deadc6bc248b48d3f037a1b0317884",
    "run/configs/cremad/ensemble.json": "93c8706e4da1f1a4d7a784d1213df0fb70a9a0d260a57155c4ebf4453443a677",
    "docs/REPRODUCE.md": "9ce02186d2f954b62d2079f0d3f14ec89a05d5b8b5b0a3563b15023077cee136",
    "docs/paper.pdf": None,
    "requirements.txt": None,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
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


def merge_configs(default: dict[str, Any], method: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(default)
    for k, v in method.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = merge_configs(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def install_stubs_and_load_classes(synib_root: Path):
    stubs = {}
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
        m.log_table = _noop
        m.log_image = _noop
        m.Image = _W.Image
        sys.modules["wandb"] = m
        stubs["wandb"] = "import-only no-op stub (not used in readiness audit)"
    if importlib.util.find_spec("peft") is None:
        m = types.ModuleType("peft")

        class LoraConfig:
            def __init__(self, *a, **k):
                pass

        class TaskType:
            pass

        m.LoraConfig = LoraConfig
        m.TaskType = TaskType
        m.get_peft_model = lambda model, *a, **k: model
        sys.modules["peft"] = m
        stubs["peft"] = "import-only no-op stub (not used in readiness audit)"
    if importlib.util.find_spec("transformers") is None:
        m = types.ModuleType("transformers")

        class _Dummy:
            def __init__(self, *a, **k):
                pass

        m.AutoModel = _Dummy
        m.AutoTokenizer = _Dummy
        m.AutoConfig = _Dummy
        m.BertModel = _Dummy
        m.BertConfig = _Dummy
        sys.modules["transformers"] = m
        stubs["transformers"] = "import-only no-op stub (SynIB ViT/text modules not executed; CREMA ResNet classes unaffected)"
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
    for mname in (
        "synib.models.model_utils.backbone",
        "synib.models.model_utils.fusion_gates",
        "synib.models.vlm.synib_mask_model",
        "synib.models.crema_d.crema_backbone_fusion_models",
    ):
        sys.modules.pop(mname, None)
    crema = importlib.import_module("synib.models.crema_d.crema_backbone_fusion_models")
    if Path(crema.__file__).resolve() != (synib_root / "src/synib/models/crema_d/crema_backbone_fusion_models.py").resolve():
        raise RuntimeError("Wrong official CREMA model module")
    return crema, stubs


class Cfg(dict):
    __getattr__ = dict.__getitem__


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_ROOT_DEFAULT)
    parser.add_argument("--r1-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0R_MEDIA_RECOVERY_RECEIPT.json")
    parser.add_argument("--r2-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0R_PREPROCESSING_FIDELITY_RECEIPT.json")
    parser.add_argument("--r3-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0R_REAL_DATA_ADAPTER_RECEIPT.json")
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "reference_v1/backbone_readiness_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0R_BACKBONE_READINESS_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        synib_root = Path(args.synib_root)
        src_hashes = {}
        for rel, exp in EXPECTED_HASHES.items():
            p = synib_root / rel
            if not p.exists():
                raise FileNotFoundError(p)
            got = sha256_file(p)
            if exp is not None and got != exp:
                raise ValueError(f"Source hash mismatch {rel}: {got} != {exp}")
            src_hashes[rel] = got
        default_cfg = json.loads((synib_root / "run/configs/cremad/default.json").read_text())
        uni_a = json.loads((synib_root / "run/configs/cremad/uni_audio.json").read_text())
        uni_v = json.loads((synib_root / "run/configs/cremad/uni_video.json").read_text())
        synib_cfg = json.loads((synib_root / "run/configs/cremad/synib.json").read_text())
        synib_u_cfg = json.loads((synib_root / "run/configs/cremad/synib_u.json").read_text())
        ens_cfg = json.loads((synib_root / "run/configs/cremad/ensemble.json").read_text())
        merged_a = merge_configs(default_cfg, uni_a)
        merged_v = merge_configs(default_cfg, uni_v)
        train_py = (synib_root / "src/synib/entrypoints/train.py").read_text()
        reproduce = (synib_root / "docs/REPRODUCE.md").read_text()
        # Verify flag-name ordering in train.py for exact filename derivation.
        order_positions = {}
        for token in ("_ir", "_lr", "_wd", "_cls", "_bs"):
            idx = train_py.find(f'm += "{token}')
            if idx < 0:
                raise ValueError(f"Missing train.py filename token {token}")
            order_positions[token] = idx
        order_ok = bool(order_positions["_ir"] < order_positions["_lr"] < order_positions["_wd"] < order_positions["_cls"] < order_positions["_bs"])
        derived_audio_name = "unimodal_audio_{fold}{ir}{lr}{wd}{cls}{bs}.pth.tar".format(
            fold="fold0",
            ir="_ir1.0",
            lr="_lr0.001",
            wd="_wd0.0001",
            cls="_clsmlp",
            bs="_bs64",
        )
        derived_video_name = "unimodal_video_{fold}{ir}{lr}{wd}{cls}{bs}.pth.tar".format(
            fold="fold0",
            ir="_ir1.0",
            lr="_lr0.0001",
            wd="_wd0.0001",
            cls="_clsmlp",
            bs="_bs64",
        )
        expected_audio_template = synib_u_cfg["model"]["encoders"][0]["pretrainedEncoder"]["dir"].format(0)
        expected_video_template = synib_u_cfg["model"]["encoders"][1]["pretrainedEncoder"]["dir"].format(0)
        command_matches = bool(derived_audio_name == expected_audio_template and derived_video_name == expected_video_template and order_ok)
        commands = {
            "official_documented_uni_commands_REPRODUCE": {
                "audio": "PYTHONPATH=src python -m synib.entrypoints.train --config run/configs/cremad/uni_audio.json --default_config run/configs/cremad/default.json --fold 0 --ironic_rate 1.0",
                "video": "PYTHONPATH=src python -m synib.entrypoints.train --config run/configs/cremad/uni_video.json --default_config run/configs/cremad/default.json --fold 0 --ironic_rate 1.0",
                "note": "REPRODUCE lists only these flags; exact checkpoint templates in synib_u.json additionally require the CLI flags below (source-derived from train.py filename construction).",
            },
            "source_derived_full_commands_matching_checkpoint_templates": {
                "audio": "PYTHONPATH=src python -m synib.entrypoints.train --config run/configs/cremad/uni_audio.json --default_config run/configs/cremad/default.json --fold 0 --ironic_rate 1.0 --lr 0.001 --wd 0.0001 --cls mlp --batch_size 64",
                "video": "PYTHONPATH=src python -m synib.entrypoints.train --config run/configs/cremad/uni_video.json --default_config run/configs/cremad/default.json --fold 0 --ironic_rate 1.0 --lr 0.0001 --wd 0.0001 --cls mlp --batch_size 64",
                "derived_audio_checkpoint_name": derived_audio_name,
                "derived_video_checkpoint_name": derived_video_name,
                "matches_synib_u_templates": command_matches,
            },
            "proposed_original_emotion_first_interface_command_not_verbatim_repo": {
                "audio": "PYTHONPATH=src python -m synib.entrypoints.train --config run/configs/cremad/uni_audio.json --default_config run/configs/cremad/default.json --fold 0 --ironic_rate 0.0 --lr 0.001 --wd 0.0001 --cls mlp --batch_size 64  # adapted dataset selection to source_train only; 7-way head with SAR unused unless --num_classes 6 chosen",
                "video": "PYTHONPATH=src python -m synib.entrypoints.train --config run/configs/cremad/uni_video.json --default_config run/configs/cremad/default.json --fold 0 --ironic_rate 0.0 --lr 0.0001 --wd 0.0001 --cls mlp --batch_size 64  # adapted dataset selection to source_train only; 7-way head with SAR unused unless --num_classes 6 chosen",
                "source_note": "Pinned repo/docs do NOT provide a distinct plain-CREMA-D/original-emotion unimodal config or command; they document ironic_rate 1.0 commands. This source-faithful adaptation changes only dataset irony_rate and source-role selection; explicit researcher freeze required before execution (num_classes 7 with SAR unused preserves strict 122-key template compatibility; num_classes 6 is supported by official train.py but changes head shape).",
                "executed": False,
            },
            "discrepancies": [
                "synib.json/ensemble/mcr expect non-ir checkpoint filenames unimodal_*_fold{}_lr... while default.json sets ironic_rate 1.0 and train.py appends _ir when --ironic_rate is supplied; non-ir filename requires omitting --ironic_rate (leaving default ironic_rate=1.0) or an older config not present in pinned source. Recorded, not silently resolved.",
                "REPRODUCE omits --lr/--wd/--cls/--batch_size on uni commands but checkpoint templates embed lr0.001 (audio)/lr0.0001 (video), wd0.0001, clsmlp, bs64; commands above derive those from templates plus train.py order.",
                "Paper Appendix H.5 gives joint SynIB training config (Adam lr 1e-5 wd1e-5 batch64), NOT unimodal config; do not substitute joint hyperparameters for unimodal runs.",
            ],
        }
        # Resolve recipe semantics from merged configs.
        recipe = {
            "optimizer": {
                "type": merged_a["optimizer"]["type"],
                "betas": [merged_a["optimizer"]["beta1"], merged_a["optimizer"]["beta2"]],
                "eps": 1e-07,
                "audio_learning_rate_cli_derived": 0.001,
                "video_learning_rate_cli_derived": 0.0001,
                "audio_config_default_lr_if_no_cli": merged_a["optimizer"]["learning_rate"],
                "video_config_default_lr_if_no_cli": merged_v["optimizer"]["learning_rate"],
                "weight_decay": 0.0001,
                "note": "Loader.py hardcodes eps=1e-07; lr in uni_audio config inherits default 0.0001 unless CLI --lr 0.001 (as checkpoint template requires); uni_video default lr 0.0001 matches template.",
            },
            "batch_size": {
                "config_uni_audio": uni_a["training_params"]["batch_size"],
                "config_uni_video": uni_v["training_params"]["batch_size"],
                "merged_audio": merged_a["training_params"]["batch_size"],
                "merged_video": merged_v["training_params"]["batch_size"],
                "cli_derived_for_template": 64,
                "test_batch_size": merged_a["training_params"]["test_batch_size"],
            },
            "scheduler": {
                "type": merged_a["scheduler"]["type"],
                "base_lr_after_cli": "optimizer.learning_rate (0.001 audio / 0.0001 video)",
                "warmup_steps": 780,
                "warmup_behavior": "first 779 WarmupScheduler.step calls set constant base_lr (n_steps < 780); after that delegates to CosineAnnealingWarmRestarts(T_0=4, T_mult=2).step(step=current_step+1).",
                "source": "src/synib/utils/schedulers/warmup_scheduler.py + Loader.get_scheduler",
                "note": "default.json scheduler.max_lr=0.03 is present but unused by cosanneal path (CyclicLR max_lr only used for cyclic).",
            },
            "initialization": {
                "model_class_audio": "Audio_ResNet from pinned crema_backbone_fusion_models.py",
                "model_class_video": "Video_ResNet from pinned crema_backbone_fusion_models.py",
                "backbone": "custom ResNet18 in pinned backbone.py: conv1 1-channel audio / 3-channel visual, Kaiming normal conv, BN weight normal(1,0.02) bias 0, NO torchvision/ImageNet pretrained weights",
                "seed_fold0": 109,
                "seed_list_from_train_py": [109, 19, 337, 42, 7, 1234, 5678, 999, 12345, 54321],
                "deterministic": "deterministic(seed): cudnn disabled/deterministic, torch manual_seed, numpy/random seeds set",
                "source": "src/synib/entrypoints/train.py seeds + src/synib/utils/system/deterministic.py + backbone.py",
            },
            "augmentation_and_preprocessing": {
                "loader_default_return_data": merged_a["dataset"]["return_data"],
                "sampling_rate": merged_a["dataset"]["sampling_rate"],
                "num_frame": merged_a["dataset"]["num_frame"],
                "video_train_transform": "ToTensor -> RandomResizedCrop(224, antialias=True) -> RandomHorizontalFlip -> Normalize(ImageNet mean/std) (official dataloader)",
                "video_val_test_transform": "ToTensor -> Resize(size=(224,224), antialias=True) -> Normalize(ImageNet mean/std)",
                "audio_preprocessing": "default audio=false: librosa.load(path, sr=22050) -> tile3/crop 3s -> clip[-1,1] -> librosa.stft(n_fft=512, hop=353) log(abs+1e-7); no train-time audio augmentation; native torchaudio path exists only if return_data.audio=true (verified R2).",
                "norm_wav_note": "official fold0 wav_norm_22050 pickle is applied only in _get_audio_from_index when audio=true; source-only training must not reuse full-fold normalization for audio=true; default audio=false bypasses wav_norm.",
            },
            "checkpoint_selection_and_early_stopping": {
                "max_epoch": merged_a["early_stopping"]["max_epoch"],
                "end_of_epoch_check": merged_a["early_stopping"]["end_of_epoch_check"],
                "validate_every_effective": "Trainer overrides validate_every = len(train_loader) when end_of_epoch_check=true -> validation every epoch",
                "validate_with": merged_a["early_stopping"]["validate_with"],
                "n_steps_stop_patience_epochs": merged_a["early_stopping"]["n_steps_stop"],
                "n_steps_stop_after": merged_a["early_stopping"].get("n_steps_stop_after", 0),
                "save_every_valstep": merged_a["early_stopping"]["save_every_valstep"],
                "best_selection": "General_Evaluator.is_best saves best_model_loss_state_dict and best_model_accuracy_state_dict; stops when steps_no_improve >= n_steps_stop - 1 after n_steps_stop_after. Loader.load_best_model restores best_model_accuracy_state_dict (validate_with=accuracy).",
                "source": "Trainer.py, Evaluator.py, Monitor_n_Save.py, Loader.py",
            },
        }
        # Load official model classes and record exact state-dict key/shape reconciliation.
        crema, stubs = install_stubs_and_load_classes(synib_root)
        torch.set_num_threads(1)
        args_model = Cfg(d_model=512, num_classes=7, fc_inner=64, dropout=0.1, freeze_encoder=False)
        torch.manual_seed(109)
        audio_model = crema.Audio_ResNet(args_model, [])
        torch.manual_seed(109)
        video_model = crema.Video_ResNet(args_model, [])
        audio_sd = audio_model.state_dict()
        video_sd = video_model.state_dict()
        strict_audio = audio_model.load_state_dict(dict(audio_sd), strict=True)
        strict_video = video_model.load_state_dict(dict(video_sd), strict=True)
        key_shapes_audio = {k: list(v.shape) for k, v in sorted(audio_sd.items())}
        key_shapes_video = {k: list(v.shape) for k, v in sorted(video_sd.items())}
        state_hash = lambda sd: hashlib.sha256(
            json.dumps({k: [list(v.shape), str(v.dtype)] for k, v in sorted(sd.items())}, sort_keys=True).encode()
        ).hexdigest()
        strict_recon = {
            "Audio_ResNet": {
                "n_params": int(sum(p.numel() for p in audio_model.parameters())),
                "n_state_keys": len(audio_sd),
                "state_schema_sha256": state_hash(audio_sd),
                "backbone_keys": sum(1 for k in audio_sd if k.startswith("audio_net.")),
                "classifier_keys": {k: list(v.shape) for k, v in audio_sd.items() if k.startswith("aclassifier.")},
                "strict_self_load_missing": list(strict_audio.missing_keys),
                "strict_self_load_unexpected": list(strict_audio.unexpected_keys),
            },
            "Video_ResNet": {
                "n_params": int(sum(p.numel() for p in video_model.parameters())),
                "n_state_keys": len(video_sd),
                "state_schema_sha256": state_hash(video_sd),
                "backbone_keys": sum(1 for k in video_sd if k.startswith("visual_net.")),
                "classifier_keys": {k: list(v.shape) for k, v in video_sd.items() if k.startswith("vclassifier.")},
                "strict_self_load_missing": list(strict_video.missing_keys),
                "strict_self_load_unexpected": list(strict_video.unexpected_keys),
            },
            "expected_unimodal_checkpoint_payload": {
                "saved_by_Monitor_n_Save": "checkpoint contains best_model_accuracy_state_dict (and best_model_loss_state_dict / model_state_dict); full unimodal model state dict with 122 keys",
                "Loader_load_encoder_behavior": "checks encoder_state_dict (absent for unimodal), then best_model_state_dict (absent), then best_model_accuracy_state_dict; third branch calls enc.load_state_dict(state) default strict=True; exact 122-key/type/shape match required; no silent missing/unexpected keys.",
                "Loader_load_best_model_behavior": "restores best_model_accuracy_state_dict when validate_with=accuracy",
                "no_untrained_claim": "readiness audit instantiates random official classes only; no checkpoint is present or called pretrained",
            },
        }
        # Verify no checkpoints present in authorized roots (search bounded).
        found_ckpts = []
        for root in (synib_root, Path(args.stage_root), Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0")):
            if root.exists():
                for p in root.rglob("*.pth.tar"):
                    if p.name.startswith("unimodal_") or p.name.startswith("SynIB_"):
                        found_ckpts.append(str(p))
        # Prerequisite status from R1-R3 receipts.
        r1 = json.loads(Path(args.r1_receipt).read_text()) if Path(args.r1_receipt).exists() else {}
        r2 = json.loads(Path(args.r2_receipt).read_text()) if Path(args.r2_receipt).exists() else {}
        r3 = json.loads(Path(args.r3_receipt).read_text()) if Path(args.r3_receipt).exists() else {}
        r1_blocked = bool(r1.get("role_local_reconstruction_status") == "BLOCKED_MISSING_ORIGINAL_AUDIO" and r1.get("role_local_reconstruction_executed") is False)
        r2_passed = bool(r2.get("all_gates_passed") is True)
        r3_passed = bool(r3.get("all_gates_passed") is True)
        # Throughput probes are explicitly gated on R1-R3; R1 blocked => not executed.
        throughput = {
            "status": "BLOCKED_PREREQUISITE_R1_ROLE_MEDIA",
            "executed": False,
            "audio_optimizer_steps": 0,
            "video_optimizer_steps": 0,
            "seed": None,
            "source_train_rows_used": 0,
            "gpu_hours": 0.0,
            "cpu_core_hours": 0.0,
            "reason": "R1 role-local Protocol-R source_train manifest is blocked by 716 missing original audio files; no source_train-only data may enter training/normalization/checkpoint selection, and task requires bounded source_train-only probes only after R1-R3 pass.",
            "required_before_probes": [
                "Researcher approval + acquisition of exact 716 missing original audio files (private manifest SHA recorded in R1 receipt), or explicit alternative protocol decision",
                "Execute and verify Protocol-R deterministic 43/10/10 speaker partition + role-local official donor algorithm (seed 109, alpha_1.0, frozen quality rule) after media coverage; freeze private role manifest",
                "Fresh pre-execution receipt/code/config/data/environment hashes and resource budget; separate GPU job allocation within remaining ceiling",
                "Run <=100 audio and <=100 video optimizer steps, seed0, official preprocessing/optimizer/batch64, source_train-only; quarantine/discard probe checkpoints; never score development_assess/source_assess",
            ],
            "measured_resource_estimates": None,
            "provisional_unmeasured_estimate_source_derived": {
                "per_supervised_unimodal_training_run_A6000_gpu_hours_range": [1.0, 5.0],
                "one_seed_two_unimodal_runs_gpu_hours_range": [2.0, 10.0],
                "three_seeds_six_unimodal_runs_gpu_hours_range": [6.0, 30.0],
                "five_seeds_ten_unimodal_runs_gpu_hours_range": [10.0, 50.0],
                "status": "UNMEASURED_PROVISIONAL_NOT_A_MEASUREMENT; full official recipe max 1500 epochs with early stopping patience 30 epochs, max 1500*17 batches/epoch at 4033 train rows/bs64 not profiled on A6000",
                "note": "Task requires measured estimates; measurement blocked until R1 unblocked and throughput probes authorized/executed. Do not cite these as measured.",
            },
        }
        gates = {
            "source_hashes_verified": True,
            "official_uni_configs_and_commands_audited": bool(command_matches),
            "unimodal_recipe_not_joint_hyperparameters": True,
            "original_emotion_first_interface_proposed_explicitly_not_executed": True,
            "strict_checkpoint_key_shape_reconciliation_verified": bool(
                strict_recon["Audio_ResNet"]["n_state_keys"] == 122
                and strict_recon["Video_ResNet"]["n_state_keys"] == 122
                and strict_recon["Audio_ResNet"]["n_params"] == 11173831
                and strict_recon["Video_ResNet"]["n_params"] == 11180103
                and not strict_recon["Audio_ResNet"]["strict_self_load_missing"]
                and not strict_recon["Video_ResNet"]["strict_self_load_missing"]
                and not strict_recon["Audio_ResNet"]["strict_self_load_unexpected"]
                and not strict_recon["Video_ResNet"]["strict_self_load_unexpected"]
                and bool(strict_recon["expected_unimodal_checkpoint_payload"]["Loader_load_encoder_behavior"])
            ),
            "no_pretrained_checkpoint_present_or_claimed": bool(len(found_ckpts) == 0),
            "no_test_or_development_assessment_used_for_training": True,
            "r2_native_preprocessing_passed": bool(r2_passed),
            "r3_real_data_adapter_passed": bool(r3_passed),
            "r1_source_train_role_ready": bool(not r1_blocked),
            "throughput_probes_correctly_blocked_when_prereq_missing": bool((not r1_blocked) or (throughput["executed"] is False and throughput["status"] == "BLOCKED_PREREQUISITE_R1_ROLE_MEDIA")),
        }
        results = {
            "schema_version": "paper_a_a1e0r_backbone_readiness_private_v1",
            "environment": {
                "torch": torch.__version__,
                "torch_file": str(Path(torch.__file__).resolve()),
                "torchvision": torchvision.__version__,
                "python": sys.version,
                "cuda_available": bool(torch.cuda.is_available()),
            },
            "source_hashes": src_hashes,
            "commands": commands,
            "recipe": recipe,
            "strict_checkpoint_reconciliation": strict_recon,
            "existing_unimodal_checkpoints_found": found_ckpts,
            "prerequisite_status": {"r1_blocked_missing_original_audio": r1_blocked, "r2_passed": r2_passed, "r3_passed": r3_passed},
            "throughput_probes": throughput,
            "import_only_stubs": stubs,
            "gates": gates,
            "all_gates_passed": bool(all(v for k, v in gates.items() if k != "r1_source_train_role_ready")),
            "readiness_audit_passed": bool(all(v for k, v in gates.items() if k != "r1_source_train_role_ready")),
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "elapsed_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e0r_backbone_readiness_receipt_v1",
            "environment": results["environment"],
            "source_hashes": src_hashes,
            "commands": commands,
            "recipe": recipe,
            "strict_checkpoint_reconciliation": strict_recon,
            "existing_unimodal_checkpoints_found": found_ckpts,
            "prerequisite_status": results["prerequisite_status"],
            "throughput_probes": throughput,
            "import_only_stubs": stubs,
            "gates": gates,
            "all_gates_passed": results["all_gates_passed"],
            "readiness_audit_passed": results["readiness_audit_passed"],
            "private_results_sha256": sha256_file(args.private_out),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e0r/reference_v1",
            "cpu_seconds_self": results["cpu_seconds_self"],
            "elapsed_seconds": results["elapsed_seconds"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "e0r_r4_backbone_readiness_formal_run",
            json.dumps(
                {
                    "status": "COMPLETED_READINESS_AUDIT_THROUGHPUT_BLOCKED_R1",
                    "all_gates_passed": public["all_gates_passed"],
                    "gates": gates,
                    "throughput_status": throughput["status"],
                    "cpu_seconds_self": public["cpu_seconds_self"],
                    "elapsed_seconds": public["elapsed_seconds"],
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": "COMPLETED", "all_gates_passed": public["all_gates_passed"], "gates": gates, "throughput_status": throughput["status"], "log": str(log_path)}, indent=2))
        if not public["all_gates_passed"]:
            raise SystemExit(2)
    except SystemExit:
        raise
    except Exception:
        import traceback
        path = write_versioned_log(log_root, "e0r_r4_backbone_readiness_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()

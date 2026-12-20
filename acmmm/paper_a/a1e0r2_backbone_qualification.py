"""A1-E0R2 R3 source-only six-original-emotion backbone qualification.

Verifies Protocol-R materialized source_train/source_select media/split wiring,
source_train-only normalization, official six-class head adaptation vs preserved
seven-class irony interface, deterministic official initialization, strict
checkpoint load compatibility, and 512-D feature extraction using the pinned
official SynIB Audio_ResNet/Video_ResNet and filesystem loader. Reads original
materialized validation data source_select only; no assessment scoring, no model
training, no full run, zero GPU-hours.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib
import importlib.util
import json
import pickle
import re
import resource
import sys
import time
import types
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
import torchaudio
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
    "src/synib/training/pipeline/helpers/Loader.py": "afb09a9298390f3b7e8289936ae7f7bfadc55db2c33a93ef5d83135ea8344758",
    "src/synib/mydatasets/Irony_Cremad/dataloader.py": "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16",
    "run/configs/cremad/default.json": "2d012e7f11ea1aca74b1f4554925fc6194f89e32b650fd326c7d2c698ea8d890",
    "run/configs/cremad/uni_audio.json": "ea23d3e3a89da7b83a5d3652138ca011ad994842e18cbcf4fafae5853093515a",
    "run/configs/cremad/uni_video.json": "89f683daa5f8b9b3a446afc9e2b816c1cca002c5dab785961cabdd8e4a78d0ad",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def clone_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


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


def tensor_sha256(t: torch.Tensor) -> str:
    a = np.ascontiguousarray(t.detach().cpu().to(torch.float32).numpy())
    return sha256_bytes(a.tobytes())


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
        stubs["wandb"] = "import-only no-op stub; never executes wandb IO"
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
        stubs["peft"] = "import-only stub; LoRA not used"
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
        stubs["accelerate"] = "minimal stub for official deterministic.py import (unused set_seed)"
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
    mod = types.ModuleType("official_irony_dataloader_e0r2_qual")
    mod.__file__ = str(p)
    sys.modules["official_irony_dataloader_e0r2_qual"] = mod
    exec(compile(p.read_text(encoding="utf-8"), str(p), "exec"), mod.__dict__)
    return mod, p


def load_official_deterministic(synib_root: Path):
    p = (synib_root / "src/synib/utils/system/deterministic.py").resolve()
    mod = types.ModuleType("official_deterministic_e0r2_qual")
    mod.__file__ = str(p)
    sys.modules["official_deterministic_e0r2_qual"] = mod
    exec(compile(p.read_text(encoding="utf-8"), str(p), "exec"), mod.__dict__)
    return mod.deterministic, p


def merge_configs(default: dict[str, Any], method: dict[str, Any]) -> dict[str, Any]:
    import copy

    out = copy.deepcopy(default)
    for k, v in method.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = merge_configs(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_ROOT_DEFAULT)
    parser.add_argument("--protocol-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0R2_PROTOCOL_R_RECEIPT.json")
    parser.add_argument("--probe-data-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0R2_PROBE_DATA_RECEIPT.json")
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "reference_v1/backbone_qualification_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0R2_BACKBONE_QUALIFICATION_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    log_root = Path(args.log_root)
    try:
        stage = Path(args.stage_root)
        synib_root = Path(args.synib_root)
        stubs = install_import_stubs()
        crema = load_official_crema(synib_root)
        deterministic, det_path = load_official_deterministic(synib_root)
        official_mod, official_dl_path = load_official_dataloader(synib_root)
        # Verify pinned source hashes.
        source_hashes = {}
        for rel in E0R_KNOWN_HASHES:
            p = synib_root / rel
            if not p.exists():
                raise FileNotFoundError(p)
            got = sha256_file(p)
            if got != E0R_KNOWN_HASHES[rel]:
                raise ValueError(f"Source hash mismatch {rel}: {got}")
            source_hashes[rel] = got
        for rel in ("src/synib/entrypoints/train.py", "src/synib/utils/schedulers/warmup_scheduler.py", "src/synib/utils/system/deterministic.py", "src/synib/training/pipeline/helpers/Trainer.py", "src/synib/training/pipeline/helpers/Monitor_n_Save.py"):
            source_hashes[rel] = sha256_file(synib_root / rel)
        default_cfg = json.loads((synib_root / "run/configs/cremad/default.json").read_text())
        uni_a = json.loads((synib_root / "run/configs/cremad/uni_audio.json").read_text())
        uni_v = json.loads((synib_root / "run/configs/cremad/uni_video.json").read_text())
        merged_a = merge_configs(default_cfg, uni_a)
        merged_v = merge_configs(default_cfg, uni_v)
        if merged_a["model"]["args"]["num_classes"] != 7 or merged_v["model"]["args"]["num_classes"] != 7:
            raise ValueError("Official unimodal config num_classes default expected 7")
        train_py = (synib_root / "src/synib/entrypoints/train.py").read_text()
        if 'config.model.args.num_classes = int(args.num_classes)' not in train_py:
            raise ValueError("Official train.py num_classes adaptation not found")
        if '--num_classes' not in train_py:
            raise ValueError("Official train.py --num_classes flag not found")
        loader_py = (synib_root / "src/synib/training/pipeline/helpers/Loader.py").read_text()
        if 'best_model_{}_state_dict' not in loader_py or 'enc.load_state_dict(checkpoint["best_model_{}_state_dict".format(val_with)])' not in loader_py:
            raise ValueError("Official strict best-validation encoder load branch changed")
        # Link verified protocol and materialization receipts.
        protocol_pub = json.loads(Path(args.protocol_receipt).read_text())
        protocol_priv_path = stage / "reference_v1/protocol_r_private_v1.json"
        protocol_priv = json.loads(protocol_priv_path.read_text())
        if protocol_pub["status"] != "COMPLETED_PROTOCOL_R_FROZEN_AND_VERIFIED" or not protocol_pub["all_gates_passed"]:
            raise ValueError("Protocol R receipt not verified")
        if sha256_file(protocol_priv_path) != protocol_pub["private_results_sha256"]:
            raise ValueError("Protocol R private results hash mismatch")
        protocol_manifest_path = stage / "role_dataset/protocol_r_role_manifest_private_v1.json"
        protocol_manifest_sha = sha256_file(protocol_manifest_path)
        if protocol_manifest_sha != protocol_pub["private_role_manifest_sha256"]:
            raise ValueError("Protocol R role manifest hash mismatch")
        protocol_manifest = json.loads(protocol_manifest_path.read_text())
        data_pub = json.loads(Path(args.probe_data_receipt).read_text())
        data_priv_path = stage / "reference_v1/probe_data_materialization_private_v1.json"
        data_priv = json.loads(data_priv_path.read_text())
        if data_pub["status"] != "MATERIALIZED_SOURCE_TRAIN_SOURCE_SELECT_ONLY":
            raise ValueError("Probe data materialization receipt status mismatch")
        if sha256_file(data_priv_path) != data_pub["private_results_sha256"]:
            raise ValueError("Probe data private receipt hash mismatch")
        if data_pub["protocol_role_manifest_sha256"] != protocol_manifest_sha:
            raise ValueError("Probe data protocol manifest hash mismatch")
        if data_pub["roles_materialized"] != ["source_train", "source_select"] or data_pub["roles_not_materialized"] != ["source_assess", "development_assess"]:
            raise ValueError("Probe data role scope mismatch")
        if data_pub["source_train_rows"] != 2753 or data_pub["source_select_rows"] != 628:
            raise ValueError("Probe data role counts mismatch")
        media_root = Path(data_priv["media_root"])
        assets_root = Path(data_priv["assets_root"])
        split_path = Path(data_priv["split_metadata_path"])
        norm_path = Path(data_priv["source_train_only_wav_norm_path"])
        if sha256_file(split_path) != data_priv["split_metadata_sha256"]:
            raise ValueError("Split metadata hash mismatch")
        if sha256_file(norm_path) != data_priv["source_train_only_wav_norm_sha256"]:
            raise ValueError("Source-train-only wav norm hash mismatch")
        # Independent split metadata / role membership / leakage checks.
        splits = json.loads(split_path.read_text())
        if set(splits) != {"1"}:
            raise ValueError("Split metadata fold keys unexpected")
        md_train_raw = splits["1"]["train"]
        md_val_raw = splits["1"]["val"]
        md_test_raw = splits["1"]["test"]
        md_train = [x.split("-")[0] for x in md_train_raw]
        md_val = [x.split("-")[0] for x in md_val_raw]
        if md_test_raw != [] or len(md_train) != 2753 or len(md_val) != 628:
            raise ValueError("Split metadata counts/test empty mismatch")
        if len(set(md_train)) != len(md_train) or len(set(md_val)) != len(md_val) or set(md_train) & set(md_val):
            raise ValueError("Split metadata duplicate/overlap")
        rows_by_role = {r: [x for x in protocol_manifest["rows"] if x["role"] == r] for r in ("source_train", "source_select", "source_assess", "development_assess")}
        src_train_rows = rows_by_role["source_train"]
        src_select_rows = rows_by_role["source_select"]
        if [r["video_clip_id"] for r in src_train_rows] != md_train:
            raise ValueError("Split train order/identity differs from frozen Protocol R source_train")
        if [r["video_clip_id"] for r in src_select_rows] != md_val:
            raise ValueError("Split val order/identity differs from frozen Protocol R source_select")
        allowed_clips = set(md_train) | set(md_val)
        forbidden_clips = {r["video_clip_id"] for r in rows_by_role["source_assess"] + rows_by_role["development_assess"]}
        if allowed_clips & forbidden_clips:
            raise ValueError("Forbidden role leakage in materialized split")
        # Verify media tree contains exactly selected roles and no forbidden clips.
        audio_files = sorted(p.name for p in (media_root / "AudioWAV").glob("*.wav"))
        video_dirs = sorted(p.name for p in (media_root / "Image-01-FPS").iterdir() if p.is_dir())
        face_files = sorted(p.name for p in (media_root / "Face_features").glob("*.npy"))
        expected_uids = {c.rsplit(".wav", 1)[0] for c in allowed_clips}
        if set(audio_files) != allowed_clips or len(audio_files) != 3381:
            raise ValueError("Materialized audio file set mismatch")
        if set(video_dirs) != expected_uids or len(video_dirs) != 3381:
            raise ValueError("Materialized video directory set mismatch")
        if set(face_files) != {u + ".npy" for u in expected_uids} or len(face_files) != 3381:
            raise ValueError("Materialized face placeholder set mismatch")
        # Source_train-only wav norm identity and non-reuse of official fold0 norm.
        with open(norm_path, "rb") as f:
            src_norm = pickle.loads(f.read())
        with open(synib_root / "src/synib/mydatasets/Irony_Cremad/assets/norms/wav_norm_22050_fold0.pkl", "rb") as f:
            off_norm = pickle.loads(f.read())
        if not all(np.isfinite(float(src_norm[k])) for k in ("mean", "std", "max_duration")):
            raise ValueError("Source-train-only norm nonfinite")
        norm_diff = {
            "mean_abs_diff_vs_official_fold0": float(abs(float(src_norm["mean"]) - float(off_norm["mean"]))),
            "std_abs_diff_vs_official_fold0": float(abs(float(src_norm["std"]) - float(off_norm["std"]))),
            "max_duration_abs_diff_vs_official_fold0": float(abs(float(src_norm["max_duration"]) - float(off_norm["max_duration"]))),
        }
        if norm_diff["mean_abs_diff_vs_official_fold0"] == 0.0 and norm_diff["std_abs_diff_vs_official_fold0"] == 0.0:
            raise ValueError("Source-train-only norm unexpectedly equals official fold0 norm")
        # Official datasets: train/val/test roles, six-class original emotion, no irony/donor swap.
        cfg = EasyDict({
            "training_params": {"seed": 0},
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
                "ironic_modes": ["train", "val"],
            },
        })
        ds_train = official_mod.IronyCremadDataset(config=cfg, mode="train")
        ds_val = official_mod.IronyCremadDataset(config=cfg, mode="val")
        ds_test = official_mod.IronyCremadDataset(config=cfg, mode="test")
        if len(ds_train) != 2753 or len(ds_val) != 628 or len(ds_test) != 0:
            raise ValueError(f"Official dataset lengths mismatch {len(ds_train)} {len(ds_val)} {len(ds_test)}")
        if ds_train.item != md_train or ds_val.item != md_val:
            raise ValueError("Official dataset item order mismatch")
        if set(ds_train.label) != set(range(6)) or set(ds_val.label) != set(range(6)):
            raise ValueError("Six original-emotion labels incomplete")
        if int(ds_train.ironic_mask.sum()) != 0 or int(ds_val.ironic_mask.sum()) != 0:
            raise ValueError("Irony mask unexpectedly nonempty for source-only six-class interface")
        if not np.array_equal(ds_train.audio_src_index, np.arange(len(ds_train), dtype=np.int64)) or not np.array_equal(ds_val.audio_src_index, np.arange(len(ds_val), dtype=np.int64)):
            raise ValueError("Donor audio source swap unexpectedly present")
        for r in src_train_rows:
            idx = r["row_index_in_role"]
            if ds_train.item[idx] != r["video_clip_id"] or int(ds_train.label[idx]) != int(r["original_emotion"]):
                raise ValueError("Official source_train identity/label mismatch")
        for r in src_select_rows:
            idx = r["row_index_in_role"]
            if ds_val.item[idx] != r["video_clip_id"] or int(ds_val.label[idx]) != int(r["original_emotion"]):
                raise ValueError("Official source_select identity/label mismatch")
        # Verify normalization file untouched by val load and train load used 2753 source_train rows receipt.
        if sha256_file(norm_path) != data_priv["source_train_only_wav_norm_sha256"]:
            raise ValueError("Norm file changed after dataset loads")
        if data_pub["source_train_only_wav_norm_rows"] != 2753:
            raise ValueError("Norm source_train row count mismatch")
        # Model qualification.
        class Cfg(dict):
            __getattr__ = dict.__getitem__

        def make_args(cfg_model: dict[str, Any], num_classes: int) -> Cfg:
            return Cfg({
                "d_model": int(cfg_model["args"]["d_model"]),
                "num_classes": int(num_classes),
                "fc_inner": int(cfg_model["args"]["fc_inner"]),
                "dropout": float(cfg_model["args"]["dropout"]),
                "clip_grad": bool(cfg_model["args"].get("clip_grad", False)),
                "bias_infusion": {"method": False},
                "multi_loss": {"multi_supervised_w": {"combined": 1, "c": 0, "g": 0}},
            })

        model_summary: dict[str, Any] = {}
        init_hashes: dict[str, Any] = {}
        state_tensors_verified = {}
        extraction = {}
        strict_checks = {}
        tmp_dir = stage / "training/qualification_tmp_v1"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for modality, cls_name, cfg_model, cls_attr in (
            ("audio", "Audio_ResNet", merged_a["model"], "aclassifier"),
            ("video", "Video_ResNet", merged_v["model"], "vclassifier"),
        ):
            if cfg_model["args"]["num_classes"] != 7:
                raise ValueError("Official config 7-class template missing")
            model_cls = getattr(crema, cls_name)
            # Deterministic initialization seed0 and repeat; seed109 differs.
            deterministic(0)
            m6 = model_cls(args=make_args(cfg_model, 6), encs=[])
            sd6 = clone_state_dict(m6)
            deterministic(0)
            m6_repeat = model_cls(args=make_args(cfg_model, 6), encs=[])
            sd6_repeat = clone_state_dict(m6_repeat)
            deterministic(109)
            m6_seed109 = model_cls(args=make_args(cfg_model, 6), encs=[])
            sd6_seed109 = clone_state_dict(m6_seed109)
            init_equal = all(torch.equal(sd6[k], sd6_repeat[k]) for k in sd6)
            seed109_diff = any(not torch.equal(sd6[k], sd6_seed109[k]) for k in sd6)
            if not init_equal or not seed109_diff:
                raise ValueError(f"Official deterministic initialization check failed for {modality}")
            if any(not torch.isfinite(v).all() for v in sd6.values() if v.is_floating_point()):
                raise ValueError("Nonfinite initial state")
            deterministic(109)
            m7 = model_cls(args=make_args(cfg_model, 7), encs=[])
            sd7 = clone_state_dict(m7)
            # Head adaptation and preserved 7-class interface.
            head_key_w = "aclassifier.weight" if modality == "audio" else "vclassifier.0.weight"
            head_key_b = "aclassifier.bias" if modality == "audio" else "vclassifier.0.bias"
            backbone6 = {k: tuple(v.shape) for k, v in sd6.items() if k not in (head_key_w, head_key_b)}
            backbone7 = {k: tuple(v.shape) for k, v in sd7.items() if k not in (head_key_w, head_key_b)}
            if backbone6 != backbone7 or len(sd6) != 122 or len(sd7) != 122:
                raise ValueError("Backbone/head key structure mismatch")
            if tuple(sd6[head_key_w].shape) != (6, 512) or tuple(sd6[head_key_b].shape) != (6,):
                raise ValueError("Six-class head shape mismatch")
            if tuple(sd7[head_key_w].shape) != (7, 512) or tuple(sd7[head_key_b].shape) != (7,):
                raise ValueError("Seven-class head shape mismatch")
            params6 = int(sum(p.numel() for p in m6.parameters()))
            params7 = int(sum(p.numel() for p in m7.parameters()))
            if params7 - params6 != 513:
                raise ValueError("Head param delta mismatch")
            # Strict cross-head loading must fail (no silent partial load).
            cross_failed = {}
            for desc, target_cls, target_nc, source_sd in (
                ("six_state_into_seven_model_strict_must_fail", model_cls, 7, sd6),
                ("seven_state_into_six_model_strict_must_fail", model_cls, 6, sd7),
            ):
                target_mod = target_cls(args=make_args(cfg_model, target_nc), encs=[])
                try:
                    target_mod.load_state_dict(source_sd, strict=True)
                    cross_failed[desc] = False
                except RuntimeError:
                    cross_failed[desc] = True
            if not all(cross_failed.values()):
                raise ValueError("Cross-head strict load did not fail")
            # Strict self-load and actual tensor equality via temp checkpoint dict with official key names.
            ckpt_path = tmp_dir / f"{modality}_qualification_tmp_epoch1.pth.tar"
            if ckpt_path.exists():
                raise FileExistsError(f"Refusing to overwrite qualification temp {ckpt_path}")
            checkpoint = {
                "model_state_dict": sd6,
                "best_model_accuracy_state_dict": sd6,
                "best_model_loss_state_dict": sd6,
                "configs": {"num_classes": 6, "source_only_original_emotion": True, "interface": "six_class"},
                "logs": {"seed": 0},
            }
            torch.save(checkpoint, ckpt_path)
            loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            # Mutate target model parameters then restore strictly and verify exact actual tensor values.
            m_restore = model_cls(args=make_args(cfg_model, 6), encs=[])
            with torch.no_grad():
                for p in m_restore.parameters():
                    p.zero_()
            result = m_restore.load_state_dict(loaded["best_model_accuracy_state_dict"], strict=True)
            if list(result.missing_keys) or list(result.unexpected_keys):
                raise ValueError(f"Strict load had missing/unexpected keys: {result}")
            restored_sd = m_restore.state_dict()
            exact_restore = all(torch.equal(restored_sd[k], sd6[k]) for k in sd6)
            if not exact_restore:
                raise ValueError("Strict load tensor values mismatch")
            m7.load_state_dict(sd7, strict=True)
            result7 = m7.load_state_dict(sd7, strict=True)
            if list(result7.missing_keys) or list(result7.unexpected_keys):
                raise ValueError("7-class strict self-load failed")
            strict_checks[modality] = {
                "six_class_state_keys": len(sd6),
                "seven_class_state_keys": len(sd7),
                "backbone_keys_identical_between_6_and_7": True,
                "head_key_weight": head_key_w,
                "head_key_bias": head_key_b,
                "head_shape_six": [6, 512],
                "head_shape_seven": [7, 512],
                "params_six": params6,
                "params_seven": params7,
                "param_delta_7_minus_6": params7 - params6,
                "strict_self_load_missing": 0,
                "strict_self_load_unexpected": 0,
                "restored_tensor_values_exact_equal": bool(exact_restore),
                "cross_head_strict_load_failures": cross_failed,
                "checkpoint_required_official_keys_present": ["model_state_dict", "best_model_accuracy_state_dict", "best_model_loss_state_dict"],
                "official_loader_best_accuracy_branch_strict": True,
                "seven_class_interface_preserved_separately": True,
            }
            ckpt_sha = sha256_file(ckpt_path)
            ckpt_bytes = ckpt_path.stat().st_size
            ckpt_path.unlink()
            if ckpt_path.exists():
                raise ValueError("Qualification temp checkpoint not deleted")
            state_tensors_verified[modality] = {
                "temp_checkpoint_written_bytes": int(ckpt_bytes),
                "temp_checkpoint_sha256": ckpt_sha,
                "temp_checkpoint_deleted_after_verification": True,
                "probe_quarantine_not_used_by_this_script": True,
            }
            init_hashes[modality] = {
                "seed0_state_sha256": state_dict_sha256(sd6),
                "seed0_repeat_equal": True,
                "seed109_state_sha256": state_dict_sha256(sd6_seed109),
                "seed109_differs_from_seed0": True,
                "seed109_7class_state_sha256": state_dict_sha256(sd7),
                "official_deterministic_source_sha256": source_hashes["src/synib/utils/system/deterministic.py"],
                "deterministic_source_path": str(det_path),
            }
            model_summary[modality] = {
                "official_class": cls_name,
                "official_module_file": str(Path(crema.__file__).resolve()),
                "official_module_sha256": source_hashes["src/synib/models/crema_d/crema_backbone_fusion_models.py"],
                "initialization": "official Kaiming/BN internal init; no torchvision/ImageNet pretrained weights; deterministic(seed) before construct",
            }
            # 512-D extraction from actual official source_train/source_select batch.
            # Use eval mode, no_grad; report no accuracy/loss and no performance claims.
            ds_map = {"train": (ds_train, src_train_rows), "val": (ds_val, src_select_rows)}
            deterministic(0)
            model_for_extract = model_cls(args=make_args(cfg_model, 6), encs=[])
            model_for_extract.eval()
            classifier_name = "aclassifier" if modality == "audio" else "vclassifier"
            cls_module = getattr(model_for_extract, classifier_name)
            captured_inputs: list[torch.Tensor] = []

            def _hook(_mod, inp):
                captured_inputs.append(inp[0].detach().cpu())

            handle = cls_module.register_forward_pre_hook(_hook)
            ext_records = {}
            for role_name, (ds_role, role_rows) in ds_map.items():
                loader = torch.utils.data.DataLoader(
                    ds_role,
                    batch_size=4,
                    shuffle=False,
                    num_workers=0,
                    collate_fn=official_mod.collate_fn_padd,
                )
                batch = next(iter(loader))
                data = batch["data"]
                label = batch["label"]
                if modality == "audio":
                    if tuple(data[0].shape) != (4, 257, 188):
                        raise ValueError(f"Unexpected audio batch spec shape {tuple(data[0].shape)}")
                else:
                    if tuple(data[1].shape) != (4, 3, 3, 224, 224):
                        raise ValueError(f"Unexpected video batch shape {tuple(data[1].shape)}")
                captured_inputs.clear()
                with torch.no_grad():
                    out1 = model_for_extract(data, label=label, return_features=True, current_step=0, current_epoch=0)
                    feat1 = out1["features"]["combined"].detach().cpu().clone()
                    pred1 = out1["preds"]["combined"].detach().cpu().clone()
                    cap1 = captured_inputs[0].clone()
                    out2 = model_for_extract(data, label=label, return_features=True, current_step=0, current_epoch=0)
                    feat2 = out2["features"]["combined"].detach().cpu().clone()
                handle.remove() if role_name == "val" else None
                if tuple(feat1.shape) != (4, 512) or tuple(pred1.shape) != (4, 6):
                    raise ValueError(f"Feature/pred shape mismatch {modality} {role_name}: {tuple(feat1.shape)} {tuple(pred1.shape)}")
                if not torch.isfinite(feat1).all() or not torch.isfinite(pred1).all():
                    raise ValueError("Nonfinite feature/pred")
                if not torch.equal(feat1, feat2) or not torch.equal(feat1, cap1):
                    raise ValueError("Feature extraction non-deterministic or classifier pre-hook mismatch")
                if not torch.equal(feat1, feat1.clone()):
                    raise ValueError("Feature copy mismatch")
                ext_records[role_name] = {
                    "role": role_name,
                    "batch_size": 4,
                    "rows_in_role": len(role_rows),
                    "batch_spec_shape": list(data[0].shape) if modality == "audio" else None,
                    "batch_video_shape": list(data[1].shape) if modality == "video" else None,
                    "feature_shape": list(feat1.shape),
                    "pred_shape": list(pred1.shape),
                    "feature_finite": True,
                    "repeat_max_abs_diff": 0.0,
                    "classifier_input_equals_features_max_abs_diff": 0.0,
                    "feature_sha256_first_batch": tensor_sha256(feat1),
                    "no_scoring_performed": True,
                }
            extraction[modality] = ext_records
        # Source-only preprocessing/normalization facts and role wiring.
        split_wiring = {
            "official_dataloader_path": str(official_dl_path),
            "official_dataloader_sha256": source_hashes["src/synib/mydatasets/Irony_Cremad/dataloader.py"],
            "source_train_len": len(ds_train),
            "source_select_len": len(ds_val),
            "test_len": len(ds_test),
            "split_metadata_sha256": sha256_file(split_path),
            "roles_materialized": ["source_train", "source_select"],
            "roles_not_materialized": ["source_assess", "development_assess"],
            "irony_rate_config": 0.0,
            "source_train_labels": sorted(set(int(x) for x in ds_train.label)),
            "source_select_labels": sorted(set(int(x) for x in ds_val.label)),
            "source_train_label_counts": dict(sorted(collections.Counter(int(x) for x in ds_train.label).items())),
            "source_select_label_counts": dict(sorted(collections.Counter(int(x) for x in ds_val.label).items())),
            "ironic_mask_all_zero": True,
            "donor_audio_src_identity": True,
            "return_data": {"video": True, "spectrogram": True, "audio": False, "face": False},
            "sampling_rate": 22050,
            "num_frame": 3,
            "source_train_only_wav_norm": {
                "path_namespace": "acmmm-data/paper_a-a1e0r2/role_dataset/probe_assets_v1/norms",
                "sha256": sha256_file(norm_path),
                "rows_used": 2753,
                "mean": float(src_norm["mean"]),
                "std": float(src_norm["std"]),
                "max_duration": float(src_norm["max_duration"]),
                "diff_vs_official_fold0_norm": norm_diff,
                "not_reused_official_full_fold_norm": True,
                "note": "official default audio=false librosa path bypasses wav_norm; source_train-only norm documented for any audio=true torchaudio path",
            },
            "checkpoint_selection_role": "source_select (official valid_loader; only role materialized for validation/selection in R3)",
            "no_assessment_scoring": True,
            "official_train_py_num_classes_override_present": True,
            "seven_class_interface_separate": "official configs remain num_classes=7; six-class source-only state uses distinct 6-row head and strict-incompatible with 7-class template",
        }
        gates = {
            "protocol_r_receipt_and_manifest_verified": True,
            "probe_data_receipt_and_private_hash_verified": True,
            "materialized_roles_source_train_source_select_only": True,
            "split_order_and_labels_match_frozen_protocol_r": True,
            "source_train_2753_source_select_628_test_empty": True,
            "six_original_emotion_labels_all_roles": True,
            "irony_disabled_and_donor_audio_identity_source_only": True,
            "source_train_only_wav_norm_verified_not_official_fold0": True,
            "official_source_hashes_verified": True,
            "official_six_class_head_adaptation_verified": True,
            "seven_class_irony_interface_preserved_separately": True,
            "official_initialization_deterministic_seed0_and_seed109_diff": True,
            "strict_checkpoint_load_self_exact_and_cross_head_fails": True,
            "official_loader_best_accuracy_strict_branch_verified": True,
            "feature_512d_extraction_shape_finite_deterministic": True,
            "classifier_input_equals_512d_features": True,
            "qualification_temp_checkpoint_deleted": True,
            "no_training_no_assessment_scoring_no_gpu": True,
        }
        private = {
            "schema_version": "paper_a_a1e0r2_backbone_qualification_private_v1",
            "source_hashes": source_hashes,
            "environment": {
                "python": sys.executable,
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "torchaudio": torchaudio.__version__,
                "numpy": np.__version__,
                "librosa": librosa.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "import_stubs": stubs,
            },
            "protocol_role_manifest_sha256": protocol_manifest_sha,
            "probe_data_private_results_sha256": sha256_file(data_priv_path),
            "split_wiring": split_wiring,
            "model_qualification": model_summary,
            "initialization_hashes": init_hashes,
            "strict_checkpoint_checks": strict_checks,
            "temp_checkpoint_verification": state_tensors_verified,
            "feature_extraction": extraction,
            "gates": gates,
            "all_gates_passed": bool(all(gates.values())),
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "elapsed_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(private, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e0r2_backbone_qualification_receipt_v1",
            "status": "QUALIFIED_SOURCE_ONLY_SIX_CLASS_UNIMODAL_HEAD_INIT_LOAD_AND_512D_EXTRACTION",
            "source_hashes": source_hashes,
            "environment": private["environment"],
            "protocol_role_manifest_sha256": protocol_manifest_sha,
            "probe_data_receipt_sha256": sha256_file(args.probe_data_receipt),
            "split_wiring": split_wiring,
            "model_qualification": model_summary,
            "initialization_hashes": init_hashes,
            "strict_checkpoint_checks": strict_checks,
            "temp_checkpoint_verification": state_tensors_verified,
            "feature_extraction": extraction,
            "gates": gates,
            "all_gates_passed": private["all_gates_passed"],
            "private_artifact_namespace": "acmmm-data/paper_a-a1e0r2",
            "private_results_sha256": sha256_file(args.private_out),
            "cpu_seconds_self": private["cpu_seconds_self"],
            "elapsed_seconds": private["elapsed_seconds"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "e0r2_r3_backbone_qualification_formal_run",
            json.dumps(
                {
                    "status": public["status"],
                    "all_gates_passed": public["all_gates_passed"],
                    "gates": gates,
                    "strict_checks": strict_checks,
                    "elapsed_seconds": public["elapsed_seconds"],
                    "cpu_seconds_self": public["cpu_seconds_self"],
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": public["status"], "all_gates_passed": public["all_gates_passed"], "elapsed_seconds": public["elapsed_seconds"], "log": str(log_path)}, indent=2))
        if not public["all_gates_passed"]:
            raise SystemExit(2)
    except SystemExit:
        raise
    except Exception:
        import traceback

        path = write_versioned_log(log_root, "e0r2_r3_backbone_qualification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()

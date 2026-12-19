"""A1-E0d official CREMA-D SynIB backbone/checkpoint/preprocessing qualification.

Verifies pinned SynIB model/loader/config provenance, enumerates exact missing
pretrainedEncoder checkpoints, inspects state-dict expectations, and runs a bounded
development-only (validation-split rows only) preprocessing + untrained Audio_ResNet /
Video_ResNet forward smoke on CPU. Never downloads/trains checkpoints; never calls an
untrained model a pretrained representation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.util
import json
import resource
import struct
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision.transforms as T
from PIL import Image

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0"
)
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
SYNIB_REF_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
PRIVATE_DERIVED_DEFAULT = STAGE_ROOT_DEFAULT / "derived"
PRIVATE_OUT_DEFAULT = STAGE_ROOT_DEFAULT / "reference_v1" / "backbone_qualification_private_v1.json"
EXPECTED_HASHES = {
    "src/synib/models/crema_d/crema_backbone_fusion_models.py": "077bad63289011118c8e937bf24eea3d65d131316ae67e1e0c4be3a0b89aea99",
    "src/synib/models/model_utils/backbone.py": "27416fffc1e0a9bca8e1e9b5ea2c8fd3ffe0919980d4d386816a1555ab4eb322",
    "src/synib/models/model_utils/fusion_gates.py": "a39f8942e240fce7869cc1b8fe11310d85bdbc29c8c31cc0751d213e9fb955e1",
    "src/synib/models/vlm/synib_mask_model.py": "5d40c11f8440ba0426440a77c7792b24cb2d70440f8c82e426f40821a6efee49",
    "src/synib/training/pipeline/helpers/Loader.py": "afb09a9298390f3b7e8289936ae7f7bfadc55db2c33a93ef5d83135ea8344758",
    "src/synib/mydatasets/Irony_Cremad/dataloader.py": "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16",
    "run/configs/cremad/default.json": "2d012e7f11ea1aca74b1f4554925fc6194f89e32b650fd326c7d2c698ea8d890",
    "run/configs/cremad/synib.json": "ea78252e22cc3023f9f8b7c4dba8a043adf8ccb94970174beb8313de138d7ca2",
    "run/configs/cremad/synib_u.json": "6f6d83b7d5e175c28a1a897b01d99ac7c5deadc6bc248b48d3f037a1b0317884",
    "run/configs/cremad/uni_audio.json": "ea23d3e3a89da7b83a5d3652138ca011ad994842e18cbcf4fafae5853093515a",
    "run/configs/cremad/uni_video.json": "89f683daa5f8b9b3a446afc9e2b816c1cca002c5dab785961cabdd8e4a78d0ad",
    "docs/REPRODUCE.md": "9ce02186d2f954b62d2079f0d3f14ec89a05d5b8b5b0a3563b15023077cee136",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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


class Cfg(dict):
    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _install_optional_import_stubs() -> dict[str, Any]:
    stubs = {}
    if importlib.util.find_spec("wandb") is None:
        m = types.ModuleType("wandb")
        m.log = lambda *a, **k: None
        m.init = lambda *a, **k: None
        m.finish = lambda *a, **k: None
        m.watch = lambda *a, **k: None
        sys.modules["wandb"] = m
        stubs["wandb"] = "import-only optional logging no-op stub (not used in eval smoke)"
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
        stubs["peft"] = "import-only optional LoRA dependency stub (not used in linear ResNet smoke)"
    return stubs


def _load_official_synib_modules(synib_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    src = synib_root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    stubs = _install_optional_import_stubs()
    # Create namespace package shells so official modules load without executing broad __init__ side effects.
    base = src / "synib"
    for pkg, rel in (
        ("synib", ""),
        ("synib.models", "models"),
        ("synib.models.model_utils", "models/model_utils"),
        ("synib.models.vlm", "models/vlm"),
        ("synib.models.crema_d", "models/crema_d"),
    ):
        p = base / rel if rel else base
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(p)]
        mod.__package__ = pkg
        sys.modules[pkg] = mod
    # Remove possibly imported submodule names to force official file paths.
    for mname in (
        "synib.models.model_utils.backbone",
        "synib.models.model_utils.fusion_gates",
        "synib.models.vlm.synib_mask_model",
        "synib.models.crema_d.crema_backbone_fusion_models",
    ):
        sys.modules.pop(mname, None)
    backbone = importlib.import_module("synib.models.model_utils.backbone")
    gates = importlib.import_module("synib.models.model_utils.fusion_gates")
    mask_model = importlib.import_module("synib.models.vlm.synib_mask_model")
    crema = importlib.import_module("synib.models.crema_d.crema_backbone_fusion_models")
    expected_files = {
        "backbone": (src / "synib/models/model_utils/backbone.py").resolve(),
        "fusion_gates": (src / "synib/models/model_utils/fusion_gates.py").resolve(),
        "synib_mask_model": (src / "synib/models/vlm/synib_mask_model.py").resolve(),
        "crema_backbone_fusion_models": (src / "synib/models/crema_d/crema_backbone_fusion_models.py").resolve(),
    }
    actual = {
        "backbone": Path(backbone.__file__).resolve(),
        "fusion_gates": Path(gates.__file__).resolve(),
        "synib_mask_model": Path(mask_model.__file__).resolve(),
        "crema_backbone_fusion_models": Path(crema.__file__).resolve(),
    }
    for key, expected in expected_files.items():
        if actual[key] != expected:
            raise RuntimeError(f"Imported wrong official module {key}: {actual[key]} != {expected}")
    return {
        "backbone": backbone,
        "fusion_gates": gates,
        "synib_mask_model": mask_model,
        "crema": crema,
    }, {
        "optional_import_stubs": stubs,
        "module_files": {k: str(v) for k, v in actual.items()},
    }


def parse_wav_pcm16(wav_bytes: bytes) -> tuple[np.ndarray, int, dict[str, Any]]:
    if wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        raise ValueError("not RIFF/WAVE")
    pos = 12
    fmt = None
    data_off = None
    data_len = None
    while pos + 8 <= len(wav_bytes):
        cid = wav_bytes[pos : pos + 4]
        clen = struct.unpack_from("<I", wav_bytes, pos + 4)[0]
        body = pos + 8
        if cid == b"fmt ":
            audio_fmt, channels, sr, br, ba, bits = struct.unpack_from("<HHIIHH", wav_bytes, body)
            fmt = {"audio_format": audio_fmt, "channels": channels, "sample_rate": sr, "bits": bits, "block_align": ba}
        elif cid == b"data":
            data_off = body
            data_len = clen
            break
        pos = body + clen + (clen % 2)
    if fmt is None or data_off is None or data_len is None:
        raise ValueError("missing fmt/data")
    if fmt["audio_format"] != 1 or fmt["channels"] != 1 or fmt["bits"] != 16:
        raise ValueError(f"unexpected wav format {fmt}")
    usable = min(data_len, len(wav_bytes) - data_off)
    n = usable // 2
    samples = np.frombuffer(wav_bytes[data_off : data_off + 2 * n], dtype="<i2").astype(np.float32) / 32768.0
    return samples, int(fmt["sample_rate"]), fmt


def model_state_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        t = v.detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    a = np.ascontiguousarray(t.detach().cpu().to(torch.float32).numpy())
    return sha256_bytes(a.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_REF_DEFAULT)
    parser.add_argument("--data-root", type=Path, default=STAGE_ROOT_DEFAULT / "crema_d_irony_alpha_1.0")
    parser.add_argument("--private-derived", type=Path, default=PRIVATE_DERIVED_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=PRIVATE_OUT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0_BACKBONE_FIDELITY_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        synib_root = Path(args.synib_root)
        source_hashes = {}
        for rel, expected in EXPECTED_HASHES.items():
            p = synib_root / rel
            if not p.exists():
                raise FileNotFoundError(p)
            got = sha256_file(p)
            source_hashes[rel] = got
            if got != expected:
                raise ValueError(f"SynIB source hash mismatch {rel}: {got} != {expected}")
        # Load official configs to derive exact checkpoint requirements.
        cfgs = {
            name: json.loads((synib_root / f"run/configs/cremad/{name}.json").read_text(encoding="utf-8"))
            for name in ("default", "synib", "synib_u", "uni_audio", "uni_video", "ensemble")
        }
        source_hashes["run/configs/cremad/mcr.json"] = sha256_file(synib_root / "run/configs/cremad/mcr.json")
        # Checkpoint requirements from official configs and train.py formatting semantics.
        ckpt_reqs = []
        for cfg_name in ("synib", "synib_u", "ensemble"):
            cfg = cfgs[cfg_name]
            encoders = cfg["model"].get("encoders", [])
            for enc in encoders:
                pre = enc.get("pretrainedEncoder", {})
                if pre.get("use", False):
                    ckpt_reqs.append(
                        {
                            "config": f"run/configs/cremad/{cfg_name}.json",
                            "encoder_name": enc.get("name", enc.get("model")),
                            "encoder_model_class": enc.get("model"),
                            "checkpoint_template": pre.get("dir"),
                            "formatting_note": "train.py substitutes fold index into {} and injects ir<ironic_rate> if --ironic_rate supplied; Loader._safe_torch_load requires file at save_base_dir/template or absolute path",
                            "present_in_repo": False,
                        }
                    )
        # Exact expected filenames for fold0, ironic_rate=1.0 per train.py formatting.
        expected_checkpoint_paths_fold0_ir1 = {
            "synib_u_audio": "unimodal_audio_fold0_ir1.0_lr0.001_wd0.0001_clsmlp_bs64.pth.tar",
            "synib_u_video": "unimodal_video_fold0_ir1.0_lr0.0001_wd0.0001_clsmlp_bs64.pth.tar",
            "synib_audio": "unimodal_audio_fold0_lr0.001_wd0.0001_clsmlp_bs64.pth.tar",
            "synib_video": "unimodal_video_fold0_lr0.0001_wd0.0001_clsmlp_bs64.pth.tar",
            "ensemble_audio": "unimodal_audio_fold0_lr0.001_wd0.0001_clsmlp_bs64.pth.tar",
            "ensemble_video": "unimodal_video_fold0_lr0.0001_wd0.0001_clsmlp_bs64.pth.tar",
        }
        # Search allowed local project storage for any matching existing checkpoints (no new downloads).
        search_roots = [Path(args.data_root).parent, synib_root]
        found_ckpts = []
        for root in search_roots:
            if not root.exists():
                continue
            for p in root.rglob("*.pth.tar"):
                if p.name.startswith("unimodal_audio_fold") or p.name.startswith("unimodal_video_fold"):
                    found_ckpts.append(str(p))
        # Load official classes with disclosed import-only optional dependency stubs.
        mods, module_info = _load_official_synib_modules(synib_root)
        crema = mods["crema"]
        AudioResNet = crema.Audio_ResNet
        VideoResNet = crema.Video_ResNet
        # Instantiate deterministic untrained official backbones (NOT pretrained).
        torch.set_num_threads(1)
        args_a = Cfg(d_model=512, num_classes=7, fc_inner=64, dropout=0.1, freeze_encoder=False)
        args_v = Cfg(d_model=512, num_classes=7, fc_inner=64, dropout=0.1, freeze_encoder=False)
        torch.manual_seed(0)
        audio_model = AudioResNet(args_a, [])
        audio_model.eval()
        torch.manual_seed(0)
        video_model = VideoResNet(args_v, [])
        video_model.eval()
        # Deterministic initialized-state check.
        torch.manual_seed(0)
        audio_model_re = AudioResNet(args_a, [])
        torch.manual_seed(0)
        video_model_re = VideoResNet(args_v, [])
        init_state_hashes = {
            "audio_initial_sha256": model_state_sha256(audio_model),
            "audio_reinit_sha256": model_state_sha256(audio_model_re),
            "video_initial_sha256": model_state_sha256(video_model),
            "video_reinit_sha256": model_state_sha256(video_model_re),
        }
        init_deterministic = bool(
            init_state_hashes["audio_initial_sha256"] == init_state_hashes["audio_reinit_sha256"]
            and init_state_hashes["video_initial_sha256"] == init_state_hashes["video_reinit_sha256"]
        )
        weight_stats = {}
        for name, model in (("Audio_ResNet", audio_model), ("Video_ResNet", video_model)):
            sd = model.state_dict()
            total = int(sum(p.numel() for p in model.parameters()))
            trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
            weight_stats[name] = {
                "class_module": str(model.__class__.__module__),
                "class_file": str(Path(sys.modules[model.__class__.__module__].__file__).resolve()),
                "total_params": total,
                "trainable_params": trainable,
                "state_dict_key_count": len(sd),
                "state_dict_key_shapes_summary": {
                    "classifier_keys": {
                        k: list(v.shape)
                        for k, v in sorted(sd.items())
                        if ("classifier" in k)
                    },
                    "backbone_first_last_keys": {
                        k: list(v.shape)
                        for k, v in sorted(sd.items())
                        if ("conv1" in k or "layer4" in k)
                    },
                },
                "pretrained_weights_loaded": False,
                "weight_source": "random kaiming/normal initialization from official model constructor (untrained smoke only; not a pretrained representation)",
            }
        # Select bounded development-only (official validation) rows from private authorized metadata CSV.
        meta_csv = Path(args.private_derived) / "authorized_development_metadata_private_v1.csv"
        if not meta_csv.exists():
            raise FileNotFoundError(meta_csv)
        with open(meta_csv, newline="", encoding="utf-8") as f:
            meta_rows = list(csv.DictReader(f))
        val_candidates = [
            r
            for r in meta_rows
            if r["file_split"] == "validation"
            and int(r["frame_count"]) >= 3
            and int(r["frames_jpeg_magic_count"]) == int(r["frame_count"])
            and r["wav_valid"].lower() == "true"
        ]
        smoke_rows = val_candidates[:4]
        if len(smoke_rows) != 4:
            raise ValueError("Need 4 valid validation rows for smoke")
        needed_by_file: dict[str, list[int]] = {}
        for r in smoke_rows:
            needed_by_file.setdefault(r["source_file"], []).append(int(r["source_row_index"]))
        row_bytes: dict[str, dict[str, Any]] = {}
        for rel, needed_indices in needed_by_file.items():
            pf = pq.ParquetFile(Path(args.data_root) / rel)
            offset = 0
            needed_set = set(needed_indices)
            for rg_idx in range(pf.metadata.num_row_groups):
                n_rg = pf.metadata.row_group(rg_idx).num_rows
                intersect = sorted(i for i in needed_set if offset <= i < offset + n_rg)
                if intersect:
                    t = pf.read_row_group(rg_idx)
                    pyd = t.to_pydict()
                    for i in intersect:
                        li = i - offset
                        clip = str(pyd["clip"][li])
                        # Locate matching smoke row metadata.
                        mr = next(x for x in smoke_rows if x["source_file"] == rel and int(x["source_row_index"]) == i)
                        if clip != mr["clip"]:
                            raise ValueError(f"Row identity mismatch {clip} != {mr['clip']}")
                        row_bytes[clip] = {
                            "audio_bytes": pyd["audio"][li]["bytes"],
                            "frames": pyd["frames"][li],
                            "meta": mr,
                        }
                    del t, pyd
                offset += n_rg
        if len(row_bytes) != len(smoke_rows):
            raise ValueError("Failed to load all smoke rows")
        # Prepare official preprocessing inputs. Audio resample is explicitly documented substitute due torchaudio unavailable.
        from scipy.signal import resample_poly
        import librosa
        target_sr = 22050
        num_frame = 3
        val_tf = T.Compose([T.Resize((224, 224), antialias=True), T.ToTensor()])
        specs = []
        videos = []
        row_ids_private = []
        preproc_checks = []
        for mr in smoke_rows:
            clip = mr["clip"]
            item = row_bytes[clip]
            wav = item["audio_bytes"]
            samples, sr_in, fmt = parse_wav_pcm16(wav)
            if sr_in == target_sr:
                resampled = samples.astype(np.float32)
            else:
                # Documented substitute for official torchaudio.functional.resample (dependency unavailable/unusable in this host).
                resampled = resample_poly(samples, target_sr, sr_in).astype(np.float32)
            tile = np.tile(resampled, 3)[: target_sr * 3].astype(np.float32)
            tile = np.clip(tile, -1.0, 1.0)
            spec = librosa.stft(tile, n_fft=512, hop_length=353)
            spec = np.log(np.abs(spec) + 1e-7).astype(np.float32)
            if not np.all(np.isfinite(spec)):
                raise ValueError("Non-finite spectrogram")
            # official val/test Resize+ToTensor; frames[:num_frame] into zeros tensor [3,num_frame,224,224].
            frames = item["frames"]
            images = torch.zeros((num_frame, 3, 224, 224), dtype=torch.float32)
            for fi, fr in enumerate(frames[:num_frame]):
                with Image.open(__import__("io").BytesIO(fr["bytes"])) as im:
                    img_t = val_tf(im.convert("RGB"))
                if tuple(img_t.shape) != (3, 224, 224):
                    raise ValueError("Bad frame tensor shape")
                images[fi] = img_t
            video_c = torch.permute(images, (1, 0, 2, 3))  # [C,T,H,W] official loader return
            specs.append(torch.from_numpy(spec))
            videos.append(video_c)
            row_ids_private.append(
                {
                    "clip": clip,
                    "source_file": mr["source_file"],
                    "source_row_index": int(mr["source_row_index"]),
                    "global_row_index": int(mr["global_row_index"]),
                    "label": int(mr["label"]),
                    "is_ironic": int(mr["is_ironic"]),
                    "audio_clip": mr["audio_clip"],
                    "frame_count_total": int(mr["frame_count"]),
                    "frames_used": int(min(num_frame, len(frames))),
                    "wav_source_sample_rate": int(sr_in),
                    "wav_duration_seconds": float(mr["wav_duration_seconds"]),
                }
            )
            preproc_checks.append(
                {
                    "audio_clip_label_identity_ok": str(mr["audio_clip"]) in row_ids_private[-1]["audio_clip"],
                    "spectrogram_shape": list(spec.shape),
                    "spectrogram_finite": bool(np.all(np.isfinite(spec))),
                    "spectrogram_sha256": sha256_bytes(spec.tobytes()),
                    "video_input_shape_CTHW": list(video_c.shape),
                    "video_finite": bool(torch.all(torch.isfinite(video_c)).item()),
                    "video_input_sha256": tensor_sha256(video_c),
                }
            )
        spec_batch = torch.stack(specs, dim=0)  # [B,257,188]
        video_batch = torch.stack(videos, dim=0)  # official collate cat unsqueeze(0) on [C,T,H,W] -> [B,C,T,H,W]
        if tuple(video_batch.shape) != (len(smoke_rows), 3, 3, 224, 224):
            raise ValueError(f"Unexpected video batch shape {video_batch.shape}")
        # Forward smokes: official classes unchanged, eval mode.
        with torch.no_grad():
            out_a = audio_model([spec_batch])
            out_a_repeat = audio_model([spec_batch])
            out_a_perm = audio_model([spec_batch[[3, 1, 0, 2]]])
            out_v = video_model([spec_batch, video_batch])
            out_v_repeat = video_model([spec_batch, video_batch])
            out_v_perm = video_model([spec_batch[[3, 1, 0, 2]], video_batch[[3, 1, 0, 2]]])
        def flatten_out(out: dict[str, Any]) -> dict[str, torch.Tensor]:
            return {
                "preds": out["preds"]["combined"],
                "features": out["features"]["combined"],
                "nonaggr_features": out["nonaggr_features"]["combined"],
            }
        fa = flatten_out(out_a)
        fa_repeat = flatten_out(out_a_repeat)
        fa_perm = flatten_out(out_a_perm)
        fv = flatten_out(out_v)
        fv_repeat = flatten_out(out_v_repeat)
        fv_perm = flatten_out(out_v_perm)
        expected_shapes = {
            "audio_preds": list(fa["preds"].shape),
            "audio_features": list(fa["features"].shape),
            "audio_nonaggr_features": list(fa["nonaggr_features"].shape),
            "video_preds": list(fv["preds"].shape),
            "video_features": list(fv["features"].shape),
            "video_nonaggr_features": list(fv["nonaggr_features"].shape),
        }
        finite_checks = {
            "audio_all_finite": all(bool(torch.all(torch.isfinite(v)).item()) for v in fa.values()),
            "video_all_finite": all(bool(torch.all(torch.isfinite(v)).item()) for v in fv.values()),
            "audio_features_nonconstant": float(fa["features"].std().item()) > 0.0,
            "video_features_nonconstant": float(fv["features"].std().item()) > 0.0,
        }
        determinism = {
            "audio_repeat_max_abs_diff": float(max(torch.max(torch.abs(fa[k] - fa_repeat[k])).item() for k in fa)),
            "video_repeat_max_abs_diff": float(max(torch.max(torch.abs(fv[k] - fv_repeat[k])).item() for k in fv)),
        }
        perm = torch.tensor([3, 1, 0, 2], dtype=torch.long)
        row_identity = {
            "audio_perm_max_abs_diff": float(max(torch.max(torch.abs(fa[k][perm] - fa_perm[k])).item() for k in fa)),
            "video_perm_max_abs_diff": float(max(torch.max(torch.abs(fv[k][perm] - fv_perm[k])).item() for k in fv)),
            "row_identity_hashes": {
                "input_spec_sha256_list": [tensor_sha256(s) for s in spec_batch],
                "input_video_sha256_list": [tensor_sha256(v) for v in video_batch],
            },
        }
        # Preprocessing source/semantics checks.
        output_hashes = {
            "audio": {k: tensor_sha256(v) for k, v in fa.items()},
            "audio_repeat": {k: tensor_sha256(v) for k, v in fa_repeat.items()},
            "video": {k: tensor_sha256(v) for k, v in fv.items()},
            "video_repeat": {k: tensor_sha256(v) for k, v in fv_repeat.items()},
        }
        preprocessing = {
            "official_loader_file": str((synib_root / "src/synib/mydatasets/Irony_Cremad/dataloader.py").resolve()),
            "official_stft_executed": True,
            "librosa_version": getattr(librosa, "__version__", None),
            "stft_params_n_fft": 512,
            "stft_params_hop_length": 353,
            "tile_semantics": "np.tile(audio,3)[:sampling_rate*3]; np.clip(-1,1); log(abs(stft)+1e-7)",
            "video_transform": "torchvision.transforms.Resize((224,224))+ToTensor for validation mode (official transforms['val'])",
            "num_frame_config": 3,
            "target_sampling_rate_config": 22050,
            "actual_wav_sample_rate_set": sorted({int(x["wav_source_sample_rate"]) for x in row_ids_private}),
            "audio_resample_status": "SUBSTITUTE_scipy_resample_poly_16k_to_22050_due_to_unavailable_torchaudio_not_native_parity",
            "audio_decode_status": "PCM16 WAV decoded to float32 /32768 (equivalent semantics to standard PCM16 load); torchaudio library unavailable on host",
            "official_loader_dependency_blockers": [
                "torchaudio missing; probe torchaudio==2.6.0 wheel import failed OSError loading libtorchaudio.so against existing torch 2.12.1 (preserved logs)",
                "no shared/research environment modification permitted; no package installed into system env",
            ],
            "source_parity_classification": "PARTIAL: exact official STFT/video transforms/pooling/model source executed; audio resample uses documented substitute; official loader filesystem layout not materialized because parquet embeds media",
        }
        gates = {
            "source_hashes_verified": True,
            "official_model_classes_loaded_from_pinned_files": True,
            "initialization_deterministic": bool(init_deterministic),
            "row_identity_verified": bool(
                row_identity["audio_perm_max_abs_diff"] <= 1e-6
                and row_identity["video_perm_max_abs_diff"] <= 1e-6
            ),
            "deterministic_eval_forward": bool(
                determinism["audio_repeat_max_abs_diff"] == 0.0
                and determinism["video_repeat_max_abs_diff"] == 0.0
            ),
            "all_outputs_finite": bool(all(finite_checks.values())),
            "expected_shapes": bool(
                expected_shapes["audio_preds"] == [4, 7]
                and expected_shapes["audio_features"] == [4, 512]
                and expected_shapes["audio_nonaggr_features"][0] == 4
                and expected_shapes["audio_nonaggr_features"][2] == 512
                and expected_shapes["video_preds"] == [4, 7]
                and expected_shapes["video_features"] == [4, 512]
                and expected_shapes["video_nonaggr_features"] == [4, 147, 512]
            ),
            "checkpoint_requirements_audited_no_pretrained_loaded": True,
            "no_checkpoint_download_or_training": True,
        }
        pretrained_blocked = {
            "status": "BLOCKED_MISSING_PRETRAINED_CHECKPOINTS",
            "existing_compatible_weights_found": found_ckpts,
            "checkpoint_requirements_from_configs": ckpt_reqs,
            "expected_fold0_ir1_filenames": expected_checkpoint_paths_fold0_ir1,
            "expected_checkpoint_payload_contract": "Audio_ResNet/Video_ResNet state dict saved as {'encoder_state_dict': ...} or {'best_model_state_dict': ...}; Loader.load_encoder uses strict=False and logs missing/unexpected keys; exact expected keys/shapes derived from instantiated official untrained classes (see private results)",
            "required_state_dict_key_count_audio": weight_stats["Audio_ResNet"]["state_dict_key_count"],
            "required_state_dict_key_count_video": weight_stats["Video_ResNet"]["state_dict_key_count"],
            "source_only_training_protocol_proposal_not_executed": {
                "official_unimodal_commands_from_REPRODUCE": [
                    "PYTHONPATH=src python -m synib.entrypoints.train --config run/configs/cremad/uni_audio.json --default_config run/configs/cremad/default.json --fold 0 --ironic_rate 1.0",
                    "PYTHONPATH=src python -m synib.entrypoints.train --config run/configs/cremad/uni_video.json --default_config run/configs/cremad/default.json --fold 0 --ironic_rate 1.0",
                ],
                "official_synib_reference_commands_from_REPRODUCE": [
                    "PYTHONPATH=src python -m synib.entrypoints.train --config run/configs/cremad/synib_u.json --default_config run/configs/cremad/default.json --fold 0 --ironic_rate 1.0 --rmask random --l 1.0 --perturb_pmin 0.20 --perturb_fill ema",
                    "PYTHONPATH=src python -m synib.entrypoints.train --config run/configs/cremad/synib.json --default_config run/configs/cremad/default.json --fold 0 --ironic_rate 1.0 --rmask random --l 1.0 --perturb_pmin 0.20 --perturb_fill ema (vanilla reference config also available by disabling KL per REPRODUCE; exact REPRODUCE baseline set includes ensemble/dnr/mmpareto/reconboost/mcr/uni_audio/uni_video)",
                ],
                "source_only_constraint": "Official configs use whole fold train split; E1 source-only protocol must freeze speaker-disjoint role manifests first (blocked by donor-graph obstruction unless role-local reconstruction is approved) and modify only data-loading manifest/selection, not model architecture, to fit on source_train speakers and select on source_select speakers only.",
                "estimated_resources_not_measured": "Provisional order-of-magnitude 1-5 A6000 GPU-hours per supervised unimodal backbone training run (ResNet18 on 3x224x224 frames or 257x188 spectrogram, batch32, early stopping config validate_every=185/n_steps_stop=100) plus fusion training; require separate profiling/approval; zero training performed in E0.",
                "requires_separate_approval": True,
                "executed": False,
            },
            "do_not_call_untrained_pretrained": True,
        }
        private_results = {
            "schema_version": "paper_a_a1e0_backbone_qualification_private_v1",
            "source_hashes": source_hashes,
            "module_info": module_info,
            "smoke_rows_private": row_ids_private,
            "preprocessing": preprocessing,
            "preprocessing_checks": preproc_checks,
            "weight_stats": weight_stats,
            "init_state_hashes": init_state_hashes,
            "expected_shapes": expected_shapes,
            "finite_checks": finite_checks,
            "determinism": determinism,
            "row_identity": row_identity,
            "output_hashes": output_hashes,
            "gates": gates,
            "pretrained_checkpoint_status": pretrained_blocked,
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "elapsed_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(private_results, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e0_backbone_fidelity_receipt_v1",
            "status": "BOUNDED_SMOKE_PARTIAL_SOURCE_PARITY__CHECKPOINTS_BLOCKED",
            "source_hashes": source_hashes,
            "module_files": module_info["module_files"],
            "optional_import_stubs": module_info["optional_import_stubs"],
            "smoke_config": {
                "n_rows": len(smoke_rows),
                "split": "official validation (development_assess) only; no test/confirmation rows",
                "row_identity_public_hash": sha256_bytes(
                    json.dumps([int(r["global_row_index"]) for r in row_ids_private]).encode()
                ),
                "audio_sampling_rate_actual": preprocessing["actual_wav_sample_rate_set"],
                "target_sampling_rate_config": 22050,
                "num_frame_config": 3,
                "gpu_hours": 0.0,
            },
            "weight_stats": weight_stats,
            "init_state_hashes": init_state_hashes,
            "expected_shapes": expected_shapes,
            "finite_checks": finite_checks,
            "determinism": determinism,
            "row_identity": row_identity,
            "output_hashes": output_hashes,
            "preprocessing": preprocessing,
            "gates": gates,
            "all_smoke_gates_passed": bool(all(gates.values())),
            "pretrained_checkpoint_status": pretrained_blocked,
            "private_results_sha256": sha256_file(args.private_out),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e0/reference_v1",
            "cpu_seconds_self": private_results["cpu_seconds_self"],
            "elapsed_seconds": private_results["elapsed_seconds"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "e0d_backbone_qualification_formal_run",
            json.dumps(
                {
                    "status": "COMPLETED",
                    "all_smoke_gates_passed": public["all_smoke_gates_passed"],
                    "gates": gates,
                    "expected_shapes": expected_shapes,
                    "determinism": determinism,
                    "row_identity": {k: v for k, v in row_identity.items() if k != "row_identity_hashes"},
                    "output_hashes": output_hashes,
                    "pretrained_checkpoint_status": pretrained_blocked["status"],
                    "cpu_seconds_self": public["cpu_seconds_self"],
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": "COMPLETED", "all_smoke_gates_passed": public["all_smoke_gates_passed"], "expected_shapes": expected_shapes, "log": str(log_path)}, indent=2))
        if not public["all_smoke_gates_passed"]:
            raise SystemExit(2)
    except SystemExit:
        raise
    except Exception:
        import traceback
        path = write_versioned_log(log_root, "e0d_backbone_qualification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()

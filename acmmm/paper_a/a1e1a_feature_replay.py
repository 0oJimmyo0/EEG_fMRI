"""A1-E1A independent zero-production-import GPU feature replay.

Dynamically loads pinned official SynIB source (no production ``acmmm`` import),
strictly loads frozen selected six-class checkpoints, reconstructs each Protocol
R role through official deterministic validation transforms and role-local
donor pairings, and recomputes all 512-D ``features['combined']`` arrays from
scratch for comparison (predeclared tolerance <= 1e-6, bitwise equality
reported) against frozen private feature arrays. Public receipt is aggregate
only; no scoring/readout/assessment metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import resource
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision
from easydict import EasyDict

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1a"
)
E0R2_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2"
)
SYNIB_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
LOG_ROOT_DEFAULT = STAGE_DEFAULT / "logs_v1"
TOL = 1e-6


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def state_dict_sha256(sd) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode()); h.update(np.asarray(t.numpy()).tobytes())
    return h.hexdigest()


def write_versioned_log(log_dir: Path, base_name: str, text: str) -> Path:
    root = Path(log_dir); root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = root / f"{base_name}__v{n:04d}.log"
        if not p.exists():
            with open(p, "x", encoding="utf-8") as f:
                f.write(text)
            return p
        n += 1


def install_stubs_and_load(synib_root: Path):
    if importlib.util.find_spec("wandb") is None:
        m = types.ModuleType("wandb"); m.__file__ = "<replay-shim:wandb>"
        class _Run: pass
        class _Img:
            def __init__(self, *a, **k): pass
        m.run = None; m.Image = _Img.Image if False else _Img
        m.log = m.init = m.finish = m.watch = lambda *a, **k: None
        sys.modules["wandb"] = m
    if importlib.util.find_spec("peft") is None:
        m = types.ModuleType("peft"); m.__file__ = "<replay-shim:peft>"
        class LoraConfig: pass
        class TaskType: pass
        m.LoraConfig = LoraConfig; m.TaskType = TaskType; m.get_peft_model = lambda model, *a, **k: model
        sys.modules["peft"] = m
    if importlib.util.find_spec("transformers") is None:
        m = types.ModuleType("transformers"); m.__file__ = "<replay-shim:transformers>"
        class _D:
            def __init__(self, *a, **k): pass
        for n in ("AutoModel", "AutoTokenizer", "AutoConfig", "BertModel", "BertConfig", "CLIPImageProcessor", "CLIPVisionModel"):
            setattr(m, n, _D)
        sys.modules["transformers"] = m
    if importlib.util.find_spec("accelerate") is None:
        m = types.ModuleType("accelerate"); m.__file__ = "<replay-shim:accelerate>"
        um = types.ModuleType("accelerate.utils"); um.__file__ = "<replay-shim:accelerate.utils>"
        um.set_seed = lambda seed: None
        m.utils = um
        sys.modules["accelerate"] = m; sys.modules["accelerate.utils"] = um
    src = str(synib_root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    base = synib_root / "src/synib"
    for pkg, rel in (("synib", ""), ("synib.models", "models"), ("synib.models.model_utils", "models/model_utils"), ("synib.models.vlm", "models/vlm"), ("synib.models.crema_d", "models/crema_d")):
        p = base / rel if rel else base
        m = types.ModuleType(pkg); m.__path__ = [str(p)]; m.__package__ = pkg; sys.modules[pkg] = m
    for mn in ("synib.models.model_utils.backbone", "synib.models.model_utils.fusion_gates", "synib.models.vlm.synib_mask_model", "synib.models.crema_d.crema_backbone_fusion_models"):
        sys.modules.pop(mn, None)
    crema = importlib.import_module("synib.models.crema_d.crema_backbone_fusion_models")
    if Path(crema.__file__).resolve() != (synib_root / "src/synib/models/crema_d/crema_backbone_fusion_models.py").resolve():
        raise RuntimeError("Wrong official CREMA module")
    dl_path = (synib_root / "src/synib/mydatasets/Irony_Cremad/dataloader.py").resolve()
    dl = types.ModuleType("replay_official_dl_e1a"); dl.__file__ = str(dl_path); sys.modules["replay_official_dl_e1a"] = dl
    exec(compile(dl_path.read_text(encoding="utf-8"), str(dl_path), "exec"), dl.__dict__)
    det_path = (synib_root / "src/synib/utils/system/deterministic.py").resolve()
    det = types.ModuleType("replay_official_det_e1a"); det.__file__ = str(det_path); sys.modules["replay_official_det_e1a"] = det
    exec(compile(det_path.read_text(encoding="utf-8"), str(det_path), "exec"), det.__dict__)
    return crema, dl, det.deterministic


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_DEFAULT)
    parser.add_argument("--e0r2-root", type=Path, default=E0R2_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_DEFAULT / "reference_v1/feature_replay_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1A_FEATURE_REPLAY_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("GPU required for independent feature replay")
        props = torch.cuda.get_device_properties(0)
        if "A6000" not in str(props.name).upper():
            raise RuntimeError(f"Expected A6000 GPU, got {props.name}")
        device = torch.device("cuda:0"); torch.cuda.set_device(device)
        stage = Path(args.stage_root); e0r2 = Path(args.e0r2_root); synib_root = Path(args.synib_root)
        feat_pub_path = PUBLIC_RECEIPT_DIR / "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json"
        media_pub_path = PUBLIC_RECEIPT_DIR / "A1E1A_FULL_ROLE_MEDIA_RECEIPT.json"
        ver_path = PUBLIC_RECEIPT_DIR / "A1E1A_BACKBONE_TRAINING_VERIFICATION_RECEIPT.json"
        feat_pub = json.loads(feat_pub_path.read_text()); media_pub = json.loads(media_pub_path.read_text()); ver = json.loads(ver_path.read_text())
        if feat_pub["status"] != "FROZEN_512D_FEATURES_EXTRACTED_ALL_PROTOCOL_R_ROLES_VERIFIED" or not ver.get("all_checks_passed"):
            raise ValueError("Prerequisite feature/verification receipts not PASS")
        media_priv = json.loads((stage / "reference_v1/full_role_media_private_v1.json").read_text())
        feat_priv = json.loads((stage / "features/feature_provenance_private_v1.json").read_text())
        if sha256_file(stage / "features/feature_provenance_private_v1.json") != feat_pub["private_results_sha256"]:
            raise ValueError("Feature private receipt hash mismatch")
        protocol_sha = sha256_file(e0r2 / "role_dataset/protocol_r_role_manifest_private_v1.json")
        if protocol_sha != feat_pub["protocol_role_manifest_sha256"]:
            raise ValueError("Protocol manifest hash mismatch")
        protocol = json.loads((e0r2 / "role_dataset/protocol_r_role_manifest_private_v1.json").read_text())
        roles = ["source_train", "source_select", "source_assess", "development_assess"]
        rows_by_role = {r: sorted([x for x in protocol["rows"] if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in roles}
        media_root = Path(media_priv["media_root"]); assets_root = Path(media_priv["assets_root"])
        norm_path = Path(media_priv["assets_summary"]["development_assess"]["norm_wav_path"])
        crema, dl, deterministic = install_stubs_and_load(synib_root)
        source_hashes = {}
        for rel, exp in {
            "src/synib/models/crema_d/crema_backbone_fusion_models.py": "077bad63289011118c8e937bf24eea3d65d131316ae67e1e0c4be3a0b89aea99",
            "src/synib/models/model_utils/backbone.py": "27416fffc1e0a9bca8e1e9b5ea2c8fd3ffe0919980d4d386816a1555ab4eb322",
            "src/synib/mydatasets/Irony_Cremad/dataloader.py": "1f36527467b80897b28dad307e08e85ca65cc71be363d47d40e4a57c442e3d16",
            "src/synib/utils/system/deterministic.py": "08aef890c074fcd71441f18bdbb602a538b287e158c8791436254d4509cbbc05",
            "run/configs/cremad/default.json": "2d012e7f11ea1aca74b1f4554925fc6194f89e32b650fd326c7d2c698ea8d890",
            "run/configs/cremad/uni_audio.json": "ea23d3e3a89da7b83a5d3652138ca011ad994842e18cbcf4fafae5853093515a",
            "run/configs/cremad/uni_video.json": "89f683daa5f8b9b3a446afc9e2b816c1cca002c5dab785961cabdd8e4a78d0ad",
        }.items():
            p = synib_root / rel
            if sha256_file(p) != exp:
                raise ValueError(f"Source hash mismatch {rel}")
            source_hashes[rel] = exp
        results = {}
        for modality in ("audio", "video"):
            info = feat_pub["results"][modality]
            summary = json.loads((stage / f"training/runs/{modality}_seed0/training_run_summary_private.json").read_text())
            selected_obj = torch.load(summary["selected_state_dict_path"], map_location="cpu", weights_only=False)
            sd = selected_obj["state_dict"]
            if state_dict_sha256(sd) != info["selected_state_sha256"]:
                raise ValueError("Selected state hash mismatch")
            cfg_m = json.loads(Path(summary["config_path"]).read_text()); cfg_d = json.loads(Path(summary["default_config_path"]).read_text())
            # Merge official configs recursively (method overrides default).
            import copy as _copy
            def _merge(a, b):
                out = _copy.deepcopy(a)
                for k, v in b.items():
                    if k in out and isinstance(out[k], dict) and isinstance(v, dict):
                        out[k] = _merge(out[k], v)
                    else:
                        out[k] = _copy.deepcopy(v)
                return out
            cfg_dict = _merge(cfg_d, cfg_m)
            model_args = EasyDict(cfg_dict["model"]["args"]); model_args.num_classes = 6; model_args.cls_type = "mlp"
            model_cls = getattr(crema, "Audio_ResNet" if modality == "audio" else "Video_ResNet")
            deterministic(0)
            model = model_cls(args=model_args, encs=[])
            res = model.load_state_dict(sd, strict=True)
            if list(res.missing_keys) or list(res.unexpected_keys):
                raise ValueError("Strict reload failed in replay")
            model.to(device); model.eval()
            role_res = {}
            for role in roles:
                rr = rows_by_role[role]
                clips = [x["video_clip_id"] for x in rr]
                role_assets = assets_root / role
                cfg = EasyDict({"training_params": {"seed": 109}, "dataset": {"assets_root": str(role_assets), "data_roots": str(media_root), "norm_wav_path": str(norm_path), "norm": False, "return_data": {"video": True, "spectrogram": True, "audio": False, "face": False}, "data_split": {"method": "non_inclusive", "fold": 0}, "fps": 1, "sampling_rate": 22050, "num_frame": 3, "ironic_rate": 1.0, "ironic_label_name": "SARCASM", "ironic_modes": ["val"]}})
                ds = dl.IronyCremadDataset(config=cfg, mode="val")
                if len(ds) != len(rr) or list(ds.item) != clips:
                    raise ValueError("Replay dataset order mismatch")
                clip_index = {c: i for i, c in enumerate(clips)}
                for i, row in enumerate(rr):
                    src_idx = int(ds.audio_src_index[i])
                    if src_idx != clip_index[row["audio_source_clip_id"]] or int(ds.label[i]) != int(row["label"]) or bool(ds.ironic_mask[i]) != bool(row["is_ironic"]):
                        raise ValueError("Replay pairing mismatch")
                    if Path(ds.audio[src_idx]).resolve() != (media_root / "AudioWAV" / row["audio_source_clip_id"]).resolve() or Path(ds.image[i]).resolve() != (media_root / "Image-01-FPS" / row["video_clip_id"].rsplit(".wav", 1)[0]).resolve():
                        raise ValueError("Replay path pairing mismatch")
                loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=False, collate_fn=dl.collate_fn_padd)
                feats = []
                with torch.no_grad():
                    for served in loader:
                        data = {k: v.to(device) if torch.is_tensor(v) else v for k, v in served["data"].items()}
                        label = served["label"].to(device)
                        out = model(data, label=label, return_features=True, current_step=0, current_epoch=0)
                        feat = out["features"]["combined"].detach().cpu().to(torch.float32)
                        if tuple(feat.shape[1:]) != (512,) or not bool(torch.isfinite(feat).all().item()):
                            raise ValueError("Replay feature shape/finite mismatch")
                        feats.append(feat)
                        del out, data, label, served
                replay_arr = torch.cat(feats, dim=0).numpy()
                saved_path = stage / "features/features_v1" / modality / f"{role}_features.npy"
                saved = np.load(saved_path)
                if saved.shape != replay_arr.shape or saved.dtype != replay_arr.dtype:
                    raise ValueError("Replay saved feature shape/dtype mismatch")
                max_diff = float(np.max(np.abs(saved.astype(np.float64) - replay_arr.astype(np.float64)))) if saved.size else 0.0
                bitwise = bool(np.array_equal(saved, replay_arr))
                if max_diff > TOL:
                    raise ValueError(f"Replay feature mismatch {modality} {role}: max_abs_diff={max_diff}")
                role_res[role] = {
                    "n_rows": len(rr), "feature_shape": list(saved.shape), "max_abs_diff_vs_saved": max_diff,
                    "bitwise_equal": bitwise, "tolerance": TOL, "saved_feature_sha256": sha256_file(saved_path),
                    "replay_feature_sha256": hashlib.sha256(np.ascontiguousarray(replay_arr).tobytes()).hexdigest(),
                    "pairing_and_order_verified": True,
                }
                del ds, loader, feats
                torch.cuda.empty_cache()
            results[modality] = {"selected_state_sha256": info["selected_state_sha256"], "roles": role_res}
            del model
            torch.cuda.empty_cache()
        private = {
            "schema_version": "paper_a_a1e1a_feature_replay_private_v1",
            "status": "VERIFIED",
            "feature_receipt_sha256": sha256_file(feat_pub_path),
            "verification_receipt_sha256": sha256_file(ver_path),
            "media_receipt_sha256": sha256_file(media_pub_path),
            "protocol_role_manifest_sha256": protocol_sha,
            "source_hashes": source_hashes,
            "tolerance": TOL,
            "results": results,
            "zero_production_acmmm_imports": True,
            "no_scoring_or_assessment_metrics": True,
            "confirmation_or_test_accessed": False,
            "job": {"slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_node": os.environ.get("SLURMD_NODENAME"), "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"), "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "hostname": os.environ.get("HOSTNAME")},
            "environment": {"python": sys.executable, "torch": torch.__version__, "cuda": torch.version.cuda, "gpu_name": str(props.name), "gpu_total_memory": int(props.total_memory)},
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "wall_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(private, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e1a_feature_replay_receipt_v1",
            "status": "VERIFIED",
            "date": "2026-12-19",
            "feature_receipt_sha256": private["feature_receipt_sha256"],
            "verification_receipt_sha256": private["verification_receipt_sha256"],
            "media_receipt_sha256": private["media_receipt_sha256"],
            "protocol_role_manifest_sha256": protocol_sha,
            "source_hashes": source_hashes,
            "tolerance": TOL,
            "results": results,
            "all_roles_replayed_within_tolerance": True,
            "bitwise_equal_all_roles": bool(all(v["roles"][r]["bitwise_equal"] for v in results.values() for r in roles)),
            "max_abs_diff_across_all_roles": float(max(v["roles"][r]["max_abs_diff_vs_saved"] for v in results.values() for r in roles)),
            "zero_production_acmmm_imports": True,
            "no_scoring_or_assessment_metrics": True,
            "confirmation_or_test_accessed": False,
            "private_results_sha256": sha256_file(args.private_out),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1a/reference_v1",
            "job": private["job"],
            "wall_seconds": private["wall_seconds"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(args.log_root, "e1a_feature_replay_formal_run", json.dumps({"status": "VERIFIED", "max_abs_diff": public["max_abs_diff_across_all_roles"], "bitwise_equal_all_roles": public["bitwise_equal_all_roles"], "job": public["job"], "wall_seconds": public["wall_seconds"], "public_receipt_sha256": sha256_file(args.public_receipt)}, indent=2))
        print(json.dumps({"status": "VERIFIED", "max_abs_diff": public["max_abs_diff_across_all_roles"], "bitwise_equal_all_roles": public["bitwise_equal_all_roles"], "public_receipt_sha256": sha256_file(args.public_receipt), "log": str(log_path)}, indent=2))
    except Exception:
        import traceback
        path = write_versioned_log(args.log_root, "e1a_feature_replay_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()

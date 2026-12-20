"""A1-E1A frozen official 512-D feature extraction for all authorized Protocol R roles.

Runs only after full audio/video backbone technical verification and full role
media materialization. Loads strictly verified selected six-class checkpoints,
uses official model forward ``features["combined"]`` (512-D, classifier input
verified via pre-hook, predictions never stored/scored), official deterministic
val transforms and official role-local Protocol R reconstructed audiovisual
pairings. Extracts every role twice, requires bitwise-identical repeated output,
saves private feature arrays/provenance externally and emits aggregate-only
public receipt. No seven-class readout fitting, assessment metrics, calibration,
real-data PID/LSMI, or confirmation access.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from easydict import EasyDict

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1a"
)
E0R2_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2"
)
SYNIB_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--e0r2-root", type=Path, default=E0R2_ROOT_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--features-dir", type=Path, default=STAGE_ROOT_DEFAULT / "features/features_v1")
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "features/feature_provenance_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    try:
        from acmmm.paper_a import a1e1a_train_launcher as launcher
        from acmmm.paper_a import a1e1a_pre_training_freeze as freeze
        if not torch.cuda.is_available():
            raise RuntimeError("Feature extraction requires allocated A6000 GPU")
        props = torch.cuda.get_device_properties(0)
        gpu_name = str(props.name)
        if "A6000" not in gpu_name.upper():
            raise RuntimeError(f"Expected A6000 GPU, got {gpu_name}")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        stage = Path(args.stage_root)
        e0r2 = Path(args.e0r2_root)
        synib_root = Path(args.synib_root)
        # Require technical verification and full role media receipts.
        ver_path = PUBLIC_RECEIPT_DIR / "A1E1A_BACKBONE_TRAINING_VERIFICATION_RECEIPT.json"
        media_pub_path = PUBLIC_RECEIPT_DIR / "A1E1A_FULL_ROLE_MEDIA_RECEIPT.json"
        if not ver_path.is_file() or not json.loads(ver_path.read_text()).get("all_checks_passed"):
            raise ValueError("Full backbone training verification must pass before extraction")
        if not media_pub_path.is_file() or json.loads(media_pub_path.read_text()).get("status") != "FULL_PROTOCOL_R_MEDIA_MATERIALIZED_AND_PAIRINGS_VERIFIED":
            raise ValueError("Full role media materialization must pass before extraction")
        ver = json.loads(ver_path.read_text())
        media_pub = json.loads(media_pub_path.read_text())
        media_priv_path = stage / "reference_v1/full_role_media_private_v1.json"
        if sha256_file(media_priv_path) != media_pub["private_results_sha256"]:
            raise ValueError("Full role media private hash mismatch")
        media_priv = json.loads(media_priv_path.read_text())
        protocol_path = e0r2 / "role_dataset/protocol_r_role_manifest_private_v1.json"
        protocol_sha = sha256_file(protocol_path)
        if protocol_sha != media_pub["protocol_role_manifest_sha256"]:
            raise ValueError("Protocol manifest hash mismatch")
        protocol = json.loads(protocol_path.read_text())
        roles = ["source_train", "source_select", "source_assess", "development_assess"]
        rows_by_role = {r: sorted([x for x in protocol["rows"] if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in roles}
        media_root = Path(media_priv["media_root"])
        assets_out = Path(media_priv["assets_root"])
        norm_path = Path(media_priv["assets_summary"]["development_assess"]["norm_wav_path"])
        # Verify all role asset split hashes.
        for role in roles:
            role_assets = assets_out / role
            if sha256_file(role_assets / "metadata/data_splits_val.pkl") != media_priv["role_verification"][role]["role_split_sha256"]:
                raise ValueError(f"Role assets split hash mismatch {role}")
        launcher.install_runtime_shims()
        components = freeze.load_official_components(synib_root, launcher)
        crema = components["crema"]
        dl = components["dl"]
        deterministic = components["deterministic"]
        source_hashes = launcher.verify_source_hashes(synib_root)
        features_dir = Path(args.features_dir)
        if features_dir.exists() and any(features_dir.iterdir()):
            raise ValueError(f"Refusing non-empty features dir {features_dir}")
        features_dir.mkdir(parents=True, exist_ok=True)
        results: dict[str, Any] = {}
        private_rows_map: dict[str, Any] = {}
        for modality in ("audio", "video"):
            r_info = ver["results"][modality]
            summary_path = stage / f"training/runs/{modality}_seed0/training_run_summary_private.json"
            summary = json.loads(summary_path.read_text())
            selected_path = Path(summary["selected_state_dict_path"])
            if sha256_file(selected_path) != summary["selected_state_dict_file_sha256"]:
                raise ValueError("Selected checkpoint file hash mismatch")
            selected_obj = torch.load(selected_path, map_location="cpu", weights_only=False)
            selected_sd = selected_obj["state_dict"]
            if sha256_file(selected_path) != r_info["selected_state_dict_file_sha256"]:
                raise ValueError("Verification selected file hash mismatch")
            cfg_method = json.loads(Path(summary["config_path"]).read_text())
            cfg_default = json.loads(Path(summary["default_config_path"]).read_text())
            cfg_dict = freeze.merge_configs(cfg_default, cfg_method)
            model_args = EasyDict(cfg_dict["model"]["args"])
            model_args.num_classes = 6
            model_args.cls_type = "mlp"
            model_cls = getattr(crema, "Audio_ResNet" if modality == "audio" else "Video_ResNet")
            deterministic(0)
            model = model_cls(args=model_args, encs=[])
            res = model.load_state_dict(selected_sd, strict=True)
            if list(res.missing_keys) or list(res.unexpected_keys):
                raise ValueError("Strict selected checkpoint load failed")
            if not all(torch.equal(model.state_dict()[k], selected_sd[k]) for k in selected_sd):
                raise ValueError("Loaded model tensor values differ from selected state")
            model.to(device)
            model.eval()
            classifier_name = "aclassifier" if modality == "audio" else "vclassifier"
            captured_inputs: list[torch.Tensor] = []
            def _hook(_mod, inp):
                captured_inputs.append(inp[0].detach().cpu().clone())
            handle = getattr(model, classifier_name).register_forward_pre_hook(_hook)
            modality_results: dict[str, Any] = {}
            (features_dir / modality).mkdir(parents=True, exist_ok=True)
            row_records_modality = {}
            for role in roles:
                rr = rows_by_role[role]
                clips = [x["video_clip_id"] for x in rr]
                role_assets = assets_out / role
                cfg = EasyDict({
                    "training_params": {"seed": 109},
                    "dataset": {
                        "assets_root": str(role_assets),
                        "data_roots": str(media_root),
                        "norm_wav_path": str(norm_path),
                        "norm": False,
                        "return_data": {"video": True, "spectrogram": True, "audio": False, "face": False},
                        "data_split": {"method": "non_inclusive", "fold": 0},
                        "fps": 1,
                        "sampling_rate": 22050,
                        "num_frame": 3,
                        "ironic_rate": 1.0,
                        "ironic_label_name": "SARCASM",
                        "ironic_modes": ["val"],
                    },
                })
                ds = dl.IronyCremadDataset(config=cfg, mode="val")
                if len(ds) != len(rr) or list(ds.item) != clips:
                    raise ValueError(f"Feature dataset length/order mismatch {modality} {role}")
                clip_index = {c: i for i, c in enumerate(clips)}
                for i, row in enumerate(rr):
                    src_idx = int(ds.audio_src_index[i])
                    if src_idx != clip_index[row["audio_source_clip_id"]] or int(ds.label[i]) != int(row["label"]) or bool(ds.ironic_mask[i]) != bool(row["is_ironic"]):
                        raise ValueError(f"Protocol R pairing mismatch during extraction {modality} {role}")
                    if Path(ds.audio[src_idx]).resolve() != (media_root / "AudioWAV" / row["audio_source_clip_id"]).resolve():
                        raise ValueError("Audio source path pairing mismatch")
                    if Path(ds.image[i]).resolve() != (media_root / "Image-01-FPS" / row["video_clip_id"].rsplit(".wav", 1)[0]).resolve():
                        raise ValueError("Video path pairing mismatch")
                loader = torch.utils.data.DataLoader(
                    ds, batch_size=64, shuffle=False, num_workers=8,
                    pin_memory=False, collate_fn=dl.collate_fn_padd, worker_init_fn=dl._seed_worker,
                )
                arrays = []
                max_classifier_input_feature_diff = 0.0
                for repeat_idx in range(2):
                    feats = []
                    captured_inputs.clear()
                    with torch.no_grad():
                        for served in loader:
                            data = {k: v.to(device) if torch.is_tensor(v) else v for k, v in served["data"].items()}
                            label = served["label"].to(device)
                            out = model(data, label=label, return_features=True, current_step=0, current_epoch=0)
                            feat = out["features"]["combined"].detach().cpu()
                            if not captured_inputs:
                                raise ValueError("Classifier input hook did not capture")
                            cap = captured_inputs.pop()
                            if not torch.equal(feat, cap):
                                raise ValueError("Classifier input differs from features['combined']")
                            if tuple(feat.shape[1:]) != (512,) or not bool(torch.isfinite(feat).all().item()):
                                raise ValueError("Feature shape/finite mismatch")
                            feats.append(feat.to(torch.float32))
                            # Explicitly do not retain predictions/logits.
                            del out, data, label, served
                    arr = torch.cat(feats, dim=0).to(torch.float32)
                    if tuple(arr.shape) != (len(rr), 512):
                        raise ValueError(f"Feature array shape mismatch {modality} {role}: {tuple(arr.shape)}")
                    if int(torch.cuda.max_memory_allocated()) < 0:
                        pass
                    arrays.append(arr)
                    if repeat_idx == 0:
                        first = arr.clone()
                    else:
                        if not torch.equal(first, arr):
                            max_diff = float((first - arr).abs().max().item())
                            raise ValueError(f"Repeated feature extraction not bitwise equal {modality} {role} maxdiff={max_diff}")
                feat_np = arrays[0].numpy().astype(np.float32, copy=False)
                if not np.isfinite(feat_np).all():
                    raise ValueError("Nonfinite feature array")
                out_path = features_dir / modality / f"{role}_features.npy"
                np.save(out_path, feat_np)
                array_sha = sha256_file(out_path)
                row_hash = hashlib.sha256("\n".join(clips).encode()).hexdigest()
                modality_results[role] = {
                    "n_rows": len(rr),
                    "feature_shape": [int(feat_np.shape[0]), int(feat_np.shape[1])],
                    "feature_dtype": str(feat_np.dtype),
                    "all_finite": True,
                    "repeat_bitwise_equal": True,
                    "repeat_max_abs_diff": 0.0,
                    "classifier_input_equals_features_exact": True,
                    "reconstructed_ironic_audio_swap_pairs": int(sum(1 for r in rr if r["audio_source_clip_id"] != r["video_clip_id"])),
                    "pairing_manifest_verified": True,
                    "role_row_order_hash": row_hash,
                    "feature_array_sha256": array_sha,
                    "feature_file_path_namespace": f"acmmm-data/paper_a-a1e1a/features/features_v1/{modality}/{role}_features.npy",
                    "feature_min": float(feat_np.min()),
                    "feature_max": float(feat_np.max()),
                    "feature_mean": float(feat_np.mean()),
                    "no_scoring_or_prediction_storage": True,
                    "confirmation_accessed": False,
                }
                row_records_modality[role] = {
                    "row_order_hash": row_hash,
                    "rows": [{"row_index": i, "video_clip_id": r["video_clip_id"], "audio_source_clip_id": r["audio_source_clip_id"], "label": int(r["label"]), "is_ironic": bool(r["is_ironic"])} for i, r in enumerate(rr)],
                }
                del ds, loader, first, arrays
                torch.cuda.empty_cache()
            handle.remove()
            results[modality] = {
                "model_class": str(model_args.get("model_class", "Audio_ResNet" if modality == "audio" else "Video_ResNet")),
                "selected_checkpoint_path_namespace": f"acmmm-data/paper_a-a1e1a/training/runs/{modality}_seed0/{selected_path.name}",
                "selected_checkpoint_file_sha256": ver["results"][modality]["selected_state_dict_file_sha256"],
                "selected_state_sha256": ver["results"][modality]["selected_state_sha256"],
                "checkpoint_sha256": ver["results"][modality]["checkpoint_sha256"],
                "num_classes": 6,
                "head_shape": [6, 512],
                "n_parameters": ver["results"][modality]["n_parameters"],
                "roles": modality_results,
                "no_classifier_predictions_stored_or_scored": True,
            }
            private_rows_map[modality] = row_records_modality
            del model
            torch.cuda.empty_cache()
        private = {
            "schema_version": "paper_a_a1e1a_feature_provenance_private_v1",
            "status": "FROZEN_512D_FEATURES_EXTRACTED_ALL_PROTOCOL_R_ROLES_VERIFIED",
            "date": "2026-12-19",
            "training_verification_receipt_sha256": sha256_file(ver_path),
            "full_role_media_receipt_sha256": sha256_file(media_pub_path),
            "full_role_media_private_sha256": sha256_file(media_priv_path),
            "protocol_role_manifest_sha256": protocol_sha,
            "source_hashes": source_hashes,
            "environment": {"python": sys.executable, "torch": torch.__version__, "cuda": torch.version.cuda, "gpu_name": gpu_name, "gpu_total_memory": int(props.total_memory)},
            "job": {"slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_node": os.environ.get("SLURMD_NODENAME"), "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"), "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "hostname": os.environ.get("HOSTNAME")},
            "roles": roles,
            "results": results,
            "row_mapping_private": private_rows_map,
            "no_readout_fit_scoring_calibration_pid_lsmi_or_assessment_metrics": True,
            "confirmation_or_test_accessed": False,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "cpu_seconds_children": float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime),
            "wall_seconds": float(time.time() - t0),
            "gpu_hours_accounting_note": "measured script wall; Slurm allocation in separate accounting receipt",
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(private, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e1a_feature_qualification_receipt_v1",
            "status": "FROZEN_512D_FEATURES_EXTRACTED_ALL_PROTOCOL_R_ROLES_VERIFIED",
            "date": "2026-12-19",
            "training_verification_receipt_sha256": private["training_verification_receipt_sha256"],
            "full_role_media_receipt_sha256": private["full_role_media_receipt_sha256"],
            "protocol_role_manifest_sha256": protocol_sha,
            "source_hashes": source_hashes,
            "environment": private["environment"],
            "job": private["job"],
            "roles": roles,
            "results": results,
            "all_roles_extracted_twice_bitwise_deterministic": True,
            "pairings_verified_against_frozen_protocol_r": True,
            "classifier_input_equals_features_exact": True,
            "no_readout_fit_scoring_calibration_pid_lsmi_or_assessment_metrics": True,
            "confirmation_or_test_accessed": False,
            "private_results_sha256": sha256_file(args.private_out),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1a/features",
            "wall_seconds": private["wall_seconds"],
            "cpu_seconds_self": private["cpu_seconds_self"],
            "cpu_seconds_children": private["cpu_seconds_children"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(args.log_root, "e1a_feature_extraction_formal_run", json.dumps({"status": public["status"], "job": public["job"], "wall_seconds": public["wall_seconds"], "roles": roles, "feature_hashes": {m: {r: results[m]["roles"][r]["feature_array_sha256"] for r in roles} for m in ("audio", "video")}, "public_receipt_sha256": sha256_file(args.public_receipt)}, indent=2))
        print(json.dumps({"status": public["status"], "wall_seconds": public["wall_seconds"], "public_receipt_sha256": sha256_file(args.public_receipt), "log": str(log_path)}, indent=2))
    except Exception:
        import traceback
        path = write_versioned_log(args.log_root, "e1a_feature_extraction_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()

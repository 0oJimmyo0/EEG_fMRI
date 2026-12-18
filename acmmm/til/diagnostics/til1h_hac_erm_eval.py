"""TIL-1H H2.3.2: Evaluate final-epoch official HAC ERM checkpoint on target official test only (TIL-compatible)
and target official test+train combined (official-protocol diagnostic), plus parse official training log."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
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
LOG_ROOT = ERM_WORKDIR / "outputs/logs/HAC/ERM/multi_source_dg"
MODEL_ROOT = ERM_WORKDIR / "outputs/models/HAC/ERM/multi_source_dg"
PRIVATE_OUT_DIR = HAC_ROOT / "results/official_erm"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_log(log_path: Path) -> dict[str, Any]:
    epoch_rows = []
    current_best_lines = []
    final_best = None
    for line in log_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) == 4 and parts[0].isdigit() and parts[1] in ("train", "val", "test"):
            epoch_rows.append({"epoch": int(parts[0]), "split": parts[1], "loss": float(parts[2]), "accuracy": float(parts[3])})
        elif s.startswith("CurrentBestEpoch,"):
            current_best_lines.append(s)
        elif s.startswith("BestEpoch,"):
            final_best = s
    if not epoch_rows or final_best is None:
        raise RuntimeError(f"Could not parse official ERM log {log_path}")

    def _parse_best(s: str) -> dict[str, Any]:
        parts = [p.strip() for p in s.split(",")]
        out = {}
        i = 0
        while i + 1 < len(parts):
            out[parts[i]] = parts[i + 1]
            i += 2
        return out

    best = _parse_best(final_best)
    final_epoch = max(r["epoch"] for r in epoch_rows)
    final_rows = {r["split"]: r for r in epoch_rows if r["epoch"] == final_epoch}
    return {
        "log_path": str(log_path),
        "n_epochs_observed": len({r["epoch"] for r in epoch_rows}),
        "final_epoch": final_epoch,
        "final_epoch_rows": final_rows,
        "best_summary": best,
        "best_epoch_from_log": int(best["BestEpoch"]),
        "best_val_accuracy": float(best["BestValAcc"]),
        "best_test_accuracy_official_combined_protocol": float(best["BestTestAcc"]),
        "best_val_loss": float(best["BestLoss"]),
        "n_current_best_records": len(current_best_lines),
        "all_epoch_rows": epoch_rows,
    }


def _dataset_len_counts(cfg_id: str, sources: list[str], target: str) -> dict[str, int]:
    counts = {"source_train": 0, "source_val_official_test": 0, "target_test_only": 0, "target_combined_plus_train": 0}
    for dom in sources:
        with open(HAC_ROOT / "HAC_Splits" / f"HAC_train_only_{dom}.csv", newline="", encoding="utf-8") as f:
            counts["source_train"] += sum(1 for _ in csv.reader(f))
        with open(HAC_ROOT / "HAC_Splits" / f"HAC_test_only_{dom}.csv", newline="", encoding="utf-8") as f:
            counts["source_val_official_test"] += sum(1 for _ in csv.reader(f))
    with open(HAC_ROOT / "HAC_Splits" / f"HAC_test_only_{target}.csv", newline="", encoding="utf-8") as f:
        t_test = sum(1 for _ in csv.reader(f))
    with open(HAC_ROOT / "HAC_Splits" / f"HAC_train_only_{target}.csv", newline="", encoding="utf-8") as f:
        t_train = sum(1 for _ in csv.reader(f))
    counts["target_test_only"] = t_test
    counts["target_combined_plus_train"] = t_test + t_train
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-id", required=True, choices=["HAC_LODO_AC_TO_HUMAN", "HAC_LODO_HC_TO_ANIMAL", "HAC_LODO_HA_TO_CARTOON"])
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--sources", nargs=2, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or "A6000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("ERM eval requires A6000 CUDA")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.chdir(ERM_WORKDIR)
    sys.path.insert(0, str(ERM_WORKDIR))

    log_path = LOG_ROOT / f"{args.run_name}.csv"
    ckpt_path = MODEL_ROOT / f"{args.run_name}.pt"
    if not log_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError(f"Missing log or checkpoint: {log_path} {ckpt_path}")
    log_info = _parse_log(log_path)
    expected_counts = _dataset_len_counts(args.config_id, args.sources, args.target)

    # Import official Encoder from unmodified private script copy
    spec = importlib.util.spec_from_file_location("official_train_ERM_eval", str(ERM_WORKDIR / "train_ERM.py"))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    from dataloaders.dataloader_HAC import HACDOMAIN
    from mmaction.apis import init_recognizer
    from VGGSound.model import AVENet
    from VGGSound.models.resnet import AudioAttGenModule
    from VGGSound.test import get_arguments
    import torch.nn as nn

    checkpoint = torch.load(str(ckpt_path), map_location="cpu")
    ckpt_keys = sorted(checkpoint.keys())
    config_file = "configs/recognition/slowfast/slowfast_r101_8x8x1_256e_kinetics400_rgb.py"
    checkpoint_file = "pretrained_models/slowfast_r101_8x8x1_256e_kinetics400_rgb_20210218-0dd54025.pth"
    model = init_recognizer(config_file, checkpoint_file, device=device, use_frames=True)
    model.cls_head.fc_cls = nn.Linear(2304, 7).to(device)
    cfg = model.cfg
    model_dp = torch.nn.DataParallel(model)
    # Load saved model state (DataParallel keys expected)
    sd_model = checkpoint["model_state_dict"]
    if all(k.startswith("module.") for k in sd_model.keys()):
        model_dp.load_state_dict(sd_model, strict=True)
    else:
        model_dp.module.load_state_dict(sd_model, strict=True)
    audio_args = get_arguments()
    audio_model = AVENet(audio_args)
    audio_model.load_state_dict(checkpoint["audio_model_state_dict"], strict=True)
    audio_model = audio_model.to(device).eval()
    audio_cls_model = AudioAttGenModule()
    audio_cls_model.fc = nn.Linear(512, 7)
    audio_cls_model.load_state_dict(checkpoint["audio_cls_model_state_dict"], strict=True)
    audio_cls_model = audio_cls_model.to(device).eval()
    mlp_cls = module.Encoder(input_dim=2816, out_dim=7, hidden=512).to(device)
    mlp_cls.load_state_dict(checkpoint["mlp_cls_state_dict"], strict=True)
    mlp_cls.eval()
    model_dp.train(False)
    audio_model.eval()
    audio_cls_model.eval()
    criterion = nn.CrossEntropyLoss().to(device)

    # Verify checkpoint state matches current initialized modules exactly
    state_load_exact = {
        "model": all(torch.equal(model_dp.state_dict()[k].detach().cpu(), v.detach().cpu()) for k, v in sd_model.items()),
        "audio_model": all(torch.equal(audio_model.state_dict()[k].detach().cpu(), v.detach().cpu()) for k, v in checkpoint["audio_model_state_dict"].items()),
        "audio_cls_model": all(torch.equal(audio_cls_model.state_dict()[k].detach().cpu(), v.detach().cpu()) for k, v in checkpoint["audio_cls_model_state_dict"].items()),
        "mlp_cls": all(torch.equal(mlp_cls.state_dict()[k].detach().cpu(), v.detach().cpu()) for k, v in checkpoint["mlp_cls_state_dict"].items()),
    }

    def evaluate_dataset(ds: Any, label: str) -> dict[str, Any]:
        loader = torch.utils.data.DataLoader(ds, batch_size=16, num_workers=args.num_workers, shuffle=False, drop_last=False, pin_memory=True)
        total_correct = 0
        total_count = 0
        loss_sum_exact = 0.0
        loss_sum_official_weighted = 0.0
        per_class_total = np.zeros(7, dtype=np.int64)
        per_class_correct = np.zeros(7, dtype=np.int64)
        times = []
        for clip, _flow, spectrogram, labels in loader:
            t0 = time.time()
            clip_t = clip["imgs"].to(device).float().squeeze(1)
            labels_t = labels.to(device).long()
            spec_t = spectrogram.to(device).float().unsqueeze(1)
            with torch.no_grad():
                x_slow, x_fast = model_dp.module.backbone.get_feature(clip_t)
                v_feat = (x_slow, x_fast)
                v_feat = model_dp.module.backbone.get_predict(v_feat)
                _predict_head, v_emd = model_dp.module.cls_head(v_feat)
                _, audio_feat, _ = audio_model(spec_t)
                _audio_predict, audio_emd = audio_cls_model(audio_feat)
                feat = torch.cat((v_emd, audio_emd), dim=1)
                predict = mlp_cls(feat)
                loss = criterion(predict, labels_t)
            bs = int(labels_t.shape[0])
            pred_np = predict.detach().cpu().numpy().argmax(axis=1)
            lab_np = labels_t.detach().cpu().numpy()
            total_correct += int(np.sum(pred_np == lab_np))
            total_count += bs
            loss_sum_exact += float(loss.item()) * bs
            loss_sum_official_weighted += float(loss.item()) * 16  # official train_ERM multiplies by batch_size always
            for c in range(7):
                mask = lab_np == c
                per_class_total[c] += int(np.sum(mask))
                per_class_correct[c] += int(np.sum((pred_np == lab_np) & mask))
            times.append(time.time() - t0)
        recalls = [float(per_class_correct[c] / per_class_total[c]) for c in range(7) if per_class_total[c] > 0]
        return {
            "dataset_label": label,
            "n_samples": int(total_count),
            "accuracy_top1": float(total_correct / total_count),
            "balanced_accuracy_macro_recall": float(np.mean(recalls)),
            "cross_entropy_loss_exact_mean": float(loss_sum_exact / total_count),
            "cross_entropy_loss_official_weighted_formula": float(loss_sum_official_weighted / total_count),
            "per_class_counts": [int(x) for x in per_class_total],
            "per_class_correct": [int(x) for x in per_class_correct],
            "n_batches": len(times),
            "forward_seconds_total": float(np.sum(times)),
        }

    # Target official test only (TIL-compatible fixed final-epoch checkpoint evaluation)
    ds_target_test = HACDOMAIN(split="test", source=True, domain=[args.target], modality="rgb", cfg=cfg, cfg_flow=None, use_video=True, use_flow=False, use_audio=True, datapath=str(HAC_ROOT))
    # Target official test + official train (official-protocol combined diagnostic)
    ds_target_combined = HACDOMAIN(split="test", source=False, domain=[args.target], modality="rgb", cfg=cfg, cfg_flow=None, use_video=True, use_flow=False, use_audio=True, datapath=str(HAC_ROOT))
    if len(ds_target_test) != expected_counts["target_test_only"] or len(ds_target_combined) != expected_counts["target_combined_plus_train"]:
        raise RuntimeError(f"Target dataset lengths mismatch: {len(ds_target_test)}, {len(ds_target_combined)} vs {expected_counts}")

    t_all = time.time()
    target_test_eval = evaluate_dataset(ds_target_test, "target_official_test_only_TIL_compatible_final_epoch")
    target_combined_eval = evaluate_dataset(ds_target_combined, "target_official_test_plus_train_official_protocol_final_epoch")
    eval_elapsed = time.time() - t_all

    final_row = log_info["final_epoch_rows"]["test"]
    elevation_check = {
        "final_epoch_combined_accuracy_matches_log": bool(abs(target_combined_eval["accuracy_top1"] - float(final_row["accuracy"])) <= 1e-9),
        "final_epoch_combined_accuracy_abs_diff": float(abs(target_combined_eval["accuracy_top1"] - float(final_row["accuracy"]))),
        "final_epoch_combined_official_weighted_loss_matches_log": bool(abs(target_combined_eval["cross_entropy_loss_official_weighted_formula"] - float(final_row["loss"])) <= 1e-5),
        "final_epoch_combined_official_weighted_loss_abs_diff": float(abs(target_combined_eval["cross_entropy_loss_official_weighted_formula"] - float(final_row["loss"]))),
    }

    receipt = {
        "schema_version": "til1h_hac_official_erm_eval_v1",
        "config_id": args.config_id,
        "run_name": args.run_name,
        "sources": args.sources,
        "target": args.target,
        "source_revision": "82180e88b18004c8a21de79c02d7044424b0cbb9",
        "checkpoint_path": str(ckpt_path),
        "checkpoint_bytes": int(ckpt_path.stat().st_size),
        "checkpoint_sha256": _sha256_file(ckpt_path),
        "checkpoint_keys": ckpt_keys,
        "checkpoint_loaded_states_exact": state_load_exact,
        "expected_dataset_counts": expected_counts,
        "official_training_log": {
            "log_path": str(log_path),
            "log_sha256": _sha256_file(log_path),
            "n_epochs_observed": log_info["n_epochs_observed"],
            "final_epoch": log_info["final_epoch"],
            "best_epoch_from_log": log_info["best_epoch_from_log"],
            "best_val_accuracy": log_info["best_val_accuracy"],
            "best_val_loss": log_info["best_val_loss"],
            "best_test_accuracy_official_combined_protocol": log_info["best_test_accuracy_official_combined_protocol"],
            "selection_semantics": "BestEpoch/BestAcc updated on source-domain official-test validation accuracy >= current best; BestTestAcc is target combined (test+train) accuracy at last source-val-best epoch; target accuracy does not select checkpoint",
            "metric_definition": "overall top-1 classification accuracy (argmax == label)/count, not balanced accuracy",
        },
        "official_combined_final_epoch_eval": target_combined_eval,
        "til_compatible_target_test_only_final_epoch_eval": target_test_eval,
        "checkpoint_log_consistency": elevation_check,
        "elapsed_seconds": float(eval_elapsed),
    }
    receipt["all_checks_passed"] = bool(
        all(state_load_exact.values())
        and elevation_check["final_epoch_combined_accuracy_matches_log"]
        and elevation_check["final_epoch_combined_official_weighted_loss_matches_log"]
    )
    PRIVATE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = PRIVATE_OUT_DIR / f"{args.config_id}_eval_v1.json"
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({
        "config_id": args.config_id,
        "all_checks_passed": receipt["all_checks_passed"],
        "state_load_exact": state_load_exact,
        "consistency": elevation_check,
        "official_log_best_val_acc": log_info["best_val_accuracy"],
        "official_log_best_test_acc_combined": log_info["best_test_accuracy_official_combined_protocol"],
        "final_epoch_target_test_only_acc": target_test_eval["accuracy_top1"],
        "final_epoch_target_test_only_loss": target_test_eval["cross_entropy_loss_exact_mean"],
        "final_epoch_combined_acc": target_combined_eval["accuracy_top1"],
        "final_epoch_combined_loss_official": target_combined_eval["cross_entropy_loss_official_weighted_formula"],
        "elapsed_s": eval_elapsed,
    }, indent=2), flush=True)
    if not receipt["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

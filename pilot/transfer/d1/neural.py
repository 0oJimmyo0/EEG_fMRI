"""Matched CBraMod native-token and fine-tuning arms C1-C4 for D1."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from cache import centered_waveforms, read_waveform_cache, token_cache_dir, waveform_cache_dir
from common import (
    CBRAMOD_CHECKPOINT_SHA256,
    PRIVATE,
    ROOT,
    SUPPORT,
    json_read,
    seed_everything,
    sha256_file,
    t1_modules,
    write_json,
)
from d1_config import CB_RECIPES, HEAD_RECIPES, inner_three_folds, outer_folds, scan_ids


TOKEN_DIM = 26 * 16 * 200
WAVEFORM_SHAPE = (26, 16, 200)
WAVEFORM_NATIVE_SHAPE = (26, 3200)


class NativeTokenRegressor(nn.Module):
    """Matched CBraMod readout: optional backbone plus one linear native-token head."""

    def __init__(self, backbone: nn.Module | None, head: nn.Module | None = None):
        super().__init__()
        self.backbone = backbone
        self.head = head if head is not None else nn.Linear(TOKEN_DIM, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone is not None:
            tokens = self.backbone(x)
            if tokens.ndim != 4 or tokens.shape[1:] != WAVEFORM_SHAPE:
                raise ValueError(f"unexpected CBraMod token shape {tuple(tokens.shape)}")
            flat = tokens.reshape(tokens.shape[0], -1)
        else:
            flat = x
        return self.head(flat)


def _make_head(seed: int) -> nn.Linear:
    """Create the matched head with the same init for every arm and seed."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return nn.Linear(TOKEN_DIM, 64)


def _make_backbone(arm: str, seed: int) -> nn.Module:
    from models.cbramod import CBraMod

    if arm == "C3":
        checkpoint_path = ROOT / ".work/weights/cbramod/pretrained_weights.pth"
        if sha256_file(checkpoint_path) != CBRAMOD_CHECKPOINT_SHA256:
            raise ValueError("CBraMod checkpoint SHA-256 mismatch")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12345)
            backbone = CBraMod()
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        result = backbone.load_state_dict(state, strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise ValueError("CBraMod checkpoint mapping incomplete")
    elif arm == "C4":
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            backbone = CBraMod()
    else:
        raise ValueError(f"{arm} has no trainable backbone")
    backbone.proj_out = nn.Identity()
    return backbone


def make_model(arm: str, seed: int) -> NativeTokenRegressor:
    if arm in ("C1", "C2"):
        model = NativeTokenRegressor(None, _make_head(seed))
    elif arm in ("C3", "C4"):
        backbone = _make_backbone(arm, seed)
        model = NativeTokenRegressor(backbone, _make_head(seed))
    else:
        raise ValueError(f"unsupported neural arm {arm}")
    return model


def _row_indices(ids: Sequence[str], scan_index: Mapping[str, int]) -> torch.Tensor:
    pieces = []
    for scan_id in ids:
        index = scan_index[scan_id]
        pieces.append(torch.arange(index * 501, (index + 1) * 501, dtype=torch.long))
    return torch.cat(pieces)


def _batch_rows(
    fit_rows: torch.Tensor,
    batch_positions: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Select global support rows without indexing CPU rows with CUDA indices."""
    return fit_rows[batch_positions.cpu()].to(device)


def _require_complete_manifest(path: Path, scan_list: Sequence[str], records: Mapping[str, Any]) -> None:
    if set(records) != set(scan_list):
        missing = sorted(set(scan_list) - set(records))
        extra = sorted(set(records) - set(scan_list))
        raise ValueError(f"cache manifest incomplete: missing={missing}, extra={extra}")
    for scan_id in scan_list:
        if records[scan_id].get("shape") not in ([501, 26, 16, 200], None):
            raise ValueError("token record shape mismatch")


def load_arm_data(arm: str, seed: int, device: torch.device, verify_hashes: bool = False) -> dict[str, Any]:
    """Load training-only support windows for one arm onto the device."""
    ids = scan_ids()
    scan_index = {sid: i for i, sid in enumerate(ids)}
    wave_manifest = json_read(PRIVATE / "cache/waveform-manifest.json")
    _require_complete_manifest(
        PRIVATE / "cache/waveform-manifest.json", ids, wave_manifest["records"]
    )
    target_rows = []
    for scan_id in ids:
        cache = read_waveform_cache(scan_id)
        bold = np.asarray(cache["bold"], dtype=np.float32)
        if bold.shape != (567, 64):
            raise ValueError("unexpected target dimensions")
        target_rows.append(bold[SUPPORT])
    y_np = np.concatenate(target_rows, axis=0).astype(np.float32)
    Y = torch.from_numpy(y_np).to(device=device)

    if arm in ("C1", "C2"):
        model_name = "pretrained" if arm == "C1" else f"random{seed}"
        token_manifest_path = PRIVATE / "cache/token-manifest.json"
        if not token_manifest_path.exists():
            raise FileNotFoundError("token cache manifest missing; wait for D1 token job")
        token_manifest = json_read(token_manifest_path)
        if model_name not in token_manifest.get("models", {}):
            raise ValueError(f"token cache missing model {model_name}")
        records = token_manifest["models"][model_name]["records"]
        _require_complete_manifest(token_manifest_path, ids, records)
        X = torch.empty((len(ids) * 501, TOKEN_DIM), dtype=torch.float32, device=device)
        for scan_id in ids:
            path = token_cache_dir(model_name) / f"{scan_id}.npz"
            if verify_hashes and sha256_file(path) != records[scan_id]["sha256"]:
                raise ValueError(f"token cache hash mismatch for {scan_id}")
            with np.load(path, allow_pickle=False) as z:
                arr = np.asarray(z["tokens"], dtype=np.float32).reshape(501, TOKEN_DIM)
            if not np.isfinite(arr).all():
                raise ValueError("non-finite token cache")
            index = scan_index[scan_id]
            X[index * 501:(index + 1) * 501].copy_(torch.from_numpy(arr).to(device=device))
        waveform_input = False
    elif arm in ("C3", "C4"):
        X = torch.empty(
            (len(ids) * 501,) + WAVEFORM_SHAPE, dtype=torch.float32, device=device
        )
        for scan_id in ids:
            path = waveform_cache_dir() / f"{scan_id}.npz"
            if verify_hashes and sha256_file(path) != wave_manifest["records"][scan_id]["sha256"]:
                raise ValueError(f"waveform cache hash mismatch for {scan_id}")
            cache = read_waveform_cache(scan_id)
            waves = centered_waveforms(cache["eeg"], cache["support_ends"]).reshape(
                (501,) + WAVEFORM_SHAPE
            )
            if waves.shape != (501,) + WAVEFORM_SHAPE or not np.isfinite(waves).all():
                raise ValueError("invalid waveform cache")
            index = scan_index[scan_id]
            X[index * 501:(index + 1) * 501].copy_(torch.from_numpy(waves).to(device=device))
        waveform_input = True
    else:
        raise ValueError(f"unsupported neural arm {arm}")
    if not torch.isfinite(X).all() or not torch.isfinite(Y).all():
        raise ValueError("non-finite cached tensors")
    return {
        "arm": arm,
        "seed": seed,
        "scan_ids": ids,
        "scan_index": scan_index,
        "X": X,
        "Y": Y,
        "waveform_input": waveform_input,
    }


def _batch_tensor(x: torch.Tensor, waveform_input: bool) -> torch.Tensor:
    if waveform_input:
        return x / 100.0
    return x


def predict_rows(
    model: nn.Module,
    data: Mapping[str, Any],
    row_indices: Sequence[int] | torch.Tensor,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    rows = torch.as_tensor(row_indices, dtype=torch.long, device=data["X"].device)
    outputs = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start:start + batch_size]
            xb = data["X"][batch_rows]
            xb = _batch_tensor(xb, data["waveform_input"])
            pred = model(xb)
            if pred.shape[1] != 64 or not torch.isfinite(pred).all():
                raise ValueError("invalid model prediction")
            outputs.append(pred.detach().float().cpu().numpy())
    result = np.concatenate(outputs, axis=0).astype(np.float64)
    if result.shape != (len(rows), 64):
        raise ValueError("prediction support mismatch")
    return result


def _training_scale_np(y_rows: np.ndarray):
    mean = y_rows.mean(axis=0)
    variance = y_rows.var(axis=0)
    if np.any(~np.isfinite(variance)) or np.any(variance <= 1e-12):
        raise ValueError("invalid training target variance")
    return mean, variance


def evaluate(
    model: nn.Module,
    data: Mapping[str, Any],
    val_ids: Sequence[str],
    train_mean: np.ndarray,
    train_variance: np.ndarray,
    batch_size: int = 128,
) -> dict[str, Any]:
    t1_core, _ = t1_modules()
    predictions: dict[str, np.ndarray] = {}
    scan_rows = []
    for scan_id in val_ids:
        rows = _row_indices([scan_id], data["scan_index"])
        pred = predict_rows(model, data, rows, batch_size=batch_size)
        predictions[scan_id] = pred
        target = data["Y"][rows].detach().cpu().numpy().astype(np.float64)
        metric = t1_core.scan_metrics(pred, target, train_mean, train_variance)
        scan_rows.append((scan_id, scan_id.split("-", 1)[0], metric))
    macro = t1_core.participant_macro(scan_rows)
    per_scan = {
        scan_id: {k: (v.tolist() if isinstance(v, np.ndarray) else float(v))
                  for k, v in metric.items()}
        for scan_id, _, metric in scan_rows
    }
    return {"predictions": predictions, "macro": macro, "per_scan": per_scan}


def _param_norm(model: nn.Module) -> float:
    total = 0.0
    with torch.no_grad():
        for p in model.parameters():
            total += float((p.detach().float() ** 2).sum().cpu())
    return math.sqrt(total)


def _make_optimizer(arm: str, model: NativeTokenRegressor, recipe: Mapping[str, Any]):
    if arm in ("C3", "C4"):
        backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
        head_params = [p for p in model.head.parameters() if p.requires_grad]
        if not backbone_params or not head_params:
            raise ValueError("unexpected empty optimizer parameter group")
        groups = [
            {
                "params": backbone_params,
                "lr": float(recipe["backbone_lr"]),
                "weight_decay": float(recipe["weight_decay"]),
                "name": "backbone",
            },
            {
                "params": head_params,
                "lr": float(recipe["head_lr"]),
                "weight_decay": float(recipe["weight_decay"]),
                "name": "head",
            },
        ]
    else:
        head_params = [p for p in model.head.parameters() if p.requires_grad]
        groups = [
            {
                "params": head_params,
                "lr": float(recipe["lr"]),
                "weight_decay": float(recipe["weight_decay"]),
                "name": "head",
            }
        ]
    base_lrs = [float(group["lr"]) for group in groups]
    optimizer = torch.optim.AdamW(groups)
    return optimizer, base_lrs


def _set_step_lrs(
    optimizer: torch.optim.Optimizer,
    base_lrs: Sequence[float],
    step: int,
    total_steps: int,
    warmup_steps: int,
    eta_min: float,
) -> list[float]:
    lrs = []
    for group, base in zip(optimizer.param_groups, base_lrs):
        if warmup_steps > 0 and step < warmup_steps:
            lr = base * float(step + 1) / float(warmup_steps)
        else:
            if total_steps <= warmup_steps:
                progress = 1.0
            elif warmup_steps > 0:
                progress = float(step - warmup_steps) / float(total_steps - warmup_steps)
            else:
                progress = float(step) / float(total_steps)
            progress = min(max(progress, 0.0), 1.0)
            lr = eta_min + (base - eta_min) * 0.5 * (1.0 + math.cos(math.pi * progress))
        group["lr"] = float(lr)
        lrs.append(float(lr))
    return lrs


def train_model(
    arm: str,
    data: Mapping[str, Any],
    fit_ids: Sequence[str],
    val_ids: Sequence[str],
    recipe: Mapping[str, Any],
    recipe_name: str,
    seed: int,
    epochs: int | None = None,
    batch_size: int | None = None,
    log_prefix: str = "",
) -> dict[str, Any]:
    """Train one C1-C4 model and record optimizer/validation trajectories."""
    t1_core, _ = t1_modules()
    device = data["X"].device
    fit_rows = _row_indices(fit_ids, data["scan_index"])
    val_rows = _row_indices(val_ids, data["scan_index"])
    fit_rows_cpu = fit_rows.cpu().numpy()
    train_mean, train_variance = _training_scale_np(
        data["Y"][fit_rows].detach().cpu().numpy().astype(np.float64)
    )
    schedule_epochs = int(recipe["epochs"])
    epochs = int(schedule_epochs if epochs is None else epochs)
    batch_size = int(recipe["batch_size"] if batch_size is None else batch_size)
    if epochs < 1 or batch_size < 1:
        raise ValueError("invalid epochs or batch size")
    steps_per_epoch = int(math.ceil(len(fit_rows) / batch_size))
    # The LR horizon is always the recipe horizon so that an early-selected
    # epoch on the outer refit follows the same trajectory as inner validation.
    total_steps = schedule_epochs * steps_per_epoch
    warmup_epochs = int(recipe.get("warmup_epochs", 0))
    warmup_steps = warmup_epochs * steps_per_epoch

    model = make_model(arm, seed).to(device)
    optimizer, base_lrs = _make_optimizer(arm, model, recipe)
    head_before = {k: v.detach().clone() for k, v in model.head.state_dict().items()}
    backbone_before = (
        {k: v.detach().clone() for k, v in model.backbone.state_dict().items()}
        if model.backbone is not None else None
    )
    param_norm_start = _param_norm(model)

    # Re-seed to make dropout and shuffle order reproducible for a given run seed.
    seed_everything(seed)
    shuffle_generator = torch.Generator()
    shuffle_generator.manual_seed(seed)
    optimizer_steps = 0
    curve = []
    grad_norms = []
    tick = time.monotonic()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss_sum = 0.0
        epoch_batches = 0
        epoch_grad_norms = []
        perm = torch.randperm(len(fit_rows), generator=shuffle_generator)
        for start in range(0, len(fit_rows), batch_size):
            batch_positions = perm[start:start + batch_size]
            # fit_rows stays on CPU so it can be indexed by the CPU shuffle
            # positions; move only the selected row indices to the data device.
            # Indexing a CPU tensor with CUDA positions raises a device error.
            batch_rows = _batch_rows(fit_rows, batch_positions, device)
            xb = data["X"][batch_rows]
            xb = _batch_tensor(xb, data["waveform_input"])
            yb = data["Y"][batch_rows]
            lrs = _set_step_lrs(
                optimizer, base_lrs, optimizer_steps, total_steps, warmup_steps,
                float(recipe["eta_min"]),
            )
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite loss in {arm} epoch {epoch} step {optimizer_steps}"
                )
            loss.backward()
            grad_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    if not torch.isfinite(p.grad).all():
                        raise FloatingPointError("non-finite gradient")
                    grad_norm += float((p.grad.detach().float() ** 2).sum().cpu())
            grad_norm = math.sqrt(grad_norm)
            clip_grad = recipe.get("clip_grad")
            if clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip_grad))
            optimizer.step()
            optimizer_steps += 1
            epoch_loss_sum += float(loss.detach().cpu())
            epoch_batches += 1
            epoch_grad_norms.append(grad_norm)
            grad_norms.append(grad_norm)
        validation = evaluate(
            model, data, val_ids, train_mean, train_variance, batch_size=128
        )
        macro = validation["macro"]
        row = {
            "epoch": epoch,
            "optimizer_step": optimizer_steps,
            "train_mse": epoch_loss_sum / max(epoch_batches, 1),
            "grad_norm_mean": float(np.mean(epoch_grad_norms)) if epoch_grad_norms else 0.0,
            "grad_norm_max": float(np.max(epoch_grad_norms)) if epoch_grad_norms else 0.0,
            "lr_backbone": float(lrs[0]) if len(lrs) > 1 else None,
            "lr_head": float(lrs[-1]),
            "param_norm": _param_norm(model),
            "val_normalized_mse": float(macro["normalized_mse"]),
            "val_mse": float(macro["mse"]),
            "val_pearson_r": float(macro["pearson_r"]),
            "val_r2_evaluation_mean": float(macro["r2_evaluation_mean"]),
            "val_r2_training_mean": float(macro["r2_training_mean"]),
        }
        curve.append(row)
        print(
            f"{log_prefix} {arm} {recipe_name} seed={seed} epoch={epoch}/{epochs} "
            f"steps={optimizer_steps} train_mse={row['train_mse']:.5f} "
            f"val_nmse={row['val_normalized_mse']:.5f} "
            f"val_r={row['val_pearson_r']:.4f}",
            flush=True,
        )

    head_delta = sum(
        float(((model.head.state_dict()[k] - v).float() ** 2).sum().cpu())
        for k, v in head_before.items()
    )
    backbone_delta = None
    if model.backbone is not None:
        backbone_delta = sum(
            float(((model.backbone.state_dict()[k] - v).float() ** 2).sum().cpu())
            for k, v in backbone_before.items()
        )
    return {
        "model": model,
        "optimizer": optimizer,
        "curve": curve,
        "epochs": epochs,
        "schedule_epochs": schedule_epochs,
        "schedule_steps": total_steps,
        "optimizer_steps": optimizer_steps,
        "steps_per_epoch": steps_per_epoch,
        "train_mean": train_mean,
        "train_variance": train_variance,
        "param_norm_start": param_norm_start,
        "param_norm_end": _param_norm(model),
        "head_delta_l2": math.sqrt(head_delta),
        "backbone_delta_l2": math.sqrt(backbone_delta) if backbone_delta is not None else None,
        "final_validation": validation,
        "elapsed_seconds": time.monotonic() - tick,
        "best_epoch": int(min(
            curve, key=lambda row: (row["val_normalized_mse"], row["epoch"])
        )["epoch"]),
        "best_val_nmse": float(min(row["val_normalized_mse"] for row in curve)),
        "recipe": dict(recipe),
        "recipe_name": recipe_name,
        "seed": seed,
    }


def recipe_map(arm: str) -> dict[str, dict[str, Any]]:
    return CB_RECIPES if arm in ("C3", "C4") else HEAD_RECIPES


def selection_path(arm: str, base_dir: Path | None = None) -> Path:
    base = PRIVATE / "results/neural" if base_dir is None else base_dir
    return base / arm / f"{arm}-selection.json"


def run_inner_selection(
    arm: str,
    data: Mapping[str, Any],
    out_dir: Path,
    recipes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Select (recipe, epoch) using three inner participant-grouped folds only."""
    recipes = list(recipe_map(arm) if recipes is None else recipes)
    folds = outer_folds()
    curves: dict[str, dict[str, dict[str, list[dict]]]] = {}
    fold_selections: dict[str, dict[str, Any]] = {}
    for fold_index, (fit_ids, _val_ids) in enumerate(folds):
        inner_folds = inner_three_folds(fit_ids)
        for recipe_name in recipes:
            recipe = recipe_map(arm)[recipe_name]
            fold_curves = []
            for inner_index, (inner_fit_ids, inner_val_ids) in enumerate(inner_folds):
                result = train_model(
                    arm, data, inner_fit_ids, inner_val_ids, recipe, recipe_name,
                    seed=12345, log_prefix=f"inner f{fold_index} i{inner_index}",
                )
                fold_curves.append({
                    "inner_fit_scans": list(inner_fit_ids),
                    "inner_val_scans": list(inner_val_ids),
                    "curve": result["curve"],
                    "optimizer_steps": result["optimizer_steps"],
                    "head_delta_l2": result["head_delta_l2"],
                    "backbone_delta_l2": result["backbone_delta_l2"],
                    "elapsed_seconds": result["elapsed_seconds"],
                    "recipe_name": recipe_name,
                })
            curves.setdefault(str(fold_index), {})[recipe_name] = {
                "inner_folds": fold_curves,
            }
        fold_rows = []
        for recipe_name in recipes:
            max_epochs = recipe_map(arm)[recipe_name]["epochs"]
            for epoch in range(1, max_epochs + 1):
                values = [
                    row["val_normalized_mse"]
                    for fold in curves[str(fold_index)][recipe_name]["inner_folds"]
                    for row in [next((r for r in fold["curve"] if r["epoch"] == epoch), None)]
                    if row is not None
                ]
                if len(values) == len(inner_folds):
                    fold_rows.append({
                        "recipe_name": recipe_name,
                        "epoch": epoch,
                        "mean_inner_val_nmse": float(np.mean(values)),
                        "std_inner_val_nmse": float(np.std(values)),
                    })
        if not fold_rows:
            raise ValueError(f"inner selection fold {fold_index} produced no complete scores")
        fold_best = min(
            fold_rows,
            key=lambda row: (row["mean_inner_val_nmse"], row["recipe_name"], row["epoch"]),
        )
        fold_selections[str(fold_index)] = {
            "selected_recipe": fold_best["recipe_name"],
            "selected_epoch": int(fold_best["epoch"]),
            "selected_mean_inner_val_nmse": float(fold_best["mean_inner_val_nmse"]),
            "scores": sorted(
                fold_rows,
                key=lambda row: (row["mean_inner_val_nmse"], row["recipe_name"], row["epoch"]),
            ),
            "best_by_recipe": {
                name: min(
                    (row for row in fold_rows if row["recipe_name"] == name),
                    key=lambda row: (row["mean_inner_val_nmse"], row["epoch"]),
                )
                for name in recipes
            },
        }
    if len(fold_selections) != len(folds):
        raise ValueError("inner selection did not cover every outer fold")
    selection = {
        "schema": "d1-neural-inner-selection-v1",
        "arm": arm,
        "selection_seed": 12345,
        "inner_split": "deterministic three participant-grouped folds from inner_three_folds",
        "recipes": recipes,
        "selection_scope": "per_outer_fold",
        "folds": fold_selections,
        "curves": curves,
    }
    out_path = out_dir / f"{arm}-selection.json"
    write_json(out_path, selection)
    return selection


def run_outer_arm(
    arm: str,
    data: Mapping[str, Any],
    out_dir: Path,
    selection: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Fit the selected recipe/epoch on each outer fit split and archive predictions."""
    t1_core, _ = t1_modules()
    folds = outer_folds()
    fold_selections = selection["folds"]
    records = {}
    scan_rows = []
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for fold_index, (fit_ids, val_ids) in enumerate(folds):
        fold_selection = fold_selections[str(fold_index)]
        selected_recipe = fold_selection["selected_recipe"]
        selected_epoch = int(fold_selection["selected_epoch"])
        recipe = recipe_map(arm)[selected_recipe]
        result = train_model(
            arm, data, fit_ids, val_ids, recipe, selected_recipe, seed=seed,
            epochs=selected_epoch, log_prefix=f"outer f{fold_index}",
        )
        validation = result["final_validation"]
        pred_path = pred_dir / f"{arm}-seed{seed}-fold{fold_index}-predictions.npz"
        temp = pred_path.with_suffix(".partial")
        with temp.open("wb") as stream:
            np.savez(
                stream,
                **{sid: pred.astype(np.float32)
                   for sid, pred in validation["predictions"].items()},
                scan_ids=np.asarray(list(validation["predictions"])),
            )
        temp.replace(pred_path)
        for scan_id, metric in validation["per_scan"].items():
            scan_rows.append((scan_id, scan_id.split("-", 1)[0], metric))
        records[str(fold_index)] = {
            "fit_scans": list(fit_ids),
            "val_scans": list(val_ids),
            "recipe_name": selected_recipe,
            "recipe": dict(recipe),
            "epochs": int(selected_epoch),
            "seed": int(seed),
            "curve": result["curve"],
            "optimizer_steps": result["optimizer_steps"],
            "steps_per_epoch": result["steps_per_epoch"],
            "param_norm_start": result["param_norm_start"],
            "param_norm_end": result["param_norm_end"],
            "head_delta_l2": result["head_delta_l2"],
            "backbone_delta_l2": result["backbone_delta_l2"],
            "elapsed_seconds": result["elapsed_seconds"],
            "best_epoch": result["best_epoch"],
            "best_val_nmse": result["best_val_nmse"],
            "validation_participant_macro_nmse": float(
                validation["macro"]["normalized_mse"]
            ),
            "validation_metrics": validation["macro"],
            "per_scan_metrics": validation["per_scan"],
            "predictions_file": pred_path.name,
            "predictions_sha256": sha256_file(pred_path),
            "fit_train_mean": result["train_mean"].tolist(),
            "fit_train_variance": result["train_variance"].tolist(),
        }
        print(
            f"{arm} seed={seed} fold={fold_index} nmse="
            f"{records[str(fold_index)]['validation_participant_macro_nmse']:.6f}",
            flush=True,
        )
    macro = t1_core.participant_macro(scan_rows)
    result_payload = {
        "schema": "d1-neural-outer-result-v1",
        "arm": arm,
        "seed": int(seed),
        "selection_scope": "per_outer_fold",
        "fold_selections": {
            str(i): {
                "selected_recipe": fold_selections[str(i)]["selected_recipe"],
                "selected_epoch": int(fold_selections[str(i)]["selected_epoch"]),
                "selected_mean_inner_val_nmse": float(
                    fold_selections[str(i)]["selected_mean_inner_val_nmse"]
                ),
            }
            for i in range(len(folds))
        },
        "outer_folds": records,
        "participant_macro": macro,
        "scan_count": len(scan_rows),
        "participant_count": len({row[1] for row in scan_rows}),
        "selection_file": (out_dir / f"{arm}-selection.json").name,
        "selection_sha256": sha256_file(out_dir / f"{arm}-selection.json"),
    }
    write_json(out_dir / f"{arm}-seed{seed}-results.json", result_payload)
    return result_payload

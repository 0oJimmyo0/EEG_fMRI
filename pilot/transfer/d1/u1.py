"""Official-source UnEBOLT joint-64 supervised reference U1 for D1."""
from __future__ import annotations

import math
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from cache import centered_waveforms, read_waveform_cache, waveform_cache_dir
from common import (
    LABRAM_CHECKPOINT_SHA256,
    PRIVATE,
    ROOT,
    SUPPORT,
    json_read,
    seed_everything,
    sha256_file,
    t1_modules,
    write_json,
)
from d1_config import U1_RECIPES, inner_three_folds, outer_folds, scan_ids


UNEBOLT_DIR = ROOT / ".work/working/UnEBOLT"
VU_CH_NAMES = [
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8", "FPZ", "FZ", "CZ", "PZ",
    "POZ", "OZ", "FT9", "FT10", "TP9", "TP10",
]


def _ensure_unebolt_path() -> None:
    text = str(UNEBOLT_DIR)
    if text not in sys.path:
        sys.path.insert(0, text)


def _official():
    _ensure_unebolt_path()
    import engine as unebolt_engine  # type: ignore
    import main as unebolt_main  # type: ignore
    import utils as unebolt_utils  # type: ignore
    from customized_losses import CustomMSECorrLoss  # type: ignore
    from optim_factory import LayerDecayValueAssigner, create_optimizer  # type: ignore
    return {
        "engine": unebolt_engine,
        "main": unebolt_main,
        "utils": unebolt_utils,
        "criterion_cls": CustomMSECorrLoss,
        "assigner_cls": LayerDecayValueAssigner,
        "create_optimizer": create_optimizer,
    }


def _row_indices(ids: Sequence[str], scan_index: Mapping[str, int]) -> torch.Tensor:
    pieces = []
    for scan_id in ids:
        index = scan_index[scan_id]
        pieces.append(torch.arange(index * 501, (index + 1) * 501, dtype=torch.long))
    return torch.cat(pieces)


def load_u1_data(device: torch.device, verify_hashes: bool = False) -> dict[str, Any]:
    ids = scan_ids()
    scan_index = {sid: i for i, sid in enumerate(ids)}
    manifest_path = PRIVATE / "cache/waveform-manifest.json"
    manifest = json_read(manifest_path)
    records = manifest.get("records", {})
    if set(records) != set(ids):
        raise ValueError("waveform cache manifest incomplete")
    X = torch.empty((len(ids) * 501, 26, 3200), dtype=torch.float32, device=device)
    target_rows = []
    for scan_id in ids:
        path = waveform_cache_dir() / f"{scan_id}.npz"
        if verify_hashes and sha256_file(path) != records[scan_id]["sha256"]:
            raise ValueError(f"waveform cache hash mismatch for {scan_id}")
        cache = read_waveform_cache(scan_id)
        waves = centered_waveforms(cache["eeg"], cache["support_ends"])
        if waves.shape != (501, 26, 3200) or not np.isfinite(waves).all():
            raise ValueError("invalid U1 waveform cache")
        index = scan_index[scan_id]
        X[index * 501:(index + 1) * 501].copy_(torch.from_numpy(waves).to(device=device))
        bold = np.asarray(cache["bold"], dtype=np.float32)[SUPPORT]
        if bold.shape != (501, 64):
            raise ValueError("invalid U1 target support")
        target_rows.append(bold)
    Y = torch.from_numpy(np.concatenate(target_rows, axis=0).astype(np.float32)).to(device=device)
    return {
        "arm": "U1",
        "scan_ids": ids,
        "scan_index": scan_index,
        "X": X,
        "Y": Y,
    }


class SupportBatchLoader:
    """CyclicSequentialBatchSampler-equivalent loader over support rows."""

    def __init__(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        rows: torch.Tensor,
        batch_size: int,
        shuffle: bool = True,
    ):
        self.X = X
        self.Y = Y
        self.rows = rows.to(X.device)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.n = len(rows)
        self.num_batches = (self.n + self.batch_size - 1) // self.batch_size

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        start_offset = random.randint(0, self.batch_size - 1) if self.shuffle else 0
        indices = []
        current = start_offset
        for _ in range(self.num_batches * self.batch_size):
            indices.append(current % self.n)
            current += 1
        batches = [
            indices[i * self.batch_size:(i + 1) * self.batch_size]
            for i in range(self.num_batches)
        ]
        if self.shuffle:
            random.shuffle(batches)
        for batch in batches:
            positions = torch.as_tensor(batch, dtype=torch.long, device=self.X.device)
            batch_rows = self.rows[positions]
            yield self.X[batch_rows], self.Y[batch_rows]


def _args_for(recipe: Mapping[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        model="unebolt",
        nb_eegchan=26,
        nb_roi=64,
        drop=float(recipe["drop"]),
        drop_path=float(recipe["drop_path"]),
        attn_drop_rate=float(recipe["attn_drop_rate"]),
        use_mean_pooling=True,
        init_scale=float(recipe["init_scale"]),
        rel_pos_bias=False,
        abs_pos_emb=True,
        layer_scale_init_value=float(recipe["layer_scale_init_value"]),
        qkv_bias=False,
        pretrained_weights=str(
            "/data/neurogroup/mingyangjiang/EEGxPlore/LaBraM/checkpoints/labram-base.pth"
        ),
        train_test_mode="interscan",
        model_key="model|module",
        model_filter_name="student.",
        model_prefix="",
        opt="adamw",
        lr=float(recipe["lr"]),
        weight_decay=float(recipe["weight_decay"]),
        opt_eps=1e-8,
        opt_betas=None,
        momentum=0.9,
        layer_decay=float(recipe["layer_decay"]),
        min_lr=float(recipe["min_lr"]),
        warmup_epochs=int(recipe["warmup_epochs"]),
        warmup_steps=int(recipe["warmup_steps"]),
        weight_decay_end=recipe["weight_decay_end"],
        epochs=int(recipe["epochs"]),
        clip_grad=recipe["clip_grad"],
        batch_size=int(recipe["batch_size"]),
        update_freq=int(recipe["update_freq"]),
        labels_roi="full64",
        difumo_dim=64,
        dataset="VU",
    )


def _make_model_and_optimizer(mods, recipe: Mapping[str, Any], seed: int, device):
    seed_everything(seed)
    args = _args_for(recipe)
    model = mods["main"].get_models(args)
    if sha256_file(Path(args.pretrained_weights)) != LABRAM_CHECKPOINT_SHA256:
        raise ValueError("LaBraM checkpoint SHA-256 mismatch")
    mods["main"].initialize_encoder(model, args)
    model.to(device)
    if args.layer_decay < 1.0:
        num_layers = model.get_num_layers()
        assigner = mods["assigner_cls"](
            list(args.layer_decay ** (num_layers + 1 - i) for i in range(num_layers + 2))
        )
    else:
        assigner = None
    skip_weight_decay = model.no_weight_decay()
    optimizer_args = SimpleNamespace(
        opt=args.opt,
        lr=args.lr,
        weight_decay=args.weight_decay,
        opt_eps=args.opt_eps,
        opt_betas=args.opt_betas,
        momentum=args.momentum,
    )
    optimizer = mods["create_optimizer"](
        optimizer_args, model,
        skip_list=skip_weight_decay,
        get_num_layer=assigner.get_layer_id if assigner is not None else None,
        get_layer_scale=assigner.get_scale if assigner is not None else None,
    )
    return model, optimizer, args, assigner


def _param_norm(model: torch.nn.Module) -> float:
    total = 0.0
    with torch.no_grad():
        for p in model.parameters():
            total += float((p.detach().float() ** 2).sum().cpu())
    return math.sqrt(total)


def _training_scale_np(y_rows: np.ndarray):
    mean = y_rows.mean(axis=0)
    variance = y_rows.var(axis=0)
    if np.any(~np.isfinite(variance)) or np.any(variance <= 1e-12):
        raise ValueError("invalid U1 training target variance")
    return mean, variance


def predict_u1_rows(
    model: torch.nn.Module,
    data: Mapping[str, Any],
    rows: torch.Tensor,
    mods,
    batch_size: int = 128,
) -> np.ndarray:
    input_chans = mods["utils"].get_input_chans(VU_CH_NAMES)
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start:start + batch_size]
            x = data["X"][batch_rows].float() / 100.0
            if x.shape[1:] != (26, 3200):
                raise ValueError("unexpected U1 waveform shape")
            x = x.reshape(len(x), 26, 16, 200)
            out = model(x, input_chans=input_chans)
            if out.shape != (len(x), 64) or not torch.isfinite(out).all():
                raise ValueError("invalid U1 prediction")
            outputs.append(out.detach().float().cpu().numpy())
    result = np.concatenate(outputs, axis=0).astype(np.float64)
    if result.shape != (len(rows), 64):
        raise ValueError("U1 prediction support mismatch")
    return result


def evaluate_u1(
    model: torch.nn.Module,
    data: Mapping[str, Any],
    val_ids: Sequence[str],
    train_mean: np.ndarray,
    train_variance: np.ndarray,
    mods,
    batch_size: int = 128,
) -> dict[str, Any]:
    t1_core, _ = t1_modules()
    predictions = {}
    scan_rows = []
    for scan_id in val_ids:
        rows = _row_indices([scan_id], data["scan_index"])
        pred = predict_u1_rows(model, data, rows, mods, batch_size=batch_size)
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


def train_u1_model(
    data: Mapping[str, Any],
    fit_ids: Sequence[str],
    val_ids: Sequence[str],
    recipe: Mapping[str, Any],
    recipe_name: str,
    seed: int,
    epochs: int | None = None,
    log_prefix: str = "",
) -> dict[str, Any]:
    mods = _official()
    device = data["X"].device
    fit_rows = _row_indices(fit_ids, data["scan_index"])
    train_mean, train_variance = _training_scale_np(
        data["Y"][fit_rows].detach().cpu().numpy().astype(np.float64)
    )
    epochs = int(recipe["epochs"] if epochs is None else epochs)
    batch_size = int(recipe["batch_size"])
    update_freq = int(recipe["update_freq"])
    steps_per_epoch = len(fit_rows) // (batch_size * update_freq)
    if steps_per_epoch < 1:
        raise ValueError("no full U1 training batch")
    model, optimizer, args, assigner = _make_model_and_optimizer(
        mods, recipe, seed, device
    )
    param_norm_start = _param_norm(model)
    param_before = [p.detach().clone() for p in model.parameters()]
    criterion = mods["criterion_cls"](loss_weights={
        "mse": float(recipe["loss_mse_weight"]),
        "temporal": float(recipe["loss_temporal_weight"]),
        "roi": float(recipe["loss_roi_weight"]),
    })
    loss_scaler = mods["utils"].NativeScalerWithGradNormCount()
    lr_schedule = mods["utils"].cosine_scheduler(
        args.lr, args.min_lr, args.epochs, steps_per_epoch,
        warmup_epochs=args.warmup_epochs, warmup_steps=args.warmup_steps,
    )
    wd_end = args.weight_decay if args.weight_decay_end is None else args.weight_decay_end
    wd_schedule = mods["utils"].cosine_scheduler(
        args.weight_decay, wd_end, args.epochs, steps_per_epoch
    )
    loader = SupportBatchLoader(
        data["X"], data["Y"], fit_rows, batch_size=batch_size, shuffle=True
    )
    step_counter = [0]
    original_step = optimizer.step

    def counted_step(*args_, **kwargs_):
        step_counter[0] += 1
        return original_step(*args_, **kwargs_)

    optimizer.step = counted_step  # type: ignore[method-assign]
    curve = []
    tick = time.monotonic()
    for epoch in range(epochs):
        train_stats = mods["engine"].train_one_epoch(
            model, criterion, loader, optimizer, device, epoch, loss_scaler,
            args.clip_grad, None, log_writer=None,
            start_steps=epoch * steps_per_epoch,
            lr_schedule_values=lr_schedule, wd_schedule_values=wd_schedule,
            num_training_steps_per_epoch=steps_per_epoch,
            update_freq=update_freq, ch_names=VU_CH_NAMES,
            is_binary=False, spec_chan=None,
        )
        validation = evaluate_u1(
            model, data, val_ids, train_mean, train_variance, mods
        )
        macro = validation["macro"]
        row = {
            "epoch": epoch + 1,
            "optimizer_step": int(step_counter[0]),
            "train_loss": float(train_stats.get("loss", float("nan"))),
            "train_corr": float(train_stats.get("corr", float("nan"))),
            "train_lr": float(train_stats.get("lr", float("nan"))),
            "train_grad_norm": float(train_stats.get("grad_norm", float("nan"))),
            "param_norm": _param_norm(model),
            "val_normalized_mse": float(macro["normalized_mse"]),
            "val_mse": float(macro["mse"]),
            "val_pearson_r": float(macro["pearson_r"]),
            "val_r2_evaluation_mean": float(macro["r2_evaluation_mean"]),
            "val_r2_training_mean": float(macro["r2_training_mean"]),
        }
        curve.append(row)
        print(
            f"{log_prefix} U1 {recipe_name} seed={seed} epoch={epoch + 1}/{epochs} "
            f"steps={step_counter[0]} train_loss={row['train_loss']:.5f} "
            f"val_nmse={row['val_normalized_mse']:.5f} "
            f"val_r={row['val_pearson_r']:.4f}",
            flush=True,
        )
    delta_sq = sum(
        float(((p.detach().float() - before.float()) ** 2).sum().cpu())
        for p, before in zip(model.parameters(), param_before)
    )
    return {
        "model": model,
        "optimizer": optimizer,
        "curve": curve,
        "epochs": epochs,
        "optimizer_steps": int(step_counter[0]),
        "steps_per_epoch": steps_per_epoch,
        "train_mean": train_mean,
        "train_variance": train_variance,
        "param_norm_start": param_norm_start,
        "param_norm_end": _param_norm(model),
        "parameter_delta_l2": math.sqrt(delta_sq),
        "final_validation": validation,
        "elapsed_seconds": time.monotonic() - tick,
        "best_epoch": int(min(
            curve, key=lambda row: (row["val_normalized_mse"], row["epoch"])
        )["epoch"]),
        "best_val_nmse": float(min(row["val_normalized_mse"] for row in curve)),
        "recipe": dict(recipe),
        "recipe_name": recipe_name,
        "seed": seed,
        "layer_decay_values": assigner.values if assigner is not None else None,
    }


def run_inner_selection_u1(
    data: Mapping[str, Any],
    out_dir: Path,
    recipes: Sequence[str] | None = None,
) -> dict[str, Any]:
    recipes = list(U1_RECIPES if recipes is None else recipes)
    folds = outer_folds()
    curves: dict[str, dict[str, dict[str, list[dict]]]] = {}
    fold_selections: dict[str, dict[str, Any]] = {}
    for fold_index, (fit_ids, _val_ids) in enumerate(folds):
        inner_folds = inner_three_folds(fit_ids)
        for recipe_name in recipes:
            recipe = U1_RECIPES[recipe_name]
            fold_curves = []
            for inner_index, (inner_fit_ids, inner_val_ids) in enumerate(inner_folds):
                result = train_u1_model(
                    data, inner_fit_ids, inner_val_ids, recipe, recipe_name,
                    seed=12345, log_prefix=f"inner f{fold_index} i{inner_index}"
                )
                fold_curves.append({
                    "inner_fit_scans": list(inner_fit_ids),
                    "inner_val_scans": list(inner_val_ids),
                    "curve": result["curve"],
                    "optimizer_steps": result["optimizer_steps"],
                    "parameter_delta_l2": result["parameter_delta_l2"],
                    "elapsed_seconds": result["elapsed_seconds"],
                    "recipe_name": recipe_name,
                })
            curves.setdefault(str(fold_index), {})[recipe_name] = {
                "inner_folds": fold_curves,
            }
        fold_rows = []
        for recipe_name in recipes:
            max_epochs = U1_RECIPES[recipe_name]["epochs"]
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
            raise ValueError(f"U1 inner selection fold {fold_index} produced no complete scores")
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
        raise ValueError("U1 inner selection did not cover every outer fold")
    selection = {
        "schema": "d1-u1-inner-selection-v1",
        "arm": "U1",
        "selection_seed": 12345,
        "inner_split": "deterministic three participant-grouped folds from inner_three_folds",
        "recipes": recipes,
        "selection_scope": "per_outer_fold",
        "folds": fold_selections,
        "curves": curves,
    }
    write_json(out_dir / "U1-selection.json", selection)
    return selection


def run_outer_u1(
    data: Mapping[str, Any],
    out_dir: Path,
    selection: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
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
        recipe = U1_RECIPES[selected_recipe]
        result = train_u1_model(
            data, fit_ids, val_ids, recipe, selected_recipe, seed=seed,
            epochs=selected_epoch, log_prefix=f"outer f{fold_index}"
        )
        validation = result["final_validation"]
        pred_path = pred_dir / f"U1-seed{seed}-fold{fold_index}-predictions.npz"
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
            "parameter_delta_l2": result["parameter_delta_l2"],
            "elapsed_seconds": result["elapsed_seconds"],
            "best_epoch": result["best_epoch"],
            "best_val_nmse": result["best_val_nmse"],
            "layer_decay_values": result["layer_decay_values"],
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
            f"U1 seed={seed} fold={fold_index} nmse="
            f"{records[str(fold_index)]['validation_participant_macro_nmse']:.6f}",
            flush=True,
        )
    macro = t1_core.participant_macro(scan_rows)
    payload = {
        "schema": "d1-u1-outer-result-v1",
        "arm": "U1",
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
        "selection_file": "U1-selection.json",
        "selection_sha256": sha256_file(out_dir / "U1-selection.json"),
    }
    write_json(out_dir / f"U1-seed{seed}-results.json", payload)
    return payload

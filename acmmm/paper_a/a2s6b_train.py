"""A2-S6B Task 1: train capacity-matched neural fusion architectures with inner selection."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acmmm.paper_a import a2s6b_common as c
from acmmm.paper_a import a2s6b_core as core
from acmmm.paper_a import a2s6b_models as M


def _group_val_nll_torch(logits: torch.Tensor, y: torch.Tensor, codes: torch.Tensor,
                         counts: torch.Tensor) -> float:
    losses = F.cross_entropy(logits, y, reduction="none")
    sums = torch.zeros(counts.numel(), dtype=torch.float64, device=logits.device)
    sums.scatter_add_(0, codes, losses.double())
    return float((sums / counts.double()).mean().item())


def train_supervised(arch: str, spec: dict[str, Any],
                     Z1tr: np.ndarray, Z2tr: np.ndarray, ytr: np.ndarray,
                     hp: tuple[float, float], seed: int, *, epochs: int,
                     val_data: dict[str, Any] | None, max_epochs: int, patience: int,
                     device: torch.device) -> dict[str, Any]:
    lr, wd = float(hp[0]), float(hp[1])
    model = M.build_model(arch, spec, int(seed), device)
    x1 = torch.as_tensor(Z1tr, dtype=torch.float32, device=device)
    x2 = torch.as_tensor(Z2tr, dtype=torch.float32, device=device)
    y = torch.as_tensor(ytr, dtype=torch.int64, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.CrossEntropyLoss()
    best_val = float("inf"); best_epoch = 0; best_state = None; first_loss = None; final_loss = None
    if val_data is not None:
        vx1 = torch.as_tensor(val_data["Z1"], dtype=torch.float32, device=device)
        vx2 = torch.as_tensor(val_data["Z2"], dtype=torch.float32, device=device)
        vy = torch.as_tensor(val_data["y"], dtype=torch.int64, device=device)
        vcodes = torch.as_tensor(val_data["codes"], dtype=torch.int64, device=device)
        vcounts = torch.as_tensor(val_data["counts"], dtype=torch.float64, device=device)
        loops = int(max_epochs); stop_epochs = int(epochs)
    else:
        loops = int(epochs); stop_epochs = int(epochs)
    for ep in range(1, loops + 1):
        model.train(); opt.zero_grad(set_to_none=True)
        logits = model(x1, x2)
        loss = lossf(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite training loss {arch} ep{ep}")
        loss.backward(); opt.step()
        lv = float(loss.detach().cpu().item())
        if first_loss is None:
            first_loss = lv
        final_loss = lv
        if val_data is not None:
            model.eval()
            with torch.no_grad():
                vlog = model(vx1, vx2)
                vnll = _group_val_nll_torch(vlog, vy, vcodes, vcounts)
            if vnll < best_val - 1e-12:
                best_val = vnll; best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep - best_epoch >= int(patience):
                break
    if val_data is not None:
        if best_state is not None:
            model.load_state_dict(best_state)
        return {"model": model, "best_epoch": int(best_epoch), "best_val_nll": float(best_val),
                "first_train_loss": float(first_loss), "final_train_loss": float(final_loss),
                "epochs_ran": int(ep), "selected_epochs": int(best_epoch)}
    return {"model": model, "best_epoch": int(epochs), "best_val_nll": None,
            "first_train_loss": float(first_loss), "final_train_loss": float(final_loss),
            "epochs_ran": int(epochs), "selected_epochs": int(epochs)}


def train_d4(spec: dict[str, Any], Z1tr: np.ndarray, Z2tr: np.ndarray, target_tr: np.ndarray,
             hp: tuple[float, float], seed: int, *, epochs: int,
             val_data: dict[str, Any] | None, max_epochs: int, patience: int,
             device: torch.device) -> dict[str, Any]:
    """Fit nonlinear additive architecture to frozen centered teacher logits (MSE, no labels)."""
    lr, wd = float(hp[0]), float(hp[1])
    model = M.build_model("ADD", spec, int(seed), device)
    x1 = torch.as_tensor(Z1tr, dtype=torch.float32, device=device)
    x2 = torch.as_tensor(Z2tr, dtype=torch.float32, device=device)
    tgt = torch.as_tensor(target_tr, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best_val = float("inf"); best_epoch = 0; best_state = None; first_loss = None; final_loss = None
    if val_data is not None:
        vx1 = torch.as_tensor(val_data["Z1"], dtype=torch.float32, device=device)
        vx2 = torch.as_tensor(val_data["Z2"], dtype=torch.float32, device=device)
        vt = torch.as_tensor(val_data["target"], dtype=torch.float32, device=device)
        vcodes = torch.as_tensor(val_data["codes"], dtype=torch.int64, device=device)
        vcounts = torch.as_tensor(val_data["counts"], dtype=torch.float64, device=device)
        loops = int(max_epochs)
    else:
        loops = int(epochs)
    for ep in range(1, loops + 1):
        model.train(); opt.zero_grad(set_to_none=True)
        out = M.center_logits(model(x1, x2))
        loss = F.mse_loss(out, tgt)
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite D4 loss ep{ep}")
        loss.backward(); opt.step()
        lv = float(loss.detach().cpu().item())
        if first_loss is None:
            first_loss = lv
        final_loss = lv
        if val_data is not None:
            model.eval()
            with torch.no_grad():
                vout = M.center_logits(model(vx1, vx2))
                per_row = torch.mean((vout - vt) ** 2, dim=1).double()
                sums = torch.zeros(vcounts.numel(), dtype=torch.float64, device=device)
                sums.scatter_add_(0, vcodes, per_row)
                vmse = float((sums / vcounts).mean().item())
            if vmse < best_val - 1e-12:
                best_val = vmse; best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep - best_epoch >= int(patience):
                break
    if val_data is not None:
        if best_state is not None:
            model.load_state_dict(best_state)
        return {"model": model, "best_epoch": int(best_epoch), "best_val_mse": float(best_val),
                "first_train_loss": float(first_loss), "final_train_loss": float(final_loss),
                "epochs_ran": int(ep), "selected_epochs": int(best_epoch)}
    return {"model": model, "best_epoch": int(epochs), "best_val_mse": None,
            "first_train_loss": float(first_loss), "final_train_loss": float(final_loss),
            "epochs_ran": int(epochs), "selected_epochs": int(epochs)}


def _eval_logits(model: nn.Module, Z1: np.ndarray, Z2: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        z1 = torch.as_tensor(Z1, dtype=torch.float32, device=device)
        z2 = torch.as_tensor(Z2, dtype=torch.float32, device=device)
        eta = M.center_logits(model(z1, z2))
    return eta.detach().cpu().numpy().astype(np.float64)


def main() -> None:
    t0 = time.time()
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = c.read_json(c.config_path())
    freeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_PROTOCOL_FREEZE_RECEIPT.json")
    if freeze.get("status") != "A2S6B_PROTOCOL_FROZEN_BEFORE_TRAINING_OR_PROJECTION_OUTCOMES" or not freeze.get("all_checks_passed"):
        raise RuntimeError("A2-S6B protocol freeze not verified")
    if c.sha_file(c.config_path()) != freeze["frozen_config_sha256"]:
        raise RuntimeError("A2-S6B config hash mismatch")
    splits = c.read_json(c.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
    stage = c.stage()
    model_dir = stage / "models_v1/supervised"; model_dir.mkdir(parents=True, exist_ok=True)
    logit_dir = stage / "experiments_v1/supervised_logits"; logit_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = stage / "experiments_v1/supervised_meta"; meta_dir.mkdir(parents=True, exist_ok=True)
    max_epochs = int(cfg["training"]["max_epochs"]); patience = int(cfg["training"]["early_stop_patience"])
    hp_grid = [tuple(float(v) for v in x) for x in cfg["training"]["hp_grid"]]
    init_seeds = [int(x) for x in cfg["design"]["init_seeds"]]
    inner_seed = int(cfg["training"]["inner_selection_seed"])
    data_cache: dict[str, dict[str, Any]] = {}
    for task in c.DATASET_TASKS:
        data_cache[task] = core.load_task_data(task)
    selection_records: list[dict[str, Any]] = []
    outer_records: list[dict[str, Any]] = []
    for task in c.DATASET_TASKS:
        d = data_cache[task]; X1 = d["X1"]; X2 = d["X2"]; y_all = d["y"]; gs_all = d["groups"].astype(str)
        for dim in c.DIMS:
            spec = core_spec = cfg["architectures"]["architecture_specs"][f"d{dim}_K{int(d['K'])}"]
            for fold in range(c.OUTER_FOLDS):
                sf = splits["datasets"][task]["outer_folds"][fold]
                tr_idx, ev_idx, inner = core.fold_indices(d, sf)
                Z1tr, Z1ev, Z2tr, Z2ev, _ = core.preprocess_outer(X1, X2, tr_idx, ev_idx, int(dim))
                ytr = y_all[tr_idx]; yev = y_all[ev_idx]
                # Cache inner preprocessed arrays per fold (training-only within each inner fold).
                inner_data = []
                for inf in inner:
                    iZ1tr, iZ1va, iZ2tr, iZ2va, _ = core.preprocess_outer(
                        X1, X2, inf["train_idx"], inf["val_idx"], int(dim))
                    _, vcodes, vcounts = core.group_codes_from_names(gs_all[inf["val_idx"]])
                    inner_data.append({
                        "fold": inf["fold"], "Z1tr": iZ1tr, "Z2tr": iZ2tr, "ytr": y_all[inf["train_idx"]],
                        "Z1va": iZ1va, "Z2va": iZ2va, "yva": y_all[inf["val_idx"]],
                        "vcodes": vcodes, "vcounts": vcounts,
                    })
                for arch in M.ARCHS:
                    key_base = f"{task}__d{dim}__f{fold}__{arch}"
                    # inner selection once per fold/arch using canonical seed
                    sel_details = []; best_mean = float("inf"); best_hp = None; best_epochs_list = None; best_fold_vals = None
                    for hp in hp_grid:
                        fold_best_vals = []; fold_best_epochs = []
                        for idata in inner_data:
                            val_data = {"Z1": idata["Z1va"], "Z2": idata["Z2va"], "y": idata["yva"],
                                        "codes": idata["vcodes"], "counts": idata["vcounts"]}
                            r = train_supervised(arch, spec, idata["Z1tr"], idata["Z2tr"], idata["ytr"],
                                                 hp, inner_seed, epochs=0, val_data=val_data,
                                                 max_epochs=max_epochs, patience=patience, device=device)
                            fold_best_vals.append(r["best_val_nll"]); fold_best_epochs.append(r["best_epoch"])
                        mean_val = float(np.mean(fold_best_vals))
                        rec = {"lr": float(hp[0]), "weight_decay": float(hp[1]),
                               "fold_best_val_nll": [float(v) for v in fold_best_vals],
                               "fold_best_epochs": [int(v) for v in fold_best_epochs],
                               "mean_val_nll": mean_val}
                        sel_details.append(rec)
                        if mean_val < best_mean - 1e-12:
                            best_mean = mean_val; best_hp = hp
                            best_epochs_list = fold_best_epochs; best_fold_vals = fold_best_vals
                    selected_epochs = max(1, int(round(float(np.mean(best_epochs_list)))))
                    sel_rec = {"task": task, "dim": int(dim), "fold": int(fold), "arch": arch,
                               "selected_lr": float(best_hp[0]), "selected_weight_decay": float(best_hp[1]),
                               "selected_epochs": int(selected_epochs), "mean_inner_val_nll": float(best_mean),
                               "inner_fold_best_epochs": [int(x) for x in best_epochs_list],
                               "inner_fold_best_val_nll": [float(x) for x in best_fold_vals],
                               "grid": sel_details}
                    selection_records.append(sel_rec)
                    tmp_sel = meta_dir / f"{key_base}__selection.json"
                    c.write_json(tmp_sel, sel_rec)
                    # outer refits for three initialization seeds
                    for seed in init_seeds:
                        key = f"{key_base}__s{seed}"
                        model_path = model_dir / f"{key}.pt"
                        logits_path = logit_dir / f"{key}.npy"
                        meta_path = meta_dir / f"{key}__model.json"
                        if model_path.is_file() and logits_path.is_file() and meta_path.is_file():
                            mm = c.read_json(meta_path)
                            if (mm.get("status") == "complete" and mm.get("freeze_hash") == freeze["frozen_config_sha256"]
                                    and mm.get("weight_sha256") == c.sha_file(model_path)
                                    and mm.get("logits_sha256") == c.sha_file(logits_path)):
                                outer_records.append(mm)
                                continue
                        # Ensure init model construction starts exactly at seed; trainer builds model itself.
                        r = train_supervised(arch, spec, Z1tr, Z2tr, ytr, tuple(best_hp), int(seed),
                                             epochs=int(selected_epochs), val_data=None, max_epochs=int(selected_epochs),
                                             patience=0, device=device)
                        model = r["model"]
                        # Save fp32 state dict on CPU (private). Drop optimizer; model small.
                        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                        torch.save(state, model_path)
                        eta = _eval_logits(model, Z1ev, Z2ev, device)
                        np.save(logits_path, eta.astype(np.float32))
                        mm = {
                            "status": "complete", "task": task, "dim": int(dim), "fold": int(fold),
                            "seed": int(seed), "arch": arch, "K": int(d["K"]),
                            "n_train": int(tr_idx.size), "n_eval": int(ev_idx.size),
                            "selected_lr": float(best_hp[0]), "selected_weight_decay": float(best_hp[1]),
                            "selected_epochs": int(selected_epochs),
                            "param_count": int(M.param_count(model)),
                            "first_train_loss": float(r["first_train_loss"]),
                            "final_train_loss": float(r["final_train_loss"]),
                            "freeze_hash": freeze["frozen_config_sha256"],
                            "weight_sha256": c.sha_file(model_path),
                            "logits_sha256": c.sha_file(logits_path),
                            "eval_indices_sha256": c.arr_sha(ev_idx.astype(np.int64)),
                        }
                        c.write_json(meta_path, mm); outer_records.append(mm)
                    print(json.dumps({"trained": key_base, "selected_hp": [float(best_hp[0]), float(best_hp[1])],
                                      "selected_epochs": selected_epochs, "device": str(device)}), flush=True)

    all_cases = len(c.DATASET_TASKS) * len(c.DIMS) * c.OUTER_FOLDS * len(M.ARCHS)
    all_outer = all_cases * len(init_seeds)
    checks = {
        "all_selection_cases": len(selection_records) == all_cases,
        "all_outer_models": len(outer_records) == all_outer,
        "all_outer_complete": all(x.get("status") == "complete" for x in outer_records),
        "capacity_deviation_within_10pct": all(
            abs(v) <= 0.10 for cell in cfg["architectures"]["architecture_specs"].values()
            for k, v in cell["relative_param_deviation"].items() if k != "ADD"),
        "convergence_finite": all(math.isfinite(float(x["final_train_loss"])) for x in outer_records),
        "initialization_seed_count": len(init_seeds) == 3,
    }
    ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s6b_architecture_training_receipt_v1",
        "status": "A2S6B_ARCHITECTURES_TRAINED" if ok else "A2S6B_ARCHITECTURE_TRAINING_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": c.sha_file(c.config_path()),
        "protocol_freeze_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S6B_PROTOCOL_FREEZE_RECEIPT.json"),
        "device": str(device), "architecture_specs": cfg["architectures"]["architecture_specs"],
        "selection_cases": len(selection_records), "outer_model_cases": len(outer_records),
        "init_seeds": init_seeds, "hp_grid": [list(map(float, x)) for x in hp_grid],
        "max_epochs": max_epochs, "early_stop_patience": patience,
        "all_checks_passed": ok, "checks": checks,
        "selection_records": selection_records,
        "outer_model_records": outer_records,
        "private_model_count": len(outer_records),
        "private_model_manifest_sha256": c.canon(sorted(
            (x["task"], x["dim"], x["fold"], x["seed"], x["arch"], x["weight_sha256"]) for x in outer_records)),
        "training_wall_s": float(time.time() - t0),
        "stop_boundary": cfg["stop_boundary"],
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S6B_ARCHITECTURE_TRAINING_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "selection": len(selection_records), "outer": len(outer_records),
                      "checks": checks, "wall_s": receipt["training_wall_s"], "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

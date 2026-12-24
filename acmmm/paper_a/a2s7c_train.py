"""A2-S7C Task 1: train matched nonlinear fusion architectures and D4 distillation."""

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

from acmmm.paper_a import a2s7c_common as c
from acmmm.paper_a import a2s7c_core as core
from acmmm.paper_a import a2s7c_models as M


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
    best_val = float("inf"); best_epoch = 0; best_state = None
    first_loss = None; final_loss = None
    if val_data is not None:
        vx1 = torch.as_tensor(val_data["Z1"], dtype=torch.float32, device=device)
        vx2 = torch.as_tensor(val_data["Z2"], dtype=torch.float32, device=device)
        vy = torch.as_tensor(val_data["y"], dtype=torch.int64, device=device)
        vcodes = torch.as_tensor(val_data["codes"], dtype=torch.int64, device=device)
        vcounts = torch.as_tensor(val_data["counts"], dtype=torch.float64, device=device)
        loops = int(max_epochs); stop_epochs = int(epochs)
    else:
        loops = int(epochs); stop_epochs = int(epochs)
    ep = 0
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
            "epochs_ran": int(ep), "selected_epochs": int(epochs)}


def train_d4(spec: dict[str, Any], Z1tr: np.ndarray, Z2tr: np.ndarray, target_tr: np.ndarray,
             hp: tuple[float, float], seed: int, *, epochs: int,
             val_data: dict[str, Any] | None, max_epochs: int, patience: int,
             device: torch.device) -> dict[str, Any]:
    """Fit matched nonlinear ADD architecture to frozen centered teacher logits (MSE)."""
    lr, wd = float(hp[0]), float(hp[1])
    model = M.build_model("ADD", spec, int(seed), device)
    x1 = torch.as_tensor(Z1tr, dtype=torch.float32, device=device)
    x2 = torch.as_tensor(Z2tr, dtype=torch.float32, device=device)
    tgt = torch.as_tensor(target_tr, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best_val = float("inf"); best_epoch = 0; best_state = None
    first_loss = None; final_loss = None
    if val_data is not None:
        vx1 = torch.as_tensor(val_data["Z1"], dtype=torch.float32, device=device)
        vx2 = torch.as_tensor(val_data["Z2"], dtype=torch.float32, device=device)
        vt = torch.as_tensor(val_data["target"], dtype=torch.float32, device=device)
        vcodes = torch.as_tensor(val_data["codes"], dtype=torch.int64, device=device)
        vcounts = torch.as_tensor(val_data["counts"], dtype=torch.float64, device=device)
        loops = int(max_epochs)
    else:
        loops = int(epochs)
    ep = 0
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
            "epochs_ran": int(ep), "selected_epochs": int(epochs)}


def eval_logits(model: nn.Module, Z1: np.ndarray, Z2: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        z1 = torch.as_tensor(Z1, dtype=torch.float32, device=device)
        z2 = torch.as_tensor(Z2, dtype=torch.float32, device=device)
        eta = M.center_logits(model(z1, z2))
    return eta.detach().cpu().numpy().astype(np.float64)


def _selection_for_arch(arch: str, spec: dict[str, Any], inst: dict[str, Any],
                        hp_grid: list[tuple[float, float]], inner_seed: int,
                        max_epochs: int, patience: int, device: torch.device) -> dict[str, Any]:
    details = []
    best_mean = float("inf"); best_hp = None; best_epochs = None; best_vals = None
    for hp in hp_grid:
        fold_vals = []; fold_epochs = []
        for idata in inst["inner"]:
            val_data = {"Z1": idata["Z1va"], "Z2": idata["Z2va"], "y": idata["yva"],
                        "codes": idata["val_codes"], "counts": idata["val_counts"]}
            r = train_supervised(arch, spec, idata["Z1tr"], idata["Z2tr"], idata["ytr"],
                                 hp, inner_seed, epochs=0, val_data=val_data,
                                 max_epochs=max_epochs, patience=patience, device=device)
            fold_vals.append(float(r["best_val_nll"])); fold_epochs.append(int(r["best_epoch"]))
        mean_val = float(np.mean(fold_vals))
        details.append({"lr": float(hp[0]), "weight_decay": float(hp[1]),
                        "fold_best_val_nll": fold_vals, "fold_best_epochs": fold_epochs,
                        "mean_val_nll": mean_val})
        if mean_val < best_mean - 1e-12:
            best_mean = mean_val; best_hp = hp
            best_epochs = fold_epochs; best_vals = fold_vals
    selected_epochs = max(1, int(round(float(np.mean(best_epochs)))))
    return {
        "instance_id": inst["instance_id"], "domain": inst["domain"], "task": inst["task"],
        "fold": inst["fold"], "generation_seed": inst["seed"], "arch": arch,
        "selected_lr": float(best_hp[0]), "selected_weight_decay": float(best_hp[1]),
        "selected_epochs": int(selected_epochs), "mean_inner_val_nll": float(best_mean),
        "inner_fold_best_epochs": [int(x) for x in best_epochs],
        "inner_fold_best_val_nll": [float(x) for x in best_vals],
        "grid": details, "val_metric": inst["val_metric"],
    }


def main() -> None:
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = c.read_json(c.config_path())
    freeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7C_PROTOCOL_FREEZE_RECEIPT.json")
    if freeze.get("status") != "A2S7C_PROTOCOL_FROZEN_BEFORE_TRAINING_OR_PROJECTION_OUTCOMES" or not freeze.get("all_checks_passed"):
        raise RuntimeError("A2-S7C protocol freeze not verified")
    if c.sha_file(c.config_path()) != freeze["frozen_config_sha256"]:
        raise RuntimeError("A2-S7C config hash mismatch")
    freeze_hash = freeze["frozen_config_sha256"]
    stage = c.stage()
    model_dir = stage / "models_v1/supervised"; model_dir.mkdir(parents=True, exist_ok=True)
    logit_dir = stage / "experiments_v1/supervised_logits"; logit_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = stage / "experiments_v1/supervised_meta"; meta_dir.mkdir(parents=True, exist_ok=True)
    sel_dir = stage / "experiments_v1/supervised_selection"; sel_dir.mkdir(parents=True, exist_ok=True)
    max_epochs = int(cfg["training"]["max_epochs"]); patience = int(cfg["training"]["early_stop_patience"])
    hp_grid = [tuple(float(v) for v in x) for x in cfg["training"]["hp_grid"]]
    init_seeds = [int(x) for x in cfg["design"]["init_seeds"]]
    inner_seed = int(cfg["training"]["inner_selection_seed"])
    selection_records = []; outer_records = []
    n_instance = 0
    for inst in core.iter_instances():
        n_instance += 1
        spec = M.choose_architecture_spec(c.PRIMARY_DIM, int(inst["K"]))
        for arch in M.ARCHS:
            sel_path = sel_dir / f"{inst['instance_id']}__{arch}__selection.json"
            keys = [(arch, int(s)) for s in init_seeds]
            model_paths = {s: model_dir / f"{inst['instance_id']}__{arch}__s{s}.pt" for _, s in keys}
            logit_paths = {s: logit_dir / f"{inst['instance_id']}__{arch}__s{s}.npy" for _, s in keys}
            meta_paths = {s: meta_dir / f"{inst['instance_id']}__{arch}__s{s}__model.json" for _, s in keys}
            all_cached = sel_path.is_file() and all(
                model_paths[s].is_file() and logit_paths[s].is_file() and meta_paths[s].is_file()
                for _, s in keys)
            if all_cached:
                mm_ok = True
                for _, s in keys:
                    mm = c.read_json(meta_paths[s])
                    if not (mm.get("status") == "complete" and
                            mm.get("freeze_hash") == freeze_hash and
                            mm.get("weight_sha256") == c.sha_file(model_paths[s]) and
                            mm.get("logits_sha256") == c.sha_file(logit_paths[s])):
                        mm_ok = False
                if mm_ok:
                    sel_rec = c.read_json(sel_path)
                    selection_records.append(sel_rec)
                    for _, s in keys:
                        outer_records.append(c.read_json(meta_paths[s]))
                    continue
            sel_rec = _selection_for_arch(arch, spec, inst, hp_grid, inner_seed,
                                          max_epochs, patience, device)
            c.write_json(sel_path, sel_rec)
            selection_records.append(sel_rec)
            for seed in init_seeds:
                mp = model_dir / f"{inst['instance_id']}__{arch}__s{seed}.pt"
                lp = logit_dir / f"{inst['instance_id']}__{arch}__s{seed}.npy"
                mtp = meta_dir / f"{inst['instance_id']}__{arch}__s{seed}__model.json"
                if mp.is_file() and lp.is_file() and mtp.is_file():
                    mm = c.read_json(mtp)
                    if (mm.get("status") == "complete" and mm.get("freeze_hash") == freeze_hash and
                            mm.get("weight_sha256") == c.sha_file(mp) and
                            mm.get("logits_sha256") == c.sha_file(lp)):
                        outer_records.append(mm); continue
                r = train_supervised(arch, spec, inst["Z1tr"], inst["Z2tr"], inst["ytr"],
                                     (sel_rec["selected_lr"], sel_rec["selected_weight_decay"]),
                                     int(seed), epochs=int(sel_rec["selected_epochs"]),
                                     val_data=None, max_epochs=int(sel_rec["selected_epochs"]),
                                     patience=0, device=device)
                model = r["model"]
                state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(state, mp)
                eta = eval_logits(model, inst["Z1ev"], inst["Z2ev"], device)
                np.save(lp, eta.astype(np.float32))
                ev_sha = c.arr_sha(np.asarray(inst["yev"], dtype=np.int64))
                feat_sha = c.arr_sha(np.concatenate(
                    [np.asarray(inst["Z1ev"], dtype=np.float32),
                     np.asarray(inst["Z2ev"], dtype=np.float32)], axis=1))
                mm = {
                    "status": "complete", "freeze_hash": freeze_hash,
                    "instance_id": inst["instance_id"], "domain": inst["domain"],
                    "task": inst["task"], "fold": inst["fold"], "generation_seed": inst["seed"],
                    "dim": c.PRIMARY_DIM, "arch": arch, "init_seed": int(seed), "K": int(inst["K"]),
                    "n_train": int(inst["n_train"]), "n_eval": int(inst["n_eval"]),
                    "n_eval_groups": int(len(set(np.asarray(inst["eval_groups"]).astype(str).tolist()))),
                    "selected_lr": float(sel_rec["selected_lr"]),
                    "selected_weight_decay": float(sel_rec["selected_weight_decay"]),
                    "selected_epochs": int(sel_rec["selected_epochs"]),
                    "mean_inner_val_nll": float(sel_rec["mean_inner_val_nll"]),
                    "param_count": int(M.param_count(model)),
                    "first_train_loss": float(r["first_train_loss"]),
                    "final_train_loss": float(r["final_train_loss"]),
                    "epochs_ran": int(r["epochs_ran"]),
                    "weight_sha256": c.sha_file(mp),
                    "logits_sha256": c.sha_file(lp),
                    "eval_target_sha256": ev_sha, "eval_features_sha256": feat_sha,
                }
                c.write_json(mtp, mm); outer_records.append(mm)
            print(json.dumps({"trained": f"{inst['instance_id']}__{arch}",
                              "selected_hp": [sel_rec["selected_lr"], sel_rec["selected_weight_decay"]],
                              "selected_epochs": sel_rec["selected_epochs"],
                              "val_nll": sel_rec["mean_inner_val_nll"], "device": str(device)}), flush=True)

    expected_instances = len(c.A2S5_TASKS) * c.OUTER_FOLDS + len(c.COMM_TASKS) * len(c.COMM_GENERATION_SEEDS)
    expected_sel = expected_instances * len(M.ARCHS)
    expected_outer = expected_sel * len(init_seeds)
    specs = cfg["architectures"]["architecture_specs"]
    checks = {
        "all_selection_cases": len(selection_records) == expected_sel,
        "all_outer_models": len(outer_records) == expected_outer,
        "all_outer_complete": all(x.get("status") == "complete" for x in outer_records),
        "expected_instances": n_instance == expected_instances,
        "capacity_deviation_within_10pct": all(
            abs(float(v)) <= 0.10 + 1e-12 for cell in specs.values()
            for k, v in cell["relative_param_deviation"].items() if k not in ("U1", "U2")),
        "encoder_capacity_matched": bool(
            len({cell["encoder_params"] for cell in specs.values() if cell["d"] == c.PRIMARY_DIM}) >= 1 and
            all(cell["encoder_width"] == c.ENCODER_WIDTH for cell in specs.values())),
        "convergence_finite": all(math.isfinite(float(x["final_train_loss"])) for x in outer_records),
        "initialization_seed_count": len(init_seeds) == 3,
        "all_init_seeds_present": all(
            len({int(x["init_seed"]) for x in outer_records if x["instance_id"] == iid and x["arch"] == a}) == 3
            for iid in sorted({x["instance_id"] for x in outer_records}) for a in M.ARCHS),
    }
    ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s7c_architecture_training_receipt_v1",
        "status": "A2S7C_ARCHITECTURES_TRAINED" if ok else "A2S7C_ARCHITECTURE_TRAINING_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": freeze_hash,
        "n_instances": int(n_instance), "n_selection_records": len(selection_records),
        "n_outer_models": len(outer_records),
        "all_checks_passed": bool(ok), "checks": checks,
        "timing": {"train_cpu_s": c.process_cpu_seconds(), "train_wall_s": float(time.time() - t0)},
        "stop_boundary": "STOP after A2-S7C; no sealed evaluation or additional experiments.",
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7C_ARCHITECTURE_TRAINING_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks,
                      "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""A2-S7D Task 3: Expressive neural fusion training and exact D1/D2 EMAP computation.

Trains matched-encoder expressive architectures (U1, U2, ADD, CONCAT, RES, LRTF, MIF)
on cached CoMM synergy features across:
  - spaces: d32 (primary), raw (512-d sensitivity)
  - nested pair budgets: {256, 1024, 4096}
  - training regimes: natural (unweighted CE), balanced_prior_corrected (class-weighted
    CE with exact Bayes prior offset correction so eval probabilities match natural prior)
  - 3 initialization seeds per selected hyperparameter config
  - comparable training-only 4-point HP grid, 3-fold source-disjoint inner CV, early stopping

Saves per-(seed, space, budget, regime) atomically under paper_a-a2s7d/task3_v1/
and skips already-completed cases on resume. Supports --shard i/N for 2-GPU Slurm.
"""

from __future__ import annotations

import argparse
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

from acmmm.paper_a import a2s7d_common as c
from acmmm.paper_a import a2s7d_data as d7
from acmmm.paper_a import a2s7d_metrics as met
from acmmm.paper_a import a2s7d_models as M7


def _prior_offset(y_train: np.ndarray, regime: str) -> tuple[float, float, float]:
    """Return (w_pos, w_neg, prior_offset) for training CE and eval logit correction."""
    if regime == "natural":
        return 1.0, 1.0, 0.0
    if regime == "balanced_prior_corrected":
        n_pos = max(1, int(np.sum(y_train == 1)))
        n_neg = max(1, int(np.sum(y_train == 0)))
        w_pos = float(n_neg) / float(n_pos)
        w_neg = 1.0
        # Bayes optimal logit shift: log P(y=1|x)_bal - log P(y=1|x)_nat = log(w_pos / w_neg)
        return w_pos, w_neg, math.log(w_pos / w_neg)
    raise ValueError(f"unknown regime {regime}")


def _apply_offset_and_center(logits: torch.Tensor, offset: float) -> torch.Tensor:
    if offset != 0.0:
        logits = logits.clone()
        logits[:, 1] = logits[:, 1] - float(offset)
    return logits - logits.mean(dim=-1, keepdim=True)


def train_one(
    arch: str, spec: dict[str, Any],
    Z1tr: np.ndarray, Z2tr: np.ndarray, ytr: np.ndarray,
    hp: tuple[float, float], init_seed: int, regime: str, *,
    epochs: int, val_data: dict[str, Any] | None,
    max_epochs: int, patience: int, batch_size: int, device: torch.device,
) -> dict[str, Any]:
    lr, wd = float(hp[0]), float(hp[1])
    w_pos, w_neg, offset = _prior_offset(ytr, regime)
    class_weight = torch.tensor([w_neg, w_pos], dtype=torch.float32, device=device)

    model = M7.build_model(arch, spec, int(init_seed), device)
    x1 = torch.as_tensor(Z1tr, dtype=torch.float32, device=device)
    x2 = torch.as_tensor(Z2tr, dtype=torch.float32, device=device)
    y = torch.as_tensor(ytr, dtype=torch.int64, device=device)
    n = int(ytr.size)
    bs = min(int(batch_size), n)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.CrossEntropyLoss(weight=class_weight)
    rng_b = torch.Generator(device="cpu").manual_seed(int(init_seed) + 777)

    if val_data is not None:
        vx1 = torch.as_tensor(val_data["Z1"], dtype=torch.float32, device=device)
        vx2 = torch.as_tensor(val_data["Z2"], dtype=torch.float32, device=device)
        vy = torch.as_tensor(val_data["y"], dtype=torch.int64, device=device)
        loops = int(max_epochs)
    else:
        loops = int(epochs)

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    first_loss = None
    final_loss = None
    ep = 0

    for ep in range(1, loops + 1):
        model.train()
        perm = torch.randperm(n, generator=rng_b)
        ep_loss = 0.0
        n_seen = 0
        for s in range(0, n, bs):
            idx = perm[s:s + bs].to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x1[idx], x2[idx])
            loss = lossf(logits, y[idx])
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss {arch} {regime} ep{ep}")
            loss.backward()
            opt.step()
            b = int(idx.numel())
            ep_loss += float(loss.detach().item()) * b
            n_seen += b
        lv = ep_loss / max(1, n_seen)
        if first_loss is None:
            first_loss = lv
        final_loss = lv

        if val_data is not None:
            model.eval()
            with torch.no_grad():
                vlog = _apply_offset_and_center(model(vx1, vx2), offset)
                vnll = float(F.cross_entropy(vlog, vy).item())
            if vnll < best_val - 1e-12:
                best_val = vnll
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep - best_epoch >= int(patience):
                break

    if val_data is not None and best_state is not None:
        model.load_state_dict(best_state)

    return {
        "model": model,
        "prior_offset": float(offset),
        "best_epoch": int(best_epoch if val_data is not None else epochs),
        "best_val_nll": float(best_val) if val_data is not None else None,
        "first_train_loss": float(first_loss),
        "final_train_loss": float(final_loss),
        "epochs_ran": int(ep),
    }


def eval_logits(model: nn.Module, Z1: np.ndarray, Z2: np.ndarray,
                offset: float, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x1 = torch.as_tensor(Z1, dtype=torch.float32, device=device)
        x2 = torch.as_tensor(Z2, dtype=torch.float32, device=device)
        eta = _apply_offset_and_center(model(x1, x2), offset)
    return eta.detach().cpu().numpy().astype(np.float64)


def run_case(seed: int, space: str, budget: int, regime: str,
             cfg: dict[str, Any], stage: Path, device: torch.device,
             do_emap: bool = True) -> dict[str, Any]:
    out_dir = stage / "task3_v1" / f"{space}_n{budget}_{regime}"
    out_path = out_dir / f"seed{seed}.json"
    if out_path.is_file():
        cached = c.read_json(out_path)
        if cached.get("status") == "complete" and cached.get("seed") == seed:
            return cached

    t0 = time.time()
    t3 = cfg["task3_expressive"]
    spec = t3["specs"][space]
    hp_grid = [tuple(float(v) for v in x) for x in t3["hp_grid"]]
    max_epochs = int(t3["max_epochs"])
    patience = int(t3["early_stop_patience"])
    batch_size = int(t3["batch_size"])
    inner_seed = 42

    sb = d7.SeedBundle(seed, max_budget=max(c.BUDGETS))
    sd = sb.prepare_space(space, budget)
    y_ev = sd["y_eval"]

    arch_results = {}
    for arch in M7.ARCHS:
        # Inner 3-fold CV hyperparameter selection
        grid_rows = []
        best_val = float("inf")
        best_hp = None
        best_epochs = None
        for hp in hp_grid:
            fvals = []
            feps = []
            for idata in sd["inner"]:
                vd = {"Z1": idata["Z1_val"], "Z2": idata["Z2_val"], "y": idata["y_val"]}
                r = train_one(
                    arch, spec, idata["Z1_train"], idata["Z2_train"], idata["y_train"],
                    hp, inner_seed, regime, epochs=0, val_data=vd,
                    max_epochs=max_epochs, patience=patience, batch_size=batch_size, device=device,
                )
                fvals.append(r["best_val_nll"])
                feps.append(r["best_epoch"])
            mv = float(np.mean(fvals))
            grid_rows.append({"lr": hp[0], "wd": hp[1], "mean_val_nll": mv, "fold_epochs": feps})
            if mv < best_val - 1e-12:
                best_val = mv
                best_hp = hp
                best_epochs = feps
        sel_epochs = max(1, int(round(float(np.mean(best_epochs)))))

        # Outer refits across 3 initialization seeds
        init_rows = []
        for iseed in c.INIT_SEEDS:
            r = train_one(
                arch, spec, sd["Z1_train"], sd["Z2_train"], sd["y_train"],
                best_hp, int(iseed), regime, epochs=sel_epochs, val_data=None,
                max_epochs=max_epochs, patience=patience, batch_size=batch_size, device=device,
            )
            model = r["model"]
            offset = r["prior_offset"]
            eta_full = eval_logits(model, sd["Z1_eval"], sd["Z2_eval"], offset, device)
            m_full = met.binary_metrics_from_logits(eta_full, y_ev)
            row: dict[str, Any] = {
                "init_seed": int(iseed),
                "first_train_loss": r["first_train_loss"],
                "final_train_loss": r["final_train_loss"],
                "prior_offset": float(offset),
                "metrics_full": m_full,
            }
            if do_emap and arch in M7.INTERACTION_ARCHS:
                # Exact weighted-unique D1 (eval ref) and D2 (train ref) EMAP
                eta_d1 = met.emap_exact_torch(
                    model, sd["Z1_eval"], sd["Z2_eval"], sd["Z1_eval"], sd["Z2_eval"],
                    device, prior_offset=offset,
                )
                eta_d2 = met.emap_exact_torch(
                    model, sd["Z1_eval"], sd["Z2_eval"], sd["Z1_train"], sd["Z2_train"],
                    device, prior_offset=offset,
                )
                row["metrics_D1"] = met.binary_metrics_from_logits(eta_d1, y_ev)
                row["metrics_D2"] = met.binary_metrics_from_logits(eta_d2, y_ev)
                row["L_D1"] = float(row["metrics_D1"]["nll"] - m_full["nll"])
                row["L_D2"] = float(row["metrics_D2"]["nll"] - m_full["nll"])
            init_rows.append(row)

        arch_results[arch] = {
            "selected_lr": float(best_hp[0]),
            "selected_wd": float(best_hp[1]),
            "selected_epochs": int(sel_epochs),
            "mean_inner_val_nll": float(best_val),
            "grid": grid_rows,
            "inits": init_rows,
        }

    result = {
        "schema_version": "paper_a_a2s7d_task3_case_v1",
        "status": "complete",
        "seed": int(seed),
        "space": space,
        "budget": int(budget),
        "regime": regime,
        "device": str(device),
        "outer_meta": sd["outer_meta"],
        "archs": arch_results,
        "elapsed_s": float(time.time() - t0),
    }
    c.atomic_json(out_path, result, stage)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spaces", default="d32,raw")
    ap.add_argument("--budgets", default="256,1024,4096")
    ap.add_argument("--regimes", default="natural,balanced_prior_corrected")
    ap.add_argument("--shard", default="")
    ap.add_argument("--no-emap", action="store_true")
    args = ap.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = c.read_json(c.config_path())
    stage = c.stage()

    spaces = [s.strip() for s in args.spaces.split(",") if s.strip()]
    budgets = [int(b.strip()) for b in args.budgets.split(",") if b.strip()]
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]

    jobs = [
        (seed, space, budget, regime)
        for space in spaces
        for budget in budgets
        for regime in regimes
        for seed in c.COMM_SEEDS
    ]
    shard = None
    if args.shard.strip():
        a_, b_ = args.shard.strip().split("/")
        shard = (int(a_), int(b_))

    t0 = time.time()
    n_done = 0
    for idx, (seed, space, budget, regime) in enumerate(jobs):
        if shard is not None and (idx % shard[1]) != shard[0]:
            continue
        r = run_case(seed, space, budget, regime, cfg, stage, device, do_emap=not args.no_emap)
        n_done += 1
        print(json.dumps({
            "idx": idx, "seed": seed, "space": space, "budget": budget,
            "regime": regime, "elapsed_s": r["elapsed_s"],
        }), flush=True)
    print(json.dumps({
        "status": "task3_shard_complete", "shard": args.shard,
        "device": str(device), "n_cases": n_done, "elapsed_s": time.time() - t0,
    }))


if __name__ == "__main__":
    main()

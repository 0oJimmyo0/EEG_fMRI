#!/usr/bin/env python3
"""Generic deterministic training/selection protocol for CMJ-0C2 custom predictors/classifiers/detectors."""
from __future__ import annotations

import copy
import math
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import cmj0c2_common as C


def shuffle_perm(n: int, seed: int, epoch: int, tag: int) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(int((int(seed) * 1000003 + int(epoch) * 1009 + int(tag) * 97) % (2 ** 63 - 1)))
    return torch.randperm(int(n), generator=g)


def participant_mean_mse_metric(pred: torch.Tensor, y: torch.Tensor, subj_np: np.ndarray) -> float:
    err = ((pred.float() - y.float()) ** 2).mean(dim=1).detach().cpu().numpy()
    vals = []
    for sid in np.unique(subj_np):
        vals.append(float(err[subj_np == sid].mean()))
    return float(np.mean(vals))


def participant_mean_macro_f1_metric(pred_cls: np.ndarray, y_true: np.ndarray, subj_np: np.ndarray, n_classes: int = 5) -> float:
    vals = []
    for sid in np.unique(subj_np):
        mask = subj_np == sid
        vals.append(C.subject_macro_f1_n(y_true[mask], pred_cls[mask], n_classes))
    return float(np.mean(vals))


def _eval_forward(model, Xgpu: torch.Tensor, batch_size: int = 1024):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, Xgpu.shape[0], batch_size):
            outs.append(model(Xgpu[i:i + batch_size]))
    return torch.cat(outs, dim=0)


def train_regressor_mlp(X_fit_std: np.ndarray, Y_fit_std: np.ndarray, X_sel_std: np.ndarray, Y_sel_std: np.ndarray,
                        sel_subj_np: np.ndarray, seed: int, tag: int, device,
                        in_dim: int = 384, out_dim: int = 128, hidden_dim: int = 256,
                        weight_decay: float = C.MLP_PREDICTOR_WD, max_epochs: int = C.MAX_EPOCHS,
                        patience: int = C.PATIENCE, batch_size: int = C.BATCH_SIZE):
    torch.manual_seed(int(seed)); torch.cuda.manual_seed_all(int(seed))
    model = torch.nn.Sequential(
        torch.nn.Linear(in_dim, hidden_dim, bias=True),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden_dim, out_dim, bias=True),
    )
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=C.TRAIN_LR, betas=C.TRAIN_BETAS, eps=C.TRAIN_EPS, weight_decay=float(weight_decay))
    Xf = torch.from_numpy(np.asarray(X_fit_std, dtype=np.float32)).to(device)
    Yf = torch.from_numpy(np.asarray(Y_fit_std, dtype=np.float32)).to(device)
    Xs = torch.from_numpy(np.asarray(X_sel_std, dtype=np.float32)).to(device)
    Ys = torch.from_numpy(np.asarray(Y_sel_std, dtype=np.float32)).to(device)
    best_metric = float("inf"); best_epoch = -1; best_state = None; no_improve = 0
    history = []
    for epoch in range(int(max_epochs)):
        model.train()
        perm = shuffle_perm(Xf.shape[0], seed, epoch, tag).to(device)
        for i in range(0, Xf.shape[0], int(batch_size)):
            idx = perm[i:i + int(batch_size)]
            xb = Xf[idx]; yb = Yf[idx]
            pred = model(xb)
            loss = F.mse_loss(pred, yb, reduction="mean")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        pred_sel = _eval_forward(model, Xs)
        metric = participant_mean_mse_metric(pred_sel, Ys, sel_subj_np)
        history.append({"epoch": int(epoch), "select_participant_mean_normalized_mse": metric})
        if metric < best_metric - C.TIE_TOL:
            best_metric = metric; best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= int(patience):
            break
    return {
        "state_dict": best_state, "best_epoch": int(best_epoch), "best_select_metric": float(best_metric),
        "select_metric": "participant_mean_normalized_mse_standardized_targets_lower_is_better",
        "early_stopping_patience": int(patience), "max_epochs": int(max_epochs), "weight_decay": float(weight_decay),
        "history": history,
    }


def train_classifier_protocol(X_fit_std: np.ndarray, Y_fit: np.ndarray, X_sel_std: np.ndarray, Y_sel: np.ndarray,
                              sel_subj_np: np.ndarray, model_factory: Callable, wd_grid: List[float],
                              seed: int, tag: int, device, max_epochs: int = C.MAX_EPOCHS,
                              patience: int = C.PATIENCE, batch_size: int = C.BATCH_SIZE,
                              problem_type: str = "classifier", n_classes: int = 5):
    """Train same protocol per weight_decay; select wd with select participant-mean primary macro-F1.

    Tie rules: epoch ties keep earliest epoch; weight_decay grid ties (within 1e-12) favor larger weight_decay.
    For regression-style detector selection problem_type='macro_f1' is still macro F1 over 9 known classes.
    """
    Xf = torch.from_numpy(np.asarray(X_fit_std, dtype=np.float32)).to(device)
    Yf = torch.from_numpy(np.asarray(Y_fit, dtype=np.int64)).to(device)
    Xs = torch.from_numpy(np.asarray(X_sel_std, dtype=np.float32)).to(device)
    candidate_results = []
    for wd in sorted([float(x) for x in wd_grid]):
        torch.manual_seed(int(seed)); torch.cuda.manual_seed_all(int(seed))
        model = model_factory().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=C.TRAIN_LR, betas=C.TRAIN_BETAS, eps=C.TRAIN_EPS, weight_decay=float(wd))
        best_metric = -float("inf"); best_epoch = -1; best_state = None; no_improve = 0; history = []
        for epoch in range(int(max_epochs)):
            model.train()
            # Same deterministic shuffle stream across weight_decay candidates for fair comparison.
            perm = shuffle_perm(Xf.shape[0], seed, epoch, tag).to(device)
            for i in range(0, Xf.shape[0], int(batch_size)):
                idx = perm[i:i + int(batch_size)]
                logits = model(Xf[idx])
                loss = F.cross_entropy(logits, Yf[idx], reduction="mean")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            logits_sel = _eval_forward(model, Xs)
            pred_cls = logits_sel.argmax(dim=1).detach().cpu().numpy()
            metric = participant_mean_macro_f1_metric(pred_cls, Y_sel, sel_subj_np, n_classes=n_classes)
            history.append({"epoch": int(epoch), "select_participant_mean_primary_macro_f1": metric})
            if metric > best_metric + C.TIE_TOL:
                best_metric = metric; best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= int(patience):
                break
        candidate_results.append({
            "weight_decay": float(wd), "state_dict": best_state, "best_epoch": int(best_epoch),
            "best_select_metric": float(best_metric), "history": history,
        })
    # Select best weight_decay; ties within TIE_TOL favor larger weight_decay.
    best_metric = max(r["best_select_metric"] for r in candidate_results)
    tied = [r for r in candidate_results if abs(r["best_select_metric"] - best_metric) <= C.TIE_TOL]
    chosen = max(tied, key=lambda r: (r["weight_decay"], -r["best_epoch"]))
    return {
        "state_dict": chosen["state_dict"], "best_epoch": int(chosen["best_epoch"]),
        "best_select_metric": float(chosen["best_select_metric"]), "selected_weight_decay": float(chosen["weight_decay"]),
        "select_metric": "participant_mean_primary_subject_macro_f1_seed_role_higher_is_better",
        "weight_decay_grid": [float(x) for x in wd_grid],
        "candidate_results": [{k: v for k, v in r.items() if k != "state_dict"} for r in candidate_results],
        "early_stopping_patience": int(patience), "max_epochs": int(max_epochs),
    }

"""A1-E1C C2: construction-level privileged emotion oracle.

Uses ONLY original video emotion and donor audio emotion as categorical inputs
(excludes irony flags, target labels as inputs, speaker identities and direct
swap indicators). Compares source-fitted smoothed unimodal categorical
predictors, additive-logit predictor and saturated joint categorical predictor
with frozen grids and source_select-only selection. Separately computes
descriptive empirical plug-in population-oracle quantities and saves per-role
empirical construction joint distributions for official construction-level PID.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a1e1c_common as common  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"


def _onehot(x: np.ndarray, n: int = 6) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64)
    if x.ndim != 1 or int(x.min()) < 0 or int(x.max()) >= n:
        raise ValueError("Categorical input outside frozen range")
    out = np.zeros((len(x), n), dtype=np.float64)
    out[np.arange(len(x)), x] = 1.0
    return out


def _softmax_ce(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    m = np.max(x, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.sum(np.exp(x - m), axis=1))
    logp = x - lse[:, None]
    ce = float(-np.mean(logp[np.arange(len(y)), y]))
    p = np.exp(logp)
    g = p.copy()
    g[np.arange(len(y)), y] -= 1.0
    return ce, g / max(len(y), 1)


def fit_unimodal_smoothed(x_tr: np.ndarray, y_tr: np.ndarray, alpha: float) -> dict[str, Any]:
    counts = np.zeros((6, common.N_CLASSES), dtype=np.float64)
    for a, y in zip(x_tr.tolist(), y_tr.tolist()):
        counts[int(a), int(y)] += 1.0
    global_counts = counts.sum(axis=0)
    n_by = counts.sum(axis=1)
    probs = np.zeros((6, common.N_CLASSES), dtype=np.float64)
    for a in range(6):
        if n_by[a] > 0:
            probs[a] = (counts[a] + alpha) / (n_by[a] + alpha * common.N_CLASSES)
        else:
            probs[a] = (global_counts + alpha) / (global_counts.sum() + alpha * common.N_CLASSES)
    logits_table = np.log(probs)
    return {
        "alpha": float(alpha), "counts": counts, "global_counts": global_counts,
        "probs": probs, "logits_table": logits_table,
        "predict": lambda x: logits_table[np.asarray(x, dtype=np.int64)],
    }


def _additive_forward(theta: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    b = theta[: common.N_CLASSES].reshape(1, common.N_CLASSES)
    U = theta[common.N_CLASSES : common.N_CLASSES + 6 * common.N_CLASSES].reshape(6, common.N_CLASSES)
    V = theta[common.N_CLASSES + 6 * common.N_CLASSES :].reshape(6, common.N_CLASSES)
    return b + U[np.asarray(x1, dtype=np.int64)] + V[np.asarray(x2, dtype=np.int64)]


def fit_additive_logit(x1: np.ndarray, x2: np.ndarray, y: np.ndarray, lam: float) -> dict[str, Any]:
    n = len(y)
    n1, n2 = common.N_CLASSES, common.N_CLASSES
    shape_u = 6 * common.N_CLASSES

    def obj_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        logits = _additive_forward(theta, x1, x2)
        ce, g = _softmax_ce(logits, y)
        b = theta[:n1]
        U = theta[n1 : n1 + shape_u].reshape(6, common.N_CLASSES)
        V = theta[n1 + shape_u :].reshape(6, common.N_CLASSES)
        # Penalty excludes intercept.
        pen = 0.5 * lam * (float(np.sum(U * U)) + float(np.sum(V * V)))
        grad_b = g.sum(axis=0)
        grad_U = np.zeros_like(U)
        grad_V = np.zeros_like(V)
        for c in range(6):
            m = x1 == c
            if np.any(m):
                grad_U[c] = g[m].sum(axis=0)
            m2 = x2 == c
            if np.any(m2):
                grad_V[c] = g[m2].sum(axis=0)
        grad_U += lam * U
        grad_V += lam * V
        grad = np.concatenate([grad_b, grad_U.ravel(), grad_V.ravel()])
        return float(ce + pen), grad

    theta0 = np.zeros(common.N_CLASSES + 2 * shape_u, dtype=np.float64)
    res = minimize(obj_grad, theta0, method="L-BFGS-B", jac=True, options=common.C2_OPTIMIZER_OPTIONS)
    fun, grad = obj_grad(res.x)
    return {
        "lambda": float(lam), "theta": res.x, "predict": lambda a, b: _additive_forward(res.x, a, b),
        "optimizer": {"success": bool(res.success), "message": str(res.message), "nit": int(res.nit), "fun": float(res.fun), "grad_max_abs": float(np.max(np.abs(grad)))},
    }


def _saturated_forward(theta: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    b = theta[: common.N_CLASSES].reshape(1, common.N_CLASSES)
    W = theta[common.N_CLASSES :].reshape(36, common.N_CLASSES)
    cell = np.asarray(x1, dtype=np.int64) * 6 + np.asarray(x2, dtype=np.int64)
    return b + W[cell]


def fit_saturated_logit(x1: np.ndarray, x2: np.ndarray, y: np.ndarray, lam: float) -> dict[str, Any]:
    cell = np.asarray(x1, dtype=np.int64) * 6 + np.asarray(x2, dtype=np.int64)
    nc = common.N_CLASSES

    def obj_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        logits = _saturated_forward(theta, x1, x2)
        ce, g = _softmax_ce(logits, y)
        W = theta[nc:].reshape(36, nc)
        pen = 0.5 * lam * float(np.sum(W * W))
        grad_b = g.sum(axis=0)
        grad_W = np.zeros_like(W)
        for c in range(36):
            m = cell == c
            if np.any(m):
                grad_W[c] = g[m].sum(axis=0)
        grad_W += lam * W
        grad = np.concatenate([grad_b, grad_W.ravel()])
        return float(ce + pen), grad

    theta0 = np.zeros(nc + 36 * nc, dtype=np.float64)
    res = minimize(obj_grad, theta0, method="L-BFGS-B", jac=True, options=common.C2_OPTIMIZER_OPTIONS)
    fun, grad = obj_grad(res.x)
    return {
        "lambda": float(lam), "theta": res.x, "predict": lambda a, b: _saturated_forward(res.x, a, b),
        "optimizer": {"success": bool(res.success), "message": str(res.message), "nit": int(res.nit), "fun": float(res.fun), "grad_max_abs": float(np.max(np.abs(grad)))},
    }


def _empirical_conditional_entropy(counts_xy: np.ndarray) -> float:
    c = np.asarray(counts_xy, dtype=np.float64)
    total = float(c.sum())
    row = c.sum(axis=1, keepdims=True)
    mask = c > 0
    val = 0.0
    for i in range(c.shape[0]):
        if row[i, 0] <= 0:
            continue
        for y in range(c.shape[1]):
            if mask[i, y]:
                val -= float(c[i, y] / total) * float(np.log(c[i, y] / row[i, 0]))
    return float(val)


def _empirical_additive_oracle_risk(counts_cell_y: np.ndarray) -> dict[str, Any]:
    """Minimize expected CE over additive logits under empirical role joint counts.

    Reference-level parameterization: U[0]=0, V[0]=0; free intercept b and U[1..5], V[1..5].
    This is an empirical plug-in descriptive oracle quantity, not a true population risk.
    """
    nc = common.N_CLASSES
    counts = np.asarray(counts_cell_y, dtype=np.float64)  # shape (6,6,7) or (36,7)
    cell_counts = counts.sum(axis=1)  # (36,)
    total = float(cell_counts.sum())
    if total <= 0:
        raise ValueError("Empty empirical distribution")
    cell_idx = np.arange(36, dtype=np.int64)
    x1_cell = cell_idx // 6
    x2_cell = cell_idx % 6
    weights = cell_counts / total  # cell probabilities
    p_emp_y_given_cell = np.divide(counts, cell_counts[:, None], out=np.zeros_like(counts), where=cell_counts[:, None] > 0)

    # parameter layout: b(7), U[1..5](5,7), V[1..5](5,7) -> 77
    nU = 5 * nc
    def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b = theta[:nc]
        U = np.zeros((6, nc), dtype=np.float64)
        V = np.zeros((6, nc), dtype=np.float64)
        U[1:] = theta[nc : nc + nU].reshape(5, nc)
        V[1:] = theta[nc + nU :].reshape(5, nc)
        return b, U, V

    def obj_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        b, U, V = unpack(theta)
        logits = b[None, :] + U[x1_cell] + V[x2_cell]  # (36,7)
        m = np.max(logits, axis=1, keepdims=True)
        lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=1))
        logp = logits - lse[:, None]
        risk = float(-np.sum(weights[:, None] * np.where(counts > 0, p_emp_y_given_cell * logp, 0.0)))
        probs = np.exp(logp)
        grad_logits = weights[:, None] * probs - counts / total  # dL/dlogits
        grad_b = grad_logits.sum(axis=0)
        grad_U = np.zeros((6, nc))
        grad_V = np.zeros((6, nc))
        for c in range(6):
            mu = x1_cell == c
            if np.any(mu):
                grad_U[c] = grad_logits[mu].sum(axis=0)
            mv = x2_cell == c
            if np.any(mv):
                grad_V[c] = grad_logits[mv].sum(axis=0)
        grad = np.concatenate([grad_b, grad_U[1:].ravel(), grad_V[1:].ravel()])
        return risk, grad

    theta0 = np.zeros(nc + 2 * nU, dtype=np.float64)
    opts = dict(common.C2_OPTIMIZER_OPTIONS)
    opts.update({"maxiter": 10000, "maxfun": 100000})
    res = minimize(obj_grad, theta0, method="L-BFGS-B", jac=True, options=opts)
    risk, grad = obj_grad(res.x)
    return {
        "risk_nats": float(risk),
        "optimizer": {"success": bool(res.success), "message": str(res.message), "nit": int(res.nit), "grad_max_abs": float(np.max(np.abs(grad)))},
        "optimizer_converged": bool(res.success or float(np.max(np.abs(grad))) <= 1e-5),
        "parameterization": "additive logits b_y + U[x1,y] + V[x2,y] with reference U[0]=V[0]=0, unregularized empirical plug-in objective",
    }


def _grid_metrics(pred_logits: np.ndarray, y: np.ndarray, g: np.ndarray) -> dict[str, Any]:
    return common.compute_extended_metrics(pred_logits, y, g)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "construction_v1/construction_oracle_private_v1.json")
    parser.add_argument("--joint-counts-out", type=Path, default=STAGE_ROOT_DEFAULT / "construction_v1/construction_joint_counts_private_v1.npz")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1C_CONSTRUCTION_ORACLE_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        freeze = common.require_pre_score_freeze(stage)
        B = common.load_role_arrays()
        x1 = B["original_emotion"].astype(np.int64)
        x2 = B["donor_emotion"].astype(np.int64)
        y_all = B["target"].astype(np.int64)
        if int(x1.min()) != 0 or int(x1.max()) != 5 or int(x2.min()) != 0 or int(x2.max()) != 5:
            raise ValueError("Frozen categorical emotion levels not all 0..5")
        if {int(v) for v in np.unique(y_all)} != set(range(common.N_CLASSES)):
            raise ValueError("Frozen label class coverage incomplete")

        # Per-role empirical cell/class counts and deterministic-map verification.
        counts_by_role: dict[str, np.ndarray] = {}
        cell_summary: dict[str, Any] = {}
        for role in common.ROLES:
            idx = B["role_indices"][role]
            counts = np.zeros((6, 6, common.N_CLASSES), dtype=np.int64)
            for a, b, yy in zip(x1[idx], x2[idx], y_all[idx]):
                counts[int(a), int(b), int(yy)] += 1
            counts_by_role[role] = counts
            occupied = []
            violations = 0
            for a in range(6):
                for b in range(6):
                    total = int(counts[a, b].sum())
                    if total == 0:
                        continue
                    labels = {str(c): int(counts[a, b, c]) for c in range(common.N_CLASSES) if counts[a, b, c] > 0}
                    expected = a if a == b else common.IRONY_CLASS
                    if set(int(k) for k in labels.keys()) != {expected}:
                        violations += 1
                    occupied.append({"original_video_emotion": a, "donor_audio_emotion": b, "count": total, "label_counts": labels})
            cell_summary[role] = {
                "n_rows": int(len(idx)),
                "occupied_cells": int(len(occupied)),
                "empty_cells": int(36 - len(occupied)),
                "occupied_triples": int(sum(1 for v in counts.flatten() if v > 0)),
                "total_cells": 36,
                "class_coverage": sorted({int(v) for v in y_all[idx].tolist()}),
                "original_emotion_coverage": sorted({int(v) for v in x1[idx].tolist()}),
                "donor_emotion_coverage": sorted({int(v) for v in x2[idx].tolist()}),
                "deterministic_construction_map_violating_cells": int(violations),
                "occupied_cell_table": occupied,
                "max_cell_count": int(counts.sum(axis=2).max()),
                "min_occupied_cell_count": int(min(c for c in counts.sum(axis=2).flatten() if c > 0)),
            }
            if violations != 0:
                raise ValueError(f"Construction deterministic map violated in {role}")
        # Save joint counts for official construction-level PID (C2 contract artifact).
        npz = {f"{role}__counts": counts_by_role[role].astype(np.int64) for role in common.ROLES}
        args.joint_counts_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.joint_counts_out, **npz)
        joint_counts_sha = common.sha256_file(args.joint_counts_out)

        tr = B["role_indices"]["source_train"]
        sel = B["role_indices"]["source_select"]
        x1_tr, x2_tr, y_tr = x1[tr], x2[tr], y_all[tr]
        x1_sel, x2_sel, y_sel = x1[sel], x2[sel], y_all[sel]
        g_sel = B["group_id"][sel]

        # Fit/source-only select unimodal smoothed conditional models.
        unimodal_grid: dict[str, Any] = {}
        selected_unimodal: dict[str, Any] = {}
        for name, col in (("video_emotion_unimodal", x1), ("audio_donor_emotion_unimodal", x2)):
            grid_records = []
            for alpha in common.C2_SMOOTHING_ALPHA_GRID:
                model = fit_unimodal_smoothed(col[tr], y_tr, float(alpha))
                sel_logits = model["predict"](col[sel])
                sel_nll = common.group_macro_nll(sel_logits, y_sel, g_sel)
                grid_records.append({"alpha": float(alpha), "source_select_group_macro_nll": float(sel_nll), "model": model})
            best = min(grid_records, key=lambda r: (r["source_select_group_macro_nll"], common.C2_SMOOTHING_ALPHA_GRID.index(r["alpha"])))
            unimodal_grid[name] = {
                "grid": [{"alpha": r["alpha"], "source_select_group_macro_nll": r["source_select_group_macro_nll"]} for r in grid_records],
                "selected_alpha": best["alpha"],
            }
            selected_unimodal[name] = {"name": name, "alpha": best["alpha"], "model": best["model"]}
        # Source_select-only selected unimodal among the two unimodal models.
        uni_sel_nll = {}
        for name, obj in selected_unimodal.items():
            col = x1 if name == "video_emotion_unimodal" else x2
            uni_sel_nll[name] = common.group_macro_nll(obj["model"]["predict"](col[sel]), y_sel, g_sel)
        selected_uni_name = min(("video_emotion_unimodal", "audio_donor_emotion_unimodal"), key=lambda k: (uni_sel_nll[k], k))
        selected_uni_obj = selected_unimodal[selected_uni_name]

        # Fit/select additive-logit and saturated joint categorical predictors (source_select group-macro NLL raw).
        additive_grid = []
        additive_models: dict[float, Any] = {}
        for lam in common.C2_L2_LAMBDA_GRID:
            model = fit_additive_logit(x1_tr, x2_tr, y_tr, float(lam))
            opt = model["optimizer"]
            if not (opt["success"] or opt["grad_max_abs"] <= 1e-5):
                raise ValueError(f"Additive logit optimizer failed lambda {lam}: {opt}")
            nll = common.group_macro_nll(model["predict"](x1_sel, x2_sel), y_sel, g_sel)
            additive_models[float(lam)] = model
            additive_grid.append({"lambda": float(lam), "source_select_group_macro_nll": float(nll), "optimizer": opt})
        best_add = min(additive_grid, key=lambda r: (r["source_select_group_macro_nll"], common.C2_L2_LAMBDA_GRID.index(r["lambda"])))
        best_add_model = additive_models[float(best_add["lambda"])]
        saturated_grid = []
        saturated_models: dict[float, Any] = {}
        for lam in common.C2_L2_LAMBDA_GRID:
            model = fit_saturated_logit(x1_tr, x2_tr, y_tr, float(lam))
            opt = model["optimizer"]
            if not (opt["success"] or opt["grad_max_abs"] <= 1e-5):
                raise ValueError(f"Saturated logit optimizer failed lambda {lam}: {opt}")
            nll = common.group_macro_nll(model["predict"](x1_sel, x2_sel), y_sel, g_sel)
            saturated_models[float(lam)] = model
            saturated_grid.append({"lambda": float(lam), "source_select_group_macro_nll": float(nll), "optimizer": opt})
        best_sat = min(saturated_grid, key=lambda r: (r["source_select_group_macro_nll"], common.C2_L2_LAMBDA_GRID.index(r["lambda"])))
        best_sat_model = saturated_models[float(best_sat["lambda"])]

        # Evaluate all models per role: raw and source_select-only temperature calibrated (micro primary, gm sensitivity).
        model_order = ("video_emotion_unimodal", "audio_donor_emotion_unimodal", "additive_logit", "saturated_joint_logit")
        raw_logits_by_role: dict[str, dict[str, np.ndarray]] = {role: {} for role in common.ROLES}
        for role in common.ROLES:
            idx = B["role_indices"][role]
            raw_logits_by_role[role]["video_emotion_unimodal"] = selected_unimodal["video_emotion_unimodal"]["model"]["predict"](x1[idx])
            raw_logits_by_role[role]["audio_donor_emotion_unimodal"] = selected_unimodal["audio_donor_emotion_unimodal"]["model"]["predict"](x2[idx])
            raw_logits_by_role[role]["additive_logit"] = best_add_model["predict"](x1[idx], x2[idx])
            raw_logits_by_role[role]["saturated_joint_logit"] = best_sat_model["predict"](x1[idx], x2[idx])
        metrics_raw: dict[str, dict[str, Any]] = {}
        for role in common.ROLES:
            idx = B["role_indices"][role]
            metrics_raw[role] = {
                m: common.compute_extended_metrics(raw_logits_by_role[role][m], y_all[idx], B["group_id"][idx])
                for m in model_order
            }
        # Source_select-only temperature calibration for every frozen categorical model
        # (each unimodal model, additive, saturated) under explicit micro and group_macro objectives.
        temps: dict[str, Any] = {}
        for mname in model_order:
            temps[mname] = {}
            for obj in ("micro", "group_macro"):
                z_sel = raw_logits_by_role["source_select"][mname]
                res = common.fit_scalar_temperature(z_sel, y_sel, g_sel, obj, bounds=common.C1_CAL_TEMP_BOUNDS)
                temps[mname][obj] = res
        # Calibrated metrics and raw/calibrated decompositions U/I/M.
        decomposition: dict[str, Any] = {"raw": {}, "micro": {}, "group_macro": {}}
        calibrated_metrics: dict[str, Any] = {"micro": {}, "group_macro": {}}
        for role in common.OUTCOME_ROLES:
            idx = B["role_indices"][role]
            y = y_all[idx]
            g = B["group_id"][idx]
            R_uni = metrics_raw[role][selected_uni_name]["nll_unclipped_group_macro"]
            R_add = metrics_raw[role]["additive_logit"]["nll_unclipped_group_macro"]
            R_sat = metrics_raw[role]["saturated_joint_logit"]["nll_unclipped_group_macro"]
            U, I, M = R_uni - R_add, R_add - R_sat, R_uni - R_sat
            if abs(M - (U + I)) > 1e-12:
                raise ValueError("Raw C2 decomposition identity violated")
            decomposition["raw"][role] = {"selected_unimodal": selected_uni_name, "R_uni": R_uni, "R_add": R_add, "R_sat": R_sat, "U": U, "I": I, "M": M}
            for obj in ("micro", "group_macro"):
                calibrated_metrics[obj][role] = {}
                for mname in model_order:
                    T = float(temps[mname][obj]["temperature"])
                    z_T = raw_logits_by_role[role][mname] / T
                    calibrated_metrics[obj][role][mname] = common.compute_extended_metrics(z_T, y, g)
                Ru = calibrated_metrics[obj][role][selected_uni_name]["nll_unclipped_group_macro"]
                Ra = calibrated_metrics[obj][role]["additive_logit"]["nll_unclipped_group_macro"]
                Rs = calibrated_metrics[obj][role]["saturated_joint_logit"]["nll_unclipped_group_macro"]
                Uc, Ic, Mc = Ru - Ra, Ra - Rs, Ru - Rs
                if abs(Mc - (Uc + Ic)) > 1e-12:
                    raise ValueError(f"Calibrated {obj} C2 decomposition identity violated")
                decomposition[obj][role] = {"selected_unimodal": selected_uni_name, "R_uni": Ru, "R_add": Ra, "R_sat": Rs, "U": Uc, "I": Ic, "M": Mc}

        # Descriptive empirical plug-in population-oracle quantities per role (NOT true population risks).
        empirical_oracle: dict[str, Any] = {}
        for role in common.ROLES:
            counts = counts_by_role[role]  # (6,6,7)
            cell_counts = counts.sum(axis=2)  # (6,6)
            counts_x1y = counts.sum(axis=1)  # (6,7)
            counts_x2y = counts.sum(axis=0)  # (6,7)
            H_uni_x1 = _empirical_conditional_entropy(counts_x1y)
            H_uni_x2 = _empirical_conditional_entropy(counts_x2y)
            H_joint = _empirical_conditional_entropy(counts.reshape(36, common.N_CLASSES))
            add_oracle = _empirical_additive_oracle_risk(counts.reshape(36, common.N_CLASSES))
            if not add_oracle["optimizer_converged"]:
                raise ValueError(f"Empirical additive oracle optimizer failed {role}: {add_oracle['optimizer']}")
            R_uni = min(H_uni_x1, H_uni_x2)
            R_add = float(add_oracle["risk_nats"])
            R_joint = float(H_joint)
            empirical_oracle[role] = {
                "description": "Descriptive empirical plug-in oracle quantities computed from the role's finite empirical cell frequencies; these are NOT true population probabilities or population Bayes risks.",
                "label": "empirical_plugin_role_frequencies",
                "H_emp_Y_given_X1_nats": float(H_uni_x1),
                "H_emp_Y_given_X2_nats": float(H_uni_x2),
                "H_emp_Y_given_X1X2_nats": float(H_joint),
                "R_uni_empirical_oracle_nats": float(R_uni),
                "R_add_empirical_oracle_nats": float(R_add),
                "R_joint_empirical_oracle_nats": float(R_joint),
                "U_empirical_oracle_nats": float(R_uni - R_add),
                "I_empirical_oracle_nats": float(R_add - R_joint),
                "M_empirical_oracle_nats": float(R_uni - R_joint),
                "identity_error": float(abs((R_uni - R_joint) - ((R_uni - R_add) + (R_add - R_joint)))),
                "additive_oracle_optimizer": add_oracle["optimizer"],
                "note_deterministic_empirical_map": "In these finite role samples label equals original emotion when original==donor emotion and SAR(6) otherwise; in-sample saturated conditional entropy is therefore zero. This is empirical support behavior, not proof that true population conditional entropy is zero.",
            }
        private = {
            "schema_version": "paper_a_a1e1c_construction_oracle_private_v1",
            "status": "CONSTRUCTION_ORACLE_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A1E1C_PRE_SCORE_FREEZE_RECEIPT.json"),
            "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
            "inputs": {
                "used_privileged_categorical_inputs": ["original_video_emotion", "donor_audio_emotion"],
                "is_ironic_used_as_input": False,
                "target_label_used_as_input": False,
                "speaker_identities_used_as_input": False,
                "direct_swap_indicator_used_as_input": False,
                "target_labels_used_only_for_fitting/evaluation_loss": True,
            },
            "config": {
                "alpha_grid": list(common.C2_SMOOTHING_ALPHA_GRID),
                "lambda_grid": list(common.C2_L2_LAMBDA_GRID),
                "optimizer_options": common.C2_OPTIMIZER_OPTIONS,
                "selection_metric": "source_select group-macro unclipped NLL only",
                "calibration": "source_select-only scalar temperature bounds [-3,3], micro and group_macro objectives",
            },
            "cell_summary": cell_summary,
            "unimodal_grid": unimodal_grid,
            "additive_grid": additive_grid,
            "saturated_grid": saturated_grid,
            "selected_unimodal": selected_uni_name,
            "selected_unimodal_source_select_nll": uni_sel_nll,
            "selected_unimodal_alpha": selected_uni_obj["alpha"],
            "selected_additive_lambda": best_add["lambda"],
            "selected_saturated_lambda": best_sat["lambda"],
            "temperature_objectives": temps,
            "metrics_raw": metrics_raw,
            "metrics_calibrated": calibrated_metrics,
            "decomposition": decomposition,
            "empirical_plugin_population_oracle": empirical_oracle,
            "joint_counts_file_sha256": joint_counts_sha,
            "no_stochastic_readout_seeds_note": "C2 source-fitted categorical predictors are deterministic given frozen source_train/select; no readout seeds are sampled.",
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "cpu_seconds_children": float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime),
            "wall_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(common.json_safe(private), indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e1c_construction_oracle_receipt_v1",
            "status": "CONSTRUCTION_ORACLE_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.BASE_HEAD,
            "freeze_receipt_sha256": private["freeze_receipt_sha256"],
            "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
            "inputs": private["inputs"],
            "config": private["config"],
            "cell_summary": cell_summary,
            "unimodal_grid": unimodal_grid,
            "additive_grid": [{"lambda": r["lambda"], "source_select_group_macro_nll": r["source_select_group_macro_nll"], "optimizer": r["optimizer"]} for r in additive_grid],
            "saturated_grid": [{"lambda": r["lambda"], "source_select_group_macro_nll": r["source_select_group_macro_nll"], "optimizer": r["optimizer"]} for r in saturated_grid],
            "selected_unimodal": selected_uni_name,
            "selected_unimodal_source_select_nll": uni_sel_nll,
            "selected_unimodal_alpha": selected_uni_obj["alpha"],
            "selected_additive_lambda": best_add["lambda"],
            "selected_saturated_lambda": best_sat["lambda"],
            "temperature_objectives": temps,
            "metrics_raw": metrics_raw,
            "metrics_calibrated": calibrated_metrics,
            "decomposition": decomposition,
            "empirical_plugin_population_oracle": empirical_oracle,
            "joint_counts_file_sha256": joint_counts_sha,
            "no_stochastic_readout_seeds_note": private["no_stochastic_readout_seeds_note"],
            "private_results_sha256": common.sha256_file(args.private_out),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1c/construction_v1",
            "cpu_seconds_self": private["cpu_seconds_self"],
            "cpu_seconds_children": private["cpu_seconds_children"],
            "wall_seconds": private["wall_seconds"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log_path = common.write_versioned_log(
            log_root, "e1c_construction_oracle_formal_run",
            json.dumps({"status": public["status"], "selected_unimodal": selected_uni_name,
                        "selected_additive_lambda": best_add["lambda"], "selected_saturated_lambda": best_sat["lambda"],
                        "public_receipt_sha256": common.sha256_file(args.public_receipt),
                        "private_results_sha256": public["private_results_sha256"],
                        "cpu_seconds_self": public["cpu_seconds_self"], "wall_seconds": public["wall_seconds"]}, indent=2),
        )
        print(json.dumps({"status": public["status"], "public_receipt_sha256": common.sha256_file(args.public_receipt), "log": str(log_path)}, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "e1c_construction_oracle_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()

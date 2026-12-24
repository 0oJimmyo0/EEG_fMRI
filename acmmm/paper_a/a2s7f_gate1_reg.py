"""A2-S7F Gate 1: Regularization-controlled CVX experiment (mean-loss vs summed-loss).

Preserves exact S7E 10 seeds, d32, pairs, splits, and strict budgets {256..8192}.
Compares:
  A. HIST_SUM_CVX: historical summed-loss full CVX (lam_sum in {0.1, 1, 10, 100, 1000})
  B. EXT_SUM_CVX:  extended summed-loss full CVX (lam_sum in logspace(-2, 6, 17))
  C. MEAN_FULL_CVX: mean-loss full CVX (lam_mean in logspace(-4, 3, 15))
  D. MEAN_SEP_CVX:  mean-loss separately regularized CVX (5x6=30 grid)
  E. MEAN_LIN_ADD & SUM_LIN_ADD controls + PREV

Saves private checkpoints & cross-fitted inner-fold OOF logits under
paper_a-a2s7f/gate1_v1/ so Gate 2 performs strictly out-of-fold calibration
with ZERO extra labels and ZERO test leakage!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from acmmm.paper_a import a2s7e_strict_data as sd7e
from acmmm.paper_a import a2s7f_common as c


def fit_logistic_gen(
    Z1: np.ndarray, Z2: np.ndarray, y: np.ndarray, *,
    lam_add: float, lam_int: float, loss_mode: str = "mean",
    model_mode: str = "bilinear", max_iter: int = 500,
) -> dict[str, Any]:
    """Exact L2 logistic solver supporting both 'mean' and 'sum' loss parameterizations.

    Exact objective equivalence verified:
        loss_mode='sum' with lam_sum == n * lam_mean produces IDENTICAL solution
        to loss_mode='mean' with lam_mean.
    """
    Z1 = np.asarray(Z1, dtype=np.float64)
    Z2 = np.asarray(Z2, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d1 = Z1.shape
    d2 = Z2.shape[1]
    scale = (1.0 / float(n)) if loss_mode == "mean" else 1.0
    la, li = float(lam_add), float(lam_int)
    n_p = (1 + d1 + d2 + d1 * d2) if model_mode == "bilinear" else (1 + d1 + d2)

    def obj_grad(th: np.ndarray):
        b = th[0]
        w1 = th[1:1 + d1]
        w2 = th[1 + d1:1 + d1 + d2]
        eta = b + Z1 @ w1 + Z2 @ w2
        pen = 0.5 * la * (float(np.dot(w1, w1)) + float(np.dot(w2, w2)))
        if model_mode == "bilinear":
            W = th[1 + d1 + d2:].reshape(d1, d2)
            eta = eta + np.sum(Z1 * (Z2 @ W.T), axis=1)
            pen += 0.5 * li * float(np.sum(W * W))
        loss = scale * float(np.sum(np.logaddexp(0.0, eta) - y * eta)) + pen
        d = scale * (expit(eta) - y)
        g = np.empty_like(th)
        g[0] = float(np.sum(d))
        g[1:1 + d1] = Z1.T @ d + la * w1
        g[1 + d1:1 + d1 + d2] = Z2.T @ d + la * w2
        if model_mode == "bilinear":
            g[1 + d1 + d2:] = ((Z1 * d[:, None]).T @ Z2 + li * W).ravel()
        return loss, g

    th0 = np.zeros(n_p, dtype=np.float64)
    p0 = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    th0[0] = math.log(p0 / (1.0 - p0))
    res = minimize(obj_grad, th0, jac=True, method="L-BFGS-B",
                   options={"maxiter": int(max_iter), "ftol": 1e-13, "gtol": 1e-8})
    b = float(res.x[0])
    w1 = res.x[1:1 + d1].copy()
    w2 = res.x[1 + d1:1 + d1 + d2].copy()
    W = res.x[1 + d1 + d2:].reshape(d1, d2).copy() if model_mode == "bilinear" else np.zeros((d1, d2))
    return {
        "b": b, "w1": w1, "w2": w2, "W": W,
        "lam_add": la, "lam_int": li, "loss_mode": loss_mode, "model_mode": model_mode,
        "success": bool(res.success), "nit": int(res.nit),
        "obj": float(res.fun), "max_grad": float(np.max(np.abs(res.jac))),
        "w_add_norm": float(math.sqrt(np.dot(w1, w1) + np.dot(w2, w2))),
        "w_int_frob": float(np.linalg.norm(W)),
    }


def predict_raw_logit(fit: dict[str, Any], Z1: np.ndarray, Z2: np.ndarray) -> np.ndarray:
    z = float(fit["b"]) + Z1 @ fit["w1"] + Z2 @ fit["w2"]
    if fit["model_mode"] == "bilinear":
        z = z + np.sum(Z1 * (Z2 @ fit["W"].T), axis=1)
    return z


def verify_exact_sum_mean_equivalence() -> dict[str, Any]:
    rng = np.random.default_rng(2027)
    Z1 = rng.standard_normal((80, 6))
    Z2 = rng.standard_normal((80, 6))
    y = rng.integers(0, 2, size=80)
    lam_m = 0.25
    f_mean = fit_logistic_gen(Z1, Z2, y, lam_add=lam_m, lam_int=lam_m, loss_mode="mean")
    f_sum = fit_logistic_gen(Z1, Z2, y, lam_add=80.0 * lam_m, lam_int=80.0 * lam_m, loss_mode="sum")
    max_w_diff = float(np.max(np.abs(f_mean["W"] - f_sum["W"])))
    max_b_diff = float(abs(f_mean["b"] - f_sum["b"]))
    assert max_w_diff <= 1e-7 and max_b_diff <= 1e-7, f"equivalence failed: {max_w_diff}, {max_b_diff}"
    return {"passed": True, "max_W_diff": max_w_diff, "max_b_diff": max_b_diff}


def select_and_refit(
    data: dict[str, Any], elig: list[dict[str, Any]],
    candidates: list[tuple[float, float]], loss_mode: str, model_mode: str,
    *, return_oof: bool = False,
) -> dict[str, Any]:
    n_cands = len(candidates)
    cand_logs = []
    best_v = float("inf")
    best_pair = candidates[len(candidates) // 2]
    best_oof_z: list[np.ndarray] = []
    best_oof_y: list[np.ndarray] = []
    best_oof_f: list[np.ndarray] = []
    n_unconverged = 0

    for (la, li) in candidates:
        f_nlls = []
        oof_z_c, oof_y_c, oof_f_c = [], [], []
        ok_all = True
        for fd in elig:
            fit = fit_logistic_gen(fd["Z1_train"], fd["Z2_train"], fd["y_train"],
                                   lam_add=la, lam_int=li, loss_mode=loss_mode, model_mode=model_mode)
            if not fit["success"]:
                ok_all = False
                n_unconverged += 1
            zv = predict_raw_logit(fit, fd["Z1_val"], fd["Z2_val"])
            yv = fd["y_val"]
            f_nlls.append(float(np.mean(np.logaddexp(0.0, zv) - yv * zv)))
            if return_oof:
                oof_z_c.append(zv)
                oof_y_c.append(yv)
                oof_f_c.append(np.full(yv.size, int(fd["fold"]), dtype=np.int64))
        mv = float(np.mean(f_nlls)) if f_nlls else float("inf")
        cand_logs.append({"la": la, "li": li, "mean_val_nll": mv, "all_converged": ok_all})
        if mv < best_v - 1e-12:
            best_v = mv
            best_pair = (la, li)
            if return_oof:
                best_oof_z, best_oof_y, best_oof_f = oof_z_c, oof_y_c, oof_f_c

    la_b, li_b = best_pair
    fit_o = fit_logistic_gen(data["Z1_train"], data["Z2_train"], data["y_train"],
                             lam_add=la_b, lam_int=li_b, loss_mode=loss_mode, model_mode=model_mode)
    z_ev = predict_raw_logit(fit_o, data["Z1_eval"], data["Z2_eval"])
    metrics = c.metrics_from_raw_logit(z_ev, data["y_eval"])

    la_vals = sorted({x[0] for x in candidates})
    li_vals = sorted({x[1] for x in candidates})
    out: dict[str, Any] = {
        "selected_lam_add": la_b,
        "selected_lam_int": li_b,
        "n_candidates": n_cands,
        "n_unconverged_candidates": n_unconverged,
        "outer_converged": fit_o["success"],
        "outer_max_grad": fit_o["max_grad"],
        "outer_w_add_norm": fit_o["w_add_norm"],
        "outer_w_int_frob": fit_o["w_int_frob"],
        "hit_boundary_add": bool(la_b in (la_vals[0], la_vals[-1])) if len(la_vals) > 1 else False,
        "hit_boundary_int": bool(li_b in (li_vals[0], li_vals[-1])) if len(li_vals) > 1 else False,
        "best_inner_val_nll": best_v if math.isfinite(best_v) else None,
        "metrics": metrics,
        "z_ev": z_ev,
    }
    if return_oof and best_oof_z:
        out["oof_z"] = np.concatenate(best_oof_z)
        out["oof_y"] = np.concatenate(best_oof_y)
        out["oof_fold"] = np.concatenate(best_oof_f)
    return out


def main() -> None:
    t0 = time.time()
    eq = verify_exact_sum_mean_equivalence()
    stage = c.stage()
    g1_dir = stage / "gate1_v1"
    g1_dir.mkdir(parents=True, exist_ok=True)

    hist_sum_cands = [(l, l) for l in c.HIST_SUM_LAM_GRID]
    ext_sum_cands = [(l, l) for l in c.EXT_SUM_LAM_GRID]
    mean_full_cands = [(l, l) for l in c.MEAN_FULL_LAM_GRID]
    mean_sep_cands = [(la, li) for la in c.MEAN_SEP_ADD_GRID for li in c.MEAN_SEP_INT_GRID]
    mean_sep_matched_cands = [(la, li) for la in (1e-2, 1e-1, 1.0) for li in (1e-2, 1e-1, 1.0, 10.0, 100.0)]  # 15 matched to mean_full

    all_rows = []
    for B in c.BUDGETS:
        for seed in c.COMM_SEEDS:
            out_path = g1_dir / f"B{B}_seed{seed}.json"
            if out_path.is_file():
                cached = c.read_json(out_path)
                if cached.get("status") == "complete":
                    all_rows.append(cached)
                    continue
            sp = sd7e.StrictSeedPool(seed, max_budget=max(c.BUDGETS))
            data = sp.prepare_strict_budget(B, c.DIM)
            elig = [f for f in data["inner"] if f["eligible"]]

            # PREV
            p0 = float(np.clip(data["y_train"].mean(), 1e-6, 1.0 - 1e-6))
            b_prev = math.log(p0 / (1.0 - p0))
            m_prev = c.metrics_from_raw_logit(np.full(data["y_eval"].size, b_prev), data["y_eval"])

            specs = [
                ("HIST_SUM_CVX", hist_sum_cands, "sum", "bilinear", True),
                ("EXT_SUM_CVX", ext_sum_cands, "sum", "bilinear", False),
                ("MEAN_FULL_CVX", mean_full_cands, "mean", "bilinear", True),
                ("MEAN_SEP_CVX_15", mean_sep_matched_cands, "mean", "bilinear", False),
                ("MEAN_SEP_CVX_30", mean_sep_cands, "mean", "bilinear", True),
                ("SUM_LIN_ADD", ext_sum_cands, "sum", "add", False),
                ("MEAN_LIN_ADD", mean_full_cands, "mean", "add", False),
            ]
            models = {"PREV": {"metrics": m_prev, "b_prev": b_prev}}
            npz_dict: dict[str, np.ndarray] = {"y_eval": data["y_eval"], "b_prev": np.array([b_prev])}
            for name, cands, lmode, mmode, save_oof in specs:
                res = select_and_refit(data, elig, cands, lmode, mmode, return_oof=save_oof)
                npz_dict[f"{name}__z_ev"] = res.pop("z_ev")
                if "oof_z" in res:
                    npz_dict[f"{name}__oof_z"] = res.pop("oof_z")
                    npz_dict[f"{name}__oof_y"] = res.pop("oof_y")
                    npz_dict[f"{name}__oof_fold"] = res.pop("oof_fold")
                models[name] = res
            np.savez(g1_dir / f"B{B}_seed{seed}.npz", **npz_dict)
            rec = {"status": "complete", "budget": B, "seed": seed, "models": models}
            c.write_json(out_path, rec)
            all_rows.append(rec)

    # Aggregate summary by (B, model)
    summary = []
    for B in c.BUDGETS:
        rs = [r for r in all_rows if r["budget"] == B]
        for name in ("PREV", "SUM_LIN_ADD", "MEAN_LIN_ADD", "HIST_SUM_CVX", "EXT_SUM_CVX",
                     "MEAN_FULL_CVX", "MEAN_SEP_CVX_15", "MEAN_SEP_CVX_30"):
            nlls = [r["models"][name]["metrics"]["nll"] for r in rs]
            aucs = [r["models"][name]["metrics"]["auroc"] for r in rs if r["models"][name]["metrics"]["auroc"] is not None]
            auprcs = [r["models"][name]["metrics"]["auprc"] for r in rs if r["models"][name]["metrics"]["auprc"] is not None]
            b_add = sum(1 for r in rs if r["models"][name].get("hit_boundary_add"))
            b_int = sum(1 for r in rs if r["models"][name].get("hit_boundary_int"))
            unconv = sum(int(r["models"][name].get("n_unconverged_candidates", 0)) for r in rs)
            summary.append({
                "budget": B, "model": name,
                "mean_nll": float(np.mean(nlls)),
                "mean_auroc": float(np.mean(aucs)) if aucs else None,
                "mean_auprc": float(np.mean(auprcs)) if auprcs else None,
                "n_boundary_add": b_add, "n_boundary_int": b_int,
                "n_unconverged_cands": unconv,
            })

    receipt = {
        "schema_version": "paper_a_a2s7f_gate1_v1",
        "status": "A2S7F_GATE1_COMPLETE",
        "date": "2026-12-24",
        "sum_mean_equivalence_check": eq,
        "summary": summary,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S7F_GATE1_REG_RECEIPT.json", receipt)
    print(json.dumps({"status": receipt["status"], "eq": eq, "elapsed_s": receipt["elapsed_s"]}, indent=2))
    for r in summary:
        print(f"B={r['budget']:4d} {r['model']:16s} | NLL={r['mean_nll']:.4f} AUC={r['mean_auroc'] or 0:.3f} AUPRC={r['mean_auprc'] or 0:.3f} bnd=({r['n_boundary_add']},{r['n_boundary_int']}) unc={r['n_unconverged_cands']}")


if __name__ == "__main__":
    main()

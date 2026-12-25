"""A2-S8C Gate 1 & Gate 2: Well-posed intercept-regularized & interaction-specific
regularization convex bilinear runner on identical S8B nested manifests.

Models fit per (task, fold, ord, budget_pct) with consistent lam_b = 1e-4:
  - U1_LIN_REG, U2_LIN_REG, LIN_ADD_REG (exact lam_int = +inf)
  - EXT_SUM_CVX_REG (sum-loss, 17-point log grid, mean-scale conditioning)
  - MEAN_FULL_CVX_REG (tied lam_add = lam_int, 15-point log grid)
  - MEAN_SEP_FINITE (8x10 log grid + all 15 tied grid pairs)
  - MEAN_SEP_WITH_INF (MEAN_SEP_FINITE union exact ADD boundary lam_int = +inf)

Zero silent middle-grid fallbacks: raises RuntimeError if ALL candidates fail
to converge in inner selection or if ANY outer refit fails to converge.
Saves atomic per-(task, fold, ord, bp) JSON + .npz logits under paper_a-a2s8c/runs_cvx_v1/.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np

from acmmm.paper_a import a2s8c_common as c


def _select_1d(inner_cache, K: int, mode: str, lgrid: tuple[float, ...], loss_mode: str, lam_b: float):
    best_v = float("inf")
    best_lam = None
    n_unc = 0
    for lam in lgrid:
        vs = []
        ok = True
        for ic in inner_cache:
            if mode == "u1":
                Xa = ic["Z1_tr"]; Xv = ic["Z1_va"]; Xi = None
            elif mode == "u2":
                Xa = ic["Z2_tr"]; Xv = ic["Z2_va"]; Xi = None
            elif mode == "add":
                Xa = ic["Xa_tr"]; Xv = ic["Xa_va"]; Xi = None
            else:
                Xa = ic["Xa_tr"]; Xv = ic["Xf_va"]; Xi = ic["Xi_tr"]
            li = None if Xi is None else lam
            fit = c.fit_convex_sep_reg(Xa, Xi, ic["y_tr"], K, lam_add=lam, lam_int=li, lam_b=lam_b, loss_mode=loss_mode)
            if not fit["success"]:
                n_unc += 1
                ok = False
                break
            Lv = c.predict_cvx_logits(fit, Xv)
            vs.append(c.metrics_from_logits(Lv, ic["y_va"], ic["g_va"])["group_nll"])
        if not ok:
            continue
        mv = float(np.mean(vs))
        # Prefer larger lam on ties within 1e-12
        if mv < best_v - 1e-12 or (abs(mv - best_v) <= 1e-12 and (best_lam is None or lam > best_lam)):
            best_v = mv
            best_lam = float(lam)
    if best_lam is None:
        raise RuntimeError(f"ALL candidates failed to converge for mode={mode} loss={loss_mode}")
    return best_lam, best_v, n_unc


def run_cvx(tasks: tuple[str, ...], folds: tuple[int, ...] | None = None, lam_b: float = c.PRIMARY_LAM_B) -> None:
    t0 = time.time()
    priv = c.read_json(c.S8B_STAGE / "manifests_v1/nested_splits_private_v1.json")["datasets"]
    out_root = c.stage() / "runs_cvx_v1"
    sep_grid_inf = c.build_sep_grid(include_inf=True)
    tied_set = set(c.TIED_LAM_GRID_15)

    for task in tasks:
        X1, X2, y, groups = c.load_task_arrays(task)
        K = c.TASK_K[task]
        g_to_r: dict[str, list[int]] = {}
        for i, g in enumerate(groups.tolist()):
            g_to_r.setdefault(str(g), []).append(i)

        for fobj in priv[task]["outer_folds"]:
            f = int(fobj["fold"])
            if folds is not None and f not in folds:
                continue
            ev_r = np.array([i for g in fobj["eval_groups"] for i in g_to_r[g]], dtype=np.int64)
            y_ev, g_ev = y[ev_r], groups[ev_r]

            for ord_i in c.ORDERINGS:
                for bp in c.BUDGET_PCTS:
                    if bp == 100 and ord_i > 0:
                        continue
                    out_p = out_root / task / f"f{f}_o{ord_i}_b{bp}.json"
                    if out_p.is_file() and c.read_json(out_p).get("status") == "complete":
                        continue
                    bobj = fobj["orderings"][str(ord_i)][str(bp)]
                    sel_r = np.array([i for g in bobj["selected_groups"] for i in g_to_r[g]], dtype=np.int64)

                    # Cache inner-fold preprocessed designs once
                    inner_cache = []
                    for inf in bobj["inner_folds"]:
                        tr_r = np.array([i for g in inf["train_groups"] for i in g_to_r[g]], dtype=np.int64)
                        va_r = np.array([i for g in inf["val_groups"] for i in g_to_r[g]], dtype=np.int64)
                        z1t, z2t, z1v, z2v, _ = c.preprocess_pair_train_only(X1[tr_r], X2[tr_r], X1[va_r], X2[va_r], c.DIM)
                        Xa_t = np.column_stack([z1t, z2t])
                        Xa_v = np.column_stack([z1v, z2v])
                        Xi_t = (z1t[:, :, None] * z2t[:, None, :]).reshape(z1t.shape[0], -1)
                        Xi_v = (z1v[:, :, None] * z2v[:, None, :]).reshape(z1v.shape[0], -1)
                        inner_cache.append({
                            "Z1_tr": z1t, "Z2_tr": z2t, "Z1_va": z1v, "Z2_va": z2v,
                            "Xa_tr": Xa_t, "Xa_va": Xa_v, "Xi_tr": Xi_t,
                            "Xf_va": np.column_stack([Xa_v, Xi_v]),
                            "y_tr": y[tr_r], "y_va": y[va_r], "g_va": groups[va_r],
                        })

                    Z1o, Z2o, Z1e, Z2e, pre_meta = c.preprocess_pair_train_only(X1[sel_r], X2[sel_r], X1[ev_r], X2[ev_r], c.DIM)
                    Xa_o = np.column_stack([Z1o, Z2o])
                    Xa_e = np.column_stack([Z1e, Z2e])
                    Xi_o = (Z1o[:, :, None] * Z2o[:, None, :]).reshape(Z1o.shape[0], -1)
                    Xi_e = (Z1e[:, :, None] * Z2e[:, None, :]).reshape(Z1e.shape[0], -1)
                    Xf_e = np.column_stack([Xa_e, Xi_e])
                    y_tr = y[sel_r]

                    models_out: dict[str, Any] = {}
                    logits_save: dict[str, np.ndarray] = {"y_eval": y_ev, "g_eval": g_ev}

                    # 1D models: U1_LIN_REG, U2_LIN_REG, LIN_ADD_REG, EXT_SUM_CVX_REG
                    for mname, mode, lgrid, lmode, Xo_a, Xo_i, Xe in (
                        ("U1_LIN_REG", "u1", c.TIED_LAM_GRID_15, "mean", Z1o, None, Z1e),
                        ("U2_LIN_REG", "u2", c.TIED_LAM_GRID_15, "mean", Z2o, None, Z2e),
                        ("LIN_ADD_REG", "add", c.TIED_LAM_GRID_15, "mean", Xa_o, None, Xa_e),
                        ("EXT_SUM_CVX_REG", "bilinear", c.EXT_SUM_LAM_GRID_17, "sum", Xa_o, Xi_o, Xf_e),
                    ):
                        sl, sv, nu = _select_1d(inner_cache, K, mode, lgrid, lmode, lam_b)
                        fit_o = c.fit_convex_sep_reg(Xo_a, Xo_i, y_tr, K, lam_add=sl, lam_int=(None if Xo_i is None else sl), lam_b=lam_b, loss_mode=lmode)
                        if not fit_o["success"]:
                            raise RuntimeError(f"Outer refit unconverged: {task} f={f} o={ord_i} b={bp} {mname} grad={fit_o['max_grad_norm']}")
                        Le = c.predict_cvx_logits(fit_o, Xe)
                        models_out[mname] = {
                            "selected_lam_add": sl,
                            "selected_lam_int": None if Xo_i is None else sl,
                            "best_inner_val_nll": sv,
                            "n_unconverged_inner": nu,
                            "outer_grad_norm": fit_o["max_grad_norm"],
                            "outer_solver": fit_o["solver_used"],
                            "w_add_frob": fit_o["w_add_frob"],
                            "w_int_frob": fit_o["w_int_frob"],
                            "b_sum": fit_o["b_sum"],
                            "metrics": c.metrics_from_logits(Le, y_ev, g_ev),
                            "group_nll": c.group_nll_by_group(Le, y_ev, g_ev),
                        }
                        logits_save[mname] = Le

                    # Single unified sweep over sep_grid_inf derives ALL THREE nested models:
                    #   - MEAN_FULL_CVX_REG (tied pairs in TIED_LAM_GRID_15)
                    #   - MEAN_SEP_FINITE   (all finite pairs in sep_grid_inf)
                    #   - MEAN_SEP_WITH_INF (all pairs incl. exact ADD boundary lam_int=inf)
                    best = {
                        "MEAN_FULL_CVX_REG": (float("inf"), None, 0),
                        "MEAN_SEP_FINITE": (float("inf"), None, 0),
                        "MEAN_SEP_WITH_INF": (float("inf"), None, 0),
                    }
                    n_unc_sep = 0
                    for (la, li) in sep_grid_inf:
                        is_inf = math.isinf(li)
                        vs = []
                        ok = True
                        for ic in inner_cache:
                            fit = c.fit_convex_sep_reg(
                                ic["Xa_tr"], None if is_inf else ic["Xi_tr"], ic["y_tr"], K,
                                lam_add=la, lam_int=li, lam_b=lam_b, loss_mode="mean",
                            )
                            if not fit["success"]:
                                n_unc_sep += 1
                                ok = False
                                break
                            Lv = c.predict_cvx_logits(fit, ic["Xa_va"] if is_inf else ic["Xf_va"])
                            vs.append(c.metrics_from_logits(Lv, ic["y_va"], ic["g_va"])["group_nll"])
                        if not ok:
                            continue
                        mv = float(np.mean(vs))
                        def _upd(key: str):
                            bv, bp_pair, _ = best[key]
                            if mv < bv - 1e-12:
                                best[key] = (mv, (la, li), 0)
                        if (not is_inf) and (la == li) and (la in tied_set):
                            _upd("MEAN_FULL_CVX_REG")
                        if not is_inf:
                            _upd("MEAN_SEP_FINITE")
                        _upd("MEAN_SEP_WITH_INF")

                    # Fit outer models for each of the 3 nested selectors (reusing identical (la, li) fits!)
                    outer_cache: dict[tuple[float, float], tuple[dict[str, Any], np.ndarray]] = {}
                    for mname in ("MEAN_FULL_CVX_REG", "MEAN_SEP_FINITE", "MEAN_SEP_WITH_INF"):
                        bv, pair, _ = best[mname]
                        if pair is None:
                            raise RuntimeError(f"ALL candidates failed for {mname} {task} f={f} o={ord_i} b={bp}")
                        if pair not in outer_cache:
                            la, li = pair
                            is_inf = math.isinf(li)
                            fit_o = c.fit_convex_sep_reg(
                                Xa_o, None if is_inf else Xi_o, y_tr, K,
                                lam_add=la, lam_int=li, lam_b=lam_b, loss_mode="mean",
                            )
                            if not fit_o["success"]:
                                raise RuntimeError(f"Outer refit unconverged: {task} f={f} o={ord_i} b={bp} {mname} {pair} grad={fit_o['max_grad_norm']}")
                            Le = c.predict_cvx_logits(fit_o, Xa_e if is_inf else Xf_e)
                            outer_cache[pair] = (fit_o, Le)
                        fit_o, Le = outer_cache[pair]
                        la, li = pair
                        models_out[mname] = {
                            "selected_lam_add": la,
                            "selected_lam_int": "inf" if math.isinf(li) else li,
                            "is_add_boundary_inf": bool(math.isinf(li)),
                            "best_inner_val_nll": bv,
                            "n_unconverged_inner": n_unc_sep,
                            "outer_grad_norm": fit_o["max_grad_norm"],
                            "outer_solver": fit_o["solver_used"],
                            "w_add_frob": fit_o["w_add_frob"],
                            "w_int_frob": fit_o["w_int_frob"],
                            "b_sum": fit_o["b_sum"],
                            "metrics": c.metrics_from_logits(Le, y_ev, g_ev),
                            "group_nll": c.group_nll_by_group(Le, y_ev, g_ev),
                        }
                        logits_save[mname] = Le

                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(out_p.with_suffix(".npz"), **logits_save)
                    c.write_json(out_p, {
                        "status": "complete", "task": task, "fold": f, "ord": ord_i, "budget_pct": bp,
                        "lam_b": float(lam_b),
                        "pre_meta": pre_meta,
                        "models": models_out,
                    })
                    print(f"[S8C CVX] {task} f={f} o={ord_i} b={bp} sep_inf={models_out['MEAN_SEP_WITH_INF']['is_add_boundary_inf']} ({time.time() - t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=list(c.TASKS))
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--lam-b", type=float, default=c.PRIMARY_LAM_B)
    args = ap.parse_args()
    folds = tuple(args.folds) if args.folds is not None else None
    run_cvx(tuple(args.tasks), folds, lam_b=args.lam_b)


if __name__ == "__main__":
    main()

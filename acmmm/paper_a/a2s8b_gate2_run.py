"""A2-S8B Gate 2: Real-data supervision-dependent interaction learning runner.

Runs all 4 authorized development tasks (Enrico, UCI HAR, CMU-MOSI L+V, CMU-MOSI L+A)
under the genuinely nested, label-blind manifests (paper_a-a2s8b/manifests_v1/).
ZERO official test or reserve access.

Shares 100% outer-train fits across all 3 orderings (ord=0 computes 100%, ord=1,2 reuse).
Saves atomic per-(task, fold, ord, bp) JSON + prediction-level .npz logits under
paper_a-a2s8b/runs_v1/ so Gates 3, 4, and 5 operate purely on saved predictions!

Modes:
  --mode cvx    (CPU: PREV, U1_LIN, U2_LIN, LIN_ADD, EXT_SUM_CVX, MEAN_FULL_CVX)
  --mode neural (GPU: NL_ADD_SINGLE/ENS3, MIF_SINGLE/ENS3)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np

from acmmm.paper_a import a2s8b_common as c


def _group_bal_nll(logits: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    return float(c.metrics_from_logits(logits, y, groups)["group_nll"])


def _select_cvx_inner(
    inner_cache: list[dict[str, Any]], K: int, mode: str,
    lam_grid: tuple[float, ...], loss_mode: str,
) -> tuple[float, int]:
    best_v = float("inf")
    best_lam = float(lam_grid[len(lam_grid) // 2])
    n_unconv = 0
    for lam in lam_grid:
        vals = []
        ok = True
        for ic in inner_cache:
            X_tr = c.build_design(ic["Z1_tr"], ic["Z2_tr"], mode)
            X_va = c.build_design(ic["Z1_va"], ic["Z2_va"], mode)
            fit = c.fit_convex_logistic(X_tr, ic["y_tr"], K, lam=lam, loss_mode=loss_mode)
            if not fit["success"]:
                n_unconv += 1
                ok = False
                break
            Lv = c.predict_cvx_logits(fit, X_va)
            vals.append(_group_bal_nll(Lv, ic["y_va"], ic["g_va"]))
        if not ok:
            continue
        mv = float(np.mean(vals))
        if mv < best_v - 1e-12:
            best_v = mv
            best_lam = float(lam)
    return best_lam, n_unconv


def run_cvx(tasks: tuple[str, ...], folds: tuple[int, ...] | None = None) -> None:
    t0 = time.time()
    priv = c.read_json(c.stage() / "manifests_v1/nested_splits_private_v1.json")["datasets"]
    out_root = c.stage() / "runs_cvx_v1"

    for task in tasks:
        X1, X2, y, groups = c.load_task_arrays(task)
        K = c.TASK_K[task]
        g_to_rows: dict[str, list[int]] = {}
        for i, g in enumerate(groups.tolist()):
            g_to_rows.setdefault(str(g), []).append(i)
        ds_m = priv[task]

        for fobj in ds_m["outer_folds"]:
            f = int(fobj["fold"])
            if folds is not None and f not in folds:
                continue
            ev_r = np.array([i for g in fobj["eval_groups"] for i in g_to_rows[g]], dtype=np.int64)
            y_ev, g_ev = y[ev_r], groups[ev_r]

            for ord_i in c.ORDERINGS:
                for bp in c.BUDGET_PCTS:
                    if bp == 100 and ord_i > 0:
                        continue  # Shared 100% across all 3 orderings!
                    out_p = out_root / task / f"f{f}_o{ord_i}_b{bp}.json"
                    if out_p.is_file() and c.read_json(out_p).get("status") == "complete":
                        continue
                    bobj = fobj["orderings"][str(ord_i)][str(bp)]
                    sel_r = np.array([i for g in bobj["selected_groups"] for i in g_to_rows[g]], dtype=np.int64)

                    # Cache inner-fold preprocessing once per (task, f, ord, bp)
                    inner_cache = []
                    for inf in bobj["inner_folds"]:
                        tr_r = np.array([i for g in inf["train_groups"] for i in g_to_rows[g]], dtype=np.int64)
                        va_r = np.array([i for g in inf["val_groups"] for i in g_to_rows[g]], dtype=np.int64)
                        Z1t, Z2t, Z1v, Z2v, _ = c.preprocess_pair_train_only(X1[tr_r], X2[tr_r], X1[va_r], X2[va_r], c.DIM)
                        inner_cache.append({
                            "Z1_tr": Z1t, "Z2_tr": Z2t, "Z1_va": Z1v, "Z2_va": Z2v,
                            "y_tr": y[tr_r], "y_va": y[va_r], "g_va": groups[va_r],
                        })

                    # Outer preprocessing strictly on selected_groups
                    Z1o, Z2o, Z1e, Z2e, pre_meta = c.preprocess_pair_train_only(X1[sel_r], X2[sel_r], X1[ev_r], X2[ev_r], c.DIM)
                    y_tr = y[sel_r]

                    models_out: dict[str, Any] = {}
                    logits_save: dict[str, np.ndarray] = {"y_eval": y_ev, "g_eval": g_ev}

                    # PREV (Laplace-smoothed over all K classes)
                    bp_vec = c.prev_logits_from_counts(y_tr, K)
                    L_prev = np.broadcast_to(bp_vec[None, :], (y_ev.size, K)).copy()
                    models_out["PREV"] = {
                        "metrics": c.metrics_from_logits(L_prev, y_ev, g_ev),
                        "group_nll": c.group_nll_by_group(L_prev, y_ev, g_ev),
                    }
                    logits_save["PREV"] = L_prev
                    logits_save["b_prev"] = bp_vec

                    specs = (
                        ("U1_LIN", "u1", c.MEAN_FULL_LAM_GRID, "mean"),
                        ("U2_LIN", "u2", c.MEAN_FULL_LAM_GRID, "mean"),
                        ("LIN_ADD", "add", c.MEAN_FULL_LAM_GRID, "mean"),
                        ("EXT_SUM_CVX", "bilinear", c.EXT_SUM_LAM_GRID, "sum"),
                        ("MEAN_FULL_CVX", "bilinear", c.MEAN_FULL_LAM_GRID, "mean"),
                    )
                    for mname, mode, lgrid, lmode in specs:
                        sel_lam, n_unc = _select_cvx_inner(inner_cache, K, mode, lgrid, lmode)
                        Xo = c.build_design(Z1o, Z2o, mode)
                        Xe = c.build_design(Z1e, Z2e, mode)
                        fit_o = c.fit_convex_logistic(Xo, y_tr, K, lam=sel_lam, loss_mode=lmode)
                        if not fit_o["success"]:
                            # Safe fallback to warm-tightened stronger tolerance check only recorded explicitly
                            raise RuntimeError(f"Outer refit unconverged: {task} f={f} o={ord_i} b={bp} {mname} lam={sel_lam} grad={fit_o['max_grad_norm']}")
                        Le = c.predict_cvx_logits(fit_o, Xe)
                        models_out[mname] = {
                            "selected_lam": sel_lam,
                            "hit_boundary": bool(sel_lam in (lgrid[0], lgrid[-1])),
                            "n_unconverged_inner": n_unc,
                            "outer_grad_norm": fit_o["max_grad_norm"],
                            "outer_solver": fit_o["solver_used"],
                            "used_svd": fit_o["used_svd"],
                            "w_frob": fit_o["w_frob"],
                            "metrics": c.metrics_from_logits(Le, y_ev, g_ev),
                            "group_nll": c.group_nll_by_group(Le, y_ev, g_ev),
                        }
                        logits_save[mname] = Le

                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(out_p.with_suffix(".npz"), **logits_save)
                    c.write_json(out_p, {
                        "status": "complete", "task": task, "fold": f, "ord": ord_i, "budget_pct": bp,
                        "n_selected_groups": bobj["n_selected_groups"],
                        "n_selected_rows": bobj["n_selected_rows"],
                        "pre_meta": pre_meta,
                        "models": models_out,
                    })
                    print(f"[CVX DONE] {task} f={f} o={ord_i} b={bp} ({time.time() - t0:.1f}s)", flush=True)


def run_neural(tasks: tuple[str, ...]) -> None:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from acmmm.paper_a import a2s7e_models as M7E

    t0 = time.time()
    priv = c.read_json(c.stage() / "manifests_v1/nested_splits_private_v1.json")["datasets"]
    out_root = c.stage() / "runs_neural_v1"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def make_model(arch: str, K: int, init_seed: int):
        torch.manual_seed(int(init_seed))
        np.random.seed(int(init_seed))
        mod = M7E.NeuralFusion(arch, d=c.DIM, h=64, hf=128, lrtf_rank=16, lrtf_out=32, mif_out=16, device=device)
        if K != 2:
            if arch == "MIF":
                mod.head = nn.Linear(16, K)
            elif arch == "NL_ADD":
                mod.head1 = nn.Linear(64, K)
                mod.head2 = nn.Linear(64, K)
        return mod.to(device)

    def train_one(arch, K, Z1t, Z2t, yt, lr, wd, init_seed, *, epochs, Z1v=None, Z2v=None, yv=None, gv=None, max_ep=150, patience=25):
        mod = make_model(arch, K, init_seed)
        tx1 = torch.as_tensor(Z1t, dtype=torch.float32, device=device)
        tx2 = torch.as_tensor(Z2t, dtype=torch.float32, device=device)
        ty = torch.as_tensor(yt, dtype=torch.int64, device=device)
        opt = torch.optim.AdamW(mod.parameters(), lr=float(lr), weight_decay=float(wd))
        rng_b = torch.Generator(device="cpu").manual_seed(int(init_seed) + 777)
        n = int(ty.numel()); bs = min(256, n)
        has_v = Z1v is not None and Z2v is not None and yv is not None
        if has_v:
            vx1 = torch.as_tensor(Z1v, dtype=torch.float32, device=device)
            vx2 = torch.as_tensor(Z2v, dtype=torch.float32, device=device)
            loops = max_ep
        else:
            loops = int(epochs)
        best_v, best_ep = float("inf"), 1
        for ep in range(1, loops + 1):
            mod.train()
            pm = torch.randperm(n, generator=rng_b)
            for s in range(0, n, bs):
                idx = pm[s:s + bs].to(device)
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(mod(tx1[idx], tx2[idx]), ty[idx]).backward()
                opt.step()
            if has_v:
                mod.eval()
                with torch.no_grad():
                    lv = mod(vx1, vx2).cpu().numpy().astype(np.float64)
                vn = _group_bal_nll(lv, yv, gv)
                if vn < best_v - 1e-12:
                    best_v, best_ep = vn, ep
                if ep - best_ep >= patience:
                    break
        return mod, best_v, best_ep

    def eval_logits(mod, Z1, Z2) -> np.ndarray:
        mod.eval()
        with torch.no_grad():
            L = mod(
                torch.as_tensor(Z1, dtype=torch.float32, device=device),
                torch.as_tensor(Z2, dtype=torch.float32, device=device),
            ).cpu().numpy().astype(np.float64)
        return L - np.mean(L, axis=1, keepdims=True)

    for task in tasks:
        X1, X2, y, groups = c.load_task_arrays(task)
        K = c.TASK_K[task]
        g_to_rows: dict[str, list[int]] = {}
        for i, g in enumerate(groups.tolist()):
            g_to_rows.setdefault(str(g), []).append(i)
        ds_m = priv[task]

        for fobj in ds_m["outer_folds"]:
            f = int(fobj["fold"])
            ev_r = np.array([i for g in fobj["eval_groups"] for i in g_to_rows[g]], dtype=np.int64)
            y_ev, g_ev = y[ev_r], groups[ev_r]

            for ord_i in c.ORDERINGS:
                for bp in c.BUDGET_PCTS:
                    if bp == 100 and ord_i > 0:
                        continue
                    out_p = out_root / task / f"f{f}_o{ord_i}_b{bp}.json"
                    if out_p.is_file() and c.read_json(out_p).get("status") == "complete":
                        continue
                    bobj = fobj["orderings"][str(ord_i)][str(bp)]
                    sel_r = np.array([i for g in bobj["selected_groups"] for i in g_to_rows[g]], dtype=np.int64)
                    inner_cache = []
                    for inf in bobj["inner_folds"]:
                        tr_r = np.array([i for g in inf["train_groups"] for i in g_to_rows[g]], dtype=np.int64)
                        va_r = np.array([i for g in inf["val_groups"] for i in g_to_rows[g]], dtype=np.int64)
                        Z1t, Z2t, Z1v, Z2v, _ = c.preprocess_pair_train_only(X1[tr_r], X2[tr_r], X1[va_r], X2[va_r], c.DIM)
                        inner_cache.append({
                            "Z1_tr": Z1t, "Z2_tr": Z2t, "Z1_va": Z1v, "Z2_va": Z2v,
                            "y_tr": y[tr_r], "y_va": y[va_r], "g_va": groups[va_r],
                        })
                    Z1o, Z2o, Z1e, Z2e, pre_meta = c.preprocess_pair_train_only(X1[sel_r], X2[sel_r], X1[ev_r], X2[ev_r], c.DIM)
                    y_tr = y[sel_r]

                    models_out: dict[str, Any] = {}
                    logits_save: dict[str, np.ndarray] = {"y_eval": y_ev, "g_eval": g_ev}
                    for arch in ("NL_ADD", "MIF"):
                        best_hp_v = float("inf")
                        sel_lr, sel_wd, sel_ep = 1e-3, 1e-4, 20
                        for (lr, wd) in c.NEURAL_HP_GRID:
                            vs, eps = [], []
                            for ic in inner_cache:
                                _, bv, be = train_one(
                                    arch, K, ic["Z1_tr"], ic["Z2_tr"], ic["y_tr"], lr, wd, 42,
                                    epochs=150, Z1v=ic["Z1_va"], Z2v=ic["Z2_va"], yv=ic["y_va"], gv=ic["g_va"],
                                )
                                vs.append(bv); eps.append(be)
                            mv = float(np.mean(vs))
                            if mv < best_hp_v - 1e-12:
                                best_hp_v = mv
                                sel_lr, sel_wd = float(lr), float(wd)
                                sel_ep = max(1, int(round(float(np.mean(eps)))))

                        init_L = []
                        init_metrics = []
                        init_gnll = []
                        for iseed in c.INIT_SEEDS:
                            mod_o, _, _ = train_one(arch, K, Z1o, Z2o, y_tr, sel_lr, sel_wd, iseed, epochs=sel_ep)
                            Le = eval_logits(mod_o, Z1e, Z2e)
                            init_L.append(Le)
                            init_metrics.append(c.metrics_from_logits(Le, y_ev, g_ev))
                            init_gnll.append(c.group_nll_by_group(Le, y_ev, g_ev))
                            logits_save[f"{arch}_init{iseed}"] = Le

                        # SINGLE = avg individual-init metrics & per-group NLLs
                        avg_m = {
                            k: (float(np.mean([im[k] for im in init_metrics if im[k] is not None])) if any(im[k] is not None for im in init_metrics) else None)
                            for k in init_metrics[0].keys()
                        }
                        avg_gnll = {g: float(np.mean([ig[g] for ig in init_gnll])) for g in init_gnll[0].keys()}
                        models_out[f"{arch}_SINGLE"] = {
                            "selected_lr": sel_lr, "selected_wd": sel_wd, "selected_epochs": sel_ep,
                            "best_inner_val_nll": best_hp_v,
                            "metrics": avg_m, "group_nll": avg_gnll,
                        }
                        # ENS3 = metrics from 3-init averaged logits
                        L_ens = np.mean(init_L, axis=0)
                        logits_save[f"{arch}_ENS3"] = L_ens
                        models_out[f"{arch}_ENS3"] = {
                            "selected_lr": sel_lr, "selected_wd": sel_wd, "selected_epochs": sel_ep,
                            "metrics": c.metrics_from_logits(L_ens, y_ev, g_ev),
                            "group_nll": c.group_nll_by_group(L_ens, y_ev, g_ev),
                        }

                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(out_p.with_suffix(".npz"), **logits_save)
                    c.write_json(out_p, {
                        "status": "complete", "task": task, "fold": f, "ord": ord_i, "budget_pct": bp,
                        "device": str(device), "pre_meta": pre_meta, "models": models_out,
                    })
                    print(f"[NEURAL DONE] {task} f={f} o={ord_i} b={bp} dev={device} ({time.time() - t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cvx", "neural"), required=True)
    ap.add_argument("--tasks", nargs="*", default=list(c.TASKS))
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    args = ap.parse_args()
    folds = tuple(args.folds) if args.folds is not None else None
    if args.mode == "cvx":
        run_cvx(tuple(args.tasks), folds)
    else:
        run_neural(tuple(args.tasks))


if __name__ == "__main__":
    main()

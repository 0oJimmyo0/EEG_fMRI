"""A2-S8B Gate 3: Genuinely nested group-disjoint scalar temperature & shrinkage calibration.

Evaluates scalar multiclass temperature scaling (TEMP) and prevalence-centered
logit shrinkage (SHRINK) on:
  - EXT_SUM_CVX, MEAN_FULL_CVX (CPU)
  - NL_ADD_SINGLE, NL_ADD_ENS3, MIF_SINGLE, MIF_ENS3 (GPU)

Each calibration fold f in {0,1,2} inside selected_groups is excluded from PCA,
HP selection, early stopping, AND fitting of the predictor generating its OOF logits.
Runs synthetic positive controls (T_true=2.5, T_true=1.0, constant predictor, binary
ranking invariance). Saves per-case outputs under paper_a-a2s8b/calib_v1/.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

from acmmm.paper_a import a2s8b_common as c


def run_positive_controls() -> dict[str, Any]:
    rng = np.random.default_rng(8803)
    L_true = rng.normal(0.0, 1.4, size=(2000, 4))
    L_true -= L_true.mean(axis=1, keepdims=True)
    probs = np.exp(L_true - logsumexp(L_true, axis=1, keepdims=True))
    y = np.array([rng.choice(4, p=probs[i]) for i in range(2000)], dtype=np.int64)
    T_bad = c.fit_temp_multiclass(L_true * 2.5, y)
    T_ok = c.fit_temp_multiclass(L_true, y)
    T_const = c.fit_temp_multiclass(np.zeros((200, 4)), y[:200])
    # Binary ranking invariance
    Lb = rng.normal(0.0, 1.5, size=(1000, 2))
    yb = (Lb[:, 1] - Lb[:, 0] + rng.normal(0.0, 1.0, size=1000) > 0).astype(np.int64)
    Tb = c.fit_temp_multiclass(Lb, yb)
    a0 = float(roc_auc_score(yb, Lb[:, 1] - Lb[:, 0]))
    a1 = float(roc_auc_score(yb, (Lb[:, 1] - Lb[:, 0]) / Tb))
    assert abs(T_bad - 2.5) < 0.25 and abs(T_ok - 1.0) < 0.15 and T_const == 1.0 and abs(a0 - a1) <= 1e-12
    return {
        "passed": True,
        "temp_recovery_true2p5": T_bad,
        "temp_recovery_true1": T_ok,
        "const_temp_fallback": T_const,
        "binary_ranking_invariance_diff": abs(a0 - a1),
    }


def _nested_2fold_groups(sel_groups: list[str], task: str, f: int, cf: int) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(np.random.SeedSequence([0xA2, 0x58, 0xC3, c.TASK_CODE[task], f, cf]))
    perm = [sel_groups[int(i)] for i in rng.permutation(len(sel_groups))]
    g0 = sorted([g for pos, g in enumerate(perm) if pos % 2 == 0])
    g1 = sorted([g for pos, g in enumerate(perm) if pos % 2 == 1])
    return g0, g1


def _eval_cal(oof_L: np.ndarray, oof_y: np.ndarray, L_ev: np.ndarray, y_ev: np.ndarray, g_ev: np.ndarray, b_prev: np.ndarray) -> dict[str, Any]:
    if oof_y.size == 0 or len(np.unique(oof_y)) < 2:
        m = c.metrics_from_logits(L_ev, y_ev, g_ev)
        return {"T": 1.0, "alpha": 1.0, "feasible": False, "ORIG": m, "TEMP": m, "SHRINK": m}
    T = c.fit_temp_multiclass(oof_L, oof_y)
    a = c.fit_shrink_multiclass(oof_L, oof_y, b_prev)
    bp = b_prev[None, :]
    return {
        "T": T, "alpha": a, "feasible": True,
        "ORIG": c.metrics_from_logits(L_ev, y_ev, g_ev),
        "TEMP": c.metrics_from_logits(L_ev / T, y_ev, g_ev),
        "SHRINK": c.metrics_from_logits(bp + a * (L_ev - bp), y_ev, g_ev),
    }


def run_calib_cvx(tasks: tuple[str, ...], folds: tuple[int, ...] | None = None) -> None:
    t0 = time.time()
    priv = c.read_json(c.stage() / "manifests_v1/nested_splits_private_v1.json")["datasets"]
    cvx_root = c.stage() / "runs_cvx_v1"
    out_root = c.stage() / "calib_cvx_v1"
    for task in tasks:
        X1, X2, y, groups = c.load_task_arrays(task)
        K = c.TASK_K[task]
        g_to_rows: dict[str, list[int]] = {}
        for i, g in enumerate(groups.tolist()):
            g_to_rows.setdefault(str(g), []).append(i)
        for fobj in priv[task]["outer_folds"]:
            f = int(fobj["fold"])
            if folds is not None and f not in folds:
                continue
            for bp in c.BUDGET_PCTS:
                # Calibrate ord=0 cleanly across all budgets (100% is identical across orderings)
                out_p = out_root / task / f"f{f}_o0_b{bp}.json"
                if out_p.is_file() and c.read_json(out_p).get("status") == "complete":
                    continue
                bobj = fobj["orderings"]["0"][str(bp)]
                nz = np.load(cvx_root / task / f"f{f}_o0_b{bp}.npz", allow_pickle=False)
                y_ev, g_ev, bp_vec = nz["y_eval"], nz["g_eval"], nz["b_prev"]

                models_out = {}
                for mname, lgrid, lmode in (
                    ("EXT_SUM_CVX", c.EXT_SUM_LAM_GRID, "sum"),
                    ("MEAN_FULL_CVX", c.MEAN_FULL_LAM_GRID, "mean"),
                ):
                    oof_L, oof_y = [], []
                    for inf in bobj["inner_folds"]:
                        cf = int(inf["fold"])
                        tr_g = inf["train_groups"]
                        va_g = inf["val_groups"]
                        tr_r = np.array([i for g in tr_g for i in g_to_rows[g]], dtype=np.int64)
                        va_r = np.array([i for g in va_g for i in g_to_rows[g]], dtype=np.int64)
                        g0, g1 = _nested_2fold_groups(tr_g, task, f, cf)
                        # Check nested PCA d32 feasibility
                        n_r0 = np.array([i for g in g0 for i in g_to_rows[g]], dtype=np.int64)
                        n_r1 = np.array([i for g in g1 for i in g_to_rows[g]], dtype=np.int64)
                        if min(n_r0.size - 1, n_r1.size - 1, X1.shape[1], X2.shape[1]) < c.DIM:
                            sel_lam = float(lgrid[len(lgrid) // 2])
                        else:
                            # Nested 2-fold HP selection strictly inside tr_g
                            n_cache = []
                            for nr_t, nr_v in ((n_r0, n_r1), (n_r1, n_r0)):
                                z1t, z2t, z1v, z2v, _ = c.preprocess_pair_train_only(X1[nr_t], X2[nr_t], X1[nr_v], X2[nr_v], c.DIM)
                                n_cache.append((c.build_design(z1t, z2t, "bilinear"), y[nr_t], c.build_design(z1v, z2v, "bilinear"), y[nr_v], groups[nr_v]))
                            best_v, sel_lam = float("inf"), float(lgrid[len(lgrid) // 2])
                            for lam in lgrid:
                                vs = []
                                ok = True
                                for Xt, yt, Xv, yv, gv in n_cache:
                                    fit = c.fit_convex_logistic(Xt, yt, K, lam=lam, loss_mode=lmode)
                                    if not fit["success"]:
                                        ok = False; break
                                    vs.append(c.metrics_from_logits(c.predict_cvx_logits(fit, Xv), yv, gv)["group_nll"])
                                if ok and float(np.mean(vs)) < best_v - 1e-12:
                                    best_v, sel_lam = float(np.mean(vs)), float(lam)
                        Z1t, Z2t, Z1v, Z2v, _ = c.preprocess_pair_train_only(X1[tr_r], X2[tr_r], X1[va_r], X2[va_r], c.DIM)
                        fit_c = c.fit_convex_logistic(c.build_design(Z1t, Z2t, "bilinear"), y[tr_r], K, lam=sel_lam, loss_mode=lmode)
                        oof_L.append(c.predict_cvx_logits(fit_c, c.build_design(Z1v, Z2v, "bilinear")))
                        oof_y.append(y[va_r])
                    oL = np.concatenate(oof_L, axis=0)
                    oy = np.concatenate(oof_y, axis=0)
                    models_out[mname] = _eval_cal(oL, oy, nz[mname], y_ev, g_ev, bp_vec)
                c.write_json(out_p, {"status": "complete", "task": task, "fold": f, "ord": 0, "budget_pct": bp, "models": models_out})
                print(f"[CALIB CVX] {task} f={f} b={bp} ({time.time() - t0:.1f}s)", flush=True)


def run_calib_neural(tasks: tuple[str, ...]) -> None:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from acmmm.paper_a import a2s7e_models as M7E

    t0 = time.time()
    priv = c.read_json(c.stage() / "manifests_v1/nested_splits_private_v1.json")["datasets"]
    nn_root = c.stage() / "runs_neural_v1"
    cvx_root = c.stage() / "runs_cvx_v1"
    out_root = c.stage() / "calib_neural_v1"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def make_model(arch: str, K: int, iseed: int):
        torch.manual_seed(int(iseed)); np.random.seed(int(iseed))
        mod = M7E.NeuralFusion(arch, d=c.DIM, h=64, hf=128, lrtf_rank=16, lrtf_out=32, mif_out=16, device=device)
        if K != 2:
            if arch == "MIF":
                mod.head = nn.Linear(16, K)
            else:
                mod.head1 = nn.Linear(64, K); mod.head2 = nn.Linear(64, K)
        return mod.to(device)

    def train_one(arch, K, Z1t, Z2t, yt, lr, wd, iseed, *, epochs, Z1v=None, Z2v=None, yv=None, gv=None):
        mod = make_model(arch, K, iseed)
        tx1 = torch.as_tensor(Z1t, dtype=torch.float32, device=device)
        tx2 = torch.as_tensor(Z2t, dtype=torch.float32, device=device)
        ty = torch.as_tensor(yt, dtype=torch.int64, device=device)
        opt = torch.optim.AdamW(mod.parameters(), lr=float(lr), weight_decay=float(wd))
        rng_b = torch.Generator(device="cpu").manual_seed(int(iseed) + 777)
        n = int(ty.numel()); bs = min(256, n)
        has_v = Z1v is not None
        loops = 150 if has_v else int(epochs)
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
                    lv = mod(torch.as_tensor(Z1v, dtype=torch.float32, device=device), torch.as_tensor(Z2v, dtype=torch.float32, device=device)).cpu().numpy().astype(np.float64)
                vn = c.metrics_from_logits(lv, yv, gv)["group_nll"]
                if vn < best_v - 1e-12:
                    best_v, best_ep = vn, ep
                if ep - best_ep >= 25:
                    break
        return mod, best_v, best_ep

    for task in tasks:
        X1, X2, y, groups = c.load_task_arrays(task)
        K = c.TASK_K[task]
        g_to_rows: dict[str, list[int]] = {}
        for i, g in enumerate(groups.tolist()):
            g_to_rows.setdefault(str(g), []).append(i)
        for fobj in priv[task]["outer_folds"]:
            f = int(fobj["fold"])
            for bp in c.BUDGET_PCTS:
                out_p = out_root / task / f"f{f}_o0_b{bp}.json"
                if out_p.is_file() and c.read_json(out_p).get("status") == "complete":
                    continue
                bobj = fobj["orderings"]["0"][str(bp)]
                nz_n = np.load(nn_root / task / f"f{f}_o0_b{bp}.npz", allow_pickle=False)
                y_ev, g_ev = nz_n["y_eval"], nz_n["g_eval"]
                sel_r = np.array([i for g in bobj["selected_groups"] for i in g_to_rows[g]], dtype=np.int64)
                bp_vec = c.prev_logits_from_counts(y[sel_r], K)

                models_out = {}
                for arch in ("NL_ADD", "MIF"):
                    oof_by_init: dict[int, list[np.ndarray]] = {i: [] for i in c.INIT_SEEDS}
                    oof_y = []
                    for inf in bobj["inner_folds"]:
                        cf = int(inf["fold"])
                        tr_g, va_g = inf["train_groups"], inf["val_groups"]
                        tr_r = np.array([i for g in tr_g for i in g_to_rows[g]], dtype=np.int64)
                        va_r = np.array([i for g in va_g for i in g_to_rows[g]], dtype=np.int64)
                        g0, g1 = _nested_2fold_groups(tr_g, task, f, cf)
                        nr0 = np.array([i for g in g0 for i in g_to_rows[g]], dtype=np.int64)
                        nr1 = np.array([i for g in g1 for i in g_to_rows[g]], dtype=np.int64)
                        if min(nr0.size - 1, nr1.size - 1, X1.shape[1], X2.shape[1]) < c.DIM:
                            sel_lr, sel_wd, sel_ep = 1e-3, 1e-4, 25
                        else:
                            nc = [(*c.preprocess_pair_train_only(X1[a], X2[a], X1[b], X2[b], c.DIM)[:4], y[a], y[b], groups[b]) for a, b in ((nr0, nr1), (nr1, nr0))]
                            best_v, sel_lr, sel_wd, sel_ep = float("inf"), 1e-3, 1e-4, 25
                            for (lr, wd) in c.NEURAL_HP_GRID:
                                vs, eps = [], []
                                for z1t, z2t, z1v, z2v, yt, yv, gv in nc:
                                    _, bv, be = train_one(arch, K, z1t, z2t, yt, lr, wd, 42, epochs=150, Z1v=z1v, Z2v=z2v, yv=yv, gv=gv)
                                    vs.append(bv); eps.append(be)
                                if float(np.mean(vs)) < best_v - 1e-12:
                                    best_v = float(np.mean(vs))
                                    sel_lr, sel_wd, sel_ep = float(lr), float(wd), max(1, int(round(float(np.mean(eps)))))
                        Z1t, Z2t, Z1v, Z2v, _ = c.preprocess_pair_train_only(X1[tr_r], X2[tr_r], X1[va_r], X2[va_r], c.DIM)
                        for iseed in c.INIT_SEEDS:
                            mod_f, _, _ = train_one(arch, K, Z1t, Z2t, y[tr_r], sel_lr, sel_wd, iseed, epochs=sel_ep)
                            mod_f.eval()
                            with torch.no_grad():
                                L = mod_f(torch.as_tensor(Z1v, dtype=torch.float32, device=device), torch.as_tensor(Z2v, dtype=torch.float32, device=device)).cpu().numpy().astype(np.float64)
                            oof_by_init[iseed].append(L - L.mean(axis=1, keepdims=True))
                        oof_y.append(y[va_r])

                    oy = np.concatenate(oof_y, axis=0)
                    o_cat = {i: np.concatenate(oof_by_init[i], axis=0) for i in c.INIT_SEEDS}
                    o_ens = np.mean([o_cat[i] for i in c.INIT_SEEDS], axis=0)
                    per_init = [_eval_cal(o_cat[i], oy, nz_n[f"{arch}_init{i}"], y_ev, g_ev, bp_vec) for i in c.INIT_SEEDS]
                    models_out[f"{arch}_SINGLE"] = {
                        "T": float(np.mean([p["T"] for p in per_init])),
                        "alpha": float(np.mean([p["alpha"] for p in per_init])),
                        "feasible": all(p["feasible"] for p in per_init),
                        **{cal: {k: (float(np.mean([p[cal][k] for p in per_init if p[cal][k] is not None])) if any(p[cal][k] is not None for p in per_init) else None) for k in per_init[0][cal]} for cal in ("ORIG", "TEMP", "SHRINK")},
                    }
                    models_out[f"{arch}_ENS3"] = _eval_cal(o_ens, oy, nz_n[f"{arch}_ENS3"], y_ev, g_ev, bp_vec)
                c.write_json(out_p, {"status": "complete", "task": task, "fold": f, "ord": 0, "budget_pct": bp, "models": models_out})
                print(f"[CALIB NN] {task} f={f} b={bp} dev={device} ({time.time() - t0:.1f}s)", flush=True)


def run_receipt() -> None:
    ctrl = run_positive_controls()
    cvx_root = c.stage() / "calib_cvx_v1"
    nn_root = c.stage() / "calib_neural_v1"
    summary = []
    for task in c.TASKS:
        for bp in c.BUDGET_PCTS:
            cr = [c.read_json(cvx_root / task / f"f{f}_o0_b{bp}.json") for f in range(c.OUTER_FOLDS)]
            nr = [c.read_json(nn_root / task / f"f{f}_o0_b{bp}.json") for f in range(c.OUTER_FOLDS)]
            for m, rs in (
                ("EXT_SUM_CVX", cr), ("MEAN_FULL_CVX", cr),
                ("NL_ADD_SINGLE", nr), ("NL_ADD_ENS3", nr),
                ("MIF_SINGLE", nr), ("MIF_ENS3", nr),
            ):
                summary.append({
                    "task": task, "budget_pct": bp, "model": m,
                    "mean_T": float(np.mean([r["models"][m]["T"] for r in rs])),
                    "mean_alpha": float(np.mean([r["models"][m]["alpha"] for r in rs])),
                    "ORIG_group_nll": float(np.mean([r["models"][m]["ORIG"]["group_nll"] for r in rs])),
                    "TEMP_group_nll": float(np.mean([r["models"][m]["TEMP"]["group_nll"] for r in rs])),
                    "SHRINK_group_nll": float(np.mean([r["models"][m]["SHRINK"]["group_nll"] for r in rs])),
                })
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S8B_GATE3_CALIBRATION_RECEIPT.json", {
        "schema_version": "paper_a_a2s8b_gate3_v1",
        "status": "A2S8B_GATE3_COMPLETE",
        "date": "2026-12-25",
        "positive_controls": ctrl,
        "summary": summary,
    })
    print(json.dumps({"status": "A2S8B_GATE3_COMPLETE", "controls": ctrl}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cvx", "neural", "receipt"), required=True)
    ap.add_argument("--tasks", nargs="*", default=list(c.TASKS))
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    args = ap.parse_args()
    folds = tuple(args.folds) if args.folds is not None else None
    if args.mode == "cvx":
        run_calib_cvx(tuple(args.tasks), folds)
    elif args.mode == "neural":
        run_calib_neural(tuple(args.tasks))
    else:
        run_receipt()


if __name__ == "__main__":
    main()

"""A2-S7F-R Gate 2: Genuinely nested, source-combo-disjoint OOF calibration.

Eliminates ALL indirect HP/epoch/early-stopping leakage present in S7F Gate 2:
  - For each held-out calibration fold f in {0, 1, 2} inside exact S7E pool P_B:
      * Fold f is excluded from PCA fitting, HP selection, early stopping, AND fitting.
      * Inside D_{-f} (pairs with neither endpoint in f), a deterministic 2-fold
        source-combo-disjoint split selects HPs using D_{-f} labels ONLY.
      * If 0 nested inner folds are eligible (low-budget sparse positives), uses
        prospectively frozen fallback (median grid candidate for CVX; lr=1e-3,
        wd=1e-4, epochs=30 for MIF) and logs FALLBACK_NESTED_INFEASIBLE.
      * PCA is refit on D_{-f}, predictor refit on D_{-f}, raw logits predicted on V_f.

Evaluates 5 distinct model estimands separately:
  1. HIST_SUM_CVX
  2. EXT_SUM_CVX (converged recovery)
  3. MEAN_FULL_CVX (converged recovery)
  4. MIF_SINGLE (per-init nested OOF -> same-init outer eval, averaged over 3 inits)
  5. MIF_ENS3 (3-init mean nested OOF logit -> 3-init mean outer eval logit)

Modes:
  --mode cvx      (CPU; runs HIST_SUM_CVX, EXT_SUM_CVX, MEAN_FULL_CVX)
  --mode mif      (GPU; runs MIF_SINGLE, MIF_ENS3)
  --mode receipt  (aggregates all 60 completed JSONs into A2S7FR_GATE2_CALIB_RECEIPT.json)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from acmmm.paper_a import a2s7e_common as c7e
from acmmm.paper_a import a2s7e_strict_data as sd7e
from acmmm.paper_a import a2s7fr_common as c


def _make_nested_2fold(
    combos_of_image: list[tuple[int, int, int]],
    pairs_dmf: np.ndarray,
    seed: int,
    cal_fold: int,
) -> dict[tuple[int, int, int], int]:
    """Deterministic shape-balanced 2-fold partition of unique source combos in D_{-f}."""
    used_imgs = np.unique(pairs_dmf.ravel())
    uniq_combos = sorted({combos_of_image[int(i)] for i in used_imgs})
    rng = np.random.default_rng(c7e.seed_code(seed, 7101 + cal_fold * 13))
    mp: dict[tuple[int, int, int], int] = {}
    for sh in range(10):
        sc = [u for u in uniq_combos if u[0] == sh]
        if not sc:
            continue
        perm = rng.permutation(len(sc))
        for pos, pi in enumerate(perm):
            mp[sc[int(pi)]] = int(pos % 2)
    return mp


def _prepare_nested_cal_fold(sp: sd7e.StrictSeedPool, B: int, cal_fold: int) -> dict[str, Any]:
    """Build strictly isolated outer D_{-f} / V_f and nested 2-fold split inside D_{-f}."""
    p_out = sp.pool_pairs[:B]
    y_out = sp.pool_y[:B]
    used_imgs = np.unique(p_out.ravel())
    combo_fold = sd7e.make_pool_combo_folds(sp.train_combos, used_imgs, sp.seed, c.INNER_FOLDS)
    f_i = np.array([combo_fold[sp.train_combos[int(i)]] for i in p_out[:, 0]], dtype=np.int64)
    f_j = np.array([combo_fold[sp.train_combos[int(j)]] for j in p_out[:, 1]], dtype=np.int64)

    dmf_idx = np.flatnonzero((f_i != cal_fold) & (f_j != cal_fold))
    vf_idx = np.flatnonzero((f_i == cal_fold) & (f_j == cal_fold))
    n_cross = int(B - dmf_idx.size - vf_idx.size)

    # Assert exact zero combo overlap between D_{-f} and V_f
    tr_c = {sp.train_combos[int(x)] for x in p_out[dmf_idx].ravel()}
    va_c = {sp.train_combos[int(x)] for x in p_out[vf_idx].ravel()}
    assert len(tr_c & va_c) == 0, f"cal_fold {cal_fold} combo leak!"

    n_dmf_pos = int(y_out[dmf_idx].sum()) if dmf_idx.size else 0
    n_vf_pos = int(y_out[vf_idx].sum()) if vf_idx.size else 0
    n_u1_dmf = int(np.unique(p_out[dmf_idx, 0]).size) if dmf_idx.size else 0
    n_u2_dmf = int(np.unique(p_out[dmf_idx, 1]).size) if dmf_idx.size else 0
    eligible = bool(n_dmf_pos >= c.MIN_FOLD_POS and n_vf_pos >= c.MIN_FOLD_POS and min(n_u1_dmf, n_u2_dmf) > c.DIM and vf_idx.size > 0)
    if not eligible:
        return {
            "fold": cal_fold, "eligible": False,
            "n_dmf": int(dmf_idx.size), "n_vf": int(vf_idx.size),
            "n_dmf_pos": n_dmf_pos, "n_vf_pos": n_vf_pos,
            "n_cross": n_cross,
        }

    p_dmf, y_dmf = p_out[dmf_idx], y_out[dmf_idx]
    p_vf, y_vf = p_out[vf_idx], y_out[vf_idx]

    # PCA strictly on D_{-f}
    pca1, pca2 = sd7e.fit_modality_pca(sp.train_features, p_dmf, c.DIM)
    Z1_dmf = pca1.transform(sp.train_features[p_dmf[:, 0]]).astype(np.float64)
    Z2_dmf = pca2.transform(sp.train_features[p_dmf[:, 1]]).astype(np.float64)
    Z1_vf = pca1.transform(sp.train_features[p_vf[:, 0]]).astype(np.float64)
    Z2_vf = pca2.transform(sp.train_features[p_vf[:, 1]]).astype(np.float64)

    # Nested 2-fold strictly inside D_{-f}
    n_mp = _make_nested_2fold(sp.train_combos, p_dmf, sp.seed, cal_fold)
    gi = np.array([n_mp[sp.train_combos[int(i)]] for i in p_dmf[:, 0]], dtype=np.int64)
    gj = np.array([n_mp[sp.train_combos[int(j)]] for j in p_dmf[:, 1]], dtype=np.int64)
    nested_folds = []
    for g in range(2):
        g_tr = np.flatnonzero((gi != g) & (gj != g))
        g_va = np.flatnonzero((gi == g) & (gj == g))
        g_tr_pos = int(y_dmf[g_tr].sum()) if g_tr.size else 0
        g_va_pos = int(y_dmf[g_va].sum()) if g_va.size else 0
        gu1 = int(np.unique(p_dmf[g_tr, 0]).size) if g_tr.size else 0
        gu2 = int(np.unique(p_dmf[g_tr, 1]).size) if g_tr.size else 0
        g_elig = bool(g_tr_pos >= c.MIN_FOLD_POS and g_va_pos >= c.MIN_FOLD_POS and min(gu1, gu2) > c.DIM and g_va.size > 0)
        if g_elig:
            gp1, gp2 = sd7e.fit_modality_pca(sp.train_features, p_dmf[g_tr], c.DIM)
            nested_folds.append({
                "g": g, "eligible": True,
                "Z1_train": gp1.transform(sp.train_features[p_dmf[g_tr, 0]]).astype(np.float64),
                "Z2_train": gp2.transform(sp.train_features[p_dmf[g_tr, 1]]).astype(np.float64),
                "Z1_val": gp1.transform(sp.train_features[p_dmf[g_va, 0]]).astype(np.float64),
                "Z2_val": gp2.transform(sp.train_features[p_dmf[g_va, 1]]).astype(np.float64),
                "y_train": y_dmf[g_tr].copy(),
                "y_val": y_dmf[g_va].copy(),
            })
        else:
            nested_folds.append({"g": g, "eligible": False})

    return {
        "fold": cal_fold, "eligible": True,
        "n_dmf": int(dmf_idx.size), "n_vf": int(vf_idx.size),
        "n_dmf_pos": n_dmf_pos, "n_vf_pos": n_vf_pos,
        "n_cross": n_cross,
        "Z1_dmf": Z1_dmf, "Z2_dmf": Z2_dmf, "y_dmf": y_dmf.copy(),
        "Z1_vf": Z1_vf, "Z2_vf": Z2_vf, "y_vf": y_vf.copy(),
        "nested_folds": nested_folds,
    }


def _nested_cvx_oof(
    cal_folds: list[dict[str, Any]],
    lam_grid: tuple[float, ...],
    loss_mode: str,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    oz, oy, meta = [], [], []
    median_lam = float(lam_grid[len(lam_grid) // 2])
    for cf in cal_folds:
        if not cf["eligible"]:
            meta.append({"fold": cf["fold"], "eligible": False, "n_vf_pos": cf["n_vf_pos"]})
            continue
        n_elig = [nf for nf in cf["nested_folds"] if nf["eligible"]]
        if not n_elig:
            sel_lam = median_lam
            sel_mode = "FALLBACK_NESTED_INFEASIBLE"
        else:
            best_v = float("inf")
            sel_lam = median_lam
            for lam in lam_grid:
                nlls = []
                ok = True
                for nf in n_elig:
                    fit = c.fit_logistic_gen_recovered(
                        nf["Z1_train"], nf["Z2_train"], nf["y_train"],
                        lam_add=lam, lam_int=lam, loss_mode=loss_mode, model_mode="bilinear",
                    )
                    if not fit["success"]:
                        ok = False
                        break
                    zv = c.predict_raw_logit(fit, nf["Z1_val"], nf["Z2_val"])
                    nlls.append(float(np.mean(np.logaddexp(0.0, zv) - nf["y_val"] * zv)))
                if not ok:
                    continue
                mv = float(np.mean(nlls))
                if mv < best_v - 1e-12:
                    best_v = mv
                    sel_lam = float(lam)
            sel_mode = "NESTED_SELECTED"
        fit_f = c.fit_logistic_gen_recovered(
            cf["Z1_dmf"], cf["Z2_dmf"], cf["y_dmf"],
            lam_add=sel_lam, lam_int=sel_lam, loss_mode=loss_mode, model_mode="bilinear",
        )
        assert fit_f["success"], f"nested CVX refit failed fold={cf['fold']} lam={sel_lam}"
        z_vf = c.predict_raw_logit(fit_f, cf["Z1_vf"], cf["Z2_vf"])
        oz.append(z_vf)
        oy.append(cf["y_vf"])
        meta.append({
            "fold": cf["fold"], "eligible": True, "sel_mode": sel_mode,
            "selected_lam": sel_lam, "n_nested_elig": len(n_elig),
            "n_vf": cf["n_vf"], "n_vf_pos": cf["n_vf_pos"],
            "n_cross": cf["n_cross"], "max_grad_norm": fit_f["max_grad_norm"],
        })
    if not oz:
        return np.array([], dtype=np.float64), np.array([], dtype=np.int64), meta
    return np.concatenate(oz), np.concatenate(oy), meta


def _eval_calibrators(
    oof_z: np.ndarray, oof_y: np.ndarray, z_ev: np.ndarray, y_ev: np.ndarray, b_prev: float
) -> dict[str, Any]:
    if oof_y.size == 0 or len(np.unique(oof_y)) < 2:
        m_o = c.metrics_from_raw_logit(z_ev, y_ev)
        return {
            "T": 1.0, "alpha": 1.0, "logistic_mode": "NO_OOF_FALLBACK_ORIG",
            "n_oof": int(oof_y.size), "n_oof_pos": int(oof_y.sum()) if oof_y.size else 0,
            "ORIG": m_o, "TEMP": m_o, "SHRINK": m_o, "LOGISTIC": m_o,
        }
    T = c.fit_temperature_scaler(oof_z, oof_y)
    alpha = c.fit_prevalence_shrinkage(oof_z, oof_y, b_prev)
    z_lr, lr_mode, _ = c.apply_calibrator_logistic_with_fallback(oof_z, oof_y, z_ev, b_prev)
    return {
        "T": T, "alpha": alpha, "logistic_mode": lr_mode,
        "n_oof": int(oof_y.size), "n_oof_pos": int(oof_y.sum()),
        "ORIG": c.metrics_from_raw_logit(z_ev, y_ev),
        "TEMP": c.metrics_from_raw_logit(z_ev / T, y_ev),
        "SHRINK": c.metrics_from_raw_logit(b_prev + alpha * (z_ev - b_prev), y_ev),
        "LOGISTIC": c.metrics_from_raw_logit(z_lr, y_ev),
    }


def _avg_metric_dicts(dicts: list[dict[str, Any]]) -> dict[str, Any]:
    keys_num = ("nll", "auroc", "auprc", "balanced_accuracy", "positive_recall", "predicted_positive_rate", "brier")
    out: dict[str, Any] = {}
    for k in keys_num:
        vals = [d[k] for d in dicts if d.get(k) is not None]
        out[k] = float(np.mean(vals)) if vals else None
    slopes = [d["calibration_slope"] for d in dicts if d.get("calibration_slope") is not None]
    ints = [d["calibration_intercept"] for d in dicts if d.get("calibration_intercept") is not None]
    out["calibration_slope"] = float(np.mean(slopes)) if slopes else None
    out["calibration_intercept"] = float(np.mean(ints)) if ints else None
    out["n_cal_converged"] = sum(1 for d in dicts if d.get("calibration_converged"))
    return out


def run_cvx_mode(budgets: tuple[int, ...]) -> None:
    t0 = time.time()
    stage = c.stage()
    g1_dir = stage / "gate1_v1"
    g2_dir = stage / "gate2_cvx_v1"
    g2_dir.mkdir(parents=True, exist_ok=True)

    specs = (
        ("HIST_SUM_CVX", c.HIST_SUM_LAM_GRID, "sum"),
        ("EXT_SUM_CVX", c.EXT_SUM_LAM_GRID, "sum"),
        ("MEAN_FULL_CVX", c.MEAN_FULL_LAM_GRID, "mean"),
    )
    for B in budgets:
        for seed in c.COMM_SEEDS:
            out_p = g2_dir / f"B{B}_seed{seed}.json"
            if out_p.is_file() and c.read_json(out_p).get("status") == "complete":
                continue
            npz1 = np.load(g1_dir / f"B{B}_seed{seed}.npz")
            y_ev = npz1["y_eval"]
            b_prev = float(npz1["b_prev"][0])
            sp = sd7e.StrictSeedPool(seed, max_budget=max(c.BUDGETS))
            cal_folds = [_prepare_nested_cal_fold(sp, B, f) for f in range(c.INNER_FOLDS)]

            models: dict[str, Any] = {}
            oof_save: dict[str, np.ndarray] = {"y_eval": y_ev, "b_prev": np.array([b_prev])}
            for mname, lgrid, lmode in specs:
                z_ev = npz1[f"{mname}__z_ev"]
                oof_z, oof_y, fmeta = _nested_cvx_oof(cal_folds, lgrid, lmode)
                res = _eval_calibrators(oof_z, oof_y, z_ev, y_ev, b_prev)
                res["fold_meta"] = fmeta
                models[mname] = res
                oof_save[f"{mname}__oof_z"] = oof_z
                oof_save[f"{mname}__oof_y"] = oof_y
                oof_save[f"{mname}__z_ev"] = z_ev
            np.savez(g2_dir / f"B{B}_seed{seed}.npz", **oof_save)
            c.write_json(out_p, {"status": "complete", "budget": B, "seed": seed, "models": models})
            print(f"[CVX DONE] B={B} seed={seed} ({time.time() - t0:.1f}s)", flush=True)


def run_mif_mode(budgets: tuple[int, ...]) -> None:
    import torch
    from torch.nn import functional as F
    from acmmm.paper_a import a2s7e_models as M7E

    t0 = time.time()
    stage = c.stage()
    g2_dir = stage / "gate2_mif_v1"
    g2_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def train_one(X1, X2, y, lr, wd, init_seed, *, epochs, V1=None, V2=None, vy=None, max_ep=150, patience=25):
        torch.manual_seed(int(init_seed))
        np.random.seed(int(init_seed))
        mod = M7E.NeuralFusion("MIF", d=c.DIM, h=64, hf=128, lrtf_rank=16, lrtf_out=32, mif_out=16, device=device).to(device)
        tx1 = torch.as_tensor(X1, dtype=torch.float32, device=device)
        tx2 = torch.as_tensor(X2, dtype=torch.float32, device=device)
        ty = torch.as_tensor(y, dtype=torch.int64, device=device)
        opt = torch.optim.AdamW(mod.parameters(), lr=float(lr), weight_decay=float(wd))
        rng_b = torch.Generator(device="cpu").manual_seed(int(init_seed) + 777)
        n = int(ty.numel()); bs = min(256, n)
        has_v = V1 is not None and V2 is not None and vy is not None
        if has_v:
            vx1 = torch.as_tensor(V1, dtype=torch.float32, device=device)
            vx2 = torch.as_tensor(V2, dtype=torch.float32, device=device)
            vyt = torch.as_tensor(vy, dtype=torch.int64, device=device)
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
                    vn = float(F.cross_entropy(mod(vx1, vx2), vyt).item())
                if vn < best_v - 1e-12:
                    best_v, best_ep = vn, ep
                if ep - best_ep >= patience:
                    break
        return mod, best_v, best_ep

    for B in budgets:
        for seed in c.COMM_SEEDS:
            out_p = g2_dir / f"B{B}_seed{seed}.json"
            if out_p.is_file() and c.read_json(out_p).get("status") == "complete":
                continue
            sp = sd7e.StrictSeedPool(seed, max_budget=max(c.BUDGETS))
            data = sp.prepare_strict_budget(B, c.DIM)
            y_ev = data["y_eval"]
            p0 = float(np.clip(data["y_train"].mean(), 1e-6, 1.0 - 1e-6))
            b_prev = math.log(p0 / (1.0 - p0))
            cal_folds = [_prepare_nested_cal_fold(sp, B, f) for f in range(c.INNER_FOLDS)]

            # Outer saved S7E MIF checkpoints (exact historical predictions)
            z_ev_inits: dict[int, np.ndarray] = {}
            for iseed in c.INIT_SEEDS:
                ck = torch.load(
                    c.HIST_A2S7E_STAGE / f"checkpoints_v1/B{B}_seed{seed}/MIF_init{iseed}.pt",
                    map_location="cpu", weights_only=True,
                )
                mod = M7E.NeuralFusion("MIF", d=c.DIM, h=64, hf=128, lrtf_rank=16, lrtf_out=32, mif_out=16, device=device).to(device)
                mod.load_state_dict(ck["state_dict"]); mod.eval()
                with torch.no_grad():
                    eta = mod(
                        torch.as_tensor(data["Z1_eval"], dtype=torch.float32, device=device),
                        torch.as_tensor(data["Z2_eval"], dtype=torch.float32, device=device),
                    ).cpu().numpy().astype(np.float64)
                z_ev_inits[iseed] = eta[:, 1] - eta[:, 0]
            z_ev_ens = np.mean([z_ev_inits[i] for i in c.INIT_SEEDS], axis=0)

            # Nested OOF logits for ALL 3 init seeds
            oof_z_by_init: dict[int, list[np.ndarray]] = {i: [] for i in c.INIT_SEEDS}
            oof_y_list: list[np.ndarray] = []
            fmeta: list[dict[str, Any]] = []
            for cf in cal_folds:
                if not cf["eligible"]:
                    fmeta.append({"fold": cf["fold"], "eligible": False, "n_vf_pos": cf["n_vf_pos"]})
                    continue
                n_elig = [nf for nf in cf["nested_folds"] if nf["eligible"]]
                if not n_elig:
                    sel_lr, sel_wd, sel_ep = 1e-3, 1e-4, 30
                    sel_mode = "FALLBACK_NESTED_INFEASIBLE"
                else:
                    best_hp_v = float("inf")
                    sel_lr, sel_wd, sel_ep = 1e-3, 1e-4, 30
                    for (lr, wd) in c7e.NEURAL_HP_GRID:
                        vals, eps = [], []
                        for nf in n_elig:
                            _, bv, be = train_one(
                                nf["Z1_train"], nf["Z2_train"], nf["y_train"],
                                lr, wd, 42, epochs=150,
                                V1=nf["Z1_val"], V2=nf["Z2_val"], vy=nf["y_val"],
                            )
                            vals.append(bv); eps.append(be)
                        mv = float(np.mean(vals))
                        if mv < best_hp_v - 1e-12:
                            best_hp_v = mv
                            sel_lr, sel_wd = float(lr), float(wd)
                            sel_ep = max(1, int(round(float(np.mean(eps)))))
                    sel_mode = "NESTED_SELECTED"
                for iseed in c.INIT_SEEDS:
                    mod_f, _, _ = train_one(
                        cf["Z1_dmf"], cf["Z2_dmf"], cf["y_dmf"],
                        sel_lr, sel_wd, iseed, epochs=sel_ep,
                    )
                    mod_f.eval()
                    with torch.no_grad():
                        eta_v = mod_f(
                            torch.as_tensor(cf["Z1_vf"], dtype=torch.float32, device=device),
                            torch.as_tensor(cf["Z2_vf"], dtype=torch.float32, device=device),
                        ).cpu().numpy().astype(np.float64)
                    oof_z_by_init[iseed].append(eta_v[:, 1] - eta_v[:, 0])
                oof_y_list.append(cf["y_vf"])
                fmeta.append({
                    "fold": cf["fold"], "eligible": True, "sel_mode": sel_mode,
                    "selected_lr": sel_lr, "selected_wd": sel_wd, "selected_epochs": sel_ep,
                    "n_nested_elig": len(n_elig), "n_vf": cf["n_vf"], "n_vf_pos": cf["n_vf_pos"],
                    "n_cross": cf["n_cross"],
                })

            oof_y = np.concatenate(oof_y_list) if oof_y_list else np.array([], dtype=np.int64)
            oof_cat = {
                i: (np.concatenate(oof_z_by_init[i]) if oof_z_by_init[i] else np.array([], dtype=np.float64))
                for i in c.INIT_SEEDS
            }
            oof_ens = np.mean([oof_cat[i] for i in c.INIT_SEEDS], axis=0) if oof_y.size else np.array([], dtype=np.float64)

            # Matched estimand 1: MIF_SINGLE (calibrate each init separately, then avg metrics)
            per_init = {
                str(i): _eval_calibrators(oof_cat[i], oof_y, z_ev_inits[i], y_ev, b_prev)
                for i in c.INIT_SEEDS
            }
            mif_single: dict[str, Any] = {
                "T": float(np.mean([per_init[str(i)]["T"] for i in c.INIT_SEEDS])),
                "alpha": float(np.mean([per_init[str(i)]["alpha"] for i in c.INIT_SEEDS])),
                "n_oof": int(oof_y.size), "n_oof_pos": int(oof_y.sum()) if oof_y.size else 0,
                "fold_meta": fmeta,
                "per_init": per_init,
            }
            for cal in ("ORIG", "TEMP", "SHRINK", "LOGISTIC"):
                mif_single[cal] = _avg_metric_dicts([per_init[str(i)][cal] for i in c.INIT_SEEDS])

            # Matched estimand 2: MIF_ENS3 (3-init mean OOF logit -> 3-init mean eval logit)
            mif_ens3 = _eval_calibrators(oof_ens, oof_y, z_ev_ens, y_ev, b_prev)
            mif_ens3["fold_meta"] = fmeta

            npz_save: dict[str, np.ndarray] = {"y_eval": y_ev, "b_prev": np.array([b_prev]), "oof_y": oof_y, "z_ev_ens": z_ev_ens, "oof_ens": oof_ens}
            for i in c.INIT_SEEDS:
                npz_save[f"z_ev_init{i}"] = z_ev_inits[i]
                npz_save[f"oof_init{i}"] = oof_cat[i]
            np.savez(g2_dir / f"B{B}_seed{seed}.npz", **npz_save)
            c.write_json(out_p, {
                "status": "complete", "budget": B, "seed": seed,
                "models": {"MIF_SINGLE": mif_single, "MIF_ENS3": mif_ens3},
            })
            print(f"[MIF DONE] B={B} seed={seed} dev={device} ({time.time() - t0:.1f}s)", flush=True)


def run_receipt_mode() -> None:
    stage = c.stage()
    cvx_dir = stage / "gate2_cvx_v1"
    mif_dir = stage / "gate2_mif_v1"
    summary = []
    coverage = []
    for B in c.BUDGETS:
        cvx_rs = [c.read_json(cvx_dir / f"B{B}_seed{s}.json") for s in c.COMM_SEEDS]
        mif_rs = [c.read_json(mif_dir / f"B{B}_seed{s}.json") for s in c.COMM_SEEDS]
        for mname, rs in (
            ("HIST_SUM_CVX", cvx_rs),
            ("EXT_SUM_CVX", cvx_rs),
            ("MEAN_FULL_CVX", cvx_rs),
            ("MIF_SINGLE", mif_rs),
            ("MIF_ENS3", mif_rs),
        ):
            row: dict[str, Any] = {
                "budget": B, "model": mname,
                "mean_T": float(np.mean([r["models"][mname]["T"] for r in rs])),
                "mean_alpha": float(np.mean([r["models"][mname]["alpha"] for r in rs])),
                "mean_n_oof": float(np.mean([r["models"][mname]["n_oof"] for r in rs])),
                "mean_n_oof_pos": float(np.mean([r["models"][mname]["n_oof_pos"] for r in rs])),
            }
            for cal in ("ORIG", "TEMP", "SHRINK", "LOGISTIC"):
                row[f"{cal}_nll"] = float(np.mean([r["models"][mname][cal]["nll"] for r in rs]))
                row[f"{cal}_auroc"] = float(np.mean([r["models"][mname][cal]["auroc"] for r in rs]))
                row[f"{cal}_brier"] = float(np.mean([r["models"][mname][cal]["brier"] for r in rs]))
            summary.append(row)
            n_elig_f = sum(1 for r in rs for fm in r["models"][mname]["fold_meta"] if fm.get("eligible"))
            n_fb_f = sum(1 for r in rs for fm in r["models"][mname]["fold_meta"] if fm.get("sel_mode") == "FALLBACK_NESTED_INFEASIBLE")
            coverage.append({"budget": B, "model": mname, "n_eligible_cal_folds": n_elig_f, "n_total_cal_folds": 30, "n_nested_infeasible_fallback": n_fb_f})

    receipt = {
        "schema_version": "paper_a_a2s7fr_gate2_v1",
        "status": "A2S7FR_GATE2_COMPLETE",
        "date": "2026-12-24",
        "summary": summary,
        "coverage": coverage,
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S7FR_GATE2_CALIB_RECEIPT.json", receipt)
    for r in summary:
        print(
            f"B={r['budget']:4d} {r['model']:13s} | T={r['mean_T']:.2f} a={r['mean_alpha']:.2f} oof={r['mean_n_oof']:.0f} "
            f"| ORIG={r['ORIG_nll']:.4f} TEMP={r['TEMP_nll']:.4f} SHRK={r['SHRINK_nll']:.4f} LOGI={r['LOGISTIC_nll']:.4f} | AUC={r['ORIG_auroc']:.3f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cvx", "mif", "receipt"), required=True)
    ap.add_argument("--budgets", type=int, nargs="*", default=None)
    args = ap.parse_args()
    budgets = tuple(args.budgets) if args.budgets else c.BUDGETS
    if args.mode == "cvx":
        run_cvx_mode(budgets)
    elif args.mode == "mif":
        run_mif_mode(budgets)
    else:
        run_receipt_mode()


if __name__ == "__main__":
    main()

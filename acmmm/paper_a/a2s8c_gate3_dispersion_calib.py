"""A2-S8C Gate 3: Ensemble dispersion (J/KL identity) and nested calibration
sensitivity across all 3 orderings.

Modes:
  --mode dispersion   : Pure saved-logit verification of JMLR 2023 KL identity
                        (https://www.jmlr.org/papers/v24/23-0041.html) and
                        U_ENS = U_SINGLE + J_MIF - J_ADD across all 140 S8B
                        neural .npz files.
  --mode calib-cvx    : Nested 2-fold group-disjoint TEMP/SHRINK calibration
                        for orderings 1,2 at budgets {25,50}% (reusing S8B o=0
                        and shared b=100%).
  --mode calib-neural : Same for NL_ADD and MIF on GPU.
  --mode receipt      : Aggregate dispersion + all-3-ordering calibration receipt.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np

from acmmm.paper_a import a2s8c_common as c


def run_dispersion() -> dict[str, Any]:
    t0 = time.time()
    nn_root = c.S8B_STAGE / "runs_neural_v1"
    max_id_err = 0.0
    min_j_obs = float("inf")
    max_u_id_err = 0.0
    n_cases = 0
    rows = []

    for task in c.TASKS:
        for bp in c.BUDGET_PCTS:
            ords = (0,) if bp == 100 else c.ORDERINGS
            j_mif_list, j_add_list = [], []
            u_single_list, u_ens_list = [], []
            norm_mif_list, norm_add_list = [], []
            for f in range(c.OUTER_FOLDS):
                for o in ords:
                    nz = np.load(nn_root / task / f"f{f}_o{o}_b{bp}.npz", allow_pickle=False)
                    ye, ge = nz["y_eval"], nz["g_eval"]
                    d_mif = c.ensemble_kl_decomp([nz[f"MIF_init{s}"] for s in c.INIT_SEEDS], ye)
                    d_add = c.ensemble_kl_decomp([nz[f"NL_ADD_init{s}"] for s in c.INIT_SEEDS], ye)
                    max_id_err = max(max_id_err, d_mif["max_identity_err"], d_add["max_identity_err"])
                    min_j_obs = min(min_j_obs, d_mif["min_J_per_obs"], d_add["min_J_per_obs"])

                    # Group-balanced J and U_ENS = U_SINGLE + J_MIF - J_ADD
                    uniq_g = np.unique(ge)
                    jm_g = float(np.mean([float(np.mean(d_mif["J_kl_vec"][ge == g])) for g in uniq_g]))
                    ja_g = float(np.mean([float(np.mean(d_add["J_kl_vec"][ge == g])) for g in uniq_g]))

                    r_m_s = float(np.mean([c.metrics_from_logits(nz[f"MIF_init{s}"], ye, ge)["group_nll"] for s in c.INIT_SEEDS]))
                    r_m_e = float(c.metrics_from_logits(nz["MIF_ENS3"], ye, ge)["group_nll"])
                    r_a_s = float(np.mean([c.metrics_from_logits(nz[f"NL_ADD_init{s}"], ye, ge)["group_nll"] for s in c.INIT_SEEDS]))
                    r_a_e = float(c.metrics_from_logits(nz["NL_ADD_ENS3"], ye, ge)["group_nll"])

                    u_s = r_a_s - r_m_s
                    u_e = r_a_e - r_m_e
                    max_u_id_err = max(max_u_id_err, abs(u_e - (u_s + jm_g - ja_g)))

                    j_mif_list.append(jm_g); j_add_list.append(ja_g)
                    u_single_list.append(u_s); u_ens_list.append(u_e)
                    norm_mif_list.append(d_mif["mean_logit_norm"]); norm_add_list.append(d_add["mean_logit_norm"])
                    n_cases += 1

            rows.append({
                "task": task, "budget_pct": bp,
                "J_MIF_group": float(np.mean(j_mif_list)),
                "J_ADD_group": float(np.mean(j_add_list)),
                "J_diff_MIF_minus_ADD": float(np.mean(j_mif_list) - np.mean(j_add_list)),
                "U_SINGLE_group": float(np.mean(u_single_list)),
                "U_ENS_group": float(np.mean(u_ens_list)),
                "logit_disp_MIF": float(np.mean(norm_mif_list)),
                "logit_disp_ADD": float(np.mean(norm_add_list)),
            })

    # Verify label cancellation explicitly on a single saved case
    nz0 = np.load(nn_root / "mosi_lv/f0_o0_b100.npz", allow_pickle=False)
    y0 = nz0["y_eval"]
    d0 = c.ensemble_kl_decomp([nz0[f"MIF_init{s}"] for s in c.INIT_SEEDS], y0)
    d1 = c.ensemble_kl_decomp([nz0[f"MIF_init{s}"] for s in c.INIT_SEEDS], 1 - y0)
    label_cancel_err = float(np.max(np.abs(d0["J_ce_vec"] - d1["J_ce_vec"])))

    res = {
        "n_cases_checked": n_cases,
        "max_kl_identity_err": max_id_err,
        "max_u_ens_identity_err": max_u_id_err,
        "min_J_per_obs": min_j_obs,
        "label_cancellation_max_err": label_cancel_err,
        "all_identities_exact": bool(
            n_cases == 140 and max_id_err <= 1e-12 and max_u_id_err <= 1e-12
            and min_j_obs >= -1e-12 and label_cancel_err <= 1e-12
        ),
        "table": rows,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S8C_GATE3_DISPERSION_RECEIPT.json", {
        "schema_version": "paper_a_a2s8c_gate3_dispersion_v1",
        "status": "A2S8C_GATE3_DISPERSION_VERIFIED" if res["all_identities_exact"] else "FAILED",
        "date": "2026-12-25",
        "theory_citation": "https://www.jmlr.org/papers/v24/23-0041.html",
        **res,
    })
    print(json.dumps({
        "status": "A2S8C_GATE3_DISPERSION_VERIFIED" if res["all_identities_exact"] else "FAILED",
        "n_cases": n_cases, "max_kl_id_err": max_id_err, "max_u_id_err": max_u_id_err,
        "min_j_obs": min_j_obs, "label_cancel_err": label_cancel_err,
    }, indent=2))
    return res


def _nested_2fold_groups(sel_groups: list[str], task: str, f: int, ord_i: int, cf: int) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(np.random.SeedSequence([0xA2, 0x58, 0xC4, c.TASK_CODE[task], f, ord_i, cf]))
    perm = [sel_groups[int(i)] for i in rng.permutation(len(sel_groups))]
    return sorted([g for pos, g in enumerate(perm) if pos % 2 == 0]), sorted([g for pos, g in enumerate(perm) if pos % 2 == 1])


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
    """Complete nested calibration for orderings 1,2 at budgets {25,50}% (reusing S8B o=0 & b=100%)."""
    t0 = time.time()
    priv = c.read_json(c.S8B_STAGE / "manifests_v1/nested_splits_private_v1.json")["datasets"]
    cvx_root = c.S8B_STAGE / "runs_cvx_v1"
    out_root = c.stage() / "calib_cvx_v1"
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
            for ord_i in (1, 2):
                for bp in (25, 50):
                    out_p = out_root / task / f"f{f}_o{ord_i}_b{bp}.json"
                    if out_p.is_file() and c.read_json(out_p).get("status") == "complete":
                        continue
                    bobj = fobj["orderings"][str(ord_i)][str(bp)]
                    nz = np.load(cvx_root / task / f"f{f}_o{ord_i}_b{bp}.npz", allow_pickle=False)
                    y_ev, g_ev, bp_vec = nz["y_eval"], nz["g_eval"], nz["b_prev"]
                    models_out = {}
                    for mname, lgrid, lmode in (
                        ("EXT_SUM_CVX", c.EXT_SUM_LAM_GRID_17, "sum"),
                        ("MEAN_FULL_CVX", c.TIED_LAM_GRID_15, "mean"),
                    ):
                        oof_L, oof_y = [], []
                        for inf in bobj["inner_folds"]:
                            cf = int(inf["fold"])
                            tr_g, va_g = inf["train_groups"], inf["val_groups"]
                            tr_r = np.array([i for g in tr_g for i in g_to_r[g]], dtype=np.int64)
                            va_r = np.array([i for g in va_g for i in g_to_r[g]], dtype=np.int64)
                            g0, g1 = _nested_2fold_groups(tr_g, task, f, ord_i, cf)
                            nr0 = np.array([i for g in g0 for i in g_to_r[g]], dtype=np.int64)
                            nr1 = np.array([i for g in g1 for i in g_to_r[g]], dtype=np.int64)
                            if min(nr0.size - 1, nr1.size - 1, X1.shape[1], X2.shape[1]) < c.DIM:
                                # Explicit infeasible nested PCA record; retain uncalibrated fallback
                                continue
                            nc = []
                            for a_r, b_r in ((nr0, nr1), (nr1, nr0)):
                                z1t, z2t, z1v, z2v, _ = c.preprocess_pair_train_only(X1[a_r], X2[a_r], X1[b_r], X2[b_r], c.DIM)
                                Xa_t = np.column_stack([z1t, z2t]); Xi_t = (z1t[:, :, None] * z2t[:, None, :]).reshape(z1t.shape[0], -1)
                                Xa_v = np.column_stack([z1v, z2v]); Xi_v = (z1v[:, :, None] * z2v[:, None, :]).reshape(z1v.shape[0], -1)
                                nc.append((Xa_t, Xi_t, y[a_r], np.column_stack([Xa_v, Xi_v]), y[b_r], groups[b_r]))
                            best_v, sel_lam = float("inf"), None
                            for lam in lgrid:
                                vs = []; ok = True
                                for Xa_t, Xi_t, yt, Xf_v, yv, gv in nc:
                                    fit = c.fit_convex_sep_reg(Xa_t, Xi_t, yt, K, lam_add=lam, lam_int=lam, lam_b=c.PRIMARY_LAM_B, loss_mode=lmode)
                                    if not fit["success"]:
                                        ok = False; break
                                    vs.append(c.metrics_from_logits(c.predict_cvx_logits(fit, Xf_v), yv, gv)["group_nll"])
                                if ok and float(np.mean(vs)) < best_v - 1e-12:
                                    best_v, sel_lam = float(np.mean(vs)), float(lam)
                            if sel_lam is None:
                                continue
                            z1t, z2t, z1v, z2v, _ = c.preprocess_pair_train_only(X1[tr_r], X2[tr_r], X1[va_r], X2[va_r], c.DIM)
                            Xa_t = np.column_stack([z1t, z2t]); Xi_t = (z1t[:, :, None] * z2t[:, None, :]).reshape(z1t.shape[0], -1)
                            Xa_v = np.column_stack([z1v, z2v]); Xi_v = (z1v[:, :, None] * z2v[:, None, :]).reshape(z1v.shape[0], -1)
                            fit_c = c.fit_convex_sep_reg(Xa_t, Xi_t, y[tr_r], K, lam_add=sel_lam, lam_int=sel_lam, lam_b=c.PRIMARY_LAM_B, loss_mode=lmode)
                            if not fit_c["success"]:
                                continue
                            oof_L.append(c.predict_cvx_logits(fit_c, np.column_stack([Xa_v, Xi_v])))
                            oof_y.append(y[va_r])
                        if oof_L:
                            models_out[mname] = _eval_cal(np.concatenate(oof_L), np.concatenate(oof_y), nz[mname], y_ev, g_ev, bp_vec)
                        else:
                            models_out[mname] = _eval_cal(np.zeros((0, K)), np.zeros(0, dtype=np.int64), nz[mname], y_ev, g_ev, bp_vec)
                    c.write_json(out_p, {"status": "complete", "task": task, "fold": f, "ord": ord_i, "budget_pct": bp, "models": models_out})
                    print(f"[S8C CAL CVX] {task} f={f} o={ord_i} b={bp} ({time.time() - t0:.1f}s)", flush=True)


def run_calib_neural(tasks: tuple[str, ...]) -> None:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from acmmm.paper_a import a2s7e_models as M7E

    t0 = time.time()
    priv = c.read_json(c.S8B_STAGE / "manifests_v1/nested_splits_private_v1.json")["datasets"]
    nn_root = c.S8B_STAGE / "runs_neural_v1"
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
        g_to_r: dict[str, list[int]] = {}
        for i, g in enumerate(groups.tolist()):
            g_to_r.setdefault(str(g), []).append(i)
        for fobj in priv[task]["outer_folds"]:
            f = int(fobj["fold"])
            for ord_i in (1, 2):
                for bp in (25, 50):
                    out_p = out_root / task / f"f{f}_o{ord_i}_b{bp}.json"
                    if out_p.is_file() and c.read_json(out_p).get("status") == "complete":
                        continue
                    bobj = fobj["orderings"][str(ord_i)][str(bp)]
                    nz_n = np.load(nn_root / task / f"f{f}_o{ord_i}_b{bp}.npz", allow_pickle=False)
                    y_ev, g_ev = nz_n["y_eval"], nz_n["g_eval"]
                    sel_r = np.array([i for g in bobj["selected_groups"] for i in g_to_r[g]], dtype=np.int64)
                    bp_vec = c.prev_logits_from_counts(y[sel_r], K)
                    models_out = {}
                    for arch in ("NL_ADD", "MIF"):
                        oof_by_init: dict[int, list[np.ndarray]] = {i: [] for i in c.INIT_SEEDS}
                        oof_y = []
                        for inf in bobj["inner_folds"]:
                            cf = int(inf["fold"])
                            tr_g, va_g = inf["train_groups"], inf["val_groups"]
                            tr_r = np.array([i for g in tr_g for i in g_to_r[g]], dtype=np.int64)
                            va_r = np.array([i for g in va_g for i in g_to_r[g]], dtype=np.int64)
                            g0, g1 = _nested_2fold_groups(tr_g, task, f, ord_i, cf)
                            nr0 = np.array([i for g in g0 for i in g_to_r[g]], dtype=np.int64)
                            nr1 = np.array([i for g in g1 for i in g_to_r[g]], dtype=np.int64)
                            if min(nr0.size - 1, nr1.size - 1, X1.shape[1], X2.shape[1]) < c.DIM:
                                continue
                            nc = [(*c.preprocess_pair_train_only(X1[a], X2[a], X1[b], X2[b], c.DIM)[:4], y[a], y[b], groups[b]) for a, b in ((nr0, nr1), (nr1, nr0))]
                            best_v, sel_lr, sel_wd, sel_ep = float("inf"), 1e-3, 1e-4, 25
                            for (lr, wd) in c.NEURAL_HP_GRID:
                                vs, eps = [], []
                                for z1t, z2t, z1v, z2v, yt, yv, gv in nc:
                                    _, bv, be = train_one(arch, K, z1t, z2t, yt, lr, wd, 42, epochs=150, Z1v=z1v, Z2v=z2v, yv=yv, gv=gv)
                                    vs.append(bv); eps.append(be)
                                if float(np.mean(vs)) < best_v - 1e-12:
                                    best_v = float(np.mean(vs)); sel_lr, sel_wd = float(lr), float(wd)
                                    sel_ep = max(1, int(round(float(np.mean(eps)))))
                            z1t, z2t, z1v, z2v, _ = c.preprocess_pair_train_only(X1[tr_r], X2[tr_r], X1[va_r], X2[va_r], c.DIM)
                            for iseed in c.INIT_SEEDS:
                                mod_f, _, _ = train_one(arch, K, z1t, z2t, y[tr_r], sel_lr, sel_wd, iseed, epochs=sel_ep)
                                mod_f.eval()
                                with torch.no_grad():
                                    L = mod_f(torch.as_tensor(z1v, dtype=torch.float32, device=device), torch.as_tensor(z2v, dtype=torch.float32, device=device)).cpu().numpy().astype(np.float64)
                                oof_by_init[iseed].append(L - L.mean(axis=1, keepdims=True))
                            oof_y.append(y[va_r])
                        if oof_y:
                            oy = np.concatenate(oof_y)
                            o_cat = {i: np.concatenate(oof_by_init[i]) for i in c.INIT_SEEDS}
                            o_ens = np.mean([o_cat[i] for i in c.INIT_SEEDS], axis=0)
                            per_init = [_eval_cal(o_cat[i], oy, nz_n[f"{arch}_init{i}"], y_ev, g_ev, bp_vec) for i in c.INIT_SEEDS]
                            models_out[f"{arch}_SINGLE"] = {
                                "T": float(np.mean([p["T"] for p in per_init])),
                                "alpha": float(np.mean([p["alpha"] for p in per_init])),
                                "feasible": all(p["feasible"] for p in per_init),
                                **{cal: {k: (float(np.mean([p[cal][k] for p in per_init if p[cal][k] is not None])) if any(p[cal][k] is not None for p in per_init) else None) for k in per_init[0][cal]} for cal in ("ORIG", "TEMP", "SHRINK")},
                            }
                            models_out[f"{arch}_ENS3"] = _eval_cal(o_ens, oy, nz_n[f"{arch}_ENS3"], y_ev, g_ev, bp_vec)
                        else:
                            empty_y = np.zeros(0, dtype=np.int64); empty_L = np.zeros((0, K))
                            models_out[f"{arch}_SINGLE"] = _eval_cal(empty_L, empty_y, nz_n[f"{arch}_ENS3"], y_ev, g_ev, bp_vec)
                            models_out[f"{arch}_ENS3"] = _eval_cal(empty_L, empty_y, nz_n[f"{arch}_ENS3"], y_ev, g_ev, bp_vec)
                    c.write_json(out_p, {"status": "complete", "task": task, "fold": f, "ord": ord_i, "budget_pct": bp, "models": models_out})
                    print(f"[S8C CAL NN] {task} f={f} o={ord_i} b={bp} dev={device} ({time.time() - t0:.1f}s)", flush=True)


def run_receipt() -> None:
    summary = []
    for task in c.TASKS:
        for bp in c.BUDGET_PCTS:
            ords = (0,) if bp == 100 else c.ORDERINGS
            cr, nr = [], []
            for f in range(c.OUTER_FOLDS):
                for o in ords:
                    c_root = c.S8B_STAGE / "calib_cvx_v1" if o == 0 or bp == 100 else c.stage() / "calib_cvx_v1"
                    n_root = c.S8B_STAGE / "calib_neural_v1" if o == 0 or bp == 100 else c.stage() / "calib_neural_v1"
                    cr.append(c.read_json(c_root / task / f"f{f}_o{o}_b{bp}.json"))
                    nr.append(c.read_json(n_root / task / f"f{f}_o{o}_b{bp}.json"))
            for m, rs in (
                ("EXT_SUM_CVX", cr), ("MEAN_FULL_CVX", cr),
                ("NL_ADD_SINGLE", nr), ("NL_ADD_ENS3", nr),
                ("MIF_SINGLE", nr), ("MIF_ENS3", nr),
            ):
                summary.append({
                    "task": task, "budget_pct": bp, "model": m,
                    "n_fold_ord": len(rs),
                    "n_feasible": sum(1 for r in rs if r["models"][m]["feasible"]),
                    "mean_T": float(np.mean([r["models"][m]["T"] for r in rs])),
                    "mean_alpha": float(np.mean([r["models"][m]["alpha"] for r in rs])),
                    "ORIG_group_nll": float(np.mean([r["models"][m]["ORIG"]["group_nll"] for r in rs])),
                    "TEMP_group_nll": float(np.mean([r["models"][m]["TEMP"]["group_nll"] for r in rs])),
                    "SHRINK_group_nll": float(np.mean([r["models"][m]["SHRINK"]["group_nll"] for r in rs])),
                })
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S8C_GATE3_ALL_ORD_CALIB_RECEIPT.json", {
        "schema_version": "paper_a_a2s8c_gate3_calib_all_ord_v1",
        "status": "A2S8C_GATE3_CALIB_COMPLETE",
        "date": "2026-12-25",
        "reused_s8b_ord0_and_b100": True,
        "summary": summary,
    })
    print(json.dumps({"status": "A2S8C_GATE3_CALIB_COMPLETE", "n_rows": len(summary)}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dispersion", "calib-cvx", "calib-neural", "receipt"), required=True)
    ap.add_argument("--tasks", nargs="*", default=list(c.TASKS))
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    args = ap.parse_args()
    folds = tuple(args.folds) if args.folds is not None else None
    if args.mode == "dispersion":
        run_dispersion()
    elif args.mode == "calib-cvx":
        run_calib_cvx(tuple(args.tasks), folds)
    elif args.mode == "calib-neural":
        run_calib_neural(tuple(args.tasks))
    else:
        run_receipt()


if __name__ == "__main__":
    main()

"""A2-S7D Task 2: Supervision and relationship controls (Regimes A, B, C, D, E + baselines).

Strictly separates:
  - Attribute-label budget: 2,400 train images x (texture, color) = 4,800 image-attribute labels.
  - Pair-label budget: nested {256, 1024, 4096} pairs.
  - Official permutation: exposed ONLY to Regimes A and C (and never to B, D, E).
  - Structural-prior sensitivity: B_PERM_PRIOR and D_PERM_PRIOR (Hungarian bijection
    learned from training pairs only) reported separately from unconstrained B/D.
  - Cross-fitting: Regime C/D training attribute predictions are strictly source-combo-disjoint
    3-fold cross-fitted; evaluation predictions use the full-train-fitted probes.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression

from acmmm.paper_a import a2s7d_common as c
from acmmm.paper_a import a2s7d_data as d7
from acmmm.paper_a import a2s7d_metrics as met
from acmmm.paper_a import a2s7d_models as M7


def _scale_fit(X: np.ndarray):
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return lambda Y: (np.asarray(Y, dtype=np.float64) - mu) / sd


def _fit_attr_probe_cv_and_crossfit(
    Xtr: np.ndarray, ytr: np.ndarray, folds: np.ndarray, Xte: np.ndarray,
    c_grid: tuple[float, ...] = c.PROBE_C_GRID, n_classes: int = 10,
) -> dict[str, Any]:
    """Select C via source-disjoint 3-fold CV; return cross-fitted train & full-train test probs."""
    cv_rows = []
    oof_by_c = {}
    for C in c_grid:
        oof = np.zeros((Xtr.shape[0], n_classes), dtype=np.float64)
        fold_ll = []
        for f in range(c.CV_FOLDS):
            tr = folds != f
            va = folds == f
            sc = _scale_fit(Xtr[tr])
            clf = LogisticRegression(C=float(C), solver="lbfgs", max_iter=300, tol=1e-4)
            clf.fit(sc(Xtr[tr]), ytr[tr])
            P = clf.predict_proba(sc(Xtr[va]))
            assert list(clf.classes_) == list(range(n_classes))
            oof[va] = P
            yv = ytr[va]
            fold_ll.append(float(-np.mean(np.log(np.clip(P[np.arange(yv.size), yv], 1e-12, 1.0)))))
        mean_ll = float(np.mean(fold_ll))
        cv_rows.append({"C": float(C), "mean_cv_nll": mean_ll, "fold_nll": fold_ll})
        oof_by_c[float(C)] = oof

    best = min(cv_rows, key=lambda r: (r["mean_cv_nll"], r["C"]))
    best_C = float(best["C"])
    sc_all = _scale_fit(Xtr)
    clf_all = LogisticRegression(C=best_C, solver="lbfgs", max_iter=400, tol=1e-4)
    clf_all.fit(sc_all(Xtr), ytr)
    Pte = clf_all.predict_proba(sc_all(Xte))
    oof_best = oof_by_c[best_C]
    tr_pred = np.argmax(oof_best, axis=1)
    te_pred = np.argmax(Pte, axis=1)
    tr_bacc = float(np.mean([np.mean(tr_pred[ytr == k] == k) for k in range(n_classes)]))
    return {
        "selected_C": best_C,
        "cv": cv_rows,
        "oof_train_proba": oof_best,
        "test_proba": Pte,
        "oof_train_bacc": tr_bacc,
        "oof_train_nll": best["mean_cv_nll"],
    }


def _onehot(idx: np.ndarray, k: int = 10) -> np.ndarray:
    out = np.zeros((idx.size, k), dtype=np.float64)
    out[np.arange(idx.size), idx] = 1.0
    return out


def _select_and_fit_bilinear(
    P1_tr: np.ndarray, P2_tr: np.ndarray, y_tr: np.ndarray,
    inner_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    P1_ev: np.ndarray, P2_ev: np.ndarray,
    include_interaction: bool, c_grid: tuple[float, ...] = c.REL_C_GRID,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Select L2 penalty (lam = 1/C) on inner CV folds; refit on outer train pairs."""
    lam_grid = [1.0 / float(C) for C in c_grid]
    cv_rows = []
    for lam in lam_grid:
        fold_nll = []
        for (a1, a2, ay, v1, v2, vy) in inner_data:
            fit = M7.fit_binary_bilinear_logistic(
                a1, a2, ay, lam=lam, include_interaction=include_interaction, max_iter=300
            )
            eta = M7.predict_binary_bilinear_logits(fit, v1, v2)
            fold_nll.append(float(np.mean(met.nll_per_obs(eta, vy))))
        cv_rows.append({"lam": float(lam), "mean_cv_nll": float(np.mean(fold_nll))})
    best = min(cv_rows, key=lambda r: (r["mean_cv_nll"], -r["lam"]))
    best_lam = float(best["lam"])
    fit_out = M7.fit_binary_bilinear_logistic(
        P1_tr, P2_tr, y_tr, lam=best_lam, include_interaction=include_interaction, max_iter=400
    )
    eta_ev = M7.predict_binary_bilinear_logits(fit_out, P1_ev, P2_ev)
    p_ev = met.probs_from_logits(eta_ev)[:, 1]
    return p_ev, best_lam, {"cv": cv_rows, "fit_max_grad": fit_out["max_grad"], "fit_success": fit_out["success"]}


def _fit_unimodal_attr_cv(
    P_tr: np.ndarray, y_tr: np.ndarray,
    inner_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    P_ev: np.ndarray, c_grid: tuple[float, ...] = c.REL_C_GRID,
) -> tuple[np.ndarray, float]:
    cv_rows = []
    for C in c_grid:
        fold_nll = []
        for (a, ay, v, vy) in inner_data:
            clf = LogisticRegression(C=float(C), solver="lbfgs", max_iter=300)
            clf.fit(a, ay)
            pv = np.clip(clf.predict_proba(v)[:, 1], 1e-12, 1.0 - 1e-12)
            fold_nll.append(float(-np.mean(vy * np.log(pv) + (1 - vy) * np.log(1 - pv))))
        cv_rows.append((float(np.mean(fold_nll)), float(C)))
    best_C = min(cv_rows)[1]
    clf = LogisticRegression(C=best_C, solver="lbfgs", max_iter=400)
    clf.fit(P_tr, y_tr)
    return clf.predict_proba(P_ev)[:, 1], best_C


def _learn_permutation_prior(P1_tr: np.ndarray, P2_tr: np.ndarray, y_tr: np.ndarray) -> dict[str, Any]:
    """Separately identified structural-prior sensitivity: learn bijection S_10 from training pairs ONLY.

    Computes smoothed empirical P(y=1 | tex=t, col=c) using soft weights P1_tr[:, t] * P2_tr[:, c],
    then solves exact max-weight bipartite matching via Hungarian algorithm (linear_sum_assignment).
    Zero access to ground-truth permutation.
    """
    n_pos = P1_tr.T @ (P2_tr * y_tr[:, None])
    n_tot = P1_tr.T @ P2_tr
    p_cell = (n_pos + 1.0) / (n_tot + 10.0)
    _, col_ind = linear_sum_assignment(-np.log(np.clip(p_cell, 1e-8, 1.0 - 1e-8)))
    perm_hat = col_ind.astype(np.int64)
    # Estimate calibrated scalar (p_match, p_nomatch) on training pairs
    match_score_tr = np.sum(P1_tr * P2_tr[:, perm_hat], axis=1)
    p_match = float(np.clip((np.sum(match_score_tr * y_tr) + 1.0) / (np.sum(match_score_tr) + 2.0), 1e-4, 1.0 - 1e-4))
    p_nomatch = float(np.clip((np.sum((1.0 - match_score_tr) * y_tr) + 1.0) / (np.sum(1.0 - match_score_tr) + 2.0), 1e-4, 1.0 - 1e-4))
    return {"perm_hat": perm_hat, "p_match": p_match, "p_nomatch": p_nomatch}


def _apply_perm_model(model: dict[str, Any], P1_ev: np.ndarray, P2_ev: np.ndarray) -> np.ndarray:
    s = np.sum(P1_ev * P2_ev[:, model["perm_hat"]], axis=1)
    return np.clip(s * model["p_match"] + (1.0 - s) * model["p_nomatch"], 1e-6, 1.0 - 1e-6)


def _select_and_fit_feature_bilinear(
    sd: dict[str, Any], include_interaction: bool, lam_grid: tuple[float, ...] = c.FEAT_BILIN_LAM_GRID
) -> tuple[np.ndarray, float, dict[str, Any]]:
    cv_rows = []
    for lam in lam_grid:
        fold_nll = []
        for idata in sd["inner"]:
            fit = M7.fit_binary_bilinear_logistic(
                idata["Z1_train"], idata["Z2_train"], idata["y_train"],
                lam=float(lam), include_interaction=include_interaction, max_iter=300,
            )
            eta = M7.predict_binary_bilinear_logits(fit, idata["Z1_val"], idata["Z2_val"])
            fold_nll.append(float(np.mean(met.nll_per_obs(eta, idata["y_val"]))))
        cv_rows.append({"lam": float(lam), "mean_cv_nll": float(np.mean(fold_nll))})
    best = min(cv_rows, key=lambda r: (r["mean_cv_nll"], -r["lam"]))
    best_lam = float(best["lam"])
    fit_out = M7.fit_binary_bilinear_logistic(
        sd["Z1_train"], sd["Z2_train"], sd["y_train"],
        lam=best_lam, include_interaction=include_interaction, max_iter=400,
    )
    eta_ev = M7.predict_binary_bilinear_logits(fit_out, sd["Z1_eval"], sd["Z2_eval"])
    return met.probs_from_logits(eta_ev)[:, 1], best_lam, {"cv": cv_rows, "fit_max_grad": fit_out["max_grad"]}


def _fit_feature_unimodal(sd: dict[str, Any], which: str) -> tuple[np.ndarray, float]:
    key_tr = "Z1_train" if which == "U1" else "Z2_train"
    key_va = "Z1_val" if which == "U1" else "Z2_val"
    key_ev = "Z1_eval" if which == "U1" else "Z2_eval"
    c_grid = [1.0 / float(l) for l in c.FEAT_BILIN_LAM_GRID]
    cv_rows = []
    for C in c_grid:
        fold_nll = []
        for idata in sd["inner"]:
            clf = LogisticRegression(C=C, solver="lbfgs", max_iter=300)
            clf.fit(idata[key_tr], idata["y_train"])
            pv = np.clip(clf.predict_proba(idata[key_va])[:, 1], 1e-12, 1.0 - 1e-12)
            yv = idata["y_val"]
            fold_nll.append(float(-np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv))))
        cv_rows.append((float(np.mean(fold_nll)), C))
    best_C = min(cv_rows)[1]
    clf = LogisticRegression(C=best_C, solver="lbfgs", max_iter=400)
    clf.fit(sd[key_tr], sd["y_train"])
    return clf.predict_proba(sd[key_ev])[:, 1], best_C


def run_seed(seed: int, stage: Path, out_dir: Path) -> dict[str, Any]:
    out_path = out_dir / f"seed{seed}.json"
    if out_path.is_file():
        cached = c.read_json(out_path)
        if cached.get("status") == "complete" and cached.get("seed") == seed:
            return cached

    t0 = time.time()
    sb = d7.SeedBundle(seed, max_budget=max(c.BUDGETS))
    y_ev = sb.y_eval
    p_ev_idx = sb.eval_pairs
    # Ground-truth attributes (one-hot) for outer eval and all train/inner pairs
    GT_tex_ev = _onehot(sb.test_texture[p_ev_idx[:, 0]])
    GT_col_ev = _onehot(sb.test_color[p_ev_idx[:, 1]])
    GT_tex_all_tr = _onehot(sb.train_texture)
    GT_col_all_tr = _onehot(sb.train_color)

    records = []
    probe_summary = {}

    for space in c.SPACES:
        # Prepare image-level features for attribute probes (source-disjoint 3-fold CV on 2,400 train images)
        if space == "d32":
            # Image-level PCA fit on full train split (2,400 images only; test never touched)
            from sklearn.decomposition import PCA
            pca_img = PCA(n_components=c.PRIMARY_DIM, svd_solver="full")
            Xtr_img = pca_img.fit_transform(sb.train_features)
            Xte_img = pca_img.transform(sb.test_features)
        else:
            Xtr_img = sb.train_features
            Xte_img = sb.test_features

        tex_probe = _fit_attr_probe_cv_and_crossfit(Xtr_img, sb.train_texture, sb.fold_of_image, Xte_img)
        col_probe = _fit_attr_probe_cv_and_crossfit(Xtr_img, sb.train_color, sb.fold_of_image, Xte_img)
        PR_tex_ev = tex_probe["test_proba"][p_ev_idx[:, 0]]
        PR_col_ev = col_probe["test_proba"][p_ev_idx[:, 1]]
        te_tex_bacc = float(np.mean([
            np.mean(np.argmax(tex_probe["test_proba"], axis=1)[sb.test_texture == k] == k) for k in range(10)
        ]))
        te_col_bacc = float(np.mean([
            np.mean(np.argmax(col_probe["test_proba"], axis=1)[sb.test_color == k] == k) for k in range(10)
        ]))
        probe_summary[space] = {
            "texture_selected_C": tex_probe["selected_C"],
            "texture_oof_bacc": tex_probe["oof_train_bacc"],
            "texture_test_bacc": te_tex_bacc,
            "color_selected_C": col_probe["selected_C"],
            "color_oof_bacc": col_probe["oof_train_bacc"],
            "color_test_bacc": te_col_bacc,
            "attribute_label_budget": 4800,
        }

        # Regime A (GT attr + official rule, 0 pair labels) — reported once per space (invariant to budget)
        p_A = np.sum(GT_tex_ev * GT_col_ev[:, sb.perm], axis=1)
        m_A = met.binary_metrics_from_prob(p_A, y_ev)
        records.append({
            "seed": seed, "space": space, "budget": 0, "attr_label_budget": 0,
            "pair_label_budget": 0, "regime": "A", "model": "A_ORACLE",
            "uses_official_perm": True, "metrics": m_A,
        })

        # Regime C (Predicted attr + official rule, 4,800 image-attr labels, 0 pair labels for rule)
        p_C_soft = np.sum(PR_tex_ev * PR_col_ev[:, sb.perm], axis=1)
        t_hat = np.argmax(PR_tex_ev, axis=1)
        c_hat = np.argmax(PR_col_ev, axis=1)
        p_C_hard = (c_hat == sb.perm[t_hat]).astype(np.float64)
        records.append({
            "seed": seed, "space": space, "budget": 0, "attr_label_budget": 4800,
            "pair_label_budget": 0, "regime": "C", "model": "C_SOFT",
            "uses_official_perm": True, "metrics": met.binary_metrics_from_prob(p_C_soft, y_ev),
        })
        records.append({
            "seed": seed, "space": space, "budget": 0, "attr_label_budget": 4800,
            "pair_label_budget": 0, "regime": "C", "model": "C_HARD",
            "uses_official_perm": True, "metrics": met.binary_metrics_from_prob(p_C_hard, y_ev, hard_pred=p_C_hard.astype(np.int64)),
        })

        # Budget-dependent regimes: PREV, B, D, E
        for budget in c.BUDGETS:
            p_out = sb.outer_pairs[:budget]
            y_out = sb.y_outer[:budget]

            # Prevalence baseline (training pair labels only)
            prev_p = float(np.clip(y_out.mean(), 1e-6, 1.0 - 1e-6))
            p_prev = np.full(y_ev.size, prev_p, dtype=np.float64)
            records.append({
                "seed": seed, "space": space, "budget": budget, "attr_label_budget": 0,
                "pair_label_budget": budget, "regime": "BASE", "model": "PREV",
                "uses_official_perm": False, "metrics": met.binary_metrics_from_prob(p_prev, y_ev),
            })

            # Regime B: GT attributes + learned relation (NO official permutation exposed!)
            GT1_tr = GT_tex_all_tr[p_out[:, 0]]
            GT2_tr = GT_col_all_tr[p_out[:, 1]]
            inner_B = []
            inner_B_u1 = []
            inner_B_u2 = []
            for f in range(c.CV_FOLDS):
                fp_tr = sb.fold_train_pairs[f][:budget]
                fp_va = sb.fold_val_pairs[f]
                fy_tr = sb.y_fold_train[f][:budget]
                fy_va = sb.y_fold_val[f]
                inner_B.append((
                    GT_tex_all_tr[fp_tr[:, 0]], GT_col_all_tr[fp_tr[:, 1]], fy_tr,
                    GT_tex_all_tr[fp_va[:, 0]], GT_col_all_tr[fp_va[:, 1]], fy_va,
                ))
                inner_B_u1.append((GT_tex_all_tr[fp_tr[:, 0]], fy_tr, GT_tex_all_tr[fp_va[:, 0]], fy_va))
                inner_B_u2.append((GT_col_all_tr[fp_tr[:, 1]], fy_tr, GT_col_all_tr[fp_va[:, 1]], fy_va))

            p_B_bilin, lam_Bb, info_Bb = _select_and_fit_bilinear(
                GT1_tr, GT2_tr, y_out, inner_B, GT_tex_ev, GT_col_ev, include_interaction=True
            )
            p_B_add, lam_Ba, _ = _select_and_fit_bilinear(
                GT1_tr, GT2_tr, y_out, inner_B, GT_tex_ev, GT_col_ev, include_interaction=False
            )
            p_B_u1, _ = _fit_unimodal_attr_cv(GT1_tr, y_out, inner_B_u1, GT_tex_ev)
            p_B_u2, _ = _fit_unimodal_attr_cv(GT2_tr, y_out, inner_B_u2, GT_col_ev)
            perm_model_B = _learn_permutation_prior(GT1_tr, GT2_tr, y_out)
            p_B_perm = _apply_perm_model(perm_model_B, GT_tex_ev, GT_col_ev)
            perm_acc_B = float(np.mean(perm_model_B["perm_hat"] == sb.perm))

            for mname, probs, extra in [
                ("B_BILINEAR", p_B_bilin, {"selected_lam": lam_Bb, "fit_max_grad": info_Bb["fit_max_grad"]}),
                ("B_ADD", p_B_add, {"selected_lam": lam_Ba}),
                ("B_U1", p_B_u1, {}),
                ("B_U2", p_B_u2, {}),
                ("B_PERM_PRIOR", p_B_perm, {"structural_prior_sensitivity": True, "perm_recovery_acc": perm_acc_B}),
            ]:
                records.append({
                    "seed": seed, "space": space, "budget": budget, "attr_label_budget": 0,
                    "pair_label_budget": budget, "regime": "B", "model": mname,
                    "uses_official_perm": False, "metrics": met.binary_metrics_from_prob(probs, y_ev),
                    **extra,
                })

            # Regime D: Cross-fitted predicted attributes + learned relation (NO permutation exposed!)
            PR1_tr = tex_probe["oof_train_proba"][p_out[:, 0]]
            PR2_tr = col_probe["oof_train_proba"][p_out[:, 1]]
            inner_D = []
            inner_D_u1 = []
            inner_D_u2 = []
            for f in range(c.CV_FOLDS):
                fp_tr = sb.fold_train_pairs[f][:budget]
                fp_va = sb.fold_val_pairs[f]
                fy_tr = sb.y_fold_train[f][:budget]
                fy_va = sb.y_fold_val[f]
                inner_D.append((
                    tex_probe["oof_train_proba"][fp_tr[:, 0]], col_probe["oof_train_proba"][fp_tr[:, 1]], fy_tr,
                    tex_probe["oof_train_proba"][fp_va[:, 0]], col_probe["oof_train_proba"][fp_va[:, 1]], fy_va,
                ))
                inner_D_u1.append((tex_probe["oof_train_proba"][fp_tr[:, 0]], fy_tr, tex_probe["oof_train_proba"][fp_va[:, 0]], fy_va))
                inner_D_u2.append((col_probe["oof_train_proba"][fp_tr[:, 1]], fy_tr, col_probe["oof_train_proba"][fp_va[:, 1]], fy_va))

            p_D_bilin, lam_Db, info_Db = _select_and_fit_bilinear(
                PR1_tr, PR2_tr, y_out, inner_D, PR_tex_ev, PR_col_ev, include_interaction=True
            )
            p_D_add, lam_Da, _ = _select_and_fit_bilinear(
                PR1_tr, PR2_tr, y_out, inner_D, PR_tex_ev, PR_col_ev, include_interaction=False
            )
            p_D_u1, _ = _fit_unimodal_attr_cv(PR1_tr, y_out, inner_D_u1, PR_tex_ev)
            p_D_u2, _ = _fit_unimodal_attr_cv(PR2_tr, y_out, inner_D_u2, PR_col_ev)
            perm_model_D = _learn_permutation_prior(PR1_tr, PR2_tr, y_out)
            p_D_perm = _apply_perm_model(perm_model_D, PR_tex_ev, PR_col_ev)
            perm_acc_D = float(np.mean(perm_model_D["perm_hat"] == sb.perm))

            for mname, probs, extra in [
                ("D_BILINEAR", p_D_bilin, {"selected_lam": lam_Db, "fit_max_grad": info_Db["fit_max_grad"]}),
                ("D_ADD", p_D_add, {"selected_lam": lam_Da}),
                ("D_U1", p_D_u1, {}),
                ("D_U2", p_D_u2, {}),
                ("D_PERM_PRIOR", p_D_perm, {"structural_prior_sensitivity": True, "perm_recovery_acc": perm_acc_D}),
            ]:
                records.append({
                    "seed": seed, "space": space, "budget": budget, "attr_label_budget": 4800,
                    "pair_label_budget": budget, "regime": "D", "model": mname,
                    "uses_official_perm": False, "metrics": met.binary_metrics_from_prob(probs, y_ev),
                    **extra,
                })

            # Regime E (non-neural linear/bilinear reference directly on cached features)
            sd_sp = sb.prepare_space(space, budget)
            p_E_u1, _ = _fit_feature_unimodal(sd_sp, "U1")
            p_E_u2, _ = _fit_feature_unimodal(sd_sp, "U2")
            p_E_add, lam_Ea, _ = _select_and_fit_bilinear(
                sd_sp["Z1_train"], sd_sp["Z2_train"], sd_sp["y_train"],
                [(id_["Z1_train"], id_["Z2_train"], id_["y_train"], id_["Z1_val"], id_["Z2_val"], id_["y_val"])
                 for id_ in sd_sp["inner"]],
                sd_sp["Z1_eval"], sd_sp["Z2_eval"], include_interaction=False,
                c_grid=tuple(1.0 / float(l) for l in c.FEAT_BILIN_LAM_GRID),
            )
            e_list = [
                ("E_U1", p_E_u1, {}),
                ("E_U2", p_E_u2, {}),
                ("E_ADD", p_E_add, {"selected_lam": lam_Ea}),
            ]
            if space == "d32":
                p_E_bilin, lam_Eb, info_Eb = _select_and_fit_feature_bilinear(sd_sp, include_interaction=True)
                e_list.append(("E_BILINEAR", p_E_bilin, {"selected_lam": lam_Eb, "fit_max_grad": info_Eb["fit_max_grad"]}))
            for mname, probs, extra in e_list:
                records.append({
                    "seed": seed, "space": space, "budget": budget, "attr_label_budget": 0,
                    "pair_label_budget": budget, "regime": "E", "model": mname,
                    "uses_official_perm": False, "metrics": met.binary_metrics_from_prob(probs, y_ev),
                    **extra,
                })

    result = {
        "schema_version": "paper_a_a2s7d_task2_seed_v1",
        "status": "complete",
        "seed": seed,
        "probe_summary": probe_summary,
        "records": records,
        "elapsed_s": float(time.time() - t0),
    }
    c.atomic_json(out_path, result, stage)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="")
    args = ap.parse_args()
    stage = c.stage()
    out_dir = stage / "task2_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    shard = None
    if args.shard.strip():
        a_, b_ = args.shard.strip().split("/")
        shard = (int(a_), int(b_))
    t0 = time.time()
    n_done = 0
    for si, seed in enumerate(c.COMM_SEEDS):
        if shard is not None and (si % shard[1]) != shard[0]:
            continue
        r = run_seed(seed, stage, out_dir)
        n_done += 1
        print(json.dumps({"seed": seed, "n_records": len(r["records"]), "elapsed_s": r["elapsed_s"]}), flush=True)
    print(json.dumps({"status": "task2_shard_complete", "shard": args.shard, "n_seeds": n_done, "elapsed_s": time.time() - t0}))


if __name__ == "__main__":
    main()

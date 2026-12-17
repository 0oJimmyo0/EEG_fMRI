"""Prospective MM-5D evaluator: fit exclusively on 8 dev subjects, evaluate zero-shot on 8 qualification subjects."""

from __future__ import annotations

from typing import Any

import numpy as np

from acmmm.qa.mm3a_alignment import score_directions
from acmmm.qa.mm3a_evaluation import random_ranking_mrr_chance, require_disjoint_roles
from acmmm.qa.mm4a_diagnostics import residualize_train_fit
from acmmm.qa.mm5cr_eval import ALPHA_GRID, ridge_scores_alpha
from acmmm.qa.mm5cq_eval import paired_diff_stats, select_alpha_inner_loso_clean


DEV_ROLES: tuple[str, ...] = ("sub-001", "sub-002", "sub-004", "sub-005", "sub-006", "sub-007", "sub-008", "sub-009")
QUAL_ROLES: tuple[str, ...] = ("sub-010", "sub-011", "sub-012", "sub-013", "sub-014", "sub-015", "sub-016", "sub-017")
RAND_SEEDS: tuple[int, ...] = (20261215, 20261216, 20261217)


def evaluate_prospective_predictor(
    x_dev: dict[str, np.ndarray],
    y_dev: dict[str, np.ndarray],
    n_dev: dict[str, np.ndarray] | None,
    x_qual: dict[str, np.ndarray],
    y_qual: dict[str, np.ndarray],
    n_qual: dict[str, np.ndarray] | None,
    *,
    dev_roles: tuple[str, ...] = DEV_ROLES,
    qual_roles: tuple[str, ...] = QUAL_ROLES,
    alpha_grid: tuple[float, ...] = ALPHA_GRID,
) -> dict[str, Any]:
    """Fit nuisance regression, alpha, and alignment maps strictly on dev_roles; evaluate on qual_roles."""
    require_disjoint_roles(dev_roles, qual_roles)
    x_l = [np.asarray(x_dev[r], dtype=np.float64) for r in dev_roles]
    y_l = [np.asarray(y_dev[r], dtype=np.float64) for r in dev_roles]
    n_l = [np.asarray(n_dev[r], dtype=np.float64) for r in dev_roles] if n_dev is not None else None

    chosen_alpha = select_alpha_inner_loso_clean(x_l, y_l, n_l, alpha_grid=alpha_grid)
    x_tr = np.concatenate(x_l, axis=0)
    y_tr = np.concatenate(y_l, axis=0)
    n_tr = np.concatenate(n_l, axis=0) if n_l is not None else None

    mrr_bi, mrr_xy, mrr_yx, k_list, ch_list = [], [], [], [], []
    for qr in qual_roles:
        x_ev = np.asarray(x_qual[qr], dtype=np.float64)
        y_ev = np.asarray(y_qual[qr], dtype=np.float64)
        if n_tr is not None and n_qual is not None:
            y_tr_fit, y_ev_fit = residualize_train_fit(y_tr, n_tr, y_ev, np.asarray(n_qual[qr], dtype=np.float64), alpha=1.0)
        else:
            y_tr_fit, y_ev_fit = y_tr, y_ev
        sxy, syx = ridge_scores_alpha(x_tr, y_tr_fit, x_ev, y_ev_fit, alpha=chosen_alpha)
        sc = score_directions(sxy, syx)
        mrr_bi.append(float(sc["bidirectional_mrr"]))
        mrr_xy.append(float(sc["query_to_gallery_mrr"]))
        mrr_yx.append(float(sc["gallery_to_query_mrr"]))
        k_ev = int(x_ev.shape[0])
        k_list.append(k_ev)
        ch_list.append(random_ranking_mrr_chance(k_ev))

    return {
        "chosen_alpha": float(chosen_alpha),
        "K_per_subject": k_list,
        "chance_mrr": float(np.mean(ch_list)),
        "mrr_mean": float(np.mean(mrr_bi)),
        "mrr_xy_mean": float(np.mean(mrr_xy)),
        "mrr_yx_mean": float(np.mean(mrr_yx)),
        "per_subject": mrr_bi,
    }


def check_mm5d_progression_gate(
    grad_pre: dict[str, Any],
    grad_rand_seeds: list[dict[str, Any]],
    grad_eeg: dict[str, Any],
    grad_timing: dict[str, Any],
    grad_nuis: dict[str, Any],
    interaction_stats: dict[str, Any],
) -> dict[str, Any]:
    """Frozen quantitative progression gate for prospective MM-5D qualification."""
    rand_mean_per_sub = np.mean([np.asarray(s["per_subject"], dtype=np.float64) for s in grad_rand_seeds], axis=0).tolist()
    diff_rand = paired_diff_stats(grad_pre["per_subject"], rand_mean_per_sub)
    diff_eeg = paired_diff_stats(grad_pre["per_subject"], grad_eeg["per_subject"])
    diff_timing = paired_diff_stats(grad_pre["per_subject"], grad_timing["per_subject"])
    diff_nuis = paired_diff_stats(grad_pre["per_subject"], grad_nuis["per_subject"])

    pass_rand = (diff_rand["mean"] >= 0.03) and (diff_rand["wins"] >= 6)
    pass_chance = grad_pre["mrr_mean"] > grad_pre["chance_mrr"] + 0.03
    pass_controls = (diff_timing["mean"] > 0.0) and (diff_nuis["mean"] > 0.0) and (diff_eeg["mean"] >= 0.0)
    pass_interaction = interaction_stats["mean"] >= 0.02

    return {
        "pass_vs_3seed_rand": pass_rand,
        "pass_vs_chance": pass_chance,
        "pass_vs_controls": pass_controls,
        "pass_interaction": pass_interaction,
        "diff_rand": diff_rand,
        "diff_eeg": diff_eeg,
        "diff_timing": diff_timing,
        "diff_nuis": diff_nuis,
        "outcome": "PROSPECTIVE_QUALIFIED" if (pass_rand and pass_chance and pass_controls and pass_interaction) else "NEGATIVE",
    }

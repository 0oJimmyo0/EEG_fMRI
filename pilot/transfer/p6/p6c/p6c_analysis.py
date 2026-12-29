"""Descriptive P6-C pretraining-control analysis over 96 condition groups.

Production analysis contract (also independently reimplemented in
p6c_independent_replay.py): participant-level aggregation first; seeds are
repeated initialization controls averaged within participant; no seed selection,
no n=60 seed inflation, no confirmatory/FWER gate.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from p6c_common import RANDOM_SEEDS

METRIC_NAMES = [
    "common_reference_nmse", "raw_mse", "pearson_r", "r2_eval", "bias",
    "prediction_variance", "target_variance", "budget_local_nmse",
    "B2_var", "A2_var", "U_var", "S2_var", "R_var",
]
DIAG_NAMES = [
    "constant_prediction_roi_count", "near_constant_prediction_roi_count", "weak_pearson_roi_count",
]
VAR_ORDER = {"F1": "F1_ordered", "F2": "F2_ordered"}
BUDGETS = (1440, 720)
NS = (3, 9)
ARMS = ("A", "C")


def group_key_string(k: Mapping[str, Any]) -> str:
    return f"{k['group']}|{k['variant']}|{k['arm']}|{k['pca_rank']}|B{k['budget']}|N{k['n_participants']}"


def build_group_keys() -> list[dict[str, Any]]:
    keys: list[dict[str, Any]] = []
    for arch in ("F1", "F2"):
        for seed in RANDOM_SEEDS:
            for arm in ARMS:
                for budget in BUDGETS:
                    for n in NS:
                        keys.append({
                            "group": "random", "variant": f"{arch}_random_seed{seed}",
                            "architecture": arch, "seed": int(seed), "arm": arm,
                            "pca_rank": None, "budget": int(budget), "n_participants": int(n),
                        })
    for arch in ("F1", "F2"):
        for arm in ARMS:
            for budget in BUDGETS:
                for n in NS:
                    keys.append({
                        "group": "pretrained_reused", "variant": VAR_ORDER[arch],
                        "architecture": arch, "seed": None, "arm": arm,
                        "pca_rank": None, "budget": int(budget), "n_participants": int(n),
                    })
    if len(keys) != 96:
        raise RuntimeError(f"expected 96 P6-C condition groups, got {len(keys)}")
    return keys


def _lookup_index(group_keys: Sequence[Mapping[str, Any]]) -> dict[tuple, int]:
    out = {}
    for i, k in enumerate(group_keys):
        t = (str(k["group"]), str(k["variant"]), str(k["arm"]), k.get("pca_rank"), int(k["budget"]), int(k["n_participants"]))
        if t in out:
            raise RuntimeError("duplicate condition group key")
        out[t] = i
    return out


def _summ(v: Any) -> dict[str, Any]:
    arr = np.asarray(v, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd_population": float(np.std(arr, ddof=0)),
        "sd_sample": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)), "max": float(np.max(arr)),
        "negative_count": int(np.sum(arr < 0.0)), "positive_count": int(np.sum(arr > 0.0)),
        "zero_count": int(np.sum(arr == 0.0)), "n": int(len(arr)),
        "sorted_anonymized_values": [float(x) for x in sorted(arr.tolist())],
    }


def _fold_means(vec: np.ndarray, participant_universe: Mapping[int, int]) -> list[float]:
    v = np.asarray(vec, dtype=np.float64)
    out = []
    for u in range(4):
        idx = sorted(p for p, uu in participant_universe.items() if int(uu) == u)
        if len(idx) != 3:
            raise RuntimeError("each outer fold must hold three participants")
        out.append(float(np.mean(v[idx])))
    return out


def _per_draw_g(nmse_n3: np.ndarray, nmse_n9: np.ndarray) -> list[float]:
    diff = nmse_n3 - nmse_n9  # (draw, participant)
    return [float(np.mean(diff[d])) for d in range(diff.shape[0])]


def _diag_summary(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    if a.shape != (12, 12) or not np.isfinite(a).all():
        raise RuntimeError("invalid diagnostic array")
    flat = a.reshape(-1)
    total_scans_roi = 12 * 12 * 64
    return {
        "mean_per_scan_roi_count": float(np.mean(flat)),
        "sd_population": float(np.std(flat, ddof=0)),
        "median": float(np.median(flat)),
        "min": float(np.min(flat)), "max": float(np.max(flat)),
        "sum_across_draws_participants": float(np.sum(flat)),
        "possible_scan_roi_total": int(total_scans_roi),
        "fraction_of_scan_rois": float(np.sum(flat) / float(total_scans_roi)),
        "participant_condition_entries_gt_zero": int(np.sum(flat > 0.0)),
        "n_entries": int(flat.size),
    }


def compute_analysis(
    metric_arrays: Mapping[str, np.ndarray],
    diag_arrays: Mapping[str, np.ndarray],
    group_keys: Sequence[Mapping[str, Any]],
    participant_universe: Mapping[int, int],
    alpha_diag_by_group: Mapping[str, Any],
) -> dict[str, Any]:
    if len(group_keys) != 96:
        raise RuntimeError("analysis requires 96 condition groups")
    for name in METRIC_NAMES:
        arr = metric_arrays[name]
        if arr.shape != (96, 12, 12) or not np.isfinite(arr).all():
            raise RuntimeError(f"invalid metric array {name}: {arr.shape}")
    for name in DIAG_NAMES:
        arr = diag_arrays[name]
        if arr.shape != (96, 12, 12) or not np.isfinite(arr).all():
            raise RuntimeError(f"invalid diagnostic array {name}: {arr.shape}")
    idx_map = _lookup_index(group_keys)

    def gi(kind: str, arch: str, arm: str, budget: int, n: int, seed: int | None = None) -> int:
        variant = f"{arch}_random_seed{seed}" if kind == "random" else VAR_ORDER[arch]
        key = ("random" if kind == "random" else "pretrained_reused", variant, arm, None, int(budget), int(n))
        if key not in idx_map:
            raise RuntimeError(f"missing analysis condition group {key}")
        return idx_map[key]

    def gkey(kind: str, arch: str, arm: str, budget: int, n: int, seed: int | None = None) -> Mapping[str, Any]:
        return group_keys[gi(kind, arch, arm, budget, n, seed)]

    out: dict[str, Any] = {
        "schema": "p6c-descriptive-analysis-v1",
        "stage": "P6-C",
        "definitions": {
            "G": "G_a(b) = participant condition NMSE(B1440 or B720, N3) - NMSE(..., N9); condition participant value averages scans within held participant then 12 draws",
            "J": "J = G_pretrained - mean_seed(G_random), with five random seeds averaged within participant first",
            "per_seed_J": "J_seed = G_pretrained - G_random_seed (descriptive)",
            "populations": "12 discovery participants; 4 participant-disjoint outer folds; 12 draws",
            "seeds": "seeds [11,23,47,89,137] are repeated initialization controls, not participants; no n=60 inflation; no seed selection",
            "inference": "descriptive only; no confirmatory p-value/FWER gate, no causal/external/generalization claim; F1/F2 discovery cohort only",
            "constant_weak_diagnostics": "per scan-ROI counts: prediction variance <=1e-24 (constant), <=1e-12 (near-constant), |Pearson r| < 0.05 (weak); averaged per participant across held scans, then summarized over draws and participants; descriptive only",
        },
        "metric_names": list(METRIC_NAMES),
        "diagnostic_names": list(DIAG_NAMES),
        "group_keys": [dict(k) for k in group_keys],
        "architectures": {},
        "all_seeds_reported": list(RANDOM_SEEDS),
        "seed_selection_applied": False,
        "n_60_seed_inflation_used": False,
        "confirmatory_gate_or_fwer_claim_made": False,
    }
    for arch in ("F1", "F2"):
        arch_out: dict[str, Any] = {"architecture": arch, "pretrained_variant": VAR_ORDER[arch], "seeds": list(RANDOM_SEEDS), "budgets": {}}
        for budget in BUDGETS:
            b_out: dict[str, Any] = {"budget": int(budget), "budget_label": f"B{budget}", "arms": {}}
            for arm in ARMS:
                # Pretrained G and NMSE arrays
                ipre_n3 = gi("pretrained", arch, arm, budget, 3)
                ipre_n9 = gi("pretrained", arch, arm, budget, 9)
                pre_n3_arr = metric_arrays["common_reference_nmse"][ipre_n3]
                pre_n9_arr = metric_arrays["common_reference_nmse"][ipre_n9]
                pre_n3_p = pre_n3_arr.mean(axis=0)
                pre_n9_p = pre_n9_arr.mean(axis=0)
                G_pre_vec = pre_n3_p - pre_n9_p
                G_pre_draw = _per_draw_g(pre_n3_arr, pre_n9_arr)
                G_pre_folds = _fold_means(G_pre_vec, participant_universe)
                seed_payload: dict[str, Any] = {}
                G_rand_vecs = []
                J_seed_vecs = []
                G_rand_means = []
                J_seed_means = []
                seed_J_draws: dict[str, list[float]] = {}
                seed_G_draws: dict[str, list[float]] = {}
                for seed in RANDOM_SEEDS:
                    ir_n3 = gi("random", arch, arm, budget, 3, seed)
                    ir_n9 = gi("random", arch, arm, budget, 9, seed)
                    rn3_arr = metric_arrays["common_reference_nmse"][ir_n3]
                    rn9_arr = metric_arrays["common_reference_nmse"][ir_n9]
                    Gr_vec = rn3_arr.mean(axis=0) - rn9_arr.mean(axis=0)
                    Jr_vec = G_pre_vec - Gr_vec
                    G_rand_vecs.append(Gr_vec)
                    J_seed_vecs.append(Jr_vec)
                    G_rand_means.append(float(Gr_vec.mean()))
                    J_seed_means.append(float(Jr_vec.mean()))
                    gd = _per_draw_g(rn3_arr, rn9_arr)
                    jd = [float(G_pre_draw[d] - gd[d]) for d in range(12)]
                    seed_G_draws[str(seed)] = gd
                    seed_J_draws[str(seed)] = jd
                    seed_payload[str(seed)] = {
                        "seed": int(seed),
                        "G_random": _summ(Gr_vec),
                        "G_random_per_draw_values": gd,
                        "G_random_per_draw_range": [float(min(gd)), float(max(gd))],
                        "G_random_fold_means_universe0_to3": _fold_means(Gr_vec, participant_universe),
                        "J_seed": _summ(Jr_vec),
                        "J_seed_per_draw_values": jd,
                        "J_seed_per_draw_range": [float(min(jd)), float(max(jd))],
                        "J_seed_fold_means_universe0_to3": _fold_means(Jr_vec, participant_universe),
                    }
                G_rand_vecs_arr = np.stack(G_rand_vecs, axis=0)
                mean_seed_G_rand_vec = G_rand_vecs_arr.mean(axis=0)
                J_vec = G_pre_vec - mean_seed_G_rand_vec
                J_draw_vals = [float(G_pre_draw[d] - np.mean([seed_G_draws[str(s)][d] for s in RANDOM_SEEDS])) for d in range(12)]
                J_folds = _fold_means(J_vec, participant_universe)
                loo_random = {}
                loo_J = {}
                for held in RANDOM_SEEDS:
                    keep_means = [G_rand_means[i] for i, s in enumerate(RANDOM_SEEDS) if s != held]
                    loo_random[str(held)] = {
                        "leave_one_seed_out_G_random_mean": float(np.mean(keep_means)),
                    }
                    loo_J[str(held)] = {
                        "leave_one_seed_out_J_mean": float(G_pre_vec.mean() - np.mean(keep_means)),
                    }
                arm_out: dict[str, Any] = {
                    "architecture": arch, "budget": int(budget), "arm": arm,
                    "G_pretrained": _summ(G_pre_vec),
                    "G_pretrained_per_draw_values": G_pre_draw,
                    "G_pretrained_per_draw_range": [float(min(G_pre_draw)), float(max(G_pre_draw))],
                    "G_pretrained_fold_means_universe0_to3": G_pre_folds,
                    "G_pretrained_fold_mean_range": [float(min(G_pre_folds)), float(max(G_pre_folds))],
                    "mean_seed_G_random_participant_values": _summ(mean_seed_G_rand_vec),
                    "J": _summ(J_vec),
                    "J_per_draw_values": J_draw_vals,
                    "J_per_draw_range": [float(min(J_draw_vals)), float(max(J_draw_vals))],
                    "J_fold_means_universe0_to3": J_folds,
                    "J_fold_mean_range": [float(min(J_folds)), float(max(J_folds))],
                    "G_random_by_seed": seed_payload,
                    "seed_G_random_means": [float(x) for x in G_rand_means],
                    "seed_G_random_mean_range": [float(min(G_rand_means)), float(max(G_rand_means))],
                    "seed_G_random_mean_sd_sample": float(np.std(G_rand_means, ddof=1)),
                    "seed_J_seed_means": [float(x) for x in J_seed_means],
                    "seed_J_seed_mean_range": [float(min(J_seed_means)), float(max(J_seed_means))],
                    "seed_J_seed_mean_sd_sample": float(np.std(J_seed_means, ddof=1)),
                    "leave_one_seed_out": {"G_random": loo_random, "J": loo_J,
                                            "G_random_loo_mean_range": [float(min(v["leave_one_seed_out_G_random_mean"] for v in loo_random.values())),
                                                                        float(max(v["leave_one_seed_out_G_random_mean"] for v in loo_random.values()))],
                                            "J_loo_mean_range": [float(min(v["leave_one_seed_out_J_mean"] for v in loo_J.values())),
                                                                 float(max(v["leave_one_seed_out_J_mean"] for v in loo_J.values()))]},
                    "absolute_metrics": {"N3": {}, "N9": {}},
                    "alpha_boundary_and_df_diagnostics": {"N3": {}, "N9": {}},
                    "constant_weak_prediction_diagnostics": {"N3": {}, "N9": {}},
                }
                for n_lab, n_val in (("N3", 3), ("N9", 9)):
                    ipre = gi("pretrained", arch, arm, budget, n_val)
                    pre_key = group_key_string(gkey("pretrained", arch, arm, budget, n_val))
                    abs_payload: dict[str, Any] = {
                        "pretrained": {}, "random_by_seed": {str(s): {} for s in RANDOM_SEEDS},
                        "random_seed_aggregated_participant": {}, "pretrained_minus_random": {"by_seed": {str(s): {} for s in RANDOM_SEEDS}, "aggregated": {}},
                        "seed_mean_range_and_sd_of_pretrained_minus_random": {},
                    }
                    for name in METRIC_NAMES:
                        pre_arr = metric_arrays[name][ipre]
                        pre_p = pre_arr.mean(axis=0)
                        abs_payload["pretrained"][name] = _summ(pre_p)
                        rand_p_list = []
                        diff_seed_means = []
                        for seed in RANDOM_SEEDS:
                            ir = gi("random", arch, arm, budget, n_val, seed)
                            rp_vec = metric_arrays[name][ir].mean(axis=0)
                            rand_p_list.append(rp_vec)
                            abs_payload["random_by_seed"][str(seed)][name] = _summ(rp_vec)
                            diff_vec = pre_p - rp_vec
                            diff_seed_means.append(float(diff_vec.mean()))
                            abs_payload["pretrained_minus_random"]["by_seed"][str(seed)][name] = _summ(diff_vec)
                        mean_rand = np.mean(np.stack(rand_p_list, axis=0), axis=0)
                        abs_payload["random_seed_aggregated_participant"][name] = _summ(mean_rand)
                        diff_agg = pre_p - mean_rand
                        abs_payload["pretrained_minus_random"]["aggregated"][name] = _summ(diff_agg)
                        abs_payload["seed_mean_range_and_sd_of_pretrained_minus_random"][name] = {
                            "seed_means": [float(x) for x in diff_seed_means],
                            "range": [float(min(diff_seed_means)), float(max(diff_seed_means))],
                            "sd_sample": float(np.std(diff_seed_means, ddof=1)),
                        }
                    arm_out["absolute_metrics"][n_lab] = abs_payload
                    # Alpha/df/boundary diagnostics (pretrained + each random seed)
                    alpha_payload: dict[str, Any] = {
                        "pretrained": alpha_diag_by_group.get(pre_key),
                        "random_by_seed": {},
                    }
                    for seed in RANDOM_SEEDS:
                        ir = gi("random", arch, arm, budget, n_val, seed)
                        rkey = group_key_string(group_keys[ir])
                        alpha_payload["random_by_seed"][str(seed)] = alpha_diag_by_group.get(rkey)
                    arm_out["alpha_boundary_and_df_diagnostics"][n_lab] = alpha_payload
                    # Constant/weak diagnostics
                    diag_payload: dict[str, Any] = {"pretrained": {}, "random_by_seed": {str(s): {} for s in RANDOM_SEEDS}}
                    for dname in DIAG_NAMES:
                        diag_payload["pretrained"][dname] = _diag_summary(diag_arrays[dname][ipre])
                        for seed in RANDOM_SEEDS:
                            ir = gi("random", arch, arm, budget, n_val, seed)
                            diag_payload["random_by_seed"][str(seed)][dname] = _diag_summary(diag_arrays[dname][ir])
                    arm_out["constant_weak_prediction_diagnostics"][n_lab] = diag_payload
                arm_out["all_seeds_reported"] = list(RANDOM_SEEDS)
                arm_out["seed_selection_applied"] = False
                arm_out["n_60_seed_inflation_used"] = False
                b_out["arms"][arm] = arm_out
            arch_out["budgets"][f"B{budget}"] = b_out
        out["architectures"][arch] = arch_out
    return out

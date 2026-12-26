#!/usr/bin/env python3
"""ICME-R10 v2 corrected participant-level inference/classification helpers.

Versioned repair 005: fixes participant bootstrap indexing (x[boot_idx].mean)
without changing frozen protocol, thresholds, tests or classifications.
Original frozen r10_stats.py remains byte-unchanged.

Original docstring:
ICME-R10 frozen participant-level inference and classification helpers.

Inference hierarchy: evaluation participant is the independent unit (n=13).
Training universes, draws, frames, ROIs and random seeds never inflate n.
Primary procedure: two-sided paired t test + 95% t CI on participant-level
contrasts, with 10,000-resample participant bootstrap (seed 20261222, percentile
95% CI) and exact 2^13 sign-flip diagnostic. Key secondary contrasts use
Holm-Bonferroni adjustment across the predeclared 6-contrast family.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats


def bootstrap_indices(n: int = 13, replicates: int = 10000, seed: int = 20261222) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return rng.integers(0, int(n), size=(int(replicates), int(n)), dtype=np.int16)


def signflip_signs(n: int = 13) -> np.ndarray:
    masks = np.arange(1 << n, dtype=np.uint32)[:, None]
    bits = (masks >> np.arange(n, dtype=np.uint32)[None, :]) & 1
    return np.where(bits == 1, 1.0, -1.0).astype(np.float64)


def inference_summary(values: Sequence[float], *, boot_idx: np.ndarray, signs: np.ndarray) -> dict[str, Any]:
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    if n != 13 or not np.isfinite(x).all():
        raise ValueError("expected 13 finite participant-level values")
    mean = float(x.mean())
    median = float(np.median(x))
    sd = float(x.std(ddof=1))
    sem = sd / np.sqrt(n)
    if sd > 0:
        t_stat = float(mean / sem)
        p_two = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
        tcrit = float(stats.t.ppf(0.975, df=n - 1))
        ci = [mean - tcrit * sem, mean + tcrit * sem]
    else:
        t_stat = 0.0 if mean == 0 else float(np.inf if mean > 0 else -np.inf)
        p_two = 1.0 if mean == 0 else 0.0
        ci = [mean, mean]
    boot_means = x[boot_idx].mean(axis=1)
    bci = [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))]
    flipped = signs @ x / float(n)
    tol = 1e-12 * max(1.0, abs(mean))
    sf_le = int(np.sum(flipped <= mean + tol))
    sf_ge = int(np.sum(flipped >= mean - tol))
    sf_abs = int(np.sum(np.abs(flipped) >= abs(mean) - tol))
    loo = []
    for i in range(n):
        rest = np.delete(x, i)
        loo.append(float(rest.mean()))
    sign = 0 if abs(mean) <= 1e-15 else (1 if mean > 0 else -1)
    rev = 0 if sign == 0 else sum(1 for v in loo if abs(v) > 1e-15 and (1 if v > 0 else -1) != sign)
    return {
        "n": n,
        "mean": mean, "median": median, "sd_sample": sd, "sem": sem,
        "min": float(x.min()), "max": float(x.max()),
        "negative_count": int(np.sum(x < 0)), "positive_count": int(np.sum(x > 0)),
        "zero_count": int(np.sum(x == 0)),
        "t_stat": t_stat, "p_two_sided_t": p_two, "ci95_t": ci,
        "bootstrap_replicates": int(boot_idx.shape[0]), "bootstrap_seed": 20261222,
        "ci95_bootstrap_percentile": bci,
        "signflip_n_assignments": int(signs.shape[0]),
        "signflip_one_sided_le_p": float(sf_le / len(signs)),
        "signflip_one_sided_ge_p": float(sf_ge / len(signs)),
        "signflip_two_sided_p": float(sf_abs / len(signs)),
        "signflip_extreme_counts": {"le": sf_le, "ge": sf_ge, "two_sided_abs": sf_abs},
        "leave_one_eval_out_mean_min": float(np.min(loo)),
        "leave_one_eval_out_mean_max": float(np.max(loo)),
        "leave_one_eval_out_max_abs_change": float(np.max(np.abs(np.asarray(loo) - mean))),
        "leave_one_eval_out_sign_reversal_count": int(rev),
    }


def holm_adjust(pvals: Mapping[str, float]) -> dict[str, float]:
    names = sorted(pvals)
    m = len(names)
    order = sorted(range(m), key=lambda i: (float(pvals[names[i]]), names[i]))
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[names[idx]]))
        running = max(running, val)
        adjusted[idx] = running
    return {names[i]: float(adjusted[i]) for i in range(m)}


def classify_allocation_replication(s: Mapping[str, Any], *, technical_invalid: bool = False) -> dict[str, Any]:
    if technical_invalid:
        return {"label": "TECHNICALLY_INVALID", "criteria": {"implementation_pass": False}}
    ci_lo, ci_hi = s["ci95_t"]
    criteria = {
        "negative_mean": bool(s["mean"] < 0.0),
        "ci95_upper_below_zero": bool(ci_hi < 0.0),
        "p_two_sided_t_below_0.05": bool(s["p_two_sided_t"] < 0.05),
        "negative_participants_ge_9_of_13": bool(s["negative_count"] >= 9),
        "no_leave_one_eval_out_sign_reversal": bool(s["leave_one_eval_out_sign_reversal_count"] == 0),
        "implementation_pass": True,
    }
    opp = {
        "positive_mean": bool(s["mean"] > 0.0),
        "ci95_lower_above_zero": bool(ci_lo > 0.0),
        "p_two_sided_t_below_0.05": bool(s["p_two_sided_t"] < 0.05),
        "positive_participants_ge_9_of_13": bool(s["positive_count"] >= 9),
    }
    if all(criteria.values()):
        label = "SUPPORTED"
    elif all(opp.values()):
        label = "CONTRADICTORY_OPPOSITE_DIRECTION"
    else:
        label = "INCONCLUSIVE"
    return {"label": label, "criteria": criteria, "opposite_criteria": opp}


def classify_absolute_predictive_validity(primary_conditions: Mapping[str, Mapping[str, Any]],
                                          null_comparison: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Predeclared strict classification using F1 and C1 Arm A B360 N3/N9.

    primary_conditions key -> inference summary for participant-level NMSE.
    null_comparison key -> paired difference model-minus-null summary (same keys).
    SUPPORTED requires all four conditions mean<1, CI upper<1, and point estimate
    below both zero/mean null predictors (captured in null_comparison point<0).
    """
    keys = ["C1_N3", "C1_N9", "F1_N3", "F1_N9"]
    supported = True
    any_evidence = False
    details = {}
    for k in keys:
        s = primary_conditions[k]
        nc = null_comparison[k]
        ci_hi = s["ci95_t"][1]
        less_one = s["mean"] < 1.0
        ci_less_one = ci_hi < 1.0
        beats_zero = nc["zero"]["mean"] < 0.0 and nc["zero"]["ci95_t"][1] < 0.0
        beats_mean = nc["train_mean"]["mean"] < 0.0 and nc["train_mean"]["ci95_t"][1] < 0.0
        beats_nulls = bool(beats_zero and beats_mean)
        details[k] = {"mean": s["mean"], "ci95_upper": ci_hi,
                      "mean_lt_1": bool(less_one), "ci95_upper_lt_1": bool(ci_less_one),
                      "beats_zero_predictor_ci_excludes_zero": bool(beats_zero),
                      "beats_train_mean_predictor_ci_excludes_zero": bool(beats_mean),
                      "beats_both_null_predictors_ci_excludes_zero": bool(beats_nulls)}
        supported &= bool(less_one and ci_less_one and beats_nulls)
        any_evidence |= bool(less_one or beats_nulls)
    if supported:
        label = "SUPPORTED"
    elif any_evidence:
        label = "INCONCLUSIVE"
    else:
        label = "NOT_SUPPORTED"
    return {"label": label, "details": details}


def classify_c1_baseline_dependence(s_vs_c1: Mapping[str, Any], s_vs_c2: Mapping[str, Any]) -> dict[str, Any]:
    def sig(s):
        lo, hi = s["ci95_t"]
        if s["p_two_sided_t"] < 0.05 and hi < 0:
            return "negative_significant"
        if s["p_two_sided_t"] < 0.05 and lo > 0:
            return "positive_significant"
        return "inconclusive"
    a, b = sig(s_vs_c1), sig(s_vs_c2)
    sign_a = 1 if s_vs_c1["mean"] > 0 else (-1 if s_vs_c1["mean"] < 0 else 0)
    sign_b = 1 if s_vs_c2["mean"] > 0 else (-1 if s_vs_c2["mean"] < 0 else 0)
    if a == "negative_significant" and b == "negative_significant":
        label = "REFERENCE_ROBUST_NEGATIVE"
    elif a == "inconclusive" and b == "inconclusive":
        label = "REFERENCE_INCONCLUSIVE"
    elif (a != "inconclusive") != (b != "inconclusive") or (sign_a * sign_b < 0):
        label = "C1_REFERENCE_DEPENDENT"
    else:
        label = "REFERENCE_INCONCLUSIVE"
    return {"label": label, "versus_C1": {"mean": s_vs_c1["mean"], "ci95_t": s_vs_c1["ci95_t"], "classification": a},
            "versus_C2": {"mean": s_vs_c2["mean"], "ci95_t": s_vs_c2["ci95_t"], "classification": b},
            "signs_same": bool(sign_a != 0 and sign_a == sign_b)}


def classify_pretraining_specific(s_j_g: Mapping[str, Any], *, seed_loo_sign_stable: bool,
                                  technical_invalid: bool = False) -> dict[str, Any]:
    if technical_invalid:
        return {"label": "TECHNICALLY_INVALID"}
    lo, hi = s_j_g["ci95_t"]
    supported = (
        s_j_g["mean"] < 0 and hi < 0 and s_j_g["p_two_sided_t"] < 0.05
        and s_j_g["negative_count"] >= 9 and seed_loo_sign_stable
        and s_j_g["leave_one_eval_out_sign_reversal_count"] == 0
    )
    opposite = (s_j_g["mean"] > 0 and lo > 0 and s_j_g["p_two_sided_t"] < 0.05
                and s_j_g["positive_count"] >= 9)
    label = "SUPPORTED_PRETRAINING_SPECIFIC_ALLOCATION_GAIN" if supported else (
        "CONTRADICTORY_OPPOSITE_DIRECTION" if opposite else "INCONCLUSIVE")
    return {
        "label": label,
        "criteria": {
            "negative_mean": bool(s_j_g["mean"] < 0),
            "ci95_upper_below_zero": bool(hi < 0),
            "p_two_sided_t_below_0.05": bool(s_j_g["p_two_sided_t"] < 0.05),
            "negative_participants_ge_9_of_13": bool(s_j_g["negative_count"] >= 9),
            "leave_one_seed_out_sign_stable": bool(seed_loo_sign_stable),
            "no_leave_one_eval_out_sign_reversal": bool(s_j_g["leave_one_eval_out_sign_reversal_count"] == 0),
        },
    }

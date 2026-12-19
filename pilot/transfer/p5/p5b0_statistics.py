"""Frozen P5-A statistical functions: exact sign-flip, participant bootstrap
and bounded internal-confirmation decision classification.

All participant-level inference treats the five evaluation participants as the
independent units.  Bootstrap resamples whole participant histories; it is
descriptive only and cannot rescue or replace the frozen decision rules.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction
from typing import Any, Callable, Sequence

import numpy as np


def _fraction_values(values: Sequence[float]) -> list[Fraction]:
    vals = [float(v) for v in values]
    if len(vals) != 5 or any(not math.isfinite(v) for v in vals):
        raise ValueError("P5-A exact sign-flip requires five finite participant values")
    return [Fraction(str(v)) for v in vals]


def exact_sign_flip(values: Sequence[float]) -> dict[str, Any]:
    """Enumerate all 2^5 = 32 participant sign patterns exactly.

    One-sided p = fraction of sign-flipped means <= observed mean (negative
    direction); two-sided p = fraction with |flipped mean| >= |observed mean|.
    """
    vals = _fraction_values(values)
    observed_sum = sum(vals, Fraction(0))
    total = 0
    one_count = 0
    two_count = 0
    for signs in itertools.product((-1, 1), repeat=len(vals)):
        flipped = sum((s * v for s, v in zip(signs, vals)), Fraction(0))
        total += 1
        if flipped <= observed_sum:
            one_count += 1
        if abs(flipped) >= abs(observed_sum):
            two_count += 1
    if total != 32:
        raise AssertionError("unexpected sign pattern count")
    return {
        "n_participants": len(vals),
        "pattern_count": total,
        "observed_mean": float(sum(vals, Fraction(0)) / len(vals)),
        "one_sided_count": int(one_count),
        "one_sided_p": float(one_count / total),
        "two_sided_count": int(two_count),
        "two_sided_p": float(two_count / total),
        "one_sided_min_attainable": 1.0 / total,
        "two_sided_min_attainable": 2.0 / total,
    }


def bootstrap_participant_statistic(
    participant_data: np.ndarray,
    *,
    statistic: Callable[[np.ndarray], np.ndarray | float] | None = None,
    n_resamples: int = 10000,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Cluster bootstrap: resample whole participant rows/histories with replacement.

    ``participant_data`` has shape (n_participants, ...) and is resampled only
    along axis 0.  Repeated draws/histories for a participant remain attached.
    The default statistic is the participant mean of 1-D data.
    """
    arr = np.asarray(participant_data, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[0] != 5 or not np.isfinite(arr).all():
        raise ValueError("bootstrap requires five finite participant-level records")
    if int(n_resamples) < 1:
        raise ValueError("n_resamples must be positive")
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, arr.shape[0], size=(int(n_resamples), arr.shape[0]), dtype=np.int64)
    if statistic is None:
        values = np.asarray(arr.reshape(arr.shape[0], -1).mean(axis=1), dtype=np.float64)
        stat_fn = lambda sample: np.mean(values[sample])
    else:
        def stat_fn(sample: np.ndarray) -> float:
            return float(statistic(arr[sample]))
    draws = np.asarray([stat_fn(row) for row in indices], dtype=np.float64)
    if not np.isfinite(draws).all():
        raise ValueError("non-finite bootstrap statistic")
    multisets = {tuple(sorted(int(x) for x in row)) for row in indices}
    multiset_counts = {ms: sum(1 for row in indices if tuple(sorted(int(x) for x in row)) == ms) for ms in multisets}
    return {
        "n_participants": 5,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "unique_resample_multisets_observed": int(len(multisets)),
        "theoretical_unique_multisets": int(math.comb(2 * 5 - 1, 5)),
        "max_multiset_multiplicity": int(max(multiset_counts.values())),
        "participant_level_clusters": True,
        "mean": float(np.mean(draws)),
        "sd": float(np.std(draws, ddof=1)),
        "percentile_2p5": float(np.percentile(draws, 2.5)),
        "percentile_97p5": float(np.percentile(draws, 97.5)),
        "min": float(np.min(draws)),
        "max": float(np.max(draws)),
        "resampling_unit": "participant clusters with replacement; all histories/scans/draws for a participant remain attached",
        "weighting": "uniform participant-cluster resampling; multiplicities retained in each resample",
        "descriptive_only": True,
    }


def participant_macro_scores(rows: Sequence[tuple[str, float]]) -> dict[str, float]:
    """Average scan-level scores within participant, then return sorted participants.

    Repeated scans are repeated measurements of one participant; every scan gets
    equal weight inside a participant and participants are not weighted by their
    scan count.
    """
    grouped: dict[str, list[float]] = {}
    for scan_id, value in rows:
        sid = str(scan_id)
        if "-scan" not in sid:
            raise ValueError("malformed scan identity in participant macro")
        person = sid.split("-scan", 1)[0]
        score = float(value)
        if not math.isfinite(score):
            raise ValueError("non-finite scan score in participant macro")
        grouped.setdefault(person, []).append(score)
    if not grouped:
        raise ValueError("empty scan score rows")
    return {person: float(np.mean(grouped[person])) for person in sorted(grouped)}


T_CRITICAL_95_DF4 = 2.7764451051977987


def summary_descriptives(values: Sequence[float]) -> dict[str, Any]:
    """Prespecified participant-level descriptive summary for n=5; CIs are
    explicitly non-confirmatory."""
    vals = [float(v) for v in values]
    if len(vals) != 5 or any(not math.isfinite(v) for v in vals):
        raise ValueError("descriptive summary requires five finite participant values")
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    se = float(sd / math.sqrt(5.0))
    loo = [float(np.mean([vals[j] for j in range(5) if j != i])) for i in range(5)]
    return {
        "n": 5,
        "mean": mean,
        "median": float(np.median(arr)),
        "sample_sd_df1": sd,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "range": float(arr.max() - arr.min()),
        "negative_count": int(np.sum(arr < 0.0)),
        "positive_count": int(np.sum(arr > 0.0)),
        "leave_one_participant_out_means": loo,
        "leave_one_participant_out_mean_range": float(max(loo) - min(loo)),
        "t_ci95_df4_nonconfirmatory": {
            "mean": mean,
            "sample_sd_df1": sd,
            "standard_error": se,
            "df": 4,
            "t_critical": T_CRITICAL_95_DF4,
            "lower": float(mean - T_CRITICAL_95_DF4 * se),
            "upper": float(mean + T_CRITICAL_95_DF4 * se),
            "assumption": "paired normal/independent-training-universe approximation only; non-confirmatory",
            "confirmatory": False,
        },
        "exact_two_sided_alpha_0_05_attainable": False,
    }


def secondary_scan_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    reference_mean: np.ndarray,
    reference_variance: np.ndarray,
    local_variance: np.ndarray | None = None,
) -> dict[str, float]:
    """Independent P5-A/T1-consistent scan metrics on support frames.

    Primary normalization uses the universe training-only common-reference
    variance; budget_local_nmse separately uses allocated-fit-segment training
    variance and never enters fitting or the primary decision.
    """
    pred = np.asarray(prediction, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    ref_mean = np.asarray(reference_mean, dtype=np.float64)
    ref_var = np.asarray(reference_variance, dtype=np.float64)
    if pred.ndim != 2 or y.ndim != 2 or pred.shape != y.shape or pred.shape[1] != 64:
        raise ValueError("prediction/target support shape invalid")
    if ref_mean.shape != (64,) or ref_var.shape != (64,) or not np.isfinite(ref_mean).all() or not np.isfinite(ref_var).all():
        raise ValueError("common reference mean/variance invalid")
    if np.any(ref_var <= 1e-12):
        raise ValueError("invalid common reference variance")
    if not (np.isfinite(pred).all() and np.isfinite(y).all()):
        raise ValueError("non-finite prediction/target values")
    if local_variance is not None:
        local_var = np.asarray(local_variance, dtype=np.float64)
        if local_var.shape != (64,) or not np.isfinite(local_var).all() or np.any(local_var <= 1e-12):
            raise ValueError("invalid budget-local reference variance")
    else:
        local_var = None
    residual = y - pred
    mse_roi = np.mean(residual * residual, axis=0)
    mse = float(np.mean(mse_roi))
    common_nmse = float(np.mean(mse_roi / ref_var))
    local_nmse = None if local_var is None else float(np.mean(mse_roi / local_var))
    y_mean = y.mean(axis=0)
    denom_eval = np.sum((y - y_mean) ** 2, axis=0)
    denom_train = np.sum((y - ref_mean) ** 2, axis=0)
    if np.any(denom_eval <= 1e-12) or np.any(denom_train <= 1e-12):
        raise ValueError("evaluation/training R2 denominator invalid")
    pred_centered = pred - pred.mean(axis=0)
    y_centered = y - y_mean
    corr_denom = np.sqrt(np.sum(pred_centered ** 2, axis=0) * denom_eval)
    corr = np.divide(
        np.sum(pred_centered * y_centered, axis=0),
        corr_denom,
        out=np.zeros_like(corr_denom),
        where=corr_denom > 1e-12,
    )
    out = {
        "mse": mse,
        "rmse": float(math.sqrt(mse)),
        "normalized_mse": common_nmse,
        "budget_local_nmse": local_nmse,
        "pearson_r": float(np.mean(corr)),
        "prediction_variance": float(np.var(pred, axis=0).mean()),
        "bias": float(np.mean(pred - y)),
        "r2_evaluation_mean": float(np.mean(1.0 - np.sum(residual ** 2, axis=0) / denom_eval)),
        "r2_training_mean": float(np.mean(1.0 - np.sum(residual ** 2, axis=0) / denom_train)),
        "target_variance": float(np.var(y, axis=0).mean()),
        "residual_variance": float(np.var(residual, axis=0).mean()),
    }
    if any(v is not None and not math.isfinite(v) for v in out.values()):
        raise ValueError("non-finite secondary metric")
    return out


def classify_internal_result(
    interaction: float,
    participant_interactions: Sequence[float],
    *,
    blocked: bool = False,
    technical_reason: str | None = None,
) -> dict[str, Any]:
    """Apply the frozen P5-A bounded internal-confirmation classification."""
    if blocked:
        return {
            "classification": "TECHNICAL_INVALID_OR_BLOCKED",
            "technical_reason": technical_reason,
            "confirmed": False,
        }
    if len(participant_interactions) != 5:
        raise ValueError("classification requires five participant interactions")
    vals = [float(v) for v in participant_interactions]
    if any(not math.isfinite(v) for v in vals) or not math.isfinite(float(interaction)):
        return {
            "classification": "TECHNICAL_INVALID_OR_BLOCKED",
            "technical_reason": "non-finite interaction value",
            "confirmed": False,
        }
    sign = exact_sign_flip(vals)
    negative_count = sum(1 for v in vals if v < 0.0)
    mean_values = float(np.mean(vals))
    if abs(mean_values - float(interaction)) > 1e-9 * max(1.0, abs(mean_values)):
        raise ValueError("participant interaction mean does not equal reported interaction")
    if float(interaction) < 0.0 and abs(float(interaction)) >= 0.01:
        if negative_count == 5 and sign["one_sided_count"] == 1 and abs(sign["one_sided_p"] - 0.03125) <= 1e-15:
            classification = "INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED"
        elif negative_count == 4:
            classification = "DIRECTIONAL_UNDERPOWERED_OR_DESCRIPTIVE"
        else:
            classification = "NON_REPLICATION_OR_FAILURE"
    else:
        classification = "NON_REPLICATION_OR_FAILURE"
    return {
        "classification": classification,
        "confirmed": classification == "INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED",
        "interaction": float(interaction),
        "negative_participant_count": int(negative_count),
        "participant_interactions": vals,
        "exact_sign_flip": sign,
        "descriptives": summary_descriptives(vals),
        "bootstrap_limitation": "n=5 nonparametric bootstrap has only 126 distinct multisets; descriptive only",
        "symmetry_null_caveat": "exact sign-flip assumes symmetric participant interaction distribution around zero; not guaranteed by design",
        "external_cohort_claim": False,
        "adequate_power_claim": False,
    }

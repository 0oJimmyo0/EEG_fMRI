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
        "bootstrap_limitation": "n=5 nonparametric bootstrap has only 126 distinct multisets; descriptive only",
        "external_cohort_claim": False,
        "adequate_power_claim": False,
    }

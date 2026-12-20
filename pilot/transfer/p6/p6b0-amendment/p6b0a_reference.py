#!/usr/bin/env python3
"""Public-safe reference utilities for the P6-B0-A approved versioned amendment.

Planning/synthetic checks only. No real feature extraction, target decoding,
scientific fitting/scoring, GPU, payload or checkpoint access occurs here.
These helpers implement the binding A1 decision rule, assumption-conditional
sign-flip/Holm diagnostics (never gates), and reproducible resource arithmetic
for the A3 ledger. They are reference/protocol utilities, not a production
P6-B1 execution driver.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
P6B0_DIR = HERE.parent / "p6b0"

SUPPORTED_LABEL = "DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"
NOT_SUPPORTED_LABEL = "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"
TECHNICAL_INVALID_LABEL = "TECHNICAL_INVALID_OR_BLOCKED"

ORDERED_DIMS = {"C1": 380, "C2": 1140, "F1": 800, "F2": 800, "M1": 1536, "M2": 256}
GLOBAL_DIMS = {"C1": 95, "C2": 285, "F1": 200, "F2": 200, "M1": 768}
BRIDGE_DIMS = {"C1": 520, "C2": 1924, "F1": 800, "F2": 800}
BUDGETS = (1440, 720, 360)
PRIMARY_BUDGETS = (1440, 720)
N_COUNTS = (3, 6, 9)
FRAMES = 501
SCANS = 15
FOLDS = 4
DRAWS = 12
ROIS = 64
FLOAT32_BYTES = 4
FLOAT64_BYTES = 8
META_BYTES = 12000
ALPHA_GRID_EXTENDED = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)


def sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real scalar")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def classify_representation(
    I_1440: float,
    I_720: float,
    participant_interactions_B1440: Sequence[float],
    outer_fold_means_B1440: Sequence[float],
    technical_invalidation: bool = False,
) -> dict[str, Any]:
    """Apply the binding A1 classification for one representation.

    Criteria (all required simultaneously for DISCOVERY_COHORT_SUPPORTED_EXPLORATORY):
      C1 I_r(1440) <= -0.01 (inclusive)
      C2 I_r(720) < 0 (strict)
      C3 >= 9/12 participant-level I_{p,r}(1440) strictly negative
      C4 all 4 B1440 outer-fold mean interactions strictly negative
      C5 no technical invalidation affecting representation r
    Full-precision float comparisons; no rounding tolerance. No p-value or
    multiplicity gate enters this function.
    """
    if technical_invalidation:
        return {
            "label": TECHNICAL_INVALID_LABEL,
            "supported": False,
            "criteria": {
                "c1_I_B1440_le_minus_0.01": False,
                "c2_I_B720_lt_0": False,
                "c3_negative_participants_B1440_ge_9_of_12": False,
                "c4_all_four_outer_fold_mean_B1440_negative": False,
                "c5_no_technical_invalidation": False,
            },
            "negative_participant_count_B1440": None,
            "I_1440": None,
            "I_720": None,
            "technical_invalidation": True,
        }
    i1440 = _finite_float(I_1440, "I_1440")
    i720 = _finite_float(I_720, "I_720")
    parts = list(participant_interactions_B1440)
    folds = list(outer_fold_means_B1440)
    if len(parts) != 12:
        raise ValueError("participant_interactions_B1440 must have length 12")
    if len(folds) != 4:
        raise ValueError("outer_fold_means_B1440 must have length 4")
    pvals = [_finite_float(x, f"participant_interactions_B1440[{i}]") for i, x in enumerate(parts)]
    fvals = [_finite_float(x, f"outer_fold_means_B1440[{i}]") for i, x in enumerate(folds)]
    neg_count = int(sum(x < 0.0 for x in pvals))
    criteria = {
        "c1_I_B1440_le_minus_0.01": bool(i1440 <= -0.01),
        "c2_I_B720_lt_0": bool(i720 < 0.0),
        "c3_negative_participants_B1440_ge_9_of_12": bool(neg_count >= 9),
        "c4_all_four_outer_fold_mean_B1440_negative": bool(all(x < 0.0 for x in fvals)),
        "c5_no_technical_invalidation": True,
    }
    supported = all(criteria.values())
    return {
        "label": SUPPORTED_LABEL if supported else NOT_SUPPORTED_LABEL,
        "supported": bool(supported),
        "criteria": criteria,
        "negative_participant_count_B1440": neg_count,
        "I_1440": i1440,
        "I_720": i720,
        "technical_invalidation": False,
    }


def fold_means_from_participant_matrix(
    participant_interactions: Sequence[float], fold_assignment: Sequence[int]
) -> list[float]:
    """Compute equal-participant outer-fold means from 12 participant values."""
    if len(participant_interactions) != 12 or len(fold_assignment) != 12:
        raise ValueError("expected 12 participant values and 12 fold assignments")
    groups: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
    for value, fold in zip(participant_interactions, fold_assignment):
        if fold not in groups:
            raise ValueError("fold assignments must be 0..3")
        groups[fold].append(_finite_float(value, "participant interaction"))
    if any(len(groups[u]) != 3 for u in range(4)):
        raise ValueError("each outer fold must hold exactly 3 participants")
    return [float(sum(groups[u]) / 3.0) for u in range(4)]


def exact_signflip_holm_diagnostic(
    interactions_by_contrast: Mapping[str, Sequence[float]], alpha: float = 0.05
) -> dict[str, Any]:
    """Assumption-conditional exploratory sign-flip/Holm diagnostics.

    Never a significance or FWER gate. Full 2^12 sign enumeration is arithmetically
    exact only conditional on an assumed joint sign-invariant null; the returned
    values are explicitly labeled exploratory diagnostics.
    """
    names = sorted(interactions_by_contrast)
    if len(names) != 10:
        raise ValueError("expected all 10 primary contrasts")
    signs = np.array([[1.0 if (mask >> j) & 1 else -1.0 for j in range(12)] for mask in range(4096)], dtype=float)
    rows = []
    raw = []
    for name in names:
        vals = np.asarray(interactions_by_contrast[name], dtype=float)
        if vals.shape != (12,) or not np.all(np.isfinite(vals)):
            raise ValueError(f"contrast {name} must have 12 finite interactions")
        obs = float(vals.mean())
        flipped = signs @ vals / 12.0
        tol = 1e-12 * max(1.0, abs(obs))
        cle = int(np.sum(flipped <= obs + tol))
        cge = int(np.sum(np.abs(flipped) >= abs(obs) - tol))
        p1 = cle / 4096.0
        p2 = cge / 4096.0
        raw.append((name, obs, p1, p2, cle, cge))
    # Holm step-down on one-sided diagnostic values only, reported descriptively.
    m = len(raw)
    order = sorted(range(m), key=lambda i: (raw[i][2], raw[i][0]))
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * raw[idx][2])
        running = max(running, val)
        adj[idx] = running
    for i, (name, obs, p1, p2, cle, cge) in enumerate(raw):
        rows.append({
            "contrast_id": name,
            "observed_mean": obs,
            "one_sided_signflip_p_arithmetic": p1,
            "two_sided_signflip_p_arithmetic": p2,
            "one_sided_extreme_count_of_4096": cle,
            "two_sided_extreme_count_of_4096": cge,
            "holm_stepdown_value_arithmetic": adj[i],
        })
    return {
        "role": "assumption-conditional exploratory diagnostics only",
        "not_a_significance_or_fwer_gate": True,
        "used_for_supported_classification": False,
        "used_for_progression": False,
        "confirmatory_or_fwer_claim_permitted": False,
        "nominal_alpha_reported_only_for_diagnostic_ordering": float(alpha),
        "n_sign_assignments": 4096,
        "dependence_caveat": (
            "12 participant interactions share four outer models/folds and overlapping "
            "9-participant training universes; enumeration is arithmetically exact only "
            "under an assumed sign-invariant null and does not establish FWER control"
        ),
        "rows": rows,
    }


def artifact_bytes_refined(d: int, B: int, pca_k: int | None = None) -> int:
    if pca_k is None:
        elems = 2 * d + d * 64 + 64 + min(B, d)
    else:
        elems = 2 * d + d * pca_k + pca_k * 64 + 64 + min(B, pca_k)
    return int(elems * FLOAT64_BYTES + META_BYTES)


def recompute_resource_ledger() -> dict[str, Any]:
    """Independently structured resource arithmetic matching the A3 ledger."""
    alloc = FOLDS * DRAWS * len(BUDGETS) * len(N_COUNTS)
    prim = alloc * 6
    glob = alloc * 5
    pca = alloc * 6 * 2
    base_outer = prim * 3 + glob * 2 + pca
    base_inner = prim * 3 + glob * 3 + pca * 3
    base_solves = prim * 40 + glob * 40 + pca * 40 + prim + prim + glob
    bridge_cells = alloc * 4
    bridge_outer = bridge_cells * 2
    bridge_inner = bridge_cells * 3
    bridge_solves = bridge_cells * 40 + bridge_cells
    cache19 = (sum(ORDERED_DIMS.values()) + sum(GLOBAL_DIMS.values())) * FRAMES * FLOAT32_BYTES * SCANS
    cache26 = sum(BRIDGE_DIMS.values()) * FRAMES * FLOAT32_BYTES * SCANS
    cache = cache19 + cache26
    pred_cond = SCANS * FRAMES * ROIS * FLOAT32_BYTES
    conds_base = 6 * 3 * 3 * 12 * 3 + 5 * 3 * 3 * 12 * 2 + 2 * 6 * 3 * 3 * 12
    conds_bridge = 4 * 3 * 3 * 12 * 2
    base_pred = conds_base * pred_cond
    bridge_pred = conds_bridge * pred_cond
    cpb = FOLDS * DRAWS * len(N_COUNTS)
    base_primary = sum(artifact_bytes_refined(d, B) for B in BUDGETS for d in ORDERED_DIMS.values()) * cpb * 3
    base_global = sum(artifact_bytes_refined(d, B) for B in BUDGETS for d in GLOBAL_DIMS.values()) * cpb * 2
    base_pca = sum(artifact_bytes_refined(d, B, K) for B in BUDGETS for d in ORDERED_DIMS.values() for K in (64, 128)) * cpb
    base_fit = base_primary + base_global + base_pca
    bridge_fit = sum(artifact_bytes_refined(d, B) for B in BUDGETS for d in BRIDGE_DIMS.values()) * cpb * 2
    base_raw = cache + base_pred + base_fit
    bridge_raw_extra = bridge_fit + bridge_pred
    raw_total = base_raw + bridge_raw_extra
    p6b0_base_fit = 8167875840
    p6b0_bridge_fit_est = 1597556736
    p6b0_raw = 20054369376
    # P6-C
    p6c_fit = 1920 * (artifact_bytes_refined(800, 1440) + artifact_bytes_refined(800, 720))
    p6c_cache = 1000 * FRAMES * FLOAT32_BYTES * SCANS * 10
    p6c_pred = 960 * pred_cond
    p6c_plan_fit = 1737216000
    p6c_plan_raw = p6c_cache + p6c_pred + p6c_plan_fit
    p6c_raw = p6c_cache + p6c_pred + p6c_fit
    # P6-D retained after calibration removal
    trans_fit = sum(artifact_bytes_refined(d, B) for B in PRIMARY_BUDGETS for d in ORDERED_DIMS.values()) * 96
    trans_pred = 288 * pred_cond
    ubm_cache = 1536 * FRAMES * FLOAT32_BYTES * SCANS
    ubm_pred = 48 * pred_cond
    ubm_fit = 96 * (artifact_bytes_refined(1536, 1440) + artifact_bytes_refined(1536, 720))
    p6d_raw = trans_pred + trans_fit + ubm_cache + ubm_pred + ubm_fit
    trans_fit_p6b0 = 1152 * 462256
    ubm_fit_p6b0 = 192 * (1536 * 64 * 8 + 2 * 1536 * 8 + 30000)
    p6d_raw_p6b0style = trans_pred + trans_fit_p6b0 + ubm_cache + ubm_pred + ubm_fit_p6b0
    removed = 18862080 + 554065920 + 532518912
    return {
        "matrix": {
            "base_outer": base_outer, "base_inner": base_inner, "base_solves": base_solves,
            "bridge_cells": bridge_cells, "bridge_outer": bridge_outer, "bridge_inner": bridge_inner, "bridge_solves": bridge_solves,
            "bridge_inclusive_outer": base_outer + bridge_outer,
            "bridge_inclusive_inner": base_inner + bridge_inner,
            "bridge_inclusive_solves": base_solves + bridge_solves,
        },
        "storage": {
            "cache19": cache19, "cache26": cache26, "cache_total": cache,
            "pred_per_condition": pred_cond, "base_conditions": conds_base, "bridge_conditions": conds_bridge,
            "base_pred": base_pred, "bridge_pred": bridge_pred,
            "base_fit_components": {"primary_ordered": base_primary, "global_native": base_global, "pca_controls": base_pca},
            "base_fit": base_fit, "bridge_fit": bridge_fit,
            "base_raw": base_raw, "bridge_extra": bridge_raw_extra, "bridge_inclusive_raw": raw_total,
            "p6b0_stated_base_fit": p6b0_base_fit,
            "p6b0_stated_bridge_fit_estimate": p6b0_bridge_fit_est,
            "p6b0_stated_raw": p6b0_raw,
            "bridge_fit_underestimate": p6b0_bridge_fit_est - bridge_fit,
            "bridge_fit_correction_magnitude": bridge_fit - p6b0_bridge_fit_est,
            "base_fit_refinement_vs_stated": base_fit - p6b0_base_fit,
            "net_discrepancy_vs_p6b0_stated": raw_total - p6b0_raw,
            "headroom_under_40gb": 40000000000 - raw_total,
            "p6c_fit_plan": p6c_plan_fit,
            "p6c_table_label_literal_3840x462256": 3840 * 462256,
            "p6c_table_label_discrepancy": 3840 * 462256 - p6c_plan_fit,
            "p6c_fit_refined": p6c_fit,
            "p6c_raw_plan": p6c_plan_raw,
            "p6c_raw_refined": p6c_raw,
            "p6d_transductive_fit": trans_fit,
            "p6d_transductive_pred": trans_pred,
            "p6d_ubm_cache": ubm_cache,
            "p6d_ubm_pred": ubm_pred,
            "p6d_ubm_fit": ubm_fit,
            "p6d_raw_refined": p6d_raw,
            "p6d_raw_p6b0style_retained": p6d_raw_p6b0style,
            "p6d_removed_calibration_bytes": removed,
            "p6d_removed_matches_original_minus_retained": removed == (2492021760 - p6d_raw_p6b0style),
            "p6d_headroom_under_10gb": 10000000000 - p6d_raw,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="P6-B0-A reference utility (synthetic/protocol only)")
    ap.add_argument("--print-resources", action="store_true")
    args = ap.parse_args()
    if args.print_resources:
        print(json.dumps(recompute_resource_ledger(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

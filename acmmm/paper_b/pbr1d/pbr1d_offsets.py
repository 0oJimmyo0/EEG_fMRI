#!/usr/bin/env python3
"""PB-R1D stable scalar background-logit offset helpers and invariance checks."""
from __future__ import annotations

import math

import pbr1d_common as C

import numpy as np


def apply_background_offset(logits, delta):
    return C.PM.adjust_background_logit(logits, delta)


def solve_background_offset(anchor_logits, target_q):
    return C.PM.solve_background_logit_delta(anchor_logits, target_q)


def _restricted_probs_from_foreground_logits(fg_logits):
    z = np.asarray(fg_logits, dtype=np.float64)
    mx = np.max(z, axis=1, keepdims=True)
    ex = np.exp(z - mx)
    return ex / np.sum(ex, axis=1, keepdims=True)


def foreground_invariance_check(base_logits, adjusted_logits):
    base = np.asarray(base_logits, dtype=np.float64)
    adj = np.asarray(adjusted_logits, dtype=np.float64)
    fg_b = base[:, 1:]
    fg_a = adj[:, 1:]
    fg_exact = bool(np.array_equal(fg_b, fg_a))
    # Explicit all foreground pairwise differences check.
    pair_b = fg_b[:, None, :] - fg_b[:, :, None]
    pair_a = fg_a[:, None, :] - fg_a[:, :, None]
    pair_exact = bool(np.array_equal(pair_b, pair_a))
    arg_b = np.argmax(fg_b, axis=1)
    arg_a = np.argmax(fg_a, axis=1)
    argmax_exact = bool(np.array_equal(arg_b, arg_a))
    pb = _restricted_probs_from_foreground_logits(fg_b)
    pa = _restricted_probs_from_foreground_logits(fg_a)
    restricted_prob_exact = bool(np.array_equal(pb, pa))
    checks = {
        "foreground_logits_exact": fg_exact,
        "foreground_pairwise_differences_exact": pair_exact,
        "foreground_only_argmax_exact": argmax_exact,
        "restricted_foreground_probabilities_exact": restricted_prob_exact,
    }
    details = {
        "foreground_max_abs_diff": float(np.max(np.abs(fg_a - fg_b))) if fg_a.size else 0.0,
        "foreground_pairwise_max_abs_diff": float(np.max(np.abs(pair_a - pair_b))) if pair_a.size else 0.0,
        "foreground_only_argmax_disagreements": int(np.sum(arg_a != arg_b)),
        "restricted_prob_max_abs_diff": float(np.max(np.abs(pa - pb))) if pa.size else 0.0,
        "n_rows": int(base.shape[0]),
    }
    return {"passed": bool(all(checks.values())), "checks": checks, "details": details}


def self_test_offsets(seed=20261231):
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    z = rng.normal(0.0, 2.0, size=(53, C.NUM_CLASSES))
    z_ref = rng.normal(0.4, 1.6, size=(47, C.NUM_CLASSES))
    q_self = C.PM.reference_mean_background_prob(z)
    sol_self = solve_background_offset(z, q_self)
    q_target = C.PM.reference_mean_background_prob(z_ref)
    sol = solve_background_offset(z, q_target)
    z_off = apply_background_offset(z, sol["delta"])
    inv = foreground_invariance_check(z, z_off)
    z_off_zero = apply_background_offset(z, 0.0)
    noop_logits_exact = bool(np.array_equal(z, z_off_zero))
    noop_probs_exact = bool(np.array_equal(C.B.softmax_np(z), C.B.softmax_np(z_off_zero)))
    checks = {
        "identity_self_match_delta_zero": bool(abs(sol_self["delta"]) <= 1e-12),
        "identity_self_match_residual_le_1e-10": bool(sol_self["residual_abs"] <= C.PROB_RESIDUAL_MAX),
        "target_offset_residual_le_1e-10": bool(sol["residual_abs"] <= C.PROB_RESIDUAL_MAX),
        "noop_zero_offset_logits_exact": noop_logits_exact,
        "noop_zero_offset_probs_exact": noop_probs_exact,
        "offset_foreground_invariance": bool(inv["passed"]),
    }
    details = {
        "identity_delta": float(sol_self["delta"]),
        "identity_residual": float(sol_self["residual_abs"]),
        "target_delta": float(sol["delta"]),
        "target_residual": float(sol["residual_abs"]),
        "foreground_invariance": inv["details"],
    }
    return {"passed": bool(all(checks.values())), "checks": checks, "details": details}

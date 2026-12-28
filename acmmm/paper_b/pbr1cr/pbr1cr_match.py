#!/usr/bin/env python3
"""PB-R1C-R production probability-matching intervention.

For teacher logits z on selected anchor videos, adjust only class-0 logit by
a scalar delta so that mean softmax(z + delta*e0)[:, 0] equals a target mean
background probability.  All foreground logits are preserved exactly.
No labels are used.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

import pbr1cr_common as C


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _foreground_logsumexp(z):
    fg = np.asarray(z, dtype=np.float64)[:, 1:]
    m = np.max(fg, axis=1)
    return m + np.log(np.sum(np.exp(fg - m[:, None]), axis=1))


def background_logit_advantage(z):
    """a_i = z_i,0 - logsumexp_k>=1 z_i,k; mean(sigmoid(a_i+delta)) is mean BG prob."""
    z = np.asarray(z, dtype=np.float64)
    return z[:, 0] - _foreground_logsumexp(z)


def mean_background_prob(z, delta):
    a = background_logit_advantage(z)
    return float(np.mean(_sigmoid(a + float(delta))))


def mean_background_prob_derivative(z, delta):
    a = background_logit_advantage(z)
    p = _sigmoid(a + float(delta))
    return float(np.mean(p * (1.0 - p)))


def reference_mean_background_prob(z):
    """q = mean(softmax(z)[:, 0]) using stable row-wise softmax."""
    z = np.asarray(z, dtype=np.float64)
    return float(np.mean(C.B.softmax_np(z)[:, 0]))


def adjust_background_logit(z, delta):
    za = np.array(z, dtype=np.float64, copy=True)
    za[:, 0] += float(delta)
    return za


def solve_background_logit_delta(z, target_q):
    """Stable bracketed root find for mean(sigmoid(a_i + delta)) = target_q."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != C.NUM_CLASSES:
        raise ValueError("logit shape mismatch")
    if z.shape[0] == 0 or not np.all(np.isfinite(z)):
        raise ValueError("non-finite or empty logits")
    q = float(target_q)
    if not math.isfinite(q) or not (0.0 < q < 1.0):
        raise ValueError(f"target background probability out of (0,1): {q}")
    a = background_logit_advantage(z)

    def f(delta):
        return float(np.mean(_sigmoid(a + float(delta)))) - q

    f0 = f(0.0)
    if abs(f0) <= 1e-15:
        delta = 0.0
        lo = hi = 0.0
        f_lo = f_hi = f0
        method = "identity_f0_tolerance"
        n_eval = 1
    else:
        if f0 < 0.0:
            lo = 0.0
            f_lo = f0
            hi = 1.0
            f_hi = f(hi)
            k = 0
            while f_hi < 0.0 and k < 80:
                hi *= 2.0
                f_hi = f(hi)
                k += 1
            if f_hi < 0.0:
                raise RuntimeError("failed to bracket root above")
        else:
            hi = 0.0
            f_hi = f0
            lo = -1.0
            f_lo = f(lo)
            k = 0
            while f_lo > 0.0 and k < 80:
                lo *= 2.0
                f_lo = f(lo)
                k += 1
            if f_lo > 0.0:
                raise RuntimeError("failed to bracket root below")
        delta = float(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200))
        method = "brentq_bracketed"
        n_eval = 2 + k
        if abs(f(delta)) > 1e-12:
            # Deterministic bisection safeguard if Brent residual is not tight.
            a_lo, a_hi = float(lo), float(hi)
            best_d = delta
            best_r = abs(f(delta))
            for _ in range(120):
                mid = 0.5 * (a_lo + a_hi)
                fm = f(mid)
                if abs(fm) < best_r:
                    best_d, best_r = mid, abs(fm)
                if fm < 0.0:
                    a_lo = mid
                else:
                    a_hi = mid
                if a_hi - a_lo <= 1e-14 or best_r <= 1e-13:
                    break
            delta = float(best_d)
            method = "brentq_plus_bisection_refine"
    residual = abs(mean_background_prob(z, delta) - q)
    if residual > C.PROB_RESIDUAL_MAX:
        raise RuntimeError(f"probability matching residual {residual:.3e} exceeds {C.PROB_RESIDUAL_MAX:.1e}")
    return {
        "delta": float(delta),
        "target_q": q,
        "source_mean_bg_prob_before": float(mean_background_prob(z, 0.0)),
        "adjusted_mean_bg_prob": float(mean_background_prob(z, delta)),
        "residual_abs": float(residual),
        "bracket_lo": float(lo),
        "bracket_hi": float(hi),
        "bracket_f_lo": float(f_lo),
        "bracket_f_hi": float(f_hi),
        "iterations": int(n_eval),
        "method": method,
        "derivative_at_root": float(mean_background_prob_derivative(z, delta)),
        "n_rows": int(z.shape[0]),
    }


def self_test_matching(seed=20261230):
    """Deterministic matching tests: residual, identity, offset invariance, monotonicity."""
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    z = rng.normal(0.0, 2.0, size=(41, C.NUM_CLASSES))
    z_ref = rng.normal(0.3, 1.5, size=(37, C.NUM_CLASSES))
    # Identity/self-match.
    q_self = reference_mean_background_prob(z)
    sol_self = solve_background_logit_delta(z, q_self)
    # Offset invariance: arbitrary per-row common offset to all 19 classes.
    offsets = np.sin(np.arange(z.shape[0], dtype=np.float64) * 0.37) * 11.0 + \
        np.cos(np.arange(z.shape[0], dtype=np.float64) * 1.13) * 4.0
    z_shift = z + offsets[:, None]
    q_ref = reference_mean_background_prob(z_ref)
    sol_a = solve_background_logit_delta(z, q_ref)
    sol_b = solve_background_logit_delta(z_shift, q_ref)
    prob_a = C.B.softmax_np(adjust_background_logit(z, sol_a["delta"]))
    prob_b = C.B.softmax_np(adjust_background_logit(z_shift, sol_b["delta"]))
    # Foreground preservation.
    z_adj = adjust_background_logit(z, sol_a["delta"])
    fg_before = z[:, 1:]
    fg_after = z_adj[:, 1:]
    fg_pair_a = fg_before[:, None, :] - fg_before[:, :, None]
    fg_pair_b = fg_after[:, None, :] - fg_after[:, :, None]
    # Monotonicity over a deterministic grid and at the root.
    grid = np.linspace(-6.0, 6.0, 17)
    vals = np.array([mean_background_prob(z, d) for d in grid], dtype=np.float64)
    derivs = np.array([mean_background_prob_derivative(z, d) for d in grid], dtype=np.float64)
    checks = {
        "probability_residual_le_1e-10": bool(
            sol_self["residual_abs"] <= C.PROB_RESIDUAL_MAX and
            sol_a["residual_abs"] <= C.PROB_RESIDUAL_MAX and
            sol_b["residual_abs"] <= C.PROB_RESIDUAL_MAX),
        "identity_self_match": bool(abs(sol_self["delta"]) <= 1e-12),
        "common_logit_offset_invariance": bool(
            abs(sol_a["delta"] - sol_b["delta"]) <= 1e-10 and
            float(np.max(np.abs(prob_a - prob_b))) <= 1e-10),
        "foreground_logits_and_differences_preserved": bool(
            np.array_equal(fg_before, fg_after) and
            np.array_equal(fg_pair_a, fg_pair_b)),
        "monotonicity_strict_grid_and_positive_derivative": bool(
            np.all(np.diff(vals) > 0.0) and np.all(derivs > 0.0) and
            sol_a["derivative_at_root"] > 0.0 and sol_b["derivative_at_root"] > 0.0),
    }
    details = {
        "identity_delta": float(sol_self["delta"]),
        "identity_residual": float(sol_self["residual_abs"]),
        "offset_delta_diff": float(abs(sol_a["delta"] - sol_b["delta"])),
        "offset_adjusted_prob_max_abs_diff": float(np.max(np.abs(prob_a - prob_b))),
        "target_residual_a": float(sol_a["residual_abs"]),
        "target_residual_b": float(sol_b["residual_abs"]),
        "monotonicity_min_step": float(np.min(np.diff(vals))),
        "monotonicity_min_derivative": float(np.min(derivs)),
        "foreground_max_abs_diff": float(np.max(np.abs(fg_after - fg_before))),
        "foreground_pair_diff_max_abs": float(np.max(np.abs(fg_pair_b - fg_pair_a))),
    }
    return {"passed": bool(all(checks.values())), "checks": checks, "details": details}

#!/usr/bin/env python3
"""PB-R1E full-class additive student offset solver and self-tests.

Solves the unregularized convex moment-matching problem
    min_{d: d[18]=0} mean_i CE(q_i, softmax(z_original_i + d))
with damped Newton iterations on the 18 free offsets. No target labels
and no evaluation observations are used by the caller.
"""
from __future__ import annotations

import math

import pbr1e_common as C

import numpy as np


def softmax_rows(Z):
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim != 2 or Z.shape[1] != C.NUM_CLASSES:
        raise ValueError("expected (n,19) logits")
    mx = np.max(Z, axis=1, keepdims=True)
    ex = np.exp(Z - mx)
    return ex / np.sum(ex, axis=1, keepdims=True)


def logsumexp_rows(Z):
    Z = np.asarray(Z, dtype=np.float64)
    mx = np.max(Z, axis=1, keepdims=True)
    return (mx[:, 0] + np.log(np.sum(np.exp(Z - mx), axis=1)))


def apply_full_class_offsets(logits, offsets):
    d = np.asarray(offsets, dtype=np.float64)
    if d.shape != (C.NUM_CLASSES,):
        raise ValueError("offset vector must have length 19")
    return np.asarray(logits, dtype=np.float64) + d[None, :]


def objective_value(Z, Q, offsets):
    Z = np.asarray(Z, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    d = np.asarray(offsets, dtype=np.float64)
    Za = Z + d[None, :]
    lse = logsumexp_rows(Za)
    return float(np.mean(lse - np.sum(Q * Za, axis=1)))


def _state(Z, Q, d_free):
    d = np.zeros(C.NUM_CLASSES, dtype=np.float64)
    d[:C.NUM_CLASSES - 1] = d_free
    p = softmax_rows(Z + d[None, :])
    resid = np.mean(p - Q, axis=0)
    obj = objective_value(Z, Q, d)
    return d, p, resid, obj


def solve_full_class_offsets(Z, Q, max_iter=C.F_MAX_ITER,
                             target_residual=C.F_SOLVER_TARGET,
                             accept_residual=C.PROB_RESIDUAL_MAX):
    """Deterministic damped-Newton full-class offset solver.

    Returns a diagnostic record. Acceptance requires all 19 mean
    probability residuals <= accept_residual; boundary target means
    <= F_Q_FLOOR are declared numerically infeasible without attempting
    unbounded offsets.
    """
    Z = np.asarray(Z, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    if Z.ndim != 2 or Z.shape[1] != C.NUM_CLASSES or not np.all(np.isfinite(Z)):
        raise ValueError("bad anchor logits")
    if Q.shape != Z.shape or not np.all(np.isfinite(Q)) or np.any(Q < 0.0):
        raise ValueError("bad target probabilities")
    row_sum_err = float(np.max(np.abs(np.sum(Q, axis=1) - 1.0)))
    if row_sum_err > 1e-8:
        raise ValueError("target rows do not sum to one")
    if Z.shape[0] == 0:
        raise ValueError("empty anchor rows")

    n = int(Z.shape[0])
    qbar = np.mean(Q, axis=0)
    base_p = softmax_rows(Z)
    base_bar = np.mean(base_p, axis=0)
    d_free = np.zeros(C.NUM_CLASSES - 1, dtype=np.float64)
    d, p, resid, obj = _state(Z, Q, d_free)
    iterations = 0
    line_search_steps = 0
    stop_reason = "target_reached"
    if np.any(qbar <= C.F_Q_FLOOR):
        stop_reason = "declared_infeasible_boundary"
    else:
        for it in range(1, int(max_iter) + 1):
            maxres = float(np.max(np.abs(resid)))
            if maxres <= target_residual:
                stop_reason = "target_reached"
                break
            iterations = it
            g = resid[:C.NUM_CLASSES - 1].copy()
            pfree = p[:, :C.NUM_CLASSES - 1]
            H = np.diag(np.mean(pfree, axis=0)) - (pfree.T @ pfree) / float(n)
            try:
                step = np.linalg.solve(H, -g)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H, -g, rcond=None)[0]
            step = np.asarray(step, dtype=np.float64)
            slope = float(np.dot(g, step))
            if not np.all(np.isfinite(step)) or slope >= 0.0:
                step = -g
                slope = -float(np.dot(g, g))
            alpha = 1.0
            accepted_step = False
            for _ls in range(60):
                cand_free = d_free + alpha * step
                cand_d, cand_p, cand_resid, cand_obj = _state(Z, Q, cand_free)
                if np.isfinite(cand_obj) and cand_obj <= obj + 1e-4 * alpha * slope + 1e-15:
                    d_free, d, p, resid, obj = cand_free, cand_d, cand_p, cand_resid, cand_obj
                    accepted_step = True
                    break
                alpha *= 0.5
                line_search_steps += 1
            if not accepted_step:
                stop_reason = "line_search_failure"
                break
        else:
            stop_reason = "max_iter"
        if stop_reason != "declared_infeasible_boundary":
            maxres = float(np.max(np.abs(resid)))
            if maxres <= target_residual:
                stop_reason = "target_reached"
            elif maxres <= accept_residual and stop_reason not in ("line_search_failure",):
                stop_reason = "accepted_above_target"
            elif stop_reason == "target_reached":
                stop_reason = "accepted_above_target"
    maxres = float(np.max(np.abs(resid)))
    accepted = bool(stop_reason in ("target_reached", "accepted_above_target") and maxres <= accept_residual)
    if not accepted and stop_reason not in ("declared_infeasible_boundary", "line_search_failure"):
        stop_reason = "failed_residual"
    adjusted_bar = np.mean(p, axis=0)
    return {
        "method": "damped_newton_full_class_offsets_gauge_last_zero",
        "offset_vector": [float(x) for x in d],
        "free_offsets": [float(x) for x in d_free],
        "gauge_class": C.NUM_CLASSES - 1,
        "gauge_value": float(d[C.NUM_CLASSES - 1]),
        "n_anchor_rows": n,
        "target_mean_prob": [float(x) for x in qbar],
        "base_mean_prob": [float(x) for x in base_bar],
        "adjusted_mean_prob": [float(x) for x in adjusted_bar],
        "residual_vector": [float(x) for x in resid],
        "max_abs_residual": maxres,
        "target_residual": float(target_residual),
        "accept_residual": float(accept_residual),
        "accepted": accepted,
        "status": stop_reason,
        "iterations": int(iterations),
        "line_search_steps": int(line_search_steps),
        "objective_before": float(objective_value(Z, Q, np.zeros(C.NUM_CLASSES))),
        "objective_after": float(obj),
        "row_sum_max_abs_error": row_sum_err,
        "finite_solution_precheck": bool(np.all(qbar > C.F_Q_FLOOR)),
    }


def self_test_full_class_offsets(seed=20261231):
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    n = 67
    Z = rng.normal(0.0, 1.7, size=(n, C.NUM_CLASSES))
    d_true = rng.normal(0.0, 0.8, size=C.NUM_CLASSES)
    d_true[C.NUM_CLASSES - 1] = 0.0
    Q = softmax_rows(Z + d_true[None, :])
    sol = solve_full_class_offsets(Z, Q)
    d_hat = np.asarray(sol["offset_vector"], dtype=np.float64)
    d_diff = float(np.max(np.abs(d_hat - d_true)))
    noop = solve_full_class_offsets(Z, softmax_rows(Z))
    d_noop = np.asarray(noop["offset_vector"], dtype=np.float64)
    Za = apply_full_class_offsets(Z, d_hat)
    dapplied_exact = bool(np.array_equal(Za, Z + d_hat[None, :])) and bool(
        float(np.max(np.abs((Za - Z) - d_hat[None, :]))) <= 1e-14)
    # A full-class offset can change foreground ordering; this check records
    # that no foreground-invariance assumption is embedded in the solver.
    fg0 = np.argmax(Z[:, 1:], axis=1)
    fg1 = np.argmax(Za[:, 1:], axis=1)
    fg_changed = int(np.sum(fg0 != fg1)) > 0
    checks = {
        "synthetic_solution_accepted": bool(sol["accepted"]),
        "synthetic_residual_within_accept": bool(sol["max_abs_residual"] <= C.PROB_RESIDUAL_MAX),
        "synthetic_offset_recovered": bool(d_diff <= 1e-8),
        "synthetic_gauge_last_zero": bool(d_hat[C.NUM_CLASSES - 1] == 0.0),
        "noop_identity_accepted": bool(noop["accepted"]),
        "noop_zero_offset": bool(float(np.max(np.abs(d_noop))) <= 1e-12),
        "noop_residual_within_accept": bool(noop["max_abs_residual"] <= C.PROB_RESIDUAL_MAX),
        "offset_application_exact": dapplied_exact,
        "objective_not_increased": bool(sol["objective_after"] <= sol["objective_before"] + 1e-14),
        "foreground_ordering_may_change_without_assumption": bool(fg_changed),
    }
    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "details": {
            "synthetic_max_abs_residual": sol["max_abs_residual"],
            "synthetic_offset_max_abs_diff": d_diff,
            "synthetic_iterations": sol["iterations"],
            "noop_max_abs_residual": noop["max_abs_residual"],
            "noop_offset_max_abs": float(np.max(np.abs(d_noop))),
            "foreground_argmax_changed_count": int(np.sum(fg0 != fg1)),
        },
    }

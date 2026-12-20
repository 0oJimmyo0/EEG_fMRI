"""A1-E1C C3: bounded official discrete PID ECOS/CLARABEL evaluation.

Runs in the isolated pid_cvxpy environment. Calls pinned official
pliang279/PID source functions for components and solves the exact official
mutual-information-minimization problem with explicit ECOS/CLARABEL paths.
SCS is never invoked. Evaluates frozen synthetic controls, construction-level
empirical distributions from C2, and source_train-discretized representation
PID on the predeclared small resolution grid. Natural-log nats with explicit
bits conversions; negative components are preserved.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any

import cvxpy as cp
import numpy as np
import scipy

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a1e1c_common as common  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
PID_REF_DEFAULT = common.PID_REF_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
LN2 = float(np.log(2.0))
FIXTURES = {
    "OR": [[0.0, 1.0], [1.0, 1.0]],
    "AND": [[0.0, 0.0], [0.0, 1.0]],
    "XOR": [[0.0, 1.0], [1.0, 0.0]],
    "NOISY_XOR_0P1": [[0.1, 0.9], [0.9, 0.1]],
    "ADDITIVE_LOGIT_SYNERGY_BETA4": [
        [0.5, float(1.0 / (1.0 + np.exp(-4.0)))],
        [float(1.0 / (1.0 + np.exp(4.0))), 0.5],
    ],
}


def _distribution_from_p(p1: list[list[float]]) -> np.ndarray:
    p = np.asarray(p1, dtype=np.float64)
    P = np.zeros((2, 2, 2), dtype=np.float64)
    for x1 in range(2):
        for x2 in range(2):
            P[x1, x2, 1] = 0.25 * p[x1, x2]
            P[x1, x2, 0] = 0.25 * (1.0 - p[x1, x2])
    return P


def _load_official_rus(pid_root: Path) -> Any:
    for rel, exp in common.EXPECTED_PID_SOURCE_HASHES.items():
        p = pid_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Official PID source missing: {p}")
        got = common.sha256_file(p)
        if got != exp:
            raise ValueError(f"Official PID source hash mismatch {rel}: {got} != {exp}")
    sys.path.insert(0, str(pid_root))
    import synthetic.rus as rus  # pinned official code unchanged
    if Path(rus.__file__).resolve() != (pid_root / "synthetic/rus.py").resolve():
        raise RuntimeError(f"Imported wrong official PID module: {rus.__file__}")
    return rus


def build_official_problem(P: np.ndarray) -> tuple[Any, list[Any], Any]:
    """Exact reconstruction of pinned official synthetic/rus.py solve_Q_new problem."""
    ny = int(P.shape[2])
    Px1y = P.sum(axis=1)
    Px2y = P.sum(axis=0)
    Q = [cp.Variable((P.shape[0], P.shape[1]), nonneg=True) for _ in range(ny)]
    Qx = [cp.Variable((P.shape[0], P.shape[1]), nonneg=True) for _ in range(ny)]
    constraints = [cp.sum([cp.sum(q) for q in Q]) == 1]
    for x1 in range(P.shape[0]):
        for y in range(ny):
            constraints.append(cp.sum([Q[y][x1, x2] for x2 in range(P.shape[1])]) == Px1y[x1, y])
    for x2 in range(P.shape[1]):
        for y in range(ny):
            constraints.append(cp.sum([Q[y][x1, x2] for x1 in range(P.shape[0])]) == Px2y[x2, y])
    # Official Q_x1x2[i] = cp.sum(Q) / |Y| (elementwise list sum), constrained by equality.
    qavg_constraints = [cp.sum(Q) / ny == Qx[i] for i in range(ny)]
    objective = cp.sum([cp.sum(cp.rel_entr(Q[i], Qx[i])) for i in range(ny)])
    problem = cp.Problem(cp.Minimize(objective), constraints + qavg_constraints)
    return problem, Q, objective


def external_official_objective(Q: np.ndarray) -> float:
    """Official implemented objective sum_y rel_entr(Q_y, mean_y Q), evaluated from Q."""
    q = np.asarray(Q, dtype=np.float64)
    avg = q.mean(axis=2, keepdims=True)
    avg_b = np.broadcast_to(avg, q.shape)
    vals = np.zeros_like(q, dtype=np.float64)
    # scipy.special.rel_entr(0,0)=0; positive Q always has positive mean.
    from scipy.special import rel_entr
    vals = rel_entr(q, avg_b)
    if not np.all(np.isfinite(vals)):
        raise ValueError("Nonfinite external objective values (negative Q entries?)")
    return float(np.sum(vals))


def _prune_nonnegative_for_components(Q: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    q = np.asarray(Q, dtype=np.float64)
    neg = q < 0.0
    info = {
        "projected_tiny_negative_q_entries": bool(np.any(neg)),
        "negative_entry_count": int(np.sum(neg)),
        "most_negative_entry": float(q.min()) if q.size else 0.0,
    }
    if np.any(neg):
        if float(q.min()) < -1e-9:
            raise ValueError(f"Q has materially negative entries: {float(q.min())}")
        q = np.where(neg, 0.0, q)
    return q, info


def official_components(P: np.ndarray, Q: np.ndarray, rus: Any) -> dict[str, Any]:
    """Official PID components with explicit semantic labels and zero-mass safety."""
    p = np.asarray(P, dtype=np.float64)
    q_raw = np.asarray(Q, dtype=np.float64)
    q, proj_info = _prune_nonnegative_for_components(q_raw)
    if p.shape != q.shape or p.ndim != 3:
        raise ValueError("P/Q shape mismatch")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(q)):
        raise ValueError("Nonfinite P/Q")
    R = float(rus.CoI(q))
    I_P = float(rus.MI(p.transpose([2, 0, 1]).reshape((p.shape[2], p.shape[0] * p.shape[1]))))
    I_Q = float(rus.MI(q.transpose([2, 0, 1]).reshape((p.shape[2], p.shape[0] * q.shape[1]))))
    S = float(rus.CI(p, q))

    def ui_safe(cond_id: int) -> tuple[float, bool, int]:
        axis = 0 if cond_id == 0 else 1
        marg = q.sum(axis=(1, 2)) if cond_id == 0 else q.sum(axis=(0, 2))
        if np.all(marg > 0.0):
            return float(rus.UI(q, cond_id)), False, 0
        total = 0.0
        skipped = 0
        for i in range(q.shape[axis]):
            if marg[i] <= 0.0:
                skipped += 1
                continue
            sl = q[i, :, :] if cond_id == 0 else q[:, i, :]
            total += float(marg[i]) * float(rus.MI(sl / marg[i]))
        return float(total), True, skipped

    U0, skip0, nskip0 = ui_safe(0)  # UI(cond_id=0): unique X2 given X1
    U1, skip1, nskip1 = ui_safe(1)  # UI(cond_id=1): unique X1 given X2
    identity_err = abs((R + U0 + U1 + S) - I_P)
    return {
        "R_nats": R,
        "U_cond_id_0_nats": U0,
        "U_cond_id_1_nats": U1,
        "U_X1_given_X2_nats": U1,
        "U_X2_given_X1_nats": U0,
        "S_nats": S,
        "I_P_X1X2_Y_nats": I_P,
        "I_Q_X1X2_Y_nats": I_Q,
        "identity_error_nats": float(identity_err),
        "identity_error_bits": float(identity_err / LN2),
        "official_ui_zero_mass_skip": bool(skip0 or skip1),
        "ui_zero_mass_skipped_count_cond0": int(nskip0),
        "ui_zero_mass_skipped_count_cond1": int(nskip1),
        "bits_conversion": "bits = nats / ln(2)",
        "bits": {
            "R_bits": R / LN2,
            "U_cond_id_0_bits": U0 / LN2,
            "U_cond_id_1_bits": U1 / LN2,
            "U_X1_given_X2_bits": U1 / LN2,
            "U_X2_given_X1_bits": U0 / LN2,
            "S_bits": S / LN2,
            "I_P_X1X2_Y_bits": I_P / LN2,
        },
        "component_q_projection_info": proj_info,
    }


def _solve_once(P: np.ndarray, solver_name: str) -> dict[str, Any]:
    solver = cp.ECOS if solver_name == "ECOS" else cp.CLARABEL
    prob, Qvars, _obj = build_official_problem(P)
    rec: dict[str, Any] = {
        "solver": solver_name,
        "explicit_solver_used": True,
        "scs_invoked": False,
    }
    t = time.time()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if solver_name == "ECOS":
                prob.solve(solver=solver, verbose=False, max_iters=int(common.C3_PID_ECOS_MAX_ITERS))
            elif solver_name == "CLARABEL":
                prob.solve(solver=solver, verbose=False)
            else:
                raise ValueError(f"Unsupported solver {solver_name}")
        rec["solve_seconds"] = float(time.time() - t)
        rec["status"] = str(prob.status)
        rec["optimal"] = bool(str(prob.status) == "optimal")
        rec["warnings"] = [str(w.message) for w in caught][:5]
        stats = getattr(prob, "solver_stats", None)
        rec["solver_num_iters"] = int(getattr(stats, "num_iters", -1)) if stats is not None else -1
        rec["solver_time_reported"] = float(getattr(stats, "solve_time", float("nan"))) if stats is not None else None
        pv = prob.value if isinstance(prob.value, (int, float, np.floating)) else None
        rec["cvxpy_prob_value_finite"] = bool(pv is not None and np.isfinite(pv))
        rec["cvxpy_prob_value"] = float(pv) if rec["cvxpy_prob_value_finite"] else None
        vals = []
        for q in Qvars:
            if q.value is None:
                vals = []
                break
            vals.append(np.asarray(q.value, dtype=np.float64))
        if not vals or any(v.shape != (P.shape[0], P.shape[1]) for v in vals):
            rec["Q_available"] = False
            rec["constraints_ok"] = False
            return rec
        Q = np.stack(vals, axis=2).astype(np.float64)
        rec["Q_available"] = True
        rec["Q_shape"] = list(Q.shape)
        rec["Q_finite"] = bool(np.all(np.isfinite(Q)))
        if not rec["Q_finite"]:
            rec["constraints_ok"] = False
            return rec
        sum_err = abs(float(Q.sum()) - 1.0)
        min_entry = float(Q.min())
        err_x1 = float(np.max(np.abs(Q.sum(axis=1) - P.sum(axis=1))))
        err_x2 = float(np.max(np.abs(Q.sum(axis=0) - P.sum(axis=0))))
        rec["constraints"] = {
            "sum_error": float(sum_err),
            "min_entry": float(min_entry),
            "x1_y_marginal_max_abs_error": float(err_x1),
            "x2_y_marginal_max_abs_error": float(err_x2),
        }
        rec["constraints_ok"] = bool(
            sum_err <= common.C3_PID_SUM_TOL
            and min_entry >= -1e-7
            and err_x1 <= common.C3_PID_CONSTRAINT_TOL
            and err_x2 <= common.C3_PID_CONSTRAINT_TOL
        )
        try:
            rec["external_objective"] = float(external_official_objective(Q))
        except Exception as exc:  # noqa: BLE001
            rec["external_objective"] = None
            rec["external_objective_error"] = repr(exc)
            rec["constraints_ok"] = False
        rec["Q_internal"] = Q
    except Exception as exc:  # noqa: BLE001
        rec["solve_seconds"] = float(time.time() - t)
        rec["status"] = "ERROR"
        rec["optimal"] = False
        rec["error"] = repr(exc)
        rec["constraints_ok"] = False
    return rec


def measure_official_pid(P_raw: np.ndarray, context: str, rus: Any) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    P = np.asarray(P_raw, dtype=np.float64)
    if P.ndim != 3 or P.shape[0] < 1 or P.shape[1] < 1 or P.shape[2] < 2:
        raise ValueError(f"Invalid P shape for {context}: {P.shape}")
    if not np.all(np.isfinite(P)) or np.any(P < 0):
        raise ValueError(f"Invalid P values for {context}")
    if abs(float(P.sum()) - 1.0) > 1e-12:
        raise ValueError(f"P does not sum to 1 for {context}: {float(P.sum())}")
    y_active = np.where(P.sum(axis=(0, 1)) > 0)[0]
    if len(y_active) != common.N_CLASSES:
        # Keep all frozen classes for official cardinality; report empty class marginals.
        if len(y_active) == 0:
            raise ValueError(f"No target mass for {context}")
    x1_active = np.where(P.sum(axis=(1, 2)) > 0)[0]
    x2_active = np.where(P.sum(axis=(0, 2)) > 0)[0]
    if len(x1_active) == 0 or len(x2_active) == 0:
        raise ValueError(f"Empty x marginal for {context}")
    P_act = P[x1_active][:, x2_active, :]
    omitted_x1 = [int(i) for i in np.setdiff1d(np.arange(P.shape[0]), x1_active).tolist()]
    omitted_x2 = [int(i) for i in np.setdiff1d(np.arange(P.shape[1]), x2_active).tolist()]
    om_y = [int(i) for i in np.setdiff1d(np.arange(P.shape[2]), y_active).tolist()]
    res_ecos = _solve_once(P_act, "ECOS")
    res_clarabel = _solve_once(P_act, "CLARABEL")
    ecos_q = res_ecos.pop("Q_internal", None)
    clar_q = res_clarabel.pop("Q_internal", None)
    accepted_name = None
    if res_ecos.get("optimal") and res_ecos.get("constraints_ok"):
        accepted_name = "ECOS"
    elif res_clarabel.get("optimal") and res_clarabel.get("constraints_ok"):
        accepted_name = "CLARABEL"
    if accepted_name is None:
        raise RuntimeError(f"No accepted PID solver for {context}: ECOS={res_ecos.get('status')}, CLARABEL={res_clarabel.get('status')}")
    Q_acc = ecos_q if accepted_name == "ECOS" else clar_q
    if Q_acc is None:
        raise RuntimeError(f"Accepted solver Q missing for {context}")
    # Solver cross-check when both optimal and constraints_ok.
    solver_crosscheck: dict[str, Any] = {}
    if res_ecos.get("optimal") and res_ecos.get("constraints_ok") and res_clarabel.get("optimal") and res_clarabel.get("constraints_ok"):
        ecos_comp = official_components(P_act, ecos_q, rus)
        clar_comp = official_components(P_act, clar_q, rus)
        diffs = {
            "objective": abs(float(res_ecos["external_objective"]) - float(res_clarabel["external_objective"])),
            "R_nats": abs(ecos_comp["R_nats"] - clar_comp["R_nats"]),
            "U_cond_id_0_nats": abs(ecos_comp["U_cond_id_0_nats"] - clar_comp["U_cond_id_0_nats"]),
            "U_cond_id_1_nats": abs(ecos_comp["U_cond_id_1_nats"] - clar_comp["U_cond_id_1_nats"]),
            "S_nats": abs(ecos_comp["S_nats"] - clar_comp["S_nats"]),
            "I_P_nats": abs(ecos_comp["I_P_X1X2_Y_nats"] - clar_comp["I_P_X1X2_Y_nats"]),
        }
        max_diff = float(max(diffs.values()))
        solver_crosscheck = {
            "both_optimal_and_constraints_ok": True,
            "abs_diffs_ecos_minus_clarabel": diffs,
            "max_abs_diff": max_diff,
            "agreement_tol_nats": common.C3_PID_SOLVER_AGREEMENT_TOL,
            "agreement_ok": bool(max_diff <= common.C3_PID_SOLVER_AGREEMENT_TOL),
        }
        if not solver_crosscheck["agreement_ok"]:
            raise RuntimeError(f"ECOS/CLARABEL disagreement above tolerance for {context}: {diffs}")
    else:
        solver_crosscheck = {
            "both_optimal_and_constraints_ok": False,
            "note": "fallback used because at least one solver status was not optimal/constraints_ok; statuses recorded explicitly",
            "agreement_ok": None,
        }
    comp = official_components(P_act, Q_acc, rus)
    if not all(np.isfinite([comp[k] for k in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats")])):
        raise RuntimeError(f"Nonfinite PID components for {context}")
    if comp["identity_error_nats"] > common.C3_PID_IDENTITY_TOL:
        raise RuntimeError(f"PID identity violation for {context}: {comp['identity_error_nats']}")
    result = {
        "context": context,
        "status": "COMPLETED",
        "accepted_solver": accepted_name,
        "original_shape": list(P.shape),
        "active_x1_categories_count": int(len(x1_active)),
        "active_x2_categories_count": int(len(x2_active)),
        "active_class_count": int(P_act.shape[2]),
        "omitted_x1_categories": omitted_x1,
        "omitted_x2_categories": omitted_x2,
        "omitted_class_marginals": om_y,
        "objective_nats": float((res_ecos if accepted_name == "ECOS" else res_clarabel)["external_objective"]),
        "objective_definition": "sum_y rel_entr(Q_y, mean_y Q) = log|Y| - H_Q(Y|X1,X2) = I_Q(X1,X2;Y)+log|Y|-H_P(Y)",
        "components": comp,
        "solver_ecos": res_ecos,
        "solver_clarabel": res_clarabel,
        "solver_crosscheck": solver_crosscheck,
        "scs_invoked": False,
        "units": "nats; explicit bits conversion included as nats/ln(2)",
    }
    arrays = {
        f"pid_arrays__{context}__P_active": P_act.astype(np.float64),
        f"pid_arrays__{context}__Q_active": np.asarray(Q_acc, dtype=np.float64),
        f"pid_arrays__{context}__x1_active": x1_active.astype(np.int64),
        f"pid_arrays__{context}__x2_active": x2_active.astype(np.int64),
    }
    return result, arrays


def _occupancy_from_counts(counts: np.ndarray, y_role: np.ndarray) -> dict[str, Any]:
    c = np.asarray(counts, dtype=np.int64)
    joint_xy = c.sum(axis=2)
    occupied_cells = int(np.sum(joint_xy > 0))
    total_cells = int(joint_xy.shape[0] * joint_xy.shape[1])
    return {
        "occupied_joint_cells": occupied_cells,
        "empty_joint_cells": int(total_cells - occupied_cells),
        "total_joint_cells": total_cells,
        "occupied_triples": int(np.sum(c > 0)),
        "empty_triples": int(c.size - np.sum(c > 0)),
        "total_triples": int(c.size),
        "max_cell_count": int(joint_xy.max()),
        "min_occupied_cell_count": int(joint_xy[joint_xy > 0].min()) if occupied_cells else 0,
        "n_rows": int(y_role.size),
        "active_x1_categories": int(np.sum(c.sum(axis=(1, 2)) > 0)),
        "active_x2_categories": int(np.sum(c.sum(axis=(0, 2)) > 0)),
        "class_counts": [int(v) for v in np.bincount(y_role, minlength=common.N_CLASSES).tolist()],
        "finite_sample_ratio_occupied_triples_to_rows": float(np.sum(c > 0) / max(y_role.size, 1)),
    }


def _compare_controls(controls: dict[str, Any], e0r: dict[str, Any], a1q: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    max_ref_diff = 0.0
    max_obj_diff = 0.0
    max_a1q_diff_bits = 0.0
    ref_errors = []
    for name in FIXTURES:
        ours = controls[name]["components"]
        ref = e0r["fixture_summary"][name]["official_components"]
        mapping = {
            "R_nats": "R_nats",
            "U_cond_id_0_nats": "U_cond0_nats",
            "U_cond_id_1_nats": "U_cond1_nats",
            "S_nats": "S_nats",
            "I_P_X1X2_Y_nats": "I_P_X1X2_Y_nats",
        }
        diffs = {k: abs(float(ours[k]) - float(ref[rk])) for k, rk in mapping.items()}
        obj_diff = abs(float(controls[name]["objective_nats"]) - float(e0r["fixture_summary"][name]["official_objective"]))
        md = float(max(diffs.values()))
        max_ref_diff = max(max_ref_diff, md)
        max_obj_diff = max(max_obj_diff, obj_diff)
        if md > common.C3_PID_CONTROLS_TOL_NATS or obj_diff > common.C3_PID_CONTROLS_TOL_NATS:
            ref_errors.append({"fixture": name, "component_max_abs_diff": md, "objective_abs_diff": obj_diff})
        a1q_pid = a1q["fixtures"][name]["pid"]
        ours_bits = {
            "R_bits": ours["bits"]["R_bits"],
            "U_cond0_bits": ours["bits"]["U_cond_id_0_bits"],
            "U_cond1_bits": ours["bits"]["U_cond_id_1_bits"],
            "S_bits": ours["bits"]["S_bits"],
        }
        a1q_diffs = {k: abs(float(ours_bits[k]) - float(a1q_pid[k])) for k in ours_bits}
        max_a1q_diff_bits = max(max_a1q_diff_bits, float(max(a1q_diffs.values())))
        out[name] = {
            "reference_e0r_official_component_abs_diffs_nats": diffs,
            "reference_e0r_objective_abs_diff_nats": float(obj_diff),
            "reference_e0r_agreement_ok": bool(md <= common.C3_PID_CONTROLS_TOL_NATS and obj_diff <= common.C3_PID_CONTROLS_TOL_NATS),
            "a1q_product_conditional_oracle_bits": {k: float(a1q_pid[k]) for k in ("R_bits", "U_cond0_bits", "U_cond1_bits", "S_bits")},
            "official_minus_a1q_product_conditional_abs_diffs_bits": {k: float(v) for k, v in a1q_diffs.items()},
            "definition_note": "A1-Q product-conditional maximum-entropy coupling is historical/distinct; no equality is required or claimed.",
        }
    return {
        "per_fixture": out,
        "max_abs_component_diff_vs_stored_official_e0r_nats": float(max_ref_diff),
        "max_abs_objective_diff_vs_stored_official_e0r_nats": float(max_obj_diff),
        "reference_tolerance_nats": common.C3_PID_CONTROLS_TOL_NATS,
        "all_control_reference_checks_ok": len(ref_errors) == 0,
        "reference_errors": ref_errors,
        "max_abs_diff_official_minus_a1q_product_conditional_bits": float(max_a1q_diff_bits),
        "a1q_product_conditional_preserved_not_equated": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--pid-root", type=Path, default=PID_REF_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "pid_v1/pid_information_private_v1.json")
    parser.add_argument("--private-npz", type=Path, default=STAGE_ROOT_DEFAULT / "pid_v1/pid_solutions_private_v1.npz")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1C_PID_INFORMATION_RECEIPT.json")
    parser.add_argument("--self-test-synthetic", action="store_true", help="pre-freeze implementation check on synthetic controls only; writes no artifacts")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        rus = _load_official_rus(Path(args.pid_root))
        if "ECOS" not in cp.installed_solvers() or "CLARABEL" not in cp.installed_solvers():
            raise RuntimeError(f"Required PID solvers absent: {cp.installed_solvers()}")
        a1q = json.loads((PUBLIC_RECEIPT_DIR / "A1Q_ORACLE_RECEIPT.json").read_text(encoding="utf-8"))
        e0r = json.loads((PUBLIC_RECEIPT_DIR / "A1E0R_PID_RESOLUTION_RECEIPT.json").read_text(encoding="utf-8"))
        if args.self_test_synthetic:
            controls = {}
            for name, p1 in FIXTURES.items():
                res, _arr = measure_official_pid(_distribution_from_p(p1), f"control__{name}", rus)
                controls[name] = res
            comp = _compare_controls(controls, e0r, a1q)
            print(json.dumps({
                "self_test": "SYNTHETIC_CONTROLS_OK" if comp["all_control_reference_checks_ok"] else "SYNTHETIC_CONTROLS_FAILED",
                "max_abs_component_diff_vs_e0r_nats": comp["max_abs_component_diff_vs_stored_official_e0r_nats"],
                "max_abs_objective_diff_vs_e0r_nats": comp["max_abs_objective_diff_vs_stored_official_e0r_nats"],
                "max_abs_official_minus_a1q_bits": comp["max_abs_diff_official_minus_a1q_product_conditional_bits"],
                "all_control_reference_checks_ok": comp["all_control_reference_checks_ok"],
            }, indent=2))
            if not comp["all_control_reference_checks_ok"]:
                raise SystemExit(2)
            return
        freeze = common.require_pre_score_freeze(stage)
        # Verify C2 construction counts artifact.
        c2_path = PUBLIC_RECEIPT_DIR / "A1E1C_CONSTRUCTION_ORACLE_RECEIPT.json"
        c2 = json.loads(c2_path.read_text(encoding="utf-8"))
        if c2.get("status") != "CONSTRUCTION_ORACLE_COMPLETED":
            raise ValueError("C2 construction receipt status mismatch")
        c2_priv_path = stage / "construction_v1/construction_oracle_private_v1.json"
        if common.sha256_file(c2_priv_path) != c2["private_results_sha256"]:
            raise ValueError("C2 private results hash mismatch")
        counts_path = stage / "construction_v1/construction_joint_counts_private_v1.npz"
        if common.sha256_file(counts_path) != c2["joint_counts_file_sha256"]:
            raise ValueError("C2 joint counts file hash mismatch")
        counts_npz = np.load(counts_path, allow_pickle=False)
        # Verify discretization artifact.
        disc_path = PUBLIC_RECEIPT_DIR / "A1E1C_DISCRETIZATION_RECEIPT.json"
        disc = json.loads(disc_path.read_text(encoding="utf-8"))
        if disc.get("status") != "SOURCE_TRAIN_ONLY_DISCRETIZATION_COMPLETED":
            raise ValueError("Discretization receipt status mismatch")
        disc_priv_path = stage / "discretization_v1/discretization_private_v1.json"
        if common.sha256_file(disc_priv_path) != disc["private_results_sha256"]:
            raise ValueError("Discretization private results hash mismatch")
        labels_path = stage / "discretization_v1/discretized_labels_private_v1.npz"
        if common.sha256_file(labels_path) != disc["labels_private_npz_sha256"]:
            raise ValueError("Discretization labels file hash mismatch")
        labels_npz = np.load(labels_path, allow_pickle=False)
        B = common.load_role_arrays()
        role_counts = {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}
        control_results: dict[str, Any] = {}
        construction_results: dict[str, Any] = {}
        representation_results: dict[str, Any] = {}
        private_arrays: dict[str, np.ndarray] = {}
        # Synthetic controls.
        for name, p1 in FIXTURES.items():
            res, arr = measure_official_pid(_distribution_from_p(p1), f"control__{name}", rus)
            control_results[name] = res
            private_arrays.update(arr)
        control_comparison = _compare_controls(control_results, e0r, a1q)
        if not control_comparison["all_control_reference_checks_ok"]:
            raise RuntimeError(f"PID synthetic control reference checks failed: {control_comparison['reference_errors']}")
        # Construction-level PID from C2 role joint counts.
        for role in common.ROLES:
            counts = np.asarray(counts_npz[f"{role}__counts"], dtype=np.int64)
            if counts.shape != (6, 6, common.N_CLASSES):
                raise ValueError(f"Construction counts shape mismatch {role}: {counts.shape}")
            idx = B["role_indices"][role]
            if int(counts.sum()) != int(len(idx)):
                raise ValueError(f"Construction counts total mismatch {role}")
            if not np.array_equal(counts.sum(axis=(0, 1)), np.bincount(B["target"][idx], minlength=common.N_CLASSES)):
                raise ValueError(f"Construction counts class marginal mismatch {role}")
            P = counts.astype(np.float64) / float(counts.sum())
            res, arr = measure_official_pid(P, f"construct__{role}", rus)
            res["occupancy"] = _occupancy_from_counts(counts, B["target"][idx])
            res["role"] = role
            res["inputs"] = "finite-role empirical joint distribution of original video emotion x donor audio emotion x label counts exported by C2"
            construction_results[role] = res
            private_arrays.update(arr)
        # Representation-level PID per role/resolution/seed.
        for role in common.ROLES:
            idx = B["role_indices"][role]
            y_role = B["target"][idx]
            if len(y_role) != role_counts[role]:
                raise ValueError(f"Role row count mismatch {role}")
            if sorted(set(y_role.tolist())) != list(range(common.N_CLASSES)):
                raise ValueError(f"Class coverage incomplete {role}")
            for (k_video, k_audio) in common.C3_DISCRETIZATION_RESOLUTION_GRID:
                for seed in common.C3_DISCRETIZATION_SEEDS:
                    lv_key = f"video__K{int(k_video)}__s{int(seed)}__{role}__labels"
                    la_key = f"audio__K{int(k_audio)}__s{int(seed)}__{role}__labels"
                    if lv_key not in labels_npz.files or la_key not in labels_npz.files:
                        raise KeyError(f"Missing discretized labels {lv_key} / {la_key}")
                    lv = np.asarray(labels_npz[lv_key], dtype=np.int64)
                    la = np.asarray(labels_npz[la_key], dtype=np.int64)
                    if lv.shape != (len(y_role),) or la.shape != (len(y_role),):
                        raise ValueError(f"Label shape mismatch {role} K={k_video}/{k_audio} seed={seed}")
                    if lv.min() < 0 or lv.max() >= int(k_video) or la.min() < 0 or la.max() >= int(k_audio):
                        raise ValueError(f"Label range mismatch {role} seed {seed}")
                    counts = np.zeros((int(k_video), int(k_audio), common.N_CLASSES), dtype=np.int64)
                    np.add.at(counts, (lv, la, y_role), 1)
                    if int(counts.sum()) != len(y_role):
                        raise ValueError("Representation counts sum mismatch")
                    P = counts.astype(np.float64) / float(counts.sum())
                    rkey = f"{role}__K{int(k_video)}_{int(k_audio)}__s{int(seed)}"
                    res, arr = measure_official_pid(P, f"rep__{rkey}", rus)
                    res["occupancy"] = _occupancy_from_counts(counts, y_role)
                    res["role"] = role
                    res["K_video"] = int(k_video)
                    res["K_audio"] = int(k_audio)
                    res["seed"] = int(seed)
                    res["inputs"] = "source_train-only z-score + KMeans discretization labels applied to frozen role rows; target labels used only as Y"
                    representation_results[rkey] = res
                    private_arrays.update(arr)
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        if args.private_out.exists() or args.private_npz.exists():
            raise FileExistsError("Refusing to overwrite existing PID private artifact")
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.private_npz, **private_arrays)
        npz_sha = common.sha256_file(args.private_npz)
        private = {
            "schema_version": "paper_a_a1e1c_pid_information_private_v1",
            "status": "OFFICIAL_PID_INFORMATION_EVALUATION_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A1E1C_PRE_SCORE_FREEZE_RECEIPT.json"),
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
            "c2_receipt_sha256": common.sha256_file(c2_path),
            "c2_counts_sha256": common.sha256_file(counts_path),
            "discretization_receipt_sha256": common.sha256_file(disc_path),
            "discretization_labels_sha256": common.sha256_file(labels_path),
            "official_source_hashes": common.EXPECTED_PID_SOURCE_HASHES,
            "environment": {
                "python": sys.version,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "cvxpy": cp.__version__,
                "installed_solvers": cp.installed_solvers(),
                "scs_invoked": False,
                "solver_policy": "ECOS primary max_iters=10000; CLARABEL crosscheck/fallback; never SCS; at least one optimal with constraints <=tol; both optimal requires objective/component agreement <=1e-4",
            },
            "config": {
                "controls_fixtures": list(FIXTURES.keys()),
                "construction_roles": list(common.ROLES),
                "representation_resolution_grid": [list(x) for x in common.C3_DISCRETIZATION_RESOLUTION_GRID],
                "representation_seeds": list(common.C3_DISCRETIZATION_SEEDS),
                "representation_roles": list(common.ROLES),
                "units": "nats; bits = nats / ln(2)",
                "empty_category_rule": "zero-marginal x1/x2 categories omitted equivalently (|Y|=7 unchanged); explicit active/omitted counts recorded; zero-mass UI wrapper only if needed",
                "components": "R=CoI(Q), U_cond_id_0=UI(Q,0)=unique X2 given X1, U_cond_id_1=UI(Q,1)=unique X1 given X2, S=CI(P,Q), identity R+U0+U1+S=I_P(X1,X2;Y)",
                "never_equate_with": ["predictive risk interaction I", "EMAP gap", "LSMI", "A1-Q historical product-conditional coupling"],
            },
            "controls": control_results,
            "control_reference_comparison": control_comparison,
            "construction_level_pid": construction_results,
            "representation_level_pid": representation_results,
            "private_solutions_npz_sha256": npz_sha,
            "private_solutions_npz_keys_count": int(len(private_arrays)),
            "scs_invoked": False,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        args.private_out.write_text(json.dumps(common.json_safe(private), indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e1c_pid_information_receipt_v1",
            "status": "OFFICIAL_PID_INFORMATION_EVALUATION_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.BASE_HEAD,
            "freeze_receipt_sha256": private["freeze_receipt_sha256"],
            "freeze_contract_sha256": private["freeze_contract_sha256"],
            "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
            "c2_receipt_sha256": private["c2_receipt_sha256"],
            "c2_counts_sha256": private["c2_counts_sha256"],
            "discretization_receipt_sha256": private["discretization_receipt_sha256"],
            "discretization_labels_sha256": private["discretization_labels_sha256"],
            "official_source_hashes": common.EXPECTED_PID_SOURCE_HASHES,
            "environment": private["environment"],
            "config": private["config"],
            "controls": control_results,
            "control_reference_comparison": control_comparison,
            "construction_level_pid": construction_results,
            "representation_level_pid": representation_results,
            "scs_invoked": False,
            "private_results_sha256": common.sha256_file(args.private_out),
            "private_solutions_npz_sha256": npz_sha,
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1c/pid_v1",
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing PID public receipt")
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log_path = common.write_versioned_log(
            log_root,
            "e1c_pid_information_formal_run",
            json.dumps({
                "status": public["status"],
                "n_controls": len(control_results),
                "n_construction": len(construction_results),
                "n_representation": len(representation_results),
                "control_comparison_ok": control_comparison["all_control_reference_checks_ok"],
                "max_abs_component_diff_vs_e0r_nats": control_comparison["max_abs_component_diff_vs_stored_official_e0r_nats"],
                "public_receipt_sha256": common.sha256_file(args.public_receipt),
                "private_results_sha256": public["private_results_sha256"],
                "cpu_seconds_self": cpu_self,
                "cpu_seconds_children": cpu_child,
                "wall_seconds": wall,
            }, indent=2),
        )
        print(json.dumps({
            "status": public["status"],
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "n_controls": len(control_results),
            "n_construction": len(construction_results),
            "n_representation": len(representation_results),
            "control_reference_ok": control_comparison["all_control_reference_checks_ok"],
            "log": str(log_path),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "e1c_pid_information_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()

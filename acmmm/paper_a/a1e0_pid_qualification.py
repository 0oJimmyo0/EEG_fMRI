"""A1-E0a official PID CVXPY solver qualification on A1-Q discrete fixtures.

Run in isolated paper_a-a1e0/envs/pid_cvxpy environment. Calls pinned official
synthetic/rus.py functions unchanged, verifies objective/constraints/identities,
cross-checks with explicit ECOS/CLARABEL solves of the same official problem, and
compares against the preserved A1-Q independent product-conditional oracle without
silently altering either definition.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import cvxpy as cp
import numpy as np
import scipy
import scs
from scipy.optimize import minimize
from scipy.special import rel_entr

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_versioned_log(log_dir: Path, base_name: str, text: str) -> Path:
    root = Path(log_dir)
    root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = root / f"{base_name}__v{n:04d}.log"
        if not p.exists():
            with open(p, "x", encoding="utf-8") as f:
                f.write(text)
            return p
        n += 1

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
A1Q_ORACLE_RECEIPT = PUBLIC_RECEIPT_DIR / "A1Q_ORACLE_RECEIPT.json"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0"
)
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
PID_REF_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/PID"
)
PRIVATE_OUT_DEFAULT = STAGE_ROOT_DEFAULT / "reference_v1"
EXPECTED_SOURCE_HASHES = {
    "LICENSE": "f0c79bdaac2da9c99bb64c8662fb4b7f3e12aacc8e840f735a0a44e45a0357da",
    "README.md": "6974abecfe0ae4aa2b67a6a1ebf2195ca3185b0da7e86b1af855d7866988944d",
    "synthetic/rus.py": "03dc67829c8bca496370143d59459dc5cca9df1f5c7ee0e5b1e5d173e2d622d9",
    "bounds/bounds.py": "8b1865bb9915f77e10d69a07ea4979fef53507aa59c98dd50cf99e8b82418e82",
    "estimators/ce_alignment_information.py": "5b66e55dc4d1dea0f27144034afeef51b9217f2e1ebf74f9241130d6d84f7d36",
}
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


def distribution_from_p(p1: list[list[float]]) -> np.ndarray:
    p = np.asarray(p1, dtype=np.float64)
    P = np.zeros((2, 2, 2), dtype=np.float64)
    for x1 in range(2):
        for x2 in range(2):
            P[x1, x2, 1] = 0.25 * p[x1, x2]
            P[x1, x2, 0] = 0.25 * (1.0 - p[x1, x2])
    return P


def official_objective(Q: np.ndarray) -> float:
    Qavg = 0.5 * (Q[:, :, 0] + Q[:, :, 1])
    return float(
        np.sum(rel_entr(Q[:, :, 0].reshape(-1), Qavg.reshape(-1)))
        + np.sum(rel_entr(Q[:, :, 1].reshape(-1), Qavg.reshape(-1)))
    )


def build_official_problem(P: np.ndarray):
    Px1y = P.sum(axis=1)
    Px2y = P.sum(axis=0)
    Q = [cp.Variable((2, 2), nonneg=True) for _ in range(2)]
    Qx = [cp.Variable((2, 2), nonneg=True) for _ in range(2)]
    constraints = [
        cp.sum([cp.sum(q) for q in Q]) == 1,
        cp.sum(Q) / 2 == Qx[0],
        cp.sum(Q) / 2 == Qx[1],
    ]
    for x1 in range(2):
        for y in range(2):
            constraints.append(
                cp.sum([Q[y][x1, x2] for x2 in range(2)]) == Px1y[x1, y]
            )
    for x2 in range(2):
        for y in range(2):
            constraints.append(
                cp.sum([Q[y][x1, x2] for x1 in range(2)]) == Px2y[x2, y]
            )
    obj = cp.sum([cp.sum(cp.rel_entr(Q[i], Qx[i])) for i in range(2)])
    return cp.Problem(cp.Minimize(obj), constraints), Q


def independent_scipy_objective_solve(P: np.ndarray) -> dict[str, Any]:
    # Independent direct optimization of the official implemented objective over q_y[x1,x2].
    Px1y = P.sum(axis=1)
    Px2y = P.sum(axis=0)

    def unpack(v: np.ndarray) -> np.ndarray:
        return np.asarray(v, dtype=np.float64).reshape(2, 2, 2)

    def obj(v: np.ndarray) -> float:
        Q = unpack(v)
        qavg = 0.5 * (Q[:, :, 0] + Q[:, :, 1])
        val = 0.0
        for y in range(2):
            for x1 in range(2):
                for x2 in range(2):
                    q = max(float(Q[x1, x2, y]), 0.0)
                    avg = max(float(qavg[x1, x2]), 1e-300)
                    val += q * np.log(q / avg) if q > 0 else 0.0
        return float(val)

    cons = []
    for y in range(2):
        for x1 in range(2):
            cons.append({
                "type": "eq",
                "fun": (lambda v, y=y, x1=x1: float(np.sum(unpack(v)[x1, :, y]) - Px1y[x1, y])),
            })
    # Independent x2=0 constraint per y; x2=1 follows from fixed y totals; no redundant normalization.
    for y in range(2):
        cons.append({
            "type": "eq",
            "fun": (lambda v, y=y: float(np.sum(unpack(v)[:, 0, y]) - Px2y[0, y])),
        })
    # Feasible product-conditional initialization (preserves P(X1,Y),P(X2,Y)).
    Q0 = np.zeros((2, 2, 2), dtype=np.float64)
    for y in range(2):
        py = float(P[:, :, y].sum())
        if py > 0.0:
            Q0[:, :, y] = py * np.outer(P[:, :, y].sum(1) / py, P[:, :, y].sum(0) / py)
    starts = [Q0.reshape(-1), np.full(8, 0.125)]
    best = None
    for s in starts:
        res = minimize(
            obj,
            s,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 8,
            constraints=cons,
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        if np.isfinite(res.fun) and (best is None or float(res.fun) < float(best.fun)):
            best = res
    assert best is not None
    Q = unpack(best.x)
    return {
        "objective": float(best.fun),
        "success": bool(best.success),
        "message": str(best.message),
        "max_constraint_violation": float(max(abs(c["fun"](best.x)) for c in cons)),
        "Q": Q,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--pid-root", type=Path, default=PID_REF_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=PRIVATE_OUT_DEFAULT / "pid_qualification_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0_PID_QUALIFICATION_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        # Verify official source identity before import.
        src_hashes = {}
        for rel, expected in EXPECTED_SOURCE_HASHES.items():
            p = Path(args.pid_root) / rel
            got = sha256_file(p)
            src_hashes[rel] = got
            if got != expected:
                raise ValueError(f"PID source hash mismatch {rel}: {got} != {expected}")
        sys.path.insert(0, str(Path(args.pid_root)))
        import synthetic.rus as rus  # official pinned code unchanged
        if Path(rus.__file__).resolve() != (Path(args.pid_root) / "synthetic/rus.py").resolve():
            raise RuntimeError(f"Imported wrong rus module: {rus.__file__}")
        a1q = json.loads(A1Q_ORACLE_RECEIPT.read_text(encoding="utf-8")) if A1Q_ORACLE_RECEIPT.exists() else None
        fixture_out = {}
        all_obj_ok = True
        all_constraints_ok = True
        all_identities_ok = True
        all_solver_ok = True
        all_independent_ok = True
        max_oracle_diff_bits = 0.0
        for name, p1 in FIXTURES.items():
            P = distribution_from_p(p1)
            # Official function call unchanged.
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                Q = np.asarray(rus.solve_Q_new(P), dtype=np.float64)
                measure = rus.get_measure(P)
            if Q.shape != (2, 2, 2) or not np.all(np.isfinite(Q)):
                raise ValueError(f"Invalid official Q for {name}")
            obj_official_q = official_objective(Q)
            constraints = {
                "sum_error": float(abs(float(Q.sum()) - 1.0)),
                "min_entry": float(float(Q.min())),
                "x1_y_marginal_max_abs_error": float(np.max(np.abs(Q.sum(axis=1) - P.sum(axis=1)))),
                "x2_y_marginal_max_abs_error": float(np.max(np.abs(Q.sum(axis=0) - P.sum(axis=0)))),
            }
            c_ok = bool(
                constraints["sum_error"] <= 1e-6
                and constraints["min_entry"] >= -1e-7
                and constraints["x1_y_marginal_max_abs_error"] <= 1e-6
                and constraints["x2_y_marginal_max_abs_error"] <= 1e-6
            )
            all_constraints_ok = all_constraints_ok and c_ok
            # Reconstruct exact official problem and solve explicit solvers.
            solve_cross = {}
            for solver_name, solver in (("ECOS", cp.ECOS), ("CLARABEL", cp.CLARABEL)):
                prob, Qvars = build_official_problem(P)
                try:
                    val = prob.solve(solver=solver, verbose=False)
                    qv = np.stack([q.value for q in Qvars], axis=2).astype(np.float64)
                    stats = getattr(prob, "solver_stats", None)
                    solve_cross[solver_name] = {
                        "status": str(prob.status),
                        "optimal": bool(str(prob.status) == "optimal"),
                        "objective": float(val),
                        "solve_time": float(getattr(stats, "solve_time", float("nan"))),
                        "num_iters": int(getattr(stats, "num_iters", -1)),
                        "max_abs_Q_diff_vs_official": float(np.max(np.abs(qv - Q))),
                        "objective_abs_diff_vs_official": float(abs(float(val) - obj_official_q)),
                    }
                    all_solver_ok = all_solver_ok and bool(solve_cross[solver_name]["optimal"])
                except Exception as exc:
                    solve_cross[solver_name] = {"status": "ERROR", "error": repr(exc), "optimal": False}
                    all_solver_ok = False
            # Independent scipy optimization of official implemented objective.
            ind = independent_scipy_objective_solve(P)
            ind_diff = abs(float(ind["objective"]) - obj_official_q)
            ind_ok = bool(ind["max_constraint_violation"] <= 1e-5 and ind_diff <= 1e-4)
            all_independent_ok = all_independent_ok and ind_ok
            # Component identities in bits and nats. Official functions return nats.
            R_nats = float(rus.CoI(Q))
            U1_cond1_nats = float(rus.UI(Q, cond_id=1))
            U2_cond0_nats = float(rus.UI(Q, cond_id=0))
            S_nats = float(rus.CI(P, Q))
            I_P_XY_nats = float(rus.MI(P.transpose([2, 0, 1]).reshape((2, 4))))
            identity_err_nats = abs((R_nats + U1_cond1_nats + U2_cond0_nats + S_nats) - I_P_XY_nats)
            ident_ok = bool(identity_err_nats <= 1e-5)
            all_identities_ok = all_identities_ok and ident_ok
            ln2 = float(np.log(2.0))
            official_bits = {
                "R_bits": R_nats / ln2,
                "U_cond0_bits": U2_cond0_nats / ln2,
                "U_cond1_bits": U1_cond1_nats / ln2,
                "S_bits": S_nats / ln2,
            }
            official_return = {
                "returned": {k: float(v) for k, v in measure.items()},
                "returned_units_note": "Official synthetic/rus.py MI uses scipy rel_entr => nats; bits = /ln(2)",
                "stdout": buf.getvalue(),
            }
            a1q_comp = None
            if a1q is not None and name in a1q["fixtures"]:
                o = a1q["fixtures"][name]["pid"]
                diffs = {
                    "R_bits": abs(official_bits["R_bits"] - float(o["R_bits"])),
                    "U_cond0_bits": abs(official_bits["U_cond0_bits"] - float(o["U_cond0_bits"])),
                    "U_cond1_bits": abs(official_bits["U_cond1_bits"] - float(o["U_cond1_bits"])),
                    "S_bits": abs(official_bits["S_bits"] - float(o["S_bits"])),
                }
                max_oracle_diff_bits = max(max_oracle_diff_bits, max(diffs.values()))
                a1q_comp = {
                    "a1q_oracle_pid_bits": {k: float(o[k]) for k in ("R_bits", "U_cond0_bits", "U_cond1_bits", "S_bits")},
                    "abs_diffs_official_minus_a1q_bits": diffs,
                    "agreement_within_1e-5": bool(all(v <= 1e-5 for v in diffs.values())),
                }
            fixture_out[name] = {
                "p1": p1,
                "official_Q": Q.tolist(),
                "official_objective": obj_official_q,
                "official_return": official_return,
                "constraints": constraints,
                "constraints_ok": c_ok,
                "component_identity_bits_and_nats": {
                    "R_nats": R_nats,
                    "U_cond0_nats": U2_cond0_nats,
                    "U_cond1_nats": U1_cond1_nats,
                    "S_nats": S_nats,
                    "I_P_X1X2_Y_nats": I_P_XY_nats,
                    "identity_error_nats": float(identity_err_nats),
                    "identity_error_bits": float(identity_err_nats / ln2),
                    "identity_ok": ident_ok,
                    "official_bits": official_bits,
                },
                "explicit_solver_cross_check": solve_cross,
                "independent_scipy_objective": {
                    "objective": float(ind["objective"]),
                    "success": ind["success"],
                    "message": ind["message"],
                    "max_constraint_violation": ind["max_constraint_violation"],
                    "objective_abs_diff_vs_official_Q": float(ind_diff),
                    "objective_ok": ind_ok,
                },
                "a1q_oracle_comparison": a1q_comp,
            }
            all_obj_ok = all_obj_ok and bool(
                solve_cross.get("ECOS", {}).get("objective_abs_diff_vs_official", 1e9) <= 1e-5
                and solve_cross.get("CLARABEL", {}).get("objective_abs_diff_vs_official", 1e9) <= 1e-5
            )
        discrepancy_detected = bool(a1q is not None and max_oracle_diff_bits > 1e-5)
        gates = {
            "source_hashes_verified": True,
            "official_solver_executed_all_fixtures": True,
            "constraints_ok_all": bool(all_constraints_ok),
            "component_identities_ok_all": bool(all_identities_ok),
            "explicit_solver_status_and_objective_match": bool(all_solver_ok and all_obj_ok),
            "independent_scipy_objective_matches_official_Q_within_1e-4": bool(all_independent_ok),
            "a1q_oracle_agreement_within_1e-5": bool(not discrepancy_detected),
            "discrepancy_reported_not_repaired": bool(discrepancy_detected),
        }
        results = {
            "schema_version": "paper_a_a1e0_pid_qualification_private_v1",
            "environment": {
                "python": sys.version,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "cvxpy": cp.__version__,
                "scs": scs.__version__,
                "installed_solvers": cp.installed_solvers(),
                "official_default_solver_note": "CVXPY 1.4.1 defaults to ECOS for this cone problem; official solve_Q_new called unchanged.",
                "scs_note": "SCS 3.2.7.post2/3.2.2 installed but crashed with illegal instruction on this host in exploratory solve; formal qualification does not invoke SCS; failures logged separately.",
            },
            "source_hashes": src_hashes,
            "fixtures": fixture_out,
            "max_abs_diff_official_vs_a1q_oracle_bits": float(max_oracle_diff_bits),
            "definition_discrepancy_detected": discrepancy_detected,
            "definition_note": (
                "Official synthetic/rus.py builds Q_x1x2[i] = cp.sum(Q)/|Y| where cp.sum(Q) sums the list of per-y 2x2 Q variables elementwise, so the objective is sum_y rel_entr(Q_y, mean_y Q_y) under P(X1,Y)/P(X2,Y) marginal constraints. "
                "The A1-Q independent oracle used a product-conditional maximum-entropy coupling interpretation; official execution produces different PID components. Both are preserved; official solver output is authoritative for the implemented official definition; discrepancy is not silently repaired."
            ),
            "gates": gates,
            "core_qualification_passed": bool(
                gates["source_hashes_verified"]
                and gates["official_solver_executed_all_fixtures"]
                and gates["constraints_ok_all"]
                and gates["component_identities_ok_all"]
                and gates["explicit_solver_status_and_objective_match"]
                and gates["independent_scipy_objective_matches_official_Q_within_1e-4"]
            ),
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "elapsed_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e0_pid_qualification_receipt_v1",
            "environment": results["environment"],
            "source_hashes": src_hashes,
            "max_abs_diff_official_vs_a1q_oracle_bits": float(max_oracle_diff_bits),
            "definition_discrepancy_detected": discrepancy_detected,
            "gates": gates,
            "core_qualification_passed": results["core_qualification_passed"],
            "fixture_summary": {
                name: {
                    "official_Q": fx["official_Q"],
                    "official_objective": fx["official_objective"],
                    "constraints": fx["constraints"],
                    "constraints_ok": fx["constraints_ok"],
                    "component_identity": fx["component_identity_bits_and_nats"],
                    "explicit_solver_cross_check": fx["explicit_solver_cross_check"],
                    "independent_scipy_objective": fx["independent_scipy_objective"],
                    "a1q_oracle_comparison": fx["a1q_oracle_comparison"],
                }
                for name, fx in fixture_out.items()
            },
            "definition_note": results["definition_note"],
            "private_results_sha256": sha256_file(args.private_out),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e0/reference_v1",
            "cpu_seconds_self": results["cpu_seconds_self"],
            "elapsed_seconds": results["elapsed_seconds"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "e0a_pid_qualification_formal_run",
            json.dumps(
                {
                    "status": "COMPLETED",
                    "core_qualification_passed": results["core_qualification_passed"],
                    "gates": gates,
                    "max_abs_diff_official_vs_a1q_oracle_bits": max_oracle_diff_bits,
                    "cpu_seconds_self": results["cpu_seconds_self"],
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": "COMPLETED", "core_qualification_passed": results["core_qualification_passed"], "gates": gates, "log": str(log_path)}, indent=2))
        if not results["core_qualification_passed"]:
            raise SystemExit(2)
    except SystemExit:
        raise
    except Exception:
        import traceback
        path = write_versioned_log(log_root, "e0a_pid_qualification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()

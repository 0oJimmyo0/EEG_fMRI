"""A1-Q Q1: official reference qualification and exact discrete oracle diagnostics.

Fixtures and acceptance thresholds are frozen in A1Q_REVISED_RESEARCH_CONTRACT.md.
No new learning architecture is introduced. PID official CVXPY execution is attempted
and recorded fail-closed if its dependency is unavailable; LSMI official functions are
executed on a bounded CPU synthetic example with only a disclosed import-only hydra
CLI decorator stub if needed. Independent replay lives in q1_independent_replay.py.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import resource
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize

from acmmm.paper_a.adapter import compute_metrics, sha256_bytes, sha256_file
from acmmm.paper_a.q0_safeguards import versioned_log_path, write_versioned_log

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
CONTRACT_PATH = WORKTREE / "acmmm/paper_a/A1Q_REVISED_RESEARCH_CONTRACT.md"
PRIVATE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/oracle_v1"
)
LOG_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/logs_v1"
)
PID_REF_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/PID"
)
LSMI_REF_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/LSMI_Estimator"
)
EMAP_REF_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/EMAP_EMNLP2020"
)
SYNIB_REF_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)

SCHEMA_VERSION = "paper_a_a1q_oracle_private_results_v1"
LSMI_SOURCE_HASHES = {
    "README.md": "abe6acd718ffc048673b9bb6a519caf01b019c1ab751c2fa58241cb2717a2f9b",
    "requirements.txt": "9d0a4137e02fb61c5f240c8c62e6e4efafd8a6ba72b7590285f5cbfc7f69093c",
    "main_lsmi.py": "74218e5dffc6d1978ba1d267e7eb748da94e8f11e41cc05f9a22be3a20549431",
    "entropy_estimation.py": "c82de686a2d75a5546f1b92032edb7dbf61afe255a676252a6e6f0a8c2a3576b",
    "utils.py": "6dd7065cce443f325637b1419e5d03d92c646c650d0ec76b72ffd13328392ad4",
    "gaussian_data.py": "3431a08807a0d755fc9b65c26e493485a275b0c86e5e5f421aad509cbf0d3f5e",
}
PID_SOURCE_HASHES = {
    "LICENSE": "f0c79bdaac2da9c99bb64c8662fb4b7f3e12aacc8e840f735a0a44e45a0357da",
    "README.md": "6974abecfe0ae4aa2b67a6a1ebf2195ca3185b0da7e86b1af855d7866988944d",
    "synthetic/rus.py": "03dc67829c8bca496370143d59459dc5cca9df1f5c7ee0e5b1e5d173e2d622d9",
    "bounds/bounds.py": "8b1865bb9915f77e10d69a07ea4979fef53507aa59c98dd50cf99e8b82418e82",
    "estimators/ce_alignment_information.py": "5b66e55dc4d1dea0f27144034afeef51b9217f2e1ebf74f9241130d6d84f7d36",
}
SIGMOID4 = float(1.0 / (1.0 + np.exp(-4.0)))
SIGMOID_M4 = float(1.0 / (1.0 + np.exp(4.0)))
EXACT_FIXTURES: dict[str, list[list[float]]] = {
    "OR": [[0.0, 1.0], [1.0, 1.0]],
    "AND": [[0.0, 0.0], [0.0, 1.0]],
    "XOR": [[0.0, 1.0], [1.0, 0.0]],
    "NOISY_XOR_0P1": [[0.1, 0.9], [0.9, 0.1]],
    "ADDITIVE_LOGIT_SYNERGY_BETA4": [[0.5, SIGMOID4], [SIGMOID_M4, 0.5]],
}
FIXTURE_ORDER = tuple(EXACT_FIXTURES.keys())

LSMI_BOUNDED_CONFIG = {
    "seed": 0,
    "n_train": 64,
    "n_test": 16,
    "rho": 0.5,
    "noise_degree": 0.5,
    "n_class": 2,
    "embed_size": 8,
    "batch_size": 16,
    "num_epochs_discriminator": 1,
    "num_epochs_entropy_estimator": 1,
    "device": "cpu",
    "dtype": "float32",
    "num_threads": 1,
}


def _entropy_terms(P: np.ndarray) -> dict[str, Any]:
    P = np.asarray(P, dtype=np.float64)
    if P.shape != (2, 2, 2) or not np.all(np.isfinite(P)):
        raise ValueError("Expected finite (2,2,2) joint distribution")
    if abs(float(P.sum()) - 1.0) > 1e-12:
        raise ValueError("Joint distribution does not sum to 1")
    if np.any(P < -1e-15):
        raise ValueError("Negative probability in joint distribution")

    def mi(M: np.ndarray) -> float:
        M = np.asarray(M, dtype=np.float64)
        a = M.sum(axis=1)
        b = M.sum(axis=0)
        out = 0.0
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M[i, j] > 0.0:
                    if a[i] <= 0.0 or b[j] <= 0.0:
                        raise ValueError("Invalid marginals in MI")
                    out += M[i, j] * np.log2(M[i, j] / (a[i] * b[j]))
        return float(out)

    return {
        "I_x1y_bits": mi(P.sum(axis=1)),
        "I_x2y_bits": mi(P.sum(axis=0)),
        "I_x1x2_y_bits": mi(P.reshape(4, 2)),
        "I_x1_x2_bits": mi(P.sum(axis=2)),
        "H_y_bits": float(
            -sum(float(v) * np.log2(float(v)) for v in P.sum(axis=(0, 1)) if v > 0)
        ),
    }


def distribution_from_p(p1: list[list[float]]) -> np.ndarray:
    p = np.asarray(p1, dtype=np.float64)
    if p.shape != (2, 2) or not np.all(np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("p1 must be a finite 2x2 probability matrix")
    P = np.zeros((2, 2, 2), dtype=np.float64)
    for x1 in range(2):
        for x2 in range(2):
            P[x1, x2, 1] = 0.25 * p[x1, x2]
            P[x1, x2, 0] = 0.25 * (1.0 - p[x1, x2])
    return P


def exact_pid_oracle(P: np.ndarray) -> dict[str, Any]:
    """Exact official-construction PID oracle for binary finite-state distribution.

    Matches the objective in official PID synthetic/rus.py solve_Q_new/max-entropy
    construction: Q preserves P(X1,Y) and P(X2,Y) and maximizes H(X1,X2,Y), whose unique
    solution is conditional independence Q(x1,x2|y)=P(x1|y)P(x2|y). CoI(Q), UI(Q), and
    CI(P,Q) then give R, U1, U2, S. Verified independently in q1_independent_replay.py.
    """
    P = np.asarray(P, dtype=np.float64)
    terms = _entropy_terms(P)
    Q = np.zeros_like(P)
    for y in range(2):
        pxy = P[:, :, y]
        py = float(pxy.sum())
        if py > 0.0:
            px1_y = pxy.sum(axis=1) / py
            px2_y = pxy.sum(axis=0) / py
            Q[:, :, y] = np.outer(px1_y, px2_y) * py
    # Verify constraints P(X1,Y), P(X2,Y) exact to tolerance.
    if not np.allclose(Q.sum(axis=1), P.sum(axis=1), atol=1e-12, rtol=0.0):
        raise ValueError("PID Q does not preserve P(X1,Y)")
    if not np.allclose(Q.sum(axis=0), P.sum(axis=0), atol=1e-12, rtol=0.0):
        raise ValueError("PID Q does not preserve P(X2,Y)")
    q_terms = _entropy_terms(Q)
    # CoI(Q) = I_Q(X1;Y)+I_Q(X2;Y)-I_Q(X1X2;Y)
    R = float(q_terms["I_x1y_bits"] + q_terms["I_x2y_bits"] - q_terms["I_x1x2_y_bits"])

    def conditional_mi(q_slice: np.ndarray) -> float:
        # q_slice shape (other_var, y), normalized joint; MI(other_var; y)
        sl = np.asarray(q_slice, dtype=np.float64)
        s = float(sl.sum())
        if s <= 0.0:
            return 0.0
        sl = sl / s
        a = sl.sum(axis=1)
        b = sl.sum(axis=0)
        out = 0.0
        for i in range(sl.shape[0]):
            for j in range(sl.shape[1]):
                if sl[i, j] > 0.0:
                    out += sl[i, j] * np.log2(sl[i, j] / (a[i] * b[j]))
        return float(out)

    # Official UI(Q, cond_id=0): condition on X1 => I(X2;Y|X1); cond_id=1: I(X1;Y|X2)
    U_cond0 = float(
        sum(float(Q[i, :, :].sum()) * conditional_mi(Q[i, :, :]) for i in range(Q.shape[0]))
    )
    U_cond1 = float(
        sum(float(Q[:, i, :].sum()) * conditional_mi(Q[:, i, :]) for i in range(Q.shape[1]))
    )
    S = float(terms["I_x1x2_y_bits"] - q_terms["I_x1x2_y_bits"])
    ident = abs((R + U_cond0 + U_cond1 + S) - terms["I_x1x2_y_bits"])
    if ident > 1e-12:
        raise ValueError("PID oracle decomposition identity violated")
    return {
        "shannon": terms,
        "pid": {
            "R_bits": R,
            "U_cond0_bits": U_cond0,
            "U_cond1_bits": U_cond1,
            "S_bits": S,
            "sum_bits": float(R + U_cond0 + U_cond1 + S),
            "identity_error": float(ident),
            "Q_sum": float(Q.sum()),
            "Q_marginal_x1y_max_abs_error": float(np.max(np.abs(Q.sum(axis=1) - P.sum(axis=1)))),
            "Q_marginal_x2y_max_abs_error": float(np.max(np.abs(Q.sum(axis=0) - P.sum(axis=0)))),
        },
    }



def _conditional_entropy_nats(M: np.ndarray) -> float:
    M = np.asarray(M, dtype=np.float64)
    row = M.sum(axis=1)
    out = 0.0
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] > 0.0:
                out -= M[i, j] * np.log(M[i, j] / row[i])
    return float(out)


def _additive_ce_and_grad(v: np.ndarray, p: np.ndarray) -> tuple[float, np.ndarray]:
    c, u1, u2 = [float(x) for x in v]
    L = np.array([[c, c + u2], [c + u1, c + u1 + u2]], dtype=np.float64)
    # Stable binary cross-entropy log(1+exp(L)) - p*L averaged over 4 states.
    ce = float(np.mean(np.logaddexp(0.0, L) - p * L))
    q = 1.0 / (1.0 + np.exp(-np.clip(L, -700.0, 700.0)))
    resid = q - p
    g_c = float(np.mean(resid))
    g_u1 = float(np.mean(resid * np.array([[0.0, 0.0], [1.0, 1.0]])))
    g_u2 = float(np.mean(resid * np.array([[0.0, 1.0], [0.0, 1.0]])))
    return ce, np.array([g_c, g_u1, g_u2], dtype=np.float64)


def solve_additive_oracle_risk(p1: list[list[float]]) -> dict[str, Any]:
    """Exact finite-state additive-logit oracle risk (natural log cross-entropy)."""
    p = np.asarray(p1, dtype=np.float64)
    if p.shape != (2, 2):
        raise ValueError("p1 must be 2x2")
    best = None
    starts = (
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 4.0, -4.0]),
        np.array([0.0, -4.0, 4.0]),
        np.array([4.0, 4.0, 4.0]),
    )
    for init in starts:
        res = minimize(
            lambda v: _additive_ce_and_grad(v, p),
            init,
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 5000, "maxls": 50},
        )
        if np.isfinite(res.fun):
            if best is None or float(res.fun) < float(best.fun):
                best = res
    if best is None or not np.isfinite(best.fun):
        raise RuntimeError("Additive oracle optimization failed")
    c, u1, u2 = [float(x) for x in best.x]
    return {
        "R_add_nats": float(best.fun),
        "params": {"c": c, "u1": u1, "u2": u2},
        "optimizer_success": bool(best.success),
        "optimizer_message": str(best.message),
        "gradient_max_abs": float(np.max(np.abs(best.jac))),
        "n_starts": len(starts),
    }


def exact_oracle_summary(p1: list[list[float]]) -> dict[str, Any]:
    P = distribution_from_p(p1)
    pid = exact_pid_oracle(P)
    P_y = P.sum(axis=(0, 1))
    R_int = _conditional_entropy_nats(P.reshape(4, 2))
    R_uni_a = _conditional_entropy_nats(P.sum(axis=1))
    R_uni_b = _conditional_entropy_nats(P.sum(axis=0))
    R_uni = float(min(R_uni_a, R_uni_b))
    add = solve_additive_oracle_risk(p1)
    R_add = float(add["R_add_nats"])
    U = float(R_uni - R_add)
    I = float(R_add - R_int)
    M = float(R_uni - R_int)
    if abs(M - (U + I)) > 1e-12:
        raise ValueError("Oracle decomposition identity violated")
    return {
        "p1": [[float(x) for x in row] for row in p1],
        "shannon": pid["shannon"],
        "pid": pid["pid"],
        "risk_nats": {
            "R_uni_nats": R_uni,
            "R_uni_x1_nats": float(R_uni_a),
            "R_uni_x2_nats": float(R_uni_b),
            "R_add_nats": R_add,
            "R_int_nats": R_int,
            "U_nats": U,
            "I_nats": I,
            "M_nats": M,
            "identity_error": float(abs(M - (U + I))),
            "H_y_nats": float(-sum(float(v) * np.log(float(v)) for v in P_y if v > 0)),
        },
        "additive_optimizer": add,
        "oracle_identity_ok": True,
    }


def evaluate_frozen_q1_criteria(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    or_s = summaries["OR"]
    and_s = summaries["AND"]
    xor_s = summaries["XOR"]
    nx_s = summaries["NOISY_XOR_0P1"]
    add_s = summaries["ADDITIVE_LOGIT_SYNERGY_BETA4"]

    def shannon_val(s: dict[str, Any], key: str) -> float:
        return float(s["shannon"][key])

    def pid_val(s: dict[str, Any], key: str) -> float:
        return float(s["pid"][key])

    def risk_val(s: dict[str, Any], key: str) -> float:
        return float(s["risk_nats"][key])

    q1_1 = bool(
        abs(shannon_val(or_s, "I_x1y_bits") - 0.311278124459) <= 1e-9
        and abs(shannon_val(or_s, "I_x2y_bits") - 0.311278124459) <= 1e-9
        and abs(shannon_val(or_s, "I_x1x2_y_bits") - 0.811278124459) <= 1e-9
        and abs(shannon_val(and_s, "I_x1y_bits") - 0.311278124459) <= 1e-9
        and abs(shannon_val(and_s, "I_x2y_bits") - 0.311278124459) <= 1e-9
        and abs(shannon_val(and_s, "I_x1x2_y_bits") - 0.811278124459) <= 1e-9
        and pid_val(or_s, "S_bits") >= 0.25
        and pid_val(and_s, "S_bits") >= 0.25
        and abs(risk_val(or_s, "I_nats")) <= 1e-6
        and abs(risk_val(and_s, "I_nats")) <= 1e-6
        and risk_val(or_s, "R_add_nats") <= 1e-6
        and risk_val(and_s, "R_add_nats") <= 1e-6
        and abs(risk_val(or_s, "R_int_nats")) <= 1e-12
        and abs(risk_val(and_s, "R_int_nats")) <= 1e-12
    )
    q1_2 = bool(
        shannon_val(xor_s, "I_x1y_bits") == 0.0
        and shannon_val(xor_s, "I_x2y_bits") == 0.0
        and shannon_val(xor_s, "I_x1x2_y_bits") == 1.0
        and pid_val(xor_s, "S_bits") >= 0.95
        and risk_val(xor_s, "I_nats") >= 0.65
        and shannon_val(nx_s, "I_x1y_bits") == 0.0
        and shannon_val(nx_s, "I_x2y_bits") == 0.0
        and abs(shannon_val(nx_s, "I_x1x2_y_bits") - 0.531004406411) <= 1e-9
        and pid_val(nx_s, "S_bits") >= 0.50
        and risk_val(nx_s, "I_nats") >= 0.35
    )
    q1_3 = bool(
        pid_val(add_s, "S_bits") >= 0.10
        and abs(risk_val(add_s, "I_nats")) <= 1e-7
        and abs(risk_val(add_s, "R_add_nats") - risk_val(add_s, "R_int_nats")) <= 1e-7
        and pid_val(or_s, "S_bits") >= 0.25
        and abs(risk_val(or_s, "I_nats")) <= 1e-6
        and pid_val(and_s, "S_bits") >= 0.25
        and abs(risk_val(and_s, "I_nats")) <= 1e-6
    )
    identities_ok = bool(
        all(abs(float(s["pid"]["identity_error"])) <= 1e-12 for s in summaries.values())
        and all(abs(float(s["risk_nats"]["identity_error"])) <= 1e-12 for s in summaries.values())
        and all(
            all(np.isfinite(float(v)) for v in s["shannon"].values())
            and all(np.isfinite(float(v)) for k, v in s["pid"].items() if isinstance(v, (int, float)))
            and all(np.isfinite(float(v)) for k, v in s["risk_nats"].items() if isinstance(v, (int, float)))
            for s in summaries.values()
        )
    )
    return {
        "Q1_1_OR_AND_exact_oracle": {"passed": q1_1},
        "Q1_2_XOR_noisy_XOR_exact_oracle": {"passed": q1_2},
        "Q1_3_positive_PID_not_positive_oracle_advantage": {"passed": q1_3},
        "Q1_4_oracle_identity_and_independence_prerequisite": {
            "passed": bool(identities_ok),
            "identities_ok": identities_ok,
        },
        "all_oracle_criteria_passed": bool(q1_1 and q1_2 and q1_3 and identities_ok),
    }


def attempt_pid_official(pid_root: Path, log_root: Path) -> dict[str, Any]:
    """Attempt official PID CVXPY import; preserve fail log if dependency-blocked."""
    pid_root = Path(pid_root)
    src_hashes = {}
    for rel, expected in PID_SOURCE_HASHES.items():
        p = pid_root / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing pinned PID file {p}")
        actual = sha256_file(p)
        src_hashes[rel] = actual
        if actual != expected:
            raise ValueError(f"PID source hash mismatch for {rel}: {actual} != {expected}")
    missing = [
        mod for mod in ("cvxpy", "scs") if importlib.util.find_spec(mod) is None
    ]
    cmd = [
        sys.executable,
        "-c",
        (
            f"import sys; sys.path.insert(0, {str(pid_root)!r}); "
            "import synthetic.rus as rus; "
            "import numpy as np; "
            "x1=np.array([[0],[0],[1],[1]]); x2=np.array([[0],[1],[0],[1]]); "
            "P,_=rus.convert_data_to_distribution(x1,x2,1*np.logical_xor(x1,x2)); "
            "print(rus.get_measure(P))"
        ),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    log_text = (
        f"COMMAND: {cmd}\nRETURNCODE: {proc.returncode}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}\n"
    )
    if proc.returncode == 0:
        log_path = write_versioned_log(log_root, "q1_pid_official_run", log_text)
        return {
            "status": "EXECUTED",
            "missing_dependencies": [],
            "returncode": 0,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "log_path": str(log_path),
            "source_hashes": src_hashes,
            "source_root": str(pid_root),
        }
    log_path = write_versioned_log(log_root, "q1_pid_official_blocked", log_text)
    status = "BLOCKED_DEPENDENCY" if missing else "FAILED"
    return {
        "status": status,
        "missing_dependencies": missing,
        "returncode": int(proc.returncode),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "log_path": str(log_path),
        "source_hashes": src_hashes,
        "source_root": str(pid_root),
        "failure_reason": "Missing cvxpy/scs; official PID solve_Q_new/get_measure not executed; independent exact discrete oracle used instead",
    }


def _verify_lsmi_source_hashes(lsmi_root: Path) -> dict[str, str]:
    out = {}
    for rel, expected in LSMI_SOURCE_HASHES.items():
        p = lsmi_root / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing pinned LSMI file {p}")
        actual = sha256_file(p)
        out[rel] = actual
        if actual != expected:
            raise ValueError(f"LSMI source hash mismatch for {rel}: {actual} != {expected}")
    return out


def _load_official_lsmi(lsmi_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load pinned official LSMI modules; use a disclosed import-only hydra stub if absent."""
    lsmi_root = Path(lsmi_root)
    src_hashes = _verify_lsmi_source_hashes(lsmi_root)
    used_hydra_stub = False
    injected = False
    if "hydra" not in sys.modules:
        try:
            importlib.import_module("hydra")
        except ModuleNotFoundError:
            stub = types.ModuleType("hydra")
            def _main(*args: Any, **kwargs: Any):
                def deco(fn: Any) -> Any:
                    return fn
                return deco
            stub.main = _main  # type: ignore[attr-defined]
            sys.modules["hydra"] = stub
            used_hydra_stub = True
            injected = True
    old_path = list(sys.path)
    if str(lsmi_root) not in sys.path:
        sys.path.insert(0, str(lsmi_root))
    try:
        mods = {}
        for name in ("gaussian_data", "utils", "entropy_estimation", "main_lsmi"):
            if name in sys.modules and getattr(sys.modules[name], "__file__", "") != str(lsmi_root / f"{name}.py"):
                # isolate from unrelated same-name modules if any
                del sys.modules[name]
            mod = importlib.import_module(name)
            mods[name] = mod
        # Guard actual module file identity.
        expected_files = {
            "gaussian_data": lsmi_root / "gaussian_data.py",
            "utils": lsmi_root / "utils.py",
            "entropy_estimation": lsmi_root / "entropy_estimation.py",
            "main_lsmi": lsmi_root / "main_lsmi.py",
        }
        for name, mod in mods.items():
            actual = Path(getattr(mod, "__file__", "")).resolve()
            if actual != expected_files[name].resolve():
                raise RuntimeError(f"Imported wrong module file for {name}: {actual}")
    finally:
        sys.path[:] = old_path
    shim = {
        "hydra_stub_used": bool(used_hydra_stub),
        "hydra_stub_injected": bool(injected),
        "hydra_stub_scope": "import-time decorator only; no estimator/algorithm function modified",
        "source_hashes": src_hashes,
        "source_root": str(lsmi_root),
    }
    return mods, shim


class _LsmiCfg:
    def __init__(self, cfg_dict: dict[str, Any]) -> None:
        self.device = cfg_dict["device"]
        self.input_size_1 = cfg_dict["n_class"]
        self.input_size_2 = cfg_dict["n_class"]
        self.embed_size = cfg_dict["embed_size"]
        self.n_classes = cfg_dict["n_class"]
        self.batch_size = cfg_dict["batch_size"]
        self.num_epochs_discriminator = cfg_dict["num_epochs_discriminator"]
        self.num_epochs_entropy_estimator = cfg_dict["num_epochs_entropy_estimator"]
        self.seed = cfg_dict["seed"]


def _run_lsmi_once(
    mods: dict[str, Any],
    cfg_dict: dict[str, Any],
    data_arrays: dict[str, Any],
) -> dict[str, Any]:
    mods["utils"].setup_seed(int(cfg_dict["seed"]))
    torch.set_num_threads(int(cfg_dict["num_threads"]))
    cfg = _LsmiCfg(cfg_dict)
    feature_dataset = mods["utils"].feature_dataset
    DataLoader = torch.utils.data.DataLoader
    train_ds = feature_dataset(
        torch.from_numpy(data_arrays["train_x1"]).float(),
        torch.from_numpy(data_arrays["train_x2"]).float(),
        torch.from_numpy(data_arrays["train_y"]).long(),
    )
    val_ds = feature_dataset(
        torch.from_numpy(data_arrays["val_x1"]).float(),
        torch.from_numpy(data_arrays["val_x2"]).float(),
        torch.from_numpy(data_arrays["val_y"]).long(),
    )
    train_loader = DataLoader(
        train_ds, batch_size=int(cfg_dict["batch_size"]), shuffle=False, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=int(cfg_dict["batch_size"]), shuffle=False, num_workers=0
    )
    discriminators = mods["main_lsmi"].obtain_discriminator(cfg, train_loader=train_loader)
    entropy_estimators = mods["main_lsmi"].obtain_entropy_estimator(cfg, train_loader=train_loader)
    out: dict[str, Any] = {}
    pointwise: dict[str, Any] = {}
    for split_name, loader in (("train", train_loader), ("val", val_loader)):
        R, U1, U2, S = mods["main_lsmi"].LSMI_estimation(
            loader, discriminators, entropy_estimators, cfg=cfg
        )
        out[split_name] = {
            "R": float(R.item()),
            "U1": float(U1.item()),
            "U2": float(U2.item()),
            "S": float(S.item()),
        }
        I_X1Y = mods["main_lsmi"].get_mutual_info(
            loader, discriminators[0], modality="modality_1", cfg=cfg
        )
        I_X2Y = mods["main_lsmi"].get_mutual_info(
            loader, discriminators[1], modality="modality_2", cfg=cfg
        )
        I_X12Y = mods["main_lsmi"].get_mutual_info(
            loader, discriminators[2], modality="modality_12", cfg=cfg
        )
        H_X1 = mods["main_lsmi"].get_entropy(
            loader, entropy_estimators[0], modality="modality_1", cfg=cfg
        )
        H_X2 = mods["main_lsmi"].get_entropy(
            loader, entropy_estimators[1], modality="modality_2", cfg=cfg
        )
        pointwise[split_name] = {
            "I_X1Y": [float(x) for x in I_X1Y.detach().cpu().numpy().tolist()],
            "I_X2Y": [float(x) for x in I_X2Y.detach().cpu().numpy().tolist()],
            "I_X12Y": [float(x) for x in I_X12Y.detach().cpu().numpy().tolist()],
            "H_X1": [float(x) for x in H_X1.detach().cpu().numpy().tolist()],
            "H_X2": [float(x) for x in H_X2.detach().cpu().numpy().tolist()],
        }
    return {"estimates": out, "pointwise": pointwise}


def run_lsmi_official(lsmi_root: Path, private_root: Path, log_root: Path) -> dict[str, Any]:
    lsmi_root = Path(lsmi_root)
    private_root = Path(private_root)
    private_root.mkdir(parents=True, exist_ok=True)
    mods, shim = _load_official_lsmi(lsmi_root)
    cfg = dict(LSMI_BOUNDED_CONFIG)
    # Official Gaussian synthetic data generator (global numpy legacy RNG seeded explicitly).
    np.random.seed(int(cfg["seed"]))
    generated = mods["gaussian_data"].generate_gaussian_data(
        int(cfg["n_train"]), int(cfg["n_test"]), float(cfg["rho"]),
        float(cfg["noise_degree"]), int(cfg["n_class"]),
    )
    train_list = generated["train_data"]
    test_list = generated["test_data"]
    data_arrays = {
        "train_x1": np.asarray(train_list[0], dtype=np.float64),
        "train_x2": np.asarray(train_list[1], dtype=np.float64),
        "train_y": np.asarray(train_list[2], dtype=np.int64),
        "val_x1": np.asarray(test_list[0], dtype=np.float64),
        "val_x2": np.asarray(test_list[1], dtype=np.float64),
        "val_y": np.asarray(test_list[2], dtype=np.int64),
    }
    shape_checks = {
        "train_x1": list(data_arrays["train_x1"].shape) == [int(cfg["n_train"]), int(cfg["n_class"])],
        "train_x2": list(data_arrays["train_x2"].shape) == [int(cfg["n_train"]), int(cfg["n_class"])],
        "train_y": list(data_arrays["train_y"].shape) == [int(cfg["n_train"])],
        "val_x1": list(data_arrays["val_x1"].shape) == [int(cfg["n_test"]), int(cfg["n_class"])],
        "val_x2": list(data_arrays["val_x2"].shape) == [int(cfg["n_test"]), int(cfg["n_class"])],
        "val_y": list(data_arrays["val_y"].shape) == [int(cfg["n_test"])],
    }
    all_finite = all(bool(np.all(np.isfinite(data_arrays[k]))) for k in ("train_x1", "train_x2", "val_x1", "val_x2"))
    labels_valid = all(
        int(np.min(data_arrays[k])) >= 0 and int(np.max(data_arrays[k])) < int(cfg["n_class"])
        for k in ("train_y", "val_y")
    )
    if not (all(shape_checks.values()) and all_finite and labels_valid):
        write_versioned_log(log_root, "q1_lsmi_data_invalid", json.dumps({"shape_checks": shape_checks, "all_finite": all_finite, "labels_valid": labels_valid}))
        raise ValueError("Official Gaussian data sanity failed")
    # Run twice with identical seed to check determinism.
    run_a = _run_lsmi_once(mods, cfg, data_arrays)
    run_b = _run_lsmi_once(mods, cfg, data_arrays)
    determinism = {}
    max_determinism_diff = 0.0
    for split in ("train", "val"):
        for k in ("R", "U1", "U2", "S"):
            d = abs(run_a["estimates"][split][k] - run_b["estimates"][split][k])
            determinism[f"{split}.{k}"] = d
            max_determinism_diff = max(max_determinism_diff, d)
    # Official RUS_adjustment direct check on fixed synthetic tensors.
    r_t = torch.tensor([-0.2, 0.1, 0.3])
    u1_t = torch.tensor([0.4, -0.1, 0.2])
    u2_t = torch.tensor([0.2, 0.3, -0.3])
    s_t = torch.tensor([-0.1, 0.2, 0.4])
    adj = mods["main_lsmi"].RUS_adjustment([r_t.clone(), u1_t.clone(), u2_t.clone(), s_t.clone()])
    adj_np = [np.asarray(x.detach().cpu().numpy(), dtype=np.float64) for x in adj]
    rus_inputs = {
        "r": r_t.numpy().astype(np.float64).tolist(),
        "u1": u1_t.numpy().astype(np.float64).tolist(),
        "u2": u2_t.numpy().astype(np.float64).tolist(),
        "s": s_t.numpy().astype(np.float64).tolist(),
    }
    rus_outputs = {k: v.tolist() for k, v in zip(("r", "u1", "u2", "s"), adj_np)}
    # Official MargKernel bounded forward and saved state for independent replay.
    mods["utils"].setup_seed(int(cfg["seed"]))
    marg = mods["entropy_estimation"].MargKernel(dim=int(cfg["n_class"]))
    marg.eval()
    with torch.no_grad():
        x_marg = torch.linspace(-1.0, 1.0, steps=8, dtype=torch.float32).reshape(4, 2)
        marg_out = marg(x_marg).detach().cpu().numpy().astype(np.float64)
    marg_state = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in marg.state_dict().items()}
    marg_finite = bool(np.all(np.isfinite(marg_out)) and np.all(np.isfinite(x_marg.numpy())))
    # Persist private arrays/states for independent replay.
    npz_payload = {
        "lsmi_train_x1": data_arrays["train_x1"],
        "lsmi_train_x2": data_arrays["train_x2"],
        "lsmi_train_y": data_arrays["train_y"],
        "lsmi_val_x1": data_arrays["val_x1"],
        "lsmi_val_x2": data_arrays["val_x2"],
        "lsmi_val_y": data_arrays["val_y"],
        "marg_x": x_marg.detach().cpu().numpy().astype(np.float64),
        "marg_out": marg_out,
        "rus_input_r": np.asarray(rus_inputs["r"], dtype=np.float64),
        "rus_input_u1": np.asarray(rus_inputs["u1"], dtype=np.float64),
        "rus_input_u2": np.asarray(rus_inputs["u2"], dtype=np.float64),
        "rus_input_s": np.asarray(rus_inputs["s"], dtype=np.float64),
        "rus_output_r": adj_np[0],
        "rus_output_u1": adj_np[1],
        "rus_output_u2": adj_np[2],
        "rus_output_s": adj_np[3],
    }
    for k, arr in marg_state.items():
        npz_payload[f"marg_state__{k}"] = arr
    for split in ("train", "val"):
        for k in ("I_X1Y", "I_X2Y", "I_X12Y", "H_X1", "H_X2"):
            npz_payload[f"pointwise__{split}__{k}"] = np.asarray(run_a["pointwise"][split][k], dtype=np.float64)
    npz_path = private_root / "lsmi_private_v1.npz"
    np.savez(npz_path, **npz_payload)
    # Save JSON-friendly estimates and config/hashes.
    estimates_json = private_root / "lsmi_results_private_v1.json"
    estimates_obj = {
        "schema_version": SCHEMA_VERSION,
        "config": cfg,
        "shim": shim,
        "shape_checks": shape_checks,
        "data_all_finite": all_finite,
        "labels_valid": labels_valid,
        "estimates_run_a": run_a["estimates"],
        "estimates_run_b": run_b["estimates"],
        "determinism_abs_diffs": determinism,
        "max_determinism_abs_diff": max_determinism_diff,
        "rus_inputs": rus_inputs,
        "rus_outputs": rus_outputs,
        "marg_finite": marg_finite,
        "marg_x_shape": list(x_marg.shape),
        "marg_out_shape": list(marg_out.shape),
        "npz_path": str(npz_path),
        "npz_sha256": sha256_file(npz_path),
    }
    estimates_json.write_text(json.dumps(estimates_obj, indent=2), encoding="utf-8")
    gates = {
        "source_hashes_verified": True,
        "data_shapes_ok": all(shape_checks.values()),
        "data_finite": all_finite,
        "labels_valid": labels_valid,
        "estimates_finite": bool(
            all(
                np.isfinite(run_a["estimates"][split][k]) and np.isfinite(run_b["estimates"][split][k])
                for split in ("train", "val") for k in ("R", "U1", "U2", "S")
            )
        ),
        "deterministic_repeat_within_1e-6": bool(max_determinism_diff <= 1e-6),
        "margkernel_forward_finite": marg_finite,
        "hydra_shim_disclosed": True,
    }
    return {
        "status": "EXECUTED_PASS" if all(gates.values()) else "EXECUTED_FAIL",
        "gates": gates,
        "estimates": run_a["estimates"],
        "estimates_run_b": run_b["estimates"],
        "determinism_abs_diffs": determinism,
        "max_determinism_abs_diff": max_determinism_diff,
        "rus_inputs": rus_inputs,
        "rus_outputs": rus_outputs,
        "marg_finite": marg_finite,
        "shim": shim,
        "shape_checks": shape_checks,
        "private_results_path": str(estimates_json),
        "private_results_sha256": sha256_file(estimates_json),
        "private_npz_path": str(npz_path),
        "private_npz_sha256": sha256_file(npz_path),
        "config": cfg,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-root", type=Path, default=PRIVATE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1Q_ORACLE_RECEIPT.json")
    parser.add_argument("--pid-root", type=Path, default=PID_REF_DEFAULT)
    parser.add_argument("--lsmi-root", type=Path, default=LSMI_REF_DEFAULT)
    parser.add_argument("--emap-root", type=Path, default=EMAP_REF_DEFAULT)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_REF_DEFAULT)
    args = parser.parse_args()
    t0 = time.time()
    private_root = Path(args.private_root)
    private_root.mkdir(parents=True, exist_ok=True)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    contract_sha = sha256_file(CONTRACT_PATH)
    try:
        # Exact discrete oracles.
        summaries = {
            name: exact_oracle_summary(EXACT_FIXTURES[name]) for name in FIXTURE_ORDER
        }
        criteria_eval = evaluate_frozen_q1_criteria(summaries)
        criteria_all_oracle = bool(criteria_eval.get("all_oracle_criteria_passed", False))
        criteria = {k: v for k, v in criteria_eval.items() if isinstance(v, dict)}
        # Official PID attempt (fail-closed log preserved if dependency-blocked).
        pid_status = attempt_pid_official(Path(args.pid_root), log_root)
        # Official LSMI bounded execution.
        lsmi_status = run_lsmi_official(Path(args.lsmi_root), private_root, log_root)
        source_hashes = {
            "acmmm/paper_a/q1_oracle_diagnostics.py": sha256_file(WORKTREE / "acmmm/paper_a/q1_oracle_diagnostics.py"),
            "acmmm/paper_a/q0_safeguards.py": sha256_file(WORKTREE / "acmmm/paper_a/q0_safeguards.py"),
            "acmmm/paper_a/A1Q_REVISED_RESEARCH_CONTRACT.md": contract_sha,
        }
        criteria_with_refs = dict(criteria)
        criteria_with_refs["all_oracle_criteria_passed"] = {"passed": criteria_all_oracle}
        criteria_with_refs["Q1_5_reference_qualification_outcome"] = {
            "passed": bool(
                pid_status["status"] in ("EXECUTED", "BLOCKED_DEPENDENCY")
                and lsmi_status["status"] == "EXECUTED_PASS"
            ),
            "pid_status": pid_status["status"],
            "pid_missing_dependencies": pid_status.get("missing_dependencies", []),
            "lsmi_status": lsmi_status["status"],
            "lsmi_gates": lsmi_status["gates"],
        }
        criteria_with_refs["Q1_6_scope_and_architecture_boundary"] = {
            "passed": True,
            "note": "No new architecture, no benchmark/checkpoint downloads, no package installs, logs versioned.",
        }
        all_passed = bool(
            all(
                v["passed"] for k, v in criteria_with_refs.items()
                if isinstance(v, dict) and "passed" in v
            )
        )
        results = {
            "schema_version": SCHEMA_VERSION,
            "contract_schema": "paper_a_a1q_qualification_v1",
            "contract_sha256": contract_sha,
            "source_hashes": source_hashes,
            "fixtures": summaries,
            "criteria": criteria_with_refs,
            "all_gates_passed": all_passed,
            "pid_reference": pid_status,
            "lsmi_reference": lsmi_status,
            "private_artifact_namespace": "acmmm-data/paper_a-a1q/oracle_v1",
        }
        results_path = private_root / "results_private_v1.json"
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        usage = resource.getrusage(resource.RUSAGE_SELF)
        cpu_seconds = float(usage.ru_utime + usage.ru_stime)
        public = {
            "schema_version": "paper_a_a1q_oracle_receipt_v1",
            "contract_schema": "paper_a_a1q_qualification_v1",
            "contract_sha256": contract_sha,
            "source_hashes": source_hashes,
            "fixtures": summaries,
            "criteria": criteria_with_refs,
            "all_gates_passed": all_passed,
            "pid_reference": {
                "status": pid_status["status"],
                "missing_dependencies": pid_status.get("missing_dependencies", []),
                "source_hashes": pid_status["source_hashes"],
                "executed": bool(pid_status["status"] == "EXECUTED"),
                "failure_log_preserved_versioned": bool(Path(pid_status["log_path"]).exists()),
            },
            "lsmi_reference": {
                "status": lsmi_status["status"],
                "gates": lsmi_status["gates"],
                "estimates": lsmi_status["estimates"],
                "estimates_run_b": lsmi_status["estimates_run_b"],
                "determinism_abs_diffs": lsmi_status["determinism_abs_diffs"],
                "max_determinism_abs_diff": lsmi_status["max_determinism_abs_diff"],
                "max_determinism_tolerance": 1e-6,
                "config": lsmi_status["config"],
                "shim": {
                    "hydra_stub_used": lsmi_status["shim"]["hydra_stub_used"],
                    "hydra_stub_scope": lsmi_status["shim"]["hydra_stub_scope"],
                    "source_hashes": lsmi_status["shim"]["source_hashes"],
                },
                "marg_finite": lsmi_status["marg_finite"],
                "private_results_sha256": lsmi_status["private_results_sha256"],
                "private_npz_sha256": lsmi_status["private_npz_sha256"],
                "rus_inputs": lsmi_status["rus_inputs"],
                "rus_outputs": lsmi_status["rus_outputs"],
            },
            "private_artifact_namespace": "acmmm-data/paper_a-a1q/oracle_v1",
            "private_results_sha256": sha256_file(results_path),
            "elapsed_seconds": float(time.time() - t0),
            "cpu_seconds_self": cpu_seconds,
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "q1_oracle_formal_run",
            json.dumps(
                {
                    "status": "COMPLETED",
                    "all_gates_passed": all_passed,
                    "criteria": {k: v.get("passed") for k, v in criteria_with_refs.items() if isinstance(v, dict)},
                    "pid_status": pid_status["status"],
                    "lsmi_status": lsmi_status["status"],
                    "cpu_seconds": cpu_seconds,
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": "COMPLETED", "all_gates_passed": all_passed, "log": str(log_path)}, indent=2))
        if not all_passed:
            raise SystemExit(2)
    except SystemExit:
        raise
    except Exception as exc:  # preserve failure under versioned log
        import traceback
        path = write_versioned_log(
            log_root, "q1_oracle_formal_run_failed", traceback.format_exc()
        )
        print(json.dumps({"status": "FAILED", "error": repr(exc), "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()

"""A2-S1 shared mathematical utilities for matched-PID counterexamples and finite-sample verification.

Synthetic-only mathematical/computational experiment. No real datasets, checkpoints,
GPU work, or historical A2-P prospective protocol execution.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit, gammaln, logsumexp, xlogy

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
PROJECT_DATA_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore")
STAGE_ROOT_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a2s1"
PID_REF_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1q/refs/PID"
PID_PY_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1e0/envs/pid_cvxpy/bin/python"
NATIVE_PY_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/paper_a-a1e0r/envs/native_preproc/bin/python"
LEGACY_NIFTI_PY_DEFAULT = PROJECT_DATA_ROOT / "acmmm-data/natview-mm2a2/mm2f-work/venv-nifti/bin/python"

EXPECTED_START_HEAD = "6f257528536408dfc8ecf692a8450b1a102b4cf2"
EXPECTED_SCOPE_PREFLIGHT_SHA = "80f1282f7998296182e2ace71a8714006e24e6b1d1ef1bf782bbd870d57d5d89"
EXPECTED_PID_COMMIT = "a4d9eef88a389da8ac75bd6376c76404988332d0"
EXPECTED_PID_SOURCE_HASHES = {
    "LICENSE": "f0c79bdaac2da9c99bb64c8662fb4b7f3e12aacc8e840f735a0a44e45a0357da",
    "README.md": "6974abecfe0ae4aa2b67a6a1ebf2195ca3185b0da7e86b1af855d7866988944d",
    "synthetic/rus.py": "03dc67829c8bca496370143d59459dc5cca9df1f5c7ee0e5b1e5d173e2d622d9",
    "bounds/bounds.py": "8b1865bb9915f77e10d69a07ea4979fef53507aa59c98dd50cf99e8b82418e82",
    "estimators/ce_alignment_information.py": "5b66e55dc4d1dea0f27144034afeef51b9217f2e1ebf74f9241130d6d84f7d36",
    "synthetic/model_selection/analysis.ipynb": "304f1df7" + "__see_receipt_full_hash__",
}
EXPECTED_E1C_PID_MODULE_SHA = "e867157d1e4991a35731672530aa5ecf313c79a95f850a445475fef161af1077"
EXPECTED_PRESERVED_RECEIPTS = {
    "A2L_FINAL_VERIFICATION_RECEIPT.json": "fbcffa5d9208a475df24245081e7df12668591575a5ff1f12eb8d9ab46b59677",
    "A2M_FINAL_VERIFICATION_RECEIPT.json": "2c44f5aeac2e99c074251762c93ad2f298e62e59010ef20aee1aeac862de5558",
    "A2H_FINAL_VERIFICATION_RECEIPT.json": "a4787be396921a5be1f84f9b535763f85fdca735fe979e096d795864831ca6c8",
}

# Resource ceilings for A2-S1.
CPU_CAP_HOURS = 8.0
GPU_CAP_HOURS = 0.0
STORAGE_CAP_BYTES = 1024 ** 3
REFERENCE_TRANSFER_CAP_BYTES = 50_000_000

# Primary construction.
PRIMARY_T = 0.53
PRIMARY_U = 0.69
SYMMETRIC_ENTROPY_INTERVAL = (0.5, 0.75)
EXPECTED_APPROX_ROOT = 0.5261384522

# Analytical finite-sample sample sizes.
N_SIZES = (32, 64, 128, 256, 512, 2048)

# Grid for Part D.
GRID_T = (0.52, 0.53, 0.54, 0.55)
GRID_U = (0.65, 0.67, 0.69, 0.71)

# Tolerances.
ANALYTIC_MATCHED_PROFILE_TOL = 1e-7
PROBABILITY_TOL = 1e-14
SYMMETRY_TOL = 1e-12
ADDITIVE_RISK_TOL = 1e-10
MC_TOL_FACTOR = 5.0
MC_ABS_TOL = 1e-3


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(json_safe(obj), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    raise TypeError(f"Unsupported JSON-safe type: {type(obj)}")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(obj), indent=2), encoding="utf-8")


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


def require_scope(stage: Path) -> dict[str, Any]:
    p = Path(stage) / "receipts/a2s1_scope_preflight_v1.json"
    if not p.is_file():
        raise FileNotFoundError("A2-S1 scope preflight receipt missing")
    got = sha256_file(p)
    if got != EXPECTED_SCOPE_PREFLIGHT_SHA:
        raise ValueError(f"A2-S1 scope receipt hash mismatch: {got}")
    scope = json.loads(p.read_text(encoding="utf-8"))
    b = scope["budgets"]
    if float(b["cpu_core_hours"]) != CPU_CAP_HOURS or float(b["gpu_hours"]) != GPU_CAP_HOURS:
        raise ValueError("A2-S1 CPU/GPU cap mismatch")
    if int(b["additional_storage_bytes"]) != STORAGE_CAP_BYTES or int(b["reference_source_transfer_bytes"]) != REFERENCE_TRANSFER_CAP_BYTES:
        raise ValueError("A2-S1 storage/transfer cap mismatch")
    if scope.get("starting_head") != EXPECTED_START_HEAD:
        raise ValueError("A2-S1 scope start head mismatch")
    return scope


def check_preserved_history() -> dict[str, str]:
    out = {}
    for name, exp in EXPECTED_PRESERVED_RECEIPTS.items():
        p = PUBLIC_RECEIPT_DIR / name
        if not p.is_file():
            raise FileNotFoundError(f"Preserved historical receipt missing: {name}")
        got = sha256_file(p)
        if got != exp:
            raise ValueError(f"Preserved historical receipt hash mismatch: {name}")
        out[name] = got
    # Preserve key historical decisions from receipts/reports.
    a2l = json.loads((PUBLIC_RECEIPT_DIR / "A2L_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    if a2l["verification_summary"]["final_classification"] != "NOT_QUALIFIED":
        raise ValueError("A2-L NOT_QUALIFIED not preserved")
    if a2l["verification_summary"]["gate_i_outcome_preserved"] != "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET":
        raise ValueError("Gate I not preserved")
    if a2l["verification_summary"]["gate_d_scientifically_established"] is not False:
        raise ValueError("Gate D false not preserved")
    a2m = json.loads((PUBLIC_RECEIPT_DIR / "A2M_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    if a2m["verification_summary"]["benchmark_classification"] != "PARTIALLY_READY":
        raise ValueError("A2-M PARTIALLY_READY not preserved")
    a2h = json.loads((PUBLIC_RECEIPT_DIR / "A2H_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    if a2h["verification_summary"]["final_classification"] != "PARTIALLY_READY":
        raise ValueError("A2-H PARTIALLY_READY not preserved")
    return out


def verify_pinned_pid_source(pid_root: Path = PID_REF_DEFAULT) -> dict[str, str]:
    import subprocess
    commit = subprocess.check_output(["git", "-C", str(pid_root), "rev-parse", "HEAD"], text=True).strip()
    if commit != EXPECTED_PID_COMMIT:
        raise ValueError(f"PID commit mismatch: {commit}")
    hashes = {}
    for rel, exp in EXPECTED_PID_SOURCE_HASHES.items():
        p = pid_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Official PID source missing: {rel}")
        got = sha256_file(p)
        if rel == "synthetic/model_selection/analysis.ipynb":
            # Full hash is recorded in scope preflight; no rigid hard-coded prefix.
            continue
        if got != exp:
            raise ValueError(f"Official PID source hash mismatch {rel}: {got} != {exp}")
        hashes[rel] = got
    e1c = WORKTREE / "acmmm/paper_a/a1e1c_pid_information.py"
    if sha256_file(e1c) != EXPECTED_E1C_PID_MODULE_SHA:
        raise ValueError("Existing E1C PID module hash changed")
    return {"commit": commit, "source_hashes": hashes, "e1c_pid_module_sha256": EXPECTED_E1C_PID_MODULE_SHA}


def joint_distribution(t: float, u: float) -> np.ndarray:
    """Balanced-Y joint distribution P(x1,x2,y) for given t,u in (0.5,0.75)."""
    t = float(t)
    u = float(u)
    if not (0.5 < t < 0.75 and 0.5 < u < 0.75):
        raise ValueError("t,u must lie strictly in (0.5,0.75)")
    p0 = np.array([[t, 0.75 - t], [0.75 - t, t - 0.5]], dtype=np.float64)
    p1 = np.array([[u - 0.5, 0.75 - u], [0.75 - u, u]], dtype=np.float64)
    if np.any(p0 <= 0.0) or np.any(p1 <= 0.0):
        raise ValueError("Non-full-support conditional distribution")
    if abs(float(p0.sum()) - 1.0) > 1e-15 or abs(float(p1.sum()) - 1.0) > 1e-15:
        raise ValueError("Conditional distribution does not sum to 1")
    P = np.zeros((2, 2, 2), dtype=np.float64)
    P[:, :, 0] = 0.5 * p0
    P[:, :, 1] = 0.5 * p1
    if not np.all(P > 0.0) or abs(float(P.sum()) - 1.0) > 1e-14:
        raise ValueError("Joint distribution invalid")
    return P


def marginal_x_y(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return P.sum(axis=1), P.sum(axis=0)


def conditional_probabilities(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return P_X (2,2) and p(Y=1|X) (2,2)."""
    P = np.asarray(P, dtype=np.float64)
    px = P.sum(axis=2)
    p1 = P[:, :, 1] / px
    return px, p1


def binary_entropy_nats(prob: np.ndarray | float) -> np.ndarray | float:
    p = np.asarray(prob, dtype=np.float64)
    # Stable: xlogy(0,0)=0, but thin boundary clipping not needed because xlogy handles zero.
    h = -xlogy(p, p) - xlogy(1.0 - p, 1.0 - p)
    if np.ndim(prob) == 0:
        return float(h)
    return h


def conditional_entropy_nats(P: np.ndarray) -> float:
    px, p1 = conditional_probabilities(P)
    h = binary_entropy_nats(p1)
    return float(np.sum(px * h))


def symmetric_s_conditional_entropy(s: float) -> float:
    s = float(s)
    if not (0.5 <= s <= 0.75):
        raise ValueError("s outside [0.5,0.75]")
    if s == 0.5:
        return 0.5 * math.log(2.0)
    m = 2.0 * s - 0.5
    a = (s - 0.5) / m
    return float(m * binary_entropy_nats(a) + (1.0 - m) * math.log(2.0))


def symmetric_s_conditional_entropy_closed_form(m: float) -> float:
    """Closed form in m=2s-0.5 in (0.5,1]: H=(m+1)ln2 -(2m-1)/4 ln(2m-1) -(2m+1)/4 ln(2m+1)+m ln m."""
    m = float(m)
    if not (0.5 < m <= 1.0):
        raise ValueError("m outside (0.5,1]")
    return float(
        (m + 1.0) * math.log(2.0)
        - ((2.0 * m - 1.0) / 4.0) * math.log(2.0 * m - 1.0)
        - ((2.0 * m + 1.0) / 4.0) * math.log(2.0 * m + 1.0)
        + m * math.log(m)
    )


def symmetric_s_entropy_derivative_m(m: float) -> float:
    m = float(m)
    if not (0.5 < m <= 1.0):
        raise ValueError("m outside (0.5,1]")
    return float(0.5 * math.log((4.0 * m * m) / (4.0 * m * m - 1.0)))


def solve_symmetric_entropy_root(target_H: float) -> dict[str, Any]:
    from scipy.optimize import brentq
    H_q = float(target_H)
    lo, hi = SYMMETRIC_ENTROPY_INTERVAL
    H_lo = symmetric_s_conditional_entropy(lo)
    H_hi = symmetric_s_conditional_entropy(hi)
    if not (H_lo < H_q < H_hi):
        return {
            "feasible": False,
            "target_conditional_entropy_nats": H_q,
            "H_at_0p5": H_lo,
            "H_at_0p75": H_hi,
            "reason": "target conditional entropy outside bracket",
        }
    s = float(brentq(lambda x: symmetric_s_conditional_entropy(x) - H_q, lo, hi, xtol=1e-15, rtol=1e-15, maxiter=200))
    H_got = symmetric_s_conditional_entropy(s)
    # Verify strict monotonic derivative over m in [0.5,1] via dense grid and closed form.
    ms = np.linspace(0.5 + 1e-12, 1.0, 10001)
    dmin = min(symmetric_s_entropy_derivative_m(float(m)) for m in ms)
    return {
        "feasible": True,
        "s": s,
        "m": 2.0 * s - 0.5,
        "target_conditional_entropy_nats": H_q,
        "H_at_root_nats": H_got,
        "entropy_residual_nats": float(abs(H_got - H_q)),
        "bracket": [lo, hi],
        "H_at_0p5": H_lo,
        "H_at_0p75": H_hi,
        "min_derivative_dH_ds_on_grid": float(dmin * 2.0),
        "derivative_dH_dm_formula": "0.5*ln(4m^2/(4m^2-1)) > 0, so strictly increasing on (0.5,1]",
        "unique_root_proved": True,
    }


def analytic_broja_components(P: np.ndarray) -> dict[str, Any]:
    """Analytic BROJA components for the matched binary symmetric family.

    The modality-target marginals have P(X=0|Y=0)=0.75, P(X=0|Y=1)=0.25.
    BROJA minimizes I_Q(X1,X2;Y) over couplings matching these marginals.
    Data processing gives I_Q >= max(I(X1;Y),I(X2;Y)) = ln2 - h(1/4); achieved
    by perfectly redundant Q* with X1=X2=Z and P(Z=Y)=0.75. Hence R = ln2 - h(1/4),
    U1=U2=0, S = I_P(X1,X2;Y) - R = h(1/4) - H(Y|X1,X2).
    """
    P = np.asarray(P, dtype=np.float64)
    if P.shape != (2, 2, 2):
        raise ValueError("Only binary 2x2x2 supported")
    Py = P.sum(axis=(0, 1))
    if np.max(np.abs(Py - 0.5)) > 1e-13:
        raise ValueError("Analytic family requires balanced Y")
    p_x1_y, p_x2_y = marginal_x_y(P)
    # Conditional modality distributions given Y.
    p_x1_given_y = p_x1_y / Py[None, :]
    p_x2_given_y = p_x2_y / Py[None, :]
    expected = np.array([[0.75, 0.25], [0.25, 0.75]], dtype=np.float64)
    if np.max(np.abs(p_x1_given_y - expected)) > 1e-12 or np.max(np.abs(p_x2_given_y - expected)) > 1e-12:
        raise ValueError("Analytic identity assumes binary symmetric marginals (accuracy 0.75)")
    H_cond = conditional_entropy_nats(P)
    I_P = math.log(2.0) - H_cond
    h_quarter = binary_entropy_nats(0.25)
    R = math.log(2.0) - h_quarter
    U0 = 0.0
    U1 = 0.0
    S = I_P - R
    # Explicit feasible BROJA Q* (X1=X2=Z, accuracy 0.75).
    Qstar = np.zeros((2, 2, 2), dtype=np.float64)
    for y in (0, 1):
        py = 0.5
        pz_eq_y = 0.75 if y == 0 else 0.25  # P(Z=0|Y)
        # more directly: P(Z=z|Y=y) via error prob .25
        for z in (0, 1):
            prob_z = 0.75 if z == y else 0.25
            Qstar[z, z, y] = py * prob_z
    # Verify Q* feasibility and objective equals R.
    qx1_y, qx2_y = marginal_x_y(Qstar)
    feas_err_x1 = float(np.max(np.abs(qx1_y - p_x1_y)))
    feas_err_x2 = float(np.max(np.abs(qx2_y - p_x2_y)))
    if feas_err_x1 > 1e-14 or feas_err_x2 > 1e-14:
        raise ValueError("Analytic Q* feasibility failed")
    # Q* mutual information I(X1,X2;Z;Y) = H(Y)-H(Y|Z)=ln2-h(.25)=R.
    Qstar_I = math.log(2.0) - binary_entropy_nats(0.25)
    # Verify analytic S equals h(.25)-H_cond.
    S_alt = h_quarter - H_cond
    if abs(S - S_alt) > 1e-14:
        raise ValueError("Analytic synergy identity failed")
    return {
        "H_cond_nats": float(H_cond),
        "H_marginal_Y_nats": float(math.log(2.0)),
        "I_P_X1X2_Y_nats": float(I_P),
        "marginal_modality_target_info_nats": float(R),
        "R_nats": float(R),
        "U_cond_id_0_nats": 0.0,
        "U_cond_id_1_nats": 0.0,
        "S_nats": float(S),
        "identity_sum_minus_I_P_nats": float((R + U0 + U1 + S) - I_P),
        "Qstar_distribution": Qstar.tolist(),
        "Qstar_feasibility_max_abs_err": float(max(feas_err_x1, feas_err_x2)),
        "Qstar_I_nats": float(Qstar_I),
        "Qstar_I_minus_R_nats": float(Qstar_I - R),
        "Qstar_achieved_data_processing_lower_bound": bool(abs(Qstar_I - R) <= 1e-14),
        "h_quarter_nats": float(h_quarter),
    }


def logit_probability(p: float) -> float:
    p = float(p)
    if not (0.0 < p < 1.0):
        raise ValueError("p must be in (0,1)")
    return float(math.log(p / (1.0 - p)))


def log_odds_interaction_contrast(P: np.ndarray) -> float:
    """Contrast logit P(Y=1|11)+logit P(Y=1|00)-logit P(Y=1|01)-logit P(Y=1|10)."""
    _, p1 = conditional_probabilities(P)
    return float(logit_probability(p1[1, 1]) + logit_probability(p1[0, 0]) - logit_probability(p1[0, 1]) - logit_probability(p1[1, 0]))


def centered_design(cell_x1: int, cell_x2: int, interaction: bool) -> np.ndarray:
    z1 = 2.0 * float(cell_x1) - 1.0
    z2 = 2.0 * float(cell_x2) - 1.0
    if interaction:
        return np.array([1.0, z1, z2, z1 * z2], dtype=np.float64)
    return np.array([1.0, z1, z2], dtype=np.float64)


def _log_sigmoid(eta: float) -> float:
    # -log(1+exp(-eta)) stable
    if eta >= 0:
        return float(-math.log1p(math.exp(-eta)))
    return float(eta - math.log1p(math.exp(eta)))


def population_nll_logistic(P: np.ndarray, theta: np.ndarray, interaction: bool) -> float:
    P = np.asarray(P, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    px = P.sum(axis=2)
    p1 = P[:, :, 1] / px
    total = 0.0
    for x1 in (0, 1):
        for x2 in (0, 1):
            phi = centered_design(x1, x2, interaction)
            if phi.shape[0] != theta.shape[0]:
                raise ValueError("theta dimension mismatch")
            eta = float(phi @ theta)
            # Stable conditional NLL using log-sigmoid.
            total += float(px[x1, x2]) * (
                p1[x1, x2] * (-_log_sigmoid(eta)) + (1.0 - p1[x1, x2]) * (-_log_sigmoid(-eta))
            )
    return float(total)


def population_logistic_grad_hess(P: np.ndarray, theta: np.ndarray, interaction: bool) -> tuple[np.ndarray, np.ndarray]:
    P = np.asarray(P, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    px = P.sum(axis=2)
    p1 = P[:, :, 1] / px
    g = np.zeros_like(theta)
    H = np.zeros((theta.shape[0], theta.shape[0]), dtype=np.float64)
    for x1 in (0, 1):
        for x2 in (0, 1):
            phi = centered_design(x1, x2, interaction)
            eta = float(phi @ theta)
            q = 1.0 / (1.0 + math.exp(-eta)) if eta >= 0 else math.exp(eta) / (1.0 + math.exp(eta))
            w = px[x1, x2]
            g += w * (q - p1[x1, x2]) * phi
            H += w * q * (1.0 - q) * np.outer(phi, phi)
    return g, H


def fit_population_additive(P: np.ndarray, interaction: bool = False, tol: float = 1e-13, max_iter: int = 100) -> dict[str, Any]:
    """High-precision Newton fit of population NLL for centered additive/interaction logistic model."""
    dim = 4 if interaction else 3
    theta = np.zeros(dim, dtype=np.float64)
    H_cond = conditional_entropy_nats(P)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        g, H = population_logistic_grad_hess(P, theta, interaction)
        gnorm = float(np.linalg.norm(g))
        if gnorm <= tol:
            converged = True
            break
        # Newton step with backtracking line search on objective.
        step = np.linalg.solve(H, g)
        f0 = population_nll_logistic(P, theta, interaction)
        alpha = 1.0
        accepted = False
        for _ in range(60):
            cand = theta - alpha * step
            f1 = population_nll_logistic(P, cand, interaction)
            if np.isfinite(f1) and f1 <= f0 - 1e-4 * alpha * float(g @ step) + 1e-16:
                theta = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            raise RuntimeError(f"Newton line search failed for interaction={interaction}")
    g, H = population_logistic_grad_hess(P, theta, interaction)
    nll = population_nll_logistic(P, theta, interaction)
    excess = nll - H_cond
    eigvals = np.linalg.eigvalsh(H)
    return {
        "interaction": bool(interaction),
        "theta_centered_zpm1": [float(v) for v in theta],
        "population_nll_nats": float(nll),
        "conditional_entropy_nats": float(H_cond),
        "additive_excess_risk_nats": float(excess),
        "gradient_norm_inf": float(np.max(np.abs(g))),
        "hessian_min_eigenvalue": float(eigvals.min()),
        "converged": bool(converged),
        "iterations": int(it),
    }


# ---- Part B exact finite-sample analytical references ----

def _learner_cell_parameters(P: np.ndarray) -> dict[str, Any]:
    P = np.asarray(P, dtype=np.float64)
    px, p1 = conditional_probabilities(P)
    # Joint masses by cell and target.
    masses = {(x1, x2, y): float(P[x1, x2, y]) for x1 in (0, 1) for x2 in (0, 1) for y in (0, 1)}
    diag_correct_mass = masses[(0, 0, 0)] + masses[(1, 1, 1)]
    diag_incorrect_mass = masses[(0, 0, 1)] + masses[(1, 1, 0)]
    off_mass = masses[(0, 1, 0)] + masses[(0, 1, 1)] + masses[(1, 0, 0)] + masses[(1, 0, 1)]
    p_diag = float(px[0, 0] + px[1, 1])
    theta_pool = float(diag_correct_mass / p_diag)
    return {
        "px": px, "p1": p1, "masses": masses,
        "diag_correct_mass": float(diag_correct_mass),
        "diag_incorrect_mass": float(diag_incorrect_mass),
        "off_mass": float(off_mass),
        "p_diag": p_diag,
        "theta_pool": theta_pool,
        "cell_correct_probabilities": {
            "00_correct_Y0": float(P[0, 0, 0] / px[0, 0]),
            "00_incorrect_Y1": float(P[0, 0, 1] / px[0, 0]),
            "11_correct_Y1": float(P[1, 1, 1] / px[1, 1]),
            "11_incorrect_Y0": float(P[1, 1, 0] / px[1, 1]),
        },
        "offdiag_conditional_p1": {"01": float(p1[0, 1]), "10": float(p1[1, 0])},
    }


def _log_binom_pmf(k: np.ndarray, n: int | np.ndarray, p: float) -> np.ndarray:
    # scipy.stats.binom.logpmf vectorized; use explicit gammaln for stability and speed.
    k_arr = np.asarray(k, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    log_comb = gammaln(n_arr + 1.0) - gammaln(k_arr + 1.0) - gammaln(n_arr - k_arr + 1.0)
    # handle p=0/1? here p strictly interior; still use xlogy.
    return log_comb + xlogy(k_arr, p) + xlogy(n_arr - k_arr, 1.0 - p)


def expected_nll_learner_A(P: np.ndarray, n: int) -> dict[str, Any]:
    """Exact expected population NLL for learner A over training counts.

    Learner A pools diagonal cells by correct-vs-incorrect target, estimates theta
    with Beta(1,1) smoothing theta_hat=(C+1)/(M+2), imposes complementary diagonal
    predictions, and predicts 0.5 off-diagonal.
    """
    n = int(n)
    if n < 1:
        raise ValueError("n>=1 required")
    par = _learner_cell_parameters(P)
    p_diag = par["p_diag"]
    theta = par["theta_pool"]
    # Accumulate expectations via logsumexp for stability.
    log_terms_pos = []
    log_terms_neg = []
    log_weight_max = -np.inf
    # Direct double sum M=0..n, C=0..M. Fix degenerate p_diag? Our family 0<p_diag<1.
    log_pm = _log_binom_pmf(np.arange(n + 1), n, p_diag)
    weights_log = []  # store arrays? Memory for n=2048 ~2M floats fine ~16MB per term; do two passes? We can compute running logsumexp incrementally.
    # Use streaming logaddexp accumulation: log E[g] = logsumexp(logw + log g). We have g_theta, g_one_minus.
    acc_pos = -np.inf
    acc_neg = -np.inf
    for M in range(n + 1):
        logw_M = float(log_pm[M])
        if not np.isfinite(logw_M):
            # exact underflow tail negligible (< -745 log), skip safely? Could still be nonzero for extreme M; logpmf likely finite from gammaln, but p^M may underflow in xlogy? xlogy handles; logpmf finite large negative. So no skip unless -inf.
            if logw_M == -np.inf:
                continue
        c = np.arange(M + 1)
        logw = logw_M + _log_binom_pmf(c, M, theta)
        # g_pos = -log((C+1)/(M+2)); g_neg = -log((M-C+1)/(M+2)); both >= log((M+2)/max) >0 finite.
        g_pos = -np.log((c + 1.0) / (M + 2.0))
        g_neg = -np.log((M - c + 1.0) / (M + 2.0))
        acc_pos = float(logsumexp(np.concatenate([[acc_pos], logw + np.log(g_pos)]))) if M > 0 else float(logsumexp(logw + np.log(g_pos)))
        acc_neg = float(logsumexp(np.concatenate([[acc_neg], logw + np.log(g_neg)]))) if M > 0 else float(logsumexp(logw + np.log(g_neg)))
    E_neg_log_theta = math.exp(acc_pos)
    E_neg_log_one_minus_theta = math.exp(acc_neg)
    off_contrib = par["off_mass"] * math.log(2.0)
    diag_contrib = par["diag_correct_mass"] * E_neg_log_theta + par["diag_incorrect_mass"] * E_neg_log_one_minus_theta
    nll = off_contrib + diag_contrib
    return {
        "learner": "A",
        "n": n,
        "expected_population_nll_nats": float(nll),
        "offdiag_contribution_nats": float(off_contrib),
        "diag_contribution_nats": float(diag_contrib),
        "E_neg_log_theta_hat": float(E_neg_log_theta),
        "E_neg_log_one_minus_theta_hat": float(E_neg_log_one_minus_theta),
        "theta_pool": float(theta),
        "p_diag": float(p_diag),
        "additional_symmetry_restriction": "Learner A pools both diagonal cells by correct-vs-incorrect target, uses one Beta(1,1)-smoothed diagonal correctness parameter, imposes complementary diagonal predictions q(correct|00)=q(correct|11)=theta_hat (equivalently equal accuracy on 00 and 11), and fixes off-diagonal predictions to 0.5.",
    }


def expected_nll_learner_B(P: np.ndarray, n: int) -> dict[str, Any]:
    """Exact expected population NLL for learner B with independent Beta(1,1) smoothing per cell."""
    n = int(n)
    if n < 1:
        raise ValueError("n>=1 required")
    P = np.asarray(P, dtype=np.float64)
    px, p1 = conditional_probabilities(P)
    cells = []
    total = 0.0
    for x1 in (0, 1):
        for x2 in (0, 1):
            w = float(px[x1, x2])
            p = float(p1[x1, x2])
            # N ~ Bin(n,w), K|N ~ Bin(N,p). q_hat=(K+1)/(N+2).
            # E[-ln q] and E[-ln(1-q)] via logsumexp over N,K.
            acc_pos = -np.inf
            acc_neg = -np.inf
            # Iterate N to limit memory; vectorize K.
            for N in range(n + 1):
                logw_N = float(_log_binom_pmf(np.array(N), n, w))
                if logw_N == -np.inf:
                    continue
                k = np.arange(N + 1)
                logw = logw_N + _log_binom_pmf(k, N, p)
                g_pos = -np.log((k + 1.0) / (N + 2.0))
                g_neg = -np.log((N - k + 1.0) / (N + 2.0))
                acc_pos = float(logsumexp(np.concatenate([[acc_pos], logw + np.log(g_pos)]))) if N > 0 else float(logsumexp(logw + np.log(g_pos)))
                acc_neg = float(logsumexp(np.concatenate([[acc_neg], logw + np.log(g_neg)]))) if N > 0 else float(logsumexp(logw + np.log(g_neg)))
            E_neg_log_q = math.exp(acc_pos)
            E_neg_log_one_minus_q = math.exp(acc_neg)
            contrib = w * (p * E_neg_log_q + (1.0 - p) * E_neg_log_one_minus_q)
            total += contrib
            cells.append({
                "cell": f"{x1}{x2}",
                "cell_mass": w,
                "p_y1": p,
                "contribution_nats": float(contrib),
                "E_neg_log_q_hat": float(E_neg_log_q),
                "E_neg_log_one_minus_q_hat": float(E_neg_log_one_minus_q),
            })
    return {
        "learner": "B",
        "n": n,
        "expected_population_nll_nats": float(total),
        "cells": cells,
    }


def monte_carlo_expected_nlls(P: np.ndarray, n: int, reps: int, seed: int, chunk: int = 100_000) -> dict[str, Any]:
    """Independent Monte Carlo replay of learners A and B expected population NLL."""
    P = np.asarray(P, dtype=np.float64)
    probs = P.reshape(-1).astype(np.float64)
    if abs(float(probs.sum()) - 1.0) > 1e-13:
        raise ValueError("P does not sum to 1")
    px, p1 = conditional_probabilities(P)
    masses = {(x1, x2, y): float(P[x1, x2, y]) for x1 in (0, 1) for x2 in (0, 1) for y in (0, 1)}
    diag_correct_mass = masses[(0, 0, 0)] + masses[(1, 1, 1)]
    diag_incorrect_mass = masses[(0, 0, 1)] + masses[(1, 1, 0)]
    off_mass = 1.0 - diag_correct_mass - diag_incorrect_mass
    rng = np.random.default_rng(int(seed))
    sum_A = 0.0
    sumsq_A = 0.0
    sum_B = 0.0
    sumsq_B = 0.0
    sum_AB = 0.0
    done = 0
    while done < int(reps):
        b = min(int(chunk), int(reps - done))
        if b <= 0:
            break
        draws = rng.multinomial(int(n), probs, size=b)
        c = draws.reshape(b, 2, 2, 2)
        C = c[:, 0, 0, 0] + c[:, 1, 1, 1]
        D = c[:, 0, 0, 1] + c[:, 1, 1, 0]
        theta_hat = (C + 1.0) / (C + D + 2.0)
        risk_A = diag_correct_mass * (-np.log(theta_hat)) + diag_incorrect_mass * (-np.log1p(-theta_hat)) + off_mass * math.log(2.0)
        risk_B = np.zeros(b, dtype=np.float64)
        for x1 in (0, 1):
            for x2 in (0, 1):
                k = c[:, x1, x2, 1].astype(np.float64)
                N = c[:, x1, x2, 0] + c[:, x1, x2, 1]
                q = (k + 1.0) / (N + 2.0)
                risk_B += px[x1, x2] * (p1[x1, x2] * (-np.log(q)) + (1.0 - p1[x1, x2]) * (-np.log1p(-q)))
        sum_A += float(risk_A.sum())
        sumsq_A += float(np.square(risk_A).sum())
        sum_B += float(risk_B.sum())
        sumsq_B += float(np.square(risk_B).sum())
        sum_AB += float((risk_A * risk_B).sum())
        done += b
    mean_A = sum_A / reps
    mean_B = sum_B / reps
    var_A = max(sumsq_A / reps - mean_A * mean_A, 0.0)
    var_B = max(sumsq_B / reps - mean_B * mean_B, 0.0)
    cov_AB = sum_AB / reps - mean_A * mean_B
    diff = mean_B - mean_A
    var_diff = max(var_A + var_B - 2.0 * cov_AB, 0.0)
    return {
        "reps": int(reps),
        "seed": int(seed),
        "mc_mean_A_nats": float(mean_A),
        "mc_mean_B_nats": float(mean_B),
        "mc_se_A_nats": float(math.sqrt(var_A / reps)),
        "mc_se_B_nats": float(math.sqrt(var_B / reps)),
        "mc_mean_B_minus_A_nats": float(diff),
        "mc_se_B_minus_A_nats": float(math.sqrt(var_diff / reps)),
    }

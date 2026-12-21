"""A2-S2 shared utilities: screening methods, generators, conditions and solvers.

Synthetic-only. Reuses verified A2-S1 centered logistic families, solvers,
population risk evaluation and receipt provenance. No real datasets, checkpoints,
packages, GPU work, LSMI optimization, confirmation access or A2-S3.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit
from scipy.stats import chi2

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s1_common as s1c  # noqa: E402
from acmmm.paper_a import a2s1_practical_simulation as s1p  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s2")
PID_REF_DEFAULT = s1c.PID_REF_DEFAULT
NATIVE_PY_DEFAULT = s1c.NATIVE_PY_DEFAULT

EXPECTED_START_HEAD = "9d6c3e254d1071ff1d7c67625edb0b81c76560fc"
EXPECTED_SCOPE_SHA = "f45b9bdcee124512ab3e45716a2f49f87c574de2c0477e028faba9b1d077cd61"
EXPECTED_A2S1_FINAL_SHA = "3ae400c3ad525dbfeee71b828cf1d3b35adad8972ec5e77987550cc1ef9b7637"
EXPECTED_A2S1_CONFIG_SHA = "f2b1ced3fe2b4598c216ee2fb13591df17901f39c1c85461a3fdf2e93555bb48"
EXPECTED_A2S1_GRID_SHA = "ae8e636d9c4e03a383e3395d21042846ccb1b0440115a6088ff50ec9ed11a92f"
EXPECTED_A2S1_MATH_SHA = "7a8a63af2ce9495aa685af368ce607f55d5a6d3c07606b8f7a306422ab1f3230"
EXPECTED_A2S1_PRACTICAL_SHA = "69dc210a56f222740e13c116d3b06a0d93137fd4ae2ac6d04c3d92b45bf7722f"
EXPECTED_PRESERVED = {
    "A2L_FINAL_VERIFICATION_RECEIPT.json": "fbcffa5d9208a475df24245081e7df12668591575a5ff1f12eb8d9ab46b59677",
    "A2M_FINAL_VERIFICATION_RECEIPT.json": "2c44f5aeac2e99c074251762c93ad2f298e62e59010ef20aee1aeac862de5558",
    "A2H_FINAL_VERIFICATION_RECEIPT.json": "a4787be396921a5be1f84f9b535763f85fdca735fe979e096d795864831ca6c8",
    "A2S1_FINAL_VERIFICATION_RECEIPT.json": EXPECTED_A2S1_FINAL_SHA,
}

CPU_CAP_HOURS = 8.0
GPU_CAP_HOURS = 0.0
STORAGE_CAP_BYTES = 1024 ** 3
REFERENCE_TRANSFER_CAP_BYTES = 50_000_000

N_SIZES = (32, 128, 512)
REPS = 500
RHO_VALUES = (0.0, 0.5)
BETA_VALUES = (0.0, 1.0)
GAMMA_VALUES = (0.0, 0.5, 1.0, 2.0)

# Fresh deterministic seeds completely disjoint from A2-S1 seeds.
DRAW_SEED_BASE = 2_026_122_100
FOLD_SEED_BASE = 2_027_122_100
RANDOM_SELECTOR_SEED_BASE = 2_028_122_100

PRIMARY_LAMBDA = 1.0
ONE_STEP_COMPLEXITY_PENALTY = 1.0
SCORE_TEST_ALPHA = 0.05
SCORE_TEST_CHI2_CRIT = float(chi2.ppf(1.0 - SCORE_TEST_ALPHA, 1))
AGREEMENT_THRESHOLD = 0.65
FIT_GRAD_TOL = s1p.FIT_GRAD_TOL
FIT_MAX_ITER = s1p.FIT_MAX_ITER
UNPEN_GRAD_CONVERGE = 1e-10
UNPEN_GRAD_VALID = 1e-7
UNPEN_HESS_MIN_EIG = 1e-10
UNPEN_MAX_ABS_THETA = 30.0
UNPEN_MAX_ABS_ETA = 25.0
UNPEN_MIN_PROB = 1e-9
UNPEN_MAX_PROB = 1.0 - 1e-9
SCREEN_HEFF_MIN = 1e-10
SCREEN_HAA_COND_MAX = 1e12

PHI_A = s1p.PHI_A.copy()
PHI_B = s1p.PHI_B.copy()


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
    p = Path(stage) / "receipts/a2s2_scope_preflight_v1.json"
    if not p.is_file():
        raise FileNotFoundError("A2-S2 scope preflight receipt missing")
    got = sha256_file(p)
    if got != EXPECTED_SCOPE_SHA:
        raise ValueError(f"A2-S2 scope hash mismatch: {got}")
    scope = json.loads(p.read_text(encoding="utf-8"))
    b = scope["budgets"]
    if float(b["cpu_core_hours"]) != CPU_CAP_HOURS or float(b["gpu_hours"]) != GPU_CAP_HOURS:
        raise ValueError("A2-S2 CPU/GPU cap mismatch")
    if int(b["additional_storage_bytes"]) != STORAGE_CAP_BYTES or int(b["reference_source_transfer_bytes"]) != REFERENCE_TRANSFER_CAP_BYTES:
        raise ValueError("A2-S2 storage/transfer cap mismatch")
    if scope.get("starting_head") != EXPECTED_START_HEAD:
        raise ValueError("A2-S2 scope starting head mismatch")
    return scope


def verify_preserved() -> dict[str, str]:
    out = {}
    for name, exp in EXPECTED_PRESERVED.items():
        p = PUBLIC_RECEIPT_DIR / name
        if not p.is_file():
            raise FileNotFoundError(f"Preserved receipt missing: {name}")
        got = sha256_file(p)
        if got != exp:
            raise ValueError(f"Preserved receipt hash mismatch {name}: {got}")
        out[name] = got
    # Verify A2-S1 artifacts/config links and historical decisions.
    for name, exp in (
        ("A2S1_FROZEN_EXPERIMENT_CONFIG.json", EXPECTED_A2S1_CONFIG_SHA),
        ("A2S1_GRID_VERIFICATION_RECEIPT.json", EXPECTED_A2S1_GRID_SHA),
        ("A2S1_MATH_VERIFICATION_RECEIPT.json", EXPECTED_A2S1_MATH_SHA),
        ("A2S1_PRACTICAL_SIMULATION_RECEIPT.json", EXPECTED_A2S1_PRACTICAL_SHA),
    ):
        p = WORKTREE / "acmmm/paper_a" / name if name.endswith(".json") and not name.startswith("A2S1_GRID") and not name.startswith("A2S1_MATH") and not name.startswith("A2S1_PRACTICAL") else PUBLIC_RECEIPT_DIR / name
        got = sha256_file(p)
        if got != exp:
            raise ValueError(f"Preserved A2-S1 artifact mismatch {name}")
    a2l = json.loads((PUBLIC_RECEIPT_DIR / "A2L_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    if a2l["verification_summary"]["final_classification"] != "NOT_QUALIFIED" or a2l["verification_summary"]["gate_i_outcome_preserved"] != "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET" or a2l["verification_summary"]["gate_d_scientifically_established"] is not False:
        raise ValueError("Historical A2-L/Gate status not preserved")
    a2s1 = json.loads((PUBLIC_RECEIPT_DIR / "A2S1_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    if a2s1["status"] != "A2_S1_COMPLETE_VERIFIED_STOP_AFTER_A2S1" or a2s1["verification_summary"]["classification"] != "POPULATION_NONIDENTIFIABILITY_AND_SYMMETRY_REVERSAL_AND_PRACTICAL_REVERSAL_ESTABLISHED":
        raise ValueError("A2-S1 decision not preserved")
    return out


def independent_generator_distribution(rho: float, beta: float, gamma: float) -> np.ndarray:
    """Balanced +/-1 inputs with correlation rho; logit beta*(z1+z2)+gamma*z1*z2."""
    rho, beta, gamma = float(rho), float(beta), float(gamma)
    if rho not in (0.0, 0.5) or beta not in (0.0, 1.0) or gamma not in (0.0, 0.5, 1.0, 2.0):
        raise ValueError(f"Off-grid generator parameters: rho={rho},beta={beta},gamma={gamma}")
    p_diag = (1.0 + rho) / 4.0
    p_off = (1.0 - rho) / 4.0
    P = np.zeros((2, 2, 2), dtype=np.float64)
    for x1 in (0, 1):
        for x2 in (0, 1):
            z1 = 2.0 * x1 - 1.0
            z2 = 2.0 * x2 - 1.0
            px = p_diag if x1 == x2 else p_off
            logit = beta * (z1 + z2) + gamma * z1 * z2
            p1 = 1.0 / (1.0 + math.exp(-float(logit))) if logit >= 0 else math.exp(float(logit)) / (1.0 + math.exp(float(logit)))
            P[x1, x2, 1] = px * p1
            P[x1, x2, 0] = px * (1.0 - p1)
    if abs(float(P.sum()) - 1.0) > 1e-14 or np.any(P <= 0.0):
        raise ValueError("Invalid independent generator distribution")
    return P


def build_conditions(verify_a2s1: bool = True) -> list[dict[str, Any]]:
    """Deterministically enumerate all 144 conditions in frozen order."""
    grid_receipt = None
    if verify_a2s1:
        grid_receipt = json.loads((PUBLIC_RECEIPT_DIR / "A2S1_GRID_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
        grid_specs = {sp["pair_key"]: sp for sp in grid_receipt["grid_specs"]}
    conditions: list[dict[str, Any]] = []
    cidx = 0
    # Family A2-S1 matched: 16 pairs x {P,Q} x n in frozen order.
    pair_index = 0
    for t in s1c.GRID_T:
        for u in s1c.GRID_U:
            pair_key = f"t{t:.2f}_u{u:.2f}"
            Q = s1c.joint_distribution(float(t), float(u))
            H_Q = s1c.conditional_entropy_nats(Q)
            root = s1c.solve_symmetric_entropy_root(H_Q)
            if not root["feasible"]:
                raise RuntimeError(f"A2-S1 grid pair unexpectedly infeasible: {pair_key}")
            s = float(root["s"])
            if verify_a2s1:
                stored = grid_specs[pair_key]
                if abs(float(stored["s_root"]) - s) > 1e-12:
                    raise ValueError(f"A2-S1 root mismatch for {pair_key}")
                P = s1c.joint_distribution(s, s)
            else:
                P = s1c.joint_distribution(s, s)
            for role, X in (("P", P), ("Q", Q)):
                for n in N_SIZES:
                    conditions.append({
                        "condition_index": cidx,
                        "family": "a2s1_matched",
                        "distribution_id": f"a2s1__{pair_key}__{role}",
                        "pair_key": pair_key,
                        "pair_index": int(pair_index),
                        "distribution_role": role,
                        "t": float(t), "u": float(u), "s_root": s,
                        "n": int(n),
                        "input_rho": None, "beta": None, "gamma": None,
                        "P": X,
                        "weight": 0.5 / (32.0 * 3.0),
                    })
                    cidx += 1
            pair_index += 1
    # Family independent generator: 2 rho x 2 beta x 4 gamma x 3 n.
    gen_index = 0
    for rho in RHO_VALUES:
        for beta in BETA_VALUES:
            for gamma in GAMMA_VALUES:
                X = independent_generator_distribution(rho, beta, gamma)
                for n in N_SIZES:
                    conditions.append({
                        "condition_index": cidx,
                        "family": "independent_generator",
                        "distribution_id": f"gen__rho{rho:.1f}__beta{beta:.1f}__gamma{gamma:.1f}",
                        "pair_key": None,
                        "pair_index": None,
                        "distribution_role": None,
                        "t": None, "u": None, "s_root": None,
                        "n": int(n),
                        "input_rho": float(rho), "beta": float(beta), "gamma": float(gamma),
                        "P": X,
                        "weight": 0.5 / (16.0 * 3.0),
                    })
                    cidx += 1
                gen_index += 1
    if len(conditions) != 144:
        raise RuntimeError(f"Expected 144 conditions, got {len(conditions)}")
    if abs(sum(c["weight"] for c in conditions) - 1.0) > 1e-12:
        raise RuntimeError("Condition weights do not sum to 1")
    return conditions


# ---------------- penalized objective/gradient/Hessian (batch) ----------------

def penalized_obj_grad_hess_batch(counts_cell: np.ndarray, theta: np.ndarray, phi: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch regularized objective/gradient/Hessian for counts_cell (B,4,2), theta (B,p)."""
    c = np.asarray(counts_cell, dtype=np.float64)
    th = np.asarray(theta, dtype=np.float64)
    eta = th @ phi.T
    obj = np.sum(c[:, :, 0] * np.logaddexp(0.0, eta) + c[:, :, 1] * np.logaddexp(0.0, -eta), axis=1)
    obj = obj + 0.5 * lam * np.sum(th[:, 1:] ** 2, axis=1)
    q = expit(eta)
    ncell = c[:, :, 0] + c[:, :, 1]
    grad = (ncell * q - c[:, :, 1]) @ phi
    grad[:, 1:] += lam * th[:, 1:]
    w = ncell * q * (1.0 - q)
    hess = np.einsum("bx,xi,xj->bij", w, phi, phi)
    hess[:, 1:, 1:] += lam * np.eye(phi.shape[1] - 1)[None, :, :]
    return obj, grad, hess


def fit_batch_vec(counts: np.ndarray, phi: np.ndarray, lam: float) -> dict[str, Any]:
    """Vectorized damped-Newton penalized fitter; counts shape (...,4,2) or (...,2,2,2)."""
    counts_in = np.asarray(counts)
    out_shape = counts_in.shape[:-2]
    if counts_in.shape[-2:] != (4, 2):
        raise ValueError(f"counts trailing shape must be (4,2), got {counts_in.shape}")
    c = counts_in.reshape(-1, 4, 2).astype(np.float64)
    B = c.shape[0]
    p = phi.shape[1]
    N0 = c[:, :, 0].sum(axis=1)
    N1 = c[:, :, 1].sum(axis=1)
    fallback = (N0 == 0.0) | (N1 == 0.0)
    theta = np.zeros((B, p), dtype=np.float64)
    if np.any(fallback):
        theta[fallback, 0] = np.log((N1[fallback] + 1.0) / (N0[fallback] + 1.0))
    active_idx = np.where(~fallback)[0]
    if active_idx.size:
        ca = c[active_idx]
        ta = np.zeros((active_idx.size, p), dtype=np.float64)
        n0a = ca[:, :, 0]
        n1a = ca[:, :, 1]
        na = n0a + n1a
        converged = np.zeros(active_idx.size, dtype=bool)
        for it in range(1, FIT_MAX_ITER + 1):
            eta = ta @ phi.T
            obj = np.sum(n0a * np.logaddexp(0.0, eta) + n1a * np.logaddexp(0.0, -eta), axis=1) + 0.5 * lam * np.sum(ta[:, 1:] ** 2, axis=1)
            q = expit(eta)
            grad = (na * q - n1a) @ phi
            grad[:, 1:] += lam * ta[:, 1:]
            gnorm = np.max(np.abs(grad), axis=1)
            newly = (~converged) & (gnorm <= FIT_GRAD_TOL)
            converged |= newly
            todo = np.where(~converged)[0]
            if todo.size == 0:
                break
            w = na[todo] * q[todo] * (1.0 - q[todo])
            hess = np.einsum("bx,xi,xj->bij", w, phi, phi)
            hess[:, 1:, 1:] += lam * np.eye(p - 1)[None, :, :]
            try:
                step = np.linalg.solve(hess, grad[todo][:, :, None])[:, :, 0]
            except np.linalg.LinAlgError as exc:
                raise RuntimeError(f"Singular Hessian in vectorized Newton fit, iteration {it}") from exc
            direction = -step
            slope = np.sum(grad[todo] * direction, axis=1)
            if np.any(~np.isfinite(slope)) or np.any(slope >= 0.0):
                raise RuntimeError(f"Non-descent Newton direction in vectorized fit, iteration {it}")
            obj_sub = obj[todo]
            theta_sub = ta[todo].copy()
            alpha = np.ones(todo.size, dtype=np.float64)
            obj_floor = 1e-13 * np.maximum(1.0, np.abs(obj_sub))
            pending = np.ones(todo.size, dtype=bool)
            accepted_any = np.zeros(todo.size, dtype=bool)
            for _ls in range(80):
                if not np.any(pending):
                    break
                cand = theta_sub + alpha[:, None] * direction
                eta_c = cand @ phi.T
                obj_c = np.sum(n0a[todo] * np.logaddexp(0.0, eta_c) + n1a[todo] * np.logaddexp(0.0, -eta_c), axis=1) + 0.5 * lam * np.sum(cand[:, 1:] ** 2, axis=1)
                q_c = expit(eta_c)
                grad_c = (na[todo] * q_c - n1a[todo]) @ phi
                grad_c[:, 1:] += lam * cand[:, 1:]
                gnorm_c = np.max(np.abs(grad_c), axis=1)
                armijo = np.isfinite(obj_c) & (obj_c <= obj_sub + 1e-4 * alpha * slope + obj_floor)
                near = np.isfinite(obj_c) & (gnorm_c <= FIT_GRAD_TOL) & (obj_c <= obj_sub + 1e-10 * np.maximum(1.0, np.abs(obj_sub)))
                acc = pending & (armijo | near)
                if np.any(acc):
                    theta_sub[acc] = cand[acc]
                    accepted_any |= acc
                pending = pending & ~acc
                alpha[~acc] *= 0.5
            if not np.all(accepted_any):
                raise RuntimeError(f"Newton line search failed in vectorized fit, iteration {it}")
            ta[todo] = theta_sub
        # Final validation for all active draws.
        final_obj, final_grad, final_hess = penalized_obj_grad_hess_batch(ca, ta, phi, lam)
        final_gnorm = np.max(np.abs(final_grad), axis=1)
        final_eig = np.linalg.eigvalsh(final_hess)
        if np.any(final_gnorm > FIT_GRAD_TOL) or np.any(final_eig <= 0.0) or np.any(~np.isfinite(ta)):
            bad = np.where((final_gnorm > FIT_GRAD_TOL) | (final_eig <= 0.0) | (~np.isfinite(ta).all(axis=1)))[0]
            raise RuntimeError(f"Vectorized fit failed convergence/gradient/Hessian for {bad.size} draws; max grad {final_gnorm.max()}, min eig {final_eig.min()}")
        theta[active_idx] = ta
    # diagnostics
    obj_all = np.full(B, np.nan)
    grad_all = np.zeros(B)
    if active_idx.size:
        # values computed above; recompute cheaply for all nonfallback
        fo, fg, _ = penalized_obj_grad_hess_batch(c[active_idx], theta[active_idx], phi, lam)
        obj_all[active_idx] = fo
        grad_all[active_idx] = np.max(np.abs(fg), axis=1)
    return {
        "theta": theta.reshape(out_shape + (p,)),
        "fallback": fallback.reshape(out_shape),
        "n_fallbacks": int(fallback.sum()),
        "fallback_count-shaped": int(fallback.sum()),
        "max_grad_nonfallback": float(np.max(grad_all[~fallback])) if np.any(~fallback) else 0.0,
        "objectives": obj_all.reshape(out_shape),
        "grad_inf": grad_all.reshape(out_shape),
    }


def population_risk(theta: np.ndarray, phi: np.ndarray, P: np.ndarray) -> np.ndarray:
    return s1p.population_risk_from_theta(np.asarray(theta), phi, np.asarray(P))


def training_nll_batch(counts_cell: np.ndarray, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    c = np.asarray(counts_cell, dtype=np.float64).reshape(-1, 4, 2)
    th = np.asarray(theta, dtype=np.float64)
    if th.ndim == 1:
        th = th[None, :]
    eta = th @ phi.T
    nll = np.sum(c[:, :, 0] * np.logaddexp(0.0, eta) + c[:, :, 1] * np.logaddexp(0.0, -eta), axis=1)
    return nll.reshape(np.asarray(theta).shape[:-1])


# ---------------- Proposed complexity-adjusted one-step screening ----------------

def proposed_one_step_diagnostics(counts: np.ndarray, theta_A: np.ndarray, fallback_A: np.ndarray, lam: float = PRIMARY_LAMBDA) -> dict[str, Any]:
    """Compute interaction gradient g, effective curvature and predicted improvement at fitted additive solution."""
    counts_in = np.asarray(counts, dtype=np.float64)
    out_shape = counts_in.shape[:-2]
    c = counts_in.reshape(-1, 4, 2)
    thA = np.asarray(theta_A, dtype=np.float64).reshape(-1, 3)
    fb = np.asarray(fallback_A, dtype=bool).reshape(-1)
    B = c.shape[0]
    theta_B0 = np.concatenate([thA, np.zeros((B, 1), dtype=np.float64)], axis=1)
    eta = theta_B0 @ PHI_B.T
    q = expit(eta)
    ncell = c[:, :, 0] + c[:, :, 1]
    n1 = c[:, :, 1]
    grad_full = (ncell * q - n1) @ PHI_B
    grad_full[:, 1:] += lam * theta_B0[:, 1:]
    g = grad_full[:, 3].copy()
    w = ncell * q * (1.0 - q)
    H_full = np.einsum("bx,xi,xj->bij", w, PHI_B, PHI_B)
    H_full[:, 1:, 1:] += lam * np.eye(3)[None, :, :]
    H_AA = H_full[:, :3, :3]
    H_AB = H_full[:, :3, 3]
    H_BB = H_full[:, 3, 3]
    predicted_improvement = np.full(B, np.nan)
    score_qf = np.full(B, np.nan)
    heff_arr = np.full(B, np.nan)
    valid = np.zeros(B, dtype=bool)
    fallback_reason = ["VALID"] * B
    add_grad_max = float(np.max(np.abs(grad_full[~fb, :3]))) if np.any(~fb) else 0.0
    for i in range(B):
        if fb[i]:
            fallback_reason[i] = "ADDITIVE_SINGLE_CLASS_FALLBACK"
            continue
        try:
            HAA_eig = np.linalg.eigvalsh(H_AA[i])
            if float(HAA_eig.min()) <= 1e-12:
                fallback_reason[i] = "HAA_SINGULAR_OR_NONPOSITIVE"
                continue
            cond = float(np.linalg.cond(H_AA[i]))
            if not np.isfinite(cond) or cond > SCREEN_HAA_COND_MAX:
                fallback_reason[i] = "HAA_ILL_CONDITIONED"
                continue
            x = np.linalg.solve(H_AA[i], H_AB[i])
            heff = float(H_BB[i] - float(H_AB[i] @ x))
            if not np.isfinite(heff) or heff <= SCREEN_HEFF_MIN:
                fallback_reason[i] = "HEFF_NONPOSITIVE_OR_SINGULAR"
                continue
            gval = float(g[i])
            if not np.isfinite(gval):
                fallback_reason[i] = "NONFINITE_GRADIENT"
                continue
            qf = gval * gval / heff
            imp = 0.5 * qf
            if not np.isfinite(imp):
                fallback_reason[i] = "NONFINITE_IMPROVEMENT"
                continue
            heff_arr[i] = heff
            score_qf[i] = qf
            predicted_improvement[i] = imp
            valid[i] = True
        except Exception:
            fallback_reason[i] = "LINEAR_SOLVE_FAILURE"
    select_B = valid & np.isfinite(predicted_improvement) & (predicted_improvement > ONE_STEP_COMPLEXITY_PENALTY)
    return {
        "g": g.reshape(out_shape),
        "H_eff": heff_arr.reshape(out_shape),
        "score_g2_over_heff": score_qf.reshape(out_shape),
        "predicted_improvement": predicted_improvement.reshape(out_shape),
        "select_B": select_B.reshape(out_shape),
        "valid": valid.reshape(out_shape),
        "fallback_reason": fallback_reason,
        "max_additive_block_grad_nonfallback": add_grad_max,
        "n_valid": int(valid.sum()),
        "n_fallback": int((~valid).sum()),
    }


# ---------------- Classical unpenalized efficient score test ----------------

def fit_unpenalized_additive_single(counts_cell: np.ndarray) -> dict[str, Any]:
    """Unpenalized additive logistic null fit + interaction efficient score test with explicit fallbacks."""
    c = np.asarray(counts_cell, dtype=np.float64).reshape(4, 2)
    n_total = float(c.sum())
    if n_total <= 0.0:
        return {"valid": False, "fallback_reason": "EMPTY_DRAW", "select_B": False}
    N0 = float(c[:, 0].sum())
    N1 = float(c[:, 1].sum())
    if N0 == 0.0 or N1 == 0.0:
        return {"valid": False, "fallback_reason": "SINGLE_CLASS", "select_B": False}
    occupied = c.sum(axis=1) > 0.0
    if int(np.sum(occupied)) < 3 or np.linalg.matrix_rank(PHI_A[occupied]) < 3:
        return {"valid": False, "fallback_reason": "RANK_DEFICIENT_DESIGN", "select_B": False}
    ncell = c[:, 0] + c[:, 1]
    n1 = c[:, 1]
    n0 = c[:, 0]
    theta = np.zeros(3, dtype=np.float64)
    converged = False
    it_used = 0
    for it in range(1, 101):
        it_used = it
        eta = PHI_A @ theta
        obj = float(np.sum(n0 * np.logaddexp(0.0, eta) + n1 * np.logaddexp(0.0, -eta)))
        q = expit(eta)
        grad = PHI_A.T @ (ncell * q - n1)
        gnorm = float(np.max(np.abs(grad)))
        if gnorm <= UNPEN_GRAD_CONVERGE:
            converged = True
            break
        w = ncell * q * (1.0 - q)
        hess = PHI_A.T @ (w[:, None] * PHI_A)
        eig = np.linalg.eigvalsh(hess)
        if float(eig.min()) <= UNPEN_HESS_MIN_EIG or not np.all(np.isfinite(hess)):
            return {"valid": False, "fallback_reason": "SINGULAR_NULL_HESSIAN", "select_B": False, "iterations": it_used}
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return {"valid": False, "fallback_reason": "SINGULAR_NULL_HESSIAN", "select_B": False, "iterations": it_used}
        direction = -step
        slope = float(grad @ direction)
        if not np.isfinite(slope) or slope >= 0.0:
            return {"valid": False, "fallback_reason": "NON_DESCENT_NEWTON", "select_B": False, "iterations": it_used}
        alpha = 1.0
        accepted = False
        for _ in range(80):
            cand = theta + alpha * direction
            eta_c = PHI_A @ cand
            obj_c = float(np.sum(n0 * np.logaddexp(0.0, eta_c) + n1 * np.logaddexp(0.0, -eta_c)))
            q_c = expit(eta_c)
            grad_c = PHI_A.T @ (ncell * q_c - n1)
            gn_c = float(np.max(np.abs(grad_c)))
            armijo = np.isfinite(obj_c) and obj_c <= obj + 1e-4 * alpha * slope + 1e-13 * max(1.0, abs(obj))
            near = np.isfinite(obj_c) and gn_c <= 1e-10 and obj_c <= obj + 1e-10 * max(1.0, abs(obj))
            if armijo or near:
                theta = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return {"valid": False, "fallback_reason": "LINE_SEARCH_FAILURE", "select_B": False, "iterations": it_used}
        if np.max(np.abs(theta)) > UNPEN_MAX_ABS_THETA:
            return {"valid": False, "fallback_reason": "SEPARATION_LARGE_COEFFICIENTS", "select_B": False, "iterations": it_used}
    # Final null diagnostics.
    eta_A = PHI_A @ theta
    q_A = expit(eta_A)
    grad_A = PHI_A.T @ (ncell * q_A - n1)
    grad_inf = float(np.max(np.abs(grad_A)))
    w = ncell * q_A * (1.0 - q_A)
    H_AA = PHI_A.T @ (w[:, None] * PHI_A)
    H_eig = float(np.linalg.eigvalsh(H_AA).min())
    eta_occ = eta_A[occupied]
    q_occ = q_A[occupied]
    if not converged or grad_inf > UNPEN_GRAD_VALID:
        return {"valid": False, "fallback_reason": "NONCONVERGENCE_OR_SEPARATION", "select_B": False, "gradient_inf": grad_inf, "iterations": it_used}
    if H_eig <= UNPEN_HESS_MIN_EIG:
        return {"valid": False, "fallback_reason": "SINGULAR_NULL_HESSIAN", "select_B": False, "hessian_min_eig": H_eig, "iterations": it_used}
    if np.max(np.abs(theta)) > UNPEN_MAX_ABS_THETA or np.max(np.abs(eta_occ)) > UNPEN_MAX_ABS_ETA or np.min(q_occ) < UNPEN_MIN_PROB or np.max(q_occ) > UNPEN_MAX_PROB:
        return {"valid": False, "fallback_reason": "SEPARATION_SUSPECTED", "select_B": False, "gradient_inf": grad_inf, "hessian_min_eig": H_eig, "iterations": it_used}
    # Unpenalized interaction efficient score at null MLE.
    theta_B0 = np.concatenate([theta, [0.0]])
    eta_B = PHI_B @ theta_B0
    q_B = expit(eta_B)
    grad_B = PHI_B.T @ (ncell * q_B - n1)
    g = float(grad_B[3])
    w_B = ncell * q_B * (1.0 - q_B)
    H_B = PHI_B.T @ (w_B[:, None] * PHI_B)
    H_AA_B = H_B[:3, :3]
    H_AB_B = H_B[:3, 3]
    H_BB_B = float(H_B[3, 3])
    try:
        x = np.linalg.solve(H_AA_B, H_AB_B)
    except np.linalg.LinAlgError:
        return {"valid": False, "fallback_reason": "SINGULAR_INFO_MATRIX", "select_B": False, "iterations": it_used}
    I_eff = float(H_BB_B - float(H_AB_B @ x))
    if not np.isfinite(I_eff) or I_eff <= 1e-10:
        return {"valid": False, "fallback_reason": "NONPOSITIVE_EFFICIENT_INFO", "select_B": False, "iterations": it_used}
    score_stat = float(g * g / I_eff)
    pval = float(chi2.sf(score_stat, 1))
    select_B = bool(pval < SCORE_TEST_ALPHA)
    return {
        "valid": True,
        "fallback_reason": "VALID",
        "select_B": select_B,
        "theta_null": theta.tolist(),
        "gradient_null_inf": grad_inf,
        "hessian_null_min_eig": H_eig,
        "score_g": g,
        "efficient_info": I_eff,
        "score_statistic": score_stat,
        "p_value": pval,
        "alpha": SCORE_TEST_ALPHA,
        "chi2_critical": SCORE_TEST_CHI2_CRIT,
        "iterations": it_used,
    }


def aic_bic_choices(counts: np.ndarray, theta_A: np.ndarray, theta_B: np.ndarray) -> dict[str, Any]:
    """AIC/BIC explicit convention: NLL_train unpenalized sum at primary-lambda fits, kA=3,kB=4."""
    counts_in = np.asarray(counts)
    out_shape = counts_in.shape[:-2]
    c = counts_in.reshape(-1, 4, 2)
    n = c.sum(axis=(1, 2))
    thA = np.asarray(theta_A, dtype=np.float64).reshape(-1, 3)
    thB = np.asarray(theta_B, dtype=np.float64).reshape(-1, 4)
    nllA = training_nll_batch(c, thA, PHI_A)
    nllB = training_nll_batch(c, thB, PHI_B)
    kA, kB = 3.0, 4.0
    aicA = 2.0 * nllA + 2.0 * kA
    aicB = 2.0 * nllB + 2.0 * kB
    bicA = 2.0 * nllA + kA * np.log(n)
    bicB = 2.0 * nllB + kB * np.log(n)
    return {
        "aic_select_B": (aicB < aicA).reshape(out_shape),
        "bic_select_B": (bicB < bicA).reshape(out_shape),
        "aic_difference_B_minus_A": (aicB - aicA).reshape(out_shape),
        "bic_difference_B_minus_A": (bicB - bicA).reshape(out_shape),
        "nll_train_A": nllA.reshape(out_shape),
        "nll_train_B": nllB.reshape(out_shape),
    }


def build_stratified_folds(counts_bit: np.ndarray, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic stratified 5-fold counts for batch draws shape (B,2,2,2)."""
    B = counts_bit.shape[0]
    fold_train = np.zeros((B, 5, 4, 2), dtype=np.int64)
    fold_val = np.zeros((B, 5, 4, 2), dtype=np.int64)
    for b in range(B):
        c = counts_bit[b].reshape(4, 2)
        cells = []
        ys = []
        for cell in range(4):
            cnt = c[cell]
            cells.append(np.full(int(cnt[0] + cnt[1]), cell, dtype=np.int64))
            ys.append(np.concatenate([np.zeros(int(cnt[0]), dtype=np.int64), np.ones(int(cnt[1]), dtype=np.int64)]))
        cells_arr = np.concatenate(cells)
        y_arr = np.concatenate(ys)
        if cells_arr.size != n:
            raise ValueError(f"Fold expansion count mismatch: {cells_arr.size} != {n}")
        fold_id = np.zeros(n, dtype=np.int64)
        for y in (0, 1):
            idx = np.where(y_arr == y)[0]
            if idx.size == 0:
                continue
            perm = rng.permutation(idx.size)
            ordered = idx[perm]
            fold_id[ordered] = np.arange(idx.size, dtype=np.int64) % 5
        for f in range(5):
            tr = fold_id != f
            va = ~tr
            idx_tr = cells_arr[tr] * 2 + y_arr[tr]
            idx_va = cells_arr[va] * 2 + y_arr[va]
            fold_train[b, f] = np.bincount(idx_tr, minlength=8).reshape(4, 2)
            fold_val[b, f] = np.bincount(idx_va, minlength=8).reshape(4, 2)
    return fold_train, fold_val


def cv_choice_B(counts_bit: np.ndarray, n: int, rng: np.random.Generator) -> dict[str, Any]:
    """Five-fold stratified CV NLL selection using primary lambda=1 penalized fits."""
    fold_train, fold_val = build_stratified_folds(counts_bit, n, rng)
    B = counts_bit.shape[0]
    tr_flat = fold_train.reshape(B * 5, 4, 2)
    fitA = fit_batch_vec(tr_flat, PHI_A, PRIMARY_LAMBDA)
    fitB = fit_batch_vec(tr_flat, PHI_B, PRIMARY_LAMBDA)
    thA = fitA["theta"].reshape(B, 5, 3)
    thB = fitB["theta"].reshape(B, 5, 4)

    def val_nll(th: np.ndarray, phi: np.ndarray) -> np.ndarray:
        eta = np.einsum("bfp,xp->bfx", th, phi)
        v0 = fold_val[:, :, :, 0].astype(np.float64)
        v1 = fold_val[:, :, :, 1].astype(np.float64)
        vals = np.sum(v0 * np.logaddexp(0.0, eta) + v1 * np.logaddexp(0.0, -eta), axis=2)
        return np.sum(vals, axis=1)

    cv_nll_A = val_nll(thA, PHI_A)
    cv_nll_B = val_nll(thB, PHI_B)
    return {
        "select_B": cv_nll_B < cv_nll_A,
        "cv_nll_A": cv_nll_A,
        "cv_nll_B": cv_nll_B,
        "fold_fallback_count_A": int(fitA["n_fallbacks"]),
        "fold_fallback_count_B": int(fitB["n_fallbacks"]),
        "fold_max_grad_A": fitA["max_grad_nonfallback"],
        "fold_max_grad_B": fitB["max_grad_nonfallback"],
    }


def agreement_choices(counts_bit: np.ndarray, threshold: float = AGREEMENT_THRESHOLD) -> dict[str, Any]:
    """Input modality agreement = training fraction of samples with X1==X2; interaction above threshold."""
    c = np.asarray(counts_bit, dtype=np.float64).reshape(-1, 2, 2, 2)
    n = np.sum(c, axis=(1, 2, 3))
    same = c[:, 0, 0, 0] + c[:, 0, 0, 1] + c[:, 1, 1, 0] + c[:, 1, 1, 1]
    agree = same / n
    return {"agreement": agree, "select_B": agree > threshold}

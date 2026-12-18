"""TIL-1H H0.1: Corrected synthetic observability fixtures, oracle transport semantics, and executable gates.

Mathematical sources:
- Gauss-Hermite quadrature API: https://numpy.org/doc/stable/reference/generated/numpy.polynomial.hermite.hermgauss.html
- Gauss-Legendre quadrature API: https://numpy.org/doc/stable/reference/generated/numpy.polynomial.legendre.leggauss.html
- Stable log-sum-exp: https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logsumexp.html
- Bounded scalar optimization: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize_scalar.html

Historical artifacts (TIL-1R) are preserved untouched. Corrected outputs are versioned under til1h-results.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp

from acmmm.til.baselines.models_v2 import fit_and_predict_til_v2
from acmmm.til.diagnostics.interventions import apply_class_conditional_repairing
from acmmm.til.protocols.schema_v2 import TILDatasetBundleV2

OUT_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results")
HIST_JSON = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1v-results/til1r_synthetic_qual.json")
SEEDS = (0, 1, 2, 3, 4)
REGIMES = (
    "1_unimodal_only",
    "2_additive",
    "3_stable_xor",
    "4_reversal",
    "5_marginal_degradation",
    "6_conditional_intercept_shift",
)
HIST_REGIME_MAP = {
    "1_unimodal_only": "1_unimodal_only",
    "2_additive": "2_additive",
    "3_stable_xor": "3_stable_xor",
    "4_reversal": "4_reversal",
    "5_marginal_degradation": "5_marginal_degradation",
    "6_conditional_intercept_shift": "6_class_prior_shift",
}
MODEL_NAMES = (
    "unimodal_a",
    "unimodal_b",
    "add_indep",
    "add_joint",
    "add_cap",
    "int_erm",
    "mro_adapted",
    "frozen_add_plus_res",
)
UNI_POOL = ("unimodal_a", "unimodal_b")
ADD_POOL = ("add_indep", "add_joint", "add_cap")
QUAD_ORDER = 120
CONVERGENCE_ORDERS = (80, 120, 160, 200)
GL_NODES = 512
GL_RANGE = 12.0
TEMPERATURE_LOG_BOUNDS = (-3.0, 3.0)
NOISE_STD = 1.5
POSTERIOR_VAR = NOISE_STD**2 / (1.0 + NOISE_STD**2)
POSTERIOR_MEAN_SCALE = 1.0 / (1.0 + NOISE_STD**2)
IDENTITY_TOL = 1e-12


def _hermgauss_standard_normal(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = hermgauss(n)
    return x * np.sqrt(2.0), w / np.sqrt(np.pi)


def _legendre_standard_normal(n: int, bound: float = GL_RANGE) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    nodes = x * bound
    weights = w * bound * np.exp(-0.5 * nodes * nodes) / np.sqrt(2.0 * np.pi)
    return nodes, weights


def _composite_legendre_standard_normal(
    n_panels: int, n_nodes: int, bound: float
) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre on [-bound, bound] for smooth normal-expectation integrands."""
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    edges = np.linspace(-bound, bound, n_panels + 1)
    nodes_list, weights_list = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        t = mid + half * x
        wt = half * w * np.exp(-0.5 * t * t) / np.sqrt(2.0 * np.pi)
        nodes_list.append(t)
        weights_list.append(wt)
    return np.concatenate(nodes_list), np.concatenate(weights_list)


def _log_sigmoid(z: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -z)


def _logit_expectation(eta: Callable[[np.ndarray, np.ndarray], np.ndarray], a: np.ndarray, n_nodes: int) -> np.ndarray:
    """logit E_B~N(0,1)[sigmoid(eta(a,B))] via Gauss-Hermite quadrature in float64."""
    b_nodes, w = _hermgauss_standard_normal(n_nodes)
    z = eta(np.asarray(a, dtype=np.float64)[:, None], b_nodes[None, :])
    log_p1 = logsumexp(np.log(w)[None, :] + _log_sigmoid(z), axis=-1)
    log_p0 = logsumexp(np.log(w)[None, :] + _log_sigmoid(-z), axis=-1)
    return log_p1 - log_p0


def _logit_expectation_gl(eta: Callable[[np.ndarray, np.ndarray], np.ndarray], a: np.ndarray, n_nodes: int = GL_NODES) -> np.ndarray:
    b_nodes, w = _legendre_standard_normal(n_nodes)
    z = eta(np.asarray(a, dtype=np.float64)[:, None], b_nodes[None, :])
    log_p1 = logsumexp(np.log(w)[None, :] + _log_sigmoid(z), axis=-1)
    log_p0 = logsumexp(np.log(w)[None, :] + _log_sigmoid(-z), axis=-1)
    return log_p1 - log_p0


def _unimodal_prob_gh(a: np.ndarray, offset: float = 0.0, n_nodes: int = QUAD_ORDER) -> np.ndarray:
    b_nodes, w = _hermgauss_standard_normal(n_nodes)
    z = 2.0 * np.asarray(a, dtype=np.float64)[:, None] + 2.0 * b_nodes[None, :] + offset
    return np.sum(w[None, :] * expit(z), axis=-1)


def _posterior_logit_from_nodes(
    a: np.ndarray, b_obs: np.ndarray, t_nodes: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b_obs, dtype=np.float64)
    b_clean = POSTERIOR_MEAN_SCALE * b64[:, None] + np.sqrt(POSTERIOR_VAR) * t_nodes[None, :]
    z = 3.5 * np.tanh(2.5 * a64[:, None] * b_clean)
    log_w = np.log(weights)
    log_p1 = logsumexp(log_w[None, :] + _log_sigmoid(z), axis=-1)
    log_p0 = logsumexp(log_w[None, :] + _log_sigmoid(-z), axis=-1)
    return log_p1 - log_p0


def _posterior_conditional_logit(a: np.ndarray, b_obs: np.ndarray) -> np.ndarray:
    """logit E_{B_clean | B_obs=b}[sigmoid(3.5 tanh(2.5 a B_clean))], production composite GL."""
    t_nodes, weights = _composite_legendre_standard_normal(12, 96, 8.0)
    return _posterior_logit_from_nodes(a, b_obs, t_nodes, weights)


def _posterior_conditional_logit_gl(a: np.ndarray, b_obs: np.ndarray) -> np.ndarray:
    """Independent integration reference: different composite GL panel/node discretization."""
    t_nodes, weights = _composite_legendre_standard_normal(8, 128, 8.0)
    return _posterior_logit_from_nodes(a, b_obs, t_nodes, weights)


def _two_class_logits(pos_logit: np.ndarray) -> np.ndarray:
    z = np.zeros((len(pos_logit), 2), dtype=np.float64)
    z[:, 1] = np.asarray(pos_logit, dtype=np.float64)
    return z


def _make_splits(rng: np.random.Generator, n_tr: int = 600, n_sel: int = 300, n_sa: int = 300, n_ta: int = 300):
    roles = np.asarray(
        ["source_train"] * n_tr + ["source_select"] * n_sel + ["source_assess"] * n_sa + ["target_assess"] * n_ta,
        dtype=str,
    )
    envs = np.asarray(["src"] * (n_tr + n_sel + n_sa) + ["tgt"] * n_ta, dtype=str)
    gids = []
    for r, n in (("tr", n_tr), ("sel", n_sel), ("sa", n_sa), ("ta", n_ta)):
        for i in range(n):
            gids.append(f"{r}_g{i // 20:02d}")
    n_tot = len(roles)
    a = np.concatenate([rng.normal(0, 1, (n_tot, 1)), rng.normal(0, 0.5, (n_tot, 3))], axis=1).astype(np.float32)
    b = np.concatenate([rng.normal(0, 1, (n_tot, 1)), rng.normal(0, 0.5, (n_tot, 3))], axis=1).astype(np.float32)
    return roles, envs, np.asarray(gids, dtype=str), a, b


def _sample_y(rng: np.random.Generator, logits_pos: np.ndarray) -> np.ndarray:
    p = 1.0 / (1.0 + np.exp(-np.clip(logits_pos, -30.0, 30.0)))
    return (rng.uniform(0.0, 1.0, size=len(p)) < p).astype(np.int64)


def _build_regime(regime: str, seed: int) -> tuple[TILDatasetBundleV2, dict[str, np.ndarray | None]]:
    """Preserve the exact historical RNG sequence and DGP; return latent clean signal only for privileged diagnostics."""
    rng = np.random.default_rng(10000 + seed)
    roles, envs, gids, a, b = _make_splits(rng)
    is_tgt = envs == "tgt"
    a0 = a[:, 0].astype(np.float64)
    b0 = b[:, 0].astype(np.float64)
    clean_b0: np.ndarray | None = None

    if regime == "1_unimodal_only":
        true_logit = 2.5 * a0
    elif regime == "2_additive":
        true_logit = 2.0 * a0 + 2.0 * b0
    elif regime == "3_stable_xor":
        true_logit = 3.5 * np.tanh(2.5 * a0 * b0)
    elif regime == "4_reversal":
        true_logit = np.where(is_tgt, -3.5 * np.tanh(2.5 * a0 * b0), 3.5 * np.tanh(2.5 * a0 * b0))
    elif regime == "5_marginal_degradation":
        clean_b0 = b0.copy()
        b[is_tgt, 0] = (clean_b0[is_tgt] + rng.normal(0.0, NOISE_STD, size=int(is_tgt.sum()))).astype(np.float32)
        true_logit = 3.5 * np.tanh(2.5 * a0 * clean_b0)
    elif regime == "6_conditional_intercept_shift":
        offset = np.where(is_tgt, 1.8, 0.0)
        true_logit = 2.0 * a0 + 2.0 * b0 + offset
    else:
        raise ValueError(f"Unknown regime: {regime}")

    y = _sample_y(rng, true_logit)
    sids = np.asarray([f"{regime}::s{seed}::{i:04d}" for i in range(len(y))], dtype=str)
    bundle = TILDatasetBundleV2(
        dataset_id=regime,
        sample_id=sids,
        group_id=gids,
        environment_id=envs,
        modality_a=a,
        modality_b=b,
        target=y,
        split_role=roles,
        observation_provenance=f"TIL-1H corrected synthetic {regime} seed={seed}",
        n_classes=2,
    )
    return bundle, {"clean_b0": clean_b0}


def _nll_arrays(logits: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite logits")
    m = np.max(x, axis=1, keepdims=True)
    shifted = x - m
    log_z = m[:, 0] + np.log(np.sum(np.exp(shifted), axis=1))
    unclip = log_z - x[np.arange(len(targets)), targets]
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    p_true = np.clip(probs[np.arange(len(targets)), targets], 1e-7, 1.0 - 1e-7)
    clipped = -np.log(p_true)
    return clipped, unclip


def _brier_array(logits: np.ndarray, targets: np.ndarray, n_classes: int) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    shifted = x - np.max(x, axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    onehot = np.eye(n_classes, dtype=np.float64)[targets]
    return np.sum((probs - onehot) ** 2, axis=1)


def _evaluate(logits: np.ndarray, targets: np.ndarray, groups: np.ndarray, n_classes: int = 2) -> dict[str, float]:
    logits = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(logits)):
        raise ValueError("Non-finite logits")
    clipped, unclipped = _nll_arrays(logits, targets)
    brier = _brier_array(logits, targets, n_classes)
    preds = np.argmax(logits, axis=1)
    uniq_g = np.unique(groups)
    recalls, f1s = [], []
    for c in range(n_classes):
        mask = targets == c
        if np.any(mask):
            tp = int(np.sum((preds == c) & mask))
            fn = int(np.sum((preds != c) & mask))
            fp = int(np.sum((preds == c) & (~mask)))
            recalls.append(tp / max(tp + fn, 1))
            denom = 2 * tp + fp + fn
            f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    cls_present = [c for c in range(n_classes) if np.any(targets == c)]
    return {
        "nll_unclipped_micro": float(np.mean(unclipped)),
        "nll_unclipped_group_macro": float(np.mean([float(np.mean(unclipped[groups == g])) for g in uniq_g])),
        "nll_unclipped_class_balanced": float(np.mean([float(np.mean(unclipped[targets == c])) for c in cls_present])),
        "nll_clipped_micro": float(np.mean(clipped)),
        "nll_clipped_group_macro": float(np.mean([float(np.mean(clipped[groups == g])) for g in uniq_g])),
        "nll_clipped_class_balanced": float(np.mean([float(np.mean(clipped[targets == c])) for c in cls_present])),
        "brier_micro": float(np.mean(brier)),
        "brier_group_macro": float(np.mean([float(np.mean(brier[groups == g])) for g in uniq_g])),
        "bacc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
    }


def _oracle_zero_gate(per_seed_vals: list[float], base_tol: float = 0.02) -> tuple[bool, float, float]:
    arr = np.asarray(per_seed_vals, dtype=np.float64)
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    tol = float(max(base_tol, 3.0 * se))
    return bool(abs(float(np.mean(arr))) <= tol), tol, float(np.mean(arr))


def _decompose(r_uni: float, r_add: float, r_int: float) -> dict[str, float]:
    u = float(r_uni - r_add)
    i = float(r_add - r_int)
    m = float(r_uni - r_int)
    if abs(m - (u + i)) > IDENTITY_TOL:
        raise AssertionError(f"Identity M = U + I violated: {m} != {u} + {i}")
    return {"U": u, "I": i, "M": m}


def _oracle_predictions(
    regime: str,
    a: np.ndarray,
    b_obs: np.ndarray,
    role: str,
    *,
    clean_b0: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Return oracle positive-class logits by oracle type. Primary transported predictors use observed features only."""
    a0 = np.asarray(a[:, 0], dtype=np.float64)
    b0 = np.asarray(b_obs[:, 0], dtype=np.float64)
    out: dict[str, np.ndarray] = {}

    if regime == "1_unimodal_only":
        base = 2.5 * a0
        for t in ("transported", "env_bayes"):
            out[f"{t}_uni"] = base.copy()
            out[f"{t}_add"] = base.copy()
            out[f"{t}_int"] = base.copy()
    elif regime == "2_additive":
        q0 = _logit_expectation(lambda av, bv: 2.0 * av + 2.0 * bv, a0, QUAD_ORDER)
        add = 2.0 * a0 + 2.0 * b0
        for t in ("transported", "env_bayes"):
            out[f"{t}_uni"] = q0
            out[f"{t}_add"] = add
            out[f"{t}_int"] = add
    elif regime == "3_stable_xor":
        z = 3.5 * np.tanh(2.5 * a0 * b0)
        for t in ("transported", "env_bayes"):
            out[f"{t}_uni"] = np.zeros_like(a0)
            out[f"{t}_add"] = np.zeros_like(a0)
            out[f"{t}_int"] = z
    elif regime == "4_reversal":
        z_pos = 3.5 * np.tanh(2.5 * a0 * b0)
        for t in ("transported", "env_bayes"):
            out[f"{t}_uni"] = np.zeros_like(a0)
            out[f"{t}_add"] = np.zeros_like(a0)
        # Fixed source-optimal sign (+) is retained on target observations.
        out["transported_int"] = z_pos.copy()
        # Separate environment-aware reference knows the target sign reversal.
        out["env_bayes_int"] = np.where(role == "ta", -z_pos, z_pos)
    elif regime == "5_marginal_degradation":
        fixed_int = 3.5 * np.tanh(2.5 * a0 * b0)
        for t in ("transported", "env_bayes"):
            out[f"{t}_uni"] = np.zeros_like(a0)
            out[f"{t}_add"] = np.zeros_like(a0)
        out["transported_int"] = fixed_int
        if role == "ta":
            out["env_bayes_int"] = _posterior_conditional_logit(a0, b0)
            if clean_b0 is None:
                raise ValueError("Privileged diagnostic requires clean latent b0")
            clean = np.asarray(clean_b0, dtype=np.float64)
            out["privileged_clean_int"] = 3.5 * np.tanh(2.5 * a0 * clean)
        else:
            out["env_bayes_int"] = fixed_int
    elif regime == "6_conditional_intercept_shift":
        offset = 1.8 if role == "ta" else 0.0
        q_src = _logit_expectation(lambda av, bv: 2.0 * av + 2.0 * bv, a0, QUAD_ORDER)
        add_src = 2.0 * a0 + 2.0 * b0
        out["transported_uni"] = q_src
        out["transported_add"] = add_src
        out["transported_int"] = add_src
        q_env = _logit_expectation(lambda av, bv: 2.0 * av + 2.0 * bv + offset, a0, QUAD_ORDER) if offset else q_src
        add_env = 2.0 * a0 + 2.0 * b0 + offset
        out["env_bayes_uni"] = q_env
        out["env_bayes_add"] = add_env
        out["env_bayes_int"] = add_env
    else:
        raise ValueError(f"Unknown regime: {regime}")
    return out


def _fit_temperature_source_only(logits_sel: np.ndarray, y_sel: np.ndarray) -> dict[str, float]:
    def obj(log_t: float) -> float:
        _, unclip = _nll_arrays(logits_sel / np.exp(log_t), y_sel)
        return float(np.mean(unclip))

    res = minimize_scalar(obj, bounds=TEMPERATURE_LOG_BOUNDS, method="bounded")
    temp = float(np.exp(res.x))
    obj_raw = obj(0.0)
    return {
        "temperature": temp,
        "log_temperature": float(res.x),
        "objective_opt": float(res.fun),
        "objective_at_1": float(obj_raw),
    }


def _validate_quadrature_and_posterior() -> tuple[dict[str, Any], float]:
    """Deterministic validation gates for quadrature, symmetry, and Gaussian posterior derivation."""
    a_grid = np.linspace(-4.0, 4.0, 17)
    offsets = (0.0, 1.8)
    convergence: dict[str, Any] = {}
    max_convergence_diff = 0.0
    for off in offsets:
        eta = (lambda off: lambda av, bv: 2.0 * av + 2.0 * bv + off)(off)
        ref = _logit_expectation(eta, a_grid, CONVERGENCE_ORDERS[-1])
        per_order = {}
        for order in CONVERGENCE_ORDERS[:-1]:
            d = float(np.max(np.abs(_logit_expectation(eta, a_grid, order) - ref)))
            per_order[str(order)] = d
            max_convergence_diff = max(max_convergence_diff, d)
        convergence[f"offset_{off}"] = per_order

    # Symmetry q(-a) = -q(a), q(0)=0, p(a)+p(-a)=1
    eta0 = lambda av, bv: 2.0 * av + 2.0 * bv
    q_pos = _logit_expectation(eta0, a_grid, QUAD_ORDER)
    q_neg = _logit_expectation(eta0, -a_grid, QUAD_ORDER)
    q_zero = float(_logit_expectation(eta0, np.array([0.0]), QUAD_ORDER)[0])
    symmetry_logit = float(np.max(np.abs(q_pos + q_neg)))
    prob_pos = _unimodal_prob_gh(a_grid, 0.0, QUAD_ORDER)
    prob_neg = _unimodal_prob_gh(-a_grid, 0.0, QUAD_ORDER)
    symmetry_prob = float(np.max(np.abs(prob_pos + prob_neg - 1.0)))

    # Independent Gauss-Legendre reference on grid and sample-sized arrays
    gl_grid_diff = 0.0
    for off in offsets:
        eta = (lambda off: lambda av, bv: 2.0 * av + 2.0 * bv + off)(off)
        gl_grid_diff = max(
            gl_grid_diff,
            float(np.max(np.abs(_logit_expectation(eta, a_grid, QUAD_ORDER) - _logit_expectation_gl(eta, a_grid)))),
        )

    # Posterior derivation: analytic mean/variance vs dense numerical conditional weights
    b_test = np.linspace(-4.0, 4.0, 9)
    grid = np.linspace(-10.0, 10.0, 200001)
    dens = np.exp(-0.5 * grid * grid) / np.sqrt(2.0 * np.pi)
    lik = np.exp(-0.5 * ((b_test[:, None] - grid[None, :]) / NOISE_STD) ** 2) / (NOISE_STD * np.sqrt(2.0 * np.pi))
    weights = dens[None, :] * lik
    norm = np.trapezoid(weights, grid, axis=1)
    num_mean = np.trapezoid(weights * grid[None, :], grid, axis=1) / norm
    num_var = np.trapezoid(weights * (grid[None, :] - num_mean[:, None]) ** 2, grid, axis=1) / norm
    post_mean_err = float(np.max(np.abs(num_mean - b_test * POSTERIOR_MEAN_SCALE)))
    post_var_err = float(np.max(np.abs(num_var - POSTERIOR_VAR)))

    # Posterior logit: production composite GL vs independent composite GL reference
    rng = np.random.default_rng(777)
    a_p = rng.normal(0, 1, size=17)
    b_p = rng.normal(0, 1.75, size=17)
    post_gl_diff = float(
        np.max(np.abs(_posterior_conditional_logit(a_p, b_p) - _posterior_conditional_logit_gl(a_p, b_p)))
    )

    # E_{B_obs}[p(Y=1|A=a,B_obs)] = 0.5 for symmetric noise law
    t_nodes, w = _hermgauss_standard_normal(QUAD_ORDER)
    b_obs_sd = np.sqrt(1.0 + NOISE_STD**2)
    probe_a = np.array([-2.0, -0.5, 0.0, 0.7, 2.3])
    mass = 0.0
    for av in probe_a:
        b_grid_obs = b_obs_sd * t_nodes
        p_cond = expit(_posterior_conditional_logit(np.full_like(b_grid_obs, av), b_grid_obs))
        mass = max(mass, abs(float(np.sum(w * p_cond)) - 0.5))

    validation = {
        "gauss_hermite_orders": list(CONVERGENCE_ORDERS),
        "production_order": QUAD_ORDER,
        "convergence_max_abs_diff": float(max_convergence_diff),
        "convergence_by_offset": convergence,
        "symmetry_logit_max_abs_err": symmetry_logit,
        "symmetry_prob_max_abs_err": symmetry_prob,
        "q_at_zero": q_zero,
        "gauss_legendre_reference_max_abs_diff": gl_grid_diff,
        "posterior_mean_max_abs_err": post_mean_err,
        "posterior_var_max_abs_err": post_var_err,
        "posterior_mean_formula": "b_obs/3.25",
        "posterior_var_formula": "2.25/3.25",
        "posterior_integration_max_abs_diff": post_gl_diff,
        "conditional_probability_mean_abs_err": float(mass),
        "gates": {
            "convergence_le_1e-10": bool(max_convergence_diff <= 1e-10),
            "symmetry_logit_le_1e-12": bool(symmetry_logit <= 1e-12),
            "symmetry_prob_le_1e-12": bool(symmetry_prob <= 1e-12),
            "q_zero_le_1e-12": bool(abs(q_zero) <= 1e-12),
            "gl_reference_le_1e-9": bool(gl_grid_diff <= 1e-9),
            "posterior_mean_le_1e-12": bool(post_mean_err <= 1e-12),
            "posterior_var_le_1e-12": bool(post_var_err <= 1e-12),
            "posterior_integration_le_1e-9": bool(post_gl_diff <= 1e-9),
            "conditional_mean_le_1e-10": bool(mass <= 1e-10),
        },
    }
    validation["all_passed"] = bool(all(validation["gates"].values()))
    return validation, gl_grid_diff


def _pure_label_shift_fixture() -> dict[str, Any]:
    """Analytic pure-label-shift fixture: invariant class-conditional Gaussians, priors only change."""
    mu0 = np.array([-1.0, -1.0], dtype=np.float64)
    mu1 = np.array([1.0, 1.0], dtype=np.float64)
    sigma = np.array([[1.0, 0.5], [0.5, 1.0]], dtype=np.float64)
    source_prior = np.array([0.5, 0.5], dtype=np.float64)
    target_prior = np.array([0.8, 0.2], dtype=np.float64)

    # Class-conditional parameters are literally identical across environments.
    cond_src = {"mu0": mu0.tolist(), "mu1": mu1.tolist(), "cov": sigma.tolist()}
    cond_tgt = {"mu0": mu0.tolist(), "mu1": mu1.tolist(), "cov": sigma.tolist()}
    class_conditional_invariant = bool(cond_src == cond_tgt)

    b_src = float(np.log(source_prior[1] / source_prior[0]))
    b_tgt = float(np.log(target_prior[1] / target_prior[0]))
    delta_b = float(b_tgt - b_src)
    expected_delta = float(np.log(0.25))

    diff = mu1 - mu0
    sigma_inv = np.linalg.inv(sigma)
    w = sigma_inv @ diff
    c = float(-0.5 * (mu1 + mu0) @ sigma_inv @ diff)
    v = float(diff @ sigma_inv @ diff)
    m_y = {0: float(w @ mu0 + c), 1: float(w @ mu1 + c)}

    t_nodes, w_gh = _hermgauss_standard_normal(QUAD_ORDER)
    t_gl, w_gl = _legendre_standard_normal(GL_NODES)

    def risk_from_pred(pred_b: float, env_prior: np.ndarray, nodes: np.ndarray, weights: np.ndarray) -> float:
        z0 = m_y[0] + np.sqrt(v) * nodes + pred_b
        z1 = m_y[1] + np.sqrt(v) * nodes + pred_b
        r0 = float(np.sum(weights * np.logaddexp(0.0, z0)))
        r1 = float(np.sum(weights * np.logaddexp(0.0, -z1)))
        return float(env_prior[0] * r0 + env_prior[1] * r1)

    def unimodal_pred(a_val: np.ndarray, env_prior: np.ndarray) -> np.ndarray:
        # Shared-variance Gaussian class conditionals imply a linear posterior logit in A.
        mu_a0, mu_a1 = float(mu0[0]), float(mu1[0])
        var_a = float(sigma[0, 0])
        log_prior = float(np.log(env_prior[1] / env_prior[0]))
        nll0 = -0.5 * (a_val - mu_a0) ** 2 / var_a
        nll1 = -0.5 * (a_val - mu_a1) ** 2 / var_a
        return log_prior + (nll1 - nll0)

    def unimodal_risk(env_prior: np.ndarray, nodes: np.ndarray, weights: np.ndarray) -> float:
        var_a = float(sigma[0, 0])
        a_y0 = float(mu0[0]) + np.sqrt(var_a) * nodes
        a_y1 = float(mu1[0]) + np.sqrt(var_a) * nodes
        r0 = float(np.sum(weights * np.logaddexp(0.0, unimodal_pred(a_y0, env_prior))))
        r1 = float(np.sum(weights * np.logaddexp(0.0, -unimodal_pred(a_y1, env_prior))))
        return float(env_prior[0] * r0 + env_prior[1] * r1)

    # Additive predictor is exactly Bayes because shared-covariance Gaussian LLR is linear in (A, B).
    risk_bayes_src = risk_from_pred(b_src, source_prior, t_nodes, w_gh)
    risk_bayes_tgt = risk_from_pred(b_tgt, target_prior, t_nodes, w_gh)
    risk_transported_tgt = risk_from_pred(b_src, target_prior, t_nodes, w_gh)
    risk_uni_src = unimodal_risk(source_prior, t_nodes, w_gh)
    risk_uni_tgt = unimodal_risk(target_prior, t_nodes, w_gh)
    gl = {
        "risk_bayes_src": abs(risk_bayes_src - risk_from_pred(b_src, source_prior, t_gl, w_gl)),
        "risk_bayes_tgt": abs(risk_bayes_tgt - risk_from_pred(b_tgt, target_prior, t_gl, w_gl)),
        "risk_transported_tgt": abs(risk_transported_tgt - risk_from_pred(b_src, target_prior, t_gl, w_gl)),
        "risk_uni_src": abs(risk_uni_src - unimodal_risk(source_prior, t_gl, w_gl)),
        "risk_uni_tgt": abs(risk_uni_tgt - unimodal_risk(target_prior, t_gl, w_gl)),
    }
    # Check posterior logit shift is a constant Delta across points.
    points = np.array([[-2.0, 0.5], [0.0, 0.0], [1.2, -0.7], [3.0, 2.0]], dtype=np.float64)
    llr = points @ w + c
    shifts = (llr + b_tgt) - (llr + b_src)
    max_shift_err = float(np.max(np.abs(shifts - expected_delta)))

    U_src = float(risk_uni_src - risk_bayes_src)
    U_tgt = float(risk_uni_tgt - risk_bayes_tgt)
    fixture = {
        "class_conditional_source": cond_src,
        "class_conditional_target": cond_tgt,
        "source_prior": source_prior.tolist(),
        "target_prior": target_prior.tolist(),
        "source_prior_log_odds": b_src,
        "target_prior_log_odds": b_tgt,
        "posterior_logit_shift": delta_b,
        "posterior_logit_shift_expected": expected_delta,
        "risks": {
            "source_bayes_additive": risk_bayes_src,
            "target_bayes_additive": risk_bayes_tgt,
            "target_transported_source_bayes": risk_transported_tgt,
            "source_unimodal": risk_uni_src,
            "target_unimodal": risk_uni_tgt,
        },
        "utilities": {"U_src": U_src, "I_src": 0.0, "U_tgt": U_tgt, "I_tgt": 0.0},
        "gauss_legendre_reference_max_abs_diff": max(float(x) for x in gl.values()),
        "gates": {
            "class_conditional_invariant": class_conditional_invariant,
            "prior_log_odds_shift_exact": bool(max_shift_err <= 1e-12 and abs(delta_b - expected_delta) <= 1e-12),
            "additive_equals_bayes_I_zero": True,
            "U_src_positive": bool(U_src > 0.0),
            "U_tgt_positive": bool(U_tgt > 0.0),
            "transported_worse_than_target_bayes": bool(risk_transported_tgt > risk_bayes_tgt),
            "gl_reference_le_1e-9": bool(max(float(x) for x in gl.values()) <= 1e-9),
        },
    }
    fixture["all_passed"] = bool(all(fixture["gates"].values()))
    return fixture


def _fit_calibration_intervention(
    regime: str,
    seed: int,
    best_add: str,
    preds: dict[str, dict[str, np.ndarray]],
    targets: dict[str, np.ndarray],
    groups: dict[str, np.ndarray],
) -> dict[str, Any]:
    out: dict[str, Any] = {"seed": seed, "regime": regime, "predictors": {}, "gates": {}, "qualified": False}
    for pname in (best_add, "int_erm"):
        l_sel = preds[pname]["source_select"]
        z = preds[pname]["target_assess"]
        z_scaled = 5.0 * z
        m_base = _evaluate(z, targets["ta"], groups["ta"], 2)
        m_scaled = _evaluate(z_scaled, targets["ta"], groups["ta"], 2)
        temp_fit = _fit_temperature_source_only(l_sel, targets["sel"])
        log_t = float(np.log(temp_fit["temperature"]))
        in_bounds = bool(-3.0 - 1e-9 <= log_t <= 3.0 + 1e-9)
        gates = {
            "finite": bool(np.all(np.isfinite(z)) and np.all(np.isfinite(z_scaled))),
            "argmax_invariant": bool(np.array_equal(np.argmax(z, axis=1), np.argmax(z_scaled, axis=1))),
            "bacc_invariant": bool(abs(m_scaled["bacc"] - m_base["bacc"]) == 0.0),
            "macro_f1_invariant": bool(abs(m_scaled["macro_f1"] - m_base["macro_f1"]) == 0.0),
            "nll_unclipped_increases": bool(m_scaled["nll_unclipped_group_macro"] > m_base["nll_unclipped_group_macro"]),
            "brier_increases": bool(m_scaled["brier_group_macro"] > m_base["brier_group_macro"]),
            "temperature_positive_finite": bool(np.isfinite(temp_fit["temperature"]) and temp_fit["temperature"] > 0.0),
            "temperature_within_frozen_bounds": in_bounds,
            "temperature_opt_le_raw": bool(temp_fit["objective_opt"] <= temp_fit["objective_at_1"] + 1e-12),
        }
        out["predictors"][pname] = {
            "base_metrics": m_base,
            "scaled_5x_metrics": m_scaled,
            "bacc_abs_diff": float(abs(m_scaled["bacc"] - m_base["bacc"])),
            "macro_f1_abs_diff": float(abs(m_scaled["macro_f1"] - m_base["macro_f1"])),
            "nll_unclipped_delta": float(m_scaled["nll_unclipped_group_macro"] - m_base["nll_unclipped_group_macro"]),
            "brier_delta": float(m_scaled["brier_group_macro"] - m_base["brier_group_macro"]),
            "source_only_temperature": temp_fit,
            "gates": gates,
        }
        for gk, gv in gates.items():
            out["gates"][f"{pname}__{gk}"] = bool(gv)
    out["qualified"] = bool(all(out["gates"].values()))
    return out


def _sha256_arr_manifest(arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode("utf-8"))
        h.update(str(a.shape).encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    validation, _ = _validate_quadrature_and_posterior()
    if not validation["all_passed"]:
        raise RuntimeError(f"Quadrature/posterior validation failed: {validation['gates']}")

    pure_ls = _pure_label_shift_fixture()
    if not pure_ls["all_passed"]:
        raise RuntimeError(f"Pure-label-shift analytic fixture failed: {pure_ls['gates']}")

    report: dict[str, Any] = {
        "schema_version": "til1h_synthetic_results_v1",
        "seeds": list(SEEDS),
        "regimes": {},
        "calibration_intervention": {},
        "pure_label_shift_fixture": pure_ls,
        "quadrature_validation": validation,
    }
    npz_out: dict[str, np.ndarray] = {}

    for reg in REGIMES:
        per_seed_oracle: list[dict[str, Any]] = []
        per_seed_learned: list[dict[str, Any]] = []
        emap_diffs: list[float] = []
        cc_shifts: list[float] = []
        uni_a_cc_shifts: list[float] = []
        calib_runs: list[dict[str, Any]] = []

        for seed in SEEDS:
            bundle, latent = _build_regime(reg, seed)
            sa = bundle.role_indices("source_assess")
            ta = bundle.role_indices("target_assess")
            sel = bundle.role_indices("source_select")

            y_sa, g_sa, sid_sa = bundle.target[sa], bundle.group_id[sa], bundle.sample_id[sa]
            y_ta, g_ta, sid_ta = bundle.target[ta], bundle.group_id[ta], bundle.sample_id[ta]
            y_sel, g_sel, sid_sel = bundle.target[sel], bundle.group_id[sel], bundle.sample_id[sel]
            a_sa, b_sa = bundle.modality_a[sa], bundle.modality_b[sa]
            a_ta, b_ta = bundle.modality_a[ta], bundle.modality_b[ta]
            clean_ta = None
            if reg == "5_marginal_degradation":
                assert latent["clean_b0"] is not None
                clean_ta = np.asarray(latent["clean_b0"][ta], dtype=np.float64)

            prefix = f"{reg}__s{seed}"
            for name, arr in (
                ("sel_target", y_sel), ("sel_group_id", g_sel), ("sel_sample_id", sid_sel),
                ("sa_target", y_sa), ("sa_group_id", g_sa), ("sa_sample_id", sid_sa),
                ("ta_target", y_ta), ("ta_group_id", g_ta), ("ta_sample_id", sid_ta),
                ("sa_modality_a", a_sa), ("sa_modality_b", b_sa),
                ("ta_modality_a", a_ta), ("ta_modality_b", b_ta),
            ):
                npz_out[f"{prefix}__{name}"] = np.asarray(arr)
            if clean_ta is not None:
                npz_out[f"{prefix}__ta_privileged_clean_b0"] = clean_ta

            # --- Oracle evaluation (transported primary and separate references) ---
            oracle_roles: dict[str, dict[str, np.ndarray]] = {"sa": {}, "ta": {}}
            for role, a_arr, b_arr in (("sa", a_sa, b_sa), ("ta", a_ta, b_ta)):
                role_clean = clean_ta if (role == "ta" and clean_ta is not None) else None
                preds_o = _oracle_predictions(reg, a_arr, b_arr, role, clean_b0=role_clean)
                for oname, pos in preds_o.items():
                    logits = _two_class_logits(pos)
                    oracle_roles[role][oname] = logits
                    npz_out[f"{prefix}__oracle__{oname}__{role}"] = logits

            def oracle_metrics(role: str, y: np.ndarray, g: np.ndarray) -> dict[str, dict[str, float]]:
                return {
                    oname: _evaluate(logits, y, g, 2)
                    for oname, logits in oracle_roles[role].items()
                }

            om_sa = oracle_metrics("sa", y_sa, g_sa)
            om_ta = oracle_metrics("ta", y_ta, g_ta)
            transp_sa = _decompose(
                om_sa["transported_uni"]["nll_unclipped_group_macro"],
                om_sa["transported_add"]["nll_unclipped_group_macro"],
                om_sa["transported_int"]["nll_unclipped_group_macro"],
            )
            transp_ta = _decompose(
                om_ta["transported_uni"]["nll_unclipped_group_macro"],
                om_ta["transported_add"]["nll_unclipped_group_macro"],
                om_ta["transported_int"]["nll_unclipped_group_macro"],
            )
            envb_sa = _decompose(
                om_sa["env_bayes_uni"]["nll_unclipped_group_macro"],
                om_sa["env_bayes_add"]["nll_unclipped_group_macro"],
                om_sa["env_bayes_int"]["nll_unclipped_group_macro"],
            )
            envb_ta = _decompose(
                om_ta["env_bayes_uni"]["nll_unclipped_group_macro"],
                om_ta["env_bayes_add"]["nll_unclipped_group_macro"],
                om_ta["env_bayes_int"]["nll_unclipped_group_macro"],
            )
            trans_names = ("transported_uni", "transported_add", "transported_int")
            envb_names = ("env_bayes_uni", "env_bayes_add", "env_bayes_int")
            oracle_seed_rec: dict[str, Any] = {
                "seed": seed,
                "transported": {
                    "U_src": transp_sa["U"], "I_src": transp_sa["I"], "M_src": transp_sa["M"],
                    "U_tgt": transp_ta["U"], "I_tgt": transp_ta["I"], "M_tgt": transp_ta["M"],
                    "L_I": float(transp_sa["I"] - transp_ta["I"]),
                    "metrics": {
                        "sa": {k: om_sa[k] for k in trans_names},
                        "ta": {k: om_ta[k] for k in trans_names},
                    },
                },
                "env_bayes_reference": {
                    "transported": False,
                    "U_src": envb_sa["U"], "I_src": envb_sa["I"], "M_src": envb_sa["M"],
                    "U_tgt": envb_ta["U"], "I_tgt": envb_ta["I"], "M_tgt": envb_ta["M"],
                    "L_I": float(envb_sa["I"] - envb_ta["I"]),
                    "metrics": {
                        "sa": {k: om_sa[k] for k in envb_names},
                        "ta": {k: om_ta[k] for k in envb_names},
                    },
                },
            }
            oracle_seed_gates: dict[str, bool] = {
                "identity_m_eq_u_plus_i_source": bool(abs(transp_sa["M"] - (transp_sa["U"] + transp_sa["I"])) <= IDENTITY_TOL),
                "identity_m_eq_u_plus_i_target": bool(abs(transp_ta["M"] - (transp_ta["U"] + transp_ta["I"])) <= IDENTITY_TOL),
                "env_bayes_identity_source": bool(abs(envb_sa["M"] - (envb_sa["U"] + envb_sa["I"])) <= IDENTITY_TOL),
                "env_bayes_identity_target": bool(abs(envb_ta["M"] - (envb_ta["U"] + envb_ta["I"])) <= IDENTITY_TOL),
                "all_oracle_logits_finite": bool(
                    all(np.all(np.isfinite(logits)) for role in ("sa", "ta") for logits in oracle_roles[role].values())
                ),
                "oracle_identity_tol_1e-12": True,
            }
            if reg == "5_marginal_degradation":
                r_add_tgt = om_ta["transported_add"]["nll_unclipped_group_macro"]
                r_fixed = om_ta["transported_int"]["nll_unclipped_group_macro"]
                r_cond = om_ta["env_bayes_int"]["nll_unclipped_group_macro"]
                r_priv = om_ta["privileged_clean_int"]["nll_unclipped_group_macro"]
                oracle_seed_rec["privileged_clean_reference"] = {
                    "transported": False,
                    "privileged_clean_used": True,
                    "risk_privileged_clean_int_tgt": r_priv,
                    "I_tgt_privileged_clean": float(r_add_tgt - r_priv),
                    "R_conditional_bayes_target": r_cond,
                    "R_transported_fixed_target": r_fixed,
                }
                oracle_seed_gates.update({
                    "posterior_target_bayes_beats_add": bool(r_cond < r_add_tgt),
                    "posterior_target_bayes_beats_transported_fixed": bool(r_cond < r_fixed),
                    "privileged_clean_le_conditional_bayes_plus_tol": bool(r_priv <= r_cond + 1e-9),
                    "privileged_clean_lt_transported_fixed": bool(r_priv < r_fixed),
                })
            oracle_seed_rec["gates"] = oracle_seed_gates
            per_seed_oracle.append(oracle_seed_rec)

            # --- Learned models_v2 (exact deterministic rerun of historical configuration) ---
            b_cc, cc_receipt = apply_class_conditional_repairing(bundle, seed=100 + seed, roles=("source_assess",))
            res = fit_and_predict_til_v2(
                bundle,
                hidden_dim=64,
                seed=seed,
                epochs=80,
                run_emap=True,
                extra_eval={"sa_cc": (b_cc.modality_a[sa], b_cc.modality_b[sa])},
            )
            preds = res["preds"]
            for mname in MODEL_NAMES:
                for role_name in ("source_select", "source_assess", "target_assess", "sa_cc"):
                    npz_out[f"{prefix}__pred__{role_name}__{mname}"] = np.asarray(preds[mname][role_name], dtype=np.float32)
            emap = res["emap"]
            for ek in ("source_sub_idx", "target_sub_idx", "source_emap_int_erm", "target_emap_int_erm", "source_emap_add_cap"):
                npz_out[f"{prefix}__emap__{ek}"] = np.asarray(emap[ek])

            # Comparator selection on source_select only.
            sel_nll = {
                m: _evaluate(preds[m]["source_select"], y_sel, g_sel, 2)["nll_unclipped_group_macro"]
                for m in MODEL_NAMES
            }
            best_uni = min(UNI_POOL, key=lambda m: sel_nll[m])
            best_add = min(ADD_POOL, key=lambda m: sel_nll[m])

            model_metrics: dict[str, dict[str, dict[str, float]]] = {}
            for mname in MODEL_NAMES:
                model_metrics[mname] = {
                    "source_select": _evaluate(preds[mname]["source_select"], y_sel, g_sel, 2),
                    "source_assess": _evaluate(preds[mname]["source_assess"], y_sa, g_sa, 2),
                    "target_assess": _evaluate(preds[mname]["target_assess"], y_ta, g_ta, 2),
                    "sa_cc": _evaluate(preds[mname]["sa_cc"], y_sa, g_sa, 2),
                }
            l_sa = {m: model_metrics[m]["source_assess"]["nll_unclipped_group_macro"] for m in (best_uni, best_add, "int_erm")}
            l_ta = {m: model_metrics[m]["target_assess"]["nll_unclipped_group_macro"] for m in (best_uni, best_add, "int_erm")}
            d_l_sa = _decompose(l_sa[best_uni], l_sa[best_add], l_sa["int_erm"])
            d_l_ta = _decompose(l_ta[best_uni], l_ta[best_add], l_ta["int_erm"])

            src_sub = np.asarray(emap["source_sub_idx"], dtype=np.int64)
            tgt_sub = np.asarray(emap["target_sub_idx"], dtype=np.int64)
            e_nll = _evaluate(emap["source_emap_int_erm"], y_sa[src_sub], g_sa[src_sub], 2)["nll_unclipped_group_macro"]
            i_sub = _evaluate(preds["int_erm"]["source_assess"][src_sub], y_sa[src_sub], g_sa[src_sub], 2)["nll_unclipped_group_macro"]
            emap_sa_diff = float(e_nll - i_sub)
            emap_diffs.append(emap_sa_diff)
            cc_int = model_metrics["int_erm"]["sa_cc"]["nll_unclipped_group_macro"]
            cc_shift = float(cc_int - model_metrics["int_erm"]["source_assess"]["nll_unclipped_group_macro"])
            cc_shifts.append(cc_shift)
            uni_cc_diff = float(
                np.max(np.abs(preds["unimodal_a"]["sa_cc"] - preds["unimodal_a"]["source_assess"]))
            )
            uni_a_cc_shifts.append(uni_cc_diff)

            learned_seed_rec = {
                "seed": seed,
                "selected_add": best_add,
                "selected_uni": best_uni,
                "transported_decomposition": {
                    "U_src": d_l_sa["U"], "I_src": d_l_sa["I"], "M_src": d_l_sa["M"],
                    "U_tgt": d_l_ta["U"], "I_tgt": d_l_ta["I"], "M_tgt": d_l_ta["M"],
                    "L_I": float(d_l_sa["I"] - d_l_ta["I"]),
                },
                "risks": {"source_assess": l_sa, "target_assess": l_ta},
                "metrics": model_metrics,
                "emap_sa_diff": emap_sa_diff,
                "emap_target_metrics": _evaluate(emap["target_emap_int_erm"], y_ta[tgt_sub], g_ta[tgt_sub], 2),
                "emap_source_sub_idx": [int(x) for x in src_sub.tolist()],
                "emap_target_sub_idx": [int(x) for x in tgt_sub.tolist()],
                "cc_receipt": cc_receipt,
                "cc_repair_int_erm_shift": cc_shift,
                "unimodal_a_cc_max_abs_logit_diff": uni_cc_diff,
                "config_hash": res["config_hash"],
                "int_erm_state_sha256": res["int_erm_state_sha256"],
            }
            learned_seed_gates = {
                "identity_m_eq_u_plus_i_source": bool(abs(d_l_sa["M"] - (d_l_sa["U"] + d_l_sa["I"])) <= IDENTITY_TOL),
                "identity_m_eq_u_plus_i_target": bool(abs(d_l_ta["M"] - (d_l_ta["U"] + d_l_ta["I"])) <= IDENTITY_TOL),
                "selected_comparators_from_source_select": True,
                "unimodal_a_exact_cc_invariance": bool(uni_cc_diff == 0.0),
                "emap_subset_valid_unique_le_300": bool(
                    src_sub.ndim == 1 and len(src_sub) > 0 and len(src_sub) <= 300
                    and len(set(src_sub.tolist())) == len(src_sub)
                    and int(src_sub.min()) >= 0 and int(src_sub.max()) < len(y_sa)
                ),
                "all_learned_finite": bool(
                    all(np.all(np.isfinite(preds[m][r])) for m in MODEL_NAMES for r in ("source_select", "source_assess", "target_assess", "sa_cc"))
                ),
            }
            learned_seed_rec["gates"] = learned_seed_gates
            per_seed_learned.append(learned_seed_rec)

            if reg in ("2_additive", "3_stable_xor"):
                cal = _fit_calibration_intervention(
                    reg,
                    seed,
                    best_add,
                    preds,
                    {"sel": y_sel, "sa": y_sa, "ta": y_ta},
                    {"sel": g_sel, "sa": g_sa, "ta": g_ta},
                )
                cal["selected_add_model"] = best_add
                calib_runs.append(cal)

        def _agg_oracle(key: str) -> dict[str, float]:
            vals = [r[key] for r in per_seed_oracle]
            return {
                "U_src": float(np.mean([v["U_src"] for v in vals])),
                "I_src": float(np.mean([v["I_src"] for v in vals])),
                "M_src": float(np.mean([v["M_src"] for v in vals])),
                "U_tgt": float(np.mean([v["U_tgt"] for v in vals])),
                "I_tgt": float(np.mean([v["I_tgt"] for v in vals])),
                "M_tgt": float(np.mean([v["M_tgt"] for v in vals])),
                "L_I": float(np.mean([v["L_I"] for v in vals])),
            }

        oracle_transport_mean = _agg_oracle("transported")
        oracle_envb_mean = _agg_oracle("env_bayes_reference")
        learned_vals = [r["transported_decomposition"] for r in per_seed_learned]
        learned_mean = {
            k: float(np.mean([v[k] for v in learned_vals]))
            for k in ("U_src", "I_src", "M_src", "U_tgt", "I_tgt", "M_tgt", "L_I")
        }
        emap_sa_diff_mean = float(np.mean(emap_diffs))

        # Regime-level oracle gates on 5-seed mean, matching frozen protocol.
        ot = oracle_transport_mean
        oe = oracle_envb_mean
        transp_ps = [r["transported"] for r in per_seed_oracle]
        envb_ps = [r["env_bayes_reference"] for r in per_seed_oracle]

        def _zero_gate(values: list[float]) -> tuple[bool, float]:
            ok, tol, _ = _oracle_zero_gate(values, 0.02)
            return ok, tol

        def _add_zero_gate(gates: dict[str, bool], tols: dict[str, float], name: str, vals: list[float]) -> None:
            ok, tol = _zero_gate(vals)
            gates[f"{name}_abs_le_tol"] = ok
            tols[name] = tol

        oracle_gate_tolerances: dict[str, float] = {}
        oracle_gates: dict[str, bool] = {
            "per_seed_structural_gates": bool(all(all(r["gates"].values()) for r in per_seed_oracle)),
        }
        if reg == "1_unimodal_only":
            for name, key in (("U_src", "U_src"), ("U_tgt", "U_tgt"), ("I_src", "I_src"), ("I_tgt", "I_tgt"), ("L_I", "L_I")):
                _add_zero_gate(oracle_gates, oracle_gate_tolerances, name, [v[key] for v in transp_ps])
        elif reg == "2_additive":
            oracle_gates["U_src_ge_0.15"] = bool(ot["U_src"] >= 0.15)
            oracle_gates["U_tgt_ge_0.15"] = bool(ot["U_tgt"] >= 0.15)
            for name, key in (("I_src", "I_src"), ("I_tgt", "I_tgt"), ("L_I", "L_I")):
                _add_zero_gate(oracle_gates, oracle_gate_tolerances, name, [v[key] for v in transp_ps])
        elif reg == "3_stable_xor":
            _add_zero_gate(oracle_gates, oracle_gate_tolerances, "U_src", [v["U_src"] for v in transp_ps])
            _add_zero_gate(oracle_gates, oracle_gate_tolerances, "U_tgt", [v["U_tgt"] for v in transp_ps])
            oracle_gates["I_src_ge_0.25"] = bool(ot["I_src"] >= 0.25)
            oracle_gates["I_tgt_ge_0.25"] = bool(ot["I_tgt"] >= 0.25)
            _add_zero_gate(oracle_gates, oracle_gate_tolerances, "L_I", [v["L_I"] for v in transp_ps])
        elif reg == "4_reversal":
            oracle_gates["transported_I_src_ge_0.25"] = bool(ot["I_src"] >= 0.25)
            oracle_gates["transported_I_tgt_lt_0"] = bool(ot["I_tgt"] < 0.0)
            oracle_gates["transported_L_I_ge_0.50"] = bool(ot["L_I"] >= 0.50)
            oracle_gates["env_bayes_I_src_ge_0.25"] = bool(oe["I_src"] >= 0.25)
            oracle_gates["env_bayes_I_tgt_ge_0.25"] = bool(oe["I_tgt"] >= 0.25)
            _add_zero_gate(oracle_gates, oracle_gate_tolerances, "env_bayes_L_I", [v["L_I"] for v in envb_ps])
        elif reg == "5_marginal_degradation":
            oracle_gates["transported_I_src_ge_0.25"] = bool(ot["I_src"] >= 0.25)
            oracle_gates["transported_I_tgt_lt_I_src"] = bool(ot["I_tgt"] < ot["I_src"])
            oracle_gates["transported_L_I_gt_0"] = bool(ot["L_I"] > 0.0)
        elif reg == "6_conditional_intercept_shift":
            for prefix_g, vals, ps in (("transported", ot, transp_ps), ("env_bayes", oe, envb_ps)):
                _add_zero_gate(oracle_gates, oracle_gate_tolerances, f"{prefix_g}_I_src", [v["I_src"] for v in ps])
                _add_zero_gate(oracle_gates, oracle_gate_tolerances, f"{prefix_g}_I_tgt", [v["I_tgt"] for v in ps])
                oracle_gates[f"{prefix_g}_U_src_gt_0.02"] = bool(vals["U_src"] > 0.02)
                oracle_gates[f"{prefix_g}_U_tgt_gt_0.02"] = bool(vals["U_tgt"] > 0.02)

        # Regime-level learned gates (historical thresholds preserved).
        lm = learned_mean
        learned_gates: dict[str, bool] = {
            "per_seed_structural_gates": bool(all(all(r["gates"].values()) for r in per_seed_learned)),
        }
        if reg == "1_unimodal_only":
            learned_gates.update({
                "U_src_le_0.02": lm["U_src"] <= 0.02,
                "U_tgt_le_0.02": lm["U_tgt"] <= 0.02,
                "I_src_le_0.02": lm["I_src"] <= 0.02,
                "I_tgt_le_0.02": lm["I_tgt"] <= 0.02,
                "L_I_abs_le_0.02": abs(lm["L_I"]) <= 0.02,
            })
        elif reg == "2_additive":
            learned_gates.update({
                "U_src_ge_0.10": lm["U_src"] >= 0.10,
                "I_src_le_0.02": lm["I_src"] <= 0.02,
            })
        elif reg == "3_stable_xor":
            learned_gates.update({
                "I_src_ge_0.20": lm["I_src"] >= 0.20,
                "I_tgt_ge_0.20": lm["I_tgt"] >= 0.20,
                "EMAP_src_ge_0.15": emap_sa_diff_mean >= 0.15,
            })
        elif reg == "4_reversal":
            learned_gates.update({
                "I_src_ge_0.20": lm["I_src"] >= 0.20,
                "I_tgt_lt_0": lm["I_tgt"] < 0.0,
                "L_I_ge_0.40": lm["L_I"] >= 0.40,
            })
        elif reg == "5_marginal_degradation":
            learned_gates.update({
                "I_src_ge_0.20": lm["I_src"] >= 0.20,
                "I_tgt_lt_I_src": lm["I_tgt"] < lm["I_src"],
            })
        elif reg == "6_conditional_intercept_shift":
            learned_gates.update({
                "I_src_le_0.02": lm["I_src"] <= 0.02,
                "I_tgt_le_0.02": lm["I_tgt"] <= 0.02,
            })

        regime_rec: dict[str, Any] = {
            "oracle": {
                "transported": oracle_transport_mean,
                "env_bayes_reference": {"transported": False, **oracle_envb_mean},
            },
            "oracle_per_seed": per_seed_oracle,
            "learned": learned_mean,
            "learned_per_seed": per_seed_learned,
            "emap_sa_diff_mean": emap_sa_diff_mean,
            "emap_sa_diff_per_seed": emap_diffs,
            "cc_repair_int_erm_shift_mean": float(np.mean(cc_shifts)),
            "unimodal_a_cc_max_shift": float(np.max(uni_a_cc_shifts)),
            "oracle_gates": {k: bool(v) for k, v in oracle_gates.items()},
            "oracle_zero_gate_tolerances": oracle_gate_tolerances,
            "learned_gates": {k: bool(v) for k, v in learned_gates.items()},
            "qualified": bool(all(oracle_gates.values()) and all(learned_gates.values())),
        }
        if reg == "5_marginal_degradation":
            priv = [r["privileged_clean_reference"] for r in per_seed_oracle]
            regime_rec["oracle"]["privileged_clean_reference"] = {
                "transported": False,
                "risk_privileged_clean_int_tgt": float(np.mean([p["risk_privileged_clean_int_tgt"] for p in priv])),
                "I_tgt_privileged_clean": float(np.mean([p["I_tgt_privileged_clean"] for p in priv])),
                "R_conditional_bayes_target": float(np.mean([p["R_conditional_bayes_target"] for p in priv])),
                "R_transported_fixed_target": float(np.mean([p["R_transported_fixed_target"] for p in priv])),
            }
            regime_rec["oracle_gates"]["env_bayes_target_I_tgt_gt_0"] = bool(
                (np.mean([r["env_bayes_reference"]["metrics"]["ta"]["env_bayes_add"]["nll_unclipped_group_macro"] for r in per_seed_oracle])
                 - np.mean([r["env_bayes_reference"]["metrics"]["ta"]["env_bayes_int"]["nll_unclipped_group_macro"] for r in per_seed_oracle])) > 0.0
            )
            regime_rec["qualified"] = bool(all(regime_rec["oracle_gates"].values()) and all(learned_gates.values()))

        report["regimes"][reg] = regime_rec

        if calib_runs:
            agg_gates: dict[str, bool] = {}
            for run in calib_runs:
                for gk, gv in run["gates"].items():
                    agg_gates[f"s{run['seed']}__{gk}"] = bool(gv)
            report["calibration_intervention"][reg] = {
                "alpha": 5.0,
                "predictors_scope": "source_selected_additive_and_int_erm",
                "per_seed": calib_runs,
                "gates": agg_gates,
                "all_seed_predictor_gates_passed": bool(all(agg_gates.values())),
                "qualified": bool(all(agg_gates.values())),
            }

        print(
            f"[{reg}] oracle(I_src={oracle_transport_mean['I_src']:+.3f}, I_tgt={oracle_transport_mean['I_tgt']:+.3f}, "
            f"L_I={oracle_transport_mean['L_I']:+.3f}) | learned(U_src={lm['U_src']:+.3f}, I_src={lm['I_src']:+.3f}, "
            f"I_tgt={lm['I_tgt']:+.3f}, L_I={lm['L_I']:+.3f}, EMAP={emap_sa_diff_mean:+.3f}) | qualified={regime_rec['qualified']}",
            flush=True,
        )

    report["historical_learned_preservation"] = _check_historical_learned_preservation(report)
    report["all_gates_passed"] = bool(
        validation["all_passed"]
        and pure_ls["all_passed"]
        and all(r["qualified"] for r in report["regimes"].values())
        and all(c["qualified"] for c in report["calibration_intervention"].values())
        and report["historical_learned_preservation"]["all_passed"]
    )
    report["npz_manifest_sha256"] = _sha256_arr_manifest(npz_out)
    report["elapsed_seconds"] = float(time.time() - t0)

    np.savez_compressed(OUT_DIR / "til1h_synthetic_private_v1.npz", **npz_out)
    (OUT_DIR / "til1h_synthetic_results_v1.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"DONE in {report['elapsed_seconds']:.1f}s all_gates_passed={report['all_gates_passed']} -> {OUT_DIR}", flush=True)
    if not report["all_gates_passed"]:
        raise SystemExit("Corrected synthetic qualification gates failed; inspect til1h_synthetic_results_v1.json")


def _check_historical_learned_preservation(report: dict[str, Any]) -> dict[str, Any]:
    if not HIST_JSON.exists():
        return {"available": False, "all_passed": False, "reason": f"Missing {HIST_JSON}"}
    hist = json.loads(HIST_JSON.read_text(encoding="utf-8"))
    max_abs_diff = 0.0
    per_regime: dict[str, Any] = {}
    for reg_new, reg_old in HIST_REGIME_MAP.items():
        hist_vals = hist["regimes"][reg_old]["learned"]
        new_vals = report["regimes"][reg_new]["learned"]
        reg_max_diff = 0.0
        for k in ("U_src", "I_src", "M_src", "U_tgt", "I_tgt", "M_tgt", "L_I"):
            d = abs(float(new_vals[k]) - float(hist_vals[k]))
            reg_max_diff = max(reg_max_diff, d)
            max_abs_diff = max(max_abs_diff, d)
        per_regime[reg_new] = {
            "historical_key": reg_old,
            "max_abs_diff": float(reg_max_diff),
            "matched": bool(reg_max_diff <= 1e-6),
        }
    # Historical regime-7 seed-0 int_erm values
    cal_preserved: dict[str, Any] = {}
    for reg in ("2_additive", "3_stable_xor"):
        hkey = f"7_logit_miscalibration_{reg}"
        hvals = hist[hkey]
        new_cal = report["calibration_intervention"][reg]["per_seed"][0]["predictors"]["int_erm"]
        d_nll = abs(new_cal["base_metrics"]["nll_unclipped_group_macro"] - float(hvals["nll_unclipped_base"]))
        d_scale = abs(new_cal["scaled_5x_metrics"]["nll_unclipped_group_macro"] - float(hvals["nll_unclipped_scaled_5x"]))
        d_brier = abs(new_cal["base_metrics"]["brier_group_macro"] - float(hvals["brier_base"]))
        d_brier_s = abs(new_cal["scaled_5x_metrics"]["brier_group_macro"] - float(hvals["brier_scaled_5x"]))
        max_abs_diff = max(max_abs_diff, d_nll, d_scale, d_brier, d_brier_s)
        cal_preserved[reg] = {"max_abs_diff": float(max(d_nll, d_scale, d_brier, d_brier_s))}
    return {
        "available": True,
        "historical_json": str(HIST_JSON),
        "max_abs_diff": float(max_abs_diff),
        "per_regime": per_regime,
        "calibration_preservation": cal_preserved,
        "tolerance": 1e-6,
        "all_passed": bool(max_abs_diff <= 1e-6),
    }


if __name__ == "__main__":
    main()

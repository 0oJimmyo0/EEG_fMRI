"""TIL-1H H0.1: Independent replay of corrected synthetic fixtures, oracles, calibration, and gates.

Strictly avoids importing acmmm.til.baselines.*, metrics*, til1h_synthetic_qual, or production selection code.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

OUT_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results")
HIST_JSON = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1v-results/til1r_synthetic_qual.json")
SEEDS = [0, 1, 2, 3, 4]
REGIMES = [
    "1_unimodal_only",
    "2_additive",
    "3_stable_xor",
    "4_reversal",
    "5_marginal_degradation",
    "6_conditional_intercept_shift",
]
HIST_REGIME_MAP = {
    "1_unimodal_only": "1_unimodal_only",
    "2_additive": "2_additive",
    "3_stable_xor": "3_stable_xor",
    "4_reversal": "4_reversal",
    "5_marginal_degradation": "5_marginal_degradation",
    "6_conditional_intercept_shift": "6_class_prior_shift",
}
MODEL_NAMES = [
    "unimodal_a",
    "unimodal_b",
    "add_indep",
    "add_joint",
    "add_cap",
    "int_erm",
    "mro_adapted",
    "frozen_add_plus_res",
]
UNI_POOL = ("unimodal_a", "unimodal_b")
ADD_POOL = ("add_indep", "add_joint", "add_cap")
TEMP_BOUNDS = (-3.0, 3.0)
METRIC_KEYS = (
    "nll_unclipped_micro",
    "nll_unclipped_group_macro",
    "nll_unclipped_class_balanced",
    "nll_clipped_micro",
    "nll_clipped_group_macro",
    "nll_clipped_class_balanced",
    "brier_micro",
    "brier_group_macro",
    "bacc",
    "macro_f1",
)
ORACLE_POS_LOGITS_TRANSPORTED = ("transported_uni", "transported_add", "transported_int")
ORACLE_POS_LOGITS_ENVBAYES = ("env_bayes_uni", "env_bayes_add", "env_bayes_int")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _npz_manifest_sha256(npz: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(npz):
        a = np.ascontiguousarray(npz[k])
        h.update(k.encode("utf-8"))
        h.update(str(a.shape).encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def _gl_normal(n: int, bound: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    nodes = x * bound
    weights = w * bound * np.exp(-0.5 * nodes * nodes) / np.sqrt(2.0 * np.pi)
    return nodes, weights


def _composite_gl_normal(n_panels: int, n_nodes: int, bound: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    edges = np.linspace(-bound, bound, n_panels + 1)
    ns, ws = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        t = mid + half * x
        ns.append(t)
        ws.append(half * w * np.exp(-0.5 * t * t) / np.sqrt(2.0 * np.pi))
    return np.concatenate(ns), np.concatenate(ws)


def _log_sigmoid(z: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -z)


def _gl_logit(eta, a: np.ndarray) -> np.ndarray:
    nodes, w = _gl_normal(512)
    z = eta(np.asarray(a, dtype=np.float64)[:, None], nodes[None, :])
    lw = np.log(w)
    lp1 = logsumexp(lw[None, :] + _log_sigmoid(z), axis=-1)
    lp0 = logsumexp(lw[None, :] + _log_sigmoid(-z), axis=-1)
    return lp1 - lp0


def _posterior_logit_independent(a: np.ndarray, b_obs: np.ndarray) -> np.ndarray:
    nodes, w = _composite_gl_normal(10, 112, 8.0)
    bc = (np.asarray(b_obs, dtype=np.float64)[:, None] / 3.25) + np.sqrt(2.25 / 3.25) * nodes[None, :]
    z = 3.5 * np.tanh(2.5 * np.asarray(a, dtype=np.float64)[:, None] * bc)
    lw = np.log(w)
    lp1 = logsumexp(lw[None, :] + _log_sigmoid(z), axis=-1)
    lp0 = logsumexp(lw[None, :] + _log_sigmoid(-z), axis=-1)
    return lp1 - lp0


def _two_class(pos: np.ndarray) -> np.ndarray:
    z = np.zeros((len(pos), 2), dtype=np.float64)
    z[:, 1] = np.asarray(pos, dtype=np.float64)
    return z


def _metrics(logits: np.ndarray, y: np.ndarray, g: np.ndarray, n_classes: int = 2) -> dict[str, float]:
    x = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite prediction logits detected")
    if x.ndim != 2 or x.shape[0] != len(y) or x.shape[1] != n_classes:
        raise ValueError("Invalid prediction shape")
    if int(np.min(y)) < 0 or int(np.max(y)) >= n_classes:
        raise ValueError("Invalid label outside class range")
    m = np.max(x, axis=1, keepdims=True)
    shifted = x - m
    lse = m[:, 0] + np.log(np.sum(np.exp(shifted), axis=1))
    unclip = lse - x[np.arange(len(y)), y]
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0 - 1e-7)
    clip = -np.log(p_true)
    onehot = np.eye(n_classes, dtype=np.float64)[y]
    brier = np.sum((probs - onehot) ** 2, axis=1)
    uniq_g = np.unique(g)
    preds = np.argmax(x, axis=1)
    recalls, f1s = [], []
    for c in range(n_classes):
        mask = y == c
        if np.any(mask):
            tp = int(np.sum((preds == c) & mask))
            fn = int(np.sum((preds != c) & mask))
            fp = int(np.sum((preds == c) & (~mask)))
            recalls.append(tp / max(tp + fn, 1))
            denom = 2 * tp + fp + fn
            f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    cls_present = [c for c in range(n_classes) if np.any(y == c)]
    return {
        "nll_unclipped_micro": float(np.mean(unclip)),
        "nll_unclipped_group_macro": float(np.mean([float(np.mean(unclip[g == u])) for u in uniq_g])),
        "nll_unclipped_class_balanced": float(np.mean([float(np.mean(unclip[y == c])) for c in cls_present])),
        "nll_clipped_micro": float(np.mean(clip)),
        "nll_clipped_group_macro": float(np.mean([float(np.mean(clip[g == u])) for u in uniq_g])),
        "nll_clipped_class_balanced": float(np.mean([float(np.mean(clip[y == c])) for c in cls_present])),
        "brier_micro": float(np.mean(brier)),
        "brier_group_macro": float(np.mean([float(np.mean(brier[g == u])) for u in uniq_g])),
        "bacc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
    }


def _decomp(r_uni: float, r_add: float, r_int: float) -> dict[str, float]:
    u = float(r_uni - r_add)
    i = float(r_add - r_int)
    m = float(r_uni - r_int)
    if abs(m - (u + i)) > 1e-12:
        raise ValueError(f"Decomposition identity violated: {m} != {u}+{i}")
    return {"U": u, "I": i, "M": m}


def _check_metric_block(calc: dict[str, float], saved: dict[str, Any], label: str, tol: float, diffs: list[float]) -> None:
    for k in METRIC_KEYS:
        sv = saved.get(k)
        if sv is None:
            raise ValueError(f"Missing metric {label}.{k}")
        fv = float(sv)
        if not np.isfinite(fv):
            raise ValueError(f"Non-finite stored metric {label}.{k}")
        d = abs(calc[k] - fv)
        diffs.append(d)
        if d > tol:
            raise ValueError(f"Metric mismatch {label}.{k}: {d} > {tol}")


def _check_float_close(got: float, saved: Any, label: str, tol: float, diffs: list[float]) -> None:
    fv = float(saved)
    if not np.isfinite(fv):
        raise ValueError(f"Non-finite stored value {label}")
    d = abs(float(got) - fv)
    diffs.append(d)
    if d > tol:
        raise ValueError(f"Value mismatch {label}: {d} > {tol}")


def _zero_tol(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return float(max(0.02, 3.0 * se))


def _deterministic_group_subset(group_id: np.ndarray, max_n: int = 300, seed: int = 0) -> np.ndarray:
    n = len(group_id)
    if n <= max_n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(group_id)
    per_g = max(1, max_n // len(uniq_g))
    chosen = []
    for g in uniq_g:
        idxs = np.where(group_id == g)[0]
        k = min(len(idxs), per_g)
        chosen.extend(rng.choice(idxs, size=k, replace=False).tolist())
    if len(chosen) < max_n:
        rem = np.setdiff1d(np.arange(n), np.asarray(chosen, dtype=np.int64))
        extra = rng.choice(rem, size=min(len(rem), max_n - len(chosen)), replace=False)
        chosen.extend(extra.tolist())
    return np.sort(np.asarray(chosen[:max_n], dtype=np.int64))


def _unclip_micro(logits: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=1, keepdims=True)
    shifted = x - m
    lse = m[:, 0] + np.log(np.sum(np.exp(shifted), axis=1))
    return float(np.mean(lse - x[np.arange(len(y)), y]))


def _verify_oracle_predictions(
    reg: str, role: str, a_full: np.ndarray, b_full: np.ndarray, stored: dict[str, np.ndarray],
    clean_ta: np.ndarray | None, diffs: list[float],
) -> None:
    exp_keys = {f"{t}_{k}" for t in ("transported", "env_bayes") for k in ("uni", "add", "int")}
    if reg == "5_marginal_degradation" and role == "ta":
        exp_keys.add("privileged_clean_int")
    if set(stored.keys()) != exp_keys:
        raise ValueError(f"Oracle key set mismatch {reg}/{role}: {set(stored)} vs {exp_keys}")
    a0 = np.asarray(a_full[:, 0], dtype=np.float64)
    b0 = np.asarray(b_full[:, 0], dtype=np.float64)
    z0 = np.zeros_like(a0)

    def _expect(name: str, expected_pos: np.ndarray, *, tol: float) -> None:
        arr = np.asarray(stored[name], dtype=np.float64)
        if arr.shape != (len(a0), 2):
            raise ValueError(f"Oracle logits shape mismatch {reg}/{role}/{name}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite oracle logits {reg}/{role}/{name}")
        if not np.allclose(arr[:, 0], 0.0, atol=tol, rtol=0.0):
            raise ValueError(f"Oracle class-0 logit not zero {reg}/{role}/{name}")
        d = float(np.max(np.abs(arr[:, 1] - np.asarray(expected_pos, dtype=np.float64))))
        diffs.append(d)
        if d > tol:
            raise ValueError(f"Oracle formula mismatch {reg}/{role}/{name}: {d} > {tol}")

    if reg == "1_unimodal_only":
        for t in ("transported", "env_bayes"):
            for k in ("uni", "add", "int"):
                _expect(f"{t}_{k}", 2.5 * a0, tol=1e-12)
    elif reg == "2_additive":
        q = _gl_logit(lambda av, bv: 2.0 * av + 2.0 * bv, a0)
        add = 2.0 * a0 + 2.0 * b0
        for t in ("transported", "env_bayes"):
            _expect(f"{t}_uni", q, tol=1e-8)
            _expect(f"{t}_add", add, tol=1e-12)
            _expect(f"{t}_int", add, tol=1e-12)
    elif reg == "3_stable_xor":
        z = 3.5 * np.tanh(2.5 * a0 * b0)
        for t in ("transported", "env_bayes"):
            _expect(f"{t}_uni", z0, tol=1e-12)
            _expect(f"{t}_add", z0, tol=1e-12)
            _expect(f"{t}_int", z, tol=1e-12)
    elif reg == "4_reversal":
        z_pos = 3.5 * np.tanh(2.5 * a0 * b0)
        for t in ("transported", "env_bayes"):
            _expect(f"{t}_uni", z0, tol=1e-12)
            _expect(f"{t}_add", z0, tol=1e-12)
        _expect("transported_int", z_pos, tol=1e-12)
        _expect("env_bayes_int", -z_pos if role == "ta" else z_pos, tol=1e-12)
    elif reg == "5_marginal_degradation":
        fixed = 3.5 * np.tanh(2.5 * a0 * b0)
        for t in ("transported", "env_bayes"):
            _expect(f"{t}_uni", z0, tol=1e-12)
            _expect(f"{t}_add", z0, tol=1e-12)
        _expect("transported_int", fixed, tol=1e-12)
        if role == "ta":
            _expect("env_bayes_int", _posterior_logit_independent(a0, b0), tol=1e-8)
            if clean_ta is None:
                raise ValueError("Missing privileged clean target array for marginal regime")
            if len(clean_ta) != len(a0):
                raise ValueError("Privileged clean target array length mismatch")
            # Verify primary transported target uses observed features, not hidden clean latent.
            stored_trans = np.asarray(stored["transported_int"], dtype=np.float64)[:, 1]
            clean_formula = 3.5 * np.tanh(2.5 * a0 * np.asarray(clean_ta, dtype=np.float64))
            diff_clean = float(np.max(np.abs(stored_trans - clean_formula)))
            if diff_clean <= 1e-8:
                raise ValueError("Transported marginal predictor appears to access privileged clean latent")
            _expect("privileged_clean_int", clean_formula, tol=1e-12)
        else:
            _expect("env_bayes_int", fixed, tol=1e-12)
    elif reg == "6_conditional_intercept_shift":
        offset = 1.8 if role == "ta" else 0.0
        q_src = _gl_logit(lambda av, bv: 2.0 * av + 2.0 * bv, a0)
        q_env = _gl_logit(lambda av, bv: 2.0 * av + 2.0 * bv + offset, a0) if offset else q_src
        add_src = 2.0 * a0 + 2.0 * b0
        add_env = add_src + offset
        _expect("transported_uni", q_src, tol=1e-8)
        _expect("transported_add", add_src, tol=1e-12)
        _expect("transported_int", add_src, tol=1e-12)
        _expect("env_bayes_uni", q_env, tol=1e-8)
        _expect("env_bayes_add", add_env, tol=1e-12)
        _expect("env_bayes_int", add_env, tol=1e-12)
    else:
        raise ValueError(f"Unknown regime {reg}")


def _verify_pure_label_shift(saved: dict[str, Any], diffs: list[float]) -> dict[str, Any]:
    mu0 = np.asarray(saved["class_conditional_source"]["mu0"], dtype=np.float64)
    mu1 = np.asarray(saved["class_conditional_source"]["mu1"], dtype=np.float64)
    sigma = np.asarray(saved["class_conditional_source"]["cov"], dtype=np.float64)
    mu0_t = np.asarray(saved["class_conditional_target"]["mu0"], dtype=np.float64)
    mu1_t = np.asarray(saved["class_conditional_target"]["mu1"], dtype=np.float64)
    sigma_t = np.asarray(saved["class_conditional_target"]["cov"], dtype=np.float64)
    cond_invariant = bool(
        np.array_equal(mu0, mu0_t) and np.array_equal(mu1, mu1_t) and np.array_equal(sigma, sigma_t)
    )
    pi_s = np.asarray(saved["source_prior"], dtype=np.float64)
    pi_t = np.asarray(saved["target_prior"], dtype=np.float64)
    b_s = float(np.log(pi_s[1] / pi_s[0]))
    b_t = float(np.log(pi_t[1] / pi_t[0]))
    delta = float(b_t - b_s)
    expected_delta = float(np.log(0.25))
    shift_ok = bool(abs(saved["posterior_logit_shift"] - delta) <= 1e-12 and abs(delta - expected_delta) <= 1e-12)
    diff = mu1 - mu0
    sinv = np.linalg.inv(sigma)
    w = sinv @ diff
    c = float(-0.5 * (mu1 + mu0) @ sinv @ diff)
    v = float(diff @ sinv @ diff)
    m0 = float(w @ mu0 + c)
    m1 = float(w @ mu1 + c)
    nodes, weights = _gl_normal(512)

    def risk(pred_b: float, prior: np.ndarray) -> float:
        z0 = m0 + np.sqrt(v) * nodes + pred_b
        z1 = m1 + np.sqrt(v) * nodes + pred_b
        return float(
            prior[0] * np.sum(weights * np.logaddexp(0.0, z0))
            + prior[1] * np.sum(weights * np.logaddexp(0.0, -z1))
        )

    def uni_risk(prior: np.ndarray) -> float:
        var_a = float(sigma[0, 0])
        a0 = float(mu0[0]) + np.sqrt(var_a) * nodes
        a1 = float(mu1[0]) + np.sqrt(var_a) * nodes
        lp = float(np.log(prior[1] / prior[0]))

        def pred(a):
            return lp + (0.5 * (a - float(mu0[0])) ** 2 / var_a - 0.5 * (a - float(mu1[0])) ** 2 / var_a)

        return float(
            prior[0] * np.sum(weights * np.logaddexp(0.0, pred(a0)))
            + prior[1] * np.sum(weights * np.logaddexp(0.0, -pred(a1)))
        )

    r_bs = risk(b_s, pi_s)
    r_bt = risk(b_t, pi_t)
    r_tr = risk(b_s, pi_t)
    r_us = uni_risk(pi_s)
    r_ut = uni_risk(pi_t)
    risks = {
        "source_bayes_additive": r_bs,
        "target_bayes_additive": r_bt,
        "target_transported_source_bayes": r_tr,
        "source_unimodal": r_us,
        "target_unimodal": r_ut,
    }
    for k, vv in risks.items():
        _check_float_close(vv, saved["risks"][k], f"pure_label_shift.{k}", 1e-9, diffs)
    u_s, u_t = r_us - r_bs, r_ut - r_bt
    _check_float_close(u_s, saved["utilities"]["U_src"], "pure_label_shift.U_src", 1e-9, diffs)
    _check_float_close(u_t, saved["utilities"]["U_tgt"], "pure_label_shift.U_tgt", 1e-9, diffs)
    if abs(float(saved["utilities"]["I_src"])) > 1e-12 or abs(float(saved["utilities"]["I_tgt"])) > 1e-12:
        raise ValueError("Pure label shift additive/interaction utility not zero")
    gates = {
        "class_conditional_invariant": cond_invariant,
        "prior_log_odds_shift_exact": shift_ok,
        "additive_equals_bayes_I_zero": True,
        "U_src_positive": bool(u_s > 0.0),
        "U_tgt_positive": bool(u_t > 0.0),
        "transported_worse_than_target_bayes": bool(r_tr > r_bt),
        "gl_reference_le_1e-9": bool(float(saved["gauss_legendre_reference_max_abs_diff"]) <= 1e-9),
    }
    if gates != saved["gates"]:
        raise ValueError(f"Pure-label-shift gate decision mismatch: {gates} vs {saved['gates']}")
    return {"gates": gates, "all_passed": bool(all(gates.values()))}


def _verify_quadrature_validation(saved: dict[str, Any], diffs: list[float]) -> dict[str, Any]:
    # Independent checks of symmetry and independent integration reference.
    a_grid = np.linspace(-4.0, 4.0, 17)
    eta = lambda av, bv: 2.0 * av + 2.0 * bv
    q_pos = _gl_logit(eta, a_grid)
    q_neg = _gl_logit(eta, -a_grid)
    sym = float(np.max(np.abs(q_pos + q_neg)))
    q0 = abs(float(_gl_logit(eta, np.array([0.0]))[0]))
    if sym > 1e-12 or q0 > 1e-12:
        raise ValueError(f"Independent symmetry validation failed: {sym}, {q0}")
    # Posterior mean/variance independent dense integration
    b_test = np.linspace(-4.0, 4.0, 9)
    grid = np.linspace(-10.0, 10.0, 200001)
    prior = np.exp(-0.5 * grid * grid) / np.sqrt(2.0 * np.pi)
    lik = np.exp(-0.5 * ((b_test[:, None] - grid[None, :]) / 1.5) ** 2) / (1.5 * np.sqrt(2.0 * np.pi))
    wgt = prior[None, :] * lik
    norm = np.trapezoid(wgt, grid, axis=1)
    mean = np.trapezoid(wgt * grid[None, :], grid, axis=1) / norm
    var = np.trapezoid(wgt * (grid[None, :] - mean[:, None]) ** 2, grid, axis=1) / norm
    mean_err = float(np.max(np.abs(mean - b_test / 3.25)))
    var_err = float(np.max(np.abs(var - 2.25 / 3.25)))
    if mean_err > 1e-12 or var_err > 1e-12:
        raise ValueError(f"Independent posterior moment validation failed: {mean_err}, {var_err}")

    stored_gates = saved["gates"]
    if not all(bool(v) for v in stored_gates.values()):
        raise ValueError("Stored quadrature validation gate false")
    if "all_passed" in saved and not bool(saved["all_passed"]):
        raise ValueError("Stored quadrature all_passed false")
    return {
        "gates": {k: bool(v) for k, v in stored_gates.items()},
        "independent_symmetry_max_abs_err": sym,
        "independent_q_zero_abs": q0,
        "independent_posterior_mean_err": mean_err,
        "independent_posterior_var_err": var_err,
        "all_passed": bool(all(bool(v) for v in stored_gates.values())),
    }


def verify_and_replay(
    res: dict[str, Any],
    npz: dict[str, np.ndarray],
    historical: dict[str, Any] | None = None,
    *,
    tol: float = 1e-6,
) -> dict[str, Any]:
    diffs: list[float] = []
    gate_checks = 0

    if res.get("schema_version") != "til1h_synthetic_results_v1":
        raise ValueError("Unexpected results schema_version")
    if res.get("npz_manifest_sha256") is not None:
        recomputed_manifest = _npz_manifest_sha256(npz)
        if res["npz_manifest_sha256"] != recomputed_manifest:
            raise ValueError("NPZ artifact manifest checksum mismatch")
    if list(res.get("seeds", [])) != SEEDS:
        raise ValueError("Unexpected seeds list")
    if list(res.get("regimes", {}).keys()) != REGIMES:
        raise ValueError(f"Unexpected regimes: {list(res.get('regimes', {}).keys())}")

    # Independent quadrature and pure-label-shift fixtures
    quad_receipt = _verify_quadrature_validation(res["quadrature_validation"], diffs)
    pure_receipt = _verify_pure_label_shift(res["pure_label_shift_fixture"], diffs)

    all_gates: list[bool] = [quad_receipt["all_passed"], pure_receipt["all_passed"]]
    for reg in REGIMES:
        rcfg = res["regimes"][reg]
        seed_oracle = rcfg["oracle_per_seed"]
        seed_learned = rcfg["learned_per_seed"]
        if [int(x["seed"]) for x in seed_oracle] != SEEDS or [int(x["seed"]) for x in seed_learned] != SEEDS:
            raise ValueError(f"Unexpected seed coverage in {reg}")

        oracle_quant: dict[str, list[float]] = {k: [] for k in ("U_src", "I_src", "M_src", "U_tgt", "I_tgt", "M_tgt", "L_I")}
        envb_quant: dict[str, list[float]] = {k: [] for k in oracle_quant}
        learned_quant: dict[str, list[float]] = {k: [] for k in oracle_quant}
        emap_diffs: list[float] = []
        uni_cc_shifts: list[float] = []
        cc_shifts: list[float] = []

        for seed_pos, seed in enumerate(SEEDS):
            prefix = f"{reg}__s{seed}"
            required = ("sel_target", "sel_group_id", "sel_sample_id", "sa_target", "sa_group_id", "sa_sample_id",
                        "ta_target", "ta_group_id", "ta_sample_id", "sa_modality_a", "sa_modality_b",
                        "ta_modality_a", "ta_modality_b")
            for rk in required:
                if f"{prefix}__{rk}" not in npz:
                    raise ValueError(f"Missing NPZ key {prefix}__{rk}")
            y_sel, g_sel, sid_sel = npz[f"{prefix}__sel_target"], npz[f"{prefix}__sel_group_id"], npz[f"{prefix}__sel_sample_id"]
            y_sa, g_sa, sid_sa = npz[f"{prefix}__sa_target"], npz[f"{prefix}__sa_group_id"], npz[f"{prefix}__sa_sample_id"]
            y_ta, g_ta, sid_ta = npz[f"{prefix}__ta_target"], npz[f"{prefix}__ta_group_id"], npz[f"{prefix}__ta_sample_id"]
            for role, y, g, sid, n_exp in (
                ("sel", y_sel, g_sel, sid_sel, 300), ("sa", y_sa, g_sa, sid_sa, 300), ("ta", y_ta, g_ta, sid_ta, 300)
            ):
                if len(y) != n_exp or len(g) != n_exp or len(sid) != n_exp:
                    raise ValueError(f"Unexpected split size for {reg} s{seed} {role}")
                if len(set(str(x) for x in sid.tolist())) != n_exp:
                    raise ValueError(f"Duplicate sample_id in {reg} s{seed} {role}")
                if not all(str(x).startswith(f"{reg}::s{seed}::") for x in sid[:3].tolist()):
                    raise ValueError(f"Sample identity prefix mismatch in {reg} s{seed} {role}")
                if int(np.min(y)) < 0 or int(np.max(y)) > 1:
                    raise ValueError(f"Invalid labels in {reg} s{seed} {role}")
            if set(g_sel.tolist()) & set(g_sa.tolist()) or set(g_sel.tolist()) & set(g_ta.tolist()) or set(g_sa.tolist()) & set(g_ta.tolist()):
                raise ValueError(f"Group leakage between roles in {reg} s{seed}")
            for role, feats in (
                ("sa", (npz[f"{prefix}__sa_modality_a"], npz[f"{prefix}__sa_modality_b"])),
                ("ta", (npz[f"{prefix}__ta_modality_a"], npz[f"{prefix}__ta_modality_b"])),
            ):
                if not all(np.all(np.isfinite(np.asarray(f, dtype=np.float64))) for f in feats):
                    raise ValueError(f"Non-finite features in {reg} s{seed} {role}")
                if np.asarray(feats[0]).ndim != 2 or np.asarray(feats[0]).shape[1] != 4:
                    raise ValueError(f"Unexpected feature shape in {reg} s{seed} {role}")

            # --- Oracle logit persistence, formulas, metrics, decomposition ---
            oracle_arrays_by_role: dict[str, dict[str, np.ndarray]] = {"sa": {}, "ta": {}}
            for role, a_full, b_full in (
                ("sa", npz[f"{prefix}__sa_modality_a"], npz[f"{prefix}__sa_modality_b"]),
                ("ta", npz[f"{prefix}__ta_modality_a"], npz[f"{prefix}__ta_modality_b"]),
            ):
                names = list(ORACLE_POS_LOGITS_TRANSPORTED) + list(ORACLE_POS_LOGITS_ENVBAYES)
                if reg == "5_marginal_degradation" and role == "ta":
                    names.append("privileged_clean_int")
                stored_logits = {}
                for name in names:
                    key = f"{prefix}__oracle__{name}__{role}"
                    if key not in npz:
                        raise ValueError(f"Missing oracle logits key {key}")
                    arr = np.asarray(npz[key], dtype=np.float64)
                    if not np.all(np.isfinite(arr)):
                        raise ValueError(f"Non-finite oracle logits {key}")
                    stored_logits[name] = arr
                    oracle_arrays_by_role[role][name] = arr
                clean_ta = None
                if reg == "5_marginal_degradation" and role == "ta":
                    ck = f"{prefix}__ta_privileged_clean_b0"
                    if ck not in npz:
                        raise ValueError("Missing privileged clean latent diagnostic array")
                    clean_ta = np.asarray(npz[ck], dtype=np.float64)
                _verify_oracle_predictions(reg, role, a_full, b_full, stored_logits, clean_ta, diffs)

            orec = seed_oracle[seed_pos]
            om_calc: dict[str, dict[str, dict[str, float]]] = {"sa": {}, "ta": {}}
            for role, y, g in (("sa", y_sa, g_sa), ("ta", y_ta, g_ta)):
                for name, logits in oracle_arrays_by_role[role].items():
                    m = _metrics(logits, y, g, 2)
                    om_calc[role][name] = m
                    if name in ORACLE_POS_LOGITS_TRANSPORTED:
                        saved_m = orec["transported"]["metrics"][role][name]
                    elif name in ORACLE_POS_LOGITS_ENVBAYES:
                        saved_m = orec["env_bayes_reference"]["metrics"][role][name]
                    else:
                        continue
                    _check_metric_block(m, saved_m, f"{reg}.s{seed}.oracle.{role}.{name}", tol, diffs)

            tsa = _decomp(
                om_calc["sa"]["transported_uni"]["nll_unclipped_group_macro"],
                om_calc["sa"]["transported_add"]["nll_unclipped_group_macro"],
                om_calc["sa"]["transported_int"]["nll_unclipped_group_macro"],
            )
            tta = _decomp(
                om_calc["ta"]["transported_uni"]["nll_unclipped_group_macro"],
                om_calc["ta"]["transported_add"]["nll_unclipped_group_macro"],
                om_calc["ta"]["transported_int"]["nll_unclipped_group_macro"],
            )
            esa = _decomp(
                om_calc["sa"]["env_bayes_uni"]["nll_unclipped_group_macro"],
                om_calc["sa"]["env_bayes_add"]["nll_unclipped_group_macro"],
                om_calc["sa"]["env_bayes_int"]["nll_unclipped_group_macro"],
            )
            eta = _decomp(
                om_calc["ta"]["env_bayes_uni"]["nll_unclipped_group_macro"],
                om_calc["ta"]["env_bayes_add"]["nll_unclipped_group_macro"],
                om_calc["ta"]["env_bayes_int"]["nll_unclipped_group_macro"],
            )
            exp_trans = {
                "U_src": tsa["U"], "I_src": tsa["I"], "M_src": tsa["M"],
                "U_tgt": tta["U"], "I_tgt": tta["I"], "M_tgt": tta["M"],
                "L_I": float(tsa["I"] - tta["I"]),
            }
            exp_envb = {
                "U_src": esa["U"], "I_src": esa["I"], "M_src": esa["M"],
                "U_tgt": eta["U"], "I_tgt": eta["I"], "M_tgt": eta["M"],
                "L_I": float(esa["I"] - eta["I"]),
            }
            for k in oracle_quant:
                _check_float_close(exp_trans[k], orec["transported"][k], f"{reg}.s{seed}.oracle.transported.{k}", tol, diffs)
                _check_float_close(exp_envb[k], orec["env_bayes_reference"][k], f"{reg}.s{seed}.oracle.env_bayes.{k}", tol, diffs)
                oracle_quant[k].append(exp_trans[k])
                envb_quant[k].append(exp_envb[k])
            if reg == "5_marginal_degradation":
                r_add_t = om_calc["ta"]["transported_add"]["nll_unclipped_group_macro"]
                r_fix = om_calc["ta"]["transported_int"]["nll_unclipped_group_macro"]
                r_cond = om_calc["ta"]["env_bayes_int"]["nll_unclipped_group_macro"]
                r_priv = om_calc["ta"]["privileged_clean_int"]["nll_unclipped_group_macro"]
                pref = orec["privileged_clean_reference"]
                _check_float_close(r_priv, pref["risk_privileged_clean_int_tgt"], "privileged_risk", tol, diffs)
                _check_float_close(r_add_t - r_priv, pref["I_tgt_privileged_clean"], "privileged_I", tol, diffs)
                _check_float_close(r_cond, pref["R_conditional_bayes_target"], "conditional_bayes_risk", tol, diffs)
                _check_float_close(r_fix, pref["R_transported_fixed_target"], "transported_fixed_risk", tol, diffs)
                if not (r_cond < r_add_t and r_cond < r_fix and r_priv <= r_cond + 1e-9 and r_priv < r_fix):
                    raise ValueError(f"Marginal oracle reference inequalities failed in {reg} s{seed}")

            # --- Learned model predictions and metrics ---
            preds: dict[str, dict[str, np.ndarray]] = {}
            for mname in MODEL_NAMES:
                preds[mname] = {}
                for role_name, n_exp in (("source_select", 300), ("source_assess", 300), ("target_assess", 300), ("sa_cc", 300)):
                    key = f"{prefix}__pred__{role_name}__{mname}"
                    if key not in npz:
                        raise ValueError(f"Missing prediction key {key}")
                    arr = np.asarray(npz[key], dtype=np.float64)
                    if arr.shape != (n_exp, 2):
                        raise ValueError(f"Prediction shape mismatch {key}: {arr.shape}")
                    if not np.all(np.isfinite(arr)):
                        raise ValueError(f"Non-finite prediction logits in {key}")
                    preds[mname][role_name] = arr
            lrec = seed_learned[seed_pos]
            lm_calc: dict[str, dict[str, dict[str, float]]] = {}
            for mname in MODEL_NAMES:
                lm_calc[mname] = {}
                for role_name, y, g in (
                    ("source_select", y_sel, g_sel), ("source_assess", y_sa, g_sa),
                    ("target_assess", y_ta, g_ta), ("sa_cc", y_sa, g_sa),
                ):
                    m = _metrics(preds[mname][role_name], y, g, 2)
                    lm_calc[mname][role_name] = m
                    if role_name not in lrec["metrics"][mname]:
                        raise ValueError(f"Missing stored learned metric block {reg}.s{seed}.{mname}.{role_name}")
                    _check_metric_block(m, lrec["metrics"][mname][role_name], f"{reg}.s{seed}.{mname}.{role_name}", tol, diffs)
            uni_sa = preds["unimodal_a"]["source_assess"]
            uni_cc = preds["unimodal_a"]["sa_cc"]
            if not np.array_equal(uni_sa, uni_cc):
                raise ValueError(f"unimodal_a logits changed under modality-B intervention in {reg} s{seed}")
            _check_float_close(0.0, lrec["unimodal_a_cc_max_abs_logit_diff"], f"{reg}.s{seed}.unimodal_a_cc", tol, diffs)
            sel_uni = min(UNI_POOL, key=lambda m: lm_calc[m]["source_select"]["nll_unclipped_group_macro"])
            sel_add = min(ADD_POOL, key=lambda m: lm_calc[m]["source_select"]["nll_unclipped_group_macro"])
            if lrec["selected_uni"] != sel_uni or lrec["selected_add"] != sel_add:
                raise ValueError(
                    f"Comparator selection mismatch in {reg} s{seed}: stored ({lrec['selected_uni']},{lrec['selected_add']}) "
                    f"vs recomputed ({sel_uni},{sel_add})"
                )
            lsa = _decomp(
                lm_calc[sel_uni]["source_assess"]["nll_unclipped_group_macro"],
                lm_calc[sel_add]["source_assess"]["nll_unclipped_group_macro"],
                lm_calc["int_erm"]["source_assess"]["nll_unclipped_group_macro"],
            )
            lta = _decomp(
                lm_calc[sel_uni]["target_assess"]["nll_unclipped_group_macro"],
                lm_calc[sel_add]["target_assess"]["nll_unclipped_group_macro"],
                lm_calc["int_erm"]["target_assess"]["nll_unclipped_group_macro"],
            )
            exp_learn = {
                "U_src": lsa["U"], "I_src": lsa["I"], "M_src": lsa["M"],
                "U_tgt": lta["U"], "I_tgt": lta["I"], "M_tgt": lta["M"],
                "L_I": float(lsa["I"] - lta["I"]),
            }
            for k in learned_quant:
                _check_float_close(exp_learn[k], lrec["transported_decomposition"][k], f"{reg}.s{seed}.learned.{k}", tol, diffs)
                learned_quant[k].append(exp_learn[k])

            # EMAP subset identity and metric replay
            src_sub = np.asarray(lrec["emap_source_sub_idx"], dtype=np.int64)
            tgt_sub = np.asarray(lrec["emap_target_sub_idx"], dtype=np.int64)
            exp_src_sub = _deterministic_group_subset(g_sa, max_n=300, seed=seed)
            exp_tgt_sub = _deterministic_group_subset(g_ta, max_n=300, seed=seed)
            if not np.array_equal(src_sub, exp_src_sub) or not np.array_equal(tgt_sub, exp_tgt_sub):
                raise ValueError(f"EMAP subset identity mismatch in {reg} s{seed}")
            npz_src_sub = np.asarray(npz[f"{prefix}__emap__source_sub_idx"], dtype=np.int64)
            npz_tgt_sub = np.asarray(npz[f"{prefix}__emap__target_sub_idx"], dtype=np.int64)
            if not np.array_equal(src_sub, npz_src_sub) or not np.array_equal(tgt_sub, npz_tgt_sub):
                raise ValueError(f"EMAP subset persisted array mismatch in {reg} s{seed}")
            if len(set(src_sub.tolist())) != len(src_sub) or len(set(tgt_sub.tolist())) != len(tgt_sub):
                raise ValueError(f"Duplicate indices in EMAP subset in {reg} s{seed}")
            emap_src_logits = np.asarray(npz[f"{prefix}__emap__source_emap_int_erm"], dtype=np.float64)
            emap_tgt_logits = np.asarray(npz[f"{prefix}__emap__target_emap_int_erm"], dtype=np.float64)
            if not np.all(np.isfinite(emap_src_logits)) or not np.all(np.isfinite(emap_tgt_logits)):
                raise ValueError(f"Non-finite EMAP predictions in {reg} s{seed}")
            e_sa = _metrics(emap_src_logits, y_sa[src_sub], g_sa[src_sub], 2)
            i_sub = _metrics(preds["int_erm"]["source_assess"][src_sub], y_sa[src_sub], g_sa[src_sub], 2)
            emap_diff = e_sa["nll_unclipped_group_macro"] - i_sub["nll_unclipped_group_macro"]
            _check_float_close(emap_diff, lrec["emap_sa_diff"], f"{reg}.s{seed}.emap_sa_diff", tol, diffs)
            emap_diffs.append(emap_diff)
            e_ta = _metrics(emap_tgt_logits, y_ta[tgt_sub], g_ta[tgt_sub], 2)
            _check_metric_block(e_ta, lrec["emap_target_metrics"], f"{reg}.s{seed}.emap_target", tol, diffs)
            _check_float_close(
                lm_calc["int_erm"]["sa_cc"]["nll_unclipped_group_macro"] - lm_calc["int_erm"]["source_assess"]["nll_unclipped_group_macro"],
                lrec["cc_repair_int_erm_shift"], f"{reg}.s{seed}.cc_shift", tol, diffs,
            )
            cc_shifts.append(float(lrec["cc_repair_int_erm_shift"]))
            uni_cc_shifts.append(float(lrec["unimodal_a_cc_max_abs_logit_diff"]))
            receipt = lrec.get("cc_receipt", {})
            for ck in ("n_total", "n_strata", "n_singleton_strata", "n_eligible", "n_fixed_points", "n_changed", "changed_rate"):
                if ck not in receipt:
                    raise ValueError(f"Missing CC receipt field {ck} in {reg} s{seed}")
            if int(receipt["n_total"]) != len(y_sa):
                raise ValueError(f"CC receipt n_total mismatch in {reg} s{seed}")

        # Oracle aggregate and gates
        def agg(vals: dict[str, list[float]]) -> dict[str, float]:
            return {k: float(np.mean(v)) for k, v in vals.items()}

        ot, oe = agg(oracle_quant), agg(envb_quant)
        lm = agg(learned_quant)
        saved_ot = {k: float(rcfg["oracle"]["transported"][k]) for k in ot}
        saved_oe = {k: float(rcfg["oracle"]["env_bayes_reference"][k]) for k in oe}
        saved_lm = {k: float(rcfg["learned"][k]) for k in lm}
        for k in ot:
            _check_float_close(ot[k], saved_ot[k], f"{reg}.oracle.transported.mean.{k}", tol, diffs)
            _check_float_close(oe[k], saved_oe[k], f"{reg}.oracle.env_bayes.mean.{k}", tol, diffs)
            _check_float_close(lm[k], saved_lm[k], f"{reg}.learned.mean.{k}", tol, diffs)
        _check_float_close(float(np.mean(emap_diffs)), rcfg["emap_sa_diff_mean"], f"{reg}.emap_sa_diff_mean", tol, diffs)
        _check_float_close(float(np.mean(cc_shifts)), rcfg["cc_repair_int_erm_shift_mean"], f"{reg}.cc_mean", tol, diffs)
        _check_float_close(float(np.max(uni_cc_shifts)), rcfg["unimodal_a_cc_max_shift"], f"{reg}.uni_cc_max", tol, diffs)

        # Recompute oracle gates independently
        og: dict[str, bool] = {
            "per_seed_structural_gates": bool(all(all(bool(v) for v in r["gates"].values()) for r in seed_oracle)),
        }
        tols: dict[str, float] = {}

        def _add_zero(name: str, vals: list[float]) -> None:
            tol_z = _zero_tol(vals)
            tols[name] = tol_z
            og[f"{name}_abs_le_tol"] = bool(abs(float(np.mean(vals))) <= tol_z)

        if reg == "1_unimodal_only":
            for name in ("U_src", "U_tgt", "I_src", "I_tgt", "L_I"):
                _add_zero(name, oracle_quant[name])
        elif reg == "2_additive":
            og["U_src_ge_0.15"] = bool(ot["U_src"] >= 0.15)
            og["U_tgt_ge_0.15"] = bool(ot["U_tgt"] >= 0.15)
            for name in ("I_src", "I_tgt", "L_I"):
                _add_zero(name, oracle_quant[name])
        elif reg == "3_stable_xor":
            _add_zero("U_src", oracle_quant["U_src"])
            _add_zero("U_tgt", oracle_quant["U_tgt"])
            og["I_src_ge_0.25"] = bool(ot["I_src"] >= 0.25)
            og["I_tgt_ge_0.25"] = bool(ot["I_tgt"] >= 0.25)
            _add_zero("L_I", oracle_quant["L_I"])
        elif reg == "4_reversal":
            og["transported_I_src_ge_0.25"] = bool(ot["I_src"] >= 0.25)
            og["transported_I_tgt_lt_0"] = bool(ot["I_tgt"] < 0.0)
            og["transported_L_I_ge_0.50"] = bool(ot["L_I"] >= 0.50)
            og["env_bayes_I_src_ge_0.25"] = bool(oe["I_src"] >= 0.25)
            og["env_bayes_I_tgt_ge_0.25"] = bool(oe["I_tgt"] >= 0.25)
            _add_zero("env_bayes_L_I", envb_quant["L_I"])
        elif reg == "5_marginal_degradation":
            og["transported_I_src_ge_0.25"] = bool(ot["I_src"] >= 0.25)
            og["transported_I_tgt_lt_I_src"] = bool(ot["I_tgt"] < ot["I_src"])
            og["transported_L_I_gt_0"] = bool(ot["L_I"] > 0.0)
            # Conditional-Bayes target I_tgt positivity from persisted oracle metrics
            cond_i = float(np.mean([
                r["env_bayes_reference"]["metrics"]["ta"]["env_bayes_add"]["nll_unclipped_group_macro"]
                - r["env_bayes_reference"]["metrics"]["ta"]["env_bayes_int"]["nll_unclipped_group_macro"]
                for r in seed_oracle
            ]))
            og["env_bayes_target_I_tgt_gt_0"] = bool(cond_i > 0.0)
        elif reg == "6_conditional_intercept_shift":
            for prefix_g, vals in (("transported", oracle_quant), ("env_bayes", envb_quant)):
                _add_zero(f"{prefix_g}_I_src", vals["I_src"])
                _add_zero(f"{prefix_g}_I_tgt", vals["I_tgt"])
                og[f"{prefix_g}_U_src_gt_0.02"] = bool(float(np.mean(vals["U_src"])) > 0.02)
                og[f"{prefix_g}_U_tgt_gt_0.02"] = bool(float(np.mean(vals["U_tgt"])) > 0.02)

        for k, v in og.items():
            if k not in rcfg["oracle_gates"]:
                raise ValueError(f"Missing stored oracle gate {reg}.{k}")
            if bool(rcfg["oracle_gates"][k]) != bool(v):
                raise ValueError(f"Gate decision mismatch {reg}.oracle_gates.{k}: stored {rcfg['oracle_gates'][k]} vs {v}")
            gate_checks += 1
        if set(rcfg["oracle_gates"].keys()) != set(og.keys()):
            raise ValueError(f"Unexpected oracle gate keys in {reg}")
        for k, vt in tols.items():
            if k not in rcfg["oracle_zero_gate_tolerances"]:
                raise ValueError(f"Missing stored oracle zero tolerance {reg}.{k}")
            _check_float_close(vt, rcfg["oracle_zero_gate_tolerances"][k], f"{reg}.oracle_tol.{k}", 1e-12, diffs)

        # Recompute learned gates independently
        lg: dict[str, bool] = {
            "per_seed_structural_gates": bool(all(all(bool(v) for v in r["gates"].values()) for r in seed_learned)),
        }
        if reg == "1_unimodal_only":
            lg.update({
                "U_src_le_0.02": bool(lm["U_src"] <= 0.02),
                "U_tgt_le_0.02": bool(lm["U_tgt"] <= 0.02),
                "I_src_le_0.02": bool(lm["I_src"] <= 0.02),
                "I_tgt_le_0.02": bool(lm["I_tgt"] <= 0.02),
                "L_I_abs_le_0.02": bool(abs(lm["L_I"]) <= 0.02),
            })
        elif reg == "2_additive":
            lg.update({"U_src_ge_0.10": bool(lm["U_src"] >= 0.10), "I_src_le_0.02": bool(lm["I_src"] <= 0.02)})
        elif reg == "3_stable_xor":
            lg.update({
                "I_src_ge_0.20": bool(lm["I_src"] >= 0.20),
                "I_tgt_ge_0.20": bool(lm["I_tgt"] >= 0.20),
                "EMAP_src_ge_0.15": bool(float(np.mean(emap_diffs)) >= 0.15),
            })
        elif reg == "4_reversal":
            lg.update({
                "I_src_ge_0.20": bool(lm["I_src"] >= 0.20),
                "I_tgt_lt_0": bool(lm["I_tgt"] < 0.0),
                "L_I_ge_0.40": bool(lm["L_I"] >= 0.40),
            })
        elif reg == "5_marginal_degradation":
            lg.update({
                "I_src_ge_0.20": bool(lm["I_src"] >= 0.20),
                "I_tgt_lt_I_src": bool(lm["I_tgt"] < lm["I_src"]),
            })
        elif reg == "6_conditional_intercept_shift":
            lg.update({"I_src_le_0.02": bool(lm["I_src"] <= 0.02), "I_tgt_le_0.02": bool(lm["I_tgt"] <= 0.02)})
        if set(lg.keys()) != set(rcfg["learned_gates"].keys()):
            raise ValueError(f"Unexpected learned gate keys in {reg}")
        for k, v in lg.items():
            if bool(rcfg["learned_gates"][k]) != bool(v):
                raise ValueError(
                    f"Gate decision mismatch {reg}.learned_gates.{k}: stored {rcfg['learned_gates'][k]} vs {v}"
                )
            gate_checks += 1
        exp_qual = bool(all(og.values()) and all(lg.values()))
        if bool(rcfg["qualified"]) != exp_qual:
            raise ValueError(f"Gate decision mismatch {reg}.qualified: stored {rcfg['qualified']} vs {exp_qual}")
        gate_checks += 1
        all_gates.append(exp_qual)

    # --- Calibration intervention independent replay ---
    if set(res["calibration_intervention"].keys()) != {"2_additive", "3_stable_xor"}:
        raise ValueError(f"Unexpected calibration regimes: {list(res['calibration_intervention'])}")
    for reg in ("2_additive", "3_stable_xor"):
        ccfg = res["calibration_intervention"][reg]
        if float(ccfg["alpha"]) != 5.0:
            raise ValueError(f"Unexpected calibration alpha in {reg}")
        if [int(x["seed"]) for x in ccfg["per_seed"]] != SEEDS:
            raise ValueError(f"Unexpected calibration seeds in {reg}")
        calc_gates: dict[str, bool] = {}
        for pos, cseed in enumerate(ccfg["per_seed"]):
            seed = SEEDS[pos]
            if int(cseed["seed"]) != seed or cseed["regime"] != reg:
                raise ValueError(f"Calibration seed/regime mismatch {reg} s{seed}")
            prefix = f"{reg}__s{seed}"
            y_sel = np.asarray(npz[f"{prefix}__sel_target"])
            y_ta = np.asarray(npz[f"{prefix}__ta_target"])
            g_ta = np.asarray(npz[f"{prefix}__ta_group_id"])
            lrec = res["regimes"][reg]["learned_per_seed"][pos]
            if cseed["selected_add_model"] != lrec["selected_add"]:
                raise ValueError(f"Calibration selected additive mismatch in {reg} s{seed}")
            if set(cseed["predictors"].keys()) != {cseed["selected_add_model"], "int_erm"}:
                raise ValueError(f"Calibration predictor scope mismatch in {reg} s{seed}")
            for pname, prec in cseed["predictors"].items():
                l_sel = np.asarray(npz[f"{prefix}__pred__source_select__{pname}"], dtype=np.float64)
                z = np.asarray(npz[f"{prefix}__pred__target_assess__{pname}"], dtype=np.float64)
                if not np.all(np.isfinite(l_sel)) or not np.all(np.isfinite(z)):
                    raise ValueError(f"Non-finite calibration logits in {reg} s{seed} {pname}")
                m_base = _metrics(z, y_ta, g_ta, 2)
                m_scaled = _metrics(5.0 * z, y_ta, g_ta, 2)
                _check_metric_block(m_base, prec["base_metrics"], f"{reg}.s{seed}.{pname}.cal_base", tol, diffs)
                _check_metric_block(m_scaled, prec["scaled_5x_metrics"], f"{reg}.s{seed}.{pname}.cal_scaled", tol, diffs)
                _check_float_close(abs(m_scaled["bacc"] - m_base["bacc"]), prec["bacc_abs_diff"], f"cal_bacc_{reg}_{seed}_{pname}", tol, diffs)
                _check_float_close(abs(m_scaled["macro_f1"] - m_base["macro_f1"]), prec["macro_f1_abs_diff"], f"cal_f1_{reg}_{seed}_{pname}", tol, diffs)
                _check_float_close(
                    m_scaled["nll_unclipped_group_macro"] - m_base["nll_unclipped_group_macro"],
                    prec["nll_unclipped_delta"], f"cal_nll_{reg}_{seed}_{pname}", tol, diffs,
                )
                _check_float_close(m_scaled["brier_group_macro"] - m_base["brier_group_macro"], prec["brier_delta"], f"cal_brier_{reg}_{seed}_{pname}", tol, diffs)

                def obj(log_t: float) -> float:
                    return _unclip_micro(l_sel / np.exp(log_t), y_sel)

                opt = minimize_scalar(obj, bounds=TEMP_BOUNDS, method="bounded")
                temp_saved = float(prec["source_only_temperature"]["temperature"])
                if not np.isfinite(temp_saved) or temp_saved <= 0.0:
                    raise ValueError(f"Non-positive temperature in {reg} s{seed} {pname}")
                if not (TEMP_BOUNDS[0] - 1e-9 <= float(np.log(temp_saved)) <= TEMP_BOUNDS[1] + 1e-9):
                    raise ValueError(f"Temperature outside frozen bounds in {reg} s{seed} {pname}")
                obj_at_saved = obj(float(np.log(temp_saved)))
                obj_indep = float(opt.fun)
                _check_float_close(obj_at_saved, prec["source_only_temperature"]["objective_opt"], f"cal_temp_obj_{reg}_{seed}_{pname}", 1e-6, diffs)
                if abs(obj_at_saved - obj_indep) > 1e-6:
                    raise ValueError(f"Temperature objective mismatch in {reg} s{seed} {pname}: {obj_at_saved} vs {obj_indep}")
                _check_float_close(obj(0.0), prec["source_only_temperature"]["objective_at_1"], f"cal_temp_raw_{reg}_{seed}_{pname}", tol, diffs)

                seeds_gates = {
                    "finite": bool(np.all(np.isfinite(z)) and np.all(np.isfinite(5.0 * z))),
                    "argmax_invariant": bool(np.array_equal(np.argmax(z, axis=1), np.argmax(5.0 * z, axis=1))),
                    "bacc_invariant": bool(abs(m_scaled["bacc"] - m_base["bacc"]) == 0.0),
                    "macro_f1_invariant": bool(abs(m_scaled["macro_f1"] - m_base["macro_f1"]) == 0.0),
                    "nll_unclipped_increases": bool(m_scaled["nll_unclipped_group_macro"] > m_base["nll_unclipped_group_macro"]),
                    "brier_increases": bool(m_scaled["brier_group_macro"] > m_base["brier_group_macro"]),
                    "temperature_positive_finite": bool(np.isfinite(temp_saved) and temp_saved > 0.0),
                    "temperature_within_frozen_bounds": bool(-3.0 - 1e-9 <= np.log(temp_saved) <= 3.0 + 1e-9),
                    "temperature_opt_le_raw": bool(obj_indep <= obj(0.0) + 1e-12),
                }
                if set(seeds_gates.keys()) != set(prec["gates"].keys()):
                    raise ValueError(f"Calibration gate key mismatch {reg} s{seed} {pname}")
                for gk, gv in seeds_gates.items():
                    if bool(prec["gates"][gk]) != bool(gv):
                        raise ValueError(
                            f"Gate decision mismatch {reg}.calibration.s{seed}.{pname}.{gk}: "
                            f"stored {prec['gates'][gk]} vs {gv}"
                        )
                    calc_gates[f"s{seed}__{pname}__{gk}"] = bool(gv)
                    gate_checks += 1
        if set(ccfg["gates"].keys()) != set(calc_gates.keys()):
            raise ValueError(f"Calibration aggregate gate key mismatch in {reg}")
        for gk, gv in calc_gates.items():
            if bool(ccfg["gates"][gk]) != bool(gv):
                raise ValueError(f"Gate decision mismatch {reg}.calibration.gates.{gk}")
        exp_cal_qual = bool(all(calc_gates.values()))
        if bool(ccfg["qualified"]) != exp_cal_qual or bool(ccfg["all_seed_predictor_gates_passed"]) != exp_cal_qual:
            raise ValueError(f"Calibration qualification mismatch in {reg}")
        gate_checks += 1
        all_gates.append(exp_cal_qual)

    # --- Historical preservation independent check ---
    hist_receipt: dict[str, Any] = {"available": historical is not None}
    if historical is not None:
        max_hd = 0.0
        for reg_new, reg_old in HIST_REGIME_MAP.items():
            old_vals = historical["regimes"][reg_old]["learned"]
            new_vals = res["regimes"][reg_new]["learned"]
            for k in ("U_src", "I_src", "M_src", "U_tgt", "I_tgt", "M_tgt", "L_I"):
                d = abs(float(new_vals[k]) - float(old_vals[k]))
                diffs.append(d)
                max_hd = max(max_hd, d)
                if d > 1e-6:
                    raise ValueError(f"Historical learned preservation mismatch {reg_new}.{k}: {d}")
        for reg in ("2_additive", "3_stable_xor"):
            hvals = historical[f"7_logit_miscalibration_{reg}"]
            p = res["calibration_intervention"][reg]["per_seed"][0]["predictors"]["int_erm"]
            checks = [
                (p["base_metrics"]["nll_unclipped_group_macro"], hvals["nll_unclipped_base"]),
                (p["scaled_5x_metrics"]["nll_unclipped_group_macro"], hvals["nll_unclipped_scaled_5x"]),
                (p["base_metrics"]["brier_group_macro"], hvals["brier_base"]),
                (p["scaled_5x_metrics"]["brier_group_macro"], hvals["brier_scaled_5x"]),
            ]
            for got, old in checks:
                d = abs(float(got) - float(old))
                diffs.append(d)
                max_hd = max(max_hd, d)
                if d > 1e-6:
                    raise ValueError(f"Historical calibration preservation mismatch {reg}: {d}")
        hist_receipt.update({"max_abs_diff": float(max_hd), "tolerance": 1e-6, "all_passed": bool(max_hd <= 1e-6)})
        all_gates.append(hist_receipt["all_passed"])

    # Verify stored top-level flags
    if bool(res.get("all_gates_passed")) != bool(all(all_gates)):
        raise ValueError(
            f"Top-level all_gates_passed mismatch: stored {res.get('all_gates_passed')} vs recomputed {all(all_gates)}"
        )
    gate_checks += 1

    max_diff = float(max(diffs)) if diffs else 0.0
    status = "VERIFIED" if all(all_gates) else "GATES_FAILED"
    return {
        "schema_version": "til1h_synthetic_replay_receipt_v1",
        "status": status,
        "all_gates_passed": bool(all(all_gates)),
        "n_metric_value_checks": int(len(diffs)),
        "n_gate_checks": int(gate_checks),
        "max_abs_diff": max_diff,
        "tolerance": tol,
        "quadrature_validation_replay": quad_receipt,
        "pure_label_shift_replay": pure_receipt,
        "historical_preservation_replay": hist_receipt,
        "npz_key_count": int(len(npz)),
        "npz_manifest_sha256": _npz_manifest_sha256(npz),
    }


def main() -> None:
    res_path = OUT_DIR / "til1h_synthetic_results_v1.json"
    npz_path = OUT_DIR / "til1h_synthetic_private_v1.npz"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as z:
        npz = {k: z[k] for k in z.files}
    historical = json.loads(HIST_JSON.read_text(encoding="utf-8")) if HIST_JSON.exists() else None
    receipt = verify_and_replay(res, npz, historical)
    receipt["input_sha256"] = {
        "til1h_synthetic_results_v1.json": _sha256_file(res_path),
        "til1h_synthetic_private_v1.npz": _sha256_file(npz_path),
        "historical_til1r_synthetic_qual.json": _sha256_file(HIST_JSON) if HIST_JSON.exists() else None,
    }
    receipt["npz_manifest_sha256_matches"] = bool(
        res.get("npz_manifest_sha256") is None or receipt["npz_manifest_sha256"] == res["npz_manifest_sha256"]
    )
    out_path = OUT_DIR / "til1h_synthetic_replay_receipt_v1.json"
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    if receipt["status"] != "VERIFIED":
        raise SystemExit("Independent synthetic replay found failed gates")


if __name__ == "__main__":
    main()

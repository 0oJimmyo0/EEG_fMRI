"""TIL-1P P1: Controlled synthetic representation qualification with analytic finite-state oracles.

Frozen settings/criteria: acmmm/til/TIL_1P_SYNTHETIC_PRE_SCORE_PROTOCOL_FREEZE.md.
Uses new versioned approved-only readout implementation models_v3p (no MRO).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import expit, logit

from acmmm.til.baselines.models_v3p import (
    APPROVED_MODELS,
    fit_and_predict_arrays_v3p,
)

WORKTREE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11")
OUT_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1p-results")
PRIVATE_DIR = OUT_ROOT / "synthetic_v1"
PRIVATE_NPZ = PRIVATE_DIR / "til1p_synthetic_private_v1.npz"
PRIVATE_JSON = PRIVATE_DIR / "til1p_synthetic_results_v1.json"
PUBLIC_JSON = OUT_ROOT / "synthetic_public_summary_v1.json"
FREEZE_PATH = WORKTREE / "acmmm/til/TIL_1P_SYNTHETIC_PRE_SCORE_PROTOCOL_FREEZE.md"

SEEDS = (0, 1, 2, 3, 4)
REGIMES = (
    "full_information",
    "unimodal_sufficient_interaction_destroying_compression",
    "interaction_preserving_compression",
    "matched_dimensionality_random_compression",
    "temporal_full_resolution_control",
    "temporal_averaging_removes_interaction",
    "additive_only_control",
    "stable_interaction_positive_control",
    "unimodal_information_loss_control",
    "readout_underfit_control",
)
NON_UNDERFIT_REGIMES = tuple(r for r in REGIMES if r != "readout_underfit_control")
ROLE_COUNTS = (("source_train", 1200), ("source_select", 300), ("source_assess", 500), ("target_assess", 500))
GROUP_SIZE = 20
N_TOTAL = sum(n for _, n in ROLE_COUNTS)
ROLE_SLICES: dict[str, tuple[int, int]] = {}
_off = 0
for _role, _n in ROLE_COUNTS:
    ROLE_SLICES[_role] = (_off, _off + _n)
    _off += _n
ROLE_PREFIX = {"source_train": "tr", "source_select": "sel", "source_assess": "sa", "target_assess": "ta"}

ALPHA = 1.0
BETA = 1.0
GAMMA_DEFAULT = 1.5
GAMMA_STABLE = 2.0
TEMPORAL_PATTERN = np.asarray([1, 1, -1, -1], dtype=np.int64)
FIT_KWARGS = dict(
    hidden_dim=64,
    epochs=80,
    lr=1e-3,
    weight_decay=1e-3,
    capacity_tol=0.05,
    residual_rank=16,
    record_history=True,
    return_model_states=False,
)
UNDERFIT_KWARGS = dict(
    hidden_dim=64,
    epochs=1,
    lr=1e-4,
    weight_decay=0.0,
    capacity_tol=0.05,
    residual_rank=16,
    record_history=True,
    return_model_states=False,
)
TOL_IDENTITY = 1e-12
TOL_ORACLE = 1e-8

STATES = np.asarray(list(itertools.product([-1, 1], repeat=4)), dtype=np.int64)
STATE_TO_IDX = {tuple(int(x) for x in row): i for i, row in enumerate(STATES)}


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


def _gamma_for_regime(regime: str) -> float:
    if regime == "additive_only_control":
        return 0.0
    if regime == "stable_interaction_positive_control":
        return GAMMA_STABLE
    return GAMMA_DEFAULT


def _role_meta(regime: str, seed: int) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for role, n in ROLE_COUNTS:
        pref = ROLE_PREFIX[role]
        gids = np.asarray([f"{pref}_g{i // GROUP_SIZE:03d}" for i in range(n)], dtype=str)
        sids = np.asarray([f"{regime}::s{seed}::{role}::{i:04d}" for i in range(n)], dtype=str)
        envs = np.asarray(["tgt" if role == "target_assess" else "src"] * n, dtype=str)
        out[role] = {"group_id": gids, "sample_id": sids, "environment_id": envs}
    return out


def _temporal_pair_features(mode: str, modality: str) -> list[tuple[float, ...]]:
    """Return feature code per one of 16 states for temporal full/avg observation maps."""
    T = len(TEMPORAL_PATTERN)
    out = []
    for state in STATES:
        m_a, m_b, q, w = [int(x) for x in state]
        if modality == "A":
            vals = np.stack([np.full(T, m_a), q * TEMPORAL_PATTERN], axis=1)
        else:
            vals = np.stack([np.full(T, m_b), w * q * TEMPORAL_PATTERN], axis=1)
        if mode == "temporal_full_resolution_control":
            feat = vals.reshape(-1).astype(float)
        elif mode == "temporal_averaging_removes_interaction":
            feat = vals.reshape(T, 2).mean(axis=0).astype(float)
        else:
            raise ValueError(mode)
        out.append(tuple(float(np.round(x, 6)) for x in feat))
    return out


def _generate_regime_data(regime: str, seed: int) -> dict[str, Any]:
    """Generate frozen synthetic features/latent/role metadata for one regime and seed."""
    meta = _role_meta(regime, seed)
    temporal = regime in ("temporal_full_resolution_control", "temporal_averaging_removes_interaction")
    random_cols_a = None
    random_cols_b = None
    feature_info: dict[str, Any] = {}
    if temporal:
        rng = np.random.default_rng(302601 + seed)
        latent_inf = rng.choice([-1, 1], size=(N_TOTAL, 4)).astype(np.int8)  # m_a,m_b,q,w
        u = rng.random(N_TOTAL)
        m_a, m_b, q, w = latent_inf.T.astype(np.float64)
        eta = ALPHA * m_a + BETA * m_b + 1.5 * w
        y_all = (u < expit(eta)).astype(np.int64)
        sparse = defaultdict(list)
        for state in STATES:
            m_a_s, m_b_s, q_s, w_s = [int(x) for x in state]
            vals_a = np.stack([np.full(len(TEMPORAL_PATTERN), m_a_s), q_s * TEMPORAL_PATTERN], axis=1)
            vals_b = np.stack([np.full(len(TEMPORAL_PATTERN), m_b_s), w_s * q_s * TEMPORAL_PATTERN], axis=1)
            if regime == "temporal_full_resolution_control":
                fa = vals_a.reshape(-1).astype(np.float32)
                fb = vals_b.reshape(-1).astype(np.float32)
            else:
                fa = vals_a.reshape(len(TEMPORAL_PATTERN), 2).mean(axis=0).astype(np.float32)
                fb = vals_b.reshape(len(TEMPORAL_PATTERN), 2).mean(axis=0).astype(np.float32)
            sparse[int(STATE_TO_IDX[tuple(int(x) for x in state)])] = (fa, fb)
        # Build per-sample features via state batches joined by state index.
        state_idx = np.asarray([STATE_TO_IDX[tuple(int(x) for x in row)] for row in latent_inf], dtype=np.int64)
        a_all = np.empty((N_TOTAL, 8 if regime == "temporal_full_resolution_control" else 2), dtype=np.float32)
        b_all = np.empty_like(a_all)
        for si in range(16):
            mask = state_idx == si
            if np.any(mask):
                a_all[mask], b_all[mask] = sparse[si]
        latent_nuis = np.zeros((N_TOTAL, 12), dtype=np.int8)
        state_code_a = _temporal_pair_features(regime, "A")
        state_code_b = _temporal_pair_features(regime, "B")
        feature_info = {
            "temporal": True, "T": int(len(TEMPORAL_PATTERN)), "pattern": [int(x) for x in TEMPORAL_PATTERN],
            "pooling": "none_native_time_flattened" if regime == "temporal_full_resolution_control" else "mean_over_T_no_interpolation",
            "cols_a": None, "cols_b": None,
        }
    else:
        rng = np.random.default_rng(202601 + seed)
        latent_inf = rng.choice([-1, 1], size=(N_TOTAL, 4)).astype(np.int8)  # m_a,m_b,s_a,s_b
        nuisance_a = rng.choice([-1, 1], size=(N_TOTAL, 6)).astype(np.int8)
        nuisance_b = rng.choice([-1, 1], size=(N_TOTAL, 6)).astype(np.int8)
        u = rng.random(N_TOTAL)
        m_a, m_b, s_a, s_b = latent_inf.T.astype(np.float64)
        gamma = _gamma_for_regime(regime)
        eta = ALPHA * m_a + BETA * m_b + gamma * s_a * s_b
        y_all = (u < expit(eta)).astype(np.int64)
        raw_a = np.concatenate([m_a[:, None], s_a[:, None], nuisance_a.astype(np.float64)], axis=1)
        raw_b = np.concatenate([m_b[:, None], s_b[:, None], nuisance_b.astype(np.float64)], axis=1)
        if regime in ("full_information", "additive_only_control"):
            cols_a = list(range(8)); cols_b = list(range(8))
        elif regime in ("interaction_preserving_compression", "stable_interaction_positive_control"):
            cols_a = [0, 1]; cols_b = [0, 1]
        elif regime == "unimodal_sufficient_interaction_destroying_compression":
            cols_a = [0, 2]; cols_b = [0, 2]
        elif regime == "unimodal_information_loss_control":
            cols_a = [2, 3]; cols_b = [2, 3]
        elif regime == "matched_dimensionality_random_compression":
            rng_proj = np.random.default_rng(402601 + seed)
            cols_a = [int(x) for x in rng_proj.choice(8, size=2, replace=False)]
            cols_b = [int(x) for x in rng_proj.choice(8, size=2, replace=False)]
            random_cols_a = np.asarray(cols_a, dtype=np.int64)
            random_cols_b = np.asarray(cols_b, dtype=np.int64)
        else:
            raise ValueError(f"Unknown non-temporal regime {regime}")
        a_all = raw_a[:, cols_a].astype(np.float32)
        b_all = raw_b[:, cols_b].astype(np.float32)
        latent_nuis = np.concatenate([nuisance_a, nuisance_b], axis=1).astype(np.int8)
        # Canonical informative state codes: only raw informative cols 0(m),1(s) contribute.
        def _state_codes(modality: str, cols: list[int]) -> list[tuple[float, ...]]:
            codes = []
            for state in STATES:
                vals = tuple(float(int(state[idx])) for idx in _informative_state_indices(modality, cols))
                codes.append(vals)
            return codes
        state_code_a = _state_codes("A", cols_a)
        state_code_b = _state_codes("B", cols_b)
        feature_info = {
            "temporal": False, "cols_a": [int(x) for x in cols_a], "cols_b": [int(x) for x in cols_b],
        }
    role_data: dict[str, dict[str, np.ndarray]] = {}
    for role, _n in ROLE_COUNTS:
        lo, hi = ROLE_SLICES[role]
        role_data[role] = {
            "a": a_all[lo:hi],
            "b": b_all[lo:hi],
            "y": y_all[lo:hi],
            "group_id": meta[role]["group_id"],
            "sample_id": meta[role]["sample_id"],
            "environment_id": meta[role]["environment_id"],
            "latent_informative": latent_inf[lo:hi],
            "latent_nuisance": latent_nuis[lo:hi],
        }
    # p_state per each of 16 informative states (label probability for that true state)
    if temporal:
        m_a_s, m_b_s, _q_s, w_s = STATES.astype(np.float64).T
        p_state = expit(ALPHA * m_a_s + BETA * m_b_s + 1.5 * w_s)
    else:
        m_a_s, m_b_s, s_a_s, s_b_s = STATES.astype(np.float64).T
        p_state = expit(ALPHA * m_a_s + BETA * m_b_s + _gamma_for_regime(regime) * s_a_s * s_b_s)
    return {
        "role_data": role_data,
        "latent_informative": latent_inf,
        "latent_nuisance": latent_nuis,
        "a_all": a_all,
        "b_all": b_all,
        "state_code_a": state_code_a,
        "state_code_b": state_code_b,
        "p_state": p_state.astype(np.float64),
        "feature_info": feature_info,
        "random_cols_a": random_cols_a,
        "random_cols_b": random_cols_b,
    }


def _informative_state_indices(modality: str, cols: list[int]) -> list[int]:
    mapping = {0: 0 if modality == "A" else 1, 1: 2 if modality == "A" else 3}
    return [mapping[c] for c in cols if c in mapping]


def _decomp_metrics(m_uni: dict[str, float], m_add: dict[str, float], m_int: dict[str, float], key: str = "nll_unclipped_group_macro") -> dict[str, float]:
    r_uni, r_add, r_int = float(m_uni[key]), float(m_add[key]), float(m_int[key])
    u = r_uni - r_add
    i = r_add - r_int
    m = r_uni - r_int
    if abs(m - (u + i)) > TOL_IDENTITY:
        raise RuntimeError("Oracle/learned decomposition identity violated")
    return {"R_uni": r_uni, "R_add": r_add, "R_int": r_int, "U": float(u), "I": float(i), "M": float(m)}


def _metrics(logits: np.ndarray, y: np.ndarray, g: np.ndarray, n_classes: int = 2) -> dict[str, float]:
    x = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite logits")
    if x.ndim != 2 or x.shape[0] != len(y) or x.shape[1] != n_classes:
        raise ValueError("Invalid logit shape")
    if int(np.min(y)) < 0 or int(np.max(y)) >= n_classes:
        raise ValueError("Label out of range")
    m = np.max(x, axis=1, keepdims=True)
    sh = x - m
    log_z = m[:, 0] + np.log(np.sum(np.exp(sh), axis=1))
    unclip = log_z - x[np.arange(len(y)), y]
    probs = np.exp(sh) / np.sum(np.exp(sh), axis=1, keepdims=True)
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0 - 1e-7)
    clip = -np.log(p_true)
    onehot = np.eye(n_classes, dtype=np.float64)[y]
    brier = np.sum((probs - onehot) ** 2, axis=1)
    uniq = np.unique(g)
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
        "nll_unclipped_group_macro": float(np.mean([float(np.mean(unclip[g == u])) for u in uniq])),
        "nll_unclipped_class_balanced": float(np.mean([float(np.mean(unclip[y == c])) for c in cls_present])),
        "nll_clipped_micro": float(np.mean(clip)),
        "nll_clipped_group_macro": float(np.mean([float(np.mean(clip[g == u])) for u in uniq])),
        "nll_clipped_class_balanced": float(np.mean([float(np.mean(clip[y == c])) for c in cls_present])),
        "brier_micro": float(np.mean(brier)),
        "brier_group_macro": float(np.mean([float(np.mean(brier[g == u])) for u in uniq])),
        "bacc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
    }


def _solve_additive_population(state_codes_a: list[tuple[float, ...]], state_codes_b: list[tuple[float, ...]], p_state: np.ndarray):
    """Exact population-optimal additive binary logits on the uniform finite latent-state distribution.

    This is the analytic oracle additive risk: minimize expected group-macro-equivalent cross-entropy
    over additive functions of observed feature categories under the true uniform latent-state law.
    """
    cats_a = sorted(set(state_codes_a), key=repr)
    cats_b = sorted(set(state_codes_b), key=repr)
    a_idx = {c: i for i, c in enumerate(cats_a)}
    b_idx = {c: i for i, c in enumerate(cats_b)}
    n_a, n_b = len(cats_a), len(cats_b)
    n_states = len(p_state)
    pair_acc: dict[tuple[int, int], list[float]] = {}
    for si in range(n_states):
        key = (a_idx[state_codes_a[si]], b_idx[state_codes_b[si]])
        w = 1.0 / float(n_states)
        if key not in pair_acc:
            pair_acc[key] = [w, w * float(p_state[si])]
        else:
            pair_acc[key][0] += w
            pair_acc[key][1] += w * float(p_state[si])
    pair_data = {k: (v[0], v[1] / v[0]) for k, v in pair_acc.items()}
    n_var = n_a + n_b
    x = np.zeros(n_var, dtype=np.float64)

    def unpack(v: np.ndarray):
        h_a = v[:n_a]
        h_b = np.concatenate([[0.0], v[n_a:n_a + n_b - 1]])
        bias = v[-1]
        return h_a, h_b, bias

    def loss_grad_hess(v: np.ndarray):
        h_a, h_b, bias = unpack(v)
        loss = 0.0
        grad = np.zeros(n_var, dtype=np.float64)
        hess = np.zeros((n_var, n_var), dtype=np.float64)
        for (ia, ib), (ww, pp) in pair_data.items():
            z = h_a[ia] + h_b[ib] + bias
            q = float(expit(z))
            loss += ww * (-(pp * np.log(np.clip(q, 1e-15, 1.0 - 1e-15)) + (1.0 - pp) * np.log(np.clip(1.0 - q, 1e-15, 1.0 - 1e-15))))
            d = ww * (q - pp)
            curv = ww * q * (1.0 - q)
            idx = [ia]
            if ib > 0:
                idx.append(n_a + ib - 1)
            idx.append(n_var - 1)
            for aa in idx:
                grad[aa] += d
                for bb in idx:
                    hess[aa, bb] += curv
        return float(loss), grad, hess

    for _ in range(200):
        loss, grad, hess = loss_grad_hess(x)
        if float(np.max(np.abs(grad))) <= 1e-12:
            break
        step, *_ = np.linalg.lstsq(hess + 1e-12 * np.eye(n_var), grad, rcond=1e-12)
        t = 1.0
        accepted = False
        while t > 1e-12:
            xn = x - t * step
            ln, _, _ = loss_grad_hess(xn)
            if ln <= loss - 1e-4 * t * float(np.dot(grad, step)):
                x = xn
                accepted = True
                break
            t *= 0.5
        if not accepted:
            raise RuntimeError("Population additive oracle Newton backtracking failed")
    loss, grad, _ = loss_grad_hess(x)
    if float(np.max(np.abs(grad))) > 1e-8:
        raise RuntimeError(f"Population additive oracle Newton did not converge: {np.max(np.abs(grad))}")
    h_a, h_b, bias = unpack(x)
    h_a_map = {c: float(h_a[i]) for c, i in a_idx.items()}
    h_b_map = {c: float(h_b[i]) for c, i in b_idx.items()}
    return h_a_map, h_b_map, float(bias)


def _oracle_logits_and_metrics(data: dict[str, Any], role: str) -> dict[str, Any]:
    rd = data["role_data"][role]
    latent = rd["latent_informative"]
    state_idx = np.asarray([STATE_TO_IDX[tuple(int(x) for x in row)] for row in latent], dtype=np.int64)
    code_a_state = data["state_code_a"]
    code_b_state = data["state_code_b"]
    p_state = data["p_state"]
    code_a_list = [code_a_state[int(i)] for i in state_idx]
    code_b_list = [code_b_state[int(i)] for i in state_idx]
    states_by_a: dict[Any, list[int]] = defaultdict(list)
    states_by_b: dict[Any, list[int]] = defaultdict(list)
    states_by_ab: dict[Any, list[int]] = defaultdict(list)
    for si in range(16):
        ca, cb = code_a_state[si], code_b_state[si]
        states_by_a[ca].append(si)
        states_by_b[cb].append(si)
        states_by_ab[(ca, cb)].append(si)
    p_a = {k: float(np.mean(p_state[v])) for k, v in states_by_a.items()}
    p_b = {k: float(np.mean(p_state[v])) for k, v in states_by_b.items()}
    p_ab = {k: float(np.mean(p_state[v])) for k, v in states_by_ab.items()}
    # Use A-only unimodal oracle; symmetry alpha=beta means A/B marginal risks equal.
    uni_pos = np.asarray([float(logit(np.clip(p_a[ca], 1e-15, 1 - 1e-15))) for ca in code_a_list], dtype=np.float64)
    int_pos = np.asarray([float(logit(np.clip(p_ab[(ca, cb)], 1e-15, 1 - 1e-15))) for ca, cb in zip(code_a_list, code_b_list)], dtype=np.float64)
    ha_map, hb_map, bias = _solve_additive_population(code_a_state, code_b_state, p_state)
    add_pos = np.asarray([ha_map[ca] + hb_map[cb] + bias for ca, cb in zip(code_a_list, code_b_list)], dtype=np.float64)
    logits = {}
    for name, pos in (("oracle_uni", uni_pos), ("oracle_add", add_pos), ("oracle_int", int_pos)):
        z = np.zeros((len(pos), 2), dtype=np.float64)
        z[:, 1] = pos
        logits[name] = z
    metrics = {name: _metrics(z, rd["y"], rd["group_id"]) for name, z in logits.items()}
    decomp = _decomp_metrics(metrics["oracle_uni"], metrics["oracle_add"], metrics["oracle_int"])
    return {"logits": logits, "metrics": metrics, "decomp": decomp, "code_a": code_a_list, "code_b": code_b_list}


def _run_fit(data: dict[str, Any], fit_kwargs: dict[str, Any], seed: int) -> dict[str, Any]:
    tr = data["role_data"]["source_train"]
    sel = data["role_data"]["source_select"]
    sa = data["role_data"]["source_assess"]
    ta = data["role_data"]["target_assess"]
    return fit_and_predict_arrays_v3p(
        a_tr=tr["a"], b_tr=tr["b"], y_tr=tr["y"],
        a_sel=sel["a"], b_sel=sel["b"], y_sel=sel["y"], g_sel=sel["group_id"],
        eval_sets={"source_assess": (sa["a"], sa["b"]), "target_assess": (ta["a"], ta["b"])},
        n_classes=2, seed=seed, **fit_kwargs,
    )


def _evaluate_fit(fit: dict[str, Any], data: dict[str, Any], oracle: dict[str, dict[str, Any]]) -> dict[str, Any]:
    preds = fit["preds"]
    metrics: dict[str, dict[str, dict[str, float]]] = {"oracle": {}, "learned": {}}
    # Oracle metrics already computed; include.
    for role in ("source_assess", "target_assess"):
        metrics["oracle"][role] = {k: v for k, v in oracle[role]["metrics"].items()}
    # Learned metrics on all roles.
    role_pred_key = {"source_assess": "source_assess", "target_assess": "target_assess", "source_select": "source_select"}
    for role, pk in role_pred_key.items():
        rd = data["role_data"][role]
        metrics["learned"][pk] = {}
        for model in APPROVED_MODELS:
            logits = np.asarray(preds[model][pk], dtype=np.float64)
            metrics["learned"][pk][model] = _metrics(logits, rd["y"], rd["group_id"])
    # Verify source_select selection matches fitter.
    sel_nll = {
        model: metrics["learned"]["source_select"][model]["nll_unclipped_group_macro"]
        for model in APPROVED_MODELS
    }
    sel_uni_calc = min(("unimodal_a", "unimodal_b"), key=lambda m: sel_nll[m])
    sel_add_calc = min(("add_indep", "add_joint", "add_cap"), key=lambda m: sel_nll[m])
    if sel_uni_calc != fit["selected_uni"] or sel_add_calc != fit["selected_add"]:
        raise RuntimeError("Source_select comparator selection mismatch")
    decomp = {"oracle": {}, "learned": {}}
    alt = {"oracle": {}, "learned": {}}
    for role_key, role_out in (("source_assess", "source_assess"), ("target_assess", "target_assess")):
        # oracle
        mo = metrics["oracle"][role_key]
        decomp["oracle"][role_key] = _decomp_metrics(mo["oracle_uni"], mo["oracle_add"], mo["oracle_int"])
        # learned primary int_erm
        ml = metrics["learned"][role_out]
        decomp["learned"][role_key] = _decomp_metrics(
            ml[fit["selected_uni"]], ml[fit["selected_add"]], ml["int_erm"]
        )
        alt["learned"][role_key] = {
            "I_lowrank": float(ml[fit["selected_add"]]["nll_unclipped_group_macro"] - ml["lowrank_bilinear"]["nll_unclipped_group_macro"]),
            "I_residual": float(ml[fit["selected_add"]]["nll_unclipped_group_macro"] - ml["frozen_selected_add_plus_res"]["nll_unclipped_group_macro"]),
            "selected_add": fit["selected_add"],
            "selected_uni": fit["selected_uni"],
            "frozen_base": fit["frozen_base_name"],
        }
    # identity check oracle/learned; metrics stored in results exclude code arrays
    for kind in ("oracle", "learned"):
        for role in ("source_assess", "target_assess"):
            dd = decomp[kind][role]
            if abs(dd["M"] - (dd["U"] + dd["I"])) > TOL_IDENTITY:
                raise RuntimeError(f"Decomposition identity violation {kind} {role}")
    summary = {
        "seed": int(fit["config"]["seed"]),
        "selected_uni": fit["selected_uni"],
        "selected_add": fit["selected_add"],
        "frozen_base_name": fit["frozen_base_name"],
        "capacity": fit["capacity"],
        "param_counts": fit["param_counts"],
        "total_param_counts": fit["total_param_counts"],
        "training_summary": {
            name: {k: v for k, v in rec.items() if k != "history"}
            for name, rec in fit["training_summaries"].items()
        },
        "source_select_nll_group_macro": sel_nll,
        "metrics": metrics,
        "decomposition": decomp,
        "alternative_interaction_readouts": alt,
        "oracle_codes": {
            "n_unique_A": len({tuple(x) for x in oracle["source_assess"]["code_a"]}),
            "n_unique_B": len({tuple(x) for x in oracle["source_assess"]["code_b"]}),
        },
    }
    # Return per-role logits for NPZ separately by caller
    return summary


def _mean(vals: list[float]) -> float:
    return float(np.mean(np.asarray(vals, dtype=np.float64)))


def _get_i(per_seed: list[dict[str, Any]], kind: str, role: str, seed: int | None = None) -> list[float] | float:
    vals = [float(r["decomposition"][kind][role]["I"]) for r in sorted(per_seed, key=lambda r: r["seed"])]
    if seed is None:
        return vals
    return next(float(r["decomposition"][kind][role]["I"]) for r in per_seed if int(r["seed"]) == seed)


def _get_u(per_seed: list[dict[str, Any]], kind: str, role: str) -> list[float]:
    return [float(r["decomposition"][kind][role]["U"]) for r in sorted(per_seed, key=lambda r: r["seed"])]


def _get_m(per_seed: list[dict[str, Any]], kind: str, role: str) -> list[float]:
    return [float(r["decomposition"][kind][role]["M"]) for r in sorted(per_seed, key=lambda r: r["seed"])]


def main() -> None:
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
    t0 = time.time()
    if not FREEZE_PATH.exists():
        raise FileNotFoundError(f"Missing frozen protocol: {FREEZE_PATH}")
    freeze_sha = _sha256_file(FREEZE_PATH)
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    npz_all: dict[str, np.ndarray] = {}
    results: dict[str, Any] = {
        "schema_version": "til1p_synthetic_results_v1",
        "freeze_document_sha256": freeze_sha,
        "seeds": list(SEEDS),
        "regimes": list(REGIMES),
        "frozen_fit_config": FIT_KWARGS,
        "frozen_underfit_config": UNDERFIT_KWARGS,
        "regimes_results": {},
    }
    g1_structural_checks: list[bool] = []

    for reg in REGIMES:
        per_seed_records = []
        for seed in SEEDS:
            if reg == "readout_underfit_control":
                # Use the exact full-information data/features/latent contract with frozen underfit fitter.
                data = _generate_regime_data("full_information", seed)
                # Keep regime-specific sample IDs while preserving identical features/latent/labels/groups.
                for _role, _n in ROLE_COUNTS:
                    data["role_data"][_role]["sample_id"] = np.asarray(
                        [f"readout_underfit_control::s{seed}::{_role}::{i:04d}" for i in range(_n)], dtype=str
                    )
                fit = _run_fit(data, UNDERFIT_KWARGS, seed)
                # Oracle is computed for the same full-information data; underfit control governs readout only.
                oracle = {role: _oracle_logits_and_metrics(data, role) for role in ("source_assess", "target_assess")}
                feature_info = data["feature_info"]
                random_cols_a, random_cols_b = None, None
            else:
                data = _generate_regime_data(reg, seed)
                fit = _run_fit(data, FIT_KWARGS, seed)
                oracle = {role: _oracle_logits_and_metrics(data, role) for role in ("source_assess", "target_assess")}
                feature_info = data["feature_info"]
                random_cols_a, random_cols_b = data["random_cols_a"], data["random_cols_b"]
            summary = _evaluate_fit(fit, data, oracle)
            summary["feature_info"] = feature_info
            summary["feature_dims"] = {"a": int(data["a_all"].shape[1]), "b": int(data["b_all"].shape[1])}
            if random_cols_a is not None:
                summary["random_cols_A"] = [int(x) for x in random_cols_a.tolist()]
                summary["random_cols_B"] = [int(x) for x in random_cols_b.tolist()]
            per_seed_records.append(summary)

            # Save private NPZ for this regime/seed.
            prefix = f"{reg}__s{seed}"
            for role, _n in ROLE_COUNTS:
                rd = data["role_data"][role]
                rk = ROLE_PREFIX[role]
                npz_all[f"{prefix}__{rk}__sample_id"] = rd["sample_id"]
                npz_all[f"{prefix}__{rk}__group_id"] = rd["group_id"]
                npz_all[f"{prefix}__{rk}__environment_id"] = rd["environment_id"]
                npz_all[f"{prefix}__{rk}__target"] = rd["y"].astype(np.int64)
                npz_all[f"{prefix}__{rk}__modality_a"] = rd["a"].astype(np.float32)
                npz_all[f"{prefix}__{rk}__modality_b"] = rd["b"].astype(np.float32)
            npz_all[f"{prefix}__latent_informative"] = data["latent_informative"].astype(np.int8)
            npz_all[f"{prefix}__latent_nuisance"] = data["latent_nuisance"].astype(np.int8)
            if random_cols_a is not None:
                npz_all[f"{prefix}__random_cols_A"] = random_cols_a.astype(np.int64)
                npz_all[f"{prefix}__random_cols_B"] = random_cols_b.astype(np.int64)
            for role in ("source_assess", "target_assess"):
                for oname, z in oracle[role]["logits"].items():
                    npz_all[f"{prefix}__oracle__{oname}__{role}"] = np.asarray(z, dtype=np.float64)
            preds = fit["preds"]
            for pk in ("source_select", "source_assess", "target_assess"):
                for model in APPROVED_MODELS:
                    arr = np.asarray(preds[model][pk], dtype=np.float32)
                    if not np.all(np.isfinite(arr)):
                        raise RuntimeError(f"Non-finite learned logits {reg} s{seed} {pk} {model}")
                    npz_all[f"{prefix}__pred__{pk}__{model}"] = arr
            # save epoch histories compactly for new versioned evidence
            for model, rec in fit["training_summaries"].items():
                hist = rec.get("history")
                if hist is not None:
                    npz_all[f"{prefix}__history__{model}"] = np.asarray(
                        [[h["train_loss_before_step"], h["selection_nll_micro_after_step"]] for h in hist],
                        dtype=np.float32,
                    )
            # G1 structural checks
            if fit["capacity"]["add_cap"]["relative_param_difference"] > 0.05:
                g1_structural_checks.append(False)
            if fit["capacity"]["lowrank_bilinear"]["relative_param_difference"] > 0.05:
                g1_structural_checks.append(False)
            if fit["frozen_base_name"] != fit["selected_add"]:
                g1_structural_checks.append(False)
            if fit["capacity"]["frozen_selected_add_plus_res"]["base_model"] != fit["selected_add"]:
                g1_structural_checks.append(False)
            if any("mro" in k.lower() for k in fit["preds"].keys()):
                g1_structural_checks.append(False)
            g1_structural_checks.append(bool(fit["capacity"]["frozen_selected_add_plus_res"]["base_params_frozen"]))
            print(f"[{reg} s{seed}] selected=({fit['selected_uni']},{fit['selected_add']}) "
                  f"oracle_I_src={summary['decomposition']['oracle']['source_assess']['I']:+.4f} "
                  f"learned_I_src={summary['decomposition']['learned']['source_assess']['I']:+.4f} "
                  f"oracle_I_tgt={summary['decomposition']['oracle']['target_assess']['I']:+.4f} "
                  f"learned_I_tgt={summary['decomposition']['learned']['target_assess']['I']:+.4f} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
        results["regimes_results"][reg] = {"per_seed": per_seed_records}
    # All fits complete; now aggregate and gates.
    for reg in REGIMES:
        ps = results["regimes_results"][reg]["per_seed"]
        agg = {}
        for kind in ("oracle", "learned"):
            for role in ("source_assess", "target_assess"):
                agg[f"{kind}_{role}"] = {
                    "U": _mean(_get_u(ps, kind, role)),
                    "I": _mean(_get_i(ps, kind, role)),
                    "M": _mean(_get_m(ps, kind, role)),
                    "I_per_seed": _get_i(ps, kind, role),
                    "U_per_seed": _get_u(ps, kind, role),
                }
        agg["n_positive_learned_I_src"] = int(sum(x > 0 for x in agg["learned_source_assess"]["I_per_seed"]))
        agg["n_positive_learned_I_tgt"] = int(sum(x > 0 for x in agg["learned_target_assess"]["I_per_seed"]))
        results["regimes_results"][reg]["aggregate"] = agg
    def _rr(reg, kind, role):
        return results["regimes_results"][reg]["aggregate"][f"{kind}_{role}"]
    def _ps(reg):
        return results["regimes_results"][reg]["per_seed"]
    def _vals(reg, kind, role, metric):
        return [float(r["decomposition"][kind][role][metric]) for r in sorted(_ps(reg), key=lambda x: x["seed"])]
    gates: dict[str, bool] = {}
    gates["G1_structural_finite_integrity"] = bool(
        all(g1_structural_checks)
        and len(_ps("full_information")) == len(SEEDS)
        and all(
            all(np.isfinite(np.asarray(r["metrics"][kind][role][mname][k], dtype=float)).all()
                for kind in ("oracle", "learned") for role in ("source_assess", "target_assess")
                for mname in r["metrics"][kind][role] for k in r["metrics"][kind][role][mname])
            for reg in REGIMES for r in _ps(reg)
        )
    )
    # G2 additive-only negative control
    ps = _ps("additive_only_control")
    gates["G2_additive_only_negative_control"] = bool(
        max(abs(float(r["decomposition"]["oracle"][role]["I"])) for r in ps for role in ("source_assess", "target_assess")) <= TOL_ORACLE
        and abs(_rr("additive_only_control", "learned", "source_assess")["I"]) <= 0.03
        and abs(_rr("additive_only_control", "learned", "target_assess")["I"]) <= 0.03
        and _rr("additive_only_control", "learned", "source_assess")["U"] >= 0.05
    )
    # G3 preserve vs full
    ps_f, ps_p = _ps("full_information"), _ps("interaction_preserving_compression")
    diff_oracle_full_pres = []
    for rf, rp in zip(sorted(ps_f, key=lambda x: x["seed"]), sorted(ps_p, key=lambda x: x["seed"])):
        for role in ("source_assess", "target_assess"):
            for k in ("U", "I", "M"):
                diff_oracle_full_pres.append(abs(float(rf["decomposition"]["oracle"][role][k]) - float(rp["decomposition"]["oracle"][role][k])))
    gates["G3_preserve_equiv_full"] = bool(
        max(diff_oracle_full_pres) <= TOL_ORACLE
        and _rr("full_information", "learned", "source_assess")["I"] >= 0.05
        and _rr("full_information", "learned", "target_assess")["I"] >= 0.05
        and _rr("interaction_preserving_compression", "learned", "source_assess")["I"] >= 0.05
        and _rr("interaction_preserving_compression", "learned", "target_assess")["I"] >= 0.05
        and abs(_rr("full_information", "learned", "source_assess")["I"] - _rr("interaction_preserving_compression", "learned", "source_assess")["I"]) <= 0.08
        and abs(_rr("full_information", "learned", "target_assess")["I"] - _rr("interaction_preserving_compression", "learned", "target_assess")["I"]) <= 0.08
    )
    # G4 destroying
    ps_d = _ps("unimodal_sufficient_interaction_destroying_compression")
    gates["G4_unimodal_sufficient_interaction_destroying_compression"] = bool(
        max(abs(float(r["decomposition"]["oracle"][role]["I"])) for r in ps_d for role in ("source_assess", "target_assess")) <= TOL_ORACLE
        and max(abs(float(rd["decomposition"]["oracle"][role]["U"]) - float(rf["decomposition"]["oracle"][role]["U"])) for rd, rf in zip(sorted(ps_d, key=lambda x: x["seed"]), sorted(ps_f, key=lambda x: x["seed"])) for role in ("source_assess", "target_assess")) <= TOL_ORACLE
        and _rr("unimodal_sufficient_interaction_destroying_compression", "learned", "source_assess")["I"] <= 0.03
        and _rr("unimodal_sufficient_interaction_destroying_compression", "learned", "target_assess")["I"] <= 0.03
        and abs(_rr("unimodal_sufficient_interaction_destroying_compression", "learned", "source_assess")["U"] - _rr("interaction_preserving_compression", "learned", "source_assess")["U"]) <= 0.05
        and abs(_rr("unimodal_sufficient_interaction_destroying_compression", "learned", "target_assess")["U"] - _rr("interaction_preserving_compression", "learned", "target_assess")["U"]) <= 0.05
        and (_rr("interaction_preserving_compression", "learned", "source_assess")["I"] - _rr("unimodal_sufficient_interaction_destroying_compression", "learned", "source_assess")["I"]) >= 0.05
        and (_rr("interaction_preserving_compression", "learned", "target_assess")["I"] - _rr("unimodal_sufficient_interaction_destroying_compression", "learned", "target_assess")["I"]) >= 0.05
    )
    # G5 random
    ps_r = _ps("matched_dimensionality_random_compression")
    rand_dims_ok = all(r["feature_dims"]["a"] == 2 and r["feature_dims"]["b"] == 2 for r in ps_r)
    rand_indices_ok = all(
        len(set(r["random_cols_A"])) == 2 and len(set(r["random_cols_B"])) == 2
        and all(0 <= x < 8 for x in r["random_cols_A"] + r["random_cols_B"])
        for r in ps_r
    )
    gates["G5_matched_dimensionality_random_compression"] = bool(
        rand_dims_ok and rand_indices_ok
        and (_rr("interaction_preserving_compression", "oracle", "source_assess")["I"] - _rr("matched_dimensionality_random_compression", "oracle", "source_assess")["I"]) >= 0.05
        and (_rr("interaction_preserving_compression", "oracle", "target_assess")["I"] - _rr("matched_dimensionality_random_compression", "oracle", "target_assess")["I"]) >= 0.05
        and (_rr("interaction_preserving_compression", "learned", "source_assess")["I"] - _rr("matched_dimensionality_random_compression", "learned", "source_assess")["I"]) >= 0.05
        and (_rr("interaction_preserving_compression", "learned", "target_assess")["I"] - _rr("matched_dimensionality_random_compression", "learned", "target_assess")["I"]) >= 0.05
        and abs(_rr("matched_dimensionality_random_compression", "learned", "source_assess")["I"] - _rr("matched_dimensionality_random_compression", "oracle", "source_assess")["I"]) <= 0.10
        and abs(_rr("matched_dimensionality_random_compression", "learned", "target_assess")["I"] - _rr("matched_dimensionality_random_compression", "oracle", "target_assess")["I"]) <= 0.10
    )
    # G6 temporal
    ps_tf, ps_ta = _ps("temporal_full_resolution_control"), _ps("temporal_averaging_removes_interaction")
    gates["G6_temporal_averaging_removes_interaction"] = bool(
        _rr("temporal_full_resolution_control", "oracle", "source_assess")["I"] >= 0.10
        and _rr("temporal_full_resolution_control", "oracle", "target_assess")["I"] >= 0.10
        and max(abs(float(r["decomposition"]["oracle"][role]["I"])) for r in ps_ta for role in ("source_assess", "target_assess")) <= TOL_ORACLE
        and max(abs(float(ra["decomposition"]["oracle"][role]["U"]) - float(rf["decomposition"]["oracle"][role]["U"])) for ra, rf in zip(sorted(ps_ta, key=lambda x: x["seed"]), sorted(ps_tf, key=lambda x: x["seed"])) for role in ("source_assess", "target_assess")) <= TOL_ORACLE
        and _rr("temporal_full_resolution_control", "learned", "source_assess")["I"] >= 0.05
        and _rr("temporal_full_resolution_control", "learned", "target_assess")["I"] >= 0.05
        and abs(_rr("temporal_averaging_removes_interaction", "learned", "source_assess")["I"]) <= 0.03
        and abs(_rr("temporal_averaging_removes_interaction", "learned", "target_assess")["I"]) <= 0.03
        and abs(_rr("temporal_averaging_removes_interaction", "learned", "source_assess")["U"] - _rr("temporal_full_resolution_control", "learned", "source_assess")["U"]) <= 0.08
        and abs(_rr("temporal_averaging_removes_interaction", "learned", "target_assess")["U"] - _rr("temporal_full_resolution_control", "learned", "target_assess")["U"]) <= 0.08
        and (_rr("temporal_full_resolution_control", "learned", "source_assess")["I"] - _rr("temporal_averaging_removes_interaction", "learned", "source_assess")["I"]) >= 0.05
        and (_rr("temporal_full_resolution_control", "learned", "target_assess")["I"] - _rr("temporal_averaging_removes_interaction", "learned", "target_assess")["I"]) >= 0.05
    )
    # G7 stable positive control
    agg_s = _rr("stable_interaction_positive_control", "learned", "source_assess")
    agg_st = _rr("stable_interaction_positive_control", "learned", "target_assess")
    gates["G7_stable_interaction_positive_control"] = bool(
        _rr("stable_interaction_positive_control", "oracle", "source_assess")["I"] >= 0.10
        and _rr("stable_interaction_positive_control", "oracle", "target_assess")["I"] >= 0.10
        and agg_s["I"] >= 0.05 and agg_st["I"] >= 0.05
        and sum(x > 0 for x in agg_s["I_per_seed"]) >= 4
        and sum(x > 0 for x in agg_st["I_per_seed"]) >= 4
    )
    # G8 unimodal information loss control
    ps_u = _ps("unimodal_information_loss_control")
    gates["G8_unimodal_information_loss_control"] = bool(
        max(abs(float(r["decomposition"]["oracle"][role][k])) for r in ps_u for role in ("source_assess", "target_assess") for k in ("U", "I", "M")) <= TOL_ORACLE
        and abs(_rr("unimodal_information_loss_control", "learned", "source_assess")["U"]) <= 0.03
        and abs(_rr("unimodal_information_loss_control", "learned", "source_assess")["I"]) <= 0.03
        and abs(_rr("unimodal_information_loss_control", "learned", "source_assess")["M"]) <= 0.05
        and abs(_rr("unimodal_information_loss_control", "learned", "target_assess")["U"]) <= 0.03
        and abs(_rr("unimodal_information_loss_control", "learned", "target_assess")["I"]) <= 0.03
        and abs(_rr("unimodal_information_loss_control", "learned", "target_assess")["M"]) <= 0.05
    )
    # G9 readout underfit control
    gates["G9_readout_underfit_control"] = bool(
        _rr("full_information", "oracle", "source_assess")["I"] >= 0.10
        and abs(_rr("readout_underfit_control", "learned", "source_assess")["I"]) <= 0.03
        and _rr("full_information", "learned", "source_assess")["I"] >= 0.05
        and (_rr("full_information", "learned", "source_assess")["I"] - _rr("readout_underfit_control", "learned", "source_assess")["I"]) >= 0.05
    )
    # G10 agreement non-underfit regimes
    g10_bad = []
    for reg in NON_UNDERFIT_REGIMES:
        for role in ("source_assess", "target_assess"):
            diff = abs(_rr(reg, "learned", role)["I"] - _rr(reg, "oracle", role)["I"])
            if diff > 0.12:
                g10_bad.append({"regime": reg, "role": role, "abs_diff": diff})
    gates["G10_general_learned_oracle_agreement"] = bool(len(g10_bad) == 0)
    results["gates"] = gates
    results["g10_violations"] = g10_bad
    results["all_gates_passed"] = bool(all(gates.values()))
    results["npz_manifest_sha256"] = _npz_manifest_sha256(npz_all)
    results["npz_path"] = str(PRIVATE_NPZ)
    results["n_npz_keys"] = len(npz_all)
    results["elapsed_seconds"] = float(time.time() - t0)
    PRIVATE_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRIVATE_NPZ, **npz_all)
    results["npz_file_sha256"] = _sha256_file(PRIVATE_NPZ)
    PRIVATE_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    # Public-safe aggregate summary (no sample IDs/latent/features/logits).
    public = {
        "schema_version": "til1p_synthetic_public_summary_v1",
        "freeze_document_sha256": freeze_sha,
        "seeds": list(SEEDS),
        "regimes": list(REGIMES),
        "gates": gates,
        "all_gates_passed": results["all_gates_passed"],
        "aggregate": {
            reg: results["regimes_results"][reg]["aggregate"] for reg in REGIMES
        },
        "npz_manifest_sha256": results["npz_manifest_sha256"],
        "elapsed_seconds": results["elapsed_seconds"],
    }
    PUBLIC_JSON.write_text(json.dumps(public, indent=2), encoding="utf-8")
    print(json.dumps({"all_gates_passed": results["all_gates_passed"], "gates": gates,
                      "g10_violations": g10_bad, "elapsed_seconds": results["elapsed_seconds"]}, indent=2), flush=True)
    if not results["all_gates_passed"]:
        raise SystemExit("Gate P1 FAILED")


if __name__ == "__main__":
    main()

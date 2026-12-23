#!/usr/bin/env python3
"""ICME-R12G reference diagnostic implementation (version R12G-DIAGNOSTIC-CONTRACT-V1).

Public, deterministic reference implementation for future R13 use. It supports:
- arbitrary training-universe/allocation manifests on a 120-frame support grid with
  overlapping participant/time rows embedded in full-grid training coordinates;
- standardized centered intercept-inclusive Ridge with adaptive inner CV and fixed
  df .01 / fixed normalized 100 readouts;
- fixed-denominator Gaussian conditional moments from exact embedded operators and
  block-diagonal target covariance (oracle or train-estimated AR(1)/tapered/i.i.d.);
- strict train-only inner-CV energy operators;
- full-pipeline parametric covariance and Fourier phase-randomized surrogate null
  distributions refitting every readout including adaptive inner CV;
- common-reference normalization (fixed V=1 or training-derived V) and per-test
  calibration summaries (conditional coverage, tail p-values, matched variance).

Only synthetic/aggregate inputs are accepted; no participant data or private paths
are embedded. Production semantics are inherited from frozen r12g_engine.py.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np

import r12g_engine as eng

DIAGNOSTIC_VERSION = "R12G-DIAGNOSTIC-CONTRACT-V1"
CONTRACT_SCHEMA = "icme-r12g-diagnostic-contract-v1"
DEFAULT_ARMS = ("A_tuned_ridge", "fixed_df_0.01", "fixed_norm_100")
COMP_ORDER = ("energy_nmse", "alignment_nmse", "nmse")
COMP_COLS = (1, 2, 0)


def _local_segments_from_manifest(X_univ: np.ndarray, Y_univ: np.ndarray | None,
                                  manifest: Mapping[str, Any], label: str, T: int = 120):
    """Generic manifest allocation -> local slot dicts + folds."""
    a = manifest["allocs"][label]
    pids = list(a["pids"]); L = int(a["length"]); offs = a["offsets"]
    Xseg = {}; Yseg = {}
    for slot, pid in enumerate(pids):
        off = int(offs[pid])
        Xseg[slot] = np.asarray(X_univ[pid, off:off + L, :], dtype=np.float64)
        if Y_univ is not None:
            Yseg[slot] = np.asarray(Y_univ[pid, off:off + L, :], dtype=np.float64)
    return Xseg, Yseg, list(a["folds"]), pids


def _full_grid_indices(pids: Sequence[int], offsets: Mapping[int, int], L: int, T: int = 120):
    out = []
    for pid in pids:
        off = int(offsets[pid])
        out.extend((int(pid) * T + np.arange(off, off + L)).tolist())
    return np.asarray(out, dtype=np.int64)


def _embed_allocation_operator(Lloc: np.ndarray, idx: np.ndarray, m: int, N: int):
    Lfull = np.zeros((m, N), dtype=np.float64)
    Lfull[:, idx] = Lloc
    qloc = (Lloc.T @ Lloc) / float(m)
    qfull = np.zeros((N, N), dtype=np.float64)
    qfull[np.ix_(idx, idx)] = qloc
    return Lfull, qfull


def prepare_design_caches(features_universe: Mapping[str, np.ndarray],
                          features_eval: Mapping[str, np.ndarray],
                          manifest: Mapping[str, Any],
                          labels: Sequence[str],
                          fixed_arms: Sequence[str] = ("fixed_df_0.01", "fixed_norm_100"),
                          T: int = 120):
    """Build feature caches for every (feature scenario, allocation label)."""
    caches = {}
    for name, Xuniv in features_universe.items():
        Xeval = np.asarray(features_eval[name], dtype=np.float64)
        for label in labels:
            Xseg, _, folds, _ = _local_segments_from_manifest(Xuniv, None, manifest, label, T=T)
            caches[(name, label)] = eng.build_feature_cache(
                Xseg, folds, Xeval.reshape(-1, Xeval.shape[2]), fixed_arms=tuple(fixed_arms))
    return caches


def observed_interactions(features_universe: Mapping[str, np.ndarray],
                          caches: Mapping[tuple, Any], manifest: Mapping[str, Any],
                          Y_train_univ: np.ndarray, Y_eval: np.ndarray,
                          pair: tuple[str, str], contrasts: Mapping[str, tuple[str, str]],
                          V_fixed: np.ndarray, V_alt: np.ndarray | None = None,
                          arms: Sequence[str] = DEFAULT_ARMS, T: int = 120,
                          q: int = 64):
    """Compute participant-average pair interactions for each allocation contrast."""
    labels = sorted({x for c in contrasts.values() for x in c})
    P_eval = Y_eval.shape[0]
    V_fixed = np.asarray(V_fixed, float)
    met_f = {}; met_a = {}
    for name in pair:
        Xuniv = features_universe[name]
        for label in labels:
            _, Yseg, _, _ = _local_segments_from_manifest(Xuniv, Y_train_univ, manifest, label, T=T)
            m, ma, cl, al = eng.fast_eval_target(caches[(name, label)], Yseg, Y_eval.reshape(-1, q),
                                                 V_fixed, arms=arms, n_eval=P_eval, T=T, q=q,
                                                 V_alt=V_alt)
            met_f[(name, label)] = m; met_a[(name, label)] = ma
    out_f = {}; out_a = {}
    rn, fn = pair
    for cname, (a, b) in contrasts.items():
        of = np.zeros((len(arms), 3)); oa = np.zeros_like(of)
        for ai in range(len(arms)):
            gf_r = met_f[(rn, a)][ai].mean(axis=0) - met_f[(rn, b)][ai].mean(axis=0)
            gf_f = met_f[(fn, a)][ai].mean(axis=0) - met_f[(fn, b)][ai].mean(axis=0)
            ga_r = met_a[(rn, a)][ai].mean(axis=0) - met_a[(rn, b)][ai].mean(axis=0)
            ga_f = met_a[(fn, a)][ai].mean(axis=0) - met_a[(fn, b)][ai].mean(axis=0)
            for k, col in enumerate(COMP_COLS):
                of[ai, k] = gf_r[col] - gf_f[col]
                oa[ai, k] = ga_r[col] - ga_f[col]
        out_f[cname] = of; out_a[cname] = oa
    return out_f, out_a


def build_contrast_operators(caches: Mapping[tuple, Any], manifest: Mapping[str, Any],
                             pair: tuple[str, str], contrast: tuple[str, str],
                             arm: str, P_train: int, P_eval: int, arms_cache_fixed: Sequence[str],
                             T: int = 120):
    """Return full-grid embedded C (energy contrast) and L (alignment contrast)."""
    a, b = contrast
    m = int(P_eval) * T; N = int(P_train) * T
    ops = {}
    for name in pair:
        for label in (a, b):
            ca = caches[(name, label)]
            if arm == "A_tuned_ridge":
                raise ValueError("adaptive A operator depends on outcome; use full-pipeline surrogate")
            alpha_norm = float(ca["arm_alpha"][arm])
            Lloc = eng.operator_L_local(ca, alpha_norm)
            idx = _full_grid_indices(manifest["allocs"][label]["pids"],
                                     manifest["allocs"][label]["offsets"],
                                     int(manifest["allocs"][label]["length"]), T=T)
            Lfull, Qfull = _embed_allocation_operator(Lloc, idx, m, N)
            ops[(name, label)] = (Lfull, Qfull)
    rn, fn = pair
    C = ops[(rn, a)][1] - ops[(rn, b)][1] - ops[(fn, a)][1] + ops[(fn, b)][1]
    L = ops[(rn, a)][0] - ops[(rn, b)][0] - ops[(fn, a)][0] + ops[(fn, b)][0]
    return C, L


def full_grid_covariance_blocks(P_train: int, P_eval: int, R_train_by_pid: Sequence[np.ndarray],
                                R_eval_by_pid: Sequence[np.ndarray], T: int = 120):
    train_blocks = [(p * T, (p + 1) * T, np.asarray(R_train_by_pid[p], dtype=np.float64))
                    for p in range(P_train)]
    eval_blocks = [(j * T, (j + 1) * T, np.asarray(R_eval_by_pid[j], dtype=np.float64))
                   for j in range(P_eval)]
    return train_blocks, eval_blocks


def fixed_arm_moments(C: np.ndarray, L: np.ndarray, train_blocks, eval_blocks,
                      P_eval: int, q: int = 64, factor_mean: float = 1.0,
                      factor_sq: float = 1.0, mu_y: np.ndarray | None = None,
                      mu_e: np.ndarray | None = None):
    return eng.general_moments(C, L, train_blocks, eval_blocks, m=int(P_eval) * 120, q=q,
                               factor_mean=factor_mean, factor_sq=factor_sq,
                               mu_y=mu_y, mu_e=mu_e)


def strict_cv_contrast_operator(caches: Mapping[tuple, Any], manifest: Mapping[str, Any],
                                pair: tuple[str, str], contrast: tuple[str, str], arm: str,
                                P_train: int, T: int = 120):
    """Strict train-only inner-CV energy contrast operator embedded in full grid."""
    a, b = contrast
    N = int(P_train) * T
    qops = {}
    for name in pair:
        for label in (a, b):
            ca = caches[(name, label)]
            alpha = float(ca["arm_alpha"][arm])
            L = int(manifest["allocs"][label]["length"])
            Qloc = eng.cv_operator_local(ca, alpha, L)
            idx = _full_grid_indices(manifest["allocs"][label]["pids"],
                                     manifest["allocs"][label]["offsets"], L, T=T)
            qops[(name, label)] = eng.embed_square(Qloc, idx, N)
    rn, fn = pair
    return qops[(rn, a)] - qops[(rn, b)] - qops[(fn, a)] + qops[(fn, b)]


def parametric_surrogate_targets(est: Mapping[str, Any], n_draws: int, P_train: int, P_eval: int,
                                 seed_u64: int, T: int = 120, q: int = 64):
    """Yield Gaussian target pools drawn from a train-estimated tapered covariance."""
    R = np.asarray(est["R"], float); sigma2 = np.asarray(est["roi_variances"], float)
    try:
        Lc = np.linalg.cholesky(R + 1e-10 * np.eye(T))
    except np.linalg.LinAlgError:
        ev, Q = np.linalg.eigh(R); ev = np.maximum(ev, 1e-10)
        R2 = Q @ np.diag(ev) @ Q.T; d = np.sqrt(np.diag(R2)); R2 = R2 / np.outer(d, d)
        Lc = np.linalg.cholesky(R2 + 1e-10 * np.eye(T))
    sv = np.sqrt(np.maximum(sigma2, 1e-12))
    rng = np.random.default_rng(int(seed_u64) & ((1 << 63) - 1))
    P = int(P_train) + int(P_eval)
    for _ in range(int(n_draws)):
        Z = rng.standard_normal((P * q, T))
        Ytime = (Z @ Lc.T).reshape(P, q, T)
        Y = Ytime.transpose(0, 2, 1) * sv[None, None, :]
        yield np.asarray(Y[:P_train], dtype=np.float64), np.asarray(Y[P_train:], dtype=np.float64)


def phase_surrogate_targets(Y_train_ref: np.ndarray, Y_eval_ref: np.ndarray, n_draws: int,
                            seed_u64_base: int, center: bool = False):
    """Yield full-pipeline Fourier phase-randomized target pools (reference target fixed)."""
    Ypool = np.concatenate([Y_train_ref, Y_eval_ref], axis=0)
    P_train = Y_train_ref.shape[0]
    for s in range(int(n_draws)):
        rng = np.random.default_rng((int(seed_u64_base) + int(s) * 0x9E3779B97F4A7C15) & ((1 << 63) - 1))
        Y = eng.phase_surrogate_multivariate(Ypool, rng, center=center)
        yield np.asarray(Y[:P_train], dtype=np.float64), np.asarray(Y[P_train:], dtype=np.float64)


def surrogate_pvalue_and_interval(surrogate_values: np.ndarray, test_value: float, alpha: float = 0.05):
    sv = np.asarray(surrogate_values, float); S = sv.size; x = float(test_value)
    p_le = (1.0 + np.sum(sv <= x)) / (S + 1.0)
    p_ge = (1.0 + np.sum(sv >= x)) / (S + 1.0)
    pval = float(min(1.0, 2.0 * min(p_le, p_ge)))
    qlo, qhi = np.percentile(sv, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {"p_two_sided_add1": pval, "reject": bool(pval <= alpha),
            "interval": [float(qlo), float(qhi)], "covered": bool(qlo <= x <= qhi)}


def train_only_reference_variance(Y_train_pool: np.ndarray) -> np.ndarray:
    return np.asarray(Y_train_pool.reshape(-1, Y_train_pool.shape[2]).var(axis=0, ddof=0), dtype=np.float64)


def reference_contract_summary() -> dict[str, Any]:
    return {
        "schema": CONTRACT_SCHEMA,
        "version": DIAGNOSTIC_VERSION,
        "readout_semantics": "training-only StandardScaler ddof=0; centered-design SVD; unpenalized intercept; Ridge alpha_actual=alpha_normalized*n_fit; participant-average common-reference NMSE",
        "arms": list(DEFAULT_ARMS),
        "components": list(COMP_ORDER),
        "fixed_denominator_only": ["oracle_cov", "iid_proxy", "ar1_cov_train", "emp_taper_cov_train", "strict_trainonly_cv"],
        "full_pipeline_surrogates": ["parametric_cov_surrogate", "phase_randomized_surrogate"],
        "adaptive_surrogate_required": "A_tuned_ridge selection must be refit inside every surrogate draw",
        "random_denominator_rule": "recompute V from each draw's training target pool when testing random-denominator estimand; fixed-V analytical formulas must not be represented as exact random-denominator intervals",
        "no_private_data_interface": "accepts numeric synthetic/observed arrays supplied by caller; does not read private paths or dataset identifiers",
    }

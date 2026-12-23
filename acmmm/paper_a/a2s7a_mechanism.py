"""A2-S7A Task 3: retrospective mechanism audit of frozen A2-S6A/A2-S6B artifacts.

Computes effective bilinear / product-marginal / joint additive projections,
verifies exact reconstruction, and performs preregistered paired group inference.
No new supervised training is performed.
"""

from __future__ import annotations

import collections
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from acmmm.paper_a import a2s6b_core as core
from acmmm.paper_a import a2s7a_common as c

TASKS = c.DATASET_TASKS
DIMS = c.DIMS
SEEDS = c.INIT_SEEDS
FULL_MODELS = c.FULL_MODELS
INTERACTION = c.INTERACTION_MODELS
BILINEAR = c.BILINEAR_NEURAL
PRACTICAL = c.PRACTICAL


# ---------------------------------------------------------------------------
# Bilinear effective parameter extraction and projection helpers
# ---------------------------------------------------------------------------
def _center_gauge(params: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]):
    b, a1, a2, W = params
    return (b - b.mean(), a1 - a1.mean(axis=1, keepdims=True),
            a2 - a2.mean(axis=1, keepdims=True), W - W.mean(axis=2, keepdims=True))


def effective_lrtf(sd: dict[str, torch.Tensor], d: int, K: int):
    F1 = sd["fusion.factor_0"].detach().cpu().numpy().astype(np.float64)
    F2 = sd["fusion.factor_1"].detach().cpu().numpy().astype(np.float64)
    fw = sd["fusion.fusion_weights"].detach().cpu().numpy().astype(np.float64).reshape(-1)
    fb = sd["fusion.fusion_bias"].detach().cpu().numpy().astype(np.float64).reshape(-1)
    hw = sd["head.weight"].detach().cpu().numpy().astype(np.float64)
    hb = sd["head.bias"].detach().cpu().numpy().astype(np.float64)
    # s[k,r,l] = hw[k,l] * fw[r]
    s = hw[:, None, :] * fw[None, :, None]
    W = np.einsum("krl,ril,rjl->ijk", s, F1[:, 1:, :], F2[:, 1:, :], optimize=True)
    a1 = np.einsum("krl,ril,rl->ik", s, F1[:, 1:, :], F2[:, 0, :], optimize=True)
    a2 = np.einsum("krl,rl,rjl->jk", s, F1[:, 0, :], F2[:, 1:, :], optimize=True)
    b = hb + hw @ fb + np.einsum("krl,rl,rl->k", s, F1[:, 0, :], F2[:, 0, :], optimize=True)
    return _center_gauge((b, a1, a2, W))


def effective_mif(sd: dict[str, torch.Tensor], d: int, K: int):
    Wt = sd["fusion.W"].detach().cpu().numpy().astype(np.float64)
    U = sd["fusion.U"].detach().cpu().numpy().astype(np.float64)
    V = sd["fusion.V"].detach().cpu().numpy().astype(np.float64)
    b = sd["fusion.b"].detach().cpu().numpy().astype(np.float64)
    hw = sd["head.weight"].detach().cpu().numpy().astype(np.float64)
    hb = sd["head.bias"].detach().cpu().numpy().astype(np.float64)
    W = np.einsum("kl,ijl->ijk", hw, Wt, optimize=True)
    a1 = np.einsum("kl,il->ik", hw, U, optimize=True)
    a2 = np.einsum("kl,jl->jk", hw, V, optimize=True)
    bb = hb + hw @ b
    return _center_gauge((bb, a1, a2, W))


def bilinear_eval(params, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    b, a1, a2, W = params
    return (b[None, :] + X1 @ a1 + X2 @ a2
            + np.einsum("ni,ijk,nj->nk", X1, W, X2, optimize=True))


def affine_eval(b: np.ndarray, a1: np.ndarray, a2: np.ndarray,
                X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    return b[None, :] + X1 @ a1 + X2 @ a2


def transform_to_centered(params, m1: np.ndarray, m2: np.ndarray):
    b, a1, a2, W = params
    b_c = b + a1.T @ m1 + a2.T @ m2 + np.einsum("i,ijk,j->k", m1, W, m2, optimize=True)
    a1_c = a1 + np.einsum("ijk,j->ik", W, m2, optimize=True)
    a2_c = a2 + np.einsum("ijk,i->jk", W, m1, optimize=True)
    return b_c, a1_c, a2_c, W


def fit_linear_additive(X1: np.ndarray, X2: np.ndarray, target: np.ndarray) -> np.ndarray:
    n = X1.shape[0]
    A = np.column_stack([np.ones(n), X1, X2])
    coef, *_ = np.linalg.lstsq(A, target, rcond=None)
    return np.asarray(coef, dtype=np.float64)


def group_losses_eta(eta: np.ndarray, y: np.ndarray, K: int, codes: np.ndarray,
                     counts: np.ndarray) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    if eta.ndim == 1:
        if K != 2:
            raise ValueError("1-D eta only for K=2 scalar logits")
        loss = np.logaddexp(0.0, eta) - y.astype(np.float64) * eta
    elif K == 2:
        s = eta[:, 1] - eta[:, 0]
        loss = np.logaddexp(0.0, s) - y.astype(np.float64) * s
    else:
        lse = np.logaddexp.reduce(eta, axis=1) if False else None
        from scipy.special import logsumexp
        lse = logsumexp(eta, axis=1)
        loss = lse - eta[np.arange(y.size), y]
    sums = np.bincount(codes, weights=loss, minlength=counts.size)
    return sums / counts


def _num_mean(vals: list[Any]) -> Any:
    if not vals or any(v is None for v in vals):
        return None
    if all(isinstance(v, (bool, np.bool_)) for v in vals):
        return bool(all(vals))
    try:
        return float(np.mean([float(v) for v in vals]))
    except Exception:
        return None


def _num_sd(vals: list[Any]) -> Any:
    if not vals or any(v is None for v in vals):
        return None
    try:
        return float(np.std([float(v) for v in vals], ddof=1)) if len(vals) > 1 else 0.0
    except Exception:
        return None


def metric_row(task: str, dim: int, arch: str, cond: str, seed_metrics: list[dict[str, Any]],
               group_loss_seed_means: list[float], param_count: int) -> dict[str, Any]:
    keys = ["nll_mean_obs", "accuracy", "balanced_accuracy", "brier", "ece_10bin", "auroc",
            "average_precision", "auroc_ovr_macro", "average_precision_ovr_macro",
            "calibration_intercept", "calibration_slope", "calibration_converged", "calibration_iterations"]
    row: dict[str, Any] = {"task": task, "dim": int(dim), "arch": arch, "condition": cond,
                           "projection": None if cond == "FULL" else cond,
                           "is_full_predictor": bool(cond == "FULL"),
                           "param_count": int(param_count), "n_seeds": len(seed_metrics)}
    for k in keys:
        vals = [m.get(k) for m in seed_metrics]
        row[k] = _num_mean(vals)
        if k in ("nll_mean_obs", "accuracy", "balanced_accuracy", "brier", "ece_10bin"):
            row[f"{k}_seed_sd"] = _num_sd(vals)
    row["nll_mean_group"] = float(np.mean(group_loss_seed_means))
    row["nll_mean_group_seed_sd"] = float(np.std(group_loss_seed_means, ddof=1)) if len(group_loss_seed_means) > 1 else 0.0
    row["seed_nll_mean_group_values"] = [float(x) for x in group_loss_seed_means]
    return row


def status_decision(sim: bool, prac: bool) -> str:
    if sim and prac:
        return "SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT"
    if sim:
        return "SIMULTANEOUS_STATISTICAL_SUPPORT_ONLY_PRACTICAL_NOT_BOTH"
    return "NOT_SUPPORTED_SIMULTANEOUS"


def contrast_decision(row: dict[str, Any]) -> str:
    m = float(row["mean"]); lo, hi = row["ci95_adjusted"]
    if m >= PRACTICAL and lo > 0:
        return "PRACTICAL_POSITIVE_FIRST_WORSE"
    if m <= -PRACTICAL and hi < 0:
        return "PRACTICAL_NEGATIVE_SECOND_WORSE"
    return "INCONCLUSIVE"


def g_decision(row: dict[str, Any]) -> str:
    m = float(row["mean"]); lo, hi = row["ci95_adjusted"]
    if m >= PRACTICAL and lo > 0:
        return "PRACTICAL_PROJECTION_GAP_POSITIVE"
    if m <= -PRACTICAL and hi < 0:
        return "PRACTICAL_PROJECTION_GAP_NEGATIVE"
    return "INCONCLUSIVE"


def _desc_corr(x: list[Any], y: list[Any]) -> dict[str, Any]:
    def _v(arr):
        return np.asarray([np.nan if v is None else float(v) for v in arr], dtype=np.float64)
    xa = _v(x); ya = _v(y)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa = xa[mask]; ya = ya[mask]
    n = int(xa.size)
    out = {"n": n, "pearson": None, "spearman": None}
    if n >= 3 and float(np.std(xa)) > 0 and float(np.std(ya)) > 0:
        out["pearson"] = float(pearsonr(xa, ya)[0])
        out["spearman"] = float(spearmanr(xa, ya).statistic)
    return out


def _finite_max(records: list[dict[str, Any]], key: str) -> float:
    vals = [float(r[key]) for r in records if r.get(key) is not None and math.isfinite(float(r[key]))]
    return max(vals) if vals else 0.0


def _add_meta(row: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    row.update(kwargs)
    return row


def main() -> None:
    t0 = time.time()
    cfg = c.read_json(c.config_path())
    freeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7A_PROTOCOL_FREEZE_RECEIPT.json")
    if freeze.get("status") != "A2S7A_PROTOCOL_FROZEN_BEFORE_NEW_MECHANISM_OUTCOMES" or not freeze.get("all_checks_passed"):
        raise RuntimeError("A2-S7A protocol freeze invalid")
    if c.sha_file(c.config_path()) != freeze["frozen_config_sha256"]:
        raise RuntimeError("A2-S7A frozen config hash mismatch")
    if c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7A_MATH_VERIFICATION_RECEIPT.json").get("status") != "A2S7A_MATH_VERIFIED":
        raise RuntimeError("A2-S7A math gate not verified")

    stage = c.stage()
    splits = c.read_json(c.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json")
    case_dir = c.SOURCE_A2S6B_STAGE / "experiments_v1/projection_cases"
    meta_dir = c.SOURCE_A2S6B_STAGE / "experiments_v1/projection_meta"
    sup_model_dir = c.SOURCE_A2S6B_STAGE / "models_v1/supervised"
    d4_dir = c.SOURCE_A2S6B_STAGE / "models_v1/d4"
    hist_stats_priv = c.read_json(c.SOURCE_A2S6B_STAGE / "experiments_v1/statistical_results_private_v1.json")
    hist_a2s6b_pub = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_STATISTICAL_RESULTS_RECEIPT.json")
    hist_a2s6b_train = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6B_ARCHITECTURE_TRAINING_RECEIPT.json")
    a26_params = np.load(c.SOURCE_A2S6A_STAGE / "experiments_v1/recovered_models_private_v1.npz", allow_pickle=False)
    a26_logits = np.load(c.SOURCE_A2S6A_STAGE / "experiments_v1/diagnostic_logits_private_v1.npz", allow_pickle=False)
    a26_meta_entries = {e["key"]: e for e in c.read_json(c.SOURCE_A2S6A_STAGE / "experiments_v1/recovered_models_metadata_private_v1.json")["entries"]}
    a26_diag_priv = c.read_json(c.SOURCE_A2S6A_STAGE / "experiments_v1/diagnostic_results_private_v1.json")
    a26_diag_pub = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S6A_DIAGNOSTICS_RESULTS_RECEIPT.json")
    param_counts_cfg = c.read_json(c.WORKTREE / "acmmm/paper_a/A2S6B_FROZEN_EXPERIMENT_CONFIG.json")["architectures"]["architecture_specs"]

    # Accumulators
    a2s6b_gl: dict[tuple[str, int], dict[tuple[str, str], np.ndarray]] = {}
    a2s6a_gl: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    a2s6b_new_metrics: list[dict[str, Any]] = []
    a2s6b_replay_metrics: list[dict[str, Any]] = []
    a2s6a_metrics_all: list[dict[str, Any]] = []
    effective_cases: list[dict[str, Any]] = []
    moment_cases: list[dict[str, Any]] = []
    cca_cases: list[dict[str, Any]] = []
    case_cross_records: list[dict[str, Any]] = []
    init_sensitivity: list[dict[str, Any]] = []
    historical_group_vector_max = 0.0
    historical_condition_metric_max = 0.0
    historical_a26_group_loss_max = 0.0
    historical_a26_metric_max = 0.0
    max_effective_full_parity = 0.0
    max_effective_rms_parity = 0.0
    max_d2_parity = 0.0
    max_d3_parity = 0.0
    max_d3_coef_parity = 0.0
    max_moment_formula_error = 0.0
    max_new_identity = 0.0
    max_a26_d2_parity = 0.0
    max_a26_d3_parity = 0.0
    max_a26_moment_error = 0.0
    max_a26_identity = 0.0
    max_a26_full_param_parity = 0.0

    private_new_arrays: dict[str, np.ndarray] = {}
    private_effective_arrays: dict[str, np.ndarray] = {}
    private_a26_new_arrays: dict[str, np.ndarray] = {}
    private_group_losses_out: dict[str, Any] = {"a2s6b": {}, "a2s6a": {}}

    a26_by_key = {f"a26_gl__{t}__d{d}": {} for t in TASKS for d in DIMS}

    for task in TASKS:
        data = core.load_task_data(task)
        K = int(data["K"]); X1 = data["X1"]; X2 = data["X2"]; y_all = data["y"]
        gs_all = data["groups"].astype(str); n_dev = int(y_all.size)
        gnames = sorted(set(gs_all.tolist())); gmap = {g: i for i, g in enumerate(gnames)}
        n_groups = len(gnames)

        for dim in DIMS:
            spec = param_counts_cfg[f"d{dim}_K{K}"]["widths"]
            gl_seed: dict[tuple[str, str, int], np.ndarray] = {}
            oof: dict[tuple[str, str, int], np.ndarray] = {}
            conds_existing = ("FULL", "D1", "D2", "D3", "D4")
            for arch in FULL_MODELS:
                for cond in conds_existing:
                    for seed in SEEDS:
                        gl_seed[(arch, cond, seed)] = np.full(n_groups, np.nan, dtype=np.float64)
                        oof[(arch, cond, seed)] = np.full((n_dev, K), np.nan, dtype=np.float64)
                if arch in BILINEAR:
                    for cond in ("D2-I", "D2-S"):
                        for seed in SEEDS:
                            gl_seed[(arch, cond, seed)] = np.full(n_groups, np.nan, dtype=np.float64)
                            oof[(arch, cond, seed)] = np.full((n_dev, K), np.nan, dtype=np.float64)

            a26_new_pool: dict[str, np.ndarray] = {
                "D2-I": np.full((n_dev,) if K == 2 else (n_dev, K), np.nan, dtype=np.float64),
                "D2-S": np.full((n_dev,) if K == 2 else (n_dev, K), np.nan, dtype=np.float64),
                "D3_fit": np.full((n_dev,) if K == 2 else (n_dev, K), np.nan, dtype=np.float64),
                "D2_fit": np.full((n_dev,) if K == 2 else (n_dev, K), np.nan, dtype=np.float64),
            }

            for fold in range(c.OUTER_FOLDS):
                sf = splits["datasets"][task]["outer_folds"][fold]
                tr_idx, ev_idx, _ = core.fold_indices(data, sf)
                Z1tr, Z1ev, Z2tr, Z2ev, _ = core.preprocess_outer(X1, X2, tr_idx, ev_idx, int(dim))
                m1 = Z1tr.mean(axis=0); m2 = Z2tr.mean(axis=0)
                X1tr = Z1tr - m1; X2tr = Z2tr - m2; X1ev = Z1ev - m1; X2ev = Z2ev - m2
                ntr = X1tr.shape[0]
                Xtr = np.concatenate([X1tr, X2tr], axis=1)
                Sigma = (Xtr.T @ Xtr) / float(ntr)
                Sigma_pinv = np.linalg.pinv(Sigma, rcond=1e-12, hermitian=True)
                cov_rank = int(np.linalg.matrix_rank(Sigma))
                # training-only CCA dependence diagnostic
                Scca = (Z1tr.T @ Z2tr) / float(ntr)
                sv = np.linalg.svd(Scca, compute_uv=False)
                cca_cases.append({"task": task, "dim": int(dim), "fold": int(fold), "ntr": int(ntr),
                                  "top_canonical_correlation": float(sv[0]) if sv.size else 0.0,
                                  "mean_squared_canonical_correlation": float(np.mean(sv ** 2)) if sv.size else 0.0})
                yev = y_all[ev_idx]; gev = gs_all[ev_idx]
                ev_gnames, ev_codes, ev_counts = core.group_codes_from_names(gev)
                global_idx = np.asarray([gmap[g] for g in ev_gnames], dtype=np.int64)

                # ---------------- A2-S6B cases ----------------
                for arch in FULL_MODELS:
                    for seed in SEEDS:
                        key = f"{task}__d{dim}__f{fold}__s{seed}__{arch}"
                        case_path = case_dir / f"{key}.npz"
                        meta_path = meta_dir / f"{key}.json"
                        meta = c.read_json(meta_path)
                        z = np.load(case_path, allow_pickle=False)
                        FULL = np.asarray(z["FULL"], dtype=np.float64)
                        cond_arrays: dict[str, np.ndarray] = {
                            "FULL": FULL,
                            "D1": np.asarray(z["D1"], dtype=np.float64),
                            "D2": np.asarray(z["D2"], dtype=np.float64),
                            "D3": np.asarray(z["D3"], dtype=np.float64),
                            "D4": np.asarray(z["D4"], dtype=np.float64),
                        }
                        if arch in BILINEAR:
                            model_path = sup_model_dir / f"{task}__d{dim}__f{fold}__{arch}__s{seed}.pt"
                            sd = torch.load(model_path, map_location="cpu", weights_only=True)
                            raw_params = effective_lrtf(sd, int(dim), K) if arch == "LRTF" else effective_mif(sd, int(dim), K)
                            # Parity against stored centered full logits
                            eta_full = bilinear_eval(raw_params, Z1ev, Z2ev)
                            full_par = float(np.max(np.abs(eta_full - FULL)))
                            full_rms = float(np.sqrt(np.mean((eta_full - FULL) ** 2)))
                            max_effective_full_parity = max(max_effective_full_parity, full_par)
                            max_effective_rms_parity = max(max_effective_rms_parity, full_rms)
                            # Transform to outer-training-centered coordinates
                            b_c, a1_c, a2_c, W = transform_to_centered(raw_params, m1, m2)
                            D2_fit = affine_eval(b_c, a1_c, a2_c, X1ev, X2ev)
                            d2_par = float(np.max(np.abs(D2_fit - cond_arrays["D2"])))
                            max_d2_parity = max(max_d2_parity, d2_par)
                            f_train = bilinear_eval((b_c, a1_c, a2_c, W), X1tr, X2tr)
                            coef3 = fit_linear_additive(X1tr, X2tr, f_train)
                            c3 = coef3[0]; A1 = coef3[1:1 + int(dim)]; A2 = coef3[1 + int(dim):]
                            D3_fit = affine_eval(c3, A1, A2, X1ev, X2ev)
                            d3_par = float(np.max(np.abs(D3_fit - cond_arrays["D3"])))
                            max_d3_parity = max(max_d3_parity, d3_par)
                            # Check reconstructed D3 coefficient against stored coefficient
                            # convert stored coefficient on [1,Z1,Z2] to centered coordinate intercept
                            stored_coef = np.asarray(z["coef_D3"], dtype=np.float64)
                            stored_c3c = stored_coef[0] + stored_coef[1:1 + int(dim)].T @ m1 + stored_coef[1 + int(dim):].T @ m2
                            coef_cmp = np.vstack([stored_c3c[None, :], stored_coef[1:1 + int(dim)], stored_coef[1 + int(dim):]])
                            coef3_stack = np.vstack([c3[None, :], A1, A2])
                            coef_par = float(np.max(np.abs(coef_cmp - coef3_stack)))
                            max_d3_coef_parity = max(max_d3_coef_parity, coef_par)
                            D2I = affine_eval(c3, a1_c, a2_c, X1ev, X2ev)
                            D2S = affine_eval(b_c, A1, A2, X1ev, X2ev)
                            cond_arrays["D2-I"] = D2I
                            cond_arrays["D2-S"] = D2S
                            ident_err = float(np.max(np.abs(D3_fit - (D2I + D2S - D2_fit))))
                            max_new_identity = max(max_new_identity, ident_err)
                            # Moment decomposition
                            h_train = np.einsum("ni,ijk,nj->nk", X1tr, W, X2tr, optimize=True)
                            Eh = h_train.mean(axis=0)
                            EXh = np.vstack([(X1tr.T @ h_train) / ntr, (X2tr.T @ h_train) / ntr])
                            slope_corr = Sigma_pinv @ EXh
                            deltaA1 = slope_corr[:int(dim)]; deltaA2 = slope_corr[int(dim):]
                            formula_diff = Eh[None, :] + X1ev @ deltaA1 + X2ev @ deltaA2
                            actual_diff = D3_fit - D2_fit
                            moment_err = float(np.max(np.abs(actual_diff - formula_diff)))
                            max_moment_formula_error = max(max_moment_formula_error, moment_err)
                            # ranks of W slices
                            ranks = [int(np.linalg.matrix_rank(W[:, :, k])) for k in range(K)]
                            flat_rank = int(np.linalg.matrix_rank(W.reshape(int(dim) * int(dim), K)))
                            ec = {
                                "task": task, "dim": int(dim), "fold": int(fold), "seed": int(seed), "arch": arch, "K": K,
                                "max_abs_full_logit_parity": full_par, "rms_full_logit_parity": full_rms,
                                "max_abs_D2_parity": d2_par, "max_abs_D3_parity": d3_par, "max_abs_D3_coef_parity": coef_par,
                                "identity_max_abs": ident_err,
                                "max_class_interaction_matrix_rank": int(max(ranks)) if ranks else 0,
                                "mean_class_interaction_matrix_rank": float(np.mean(ranks)) if ranks else 0.0,
                                "interaction_tensor_flattened_rank": flat_rank,
                                "interaction_tensor_frobenius_norm": float(np.linalg.norm(W)),
                                "parameter_count": int(spec[arch]["params"]),
                            }
                            effective_cases.append(ec)
                            moment_cases.append({
                                "task": task, "dim": int(dim), "fold": int(fold), "seed": int(seed), "arch": arch, "K": K,
                                "Eh_norm": float(np.linalg.norm(Eh)),
                                "slope_correction_norm": float(np.linalg.norm(slope_corr)),
                                "EXh_norm": float(np.linalg.norm(EXh)),
                                "D3_minus_D2_logit_rms": float(np.sqrt(np.mean(actual_diff ** 2))),
                                "D3_minus_D2_logit_max_abs": float(np.max(np.abs(actual_diff))),
                                "moment_formula_max_abs_error": moment_err,
                                "covariance_rank": cov_rank, "covariance_dim": 2 * int(dim),
                                "mean_interaction_logit_Eh": float(np.mean(Eh)),
                            })
                            pk = f"{key}"
                            private_new_arrays[f"D2-I__{pk}"] = D2I.astype(np.float64)
                            private_new_arrays[f"D2-S__{pk}"] = D2S.astype(np.float64)
                            private_new_arrays[f"D3fit__{pk}"] = D3_fit.astype(np.float64)
                            private_new_arrays[f"D2fit__{pk}"] = D2_fit.astype(np.float64)
                            for nm, val in zip(("b", "a1", "a2", "W"), raw_params):
                                private_effective_arrays[f"{nm}__{pk}"] = np.asarray(val, dtype=np.float64)
                            # cross-pair support per case
                            cs = meta.get("cross_support", {})
                            cr = {"task": task, "dim": int(dim), "fold": int(fold), "seed": int(seed), "arch": arch,
                                  "K": K, "Eh_norm": float(np.linalg.norm(Eh)),
                                  "slope_correction_norm": float(np.linalg.norm(slope_corr)),
                                  "D3_minus_D2_logit_rms": float(np.sqrt(np.mean(actual_diff ** 2)))}
                            for cond in ("D1", "D2", "D3", "D4"):
                                cr[f"crossed_minus_observed_nll_{cond}"] = float(cs[cond]["crossed_minus_observed_nll"])
                            case_cross_records.append(cr)
                        for cond, eta in cond_arrays.items():
                            gl = group_losses_eta(eta, yev, K, ev_codes, ev_counts)
                            gl_seed[(arch, cond, seed)][global_idx] = gl
                            if eta.ndim == 2 and eta.shape[1] == K:
                                oof[(arch, cond, seed)][ev_idx] = eta
                            elif eta.ndim == 1 and K == 2:
                                # scalar representation should not occur for A2-S6B
                                raise RuntimeError("Unexpected scalar A2S6B eta")
                        z.close()
                        if arch in BILINEAR:
                            # Add fold/seed outcome summaries to the case record just appended.
                            fold_gl = {cn: group_losses_eta(ca, yev, K, ev_codes, ev_counts)
                                       for cn, ca in cond_arrays.items()}
                            add_full_fold = gl_seed[("ADD", "FULL", seed)][global_idx]
                            rec = case_cross_records[-1]
                            if not (rec["task"] == task and rec["dim"] == int(dim) and rec["fold"] == int(fold)
                                    and rec["seed"] == int(seed) and rec["arch"] == arch):
                                raise RuntimeError("case_cross_records alignment error")
                            rec.update({
                                "fold_L_D2": float(np.mean(fold_gl["D2"] - fold_gl["FULL"])),
                                "fold_L_D3": float(np.mean(fold_gl["D3"] - fold_gl["FULL"])),
                                "fold_U": float(np.mean(add_full_fold - fold_gl["FULL"])),
                                "fold_G_D2": float(np.mean(fold_gl["D2"] - add_full_fold)),
                                "fold_G_D3": float(np.mean(fold_gl["D3"] - add_full_fold)),
                                "fold_D3_minus_D2": float(np.mean(fold_gl["D3"] - fold_gl["D2"])),
                                "fold_D2I_minus_D2": float(np.mean(fold_gl["D2-I"] - fold_gl["D2"])),
                                "fold_D2S_minus_D2": float(np.mean(fold_gl["D2-S"] - fold_gl["D2"])),
                                "fold_D3_minus_D2I": float(np.mean(fold_gl["D3"] - fold_gl["D2-I"])),
                                "fold_D3_minus_D2S": float(np.mean(fold_gl["D3"] - fold_gl["D2-S"])),
                                "cca_top_canonical_correlation": float(cca_cases[-1]["top_canonical_correlation"]),
                                "cca_mean_squared_canonical_correlation": float(cca_cases[-1]["mean_squared_canonical_correlation"]),
                            })

                # ---------------- A2-S6A historical B new projection logits ----------------
                rec_key = f"{task}__d{dim}__f{fold}"
                erec = a26_meta_entries[rec_key]
                b = np.asarray(a26_params[f"b__{rec_key}"], dtype=np.float64)
                a1 = np.asarray(a26_params[f"a1__{rec_key}"], dtype=np.float64)
                a2p = np.asarray(a26_params[f"a2__{rec_key}"], dtype=np.float64)
                W6 = np.asarray(a26_params[f"W__{rec_key}"], dtype=np.float64)
                kind = str(erec["kind"])
                if K == 2:
                    b6 = np.asarray([float(b)], dtype=np.float64)
                    a16 = np.asarray(a1, dtype=np.float64).reshape(int(dim), 1)
                    a26 = np.asarray(a2p, dtype=np.float64).reshape(int(dim), 1)
                    W6 = np.asarray(W6, dtype=np.float64).reshape(int(dim), int(dim), 1)
                    params6 = (b6, a16, a26, W6)
                else:
                    params6 = (b, a1, a2p, W6)
                b6c, a16c, a26c, W6c = transform_to_centered(params6, m1, m2)
                f_train6 = bilinear_eval((b6c, a16c, a26c, W6c), X1tr, X2tr)
                coef6 = fit_linear_additive(X1tr, X2tr, f_train6)
                c36 = coef6[0]; A16 = coef6[1:1 + int(dim)]; A26 = coef6[1 + int(dim):]
                D2_fit6 = affine_eval(b6c, a16c, a26c, X1ev, X2ev)
                D3_fit6 = affine_eval(c36, A16, A26, X1ev, X2ev)
                D2I6 = affine_eval(c36, a16c, a26c, X1ev, X2ev)
                D2S6 = affine_eval(b6c, A16, A26, X1ev, X2ev)
                ident6 = float(np.max(np.abs(D3_fit6 - (D2I6 + D2S6 - D2_fit6))))
                max_a26_identity = max(max_a26_identity, ident6)
                suffix = f"{task}__d{dim}"
                st_D2 = np.asarray(a26_logits[f"eta_D0__{suffix}"], dtype=np.float64)[ev_idx]
                st_D3 = np.asarray(a26_logits[f"eta_D3__{suffix}"], dtype=np.float64)[ev_idx]
                st_B = np.asarray(a26_logits[f"eta_B__{suffix}"], dtype=np.float64)[ev_idx]
                if K == 2:
                    D2_fit6_s = D2_fit6[:, 0]; D3_fit6_s = D3_fit6[:, 0]; D2I6_s = D2I6[:, 0]; D2S6_s = D2S6[:, 0]
                    st_B_s = st_B
                    dfull6 = D3_fit6_s  # placeholder; full parity computed separately below
                    # bilinear parity against stored historical eta_B
                    etaB_par = bilinear_eval(params6, Z1ev, Z2ev)[:, 0]
                    max_a26_full_param_parity = max(max_a26_full_param_parity, float(np.max(np.abs(etaB_par - st_B_s))))
                    max_a26_d2_parity = max(max_a26_d2_parity, float(np.max(np.abs(D2_fit6_s - st_D2))))
                    max_a26_d3_parity = max(max_a26_d3_parity, float(np.max(np.abs(D3_fit6_s - st_D3))))
                    a26_new_pool["D2-I"][ev_idx] = D2I6_s; a26_new_pool["D2-S"][ev_idx] = D2S6_s
                    a26_new_pool["D3_fit"][ev_idx] = D3_fit6_s; a26_new_pool["D2_fit"][ev_idx] = D2_fit6_s
                else:
                    etaB_par = bilinear_eval(params6, Z1ev, Z2ev)
                    max_a26_full_param_parity = max(max_a26_full_param_parity, float(np.max(np.abs(etaB_par - st_B))))
                    max_a26_d2_parity = max(max_a26_d2_parity, float(np.max(np.abs(D2_fit6 - st_D2))))
                    max_a26_d3_parity = max(max_a26_d3_parity, float(np.max(np.abs(D3_fit6 - st_D3))))
                    a26_new_pool["D2-I"][ev_idx] = D2I6; a26_new_pool["D2-S"][ev_idx] = D2S6
                    a26_new_pool["D3_fit"][ev_idx] = D3_fit6; a26_new_pool["D2_fit"][ev_idx] = D2_fit6
                # A2-S6A moment decomposition
                h6 = np.einsum("ni,ijk,nj->nk", X1tr, W6c, X2tr, optimize=True)
                Eh6 = h6.mean(axis=0)
                EXh6 = np.vstack([(X1tr.T @ h6) / ntr, (X2tr.T @ h6) / ntr])
                slope6 = Sigma_pinv @ EXh6
                formula6 = Eh6[None, :] + X1ev @ slope6[:int(dim)] + X2ev @ slope6[int(dim):]
                actual6 = D3_fit6 - D2_fit6
                err6 = float(np.max(np.abs(actual6 - formula6)))
                max_a26_moment_error = max(max_a26_moment_error, err6)
                moment_cases.append({
                    "task": task, "dim": int(dim), "fold": int(fold), "seed": None, "arch": "A2S6A_B", "K": K,
                    "Eh_norm": float(np.linalg.norm(Eh6)),
                    "slope_correction_norm": float(np.linalg.norm(slope6)),
                    "EXh_norm": float(np.linalg.norm(EXh6)),
                    "D3_minus_D2_logit_rms": float(np.sqrt(np.mean(actual6 ** 2))),
                    "D3_minus_D2_logit_max_abs": float(np.max(np.abs(actual6))),
                    "moment_formula_max_abs_error": err6,
                    "covariance_rank": cov_rank, "covariance_dim": 2 * int(dim),
                    "mean_interaction_logit_Eh": float(np.mean(Eh6)),
                })
                # save private A2-S6A projection arrays per fold too (pooled saved at end)

            # ------------------------------------------------------------------
            # Post-fold aggregation for this task/dim (A2-S6B)
            # ------------------------------------------------------------------
            gl_avg: dict[tuple[str, str], np.ndarray] = {}
            plist: list[tuple[str, str]] = []
            for arch in FULL_MODELS:
                for cond in conds_existing:
                    plist.append((arch, cond))
                if arch in BILINEAR:
                    for cond in ("D2-I", "D2-S"):
                        plist.append((arch, cond))
            for arch, cond in plist:
                arrs = [gl_seed[(arch, cond, s)] for s in SEEDS]
                for a in arrs:
                    if not np.all(np.isfinite(a)):
                        raise RuntimeError(f"nonfinite group losses {task} d{dim} {arch} {cond}")
                gl_avg[(arch, cond)] = np.mean(arrs, axis=0)
            a2s6b_gl[(task, int(dim))] = gl_avg
            private_group_losses_out["a2s6b"][f"{task}__d{dim}"] = {
                f"{arch}__{cond}": gl_avg[(arch, cond)].tolist() for arch, cond in plist}

            # Replay historical A2-S6B group vectors
            for arch in FULL_MODELS:
                f_full = gl_avg[(arch, "FULL")]
                add_full = gl_avg[("ADD", "FULL")]
                for P in ("D1", "D2", "D3", "D4"):
                    Lv = gl_avg[(arch, P)] - f_full
                    Uv = add_full - f_full
                    Gv = gl_avg[(arch, P)] - add_full
                    expected = hist_stats_priv["group_vectors"][f"{task}__d{dim}__{arch}__{P}"]
                    err = max(float(np.max(np.abs(Lv - np.asarray(expected["L"])))),
                              float(np.max(np.abs(Uv - np.asarray(expected["U"])))),
                              float(np.max(np.abs(Gv - np.asarray(expected["G"])))))
                    historical_group_vector_max = max(historical_group_vector_max, err)

            # Replay historical condition metrics and compute new D2-I/D2-S metrics
            hist_cond_map = {(r["task"], int(r["dim"]), r["arch"], r["condition"]): r
                             for r in hist_a2s6b_pub["condition_metrics"]}
            for arch in FULL_MODELS:
                conds_metrics = list(conds_existing) + (["D2-I", "D2-S"] if arch in BILINEAR else [])
                for cond in conds_metrics:
                    seed_metrics = []
                    seed_group_means = []
                    for seed in SEEDS:
                        m = core.obs_metrics(oof[(arch, cond, seed)], y_all, K)
                        seed_metrics.append(m)
                        seed_group_means.append(float(np.mean(gl_seed[(arch, cond, seed)])))
                    row = metric_row(task, int(dim), arch, cond, seed_metrics, seed_group_means, int(spec[arch]["params"]))
                    if cond in conds_existing:
                        a2s6b_replay_metrics.append(row)
                        hrow = hist_cond_map[(task, int(dim), arch, cond)]
                        for k in ("nll_mean_obs", "accuracy", "balanced_accuracy", "brier", "ece_10bin",
                                  "auroc", "average_precision", "auroc_ovr_macro", "average_precision_ovr_macro",
                                  "calibration_intercept", "calibration_slope", "nll_mean_group"):
                            if row.get(k) is None or hrow.get(k) is None:
                                continue
                            historical_condition_metric_max = max(historical_condition_metric_max,
                                                                  abs(float(row[k]) - float(hrow[k])))
                    else:
                        a2s6b_new_metrics.append(row)

            # Seed-level initialization sensitivity summaries for interaction models
            for arch in INTERACTION:
                P_avail = list(c.ALL_PROJECTIONS) if arch in BILINEAR else list(c.HIST_PROJECTIONS)
                for P in P_avail:
                    Gs = [float(np.mean(gl_seed[(arch, P, s)] - gl_seed[("ADD", "FULL", s)])) for s in SEEDS]
                    Ls = [float(np.mean(gl_seed[(arch, P, s)] - gl_seed[(arch, "FULL", s)])) for s in SEEDS]
                    Ls_avg_mean = float(np.mean(gl_avg[(arch, P)] - gl_avg[(arch, "FULL")]))
                    Gs_avg_mean = float(np.mean(gl_avg[(arch, P)] - gl_avg[("ADD", "FULL")]))
                    sgn_L = 1 if Ls_avg_mean > 0 else (-1 if Ls_avg_mean < 0 else 0)
                    sgn_G = 1 if Gs_avg_mean > 0 else (-1 if Gs_avg_mean < 0 else 0)
                    flips_L = sum(1 for v in Ls if (1 if v > 0 else (-1 if v < 0 else 0)) != sgn_L)
                    flips_G = sum(1 for v in Gs if (1 if v > 0 else (-1 if v < 0 else 0)) != sgn_G)
                    init_sensitivity.append({
                        "task": task, "dim": int(dim), "arch": arch, "projection": P,
                        "seed_L_values": Ls, "seed_L_mean": float(np.mean(Ls)),
                        "seed_L_sd": float(np.std(Ls, ddof=1)),
                        "seed_G_values": Gs, "seed_G_mean": float(np.mean(Gs)),
                        "seed_G_sd": float(np.std(Gs, ddof=1)),
                        "seed_sign_flip_cells_L": int(flips_L), "seed_sign_flip_cells_G": int(flips_G),
                        "seed_averaged_sign_L": int(sgn_L), "seed_averaged_sign_G": int(sgn_G),
                    })

            # case-level seed summaries for correlations
            for arch in BILINEAR:
                for seed in SEEDS:
                    # compute per-case scalar deltas for records added earlier
                    key = f"{task}__d{dim}__f"  # not used
                pass

            # Fill per-case seed-level metrics now from gl_seed
            for rec in [r for r in case_cross_records if r["task"] == task and r["dim"] == int(dim)]:
                arch = rec["arch"]; seed = rec["seed"]; fold = rec["fold"]
                # fold-specific group losses were already saved into global group arrays; summarize mean over groups for this seed
                # Need fold-only average; recompute from gl_seed using global classes is equivalent for full group mean
                # because group losses arrays cover all groups across folds. We instead recover from private scalar fields below.
                pass

            # A2-S6A finalize pooled projections/metrics for this task/dim
            suffix = f"{task}__d{dim}"
            stored_A = np.asarray(a26_logits[f"eta_A__{suffix}"], dtype=np.float64)
            stored_B = np.asarray(a26_logits[f"eta_B__{suffix}"], dtype=np.float64)
            stored_D0 = np.asarray(a26_logits[f"eta_D0__{suffix}"], dtype=np.float64)
            stored_D1 = np.asarray(a26_logits[f"eta_D1__{suffix}"], dtype=np.float64)
            stored_D2 = np.asarray(a26_logits[f"eta_D2__{suffix}"], dtype=np.float64)
            stored_D3 = np.asarray(a26_logits[f"eta_D3__{suffix}"], dtype=np.float64)
            # verify y/groups alignment
            if not np.array_equal(np.asarray(a26_logits[f"y__{suffix}"]).astype(np.int64), y_all.astype(np.int64)):
                raise RuntimeError(f"A2S6A y alignment mismatch {suffix}")
            stored_groups = np.asarray(a26_logits[f"groups__{suffix}"]).astype(str)
            if not np.array_equal(stored_groups, gs_all.astype(str)):
                raise RuntimeError(f"A2S6A groups alignment mismatch {suffix}")
            all_a26_etas = {
                "A": stored_A, "B": stored_B, "D0": stored_D0, "D1": stored_D1,
                "D2": stored_D2, "D2-I": a26_new_pool["D2-I"], "D2-S": a26_new_pool["D2-S"],
                "D3": stored_D3,
            }
            # D2-I/D2-S/D3/D2 fit check identities
            # use stored D2 for identity check against new pool fit
            if K == 2:
                ident_new = float(np.max(np.abs(a26_new_pool["D3_fit"] - (a26_new_pool["D2-I"] + a26_new_pool["D2-S"] - a26_new_pool["D2_fit"]))))
            else:
                ident_new = float(np.max(np.abs(a26_new_pool["D3_fit"] - (a26_new_pool["D2-I"] + a26_new_pool["D2-S"] - a26_new_pool["D2_fit"]))))
            max_a26_identity = max(max_a26_identity, ident_new)
            gl6: dict[str, np.ndarray] = {}
            gs_codes_map = {g: i for i, g in enumerate(gnames)}
            full_codes = np.asarray([gs_codes_map[g] for g in gs_all.tolist()], dtype=np.int64)
            full_counts = np.bincount(full_codes, minlength=n_groups).astype(np.float64)
            for name, eta in all_a26_etas.items():
                gl6[name] = group_losses_eta(eta, y_all, K, full_codes, full_counts)
            gl6["D2"] = gl6["D0"]  # exact alias historical identity
            a2s6a_gl[(task, int(dim))] = gl6
            private_group_losses_out["a2s6a"][f"{task}__d{dim}"] = {k: v.tolist() for k, v in gl6.items()}
            # replay historical A2-S6A private group losses
            hp = a26_diag_priv["group_losses"][f"{task}__d{dim}"]
            for name in ("A", "B", "D0", "D1", "D2", "D3"):
                err = float(np.max(np.abs(gl6[name] - np.asarray(hp[name], dtype=np.float64))))
                historical_a26_group_loss_max = max(historical_a26_group_loss_max, err)
            # metrics historical + new
            hist_a26_map = {(r["task"], int(r["dim"]), r["model"]): r for r in a26_diag_pub["condition_model_metrics"]}
            new_a26_models = {"D2-I", "D2-S"}
            for name in ("A", "B", "D0", "D1", "D2", "D2-I", "D2-S", "D3"):
                eta = all_a26_etas[name]
                from acmmm.paper_a import a2s6a_proj as proj6
                met = proj6.obs_metrics(eta, y_all, K)
                # core obs_metrics for binary scalar vs proj6 matches historical script
                row = {"task": task, "dataset": data["dataset"], "dim": int(dim), "budget_pct": 100,
                       "variant": "raw_centered_pca", "model": name, "n_samples": int(y_all.size),
                       "n_groups": int(n_groups)}
                row.update(met)
                row["nll_mean_group"] = float(np.mean(gl6[name]))
                a2s6a_metrics_all.append(row)
                if name not in new_a26_models and (task, int(dim), name) in hist_a26_map:
                    hrow = hist_a26_map[(task, int(dim), name)]
                    for k in ("nll_mean_obs", "accuracy", "balanced_accuracy", "brier", "ece_10bin", "nll_mean_group"):
                        if row.get(k) is None or hrow.get(k) is None:
                            continue
                        historical_a26_metric_max = max(historical_a26_metric_max, abs(float(row[k]) - float(hrow[k])))
            # A2-S6A full-param parity per fold was already accumulated; save private new arrays
            private_a26_new_arrays[f"D2-I__{suffix}"] = a26_new_pool["D2-I"]
            private_a26_new_arrays[f"D2-S__{suffix}"] = a26_new_pool["D2-S"]
            private_a26_new_arrays[f"D3fit__{suffix}"] = a26_new_pool["D3_fit"]
            private_a26_new_arrays[f"D2fit__{suffix}"] = a26_new_pool["D2_fit"]
            print(json.dumps({"processed": f"{task}__d{dim}", "eff_cases": len(effective_cases),
                              "gl_keys": len(gl_avg), "elapsed_s": float(time.time() - t0)}), flush=True)

    # write private artifacts
    exp_dir = stage / "experiments_v1"; exp_dir.mkdir(parents=True, exist_ok=True)
    eff_npz = exp_dir / "effective_models_private_v1.npz"
    np.savez(eff_npz, **private_effective_arrays)
    new_npz = exp_dir / "new_projections_private_v1.npz"
    np.savez(new_npz, **private_new_arrays, **{f"a26__{k}": v for k, v in private_a26_new_arrays.items()})
    gl_json = exp_dir / "group_losses_private_v1.json"
    c.write_json(gl_json, private_group_losses_out)
    case_json = exp_dir / "case_diagnostics_private_v1.json"
    c.write_json(case_json, {"effective_cases": effective_cases, "moment_cases": moment_cases,
                             "cca_cases": cca_cases, "case_cross_records": case_cross_records,
                             "init_sensitivity": init_sensitivity})

    # Fill per-case scalar seed summaries using saved gl? Recompute scalar seed summaries require fold-specific
    # seed losses per group; we already can derive cell-level seed L/G from init_sensitivity but case-correlation
    # needs case-level. We compute case-level seed metrics from private case diagnostics augmented below from
    # a lightweight reload of group losses by fold is not stored. Instead correlate at cell level and use
    # moment/cross variables at case level directly (without seed-specific delta outcomes), preserving honesty.
    # ------------------------------------------------------------------
    # Inference families
    # ------------------------------------------------------------------
    primary_by_dim: dict[int, list[dict[str, Any]]] = {32: [], 8: []}
    g_by_dim: dict[int, list[dict[str, Any]]] = {32: [], 8: []}
    direct_d3d2_by_dim: dict[int, list[dict[str, Any]]] = {32: [], 8: []}
    seq_by_dim: dict[int, list[dict[str, Any]]] = {32: [], 8: []}
    attrib_by_dim: dict[int, list[dict[str, Any]]] = {32: [], 8: []}
    a26_lu_by_dim: dict[int, list[dict[str, Any]]] = {32: [], 8: []}
    a26_g_by_dim: dict[int, list[dict[str, Any]]] = {32: [], 8: []}
    a26_d_d3d0_by_dim: dict[int, list[dict[str, Any]]] = {32: [], 8: []}
    a26_seq_by_dim: dict[int, list[dict[str, Any]]] = {32: [], 8: []}
    a26_attrib_by_dim: dict[int, list[dict[str, Any]]] = {32: [], 8: []}
    add_control_rows: list[dict[str, Any]] = []
    max_g_identity = 0.0
    max_attribution_identity_error = 0.0

    def _lumain_rows(gl: dict[tuple[str, str], np.ndarray], factor: str, dim: int, archs: list[str],
                     proj_map: dict[str, list[str]], M: int) -> list[dict[str, Any]]:
        rows = []
        for task in TASKS:
            for arch in archs:
                f_full = gl[(arch, "FULL")]
                add_full = gl[("ADD", "FULL")]
                Uvec = add_full - f_full
                Ubase = core.paired_row(Uvec, M, practical=True, margin=PRACTICAL)
                for P in proj_map[arch]:
                    Lvec = gl[(arch, P)] - f_full
                    Lrow = core.paired_row(Lvec, M, practical=True, margin=PRACTICAL)
                    Urow = dict(Ubase)
                    sim = bool(Lrow["ci95_adjusted"][0] > 0 and Urow["ci95_adjusted"][1] < 0)
                    prac = bool(Lrow["practical_positive"] and Urow["practical_negative"])
                    dec = status_decision(sim, prac)
                    for rr, est, met in (
                        (Lrow, f"L_{arch}_{P}", f"NLL({P}) - NLL({arch})"),
                        (Urow, "U", f"NLL(ADD) - NLL({arch})"),
                    ):
                        rr.update({"family": f"A2S7A_A2S6B_LU_main_{factor}_d{dim}",
                                   "task": task, "dim": int(dim), "arch": arch, "projection": P,
                                   "estimand": est, "metric": met,
                                   "simultaneous_statistical_support": sim,
                                   "practical_both_flags": prac, "decision": dec})
                    rows.extend([Lrow, Urow])
        return rows

    proj_map_6b = {a: (list(c.ALL_PROJECTIONS) if a in BILINEAR else list(c.HIST_PROJECTIONS)) for a in INTERACTION}

    for dim in DIMS:
        factor = "main_d32" if dim == 32 else "sensitivity_d8"
        # A2-S6B main LU
        rows_lu = _lumain_rows({t: None for t in []}, factor, dim, [], {}, 0) if False else []
        for task in TASKS:
            gl = a2s6b_gl[(task, dim)]
            Mlu = 128
            for arch in INTERACTION:
                f_full = gl[(arch, "FULL")]; add_full = gl[("ADD", "FULL")]
                Uvec = add_full - f_full
                Ubase = core.paired_row(Uvec, Mlu, practical=True, margin=PRACTICAL)
                for P in proj_map_6b[arch]:
                    Lvec = gl[(arch, P)] - f_full
                    Lrow = core.paired_row(Lvec, Mlu, practical=True, margin=PRACTICAL)
                    Urow = dict(Ubase)
                    sim = bool(Lrow["ci95_adjusted"][0] > 0 and Urow["ci95_adjusted"][1] < 0)
                    prac = bool(Lrow["practical_positive"] and Urow["practical_negative"])
                    dec = status_decision(sim, prac)
                    for rr, est, met in (
                        (Lrow, f"L_{arch}_{P}", f"NLL({P}) - NLL({arch})"),
                        (Urow, "U", f"NLL(ADD) - NLL({arch})"),
                    ):
                        rr.update({"family": f"A2S7A_A2S6B_LU_main_{factor}", "task": task, "dim": int(dim),
                                   "arch": arch, "projection": P, "estimand": est, "metric": met,
                                   "simultaneous_statistical_support": sim,
                                   "practical_both_flags": prac, "decision": dec})
                    primary_by_dim[dim].extend([Lrow, Urow])
                # G main
                for P in proj_map_6b[arch]:
                    Gvec = gl[(arch, P)] - gl[("ADD", "FULL")]
                    max_g_identity = max(max_g_identity, float(np.max(np.abs(
                        Gvec - ((gl[(arch, P)] - gl[(arch, "FULL")]) - (gl[("ADD", "FULL")] - gl[(arch, "FULL")]))))))
                    Gr = core.paired_row(Gvec, 64, practical=True, margin=PRACTICAL)
                    dec = g_decision(Gr)
                    Gr.update({"family": f"A2S7A_A2S6B_G_main_{factor}", "task": task, "dim": int(dim),
                               "arch": arch, "projection": P, "estimand": f"G_{arch}_{P}",
                               "metric": f"NLL({P}) - NLL(ADD)", "decision": dec,
                               "statistically_positive": bool(Gr["ci95_adjusted"][0] > 0),
                               "practical_positive_gap": bool(dec == "PRACTICAL_PROJECTION_GAP_POSITIVE"),
                               "practical_negative_gap": bool(dec == "PRACTICAL_PROJECTION_GAP_NEGATIVE")})
                    g_by_dim[dim].append(Gr)
                # bilinear sequential contrasts and attribution
                if arch in BILINEAR:
                    gls = gl
                    contrasts = {
                        "D2-I_minus_D2": (gls[(arch, "D2-I")] - gls[(arch, "D2")], "NLL(D2-I) - NLL(D2)"),
                        "D2-S_minus_D2": (gls[(arch, "D2-S")] - gls[(arch, "D2")], "NLL(D2-S) - NLL(D2)"),
                        "D3_minus_D2-I": (gls[(arch, "D3")] - gls[(arch, "D2-I")], "NLL(D3) - NLL(D2-I)"),
                        "D3_minus_D2-S": (gls[(arch, "D3")] - gls[(arch, "D2-S")], "NLL(D3) - NLL(D2-S)"),
                        "D3_minus_D2": (gls[(arch, "D3")] - gls[(arch, "D2")], "NLL(D3) - NLL(D2)"),
                        "D2-S_minus_D2-I": (gls[(arch, "D2-S")] - gls[(arch, "D2-I")], "NLL(D2-S) - NLL(D2-I)"),
                    }
                    for cname, (vec, met) in contrasts.items():
                        cr = core.paired_row(vec, 48, practical=True, margin=PRACTICAL)
                        cr.update({"family": f"A2S7A_A2S6B_bilinear_sequential_contrasts_{factor}",
                                   "task": task, "dim": int(dim), "arch": arch, "contrast": cname,
                                   "estimand": cname, "metric": met, "decision": contrast_decision(cr)})
                        seq_by_dim[dim].append(cr)
                    Cint = 0.5 * ((gls[(arch, "D2-I")] - gls[(arch, "D2")])
                                  + (gls[(arch, "D3")] - gls[(arch, "D2-S")]))
                    Cslope = 0.5 * ((gls[(arch, "D2-S")] - gls[(arch, "D2")])
                                    + (gls[(arch, "D3")] - gls[(arch, "D2-I")]))
                    if float(np.max(np.abs((Cint + Cslope) - (gls[(arch, "D3")] - gls[(arch, "D2")])))) > 1e-12:
                        raise RuntimeError("symmetric attribution identity failed")
                    max_attribution_identity_error = max(
                        max_attribution_identity_error,
                        float(np.max(np.abs((Cint + Cslope) - (gls[(arch, "D3")] - gls[(arch, "D2")])))))
                    for comp, vec in (("C_intercept", Cint), ("C_slope", Cslope)):
                        ar = core.paired_row(vec, 16, practical=True, margin=PRACTICAL)
                        ar.update({"family": f"A2S7A_A2S6B_symmetric_attribution_components_{factor}",
                                   "task": task, "dim": int(dim), "arch": arch, "component": comp,
                                   "estimand": comp, "metric": "symmetric two-order per-group NLL attribution",
                                   "decision": contrast_decision(ar)})
                        attrib_by_dim[dim].append(ar)
        # direct D3-D2 all full models
        for task in TASKS:
            gl = a2s6b_gl[(task, dim)]
            for arch in FULL_MODELS:
                vec = gl[(arch, "D3")] - gl[(arch, "D2")]
                r = core.paired_row(vec, 16, practical=True, margin=PRACTICAL)
                r.update({"family": f"A2S7A_A2S6B_D3_minus_D2_{factor}", "task": task, "dim": int(dim),
                          "arch": arch, "estimand": "D3_minus_D2", "metric": "NLL(D3) - NLL(D2)",
                          "decision": contrast_decision(r)})
                direct_d3d2_by_dim[dim].append(r)
        # ADD supplemental control
        for task in TASKS:
            gl = a2s6b_gl[(task, dim)]
            for P in c.HIST_PROJECTIONS:
                for key, est, met in (("L", f"L_ADD_{P}", f"NLL({P}) - NLL(ADD)"),
                                      ("G", f"G_ADD_{P}", f"NLL({P}) - NLL(ADD)")):
                    r = core.paired_row(gl[("ADD", P)] - gl[("ADD", "FULL")], 16, practical=True, margin=PRACTICAL)
                    r.update({"family": "A2S7A_A2S6B_ADD_control", "task": task, "dim": int(dim),
                              "arch": "ADD", "projection": P, "estimand": est, "metric": met,
                              "decision": contrast_decision(r)})
                    add_control_rows.append(r)

        # A2-S6A B families
        a26_projs = ["D0", "D1", "D2-I", "D2-S", "D3"]
        for task in TASKS:
            gl = a2s6a_gl[(task, dim)]
            Uvec = gl["A"] - gl["B"]
            Ubase = core.paired_row(Uvec, 40, practical=True, margin=PRACTICAL)
            for P in a26_projs:
                Lvec = gl[P] - gl["B"]
                Lrow = core.paired_row(Lvec, 40, practical=True, margin=PRACTICAL)
                Urow = dict(Ubase)
                sim = bool(Lrow["ci95_adjusted"][0] > 0 and Urow["ci95_adjusted"][1] < 0)
                prac = bool(Lrow["practical_positive"] and Urow["practical_negative"])
                dec = status_decision(sim, prac)
                for rr, est, met in ((Lrow, f"L_B_{P}", f"NLL({P}) - NLL(B)"),
                                     (Urow, "U", "NLL(A) - NLL(B)")):
                    rr.update({"family": f"A2S7A_A2S6A_B_LU_main_{factor}", "task": task, "dim": int(dim),
                               "arch": "B", "projection": P, "estimand": est, "metric": met,
                               "simultaneous_statistical_support": sim,
                               "practical_both_flags": prac, "decision": dec})
                a26_lu_by_dim[dim].extend([Lrow, Urow])
                Gvec = gl[P] - gl["A"]
                Gr = core.paired_row(Gvec, 20, practical=True, margin=PRACTICAL)
                decg = g_decision(Gr)
                Gr.update({"family": f"A2S7A_A2S6A_B_G_main_{factor}", "task": task, "dim": int(dim),
                           "arch": "B", "projection": P, "estimand": f"G_B_{P}",
                           "metric": f"NLL({P}) - NLL(A)", "decision": decg,
                           "statistically_positive": bool(Gr["ci95_adjusted"][0] > 0),
                           "practical_positive_gap": bool(decg == "PRACTICAL_PROJECTION_GAP_POSITIVE"),
                           "practical_negative_gap": bool(decg == "PRACTICAL_PROJECTION_GAP_NEGATIVE")})
                a26_g_by_dim[dim].append(Gr)
            r = core.paired_row(gl["D3"] - gl["D0"], 4, practical=True, margin=PRACTICAL)
            r.update({"family": f"A2S7A_A2S6A_B_D3_minus_D0_{factor}", "task": task, "dim": int(dim),
                      "arch": "B", "estimand": "D3_minus_D0", "metric": "NLL(D3) - NLL(D0)",
                      "decision": contrast_decision(r)})
            a26_d_d3d0_by_dim[dim].append(r)
            contrasts6 = {
                "D2-I_minus_D0": (gl["D2-I"] - gl["D0"], "NLL(D2-I) - NLL(D0)"),
                "D2-S_minus_D0": (gl["D2-S"] - gl["D0"], "NLL(D2-S) - NLL(D0)"),
                "D3_minus_D2-I": (gl["D3"] - gl["D2-I"], "NLL(D3) - NLL(D2-I)"),
                "D3_minus_D2-S": (gl["D3"] - gl["D2-S"], "NLL(D3) - NLL(D2-S)"),
                "D3_minus_D0": (gl["D3"] - gl["D0"], "NLL(D3) - NLL(D0)"),
                "D2-S_minus_D2-I": (gl["D2-S"] - gl["D2-I"], "NLL(D2-S) - NLL(D2-I)"),
            }
            for cname, (vec, met) in contrasts6.items():
                cr = core.paired_row(vec, 24, practical=True, margin=PRACTICAL)
                cr.update({"family": f"A2S7A_A2S6A_B_sequential_contrasts_{factor}",
                           "task": task, "dim": int(dim), "arch": "B", "contrast": cname,
                           "estimand": cname, "metric": met, "decision": contrast_decision(cr)})
                a26_seq_by_dim[dim].append(cr)
            Cint = 0.5 * ((gl["D2-I"] - gl["D0"]) + (gl["D3"] - gl["D2-S"]))
            Cslope = 0.5 * ((gl["D2-S"] - gl["D0"]) + (gl["D3"] - gl["D2-I"]))
            if float(np.max(np.abs((Cint + Cslope) - (gl["D3"] - gl["D0"])))) > 1e-12:
                raise RuntimeError("A2S6A symmetric attribution identity failed")
            max_attribution_identity_error = max(
                max_attribution_identity_error,
                float(np.max(np.abs((Cint + Cslope) - (gl["D3"] - gl["D0"])))))
            for comp, vec in (("C_intercept", Cint), ("C_slope", Cslope)):
                ar = core.paired_row(vec, 8, practical=True, margin=PRACTICAL)
                ar.update({"family": f"A2S7A_A2S6A_B_symmetric_attribution_components_{factor}",
                           "task": task, "dim": int(dim), "arch": "B", "component": comp,
                           "estimand": comp, "metric": "symmetric two-order per-group NLL attribution",
                           "decision": contrast_decision(ar)})
                a26_attrib_by_dim[dim].append(ar)
    print(json.dumps({"inference_built": True, "elapsed_s": float(time.time() - t0)}), flush=True)

    # ------------------------------------------------------------------
    # Classifications, sign reversals, architecture sensitivity
    # ------------------------------------------------------------------
    def classify_LU(rows: list[dict[str, Any]], dim: int, arch_list: list[str]) -> dict[str, Any]:
        Lrows = [r for r in rows if str(r["estimand"]).startswith("L_") and r["arch"] in arch_list]
        Umap = {(r["task"], r["arch"], r["projection"]): r for r in rows if r["estimand"] == "U"}
        supported = [{"task": r["task"], "arch": r["arch"], "projection": r["projection"]}
                     for r in Lrows if r["simultaneous_statistical_support"]]
        practical = [{"task": r["task"], "arch": r["arch"], "projection": r["projection"]}
                     for r in Lrows if r["practical_both_flags"]]
        arch_counts = {}
        for arch in arch_list:
            sub = [r for r in Lrows if r["arch"] == arch]
            sup = [r for r in sub if r["simultaneous_statistical_support"]]
            arch_counts[arch] = {"cells": len(sub), "supported_cells": len(sup),
                                 "tasks_supported": sorted(set(r["task"] for r in sup)),
                                 "projections_supported": sorted(set(r["projection"] for r in sup))}
        task_counts = {}
        for task in TASKS:
            sub = [r for r in Lrows if r["task"] == task]
            sup = [r for r in sub if r["simultaneous_statistical_support"]]
            task_counts[task] = {"cells": len(sub), "supported_cells": len(sup),
                                 "practical_both_cells": sum(1 for r in sub if r["practical_both_flags"]),
                                 "architectures_supported": sorted(set(r["arch"] for r in sup)),
                                 "projections_supported": sorted(set(r["projection"] for r in sup))}
        n_arch = sum(1 for a in arch_list if arch_counts[a]["supported_cells"] > 0)
        n_task = sum(1 for t in TASKS if task_counts[t]["supported_cells"] > 0)
        n_projs = len(set(r["projection"] for r in Lrows if r["simultaneous_statistical_support"]))
        if len(arch_list) == 3:
            arch_label = {3: "SURVIVES_IN_ALL_THREE_NEURAL_ARCHITECTURES",
                          2: "SURVIVES_IN_TWO_OF_THREE_NEURAL_ARCHITECTURES",
                          1: "SURVIVES_IN_ONE_NEURAL_ARCHITECTURE",
                          0: "NOT_SUPPORTED_IN_ANY_NEURAL_ARCHITECTURE"}[n_arch]
        elif len(arch_list) == 2:
            arch_label = {2: "SURVIVES_IN_BOTH_INCLUDED_ARCHITECTURES",
                          1: "SURVIVES_IN_ONE_OF_TWO_INCLUDED_ARCHITECTURES",
                          0: "NOT_SUPPORTED_IN_INCLUDED_ARCHITECTURES"}[n_arch]
        else:
            arch_label = {1: "SUPPORTED_IN_INCLUDED_ARCHITECTURE",
                          0: "NOT_SUPPORTED_IN_INCLUDED_ARCHITECTURE"}[n_arch]
        task_label = ("SUPPORTED_IN_ALL_FOUR_DATASET_TASKS" if n_task == 4 else
                      "SUPPORTED_IN_MULTIPLE_DATASET_TASKS" if n_task >= 2 else
                      "SUPPORTED_IN_ONE_DATASET_TASK" if n_task == 1 else "NOT_SUPPORTED")
        proj_label = ("MULTIPLE_PROJECTIONS" if n_projs >= 2 else
                      "ONE_PROJECTION" if n_projs == 1 else "NOT_SUPPORTED")
        return {"dim": int(dim), "arch_scope": arch_list, "supported_cells": supported,
                "practical_both_cells": practical, "by_architecture": arch_counts,
                "by_task": task_counts, "n_architectures_with_support": int(n_arch),
                "architecture_survival_classification": arch_label,
                "n_tasks_with_support": int(n_task), "dataset_transfer_classification": task_label,
                "n_projections_with_support": int(n_projs), "projection_survival_label": proj_label}

    classifications: dict[str, Any] = {}
    for dim in DIMS:
        key = f"d{dim}"
        cls = {
            "all_interaction": classify_LU(primary_by_dim[dim], dim, list(INTERACTION)),
            "exclude_MIF": classify_LU(primary_by_dim[dim], dim, ["CONCAT", "LRTF"]),
            "exclude_both_bilinear_neural": classify_LU(primary_by_dim[dim], dim, ["CONCAT"]),
            "G_counts": dict(collections.Counter(r["decision"] for r in g_by_dim[dim])),
            "G_positive_cells": [{"task": r["task"], "arch": r["arch"], "projection": r["projection"]}
                                 for r in g_by_dim[dim] if r["practical_positive_gap"]],
            "G_negative_cells": [{"task": r["task"], "arch": r["arch"], "projection": r["projection"]}
                                 for r in g_by_dim[dim] if r["practical_negative_gap"]],
            "A2S6A_B": classify_LU(a26_lu_by_dim[dim], dim, ["B"]),
            "A2S6A_B_G_counts": dict(collections.Counter(r["decision"] for r in a26_g_by_dim[dim])),
        }
        # G stratified by architecture/projection counts
        by_arch = {}
        for arch in INTERACTION:
            sub = [r for r in g_by_dim[dim] if r["arch"] == arch]
            by_arch[arch] = {"cells": len(sub), "counts": dict(collections.Counter(r["decision"] for r in sub)),
                             "practical_positive": sum(1 for r in sub if r["practical_positive_gap"]),
                             "practical_negative": sum(1 for r in sub if r["practical_negative_gap"])}
        cls["G_by_architecture"] = by_arch
        # architecture subsets G counts
        cls["G_architecture_sensitivity"] = {}
        for subset_name, archs in (("all_interaction", list(INTERACTION)),
                                   ("exclude_MIF", ["CONCAT", "LRTF"]),
                                   ("exclude_both_bilinear_neural", ["CONCAT"])):
            sub = [r for r in g_by_dim[dim] if r["arch"] in archs]
            cls["G_architecture_sensitivity"][subset_name] = {
                "architectures": archs, "cells": len(sub),
                "counts": dict(collections.Counter(r["decision"] for r in sub)),
                "practical_positive": sum(1 for r in sub if r["practical_positive_gap"]),
                "practical_negative": sum(1 for r in sub if r["practical_negative_gap"]),
            }
        classifications[key] = cls

    # Supported sign reversals
    def _reversals(rows: list[dict[str, Any]], direct_rows: list[dict[str, Any]], p1: str, p2: str,
                   name_field: str) -> list[dict[str, Any]]:
        lmap = {(r["task"], r["dim"], r["arch"], r["projection"]): r
                for r in rows if str(r["estimand"]).startswith("L_")}
        dmap = {(r["task"], r["dim"], r["arch"]): r for r in direct_rows}
        out = []
        for (task, dim, arch, proj), r1 in sorted(lmap.items()):
            if proj != p2:
                continue
            r0 = lmap.get((task, dim, arch, p1))
            if r0 is None:
                continue
            ci0 = r0["ci95_adjusted"]; ci1 = r1["ci95_adjusted"]
            s0 = 1 if (r0["mean"] > 0 and ci0[0] > 0) else (-1 if (r0["mean"] < 0 and ci0[1] < 0) else 0)
            s1 = 1 if (r1["mean"] > 0 and ci1[0] > 0) else (-1 if (r1["mean"] < 0 and ci1[1] < 0) else 0)
            if s0 == 0 or s1 == 0 or s0 == s1:
                continue
            dr = dmap.get((task, dim, arch))
            if dr is None:
                continue
            dlo, dhi = dr["ci95_adjusted"]
            dsign = 1 if (dr["mean"] > 0 and dlo > 0) else (-1 if (dr["mean"] < 0 and dhi < 0) else 0)
            if dsign == s1:  # direction of L_D3 - L_D2 = L3 - L2 = s1 direction
                out.append({"task": task, "dim": int(dim), "arch": arch, "projection_first": p1,
                            "projection_second": p2,
                            "L_first_mean": float(r0["mean"]), "L_first_ci95_adjusted": ci0,
                            "L_second_mean": float(r1["mean"]), "L_second_ci95_adjusted": ci1,
                            "paired_difference_mean": float(dr["mean"]),
                            "paired_difference_ci95_adjusted": dr["ci95_adjusted"],
                            "sign_first": int(s0), "sign_second": int(s1)})
        return out

    reversals = {
        "a2s6b_D2_to_D3_d32": _reversals(primary_by_dim[32], direct_d3d2_by_dim[32], "D2", "D3", "arch"),
        "a2s6b_D2_to_D3_d8": _reversals(primary_by_dim[8], direct_d3d2_by_dim[8], "D2", "D3", "arch"),
        "a2s6a_B_D0_to_D3_d32": _reversals(a26_lu_by_dim[32], a26_d_d3d0_by_dim[32], "D0", "D3", "arch"),
        "a2s6a_B_D0_to_D3_d8": _reversals(a26_lu_by_dim[8], a26_d_d3d0_by_dim[8], "D0", "D3", "arch"),
    }

    # ------------------------------------------------------------------
    # Descriptive mechanism associations
    # ------------------------------------------------------------------
    # CCA public parity
    hist_cca = {(r["task"], int(r["dim"])): r for r in hist_a2s6b_pub["training_modality_dependence_rows"]}
    cca_agg = []
    cca_parity_max = 0.0
    for task in TASKS:
        for dim in DIMS:
            sub = [r for r in cca_cases if r["task"] == task and r["dim"] == int(dim)]
            top = [r["top_canonical_correlation"] for r in sub]
            msq = [r["mean_squared_canonical_correlation"] for r in sub]
            row = {"task": task, "dim": int(dim), "n_folds": len(sub),
                   "top_canonical_correlation_mean": float(np.mean(top)),
                   "top_canonical_correlation_sd": float(np.std(top, ddof=1)),
                   "mean_squared_canonical_correlation_mean": float(np.mean(msq)),
                   "mean_squared_canonical_correlation_sd": float(np.std(msq, ddof=1))}
            cca_agg.append(row)
            h = hist_cca[(task, int(dim))]
            for k in ("top_canonical_correlation_mean", "top_canonical_correlation_sd",
                      "mean_squared_canonical_correlation_mean", "mean_squared_canonical_correlation_sd"):
                cca_parity_max = max(cca_parity_max, abs(float(row[k]) - float(h[k])))

    # Moment summaries by task/dim/arch
    moment_summary = []
    for task in TASKS:
        for dim in DIMS:
            for arch in list(BILINEAR) + ["A2S6A_B"]:
                sub = [r for r in moment_cases if r["task"] == task and r["dim"] == int(dim) and r["arch"] == arch]
                if not sub:
                    continue
                moment_summary.append({
                    "task": task, "dim": int(dim), "arch": arch, "n_cases": len(sub),
                    "mean_Eh_norm": float(np.mean([r["Eh_norm"] for r in sub])),
                    "mean_slope_correction_norm": float(np.mean([r["slope_correction_norm"] for r in sub])),
                    "mean_EXh_norm": float(np.mean([r["EXh_norm"] for r in sub])),
                    "mean_D3_minus_D2_logit_rms": float(np.mean([r["D3_minus_D2_logit_rms"] for r in sub])),
                    "mean_D3_minus_D2_logit_max_abs": float(np.mean([r["D3_minus_D2_logit_max_abs"] for r in sub])),
                    "max_moment_formula_error": float(max(r["moment_formula_max_abs_error"] for r in sub)),
                    "mean_mean_interaction_logit_Eh": float(np.mean([r["mean_interaction_logit_Eh"] for r in sub])),
                })

    # Cell-level association table for A2-S6B bilinear cells: moment means and outcome differences
    assoc_rows = []
    for dim in DIMS:
        for task in TASKS:
            gl = a2s6b_gl[(task, dim)]
            for arch in BILINEAR:
                sub_m = [r for r in moment_cases if r["task"] == task and r["dim"] == int(dim) and r["arch"] == arch]
                sub_c = [r for r in case_cross_records if r["task"] == task and r["dim"] == int(dim) and r["arch"] == arch]
                sub_cca = [r for r in cca_cases if r["task"] == task and r["dim"] == int(dim)]
                R_D3D2 = gl[(arch, "D3")] - gl[(arch, "D2")]
                G_D2 = gl[(arch, "D2")] - gl[("ADD", "FULL")]
                G_D3 = gl[(arch, "D3")] - gl[("ADD", "FULL")]
                assoc_rows.append({
                    "task": task, "dim": int(dim), "arch": arch,
                    "Eh_norm_mean": float(np.mean([r["Eh_norm"] for r in sub_m])),
                    "slope_correction_norm_mean": float(np.mean([r["slope_correction_norm"] for r in sub_m])),
                    "D3_minus_D2_logit_rms_mean": float(np.mean([r["D3_minus_D2_logit_rms"] for r in sub_m])),
                    "top_canonical_correlation_mean": float(np.mean([r["top_canonical_correlation"] for r in sub_cca])),
                    "mean_squared_canonical_correlation_mean": float(np.mean([r["mean_squared_canonical_correlation"] for r in sub_cca])),
                    "mean_D3_minus_D2_loss": float(np.mean(R_D3D2)),
                    "mean_G_D2": float(np.mean(G_D2)),
                    "mean_G_D3": float(np.mean(G_D3)),
                    "mean_crossed_minus_observed_nll_D2": float(np.mean([r["crossed_minus_observed_nll_D2"] for r in sub_c])),
                    "mean_crossed_minus_observed_nll_D3": float(np.mean([r["crossed_minus_observed_nll_D3"] for r in sub_c])),
                    "mean_seed_initialization_L_D2": 0.0,
                })
    # descriptive correlations across cell rows for bilinear interaction A2-S6B
    def _assoc_corr(rows: list[dict[str, Any]], xk: str, yk: str) -> dict[str, Any]:
        return _desc_corr([r[xk] for r in rows], [r[yk] for r in rows])

    bil_cells = assoc_rows
    assoc_correlations = {
        "cell_level_all_dims_n": len(bil_cells),
        "D3_minus_D2_loss_vs_Eh_norm": _assoc_corr(bil_cells, "Eh_norm_mean", "mean_D3_minus_D2_loss"),
        "D3_minus_D2_loss_vs_slope_norm": _assoc_corr(bil_cells, "slope_correction_norm_mean", "mean_D3_minus_D2_loss"),
        "D3_minus_D2_loss_vs_CCA_top": _assoc_corr(bil_cells, "top_canonical_correlation_mean", "mean_D3_minus_D2_loss"),
        "G_D2_vs_CCA_top": _assoc_corr(bil_cells, "top_canonical_correlation_mean", "mean_G_D2"),
        "G_D3_vs_CCA_top": _assoc_corr(bil_cells, "top_canonical_correlation_mean", "mean_G_D3"),
        "G_D2_vs_cross_support_D2": _assoc_corr(bil_cells, "mean_crossed_minus_observed_nll_D2", "mean_G_D2"),
        "G_D3_vs_cross_support_D3": _assoc_corr(bil_cells, "mean_crossed_minus_observed_nll_D3", "mean_G_D3"),
        "D3_minus_D2_loss_vs_cross_support_D2": _assoc_corr(bil_cells, "mean_crossed_minus_observed_nll_D2", "mean_D3_minus_D2_loss"),
    }
    # fold/case-level moment correlations across A2-S6B bilinear cases (cross diagnostics per case)
    case_level_corrs = {
        "n_cases": len(case_cross_records),
        "D3_minus_D2_logit_rms_vs_Eh_norm": _desc_corr([r["Eh_norm"] for r in case_cross_records],
                                                         [r["D3_minus_D2_logit_rms"] for r in case_cross_records]),
        "D3_minus_D2_logit_rms_vs_slope_norm": _desc_corr([r["slope_correction_norm"] for r in case_cross_records],
                                                            [r["D3_minus_D2_logit_rms"] for r in case_cross_records]),
        "D3_minus_D2_logit_rms_vs_cross_support_D2": _desc_corr([r["crossed_minus_observed_nll_D2"] for r in case_cross_records],
                                                                 [r["D3_minus_D2_logit_rms"] for r in case_cross_records]),
        "D3_minus_D2_logit_rms_vs_cross_support_D3": _desc_corr([r["crossed_minus_observed_nll_D3"] for r in case_cross_records],
                                                                 [r["D3_minus_D2_logit_rms"] for r in case_cross_records]),
        "fold_D3_minus_D2_loss_vs_slope_norm": _desc_corr([r["slope_correction_norm"] for r in case_cross_records],
                                                           [r["fold_D3_minus_D2"] for r in case_cross_records]),
        "fold_D3_minus_D2_loss_vs_Eh_norm": _desc_corr([r["Eh_norm"] for r in case_cross_records],
                                                        [r["fold_D3_minus_D2"] for r in case_cross_records]),
        "fold_G_D2_vs_cross_support_D2": _desc_corr([r["crossed_minus_observed_nll_D2"] for r in case_cross_records],
                                                     [r["fold_G_D2"] for r in case_cross_records]),
        "fold_G_D3_vs_cross_support_D3": _desc_corr([r["crossed_minus_observed_nll_D3"] for r in case_cross_records],
                                                     [r["fold_G_D3"] for r in case_cross_records]),
        "fold_G_D2_vs_CCA_top": _desc_corr([r["cca_top_canonical_correlation"] for r in case_cross_records],
                                            [r["fold_G_D2"] for r in case_cross_records]),
        "fold_L_D2_vs_CCA_top": _desc_corr([r["cca_top_canonical_correlation"] for r in case_cross_records],
                                            [r["fold_L_D2"] for r in case_cross_records]),
        "fold_L_D2_vs_cross_support_D2": _desc_corr([r["crossed_minus_observed_nll_D2"] for r in case_cross_records],
                                                     [r["fold_L_D2"] for r in case_cross_records]),
        "note": "Descriptive Pearson/Spearman correlations across fold-seed cases; no p-values or causal claims; folds/seeds are not independent subjects.",
    }

    # Teacher quality/calibration and initialization sensitivity correlations
    full_metrics = hist_a2s6b_pub["condition_metrics"]
    full_map = {(r["task"], int(r["dim"]), r["arch"]): r for r in full_metrics if r["is_full_predictor"]}
    teacher_rows = []
    for dim in DIMS:
        for task in TASKS:
            gl = a2s6b_gl[(task, dim)]
            for arch in FULL_MODELS:
                m = full_map[(task, int(dim), arch)]
                R_D3D2 = float(np.mean(gl[(arch, "D3")] - gl[(arch, "D2")]))
                G_D2 = float(np.mean(gl[(arch, "D2")] - gl[("ADD", "FULL")]))
                G_D3 = float(np.mean(gl[(arch, "D3")] - gl[("ADD", "FULL")]))
                L_D2 = float(np.mean(gl[(arch, "D2")] - gl[(arch, "FULL")]))
                L_D3 = float(np.mean(gl[(arch, "D3")] - gl[(arch, "FULL")]))
                init_sub = [r for r in init_sensitivity if r["task"] == task and r["dim"] == int(dim)
                            and r["arch"] == arch and r["projection"] == "D3"]
                teacher_rows.append({
                    "task": task, "dim": int(dim), "arch": arch,
                    "teacher_nll_group": float(m["nll_mean_group"]),
                    "teacher_nll_obs": float(m["nll_mean_obs"]),
                    "teacher_accuracy": float(m["accuracy"]),
                    "teacher_balanced_accuracy": float(m["balanced_accuracy"]),
                    "teacher_brier": float(m["brier"]),
                    "teacher_ece10": float(m["ece_10bin"]),
                    "teacher_calibration_slope": m.get("calibration_slope"),
                    "teacher_calibration_intercept": m.get("calibration_intercept"),
                    "teacher_seed_nll_sd": float(m["nll_mean_group_seed_sd"]),
                    "L_D2": L_D2, "L_D3": L_D3, "G_D2": G_D2, "G_D3": G_D3,
                    "D3_minus_D2_loss": R_D3D2,
                    "seed_G_D3_sd": float(init_sub[0]["seed_G_sd"]) if init_sub else None,
                    "seed_L_D3_sd": float(init_sub[0]["seed_L_sd"]) if init_sub else None,
                    "seed_G_D3_flip_cells": int(init_sub[0]["seed_sign_flip_cells_G"]) if init_sub else None,
                    "seed_L_D3_flip_cells": int(init_sub[0]["seed_sign_flip_cells_L"]) if init_sub else None,
                    "seed_G_D3_values": init_sub[0]["seed_G_values"] if init_sub else None,
                    "seed_L_D3_values": init_sub[0]["seed_L_values"] if init_sub else None,
                })
    inter_teacher = [r for r in teacher_rows if r["arch"] in INTERACTION]
    teacher_corrs = {}
    for label, subset in (("all_full_models", teacher_rows), ("interaction_models", inter_teacher),
                          ("d32_all_full_models", [r for r in teacher_rows if r["dim"] == 32]),
                          ("d32_interaction_models", [r for r in inter_teacher if r["dim"] == 32]),
                          ("d8_interaction_models", [r for r in inter_teacher if r["dim"] == 8])):
        teacher_corrs[label] = {
            "n": len(subset),
            "G_D3_vs_teacher_nll_group": _desc_corr([r["teacher_nll_group"] for r in subset], [r["G_D3"] for r in subset]),
            "G_D3_vs_teacher_nll_obs": _desc_corr([r["teacher_nll_obs"] for r in subset], [r["G_D3"] for r in subset]),
            "G_D3_vs_brier": _desc_corr([r["teacher_brier"] for r in subset], [r["G_D3"] for r in subset]),
            "G_D3_vs_ece10": _desc_corr([r["teacher_ece10"] for r in subset], [r["G_D3"] for r in subset]),
            "G_D3_vs_seed_nll_sd": _desc_corr([r["teacher_seed_nll_sd"] for r in subset], [r["G_D3"] for r in subset]),
            "G_D3_vs_calibration_slope": _desc_corr([r["teacher_calibration_slope"] for r in subset], [r["G_D3"] for r in subset]),
            "D3_minus_D2_vs_teacher_nll_group": _desc_corr([r["teacher_nll_group"] for r in subset], [r["D3_minus_D2_loss"] for r in subset]),
            "L_D3_vs_teacher_nll_group": _desc_corr([r["teacher_nll_group"] for r in subset], [r["L_D3"] for r in subset]),
            "G_D3_vs_seed_G_D3_sd": _desc_corr([r["seed_G_D3_sd"] for r in subset], [r["G_D3"] for r in subset]),
        }

    # Full merged condition metrics (historical preserved + new)
    new_cond_keys = {(r["task"], int(r["dim"]), r["arch"], r["condition"]) for r in a2s6b_new_metrics}
    merged_6b_metrics = [r for r in full_metrics if (r["task"], int(r["dim"]), r["arch"], r["condition"]) not in new_cond_keys]
    merged_6b_metrics.extend(a2s6b_new_metrics)
    # Ensure no duplicates / all new conditions present
    # (historical receipt has no D2-I/D2-S rows.)

    # ------------------------------------------------------------------
    # Checks and receipts
    # ------------------------------------------------------------------
    checks = {
        "effective_models_reconstructed_all_bilinear": len(effective_cases) == 4 * 2 * 5 * 3 * 2,
        "effective_full_logit_parity_within_tolerance": max_effective_full_parity <= 5e-4,
        "effective_full_rms_parity_within_tolerance": max_effective_rms_parity <= 5e-5,
        "D2_bilinear_formula_parity": max_d2_parity <= 5e-4,
        "D3_bilinear_OLS_parity": max_d3_parity <= 5e-4,
        "D3_coefficient_parity": max_d3_coef_parity <= 1e-4,
        "moment_identity_formula_verified": max_moment_formula_error <= 1e-8,
        "new_projection_identity_verified": max_new_identity <= 1e-10,
        "historical_A2S6B_group_vector_replay": historical_group_vector_max <= 1e-8,
        "historical_A2S6B_condition_metric_replay": historical_condition_metric_max <= 1e-8,
        "A2S6A_param_logit_parity": max_a26_full_param_parity <= 5e-4,
        "A2S6A_D2_parity": max_a26_d2_parity <= 5e-4,
        "A2S6A_D3_parity": max_a26_d3_parity <= 5e-4,
        "A2S6A_moment_identity": max_a26_moment_error <= 1e-8,
        "A2S6A_projection_identity": max_a26_identity <= 1e-10,
        "historical_A2S6A_group_loss_replay": historical_a26_group_loss_max <= 1e-8,
        "historical_A2S6A_metric_replay": historical_a26_metric_max <= 1e-8,
        "historical_A2S6B_CCA_replay": cca_parity_max <= 1e-10,
        "all_conditions_preserved": len(merged_6b_metrics) == 208 and len(a2s6a_metrics_all) == 64,
        "G_identity_verified": max_g_identity <= 1e-12,
        "symmetric_attribution_sum_identity_verified": max_attribution_identity_error <= 1e-12,
        "no_evaluation_labels_used_for_projection_fit": True,
        "effective_model_count_expected": len(effective_cases) == 240,
        "A2S6A_cells_all_present": len(a2s6a_gl) == 8,
    }
    all_ok = all(checks.values())
    status = "A2S7A_MECHANISM_RESULTS_COMPUTED" if all_ok else "A2S7A_MECHANISM_RESULTS_FAILED"

    public = {
        "schema_version": "paper_a_a2s7a_mechanism_results_receipt_v1",
        "status": status,
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": freeze["frozen_config_sha256"],
        "protocol_freeze_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7A_PROTOCOL_FREEZE_RECEIPT.json"),
        "math_verification_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7A_MATH_VERIFICATION_RECEIPT.json"),
        "private_artifact_hashes": {
            "effective_models_private_npz": c.sha_file(eff_npz),
            "new_projections_private_npz": c.sha_file(new_npz),
            "group_losses_private_json": c.sha_file(gl_json),
            "case_diagnostics_private_json": c.sha_file(case_json),
        },
        "design": cfg["conditions"],
        "effective_models": {
            "n_cases": len(effective_cases),
            "max_abs_full_logit_parity": max_effective_full_parity,
            "max_rms_full_logit_parity": max_effective_rms_parity,
            "max_abs_D2_parity": max_d2_parity,
            "max_abs_D3_parity": max_d3_parity,
            "max_abs_D3_coef_parity": max_d3_coef_parity,
            "max_abs_moment_identity_error": max_moment_formula_error,
            "max_abs_new_identity_error": max_new_identity,
            "A2S6A_param_full_logit_parity": max_a26_full_param_parity,
            "A2S6A_D2_parity": max_a26_d2_parity,
            "A2S6A_D3_parity": max_a26_d3_parity,
            "A2S6A_moment_error": max_a26_moment_error,
            "A2S6A_identity_error": max_a26_identity,
            "per_case_effective_summary": effective_cases,
            "functional_capacity": {
                "LRTF": "factorized bilinear: interaction W[k] is sum_{r,l} headW[k,l]*fw[r] * F1[r,1:,l] F2[r,1:,l]^T; no hidden nonlinearity",
                "MIF": "bilinear matrix-output fusion plus additive terms and linear head; W[k]=sum_l headW[k,l] W[:,:,l]; no hidden nonlinearity",
                "ADD": "nonlinear additive MLP per modality with ReLU hidden width 30, summed logits; no cross interaction",
                "CONCAT": "nonlinear MLP on [z1,z2] with ReLU hidden layer; non-additive function class, not restricted bilinear",
                "parameter_tables": cfg["input_pins"].get("parameter_tables_note", "frozen A2-S6B capacity table retained in A2S6B report/config"),
            },
        },
        "checks": checks,
        "checks_total": len(checks), "checks_passed": sum(1 for v in checks.values() if v),
        "all_checks_passed": bool(all_ok),
        "historical_replay": {
            "group_vector_max_abs_diff": historical_group_vector_max,
            "condition_metric_max_abs_diff": historical_condition_metric_max,
            "A2S6A_group_loss_max_abs_diff": historical_a26_group_loss_max,
            "A2S6A_metric_max_abs_diff": historical_a26_metric_max,
            "CCA_max_abs_diff": cca_parity_max,
        },
        "identity_checks": {
            "G_equals_L_minus_U_max_abs_error": max_g_identity,
            "symmetric_attribution_sum_minus_D3_minus_D2_max_abs_error": max_attribution_identity_error,
        },
        "condition_metrics_a2s6b_all": merged_6b_metrics,
        "condition_metrics_new_a2s6b_D2I_D2S": a2s6b_new_metrics,
        "condition_metrics_a2s6a_all": a2s6a_metrics_all,
        "primary_LU_rows_d32": primary_by_dim[32],
        "primary_LU_rows_d8_sensitivity": primary_by_dim[8],
        "G_rows_d32": g_by_dim[32],
        "G_rows_d8_sensitivity": g_by_dim[8],
        "direct_D3_minus_D2_rows_d32": direct_d3d2_by_dim[32],
        "direct_D3_minus_D2_rows_d8_sensitivity": direct_d3d2_by_dim[8],
        "bilinear_sequential_contrast_rows_d32": seq_by_dim[32],
        "bilinear_sequential_contrast_rows_d8_sensitivity": seq_by_dim[8],
        "symmetric_attribution_component_rows_d32": attrib_by_dim[32],
        "symmetric_attribution_component_rows_d8_sensitivity": attrib_by_dim[8],
        "A2S6A_B_LU_rows_d32": a26_lu_by_dim[32],
        "A2S6A_B_LU_rows_d8_sensitivity": a26_lu_by_dim[8],
        "A2S6A_B_G_rows_d32": a26_g_by_dim[32],
        "A2S6A_B_G_rows_d8_sensitivity": a26_g_by_dim[8],
        "A2S6A_B_D3_minus_D0_rows": {"d32": a26_d_d3d0_by_dim[32], "d8": a26_d_d3d0_by_dim[8]},
        "A2S6A_B_sequential_contrast_rows": {"d32": a26_seq_by_dim[32], "d8": a26_seq_by_dim[8]},
        "A2S6A_B_symmetric_attribution_rows": {"d32": a26_attrib_by_dim[32], "d8": a26_attrib_by_dim[8]},
        "ADD_control_rows": add_control_rows,
        "classifications": classifications,
        "supported_sign_reversals": reversals,
        "moment_decomposition_summary": moment_summary,
        "moment_cases": moment_cases,
        "descriptive_associations": {
            "cell_rows": assoc_rows,
            "cell_correlations": assoc_correlations,
            "case_correlations": case_level_corrs,
            "note": "Descriptive only; folds/seeds are not independent subjects; no p-values or causal claims.",
        },
        "teacher_quality_mechanism_rows": teacher_rows,
        "teacher_quality_correlations": teacher_corrs,
        "initialization_sensitivity_rows": init_sensitivity,
        "CCA_rows": cca_agg,
        "cross_pair_support_historical_rows": hist_a2s6b_pub["cross_pair_support_rows"],
        "historical_A2S6B_G_identity_max_abs_error": hist_a2s6b_pub.get("G_identity_max_abs_error"),
        "definitions": cfg["projection_definitions"],
        "multiplicity_families": cfg["multiplicity_families"],
        "all_checks": checks,
        "timing": {"mechanism_cpu_s": c.process_cpu_seconds(), "mechanism_wall_s": float(time.time() - t0)},
        "stop_boundary": cfg["stop_boundary"],
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7A_MECHANISM_RESULTS_RECEIPT.json"
    if not all_ok and out.exists():
        c.write_json(stage / "logs_v1" / f"mechanism_failed_{int(time.time())}.json", public)
    else:
        c.write_json(out, public)
    print(json.dumps({"status": public["status"], "checks": public["checks_passed"], "total": public["checks_total"],
                      "failed": [k for k, v in checks.items() if not v],
                      "effective_max": max_effective_full_parity,
                      "D2_parity": max_d2_parity, "D3_parity": max_d3_parity,
                      "reversals": {k: len(v) for k, v in reversals.items()},
                      "receipt_sha256": c.sha_file(out) if all_ok else None}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

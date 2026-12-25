"""A2-S8B Gate 1: Mathematical, invariance, synthetic-control, and neural parity checks.

Tests:
  1. Finite-difference gradient check for binary (K=2) and multiclass (K=6, K=20) softmax.
  2. Exact sum/mean objective equivalence (lam_sum == n * lam_mean).
  3. Exact row-space SVD reduction equivalence for p > n (K=20, n=60, p=120).
  4. Class permutation invariance (permuting class labels permutes predicted logits identically).
  5. Strong regularization collapses logits near prevalence b_prev.
  6. Synthetic known additive vs interaction control (CVX beats LIN_ADD on interaction, not additive).
  7. Neural MIF / NL_ADD parameter registration & autograd gradient check + runtime smoke.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
from scipy.optimize import check_grad
from scipy.special import logsumexp
import torch

from acmmm.paper_a import a2s7e_models as M7E
from acmmm.paper_a import a2s8b_common as c


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(202708)
    checks: dict[str, Any] = {}

    # 1. FD gradient check for K=2, K=6, K=20
    fd_errs = {}
    for K in (2, 6, 20):
        n, p = 40, 12
        X = rng.standard_normal((n, p))
        y = rng.integers(0, K, size=n)
        Y = np.zeros((n, K)); Y[np.arange(n), y] = 1.0
        lam = 0.15

        def f(th):
            B, W = th[:K], th[K:].reshape(K, p)
            L = X @ W.T + B[None, :]
            return float(np.mean(logsumexp(L, axis=1) - np.sum(Y * L, axis=1))) + 0.5 * lam * float(np.sum(W * W))

        def g(th):
            B, W = th[:K], th[K:].reshape(K, p)
            L = X @ W.T + B[None, :]
            lse = logsumexp(L, axis=1)
            P = np.exp(L - lse[:, None])
            D = (P - Y) / float(n)
            return np.concatenate([D.sum(axis=0), (D.T @ X + lam * W).ravel()])

        err = float(check_grad(f, g, rng.normal(0.0, 0.1, size=K * (1 + p))))
        fd_errs[f"K{K}"] = err
    checks["fd_gradient"] = {"passed": all(v <= 1e-6 for v in fd_errs.values()), "errors": fd_errs}

    # 2. Exact sum/mean equivalence (K=6)
    X = rng.standard_normal((80, 10))
    y = rng.integers(0, 6, size=80)
    fm = c.fit_convex_logistic(X, y, 6, lam=0.2, loss_mode="mean")
    fs = c.fit_convex_logistic(X, y, 6, lam=80.0 * 0.2, loss_mode="sum")
    eq_err = float(max(np.max(np.abs(fm["W"] - fs["W"])), np.max(np.abs(fm["b"] - fs["b"]))))
    checks["sum_mean_equiv"] = {"passed": fm["success"] and fs["success"] and eq_err <= 1e-7, "max_param_err": eq_err}

    # 3. Row-space SVD equivalence (p > n, K=20)
    Xs = rng.standard_normal((60, 120))
    ys = rng.integers(0, 20, size=60)
    f_svd = c.fit_convex_logistic(Xs, ys, 20, lam=0.5, loss_mode="mean")
    # Direct verify gradient in FULL original 120-d space
    Ys = np.zeros((60, 20)); Ys[np.arange(60), ys] = 1.0
    Ls = Xs @ f_svd["W"].T + f_svd["b"][None, :]
    Ps = np.exp(Ls - logsumexp(Ls, axis=1, keepdims=True))
    Ds = (Ps - Ys) / 60.0
    g_full = max(float(np.max(np.abs(Ds.sum(axis=0)))), float(np.max(np.abs(Ds.T @ Xs + 0.5 * f_svd["W"]))))
    checks["svd_reduction_full_grad"] = {"passed": f_svd["used_svd"] and g_full <= 1e-6, "used_svd": f_svd["used_svd"], "full_space_max_grad": g_full}

    # 4. Class permutation invariance (K=6)
    perm = np.array([3, 5, 0, 2, 4, 1])
    inv_perm = np.argsort(perm)
    yp = perm[y]
    f0 = c.fit_convex_logistic(X, y, 6, lam=0.3, loss_mode="mean")
    fp = c.fit_convex_logistic(X, yp, 6, lam=0.3, loss_mode="mean")
    L0 = c.predict_cvx_logits(f0, X)
    Lp = c.predict_cvx_logits(fp, X)[:, perm]
    perm_err = float(np.max(np.abs(L0 - Lp)))
    checks["class_permutation_invariance"] = {"passed": perm_err <= 1e-5, "max_logit_err": perm_err}

    # 5. Strong regularization collapses to prevalence logits
    f_big = c.fit_convex_logistic(X, y, 6, lam=1e6, loss_mode="mean")
    L_big = c.predict_cvx_logits(f_big, X)
    b_prev = c.prev_logits_from_counts(y, 6, alpha_s=0.0)
    prev_err = float(np.max(np.abs(L_big - b_prev[None, :])))
    checks["strong_reg_prevalence_collapse"] = {"passed": prev_err <= 1e-3, "max_logit_err": prev_err}

    # 6. Synthetic known additive vs interaction control
    Z1 = rng.standard_normal((600, 6))
    Z2 = rng.standard_normal((600, 6))
    y_add = (Z1[:, 0] + Z2[:, 0] + 0.3 * rng.standard_normal(600) > 0).astype(np.int64)
    y_int = (Z1[:, 0] * Z2[:, 0] + 0.3 * rng.standard_normal(600) > 0).astype(np.int64)
    Xa_tr, Xa_ev = c.build_design(Z1[:400], Z2[:400], "add"), c.build_design(Z1[400:], Z2[400:], "add")
    Xb_tr, Xb_ev = c.build_design(Z1[:400], Z2[:400], "bilinear"), c.build_design(Z1[400:], Z2[400:], "bilinear")
    m_add_lin = c.metrics_from_logits(c.predict_cvx_logits(c.fit_convex_logistic(Xa_tr, y_add[:400], 2, lam=1e-2), Xa_ev), y_add[400:])["obs_nll"]
    m_add_bil = c.metrics_from_logits(c.predict_cvx_logits(c.fit_convex_logistic(Xb_tr, y_add[:400], 2, lam=1e-2), Xb_ev), y_add[400:])["obs_nll"]
    m_int_lin = c.metrics_from_logits(c.predict_cvx_logits(c.fit_convex_logistic(Xa_tr, y_int[:400], 2, lam=1e-2), Xa_ev), y_int[400:])["obs_nll"]
    m_int_bil = c.metrics_from_logits(c.predict_cvx_logits(c.fit_convex_logistic(Xb_tr, y_int[:400], 2, lam=1e-2), Xb_ev), y_int[400:])["obs_nll"]
    checks["synthetic_add_vs_int_control"] = {
        "passed": (m_int_lin - m_int_bil > 0.25) and (m_add_bil >= m_add_lin - 0.05),
        "int_gain": float(m_int_lin - m_int_bil),
        "add_diff": float(m_add_lin - m_add_bil),
    }

    # 7. Neural MIF & NL_ADD parameter registration check (K=20)
    dev = torch.device("cpu")
    m_mif = M7E.NeuralFusion("MIF", d=c.DIM, h=64, hf=128, lrtf_rank=16, lrtf_out=32, mif_out=16, device=dev)
    m_add = M7E.NeuralFusion("NL_ADD", d=c.DIM, h=64, hf=128, lrtf_rank=16, lrtf_out=32, mif_out=16, device=dev)
    # Verify multiclass head replacement matches K=20 cleanly
    m_mif.head = torch.nn.Linear(16, 20)
    m_add.head1 = torch.nn.Linear(64, 20)
    m_add.head2 = torch.nn.Linear(64, 20)
    tx1, tx2 = torch.randn(16, c.DIM), torch.randn(16, c.DIM)
    ty = torch.randint(0, 20, (16,))
    for mod in (m_mif, m_add):
        loss = torch.nn.functional.cross_entropy(mod(tx1, tx2), ty)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in mod.parameters() if p.requires_grad)
    checks["neural_param_registration_and_grad"] = {
        "passed": True,
        "mif_params_k20": sum(p.numel() for p in m_mif.parameters()),
        "nl_add_params_k20": sum(p.numel() for p in m_add.parameters()),
    }

    all_pass = all(v["passed"] for v in checks.values())
    receipt = {
        "schema_version": "paper_a_a2s8b_gate1_math_v1",
        "status": "A2S8B_GATE1_MATH_VERIFIED" if all_pass else "A2S8B_GATE1_MATH_FAILED",
        "all_checks_passed": all_pass,
        "date": "2026-12-25",
        "checks": checks,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S8B_GATE1_MATH_VERIFICATION_RECEIPT.json", receipt)
    print(json.dumps({"status": receipt["status"], "checks": {k: v["passed"] for k, v in checks.items()}, "elapsed_s": receipt["elapsed_s"]}, indent=2))
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

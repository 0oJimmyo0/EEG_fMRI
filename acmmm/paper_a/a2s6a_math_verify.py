"""A2-S6A Task 2: exact bilinear coefficient-deletion <-> product-marginal EMAP algebra.

Verifies the closed-form identity against the pinned official emap.py on small
exhaustive examples, including scalar and vector logits and arbitrary centering.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s6a_common as c


def load_official_emap():
    path = c.stage() / "refs/EMAP_EMNLP2020/emap.py"
    spec = importlib.util.spec_from_file_location("official_emap", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.emap, path


def emap_from_grid(logit_grid: np.ndarray) -> np.ndarray:
    """Independent matrix implementation of official EMAP on an (N,N,...) grid.

    Returns diagonal-projected rows: mean_j f(x_i,y_j) + mean_i f(x_i,y_j)
    - mean_{i,j} f(x_i,y_j).
    """
    return (
        logit_grid.mean(axis=1)
        + logit_grid.mean(axis=0)
        - logit_grid.mean(axis=(0, 1))
    )


def eval_bilinear(z1: np.ndarray, z2: np.ndarray, b: Any, a1: Any, a2: Any, W: Any) -> np.ndarray:
    z1 = np.asarray(z1, dtype=np.float64); z2 = np.asarray(z2, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64); a1 = np.asarray(a1, dtype=np.float64)
    a2 = np.asarray(a2, dtype=np.float64); W = np.asarray(W, dtype=np.float64)
    if W.ndim == 2:
        return b + z1 @ a1 + z2 @ a2 + np.einsum("ni,ij,nj->n", z1, W, z2)
    return b[None, :] + np.einsum("ni,ik->nk", z1, a1) + np.einsum("nj,jk->nk", z2, a2) + np.einsum("ni,ijk,nj->nk", z1, W, z2)


def formula_emap(z1: np.ndarray, z2: np.ndarray, b: Any, a1: Any, a2: Any, W: Any,
                 m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    z1 = np.asarray(z1, dtype=np.float64); z2 = np.asarray(z2, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64); a1 = np.asarray(a1, dtype=np.float64)
    a2 = np.asarray(a2, dtype=np.float64); W = np.asarray(W, dtype=np.float64)
    m1 = np.asarray(m1, dtype=np.float64); m2 = np.asarray(m2, dtype=np.float64)
    if W.ndim == 2:
        return (b + z1 @ a1 + z2 @ a2 + z1 @ W @ m2 + z2 @ W.T @ m1
                - float(m1 @ W @ m2))
    return (b[None, :] + np.einsum("ni,ik->nk", z1, a1) + np.einsum("nj,jk->nk", z2, a2)
            + np.einsum("ni,ijk,j->nk", z1, W, m2)
            + np.einsum("nj,ijk,i->nk", z2, W, m1)
            - np.einsum("i,ijk,j->k", m1, W, m2)[None, :])


def coefdel_centered(z1: np.ndarray, z2: np.ndarray, b: Any, a1: Any, a2: Any, W: Any,
                     c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """Coefficient deletion after re-centering inputs at arbitrary (c1,c2).

    Transform model to centered inputs x1=z1-c1, x2=z2-c2, then set W=0 while
    retaining the transformed additive coefficients/intercept.
    """
    z1 = np.asarray(z1, dtype=np.float64); z2 = np.asarray(z2, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64); a1 = np.asarray(a1, dtype=np.float64)
    a2 = np.asarray(a2, dtype=np.float64); W = np.asarray(W, dtype=np.float64)
    c1 = np.asarray(c1, dtype=np.float64); c2 = np.asarray(c2, dtype=np.float64)
    x1 = z1 - c1; x2 = z2 - c2
    if W.ndim == 2:
        bc = b + a1 @ c1 + a2 @ c2 + float(c1 @ W @ c2)
        a1c = a1 + W @ c2; a2c = a2 + W.T @ c1
        return bc + x1 @ a1c + x2 @ a2c
    bc = b + np.einsum("i,ik->k", c1, a1) + np.einsum("j,jk->k", c2, a2) + np.einsum("i,ijk,j->k", c1, W, c2)
    a1c = a1 + np.einsum("ijk,j->ik", W, c2)
    a2c = a2 + np.einsum("ijk,i->jk", W, c1)
    return bc[None, :] + np.einsum("ni,ik->nk", x1, a1c) + np.einsum("nj,jk->nk", x2, a2c)


def main() -> None:
    official_emap, emap_path = load_official_emap()
    checks: list[dict[str, Any]] = []
    def add(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    add("official_emap_hash_pinned", c.sha_file(emap_path) == "7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e",
        {"sha256": c.sha_file(emap_path)})

    # 1. Official implementation vs independent matrix EMAP on arbitrary logits.
    rng = np.random.default_rng(20261223)
    max_arb = 0.0
    for N in (3, 4, 5):
        for K in (1, 2, 3):
            L = rng.normal(size=(N, N) if K == 1 else (N, N, K))
            idx2 = {i: {j: (float(L[i, j]) if K == 1 else L[i, j].copy()) for j in range(N)} for i in range(N)}
            got = np.asarray(official_emap(idx2), dtype=np.float64)
            if K == 1:
                got = got.reshape(N)
            exp = emap_from_grid(L if K == 1 else L)
            max_arb = max(max_arb, float(np.max(np.abs(got - exp))))
    add("official_emap_matches_independent_matrix_formula_arbitrary_logits", max_arb <= 1e-12, {"max_abs_diff": max_arb})

    # 2. Exhaustive bilinear examples with arbitrary nonzero means and K=1,2,3.
    max_official = 0.0; max_centered = 0.0; max_difference_identity = 0.0; max_train_zero = 0.0
    n_examples = 0
    for d in (1, 2, 3):
        for N in (4, 5):
            for K in (1, 2, 3):
                for rep in range(3):
                    z1 = rng.normal(loc=0.7 * (rep - 1), scale=1.2, size=(N, d))
                    z2 = rng.normal(loc=-0.4 * (rep - 1), scale=0.9, size=(N, d))
                    if K == 1:
                        b = float(rng.normal()); a1 = rng.normal(size=d); a2 = rng.normal(size=d); W = rng.normal(size=(d, d))
                        f_scalar = lambda x1, x2: eval_bilinear(x1, x2, b, a1, a2, W)
                        L = np.asarray([[f_scalar(np.asarray([z1[i]]), np.asarray([z2[j]]))[0] for j in range(N)] for i in range(N)])
                    else:
                        b = rng.normal(size=K); a1 = rng.normal(size=(d, K)); a2 = rng.normal(size=(d, K)); W = rng.normal(size=(d, d, K))
                        L = np.empty((N, N, K))
                        for i in range(N):
                            for j in range(N):
                                L[i, j] = eval_bilinear(z1[i:i+1], z2[j:j+1], b, a1, a2, W)[0]
                    idx2 = {i: {j: (float(L[i, j]) if K == 1 else L[i, j].copy()) for j in range(N)} for i in range(N)}
                    got = np.asarray(official_emap(idx2), dtype=np.float64)
                    if K == 1:
                        got = got.reshape(N)
                    m1 = z1.mean(axis=0); m2 = z2.mean(axis=0)
                    pred = formula_emap(z1, z2, b, a1, a2, W, m1, m2)
                    max_official = max(max_official, float(np.max(np.abs(got - pred))))
                    # Coefficient deletion in coordinates centered at product-marginal means.
                    f_cent = coefdel_centered(z1, z2, b, a1, a2, W, m1, m2)
                    max_centered = max(max_centered, float(np.max(np.abs(f_cent - pred))))
                    # Exact difference between EMAP and uncentered coefficient deletion.
                    if K == 1:
                        f0 = b + z1 @ a1 + z2 @ a2
                        diff_pred = z1 @ W @ m2 + z2 @ W.T @ m1 - float(m1 @ W @ m2)
                    else:
                        f0 = b[None, :] + np.einsum("ni,ik->nk", z1, a1) + np.einsum("nj,jk->nk", z2, a2)
                        diff_pred = (np.einsum("ni,ijk,j->nk", z1, W, m2)
                                     + np.einsum("nj,ijk,i->nk", z2, W, m1)
                                     - np.einsum("i,ijk,j->k", m1, W, m2)[None, :])
                    max_difference_identity = max(max_difference_identity, float(np.max(np.abs((pred - f0) - diff_pred))))
                    # Training-reference product marginal at zero mean equals coefficient deletion.
                    z1c = z1 - m1; z2c = z2 - m2
                    m1z = z1c.mean(axis=0); m2z = z2c.mean(axis=0)
                    pred_zero = formula_emap(z1c, z2c, b, a1, a2, W, m1z, m2z)
                    f0_centered_train = coefdel_centered(z1c, z2c, b, a1, a2, W, np.zeros(d), np.zeros(d))
                    max_train_zero = max(max_train_zero, float(np.max(np.abs(pred_zero - f0_centered_train))))
                    n_examples += 1
    add("official_emap_matches_bilinear_closed_form_exhaustive", max_official <= 1e-11, {"examples": n_examples, "max_abs_diff": max_official})
    add("product_marginal_emap_equals_centered_coefficient_deletion", max_centered <= 1e-11, {"examples": n_examples, "max_abs_diff": max_centered})
    add("emap_minus_uncentered_coefficient_deletion_exact_linear_correction", max_difference_identity <= 1e-11, {"max_abs_diff": max_difference_identity})
    add("training_reference_zero_mean_equals_coefficient_deletion", max_train_zero <= 1e-12, {"max_abs_diff": max_train_zero})

    # 3. Verify arbitrary centering formula with non-zero, arbitrary centers.
    max_arbitrary_center = 0.0; n_center = 0
    for d in (2, 3):
        for K in (1, 2):
            for rep in range(4):
                N = 4
                z1 = rng.normal(size=(N, d)); z2 = rng.normal(size=(N, d))
                c1 = rng.normal(size=d) * 2.5; c2 = rng.normal(size=d) * -1.7
                if K == 1:
                    b = float(rng.normal()); a1 = rng.normal(size=d); a2 = rng.normal(size=d); W = rng.normal(size=(d, d))
                    # Reference points with empirical mean exactly c.
                    r1 = z1 - z1.mean(0) + c1; r2 = z2 - z2.mean(0) + c2
                    L = np.array([[eval_bilinear(r1[i:i+1], r2[j:j+1], b, a1, a2, W)[0] for j in range(N)] for i in range(N)])
                    idx2 = {i: {j: float(L[i, j]) for j in range(N)} for i in range(N)}
                    got = np.asarray(official_emap(idx2), dtype=np.float64).reshape(N)
                    pred = coefdel_centered(r1, r2, b, a1, a2, W, c1, c2)
                else:
                    b = rng.normal(size=K); a1 = rng.normal(size=(d, K)); a2 = rng.normal(size=(d, K)); W = rng.normal(size=(d, d, K))
                    r1 = z1 - z1.mean(0) + c1; r2 = z2 - z2.mean(0) + c2
                    L = np.array([[eval_bilinear(r1[i:i+1], r2[j:j+1], b, a1, a2, W)[0] for j in range(N)] for i in range(N)])
                    idx2 = {i: {j: L[i, j].copy() for j in range(N)} for i in range(N)}
                    got = np.asarray(official_emap(idx2), dtype=np.float64)
                    pred = coefdel_centered(r1, r2, b, a1, a2, W, c1, c2)
                max_arbitrary_center = max(max_arbitrary_center, float(np.max(np.abs(got - pred))))
                n_center += 1
    add("arbitrary_centering_coefficient_deletion_equals_product_marginal_emap", max_arbitrary_center <= 1e-11,
        {"examples": n_center, "max_abs_diff": max_arbitrary_center})

    # 4. Explicit known official paper example sanity check (from emap.py docstring/test).
    idx_example = {0: {0: -1.3, 1: 0.3, 2: -0.2}, 1: {0: 0.8, 1: 3.0, 2: 1.1}, 2: {0: 1.1, 1: -0.1, 2: 0.7}}
    got_example = np.asarray(official_emap(idx_example), dtype=np.float64).reshape(3)
    exp_example = np.asarray([[float(idx_example[i][j]) for j in range(3)] for i in range(3)], dtype=np.float64)
    exp_diag = exp_example.mean(axis=1) + exp_example.mean(axis=0) - exp_example.mean(axis=(0, 1))
    add("official_known_worked_example", float(np.max(np.abs(got_example - exp_diag))) <= 1e-12, {"output": got_example.tolist()})

    # 5. Algebraic non-identity example: nonzero mean and W mean correction nonzero.
    d = 2; N = 4
    z1 = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]]) + np.array([0.8, -0.35])
    z2 = np.array([[2., 1.], [1., 2.], [-2., -1.], [-1., -2.]]) + np.array([-0.55, 0.65])
    W = np.array([[1.0, 0.5], [-0.25, 2.0]])
    f_emap = formula_emap(z1, z2, 0.0, np.zeros(2), np.zeros(2), W, z1.mean(0), z2.mean(0))
    f_del = z1 @ np.zeros(2) + z2 @ np.zeros(2)
    add("nonzero_centering_difference_is_generally_nonzero", float(np.max(np.abs(f_emap - f_del))) > 1e-2,
        {"max_abs_diff": float(np.max(np.abs(f_emap - f_del)))})

    all_ok = all(x["passed"] for x in checks)
    receipt = {
        "schema_version": "paper_a_a2s6a_math_verification_receipt_v1",
        "status": "A2S6A_MATH_VERIFIED" if all_ok else "A2S6A_MATH_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "official_emap": {"repo": c.EMAP_REPO_URL, "commit": c.EMAP_COMMIT, "emap_py_sha256": c.sha_file(emap_path)},
        "checks_total": len(checks), "checks_passed": sum(1 for x in checks if x["passed"]),
        "all_checks_passed": all_ok, "checks": checks,
        "formulas": {
            "frozen_bilinear": "eta(z1,z2)=b+a1^T z1+a2^T z2+z1^T W z2",
            "product_marginal_emap": "eta_EMAP(z1,z2)=b+a1^T z1+a2^T z2+(W m2)^T z1+(W^T m1)^T z2-m1^T W m2",
            "centered_coefficient_deletion": "In coordinates x1=z1-c1, x2=z2-c2, eta_c=b_c+a1c^T x1+a2c^T x2+x1^T W x2; dropping W gives exactly eta_EMAP with reference means (c1,c2).",
            "uncentered_difference": "eta_EMAP(0,0?) - eta_coefdel = (W m2)^T z1+(W^T m1)^T z2-m1^T W m2 for zero uncentered additive base.",
            "zero_mean_identity": "When the reference marginal means are zero (training-centered PCA scores), product-marginal EMAP equals uncentered coefficient deletion exactly.",
            "scope": "These identities are exact for the frozen bilinear B/C/D additive-model family. They are restricted additive projections, not unrestricted functional ANOVA decompositions (Lengerich et al., AISTATS 2020, PMLR 108:2402-2412).",
        },
        "stop_boundary": "STOP after A2-S6A; no A2-S6B.",
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S6A_MATH_VERIFICATION_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks_passed": receipt["checks_passed"], "checks_total": receipt["checks_total"],
                      "failed": [x["check"] for x in checks if not x["passed"]], "receipt_sha256": c.sha_file(out)}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

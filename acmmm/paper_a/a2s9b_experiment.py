"""A2-S9B Gate 3: Controlled synthetic benchmark & independent identity verifier.

Compares across 9 frozen scenarios (50 paired reps each, independent train/val/eval):
  - L_EMAP    : conventional EMAP reliance R_eval(Pf) - R_eval(f)
  - U_ADD     : independently fitted additive utility R_eval(a0) - R_eval(f)
  - T_ORD_REG : S9A ordinary regularized offset fitting R_eval(a0) - R_eval(f + af)
  - T_RES_REG : proposed residualized regularized fitting h_f = f - Pf,
                R_eval(a0) - R_eval(h_f + ah)
  - T_ORACLE  : unregularized population/large-eval-reference T

Also independently verifies:
  1. S9A clarification: f=1.4X+XZ (L=+0.015492, U=-0.032747, V=+0.026221) and
     f=2.0X+XZ (L=+0.041003, U=-0.111746, V=-0.052777) share identical T.
  2. Exact shift invariance of T_RES_REG under L2 regularization lam > 0 vs
     violation of T_ORD_REG.
  3. Exact zero output of T_RES_REG on additive predictors (even with lam > 0!).
  4. Projection dependence under regularization when modalities are correlated
     (EMAP product-marginal P_prod vs joint L2 projection P_l2).
  5. Exact equivalence T_RES_REG == T_ORD_REG == T_S9A when lam == 0.

Zero private data access, zero GPU, zero installations.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

WORKTREE = __file__.rsplit("/", 3)[0]
RECEIPTS = __file__.rsplit("/", 1)[0] + "/receipts"
LAM_GRID = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def bce_vec(eta: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, eta) - y * eta


def bce_mean(eta: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(bce_vec(eta, y)))


def fit_offset_reg(Phi: np.ndarray, y: np.ndarray, offset: np.ndarray, lam: float) -> np.ndarray:
    """Fit theta = argmin mean BCE(offset + Phi theta, y) + 0.5*lam*||theta[1:]||^2."""
    n, d = Phi.shape
    inv_n = 1.0 / float(n)
    pen_w = np.ones(d, dtype=np.float64)
    pen_w[0] = 0.0  # unpenalized intercept

    def fg(th: np.ndarray):
        eta = offset + Phi @ th
        q = expit(eta)
        loss = float(np.mean(np.logaddexp(0.0, eta) - y * eta)) + 0.5 * lam * float(np.sum(pen_w * th * th))
        grad = (Phi.T @ (q - y)) * inv_n + lam * (pen_w * th)
        return loss, grad

    res = minimize(fg, np.zeros(d), jac=True, method="L-BFGS-B", options={"ftol": 0.0, "gtol": 1e-11, "maxiter": 400})
    return res.x.copy()


def select_lam(Phi_tr, y_tr, off_tr, Phi_va, y_va, off_va) -> tuple[float, np.ndarray]:
    best_v = float("inf")
    best_lam = 0.0
    best_th = np.zeros(Phi_tr.shape[1])
    for lam in LAM_GRID:
        th = fit_offset_reg(Phi_tr, y_tr, off_tr, lam)
        v = bce_mean(off_va + Phi_va @ th, y_va)
        if v < best_v - 1e-12:
            best_v, best_lam, best_th = v, float(lam), th
    return best_lam, best_th


def proj_l2_linear(f: np.ndarray, Phi: np.ndarray) -> np.ndarray:
    """Joint L2 projection of f onto column space of Phi (idempotent, linear!)."""
    coef, *_ = np.linalg.lstsq(Phi, f, rcond=None)
    return Phi @ coef


def make_basis(X: np.ndarray, Z: np.ndarray, *, nonlinear_add: bool = False) -> np.ndarray:
    if nonlinear_add:
        return np.column_stack([np.ones(X.size), X, Z, X ** 2 - 1.0, Z ** 2 - 1.0])
    return np.column_stack([np.ones(X.size), X, Z])


def sample_scenario(name: str, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (X, Z, y, p, f, Pf_true_marginal)."""
    if name == "S8_correlated_modalities_rho0p8":
        cov = np.array([[1.0, 0.8], [0.8, 1.0]])
        xz = rng.multivariate_normal([0.0, 0.0], cov, size=n)
        X, Z = xz[:, 0], xz[:, 1]
    elif name == "S9_limited_support_missing_corner":
        # Missing corner (-1, -1)
        pts = np.array([[-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
        idx = rng.integers(0, 3, size=n)
        X, Z = pts[idx, 0], pts[idx, 1]
    else:
        X = rng.normal(0.0, 1.0, size=n)
        Z = rng.normal(0.0, 1.0, size=n)

    if name == "S1_linear_additive_truth_and_pred":
        eta_p = 0.8 * X - 0.6 * Z
        f = 0.9 * X - 0.5 * Z
        Pf = f.copy()
    elif name == "S2_nonlinear_additive_misspec_space":
        # Purely additive nonlinear truth & predictor (no interaction!), audited with LINEAR A
        eta_p = 0.5 * X + 0.7 * (X ** 2 - 1.0) - 0.4 * Z
        f = 0.5 * X + 0.8 * (X ** 2 - 1.0) - 0.4 * Z
        Pf = f.copy()
    elif name == "S3_useful_int_obscured_by_add_error":
        eta_p = 0.6 * X + 0.6 * Z + 0.7 * X * Z
        f = 2.0 * X - 0.3 * Z + 0.7 * X * Z  # badly wrong additive part, useful interaction!
        Pf = 2.0 * X - 0.3 * Z
    elif name == "S4_spurious_interaction":
        eta_p = 0.7 * X - 0.5 * Z
        f = 0.7 * X - 0.5 * Z + 0.8 * X * Z  # spurious interaction
        Pf = 0.7 * X - 0.5 * Z
    elif name == "S5_reversed_interaction":
        eta_p = 0.5 * X + 0.5 * Z + 0.7 * X * Z
        f = 0.5 * X + 0.5 * Z - 0.7 * X * Z  # reversed interaction!
        Pf = 0.5 * X + 0.5 * Z
    elif name == "S6_overscaled_interaction":
        eta_p = 0.4 * X + 0.4 * Z + 0.5 * X * Z
        f = 0.4 * X + 0.4 * Z + 2.5 * X * Z  # way overscaled interaction!
        Pf = 0.4 * X + 0.4 * Z
    elif name == "S7_additive_perturbation_invariance":
        eta_p = 0.5 * X + 0.5 * Z + 0.6 * X * Z
        f = 3.5 * X - 2.5 * Z + 0.6 * X * Z  # huge additive perturbation preserving interaction
        Pf = 3.5 * X - 2.5 * Z
    elif name == "S8_correlated_modalities_rho0p8":
        eta_p = 0.5 * X + 0.5 * Z + 0.6 * X * Z
        f = 1.6 * X - 0.4 * Z + 0.6 * X * Z
        Pf = 1.6 * X - 0.4 * Z
    elif name == "S9_limited_support_missing_corner":
        eta_p = 0.5 * X + 0.5 * Z + 0.8 * X * Z
        f = 1.5 * X + 0.2 * Z + 0.8 * X * Z
        Pf = 1.5 * X + 0.2 * Z
    else:
        raise ValueError(name)

    p = expit(eta_p)
    y = rng.binomial(1, p).astype(np.float64)
    return X, Z, y, p, f, Pf


def verify_identities() -> dict[str, Any]:
    # 1. S9A clarification: both f=1.4X+XZ and f=2.0X+XZ
    XZ = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    X, Z = XZ[:, 0], XZ[:, 1]
    Phi = np.column_stack([np.ones(4), X, Z])
    A = math.log(0.67 / 0.33) * X
    p0 = 0.5 + 0.17 * X + 0.0 * Z + 0.095 * X * Z
    p2 = 0.5 + 0.17 * X + 0.23 * Z + 0.095 * X * Z
    R_p = lambda e, p: float(np.mean(np.logaddexp(0.0, e) - p * e))
    def inf_r(off, p):
        th = fit_offset_reg(Phi, p, off, 0.0)
        return R_p(off + Phi @ th, p)

    clar = {}
    for label, c1 in (("f_1p4", 1.4), ("f_2p0", 2.0)):
        f = c1 * X + X * Z; Pf = c1 * X
        clar[label] = {
            "L": R_p(Pf, p0) - R_p(f, p0),
            "U": R_p(A, p0) - R_p(f, p0),
            "V": R_p(np.zeros(4), p0) - R_p(f, p0),
            "T_a0": inf_r(np.zeros(4), p0) - inf_r(f, p0),
            "T_a023": inf_r(np.zeros(4), p2) - inf_r(f, p2),
        }

    # 2. Regularized shift invariance: T_RES_REG invariant vs T_ORD_REG violated
    f = 2.0 * X + X * Z
    a0_shift = 1.5 - 2.3 * X + 1.1 * Z
    lam = 0.5
    th0 = fit_offset_reg(Phi, p2, np.zeros(4), lam)
    # Ordinary regularized
    th_ord_1 = fit_offset_reg(Phi, p2, f, lam)
    th_ord_2 = fit_offset_reg(Phi, p2, f + a0_shift, lam)
    t_ord_1 = R_p(Phi @ th0, p2) - R_p(f + Phi @ th_ord_1, p2)
    t_ord_2 = R_p(Phi @ th0, p2) - R_p(f + a0_shift + Phi @ th_ord_2, p2)
    # Residualized regularized using linear idempotent L2 projection P_l2
    h1 = f - proj_l2_linear(f, Phi)
    h2 = (f + a0_shift) - proj_l2_linear(f + a0_shift, Phi)
    th_res_1 = fit_offset_reg(Phi, p2, h1, lam)
    th_res_2 = fit_offset_reg(Phi, p2, h2, lam)
    t_res_1 = R_p(Phi @ th0, p2) - R_p(h1 + Phi @ th_res_1, p2)
    t_res_2 = R_p(Phi @ th0, p2) - R_p(h2 + Phi @ th_res_2, p2)

    # 3. Exact zero on additive predictor even with lam = 0.5
    f_add = 1.7 - 0.9 * X + 2.2 * Z
    h_add = f_add - proj_l2_linear(f_add, Phi)
    th_add = fit_offset_reg(Phi, p2, h_add, lam)
    t_res_add = R_p(Phi @ th0, p2) - R_p(h_add + Phi @ th_add, p2)
    th_ord_add = fit_offset_reg(Phi, p2, f_add, lam)
    t_ord_add = R_p(Phi @ th0, p2) - R_p(f_add + Phi @ th_ord_add, p2)

    # 4. Unregularized equivalence (lam == 0)
    t_ord_0 = inf_r(np.zeros(4), p2) - inf_r(f, p2)
    t_res_0 = inf_r(np.zeros(4), p2) - inf_r(h1, p2)

    # 5. Projection dependence under correlation (rho=0.8) with lam=0.5
    rng_c = np.random.default_rng(991)
    xz = rng_c.multivariate_normal([0.0, 0.0], [[1.0, 0.8], [0.8, 1.0]], size=5000)
    Xc, Zc = xz[:, 0], xz[:, 1]
    Phic = np.column_stack([np.ones(Xc.size), Xc, Zc])
    fc = 1.5 * Xc + 0.8 * Xc * Zc
    pc = expit(0.5 * Xc + 0.5 * Zc + 0.6 * Xc * Zc)
    # Projection 1: joint L2 projection
    hc_l2 = fc - proj_l2_linear(fc, Phic)
    # Projection 2: product-marginal (ignores correlation, drops XZ term leaving 1.5*X)
    hc_prod = fc - 1.5 * Xc
    th0_c = fit_offset_reg(Phic, pc, np.zeros(Xc.size), 0.5)
    t_l2 = bce_mean(Phic @ th0_c, pc) - bce_mean(hc_l2 + Phic @ fit_offset_reg(Phic, pc, hc_l2, 0.5), pc)
    t_prod = bce_mean(Phic @ th0_c, pc) - bce_mean(hc_prod + Phic @ fit_offset_reg(Phic, pc, hc_prod, 0.5), pc)

    checks = {
        "s9a_clarification_f1p4_matches_prompt": bool(
            abs(clar["f_1p4"]["L"] - 0.015492) < 1e-5
            and abs(clar["f_1p4"]["U"] - (-0.032747)) < 1e-5
            and abs(clar["f_1p4"]["V"] - 0.026221) < 1e-5
        ),
        "s9a_clarification_T_identical": bool(
            abs(clar["f_1p4"]["T_a0"] - clar["f_2p0"]["T_a0"]) < 1e-12
            and abs(clar["f_1p4"]["T_a023"] - clar["f_2p0"]["T_a023"]) < 1e-12
        ),
        "res_reg_shift_invariant_under_lam": bool(abs(t_res_1 - t_res_2) <= 1e-11),
        "ord_reg_violates_shift_invariance": bool(abs(t_ord_1 - t_ord_2) > 1e-2),
        "res_reg_exact_zero_on_additive_with_lam": bool(abs(t_res_add) <= 1e-12 and abs(t_ord_add) > 1e-2),
        "unreg_res_equals_ord_equals_s9a": bool(abs(t_res_0 - t_ord_0) <= 1e-12),
        "projection_dependence_under_corr_lam": bool(abs(t_l2 - t_prod) > 1e-3),
    }
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "clarification": clar,
        "invariance": {
            "t_ord_shift_err": abs(t_ord_1 - t_ord_2),
            "t_res_shift_err": abs(t_res_1 - t_res_2),
            "t_ord_on_additive_lam0p5": t_ord_add,
            "t_res_on_additive_lam0p5": t_res_add,
            "unreg_res_minus_ord": abs(t_res_0 - t_ord_0),
            "proj_dep_l2_minus_prod_lam0p5": abs(t_l2 - t_prod),
        },
    }


def main() -> None:
    t0 = time.time()
    id_res = verify_identities()

    scenarios = (
        "S1_linear_additive_truth_and_pred",
        "S2_nonlinear_additive_misspec_space",
        "S3_useful_int_obscured_by_add_error",
        "S4_spurious_interaction",
        "S5_reversed_interaction",
        "S6_overscaled_interaction",
        "S7_additive_perturbation_invariance",
        "S8_correlated_modalities_rho0p8",
        "S9_limited_support_missing_corner",
    )
    n_reps = 50
    n_tr, n_va, n_ev = 250, 250, 1000
    summary: dict[str, Any] = {}

    for si, sc in enumerate(scenarios):
        rng = np.random.default_rng(20260925 + si * 1000)
        rows = {k: [] for k in ("L_EMAP", "U_ADD", "T_ORD_REG", "T_RES_REG", "T_ORACLE")}
        for _ in range(n_reps):
            Xt, Zt, yt, _, ft, Pft = sample_scenario(sc, n_tr, rng)
            Xv, Zv, yv, _, fv, Pfv = sample_scenario(sc, n_va, rng)
            Xe, Ze, ye, pe, fe, Pfe = sample_scenario(sc, n_ev, rng)

            Phi_t = make_basis(Xt, Zt)
            Phi_v = make_basis(Xv, Zv)
            Phi_e = make_basis(Xe, Ze)

            # Fit linear projection P_l2 on train only (zero eval leakage!)
            coef_p, *_ = np.linalg.lstsq(Phi_t, ft, rcond=None)
            ht = ft - Phi_t @ coef_p
            hv = fv - Phi_v @ coef_p
            he = fe - Phi_e @ coef_p

            # Matched tuning budget across all 3 fits
            _, th0 = select_lam(Phi_t, yt, np.zeros(n_tr), Phi_v, yv, np.zeros(n_va))
            _, th_ord = select_lam(Phi_t, yt, ft, Phi_v, yv, fv)
            _, th_res = select_lam(Phi_t, yt, ht, Phi_v, yv, hv)

            r_a0 = bce_mean(Phi_e @ th0, ye)
            r_f = bce_mean(fe, ye)
            r_pf = bce_mean(Pfe, ye)
            r_ord = bce_mean(fe + Phi_e @ th_ord, ye)
            r_res = bce_mean(he + Phi_e @ th_res, ye)

            # Oracle reference on exact eval p (unregularized)
            th0_or = fit_offset_reg(Phi_e, pe, np.zeros(n_ev), 0.0)
            thf_or = fit_offset_reg(Phi_e, pe, fe, 0.0)
            t_or = bce_mean(Phi_e @ th0_or, pe) - bce_mean(fe + Phi_e @ thf_or, pe)

            rows["L_EMAP"].append(r_pf - r_f)
            rows["U_ADD"].append(r_a0 - r_f)
            rows["T_ORD_REG"].append(r_a0 - r_ord)
            rows["T_RES_REG"].append(r_a0 - r_res)
            rows["T_ORACLE"].append(t_or)

        or_arr = np.array(rows["T_ORACLE"])
        t_true = float(np.mean(or_arr))
        sc_out: dict[str, Any] = {"T_ORACLE_mean": t_true}
        for m in ("L_EMAP", "U_ADD", "T_ORD_REG", "T_RES_REG"):
            arr = np.array(rows[m])
            bias = float(np.mean(arr - or_arr))
            rmse = float(np.sqrt(np.mean((arr - or_arr) ** 2)))
            sign_ok = float(np.mean(np.sign(arr) == np.sign(or_arr))) if abs(t_true) > 1e-4 else None
            sc_out[m] = {
                "mean": float(np.mean(arr)),
                "sd": float(np.std(arr, ddof=1)),
                "bias_vs_oracle": bias,
                "rmse_vs_oracle": rmse,
                "sign_recovery": sign_ok,
                "pos_rate": float(np.mean(arr > 0.0)),
            }
        summary[sc] = sc_out
        print(
            f"[{sc}] ORACLE={t_true:+.4f} | L={sc_out['L_EMAP']['mean']:+.4f} "
            f"U={sc_out['U_ADD']['mean']:+.4f} "
            f"T_ORD={sc_out['T_ORD_REG']['mean']:+.4f} "
            f"T_RES={sc_out['T_RES_REG']['mean']:+.4f}",
            flush=True,
        )

    receipt = {
        "schema_version": "paper_a_a2s9b_results_v1",
        "status": "A2S9B_VERIFIED" if id_res["all_passed"] else "A2S9B_FAILED",
        "date": "2026-12-25",
        "n_reps": n_reps,
        "n_train": n_tr,
        "n_val": n_va,
        "n_eval": n_ev,
        "identities": id_res,
        "scenarios": summary,
        "elapsed_s": float(time.time() - t0),
    }
    import os
    os.makedirs(RECEIPTS, exist_ok=True)
    with open(f"{RECEIPTS}/A2S9B_SYNTHETIC_RESULTS_RECEIPT.json", "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps({"status": receipt["status"], "all_id_passed": id_res["all_passed"], "elapsed_s": receipt["elapsed_s"]}, indent=2))
    if not id_res["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

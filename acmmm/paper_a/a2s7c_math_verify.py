"""A2-S7C Task 1 mathematical verification (standard risk algebra application).

Checks:
  1. Oracle additive bound L_P >= U_oracle whenever Pf lies in additive class.
  2. Finite-sample caveat: fitted ADD_hat can yield U_hat > L_P; but L_P still
     bounds the empirical sample-oracle additive risk difference.
  3. KL risk-difference decomposition identity per observation and per group.
  4. Unbiased one-hot group-level estimator of the alignment term (Monte Carlo).
  5. EMAP product-marginal output is additive (zero mixed differences), and
     weighted-unique EMAP equals official EMAP code on a complete unique grid.
"""

from __future__ import annotations

import importlib.util
import json
import math
import time
from typing import Any

import numpy as np
from scipy.special import log_softmax, logsumexp, softmax
from scipy.optimize import minimize

from acmmm.paper_a import a2s7c_common as c


def ce_matrix_expected(logits: np.ndarray, q: np.ndarray, weights: np.ndarray) -> float:
    # logits (M,M,K), q (M,M,K), weights (M,M)
    lse = logsumexp(logits, axis=2, keepdims=True)
    logp = logits - lse
    return float(np.sum(weights * (-np.sum(q * logp, axis=2))))


def fit_additive_table(q: np.ndarray, weights: np.ndarray, starts: int = 2) -> tuple[np.ndarray, float]:
    M, _, K = q.shape
    wsum = weights / weights.sum()
    def unpack(theta):
        a1 = np.zeros((M, K)); a2 = theta[: M * K].reshape(M, K)
        # gauge: first modality table parameterized relative to row 0
        a1[1:] = theta[M * K:].reshape(M - 1, K)
        return a1, a2
    def fun(theta):
        a1, a2 = unpack(theta)
        L = a1[:, None, :] + a2[None, :, :]
        lse = logsumexp(L, axis=2, keepdims=True)
        logp = L - lse
        val = float(np.sum(wsum * (-np.sum(q * logp, axis=2))))
        p = np.exp(logp)
        gL = wsum[:, :, None] * (p - q)
        g2 = gL.sum(axis=0)
        g1 = gL.sum(axis=1)
        return val, np.concatenate([g2.ravel(), g1[1:].ravel()])
    best = (None, float("inf"))
    rng = np.random.default_rng(0)
    for s in range(starts):
        x0 = rng.normal(0, 0.3, size=M * K + (M - 1) * K)
        r = minimize(fun, x0, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-14, "gtol": 1e-9})
        if r.fun < best[1]:
            a1, a2 = unpack(r.x)
            best = (a1[:, None, :] + a2[None, :, :], float(r.fun))
    return best


def check_oracle_and_finite_sample() -> dict[str, Any]:
    rng = np.random.default_rng(20261223)
    K = 3; M = 4
    max_viol_oracle = 0.0; n_oracle_checks = 0
    max_sample_oracle_viol = 0.0
    violation_draws = 0; n_draws = 60
    details = []
    for prob in range(12):
        # true joint distribution p_ij and conditional q_ij over K labels
        p = rng.dirichlet(np.ones(M * M)).reshape(M, M)
        p = p / p.sum()
        q_logits = rng.normal(0, 1.1, size=(M, M, K))
        q = softmax(q_logits, axis=2)
        f = rng.normal(0, 1.2, size=(M, M, K))
        # product marginals
        p1 = p.sum(axis=1); p2 = p.sum(axis=0)
        t1 = np.einsum("ij k,j->ik", f, p2)
        t2 = np.einsum("ij k,i->jk", f, p1)
        const = np.einsum("ij,ij k->k", p, f)
        emap = t1[:, None, :] + t2[None, :, :] - const[None, None, :]
        A_opt, R_A = fit_additive_table(q, p)
        R_f = ce_matrix_expected(f, q, p)
        for name, proj in (("EMAP_D1", emap),):
            R_P = ce_matrix_expected(proj, q, p)
            L = R_P - R_f; U_or = R_A - R_f
            max_viol_oracle = max(max_viol_oracle, U_or - L)
            n_oracle_checks += 1
        # D3 linear additive projection of f on training samples repeated per draw
        lin_basis = np.column_stack([np.ones(M * M), np.repeat(np.arange(M), M), np.tile(np.arange(M), M)])
        feat_onehot = np.eye(M * M)
        for d_i in range(n_draws // 12):
            n_tr = 24; n_ev = 48
            cells_all = np.arange(M * M)
            w_flat = p.ravel()
            tr_cells = rng.choice(cells_all, size=n_tr, p=w_flat)
            ev_cells = rng.choice(cells_all, size=n_ev, p=w_flat)
            y_all = np.array([rng.choice(K, p=q[c // M, c % M]) for c in range(M * M)])
            y_tr = np.array([rng.choice(K, p=q[c // M, c % M]) for c in tr_cells])
            y_ev = np.array([y_all[c] for c in ev_cells])
            f_tr = f[tr_cells // M, tr_cells % M]; f_ev = f[ev_cells // M, ev_cells % M]
            # D3 fit on training sample to teacher logits, applied to eval sample via one-hot additive design
            Atr = np.column_stack([np.eye(M * M)[tr_cells], ]);
            # use feature coordinates (modality index as scalar) as D3 in scripts uses z1,z2; here one-hot additive table class is larger.
            Xtr = feat_onehot[tr_cells]; Xev = feat_onehot[ev_cells]
            # fit arbitrary additive table to f logits on training (Nadaraya-like via lstsq on additive table columns)
            cols = []
            for m in range(M):
                col = np.zeros(M * M); col[np.arange(m, M * M, M)] = 1.0; cols.append(col)
            for m in range(M):
                col = np.zeros(M * M); col[np.arange(m * M, (m + 1) * M)] = 1.0; cols.append(col)
            B_all = np.column_stack(cols)
            coef, *_ = np.linalg.lstsq(B_all[tr_cells], f_tr, rcond=None)
            Pf_ev = B_all[ev_cells] @ coef
            # empirical NLLs
            def ce(logits, y):
                return float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(y.size), y]))
            L_emp = ce(Pf_ev, y_ev) - ce(f_ev, y_ev)
            # empirical fitted additive comparator (minimize CE on training sample, evaluate eval)
            def fit_logistic_additive(cells_tr, y_tr, K2):
                # linear additive in one-hot table columns (with intercept columns)
                Mcols = B_all.shape[1]
                def fun(theta):
                    W = theta.reshape(Mcols, K2)
                    Lg = B_all[cells_tr] @ W
                    ls = logsumexp(Lg, axis=1, keepdims=True)
                    lp = Lg - ls
                    val = float(np.mean(-lp[np.arange(y_tr.size), y_tr])) + 1e-8 * np.sum(W[1:] ** 2)
                    P = np.exp(lp); P[np.arange(y_tr.size), y_tr] -= 1.0
                    grad = (B_all[cells_tr].T @ (P / y_tr.size)).reshape(-1)
                    grad = grad + 2e-8 * np.concatenate([np.zeros(K2), W[1:].ravel()])
                    return val, grad
                x0 = rng.normal(0, 0.2, size=Mcols * K2)
                r = minimize(fun, x0, jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-12})
                return r.x.reshape(Mcols, K2)
            W_hat = fit_logistic_additive(tr_cells, y_tr, K)
            ADD_ev = B_all[ev_cells] @ W_hat
            U_hat = ce(ADD_ev, y_ev) - ce(f_ev, y_ev)
            # empirical sample oracle additive over the same additive table class on eval sample
            W_or = fit_logistic_additive(ev_cells, y_ev, K)
            U_or_sample = ce(B_all[ev_cells] @ W_or, y_ev) - ce(f_ev, y_ev)
            max_sample_oracle_viol = max(max_sample_oracle_viol, U_or_sample - L_emp)
            if L_emp < U_hat - 1e-12:
                violation_draws += 1
            if len(details) < 8:
                details.append({"prob": prob, "draw": d_i, "L_emp": L_emp, "U_hat": U_hat,
                                "U_oracle_sample": U_or_sample,
                                "L_below_U_hat": bool(L_emp < U_hat)})
    return {
        "max_oracle_inequality_violation": float(max_viol_oracle),
        "n_oracle_projection_checks": int(n_oracle_checks),
        "oracle_inequality_holds": bool(max_viol_oracle <= 1e-8),
        "finite_sample_draws": int(n_draws),
        "fitted_add_reversal_draws_L_below_Uhat": int(violation_draws),
        "finite_sample_L_below_Uhat_detected": bool(violation_draws > 0),
        "max_sample_oracle_bound_violation": float(max_sample_oracle_viol),
        "sample_oracle_bound_holds": bool(max_sample_oracle_viol <= 1e-7),
        "examples": details,
    }


def check_kl_identity_and_estimator() -> dict[str, Any]:
    rng = np.random.default_rng(4242)
    max_resid = 0.0; min_kl = float("inf"); n_checks = 0
    for K in (2, 6, 10):
        for _ in range(12):
            n = 37
            f = rng.normal(0, 1.5, size=(n, K)); g = rng.normal(0, 1.5, size=(n, K))
            y = rng.integers(0, K, size=n)
            logpf = log_softmax(f, axis=1); logpg = log_softmax(g, axis=1)
            pf = np.exp(logpf)
            kl = np.sum(pf * (logpf - logpg), axis=1)
            onehot = np.eye(K)[y]
            align = np.sum((pf - onehot) * (g - f), axis=1)
            diff = (logsumexp(g, axis=1) - g[np.arange(n), y]) - (logsumexp(f, axis=1) - f[np.arange(n), y])
            max_resid = max(max_resid, float(np.max(np.abs(diff - (kl + align)))))
            min_kl = min(min_kl, float(np.min(kl)))
            n_checks += 1
    # group-level identity with unequal group sizes and group-balanced weighting
    n = 53; K = 4
    f = rng.normal(0, 1.0, size=(n, K)); g = rng.normal(0, 1.0, size=(n, K))
    y = rng.integers(0, K, size=n)
    groups = rng.integers(0, 6, size=n)
    uniq = np.unique(groups)
    group_L = []; group_KL = []; group_AL = []
    for u in uniq:
        m = groups == u
        logpf = log_softmax(f[m], axis=1); logpg = log_softmax(g[m], axis=1)
        pf = np.exp(logpf); onehot = np.eye(K)[y[m]]
        kl = np.sum(pf * (logpf - logpg), axis=1)
        al = np.sum((pf - onehot) * (g[m] - f[m]), axis=1)
        diff = (logsumexp(g[m], axis=1) - g[m][np.arange(m.sum()), y[m]]) - \
               (logsumexp(f[m], axis=1) - f[m][np.arange(m.sum()), y[m]])
        group_L.append(float(np.mean(diff))); group_KL.append(float(np.mean(kl)))
        group_AL.append(float(np.mean(al)))
    group_resid = max(abs((l - (k + a))) for l, k, a in zip(group_L, group_KL, group_AL))
    # Monte Carlo unbiased group-level one-hot estimator of alignment
    K = 4; n = 20; groups = np.repeat(np.arange(4), 5)
    f = rng.normal(0, 1.0, size=(n, K)); g = rng.normal(0, 1.0, size=(n, K))
    p_true = softmax(rng.normal(0, 1.0, size=(n, K)), axis=1)
    pf = softmax(f, axis=1)
    gmf = g - f
    truth_rows = np.sum((pf - p_true) * gmf, axis=1)
    truth_group = np.array([np.mean(truth_rows[groups == u]) for u in range(4)])
    reps = 4000
    acc = np.zeros((reps, 4))
    for r in range(reps):
        ys = np.array([rng.choice(K, p=p_true[i]) for i in range(n)])
        onehot = np.eye(K)[ys]
        val = np.sum((pf - onehot) * gmf, axis=1)
        for u in range(4):
            acc[r, u] = np.mean(val[groups == u])
    means = acc.mean(axis=0); ses = acc.std(axis=0, ddof=1) / math.sqrt(reps)
    max_z = float(np.max(np.abs(means - truth_group) / np.maximum(ses, 1e-15)))
    # Opposing-sign component example: KL>0 and alignment negative enough that risk diff <0
    K = 3
    f = np.array([[2.0, 0.0, -2.0]])
    y = np.array([2])
    # choose g moving mass away from teacher's preferred class 0 toward label 2 and adding spread
    g = np.array([[0.0, 0.0, 2.0]])
    logpf = log_softmax(f, axis=1); logpg = log_softmax(g, axis=1); pfx = np.exp(logpf)
    kl = float(np.sum(pfx * (logpf - logpg)))
    al = float(np.sum((pfx - np.eye(K)[y]) * (g - f)))
    rd = float((logsumexp(g, axis=1)[0] - g[0, y[0]]) - (logsumexp(f, axis=1)[0] - f[0, y[0]]))
    return {
        "max_per_observation_identity_residual": float(max_resid),
        "min_kl_value": float(min_kl),
        "n_random_identity_checks": int(n_checks),
        "group_identity_max_residual": float(group_resid),
        "onehot_estimator_max_abs_z": max_z,
        "onehot_estimator_monte_carlo_reps": int(reps),
        "onehot_estimator_unbiased": bool(max_z < 4.5),
        "opposing_components_example": {"kl": kl, "alignment": al, "risk_difference": rd,
                                        "identity_residual": float(rd - (kl + al))},
        "components_separated_kl_nonnegative": bool(min_kl >= -1e-12 and max_resid < 1e-10 and
                                                     group_resid < 1e-10 and max_z < 4.5),
    }


def check_emap_additivity_and_parity() -> dict[str, Any]:
    rng = np.random.default_rng(7)
    K = 3; M1 = 5; M2 = 6
    f = rng.normal(0, 1.3, size=(M1, M2, K))
    p1 = rng.dirichlet(np.ones(M1)); p2 = rng.dirichlet(np.ones(M2))
    t1 = np.einsum("ijk,j->ik", f, p2)
    t2 = np.einsum("ijk,i->jk", f, p1)
    const = np.einsum("ij,ijk->k", np.outer(p1, p2), f)
    emap = t1[:, None, :] + t2[None, :, :] - const[None, None, :]
    # mixed second differences over grid indices
    mixed = emap[1:, 1:] - emap[:-1, 1:] - emap[1:, :-1] + emap[:-1, :-1]
    max_mixed = float(np.max(np.abs(mixed)))
    # Official EMAP parity on complete unique grid (equal weights => rows/cols all indices)
    emap_path = c.SOURCE_A2S6B_REFS / "EMAP_EMNLP2020/emap.py"
    sha = c.sha_file(emap_path)
    spec = importlib.util.spec_from_file_location("official_emap_a2s7c", str(emap_path))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    n = 6
    logits_np = rng.normal(0, 1.0, size=(n, n, K))
    idx2 = {i: {j: logits_np[i, j] for j in range(n)} for i in range(n)}
    official = mod.emap(idx2)  # (n,K)
    # weighted unique formula with uniform weights over observed row pairs (i,i)
    rows_z1 = logits_np[np.arange(n), np.arange(n)]
    del rows_z1
    # compute EMAP terms directly from full grid table
    grid = {i: {j: logits_np[i, j] for j in range(n)} for i in range(n)}
    t1g = np.array([np.mean([grid[i][j] for j in range(n)], axis=0) for i in range(n)])
    t2g = np.array([np.mean([grid[i][j] for i in range(n)], axis=0) for j in range(n)])
    allv = np.vstack([grid[i][j] for i in range(n) for j in range(n)])
    constg = allv.mean(axis=0)
    ours = t1g + t2g - constg[None, :]
    ours = ours - ours.mean(axis=1, keepdims=True)
    official_c = official - official.mean(axis=1, keepdims=True)
    parity = float(np.max(np.abs(ours - official_c)))
    return {"emap_grid_zero_mixed_difference_max_abs": max_mixed,
            "emap_is_additive": bool(max_mixed < 1e-10),
            "official_emap_file_sha256": sha,
            "official_emap_sha_matches_pin": bool(sha == c.EMAP_PY_SHA),
            "official_emap_parity_max_abs": parity,
            "official_emap_parity_ok": bool(parity < 1e-12)}


def main() -> None:
    t0 = time.time()
    oracle = check_oracle_and_finite_sample()
    kl = check_kl_identity_and_estimator()
    emap = check_emap_additivity_and_parity()
    checks = {
        "oracle_additive_bound_verified": oracle["oracle_inequality_holds"],
        "finite_sample_caveat_detected": oracle["finite_sample_L_below_Uhat_detected"],
        "finite_sample_sample_oracle_bound_verified": oracle["sample_oracle_bound_holds"],
        "kl_decomposition_identity_verified": kl["components_separated_kl_nonnegative"],
        "kl_nonnegative_and_identity_residual": kl["min_kl_value"] >= -1e-12 and
            kl["max_per_observation_identity_residual"] < 1e-10,
        "group_identity_verified": kl["group_identity_max_residual"] < 1e-10,
        "onehot_group_estimator_unbiased": kl["onehot_estimator_unbiased"],
        "emap_additive_projection_in_class": emap["emap_is_additive"],
        "official_emap_source_hash_verified": emap["official_emap_sha_matches_pin"],
        "official_emap_parity_verified": emap["official_emap_parity_ok"],
    }
    ok = all(checks.values())
    receipt = {
        "schema_version": "paper_a_a2s7c_math_verification_receipt_v1",
        "status": "A2S7C_MATH_VERIFIED" if ok else "A2S7C_MATH_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "all_checks_passed": bool(ok), "checks": checks,
        "details": {"oracle": oracle, "kl": kl, "emap": emap},
        "theorem_statement": {
            "oracle_bound": "If Pf lies in the additive comparator class C and A*=argmin_{a in C} R(a), then L_P=R(Pf)-R(f) >= R(A*)-R(f)=U_oracle; finite-sample fitted ADD_hat need not satisfy L_P>=U_hat.",
            "kl_decomposition": "R(g)-R(f)=E[KL(p_f||p_g)]+E[(p_f-q)^T(g-f)]; group sample average with one-hot held-out labels is unbiased for the alignment term; KL distortion is nonnegative and label-free.",
            "novelty_scope": "Standard oracle risk inequality and softmax KL decomposition applied to A2-S7 definitions; no novel theorem claimed.",
        },
        "timing": {"math_verify_cpu_s": c.process_cpu_seconds(),
                   "math_verify_wall_s": float(time.time() - t0)},
        "stop_boundary": "STOP after A2-S7C; no sealed evaluation or additional experiments.",
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7C_MATH_VERIFICATION_RECEIPT.json"
    c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": checks, "oracle": {
        "max_viol": oracle["max_oracle_inequality_violation"],
        "finite_L_below_Uhat": oracle["fitted_add_reversal_draws_L_below_Uhat"],
        "sample_oracle_viol": oracle["max_sample_oracle_bound_violation"]},
        "kl": {"max_resid": kl["max_per_observation_identity_residual"],
               "z": kl["onehot_estimator_max_abs_z"]},
        "receipt_sha256": c.sha_file(out)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

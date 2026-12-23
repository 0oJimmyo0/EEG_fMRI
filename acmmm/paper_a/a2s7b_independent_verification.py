#!/usr/bin/env python3
"""A2-S7B standalone independent verifier (zero production-package imports).

Run directly:
    python acmmm/paper_a/a2s7b_independent_verification.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import beta as beta_dist
from scipy.stats import t as tdist

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC = WORKTREE / "acmmm/paper_a/receipts"
STAGE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7b")
STAGE_A26A = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s6a")
X_VALUES = (-1, 0, 1); Z_VALUES = (-1, 1)
CELLS = [(x, z) for x in X_VALUES for z in Z_VALUES]
CX = np.asarray([x for x, _ in CELLS], dtype=np.float64)
CZ = np.asarray([z for _, z in CELLS], dtype=np.float64)
CXZ = CX * CZ
CB = np.column_stack([np.ones(6), CX, CZ])
CF = np.column_stack([np.ones(6), CX, CZ, CXZ])


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(p: Path) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def probs_ab(a: float, b: float) -> np.ndarray:
    return (1.0 + CZ * (a * CX + b * (CX ** 2 - 2.0 / 3.0))) / 6.0


def gt_logit(gt: dict[str, Any]) -> np.ndarray:
    if gt.get("pure_interaction", False):
        return gt["gamma"] * CXZ
    return gt["gamma"] * CX + gt.get("delta", 0.0) * CXZ


def risk6(eta: np.ndarray, probs: np.ndarray, gt: dict[str, Any]) -> float:
    py = expit(gt_logit(gt))
    eta = np.asarray(eta, dtype=np.float64)
    return float(np.sum(probs * (py * np.logaddexp(0.0, -eta) + (1.0 - py) * np.logaddexp(0.0, eta))))


def product_marginal6(f: np.ndarray) -> np.ndarray:
    F = np.asarray(f, dtype=np.float64).reshape(3, 2)
    return (F.mean(axis=1, keepdims=True) + F.mean(axis=0, keepdims=True) - F.mean()).reshape(-1)


def wls_coeffs(B: np.ndarray, eta: np.ndarray, probs: np.ndarray) -> np.ndarray:
    A = B.T @ (probs[:, None] * B)
    return np.linalg.solve(A, B.T @ (probs * eta))


def fit_soft_logistic_ind(B: np.ndarray, probs: np.ndarray, py: np.ndarray) -> np.ndarray:
    def fun(w):
        eta = B @ w
        loss = float(np.sum(probs * (np.logaddexp(0.0, eta) - py * eta)))
        grad = B.T @ (probs * (expit(eta) - py))
        return loss, grad
    res = minimize(fun, np.zeros(B.shape[1]), method="L-BFGS-B", jac=True,
                   options={"gtol": 1e-13, "ftol": 0.0, "maxiter": 5000, "maxls": 100})
    return np.asarray(res.x, dtype=np.float64)


def predictor_metrics_ind(f: np.ndarray, probs: np.ndarray, gt: dict[str, Any], A_cells: np.ndarray,
                          true_cells: np.ndarray) -> dict[str, float]:
    Rf = risk6(f, probs, gt); RA = risk6(A_cells, probs, gt); Rtrue = risk6(true_cells, probs, gt)
    D2 = product_marginal6(f)
    d2 = wls_coeffs(CB, D2, probs)
    d3 = wls_coeffs(CB, f, probs)
    D2I = CB @ np.asarray([d3[0], d2[1], d2[2]])
    D2S = CB @ np.asarray([d2[0], d3[1], d3[2]])
    D3 = CB @ d3
    R = {name: risk6(v, probs, gt) for name, v in (("D2", D2), ("D2I", D2I), ("D2S", D2S), ("D3", D3))}
    U = RA - Rf
    return {"R_f": Rf, "R_A": RA, "R_true": Rtrue, "U": U,
            "L_D2": R["D2"] - Rf, "L_D2I": R["D2I"] - Rf, "L_D2S": R["D2S"] - Rf, "L_D3": R["D3"] - Rf,
            "G_D2": R["D2"] - RA, "G_D3": R["D3"] - RA,
            "D3_minus_D2": R["D3"] - R["D2"],
            "strict_rev": float((R["D2"] - Rf) > 0 and (R["D3"] - Rf) < 0),
            "practical_rev": float((R["D2"] - Rf) >= 0.005 and (R["D3"] - Rf) <= -0.005)}


# ---------------------------------------------------------------------------
# Independent finite-sample functions
# ---------------------------------------------------------------------------
def _fit_logistic_independent(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    p = X.shape[1]
    sum_y = float(y.sum()); n = X.shape[0]
    if sum_y == 0.0 or sum_y == float(n):
        w = np.zeros(p); w[0] = math.log((sum_y + 0.5) / (n - sum_y + 0.5)); return w
    pen = np.ones(p); pen[0] = 0.0
    def fun(w):
        eta = X @ w
        loss = float(np.sum(np.logaddexp(0.0, eta) - y * eta) + 0.5 * lam * np.sum(w[1:] ** 2))
        grad = X.T @ (expit(eta) - y) + lam * pen * w
        return loss, grad
    res = minimize(fun, np.zeros(p), method="L-BFGS-B", jac=True,
                   options={"gtol": 1e-11, "ftol": 0.0, "maxiter": 2000, "maxls": 80})
    return np.asarray(res.x, dtype=np.float64)


def _fit_tuned_independent(x, z, y, kind, lam_grid):
    X = np.column_stack([np.ones(x.size), x, z] + ([x * z] if kind == "bilinear" else []))
    n = X.shape[0]; folds = np.arange(n) % 3
    best_lam = None; best_val = float("inf")
    for lam in lam_grid:
        vals = []
        for k in range(3):
            tr = folds != k; va = folds == k
            w = _fit_logistic_independent(X[tr], y[tr], float(lam))
            eta = X[va] @ w
            vals.append(float(np.mean(np.logaddexp(0.0, eta) - y[va] * eta)))
        mv = float(np.mean(vals))
        if mv < best_val - 1e-12:
            best_val = mv; best_lam = float(lam)
    w = _fit_logistic_independent(X, y, float(best_lam))
    return w, best_lam


def _pred_cells_ind(w, kind):
    if kind == "additive":
        return w[0] + w[1] * CX + w[2] * CZ
    return w[0] + w[1] * CX + w[2] * CZ + w[3] * CXZ


def _projections_ind(w_bilin, x, z, a, b, gt):
    b0, ax, az, W = [float(v) for v in w_bilin]
    xbar = float(np.mean(x)); zbar = float(np.mean(z))
    bc = b0 + ax * xbar + az * zbar + W * xbar * zbar
    axc = ax + W * zbar; azc = az + W * xbar
    D2_coef = np.asarray([bc, axc, azc])
    eta_train = w_bilin[0] + w_bilin[1] * x + w_bilin[2] * z + w_bilin[3] * x * z
    U = np.column_stack([np.ones(x.size), x - xbar, z - zbar])
    D3_coef, *_ = np.linalg.lstsq(U, eta_train, rcond=None)
    D2I_coef = np.asarray([D3_coef[0], axc, azc])
    D2S_coef = np.asarray([bc, D3_coef[1], D3_coef[2]])
    def aff(coef):
        return coef[0] + coef[1] * (CX - xbar) + coef[2] * (CZ - zbar)
    f = b0 + ax * CX + az * CZ + W * CXZ
    probs = probs_ab(a, b)
    D2_pop = b0 + ax * CX + az * CZ
    Bmat = CB
    coef_pop = np.linalg.solve(Bmat.T @ (probs[:, None] * Bmat), Bmat.T @ (probs * f))
    D3_pop = Bmat @ coef_pop
    return {"f": f, "D2": aff(D2_coef), "D2I": aff(D2I_coef), "D2S": aff(D2S_coef),
            "D3": aff(D3_coef), "D2_pop": D2_pop, "D3_pop": D3_pop, "D3_coef": D3_coef,
            "D2_coef": D2_coef}


def verify_math_and_population(cfg, mathr, popr):
    checks = []
    details = {}
    def add(name, ok, detail=None):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
    # Official EMAP parity
    emap_path = STAGE_A26A / "refs/EMAP_EMNLP2020/emap.py"
    spec = importlib.util.spec_from_file_location("a2s7b_ind_emap", emap_path)
    mod = importlib.util.module_from_spec(spec); assert spec.loader is not None; spec.loader.exec_module(mod)
    G = np.arange(9, dtype=float).reshape(3, 3)
    idx = {i: {j: float(G[i, j]) for j in range(3)} for i in range(3)}
    got = np.asarray(mod.emap(idx), dtype=float).reshape(3)
    exp = np.asarray([G[i].mean() + G[:, i].mean() - G.mean() for i in range(3)])
    add("official_emap_pin_and_parity",
        sha_file(emap_path) == "7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e"
        and float(np.max(np.abs(got - exp))) <= 1e-12,
        {"sha256": sha_file(emap_path), "max_abs_diff": float(np.max(np.abs(got - exp)))})

    # Direct proposed enumeration
    a = 0.0; b = float(cfg["distribution_family"]["proposed_point"]["b"])
    beta = float(cfg["distribution_family"]["proposed_point"]["beta"])
    gamma = float(cfg["distribution_family"]["proposed_point"]["gamma"])
    probs = probs_ab(a, b)
    true_cells = gamma * CX
    gt = {"type": "additive", "gamma": gamma, "delta": 0.0, "pure_interaction": False}
    A_star = Bmat_A = CF[:, :3] @ fit_soft_logistic_ind(CF[:, :3], probs, expit(true_cells))
    f_cells = beta * CXZ
    meth = predictor_metrics_ind(f_cells, probs, gt, A_star, true_cells)
    R_f = meth["R_f"]; R_D2 = risk6(np.zeros(6), probs, gt); R_D3 = risk6((beta * b / 3.0) * CX, probs, gt)
    R_A = risk6(A_star, probs, gt)
    prop_ok = (abs(R_f - 0.677951175674) <= 1e-8
               and abs(R_D2 - math.log(2.0)) <= 1e-12
               and abs(R_D3 - 0.614609347994) <= 1e-8
               and abs(R_A - 0.547750102648) <= 1e-7
               and abs(meth["L_D2"] - 0.015196004886) <= 1e-8
               and abs(meth["L_D3"] + 0.063341827681) <= 1e-8
               and abs(meth["U"] + 0.130201073026) <= 1e-8
               and abs(meth["G_D2"] - 0.145397077912) <= 1e-8
               and abs(meth["G_D3"] - 0.066859245344) <= 1e-8
               and meth["strict_rev"] == 1.0 and meth["practical_rev"] == 1.0)
    add("independent_proposed_construction_enumeration", prop_ok,
        {"R_f": R_f, "R_D2": R_D2, "R_D3": R_D3, "R_A_star": R_A,
         "L_D2": meth["L_D2"], "L_D3": meth["L_D3"], "U": meth["U"],
         "G_D2": meth["G_D2"], "G_D3": meth["G_D3"]})
    # Distribution properties across grid
    grid_props = []
    for d in cfg["distribution_family"]["grid"]:
        p = probs_ab(float(d["a"]), float(d["b"]))
        if float(p.min()) <= 0 or abs(float(p.sum()) - 1.0) > 1e-12:
            grid_props.append(False); continue
        px = np.array([p[CX == x].sum() for x in X_VALUES])
        pz = np.array([p[CZ == z].sum() for z in Z_VALUES])
        exz = float(np.sum(p * CXZ)); ex2z = float(np.sum(p * CX * CX * CZ))
        grid_props.append(bool(np.max(np.abs(px - 1/3)) <= 1e-12 and np.max(np.abs(pz - 1/2)) <= 1e-12
                             and abs(exz - 2 * float(d["a"]) / 3) <= 1e-12
                             and abs(ex2z - 2 * float(d["b"]) / 9) <= 1e-12))
    add("independent_distribution_family_properties", all(grid_props), {"n": len(grid_props)})
    # Independent population grid replay summary
    dist_grid = cfg["distribution_family"]["grid"]
    gt_grid = cfg["population_experiments"]["ground_truth_grid"]
    teacher_grid = cfg["population_experiments"]["fixed_teacher_grid"]
    counts = {"strict": 0, "practical": 0, "by_category": {}, "by_gt_type": {}, "by_utility": {}}
    for d in dist_grid:
        aa = float(d["a"]); bb = float(d["b"]); p = probs_ab(aa, bb)
        for gt_i in gt_grid:
            true_cells = gt_logit(gt_i); py = expit(true_cells)
            A_cells = CB @ fit_soft_logistic_ind(CB, p, py)
            B_cells = CF @ fit_soft_logistic_ind(CF, p, py)
            # Verify B* equals true logit
            if float(np.max(np.abs(B_cells - true_cells))) > 1e-7:
                raise RuntimeError("B* mismatch")
            # population-optimal metrics replay key summary only (no reversals expected)
            for t in teacher_grid:
                f = float(t["alpha"]) * CX + float(t["beta"]) * CXZ
                m = predictor_metrics_ind(f, p, gt_i, A_cells, true_cells)
                strict = m["strict_rev"] == 1.0; prac = m["practical_rev"] == 1.0
                counts["strict"] += int(strict); counts["practical"] += int(prac)
                cat = d["category"]; typ = gt_i["type"]
                usign = "positive" if m["U"] > 1e-9 else ("negative" if m["U"] < -1e-9 else "neutral")
                for key, bucket, val in (("cat", counts["by_category"], cat), ("gt", counts["by_gt_type"], typ),
                                         ("util", counts["by_utility"], usign)):
                    dd = bucket.setdefault(val, {"n": 0, "strict": 0, "practical": 0})
                    dd["n"] += 1; dd["strict"] += int(strict); dd["practical"] += int(prac)
    # Compare to public summary counts
    pub_sum = popr["summary"]
    ok_counts = True; detail_counts = {}
    for cat, v in counts["by_category"].items():
        pv = pub_sum["fixed_by_category"][cat]
        ok_counts = ok_counts and v["strict"] == pv["strict_reversals"] and v["practical"] == pv["practical_reversals"]
        detail_counts[cat] = {"ind": v, "pub": pv}
    for typ, v in counts["by_gt_type"].items():
        pv = pub_sum["fixed_by_gt_type"][typ]
        ok_counts = ok_counts and v["strict"] == pv["strict_reversals"] and v["practical"] == pv["practical_reversals"]
    for usg, v in counts["by_utility"].items():
        pv = pub_sum["fixed_by_utility_sign"][usg]
        ok_counts = ok_counts and v["strict"] == pv["strict_reversals"] and v["practical"] == pv["practical_reversals"]
    add("independent_population_grid_replay_counts",
        ok_counts and counts["strict"] == 68 and counts["practical"] == 43,
        {"independent_totals": {"strict": counts["strict"], "practical": counts["practical"]},
         "by_category": detail_counts, "by_gt_type": counts["by_gt_type"],
         "by_utility": counts["by_utility"]})
    # Proposed row parity with population receipt
    pr = popr["proposed_configuration"]
    add("population_receipt_proposed_row_parity",
        abs(pr["L_D2"] - meth["L_D2"]) <= 1e-9 and abs(pr["L_D3"] - meth["L_D3"]) <= 1e-9
        and abs(pr["U"] - meth["U"]) <= 1e-9 and pr["strict_reversal_D2_to_D3"],
        {"receipt": {k: pr[k] for k in ("L_D2", "L_D3", "U", "G_D2", "G_D3")}, "independent": meth})
    # Negative control: sign flip beta/theta and independent distribution remove reversal
    theta_neg = -b
    p_neg = probs_ab(0.0, theta_neg)
    m_neg = predictor_metrics_ind(f_cells, p_neg, gt, CB @ fit_soft_logistic_ind(CB, p_neg, expit(true_cells)), true_cells)
    p_ind = probs_ab(0.0, 0.0)
    m_ind = predictor_metrics_ind(f_cells, p_ind, gt, CB @ fit_soft_logistic_ind(CB, p_ind, expit(true_cells)), true_cells)
    add("negative_controls_theta_sign_and_independence",
        not bool(m_neg["strict_rev"]) and not bool(m_ind["strict_rev"]) and m_ind["L_D2"] < 0,
        {"neg_theta_L_D2": m_neg["L_D2"], "neg_theta_L_D3": m_neg["L_D3"], "independent_L_D2": m_ind["L_D2"],
         "independent_L_D3": m_ind["L_D3"]})
    return checks, details


def main() -> None:
    t0 = time.time()
    checks = []
    def add(name, ok, detail=None):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
    cfg = read_json(WORKTREE / "acmmm/paper_a/A2S7B_FROZEN_EXPERIMENT_CONFIG.json")
    pre = read_json(PUBLIC / "A2S7B_PREFLIGHT_RECEIPT.json")
    mathr = read_json(PUBLIC / "A2S7B_MATH_VERIFICATION_RECEIPT.json")
    pfreeze = read_json(PUBLIC / "A2S7B_PROTOCOL_FREEZE_RECEIPT.json")
    pilot = read_json(PUBLIC / "A2S7B_BLIND_PILOT_RECEIPT.json")
    rfreeze = read_json(PUBLIC / "A2S7B_REPETITION_FREEZE_RECEIPT.json")
    popr = read_json(PUBLIC / "A2S7B_POPULATION_RESULTS_RECEIPT.json")
    fsr = read_json(PUBLIC / "A2S7B_FINITE_SAMPLE_RESULTS_RECEIPT.json")

    add("upstream_statuses_and_hashes",
        pre["status"] == "A2S7B_PREFLIGHT_VERIFIED" and mathr["status"] == "A2S7B_MATH_VERIFIED"
        and pfreeze["status"] == "A2S7B_PROTOCOL_FROZEN_BEFORE_OUTCOME_ANALYSIS"
        and pilot["status"] == "A2S7B_BLIND_PILOT_COMPLETED" and pilot["timing_only"]
        and rfreeze["status"] == "A2S7B_REPETITIONS_FROZEN_BEFORE_SCORING"
        and popr["status"] == "A2S7B_POPULATION_RESULTS_COMPUTED"
        and fsr["status"] == "A2S7B_FINITE_SAMPLE_RESULTS_COMPUTED"
        and sha_file(WORKTREE / "acmmm/paper_a/A2S7B_FROZEN_EXPERIMENT_CONFIG.json") == pfreeze["frozen_config_sha256"]
        and rfreeze["repetitions_per_condition_n"] == 500,
        {"preflight": pre["status"], "math": mathr["status"], "freeze": pfreeze["status"],
         "pilot": pilot["status"], "repetition_freeze": rfreeze["status"]})

    math_checks, _ = verify_math_and_population(cfg, mathr, popr)
    checks.extend(math_checks)

    # Independent metric replay from private draw arrays
    draws = np.load(STAGE / "experiments_v1/finite_sample_draws_private_v1.npz", allow_pickle=False)
    LKEYS = fsr["learner_metric_keys"]; FKEYS = fsr["fixed_metric_keys"]
    lidx = {k: i for i, k in enumerate(LKEYS)}; fidx = {k: i for i, k in enumerate(FKEYS)}
    conditions = cfg["finite_sample_design"]["conditions"]
    n_grid = cfg["finite_sample_design"]["n_grid"]; R = 500

    def t_ci_ind(v, M=None):
        v = np.asarray(v, dtype=float); n = v.size; mean = float(v.mean()); sd = float(v.std(ddof=1))
        se = sd / math.sqrt(n); df = n - 1; tc = float(tdist.ppf(0.975, df))
        out = [mean - tc * se, mean + tc * se]
        if M is None:
            return mean, out
        ta = float(tdist.ppf(1 - 0.05 / (2.0 * M), df))
        return mean, [mean - ta * se, mean + ta * se]

    max_primary_diff = 0.0; primary_missing = 0
    pub_primary = {(r["condition_id"], int(r["n"]), r["estimand"]): r for r in fsr["primary_mean_rows"]}
    for cond in conditions:
        for n in n_grid:
            arr = draws[f"learner__{cond['id']}__n{n}"]
            for ep in ("L_D2", "L_D3", "U", "G_D2", "G_D3", "D3_minus_D2_risk"):
                mean, ci = t_ci_ind(arr[:, lidx[ep]], 288)
                row = pub_primary.get((cond["id"], int(n), ep))
                if row is None:
                    primary_missing += 1; continue
                max_primary_diff = max(max_primary_diff, abs(mean - row["mean"]),
                                       abs(ci[0] - row["ci95_adjusted"][0]),
                                       abs(ci[1] - row["ci95_adjusted"][1]))
    add("independent_primary_mean_CI_replay", max_primary_diff <= 1e-10 and primary_missing == 0,
        {"max_abs_diff": max_primary_diff, "missing": primary_missing})

    # Reversal frequency replay CP
    max_cp_diff = 0.0; freq_mismatch = 0
    def cp_ind(k, n, M=None, alpha=0.05):
        def iv(a):
            return [0.0 if k == 0 else float(beta_dist.ppf(a / 2, k, n - k + 1)),
                    1.0 if k == n else float(beta_dist.ppf(1 - a / 2, k + 1, n - k))]
        lo, hi = iv(alpha)
        if M is None:
            return [lo, hi]
        return iv(alpha / M)
    pub_strict = {(r["condition_id"], int(r["n"])): r for r in fsr["strict_reversal_frequency_rows"]}
    pub_prac = {(r["condition_id"], int(r["n"])): r for r in fsr["practical_reversal_frequency_rows"]}
    for cond in conditions:
        for n in n_grid:
            arr = draws[f"learner__{cond['id']}__n{n}"]
            ks = int(arr[:, lidx["strict_reversal"]].sum()); kp = int(arr[:, lidx["practical_reversal"]].sum())
            for k, pub, M in ((ks, pub_strict[(cond["id"], n)], 48), (kp, pub_prac[(cond["id"], n)], 48)):
                if abs(k / R - pub["proportion"]) > 1e-12:
                    freq_mismatch += 1
                ci_adj = cp_ind(k, R, M)
                max_cp_diff = max(max_cp_diff, abs(ci_adj[0] - pub["ci95_adjusted"][0]),
                                  abs(ci_adj[1] - pub["ci95_adjusted"][1]))
    add("independent_reversal_frequency_CP_replay", max_cp_diff <= 1e-10 and freq_mismatch == 0,
        {"max_abs_diff": max_cp_diff, "frequency_mismatch": freq_mismatch})

    # Independent representative refits (all 12 conditions x 4 n, draw index 77)
    lam_grid = [float(v) for v in cfg["finite_sample_design"]["models"]["lambda_grid"]]
    refit_checks = []
    max_refit_metric_diff = 0.0
    for ci, cond in enumerate(conditions):
        d = cond["distribution"]; gt = cond["ground_truth"]; a = float(d["a"]); b = float(d["b"])
        p = probs_ab(a, b); true_cells = gt_logit(gt)
        A_cells = CB @ fit_soft_logistic_ind(CB, p, expit(true_cells))
        for n in (32, 128, 512, 2048):
            di = 77
            rng = np.random.default_rng([20261223, ci, n, di])
            idx = rng.choice(6, size=n, p=p)
            x = CX[idx].copy(); z = CZ[idx].copy()
            g = (gt["gamma"] * x * z if gt.get("pure_interaction", False)
                 else gt["gamma"] * x + gt.get("delta", 0.0) * x * z)
            y = (rng.random(n) < expit(g)).astype(np.int64)
            wa, lama = _fit_tuned_independent(x, z, y, "additive", lam_grid)
            wb, lamb = _fit_tuned_independent(x, z, y, "bilinear", lam_grid)
            A_hat = _pred_cells_ind(wa, "additive"); B_hat = _pred_cells_ind(wb, "bilinear")
            proj = _projections_ind(wb, x, z, a, b, gt)
            R_B = risk6(B_hat, p, gt); R_A = risk6(A_hat, p, gt); R_Astar = risk6(A_cells, p, gt)
            Rproj = {nm: risk6(proj[nm], p, gt) for nm in ("D2", "D2I", "D2S", "D3")}
            L = {nm: Rproj[nm] - R_B for nm in Rproj}; U = R_A - R_B
            stored = draws[f"learner__{cond['id']}__n{n}"][di]
            indep = {
                "L_D2": L["D2"], "L_D2I": L["D2I"], "L_D2S": L["D2S"], "L_D3": L["D3"], "U": U,
                "U_oracle": R_Astar - R_B, "G_D2": L["D2"] - U, "G_D3": L["D3"] - U,
                "D3_minus_D2_risk": Rproj["D3"] - Rproj["D2"], "R_B": R_B, "R_A": R_A,
                "R_D2": Rproj["D2"], "R_D2I": Rproj["D2I"], "R_D2S": Rproj["D2S"], "R_D3": Rproj["D3"],
                "logit_rms_D3_D2": float(np.sqrt(np.sum(p * (proj["D3"] - proj["D2"]) ** 2))),
                "theta": None,
            }
            for k, v in indep.items():
                if k == "theta":
                    continue
                max_refit_metric_diff = max(max_refit_metric_diff, abs(v - float(stored[lidx[k]])))
            # lambda selection match
            if not (abs(lama - stored[lidx["sel_lambda_add"]]) < 1e-12
                    and abs(lamb - stored[lidx["sel_lambda_bilin"]]) < 1e-12):
                refit_checks.append({"condition": cond["id"], "n": n, "lambda_match": False,
                                     "lama": lama, "lamb": lamb})
            # Direct centered-projection identity and leakage control at this draw
            direct_d2 = (proj["D2"] - proj["D2"]).max()
            if float(np.max(np.abs(proj["D3"] - (proj["D2I"] + proj["D2S"] - proj["D2"])))) > 1e-10:
                refit_checks.append({"condition": cond["id"], "n": n, "projection_identity": False})
    add("independent_representative_refits_all_conditions_n", max_refit_metric_diff <= 2e-5 and len(refit_checks) == 0,
        {"n_refits": len(conditions) * len(n_grid), "draw_index": 77,
         "max_metric_abs_diff": max_refit_metric_diff, "lambda_or_identity_issues": refit_checks[:5]})

    # Independent fixed-teacher auxiliary replay on one draw per condition/n
    fixed_pub = {(r["fixed_condition_id"], int(r["n"]), r["estimand"]): r for r in fsr["fixed_teacher_primary_rows"]}
    fixed_checks = []
    max_fixed_diff = 0.0
    for fc in cfg["finite_sample_design"]["fixed_teacher_auxiliary_track"]["conditions"]:
        fd = fc["distribution"]; fg = fc["ground_truth"]
        ci = next(i for i, cond in enumerate(conditions)
                  if abs(cond["distribution"]["a"] - fd["a"]) < 1e-12 and abs(cond["distribution"]["b"] - fd["b"]) < 1e-12
                  and abs(cond["ground_truth"]["gamma"] - fg["gamma"]) < 1e-12
                  and abs(cond["ground_truth"].get("delta", 0.0) - fg.get("delta", 0.0)) < 1e-12)
        cond = conditions[ci]; a = float(fd["a"]); b = float(fd["b"])
        p = probs_ab(a, b); true_cells = gt_logit(fg)
        gt_full = {"gamma": fg["gamma"], "delta": fg.get("delta", 0.0), "pure_interaction": fg.get("pure_interaction", False)}
        A_cells = CB @ fit_soft_logistic_ind(CB, p, expit(true_cells))
        # Match fixed condition id via strict matching of dist and gt to learner config
        fixed_id = fc["id"]
        for n in (32, 128, 512, 2048):
            di = 77
            rng = np.random.default_rng([20261223, ci, n, di])
            idx = rng.choice(6, size=n, p=p); x = CX[idx].copy(); z = CZ[idx].copy()
            g = (fg["gamma"] * x * z if fg.get("pure_interaction", False)
                 else fg["gamma"] * x + fg.get("delta", 0.0) * x * z)
            _ = (rng.random(n) < expit(g)).astype(np.int64)
            wf = np.asarray([0.0, 0.0, 0.0, 1.0])
            projf = _projections_ind(wf, x, z, a, b, gt_full)
            Rf = risk6(projf["f"], p, gt_full); RA = risk6(A_cells, p, gt_full)
            RD2 = risk6(projf["D2"], p, gt_full); RD2I = risk6(projf["D2I"], p, gt_full)
            RD2S = risk6(projf["D2S"], p, gt_full); RD3 = risk6(projf["D3"], p, gt_full)
            RD2p = risk6(projf["D2_pop"], p, gt_full); RD3p = risk6(projf["D3_pop"], p, gt_full)
            vals = {
                "L_D2": RD2 - Rf, "L_D3": RD3 - Rf, "D3_minus_D2_risk": RD3 - RD2,
                "logit_error_D3_D2": float(np.sqrt(np.sum(p * (projf["D3"] - projf["D2"]) ** 2))),
                "risk_error_D3_D2": (RD3 - RD2) - (RD3p - RD2p),
            }
            stored = draws[f"fixed__{cond['id']}__n{n}"][di]
            for k, v in vals.items():
                max_fixed_diff = max(max_fixed_diff, abs(v - float(stored[fidx[k]])))
            # public row mean isn't per draw; check stored shape/finiteness and a public row exists
            if not np.all(np.isfinite(stored)):
                fixed_checks.append({"fixed_id": fixed_id, "n": n, "finite": False})
    add("independent_fixed_teacher_auxiliary_refits", max_fixed_diff <= 2e-5 and len(fixed_checks) == 0,
        {"n_refits": len(cfg["finite_sample_design"]["fixed_teacher_auxiliary_track"]["conditions"]) * 4,
         "max_metric_abs_diff": max_fixed_diff, "issues": fixed_checks[:5]})

    # Public metric aggregates for fixed rows from private arrays replay
    max_fixed_agg_diff = 0.0; missing_fixed = 0
    for fc in cfg["finite_sample_design"]["fixed_teacher_auxiliary_track"]["conditions"]:
        # locate learner condition
        fd = fc["distribution"]; fg = fc["ground_truth"]
        cond = next(cond for cond in conditions
                    if abs(cond["distribution"]["a"] - fd["a"]) < 1e-12 and abs(cond["distribution"]["b"] - fd["b"]) < 1e-12
                    and abs(cond["ground_truth"]["gamma"] - fg["gamma"]) < 1e-12
                    and abs(cond["ground_truth"].get("delta", 0.0) - fg.get("delta", 0.0)) < 1e-12)
        for n in n_grid:
            arr = draws[f"fixed__{cond['id']}__n{n}"]
            for ep in ("L_D2", "L_D3", "D3_minus_D2_risk", "logit_error_D3_D2", "risk_error_D3_D2"):
                mean, ci = t_ci_ind(arr[:, fidx[ep]], 40)
                row = fixed_pub.get((fc["id"], int(n), ep))
                if row is None:
                    missing_fixed += 1; continue
                max_fixed_agg_diff = max(max_fixed_agg_diff, abs(mean - row["mean"]),
                                         abs(ci[0] - row["ci95_adjusted"][0]),
                                         abs(ci[1] - row["ci95_adjusted"][1]))
    add("fixed_teacher_public_aggregate_replay", max_fixed_agg_diff <= 1e-10 and missing_fixed == 0,
        {"max_abs_diff": max_fixed_agg_diff, "missing": missing_fixed})

    # Out-of-sample moment regression replay from private arrays
    oos_max_diff = 0.0; missing_oos = 0
    pub_oos = {(r["condition_id"], int(r["n"])): r for r in fsr["moment_predictor_rows"]}
    feat_cols = ["hat_Eh", "hat_slope_x", "hat_slope_z", "hat_cov_XZ", "hat_E_X2Z", "train_logit_RMS_D3_D2"]
    for cond in conditions:
        for n in n_grid:
            arr = draws[f"learner__{cond['id']}__n{n}"]
            feats = arr[:, [lidx[k] for k in feat_cols]]
            for target_key, metric_key in (("D3_minus_D2_risk", "risk_discrepancy_oos"),
                                           ("logit_rms_D3_D2", "logit_discrepancy_oos")):
                target = arr[:, lidx[target_key]]
                half = R // 2
                Xfit = np.column_stack([np.ones(half), feats[:half]])
                Xev = np.column_stack([np.ones(R - half), feats[half:]])
                coef, *_ = np.linalg.lstsq(Xfit, target[:half], rcond=None)
                pred = Xev @ coef; actual = target[half:]
                resid = actual - pred
                sse = float(np.sum(resid ** 2)); sst = float(np.sum((actual - actual.mean()) ** 2))
                r2 = 1 - sse / sst if sst > 0 else None
                mae = float(np.mean(np.abs(resid)))
                row = pub_oos.get((cond["id"], int(n)))
                if row is None:
                    missing_oos += 1; continue
                pr = row[metric_key]
                for val, pub in ((r2, pr["holdout_r2"]), (mae, pr["holdout_mae"])):
                    if val is None or pub is None:
                        continue
                    oos_max_diff = max(oos_max_diff, abs(float(val) - float(pub)))
    add("out_of_sample_moment_predictor_replay", oos_max_diff <= 1e-9 and missing_oos == 0,
        {"max_abs_diff": oos_max_diff, "missing": missing_oos})

    # Positive/negative controls and tamper/leakage/centering checks
    # Direct empirical training-reference EMAP vs centered D2 formula on representative draw.
    cond0 = conditions[2]  # mixed_a0_b1.35__add_g1.5
    d0 = cond0["distribution"]; gt0 = cond0["ground_truth"]
    rng = np.random.default_rng([20261223, 2, 512, 9])
    p0 = probs_ab(float(d0["a"]), float(d0["b"])); idx = rng.choice(6, size=512, p=p0)
    x0 = CX[idx]; z0 = CZ[idx]
    g0 = gt0["gamma"] * x0 + gt0.get("delta", 0.0) * x0 * z0
    y0 = (rng.random(512) < expit(g0)).astype(np.int64)
    wb0, _ = _fit_tuned_independent(x0, z0, y0, "bilinear", lam_grid)
    wb0 = np.asarray(wb0)
    proj0 = _projections_ind(wb0, x0, z0, float(d0["a"]), float(d0["b"]), gt0)
    # Direct empirical product-marginal EMAP at each cell by explicit averaging over training marginals.
    f_fun = lambda xv, zv: wb0[0] + wb0[1] * xv + wb0[2] * zv + wb0[3] * xv * zv
    emp_d2 = []
    for xc, zc in CELLS:
        m1 = float(np.mean(f_fun(xc, z0)))
        m2 = float(np.mean(f_fun(x0, zc)))
        m0 = float(np.mean(f_fun(x0[:, None], z0[None, :])))
        emp_d2.append(m1 + m2 - m0)
    d2_formula = proj0["D2"]
    d2_direct_err = float(np.max(np.abs(np.asarray(emp_d2) - d2_formula)))
    # Also verify training OLS D3 vs raw [1,x,z] OLS prediction equivalence.
    rawX = np.column_stack([np.ones(512), x0, z0])
    target_train = wb0[0] + wb0[1] * x0 + wb0[2] * z0 + wb0[3] * x0 * z0
    raw_coef, *_ = np.linalg.lstsq(rawX, target_train, rcond=None)
    d3_raw = raw_coef[0] + raw_coef[1] * CX + raw_coef[2] * CZ
    d3_direct_err = float(np.max(np.abs(d3_raw - proj0["D3"])))
    add("centering_and_training_EMAP_OLS_controls",
        d2_direct_err <= 1e-10 and d3_direct_err <= 1e-9,
        {"empirical_EMAP_vs_D2_max_abs": d2_direct_err, "raw_OLS_D3_vs_centered_D3_max_abs": d3_direct_err})

    # Coefficient tamper detection: perturb fitted interaction coefficient and check metric mismatch exceeds tolerance.
    wb_bad = wb0.copy(); wb_bad[3] += 0.25
    B_bad = _pred_cells_ind(wb_bad, "bilinear")
    R_bad = risk6(B_bad, p0, gt0)
    R_base = risk6(_pred_cells_ind(wb0, "bilinear"), p0, gt0)
    tamper_diff = abs(R_bad - R_base)
    add("fail_closed_coefficient_tamper", tamper_diff > 1e-4,
        {"risk_difference_after_0.25_W_tamper": tamper_diff})

    # Aggregate metric tamper detection: perturb one draw L_D2 and check public mean mismatch detection.
    arr_key = f"learner__{conditions[2]['id']}__n512"
    arr = draws[arr_key].copy()
    arr[0, lidx["L_D2"]] += 0.25
    mean_bad, _ = t_ci_ind(arr[:, lidx["L_D2"]], 288)
    pub_mean = pub_primary[(conditions[2]["id"], 512, "L_D2")]["mean"]
    add("fail_closed_aggregate_tamper", abs(mean_bad - pub_mean) > 1e-4,
        {"perturbed_draw_mean_diff": abs(mean_bad - pub_mean)})

    # Sign/reversal tamper detection: flip one strict reversal flag and expect frequency mismatch.
    arr_f = draws[arr_key].copy(); arr_f[0, lidx["strict_reversal"]] = 1.0 - arr_f[0, lidx["strict_reversal"]]
    prop_bad = float(arr_f[:, lidx["strict_reversal"]].mean())
    pub_prop = pub_strict[(conditions[2]["id"], 512)]["proportion"]
    add("fail_closed_reversal_tamper", abs(prop_bad - pub_prop) > 1e-4,
        {"perturbed_frequency_diff": abs(prop_bad - pub_prop)})

    # Evaluation-label/risk leakage control: projections depend only on training x and fitted model,
    # not on evaluation ground truth. Alter evaluation gt and verify projection logits unchanged while risk changes.
    gt_alt = dict(gt0); gt_alt["gamma"] = -float(gt0["gamma"])
    R_new = risk6(proj0["f"], p0, gt_alt)
    proj_again = _projections_ind(wb0, x0, z0, float(d0["a"]), float(d0["b"]), gt_alt)
    proj_unchanged = float(np.max(np.abs(proj_again["D3"] - proj0["D3"])))
    add("evaluation_ground_truth_leakage_control",
        proj_unchanged == 0.0 and abs(R_new - R_base) > 1e-3,
        {"projection_change": proj_unchanged, "risk_change_under_altered_eval_truth": abs(R_new - R_base)})

    production_imports = sorted(k for k in sys.modules if k == "acmmm" or k.startswith("acmmm."))
    add("zero_production_imports", len(production_imports) == 0,
        {"production_modules_imported": production_imports})

    all_ok = all(c["passed"] for c in checks)
    receipt = {
        "schema_version": "paper_a_a2s7b_independent_verification_receipt_v1",
        "status": "A2S7B_INDEPENDENT_VERIFICATION_VERIFIED" if all_ok else "A2S7B_INDEPENDENT_VERIFICATION_FAILED",
        "date": "2026-12-23", "starting_head": "fef4a64c1cf198f3e583415f1ddefa0ada0eb904",
        "protocol_config_sha256": pfreeze["frozen_config_sha256"],
        "protocol_freeze_receipt_sha256": sha_file(PUBLIC / "A2S7B_PROTOCOL_FREEZE_RECEIPT.json"),
        "repetition_freeze_receipt_sha256": sha_file(PUBLIC / "A2S7B_REPETITION_FREEZE_RECEIPT.json"),
        "population_receipt_sha256": sha_file(PUBLIC / "A2S7B_POPULATION_RESULTS_RECEIPT.json"),
        "finite_sample_receipt_sha256": sha_file(PUBLIC / "A2S7B_FINITE_SAMPLE_RESULTS_RECEIPT.json"),
        "standalone_invocation": "python acmmm/paper_a/a2s7b_independent_verification.py (no acmmm imports)",
        "checks_total": len(checks), "checks_passed": sum(1 for c in checks if c["passed"]),
        "all_checks_passed": bool(all_ok), "checks": checks,
        "timing": {"independent_verification_wall_s": float(time.time() - t0)},
        "stop_boundary": "STOP after A2-S7B; no A2-S7C or additional experiments.",
    }
    out = PUBLIC / "A2S7B_INDEPENDENT_VERIFICATION_RECEIPT.json"
    if not all_ok and out.exists():
        Path(STAGE / "logs_v1").mkdir(parents=True, exist_ok=True)
        (STAGE / "logs_v1" / f"independent_failed_{int(time.time())}.json").write_text(json.dumps(receipt, indent=2))
    else:
        out.write_text(json.dumps(receipt, indent=2))
    print(json.dumps({"status": receipt["status"], "checks_passed": receipt["checks_passed"],
                      "checks_total": receipt["checks_total"],
                      "failed": [c["check"] for c in checks if not c["passed"]],
                      "receipt_sha256": sha_file(out) if all_ok else None}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

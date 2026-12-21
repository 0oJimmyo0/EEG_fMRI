"""A2-S1 independent zero-production-import mathematical/numerical replay.

Imports only stdlib + NumPy/SciPy. Does not import acmmm or any a2s1 production
module. Independently recomputes Part A-B-C-D results, official PID array
feasibility/objective/component identities, exact/Monte Carlo finite-sample
reference, practical logistic gradients/risks/intervals/regret, grid roots/gaps/
finite-sample references, and fail-closed tamper validations. Synthetic-only.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logsumexp, rel_entr, xlogy
from scipy.stats import t as student_t

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s1")
EXPECTED_SCOPE_SHA = "80f1282f7998296182e2ace71a8714006e24e6b1d1ef1bf782bbd870d57d5d89"
EXPECTED_CONFIG_SHA = "f2b1ced3fe2b4598c216ee2fb13591df17901f39c1c85461a3fdf2e93555bb48"
EXPECTED_CONFIG_CANON = "5282e72bc8af8007c909f9994231b16eddd7fec6e7c61acb5997e2b4c5f5675e"
EXPECTED_RECEIPT_HASHES = {
    "A2S1_PROTOCOL_FREEZE_RECEIPT.json": "c1881cda34daa56674c23d259c72757f813d848dcb5ed8558c96d857c655e3ed",
    "A2S1_MATH_VERIFICATION_RECEIPT.json": "7a8a63af2ce9495aa685af368ce607f55d5a6d3c07606b8f7a306422ab1f3230",
    "A2S1_ANALYTICAL_REFERENCE_RECEIPT.json": "d7832c1bfb1ad077da4213576ecbce180b1d08b5b7d0e9fb009fb950a96160d5",
    "A2S1_PRACTICAL_SIMULATION_RECEIPT.json": "69dc210a56f222740e13c116d3b06a0d93137fd4ae2ac6d04c3d92b45bf7722f",
    "A2S1_GRID_VERIFICATION_RECEIPT.json": "ae8e636d9c4e03a383e3395d21042846ccb1b0440115a6088ff50ec9ed11a92f",
}
EXPECTED_HISTORICAL = {
    "A2L_FINAL_VERIFICATION_RECEIPT.json": "fbcffa5d9208a475df24245081e7df12668591575a5ff1f12eb8d9ab46b59677",
    "A2M_FINAL_VERIFICATION_RECEIPT.json": "2c44f5aeac2e99c074251762c93ad2f298e62e59010ef20aee1aeac862de5558",
    "A2H_FINAL_VERIFICATION_RECEIPT.json": "a4787be396921a5be1f84f9b535763f85fdca735fe979e096d795864831ca6c8",
}
START_HEAD = "6f257528536408dfc8ecf692a8450b1a102b4cf2"
N_SIZES = (32, 64, 128, 256, 512, 2048)
GRID_T = (0.52, 0.53, 0.54, 0.55)
GRID_U = (0.65, 0.67, 0.69, 0.71)
LN2 = math.log(2.0)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Replay:
    def __init__(self) -> None:
        self.total = 0
        self.provenance = 0
        self.numeric = 0
        self.fail_closed = 0
        self.fail_closed_results: dict[str, bool] = {}

    def check(self, cond: bool, label: str, kind: str = "provenance") -> None:
        self.total += 1
        self.provenance += int(kind == "provenance")
        self.numeric += int(kind == "numeric")
        if not cond:
            raise AssertionError(f"Replay check failed: {label}")

    def close(self, got: float, exp: float, tol: float, label: str) -> None:
        d = abs(float(got) - float(exp))
        self.check(d <= tol, f"{label} got={got} exp={exp} diff={d} tol={tol}", kind="numeric")

    def tamper(self, name: str, validator: Any, mutated: Any) -> None:
        self.total += 1
        self.fail_closed += 1
        rejected = False
        try:
            validator(mutated)
        except Exception:
            rejected = True
        if not rejected:
            raise AssertionError(f"Fail-closed tamper not rejected: {name}")
        self.fail_closed_results[name] = True


# ---------------- independent math functions ----------------

def h2(p: float) -> float:
    p = float(p)
    if p < 0.0 or p > 1.0:
        raise ValueError("probability out of range")
    if p == 0.0 or p == 1.0:
        return 0.0
    return float(-p * math.log(p) - (1.0 - p) * math.log(1.0 - p))


def joint(t: float, u: float) -> np.ndarray:
    t, u = float(t), float(u)
    if not (0.5 < t < 0.75 and 0.5 < u < 0.75):
        raise ValueError("invalid t/u")
    out = np.zeros((2, 2, 2), dtype=np.float64)
    p0 = [[t, 0.75 - t], [0.75 - t, t - 0.5]]
    p1 = [[u - 0.5, 0.75 - u], [0.75 - u, u]]
    for x1 in (0, 1):
        for x2 in (0, 1):
            out[x1, x2, 0] = 0.5 * p0[x1][x2]
            out[x1, x2, 1] = 0.5 * p1[x1][x2]
    if abs(float(out.sum()) - 1.0) > 1e-14 or np.any(out <= 0):
        raise ValueError("invalid joint")
    return out


def cond_entropy(P: np.ndarray) -> float:
    px = P.sum(axis=2)
    total = 0.0
    for x1 in (0, 1):
        for x2 in (0, 1):
            p = float(P[x1, x2, 1] / px[x1, x2])
            total += float(px[x1, x2]) * h2(p)
    return float(total)


def symmetric_H(s: float) -> float:
    m = 2.0 * float(s) - 0.5
    if m <= 0.5:
        return 0.5 * LN2
    return float((m + 1.0) * LN2 - ((2.0 * m - 1.0) / 4.0) * math.log(2.0 * m - 1.0) - ((2.0 * m + 1.0) / 4.0) * math.log(2.0 * m + 1.0) + m * math.log(m))


def solve_s(target: float) -> float | None:
    lo, hi = 0.5, 0.75
    flo, fhi = symmetric_H(lo) - target, symmetric_H(hi) - target
    if not (flo < 0.0 < fhi):
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = symmetric_H(mid) - target
        if fm < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return 0.5 * (lo + hi)


def analytic_pid(Hc: float) -> dict[str, float]:
    hq = h2(0.25)
    R = LN2 - hq
    S = hq - Hc
    return {"R_nats": R, "U_cond_id_0_nats": 0.0, "U_cond_id_1_nats": 0.0, "S_nats": S, "I_P_X1X2_Y_nats": LN2 - Hc}


def log_odds_contrast(P: np.ndarray) -> float:
    px = P.sum(axis=2)
    p = P[:, :, 1] / px
    lg = lambda q: math.log(float(q) / (1.0 - float(q)))
    return lg(p[1, 1]) + lg(p[0, 0]) - lg(p[0, 1]) - lg(p[1, 0])


def mi_discrete(P2: np.ndarray) -> float:
    # 2D joint array
    a = P2.sum(axis=1)
    b = P2.sum(axis=0)
    outer = np.outer(a, b)
    return float(np.sum(rel_entr(P2, outer)))


def coi_components(P3: np.ndarray, Q3: np.ndarray) -> dict[str, float]:
    p_x1_y = P3.sum(axis=1)
    p_x2_y = P3.sum(axis=0)
    q_x1_y = Q3.sum(axis=1)
    q_x2_y = Q3.sum(axis=0)
    # Mutual informations for Q* PID
    I_X1 = mi_discrete(q_x1_y)
    I_X2 = mi_discrete(q_x2_y)
    I_XY = mi_discrete(Q3.transpose(2, 0, 1).reshape(Q3.shape[2], -1))
    R = I_X1 + I_X2 - I_XY
    # unique UI cond_id=1 -> unique X1 given X2; cond_id=0 -> unique X2 given X1
    def ui(cond: int) -> float:
        axis = 0 if cond == 0 else 1
        marg = Q3.sum(axis=(1, 2)) if cond == 0 else Q3.sum(axis=(0, 2))
        tot = 0.0
        for idx in range(Q3.shape[axis]):
            if marg[idx] <= 0:
                continue
            sl = Q3[idx, :, :] if cond == 0 else Q3[:, idx, :]
            tot += float(marg[idx]) * mi_discrete(sl / marg[idx])
        return float(tot)
    U0 = ui(0)
    U1 = ui(1)
    I_P = mi_discrete(P3.transpose(2, 0, 1).reshape(P3.shape[2], -1))
    I_Q = I_XY
    return {"R_nats": R, "U_cond_id_0_nats": U0, "U_cond_id_1_nats": U1, "S_nats": I_P - I_Q, "I_P_X1X2_Y_nats": I_P, "I_Q_X1X2_Y_nats": I_Q}


def pop_fit(P: np.ndarray, interaction: bool) -> dict[str, Any]:
    px = P.sum(axis=2)
    p1 = P[:, :, 1] / px
    cells = [(0, 0), (0, 1), (1, 0), (1, 1)]
    phi = []
    for x1, x2 in cells:
        z1, z2 = 2.0 * x1 - 1.0, 2.0 * x2 - 1.0
        phi.append([1.0, z1, z2, z1 * z2] if interaction else [1.0, z1, z2])
    phi = np.asarray(phi)
    pxv = px.reshape(4)
    pv = p1.reshape(4)
    Hc = cond_entropy(P)

    def fg(th):
        eta = phi @ th
        nll = float(np.sum(pxv * (pv * np.logaddexp(0.0, -eta) + (1.0 - pv) * np.logaddexp(0.0, eta))))
        q = expit(eta)
        g = phi.T @ (pxv * (q - pv))
        return nll, g

    res = minimize(lambda th: fg(th)[0], np.zeros(phi.shape[1]), method="L-BFGS-B", jac=lambda th: fg(th)[1], options={"gtol": 1e-12, "ftol": 1e-15, "maxiter": 1000, "maxls": 100})
    nll, g = fg(res.x)
    return {"nll": float(nll), "excess": float(nll - Hc), "theta": res.x.tolist(), "grad_inf": float(np.max(np.abs(g))), "Hc": Hc}


def exact_A(P: np.ndarray, n: int) -> float:
    px = P.sum(axis=2)
    masses = {(x1, x2, y): float(P[x1, x2, y]) for x1 in (0, 1) for x2 in (0, 1) for y in (0, 1)}
    mc = masses[(0, 0, 0)] + masses[(1, 1, 1)]
    mi = masses[(0, 0, 1)] + masses[(1, 1, 0)]
    off = 1.0 - mc - mi
    pdiag = float(px[0, 0] + px[1, 1])
    theta = mc / pdiag
    logpm = gammaln(n + 1.0) - gammaln(np.arange(n + 1) + 1.0) - gammaln(n - np.arange(n + 1) + 1.0) + xlogy(np.arange(n + 1), pdiag) + xlogy(n - np.arange(n + 1), 1.0 - pdiag)
    accp, accn = -np.inf, -np.inf
    for M in range(n + 1):
        lwM = float(logpm[M])
        if lwM == -np.inf:
            continue
        c = np.arange(M + 1)
        lw = lwM + (gammaln(M + 1.0) - gammaln(c + 1.0) - gammaln(M - c + 1.0) + xlogy(c, theta) + xlogy(M - c, 1.0 - theta))
        gp = -np.log((c + 1.0) / (M + 2.0))
        gn = -np.log((M - c + 1.0) / (M + 2.0))
        accp = logsumexp(np.concatenate([[accp], lw + np.log(gp)])) if M > 0 else logsumexp(lw + np.log(gp))
        accn = logsumexp(np.concatenate([[accn], lw + np.log(gn)])) if M > 0 else logsumexp(lw + np.log(gn))
    return float(off * LN2 + mc * math.exp(accp) + mi * math.exp(accn))


def exact_B(P: np.ndarray, n: int) -> float:
    px = P.sum(axis=2)
    p1 = P[:, :, 1] / px
    total = 0.0
    for x1 in (0, 1):
        for x2 in (0, 1):
            w = float(px[x1, x2])
            p = float(p1[x1, x2])
            accp, accn = -np.inf, -np.inf
            # Precompute log binomial for N~Bin(n,w)
            Ns = np.arange(n + 1)
            lwN_all = gammaln(n + 1.0) - gammaln(Ns + 1.0) - gammaln(n - Ns + 1.0) + xlogy(Ns, w) + xlogy(n - Ns, 1.0 - w)
            for N in range(n + 1):
                lwN = float(lwN_all[N])
                if lwN == -np.inf:
                    continue
                k = np.arange(N + 1)
                lw = lwN + (gammaln(N + 1.0) - gammaln(k + 1.0) - gammaln(N - k + 1.0) + xlogy(k, p) + xlogy(N - k, 1.0 - p))
                gp = -np.log((k + 1.0) / (N + 2.0))
                gn = -np.log((N - k + 1.0) / (N + 2.0))
                accp = logsumexp(np.concatenate([[accp], lw + np.log(gp)])) if N > 0 else logsumexp(lw + np.log(gp))
                accn = logsumexp(np.concatenate([[accn], lw + np.log(gn)])) if N > 0 else logsumexp(lw + np.log(gn))
            total += w * (p * math.exp(accp) + (1.0 - p) * math.exp(accn))
    return float(total)


def mc_nlls(P: np.ndarray, n: int, reps: int, seed: int) -> dict[str, float]:
    px = P.sum(axis=2)
    p1 = P[:, :, 1] / px
    masses = {(x1, x2, y): float(P[x1, x2, y]) for x1 in (0, 1) for x2 in (0, 1) for y in (0, 1)}
    mc = masses[(0, 0, 0)] + masses[(1, 1, 1)]
    mi = masses[(0, 0, 1)] + masses[(1, 1, 0)]
    off = 1.0 - mc - mi
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, P.reshape(-1), size=reps).reshape(reps, 2, 2, 2)
    C = draws[:, 0, 0, 0] + draws[:, 1, 1, 1]
    D = draws[:, 0, 0, 1] + draws[:, 1, 1, 0]
    theta = (C + 1.0) / (C + D + 2.0)
    rA = mc * (-np.log(theta)) + mi * (-np.log1p(-theta)) + off * LN2
    rB = np.zeros(reps)
    for x1 in (0, 1):
        for x2 in (0, 1):
            k = draws[:, x1, x2, 1].astype(float)
            N = draws[:, x1, x2, 0] + draws[:, x1, x2, 1]
            q = (k + 1.0) / (N + 2.0)
            rB += px[x1, x2] * (p1[x1, x2] * (-np.log(q)) + (1.0 - p1[x1, x2]) * (-np.log1p(-q)))
    mA, mB = float(rA.mean()), float(rB.mean())
    seA, seB = float(rA.std(ddof=1) / math.sqrt(reps)), float(rB.std(ddof=1) / math.sqrt(reps))
    diff = rB - rA
    return {"meanA": mA, "meanB": mB, "seA": seA, "seB": seB, "meanDiff": float(diff.mean()), "seDiff": float(diff.std(ddof=1) / math.sqrt(reps))}


def regret_bounds(vals: dict[str, Any]) -> dict[str, Any]:
    rAP, rBP = vals["P_A"], vals["P_B"]
    rAQ, rBQ = vals["Q_A"], vals["Q_B"]
    optP = "A" if rAP < rBP else "B"
    optQ = "A" if rAQ < rBQ else "B"
    dP, dQ = rBP - rAP, rBQ - rAQ
    regAP, regBP = max(0.0, -dP), max(0.0, dP)
    regAQ, regBQ = max(0.0, -dQ), max(0.0, dQ)
    detA = max(regAP, regAQ)
    detB = max(regBP, regBQ)
    aP, bP = regAP - regBP, regBP
    aQ, bQ = regAQ - regBQ, regBQ
    cands = [0.0, 1.0]
    den = aP - aQ
    if abs(den) > 1e-15:
        al = (bQ - bP) / den
        if 0.0 <= al <= 1.0:
            cands.append(float(al))
    best = None
    for al in cands:
        fP = aP * al + bP
        fQ = aQ * al + bQ
        val = max(fP, fQ)
        if best is None or val < best[0] - 1e-15:
            best = (val, al, fP, fQ)
    return {
        "optimal_P": optP, "optimal_Q": optQ, "reversal": optP != optQ,
        "det_minimax": float(min(detA, detB)), "rand_minimax": float(best[0]),
        "alpha_A": float(best[1]), "regret_P_equalizer": float(best[2]), "regret_Q_equalizer": float(best[3]),
        "dP": float(dP), "dQ": float(dQ),
    }


# ---------------- independent structural validators for tamper tests ----------------

def validate_scope(s: dict[str, Any]) -> None:
    if s.get("starting_head") != START_HEAD or s.get("worktree_clean_at_preflight") is not True:
        raise ValueError("scope head/clean")
    b = s.get("budgets", {})
    if float(b.get("cpu_core_hours", -1)) != 8.0 or float(b.get("gpu_hours", -1)) != 0.0 or int(b.get("additional_storage_bytes", -1)) != 1024 ** 3 or int(b.get("reference_source_transfer_bytes", -1)) != 50_000_000:
        raise ValueError("scope budgets")


def validate_config(cfg: dict[str, Any]) -> None:
    if cfg.get("synthetic_only") is not True or cfg.get("starting_head") != START_HEAD:
        raise ValueError("config synthetic/head")
    fut = cfg["future_correction_requirements_recorded_not_executed"]
    if fut.get("historical_a2p_prospective_protocol_modified_or_executed") is not False:
        raise ValueError("historical A2P protocol flag")
    c = cfg["part_c_practical_protocol"]
    if c.get("replicates_per_distribution_n") != 2000 or list(c.get("n_sizes", [])) != list(N_SIZES) or c.get("paired_between_learners") is not True:
        raise ValueError("config C design")
    if c["models"]["primary_lambda"] != 1.0 or c["models"]["secondary_sensitivity_lambdas"] != [0.1, 10.0]:
        raise ValueError("config lambdas")
    if "J_lambda(theta)=sum_i NLL_i(theta) + (lambda/2)*||slope_parameters||^2_2" not in c["models"]["objective"]:
        raise ValueError("config objective")
    if "stop before partial results are used to change experimental design" not in c["resource_estimate_and_stop_rule"]["if_design_exceeds_cap"]:
        raise ValueError("config stop rule")
    if ">=0.05" not in cfg["progression_rules_fixed_before_outcomes"]["1_population_matched_pid_nonidentifiability"] or ">=0.005" not in cfg["progression_rules_fixed_before_outcomes"]["3_ordinary_logistic_reversal"]:
        raise ValueError("config thresholds")
    if list(cfg["part_d_grid_protocol"]["grid_t"]) != list(GRID_T) or list(cfg["part_d_grid_protocol"]["grid_u"]) != list(GRID_U):
        raise ValueError("config grid")
    if not cfg.get("stop_boundary", "").startswith("STOP after A2-S1"):
        raise ValueError("config stop boundary")


def validate_math(r: dict[str, Any]) -> None:
    if r.get("status") != "A2S1_MATH_VERIFICATION_PASSED" or r.get("all_checks_passed") is not True or not all(r.get("checks", {}).values()):
        raise ValueError("math status/checks")
    if not (0.5 < float(r["primary_pair"]["s_root"]) < 0.75):
        raise ValueError("math root interval")
    if abs(float(r["root_verification"]["entropy_residual_nats"])) > 1e-12 or r["root_verification"].get("unique_root_proved") is not True:
        raise ValueError("math root residual")
    off = r["official_pid_verification"]
    if float(off["official_matched_profile_max_abs_diff_nats"]) > 1e-7:
        raise ValueError("official matched residual")
    for name, resid in off["analytic_residuals"].items():
        if float(resid["max_abs_diff_nats"]) > 1e-7:
            raise ValueError("official analytic residual")
    if abs(float(r["additive_verification"]["P_additive_fit"]["additive_excess_risk_nats"])) > 1e-10:
        raise ValueError("P additive excess")
    if float(r["additive_verification"]["Q_additive_fit"]["additive_excess_risk_nats"]) <= 0.05:
        raise ValueError("Q additive excess")
    if abs(float(r["additive_verification"]["P_additive_fit"]["theta_centered_zpm1"][1]) - float(r["additive_verification"]["P_additive_fit"]["theta_centered_zpm1"][2])) > 1e-10:
        raise ValueError("P symmetry")


def validate_analytical(r: dict[str, Any]) -> None:
    if r.get("status") != "A2S1_ANALYTICAL_REFERENCE_VERIFIED" or r.get("all_checks_passed") is not True or not all(r.get("checks", {}).values()):
        raise ValueError("analytical status/checks")
    if len(r.get("conditions", {})) != 12 or r.get("mc_reps_per_condition") != 1_000_000:
        raise ValueError("analytical conditions/reps")
    for key in ("P_n32", "Q_n32"):
        rec = r["conditions"][key]
        if "additional_symmetry_restriction" not in rec["exact_A_details"] or not rec["exact_A_details"]["additional_symmetry_restriction"]:
            raise ValueError("A symmetry restriction missing")
    for n, b in r["regret_bounds_by_n"].items():
        if float(b["deterministic_selector_worst_case_expected_regret_lower_bound_nats"]) < 0.0 or float(b["randomized_selector_worst_case_expected_regret_lower_bound_nats"]) < 0.0:
            raise ValueError("negative regret bound")
        if "observes only exact complete population BROJA PID profile" not in b.get("selector_information", ""):
            raise ValueError("selector information missing")
        if b["randomized_selector_worst_case_expected_regret_lower_bound_nats"] > b["deterministic_selector_worst_case_expected_regret_lower_bound_nats"] + 1e-12:
            raise ValueError("randomized bound exceeds deterministic")
    if not r.get("checks", {}).get("reversal_present_at_some_common_n"):
        raise ValueError("reversal flag false")


def validate_practical(r: dict[str, Any]) -> None:
    if r.get("status") != "A2S1_PRACTICAL_LOGISTIC_SIMULATION_COMPLETED" or r.get("all_checks_passed") is not True or not all(r.get("checks", {}).values()):
        raise ValueError("practical status/checks")
    if r.get("replicates") != 2000 or len(r.get("condition_records", {})) != 36:
        raise ValueError("practical reps/conditions")
    if r.get("frozen_config_sha256") != EXPECTED_CONFIG_SHA or r.get("frozen_config_canonical_sha256") != EXPECTED_CONFIG_CANON:
        raise ValueError("practical config hash")
    if not r.get("protocol_freeze_receipt_sha256"):
        raise ValueError("freeze link")
    for n in N_SIZES:
        pc = r["progression_criteria_by_n"][str(n)]
        # Recompute simultaneous interval exclusion flags consistency.
        pci = pc["simultaneous_ci_P"]
        qci = pc["simultaneous_ci_Q"]
        dp = float(pc["paired_mean_difference_P_B_minus_A_nats"])
        dq = float(pc["paired_mean_difference_Q_B_minus_A_nats"])
        if not (pci[0] <= dp <= pci[1] and qci[0] <= dq <= qci[1] and pci[0] < pci[1] and qci[0] < qci[1]):
            raise ValueError("CI ordering/contains mean")
        if pc["opposite_signs"] != bool((dp > 0 > dq) or (dp < 0 < dq)):
            raise ValueError("opposite sign flag")
        expected_met = bool(pc["opposite_signs"] and (pci[0] > 0 or pci[1] < 0) and (qci[0] > 0 or qci[1] < 0) and abs(dp) >= 0.005 and abs(dq) >= 0.005 and ((dp > 0 and pci[0] > 0) or (dp < 0 and pci[1] < 0)) and ((dq > 0 and qci[0] > 0) or (dq < 0 and qci[1] < 0)))
        if pc["primary_practical_progression_met_at_n"] != expected_met:
            raise ValueError("progression flag inconsistent")
    any_met = any(r["progression_criteria_by_n"][str(n)]["primary_practical_progression_met_at_n"] for n in N_SIZES)
    any_opp = any(r["progression_criteria_by_n"][str(n)]["opposite_signs"] for n in N_SIZES)
    expected_label = "ORDINARY_LOGISTIC_REVERSAL_ESTABLISHED" if any_met else ("ORDINARY_LOGISTIC_REVERSAL_INCONCLUSIVE" if any_opp else "ORDINARY_LOGISTIC_REVERSAL_REJECTED")
    if r["progression"] != expected_label:
        raise ValueError("progression label")
    ps = r["parity_summary"]
    if float(ps["max_obj_abs_diff"]) > 1e-9 or float(ps["max_param_abs_diff"]) > 1e-5 or float(ps["max_scipy_polished_grad_inf"]) > 1e-8 or float(ps["finite_difference_max_abs_grad_error"]) > 1e-5:
        raise ValueError("parity tolerance")
    if r.get("synthetic_only") is not True or r.get("gpu_hours") != 0.0:
        raise ValueError("synthetic/gpu")


def validate_grid(r: dict[str, Any]) -> None:
    if r.get("status") != "A2S1_GRID_VERIFICATION_COMPLETED" or r.get("all_checks_passed") is not True or not all(r.get("checks", {}).values()):
        raise ValueError("grid status/checks")
    specs = r.get("grid_specs", [])
    if len(specs) != 16 or r.get("grid_total_pairs") != 16 or r.get("valid_pairs_count") + r.get("infeasible_pairs_count") != 16:
        raise ValueError("grid counts")
    if r.get("distinct_valid_pairs_count", 0) < 2:
        raise ValueError("grid distinct valid pairs")
    prim = [s for s in specs if s.get("is_primary_pair")]
    if len(prim) != 1 or prim[0].get("feasible") is not True:
        raise ValueError("grid primary")
    if prim[0]["analytical_reference_finite_sample"].get("reused_primary_analytical_reference_results") is not True:
        raise ValueError("grid primary reuse")
    if abs(float(prim[0]["s_root"]) - 0.5261384521848657) > 1e-12:
        raise ValueError("grid primary root")
    for s in specs:
        if s.get("feasible") is False:
            if s.get("s_root") is not None or "outside bracket" not in s.get("infeasible_reason", ""):
                raise ValueError("infeasible root substitution")
        else:
            if not (0.5 < float(s["s_root"]) < 0.75):
                raise ValueError("grid root interval")
            if max(s["analytic_matched_profile_abs_diffs_nats"].values()) > 1e-13:
                raise ValueError("grid analytic matched mismatch")
            if float(s["P_additive_excess_risk_nats"]) > 1e-10:
                raise ValueError("grid P additive gap")
            if float(s["Q_additive_excess_risk_nats"]) <= 0.0:
                raise ValueError("grid Q gap")
            off = s.get("official_pid", {})
            if not off.get("official_solver_gates_ok") or float(off.get("official_matched_profile_max_abs_diff_nats", 9)) > 1e-7:
                raise ValueError("grid official pid")
            if not s["analytical_reference_finite_sample"].get("reused_primary_analytical_reference_results") and s["analytical_reference_finite_sample"].get("regret_bounds_by_n") is None:
                raise ValueError("grid finite reference")
    pg = float(prim[0]["additive_gap_Q_minus_P_nats"])
    if r.get("population_progression_met") != bool(pg >= 0.05 and r["distinct_valid_pairs_count"] >= 2):
        raise ValueError("grid population progression flag")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2S1_INDEPENDENT_REPLAY_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    rp = Replay()
    try:
        # 1. Self imports check.
        tree = ast.parse(Path(__file__).resolve().read_text(encoding="utf-8"))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    roots.add(a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                roots.add((node.module or "").split(".")[0])
        forbidden = roots & {"acmmm", "a2s1", "a2s2", "a2m", "a2l", "a2p", "a1e1c"}
        rp.check(not forbidden, "self_imports_clean")
        rp.check(forbidden == set(), "replay_zero_production_imports")

        # 2. Scope/config/receipts hashes and links.
        scope_path = stage / "receipts/a2s1_scope_preflight_v1.json"
        rp.check(scope_path.is_file(), "scope_exists")
        rp.check(sha_file(scope_path) == EXPECTED_SCOPE_SHA, "scope_hash")
        scope = json.loads(scope_path.read_text(encoding="utf-8"))
        validate_scope(scope)
        rp.check(True, "scope_validated")
        cfg_path = WORKTREE / "acmmm/paper_a/A2S1_FROZEN_EXPERIMENT_CONFIG.json"
        rp.check(cfg_path.is_file(), "config_exists")
        rp.check(sha_file(cfg_path) == EXPECTED_CONFIG_SHA, "config_file_hash")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        rp.check(canon(cfg) == EXPECTED_CONFIG_CANON, "config_canonical_hash")
        validate_config(cfg)
        rp.check(True, "config_validated")

        receipts = {}
        for name, exp in EXPECTED_RECEIPT_HASHES.items():
            p = PUBLIC_RECEIPT_DIR / name
            rp.check(p.is_file(), f"receipt_exists_{name}")
            rp.check(sha_file(p) == exp, f"receipt_hash_{name}")
            receipts[name] = json.loads(p.read_text(encoding="utf-8"))
        freeze = receipts["A2S1_PROTOCOL_FREEZE_RECEIPT.json"]
        math_receipt = receipts["A2S1_MATH_VERIFICATION_RECEIPT.json"]
        analytical = receipts["A2S1_ANALYTICAL_REFERENCE_RECEIPT.json"]
        practical = receipts["A2S1_PRACTICAL_SIMULATION_RECEIPT.json"]
        grid = receipts["A2S1_GRID_VERIFICATION_RECEIPT.json"]
        rp.check(freeze["public_config_sha256"] == EXPECTED_CONFIG_SHA and freeze["config_canonical_sha256"] == EXPECTED_CONFIG_CANON, "freeze_config_link")
        rp.check(math_receipt["scope_preflight_sha256"] == EXPECTED_SCOPE_SHA, "math_scope_link")
        rp.check(analytical["math_verification_receipt_sha256"] == EXPECTED_RECEIPT_HASHES["A2S1_MATH_VERIFICATION_RECEIPT.json"], "analytical_math_link")
        rp.check(practical["protocol_freeze_receipt_sha256"] == EXPECTED_RECEIPT_HASHES["A2S1_PROTOCOL_FREEZE_RECEIPT.json"], "practical_freeze_link")
        rp.check(practical["frozen_config_sha256"] == EXPECTED_CONFIG_SHA and practical["frozen_config_canonical_sha256"] == EXPECTED_CONFIG_CANON, "practical_config_link")
        rp.check(grid["protocol_freeze_receipt_sha256"] == EXPECTED_RECEIPT_HASHES["A2S1_PROTOCOL_FREEZE_RECEIPT.json"], "grid_freeze_link")
        rp.check(grid["frozen_config_sha256"] == EXPECTED_CONFIG_SHA, "grid_config_link")
        rp.check(grid["math_verification_receipt_sha256"] == EXPECTED_RECEIPT_HASHES["A2S1_MATH_VERIFICATION_RECEIPT.json"], "grid_math_link")
        rp.check(grid["analytical_reference_receipt_sha256"] == EXPECTED_RECEIPT_HASHES["A2S1_ANALYTICAL_REFERENCE_RECEIPT.json"], "grid_analytical_link")
        rp.check(grid["practical_simulation_receipt_sha256"] == EXPECTED_RECEIPT_HASHES["A2S1_PRACTICAL_SIMULATION_RECEIPT.json"], "grid_practical_link")
        for name, exp in EXPECTED_HISTORICAL.items():
            rp.check(sha_file(PUBLIC_RECEIPT_DIR / name) == exp, f"historical_hash_{name}")
        a2l = json.loads((PUBLIC_RECEIPT_DIR / "A2L_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
        rp.check(a2l["verification_summary"]["final_classification"] == "NOT_QUALIFIED" and a2l["verification_summary"]["gate_i_outcome_preserved"] == "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET" and a2l["verification_summary"]["gate_d_scientifically_established"] is False, "historical_decisions")

        # Validate real receipts structurally and make tamper copies.
        validate_math(math_receipt); validate_analytical(analytical); validate_practical(practical); validate_grid(grid)
        rp.check(True, "real_receipt_validators_passed")

        # 3. Independent Part A recomputation.
        Q = joint(0.53, 0.69)
        H_Q = cond_entropy(Q)
        s = solve_s(H_Q)
        rp.check(s is not None and 0.5 < s < 0.75, "independent_root_solved")
        assert s is not None
        rp.check(abs(s - 0.5261384521848657) <= 1e-12, "independent_root_near_expected")
        rp.close(s, float(math_receipt["primary_pair"]["s_root"]), 1e-12, "root_matches_receipt")
        P = joint(s, s)
        rp.close(H_Q, cond_entropy(P), 1e-12, "entropy_match_independent")
        # derivative positivity sampled
        dm = 0.5 * math.log((4 * (2 * s - 0.5) ** 2) / (4 * (2 * s - 0.5) ** 2 - 1))
        rp.check(dm > 0.0, "root_derivative_positive", "numeric")
        # Marginals identical.
        mP1, mP2 = P.sum(axis=1), P.sum(axis=0)
        mQ1, mQ2 = Q.sum(axis=1), Q.sum(axis=0)
        rp.check(np.max(np.abs(mP1 - mQ1)) <= 1e-14 and np.max(np.abs(mP2 - mQ2)) <= 1e-14, "marginals_equal_independent")
        ana = analytic_pid(H_Q)
        # Compare stored analytic component values.
        for name, P_or_Q in (("P_primary_symmetric", "P"), ("Q_primary_t0p53_u0p69", "Q")):
            rec = math_receipt["analytic_pid"][name]
            for k, v in ana.items():
                rp.close(float(rec[k]), float(v), 1e-12, f"analytic_{name}_{k}")
            # official values residual <=1e-7
            offv = math_receipt["official_pid_verification"]["official_component_values_nats"][name]
            for k in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats"):
                rp.close(float(offv[k]), float(ana[k]), 1e-7, f"official_vs_analytic_independent_{name}_{k}")
        rp.check(float(math_receipt["official_pid_verification"]["official_matched_profile_max_abs_diff_nats"]) <= 1e-7, "official_matched_residual_gate")
        # Verify official solver statuses.
        for name, chk in math_receipt["official_pid_verification"]["official_checks"].items():
            rp.check(chk["accepted_solver_valid"] and chk["scs_invoked_false"] and chk["both_solvers_optimal_and_constraints_ok"] and chk["solver_agreement_ok"] and chk["identity_error_nats"] <= 1e-5, f"official_pid_gates_{name}")
        # Verify official Q arrays feasibility/objective/components independently.
        off_npz = np.load(stage / "official_pid_v1/primary_pid_arrays_private_v1.npz")
        primary_pairs = [
            ("P_primary_symmetric", P, "pid_arrays__P_primary_symmetric__"),
            ("Q_primary_t0p53_u0p69", Q, "pid_arrays__Q_primary_t0p53_u0p69__"),
        ]
        for name, Pdist, prefix in primary_pairs:
            P_act = off_npz[prefix + "P_active"]
            Q_arr = off_npz[prefix + "Q_active"]
            rp.check(P_act.shape == (2, 2, 2) and Q_arr.shape == P_act.shape, f"off_array_shape_{name}")
            rp.check(abs(float(Q_arr.sum()) - 1.0) <= 1e-7 and float(Q_arr.min()) >= -1e-7, f"off_q_constraints_{name}")
            rp.check(float(np.max(np.abs(Q_arr.sum(axis=1) - P_act.sum(axis=1)))) <= 1e-5 and float(np.max(np.abs(Q_arr.sum(axis=0) - P_act.sum(axis=0)))) <= 1e-5, f"off_q_marginals_{name}")
            obj_val = float(np.sum(rel_entr(Q_arr, np.broadcast_to(Q_arr.mean(axis=2, keepdims=True), Q_arr.shape))))
            rp.close(obj_val, float(math_receipt["official_pid_verification"]["official_component_values_nats"][name]["objective_nats"]), 1e-7, f"off_obj_from_arrays_{name}")
            comps = coi_components(P_act, Q_arr)
            for k in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats"):
                rp.close(comps[k], float(ana[k]), 1e-7, f"off_components_from_arrays_{name}_{k}")
        # Additive risk independent fits.
        fitP = pop_fit(P, False)
        fitQ = pop_fit(Q, False)
        fitPB = pop_fit(P, True)
        fitQB = pop_fit(Q, True)
        rp.close(fitP["excess"], 0.0, 1e-9, "P_additive_excess_independent")
        rp.close(fitQ["excess"], float(math_receipt["additive_verification"]["Q_additive_fit"]["additive_excess_risk_nats"]), 1e-8, "Q_additive_excess_matches")
        rp.check(abs(fitQ["excess"] - 0.08629230697490003) <= 1e-8, "Q_additive_excess_approx_expected", "numeric")
        rp.check(abs(log_odds_contrast(P)) <= 1e-13 and abs(log_odds_contrast(Q)) > 1e-6, "additive_vs_nonadditive_contrast")
        rp.check(abs(log_odds_contrast(Q) - float(math_receipt["additive_verification"]["Q_log_odds_interaction_contrast_numeric"])) <= 1e-12, "Q_contrast_matches")
        rp.close(fitQB["nll"], cond_entropy(Q), 1e-9, "Q_interaction_attains_entropy")
        rp.close(fitPB["nll"], cond_entropy(P), 1e-9, "P_interaction_no_better")

        # 4. Independent Part B recomputation + independent MC replay.
        exact_store: dict[tuple[str, int], tuple[float, float]] = {}
        mc_reps = 100_000
        for idx, (dname, X) in enumerate((("P", P), ("Q", Q))):
            for n in N_SIZES:
                eA = exact_A(X, int(n))
                eB = exact_B(X, int(n))
                exact_store[(dname, int(n))] = (eA, eB)
                rec_key = f"{dname}_n{n}"
                rec = analytical["conditions"][rec_key]
                rp.close(eA, float(rec["exact_expected_nll_A_nats"]), 1e-8, f"exact_A_{rec_key}")
                rp.close(eB, float(rec["exact_expected_nll_B_nats"]), 1e-8, f"exact_B_{rec_key}")
                mc = mc_nlls(X, int(n), mc_reps, 777000 + 137 * idx + int(n))
                rp.check(abs(mc["meanA"] - eA) <= max(5.0 * mc["seA"], 1e-4) and abs(mc["meanA"] - eA) <= 1e-3, f"independent_mc_A_{rec_key}")
                rp.check(abs(mc["meanB"] - eB) <= max(5.0 * mc["seB"], 1e-4) and abs(mc["meanB"] - eB) <= 1e-3, f"independent_mc_B_{rec_key}")
        rp.close(exact_store[("P", 32)][0], 0.4278447400191366, 1e-9, "P_n32_A_expected"); rp.close(exact_store[("P", 32)][1], 0.46612697106540885, 1e-9, "P_n32_B_expected")
        rp.close(exact_store[("Q", 32)][0], 0.5153096936674016, 1e-9, "Q_n32_A_expected"); rp.close(exact_store[("Q", 32)][1], 0.4596681155355778, 1e-9, "Q_n32_B_expected")
        for n in N_SIZES:
            vals = {"P_A": exact_store[("P", n)][0], "P_B": exact_store[("P", n)][1], "Q_A": exact_store[("Q", n)][0], "Q_B": exact_store[("Q", n)][1]}
            rb = regret_bounds(vals)
            recb = analytical["regret_bounds_by_n"][f"n{n}"]
            rp.check(rb["optimal_P"] == recb["optimal_learner_P"] and rb["optimal_Q"] == recb["optimal_learner_Q"] and rb["reversal"] == recb["optimal_learner_reverses_across_P_Q"], f"regret_choices_n{n}")
            rp.close(rb["det_minimax"], float(recb["deterministic_selector_worst_case_expected_regret_lower_bound_nats"]), 1e-11, f"det_regret_n{n}")
            rp.close(rb["rand_minimax"], float(recb["randomized_selector_worst_case_expected_regret_lower_bound_nats"]), 1e-11, f"rand_regret_n{n}")
            rp.close(float(rb["alpha_A"]), float(recb["randomized_selector_probability_on_A_equalizer"]), 1e-10, f"alpha_regret_n{n}")

        # 5. Independent Part C verification.
        risks_npz = np.load(stage / "practical_v1/practical_risks_thetas_private_v1.npz")
        # Design matrices independent.
        cells = [(0, 0), (0, 1), (1, 0), (1, 1)]
        phiA = np.array([[1.0, 2.0 * x1 - 1.0, 2.0 * x2 - 1.0] for x1, x2 in cells])
        phiB = np.array([[1.0, 2.0 * x1 - 1.0, 2.0 * x2 - 1.0, (2.0 * x1 - 1.0) * (2.0 * x2 - 1.0)] for x1, x2 in cells])
        lambdas = {"primary": 1.0, "sens_0p1": 0.1, "sens_10": 10.0}
        max_grad_all = 0.0
        max_hess_violation = 0.0
        counts_cache: dict[tuple[str, int], np.ndarray] = {}
        for dist_idx, (dname, X) in enumerate((("P", P), ("Q", Q))):
            px = X.sum(axis=2).reshape(4)
            p1 = (X[:, :, 1] / X.sum(axis=2)).reshape(4)
            for n in N_SIZES:
                seed = 20261220 + 10000 * dist_idx + int(n)
                rng = np.random.default_rng(seed)
                counts_flat = rng.multinomial(int(n), X.reshape(-1), size=2000)
                counts = counts_flat.astype(np.int64).reshape(2000, 2, 2, 2)
                counts_cache[(dname, int(n))] = counts_flat.copy()
                rp.check(hashlib.sha256(counts.tobytes()).hexdigest() == practical["draw_hashes"][f"{dname}_n{n}"], f"draw_hash_{dname}_n{n}")
                for lam_tag, lam in lambdas.items():
                    key = f"{dname}_n{n}_{lam_tag}"
                    pub_rec = practical["condition_records"][key]
                    for model, phi in (("A", phiA), ("B", phiB)):
                        theta = risks_npz[f"theta__{key}__{model}"]
                        rp.check(theta.shape == (2000, phi.shape[1]), f"theta_shape_{key}_{model}")
                        c4 = counts.reshape(2000, 4, 2).astype(np.float64)
                        # Fallback detection: single class total n1==0 or n0==0.
                        tot1 = c4[:, :, 1].sum(axis=1)
                        tot0 = c4[:, :, 0].sum(axis=1)
                        is_fb = (tot1 == 0.0) | (tot0 == 0.0)
                        rp.check(int(is_fb.sum()) == int(pub_rec[f"fallback_count_{model}"]), f"fallback_count_{key}_{model}")
                        if np.any(is_fb):
                            fb_expected = np.zeros_like(theta[is_fb])
                            fb_expected[:, 0] = np.log((tot1[is_fb] + 1.0) / (tot0[is_fb] + 1.0))
                            rp.check(float(np.max(np.abs(theta[is_fb] - fb_expected))) <= 1e-14, f"fallback_theta_{key}_{model}")
                        nf = ~is_fb
                        if np.any(nf):
                            th = theta[nf]
                            cn = c4[nf]
                            eta = th @ phi.T  # (R,4)
                            q = expit(eta)
                            ncell = cn.sum(axis=2)  # (R,4)
                            # Gradient per draw: phi^T (ncell*q - n_y1) + lam*theta[1:]
                            resid = ncell * q - cn[:, :, 1]
                            grad = resid @ phi  # (R,p)
                            grad[:, 1:] += lam * th[:, 1:]
                            mg = float(np.max(np.abs(grad)))
                            max_grad_all = max(max_grad_all, mg)
                            rp.check(mg <= 1e-8, f"gradient_bound_{key}_{model} max={mg}", "numeric")
                            # Hessian positive definite check via batch 4x4/p x p eigen; chunk to keep memory modest.
                            # H = phi^T diag(ncell q(1-q)) phi + lam I on slopes
                            w = ncell * q * (1.0 - q)
                            H = np.einsum("rx,xi,xj->rij", w, phi, phi)
                            H[:, 1:, 1:] += lam * np.eye(phi.shape[1] - 1)[None, :, :]
                            eig = np.linalg.eigvalsh(H)
                            min_eig = float(np.min(eig))
                            max_hess_violation = max(max_hess_violation, max(0.0, -min_eig))
                            rp.check(min_eig > 0.0, f"hessian_pd_{key}_{model} min={min_eig}", "numeric")
                        # Recompute population risks from theta.
                        eta_all = theta @ phi.T
                        risk = (px[None, :] * (p1[None, :] * np.logaddexp(0.0, -eta_all) + (1.0 - p1[None, :]) * np.logaddexp(0.0, eta_all))).sum(axis=1)
                        stored = risks_npz[f"risks__{key}__{model}"]
                        rp.close(float(np.max(np.abs(risk - stored))), 0.0, 1e-12, f"risk_array_matches_{key}_{model}")
                        mean = float(risk.mean()); se = float(risk.std(ddof=1) / math.sqrt(2000))
                        rp.close(mean, float(pub_rec[f"mean_risk_{model}_nats"]), 1e-10, f"mean_risk_{key}_{model}")
                        rp.close(se, float(pub_rec[f"se_risk_{model}_nats"]), 1e-10, f"se_risk_{key}_{model}")
                    rA = risks_npz[f"risks__{key}__A"]; rB = risks_npz[f"risks__{key}__B"]
                    d = rB - rA
                    md = float(d.mean()); sed = float(d.std(ddof=1) / math.sqrt(2000))
                    rp.close(md, float(pub_rec["paired_mean_difference_B_minus_A_nats"]), 1e-10, f"paired_diff_{key}")
                    rp.close(sed, float(pub_rec["paired_se_difference_nats"]), 1e-10, f"paired_se_{key}")
                    crit_ind = float(student_t.ppf(0.975, 1999))
                    rp.close(float(pub_rec["individual_95_ci_difference_nats"][0]), md - crit_ind * sed, 1e-9, f"ind_ci_lo_{key}")
                    rp.close(float(pub_rec["individual_95_ci_difference_nats"][1]), md + crit_ind * sed, 1e-9, f"ind_ci_hi_{key}")
                    fam = 12 if lam_tag == "primary" else 24
                    crit_s = float(student_t.ppf(1.0 - 0.05 / (2.0 * fam), 1999))
                    rp.close(float(pub_rec["simultaneous_95_ci_difference_nats"][0]), md - crit_s * sed, 1e-9, f"sim_ci_lo_{key}")
                    rp.close(float(pub_rec["simultaneous_95_ci_difference_nats"][1]), md + crit_s * sed, 1e-9, f"sim_ci_hi_{key}")
        rp.check(max_grad_all <= 1e-8, "all_practical_gradients_verified")
        rp.check(max_hess_violation == 0.0, "all_practical_hessians_pd")
        # Recompute primary progression criteria and label from public means.
        any_met = False; any_opp = False
        for n in N_SIZES:
            dp = float(practical["condition_records"][f"P_n{n}_primary"]["paired_mean_difference_B_minus_A_nats"])
            dq = float(practical["condition_records"][f"Q_n{n}_primary"]["paired_mean_difference_B_minus_A_nats"])
            pci = practical["condition_records"][f"P_n{n}_primary"]["simultaneous_95_ci_difference_nats"]
            qci = practical["condition_records"][f"Q_n{n}_primary"]["simultaneous_95_ci_difference_nats"]
            opp = bool((dp > 0 > dq) or (dp < 0 < dq))
            any_opp = any_opp or opp
            met = bool(opp and (pci[0] > 0 if dp > 0 else pci[1] < 0) and (qci[1] < 0 if dq < 0 else qci[0] > 0) and abs(dp) >= 0.005 and abs(dq) >= 0.005)
            any_met = any_met or met
            rp.check(met == practical["progression_criteria_by_n"][str(n)]["primary_practical_progression_met_at_n"], f"progression_criteria_recomputed_n{n}")
        expected_label = "ORDINARY_LOGISTIC_REVERSAL_ESTABLISHED" if any_met else ("ORDINARY_LOGISTIC_REVERSAL_INCONCLUSIVE" if any_opp else "ORDINARY_LOGISTIC_REVERSAL_REJECTED")
        rp.check(practical["progression"] == expected_label, "progression_label_recomputed")
        # Reversal frequency recomputed from risk arrays.
        for n in N_SIZES:
            pA = risks_npz[f"risks__P_n{n}_primary__A"]; pB = risks_npz[f"risks__P_n{n}_primary__B"]
            qA = risks_npz[f"risks__Q_n{n}_primary__A"]; qB = risks_npz[f"risks__Q_n{n}_primary__B"]
            abP = pA < pB; bbQ = qA > qB
            rec = practical["reversal_frequency_by_n"][str(n)]
            rp.close(float(np.mean(abP & bbQ)), float(rec["reversal_fraction_A_better_P_and_B_better_Q"]), 1e-12, f"reversal_freq_n{n}")
            rp.check(int(np.sum(abP & bbQ)) == int(rec["reversal_count_primary_orientation"]), f"reversal_count_n{n}")
        # Expected selection regret recomputed from public means.
        for n in N_SIZES:
            dp = float(practical["condition_records"][f"P_n{n}_primary"]["paired_mean_difference_B_minus_A_nats"])
            dq = float(practical["condition_records"][f"Q_n{n}_primary"]["paired_mean_difference_B_minus_A_nats"])
            rb = regret_bounds({"P_A": 0.0, "P_B": dp, "Q_A": 0.0, "Q_B": dq})
            # Use direct formulas without baseline shift: regret depends only gaps; rb with A=0 correct.
            rec = practical["expected_selection_regret_by_n"][str(n)]
            rp.close(rb["det_minimax"], float(rec["deterministic_minimax_worst_case_regret"]), 1e-12, f"practical_det_regret_n{n}")
            rp.close(rb["rand_minimax"], float(rec["randomized_minimax_worst_case_regret"]), 1e-12, f"practical_rand_regret_n{n}")
            rp.close(rb["alpha_A"], float(rec["randomized_minimax_alpha_on_A"]), 1e-12, f"practical_alpha_regret_n{n}")
        # Parity summary tolerance checks.
        ps = practical["parity_summary"]
        rp.check(ps["n_representative_fits_checked"] >= 500 and ps["max_obj_abs_diff"] <= 1e-9 and ps["max_param_abs_diff"] <= 1e-5 and ps["max_scipy_polished_grad_inf"] <= 1e-8 and ps["finite_difference_max_abs_grad_error"] <= 1e-5, "practical_parity_summary_checks")
        rp.check(all(practical["controls"].values()), "practical_controls_all_true")

        # 6. Independent Part D verification.
        grid_npz = np.load(stage / "grid_v1/official_grid_pid/grid_pid_arrays_private_v1.npz")
        valid_specs = [sp for sp in grid["grid_specs"] if sp["feasible"]]
        rp.check(len(grid["grid_specs"]) == 16 and len(valid_specs) == grid["valid_pairs_count"] and grid["infeasible_pairs_count"] == 16 - len(valid_specs), "grid_counts")
        # Recompute finite-sample analytical values for all pairs (including non-primary; primary reuse verify against recompute too).
        for sp in grid["grid_specs"]:
            if not sp["feasible"]:
                rp.check(sp["s_root"] is None, "grid_infeasible_root_none")
                continue
            key = sp["pair_key"]
            t, u = float(sp["t"]), float(sp["u"])
            Qg = joint(t, u)
            Hg = cond_entropy(Qg)
            sg = solve_s(Hg)
            rp.check(sg is not None, f"grid_root_recomputed_{key}")
            assert sg is not None
            rp.close(sg, float(sp["s_root"]), 1e-12, f"grid_root_matches_{key}")
            Pg = joint(sg, sg)
            # analytic matched equality
            anaP = analytic_pid(cond_entropy(Pg)); anaQ = analytic_pid(cond_entropy(Qg))
            for k in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats"):
                rp.close(anaP[k], anaQ[k], 1e-12, f"grid_analytic_eq_{key}_{k}")
            # Independent additive Q excess fit and P contrast.
            fQg = pop_fit(Qg, False)
            fPg = pop_fit(Pg, False)
            rp.check(fQg["excess"] > 0.0 and abs(fPg["excess"]) <= 1e-9, f"grid_additive_gaps_{key}")
            rp.close(fQg["excess"], float(sp["Q_additive_excess_risk_nats"]), 1e-8, f"grid_Q_gap_matches_{key}")
            rp.check(abs(log_odds_contrast(Pg)) <= 1e-13 and abs(log_odds_contrast(Qg)) > 1e-6, f"grid_contrasts_{key}")
            # Recompute all exact analytical-reference expected NLLs and regret/reversal flags.
            finite_rec = sp["analytical_reference_finite_sample"]
            for n in N_SIZES:
                pA = exact_A(Pg, int(n)); pB = exact_B(Pg, int(n))
                qA = exact_A(Qg, int(n)); qB = exact_B(Qg, int(n))
                p_rec = finite_rec["conditions"][f"n{n}"]
                q_rec = finite_rec["Q_conditions"][f"n{n}"]
                rp.close(pA, float(p_rec["exact_expected_nll_A_nats"]), 1e-8, f"grid_P_A_{key}_n{n}")
                rp.close(pB, float(p_rec["exact_expected_nll_B_nats"]), 1e-8, f"grid_P_B_{key}_n{n}")
                rp.close(qA, float(q_rec["exact_expected_nll_A_nats"]), 1e-8, f"grid_Q_A_{key}_n{n}")
                rp.close(qB, float(q_rec["exact_expected_nll_B_nats"]), 1e-8, f"grid_Q_B_{key}_n{n}")
                if "regret_bounds_by_n" in finite_rec:
                    rb = regret_bounds({"P_A": pA, "P_B": pB, "Q_A": qA, "Q_B": qB})
                    rrec = finite_rec["regret_bounds_by_n"][f"n{n}"]
                    rp.check(rb["reversal"] == rrec["optimal_learner_reverses_across_P_Q"], f"grid_grid_reversal_{key}_n{n}")
                    if "deterministic_minimax_worst_case_expected_regret_nats" in rrec:
                        exp_det = float(rrec["deterministic_minimax_worst_case_expected_regret_nats"])
                    else:
                        exp_det = float(rrec["deterministic_selector_worst_case_expected_regret_lower_bound_nats"])
                    rp.close(rb["det_minimax"], exp_det, 1e-11, f"grid_grid_det_regret_{key}_n{n}")
            # Verify official arrays for P and Q.
            for suffix in ("P", "Q"):
                name = f"{key}__{suffix}"
                pref = f"pid_arrays__{name}__"
                P_act = grid_npz[pref + "P_active"]
                Q_arr = grid_npz[pref + "Q_active"]
                rp.check(abs(float(Q_arr.sum()) - 1.0) <= 1e-7 and float(Q_arr.min()) >= -1e-7, f"grid_off_constraints_{name}")
                rp.check(float(np.max(np.abs(Q_arr.sum(axis=1) - P_act.sum(axis=1)))) <= 1e-5 and float(np.max(np.abs(Q_arr.sum(axis=0) - P_act.sum(axis=0)))) <= 1e-5, f"grid_off_marginals_{name}")
                off_pub = sp["official_pid"][f"official_{suffix}_components_nats"]
                objv = float(np.sum(rel_entr(Q_arr, np.broadcast_to(Q_arr.mean(axis=2, keepdims=True), Q_arr.shape))))
                comps = coi_components(P_act, Q_arr)
                ana_use = anaP if suffix == "P" else anaQ
                for k in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats"):
                    rp.close(comps[k], float(ana_use[k]), 1e-7, f"grid_off_vs_analytic_{name}_{k}")
                rp.check(sp["official_pid"]["official_solver_gates_ok"] is True, f"grid_off_solver_gate_{key}")
                rp.check(float(sp["official_pid"]["official_matched_profile_max_abs_diff_nats"]) <= 1e-7, f"grid_off_matched_residual_{key}")
        # Recompute population progression flag.
        prim = [sp for sp in grid["grid_specs"] if sp["is_primary_pair"]][0]
        prim_gap = float(prim["additive_gap_Q_minus_P_nats"])
        expected_pop_prog = bool(prim_gap >= 0.05 and len(valid_specs) >= 2 and max(prim["analytic_matched_profile_abs_diffs_nats"].values()) <= 1e-7)
        rp.check(grid["population_progression_met"] == expected_pop_prog and expected_pop_prog is True, "population_progression_recomputed")
        rp.check(prim["analytical_reference_finite_sample"]["reused_primary_analytical_reference_results"] is True, "primary_grid_reused_recomputed")

        # 7. Fail-closed tamper tests.
        # Scope/config/math_receipt/analytical/practical/grid mutations.
        sm = copy.deepcopy(scope); sm["budgets"]["cpu_core_hours"] = 100.0; rp.tamper("scope_cpu_cap_tamper", validate_scope, sm)
        sm = copy.deepcopy(scope); sm["starting_head"] = "0" * 40; rp.tamper("scope_head_tamper", validate_scope, sm)
        sm = copy.deepcopy(scope); sm["worktree_clean_at_preflight"] = False; rp.tamper("scope_clean_tamper", validate_scope, sm)
        cm = copy.deepcopy(cfg); cm["synthetic_only"] = False; rp.tamper("config_synthetic_false", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["future_correction_requirements_recorded_not_executed"]["historical_a2p_prospective_protocol_modified_or_executed"] = True; rp.tamper("config_historical_a2p_executed", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["part_c_practical_protocol"]["models"]["primary_lambda"] = 2.0; rp.tamper("config_lambda_changed", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["progression_rules_fixed_before_outcomes"]["3_ordinary_logistic_reversal"] = "thresholds changed"; rp.tamper("config_progression_threshold_removed", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["part_c_practical_protocol"]["models"]["objective"] = "unregularized"; rp.tamper("config_objective_changed", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["part_d_grid_protocol"]["grid_t"] = [0.5, 0.6]; rp.tamper("config_grid_changed", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["stop_boundary"] = "Continue A2-S2"; rp.tamper("config_stop_removed", validate_config, cm)

        mm = copy.deepcopy(math_receipt); mm["status"] = "FAILED"; rp.tamper("math_status_false", validate_math, mm)
        mm = copy.deepcopy(math_receipt); mm["primary_pair"]["s_root"] = 0.75; rp.tamper("math_root_endpoint", validate_math, mm)
        mm = copy.deepcopy(math_receipt); mm["root_verification"]["entropy_residual_nats"] = 1e-6; rp.tamper("math_root_residual", validate_math, mm)
        mm = copy.deepcopy(math_receipt); mm["official_pid_verification"]["official_matched_profile_max_abs_diff_nats"] = 1e-5; rp.tamper("math_official_matched_residual", validate_math, mm)
        mm = copy.deepcopy(math_receipt); first_name = next(iter(mm["official_pid_verification"]["analytic_residuals"])); mm["official_pid_verification"]["analytic_residuals"][first_name]["max_abs_diff_nats"] = 1e-4; rp.tamper("math_official_analytic_residual", validate_math, mm)
        mm = copy.deepcopy(math_receipt); mm["additive_verification"]["P_additive_fit"]["additive_excess_risk_nats"] = 0.01; rp.tamper("math_P_additive_nonzero", validate_math, mm)
        mm = copy.deepcopy(math_receipt); mm["additive_verification"]["Q_additive_fit"]["additive_excess_risk_nats"] = 0.001; rp.tamper("math_Q_gap_too_small", validate_math, mm)
        mm = copy.deepcopy(math_receipt); mm["additive_verification"]["P_additive_fit"]["theta_centered_zpm1"][1] += 0.1; rp.tamper("math_P_symmetry_broken", validate_math, mm)

        am = copy.deepcopy(analytical); am["status"] = "FAILED"; rp.tamper("analytical_status_false", validate_analytical, am)
        am = copy.deepcopy(analytical); am["mc_reps_per_condition"] = 10; rp.tamper("analytical_mc_reps_changed", validate_analytical, am)
        am = copy.deepcopy(analytical); am["conditions"]["P_n32"]["exact_A_details"]["additional_symmetry_restriction"] = ""; rp.tamper("analytical_A_restriction_removed", validate_analytical, am)
        am = copy.deepcopy(analytical); firstn = next(iter(am["regret_bounds_by_n"])); am["regret_bounds_by_n"][firstn]["deterministic_selector_worst_case_expected_regret_lower_bound_nats"] = -0.1; rp.tamper("analytical_negative_regret", validate_analytical, am)
        am = copy.deepcopy(analytical); am["regret_bounds_by_n"][firstn]["selector_information"] = "observes raw samples"; rp.tamper("analytical_selector_information_overclaim", validate_analytical, am)
        am = copy.deepcopy(analytical); am["checks"]["reversal_present_at_some_common_n"] = False; rp.tamper("analytical_reversal_flag_false", validate_analytical, am)

        pm = copy.deepcopy(practical); pm["status"] = "FAILED"; rp.tamper("practical_status_false", validate_practical, pm)
        pm = copy.deepcopy(practical); pm["replicates"] = 1000; rp.tamper("practical_reps_changed", validate_practical, pm)
        pm = copy.deepcopy(practical); pm["frozen_config_sha256"] = "0" * 64; rp.tamper("practical_config_hash_tamper", validate_practical, pm)
        pm = copy.deepcopy(practical); p32 = pm["progression_criteria_by_n"]["32"]; p32["paired_mean_difference_P_B_minus_A_nats"] = 0.0; p32["simultaneous_ci_P"] = [-1.0, 1.0]; rp.tamper("practical_progression_tampered", validate_practical, pm)
        pm = copy.deepcopy(practical); pm["progression"] = "ORDINARY_LOGISTIC_REVERSAL_REJECTED"; rp.tamper("practical_progression_label_tamper", validate_practical, pm)
        pm = copy.deepcopy(practical); pm["progression_criteria_by_n"]["32"]["simultaneous_ci_P"] = [0.02, 0.03]; rp.tamper("practical_CI_inconsistent", validate_practical, pm)
        pm = copy.deepcopy(practical); pm["progression_criteria_by_n"]["32"]["opposite_signs"] = False; rp.tamper("practical_opposite_flag_inconsistent", validate_practical, pm)
        pm = copy.deepcopy(practical); pm["parity_summary"]["max_scipy_polished_grad_inf"] = 1e-3; rp.tamper("practical_parity_grad_failure", validate_practical, pm)
        pm = copy.deepcopy(practical); pm["gpu_hours"] = 1.0; rp.tamper("practical_gpu_nonzero", validate_practical, pm)

        gm = copy.deepcopy(grid); gm["status"] = "FAILED"; rp.tamper("grid_status_false", validate_grid, gm)
        gm = copy.deepcopy(grid); gm["grid_total_pairs"] = 15; rp.tamper("grid_total_pairs_tamper", validate_grid, gm)
        gm = copy.deepcopy(grid); gm["distinct_valid_pairs_count"] = 1; rp.tamper("grid_distinct_pairs_tamper", validate_grid, gm)
        gm = copy.deepcopy(grid); gm["grid_specs"][0]["feasible"] = False; gm["grid_specs"][0]["s_root"] = 0.53; gm["grid_specs"][0]["infeasible_reason"] = ""; rp.tamper("grid_infeasible_substitution", validate_grid, gm)
        gm = copy.deepcopy(grid); prim_spec = [x for x in gm["grid_specs"] if x["is_primary_pair"]][0]; prim_spec["analytical_reference_finite_sample"]["reused_primary_analytical_reference_results"] = False; rp.tamper("grid_primary_reuse_tamper", validate_grid, gm)
        gm = copy.deepcopy(grid); gm["grid_specs"][1]["analytic_matched_profile_abs_diffs_nats"]["S_nats"] = 1e-5; rp.tamper("grid_analytic_residual_tamper", validate_grid, gm)
        gm = copy.deepcopy(grid); gm["grid_specs"][1]["Q_additive_excess_risk_nats"] = 0.0; rp.tamper("grid_Q_gap_zero_tamper", validate_grid, gm)
        gm = copy.deepcopy(grid); gm["grid_specs"][1]["P_additive_excess_risk_nats"] = 0.01; rp.tamper("grid_P_gap_nonzero_tamper", validate_grid, gm)
        gm = copy.deepcopy(grid); gm["grid_specs"][1]["official_pid"]["official_solver_gates_ok"] = False; rp.tamper("grid_official_solver_gate_tamper", validate_grid, gm)
        gm = copy.deepcopy(grid); prim_spec2 = [x for x in gm["grid_specs"] if x["is_primary_pair"]][0]; prim_spec2["additive_gap_Q_minus_P_nats"] = 0.01; rp.tamper("grid_population_progression_tamper", validate_grid, gm)

        # Final classification/progression recommendation.
        population_progression = bool(grid["population_progression_met"]) and bool(math_receipt["all_checks_passed"])
        symmetry_reversal = bool(analytical["checks"]["reversal_present_at_some_common_n"])
        practical_progression = practical["progression"]
        classification = "POPULATION_NONIDENTIFIABILITY_AND_SYMMETRY_REVERSAL_AND_PRACTICAL_REVERSAL_ESTABLISHED" if (population_progression and symmetry_reversal and practical_progression == "ORDINARY_LOGISTIC_REVERSAL_ESTABLISHED") else "MIXED_OR_PARTIAL_RESULTS"
        rp.check(classification.startswith("POPULATION_NONIDENTIFIABILITY_AND"), "progression_recommendation_recomputed")
        rp.check(practical["progression"] == "ORDINARY_LOGISTIC_REVERSAL_ESTABLISHED", "practical_reversal_established_recomputed")
        rp.check(population_progression is True and symmetry_reversal is True, "population_and_symmetry_progression_recomputed")

        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        result = {
            "schema_version": "paper_a_a2s1_independent_replay_receipt_v1",
            "status": "VERIFIED",
            "date": "2026-12-20",
            "starting_head": START_HEAD,
            "replay_zero_production_imports": True,
            "import_roots": sorted(roots),
            "all_checks_passed": True,
            "total_checks": rp.total,
            "provenance_checks": rp.provenance,
            "numeric_checks": rp.numeric,
            "fail_closed_checks": rp.fail_closed,
            "fail_closed_results": rp.fail_closed_results,
            "population_progression_established": population_progression,
            "population_additive_gap_primary_nats": float(prim["additive_gap_Q_minus_P_nats"]),
            "symmetry_constrained_finite_sample_reversal_established": symmetry_reversal,
            "ordinary_logistic_reversal_status": practical["progression"],
            "grid_valid_pairs_count": int(grid["valid_pairs_count"]),
            "grid_infeasible_pairs_count": int(grid["infeasible_pairs_count"]),
            "grid_primary_reused": bool(prim["analytical_reference_finite_sample"]["reused_primary_analytical_reference_results"]),
            "historical_gate_decisions_preserved": True,
            "a2l_not_qualified_preserved": True,
            "gate_i_outcome_preserved": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "gate_d_scientifically_established": False,
            "a2m_classification_preserved": "PARTIALLY_READY",
            "a2h_classification_preserved": "PARTIALLY_READY",
            "classification": classification,
            "synthetic_only": True,
            "no_real_data_checkpoints_gpu_or_historical_protocol_execution": True,
            "gpu_hours": 0.0,
            "max_practical_gradient_inf": float(max_grad_all),
            "max_practical_hessian_violation": float(max_hess_violation),
            "independent_mc_reps_per_condition": int(mc_reps),
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
        }
        out = Path(args.public_receipt)
        if out.exists():
            raise FileExistsError("Refusing to overwrite A2-S1 independent replay receipt")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        log = stage / "logs_v1"
        log.mkdir(parents=True, exist_ok=True)
        n = 1
        while (log / f"a2s1_independent_replay_formal_run__v{n:04d}.log").exists():
            n += 1
        lp = log / f"a2s1_independent_replay_formal_run__v{n:04d}.log"
        lp.write_text(json.dumps({
            "status": "VERIFIED",
            "total_checks": rp.total,
            "provenance_checks": rp.provenance,
            "numeric_checks": rp.numeric,
            "fail_closed_checks": rp.fail_closed,
            "classification": classification,
            "public_receipt_sha256": sha_file(out),
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
        }, indent=2), encoding="utf-8")
        print(json.dumps({
            "status": "VERIFIED",
            "total_checks": rp.total,
            "provenance_checks": rp.provenance,
            "numeric_checks": rp.numeric,
            "fail_closed_checks": rp.fail_closed,
            "classification": classification,
            "public_receipt_sha256": sha_file(out),
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
            "log": str(lp),
        }, indent=2))
    except Exception:
        try:
            log = stage / "logs_v1"
            log.mkdir(parents=True, exist_ok=True)
            n = 1
            while (log / f"a2s1_independent_replay_failed__v{n:04d}.log").exists():
                n += 1
            (log / f"a2s1_independent_replay_failed__v{n:04d}.log").write_text(traceback.format_exc(), encoding="utf-8")
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()

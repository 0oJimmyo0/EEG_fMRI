"""A2-S2 Task 4 independent zero-production-import replay and verification.

Imports only stdlib + NumPy/SciPy. Independently reconstructs all 144 conditions
and draws, refits penalized models, recomputes Task1 formulas/controls, selector
choices/risks/regret, aggregates/uncertainty/runtime/progression, and rejects
mutated receipts/configs. Synthetic-only.
"""

from __future__ import annotations

import argparse
import ast
import collections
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
from scipy.special import expit
from scipy.stats import chi2, norm

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s2")
START_HEAD = "9d6c3e254d1071ff1d7c67625edb0b81c76560fc"
EXPECTED_SCOPE_SHA = "f45b9bdcee124512ab3e45716a2f49f87c574de2c0477e028faba9b1d077cd61"
EXPECTED_CONFIG_SHA = "bb9048152b9d12b3a322a5e1595f1f21a058ab27b5dbee88d25561c1bbeec3c9"
EXPECTED_CONFIG_CANON = "e0ff15c245e53e3acef20d146f9c6ecfd120cc3eddeddc0c0acd349b4f0c9372"
EXPECTED_FREEZE_SHA = "52d6a7398cd9d9539c0aef5aea30f0b962c3ea819e38c8a6fad5480c225e5405"
EXPECTED_MATH_SHA = "45e3620a54488fca8d46589ad023ee47328e7451959d8d53e036dbd909cf1aef"
EXPECTED_PROSPECTIVE_SHA = "0bdd8176d61bbe66a840f9dbba0cbbbfc5daca72b30bfa7fb6e769aebfd0c60b"
EXPECTED_A2S1_FINAL_SHA = "3ae400c3ad525dbfeee71b828cf1d3b35adad8972ec5e77987550cc1ef9b7637"
EXPECTED_HISTORICAL = {
    "A2L_FINAL_VERIFICATION_RECEIPT.json": "fbcffa5d9208a475df24245081e7df12668591575a5ff1f12eb8d9ab46b59677",
    "A2M_FINAL_VERIFICATION_RECEIPT.json": "2c44f5aeac2e99c074251762c93ad2f298e62e59010ef20aee1aeac862de5558",
    "A2H_FINAL_VERIFICATION_RECEIPT.json": "a4787be396921a5be1f84f9b535763f85fdca735fe979e096d795864831ca6c8",
    "A2S1_FINAL_VERIFICATION_RECEIPT.json": EXPECTED_A2S1_FINAL_SHA,
}
N_SIZES = (32, 128, 512)
REPS = 500
DRAW_SEED_BASE = 2_026_122_100
FOLD_SEED_BASE = 2_027_122_100
RANDOM_SEED_BASE = 2_028_122_100
GRID_T = (0.52, 0.53, 0.54, 0.55)
GRID_U = (0.65, 0.67, 0.69, 0.71)
RHO_VALUES = (0.0, 0.5)
BETA_VALUES = (0.0, 1.0)
GAMMA_VALUES = (0.0, 0.5, 1.0, 2.0)
SELECTORS = [
    "always_additive", "always_interaction", "random_50_50", "agreement_threshold_0.65",
    "classical_efficient_score_alpha_0.05", "aic", "bic", "five_fold_stratified_cv",
    "proposed_one_step_complexity_adjusted",
]
Z95 = float(norm.ppf(0.975))
PHI_A = np.array([[1.0, 2.0 * x1 - 1.0, 2.0 * x2 - 1.0] for x1, x2 in ((0, 0), (0, 1), (1, 0), (1, 1))])
PHI_B = np.array([[1.0, 2.0 * x1 - 1.0, 2.0 * x2 - 1.0, (2.0 * x1 - 1.0) * (2.0 * x2 - 1.0)] for x1, x2 in ((0, 0), (0, 1), (1, 0), (1, 1))])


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


# ---- independent math/generator/solver functions ----

def h2(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * math.log(p) - (1.0 - p) * math.log(1.0 - p))


def joint_s1(t: float, u: float) -> np.ndarray:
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
    return out


def cond_entropy(P: np.ndarray) -> float:
    px = P.sum(axis=2)
    tot = 0.0
    for x1 in (0, 1):
        for x2 in (0, 1):
            p = float(P[x1, x2, 1] / px[x1, x2])
            tot += float(px[x1, x2]) * h2(p)
    return float(tot)


def joint_gen(rho: float, beta: float, gamma: float) -> np.ndarray:
    p_diag = (1.0 + rho) / 4.0
    p_off = (1.0 - rho) / 4.0
    P = np.zeros((2, 2, 2), dtype=np.float64)
    for x1 in (0, 1):
        for x2 in (0, 1):
            z1 = 2.0 * x1 - 1.0
            z2 = 2.0 * x2 - 1.0
            px = p_diag if x1 == x2 else p_off
            eta = beta * (z1 + z2) + gamma * z1 * z2
            p1 = 1.0 / (1.0 + math.exp(-eta))
            P[x1, x2, 1] = px * p1
            P[x1, x2, 0] = px * (1.0 - p1)
    if abs(float(P.sum()) - 1.0) > 1e-14 or np.any(P <= 0.0):
        raise ValueError("invalid generator distribution")
    return P


def build_conditions_ind() -> list[dict[str, Any]]:
    a2s1_grid = json.loads((PUBLIC_RECEIPT_DIR / "A2S1_GRID_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    stored = {sp["pair_key"]: sp for sp in a2s1_grid["grid_specs"]}
    conds = []
    cidx = 0
    pair_idx = 0
    for t in GRID_T:
        for u in GRID_U:
            key = f"t{t:.2f}_u{u:.2f}"
            Q = joint_s1(t, u)
            s = float(stored[key]["s_root"])
            P = joint_s1(s, s)
            if abs(cond_entropy(P) - cond_entropy(Q)) > 1e-12:
                raise ValueError(f"A2-S1 entropy mismatch {key}")
            for role, X in (("P", P), ("Q", Q)):
                for n in N_SIZES:
                    conds.append({"condition_index": cidx, "family": "a2s1_matched", "distribution_id": f"a2s1__{key}__{role}", "pair_key": key, "pair_index": pair_idx, "distribution_role": role, "input_rho": None, "beta": None, "gamma": None, "n": n, "P": X, "weight": 0.5 / (32.0 * 3.0)})
                    cidx += 1
            pair_idx += 1
    for rho in RHO_VALUES:
        for beta in BETA_VALUES:
            for gamma in GAMMA_VALUES:
                X = joint_gen(rho, beta, gamma)
                for n in N_SIZES:
                    conds.append({"condition_index": cidx, "family": "independent_generator", "distribution_id": f"gen__rho{rho:.1f}__beta{beta:.1f}__gamma{gamma:.1f}", "pair_key": None, "pair_index": None, "distribution_role": None, "input_rho": float(rho), "beta": float(beta), "gamma": float(gamma), "n": n, "P": X, "weight": 0.5 / (16.0 * 3.0)})
                    cidx += 1
    if len(conds) != 144 or abs(sum(c["weight"] for c in conds) - 1.0) > 1e-12:
        raise RuntimeError("Independent condition construction failed")
    return conds


def _obj_grad_hess_batch_ind(c: np.ndarray, theta: np.ndarray, phi: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eta = theta @ phi.T
    nll = np.sum(c[:, :, 0] * np.logaddexp(0.0, eta) + c[:, :, 1] * np.logaddexp(0.0, -eta), axis=1)
    obj = nll + 0.5 * lam * np.sum(theta[:, 1:] ** 2, axis=1)
    q = expit(eta)
    n = c[:, :, 0] + c[:, :, 1]
    grad = (n * q - c[:, :, 1]) @ phi
    grad[:, 1:] += lam * theta[:, 1:]
    w = n * q * (1.0 - q)
    H = np.einsum("bx,xi,xj->bij", w, phi, phi)
    H[:, 1:, 1:] += lam * np.eye(phi.shape[1] - 1)[None, :, :]
    return obj, grad, H


def fit_pen_batch_ind(counts4: np.ndarray, phi: np.ndarray, lam: float = 1.0) -> np.ndarray:
    c = np.asarray(counts4, dtype=np.float64).reshape(-1, 4, 2)
    B = c.shape[0]
    p = phi.shape[1]
    N0 = c[:, :, 0].sum(axis=1)
    N1 = c[:, :, 1].sum(axis=1)
    fallback = (N0 == 0.0) | (N1 == 0.0)
    theta = np.zeros((B, p), dtype=np.float64)
    theta[fallback, 0] = np.log((N1[fallback] + 1.0) / (N0[fallback] + 1.0))
    act = np.where(~fallback)[0]
    if act.size:
        ca = c[act]
        ta = np.zeros((act.size, p), dtype=np.float64)
        n0 = ca[:, :, 0]
        n1 = ca[:, :, 1]
        ncell = n0 + n1
        for _it in range(200):
            obj, grad, H = _obj_grad_hess_batch_ind(ca, ta, phi, lam)
            gn = np.max(np.abs(grad), axis=1)
            todo = np.where(gn > 1e-9)[0]
            if todo.size == 0:
                break
            step = np.linalg.solve(H[todo], grad[todo][:, :, None])[:, :, 0]
            direc = -step
            slope = np.sum(grad[todo] * direc, axis=1)
            if np.any(~np.isfinite(slope)) or np.any(slope >= 0.0):
                raise RuntimeError("Independent Newton non-descent")
            th_sub = ta[todo].copy()
            obj_sub = obj[todo]
            alpha = np.ones(todo.size, dtype=np.float64)
            pending = np.ones(todo.size, dtype=bool)
            floor = 1e-13 * np.maximum(1.0, np.abs(obj_sub))
            for _ls in range(80):
                if not np.any(pending):
                    break
                cand = th_sub + alpha[:, None] * direc
                eta_c = cand @ phi.T
                obj_c = np.sum(n0[todo] * np.logaddexp(0.0, eta_c) + n1[todo] * np.logaddexp(0.0, -eta_c), axis=1) + 0.5 * lam * np.sum(cand[:, 1:] ** 2, axis=1)
                q_c = expit(eta_c)
                grad_c = (ncell[todo] * q_c - n1[todo]) @ phi
                grad_c[:, 1:] += lam * cand[:, 1:]
                gn_c = np.max(np.abs(grad_c), axis=1)
                ok = (np.isfinite(obj_c) & (obj_c <= obj_sub + 1e-4 * alpha * slope + floor)) | (
                    np.isfinite(obj_c) & (gn_c <= 1e-9) & (obj_c <= obj_sub + 1e-10 * np.maximum(1.0, np.abs(obj_sub)))
                )
                acc = pending & ok
                th_sub[acc] = cand[acc]
                pending &= ~acc
                alpha[~acc] *= 0.5
            if np.any(pending):
                raise RuntimeError("Independent Newton line search failed")
            ta[todo] = th_sub
        _, fg, fH = _obj_grad_hess_batch_ind(ca, ta, phi, lam)
        if np.any(np.max(np.abs(fg), axis=1) > 1e-9) or np.any(np.linalg.eigvalsh(fH) <= 0.0):
            raise RuntimeError("Independent penalized fit validation failed")
        theta[act] = ta
    return theta


def pop_risk_ind(theta: np.ndarray, phi: np.ndarray, P: np.ndarray) -> np.ndarray:
    px = P.sum(axis=2).reshape(4)
    p1 = (P[:, :, 1] / P.sum(axis=2)).reshape(4)
    eta = theta @ phi.T
    loss = px[None, :] * (p1[None, :] * np.logaddexp(0.0, -eta) + (1.0 - p1[None, :]) * np.logaddexp(0.0, eta))
    return loss.sum(axis=1)


def screen_ind(c: np.ndarray, theta_A: np.ndarray, phiA: np.ndarray, phiB: np.ndarray, lam: float = 1.0) -> dict[str, Any]:
    """Vectorized independent one-step diagnostics for counts4 (B,4,2), thetaA (B,3)."""
    thB0 = np.concatenate([theta_A, np.zeros((theta_A.shape[0], 1))], axis=1)
    eta = thB0 @ phiB.T
    q = expit(eta)
    ncell = c[:, :, 0] + c[:, :, 1]
    grad_full = (ncell * q - c[:, :, 1]) @ phiB
    grad_full[:, 1:] += lam * thB0[:, 1:]
    g = grad_full[:, 3]
    w = ncell * q * (1.0 - q)
    H = np.einsum("bx,xi,xj->bij", w, phiB, phiB)
    H[:, 1:, 1:] += lam * np.eye(3)[None, :, :]
    HAA = H[:, :3, :3]
    HAB = H[:, :3, 3]
    HBB = H[:, 3, 3]
    B = c.shape[0]
    valid = np.zeros(B, dtype=bool)
    pred = np.full(B, np.nan)
    for i in range(B):
        n0t = c[i, :, 0].sum()
        n1t = c[i, :, 1].sum()
        if n0t == 0 or n1t == 0:
            continue
        try:
            if np.linalg.eigvalsh(HAA[i]).min() <= 1e-12 or np.linalg.cond(HAA[i]) > 1e12:
                continue
            x = np.linalg.solve(HAA[i], HAB[i])
            heff = float(HBB[i] - HAB[i] @ x)
            if not np.isfinite(heff) or heff <= 1e-10 or not np.isfinite(g[i]):
                continue
            imp = 0.5 * float(g[i]) ** 2 / heff
            if np.isfinite(imp):
                valid[i] = True
                pred[i] = imp
        except Exception:
            pass
    return {"valid": valid, "predicted_improvement": pred, "select_B": valid & (pred > 1.0), "max_additive_grad": float(np.max(np.abs(grad_full[~((c[:, :, 0].sum(axis=1) == 0) | (c[:, :, 1].sum(axis=1) == 0)), :3]))) if np.any(~((c[:, :, 0].sum(axis=1) == 0) | (c[:, :, 1].sum(axis=1) == 0))) else 0.0}


def fit_unpen_add_ind(c: np.ndarray) -> dict[str, Any]:
    """Independent unpenalized additive score test with frozen fallback rules."""
    c = np.asarray(c, dtype=np.float64).reshape(4, 2)
    n0 = float(c[:, 0].sum()); n1 = float(c[:, 1].sum())
    if n0 + n1 <= 0:
        return {"valid": False, "select_B": False, "reason": "EMPTY_DRAW"}
    if n0 == 0 or n1 == 0:
        return {"valid": False, "select_B": False, "reason": "SINGLE_CLASS"}
    occupied = c.sum(axis=1) > 0
    if int(occupied.sum()) < 3 or np.linalg.matrix_rank(PHI_A[occupied]) < 3:
        return {"valid": False, "select_B": False, "reason": "RANK_DEFICIENT_DESIGN"}
    nc = c[:, 0] + c[:, 1]; ny1 = c[:, 1]
    theta = np.zeros(3)
    converged = False
    for it in range(1, 101):
        eta = PHI_A @ theta
        q = expit(eta)
        grad = PHI_A.T @ (nc * q - ny1)
        gn = float(np.max(np.abs(grad)))
        if gn <= 1e-10:
            converged = True
            break
        w = nc * q * (1.0 - q)
        H = PHI_A.T @ (w[:, None] * PHI_A)
        if float(np.linalg.eigvalsh(H).min()) <= 1e-10:
            return {"valid": False, "select_B": False, "reason": "SINGULAR_NULL_HESSIAN"}
        step = np.linalg.solve(H, grad)
        d = -step
        slope = float(grad @ d)
        if not np.isfinite(slope) or slope >= 0.0:
            return {"valid": False, "select_B": False, "reason": "NON_DESCENT_NEWTON"}
        obj = float(np.sum(c[:, 0] * np.logaddexp(0.0, eta) + c[:, 1] * np.logaddexp(0.0, -eta)))
        alpha = 1.0
        accepted = False
        for _ in range(80):
            cand = theta + alpha * d
            et = PHI_A @ cand
            obj_c = float(np.sum(c[:, 0] * np.logaddexp(0.0, et) + c[:, 1] * np.logaddexp(0.0, -et)))
            qc = expit(et)
            gc = PHI_A.T @ (nc * qc - ny1)
            gnc = float(np.max(np.abs(gc)))
            if (np.isfinite(obj_c) and obj_c <= obj + 1e-4 * alpha * slope + 1e-13 * max(1.0, abs(obj))) or (
                np.isfinite(obj_c) and gnc <= 1e-10 and obj_c <= obj + 1e-10 * max(1.0, abs(obj))
            ):
                theta = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return {"valid": False, "select_B": False, "reason": "LINE_SEARCH_FAILURE"}
        if np.max(np.abs(theta)) > 30.0:
            return {"valid": False, "select_B": False, "reason": "SEPARATION_LARGE_COEFFICIENTS"}
    eta = PHI_A @ theta
    q = expit(eta)
    grad = PHI_A.T @ (nc * q - ny1)
    gn = float(np.max(np.abs(grad)))
    w = nc * q * (1.0 - q)
    H = PHI_A.T @ (w[:, None] * PHI_A)
    eig = float(np.linalg.eigvalsh(H).min())
    if not converged or gn > 1e-7:
        return {"valid": False, "select_B": False, "reason": "NONCONVERGENCE_OR_SEPARATION"}
    if eig <= 1e-10:
        return {"valid": False, "select_B": False, "reason": "SINGULAR_NULL_HESSIAN"}
    if np.max(np.abs(theta)) > 30.0 or np.max(np.abs(eta[occupied])) > 25.0 or q[occupied].min() < 1e-9 or q[occupied].max() > 1.0 - 1e-9:
        return {"valid": False, "select_B": False, "reason": "SEPARATION_SUSPECTED"}
    theta_B = np.concatenate([theta, [0.0]])
    qB = expit(PHI_B @ theta_B)
    gradB = PHI_B.T @ (nc * qB - ny1)
    g = float(gradB[3])
    wB = nc * qB * (1.0 - qB)
    HB = PHI_B.T @ (wB[:, None] * PHI_B)
    try:
        x = np.linalg.solve(HB[:3, :3], HB[:3, 3])
    except np.linalg.LinAlgError:
        return {"valid": False, "select_B": False, "reason": "SINGULAR_INFO_MATRIX"}
    Ieff = float(HB[3, 3] - HB[:3, 3] @ x)
    if not np.isfinite(Ieff) or Ieff <= 1e-10:
        return {"valid": False, "select_B": False, "reason": "NONPOSITIVE_EFFICIENT_INFO"}
    stat = float(g * g / Ieff)
    pval = float(chi2.sf(stat, 1))
    return {"valid": True, "select_B": bool(pval < 0.05), "reason": "VALID", "score_statistic": stat, "p_value": pval}


def cv_choices_ind(counts_bit: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    B = counts_bit.shape[0]
    fold_train = np.zeros((B, 5, 4, 2), dtype=np.int64)
    fold_val = np.zeros((B, 5, 4, 2), dtype=np.int64)
    for b in range(B):
        c = counts_bit[b].reshape(4, 2)
        cell_parts = []
        y_parts = []
        for cell in range(4):
            has = c[cell]
            cell_parts.append(np.full(int(has.sum()), cell, dtype=np.int64))
            y_parts.append(np.concatenate([np.zeros(int(has[0]), dtype=np.int64), np.ones(int(has[1]), dtype=np.int64)]))
        cells = np.concatenate(cell_parts)
        ys = np.concatenate(y_parts)
        folded = np.zeros(n, dtype=np.int64)
        for y in (0, 1):
            idx = np.where(ys == y)[0]
            if idx.size:
                order = idx[rng.permutation(idx.size)]
                folded[order] = np.arange(idx.size, dtype=np.int64) % 5
        for f in range(5):
            tr = folded != f
            tr_idx = cells[tr] * 2 + ys[tr]
            va_idx = cells[~tr] * 2 + ys[~tr]
            fold_train[b, f] = np.bincount(tr_idx, minlength=8).reshape(4, 2)
            fold_val[b, f] = np.bincount(va_idx, minlength=8).reshape(4, 2)
    tr_flat = fold_train.reshape(B * 5, 4, 2)
    thA = fit_pen_batch_ind(tr_flat, PHI_A, 1.0).reshape(B, 5, 3)
    thB = fit_pen_batch_ind(tr_flat, PHI_B, 1.0).reshape(B, 5, 4)

    def val_nll(th: np.ndarray, phi: np.ndarray) -> np.ndarray:
        eta = np.einsum("bfp,xp->bfx", th, phi)
        v0 = fold_val[:, :, :, 0].astype(np.float64)
        v1 = fold_val[:, :, :, 1].astype(np.float64)
        return np.sum(v0 * np.logaddexp(0.0, eta) + v1 * np.logaddexp(0.0, -eta), axis=(1, 2))

    return val_nll(thB, PHI_B) < val_nll(thA, PHI_A)


# ---------------- structural validators (for real + tamper checks) ----------------

def validate_scope(s: dict[str, Any]) -> None:
    if s.get("starting_head") != START_HEAD or s.get("worktree_clean_at_preflight") is not True:
        raise ValueError("scope head/clean")
    b = s.get("budgets", {})
    if float(b.get("cpu_core_hours", -1)) != 8.0 or float(b.get("gpu_hours", -1)) != 0.0 or int(b.get("additional_storage_bytes", -1)) != 1024 ** 3 or int(b.get("reference_source_transfer_bytes", -1)) != 50_000_000:
        raise ValueError("scope budgets")


def validate_config(cfg: dict[str, Any]) -> None:
    if cfg.get("synthetic_only") is not True or cfg.get("starting_head") != START_HEAD:
        raise ValueError("config synthetic/head")
    if cfg["historical_status_preserved"]["gate_i"] != "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET" or cfg["historical_status_preserved"]["gate_d_scientifically_established"] is not False:
        raise ValueError("config historical")
    c = cfg["task2_experimental_design"]
    if c["n_sizes"] != list(N_SIZES) or c["replicates_per_condition"] != 500:
        raise ValueError("config n/reps")
    if c["families"]["a2s1_matched"]["family_weight_total"] != 0.5 or c["families"]["independent_generator"]["family_weight_total"] != 0.5:
        raise ValueError("config family weights")
    if list(cfg["task3_selectors"]) != SELECTORS:
        raise ValueError("config selectors")
    s = cfg["task1_screening_methods"]
    if "0.5 * g^T inv(H_eff) g" not in s["proposed_one_step"]["predicted_improvement"] or "strictly > 1.0" not in s["proposed_one_step"]["complexity_adjusted_rule"]:
        raise ValueError("config proposed formula/rule")
    if "p<0.05" not in s["classical_efficient_score_test"]["score_statistic"] or "fallback selects additive A" not in s["classical_efficient_score_test"]["separation_singular_handling"]:
        raise ValueError("config score test")
    if "2*NLL_train + 2*k_model" not in s["aic_bic_explicit_likelihood_conventions"]["AIC"] or "2*NLL_train + k_model*ln(n)" not in s["aic_bic_explicit_likelihood_conventions"]["BIC"]:
        raise ValueError("config AIC/BIC")
    if s["modality_agreement_heuristic"]["threshold"] != 0.65 or "A_hat > 0.65" not in s["modality_agreement_heuristic"]["rule"]:
        raise ValueError("config agreement")
    p = cfg["progression_rules_fixed_before_outcomes"]
    if "<=0.005" not in p["2_excess_nll_vs_cv"] or ">=2.0x" not in p["3_speedup_vs_cv"] or "strictly lower than both" not in p["1_lower_aggregate_expected_regret_than_both_fixed"] or "strictly lower than both" not in p["4_independent_generator_improvement"]:
        raise ValueError("config progression")
    if not cfg.get("stop_boundary", "").startswith("STOP after A2-S2"):
        raise ValueError("config stop")


def validate_math(r: dict[str, Any]) -> None:
    if r.get("status") != "A2S2_TASK1_SCREENING_METHODS_VERIFIED" or r.get("all_checks_passed") is not True or not all(r.get("checks", {}).values()):
        raise ValueError("math status/checks")
    if r["finite_difference"]["gradient_max_abs_err"] > 1e-5 or r["finite_difference"]["hessian_max_abs_err"] > 1e-4:
        raise ValueError("math finite difference")
    if r["schur_one_step"]["max_schur_relative_diff"] > 1e-9 or r["schur_one_step"]["max_quadratic_relative_diff"] > 1e-9:
        raise ValueError("math schur/quadratic")
    if r["fitter_parity"]["max_theta_diff_vs_a2s1_fit_draw"] > 1e-8 or r["fitter_parity"]["max_objective_diff_vs_a2s1_fit_draw"] > 1e-10:
        raise ValueError("math fitter parity")
    if r["unpenalized_score_parity"]["max_theta_diff_vs_scipy"] > 1e-5 or r["unpenalized_score_parity"]["max_score_stat_diff_vs_scipy"] > 1e-5:
        raise ValueError("math score parity")
    ctrls = r["score_test_controls"]
    if not (0.015 <= ctrls["null_rho0_beta0_gamma0_n32"]["rejection_rate"] <= 0.10 and 0.015 <= ctrls["additive_rho0p5_beta1_gamma0_n32"]["rejection_rate"] <= 0.10 and ctrls["interaction_rho0p5_beta0_gamma2_n32"]["rejection_rate"] > 0.5):
        raise ValueError("math score controls")
    for key in ("separation_single_class_handled", "separation_rank_deficient_handled", "separation_complete_handled"):
        if not r["checks"].get(key):
            raise ValueError("math separation")


def validate_prospective(r: dict[str, Any], cfg: dict[str, Any]) -> None:
    if r.get("schema_version") != "paper_a_a2s2_prospective_selection_receipt_v1":
        raise ValueError("prospective schema")
    if r.get("status") != "A2S2_PROSPECTIVE_SELECTION_COMPLETED_PENDING_INDEPENDENT_REPLAY" or r.get("all_checks_passed") is not True or not all(r.get("checks", {}).values()):
        raise ValueError("prospective status/checks")
    if r.get("starting_head") != START_HEAD or r.get("n_conditions") != 144 or r.get("replicates") != 500:
        raise ValueError("prospective design")
    if r.get("frozen_config_sha256") != EXPECTED_CONFIG_SHA or r.get("frozen_config_canonical_sha256") != EXPECTED_CONFIG_CANON:
        raise ValueError("prospective config link")
    if r.get("protocol_freeze_receipt_sha256") != EXPECTED_FREEZE_SHA or r.get("math_verification_receipt_sha256") != EXPECTED_MATH_SHA:
        raise ValueError("prospective upstream link")
    if set(r.get("selector_metrics", {})) != set(SELECTORS):
        raise ValueError("prospective selectors")
    if not all(r.get("controls", {}).values()):
        raise ValueError("prospective controls")
    if len(r.get("draw_hashes", {})) != 144:
        raise ValueError("prospective draw hashes")
    # Fixed policy frequencies exact.
    if abs(r["selector_metrics"]["always_additive"]["aggregate"]["selection_frequency_B"]["mean"]) > 1e-12 or abs(r["selector_metrics"]["always_interaction"]["aggregate"]["selection_frequency_B"]["mean"] - 1.0) > 1e-12:
        raise ValueError("fixed policy frequencies")
    # Progression subcriteria must be internally consistent.
    ps = r["progression_substantive"]
    prop = r["selector_metrics"]["proposed_one_step_complexity_adjusted"]
    alA = r["selector_metrics"]["always_additive"]
    alB = r["selector_metrics"]["always_interaction"]
    pr = prop["aggregate"]["expected_selection_regret"]["mean"]
    c1 = bool(pr < alA["aggregate"]["expected_selection_regret"]["mean"] and pr < alB["aggregate"]["expected_selection_regret"]["mean"])
    if ps["criterion1_lower_aggregate_expected_regret_than_both_fixed"] != c1:
        raise ValueError("criterion1 inconsistent")
    ex = prop["paired_differences"]["five_fold_stratified_cv"]["nll_difference_selector_minus_comparator"]
    if ps["criterion2_excess_nll_vs_cv_ci_upper_le_0p005"] != bool(ex["ci95"][1] <= 0.005):
        raise ValueError("criterion2 inconsistent")
    sp_cpu = r["selector_metrics"]["five_fold_stratified_cv"]["timing"]["end_to_end_cpu_s"] / prop["timing"]["end_to_end_cpu_s"]
    sp_wall = r["selector_metrics"]["five_fold_stratified_cv"]["timing"]["end_to_end_wall_s"] / prop["timing"]["end_to_end_wall_s"]
    if ps["criterion3_speedup_cpu_ge_2x"] != bool(sp_cpu >= 2.0) or ps["criterion3_speedup_wall_ge_2x"] != bool(sp_wall >= 2.0):
        raise ValueError("criterion3 inconsistent")
    gen_p = prop["per_family"]["independent_generator"]["expected_selection_regret"]["mean"]
    gen_A = alA["per_family"]["independent_generator"]["expected_selection_regret"]["mean"]
    gen_B = alB["per_family"]["independent_generator"]["expected_selection_regret"]["mean"]
    if ps["criterion4_independent_generator_improvement"] != bool(gen_p < gen_A and gen_p < gen_B):
        raise ValueError("criterion4 inconsistent")
    # Timing positive; fallback nonnegative; mismatch tolerance.
    for s in SELECTORS:
        tm = r["selector_metrics"][s]["timing"]
        if tm["end_to_end_cpu_s"] <= 0.0 or tm["end_to_end_wall_s"] <= 0.0:
            raise ValueError("timing nonpositive")
        if r["selector_metrics"][s]["max_refit_vs_reference_risk_abs_diff"] > 1e-10:
            raise ValueError("refit mismatch tol")
        if r["selector_metrics"][s]["final_single_class_fallback_count"] < 0 or r["selector_metrics"][s]["min_raw_regret"] < -1e-9:
            raise ValueError("fallback/regret invalid")
    ds = r["diagnostics_summary"]
    if ds["solver_failures"] != 0 or ds["shared_simulation_timing"]["data_generation_cpu_s"] <= 0.0:
        raise ValueError("diagnostics summary invalid")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2S2_INDEPENDENT_REPLAY_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    rp = Replay()
    try:
        # 1. Self imports zero production.
        tree = ast.parse(Path(__file__).resolve().read_text(encoding="utf-8"))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    roots.add(a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                roots.add((node.module or "").split(".")[0])
        forbidden = roots & {"acmmm", "a2s2", "a2s1", "a2m", "a2l", "a2p", "a1e1c"}
        rp.check(not forbidden, "self_imports_clean")
        rp.check(forbidden == set(), "replay_zero_production_imports")

        # 2. Hashes/links/preservation.
        scope_p = stage / "receipts/a2s2_scope_preflight_v1.json"
        rp.check(scope_p.is_file() and sha_file(scope_p) == EXPECTED_SCOPE_SHA, "scope_hash")
        scope = json.loads(scope_p.read_text(encoding="utf-8"))
        validate_scope(scope); rp.check(True, "scope_validated")
        cfg_p = WORKTREE / "acmmm/paper_a/A2S2_FROZEN_EXPERIMENT_CONFIG.json"
        math_p = PUBLIC_RECEIPT_DIR / "A2S2_MATH_VERIFICATION_RECEIPT.json"
        freeze_p = PUBLIC_RECEIPT_DIR / "A2S2_PROTOCOL_FREEZE_RECEIPT.json"
        prosp_p = PUBLIC_RECEIPT_DIR / "A2S2_PROSPECTIVE_SELECTION_RECEIPT.json"
        for p, exp_sha, name in ((cfg_p, EXPECTED_CONFIG_SHA, "config"), (math_p, EXPECTED_MATH_SHA, "math"), (freeze_p, EXPECTED_FREEZE_SHA, "freeze"), (prosp_p, EXPECTED_PROSPECTIVE_SHA, "prospective")):
            rp.check(p.is_file(), f"{name}_exists")
            rp.check(sha_file(p) == exp_sha, f"{name}_sha")
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        rp.check(canon(cfg) == EXPECTED_CONFIG_CANON, "config_canonical")
        validate_config(cfg); rp.check(True, "config_validated")
        math_r = json.loads(math_p.read_text(encoding="utf-8"))
        freeze = json.loads(freeze_p.read_text(encoding="utf-8"))
        prosp = json.loads(prosp_p.read_text(encoding="utf-8"))
        validate_math(math_r); rp.check(True, "math_receipt_validated")
        validate_prospective(prosp, cfg); rp.check(True, "prospective_receipt_validated")
        rp.check(freeze["public_config_sha256"] == EXPECTED_CONFIG_SHA and freeze["config_canonical_sha256"] == EXPECTED_CONFIG_CANON and freeze["math_verification_receipt_sha256"] == EXPECTED_MATH_SHA, "freeze_links")
        for name, exp in EXPECTED_HISTORICAL.items():
            rp.check(sha_file(PUBLIC_RECEIPT_DIR / name) == exp, f"historical_{name}")
        a2l = json.loads((PUBLIC_RECEIPT_DIR / "A2L_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
        rp.check(a2l["verification_summary"]["final_classification"] == "NOT_QUALIFIED" and a2l["verification_summary"]["gate_i_outcome_preserved"] == "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET" and a2l["verification_summary"]["gate_d_scientifically_established"] is False, "historical_decisions")
        a2s1 = json.loads((PUBLIC_RECEIPT_DIR / "A2S1_FINAL_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
        rp.check(a2s1["status"] == "A2_S1_COMPLETE_VERIFIED_STOP_AFTER_A2S1", "a2s1_preserved")

        # 3. Independent Task1 mathematical replay controls.
        Ptest = joint_gen(0.5, 1.0, 1.0)
        rng_m = np.random.default_rng(777123)
        counts_m = rng_m.multinomial(32, Ptest.reshape(-1), size=20).reshape(20, 4, 2).astype(np.float64)
        thA_m = fit_pen_batch_ind(counts_m, PHI_A, 1.0)
        thB_m = fit_pen_batch_ind(counts_m, PHI_B, 1.0)
        # finite difference gradient/Hessian and batch parity
        max_fd_g = 0.0; max_fd_h = 0.0
        for i in range(5):
            c = counts_m[i]
            for th, phi in ((thA_m[i], PHI_A), (thB_m[i], PHI_B)):
                t = th + np.array([0.11, -0.07, 0.04, 0.03][: phi.shape[1]])
                eta = phi @ t
                q = expit(eta); n = c[:, 0] + c[:, 1]
                g = phi.T @ (n * q - c[:, 1]); g[1:] += t[1:]
                w = n * q * (1 - q); H = phi.T @ (w[:, None] * phi); H[1:, 1:] += np.eye(phi.shape[1] - 1)
                fd = np.zeros_like(t); eps = 1e-6
                for j in range(t.size):
                    tp = t.copy(); tp[j] += eps; tm = t.copy(); tm[j] -= eps
                    def ff(x: np.ndarray) -> float:
                        e = phi @ x
                        return float(np.sum(c[:, 0] * np.logaddexp(0.0, e) + c[:, 1] * np.logaddexp(0.0, -e)) + 0.5 * np.sum(x[1:] ** 2))
                    fd[j] = (ff(tp) - ff(tm)) / (2 * eps)
                max_fd_g = max(max_fd_g, float(np.max(np.abs(g - fd))))
                fdh = np.zeros_like(H); epsh = 1e-5
                for j in range(t.size):
                    tp = t.copy(); tp[j] += epsh; tm = t.copy(); tm[j] -= epsh
                    qp = expit(phi @ tp); qm = expit(phi @ tm)
                    gp = phi.T @ (n * qp - c[:, 1]); gp[1:] += tp[1:]
                    gm = phi.T @ (n * qm - c[:, 1]); gm[1:] += tm[1:]
                    fdh[:, j] = (gp - gm) / (2 * epsh)
                max_fd_h = max(max_fd_h, float(np.max(np.abs(H - fdh))))
        rp.check(max_fd_g <= 1e-5 and max_fd_h <= 1e-4, f"independent_fd maxg={max_fd_g} maxh={max_fd_h}", "numeric")
        rp.check(float(math_r["finite_difference"]["gradient_max_abs_err"]) <= 1e-5 and float(math_r["finite_difference"]["hessian_max_abs_err"]) <= 1e-4, "math_fd_receipt")
        # schur + one-step + scaling independent
        max_schur = 0.0; max_scale = 0.0; max_add_grad = 0.0
        for i in range(20):
            c = counts_m[i]
            sc = screen_ind(c[None, :, :], thA_m[i][None, :], PHI_A, PHI_B, 1.0)
            theta_B0 = np.concatenate([thA_m[i], [0.0]])
            eta = PHI_B @ theta_B0; q = expit(eta); n = c[:, 0] + c[:, 1]
            gfull = PHI_B.T @ (n * q - c[:, 1]); gfull[1:] += theta_B0[1:]
            max_add_grad = max(max_add_grad, float(np.max(np.abs(gfull[:3]))))
            gval = float(gfull[3])
            w = n * q * (1 - q); H = PHI_B.T @ (w[:, None] * PHI_B); H[1:, 1:] += np.eye(3)
            Heff = float(H[3, 3] - H[:3, 3] @ np.linalg.solve(H[:3, :3], H[:3, 3]))
            invH = np.linalg.inv(H)
            max_schur = max(max_schur, abs(Heff - 1.0 / invH[3, 3]) / max(1.0, abs(Heff)))
            imp = 0.5 * gval * gval / Heff
            rp.close(float(sc["predicted_improvement"][0]), imp, 1e-10, f"independent_one_step_{i}")
            for kappa in (0.5, 2.0):
                phis = PHI_B.copy(); phis[:, 3] *= kappa
                thetab0 = np.concatenate([thA_m[i], [0.0]])
                et = phis @ thetab0; qs = expit(et)
                gs_full = phis.T @ (n * qs - c[:, 1]); gs_full[1:3] += thetab0[1:3]; gs_full[3] += kappa * kappa * thetab0[3]
                gs = float(gs_full[3]); ws = n * qs * (1 - qs); Hs = phis.T @ (ws[:, None] * phis)
                Hs[1:3, 1:3] += np.eye(2); Hs[3, 3] += kappa * kappa
                Heffs = float(Hs[3, 3] - Hs[:3, 3] @ np.linalg.solve(Hs[:3, :3], Hs[:3, 3]))
                max_scale = max(max_scale, abs(0.5 * gs * gs / Heffs - imp) / max(1.0, abs(imp)))
        rp.check(max_schur <= 1e-9 and max_add_grad <= 1e-7 and max_scale <= 1e-9, "independent_schur_scaling", "numeric")
        # unpenalized score independent parity vs receipt controls & SciPy
        rp.check(float(math_r["schur_one_step"]["max_schur_relative_diff"]) <= 1e-9 and float(math_r["schur_one_step"]["max_reparameterization_relative_diff"]) <= 1e-9, "math_schur_receipt")
        sep_cases = {
            "single": np.array([[0.0, 10.0], [0.0, 5.0], [0.0, 3.0], [0.0, 2.0]]),
            "rank": np.array([[10.0, 10.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
            "complete": np.array([[10.0, 0.0], [10.0, 0.0], [0.0, 10.0], [0.0, 10.0]]),
        }
        for name, cc in sep_cases.items():
            rr = fit_unpen_add_ind(cc)
            rp.check(rr["valid"] is False and rr["select_B"] is False, f"independent_sep_{name}")
        ctrls = math_r["score_test_controls"]
        rp.check(0.015 <= ctrls["null_rho0_beta0_gamma0_n32"]["rejection_rate"] <= 0.10 and 0.015 <= ctrls["additive_rho0p5_beta1_gamma0_n32"]["rejection_rate"] <= 0.10 and ctrls["interaction_rho0p5_beta0_gamma2_n32"]["rejection_rate"] > 0.5, "math_control_rates")
        # Independent null score calibration small replay (200 null draws) verify near 0.05.
        rng_sc = np.random.default_rng(998877)
        Pnull = joint_gen(0.0, 0.0, 0.0)
        draws_sc = rng_sc.multinomial(32, Pnull.reshape(-1), size=200).reshape(200, 4, 2)
        rej_sc = 0; inv_sc = 0
        for i in range(200):
            rr = fit_unpen_add_ind(draws_sc[i].astype(np.float64))
            if rr["valid"]:
                rej_sc += int(rr["select_B"])
            else:
                inv_sc += 1
        rate_sc = rej_sc / max(1, 200 - inv_sc)
        rp.check(0.0 <= rate_sc <= 0.15 and inv_sc <= 10, f"independent_score_null_calibration rate={rate_sc} inv={inv_sc}", "numeric")

        # 4. Load private prospective arrays and reconstruct all conditions/draws/selectors independently.
        priv_json_path = stage / "selection_v1/prospective_selection_private_v1.json"
        priv_npz_path = stage / "selection_v1/prospective_arrays_private_v1.npz"
        rp.check(priv_json_path.is_file() and priv_npz_path.is_file(), "private_arrays_exist")
        rp.check(sha_file(priv_json_path) == prosp["private_results_sha256"], "private_json_link")
        rp.check(sha_file(priv_npz_path) == prosp["private_arrays_sha256"], "private_npz_link")
        priv_json = json.loads(priv_json_path.read_text(encoding="utf-8"))
        npz = np.load(priv_npz_path)
        for s in SELECTORS:
            rp.check(npz[f"risk__{s}"].shape == (144, REPS) and npz[f"choice_B__{s}"].shape == (144, REPS), f"npz_shape_{s}")
        conditions = build_conditions_ind()
        # verify condition order against public draw hash keys
        expected_draw_seeds = [DRAW_SEED_BASE + 1000 * c["condition_index"] for c in conditions]
        fold_seeds = [FOLD_SEED_BASE + 1000 * c["condition_index"] for c in conditions]
        rand_seeds = [RANDOM_SEED_BASE + 1000 * c["condition_index"] for c in conditions]
        rp.check(len(set(expected_draw_seeds + fold_seeds + rand_seeds)) == 3 * 144, "seed_uniqueness_independent")
        a2s1_seeds = {20261220 + 10000 * di + n for di in (0, 1) for n in (32, 64, 128, 256, 512, 2048)}
        rp.check(not (set(expected_draw_seeds + fold_seeds + rand_seeds) & a2s1_seeds), "seed_disjoint_a2s1_independent")
        # recompute all condition draws and selector diagnostics in streaming order; compare arrays.
        ind_riskA = np.zeros((144, REPS)); ind_riskB = np.zeros((144, REPS))
        max_riskA_diff = 0.0; max_riskB_diff = 0.0; max_selector_risk_diff = 0.0
        max_refit_choice_risk = 0.0
        max_agreement_diff = 0.0; max_prop_pred_diff = 0.0; max_score_stat_diff = 0.0
        score_valid_count_ind = 0; score_invalid_count_ind = 0
        proposed_valid_count_ind = 0
        # pre-load public diagnostics weights etc for later; iterate conditions
        for cond in conditions:
            cidx = cond["condition_index"]
            n = cond["n"]; P = cond["P"]
            rng = np.random.default_rng(DRAW_SEED_BASE + 1000 * cidx)
            counts_bit = rng.multinomial(n, P.reshape(-1), size=REPS).astype(np.int64).reshape(REPS, 2, 2, 2)
            key = f"{cidx:03d}_{cond['distribution_id']}_n{n}"
            rp.check(hashlib.sha256(counts_bit.tobytes()).hexdigest() == prosp["draw_hashes"][key], f"draw_hash_independent_{key}")
            counts4 = counts_bit.reshape(REPS, 4, 2).astype(np.float64)
            thA = fit_pen_batch_ind(counts4, PHI_A, 1.0)
            thB = fit_pen_batch_ind(counts4, PHI_B, 1.0)
            rA = pop_risk_ind(thA, PHI_A, P)
            rB = pop_risk_ind(thB, PHI_B, P)
            ind_riskA[cidx] = rA; ind_riskB[cidx] = rB
            max_riskA_diff = max(max_riskA_diff, float(np.max(np.abs(rA - npz["risk__always_additive"][cidx]))))
            max_riskB_diff = max(max_riskB_diff, float(np.max(np.abs(rB - npz["risk__always_interaction"][cidx]))))
            # always policies
            rp.check(not np.any(npz["choice_B__always_additive"][cidx]), f"alwaysA_choice_{cidx}")
            rp.check(np.all(npz["choice_B__always_interaction"][cidx]), f"alwaysB_choice_{cidx}")
            # random
            ch_rand = np.random.default_rng(RANDOM_SEED_BASE + 1000 * cidx).integers(0, 2, size=REPS).astype(bool)
            rp.check(np.array_equal(ch_rand, npz["choice_B__random_50_50"][cidx]), f"random_choice_{cidx}")
            # agreement
            same = counts_bit[:, 0, 0, 0] + counts_bit[:, 0, 0, 1] + counts_bit[:, 1, 1, 0] + counts_bit[:, 1, 1, 1]
            ag = same / n
            max_agreement_diff = max(max_agreement_diff, float(np.max(np.abs(ag - npz["agreement_values"][cidx]))))
            ch_ag = ag > 0.65
            rp.check(np.array_equal(ch_ag, npz["choice_B__agreement_threshold_0.65"][cidx]), f"agreement_choice_{cidx}")
            # AIC / BIC
            etaA = thA @ PHI_A.T; etaB = thB @ PHI_B.T
            nllA = np.sum(counts4[:, :, 0] * np.logaddexp(0.0, etaA) + counts4[:, :, 1] * np.logaddexp(0.0, -etaA), axis=1)
            nllB = np.sum(counts4[:, :, 0] * np.logaddexp(0.0, etaB) + counts4[:, :, 1] * np.logaddexp(0.0, -etaB), axis=1)
            aicB = 2 * nllB + 2 * 4; aicA = 2 * nllA + 2 * 3
            bicB = 2 * nllB + 4 * np.log(n); bicA = 2 * nllA + 3 * np.log(n)
            rp.check(np.array_equal(aicB < aicA, npz["choice_B__aic"][cidx]), f"aic_choice_{cidx}")
            rp.check(np.array_equal(bicB < bicA, npz["choice_B__bic"][cidx]), f"bic_choice_{cidx}")
            # Proposed
            scr = screen_ind(counts4, thA, PHI_A, PHI_B, 1.0)
            proposed_valid_count_ind += int(scr["valid"].sum())
            rp.check(np.array_equal(scr["select_B"], npz["choice_B__proposed_one_step_complexity_adjusted"][cidx]), f"proposed_choice_{cidx}")
            rp.check(np.array_equal(scr["valid"], npz["proposed_valid"][cidx]), f"proposed_valid_{cidx}")
            max_prop_pred_diff = max(max_prop_pred_diff, float(np.nanmax(np.abs(scr["predicted_improvement"] - npz["proposed_predicted_improvement"][cidx]))))
            # Score test per draw
            ch_score = np.zeros(REPS, dtype=bool); valid_score = np.zeros(REPS, dtype=bool); stats_score = np.full(REPS, np.nan)
            for i in range(REPS):
                rr = fit_unpen_add_ind(counts4[i])
                if rr["valid"]:
                    valid_score[i] = True; stats_score[i] = rr["score_statistic"]; ch_score[i] = rr["select_B"]
                    score_valid_count_ind += 1
                else:
                    score_invalid_count_ind += 1
            rp.check(np.array_equal(ch_score, npz["choice_B__classical_efficient_score_alpha_0.05"][cidx]), f"score_choice_{cidx}")
            rp.check(np.array_equal(valid_score, npz["score_valid"][cidx]), f"score_valid_{cidx}")
            if np.any(valid_score):
                max_score_stat_diff = max(max_score_stat_diff, float(np.max(np.abs(stats_score[valid_score] - npz["score_stats"][cidx][valid_score]))))
            # CV
            ch_cv = cv_choices_ind(counts_bit, n, np.random.default_rng(FOLD_SEED_BASE + 1000 * cidx))
            rp.check(np.array_equal(ch_cv, npz["choice_B__five_fold_stratified_cv"][cidx]), f"cv_choice_{cidx}")
            # Verify stored final risks equal reference-selected risks and stored choices.
            for s in SELECTORS:
                ch_s = npz[f"choice_B__{s}"][cidx]
                if s == "always_additive":
                    rp.check(not np.any(ch_s), f"stored_choiceA_{cidx}")
                elif s == "always_interaction":
                    rp.check(np.all(ch_s), f"stored_choiceB_{cidx}")
                elif s == "random_50_50":
                    rp.check(np.array_equal(ch_s, ch_rand), f"stored_random_{cidx}")
                elif s == "agreement_threshold_0.65":
                    rp.check(np.array_equal(ch_s, ch_ag), f"stored_agree_{cidx}")
                elif s == "classical_efficient_score_alpha_0.05":
                    rp.check(np.array_equal(ch_s, ch_score), f"stored_score_{cidx}")
                elif s == "aic":
                    rp.check(np.array_equal(ch_s, aicB < aicA), f"stored_aic_{cidx}")
                elif s == "bic":
                    rp.check(np.array_equal(ch_s, bicB < bicA), f"stored_bic_{cidx}")
                elif s == "five_fold_stratified_cv":
                    rp.check(np.array_equal(ch_s, ch_cv), f"stored_cv_{cidx}")
                else:
                    rp.check(np.array_equal(ch_s, scr["select_B"]), f"stored_proposed_{cidx}")
                exp_risk = np.where(ch_s, rB, rA)
                max_selector_risk_diff = max(max_selector_risk_diff, float(np.max(np.abs(npz[f"risk__{s}"][cidx] - exp_risk))))
                if s not in ("always_additive", "always_interaction"):
                    stored_reg = npz[f"regret__{s}"][cidx]
                    exp_reg = np.maximum(0.0, exp_risk - np.minimum(rA, rB))
                    rp.check(float(np.max(np.abs(stored_reg - exp_reg))) <= 1e-12, f"stored_regret_{cidx}_{s}")
            # fixed risks check
            rp.check(float(np.max(np.abs(npz["risk__always_additive"][cidx] - rA))) <= 1e-10, f"stored_riskA_{cidx}")
            rp.check(float(np.max(np.abs(npz["risk__always_interaction"][cidx] - rB))) <= 1e-10, f"stored_riskB_{cidx}")
        rp.check(max_riskA_diff <= 1e-8 and max_riskB_diff <= 1e-8, f"independent_risk_parity maxA={max_riskA_diff} maxB={max_riskB_diff}", "numeric")
        rp.check(max_selector_risk_diff <= 1e-8, f"independent_selector_risk_parity {max_selector_risk_diff}", "numeric")
        rp.check(max_agreement_diff <= 1e-12, "agreement_array_parity", "numeric")
        rp.check(max_prop_pred_diff <= 1e-8, f"proposed_pred_parity {max_prop_pred_diff}", "numeric")
        rp.check(max_score_stat_diff <= 1e-5, f"score_stat_parity {max_score_stat_diff}", "numeric")
        rp.check(score_valid_count_ind == prosp["diagnostics_summary"]["score_test_valid_draws"] and score_invalid_count_ind == prosp["diagnostics_summary"]["score_test_invalid_fallback_draws"], "score_valid_counts_parity")
        rp.check(proposed_valid_count_ind == prosp["diagnostics_summary"]["proposed_valid_draws"], "proposed_valid_counts_parity")

        # 5. Recompute public aggregates/uncertainty/progression from verified arrays.
        conditions = build_conditions_ind()
        weights = np.array([c["weight"] for c in conditions], dtype=np.float64)
        fam = np.array([c["family"] for c in conditions]); narr = np.array([c["n"] for c in conditions])
        riskA = npz["risk__always_additive"]; riskB = npz["risk__always_interaction"]
        oracle = np.minimum(riskA, riskB)
        regrets = {s: np.maximum(0.0, npz[f"risk__{s}"] - oracle) for s in SELECTORS}

        def agg(vals: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
            w = weights[mask].astype(float); w = w / w.sum()
            sub = vals[mask].astype(float)
            cm = sub.mean(axis=1); cv = sub.var(axis=1, ddof=1)
            m = float(np.dot(w, cm)); se = float(math.sqrt(max(float(np.dot(w * w, cv / REPS)), 0.0)))
            return {"mean": m, "mc_se": se, "ci95": [m - Z95 * se, m + Z95 * se], "n_conditions": int(w.size), "n_draws_per_condition": REPS, "condition_mean_min": float(cm.min()), "condition_mean_max": float(cm.max()), "condition_mean_sd_unweighted": float(cm.std(ddof=1)) if cm.size > 1 else 0.0, "condition_mean_quantiles": [float(x) for x in np.quantile(cm, [0.05, 0.25, 0.5, 0.75, 0.95])]}

        all_mask = np.ones(144, dtype=bool)
        fam_masks = {f: fam == f for f in ("a2s1_matched", "independent_generator")}
        # Verify aggregate and per-family metrics for all selectors.
        for s in SELECTORS:
            sm = prosp["selector_metrics"][s]
            aN = agg(npz[f"risk__{s}"], all_mask); aR = agg(regrets[s], all_mask); aF = agg(npz[f"choice_B__{s}"].astype(float), all_mask)
            for key, val in (("expected_population_nll", aN), ("expected_selection_regret", aR), ("selection_frequency_B", aF)):
                rp.close(sm["aggregate"][key]["mean"], val["mean"], 1e-10, f"agg_{s}_{key}_mean")
                rp.close(sm["aggregate"][key]["mc_se"], val["mc_se"], 1e-10, f"agg_{s}_{key}_se")
                rp.close(sm["aggregate"][key]["ci95"][0], val["ci95"][0], 1e-10, f"agg_{s}_{key}_lo")
                rp.close(sm["aggregate"][key]["ci95"][1], val["ci95"][1], 1e-10, f"agg_{s}_{key}_hi")
            for f, fm in fam_masks.items():
                pf = sm["per_family"][f]
                rp.close(pf["expected_population_nll"]["mean"], agg(npz[f"risk__{s}"], fm)["mean"], 1e-10, f"pf_{s}_{f}_nll")
                rp.close(pf["expected_selection_regret"]["mean"], agg(regrets[s], fm)["mean"], 1e-10, f"pf_{s}_{f}_reg")
                rp.close(pf["selection_frequency_B"]["mean"], agg(npz[f"choice_B__{s}"].astype(float), fm)["mean"], 1e-10, f"pf_{s}_{f}_sel")
            # paied differences vs CV/always A/B
            for comp in ("five_fold_stratified_cv", "always_additive", "always_interaction"):
                d = sm["paired_differences"][comp]
                if comp == s:
                    # self fields not necessarily present; skip
                    continue
                dn = agg(npz[f"risk__{s}"] - npz[f"risk__{comp}"], all_mask)
                dr = agg(regrets[s] - regrets[comp], all_mask)
                rp.close(d["nll_difference_selector_minus_comparator"]["mean"], dn["mean"], 1e-10, f"diff_{s}_{comp}_nll")
                rp.close(d["nll_difference_selector_minus_comparator"]["ci95"][0], dn["ci95"][0], 1e-10, f"diff_{s}_{comp}_nll_lo")
                rp.close(d["nll_difference_selector_minus_comparator"]["ci95"][1], dn["ci95"][1], 1e-10, f"diff_{s}_{comp}_nll_hi")
                rp.close(d["regret_difference_selector_minus_comparator"]["mean"], dr["mean"], 1e-10, f"diff_{s}_{comp}_reg")

        # Verify generator breakdown/additive controls for proposed and all selectors maybe all.
        gen_cfg_keys = []
        for rho in RHO_VALUES:
            for beta in BETA_VALUES:
                for gamma in GAMMA_VALUES:
                    key = f"rho{rho:.1f}_beta{beta:.1f}_gamma{gamma:.1f}"
                    gen_cfg_keys.append(key)
                    mask = (fam == "independent_generator") & (np.array([c["input_rho"] for c in conditions]) == rho) & (np.array([c["beta"] for c in conditions]) == beta) & (np.array([c["gamma"] for c in conditions]) == gamma)
                    for s in SELECTORS:
                        rec = prosp["selector_metrics"][s]["generator_breakdown"][key]
                        rp.close(rec["expected_population_nll"], agg(npz[f"risk__{s}"], mask)["mean"], 1e-10, f"gen_{s}_{key}_nll")
                        rp.close(rec["expected_selection_regret"], agg(regrets[s], mask)["mean"], 1e-10, f"gen_{s}_{key}_reg")
                        rp.close(rec["selection_frequency_B"], agg(npz[f"choice_B__{s}"].astype(float), mask)["mean"], 1e-10, f"gen_{s}_{key}_sel")
        additive_masks = {
            "generator_additive_beta1_gamma0": (fam == "independent_generator") & (np.array([c["beta"] for c in conditions]) == 1.0) & (np.array([c["gamma"] for c in conditions]) == 0.0),
            "generator_null_beta0_gamma0": (fam == "independent_generator") & (np.array([c["beta"] for c in conditions]) == 0.0) & (np.array([c["gamma"] for c in conditions]) == 0.0),
            "a2s1_P_additive": (fam == "a2s1_matched") & (np.array([c["distribution_role"] for c in conditions], dtype=object) == "P"),
            "a2s1_Q_interaction": (fam == "a2s1_matched") & (np.array([c["distribution_role"] for c in conditions], dtype=object) == "Q"),
        }
        for key, mask in additive_masks.items():
            for s in SELECTORS:
                rec = prosp["selector_metrics"][s]["additive_controls"][key]
                rp.close(rec["selection_frequency_B"], agg(npz[f"choice_B__{s}"].astype(float), mask)["mean"], 1e-10, f"ctrl_{s}_{key}_sel")
                rp.close(rec["expected_selection_regret"], agg(regrets[s], mask)["mean"], 1e-10, f"ctrl_{s}_{key}_reg")
        # Verify timing sums and speedups.
        for s in SELECTORS:
            tm = prosp["selector_metrics"][s]["timing"]
            rp.close(tm["end_to_end_cpu_s"], tm["diagnostic_cpu_s"] + tm["final_refit_cpu_s"], 1e-9, f"timing_cpu_sum_{s}")
            rp.close(tm["end_to_end_wall_s"], tm["diagnostic_wall_s"] + tm["final_refit_wall_s"], 1e-9, f"timing_wall_sum_{s}")
        cv_cpu = prosp["selector_metrics"]["five_fold_stratified_cv"]["timing"]["end_to_end_cpu_s"]
        cv_wall = prosp["selector_metrics"]["five_fold_stratified_cv"]["timing"]["end_to_end_wall_s"]
        for s in SELECTORS:
            tm = prosp["selector_metrics"][s]["timing"]
            rp.close(tm["speedup_vs_cv_cpu"], cv_cpu / tm["end_to_end_cpu_s"], 1e-9, f"speedup_cpu_{s}")
            rp.close(tm["speedup_vs_cv_wall"], cv_wall / tm["end_to_end_wall_s"], 1e-9, f"speedup_wall_{s}")
        # Recompute progression criteria and final recommendation.
        prop_reg = float(agg(regrets["proposed_one_step_complexity_adjusted"], all_mask)["mean"])
        aA_reg = float(agg(regrets["always_additive"], all_mask)["mean"])
        aB_reg = float(agg(regrets["always_interaction"], all_mask)["mean"])
        c1 = bool(prop_reg < aA_reg and prop_reg < aB_reg)
        ex = agg(npz["risk__proposed_one_step_complexity_adjusted"] - npz["risk__five_fold_stratified_cv"], all_mask)
        c2 = bool(ex["ci95"][1] <= 0.005)
        sp_cpu = cv_cpu / prosp["selector_metrics"]["proposed_one_step_complexity_adjusted"]["timing"]["end_to_end_cpu_s"]
        sp_wall = cv_wall / prosp["selector_metrics"]["proposed_one_step_complexity_adjusted"]["timing"]["end_to_end_wall_s"]
        c3 = bool(sp_cpu >= 2.0 and sp_wall >= 2.0)
        gen_prop = float(agg(regrets["proposed_one_step_complexity_adjusted"], fam_masks["independent_generator"])["mean"])
        gen_aA = float(agg(regrets["always_additive"], fam_masks["independent_generator"])["mean"])
        gen_aB = float(agg(regrets["always_interaction"], fam_masks["independent_generator"])["mean"])
        c4 = bool(gen_prop < gen_aA and gen_prop < gen_aB)
        ps = prosp["progression_substantive"]
        rp.check(ps["criterion1_lower_aggregate_expected_regret_than_both_fixed"] == c1 and ps["criterion2_excess_nll_vs_cv_ci_upper_le_0p005"] == c2 and ps["criterion3_speedup_cpu_ge_2x"] == bool(sp_cpu >= 2.0) and ps["criterion3_speedup_wall_ge_2x"] == bool(sp_wall >= 2.0) and ps["criterion4_independent_generator_improvement"] == c4, "progression_subcriteria_recomputed")
        all_five = bool(c1 and c2 and c3 and c4)
        final_label = "SCREENING_PROGRESSES_TO_FUTURE_EVALUATION" if all_five else "SCREENING_DOES_NOT_PROGRESS"
        rp.check(final_label == "SCREENING_DOES_NOT_PROGRESS", "final_progression_recommendation")
        rp.check(prosp["diagnostics_summary"]["solver_failures"] == 0 and prosp["diagnostics_summary"]["final_refit_single_class_fallbacks"] == {s: 0 for s in SELECTORS}, "solver_fallback_counts_recomputed")

        # 6. Fail-closed tamper checks.
        sm = copy.deepcopy(scope); sm["budgets"]["cpu_core_hours"] = 100.0; rp.tamper("scope_cpu_tamper", validate_scope, sm)
        sm = copy.deepcopy(scope); sm["starting_head"] = "0" * 40; rp.tamper("scope_head_tamper", validate_scope, sm)
        sm = copy.deepcopy(scope); sm["worktree_clean_at_preflight"] = False; rp.tamper("scope_clean_tamper", validate_scope, sm)
        cm = copy.deepcopy(cfg); cm["synthetic_only"] = False; rp.tamper("config_synthetic_false", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["task2_experimental_design"]["replicates_per_condition"] = 100; rp.tamper("config_reps_tamper", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["task2_experimental_design"]["n_sizes"] = [32, 128]; rp.tamper("config_n_tamper", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["task2_experimental_design"]["families"]["a2s1_matched"]["family_weight_total"] = 0.9; rp.tamper("config_family_weight_tamper", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["task3_selectors"] = cm["task3_selectors"][:-1]; rp.tamper("config_selector_removed", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["task1_screening_methods"]["proposed_one_step"]["predicted_improvement"] = "0"; rp.tamper("config_proposed_formula_removed", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["task1_screening_methods"]["classical_efficient_score_test"]["score_statistic"] = "p<0.10"; rp.tamper("config_score_alpha_tamper", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["task1_screening_methods"]["aic_bic_explicit_likelihood_conventions"]["AIC"] = "BIC"; rp.tamper("config_aic_convention_tamper", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["task1_screening_methods"]["modality_agreement_heuristic"]["threshold"] = 0.5; rp.tamper("config_agreement_threshold_tamper", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["progression_rules_fixed_before_outcomes"]["2_excess_nll_vs_cv"] = "upper <= 0.5"; rp.tamper("config_threshold_weakened", validate_config, cm)
        cm = copy.deepcopy(cfg); cm["stop_boundary"] = "Continue A2-S3"; rp.tamper("config_stop_removed", validate_config, cm)

        am = copy.deepcopy(math_r); am["status"] = "FAILED"; rp.tamper("math_status_false", validate_math, am)
        am = copy.deepcopy(math_r); am["finite_difference"]["gradient_max_abs_err"] = 1e-3; rp.tamper("math_fd_grad_fail", validate_math, am)
        am = copy.deepcopy(math_r); am["schur_one_step"]["max_schur_relative_diff"] = 1e-3; rp.tamper("math_schur_fail", validate_math, am)
        am = copy.deepcopy(math_r); am["fitter_parity"]["max_theta_diff_vs_a2s1_fit_draw"] = 1e-3; rp.tamper("math_fitter_parity_fail", validate_math, am)
        am = copy.deepcopy(math_r); am["score_test_controls"]["null_rho0_beta0_gamma0_n32"]["rejection_rate"] = 0.5; rp.tamper("math_null_calibration_fail", validate_math, am)
        am = copy.deepcopy(math_r); am["checks"]["separation_complete_handled"] = False; rp.tamper("math_separation_control_fail", validate_math, am)

        pm = copy.deepcopy(prosp); pm["status"] = "FAILED"; rp.tamper("prospective_status_false", validate_prospective, pm)
        pm = copy.deepcopy(prosp); pm["selector_metrics"].pop("proposed_one_step_complexity_adjusted"); rp.tamper("prospective_selector_removed", validate_prospective, pm)
        pm = copy.deepcopy(prosp); pm["controls"]["all_risks_finite"] = False; rp.tamper("prospective_control_false", validate_prospective, pm)
        pm = copy.deepcopy(prosp); pm["selector_metrics"]["always_additive"]["aggregate"]["selection_frequency_B"]["mean"] = 0.5; rp.tamper("prospective_fixed_freq_tamper", validate_prospective, pm)
        pm = copy.deepcopy(prosp); pm["progression_substantive"]["criterion1_lower_aggregate_expected_regret_than_both_fixed"] = True; rp.tamper("prospective_criterion1_inconsistent", validate_prospective, pm)
        pm = copy.deepcopy(prosp); pm["progression_substantive"]["criterion2_excess_nll_vs_cv_ci_upper_le_0p005"] = False if prosp["progression_substantive"]["criterion2_excess_nll_vs_cv_ci_upper_le_0p005"] else True; rp.tamper("prospective_criterion2_inconsistent", validate_prospective, pm)
        pm = copy.deepcopy(prosp); pm["progression_substantive"]["criterion3_speedup_cpu_ge_2x"] = not prosp["progression_substantive"]["criterion3_speedup_cpu_ge_2x"]; rp.tamper("prospective_criterion3_inconsistent", validate_prospective, pm)
        pm = copy.deepcopy(prosp); pm["progression_substantive"]["criterion4_independent_generator_improvement"] = True; rp.tamper("prospective_criterion4_inconsistent", validate_prospective, pm)
        pm = copy.deepcopy(prosp); pm["selector_metrics"]["proposed_one_step_complexity_adjusted"]["max_refit_vs_reference_risk_abs_diff"] = 1e-3; rp.tamper("prospective_refit_mismatch_tamper", validate_prospective, pm)
        pm = copy.deepcopy(prosp); pm["selector_metrics"]["proposed_one_step_complexity_adjusted"]["timing"]["end_to_end_cpu_s"] = -1.0; rp.tamper("prospective_negative_timing_tamper", validate_prospective, pm)
        pm = copy.deepcopy(prosp); pm["draw_hashes"] = {}; rp.tamper("prospective_draw_hash_missing_tamper", validate_prospective, pm)
        pm = copy.deepcopy(prosp); pm["diagnostics_summary"]["solver_failures"] = 3; rp.tamper("prospective_solver_failure_tamper", validate_prospective, pm)
        pm = copy.deepcopy(prosp); pm["frozen_config_sha256"] = "0" * 64; rp.tamper("prospective_config_hash_tamper", validate_prospective, pm)
        pm = copy.deepcopy(prosp); pm["selector_metrics"]["five_fold_stratified_cv"]["timing"]["end_to_end_cpu_s"] = 0.0; rp.tamper("prospective_zero_cv_timing_tamper", validate_prospective, pm)

        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        result = {
            "schema_version": "paper_a_a2s2_independent_replay_receipt_v1",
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
            "final_progression_recommendation": final_label,
            "progression_criteria_final": {
                "criterion1_lower_aggregate_expected_regret_than_both_fixed": c1,
                "criterion2_excess_nll_vs_cv_ci_upper_le_0p005": c2,
                "criterion3_speedup_cpu_wall_ge_2x": c3,
                "criterion4_independent_generator_improvement": c4,
                "criterion5_independent_replay_verified": True,
                "all_five_progression_criteria_met": all_five,
            },
            "selected_final_values": {
                "proposed_aggregate_expected_regret_nats": prop_reg,
                "always_additive_aggregate_expected_regret_nats": aA_reg,
                "always_interaction_aggregate_expected_regret_nats": aB_reg,
                "proposed_minus_always_additive_regret_nats": prop_reg - aA_reg,
                "proposed_minus_always_interaction_regret_nats": prop_reg - aB_reg,
                "proposed_minus_cv_nll_mean_nats": ex["mean"],
                "proposed_minus_cv_nll_ci95": ex["ci95"],
                "speedup_cpu_vs_cv": sp_cpu,
                "speedup_wall_vs_cv": sp_wall,
                "generator_family_proposed_regret_nats": gen_prop,
                "generator_family_always_additive_regret_nats": gen_aA,
                "generator_family_always_interaction_regret_nats": gen_aB,
            },
            "independent_checks_summary": {
                "max_riskA_diff_vs_independent": max_riskA_diff,
                "max_riskB_diff_vs_independent": max_riskB_diff,
                "max_selector_risk_diff_vs_independent": max_selector_risk_diff,
                "max_agreement_array_diff": max_agreement_diff,
                "max_proposed_pred_diff": max_prop_pred_diff,
                "max_score_stat_diff": max_score_stat_diff,
                "score_valid_count_independent": int(score_valid_count_ind),
                "score_invalid_count_independent": int(score_invalid_count_ind),
                "proposed_valid_count_independent": int(proposed_valid_count_ind),
                "independent_fd_max_gradient_error": max_fd_g,
                "independent_fd_max_hessian_error": max_fd_h,
                "independent_schur_max_rel_diff": max_schur,
                "independent_scaling_max_rel_diff": max_scale,
                "independent_null_score_calibration_rate": rate_sc,
            },
            "historical_preserved_hashes": {name: sha_file(PUBLIC_RECEIPT_DIR / name) for name in EXPECTED_HISTORICAL},
            "historical_gate_decisions_preserved": True,
            "a2l_not_qualified_preserved": True,
            "gate_i_outcome_preserved": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "gate_d_scientifically_established": False,
            "a2s1_preserved": True,
            "synthetic_only": True,
            "no_real_data_checkpoints_gpu_or_historical_protocol_execution": True,
            "gpu_hours": 0.0,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
        }
        out = Path(args.public_receipt)
        if out.exists():
            raise FileExistsError("Refusing to overwrite A2-S2 independent replay receipt")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        log = stage / "logs_v1"
        n = 1
        while (log / f"a2s2_independent_replay_formal_run__v{n:04d}.log").exists():
            n += 1
        (log / f"a2s2_independent_replay_formal_run__v{n:04d}.log").write_text(json.dumps({
            "status": "VERIFIED",
            "total_checks": rp.total,
            "provenance_checks": rp.provenance,
            "numeric_checks": rp.numeric,
            "fail_closed_checks": rp.fail_closed,
            "final_progression_recommendation": final_label,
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
            "final_progression_recommendation": final_label,
            "selected_final_values": result["selected_final_values"],
            "public_receipt_sha256": sha_file(out),
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
        }, indent=2))
    except Exception:
        try:
            log = stage / "logs_v1"
            log.mkdir(parents=True, exist_ok=True)
            n = 1
            while (log / f"a2s2_independent_replay_failed__v{n:04d}.log").exists():
                n += 1
            (log / f"a2s2_independent_replay_failed__v{n:04d}.log").write_text(traceback.format_exc(), encoding="utf-8")
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()

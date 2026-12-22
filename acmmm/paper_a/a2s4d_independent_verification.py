"""A2-S4D independent verification (zero production imports).

Standalone verifier:
  1) re-implements all diagnostic metrics from raw private evaluation logits;
  2) replays Task 2/3/4 public tables, contrasts and decisions;
  3) independently refits selected final models for two representative
     seed/condition cells (using raw cached features PCA + scipy optimizers);
  4) runs positive/negative controls and fail-closed tamper detection.

Run as a direct script (not as acmmm.paper_a module) so no production package
is imported.  Only official scientific dependencies (numpy/scipy/sklearn) are used.
"""

from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import collections
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from scipy.stats import rankdata, t as tdist
import sklearn
from sklearn.decomposition import PCA

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC = WORKTREE / "acmmm/paper_a/receipts"
CONFIG_PATH = WORKTREE / "acmmm/paper_a/A2S4D_DIAGNOSTIC_CONFIG.json"
STAGE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4d")
SOURCE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4")
EXPECTED_HEAD = "3e3f9970fe017c6893fcb17b175f780e3b831994"
SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
TASKS = ("synergy", "share")
DIMS = (8, 32)
BUDGETS = (256, 1024)
MODELS = ("U1", "U2", "A", "B", "C", "D", "F", "A_matched", "B_matched", "F_matched")
COMPARATORS = ("A", "B", "D", "F", "A_matched", "B_matched", "F_matched")
CONDITIONS = tuple(f"{t}_d{d}_n{b}" for t in TASKS for d in DIMS for b in BUDGETS)
TOL = 1e-7


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arr_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ---------------- independently implemented metric definitions ----------------
def nll_from_eta(eta: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    if K == 2:
        return np.logaddexp(0.0, eta) - y.astype(np.float64) * eta
    return logsumexp(eta, axis=1) - eta[np.arange(y.size), y]


def probs_from_eta(eta: np.ndarray, K: int) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64)
    if K == 2:
        p = expit(eta)
        return np.stack([1.0 - p, p], axis=1)
    return softmax(eta, axis=1)


def core_metrics(eta: np.ndarray, y: np.ndarray, K: int) -> dict[str, float]:
    y = np.asarray(y, dtype=np.int64)
    loss = nll_from_eta(eta, y, K)
    P = probs_from_eta(eta, K)
    pred = np.argmax(P, axis=1)
    bacc = float(np.mean([np.mean(pred[y == k] == k) for k in range(K) if np.any(y == k)]))
    if K == 2:
        brier = float(np.mean((P[:, 1] - y.astype(np.float64)) ** 2))
        p1 = P[:, 1]
        ece = 0.0
        for b in range(10):
            lo = b / 10.0; hi = (b + 1) / 10.0
            m = (p1 >= lo) & ((p1 < hi) if b < 9 else (p1 <= hi))
            if np.any(m):
                ece += np.mean(m) * abs(np.mean(p1[m]) - np.mean(y[m]))
    else:
        onehot = np.eye(K)[y]
        brier = float(np.mean(np.sum((P - onehot) ** 2, axis=1)))
        conf = np.max(P, axis=1)
        predp = P[np.arange(y.size), pred]
        ece = 0.0
        for b in range(10):
            lo = b / 10.0; hi = (b + 1) / 10.0
            m = (conf >= lo) & ((conf < hi) if b < 9 else (conf <= hi))
            if np.any(m):
                ece += np.mean(m) * abs(np.mean(predp[m]) - np.mean(pred[m] == y[m]))
    return {"nll_mean": float(np.mean(loss)), "brier": brier,
            "accuracy": float(np.mean(pred == y)), "balanced_accuracy": bacc, "ece_10bin": float(ece)}


def auroc(scores: np.ndarray, y: np.ndarray) -> float | None:
    scores = np.asarray(scores, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    n1 = int(np.sum(y == 1)); n0 = int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return None
    ranks = rankdata(scores, method="average")
    return float((np.sum(ranks[y == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def avg_precision(scores: np.ndarray, y: np.ndarray) -> float | None:
    scores = np.asarray(scores, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    n1 = int(np.sum(y == 1))
    if n1 == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]; yb = y[order].astype(np.float64)
    last = np.r_[np.where(np.diff(s) != 0)[0], s.size - 1]
    tps = np.cumsum(yb)[last]
    precision = tps / (last + 1.0)
    recall = tps / float(n1)
    ap = 0.0; prev = 0.0
    for rr, pp in zip(recall, precision):
        ap += float((rr - prev) * pp); prev = float(rr)
    return float(ap)


def threshold_metrics(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    p = np.asarray(p, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    pred = (p >= 0.5).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y == 1))); tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0))); fn = int(np.sum((pred == 0) & (y == 1)))
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"positive_class_recall": rec, "specificity": spec, "precision": prec, "f1": f1}


def dist_summary(x: np.ndarray) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float64); n = int(x.size)
    if n == 0:
        return {k: 0 for k in ("n", "mean", "sd", "min", "q05", "q25", "median", "q75", "q95", "max")}
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95], method="linear")
    return {"n": n, "mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if n > 1 else 0.0,
            "min": float(np.min(x)), "q05": float(q[0]), "q25": float(q[1]), "median": float(q[2]),
            "q75": float(q[3]), "q95": float(q[4]), "max": float(np.max(x))}


def fit_calibration(p: np.ndarray, y: np.ndarray, eps: float = 1e-12, tol: float = 1e-8,
                    max_iter: int = 100) -> dict[str, Any]:
    p = np.asarray(p, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    pc = np.clip(p, eps, 1.0 - eps); z = np.log(pc / (1.0 - pc))
    a, b, conv, it_done = 0.0, 1.0, False, 0
    for it in range(1, max_iter + 1):
        it_done = it
        eta = a + b * z; q = expit(eta); w = q * (1.0 - q)
        g0 = float(np.sum(q - y)); g1 = float(np.sum((q - y) * z))
        if max(abs(g0), abs(g1)) <= tol:
            conv = True; break
        h00 = float(np.sum(w)); h01 = float(np.sum(w * z)); h11 = float(np.sum(w * z * z))
        det = h00 * h11 - h01 * h01
        if (not np.isfinite(det)) or abs(det) <= 1e-18 or h00 <= 0 or h11 <= 0:
            h00 += 1e-10; h11 += 1e-10; det = h00 * h11 - h01 * h01
        if (not np.isfinite(det)) or abs(det) <= 1e-30:
            break
        da = (-g0 * h11 + g1 * h01) / det
        db = (-g1 * h00 + g0 * h01) / det
        if not (np.isfinite(da) and np.isfinite(db)):
            break
        a += float(da); b += float(db)
        if not (math.isfinite(a) and math.isfinite(b)):
            break
    if not conv:
        eta = a + b * z; q = expit(eta)
        conv = max(abs(float(np.sum(q - y))), abs(float(np.sum((q - y) * z)))) <= tol
    return {"calibration_intercept": a if math.isfinite(a) else None,
            "calibration_slope": b if math.isfinite(b) else None,
            "calibration_converged": bool(conv), "calibration_iterations": int(it_done)}


def rel_bins(p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    p = np.asarray(p, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    edges = np.linspace(0.0, 1.0, 11); bins = []; ece = 0.0; gaps = []
    for b in range(10):
        if b < 9:
            m = (p >= edges[b]) & (p < edges[b + 1])
        else:
            m = (p >= edges[b]) & (p <= edges[b + 1])
        n = int(np.sum(m))
        if n:
            mp = float(np.mean(p[m])); obs = float(np.mean(y[m])); gap = abs(mp - obs)
            ece += n / float(y.size) * gap; gaps.append(gap)
            bins.append({"bin": b, "lower": float(edges[b]), "upper": float(edges[b + 1]), "count": n,
                         "mean_pred": mp, "observed_rate": obs, "abs_gap": gap})
        else:
            bins.append({"bin": b, "lower": float(edges[b]), "upper": float(edges[b + 1]), "count": 0,
                         "mean_pred": None, "observed_rate": None, "abs_gap": None})
    return {"ece_10bin": float(ece), "mce_10bin": float(max(gaps)) if gaps else 0.0,
            "mean_bin_gap": float(np.mean(gaps)) if gaps else 0.0, "bins": bins}


def within_anchor(p: np.ndarray, y: np.ndarray, pairs: np.ndarray, col: int) -> dict[str, Any]:
    anchors = np.asarray(pairs, dtype=np.int64)[:, col]
    uniq = np.unique(anchors); vals = []; elig = 0; ep = 0
    for a in uniq:
        idx = np.where(anchors == a)[0]; yy = y[idx]
        if np.min(yy) == np.max(yy):
            continue
        auc = auroc(p[idx], yy)
        if auc is not None:
            vals.append(auc); elig += 1; ep += idx.size
    return {"auroc": float(np.mean(vals)) if vals else None, "eligible_anchors": elig,
            "total_anchors": int(uniq.size), "eligible_pairs": ep}


def synergy_row(eta: np.ndarray, y: np.ndarray, y_outer: np.ndarray, pairs: np.ndarray) -> dict[str, Any]:
    eta = np.asarray(eta, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    p = expit(eta); prev = float(np.mean(y)); tp = float(np.mean(y_outer))
    tp_c = float(np.clip(tp, 1e-12, 1.0 - 1e-12)); te = math.log(tp_c / (1.0 - tp_c))
    base_nll = float(np.mean(np.logaddexp(0.0, te) - y * te))
    base_brier = float(np.mean((tp - y) ** 2))
    base_pred = np.full(y.shape, 1 if tp >= 0.5 else 0, dtype=np.int64)
    base_acc = float(np.mean(base_pred == y))
    base_bacc = float(np.mean([np.mean(base_pred[y == k] == k) for k in (0, 1) if np.any(y == k)]))
    core = core_metrics(eta, y, 2)
    auc = auroc(p, y); ap = avg_precision(p, y); thr = threshold_metrics(p, y)
    loss = nll_from_eta(eta, y, 2); br = (p - y.astype(np.float64)) ** 2
    dp = dist_summary(p[y == 1]); dn = dist_summary(p[y == 0])
    nllp = float(np.mean(loss[y == 1])) if np.any(y == 1) else None
    nlln = float(np.mean(loss[y == 0])) if np.any(y == 0) else None
    brp = float(np.mean(br[y == 1])) if np.any(y == 1) else None
    brn = float(np.mean(br[y == 0])) if np.any(y == 0) else None
    cal = fit_calibration(p, y); rb = rel_bins(p, y)
    w1 = within_anchor(p, y, pairs, 0); w2 = within_anchor(p, y, pairs, 1)
    out: dict[str, Any] = {
        "n_eval": int(y.size), "positive_prevalence": prev,
        "training_positive_prevalence_baseline": tp,
        "baseline_nll": base_nll, "baseline_brier": base_brier,
        "baseline_accuracy": base_acc, "baseline_balanced_accuracy": base_bacc,
        "baseline_ap": prev, **core,
        "auroc": auc, "average_precision": ap, "ap_prevalence_baseline": prev,
        "ap_gain_over_prevalence": None if ap is None else ap - prev,
        "ap_lift_over_prevalence": None if ap is None else (ap / prev if prev > 0 else None),
        "ap_normalized_gain_over_prevalence": None if ap is None else ((ap - prev) / (1.0 - prev) if prev < 1 else None),
        **thr,
        "nll_y1_mean": nllp, "nll_y0_mean": nlln,
        "nll_y1_contrib": None if nllp is None else prev * nllp,
        "nll_y0_contrib": None if nlln is None else (1.0 - prev) * nlln,
        "brier_y1_mean": brp, "brier_y0_mean": brn,
        "brier_y1_contrib": None if brp is None else prev * brp,
        "brier_y0_contrib": None if brn is None else (1.0 - prev) * brn,
        "pred_prob_y1_mean": float(np.mean(p[y == 1])) if np.any(y == 1) else None,
        "pred_prob_y0_mean": float(np.mean(p[y == 0])) if np.any(y == 0) else None,
        "nll_contribution_identity_diff": None if (nllp is None or nlln is None) else abs((prev * nllp + (1 - prev) * nlln) - core["nll_mean"]),
        "brier_contribution_identity_diff": None if (brp is None or brn is None) else abs((prev * brp + (1 - prev) * brn) - core["brier"]),
        **cal, "mce_10bin": rb["mce_10bin"], "mean_bin_gap": rb["mean_bin_gap"],
        "within_anchor_modality1_auroc": w1["auroc"], "within_anchor_modality1_eligible_anchors": w1["eligible_anchors"],
        "within_anchor_modality1_total_anchors": w1["total_anchors"], "within_anchor_modality1_eligible_pairs": w1["eligible_pairs"],
        "within_anchor_modality2_auroc": w2["auroc"], "within_anchor_modality2_eligible_anchors": w2["eligible_anchors"],
        "within_anchor_modality2_total_anchors": w2["total_anchors"], "within_anchor_modality2_eligible_pairs": w2["eligible_pairs"],
    }
    for pref, dd in (("prob_y1", dp), ("prob_y0", dn)):
        for k, v in dd.items():
            out[f"{pref}_{k}"] = v
    return {"scalar": out, "bins": rb["bins"]}


def mechanism_row(eta_full: np.ndarray, eta_noint: np.ndarray, add_c: np.ndarray, int_c: np.ndarray,
                  intercept_c: np.ndarray, y: np.ndarray, K: int) -> dict[str, Any]:
    fc = core_metrics(eta_full, y, K); nc = core_metrics(eta_noint, y, K)
    out = {f"full_{k}": v for k, v in fc.items()}
    out.update({f"noint_{k}": v for k, v in nc.items()})
    out["interaction_benefit_nll"] = nc["nll_mean"] - fc["nll_mean"]
    out["interaction_benefit_brier"] = nc["brier"] - fc["brier"]
    out["interaction_benefit_ece"] = nc["ece_10bin"] - fc["ece_10bin"]
    out["interaction_benefit_accuracy"] = fc["accuracy"] - nc["accuracy"]
    out["interaction_benefit_balanced_accuracy"] = fc["balanced_accuracy"] - nc["balanced_accuracy"]
    if K == 2:
        pf = expit(eta_full); pn = expit(eta_noint)
        af = auroc(pf, y); an = auroc(pn, y); apf = avg_precision(pf, y); apn = avg_precision(pn, y)
        tf = threshold_metrics(pf, y); tn = threshold_metrics(pn, y)
        out.update({"full_auroc": af, "noint_auroc": an,
                    "interaction_benefit_auroc": None if (af is None or an is None) else af - an,
                    "full_average_precision": apf, "noint_average_precision": apn,
                    "interaction_benefit_average_precision": None if (apf is None or apn is None) else apf - apn})
        for k in ("positive_class_recall", "specificity", "precision", "f1"):
            out[f"full_{k}"] = tf[k]; out[f"noint_{k}"] = tn[k]; out[f"interaction_benefit_{k}"] = tf[k] - tn[k]
    add = np.asarray(add_c, dtype=np.float64); inter = np.asarray(int_c, dtype=np.float64)
    b = np.asarray(intercept_c, dtype=np.float64)
    fullc = b[None, :] + add + inter
    out["intercept_rms"] = float(np.sqrt(np.mean(np.square(b))))
    out["additive_rms"] = float(np.sqrt(np.mean(np.square(add))))
    out["interaction_rms"] = float(np.sqrt(np.mean(np.square(inter))))
    out["full_rms"] = float(np.sqrt(np.mean(np.square(fullc))))
    out["interaction_rms_fraction"] = out["interaction_rms"] / out["full_rms"] if out["full_rms"] > 0 else 0.0
    out["binary_scalar_interaction_rms"] = float(np.sqrt(np.mean(np.square(eta_full - eta_noint)))) if K == 2 else None
    out["centered_row_sum_max_abs"] = float(np.max(np.abs(np.sum(fullc, axis=1))))
    return out


def paired_summary(diffs: np.ndarray, M: int | None = None, practical: float | None = None) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=np.float64); n = d.size; df = n - 1
    mean = float(np.mean(d)); sd = float(np.std(d, ddof=1)); se = sd / math.sqrt(n)
    tu = float(tdist.ppf(0.975, df)); ciu = [mean - tu * se, mean + tu * se]
    out: dict[str, Any] = {"n": int(n), "df": df, "mean": mean, "sd": sd, "se": se,
                           "t_critical_unadjusted_95": tu, "ci95_unadjusted": ciu}
    if M is not None:
        ta = float(tdist.ppf(1 - 0.05 / (2 * M), df))
        out["M"] = M; out["t_critical_adjusted"] = ta
        out["ci95_adjusted"] = [mean - ta * se, mean + ta * se]
    lo, hi = out.get("ci95_adjusted", ciu)
    out["ci_sign_support"] = "POSITIVE" if lo > 0 else ("NEGATIVE" if hi < 0 else "INCONCLUSIVE")
    if practical is not None:
        p = float(practical); out["practical_margin_nats"] = p
        if mean >= p and lo > 0:
            out["status"] = "PRACTICAL_ADVANTAGE_FIRST"
        elif mean <= -p and hi < 0:
            out["status"] = "PRACTICAL_ADVANTAGE_SECOND"
        else:
            out["status"] = "INCONCLUSIVE"
    return out


def eq_tost(diffs: np.ndarray, margin: float, M: int) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=np.float64); n = d.size; df = n - 1
    mean = float(np.mean(d)); sd = float(np.std(d, ddof=1)); se = sd / math.sqrt(n)
    alpha = 0.05 / M; ta = float(tdist.ppf(1 - alpha, df)); tu = float(tdist.ppf(0.95, df))
    if se > 0:
        plo = float(1 - tdist.cdf((mean + margin) / se, df)); phi = float(tdist.cdf((mean - margin) / se, df))
        plu = float(1 - tdist.cdf((mean + margin) / se, df)); phu = float(tdist.cdf((mean - margin) / se, df))
    else:
        plo = 0.0 if mean > -margin else 1.0; phi = 0.0 if mean < margin else 1.0
        plu, phu = plo, phi
    eqa = bool(plo < alpha and phi < alpha); equ = bool(plu < 0.05 and phu < 0.05)
    return {"n": int(n), "df": df, "mean": mean, "sd": sd, "se": se, "margin_nats": margin,
            "M_equivalence_family": M, "alpha_one_sided_adjusted": alpha,
            "t_critical_adjusted_one_sided": ta, "ci_equivalence_adjusted": [mean - ta * se, mean + ta * se],
            "p_low_adjusted": plo, "p_high_adjusted": phi, "equivalent_adjusted": eqa,
            "t_critical_unadjusted_90": tu, "ci90_unadjusted": [mean - tu * se, mean + tu * se],
            "p_low_unadjusted": plu, "p_high_unadjusted": phu, "equivalent_unadjusted": equ,
            "both_null_rejected_adjusted": eqa}


def aggregate_rows(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    groups = collections.defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    fields = []
    if rows:
        for k, v in rows[0].items():
            if k in keys:
                continue
            if isinstance(v, (bool, int, float, np.integer, np.floating)) and k not in fields:
                fields.append(k)
    out = []
    for gk in sorted(groups, key=lambda x: tuple(str(v) for v in x)):
        g = groups[gk]; rec = {k: gk[i] for i, k in enumerate(keys)}; rec["n_seeds"] = len(g)
        for f in fields:
            vals = []
            for r in g:
                v = r.get(f)
                if v is None:
                    continue
                if isinstance(v, bool):
                    v = 1.0 if v else 0.0
                v = float(v)
                if math.isfinite(v):
                    vals.append(v)
            if vals:
                rec[f"{f}_mean"] = float(np.mean(vals))
                rec[f"{f}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            else:
                rec[f"{f}_mean"] = None; rec[f"{f}_sd"] = None
        out.append(rec)
    return out


class Checker:
    def __init__(self):
        self.checks: list[dict[str, Any]] = []
        self.fail_closed_results: list[dict[str, Any]] = []

    def add(self, name: str, cond: bool, detail: Any = None) -> None:
        self.checks.append({"check": name, "passed": bool(cond), "detail": detail})

    def fail_closed(self, name: str, cond: bool, detail: Any = None) -> None:
        self.checks.append({"check": name, "passed": bool(cond), "detail": detail})
        self.fail_closed_results.append({"control": name, "detected": bool(cond), "detail": detail})

    def close(self, a: Any, b: Any, path: str, tol: float = TOL) -> list[str]:
        """Return mismatch descriptions comparing expected a to actual b."""
        errs = []
        if isinstance(a, dict):
            if not isinstance(b, dict):
                return [f"{path}: actual not dict"]
            for k, v in a.items():
                if k not in b:
                    errs.append(f"{path}.{k}: missing")
                else:
                    errs.extend(self.close(v, b[k], f"{path}.{k}", tol))
        elif isinstance(a, list):
            if not isinstance(b, list):
                return [f"{path}: actual not list"]
            if len(a) != len(b):
                return [f"{path}: len {len(a)} != {len(b)}"]
            for i, (x, y) in enumerate(zip(a, b)):
                errs.extend(self.close(x, y, f"{path}[{i}]", tol))
        elif a is None or b is None:
            if a is not b and not (a is None and b is None):
                errs.append(f"{path}: {a!r} != {b!r}")
        elif isinstance(a, bool) or isinstance(b, bool):
            if bool(a) != bool(b):
                errs.append(f"{path}: {a!r} != {b!r}")
        elif isinstance(a, (int, float, np.integer, np.floating)):
            try:
                av = float(a); bv = float(b)
                if not (math.isfinite(av) and math.isfinite(bv)):
                    if not (av == bv):
                        errs.append(f"{path}: {av} != {bv}")
                elif abs(av - bv) > tol:
                    errs.append(f"{path}: {av} != {bv} (diff {abs(av-bv):.3g})")
            except Exception:
                if a != b:
                    errs.append(f"{path}: {a!r} != {b!r}")
        else:
            if a != b:
                errs.append(f"{path}: {a!r} != {b!r}")
        return errs

    def compare_rows(self, name: str, expected: list[dict[str, Any]], actual: list[dict[str, Any]],
                     keys: tuple[str, ...], tol: float = TOL, compare_fields: list[str] | None = None) -> None:
        def kmap(rows):
            return {tuple(str(r[k]) for k in keys): r for r in rows}
        em, am = kmap(expected), kmap(actual)
        errs = []
        if set(em) != set(am):
            errs.append(f"key set mismatch missing={list(set(em)-set(am))[:3]} extra={list(set(am)-set(em))[:3]}")
        for k in em:
            if k not in am:
                continue
            fields = compare_fields if compare_fields is not None else list(em[k].keys())
            for f in fields:
                errs.extend(self.close(em[k].get(f), am[k].get(f), f"{k}.{f}", tol))
        self.add(name, len(errs) == 0, {"rows": len(expected), "errors": errs[:10], "error_count": len(errs)})

    def check_close(self, name: str, expected: Any, actual: Any, tol: float = TOL) -> None:
        errs = self.close(expected, actual, name, tol)
        self.add(name, len(errs) == 0, {"errors": errs[:10], "error_count": len(errs)})


# ---------------- independent refit implementation ----------------
def fit_logistic_penalized(X: np.ndarray, y: np.ndarray, pen: np.ndarray, K: int) -> dict[str, Any]:
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.int64); pen = np.asarray(pen, dtype=np.float64)
    n, p = X.shape
    if K == 2:
        def fun(theta):
            b = theta[0]; w = theta[1:]
            eta = b + X @ w
            nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
            obj = nll + 0.5 * float(np.sum(pen * w * w))
            r = expit(eta) - y
            gb = float(np.sum(r)); gw = X.T @ r + pen * w
            return obj, np.concatenate([[gb], gw])
        res = minimize(fun, np.zeros(p + 1), jac=True, method="L-BFGS-B",
                       options={"maxiter": 3000, "maxls": 60, "ftol": 1e-14, "gtol": 1e-8})
        b = float(res.x[0]); w = np.asarray(res.x[1:], dtype=np.float64)
        return {"kind": "binary", "b": b, "w": w, "K": 2, "success": bool(res.success),
                "grad_inf": float(np.max(np.abs(res.jac)))}
    def unpack(theta):
        W = theta[:p * K].reshape(p, K, order="C")
        b_rest = theta[p * K:]
        b = np.concatenate([[0.0], b_rest])
        return W, b
    def fun(theta):
        W, b = unpack(theta)
        eta = X @ W + b[None, :]
        lse = logsumexp(eta, axis=1)
        nll = float(np.sum(lse - eta[np.arange(n), y]))
        obj = nll + 0.5 * float(np.sum(pen[:, None] * W * W))
        P = np.exp(eta - lse[:, None])
        R = P.copy(); R[np.arange(n), y] -= 1.0
        gW = X.T @ R + pen[:, None] * W
        gb = np.sum(R, axis=0)[1:]
        return obj, np.concatenate([gW.ravel(order="C"), gb])
    theta0 = np.zeros(p * K + K - 1)
    res = minimize(fun, theta0, jac=True, method="L-BFGS-B",
                   options={"maxiter": 4000, "maxls": 60, "ftol": 1e-14, "gtol": 1e-8})
    W, b = unpack(res.x)
    return {"kind": "multiclass", "W": W, "b": b, "K": K, "success": bool(res.success),
            "grad_inf": float(np.max(np.abs(res.jac)))}


def fit_predict_refit(cond: tuple[int, str, int, int], z: np.lib.npyio.NpzFile,
                      selections: dict[tuple[int, str, int, int], dict[str, Any]],
                      source_stage: Path) -> dict[str, Any]:
    seed, task, d, budget = cond
    K = 10 if task == "share" else 2
    # Load features and pairs/labels from sources; verify pair/label hashes externally.
    feat_path = source_stage / "features" / f"seed{seed}" / "resnet18_imagenet1k_v1_pooled_features.npz"
    fz = np.load(feat_path, allow_pickle=False)
    trf = fz["train_features"].astype(np.float64); tef = fz["test_features"].astype(np.float64)
    pairs = np.asarray(z[f"pairs_seed{seed}"], dtype=np.int64)
    outer = np.asarray(z[f"outer_pairs_seed{seed}"], dtype=np.int64)[:budget]
    y_eval = np.asarray(z[f"y_eval_seed{seed}_{task}"], dtype=np.int64)
    y_outer = np.asarray(z[f"y_outer_seed{seed}_{task}"], dtype=np.int64)[:budget]
    # Exact training-only PCA per modality on unique source rows in outer prefix.
    rows1 = np.unique(outer[:, 0]); rows2 = np.unique(outer[:, 1])
    pca1 = PCA(n_components=d, svd_solver="full").fit(trf[rows1])
    pca2 = PCA(n_components=d, svd_solver="full").fit(trf[rows2])
    h = hashlib.sha256()
    for a in (pca1.components_, pca1.mean_, pca2.components_, pca2.mean_):
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
    pca_hash = h.hexdigest()
    Z1tr = pca1.transform(trf)[outer[:, 0]]; Z2tr = pca2.transform(trf)[outer[:, 1]]
    Z1ev = pca1.transform(tef)[pairs[:, 0]]; Z2ev = pca2.transform(tef)[pairs[:, 1]]
    def design(z1, z2):
        Xint = (z1[:, :, None] * z2[:, None, :]).reshape(z1.shape[0], d * d)
        XA = np.concatenate([z1, z2], axis=1)
        return {"Z1": z1, "Z2": z2, "XA": XA, "Xint": Xint, "XB": np.concatenate([XA, Xint], axis=1)}
    tr = design(Z1tr, Z2tr); ev = design(Z1ev, Z2ev)
    sel = selections[cond]["selection"]
    cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def get_fit(key: tuple[Any, ...], Xtr: np.ndarray, pen: np.ndarray) -> dict[str, Any]:
        if key not in cache:
            cache[key] = fit_logistic_penalized(Xtr, y_outer, pen, K)
        return cache[key]

    def shared(design_name: str, lam: float) -> dict[str, Any]:
        p = tr[design_name].shape[1]
        return get_fit(("shared", design_name, float(lam)), tr[design_name], np.full(p, float(lam)))

    def sep(la: float, li: float) -> dict[str, Any]:
        if math.isinf(float(li)):
            return shared("XA", float(la))
        if abs(float(la) - float(li)) == 0.0:
            return shared("XB", float(la))
        pen = np.concatenate([np.full(2 * d, float(la)), np.full(d * d, float(li))])
        return get_fit(("separate", float(la), float(li)), np.concatenate([tr["XA"], tr["Xint"]], axis=1), pen)

    specs: dict[str, tuple[dict[str, Any], str, str]] = {}
    specs["U1"] = (shared("Z1", sel["U1"]["lambda"]), "Z1", "shared")
    specs["U2"] = (shared("Z2", sel["U2"]["lambda"]), "Z2", "shared")
    specs["A"] = (shared("XA", sel["A"]["lambda"]), "XA", "shared")
    specs["B"] = (shared("XB", sel["B"]["lambda"]), "XB", "shared")
    specs["C"] = (sep(sel["C"]["lambda_add"], sel["C"]["lambda_int"]), "XA" if math.isinf(float(sel["C"]["lambda_int"])) else "XB", "wrapper")
    specs["D"] = (sep(sel["D"]["lambda_add"], sel["D"]["lambda_int"]), "XB", "wrapper")
    if sel["F"]["family"] == "A":
        specs["F"] = specs["A"]
    else:
        specs["F"] = specs["B"]
    specs["A_matched"] = (shared("XA", sel["A_matched"]["lambda"]), "XA", "shared")
    specs["B_matched"] = (shared("XB", sel["B_matched"]["lambda"]), "XB", "shared")
    specs["F_matched"] = specs["A_matched"] if sel["F_matched"]["family"] == "A" else specs["B_matched"]

    cond_name = f"{task}_d{d}_n{budget}"
    out = {"condition": cond_name, "seed": seed, "task": task, "dim": d, "budget": budget,
           "pca_hash": pca_hash, "pca_hash_match": None, "models": {}}
    for model in MODELS:
        fit, design_name, fkind = specs[model]
        if fkind == "wrapper":
            # Determine actual design passed to model: separate uses XB concatenation.
            if fit["kind"] == "binary":
                w = fit["w"]
                if fit["kind"] == "binary" and model in ("C", "D") and not math.isinf(float(sel[model]["lambda_int"])) and abs(float(sel[model]["lambda_add"]) - float(sel[model]["lambda_int"])) > 0:
                    Xev = np.concatenate([ev["XA"], ev["Xint"]], axis=1)
                    eta = fit["b"] + Xev @ w
                else:
                    eta = fit["b"] + ev[design_name] @ w
            else:
                W, b = fit["W"], fit["b"]
                if model in ("C", "D") and not math.isinf(float(sel[model]["lambda_int"])) and abs(float(sel[model]["lambda_add"]) - float(sel[model]["lambda_int"])) > 0:
                    Xev = np.concatenate([ev["XA"], ev["Xint"]], axis=1)
                else:
                    Xev = ev[design_name]
                eta = Xev @ W + b[None, :]
        else:
            if fit["kind"] == "binary":
                eta = fit["b"] + ev[design_name] @ fit["w"]
            else:
                eta = ev[design_name] @ fit["W"] + fit["b"][None, :]
        if K == 2:
            eta = np.asarray(eta, dtype=np.float64).reshape(-1)
        stored_eta = np.asarray(z[f"eta__{seed}__{cond_name}__{model}"], dtype=np.float64)
        p_ref = probs_from_eta(eta, K); p_store = probs_from_eta(stored_eta, K)
        max_pdiff = float(np.max(np.abs(p_ref - p_store)))
        m_ref = core_metrics(eta, y_eval, K); m_store = core_metrics(stored_eta, y_eval, K)
        max_ndiff = max(abs(m_ref["nll_mean"] - m_store["nll_mean"]), abs(m_ref["brier"] - m_store["brier"]),
                        abs(m_ref["accuracy"] - m_store["accuracy"]), abs(m_ref["balanced_accuracy"] - m_store["balanced_accuracy"]))
        out["models"][model] = {"max_abs_prob_diff": max_pdiff, "max_abs_metric_diff": float(max_ndiff),
                                "fit_kind": fit["kind"], "success": bool(fit.get("success", True)),
                                "grad_inf": float(fit.get("grad_inf", float("nan")))}
    return out


def main() -> None:
    t0 = time.time()
    ck = Checker()
    # Zero production imports at entry.
    prod_at_entry = sorted(m for m in sys.modules if m == "acmmm" or m.startswith("acmmm."))
    ck.add("zero_production_imports_at_entry", len(prod_at_entry) == 0, prod_at_entry)
    cfg = json.loads(CONFIG_PATH.read_text())
    freeze_path = PUBLIC / "A2S4D_PROTOCOL_FREEZE_RECEIPT.json"
    freeze = json.loads(freeze_path.read_text())
    task1_path = PUBLIC / "A2S4D_TASK1_RECOVERY_RECEIPT.json"
    task1 = json.loads(task1_path.read_text())
    exp_path = PUBLIC / "A2S4_EXPERIMENT_RESULTS_RECEIPT.json"
    exp = json.loads(exp_path.read_text())
    src_path = SOURCE / "experiment_v1/prospective_results_private_v1.json"
    src = json.loads(src_path.read_text())
    meta = json.loads((STAGE / "predictions_v1/predictions_metadata_private_v1.json").read_text())
    pred_path = STAGE / meta["npz_path_relative"]
    ck.add("source_private_results_hash_pinned", sha_file(src_path) == exp["private_results_json_sha256"])
    ck.add("recovered_arrays_hash_matches_metadata", sha_file(pred_path) == meta["npz_sha256"])
    ck.add("config_hash_consistent_with_freeze", sha_file(CONFIG_PATH) == freeze["diagnostic_config_sha256"])
    ck.add("task1_verified", task1.get("status") == "A2S4D_TASK1_RECOVERY_PARITY_VERIFIED" and bool(task1.get("all_checks_passed")))
    sel_records = {(int(r["seed"]), r["task"], int(r["dim"]), int(r["budget"])): r for r in src["condition_selection_records"]}
    split_records = {int(r["seed"]): r for r in src["seed_split_label_hashes"]}
    meta_by_key = {(int(r["seed"]), r["task"], int(r["dim"]), int(r["budget"]), r["model"]): r for r in meta["model_meta"]}

    # Load and recompute all metrics independently from raw predictions.
    base_rows = []; task2_rows = []; bins_rows = []; mech_rows = []; repro_rows = []
    base_map = {}; t2_map = {}; mech_map = {}
    refit_conditions = [(42, "synergy", 32, 1024), (42, "share", 8, 256)]
    with np.load(pred_path, allow_pickle=False) as z:
        # verify split/label arrays.
        split_ok = True
        for seed in SEEDS:
            rec = split_records[seed]
            if arr_sha(np.asarray(z[f"pairs_seed{seed}"], dtype=np.int64)) != rec["eval_pairs_sha256"]:
                split_ok = False
            if arr_sha(np.asarray(z[f"outer_pairs_seed{seed}"], dtype=np.int64)) != rec["outer_pairs_sha256"]:
                split_ok = False
            for task in TASKS:
                if arr_sha(np.asarray(z[f"y_eval_seed{seed}_{task}"], dtype=np.int64)) != rec["labels_sha256"][task]["eval"]:
                    split_ok = False
                if arr_sha(np.asarray(z[f"y_outer_seed{seed}_{task}"], dtype=np.int64)) != rec["labels_sha256"][task]["outer"]:
                    split_ok = False
        ck.add("prediction_split_and_label_hashes_match_pinned_manifest", split_ok)
        for seed in SEEDS:
            pairs = np.asarray(z[f"pairs_seed{seed}"], dtype=np.int64)
            for task in TASKS:
                K = 10 if task == "share" else 2
                y_eval = np.asarray(z[f"y_eval_seed{seed}_{task}"], dtype=np.int64)
                y_outer_full = np.asarray(z[f"y_outer_seed{seed}_{task}"], dtype=np.int64)
                for d in DIMS:
                    for budget in BUDGETS:
                        cond = f"{task}_d{d}_n{budget}"
                        y_outer = y_outer_full[:budget]
                        etas = {}
                        for model in MODELS:
                            eta = np.asarray(z[f"eta__{seed}__{cond}__{model}"], dtype=np.float64)
                            etas[model] = eta
                            cm = core_metrics(eta, y_eval, K)
                            base_rows.append({"seed": seed, "task": task, "dim": d, "budget": budget,
                                              "condition": cond, "model": model, **cm})
                            base_map[(seed, task, d, budget, model)] = cm
                        if task == "synergy":
                            for model in MODELS:
                                syn = synergy_row(etas[model], y_eval, y_outer, pairs)
                                row = {"seed": seed, "task": task, "dim": d, "budget": budget,
                                       "condition": cond, "model": model, **syn["scalar"]}
                                task2_rows.append(row); t2_map[(seed, task, d, budget, model)] = syn["scalar"]
                                for b in syn["bins"]:
                                    bins_rows.append({"seed": seed, "task": task, "dim": d, "budget": budget,
                                                      "condition": cond, "model": model, **b})
                        for model in ("B", "C", "D"):
                            noint = np.asarray(z[f"noint_eta__{seed}__{cond}__{model}"], dtype=np.float64)
                            add = np.asarray(z[f"add_cent__{seed}__{cond}__{model}"], dtype=np.float64)
                            inter = np.asarray(z[f"int_cent__{seed}__{cond}__{model}"], dtype=np.float64)
                            ic = np.asarray(z[f"intercept_cent__{seed}__{cond}__{model}"], dtype=np.float64)
                            mm = mechanism_row(etas[model], noint, add, inter, ic, y_eval, K)
                            mmeta = meta_by_key[(seed, task, d, budget, model)]
                            ms = mmeta["selected"]
                            la = ms.get("lambda_add", ms.get("lambda"))
                            li = ms.get("lambda_int")
                            is_inf_li = li is None or (isinstance(li, str) and li == "inf") or (isinstance(li, (int, float)) and math.isinf(float(li)))
                            nllA = base_map[(seed, task, d, budget, "A")]["nll_mean"]
                            row = {"seed": seed, "task": task, "dim": d, "budget": budget,
                                   "condition": cond, "model": model, **mm,
                                   "nll_A_same_seed_condition": nllA,
                                   "gap_noint_vs_A": mm["noint_nll_mean"] - nllA,
                                   "gap_full_vs_A": mm["full_nll_mean"] - nllA,
                                   "selected_lambda_add": None if la is None else float(la),
                                   "selected_lambda_int_finite": None if is_inf_li else float(li),
                                   "selected_lambda_int_is_inf": bool(ms.get("is_infinity_fallback", False)),
                                   "selected_is_diagonal_equal_penalty": bool(ms.get("is_diagonal_equal_penalty", False)),
                                   "effective_df": None if mmeta.get("effective_df") is None else float(mmeta["effective_df"]),
                                   "parameter_count": int(mmeta["parameter_count"]),
                                   "fallback_single_class": bool(mmeta["fallback_single_class"]),
                                   "n_iter": int(mmeta["n_iter"]), "grad_inf": float(mmeta["grad_inf"]),
                                   "solver_used": str(mmeta["solver_used"]), "fit_kind": str(mmeta["fit_kind"])}
                            mech_rows.append(row); mech_map[(seed, task, d, budget, model)] = mm
                        pC = probs_from_eta(etas["C"], K)
                        diffs = {ref: float(np.max(np.abs(pC - probs_from_eta(etas[ref], K)))) for ref in ("A", "B", "F")}
                        exA = diffs["A"] <= 1e-10; exB = diffs["B"] <= 1e-10
                        near = (not exA and not exB) and min(diffs["A"], diffs["B"]) <= 1e-4
                        mat = diffs["A"] > 1e-4 and diffs["B"] > 1e-4
                        csel = sel_records[(seed, task, d, budget)]["selection"]["C"]
                        cc = ("C_infinity_additive_fallback" if csel.get("is_infinity_fallback") else
                              ("C_equal_penalty_diagonal" if csel.get("is_diagonal_equal_penalty") else "C_separate_finite_nondiagonal"))
                        repro_rows.append({
                            "seed": seed, "task": task, "dim": d, "budget": budget, "condition": cond,
                            "diff_C_A": diffs["A"], "diff_C_B": diffs["B"], "diff_C_F": diffs["F"],
                            "exact_additive_A": exA, "exact_shared_bilinear_B": exB,
                            "exact_F": diffs["F"] <= 1e-10, "exact_both_A_B": exA and exB,
                            "near_not_exact": near, "materially_distinct": mat,
                            "other_distinct": not (exA or exB or near or mat),
                            "C_selected_config_category": cc,
                        })
        # ---------------- Representative refit parity ----------------
        refit_results = []
        for cond in refit_conditions:
            rr = fit_predict_refit(cond, z, sel_records, SOURCE)
            seed, task, d, budget = cond
            cond_name = f"{task}_d{d}_n{budget}"
            expected_pca = sel_records[cond]["pca_hashes"]["outer"]["pca_sha256"]
            rr["pca_hash_match"] = bool(rr["pca_hash"] == expected_pca)
            refit_results.append(rr)
        ck.add("representative_refit_pca_hashes_match_frozen_manifest", all(r["pca_hash_match"] for r in refit_results))
        max_prob_diff = max(m["max_abs_prob_diff"] for r in refit_results for m in r["models"].values())
        max_met_diff = max(m["max_abs_metric_diff"] for r in refit_results for m in r["models"].values())
        all_fit_success = all(m["success"] for r in refit_results for m in r["models"].values())
        ck.add("representative_refit_optimizer_success", all_fit_success,
               {r["condition"]: {m: v["success"] for m, v in r["models"].items()} for r in refit_results})
        ck.add("representative_refit_probability_parity", max_prob_diff <= 1e-4, {"max_abs_prob_diff": max_prob_diff, "tolerance": 1e-4})
        ck.add("representative_refit_metric_parity", max_met_diff <= 1e-4, {"max_abs_metric_diff": max_met_diff, "tolerance": 1e-4})

    # ---------------- Recompute public receipts and compare ----------------
    task2 = json.loads((PUBLIC / "A2S4D_TASK2_SYNERGY_DIAGNOSTICS_RECEIPT.json").read_text())
    task3 = json.loads((PUBLIC / "A2S4D_TASK3_MECHANISM_RECEIPT.json").read_text())
    task4 = json.loads((PUBLIC / "A2S4D_TASK4_STATISTICAL_INTERPRETATION_RECEIPT.json").read_text())

    # Task 2 metrics table.
    exp_t2_metrics = aggregate_rows(task2_rows, ("task", "dim", "budget", "condition", "model"))
    ck.compare_rows("task2_metrics_table_replay", exp_t2_metrics, task2["metrics_table"],
                    ("task", "dim", "budget", "condition", "model"))
    # Reliability table.
    exp_bins = aggregate_rows([r for r in bins_rows if int(r["count"]) > 0],
                              ("task", "dim", "budget", "condition", "model", "bin", "lower", "upper"))
    ck.compare_rows("task2_reliability_table_replay", exp_bins, task2["reliability_table_nonempty_bins"],
                    ("task", "dim", "budget", "condition", "model", "bin", "lower", "upper"))
    # Secondary contrasts.
    t2_metrics = ["nll_mean", "brier", "accuracy", "balanced_accuracy", "ece_10bin",
                  "auroc", "average_precision", "ap_gain_over_prevalence",
                  "positive_class_recall", "specificity", "precision", "f1",
                  "within_anchor_modality1_auroc", "within_anchor_modality2_auroc",
                  "calibration_intercept", "calibration_slope"]
    exp_sec = []
    for d in DIMS:
        for budget in BUDGETS:
            cond = f"synergy_d{d}_n{budget}"
            for comp in COMPARATORS:
                for metric in t2_metrics:
                    diffs = []
                    for seed in SEEDS:
                        vC = t2_map[(seed, "synergy", d, budget, "C")].get(metric)
                        vX = t2_map[(seed, "synergy", d, budget, comp)].get(metric)
                        if vC is not None and vX is not None:
                            diffs.append(float(vC) - float(vX))
                    ps = paired_summary(np.asarray(diffs), None, None) if len(diffs) == 10 else {
                        "n": len(diffs), "mean": None, "sd": None, "se": None, "ci95_unadjusted": [None, None]}
                    exp_sec.append({"task": "synergy", "dim": d, "budget": budget, "condition": cond,
                                    "comparator": comp, "metric": metric,
                                    "delta_definition": "C minus comparator; positive means C larger (for error metrics larger is worse)",
                                    **ps})
    ck.compare_rows("task2_secondary_contrasts_replay", exp_sec,
                    task2["secondary_contrasts_C_minus_comparator_unadjusted"],
                    ("task", "dim", "budget", "condition", "comparator", "metric"))

    # Task 3 mechanism table.
    exp_mech = aggregate_rows(mech_rows, ("task", "dim", "budget", "condition", "model"))
    ck.compare_rows("task3_mechanism_table_replay", exp_mech, task3["mechanism_condition_model_table"],
                    ("task", "dim", "budget", "condition", "model"))
    # Reproduction summary.
    repro_summary = {
        "total_condition_seed_cells": len(repro_rows),
        "categories_overall": {
            "exact_additive_A": sum(r["exact_additive_A"] for r in repro_rows),
            "exact_shared_bilinear_B": sum(r["exact_shared_bilinear_B"] for r in repro_rows),
            "exact_F": sum(r["exact_F"] for r in repro_rows),
            "exact_both_A_B": sum(r["exact_both_A_B"] for r in repro_rows),
            "near_not_exact": sum(r["near_not_exact"] for r in repro_rows),
            "materially_distinct": sum(r["materially_distinct"] for r in repro_rows),
            "other_distinct": sum(r["other_distinct"] for r in repro_rows),
        },
        "categories_by_task": {}, "C_selected_config_counts_overall": dict(collections.Counter(r["C_selected_config_category"] for r in repro_rows)),
        "C_selected_config_counts_by_task": {}, "prediction_difference_summary_by_task": {},
    }
    for task in TASKS:
        sub = [r for r in repro_rows if r["task"] == task]
        repro_summary["categories_by_task"][task] = {
            "n": len(sub), **{k: sum(r[k] for r in sub) for k in (
                "exact_additive_A", "exact_shared_bilinear_B", "exact_F", "exact_both_A_B",
                "near_not_exact", "materially_distinct", "other_distinct")}}
        repro_summary["C_selected_config_counts_by_task"][task] = dict(collections.Counter(r["C_selected_config_category"] for r in sub))
        repro_summary["prediction_difference_summary_by_task"][task] = {}
        for key in ("diff_C_A", "diff_C_B", "diff_C_F"):
            vals = np.asarray([r[key] for r in sub], dtype=np.float64)
            repro_summary["prediction_difference_summary_by_task"][task][key] = {
                "n": int(vals.size), "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
                "min": float(np.min(vals)), "max": float(np.max(vals))}
    ck.check_close("reproduction_counts_and_difference_summary", repro_summary["categories_overall"],
                   task3["reproduction_summary"]["categories_overall"])
    ck.check_close("reproduction_by_task", repro_summary["categories_by_task"], task3["reproduction_summary"]["categories_by_task"])
    ck.check_close("reproduction_config_counts_overall",
                   {k.removeprefix("C_"): v for k, v in repro_summary["C_selected_config_counts_overall"].items()},
                   task3["reproduction_summary"]["C_selected_config_counts_overall"])
    ck.check_close("reproduction_config_counts_by_task",
                   repro_summary["C_selected_config_counts_by_task"],
                   task3["reproduction_summary"]["C_selected_config_counts_by_task"])
    ck.check_close("reproduction_difference_summary", repro_summary["prediction_difference_summary_by_task"],
                   task3["reproduction_summary"]["prediction_difference_summary_by_task"], tol=1e-7)
    # Selected penalty/fallback counts recomputed from source selections + metadata.
    lam_models = ("U1", "U2", "A", "B", "A_matched", "B_matched")
    lam_counts = {m: collections.Counter() for m in lam_models}
    c_pairs = collections.Counter(); d_pairs = collections.Counter()
    f_fam = collections.Counter(); fm_fam = collections.Counter()
    c_cfg = collections.Counter(); d_cfg = collections.Counter()
    def lam_lab(v):
        if isinstance(v, str):
            return v
        fv = float(v)
        return "inf" if math.isinf(fv) else f"{fv:g}"
    for rec in sel_records.values():
        s = rec["selection"]
        for m in lam_models:
            lam_counts[m][lam_lab(s[m]["lambda"])] += 1
        c = s["C"]; dd = s["D"]
        c_pairs[f"add={lam_lab(c['lambda_add'])},int={lam_lab(c['lambda_int'])}"] += 1
        d_pairs[f"add={lam_lab(dd['lambda_add'])},int={lam_lab(dd['lambda_int'])}"] += 1
        f_fam[str(s["F"]["family"])] += 1; fm_fam[str(s["F_matched"]["family"])] += 1
        c_cfg["infinity_additive_fallback" if c["is_infinity_fallback"] else
              ("equal_penalty_diagonal" if c["is_diagonal_equal_penalty"] else "separate_finite_nondiagonal")] += 1
        d_cfg["equal_penalty_diagonal" if dd["is_diagonal_equal_penalty"] else "separate_finite_nondiagonal"] += 1
    t3sel = task3["selected_penalty_and_fallback_summary"]
    ck.add("selected_penalty_frequencies_replay",
           all(dict(lam_counts[m]) == t3sel["selected_lambda_frequencies"][m] for m in lam_models) and
           dict(c_pairs) == t3sel["C_selected_lambda_pair_frequencies"] and
           dict(d_pairs) == t3sel["D_selected_lambda_pair_frequencies"] and
           dict(f_fam) == t3sel["F_selected_family_frequencies"] and
           dict(fm_fam) == t3sel["F_matched_selected_family_frequencies"] and
           dict(c_cfg) == t3sel["C_config_counts"] and dict(d_cfg) == t3sel["D_config_counts"])
    solver_counts = {m: dict(collections.Counter(r["solver_used"] for r in meta["model_meta"] if r["model"] == m)) for m in MODELS}
    fb_counts = {m: sum(1 for r in meta["model_meta"] if r["model"] == m and r["fallback_single_class"]) for m in MODELS}
    ck.add("fallback_and_solver_counts_replay",
           solver_counts == t3sel["recovered_solver_used_counts_by_model"] and
           fb_counts == t3sel["recovered_single_class_fallback_counts_by_model"])

    # Task 4 recomputation.
    exp_model_contrasts = []; status_map = {}
    for task in TASKS:
        for d in DIMS:
            for budget in BUDGETS:
                cond = f"{task}_d{d}_n{budget}"
                for comp in COMPARATORS:
                    diffs = np.asarray([base_map[(s, task, d, budget, comp)]["nll_mean"] -
                                        base_map[(s, task, d, budget, "C")]["nll_mean"] for s in SEEDS])
                    ps = paired_summary(diffs, 56, 0.005)
                    status = ("C_PRACTICAL_ADVANTAGE" if ps.get("status") == "PRACTICAL_ADVANTAGE_FIRST" else
                              ("C_PRACTICAL_DISADVANTAGE" if ps.get("status") == "PRACTICAL_ADVANTAGE_SECOND" else "INCONCLUSIVE"))
                    status_map[(comp, task, d, budget)] = status
                    exp_model_contrasts.append({"family": "model_nll_contrasts", "task": task, "dim": d,
                                                "budget": budget, "condition": cond, "comparator": comp,
                                                "contrast": "NLL(comparator) - NLL(C); positive favors C",
                                                **ps, "decision": status})
    ck.compare_rows("task4_primary_model_nll_contrasts_replay", exp_model_contrasts,
                    task4["primary_model_nll_contrasts"], ("task", "dim", "budget", "condition", "comparator"))
    exp_rel = []
    for task in TASKS:
        for d in DIMS:
            for budget in BUDGETS:
                cond = f"{task}_d{d}_n{budget}"
                for model in ("B", "C", "D"):
                    diffs = np.asarray([mech_map[(s, task, d, budget, model)]["interaction_benefit_nll"] for s in SEEDS])
                    ps = paired_summary(diffs, 24, 0.005)
                    status = ("INTERACTION_RELIANCE_PRACTICAL" if ps.get("status") == "PRACTICAL_ADVANTAGE_FIRST"
                              else ("INTERACTION_REMOVAL_IMPROVES_PRACTICAL" if ps.get("status") == "PRACTICAL_ADVANTAGE_SECOND" else "INCONCLUSIVE"))
                    exp_rel.append({"family": "mechanism_interaction_reliance", "task": task, "dim": d,
                                    "budget": budget, "condition": cond, "model": model,
                                    "contrast": "NLL(interaction_removed) - NLL(full); positive means reliance on fitted interaction",
                                    **ps, "decision": status})
    ck.compare_rows("task4_primary_mechanism_reliance_replay", exp_rel,
                    task4["primary_mechanism_interaction_reliance"], ("task", "dim", "budget", "condition", "model"))
    exp_syn = []
    for d in DIMS:
        for budget in BUDGETS:
            cond = f"synergy_d{d}_n{budget}"
            for comp in ("A", "B", "D", "F"):
                for metric in ("auroc", "average_precision"):
                    diffs = np.asarray([t2_map[(s, "synergy", d, budget, "C")][metric] -
                                        t2_map[(s, "synergy", d, budget, comp)][metric] for s in SEEDS])
                    ps = paired_summary(diffs, 32, None)
                    status = ("C_ADJUSTED_ADVANTAGE" if ps["ci_sign_support"] == "POSITIVE" else
                              ("COMPARATOR_ADJUSTED_ADVANTAGE" if ps["ci_sign_support"] == "NEGATIVE" else "INCONCLUSIVE"))
                    exp_syn.append({"family": "synergy_discrimination_contrasts", "task": "synergy",
                                    "dim": d, "budget": budget, "condition": cond, "comparator": comp,
                                    "metric": metric, "contrast": f"{metric}(C) - {metric}(comparator); positive favors C",
                                    **ps, "decision": status})
    ck.compare_rows("task4_primary_synergy_discrimination_replay", exp_syn,
                    task4["primary_synergy_discrimination_contrasts"],
                    ("task", "dim", "budget", "condition", "comparator", "metric"))
    exp_eq = []
    for comp, cname in (("F", "C_vs_F"), ("D", "C_vs_D")):
        for task in TASKS:
            for d in DIMS:
                for budget in BUDGETS:
                    cond = f"{task}_d{d}_n{budget}"
                    diffs = np.asarray([base_map[(s, task, d, budget, comp)]["nll_mean"] -
                                        base_map[(s, task, d, budget, "C")]["nll_mean"] for s in SEEDS])
                    eq = eq_tost(diffs, 0.005, 16)
                    sup = status_map[(comp, task, d, budget)]
                    dec = ("C_SUPERIOR" if sup == "C_PRACTICAL_ADVANTAGE" else
                           ("COMPARATOR_SUPERIOR" if sup == "C_PRACTICAL_DISADVANTAGE" else
                            ("EQUIVALENT" if eq["equivalent_adjusted"] else "INCONCLUSIVE")))
                    exp_eq.append({"comparison": cname, "comparator": comp, "task": task, "dim": d,
                                   "budget": budget, "condition": cond,
                                   "contrast": "NLL(comparator) - NLL(C)",
                                   "primary_superiority_decision": sup, **eq, "decision": dec})
    ck.compare_rows("task4_equivalence_tost_replay", exp_eq, task4["equivalence_tost"],
                    ("comparison", "task", "dim", "budget", "condition"))
    ck.check_close("task4_model_contrast_counts", {comp: {"n_conditions": 8,
                     "C_practical_advantage": sum(1 for r in exp_model_contrasts if r["comparator"] == comp and r["decision"] == "C_PRACTICAL_ADVANTAGE"),
                     "C_practical_disadvantage": sum(1 for r in exp_model_contrasts if r["comparator"] == comp and r["decision"] == "C_PRACTICAL_DISADVANTAGE"),
                     "inconclusive": sum(1 for r in exp_model_contrasts if r["comparator"] == comp and r["decision"] == "INCONCLUSIVE")}
              for comp in COMPARATORS}, task4["primary_model_nll_contrast_counts"])
    ck.check_close("task4_reliance_counts", {m: {"n_conditions": 8,
                  "interaction_reliance_practical": sum(1 for r in exp_rel if r["model"] == m and r["decision"] == "INTERACTION_RELIANCE_PRACTICAL"),
                  "interaction_removal_improves_practical": sum(1 for r in exp_rel if r["model"] == m and r["decision"] == "INTERACTION_REMOVAL_IMPROVES_PRACTICAL"),
                  "inconclusive": sum(1 for r in exp_rel if r["model"] == m and r["decision"] == "INCONCLUSIVE")}
              for m in ("B", "C", "D")}, task4["primary_mechanism_reliance_counts"])
    ck.check_close("task4_synergy_discrimination_counts", {comp: {metric: {"n_conditions": 4,
                              "C_adjusted_advantage": sum(1 for r in exp_syn if r["comparator"] == comp and r["metric"] == metric and r["decision"] == "C_ADJUSTED_ADVANTAGE"),
                              "comparator_adjusted_advantage": sum(1 for r in exp_syn if r["comparator"] == comp and r["metric"] == metric and r["decision"] == "COMPARATOR_ADJUSTED_ADVANTAGE"),
                              "inconclusive": sum(1 for r in exp_syn if r["comparator"] == comp and r["metric"] == metric and r["decision"] == "INCONCLUSIVE")}
                      for metric in ("auroc", "average_precision")}
              for comp in ("A", "B", "D", "F")}, task4["primary_synergy_discrimination_counts"])
    ck.check_close("task4_equivalence_summary_counts", {cname: {"n_conditions": 8,
                      "equivalent_adjusted": sum(1 for r in exp_eq if r["comparison"] == cname and r["decision"] == "EQUIVALENT"),
                      "C_superior": sum(1 for r in exp_eq if r["comparison"] == cname and r["decision"] == "C_SUPERIOR"),
                      "comparator_superior": sum(1 for r in exp_eq if r["comparison"] == cname and r["decision"] == "COMPARATOR_SUPERIOR"),
                      "inconclusive": sum(1 for r in exp_eq if r["comparison"] == cname and r["decision"] == "INCONCLUSIVE"),
                      "equivalent_unadjusted_auxiliary": sum(1 for r in exp_eq if r["comparison"] == cname and r["equivalent_unadjusted"])}
              for cname in ("C_vs_F", "C_vs_D")}, task4["equivalence_summary"], tol=1e-7)

    # ---------------- Positive / negative controls ----------------
    # 1. Known binary core metrics.
    eta = np.array([-1.0, 1.0, 1.0, -1.0]); yy = np.array([0, 1, 1, 0])
    cm = core_metrics(eta, yy, 2)
    p_known = 1.0 / (1.0 + math.exp(1.0))
    ok1 = (abs(cm["nll_mean"] - math.log(1.0 + math.exp(-1.0))) < 1e-12 and
           abs(cm["brier"] - p_known ** 2) < 1e-12 and abs(cm["accuracy"] - 1.0) < 1e-12 and
           abs(cm["balanced_accuracy"] - 1.0) < 1e-12)
    ck.add("control_core_metrics_known_binary", ok1, cm)
    # 2. Known AUROC/AP + constant/reversed negative controls.
    y2 = np.array([0, 0, 1, 1]); s2 = np.array([0.1, 0.4, 0.35, 0.8])
    auc2 = auroc(s2, y2); ap2 = avg_precision(s2, y2)
    ck.add("control_auroc_ap_known_values", abs(auc2 - 0.75) < 1e-12 and abs(ap2 - 5.0 / 6.0) < 1e-12, {"auroc": auc2, "ap": ap2})
    ck.add("control_constant_score_auroc_ap_null",
           abs(auroc(np.full(4, 0.5), y2) - 0.5) < 1e-12 and abs(avg_precision(np.full(4, 0.5), y2) - 0.5) < 1e-12)
    ck.add("control_reversed_score_auroc", abs(auroc(-s2, y2) - 0.25) < 1e-12)
    # 3. Threshold metrics known.
    tm = threshold_metrics(np.array([0.2, 0.5, 0.8, 0.9]), np.array([0, 1, 1, 0]))
    ck.add("control_threshold_metrics_known",
           abs(tm["positive_class_recall"] - 1.0) < 1e-12 and abs(tm["specificity"] - 0.5) < 1e-12 and
           abs(tm["precision"] - 2 / 3) < 1e-12 and abs(tm["f1"] - 0.8) < 1e-12, tm)
    # 4. Calibration solver synthetic recovery.
    rng = np.random.default_rng(20261222)
    zz = rng.normal(0, 1.5, size=40000)
    pp = expit(zz)
    yy_cal = rng.binomial(1, expit(0.3 + 0.7 * zz)).astype(np.int64)
    cal_est = fit_calibration(pp, yy_cal)
    ck.add("control_calibration_synthetic_recovery",
           abs(cal_est["calibration_intercept"] - 0.3) < 0.05 and abs(cal_est["calibration_slope"] - 0.7) < 0.05,
           cal_est)
    yy_pc = rng.binomial(1, pp).astype(np.int64)
    cal_perf = fit_calibration(pp, yy_pc)
    ck.add("control_calibration_perfect_probabilities",
           abs(cal_perf["calibration_intercept"]) < 0.05 and abs(cal_perf["calibration_slope"] - 1.0) < 0.05, cal_perf)
    # 5. Reliability ECE constant-probability exact control.
    y_ece = np.array([1] * 30 + [0] * 70)
    p_ece = np.full(100, 0.3)
    rb = rel_bins(p_ece, y_ece)
    ck.add("control_ece_constant_probability_zero",
           rb["ece_10bin"] < 1e-12 and rb["mce_10bin"] < 1e-12 and rb["mean_bin_gap"] < 1e-12, rb["ece_10bin"])
    # 6. Within-anchor ranking control.
    pairs_ctrl = np.array([[0, 10], [0, 11], [1, 12], [1, 13], [2, 14]])
    y_ctrl = np.array([0, 1, 0, 1, 1]); p_ctrl = np.array([0.1, 0.9, 0.9, 0.1, 0.5])
    wa = within_anchor(p_ctrl, y_ctrl, pairs_ctrl, 0)
    ck.add("control_within_anchor_macro_and_exclusion",
           abs(wa["auroc"] - 0.5) < 1e-12 and wa["eligible_anchors"] == 2 and wa["total_anchors"] == 3 and wa["eligible_pairs"] == 4, wa)
    # 7. Mechanism component/gauge and benefit control.
    eta_f = np.array([0.2, -0.2, 1.0, 0.0]); eta_n = np.array([0.1, -0.1, 0.3, 0.0])
    y_mech = np.array([0, 1, 1, 0])
    add_c = np.column_stack([-eta_n / 2.0, eta_n / 2.0])
    int_c = np.column_stack([-(eta_f - eta_n) / 2.0, (eta_f - eta_n) / 2.0])
    ic = np.array([0.0, 0.0])
    mr = mechanism_row(eta_f, eta_n, add_c, int_c, ic, y_mech, 2)
    ck.add("control_mechanism_gauge_and_benefit",
           mr["centered_row_sum_max_abs"] < 1e-12 and mr["interaction_rms"] > 0 and
           abs(mr["binary_scalar_interaction_rms"] - float(np.sqrt(np.mean((eta_f - eta_n) ** 2)))) < 1e-12 and
           abs(mr["interaction_benefit_nll"] - (core_metrics(eta_n, y_mech, 2)["nll_mean"] - core_metrics(eta_f, y_mech, 2)["nll_mean"])) < 1e-12)
    mr0 = mechanism_row(eta_n, eta_n, add_c, np.zeros_like(add_c), ic, y_mech, 2)
    ck.add("control_mechanism_zero_interaction", mr0["interaction_rms"] < 1e-12 and abs(mr0["interaction_benefit_nll"]) < 1e-12)
    # 8. Class-conditional identity on real synergy row.
    real_t2 = task2_rows[0]
    ck.add("control_class_conditional_nll_brier_identities",
           real_t2["nll_contribution_identity_diff"] < 1e-12 and real_t2["brier_contribution_identity_diff"] < 1e-12,
           {"nll_diff": real_t2["nll_contribution_identity_diff"], "brier_diff": real_t2["brier_contribution_identity_diff"]})
    # 9. Paired inference and degenerate TOST controls.
    diffs = np.arange(1, 11, dtype=np.float64)
    ps = paired_summary(diffs, 56, 0.005)
    ck.add("control_paired_summary_known",
           abs(ps["mean"] - 5.5) < 1e-12 and abs(ps["sd"] - math.sqrt(82.5 / 9)) < 1e-12 and
           abs(ps["se"] - math.sqrt(82.5 / 9) / math.sqrt(10)) < 1e-12)
    eq_zero = eq_tost(np.zeros(10), 0.005, 16)
    eq_nonzero = eq_tost(np.full(10, 0.01), 0.005, 16)
    ck.add("control_equivalence_degenerate_and_outside",
           eq_zero["equivalent_adjusted"] and not eq_nonzero["equivalent_adjusted"],
           {"zero": eq_zero["equivalent_adjusted"], "outside": eq_nonzero["equivalent_adjusted"]})
    # 10. Random-score negative control on a real synergy cell with real imbalance.
    real_y = None; real_prev = None
    with np.load(pred_path, allow_pickle=False) as zz:
        real_y = np.asarray(zz["y_eval_seed42_synergy"], dtype=np.int64)
    real_prev = float(real_y.mean())
    random_scores = np.random.default_rng(777).uniform(size=real_y.size)
    auc_rand = auroc(random_scores, real_y); ap_rand = avg_precision(random_scores, real_y)
    ck.add("negative_control_random_scores_near_chance",
           abs(auc_rand - 0.5) < 0.05 and abs(ap_rand - real_prev) < 0.03,
           {"auroc": auc_rand, "ap": ap_rand, "prevalence": real_prev})
    # 11. Fail-closed tamper detection control.
    tampered = [dict(r) for r in exp_t2_metrics[:1]]
    tampered[0]["nll_mean_mean"] = tampered[0]["nll_mean_mean"] + 1e-3
    errs = ck.close(exp_t2_metrics[0], tampered[0], "tampered", tol=TOL)
    ck.fail_closed("negative_control_tampered_metric_detected", len(errs) > 0, errs[:2])
    tampered_bad_decision = dict(exp_eq[0]); tampered_bad_decision["decision"] = "WRONG_DECISION"
    errs2 = ck.close(exp_eq[0], tampered_bad_decision, "tampered_decision", tol=TOL)
    ck.fail_closed("negative_control_tampered_decision_detected", len(errs2) > 0, errs2[:2])

    # ---------------- Receipt ----------------
    prod_at_end = sorted(m for m in sys.modules if m == "acmmm" or m.startswith("acmmm."))
    ck.add("zero_production_imports_at_exit", len(prod_at_end) == 0, prod_at_end)
    all_passed = all(c["passed"] for c in ck.checks)
    receipt: dict[str, Any] = {
        "schema_version": "paper_a_a2s4d_independent_verification_receipt_v1",
        "status": "A2S4D_INDEPENDENT_VERIFICATION_VERIFIED" if all_passed else "A2S4D_INDEPENDENT_VERIFICATION_FAILED",
        "all_checks_passed": bool(all_passed),
        "date": "2026-12-22",
        "starting_head": EXPECTED_HEAD,
        "official_synthetic_benchmark_only": True,
        "retrospective_exploratory": True,
        "diagnostic_config_sha256": sha_file(CONFIG_PATH),
        "protocol_freeze_receipt_sha256": sha_file(freeze_path),
        "task1_recovery_receipt_sha256": sha_file(task1_path),
        "source_experiment_receipt_sha256": sha_file(exp_path),
        "source_private_results_sha256": sha_file(src_path),
        "recovered_prediction_arrays_sha256": sha_file(pred_path),
        "task2_receipt_sha256": sha_file(PUBLIC / "A2S4D_TASK2_SYNERGY_DIAGNOSTICS_RECEIPT.json"),
        "task3_receipt_sha256": sha_file(PUBLIC / "A2S4D_TASK3_MECHANISM_RECEIPT.json"),
        "task4_receipt_sha256": sha_file(PUBLIC / "A2S4D_TASK4_STATISTICAL_INTERPRETATION_RECEIPT.json"),
        "independent_production_imports": 0,
        "production_modules_loaded_at_entry": prod_at_entry,
        "production_modules_loaded_at_exit": prod_at_end,
        "replay_scope": {
            "task2_rows": len(task2_rows), "task2_reliability_rows": len(bins_rows),
            "task2_secondary_contrast_rows": len(exp_sec),
            "task3_mechanism_rows": len(mech_rows), "task3_reproduction_cells": len(repro_rows),
            "task4_model_contrast_rows": len(exp_model_contrasts),
            "task4_reliance_rows": len(exp_rel),
            "task4_synergy_discrimination_rows": len(exp_syn),
            "task4_equivalence_rows": len(exp_eq),
            "metric_tolerance": TOL,
        },
        "representative_refit_parity": {
            "conditions": [f"{r['seed']}:{r['condition']}" for r in refit_results],
            "models_per_condition": list(MODELS),
            "max_abs_probability_diff": float(max_prob_diff),
            "max_abs_metric_diff": float(max_met_diff),
            "tolerance_probability": 1e-4,
            "tolerance_metric": 1e-4,
            "all_optimizers_successful": bool(all_fit_success),
            "pca_hash_matches": all(r["pca_hash_match"] for r in refit_results),
            "per_condition_model_results": {
                r["condition"]: {"seed": r["seed"], "dim": r["dim"], "budget": r["budget"],
                                 "pca_hash_match": r["pca_hash_match"], "models": r["models"]}
                for r in refit_results
            },
        },
        "controls_and_negative_controls": [c for c in ck.checks if c["check"].startswith("control_") or
                                            c["check"].startswith("negative_control_")],
        "fail_closed_checks": ck.fail_closed_results,
        "checks_total": len(ck.checks),
        "checks_passed": sum(1 for c in ck.checks if c["passed"]),
        "checks": ck.checks,
        "runtime_environment": {
            "python": sys.version.split()[0], "numpy": np.__version__, "scipy": __import__("scipy").__version__,
            "sklearn": sklearn.__version__,
        },
        "verification_wall_s": float(time.time() - t0),
        "stop_boundary": cfg["stop_boundary"],
    }
    out = PUBLIC / "A2S4D_INDEPENDENT_VERIFICATION_RECEIPT.json"
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": receipt["status"], "checks_passed": receipt["checks_passed"], "checks_total": receipt["checks_total"],
        "max_abs_prob_diff_refit": max_prob_diff, "max_abs_metric_diff_refit": max_met_diff,
        "receipt_sha256": sha_file(out), "wall_s": receipt["verification_wall_s"],
        "failed_checks": [c["check"] for c in ck.checks if not c["passed"]][:10],
    }, indent=2))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""A2-S4D diagnostic metric definitions (frozen config implementation).

All probabilities are derived from stored evaluation logits; no labels are used
to tune thresholds or recalibrate predictions.  Independent verification
re-implements these definitions separately without importing this module.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import expit, logsumexp, softmax
from scipy.stats import rankdata


def as_json_float(x: Any) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def probs_from_eta(eta: np.ndarray, K: int) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64)
    if K == 2:
        p1 = expit(eta)
        return np.column_stack([1.0 - p1, p1])
    return softmax(eta, axis=1)


def nll_obs(eta: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    eta = np.asarray(eta, dtype=np.float64)
    if K == 2:
        return np.logaddexp(0.0, eta) - y.astype(np.float64) * eta
    return logsumexp(eta, axis=1) - eta[np.arange(y.size), y]


def core_metrics(eta: np.ndarray, y: np.ndarray, K: int) -> dict[str, float]:
    y = np.asarray(y, dtype=np.int64)
    eta = np.asarray(eta, dtype=np.float64)
    nll = nll_obs(eta, y, K)
    probs = probs_from_eta(eta, K)
    pred = np.argmax(probs, axis=1)
    recalls = [float(np.mean(pred[y == k] == k)) for k in range(K) if np.any(y == k)]
    if K == 2:
        brier = float(np.mean((probs[:, 1] - y.astype(np.float64)) ** 2))
        p1 = probs[:, 1]
        bins = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        for b in range(10):
            m = (p1 >= bins[b]) & ((p1 < bins[b + 1]) if b < 9 else (p1 <= bins[b + 1]))
            if np.any(m):
                ece += float(np.mean(m) * abs(np.mean(p1[m]) - np.mean(y[m])))
    else:
        onehot = np.eye(K)[y]
        brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
        conf = np.max(probs, axis=1)
        predp = probs[np.arange(y.size), pred]
        bins = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        for b in range(10):
            m = (conf >= bins[b]) & ((conf < bins[b + 1]) if b < 9 else (conf <= bins[b + 1]))
            if np.any(m):
                ece += float(np.mean(m) * abs(np.mean(predp[m]) - np.mean(pred[m] == y[m])))
    return {
        "nll_mean": float(np.mean(nll)),
        "brier": float(brier),
        "accuracy": float(np.mean(pred == y)),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else float("nan"),
        "ece_10bin": float(ece),
    }


def auroc(scores: np.ndarray, y: np.ndarray) -> float | None:
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n1 = int(np.sum(y == 1)); n0 = int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(scores, method="average")
    return float((np.sum(r[y == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def average_precision(scores: np.ndarray, y: np.ndarray) -> float | None:
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n1 = int(np.sum(y == 1))
    if n1 == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]
    yb = y[order].astype(np.float64)
    # Last index of each distinct score threshold.
    distinct = np.r_[np.where(np.diff(s) != 0)[0], s.size - 1]
    tps = np.cumsum(yb)[distinct]
    counts = (distinct + 1).astype(np.float64)
    precision = tps / counts
    recall = tps / float(n1)
    prev_recall = 0.0
    ap = 0.0
    for r, p in zip(recall, precision):
        ap += float((r - prev_recall) * p)
        prev_recall = float(r)
    return float(ap)


def threshold_metrics(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    pred = (p >= 0.5).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "positive_class_recall": float(recall),
        "specificity": float(specificity),
        "precision": float(precision),
        "f1": float(f1),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def distribution_summary(x: np.ndarray) -> dict[str, float | int]:
    x = np.asarray(x, dtype=np.float64)
    n = int(x.size)
    if n == 0:
        return {k: 0 for k in ("n", "mean", "sd", "min", "q05", "q25", "median", "q75", "q95", "max")}
    qs = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95], method="linear")
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    return {
        "n": n, "mean": float(np.mean(x)), "sd": sd,
        "min": float(np.min(x)), "q05": float(qs[0]), "q25": float(qs[1]),
        "median": float(qs[2]), "q75": float(qs[3]), "q95": float(qs[4]),
        "max": float(np.max(x)),
    }


def calibration_logistic(p: np.ndarray, y: np.ndarray, *, eps: float = 1e-12,
                         target_grad: float = 1e-8, max_iter: int = 100) -> dict[str, Any]:
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    pc = np.clip(p, eps, 1.0 - eps)
    z = np.log(pc / (1.0 - pc))
    a = 0.0
    b = 1.0
    converged = False
    iterations = 0
    for it in range(1, max_iter + 1):
        iterations = it
        eta = a + b * z
        q = expit(eta)
        w = q * (1.0 - q)
        g0 = float(np.sum(q - y))
        g1 = float(np.sum((q - y) * z))
        if max(abs(g0), abs(g1)) <= target_grad:
            converged = True
            break
        h00 = float(np.sum(w))
        h01 = float(np.sum(w * z))
        h11 = float(np.sum(w * z * z))
        det = h00 * h11 - h01 * h01
        if (not np.isfinite(det)) or abs(det) <= 1e-18 or h00 <= 0 or h11 <= 0:
            h00 += 1e-10; h11 += 1e-10
            det = h00 * h11 - h01 * h01
        if not np.isfinite(det) or abs(det) <= 1e-30:
            break
        da = (-g0 * h11 + g1 * h01) / det
        db = (-g1 * h00 + g0 * h01) / det
        if not (np.isfinite(da) and np.isfinite(db)):
            break
        a += float(da); b += float(db)
        if not (math.isfinite(a) and math.isfinite(b)):
            break
    if not converged:
        eta = a + b * z
        q = expit(eta)
        g0 = float(np.sum(q - y)); g1 = float(np.sum((q - y) * z))
        converged = max(abs(g0), abs(g1)) <= target_grad
    return {
        "calibration_intercept": as_json_float(a),
        "calibration_slope": as_json_float(b),
        "calibration_converged": bool(converged),
        "calibration_iterations": int(iterations),
    }


def reliability_bins(p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    edges = np.linspace(0.0, 1.0, 11)
    bins_out = []
    ece = 0.0
    gaps = []
    for b in range(10):
        if b < 9:
            m = (p >= edges[b]) & (p < edges[b + 1])
        else:
            m = (p >= edges[b]) & (p <= edges[b + 1])
        n = int(np.sum(m))
        if n > 0:
            mp = float(np.mean(p[m])); obs = float(np.mean(y[m])); gap = abs(mp - obs)
            ece += (n / float(y.size)) * gap
            gaps.append(gap)
            bins_out.append({"bin": b, "lower": float(edges[b]), "upper": float(edges[b + 1]),
                             "count": n, "mean_pred": mp, "observed_rate": obs, "abs_gap": gap})
        else:
            bins_out.append({"bin": b, "lower": float(edges[b]), "upper": float(edges[b + 1]),
                             "count": 0, "mean_pred": None, "observed_rate": None, "abs_gap": None})
    return {
        "ece_10bin": float(ece),
        "mce_10bin": float(max(gaps)) if gaps else 0.0,
        "mean_bin_gap": float(np.mean(gaps)) if gaps else 0.0,
        "bins": bins_out,
    }


def within_anchor_auroc(p: np.ndarray, y: np.ndarray, pairs: np.ndarray, anchor_column: int) -> dict[str, Any]:
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    pairs = np.asarray(pairs, dtype=np.int64)
    anchors = pairs[:, int(anchor_column)]
    unique = np.unique(anchors)
    vals = []
    eligible = 0
    eligible_pairs = 0
    for a in unique:
        idx = np.where(anchors == a)[0]
        yg = y[idx]
        if int(np.min(yg)) == int(np.max(yg)):
            continue
        auc = auroc(p[idx], yg)
        if auc is not None:
            vals.append(auc)
            eligible += 1
            eligible_pairs += int(idx.size)
    return {
        "auroc": float(np.mean(vals)) if vals else None,
        "eligible_anchors": int(eligible),
        "total_anchors": int(unique.size),
        "eligible_pairs": int(eligible_pairs),
    }


def synergy_diagnostic_row(eta: np.ndarray, y: np.ndarray, y_outer: np.ndarray,
                           pairs: np.ndarray) -> dict[str, Any]:
    eta = np.asarray(eta, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    p = expit(eta)
    prev = float(np.mean(y))
    train_prev = float(np.mean(np.asarray(y_outer, dtype=np.int64)))
    train_prev_clip = float(np.clip(train_prev, 1e-12, 1.0 - 1e-12))
    train_eta = float(np.log(train_prev_clip / (1.0 - train_prev_clip)))
    base_nll = float(np.mean(np.logaddexp(0.0, train_eta) - y.astype(np.float64) * train_eta))
    base_brier = float(np.mean((train_prev - y.astype(np.float64)) ** 2))
    base_pred_val = 1 if train_prev >= 0.5 else 0
    base_pred = np.full(y.shape, base_pred_val, dtype=np.int64)
    base_acc = float(np.mean(base_pred == y))
    recalls = [float(np.mean(base_pred[y == k] == k)) for k in (0, 1) if np.any(y == k)]
    base_bacc = float(np.mean(recalls)) if recalls else float("nan")
    core = core_metrics(eta, y, 2)
    auc = auroc(p, y)
    ap = average_precision(p, y)
    thr = threshold_metrics(p, y)
    nll = nll_obs(eta, y, 2)
    brier_obs = (p - y.astype(np.float64)) ** 2
    dist_pos = distribution_summary(p[y == 1])
    dist_neg = distribution_summary(p[y == 0])
    nll_pos = float(np.mean(nll[y == 1])) if np.any(y == 1) else None
    nll_neg = float(np.mean(nll[y == 0])) if np.any(y == 0) else None
    brier_pos = float(np.mean(brier_obs[y == 1])) if np.any(y == 1) else None
    brier_neg = float(np.mean(brier_obs[y == 0])) if np.any(y == 0) else None
    cal = calibration_logistic(p, y)
    rel = reliability_bins(p, y)
    wa1 = within_anchor_auroc(p, y, pairs, 0)
    wa2 = within_anchor_auroc(p, y, pairs, 1)
    out: dict[str, Any] = {
        "n_eval": int(y.size),
        "positive_prevalence": prev,
        "training_positive_prevalence_baseline": train_prev,
        "baseline_nll": base_nll,
        "baseline_brier": base_brier,
        "baseline_accuracy": base_acc,
        "baseline_balanced_accuracy": base_bacc,
        "baseline_ap": prev,
        **core,
        "auroc": as_json_float(auc),
        "average_precision": as_json_float(ap),
        "ap_prevalence_baseline": prev,
        "ap_gain_over_prevalence": as_json_float(None if ap is None else ap - prev),
        "ap_lift_over_prevalence": as_json_float(None if ap is None else (ap / prev if prev > 0 else None)),
        "ap_normalized_gain_over_prevalence": as_json_float(
            None if ap is None else ((ap - prev) / (1.0 - prev) if prev < 1 else None)
        ),
        **{k: v for k, v in thr.items() if k not in ("tp", "tn", "fp", "fn")},
        "tp": thr["tp"], "tn": thr["tn"], "fp": thr["fp"], "fn": thr["fn"],
        "nll_y1_mean": as_json_float(nll_pos), "nll_y0_mean": as_json_float(nll_neg),
        "nll_y1_contrib": as_json_float(None if nll_pos is None else prev * nll_pos),
        "nll_y0_contrib": as_json_float(None if nll_neg is None else (1.0 - prev) * nll_neg),
        "brier_y1_mean": as_json_float(brier_pos), "brier_y0_mean": as_json_float(brier_neg),
        "brier_y1_contrib": as_json_float(None if brier_pos is None else prev * brier_pos),
        "brier_y0_contrib": as_json_float(None if brier_neg is None else (1.0 - prev) * brier_neg),
        "pred_prob_y1_mean": float(np.mean(p[y == 1])) if np.any(y == 1) else None,
        "pred_prob_y0_mean": float(np.mean(p[y == 0])) if np.any(y == 0) else None,
        "nll_contribution_identity_diff": as_json_float(
            None if (nll_pos is None or nll_neg is None) else abs((prev * nll_pos + (1.0 - prev) * nll_neg) - core["nll_mean"])
        ),
        "brier_contribution_identity_diff": as_json_float(
            None if (brier_pos is None or brier_neg is None) else abs((prev * brier_pos + (1.0 - prev) * brier_neg) - core["brier"])
        ),
        **cal,
        "mce_10bin": rel["mce_10bin"],
        "mean_bin_gap": rel["mean_bin_gap"],
        "within_anchor_modality1_auroc": as_json_float(wa1["auroc"]),
        "within_anchor_modality1_eligible_anchors": wa1["eligible_anchors"],
        "within_anchor_modality1_total_anchors": wa1["total_anchors"],
        "within_anchor_modality1_eligible_pairs": wa1["eligible_pairs"],
        "within_anchor_modality2_auroc": as_json_float(wa2["auroc"]),
        "within_anchor_modality2_eligible_anchors": wa2["eligible_anchors"],
        "within_anchor_modality2_total_anchors": wa2["total_anchors"],
        "within_anchor_modality2_eligible_pairs": wa2["eligible_pairs"],
    }
    for prefix, d in (("prob_y1", dist_pos), ("prob_y0", dist_neg)):
        for k, v in d.items():
            out[f"{prefix}_{k}"] = v
    return {"scalar": out, "reliability_bins": rel["bins"]}


def mechanism_metric_row(eta_full: np.ndarray, eta_noint: np.ndarray,
                         add_cent: np.ndarray, int_cent: np.ndarray,
                         intercept_cent: np.ndarray, y: np.ndarray, K: int) -> dict[str, Any]:
    full_core = core_metrics(eta_full, y, K)
    noint_core = core_metrics(eta_noint, y, K)
    out: dict[str, Any] = {}
    for k, v in full_core.items():
        out[f"full_{k}"] = float(v)
    for k, v in noint_core.items():
        out[f"noint_{k}"] = float(v)
    # Interaction benefits: positive favors full model.
    out["interaction_benefit_nll"] = float(noint_core["nll_mean"] - full_core["nll_mean"])
    out["interaction_benefit_brier"] = float(noint_core["brier"] - full_core["brier"])
    out["interaction_benefit_ece"] = float(noint_core["ece_10bin"] - full_core["ece_10bin"])
    out["interaction_benefit_accuracy"] = float(full_core["accuracy"] - noint_core["accuracy"])
    out["interaction_benefit_balanced_accuracy"] = float(full_core["balanced_accuracy"] - noint_core["balanced_accuracy"])
    if K == 2:
        p_full = expit(np.asarray(eta_full, dtype=np.float64))
        p_no = expit(np.asarray(eta_noint, dtype=np.float64))
        auc_full = auroc(p_full, y); auc_no = auroc(p_no, y)
        ap_full = average_precision(p_full, y); ap_no = average_precision(p_no, y)
        tf = threshold_metrics(p_full, y); tn = threshold_metrics(p_no, y)
        out.update({
            "full_auroc": as_json_float(auc_full), "noint_auroc": as_json_float(auc_no),
            "interaction_benefit_auroc": as_json_float(None if (auc_full is None or auc_no is None) else auc_full - auc_no),
            "full_average_precision": as_json_float(ap_full), "noint_average_precision": as_json_float(ap_no),
            "interaction_benefit_average_precision": as_json_float(None if (ap_full is None or ap_no is None) else ap_full - ap_no),
        })
        for key in ("positive_class_recall", "specificity", "precision", "f1"):
            out[f"full_{key}"] = float(tf[key]); out[f"noint_{key}"] = float(tn[key])
            out[f"interaction_benefit_{key}"] = float(tf[key] - tn[key])
    add = np.asarray(add_cent, dtype=np.float64)
    inter = np.asarray(int_cent, dtype=np.float64)
    intercept = np.asarray(intercept_cent, dtype=np.float64)
    full_cent = intercept[None, :] + add + inter
    out["intercept_rms"] = float(np.sqrt(np.mean(np.square(intercept))))
    out["additive_rms"] = float(np.sqrt(np.mean(np.square(add))))
    out["interaction_rms"] = float(np.sqrt(np.mean(np.square(inter))))
    out["full_rms"] = float(np.sqrt(np.mean(np.square(full_cent))))
    out["interaction_rms_fraction"] = float(out["interaction_rms"] / out["full_rms"]) if out["full_rms"] > 0 else 0.0
    if K == 2:
        scalar_int = np.asarray(eta_full, dtype=np.float64) - np.asarray(eta_noint, dtype=np.float64)
        out["binary_scalar_interaction_rms"] = float(np.sqrt(np.mean(np.square(scalar_int))))
    else:
        out["binary_scalar_interaction_rms"] = None
    # Gauge/consistency summaries.
    out["centered_row_sum_max_abs"] = float(np.max(np.abs(np.sum(full_cent, axis=1))))
    return out


def paired_summary(diffs: np.ndarray, *, M: int | None = None, practical: float | None = None) -> dict[str, Any]:
    from scipy.stats import t as tdist
    d = np.asarray(diffs, dtype=np.float64)
    n = int(d.size)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = float(sd / math.sqrt(n))
    df = n - 1
    t_unadj = float(tdist.ppf(0.975, df))
    ci_unadj = [mean - t_unadj * se, mean + t_unadj * se]
    out: dict[str, Any] = {
        "n": n, "df": df, "mean": mean, "sd": sd, "se": se,
        "t_critical_unadjusted_95": t_unadj,
        "ci95_unadjusted": ci_unadj,
    }
    if M is not None:
        t_adj = float(tdist.ppf(1.0 - 0.05 / (2.0 * M), df))
        out["M"] = int(M)
        out["t_critical_adjusted"] = t_adj
        out["ci95_adjusted"] = [mean - t_adj * se, mean + t_adj * se]
    lo, hi = (out["ci95_adjusted"] if "ci95_adjusted" in out else out["ci95_unadjusted"])
    if lo > 0:
        out["ci_sign_support"] = "POSITIVE"
    elif hi < 0:
        out["ci_sign_support"] = "NEGATIVE"
    else:
        out["ci_sign_support"] = "INCONCLUSIVE"
    if practical is not None:
        p = float(practical)
        out["practical_margin_nats"] = p
        if mean >= p and lo > 0:
            out["status"] = "PRACTICAL_ADVANTAGE_FIRST"
        elif mean <= -p and hi < 0:
            out["status"] = "PRACTICAL_ADVANTAGE_SECOND"
        else:
            out["status"] = "INCONCLUSIVE"
    return out


def equivalence_tost(diffs: np.ndarray, *, margin: float, M: int) -> dict[str, Any]:
    from scipy.stats import t as tdist
    d = np.asarray(diffs, dtype=np.float64)
    n = int(d.size); df = n - 1
    mean = float(np.mean(d)); sd = float(np.std(d, ddof=1)); se = float(sd / math.sqrt(n))
    alpha_eq = 0.05 / float(M)
    t_adj = float(tdist.ppf(1.0 - alpha_eq, df))
    t_unadj = float(tdist.ppf(0.95, df))
    if se > 0:
        p_low_adj = float(1.0 - tdist.cdf((mean + margin) / se, df))
        p_high_adj = float(tdist.cdf((mean - margin) / se, df))
        p_low_un = float(1.0 - tdist.cdf((mean + margin) / se, df))
        p_high_un = float(tdist.cdf((mean - margin) / se, df))
    else:
        # Exact degenerate paired differences: test rejects iff mean is strictly inside margin.
        p_low_adj = 0.0 if mean > -margin else 1.0
        p_high_adj = 0.0 if mean < margin else 1.0
        p_low_un = p_low_adj
        p_high_un = p_high_adj
    ci_adj = [mean - t_adj * se, mean + t_adj * se]
    ci_un = [mean - t_unadj * se, mean + t_unadj * se]
    equiv_adj = bool(p_low_adj < alpha_eq and p_high_adj < alpha_eq)
    equiv_un = bool(p_low_un < 0.05 and p_high_un < 0.05)
    out = {
        "n": n, "df": df, "mean": mean, "sd": sd, "se": se,
        "margin_nats": float(margin),
        "M_equivalence_family": int(M),
        "alpha_one_sided_adjusted": float(alpha_eq),
        "t_critical_adjusted_one_sided": t_adj,
        "ci_equivalence_adjusted": ci_adj,
        "p_low_adjusted": p_low_adj,
        "p_high_adjusted": p_high_adj,
        "equivalent_adjusted": equiv_adj,
        "t_critical_unadjusted_90": t_unadj,
        "ci90_unadjusted": ci_un,
        "p_low_unadjusted": p_low_un,
        "p_high_unadjusted": p_high_un,
        "equivalent_unadjusted": equiv_un,
        "both_null_rejected_adjusted": equiv_adj,
    }
    return out

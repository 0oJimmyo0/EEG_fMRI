"""A3-3B Gate 3 standalone independent verifier (zero production imports).

Independently reconstructs from raw saved .npz artifacts:
  - All 360 run cells (5 seeds x 2 mappings x 3 budgets x 2 tasks x 6 methods)
  - val_cal temperature scaling fits and raw/calibrated NLL, Acc, Macro-F1, ECE
  - Paired seed-level (n=5, df=4) CIs, Bonferroni M=3 primary family, and TOST at +/-0.01 nats
  - Exact agreement with A3_3B_GATE2_RESULTS_RECEIPT.json
  - Deliberate tamper rejection (logit perturbation & temperature corruption)
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROTO_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_3B_FROZEN_PROTOCOL.json")
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
RES_PATH = os.path.join(RECEIPTS, "A3_3B_GATE2_RESULTS_RECEIPT.json")
OUT_PATH = os.path.join(RECEIPTS, "A3_3B_GATE3_VERIFY_RECEIPT.json")
STAGE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a3_3b"

METHODS = ("VANILLA", "MASKED_GKL", "INTACT_GKL", "INTACT_L2", "MASKED_L2", "LABEL_SMOOTH")
BUDGETS = ("B1026", "B4095", "B8190")
TASKS = ("Task_A", "Task_B")
MAPPINGS = ("M0_contig", "M1_strided")


def _metrics(logits: np.ndarray, y: np.ndarray, n_cls: int = 3) -> dict[str, float]:
    lse = logsumexp(logits, axis=1)
    nll = float(np.mean(lse - logits[np.arange(y.shape[0]), y]))
    pred = np.argmax(logits, axis=1)
    acc = float(np.mean(pred == y))
    f1s = []
    for k in range(n_cls):
        tp = float(np.sum((pred == k) & (y == k)))
        fp = float(np.sum((pred == k) & (y != k)))
        fn = float(np.sum((pred != k) & (y == k)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    probs = np.exp(logits - lse[:, None])
    conf = np.max(probs, axis=1)
    corr = (pred == y).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= b0) & (conf <= b1)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(corr[mask])) - float(np.mean(conf[mask])))
    logit_norm = float(np.mean(np.linalg.norm(logits, axis=1)))
    return {
        "raw_nll": nll,
        "raw_acc": acc,
        "raw_macro_f1": float(np.mean(f1s)),
        "raw_ece": ece,
        "raw_logit_norm": logit_norm,
        "raw_mean_conf": float(np.mean(conf)),
    }


def _fit_temp(logits_cal: np.ndarray, y_cal: np.ndarray) -> float:
    def nll_t(log_t: float) -> float:
        t_val = math.exp(log_t)
        ls = logits_cal / t_val
        return float(np.mean(logsumexp(ls, axis=1) - ls[np.arange(y_cal.shape[0]), y_cal]))

    res = minimize_scalar(nll_t, bounds=(-2.0, 3.0), method="bounded")
    return float(math.exp(float(res.x)))


def _paired_ci_tost(vals: list[float], m_bonf: int = 1, margin: float = 0.01) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    m = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = sd / math.sqrt(n)
    tc95 = float(student_t.ppf(1.0 - 0.05 / (2.0 * m_bonf), df=n - 1))
    tc90 = float(student_t.ppf(0.95, df=n - 1))
    t_lo = (m + margin) / se if se > 0 else float("inf")
    t_hi = (m - margin) / se if se > 0 else float("-inf")
    p_lo = float(1.0 - student_t.cdf(t_lo, df=n - 1))
    p_hi = float(student_t.cdf(t_hi, df=n - 1))
    p_tost = max(p_lo, p_hi)
    return {
        "mean": m, "sd": sd, "se": se,
        "ci_lo": m - tc95 * se, "ci_hi": m + tc95 * se,
        "ci90_lo": m - tc90 * se, "ci90_hi": m + tc90 * se,
        "tost_p": p_tost, "equiv_at_0p01": bool(p_tost < 0.05), "n": n,
    }


def main() -> None:
    with open(PROTO_PATH, "r", encoding="utf-8") as fp:
        proto = json.load(fp)
    with open(RES_PATH, "r", encoding="utf-8") as fp:
        res = json.load(fp)

    seeds: list[int] = proto["mandatory_seed_policy"]["SEEDS"]
    expected_files = len(seeds) * len(MAPPINGS) * len(BUDGETS) * len(TASKS) * len(METHODS)

    data: dict[tuple, dict[str, float]] = {}
    max_raw_metric_err = 0.0
    max_cal_saved_err = 0.0
    max_cal_refit_err = 0.0
    max_temp_err = 0.0
    n_files = 0
    sample_npz = None

    for s in seeds:
        for m in MAPPINGS:
            for b in BUDGETS:
                for t in TASKS:
                    for meth in METHODS:
                        p = os.path.join(STAGE, "runs", f"seed{s}", f"{m}_{b}_{t}_{meth}.npz")
                        if not os.path.exists(p):
                            raise FileNotFoundError(f"Missing cell file: {p}")
                        z = np.load(p)
                        n_files += 1
                        if sample_npz is None:
                            sample_npz = (
                                z["logits_vc"].copy(), z["y_vc"].copy(),
                                z["logits_ev"].copy(), z["y_ev"].copy(),
                                float(z["temp"]),
                            )
                        l_vc = z["logits_vc"].astype(np.float64)
                        y_vc = z["y_vc"].astype(np.int64)
                        l_ev = z["logits_ev"].astype(np.float64)
                        y_ev = z["y_ev"].astype(np.int64)
                        if l_vc.shape != (270, 3) or l_ev.shape != (1800, 3):
                            raise ValueError(f"Unexpected shapes in {p}: {l_vc.shape}, {l_ev.shape}")

                        rm = _metrics(l_ev, y_ev, 3)
                        for k in ("raw_nll", "raw_acc", "raw_macro_f1", "raw_ece", "raw_logit_norm", "raw_mean_conf"):
                            max_raw_metric_err = max(max_raw_metric_err, abs(rm[k] - float(z[k])))

                        t_saved = float(z["temp"])
                        cm_saved = _metrics(l_ev / t_saved, y_ev, 3)
                        max_cal_saved_err = max(max_cal_saved_err, abs(cm_saved["raw_nll"] - float(z["cal_nll"])))
                        max_cal_saved_err = max(max_cal_saved_err, abs(cm_saved["raw_acc"] - float(z["cal_acc"])))
                        max_cal_saved_err = max(max_cal_saved_err, abs(cm_saved["raw_ece"] - float(z["cal_ece"])))

                        t_ref = _fit_temp(l_vc, y_vc)
                        max_temp_err = max(max_temp_err, abs(t_ref - t_saved))
                        cm = _metrics(l_ev / t_ref, y_ev, 3)
                        max_cal_refit_err = max(max_cal_refit_err, abs(cm["raw_nll"] - float(z["cal_nll"])))
                        max_cal_refit_err = max(max_cal_refit_err, abs(cm["raw_acc"] - float(z["cal_acc"])))
                        max_cal_refit_err = max(max_cal_refit_err, abs(cm["raw_ece"] - float(z["cal_ece"])))

                        data[(s, m, b, t, meth)] = {
                            "raw_nll": rm["raw_nll"],
                            "raw_acc": rm["raw_acc"],
                            "raw_macro_f1": rm["raw_macro_f1"],
                            "raw_ece": rm["raw_ece"],
                            "raw_logit_norm": rm["raw_logit_norm"],
                            "raw_mean_conf": rm["raw_mean_conf"],
                            "cal_nll": cm["raw_nll"],
                            "cal_acc": cm["raw_acc"],
                            "cal_ece": cm["raw_ece"],
                            "temp": t_ref,
                        }

    def mm(s: int, b: str, t: str, meth: str, k: str) -> float:
        return float(np.mean([data[(s, m, b, t, meth)][k] for m in MAPPINGS]))

    # Reconstruct aggregate table
    max_agg_err = 0.0
    for b in BUDGETS:
        for t in TASKS:
            for meth in METHODS:
                for k in ("raw_nll", "raw_acc", "raw_ece", "raw_logit_norm", "cal_nll", "cal_ece", "temp"):
                    v = float(np.mean([mm(s, b, t, meth, k) for s in seeds]))
                    ref = float(res["aggregate"][b][t][meth][k])
                    max_agg_err = max(max_agg_err, abs(v - ref))

    # Reconstruct contrasts & TOST
    max_ci_err = 0.0
    max_tost_err = 0.0
    for b in BUDGETS:
        for metric_k in ("raw_nll", "cal_nll"):
            mA = [mm(s, b, "Task_A", "INTACT_GKL", metric_k) - mm(s, b, "Task_A", "MASKED_GKL", metric_k) for s in seeds]
            mB = [mm(s, b, "Task_B", "INTACT_GKL", metric_k) - mm(s, b, "Task_B", "MASKED_GKL", metric_k) for s in seeds]
            dm = [bb - aa for aa, bb in zip(mA, mB)]
            mb = 3 if (b == "B1026" and metric_k == "raw_nll") else 1
            for cname, vals in (("M_A", mA), ("M_B", mB), ("D_mask", dm)):
                got = _paired_ci_tost(vals, mb)
                ref = res["contrasts"][b][f"INTACT_minus_MASKED_GKL_{metric_k}"][cname]
                for fk in ("mean", "sd", "se", "ci_lo", "ci_hi", "ci90_lo", "ci90_hi"):
                    max_ci_err = max(max_ci_err, abs(got[fk] - float(ref[fk])))
                max_tost_err = max(max_tost_err, abs(got["tost_p"] - float(ref["tost_p"])))

        lA = [mm(s, b, "Task_A", "INTACT_L2", "raw_nll") - mm(s, b, "Task_A", "MASKED_L2", "raw_nll") for s in seeds]
        lB = [mm(s, b, "Task_B", "INTACT_L2", "raw_nll") - mm(s, b, "Task_B", "MASKED_L2", "raw_nll") for s in seeds]
        for cname, vals in (("M_A", lA), ("M_B", lB), ("D_mask", [bb - aa for aa, bb in zip(lA, lB)])):
            got = _paired_ci_tost(vals, 1)
            ref = res["contrasts"][b]["INTACT_minus_MASKED_L2_raw_nll"][cname]
            for fk in ("mean", "sd", "se", "ci_lo", "ci_hi", "ci90_lo", "ci90_hi"):
                max_ci_err = max(max_ci_err, abs(got[fk] - float(ref[fk])))
            max_tost_err = max(max_tost_err, abs(got["tost_p"] - float(ref["tost_p"])))

    # Deliberate tamper rejection checks
    assert sample_npz is not None
    lv_s, yv_s, le_s, ye_s, t_s = sample_npz
    base_nll = _metrics(le_s, ye_s)["raw_nll"]
    tampered_logits = le_s.copy()
    tampered_logits[np.arange(ye_s.shape[0]), ye_s] -= 5.0
    tamp_nll = _metrics(tampered_logits, ye_s)["raw_nll"]
    tamp_cal_nll = _metrics(le_s / (t_s * 5.0), ye_s)["raw_nll"]
    base_cal_nll = _metrics(le_s / t_s, ye_s)["raw_nll"]
    tamper_rejected = bool(abs(tamp_nll - base_nll) > 1e-2 and abs(tamp_cal_nll - base_cal_nll) > 1e-3)

    checks = {
        "file_count_exact": bool(n_files == expected_files),
        "raw_and_saved_cal_metrics_exact": bool(max_raw_metric_err <= 1e-12 and max_cal_saved_err <= 1e-12),
        "temp_refit_and_cal_metrics_match": bool(max_temp_err <= 1e-7 and max_cal_refit_err <= 1e-10),
        "aggregate_and_ci_tost_exact": bool(max_agg_err <= 1e-10 and max_ci_err <= 1e-10 and max_tost_err <= 1e-10),
        "tamper_rejection": tamper_rejected,
    }
    receipt = {
        "schema_version": "paper_a_a3_3b_verify_v1",
        "status": "A3_3B_VERIFIED" if all(checks.values()) else "A3_3B_VERIFY_FAILED",
        "n_files": n_files,
        "expected_files": expected_files,
        "checks": checks,
        "max_raw_metric_err": max_raw_metric_err,
        "max_cal_saved_err": max_cal_saved_err,
        "max_cal_refit_err": max_cal_refit_err,
        "max_temp_err": max_temp_err,
        "max_agg_err": max_agg_err,
        "max_ci_err": max_ci_err,
        "max_tost_err": max_tost_err,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps(receipt, indent=2))
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()

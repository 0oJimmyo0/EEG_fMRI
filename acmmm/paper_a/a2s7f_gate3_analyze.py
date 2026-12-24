"""A2-S7F Gate 3: Scientific mechanism evaluation (H1-H4), LOGO sensitivity, and multiplicity.

Reads cached Gate 1 and Gate 2 outputs only. Never triggers model fitting.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
from scipy.stats import t as tdist

from acmmm.paper_a import a2s7f_common as c


def _stats(vec: np.ndarray, M: int, margin: float = c.PRACTICAL_MARGIN) -> dict[str, Any]:
    d = np.asarray(vec, dtype=np.float64)
    n = int(d.size)
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    ta = float(tdist.ppf(1.0 - c.ALPHA / (2.0 * M), n - 1))
    lo, hi = m - ta * se, m + ta * se
    # Leave-one-generation-seed-out (LOGO) sensitivity
    logo_means = [float(np.mean(np.delete(d, i))) for i in range(n)]
    return {
        "n": n, "M": M, "mean": m, "sd": sd, "se": se,
        "ci95_adj": [lo, hi],
        "logo_min_mean": float(min(logo_means)),
        "logo_max_mean": float(max(logo_means)),
        "stat_pos": bool(lo > 0.0),
        "stat_neg": bool(hi < 0.0),
        "practical_pos_supported": bool(m >= margin and lo > 0.0),
        "ci_lo_gt_margin": bool(lo > margin),
        "practical_neg_supported": bool(m <= -margin and hi < 0.0),
        "per_seed": [float(x) for x in d],
    }


def main() -> None:
    t0 = time.time()
    stage = c.stage()
    g1 = {(B, s): c.read_json(stage / f"gate1_v1/B{B}_seed{s}.json") for B in c.BUDGETS for s in c.COMM_SEEDS}
    g2 = {(B, s): c.read_json(stage / f"gate2_v1/B{B}_seed{s}.json") for B in c.BUDGETS for s in c.COMM_SEEDS}

    def g1_nll(B, mdl):
        return np.array([float(g1[(B, s)]["models"][mdl]["metrics"]["nll"]) for s in c.COMM_SEEDS])

    def g1_auc(B, mdl):
        return np.array([float(g1[(B, s)]["models"][mdl]["metrics"]["auroc"]) for s in c.COMM_SEEDS])

    def g2_nll(B, mdl, cal):
        return np.array([float(g2[(B, s)]["models"][mdl][cal]["nll"]) for s in c.COMM_SEEDS])

    # Explicit hypothesis list (M derived automatically!)
    h_tests: list[tuple[str, str, int, np.ndarray]] = []

    # H1: Low-budget discrimination (AUROC - 0.5) vs proper-score utility (PREV - MEAN_FULL_CVX)
    for B in (256, 512, 1024):
        h_tests.append(("H1_disc_vs_0.5", "MEAN_FULL_CVX", B, g1_auc(B, "MEAN_FULL_CVX") - 0.5))
        h_tests.append(("H1_V_vs_PREV", "MEAN_FULL_CVX", B, g1_nll(B, "PREV") - g1_nll(B, "MEAN_FULL_CVX")))

    # H2: Shrinkage/temperature calibration recovers utility (ORIG - CAL > 0)
    for B in c.BUDGETS:
        for mdl in ("HIST_SUM_CVX", "MEAN_FULL_CVX", "MIF"):
            h_tests.append((f"H2_SHRINK_gain_{mdl}", mdl, B, g2_nll(B, mdl, "ORIG") - g2_nll(B, mdl, "SHRINK")))
            h_tests.append((f"H2_TEMP_gain_{mdl}", mdl, B, g2_nll(B, mdl, "ORIG") - g2_nll(B, mdl, "TEMP")))

    # H3: Delta(B) = NLL(CVX) - NLL(MIF) and 4096->8192 relative improvement against strengthened/calibrated CVX
    for label, c_vec in [
        ("H3_delta_8192_MEAN_CVX_vs_MIF_ORIG", g1_nll(8192, "MEAN_FULL_CVX") - g2_nll(8192, "MIF", "ORIG")),
        ("H3_delta_8192_MEAN_CVX_SHRINK_vs_MIF_SHRINK", g2_nll(8192, "MEAN_FULL_CVX", "SHRINK") - g2_nll(8192, "MIF", "SHRINK")),
        ("H3_d_4096_to_8192_MEAN_CVX_vs_MIF_ORIG",
         (g1_nll(8192, "MEAN_FULL_CVX") - g2_nll(8192, "MIF", "ORIG")) - (g1_nll(4096, "MEAN_FULL_CVX") - g2_nll(4096, "MIF", "ORIG"))),
        ("H3_d_4096_to_8192_MEAN_CVX_SHRINK_vs_MIF_SHRINK",
         (g2_nll(8192, "MEAN_FULL_CVX", "SHRINK") - g2_nll(8192, "MIF", "SHRINK")) - (g2_nll(4096, "MEAN_FULL_CVX", "SHRINK") - g2_nll(4096, "MIF", "SHRINK"))),
    ]:
        h_tests.append((label, "CVX_vs_MIF", 8192, c_vec))

    # H4: Regularization grid/loss truncation (MEAN_SEP_CVX_30 vs HIST_SUM_CVX, EXT_SUM vs HIST_SUM)
    for B in c.BUDGETS:
        h_tests.append(("H4_EXT_SUM_minus_HIST_SUM", "EXT_vs_HIST", B, g1_nll(B, "HIST_SUM_CVX") - g1_nll(B, "EXT_SUM_CVX")))
        h_tests.append(("H4_MEAN_FULL_minus_HIST_SUM", "MEAN_vs_HIST", B, g1_nll(B, "HIST_SUM_CVX") - g1_nll(B, "MEAN_FULL_CVX")))
        h_tests.append(("H4_MEAN_SEP30_minus_MEAN_FULL", "SEP30_vs_FULL", B, g1_nll(B, "MEAN_FULL_CVX") - g1_nll(B, "MEAN_SEP_CVX_30")))

    M_total = len(h_tests)
    results = [
        {"hypothesis": h, "model": mdl, "budget": B, **_stats(vec, M_total)}
        for (h, mdl, B, vec) in h_tests
    ]

    # First observed supported budget (descriptive, joint U & V vs PREV and MEAN_LIN_ADD)
    first_supported = {}
    for label, fn in [
        ("HIST_SUM_CVX_ORIG", lambda B: g1_nll(B, "HIST_SUM_CVX")),
        ("EXT_SUM_CVX_ORIG", lambda B: g1_nll(B, "EXT_SUM_CVX")),
        ("MEAN_FULL_CVX_ORIG", lambda B: g1_nll(B, "MEAN_FULL_CVX")),
        ("MEAN_FULL_CVX_SHRINK", lambda B: g2_nll(B, "MEAN_FULL_CVX", "SHRINK")),
        ("MEAN_SEP_CVX_30_ORIG", lambda B: g1_nll(B, "MEAN_SEP_CVX_30")),
        ("MIF_ORIG", lambda B: g2_nll(B, "MIF", "ORIG")),
        ("MIF_SHRINK", lambda B: g2_nll(B, "MIF", "SHRINK")),
    ]:
        fb = None
        for B in c.BUDGETS:
            v = _stats(g1_nll(B, "PREV") - fn(B), 6)
            u = _stats(g1_nll(B, "MEAN_LIN_ADD") - fn(B), 6)
            if v["ci_lo_gt_margin"] and u["ci_lo_gt_margin"]:
                fb = B
                break
        first_supported[label] = fb

    receipt = {
        "schema_version": "paper_a_a2s7f_gate3_v1",
        "status": "A2S7F_RESULTS_COMPUTED",
        "date": "2026-12-24",
        "M_total_hypotheses": M_total,
        "first_observed_supported_budget_descriptive": first_supported,
        "hypotheses": results,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S7F_SCIENTIFIC_RESULTS_RECEIPT.json", receipt)
    print(json.dumps({
        "status": receipt["status"],
        "M_total": M_total,
        "first_supported": first_supported,
        "H3": [{k: r[k] for k in ("hypothesis", "mean", "ci95_adj", "stat_pos", "stat_neg")} for r in results if r["hypothesis"].startswith("H3_")],
        "elapsed_s": receipt["elapsed_s"],
    }, indent=2))


if __name__ == "__main__":
    main()

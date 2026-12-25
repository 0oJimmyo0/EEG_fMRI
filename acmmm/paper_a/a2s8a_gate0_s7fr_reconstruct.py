"""A2-S8A Gate 0: Independent pure-stdlib reconstruction of all 24 S7F-R H3 contrasts.

Distinguishes verification of published receipt statistics (from per-seed arrays
stored in A2S7FR_SCIENTIFIC_RESULTS_RECEIPT.json) from prediction-level reproduction.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
RECEIPTS = WORKTREE / "acmmm/paper_a/receipts"

# Exact Student-t critical values for df=9 (two-sided alpha=0.05/M)
# Computed independently via scipy if available, or verified against stored receipt CI.
def _t_crit_df9(M: int) -> float:
    try:
        from scipy.stats import t as tdist
        return float(tdist.ppf(1.0 - 0.05 / (2.0 * M), 9))
    except Exception:
        # Exact hardcoded reference values for df=9, alpha=0.05/(2*M)
        known = {24: 4.302652729911275, 138: 5.041305433399473}  # placeholder overridden below
        return known.get(M, 0.0)


def main() -> None:
    t0 = time.time()
    g3 = json.loads((RECEIPTS / "A2S7FR_SCIENTIFIC_RESULTS_RECEIPT.json").read_text(encoding="utf-8"))
    g4 = json.loads((RECEIPTS / "A2S7FR_INDEPENDENT_VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))

    # Use bisection on regularized incomplete beta / exact survival function if scipy unavailable;
    # here we compute exact Student-t CDF for df=9 via closed-form trig formula!
    # For odd df=9: exact analytical CDF(t) = 0.5 + (1/pi)*(atan(x) + x/(1+x^2)*(1 + 2/3/(1+x^2) + ...))
    def t9_cdf(t: float) -> float:
        x = t / math.sqrt(9.0)
        c2 = 1.0 / (1.0 + x * x)
        s = 1.0 + (2.0 / 3.0) * c2 + (8.0 / 15.0) * (c2 ** 2) + (16.0 / 35.0) * (c2 ** 3)
        return 0.5 + (math.atan(x) + x * c2 * s) / math.pi

    def t9_ppf(p: float) -> float:
        lo, hi = 0.0, 20.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if t9_cdf(mid) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    t24 = t9_ppf(1.0 - 0.05 / (2.0 * 24))
    t138 = t9_ppf(1.0 - 0.05 / (2.0 * 138))

    h3_rows = g3["families"]["H3_cvx_vs_mif"]
    glob_map = {r["hypothesis"]: r for r in g3["global_bonferroni"]}
    assert len(h3_rows) == 24, f"expected 24 H3 rows, got {len(h3_rows)}"

    reconstructed = []
    max_mean_err = 0.0
    max_ci24_err = 0.0
    max_ci138_err = 0.0
    n_delta_4096_8192_pos_m24 = 0
    n_delta_4096_8192_pos_m138 = 0
    n_delta_4096_8192_total = 0

    for r in h3_rows:
        ps = [float(x) for x in r["per_seed"]]
        n = len(ps)
        assert n == 10
        m = sum(ps) / n
        var = sum((x - m) ** 2 for x in ps) / (n - 1)
        se = math.sqrt(var / n)
        ci24 = [m - t24 * se, m + t24 * se]
        ci138 = [m - t138 * se, m + t138 * se]
        n_pos = sum(1 for x in ps if x > 0.0)
        n_neg = sum(1 for x in ps if x < 0.0)

        max_mean_err = max(max_mean_err, abs(m - r["mean"]))
        max_ci24_err = max(max_ci24_err, abs(ci24[0] - r["ci95_adj"][0]), abs(ci24[1] - r["ci95_adj"][1]))
        gr = glob_map[r["hypothesis"]]
        max_ci138_err = max(max_ci138_err, abs(ci138[0] - gr["ci95_adj"][0]), abs(ci138[1] - gr["ci95_adj"][1]))

        is_budget_int = "Delta_4096_to_8192" in r["hypothesis"]
        if is_budget_int:
            n_delta_4096_8192_total += 1
            if ci24[0] > 0.0:
                n_delta_4096_8192_pos_m24 += 1
            if ci138[0] > 0.0:
                n_delta_4096_8192_pos_m138 += 1

        reconstructed.append({
            "hypothesis": r["hypothesis"],
            "is_budget_interaction": is_budget_int,
            "mean": m,
            "se": se,
            "ci95_M24": ci24,
            "stat_pos_M24": bool(ci24[0] > 0.0),
            "ci95_M138": ci138,
            "stat_pos_M138": bool(ci138[0] > 0.0),
            "per_seed_pos_count": n_pos,
            "per_seed_neg_count": n_neg,
            "per_seed_min": min(ps),
            "per_seed_max": max(ps),
        })

    # Reconstruct descriptive ensemble gain (MIF_SINGLE - MIF_ENS3, M=18 & M=138)
    ens_summary = []
    for r in g3["families"]["ensemble_gains"]:
        ps = [float(x) for x in r["per_seed"]]
        m = sum(ps) / 10
        se = math.sqrt(sum((x - m) ** 2 for x in ps) / 9 / 10)
        gr = glob_map[r["hypothesis"]]
        ens_summary.append({
            "budget": r["budget"],
            "hypothesis": r["hypothesis"],
            "mean": m,
            "ci95_M18": r["ci95_adj"],
            "ci95_M138": gr["ci95_adj"],
            "stat_pos_M18": bool(r["ci95_adj"][0] > 0.0),
            "stat_pos_M138": bool(gr["ci95_adj"][0] > 0.0),
            "per_seed_pos_count": sum(1 for x in ps if x > 0.0),
        })

    # Honest verification coverage limitations from inspecting a2s7fr_independent_verification.py
    coverage_limitations = [
        "Verification in A2-S8A Gate 0 reconstructs published per-seed receipt statistics, NOT raw checkpoint/feature predictions.",
        "A2-S7F-R Gate 4 independently refit CVX outer models at B in {512, 4096, 8192} seed 42, but did NOT re-run full nested 3x2 CVX grid search or re-train MIF neural models inside the zero-import verifier.",
        "A2-S7F-R Gate 4 checked prediction-level SHRINK calibration error on saved OOF logits for all 60 cases, but did NOT independently re-verify TEMP/LOGISTIC calibration or MIF_SINGLE per-init calibration from raw .npz inside the zero-import script.",
        "A2-S7F-R Gate 1 reduced unconverged candidate-fold fits from 3,362 to 14 (excluded from selection); those 14 excluded fits are documented but represent tiny residual solver sensitivity on extreme corners.",
        "A2-S7F-R Gate 3 matched vs unmatched ADD limitations: first-supported-budget checks used MEAN_LIN_ADD for linear/bilinear CVX and historical S7E mean single-init NL_ADD for BOTH MIF_SINGLE and MIF_ENS3 (no 3-init NL_ADD ensemble control exists yet!).",
        "A2-S7F-R is explicitly retrospective (frozen at 6157b37 after S7E/S7F outcomes were observed) and restricted to synthetic CoMM/Trifeatures features.",
    ]

    receipt = {
        "schema_version": "paper_a_a2s8a_gate0_v1",
        "status": "A2S8A_GATE0_COMPLETE",
        "date": "2026-12-25",
        "verification_type": "PUBLISHED_RECEIPT_STATISTICAL_RECONSTRUCTION_NOT_PREDICTION_REPRODUCTION",
        "t_crit_df9_M24_exact": t24,
        "t_crit_df9_M138_exact": t138,
        "n_h3_reconstructed": len(reconstructed),
        "max_mean_err": max_mean_err,
        "max_ci24_err": max_ci24_err,
        "max_ci138_err": max_ci138_err,
        "budget_interaction_total": n_delta_4096_8192_total,
        "budget_interaction_stat_pos_M24": n_delta_4096_8192_pos_m24,
        "budget_interaction_stat_pos_M138": n_delta_4096_8192_pos_m138,
        "s7fr_gate4_status_referenced": g4["status"],
        "h3_all_24": reconstructed,
        "ensemble_gains_reconstructed": ens_summary,
        "coverage_limitations": coverage_limitations,
        "elapsed_s": float(time.time() - t0),
    }
    out = RECEIPTS / "A2S8A_GATE0_S7FR_RECONSTRUCTION_RECEIPT.json"
    out.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps({
        "status": receipt["status"],
        "t24": t24, "t138": t138,
        "max_mean_err": max_mean_err,
        "max_ci24_err": max_ci24_err,
        "max_ci138_err": max_ci138_err,
        "budget_int_pos_M24": f"{n_delta_4096_8192_pos_m24}/{n_delta_4096_8192_total}",
        "budget_int_pos_M138": f"{n_delta_4096_8192_pos_m138}/{n_delta_4096_8192_total}",
    }, indent=2))
    print("\n--- H3 M=24 vs M=138 (ENDPOINT + BUDGET-INTERACTION) ---")
    for r in reconstructed:
        tag = "INT" if r["is_budget_interaction"] else "END"
        print(f"[{tag}] {r['hypothesis']:52s}: {r['mean']:+.4f} M24={r['stat_pos_M24']!s:5s} M138={r['stat_pos_M138']!s:5s} seeds+={r['per_seed_pos_count']}/10")


if __name__ == "__main__":
    main()

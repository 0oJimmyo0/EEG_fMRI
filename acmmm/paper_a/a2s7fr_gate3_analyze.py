"""A2-S7F-R Gate 3: Corrected scientific inference, estimand separation, and sensitivity.

Reads cached Gate 1 & Gate 2 outputs (and historical S7E NL_ADD baseline) only.
Never triggers model training or fitting.

Explicitly separates:
  - Expected single-initialization performance (MIF_SINGLE)
  - Deployed 3-initialization ensemble performance (MIF_ENS3)
  - Ensemble gain (MIF_SINGLE - MIF_ENS3)
  - Regularization-search effects (EXT_SUM/MEAN_FULL/MEAN_SEP_TIED_SUPERSET vs HIST_SUM)
  - Calibration effects (ORIG - TEMP, ORIG - SHRINK, ORIG - LOGISTIC)
  - Supervision-dependent architecture effects delta(B) = NLL(CVX) - NLL(MIF)
    and Delta(4096 -> 8192) = delta(8192) - delta(4096) for BOTH EXT_SUM_CVX and MEAN_FULL_CVX
    vs BOTH MIF_SINGLE and MIF_ENS3 under ORIG, TEMP, SHRINK.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
from scipy.stats import t as tdist

from acmmm.paper_a import a2s7fr_common as c


def _stats(vec: np.ndarray, M: int, margin: float = c.PRACTICAL_MARGIN) -> dict[str, Any]:
    d = np.asarray(vec, dtype=np.float64)
    n = int(d.size)
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    ta = float(tdist.ppf(1.0 - c.ALPHA / (2.0 * M), n - 1))
    lo, hi = m - ta * se, m + ta * se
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
    g2_cvx = {(B, s): c.read_json(stage / f"gate2_cvx_v1/B{B}_seed{s}.json") for B in c.BUDGETS for s in c.COMM_SEEDS}
    g2_mif = {(B, s): c.read_json(stage / f"gate2_mif_v1/B{B}_seed{s}.json") for B in c.BUDGETS for s in c.COMM_SEEDS}
    s7e_runs = {(B, s): c.read_json(c.HIST_A2S7E_STAGE / f"runs_v1/B{B}/seed{s}.json") for B in c.BUDGETS for s in c.COMM_SEEDS}

    def g1_nll(B: int, mdl: str) -> np.ndarray:
        return np.array([float(g1[(B, s)]["models"][mdl]["metrics"]["nll"]) for s in c.COMM_SEEDS])

    def g1_auc(B: int, mdl: str) -> np.ndarray:
        return np.array([float(g1[(B, s)]["models"][mdl]["metrics"]["auroc"]) for s in c.COMM_SEEDS])

    def g2_nll(B: int, mdl: str, cal: str) -> np.ndarray:
        src = g2_mif if mdl.startswith("MIF_") else g2_cvx
        return np.array([float(src[(B, s)]["models"][mdl][cal]["nll"]) for s in c.COMM_SEEDS])

    def s7e_nl_add_nll(B: int) -> np.ndarray:
        return np.array([float(np.mean([r["metrics"]["nll"] for r in s7e_runs[(B, s)]["models"]["NL_ADD"]["inits"]])) for s in c.COMM_SEEDS])

    # Explicit enumerated retrospective hypothesis families (M derived automatically per family!)
    fam_h1: list[tuple[str, str, int, np.ndarray]] = []
    for B in (256, 512, 1024):
        for mdl in ("EXT_SUM_CVX", "MEAN_FULL_CVX"):
            fam_h1.append((f"H1_disc_vs_0.5_{mdl}", mdl, B, g1_auc(B, mdl) - 0.5))
            fam_h1.append((f"H1_V_vs_PREV_{mdl}", mdl, B, g1_nll(B, "PREV") - g1_nll(B, mdl)))

    fam_h2: list[tuple[str, str, int, np.ndarray]] = []
    for B in c.BUDGETS:
        for mdl in ("HIST_SUM_CVX", "EXT_SUM_CVX", "MEAN_FULL_CVX", "MIF_SINGLE", "MIF_ENS3"):
            for cal in ("TEMP", "SHRINK"):
                fam_h2.append((f"H2_{cal}_gain_{mdl}", mdl, B, g2_nll(B, mdl, "ORIG") - g2_nll(B, mdl, cal)))

    fam_ens: list[tuple[str, str, int, np.ndarray]] = []
    for B in c.BUDGETS:
        for cal in ("ORIG", "TEMP", "SHRINK"):
            fam_ens.append((f"ENS_GAIN_SINGLE_minus_ENS3_{cal}", f"MIF_{cal}", B, g2_nll(B, "MIF_SINGLE", cal) - g2_nll(B, "MIF_ENS3", cal)))

    fam_h3: list[tuple[str, str, int, np.ndarray]] = []
    for cvx in ("EXT_SUM_CVX", "MEAN_FULL_CVX"):
        for mif in ("MIF_SINGLE", "MIF_ENS3"):
            for cal in ("ORIG", "TEMP", "SHRINK"):
                d8 = g2_nll(8192, cvx, cal) - g2_nll(8192, mif, cal)
                d4 = g2_nll(4096, cvx, cal) - g2_nll(4096, mif, cal)
                fam_h3.append((f"H3_delta_8192_{cvx}_vs_{mif}_{cal}", f"{cvx}_vs_{mif}", 8192, d8))
                fam_h3.append((f"H3_Delta_4096_to_8192_{cvx}_vs_{mif}_{cal}", f"{cvx}_vs_{mif}", 8192, d8 - d4))

    fam_h4: list[tuple[str, str, int, np.ndarray]] = []
    for B in c.BUDGETS:
        fam_h4.append(("H4_EXT_SUM_minus_HIST_SUM", "EXT_vs_HIST", B, g1_nll(B, "HIST_SUM_CVX") - g1_nll(B, "EXT_SUM_CVX")))
        fam_h4.append(("H4_MEAN_FULL_minus_HIST_SUM", "MEAN_vs_HIST", B, g1_nll(B, "HIST_SUM_CVX") - g1_nll(B, "MEAN_FULL_CVX")))
        fam_h4.append(("H4_MEAN_SEP_SUPERSET_minus_MEAN_FULL", "SUPERSET_vs_FULL", B, g1_nll(B, "MEAN_FULL_CVX") - g1_nll(B, "MEAN_SEP_TIED_SUPERSET")))
        fam_h4.append(("H4_MEAN_SEP30_minus_MEAN_FULL", "SEP30_vs_FULL", B, g1_nll(B, "MEAN_FULL_CVX") - g1_nll(B, "MEAN_SEP_CVX_30")))

    def eval_family(items: list[tuple[str, str, int, np.ndarray]], fam_name: str) -> list[dict[str, Any]]:
        M_f = len(items)
        return [{"family": fam_name, "hypothesis": h, "model": m, "budget": B, **_stats(v, M_f)} for (h, m, B, v) in items]

    all_items = fam_h1 + fam_h2 + fam_ens + fam_h3 + fam_h4
    M_global = len(all_items)
    families_out = {
        "H1_low_budget_sep": eval_family(fam_h1, "H1"),
        "H2_calibration_gains": eval_family(fam_h2, "H2"),
        "ensemble_gains": eval_family(fam_ens, "ENS"),
        "H3_cvx_vs_mif": eval_family(fam_h3, "H3"),
        "H4_regularization_grid": eval_family(fam_h4, "H4"),
    }
    global_bonferroni = [
        {"hypothesis": h, "model": m, "budget": B, **_stats(v, M_global)} for (h, m, B, v) in all_items
    ]

    # First observed supported budget (descriptive, joint U_lo & V_lo > 0.005, matched ADD control!)
    first_supported = {}
    fs_specs = [
        ("HIST_SUM_CVX_ORIG", lambda B: g2_nll(B, "HIST_SUM_CVX", "ORIG"), lambda B: g1_nll(B, "MEAN_LIN_ADD")),
        ("EXT_SUM_CVX_ORIG", lambda B: g2_nll(B, "EXT_SUM_CVX", "ORIG"), lambda B: g1_nll(B, "MEAN_LIN_ADD")),
        ("EXT_SUM_CVX_SHRINK", lambda B: g2_nll(B, "EXT_SUM_CVX", "SHRINK"), lambda B: g1_nll(B, "MEAN_LIN_ADD")),
        ("MEAN_FULL_CVX_ORIG", lambda B: g2_nll(B, "MEAN_FULL_CVX", "ORIG"), lambda B: g1_nll(B, "MEAN_LIN_ADD")),
        ("MEAN_FULL_CVX_SHRINK", lambda B: g2_nll(B, "MEAN_FULL_CVX", "SHRINK"), lambda B: g1_nll(B, "MEAN_LIN_ADD")),
        ("MEAN_SEP_TIED_SUPERSET_ORIG", lambda B: g1_nll(B, "MEAN_SEP_TIED_SUPERSET"), lambda B: g1_nll(B, "MEAN_LIN_ADD")),
        ("MIF_SINGLE_ORIG_vs_NL_ADD", lambda B: g2_nll(B, "MIF_SINGLE", "ORIG"), s7e_nl_add_nll),
        ("MIF_SINGLE_TEMP_vs_NL_ADD", lambda B: g2_nll(B, "MIF_SINGLE", "TEMP"), s7e_nl_add_nll),
        ("MIF_SINGLE_SHRINK_vs_NL_ADD", lambda B: g2_nll(B, "MIF_SINGLE", "SHRINK"), s7e_nl_add_nll),
        ("MIF_ENS3_ORIG_vs_NL_ADD", lambda B: g2_nll(B, "MIF_ENS3", "ORIG"), s7e_nl_add_nll),
        ("MIF_ENS3_TEMP_vs_NL_ADD", lambda B: g2_nll(B, "MIF_ENS3", "TEMP"), s7e_nl_add_nll),
        ("MIF_ENS3_SHRINK_vs_NL_ADD", lambda B: g2_nll(B, "MIF_ENS3", "SHRINK"), s7e_nl_add_nll),
    ]
    for label, fn, add_fn in fs_specs:
        fb_m6 = None
        fb_m72 = None
        for B in c.BUDGETS:
            v6 = _stats(g1_nll(B, "PREV") - fn(B), 6)
            u6 = _stats(add_fn(B) - fn(B), 6)
            if fb_m6 is None and v6["ci_lo_gt_margin"] and u6["ci_lo_gt_margin"]:
                fb_m6 = B
            v72 = _stats(g1_nll(B, "PREV") - fn(B), 72)
            u72 = _stats(add_fn(B) - fn(B), 72)
            if fb_m72 is None and v72["ci_lo_gt_margin"] and u72["ci_lo_gt_margin"]:
                fb_m72 = B
        first_supported[label] = {"M6_per_model": fb_m6, "M72_joint_family": fb_m72}

    receipt = {
        "schema_version": "paper_a_a2s7fr_gate3_v1",
        "status": "A2S7FR_RESULTS_COMPUTED",
        "date": "2026-12-24",
        "registration_status": "RETROSPECTIVE_CORRECTIVE_ANALYSIS",
        "M_global": M_global,
        "family_sizes": {k: len(v) for k, v in families_out.items()},
        "first_observed_supported_budget_descriptive": first_supported,
        "families": families_out,
        "global_bonferroni": global_bonferroni,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S7FR_SCIENTIFIC_RESULTS_RECEIPT.json", receipt)
    print(json.dumps({
        "status": receipt["status"],
        "M_global": M_global,
        "family_sizes": receipt["family_sizes"],
        "first_supported": first_supported,
        "H3_summary": [
            {k: r[k] for k in ("hypothesis", "mean", "ci95_adj", "stat_pos", "stat_neg")}
            for r in families_out["H3_cvx_vs_mif"]
        ],
        "elapsed_s": receipt["elapsed_s"],
    }, indent=2))


if __name__ == "__main__":
    main()

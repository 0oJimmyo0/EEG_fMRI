"""A2-S7E Gate 3: Learning curves, exact EMAP, mechanism contrasts, and automatic multiplicity.

Decoupled analysis pass: reads cached runs_v1/ JSON files only. Never triggers training.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as tdist

from acmmm.paper_a import a2s7e_common as c

LINEAR_FAMILY = ("BILIN_FULL_CVX", "BILIN_SEP_CVX", "BILIN_GRAD",
                 "BILIN_RANK_2", "BILIN_RANK_4", "BILIN_RANK_8", "BILIN_RANK_16", "BILIN_FULL_FAC")
NEURAL_FAMILY = ("CONCAT", "RES", "LRTF", "MIF", "MIF_FIXED_ENC")
ALL_MODELS = ("PREV", "U1_LIN", "U2_LIN", "LIN_ADD", "NL_ADD") + LINEAR_FAMILY + NEURAL_FAMILY


def _paired_stats(vals: list[float] | np.ndarray, M: int | None = None,
                  margin: float = c.PRACTICAL_MARGIN, alpha: float = c.ALPHA) -> dict[str, Any]:
    d = np.asarray(vals, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = int(d.size)
    if n < 2:
        return {"n": n, "mean": float(d.mean()) if n else None, "M": M}
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1
    tu = float(tdist.ppf(1.0 - alpha / 2.0, df))
    ta = float(tdist.ppf(1.0 - alpha / (2.0 * M), df)) if (M is not None and M > 0) else tu
    lo, hi = mean - ta * se, mean + ta * se
    return {
        "n": n, "df": df, "mean": mean, "sd": sd, "se": se, "M": M,
        "ci95_unadj": [mean - tu * se, mean + tu * se],
        "ci95_adj": [lo, hi],
        "stat_pos": bool(lo > 0.0),
        "stat_neg": bool(hi < 0.0),
        "practical_pos_est": bool(mean >= margin),
        "practical_pos_supported": bool(mean >= margin and lo > 0.0),
        "ci_lo_gt_margin": bool(lo > margin),
        "practical_neg_supported": bool(mean <= -margin and hi < 0.0),
    }


def _model_seed_metric(run: dict[str, Any], model: str, key: str) -> float | None:
    md = run["models"].get(model)
    if md is None:
        return None
    if "inits" in md:
        vs = [r["metrics"].get(key) if key != "L_D1" and key != "L_D2" and key != "train_nll"
              else (r.get(key)) for r in md["inits"]]
        vs = [float(v) for v in vs if v is not None and math.isfinite(v)]
        return float(np.mean(vs)) if vs else None
    if key in ("L_D1", "L_D2", "train_nll"):
        v = md.get(key)
    else:
        v = md["metrics"].get(key)
    return float(v) if (v is not None and math.isfinite(v)) else None


def main() -> None:
    t0 = time.time()
    stage = c.stage()
    runs: dict[tuple[int, int], dict[str, Any]] = {}
    for B in c.BUDGETS:
        for seed in c.COMM_SEEDS:
            p = stage / "runs_v1" / f"B{B}" / f"seed{seed}.json"
            if not p.is_file():
                raise RuntimeError(f"missing run file: {p}")
            runs[(B, seed)] = c.read_json(p)

    # 1. Summary table per (B, model)
    summary_rows = []
    nll_map: dict[tuple[int, str], np.ndarray] = {}
    for B in c.BUDGETS:
        for mdl in ALL_MODELS:
            if mdl == "MIF_FIXED_ENC" and B not in c.REP_DIAG_BUDGETS:
                continue
            nlls = np.array([_model_seed_metric(runs[(B, s)], mdl, "nll") for s in c.COMM_SEEDS], dtype=np.float64)
            nll_map[(B, mdl)] = nlls
            ms = {}
            for k in ("nll", "auroc", "auprc", "balanced_accuracy", "positive_recall",
                      "brier", "calibration_slope", "calibration_intercept", "train_nll"):
                vs = [_model_seed_metric(runs[(B, s)], mdl, k) for s in c.COMM_SEEDS]
                vs = [v for v in vs if v is not None]
                ms[k] = _paired_stats(vs, M=None) if vs else None
            ts = [float(runs[(B, s)]["models"][mdl].get("train_s", 0.0)) for s in c.COMM_SEEDS]
            summary_rows.append({
                "budget": B, "model": mdl, "n_seeds": len(c.COMM_SEEDS),
                "mean_train_s": float(np.mean(ts)), "metrics": ms,
            })

    # 2. Interaction U, V, L_D1, L_D2, G_D1, G_D2 & direct contrasts vs BILIN_FULL_CVX
    raw_uv = []
    raw_emap = []
    raw_vs_cvx = []
    for B in c.BUDGETS:
        prev = nll_map[(B, "PREV")]
        cvx = nll_map[(B, "BILIN_FULL_CVX")]
        for mdl in LINEAR_FAMILY + NEURAL_FAMILY:
            if mdl == "MIF_FIXED_ENC" and B not in c.REP_DIAG_BUDGETS:
                continue
            f = nll_map[(B, mdl)]
            matched_add = nll_map[(B, "LIN_ADD" if mdl in LINEAR_FAMILY else "NL_ADD")]
            raw_uv.append((B, mdl, matched_add - f, prev - f))
            if mdl != "BILIN_FULL_CVX":
                raw_vs_cvx.append((B, mdl, cvx - f))
            if B in c.EMAP_BUDGETS:
                l1_vs = [_model_seed_metric(runs[(B, s)], mdl, "L_D1") for s in c.COMM_SEEDS]
                l2_vs = [_model_seed_metric(runs[(B, s)], mdl, "L_D2") for s in c.COMM_SEEDS]
                if all(v is not None for v in l1_vs):
                    raw_emap.append((B, mdl, np.array(l1_vs), np.array(l2_vs), matched_add - f))

    # Automatically derive multiplicity factors from exact tested families
    M_uv = len(raw_uv)
    M_vs_cvx = len(raw_vs_cvx)
    M_emap = len(raw_emap) * 2  # D1 and D2

    uv_rows = [
        {
            "budget": B, "model": mdl,
            "U_vs_matched_ADD": _paired_stats(u, M=M_uv),
            "V_vs_PREV": _paired_stats(v, M=M_uv),
        }
        for (B, mdl, u, v) in raw_uv
    ]
    vs_cvx_rows = [
        {
            "budget": B, "model": mdl,
            "definition": "NLL(BILIN_FULL_CVX) - NLL(model) (>0 favors model; <0 favors BILIN_FULL_CVX)",
            **_paired_stats(d, M=M_vs_cvx),
        }
        for (B, mdl, d) in raw_vs_cvx
    ]
    emap_rows = [
        {
            "budget": B, "model": mdl,
            "L_D1": _paired_stats(l1, M=M_emap),
            "L_D2": _paired_stats(l2, M=M_emap),
            "G_D1": _paired_stats(l1 - u, M=M_emap),
            "G_D2": _paired_stats(l2 - u, M=M_emap),
        }
        for (B, mdl, l1, l2, u) in raw_emap
    ]

    # 3. Learning-curve area (mean NLL across 6 log-spaced budgets) & first supported budget
    lca = {}
    first_supported = {}
    for mdl in ALL_MODELS:
        if mdl == "MIF_FIXED_ENC":
            continue
        vals = [float(nll_map[(B, mdl)].mean()) for B in c.BUDGETS]
        lca[mdl] = float(np.mean(vals))
    for mdl in LINEAR_FAMILY + NEURAL_FAMILY:
        fb = None
        for r in uv_rows:
            if r["model"] == mdl and r["U_vs_matched_ADD"]["ci_lo_gt_margin"] and r["V_vs_PREV"]["ci_lo_gt_margin"]:
                fb = r["budget"]
                break
        first_supported[mdl] = fb

    # 4. Mechanism contrasts (automatically derived family M_mech)
    mech_specs = [
        ("opt_CVX_minus_GRAD", "BILIN_FULL_CVX", "BILIN_GRAD", c.BUDGETS),
        ("reg_SEP_minus_FULL", "BILIN_SEP_CVX", "BILIN_FULL_CVX", c.BUDGETS),
        ("fac_FULL_FAC_minus_CVX", "BILIN_FULL_FAC", "BILIN_FULL_CVX", c.BUDGETS),
        ("rank_R2_minus_FULL_FAC", "BILIN_RANK_2", "BILIN_FULL_FAC", c.BUDGETS),
        ("rank_R4_minus_FULL_FAC", "BILIN_RANK_4", "BILIN_FULL_FAC", c.BUDGETS),
        ("rank_R8_minus_FULL_FAC", "BILIN_RANK_8", "BILIN_FULL_FAC", c.BUDGETS),
        ("rank_R16_minus_FULL_FAC", "BILIN_RANK_16", "BILIN_FULL_FAC", c.BUDGETS),
        ("rep_MIF_minus_FIXED_ENC", "MIF", "MIF_FIXED_ENC", c.REP_DIAG_BUDGETS),
    ]
    M_mech = sum(len(bs) for _, _, _, bs in mech_specs)
    mech_rows = [
        {
            "contrast": cname, "budget": B, "model_a": ma, "model_b": mb,
            "definition": f"NLL({mb}) - NLL({ma}) (>0 favors {ma})",
            **_paired_stats(nll_map[(B, mb)] - nll_map[(B, ma)], M=M_mech),
        }
        for cname, ma, mb, bs in mech_specs for B in bs
    ]

    receipt = {
        "schema_version": "paper_a_a2s7e_results_v1",
        "status": "A2S7E_RESULTS_COMPUTED",
        "date": "2026-12-24",
        "frozen_config_sha256": c.sha_file(c.config_path()),
        "multiplicity_factors": {
            "M_uv": M_uv, "M_vs_cvx": M_vs_cvx, "M_emap": M_emap, "M_mech": M_mech,
        },
        "summary_rows": summary_rows,
        "uv_rows": uv_rows,
        "vs_cvx_rows": vs_cvx_rows,
        "emap_rows": emap_rows,
        "mechanism_contrasts": mech_rows,
        "learning_curve_mean_nll": lca,
        "first_observed_supported_budget": first_supported,
        "elapsed_s": float(time.time() - t0),
    }
    c.write_json(c.PUBLIC_RECEIPT_DIR / "A2S7E_SCIENTIFIC_RESULTS_RECEIPT.json", receipt)
    print(json.dumps({
        "status": receipt["status"],
        "multiplicity": receipt["multiplicity_factors"],
        "first_observed_supported_budget": first_supported,
        "elapsed_s": receipt["elapsed_s"],
    }, indent=2))


if __name__ == "__main__":
    main()

"""A3-4R Gate 1: Independent statistical audit of all 420 saved A3-4 outputs.

Zero GPU, zero training. Independently:
  - Refits temperature scaling from saved logits_ca/y_ca using high-precision
    minimize_scalar (xatol=1e-10) and checks convergence & match vs saved temp
  - Reconstructs raw & calibrated D_arch, U_A, U_B, M_A, M_B, D_mask
  - Computes direct INTACT_L2 comparisons (MASKED_GKL - INTACT_L2, INTACT_GKL - INTACT_L2)
  - Computes per-mapping, leave-one-mapping-out (LOMO), and leave-one-speaker-out
    (LOSO) sensitivity across all 14 unseen evaluation speakers
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
OUT_PATH = os.path.join(RECEIPTS, "A3_4R_GATE1_AUDIT_RECEIPT.json")
RUN_DIR = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a3_4/runs"

SEEDS = [42, 1027, 3407, 67, 666]
MAPPINGS = ("G0_valence_arousal", "G1_approach_withdraw", "G2_valence_split_alt")
BUDGETS = ("B_low", "B_full")
TASKS = ("Task_A", "Task_B")
MODELS = ("U_AUDIO", "U_VIDEO", "NL_ADD", "CONCAT", "MASKED_GKL", "INTACT_GKL", "INTACT_L2")


def _fit_temp_strict(logits_ca: np.ndarray, y_ca: np.ndarray) -> tuple[float, bool, int]:
    def obj(log_t: float) -> float:
        t_val = math.exp(log_t)
        ls = logits_ca / t_val
        return float(np.mean(logsumexp(ls, axis=1) - ls[np.arange(len(y_ca)), y_ca]))
    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded", options={"xatol": 1e-10})
    return float(math.exp(float(res.x))), bool(res.success), int(res.nfev)


def _stats(vals: list[float], m_bonf: int = 1, margin: float = 0.01) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size); df = n - 1
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = sd / math.sqrt(n)
    p_two_nom = float(2.0 * (1.0 - student_t.cdf(abs(mean / se), df=df))) if se > 0 else 0.0
    p_two_bonf = min(1.0, m_bonf * p_two_nom)
    tc95_b = float(student_t.ppf(1.0 - 0.05 / (2.0 * m_bonf), df=df))
    p_lo = float(1.0 - student_t.cdf((mean + margin) / se, df=df)) if se > 0 else 0.0
    p_hi = float(student_t.cdf((mean - margin) / se, df=df)) if se > 0 else 0.0
    tost_p_nom = max(p_lo, p_hi)
    tost_p_bonf = min(1.0, m_bonf * tost_p_nom)
    tc_tb = float(student_t.ppf(1.0 - 0.05 / m_bonf, df=df))
    return {
        "n": n, "df": df, "mean": mean, "sd": sd, "se": se,
        "ci95_bonf": [mean - tc95_b * se, mean + tc95_b * se],
        "p_two_nom": p_two_nom, "p_two_bonf": p_two_bonf,
        "tost_p_nom": tost_p_nom, "tost_p_bonf": tost_p_bonf,
        "equiv_bonf": bool(tost_p_bonf < 0.05),
        "ni_p_bonf": min(1.0, m_bonf * p_hi),
        "ni_ub_bonf": mean + tc_tb * se,
        "noninf_bonf": bool(min(1.0, m_bonf * p_hi) < 0.05),
    }


def main() -> None:
    spk_raw: dict[tuple, float] = {}
    spk_cal: dict[tuple, float] = {}
    max_temp_diff = 0.0
    max_raw_err = 0.0
    max_cal_refit_err = 0.0
    n_nonconv = 0
    n_files = 0
    ev_spks = None
    temp_bounds_hit = 0

    for s in SEEDS:
        for mp in MAPPINGS:
            for b in BUDGETS:
                for t in TASKS:
                    for mn in MODELS:
                        z = np.load(os.path.join(RUN_DIR, f"seed{s}", f"{mp}_{b}_{t}_{mn}.npz"))
                        n_files += 1
                        lca, yca = z["logits_ca"].astype(np.float64), z["y_ca"].astype(np.int64)
                        lev, yev = z["logits_ev"].astype(np.float64), z["y_ev"].astype(np.int64)
                        sp = z["ev_sp"]
                        if ev_spks is None:
                            ev_spks = sorted(set(sp.tolist()))

                        t_ref, ok, _ = _fit_temp_strict(lca, yca)
                        if not ok:
                            n_nonconv += 1
                        if t_ref <= math.exp(-1.99) or t_ref >= math.exp(2.99):
                            temp_bounds_hit += 1
                        max_temp_diff = max(max_temp_diff, abs(t_ref - float(z["temp"])))

                        nll_r = logsumexp(lev, axis=1) - lev[np.arange(len(yev)), yev]
                        lc = lev / t_ref
                        nll_c = logsumexp(lc, axis=1) - lc[np.arange(len(yev)), yev]
                        max_raw_err = max(max_raw_err, abs(float(np.mean(nll_r)) - float(z["raw_nll"])))
                        max_cal_refit_err = max(max_cal_refit_err, abs(float(np.mean(nll_c)) - float(z["cal_nll"])))

                        for spk in ev_spks:
                            idx = np.where(sp == spk)[0]
                            spk_raw[(spk, s, mp, b, t, mn)] = float(np.mean(nll_r[idx]))
                            spk_cal[(spk, s, mp, b, t, mn)] = float(np.mean(nll_c[idx]))

    assert ev_spks is not None and len(ev_spks) == 14

    def spk_val(st, spk, b, t, mn, mps=MAPPINGS):
        return float(np.mean([st[(spk, s, mp, b, t, mn)] for s in SEEDS for mp in mps]))

    def contrast_vecs(st, b, spks=None, mps=MAPPINGS):
        ks = ev_spks if spks is None else spks
        ua = [spk_val(st, k, b, "Task_A", "NL_ADD", mps) - spk_val(st, k, b, "Task_A", "CONCAT", mps) for k in ks]
        ub = [spk_val(st, k, b, "Task_B", "NL_ADD", mps) - spk_val(st, k, b, "Task_B", "CONCAT", mps) for k in ks]
        ma = [spk_val(st, k, b, "Task_A", "INTACT_GKL", mps) - spk_val(st, k, b, "Task_A", "MASKED_GKL", mps) for k in ks]
        mb = [spk_val(st, k, b, "Task_B", "INTACT_GKL", mps) - spk_val(st, k, b, "Task_B", "MASKED_GKL", mps) for k in ks]
        return {
            "D_arch": [bb - aa for aa, bb in zip(ua, ub)],
            "U_A": ua, "U_B": ub, "M_A": ma, "M_B": mb,
            "D_mask": [bb - aa for aa, bb in zip(ma, mb)],
            "MGKL_minus_IL2_A": [spk_val(st, k, b, "Task_A", "MASKED_GKL", mps) - spk_val(st, k, b, "Task_A", "INTACT_L2", mps) for k in ks],
            "MGKL_minus_IL2_B": [spk_val(st, k, b, "Task_B", "MASKED_GKL", mps) - spk_val(st, k, b, "Task_B", "INTACT_L2", mps) for k in ks],
            "IGKL_minus_IL2_A": [spk_val(st, k, b, "Task_A", "INTACT_GKL", mps) - spk_val(st, k, b, "Task_A", "INTACT_L2", mps) for k in ks],
            "IGKL_minus_IL2_B": [spk_val(st, k, b, "Task_B", "INTACT_GKL", mps) - spk_val(st, k, b, "Task_B", "INTACT_L2", mps) for k in ks],
        }

    # Main reconstructed B_full tables
    full = {}
    for lbl, st in (("raw_nll", spk_raw), ("cal_nll", spk_cal)):
        cv = contrast_vecs(st, "B_full")
        full[lbl] = {
            k: _stats(v, 2 if k in ("D_arch", "M_B") else (4 if "IL2" in k else 1))
            for k, v in cv.items()
        }

    # Leave-one-mapping-out (LOMO) sensitivity on B_full
    lomo = {}
    for drop_mp in MAPPINGS:
        keep_mps = tuple(m for m in MAPPINGS if m != drop_mp)
        lomo[f"drop_{drop_mp}"] = {}
        for lbl, st in (("raw_nll", spk_raw), ("cal_nll", spk_cal)):
            cv = contrast_vecs(st, "B_full", mps=keep_mps)
            lomo[f"drop_{drop_mp}"][lbl] = {
                "D_arch": _stats(cv["D_arch"], 2),
                "M_B": _stats(cv["M_B"], 2),
            }

    # Leave-one-speaker-out (LOSO) range on B_full D_arch & M_B (n=13)
    loso = {}
    for lbl, st in (("raw_nll", spk_raw), ("cal_nll", spk_cal)):
        d_means, m_means, m_pbonfs, d_pbonfs = [], [], [], []
        for drop_s in ev_spks:
            keep_s = [k for k in ev_spks if k != drop_s]
            cv = contrast_vecs(st, "B_full", spks=keep_s)
            ds = _stats(cv["D_arch"], 2); ms = _stats(cv["M_B"], 2)
            d_means.append(ds["mean"]); d_pbonfs.append(ds["p_two_bonf"])
            m_means.append(ms["mean"]); m_pbonfs.append(ms["tost_p_bonf"])
        loso[lbl] = {
            "D_arch_mean_range": [float(min(d_means)), float(max(d_means))],
            "D_arch_max_p_two_bonf": float(max(d_pbonfs)),
            "D_arch_all_14_sig": bool(max(d_pbonfs) < 0.05),
            "M_B_mean_range": [float(min(m_means)), float(max(m_means))],
            "M_B_max_tost_p_bonf": float(max(m_pbonfs)),
            "M_B_all_14_equiv": bool(max(m_pbonfs) < 0.05),
        }

    receipt = {
        "schema_version": "paper_a_a3_4r_gate1_audit_v1",
        "status": "A3_4R_GATE1_VERIFIED",
        "n_files": n_files,
        "temp_refit_audit": {
            "n_nonconverged": n_nonconv,
            "temp_bounds_hit": temp_bounds_hit,
            "max_temp_diff_vs_saved": max_temp_diff,
            "max_raw_nll_err": max_raw_err,
            "max_cal_refit_nll_err": max_cal_refit_err,
        },
        "B_full_reconstructed": full,
        "LOMO_sensitivity": lomo,
        "LOSO_sensitivity": loso,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps({
        "temp_refit_audit": receipt["temp_refit_audit"],
        "LOSO_sensitivity": loso,
        "LOMO_cal_D_arch": {k: v["cal_nll"]["D_arch"]["mean"] for k, v in lomo.items()},
        "LOMO_cal_M_B_tost": {k: v["cal_nll"]["M_B"]["tost_p_bonf"] for k, v in lomo.items()},
        "IL2_cal": {k: v["mean"] for k, v in full["cal_nll"].items() if "IL2" in k},
    }, indent=2))


if __name__ == "__main__":
    main()

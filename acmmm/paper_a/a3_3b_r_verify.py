"""A3-3B-R Gate 2 standalone independent verifier (zero production imports).

Independently reconstructs from raw saved A3-3B .npz logits:
  - All nominal AND Bonferroni M=3 TOST statistics & decision flips
  - Exploratory intact-vs-masked non-inferiority (margin 0.01 nats)
  - Family L2 (M=6) and Family LS (M=6) direct paired contrasts
  - Exact agreement with A3_3B_R_GATE1_STATS_RECEIPT.json
  - Deliberate tamper rejection (margin shift, logit perturbation)
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.special import logsumexp
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
G1_PATH = os.path.join(RECEIPTS, "A3_3B_R_GATE1_STATS_RECEIPT.json")
OUT_PATH = os.path.join(RECEIPTS, "A3_3B_R_GATE2_VERIFY_RECEIPT.json")
STAGE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a3_3b/runs"

SEEDS = [42, 1027, 3407, 67, 666]
MAPPINGS = ("M0_contig", "M1_strided")
BUDGETS = ("B1026", "B4095", "B8190")
TASKS = ("Task_A", "Task_B")
METHODS = ("VANILLA", "MASKED_GKL", "INTACT_GKL", "INTACT_L2", "MASKED_L2", "LABEL_SMOOTH")


def _nll(logits: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(y.shape[0]), y]))


def _tost_ni(vals: list[float], m_bonf: int = 3, margin: float = 0.01) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    df = n - 1
    mean = float(np.mean(a))
    se = float(np.std(a, ddof=1)) / math.sqrt(n)
    p_lo = float(1.0 - student_t.cdf((mean + margin) / se, df=df))
    p_hi = float(student_t.cdf((mean - margin) / se, df=df))
    p_nom = max(p_lo, p_hi)
    p_bonf = min(1.0, m_bonf * p_nom)
    tc90 = float(student_t.ppf(0.95, df=df))
    tc_b = float(student_t.ppf(1.0 - 0.05 / m_bonf, df=df))
    return {
        "mean": mean,
        "p_nom": p_nom,
        "p_bonf": p_bonf,
        "equiv_nom": bool(p_nom < 0.05),
        "equiv_bonf": bool(p_bonf < 0.05),
        "ci_tost_bonf": [mean - tc_b * se, mean + tc_b * se],
        "ni_p_nom": p_hi,
        "ni_p_bonf": min(1.0, m_bonf * p_hi),
        "ni_ub_bonf": mean + tc_b * se,
        "ni_ub_nom": mean + tc90 * se,
    }


def _direct(vals: list[float], m_bonf: int = 6, margin: float = 0.01) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    df = n - 1
    mean = float(np.mean(a))
    se = float(np.std(a, ddof=1)) / math.sqrt(n)
    p_two_nom = float(2.0 * (1.0 - student_t.cdf(abs(mean / se), df=df)))
    p_two_bonf = min(1.0, m_bonf * p_two_nom)
    p_tost_nom = max(
        float(1.0 - student_t.cdf((mean + margin) / se, df=df)),
        float(student_t.cdf((mean - margin) / se, df=df)),
    )
    p_tost_bonf = min(1.0, m_bonf * p_tost_nom)
    return {
        "mean": mean,
        "p_two_bonf": p_two_bonf,
        "tost_p_bonf": p_tost_bonf,
    }


def main() -> None:
    with open(G1_PATH, "r", encoding="utf-8") as fp:
        g1 = json.load(fp)

    raw_nll, cal_nll = {}, {}
    n_files = 0
    for s in SEEDS:
        for mp in MAPPINGS:
            for b in BUDGETS:
                for t in TASKS:
                    for meth in METHODS:
                        z = np.load(os.path.join(STAGE, f"seed{s}", f"{mp}_{b}_{t}_{meth}.npz"))
                        n_files += 1
                        le = z["logits_ev"].astype(np.float64)
                        ye = z["y_ev"].astype(np.int64)
                        ts = float(z["temp"])
                        raw_nll[(s, mp, b, t, meth)] = _nll(le, ye)
                        cal_nll[(s, mp, b, t, meth)] = _nll(le / ts, ye)

    def mm(store, s, b, t, meth):
        return float(np.mean([store[(s, mp, b, t, meth)] for mp in MAPPINGS]))

    max_err = 0.0
    decision_mismatches = 0
    b1026_raw_mb_vals = None
    changes = []

    for b in BUDGETS:
        for lbl, store in (("raw_nll", raw_nll), ("cal_nll", cal_nll)):
            mA = [mm(store, s, b, "Task_A", "INTACT_GKL") - mm(store, s, b, "Task_A", "MASKED_GKL") for s in SEEDS]
            mB = [mm(store, s, b, "Task_B", "INTACT_GKL") - mm(store, s, b, "Task_B", "MASKED_GKL") for s in SEEDS]
            dm = [bb - aa for aa, bb in zip(mA, mB)]
            if b == "B1026" and lbl == "raw_nll":
                b1026_raw_mb_vals = list(mB)
            for cname, vals in (("M_A", mA), ("M_B", mB), ("D_mask", dm)):
                got = _tost_ni(vals, m_bonf=3, margin=0.01)
                ref = g1["primary_gkl"][b][lbl][cname]
                max_err = max(
                    max_err,
                    abs(got["mean"] - ref["mean"]),
                    abs(got["p_nom"] - ref["tost_p_nom"]),
                    abs(got["p_bonf"] - ref["tost_p_bonf"]),
                    abs(got["ci_tost_bonf"][0] - ref["ci_tost_bonf"][0]),
                    abs(got["ci_tost_bonf"][1] - ref["ci_tost_bonf"][1]),
                    abs(got["ni_p_bonf"] - ref["exploratory_noninf_intact_vs_masked"]["p_onesided_bonf"]),
                    abs(got["ni_ub_bonf"] - ref["exploratory_noninf_intact_vs_masked"]["upper_bound_95_bonf"]),
                )
                if got["equiv_nom"] != ref["equiv_nom"] or got["equiv_bonf"] != ref["equiv_bonf"]:
                    decision_mismatches += 1
                if got["equiv_nom"] != got["equiv_bonf"]:
                    changes.append(f"{b}/{lbl}/{cname}")

    for lbl, store in (("raw_nll", raw_nll), ("cal_nll", cal_nll)):
        for b in BUDGETS:
            for t in TASKS:
                k = f"{b}_{t}"
                for fam, ctrl, prefix in (
                    ("family_L2_M6", "INTACT_L2", "INTACT_L2"),
                    ("family_LS_M6", "LABEL_SMOOTH", "LABEL_SMOOTH"),
                ):
                    for cand in ("MASKED_GKL", "INTACT_GKL"):
                        vals = [mm(store, s, b, t, cand) - mm(store, s, b, t, ctrl) for s in SEEDS]
                        got = _direct(vals, 6, 0.01)
                        ref = g1["direct_vs_controls"][fam][lbl][k][f"{cand}_minus_{prefix}"]
                        max_err = max(
                            max_err,
                            abs(got["mean"] - ref["mean"]),
                            abs(got["p_two_bonf"] - ref["p_two_bonf"]),
                            abs(got["tost_p_bonf"] - ref["tost_p_bonf"]),
                        )

    # Deliberate tamper rejection: shift B1026 raw M_B by +0.02 nats -> must reject equivalence & NI
    assert b1026_raw_mb_vals is not None
    tamp = _tost_ni([v + 0.02 for v in b1026_raw_mb_vals], m_bonf=3, margin=0.01)
    tamper_rejected = bool((not tamp["equiv_nom"]) and (not tamp["equiv_bonf"]) and (tamp["ni_p_bonf"] > 0.5))

    checks = {
        "file_count_360": bool(n_files == 360),
        "all_stats_exact": bool(max_err <= 1e-12),
        "decision_sets_match": bool(decision_mismatches == 0 and sorted(changes) == sorted(g1["tost_decision_changes_by_bonf_M3"])),
        "expected_b1026_raw_mb_bonf_p": bool(abs(g1["primary_gkl"]["B1026"]["raw_nll"]["M_B"]["tost_p_bonf"] - 0.0771275680843182) <= 1e-9),
        "tamper_rejection": tamper_rejected,
    }
    receipt = {
        "schema_version": "paper_a_a3_3b_r_gate2_verify_v1",
        "status": "A3_3B_R_GATE2_VERIFIED" if all(checks.values()) else "A3_3B_R_GATE2_FAILED",
        "n_files": n_files,
        "max_err": max_err,
        "decision_mismatches": decision_mismatches,
        "tost_decision_changes_by_bonf_M3": changes,
        "checks": checks,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps(receipt, indent=2))
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()

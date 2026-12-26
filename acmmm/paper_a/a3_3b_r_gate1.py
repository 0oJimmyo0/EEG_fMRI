"""A3-3B-R Gate 1: Retrospective statistical correction and design audit.

Zero training, zero GPU. Reads only saved A3-3B .npz outputs and A3-2R manifests:
  - Reconstructs primary TOST (nominal alpha=0.05 AND Bonferroni M=3 adjusted)
  - Evaluates EXPLORATORY intact-vs-masked non-inferiority at margin 0.01 nats
  - Computes paired direct contrasts vs INTACT_L2 and LABEL_SMOOTH (Bonf M=6)
  - Audits val_sel / val_cal source-image overlap, tuning parity, seed mapping,
    selected hyperparameters, and temperature calibration stats
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from typing import Any

import numpy as np
from scipy.special import logsumexp
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROTO_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_3B_R_FROZEN_PROTOCOL.json")
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
OUT_PATH = os.path.join(RECEIPTS, "A3_3B_R_GATE1_STATS_RECEIPT.json")

DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE_3B = os.path.join(DATA_ROOT, "paper_a-a3_3b/runs")
MAN_DIR = os.path.join(DATA_ROOT, "paper_a-a3_2r/manifests")

SEEDS = [42, 1027, 3407, 67, 666]
POOL_MAP = {42: "seed42", 1027: "seed1042", 3407: "seed2042", 67: "seed3042", 666: "seed4042"}
MAPPINGS = ("M0_contig", "M1_strided")
BUDGETS = ("B1026", "B4095", "B8190")
TASKS = ("Task_A", "Task_B")
METHODS = ("VANILLA", "MASKED_GKL", "INTACT_GKL", "INTACT_L2", "MASKED_L2", "LABEL_SMOOTH")


def _nll(logits: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(y.shape[0]), y]))


def _tost_stats(vals: list[float], m_bonf: int = 3, margin: float = 0.01) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    df = n - 1
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = sd / math.sqrt(n)
    t_lo = (mean + margin) / se if se > 0 else float("inf")
    t_hi = (mean - margin) / se if se > 0 else float("-inf")
    p_lo = float(1.0 - student_t.cdf(t_lo, df=df))
    p_hi = float(student_t.cdf(t_hi, df=df))
    p_tost_nom = max(p_lo, p_hi)
    p_tost_adj = min(1.0, m_bonf * p_tost_nom)

    # Nominal TOST alpha=0.05 -> 90% CI; Bonferroni M=3 TOST alpha=0.05/3 -> 1 - 2*(0.05/3) = 96.6667% CI
    tc90 = float(student_t.ppf(0.95, df=df))
    tc_adj_equiv = float(student_t.ppf(1.0 - 0.05 / m_bonf, df=df))
    # Two-sided 95% CI nominal and Bonferroni M=3
    tc95 = float(student_t.ppf(0.975, df=df))
    tc95_bonf = float(student_t.ppf(1.0 - 0.05 / (2.0 * m_bonf), df=df))

    # Exploratory non-inferiority of INTACT vs MASKED:
    # M = INTACT - MASKED. Intact is non-inferior if M < +margin (H0: M >= +margin).
    # t_ni = (mean - margin) / se; p_ni = P(T <= t_ni) = p_hi!
    p_ni_nom = p_hi
    p_ni_adj = min(1.0, m_bonf * p_ni_nom)
    ni_ub_nom = mean + tc90 * se
    ni_ub_adj = mean + tc_adj_equiv * se

    return {
        "n": n,
        "df": df,
        "mean": mean,
        "sd": sd,
        "se": se,
        "ci95_nom": [mean - tc95 * se, mean + tc95 * se],
        "ci95_bonf": [mean - tc95_bonf * se, mean + tc95_bonf * se],
        "ci90_tost_nom": [mean - tc90 * se, mean + tc90 * se],
        "ci_tost_bonf": [mean - tc_adj_equiv * se, mean + tc_adj_equiv * se],
        "tost_p_nom": p_tost_nom,
        "tost_p_bonf": p_tost_adj,
        "equiv_nom": bool(p_tost_nom < 0.05),
        "equiv_bonf": bool(p_tost_adj < 0.05),
        "decision_changed_by_bonf": bool((p_tost_nom < 0.05) != (p_tost_adj < 0.05)),
        "exploratory_noninf_intact_vs_masked": {
            "H0": "M = INTACT - MASKED >= +0.01",
            "p_onesided_nom": p_ni_nom,
            "p_onesided_bonf": p_ni_adj,
            "upper_bound_95_nom": ni_ub_nom,
            "upper_bound_95_bonf": ni_ub_adj,
            "noninf_nom": bool(p_ni_nom < 0.05),
            "noninf_bonf": bool(p_ni_adj < 0.05),
        },
    }


def _direct_contrast(vals: list[float], m_bonf: int = 6, margin: float = 0.01) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    df = n - 1
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = sd / math.sqrt(n)
    t_stat = mean / se if se > 0 else 0.0
    p_two_nom = float(2.0 * (1.0 - student_t.cdf(abs(t_stat), df=df)))
    p_two_bonf = min(1.0, m_bonf * p_two_nom)
    tc95 = float(student_t.ppf(0.975, df=df))
    tc95_bonf = float(student_t.ppf(1.0 - 0.05 / (2.0 * m_bonf), df=df))

    t_lo = (mean + margin) / se if se > 0 else float("inf")
    t_hi = (mean - margin) / se if se > 0 else float("-inf")
    p_tost_nom = max(float(1.0 - student_t.cdf(t_lo, df=df)), float(student_t.cdf(t_hi, df=df)))
    p_tost_bonf = min(1.0, m_bonf * p_tost_nom)
    return {
        "mean": mean, "sd": sd, "se": se,
        "ci95_nom": [mean - tc95 * se, mean + tc95 * se],
        "ci95_bonf": [mean - tc95_bonf * se, mean + tc95_bonf * se],
        "p_two_nom": p_two_nom, "p_two_bonf": p_two_bonf,
        "tost_p_nom": p_tost_nom, "tost_p_bonf": p_tost_bonf,
        "equiv_nom": bool(p_tost_nom < 0.05), "equiv_bonf": bool(p_tost_bonf < 0.05),
    }


def main() -> None:
    # Load all 360 saved .npz logits directly
    raw_nll: dict[tuple, float] = {}
    cal_nll: dict[tuple, float] = {}
    hp_counts: dict[str, Counter] = {m: Counter() for m in METHODS}
    lr_counts: dict[str, Counter] = {m: Counter() for m in METHODS}
    epochs: dict[str, list[int]] = {m: [] for m in METHODS}
    temps: dict[str, list[float]] = {m: [] for m in METHODS}
    n_files = 0

    for s in SEEDS:
        for mp in MAPPINGS:
            for b in BUDGETS:
                for t in TASKS:
                    for meth in METHODS:
                        p = os.path.join(STAGE_3B, f"seed{s}", f"{mp}_{b}_{t}_{meth}.npz")
                        z = np.load(p)
                        n_files += 1
                        le = z["logits_ev"].astype(np.float64)
                        ye = z["y_ev"].astype(np.int64)
                        t_saved = float(z["temp"])
                        raw_nll[(s, mp, b, t, meth)] = _nll(le, ye)
                        cal_nll[(s, mp, b, t, meth)] = _nll(le / t_saved, ye)
                        hp_counts[meth][str(float(z["pen"]))] += 1
                        lr_counts[meth][str(float(z["lr"]))] += 1
                        epochs[meth].append(int(z["epoch"]))
                        temps[meth].append(t_saved)

    def mm(store, s, b, t, meth):
        return float(np.mean([store[(s, mp, b, t, meth)] for mp in MAPPINGS]))

    # 1. Primary & secondary INTACT_GKL - MASKED_GKL with nominal AND Bonf M=3 TOST + exploratory NI
    primary_gkl: dict[str, Any] = {}
    decision_changes = []
    for b in BUDGETS:
        primary_gkl[b] = {}
        for lbl, store in (("raw_nll", raw_nll), ("cal_nll", cal_nll)):
            mA = [mm(store, s, b, "Task_A", "INTACT_GKL") - mm(store, s, b, "Task_A", "MASKED_GKL") for s in SEEDS]
            mB = [mm(store, s, b, "Task_B", "INTACT_GKL") - mm(store, s, b, "Task_B", "MASKED_GKL") for s in SEEDS]
            dm = [bb - aa for aa, bb in zip(mA, mB)]
            entry = {
                "M_A": _tost_stats(mA, m_bonf=3),
                "M_B": _tost_stats(mB, m_bonf=3),
                "D_mask": _tost_stats(dm, m_bonf=3),
            }
            primary_gkl[b][lbl] = entry
            for cname in ("M_A", "M_B", "D_mask"):
                if entry[cname]["decision_changed_by_bonf"]:
                    decision_changes.append(f"{b}/{lbl}/{cname}")

    # 2. Direct paired contrasts vs INTACT_L2 (Family F_L2, Bonf M=6) and LABEL_SMOOTH (Family F_LS, Bonf M=6)
    direct_vs_controls: dict[str, Any] = {"family_L2_M6": {}, "family_LS_M6": {}}
    for lbl, store in (("raw_nll", raw_nll), ("cal_nll", cal_nll)):
        direct_vs_controls["family_L2_M6"][lbl] = {}
        direct_vs_controls["family_LS_M6"][lbl] = {}
        for b in BUDGETS:
            for t in TASKS:
                k = f"{b}_{t}"
                direct_vs_controls["family_L2_M6"][lbl][k] = {
                    "MASKED_GKL_minus_INTACT_L2": _direct_contrast(
                        [mm(store, s, b, t, "MASKED_GKL") - mm(store, s, b, t, "INTACT_L2") for s in SEEDS], 6
                    ),
                    "INTACT_GKL_minus_INTACT_L2": _direct_contrast(
                        [mm(store, s, b, t, "INTACT_GKL") - mm(store, s, b, t, "INTACT_L2") for s in SEEDS], 6
                    ),
                }
                direct_vs_controls["family_LS_M6"][lbl][k] = {
                    "MASKED_GKL_minus_LABEL_SMOOTH": _direct_contrast(
                        [mm(store, s, b, t, "MASKED_GKL") - mm(store, s, b, t, "LABEL_SMOOTH") for s in SEEDS], 6
                    ),
                    "INTACT_GKL_minus_LABEL_SMOOTH": _direct_contrast(
                        [mm(store, s, b, t, "INTACT_GKL") - mm(store, s, b, t, "LABEL_SMOOTH") for s in SEEDS], 6
                    ),
                }

    # 3. val_sel vs val_cal source-image overlap & fit_imgs overlap audit
    overlap_rows = []
    for s in SEEDS:
        pool = POOL_MAP[s]
        for mp in MAPPINGS:
            mf = np.load(os.path.join(MAN_DIR, f"perm_no_self_{pool}_{mp}.npz"))
            v1, v2, vb1, vb2 = mf["v1"], mf["v2"], mf["vb1"], mf["vb2"]
            f1, f2 = mf["f1"], mf["f2"]
            rng_v = np.random.default_rng(20263300 + s + (0 if mp == "M0_contig" else 5555))
            vs_idx, vc_idx = [], []
            for b1 in range(3):
                for b2 in range(3):
                    ci = np.where((vb1 == b1) & (vb2 == b2))[0]
                    p = rng_v.permutation(ci)
                    vs_idx.append(p[:70])
                    vc_idx.append(p[70:])
            vs_idx = np.concatenate(vs_idx)
            vc_idx = np.concatenate(vc_idx)

            vs_m1, vc_m1 = set(v1[vs_idx].tolist()), set(v1[vc_idx].tolist())
            vs_m2, vc_m2 = set(v2[vs_idx].tolist()), set(v2[vc_idx].tolist())
            fit_m1, fit_m2 = set(f1.tolist()), set(f2.tolist())
            overlap_rows.append({
                "seed": s, "pool": pool, "mapping": mp,
                "n_val_sel": int(len(vs_idx)), "n_val_cal": int(len(vc_idx)),
                "pair_overlap": int(len(set(zip(v1[vs_idx].tolist(), v2[vs_idx].tolist())) & set(zip(v1[vc_idx].tolist(), v2[vc_idx].tolist())))),
                "mod1_img_val_sel": len(vs_m1), "mod1_img_val_cal": len(vc_m1),
                "mod1_img_overlap": len(vs_m1 & vc_m1),
                "mod2_img_val_sel": len(vs_m2), "mod2_img_val_cal": len(vc_m2),
                "mod2_img_overlap": len(vs_m2 & vc_m2),
                "fit_vs_val_mod1_overlap": len(fit_m1 & (vs_m1 | vc_m1)),
                "fit_vs_val_mod2_overlap": len(fit_m2 & (vs_m2 | vc_m2)),
            })

    hp_summary = {
        m: {
            "n_configs_searched": 2 if m == "VANILLA" else 6,
            "selected_pen_counts": dict(hp_counts[m]),
            "selected_lr_counts": dict(lr_counts[m]),
            "epoch_mean": float(np.mean(epochs[m])),
            "epoch_median": float(np.median(epochs[m])),
            "epoch_max": int(np.max(epochs[m])),
            "temp_mean": float(np.mean(temps[m])),
            "temp_min": float(np.min(temps[m])),
            "temp_max": float(np.max(temps[m])),
        }
        for m in METHODS
    }

    receipt = {
        "schema_version": "paper_a_a3_3b_r_gate1_stats_v1",
        "status": "A3_3B_R_GATE1_COMPLETE",
        "n_files": n_files,
        "SEEDS": SEEDS,
        "pool_map": {str(k): v for k, v in POOL_MAP.items()},
        "primary_gkl": primary_gkl,
        "tost_decision_changes_by_bonf_M3": decision_changes,
        "direct_vs_controls": direct_vs_controls,
        "val_sel_val_cal_overlap_audit": {
            "rows": overlap_rows,
            "max_pair_overlap": max(r["pair_overlap"] for r in overlap_rows),
            "mean_mod1_img_overlap": float(np.mean([r["mod1_img_overlap"] for r in overlap_rows])),
            "mean_mod2_img_overlap": float(np.mean([r["mod2_img_overlap"] for r in overlap_rows])),
            "max_fit_vs_val_mod1_overlap": max(r["fit_vs_val_mod1_overlap"] for r in overlap_rows),
            "max_fit_vs_val_mod2_overlap": max(r["fit_vs_val_mod2_overlap"] for r in overlap_rows),
        },
        "tuning_and_calibration_summary": hp_summary,
    }
    os.makedirs(RECEIPTS, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)

    print("Decision changes by Bonf M=3:", decision_changes)
    print("B1026 raw M_B tost_p_nom:", primary_gkl["B1026"]["raw_nll"]["M_B"]["tost_p_nom"])
    print("B1026 raw M_B tost_p_bonf:", primary_gkl["B1026"]["raw_nll"]["M_B"]["tost_p_bonf"])
    print("B1026 cal M_B tost_p_nom:", primary_gkl["B1026"]["cal_nll"]["M_B"]["tost_p_nom"])
    print("B1026 cal M_B tost_p_bonf:", primary_gkl["B1026"]["cal_nll"]["M_B"]["tost_p_bonf"])
    print("val_sel/val_cal overlap summary:", {
        k: v for k, v in receipt["val_sel_val_cal_overlap_audit"].items() if k != "rows"
    })


if __name__ == "__main__":
    main()

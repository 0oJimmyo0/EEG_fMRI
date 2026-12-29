#!/usr/bin/env python3
"""ICME-R12H post-freeze analysis from private simulation aggregates.

Reads private per-draw label aggregates and writes public-safe aggregate CSVs /
JSON only. No participant identifiers, private paths, raw arrays or private
hashes are emitted.
"""
from __future__ import annotations

import csv
import math
import pathlib
import sys
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12h_common as rc  # noqa: E402

Z95 = rc.USEFULNESS_CI_Z
REPAIR_ROOT = pathlib.Path(__import__("os").environ.get("ICME_R12H_REPAIR_ROOT", str(rc.PRIV / "repaired_v2")))
PER_DRAW_DIR = REPAIR_ROOT / "per_draw"
AGG_DIR = REPAIR_ROOT / "aggregates"


def _load_per_draw(grid: str, rep: str) -> dict[str, Any]:
    p = PER_DRAW_DIR / f"per_draw_{grid}_{rep}.npz"
    with np.load(p, allow_pickle=True) as z:
        out = {
            "conditions": [str(x) for x in z["conditions"].tolist()],
            "arms": [str(x) for x in z["arms"].tolist()],
            "metrics": [str(x) for x in z["metrics"].tolist()],
            "max_closure": float(z["max_closure"]),
        }
        for lab in rc.ALLOC_LABELS:
            arr = np.asarray(z[f"label_{lab}"], dtype=np.float64)
            # shape (nC,D,nA,nM)
            if arr.ndim != 4:
                raise RuntimeError("per_draw shape invalid")
            out[f"label_{lab}"] = arr
    return out


def _mean_ci(x: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=axis)
    n = x.shape[axis]
    if n <= 1:
        se = np.zeros_like(mean)
    else:
        se = np.std(x, axis=axis, ddof=1) / math.sqrt(float(n))
    return mean, se, Z95 * se


def _boot_ci(diff: np.ndarray, key: str, reps: int = rc.REF_BOOT_REPS) -> tuple[float, float, float]:
    """Deterministic paired bootstrap CI of mean over draws."""
    diff = np.asarray(diff, dtype=np.float64)
    D = diff.shape[0]
    rng = np.random.default_rng(rc.seed63(f"r12h-boot|{rc.BOOT_SEED}|{key}"))
    idx = rng.integers(0, D, size=(int(reps), D))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def _rowbasics(cond_name: str):
    c = rc.COND_BY_NAME[cond_name]
    return {
        "condition": cond_name,
        "teacher": c["teacher"] if c["teacher"] is not None else "null",
        "mapping": c["mapping"],
        "residual": c["residual"],
        "snr_stratum": c["snr_stratum"],
        "snr": float(c["snr"]),
    }


def _write_csv(path: pathlib.Path, rows: list[dict]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _metric_index(name: str) -> int:
    return rc.METRIC_IDX[name]


def analyze_grid(grid: str, rep: str) -> dict[str, Any]:
    d = _load_per_draw(grid, rep)
    conds = d["conditions"]
    arms = d["arms"]
    metrics = d["metrics"]
    nC = len(conds); D = d[f"label_{rc.ALLOC_LABELS[0]}"].shape[1]
    labels = rc.ALLOC_LABELS
    # Metric summary (pooled equally over labels)
    pooled = np.mean(np.stack([d[f"label_{l}"] for l in labels], axis=0), axis=0)  # (nC,D,nA,nM)
    mean = pooled.mean(axis=1)      # (nC,nA,nM)
    se = pooled.std(axis=1, ddof=1) / math.sqrt(D)
    summary_rows = []
    for ci, cname in enumerate(conds):
        base = _rowbasics(cname)
        for ai, arm in enumerate(arms):
            for mi, m in enumerate(metrics):
                mu = float(mean[ci, ai, mi]); s = float(se[ci, ai, mi])
                summary_rows.append({
                    "grid": grid, "rep": rep, **base, "arm": arm, "metric": m,
                    "n_draws": int(D), "mean": mu, "se": s,
                    "ci95_low": mu - Z95 * s, "ci95_high": mu + Z95 * s,
                })
    # usefulness per condition/rep/arm (pooled labels)
    useful_rows = []
    useful_map = {}
    for ci, cname in enumerate(conds):
        base = _rowbasics(cname)
        for ai, arm in enumerate(arms):
            vals = {}
            for m in ("improvement_zero", "improvement_trainmean", "pearson_r", "r2_eval", "nmse"):
                mi = _metric_index(m)
                x = pooled[ci, :, ai, mi]
                mu, s = float(x.mean()), float(x.std(ddof=1) / math.sqrt(D))
                vals[m] = (mu, s, mu - Z95 * s, mu + Z95 * s)
            useful = bool(vals["improvement_zero"][2] > 0.0
                          and vals["improvement_trainmean"][2] > 0.0
                          and vals["pearson_r"][0] > 0.0
                          and vals["r2_eval"][0] > 0.0)
            useful_map[(cname, arm)] = useful
            useful_rows.append({
                "grid": grid, "rep": rep, **base, "arm": arm, "n_draws": int(D),
                "impr_zero_mean": vals["improvement_zero"][0],
                "impr_zero_ci_low": vals["improvement_zero"][2],
                "impr_zero_ci_high": vals["improvement_zero"][3],
                "impr_trainmean_mean": vals["improvement_trainmean"][0],
                "impr_trainmean_ci_low": vals["improvement_trainmean"][2],
                "impr_trainmean_ci_high": vals["improvement_trainmean"][3],
                "pearson_r_mean": vals["pearson_r"][0], "r2_eval_mean": vals["r2_eval"][0],
                "nmse_mean": vals["nmse"][0], "useful": int(useful),
            })
    # label per-draw risks and allocation gains
    label_nmse = {l: d[f"label_{l}"][:, :, :, _metric_index("nmse")] for l in labels}  # nC,D,nA
    label_energy = {l: d[f"label_{l}"][:, :, :, _metric_index("energy_nmse")] for l in labels}
    label_align = {l: d[f"label_{l}"][:, :, :, _metric_index("alignment_nmse")] for l in labels}
    # allocation gains G = N3 - N9
    G_nmse = label_nmse["N3"] - label_nmse["N9"]
    G_energy = label_energy["N3"] - label_energy["N9"]
    G_align = label_align["N3"] - label_align["N9"]
    gains_rows = []
    for ci, cname in enumerate(conds):
        base = _rowbasics(cname)
        for ai, arm in enumerate(arms):
            g = G_nmse[ci, :, ai]; ge = G_energy[ci, :, ai]; ga = G_align[ci, :, ai]
            mu, s = float(g.mean()), float(g.std(ddof=1) / math.sqrt(D))
            gain_row = {
                "grid": grid, "rep": rep, **base, "arm": arm, "n_draws": int(D),
                "G_nmse_mean": mu, "G_nmse_se": s,
                "G_nmse_ci95_low": mu - Z95 * s, "G_nmse_ci95_high": mu + Z95 * s,
                "G_energy_mean": float(ge.mean()), "G_alignment_mean": float(ga.mean()),
                "G_closure": float(abs(mu - (ge.mean() + ga.mean()))),
                "G_positive_frac": float(np.mean(g > 0)),
            }
            gains_rows.append(gain_row)
    # label expected risks (mean over draws) and preferred label
    exp_rows = []
    pref_map = {}
    risk_mean = {}
    for ci, cname in enumerate(conds):
        base = _rowbasics(cname)
        for ai, arm in enumerate(arms):
            means = {}
            ses = {}
            for lab in labels:
                x = label_nmse[lab][ci, :, ai]
                means[lab] = float(x.mean())
                ses[lab] = float(x.std(ddof=1) / math.sqrt(D))
            pref = min(labels, key=lambda l: (means[l], l))
            pref_map[(cname, arm)] = pref
            risk_mean[(cname, arm)] = means
            row = {"grid": grid, "rep": rep, **base, "arm": arm, "n_draws": int(D),
                   "preferred_label": pref}
            for lab in labels:
                row[f"nmse_{lab}_mean"] = means[lab]
                row[f"nmse_{lab}_se"] = ses[lab]
            row["preferred_label_margin_N3_N9"] = means["N3"] - means["N9"]
            exp_rows.append(row)
    # readout contrasts D = arm_a - arm_b by label (pooled and per label)
    d_rows = []
    for ci, cname in enumerate(conds):
        base = _rowbasics(cname)
        for a, b in rc.READOUT_PAIRS:
            ia, ib = arms.index(a), arms.index(b)
            for lab in ("pooled",) + tuple(labels):
                if lab == "pooled":
                    xa_n = pooled[ci, :, ia, _metric_index("nmse")]
                    xb_n = pooled[ci, :, ib, _metric_index("nmse")]
                    xa_e = pooled[ci, :, ia, _metric_index("energy_nmse")]
                    xb_e = pooled[ci, :, ib, _metric_index("energy_nmse")]
                    xa_a = pooled[ci, :, ia, _metric_index("alignment_nmse")]
                    xb_a = pooled[ci, :, ib, _metric_index("alignment_nmse")]
                else:
                    xa_n = label_nmse[lab][ci, :, ia]; xb_n = label_nmse[lab][ci, :, ib]
                    xa_e = label_energy[lab][ci, :, ia]; xb_e = label_energy[lab][ci, :, ib]
                    xa_a = label_align[lab][ci, :, ia]; xb_a = label_align[lab][ci, :, ib]
                dd = xa_n - xb_n
                de = xa_e - xb_e
                da = xa_a - xb_a
                mu, s = float(dd.mean()), float(dd.std(ddof=1) / math.sqrt(D))
                d_rows.append({
                    "grid": grid, "rep": rep, **base, "label": lab, "arm_a": a, "arm_b": b,
                    "n_draws": int(D), "D_nmse_mean": mu, "D_nmse_se": s,
                    "D_nmse_ci95_low": mu - Z95 * s, "D_nmse_ci95_high": mu + Z95 * s,
                    "D_energy_mean": float(de.mean()), "D_alignment_mean": float(da.mean()),
                    "D_closure": float(abs(mu - (de.mean() + da.mean()))),
                })
    # pairwise readout reversals/preferences/regret per condition/rep
    rev_rows = []
    for ci, cname in enumerate(conds):
        base = _rowbasics(cname)
        for a, b in rc.READOUT_PAIRS:
            ia, ib = arms.index(a), arms.index(b)
            ga = G_nmse[ci, :, ia]; gb = G_nmse[ci, :, ib]
            diff = ga - gb
            mu, lo, hi = _boot_ci(diff, f"{grid}|{rep}|{cname}|{a}|{b}")
            # label preference per draw
            pref_draw = {}
            for ai in (ia, ib):
                stack = np.stack([label_nmse[l][ci, :, ai] for l in labels], axis=1)  # (D,3)
                pref_draw[ai] = np.argmin(stack, axis=1)
            pref_mismatch_rate = float(np.mean(pref_draw[ia] != pref_draw[ib]))
            sign_reverse_rate = float(np.mean(np.sign(ga) != np.sign(gb)))
            pref_a = pref_map[(cname, a)]; pref_b = pref_map[(cname, b)]
            mu_a = risk_mean[(cname, a)]; mu_b = risk_mean[(cname, b)]
            regret_ab = float(mu_b[pref_a] - min(mu_b.values()))
            regret_ba = float(mu_a[pref_b] - min(mu_a.values()))
            expected_rev = bool(np.sign(ga.mean()) != np.sign(gb.mean()) and (lo > 0.0 or hi < 0.0))
            rev_rows.append({
                "grid": grid, "rep": rep, **base, "arm_a": a, "arm_b": b,
                "n_draws": int(D),
                "G_a_mean": float(ga.mean()), "G_b_mean": float(gb.mean()),
                "G_diff_mean": mu, "G_diff_ci95_boot_low": lo, "G_diff_ci95_boot_high": hi,
                "sign_reversal_rate": sign_reverse_rate,
                "expected_reversal": int(expected_rev),
                "preferred_label_a": pref_a, "preferred_label_b": pref_b,
                "preferred_label_mismatch": int(pref_a != pref_b),
                "preference_disagreement_rate": pref_mismatch_rate,
                "regret_a_to_b": regret_ab, "regret_b_to_a": regret_ba,
                "useful_a": int(useful_map[(cname, a)]), "useful_b": int(useful_map[(cname, b)]),
                "useful_pair": int(useful_map[(cname, a)] and useful_map[(cname, b)]),
            })
    return {
        "grid": grid, "rep": rep, "conditions": conds, "arms": arms, "metrics": metrics,
        "n_draws": D, "summary_rows": summary_rows, "useful_rows": useful_rows,
        "gains_rows": gains_rows, "expected_rows": exp_rows, "contrast_rows": d_rows,
        "reversal_rows": rev_rows, "useful_map": useful_map, "pref_map": pref_map,
        "risk_mean": risk_mean, "label_nmse": label_nmse,
        "label_energy": label_energy, "label_align": label_align,
        "G_nmse": G_nmse,
    }


def interaction_audit(by, useful_lookup, primary_conds):
    """Additive R12H-R interpretation audit: real-study estimand
    D_interaction = (G_F1,A - G_C1,A) - (G_F1,C - G_C1,C).
    Separate from frozen readout contrast D_{a,b}=NMSE_a-NMSE_b.
    """
    rows = []
    grids_out = {}
    for grid in ("primary", "reference"):
        if ("C1" not in rc.GRIDS[grid]["reps"]) or ("F1" not in rc.GRIDS[grid]["reps"]):
            continue
        c1 = by[(grid, "C1")]; f1 = by[(grid, "F1")]
        if c1["conditions"] != f1["conditions"] or c1["n_draws"] != f1["n_draws"]:
            raise RuntimeError("rep draw mismatch for interaction audit")
        D = c1["n_draws"]
        arms = c1["arms"]
        ia = arms.index("A"); ic = arms.index("C_rho0.01")
        per_condition = []
        for ci, cname in enumerate(c1["conditions"]):
            if cname not in primary_conds:
                continue
            # per-draw G per rep/arm/component
            def g_components(dsr, arm_idx):
                gn = dsr["label_nmse"]["N3"][ci, :D, arm_idx] - dsr["label_nmse"]["N9"][ci, :D, arm_idx]
                ge = dsr["label_energy"]["N3"][ci, :D, arm_idx] - dsr["label_energy"]["N9"][ci, :D, arm_idx]
                ga = dsr["label_align"]["N3"][ci, :D, arm_idx] - dsr["label_align"]["N9"][ci, :D, arm_idx]
                return gn, ge, ga
            gF1A_n, gF1A_e, gF1A_a = g_components(f1, ia)
            gC1A_n, gC1A_e, gC1A_a = g_components(c1, ia)
            gF1C_n, gF1C_e, gF1C_a = g_components(f1, ic)
            gC1C_n, gC1C_e, gC1C_a = g_components(c1, ic)
            dint = (gF1A_n - gC1A_n) - (gF1C_n - gC1C_n)
            dint_e = (gF1A_e - gC1A_e) - (gF1C_e - gC1C_e)
            dint_a = (gF1A_a - gC1A_a) - (gF1C_a - gC1C_a)
            mu = float(dint.mean()); se = float(dint.std(ddof=1) / math.sqrt(D))
            _, blo, bhi = _boot_ci(dint, f"r12h-r-interaction|{grid}|{cname}")
            row = {**_rowbasics(cname), "grid": grid, "n_draws": int(D),
                   "D_interaction_nmse_mean": mu, "D_interaction_nmse_se": se,
                   "D_interaction_nmse_ci95_low": mu - Z95 * se,
                   "D_interaction_nmse_ci95_high": mu + Z95 * se,
                   "D_interaction_nmse_boot95_low": blo, "D_interaction_nmse_boot95_high": bhi,
                   "D_interaction_energy_mean": float(dint_e.mean()),
                   "D_interaction_alignment_mean": float(dint_a.mean()),
                   "D_interaction_closure": float(abs(mu - (dint_e.mean() + dint_a.mean()))),
                   "D_interaction_positive_frac": float(np.mean(dint > 0))}
            # individual G intervals for contributing cells
            for tag, arr in (("F1_A", gF1A_n), ("F1_C", gF1C_n), ("C1_A", gC1A_n), ("C1_C", gC1C_n)):
                m = float(arr.mean()); s = float(arr.std(ddof=1) / math.sqrt(D))
                row[f"G_{tag}_mean"] = m; row[f"G_{tag}_se"] = s
                row[f"G_{tag}_ci95_low"] = m - Z95 * s; row[f"G_{tag}_ci95_high"] = m + Z95 * s
            # contributing cell joint usefulness under primary test draws
            for tag, rep_name, arm_name in (("F1_A", "F1", "A"), ("F1_C", "F1", "C_rho0.01"),
                                            ("C1_A", "C1", "A"), ("C1_C", "C1", "C_rho0.01")):
                row[f"useful_{tag}"] = int(bool(useful_lookup.get((rep_name, cname, arm_name), False)))
            row["joint_useful_all_four"] = int(all(bool(useful_lookup.get((rep_name, cname, arm_name), False))
                                                   for rep_name, arm_name in
                                                   (("F1", "A"), ("F1", "C_rho0.01"), ("C1", "A"), ("C1", "C_rho0.01"))))
            rows.append(row)
            per_condition.append(row)
        # aggregate over primary conditions (descriptive paired-condition mean; MC over draws already per-condition)
        if per_condition:
            agg = {
                "grid": grid, "n_conditions": len(per_condition),
                "mean_D_interaction_nmse": float(np.mean([r["D_interaction_nmse_mean"] for r in per_condition])),
                "median_D_interaction_nmse": float(np.median([r["D_interaction_nmse_mean"] for r in per_condition])),
                "min_D_interaction_nmse": float(np.min([r["D_interaction_nmse_mean"] for r in per_condition])),
                "max_D_interaction_nmse": float(np.max([r["D_interaction_nmse_mean"] for r in per_condition])),
                "mean_D_interaction_energy": float(np.mean([r["D_interaction_energy_mean"] for r in per_condition])),
                "mean_D_interaction_alignment": float(np.mean([r["D_interaction_alignment_mean"] for r in per_condition])),
                "n_ci95_excludes_zero": int(sum(1 for r in per_condition
                                                if r["D_interaction_nmse_ci95_low"] > 0 or r["D_interaction_nmse_ci95_high"] < 0)),
                "n_positive_mean": int(sum(1 for r in per_condition if r["D_interaction_nmse_mean"] > 0)),
                "n_joint_useful_all_four": int(sum(r["joint_useful_all_four"] for r in per_condition)),
            }
            grids_out[grid] = agg
    notes = {
        "schema": "icme-r12h-r-interaction-audit-v1", "stage": "ICME-R12H-R",
        "created_utc": rc.now_utc(),
        "real_study_estimand": "D_interaction = (G_{F1,A} - G_{C1,A}) - (G_{F1,C_rho0.01} - G_{C1,C_rho0.01})",
        "frozen_readout_contrast": "D_{a,b} = NMSE_a - NMSE_b at matched condition/representation/label/draw; reported in R12H_READOUT_CONTRASTS.csv",
        "decomposition": "G=G_energy+G_alignment; zero cancels in G and D_interaction; D_interaction=D_interaction_energy+D_interaction_alignment",
        "paired_mc_uncertainty": "normal 95% CI over independent target draws (SE=sd(ddof=1)/sqrt(D)) and paired bootstrap CI (2000 resamples, seed derived from frozen BOOT_SEED); draws shared across representations/arms",
        "six_prespecified_classification_pairs": [f"{a} vs {b}" for a, b in rc.READOUT_PAIRS],
        "teacher_construction_vs_equal_recoverability": "common_balanced is representation-balanced by construction; C1_planted/F1_planted are intentionally representation-favoring; teacher construction is not equal recoverability across representations",
        "conditional_mc_vs_participant_generalization": "MC uncertainty is conditional on frozen feature geometry, allocation manifests and fixed evaluation participants with independent synthetic target draws; it does not quantify generalization to new participants or real fMRI targets",
        "classification_separation": "This additive interaction audit is separate and does not alter the frozen R12H reversal classification.",
        "aggregate_by_grid": grids_out,
    }
    return rows, notes


def representation_interactions(by_grid_rep: dict[tuple[str, str], dict[str, Any]]):
    rows = []
    for grid, cfg in rc.GRIDS.items():
        reps = cfg["reps"]
        if len(reps) != 2:
            continue
        r1, r2 = reps[0], reps[1]
        if (grid, r1) not in by_grid_rep or (grid, r2) not in by_grid_rep:
            continue
        d1 = by_grid_rep[(grid, r1)]; d2 = by_grid_rep[(grid, r2)]
        conds = d1["conditions"]
        arms = d1["arms"]
        D = min(d1["n_draws"], d2["n_draws"])
        for ci, cname in enumerate(conds):
            base = _rowbasics(cname)
            for ai, arm in enumerate(arms):
                g1 = d1["G_nmse"][ci, :D, ai]
                g2 = d2["G_nmse"][ci, :D, ai]
                I = g2 - g1
                ge1 = d1["label_energy"]["N3"][ci, :D, ai] - d1["label_energy"]["N9"][ci, :D, ai]
                ge2 = d2["label_energy"]["N3"][ci, :D, ai] - d2["label_energy"]["N9"][ci, :D, ai]
                ga1 = d1["label_align"]["N3"][ci, :D, ai] - d1["label_align"]["N9"][ci, :D, ai]
                ga2 = d2["label_align"]["N3"][ci, :D, ai] - d2["label_align"]["N9"][ci, :D, ai]
                Ie = ge2 - ge1
                Ia = ga2 - ga1
                mu, s = float(I.mean()), float(I.std(ddof=1) / math.sqrt(D))
                rows.append({
                    "grid": grid, "rep_low": r1, "rep_high": r2, **base, "arm": arm,
                    "n_draws": int(D), "G_low_mean": float(g1.mean()),
                    "G_high_mean": float(g2.mean()), "I_nmse_mean": mu, "I_nmse_se": s,
                    "I_nmse_ci95_low": mu - Z95 * s, "I_nmse_ci95_high": mu + Z95 * s,
                    "I_energy_mean": float(Ie.mean()), "I_alignment_mean": float(Ia.mean()),
                    "I_closure": float(abs(mu - (Ie.mean() + Ia.mean()))),
                    "I_positive_frac": float(np.mean(I > 0)),
                })
    return rows


def main() -> int:
    import time as _time
    T_ANALYZE = _time.process_time()
    by = {}
    summary_rows = []; useful_rows = []; gains_rows = []; exp_rows = []; contrast_rows = []; rev_rows = []
    for grid, cfg in rc.GRIDS.items():
        for rep in cfg["reps"]:
            r = analyze_grid(grid, rep)
            by[(grid, rep)] = r
            summary_rows += r["summary_rows"]
            useful_rows += r["useful_rows"]
            gains_rows += r["gains_rows"]
            exp_rows += r["expected_rows"]
            contrast_rows += r["contrast_rows"]
            rev_rows += r["reversal_rows"]
            print(f"[analyze] {grid}/{rep} conds={len(r['conditions'])} draws={r['n_draws']} "
                  f"useful={int(sum(r['useful_map'].values()))}/{len(r['useful_map'])}", flush=True)
    # Add reference/test separation columns in reversal CSV by keeping grid field.
    inter_rows = representation_interactions(by)
    # Add representation interaction decomposition for primary/reference grids
    for row in inter_rows:
        grid = row["grid"]; r1 = row["rep_low"]; r2 = row["rep_high"]; cname = row["condition"]; arm = row["arm"]
        if (grid, r1) not in by or (grid, r2) not in by:
            continue
        d1 = by[(grid, r1)]; d2 = by[(grid, r2)]
        # Need raw per-draw label arrays for decomposition -> reload lazily cached? recompute from files only once
        # We store in by raw files? Instead calculate using private per_draw loads via cache.
    _write_csv(HERE / "R12H_METRICS_SUMMARY.csv", summary_rows)
    _write_csv(HERE / "R12H_USEFULNESS.csv", useful_rows)
    _write_csv(HERE / "R12H_ALLOCATION_GAINS.csv", gains_rows)
    _write_csv(HERE / "R12H_EXPECTED_RISK_LABELS.csv", exp_rows)
    _write_csv(HERE / "R12H_READOUT_CONTRASTS.csv", contrast_rows)
    _write_csv(HERE / "R12H_REVERSALS_PREFS.csv", rev_rows)
    _write_csv(HERE / "R12H_REPRESENTATION_INTERACTIONS.csv", inter_rows)

    # Derive primary-grid usefulness/reversal classification ingredients (frozen rules)
    def get_rows(grid, field, rep=None):
        out = []
        for (g, r), rr in by.items():
            if g != grid:
                continue
            if rep is not None and r != rep:
                continue
            out += rr[field]
        return out
    primary_rev = get_rows("primary", "reversal_rows")
    primary_useful = get_rows("primary", "useful_rows")
    reference_rev = get_rows("reference", "reversal_rows")
    # Build reference reversal lookup: (rep, condition, arm_a, arm_b)
    ref_map = {(r["rep"], r["condition"], r["arm_a"], r["arm_b"]): r for r in reference_rev}
    test_rev_lookup = {(r["rep"], r["condition"], r["arm_a"], r["arm_b"]): r for r in primary_rev}
    useful_lookup = {(r["rep"], r["condition"], r["arm"]): bool(r["useful"]) for r in primary_useful}
    # Additive R12H-R interpretation audit (separate from frozen classification)
    inter_rows, inter_notes = interaction_audit(by, useful_lookup, set(rc.PRIMARY_COND_NAMES))
    _write_csv(HERE / "R12H_R_INTERACTION_AUDIT.csv", inter_rows)
    rc.write_json(HERE / "R12H_R_INTERACTION_AUDIT.json", {**inter_notes, "rows": inter_rows})
    primary_conditions = set(rc.PRIMARY_COND_NAMES)
    useful_pair_cells = []
    expected_reversals = []
    R_useful = []
    R_nonuseful = []
    for key, r in ref_map.items():
        rep, cname, a, b = key
        if cname not in primary_conditions:
            continue
        ua = useful_lookup.get((rep, cname, a), False)
        ub = useful_lookup.get((rep, cname, b), False)
        if ua and ub:
            useful_pair_cells.append({"rep": rep, "condition": cname, "arm_a": a, "arm_b": b})
        if r["expected_reversal"]:
            tr = test_rev_lookup.get(key, {})
            item = {
                "rep": rep, "condition": cname, "teacher": r["teacher"],
                "mapping": r["mapping"], "residual": r["residual"],
                "snr_stratum": r["snr_stratum"], "arm_a": a, "arm_b": b,
                "G_a_ref_mean": r["G_a_mean"], "G_b_ref_mean": r["G_b_mean"],
                "G_diff_boot_ci_low": r["G_diff_ci95_boot_low"],
                "G_diff_boot_ci_high": r["G_diff_ci95_boot_high"],
                "preferred_label_a": r["preferred_label_a"],
                "preferred_label_b": r["preferred_label_b"],
                "regret_a_to_b": r["regret_a_to_b"], "regret_b_to_a": r["regret_b_to_a"],
                "useful_a": bool(ua), "useful_b": bool(ub),
                "finite_reversal_rate_test": float(tr.get("sign_reversal_rate", float("nan"))),
                "finite_preference_disagreement_test": float(tr.get("preference_disagreement_rate", float("nan"))),
            }
            expected_reversals.append(item)
            if ua and ub:
                R_useful.append(item)
            else:
                R_nonuseful.append(item)
    n_useful_pair_cells = len(useful_pair_cells)
    classification = None
    if n_useful_pair_cells == 0:
        classification = "INCONCLUSIVE_NO_DEMONSTRABLY_USEFUL_CELLS"
    elif len(R_useful) == 0:
        classification = ("REVERSALS_WEAK_SIGNAL_RESTRICTED" if len(R_nonuseful) > 0
                          else "INCONCLUSIVE_NO_EXPECTED_READOUT_REVERSALS")
    else:
        all_planted = all(x["teacher"] in ("C1_planted", "F1_planted") for x in R_useful)
        common_persist = any(
            x["teacher"] == "common_balanced"
            and np.isfinite(x["finite_reversal_rate_test"])
            and x["finite_reversal_rate_test"] >= rc.FINITE_REVERSAL_RATE_MIN
            for x in R_useful
        )
        if all_planted and len(R_useful) > 0:
            classification = "REVERSALS_TEACHER_DEPENDENT"
        elif len(R_useful) >= rc.USEFUL_MIN_CELLS and common_persist:
            classification = "REVERSALS_PERSIST_UNDER_USEFUL_PREDICTION"
        else:
            classification = "INCONCLUSIVE_MIXED_OR_LOW_PERSISTENCE"
    # Regret summary across primary reference cells
    regrets = [(x["regret_a_to_b"], x["regret_b_to_a"]) for x in expected_reversals]
    all_ref = [r for r in rev_rows if r["grid"] == "reference"]
    all_ref_regrets = [(float(r["regret_a_to_b"]), float(r["regret_b_to_a"])) for r in all_ref]
    summary = {
        "schema": "icme-r12h-analysis-summary-v1", "stage": rc.STAGE,
        "created_utc": rc.now_utc(),
        "counts": {
            "primary_conditions": len(rc.PRIMARY_COND_NAMES),
            "sensitivity_conditions": len(rc.SENSITIVITY_COND_NAMES),
            "primary_draws": rc.D_PRIMARY, "sensitivity_draws": rc.D_SENSITIVITY,
            "reference_draws": rc.D_REFERENCE,
            "n_readout_pairs": len(rc.READOUT_PAIRS),
            "n_useful_pair_cells_primary": n_useful_pair_cells,
            "n_expected_reversals_primary_reference": len(expected_reversals),
            "n_expected_reversals_useful": len(R_useful),
            "n_expected_reversals_nonuseful": len(R_nonuseful),
        },
        "classification_inputs": {
            "useful_pair_cells": useful_pair_cells[:200],
            "expected_reversals": expected_reversals[:400],
            "R_useful": R_useful[:400],
            "R_nonuseful": R_nonuseful[:400],
            "mean_regret_a_to_b": float(np.mean([x[0] for x in regrets])) if regrets else 0.0,
            "max_regret_a_to_b": float(np.max([x[0] for x in regrets])) if regrets else 0.0,
            "mean_regret_b_to_a": float(np.mean([x[1] for x in regrets])) if regrets else 0.0,
            "max_regret_b_to_a": float(np.max([x[1] for x in regrets])) if regrets else 0.0,
            "all_reference_cells_mean_regret_a_to_b": float(np.mean([x[0] for x in all_ref_regrets])) if all_ref_regrets else 0.0,
            "all_reference_cells_max_regret_a_to_b": float(np.max([x[0] for x in all_ref_regrets])) if all_ref_regrets else 0.0,
            "all_reference_cells_mean_regret_b_to_a": float(np.mean([x[1] for x in all_ref_regrets])) if all_ref_regrets else 0.0,
            "all_reference_cells_max_regret_b_to_a": float(np.max([x[1] for x in all_ref_regrets])) if all_ref_regrets else 0.0,
            "all_reference_cells_preference_mismatch": int(sum(1 for r in all_ref if int(r["preferred_label_mismatch"]))),
            "classification_rule_result": classification,
            "useful_min_cells": rc.USEFUL_MIN_CELLS,
            "finite_reversal_rate_min": rc.FINITE_REVERSAL_RATE_MIN,
        },
        "max_closure_note": "Per-draw label aggregates are stored float32; public CSV closures are checked against 1e-5 while engine/direct closure checks use <=1e-8.",
        "public_files": [
            "R12H_METRICS_SUMMARY.csv", "R12H_USEFULNESS.csv",
            "R12H_ALLOCATION_GAINS.csv", "R12H_EXPECTED_RISK_LABELS.csv",
            "R12H_READOUT_CONTRASTS.csv", "R12H_REVERSALS_PREFS.csv",
            "R12H_REPRESENTATION_INTERACTIONS.csv",
            "R12H_R_INTERACTION_AUDIT.csv", "R12H_R_INTERACTION_AUDIT.json",
        ],
    }
    rc.write_json(HERE / "R12H_ANALYSIS_SUMMARY.json", summary)
    rc.append_resource_event("analyze", {"cpu_s": float(__import__("time").process_time() - T_ANALYZE)})
    print("[analyze] classification rule result:", classification)
    print("[analyze] useful pair cells", n_useful_pair_cells, "expected reversals",
          len(expected_reversals), "R_useful", len(R_useful), "R_nonuseful", len(R_nonuseful))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

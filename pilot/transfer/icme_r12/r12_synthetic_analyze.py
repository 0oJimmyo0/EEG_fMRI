#!/usr/bin/env python3
"""ICME-R12C post-execution aggregation and predeclared decision inputs."""
from __future__ import annotations

import csv
import json
import math
import pathlib
import sys
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12_common as rc  # noqa: E402
import r12_synthetic as syn  # noqa: E402

Z95 = 1.959963984540054
T975_12 = 2.1788128296634177


def _summary(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    n = int(x.size)
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    return {
        "n": n, "mean": mean, "sd_sample": sd, "se": se,
        "ci95_low": mean - Z95 * se if n > 1 else float("nan"),
        "ci95_high": mean + Z95 * se if n > 1 else float("nan"),
        "min": float(np.min(x)), "max": float(np.max(x)),
    }


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _load_private(kind: str, name: str, base: pathlib.Path):
    with np.load(base / f"{kind}_{name}_private.npz", allow_pickle=True) as z:
        return {
            "metrics": np.asarray(z["metrics"], dtype=np.float64),
            "diag": np.asarray(z["diag"], dtype=np.float64),
            "arms": [str(x) for x in z["arms"].tolist()],
            "metric_keys": [str(x) for x in z["metric_keys"].tolist()],
            "diag_keys": [str(x) for x in z["diag_keys"].tolist()],
            "max_closure": float(z["max_closure"]),
        }


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _bootstrap_abs_diff(pair_data: list[dict[str, Any]], arm_a: str, arm_b: str,
                        arms: list[str], seed: int = rc.BOOTSTRAP_SEED,
                        n_boot: int = 10000) -> dict[str, Any]:
    """Paired bootstrap over rep index of H(arm_a) - H(arm_b), H=mean_pairs |mean I|."""
    ai = arms.index(arm_a); bi = arms.index(arm_b)
    rng = np.random.default_rng(seed)
    acc = np.zeros(n_boot, dtype=np.float64)
    for pd in pair_data:
        I = pd["I"]  # (R, A) participant-mean per rep
        R = I.shape[0]
        idx = rng.integers(0, R, size=(n_boot, R))
        va = I[:, ai][idx].mean(axis=1)
        vb = I[:, bi][idx].mean(axis=1)
        acc += (np.abs(va) - np.abs(vb)) / float(len(pair_data))
    lo = float(np.percentile(acc, 2.5)); hi = float(np.percentile(acc, 97.5))
    return {"diff_mean_boot": float(np.mean(acc)), "ci95_low": lo, "ci95_high": hi,
            "n_boot": n_boot, "seed": seed}


def main() -> int:
    base = rc.PRIV / "synthetic"
    out_dir = HERE
    arms_ref = None
    metric_keys_ref = None
    null: dict[str, dict[str, Any]] = {}
    known: dict[str, dict[str, Any]] = {}
    for scen in syn.NULL_SCENARIOS:
        d = _load_private("null", scen["name"], base)
        null[scen["name"]] = d
        arms_ref = d["arms"] if arms_ref is None else arms_ref
        metric_keys_ref = d["metric_keys"] if metric_keys_ref is None else metric_keys_ref
        if d["arms"] != arms_ref or d["metric_keys"] != metric_keys_ref:
            raise RuntimeError("arm/metric ordering mismatch across shards")
    for scen in syn.KNOWN_SCENARIOS:
        d = _load_private("known", scen["name"], base)
        known[scen["name"]] = d
        if d["arms"] != arms_ref or d["metric_keys"] != metric_keys_ref:
            raise RuntimeError("known arm/metric ordering mismatch")
    arms = arms_ref
    ai = {a: i for i, a in enumerate(arms)}
    MI = {k: i for i, k in enumerate(metric_keys_ref)}
    # Metric key aliases
    idx_nmse, idx_energy, idx_align, idx_zero = MI["nmse"], MI["energy_nmse"], MI["alignment_nmse"], MI["zero_nmse"]

    # ---------------- Null energy / absolute validity tables ----------------
    energy_rows = []
    null_pm: dict[str, np.ndarray] = {}
    for scen in syn.NULL_SCENARIOS:
        name = scen["name"]
        d = null[name]
        # participant mean per rep, allocation, arm, metric
        pm = d["metrics"].mean(axis=3)  # (R,2,A,6)
        null_pm[name] = pm
        for ai_alloc, alloc in enumerate(("N3", "N9")):
            for arm in arms:
                a = ai[arm]
                row = {"scenario": name, "group": scen["group"], "p": scen["p"],
                       "spectrum": scen["spectrum"], "shift": scen["shift"], "phi_x": scen["phi_x"],
                       "phi_y": scen["phi_y"], "allocation": alloc, "arm": arm}
                for mname in ("nmse", "energy_nmse", "alignment_nmse", "zero_nmse", "pearson_r", "r2_eval"):
                    s = _summary(pm[:, ai_alloc, a, MI[mname]])
                    row[f"{mname}_mean"] = s["mean"]
                    row[f"{mname}_se"] = s["se"]
                    row[f"{mname}_ci_low"] = s["ci95_low"]
                    row[f"{mname}_ci_high"] = s["ci95_high"]
                row["energy_minus_zero_mean"] = float(np.mean(pm[:, ai_alloc, a, idx_energy] + pm[:, ai_alloc, a, idx_align]))
                row["K_exact_mean"] = float(np.mean(d["diag"][:, ai_alloc, a, 1]))
                row["K_train_mean"] = float(np.mean(d["diag"][:, ai_alloc, a, 0]))
                row["K_train_se"] = _summary(d["diag"][:, ai_alloc, a, 0])["se"]
                row["effective_df_mean"] = float(np.mean(d["diag"][:, ai_alloc, a, 2]))
                row["alpha_norm_mean"] = float(np.mean(d["diag"][:, ai_alloc, a, 3]))
                row["n_reps"] = int(pm.shape[0])
                energy_rows.append(row)
    _write_csv(out_dir / "R12C_NULL_ENERGY.csv", energy_rows)

    # ---------------- Null interactions + per-rep significance / reversal ----------------
    pair_rows = []
    pair_data_by_pair = []
    # Aggregate null significant rate and sign-positive rate per arm (across all pairs)
    sig_rate_collect: dict[str, list[float]] = {a: [] for a in arms}
    sign_pos_collect: dict[str, list[float]] = {a: [] for a in arms}
    reversal_collect: dict[str, list[float]] = {a: [] for a in arms}
    H_component_collect: dict[str, list[float]] = {a: [] for a in arms}
    pair_data = []
    for rname, refname in syn.PRIMARY_PAIRS:
        dr = null[rname]; df = null[refname]
        if dr["metrics"].shape[0] != df["metrics"].shape[0]:
            raise RuntimeError("paired scenario rep count mismatch")
        R = dr["metrics"].shape[0]
        # participant-level arrays: G_r per participant per rep per arm
        G_r_part = dr["metrics"][:, 0, :, :, idx_nmse] - dr["metrics"][:, 1, :, :, idx_nmse]  # (R,A,13)
        G_ref_part = df["metrics"][:, 0, :, :, idx_nmse] - df["metrics"][:, 1, :, :, idx_nmse]
        I_part = G_r_part - G_ref_part  # (R,A,13)
        I_rep = I_part.mean(axis=2)  # (R,A)
        E_r_part = dr["metrics"][:, 0, :, :, idx_energy] - dr["metrics"][:, 1, :, :, idx_energy]
        E_ref_part = df["metrics"][:, 0, :, :, idx_energy] - df["metrics"][:, 1, :, :, idx_energy]
        I_E_part = E_r_part - E_ref_part
        A_r_part = dr["metrics"][:, 0, :, :, idx_align] - dr["metrics"][:, 1, :, :, idx_align]
        A_ref_part = df["metrics"][:, 0, :, :, idx_align] - df["metrics"][:, 1, :, :, idx_align]
        I_A_part = A_r_part - A_ref_part
        G_r_rep = G_r_part.mean(axis=2); G_ref_rep = G_ref_part.mean(axis=2)
        pair_data.append({"r": rname, "ref": refname, "I": I_rep,
                          "I_E": I_E_part.mean(axis=2), "I_A": I_A_part.mean(axis=2),
                          "G_r": G_r_rep, "G_ref": G_ref_rep,
                          "I_part": I_part})
        for arm in arms:
            a = ai[arm]
            sI = _summary(I_rep[:, a])
            sG = _summary(G_r_rep[:, a])
            sGE = _summary((dr["metrics"][:, 0, a, :, idx_energy] - dr["metrics"][:, 1, a, :, idx_energy]).mean(axis=1))
            sGA = _summary((dr["metrics"][:, 0, a, :, idx_align] - dr["metrics"][:, 1, a, :, idx_align]).mean(axis=1))
            # per-rep participant-level t significance for I
            ip = I_part[:, a, :]
            m = ip.mean(axis=1)
            sd = ip.std(axis=1, ddof=1)
            se = sd / math.sqrt(ip.shape[1])
            sig = (np.abs(m) > T975_12 * se) & (se > 0)
            sig_rate = float(np.mean(sig))
            sig_rate_collect[arm].append(sig_rate)
            sign_pos = float(np.mean(I_rep[:, a] > 0))
            sign_pos_collect[arm].append(sign_pos)
            rev = float(np.mean(np.sign(I_rep[:, a]) != np.sign(I_rep[:, ai["A_tuned_ridge"]])))
            reversal_collect[arm].append(rev)
            H_component_collect[arm].append(abs(sI["mean"]))
            pair_rows.append({
                "pair": f"{rname}_minus_{refname}", "scenario_r": rname, "scenario_ref": refname, "arm": arm,
                "I_mean": sI["mean"], "I_se": sI["se"], "I_ci_low": sI["ci95_low"], "I_ci_high": sI["ci95_high"],
                "I_energy_mean": float(np.mean(I_E_part[:, a, :].mean(axis=1))),
                "I_alignment_mean": float(np.mean(I_A_part[:, a, :].mean(axis=1))),
                "I_sign_positive_fraction": sign_pos,
                "I_per_rep_participant_t_sig_rate": sig_rate,
                "sign_reversal_rate_vs_A": rev,
                "G_r_mean": sG["mean"], "G_r_ci_low": sG["ci95_low"], "G_r_ci_high": sG["ci95_high"],
                "G_r_energy_mean": sGE["mean"], "G_r_alignment_mean": sGA["mean"],
                "G_ref_mean": float(np.mean(G_ref_rep[:, a])),
                "n_reps": int(R), "scenario_group": dr["metrics"].shape[0],
            })
    _write_csv(out_dir / "R12C_NULL_INTERACTIONS.csv", pair_rows)

    # G bias per scenario/arm
    G_rows = []
    for scen in syn.NULL_SCENARIOS:
        name = scen["name"]; pm = null_pm[name]
        G_rep = pm[:, 0, :, idx_nmse] - pm[:, 1, :, idx_nmse]  # (R,A)
        G_energy_rep = pm[:, 0, :, idx_energy] - pm[:, 1, :, idx_energy]
        G_align_rep = pm[:, 0, :, idx_align] - pm[:, 1, :, idx_align]
        for arm in arms:
            a = ai[arm]
            s = _summary(G_rep[:, a]); se = _summary(G_energy_rep[:, a]); sa = _summary(G_align_rep[:, a])
            G_rows.append({"scenario": name, "arm": arm,
                           "G_mean": s["mean"], "G_se": s["se"], "G_ci_low": s["ci95_low"], "G_ci_high": s["ci95_high"],
                           "G_energy_mean": se["mean"], "G_alignment_mean": sa["mean"],
                           "abs_G_mean": abs(s["mean"])})
    _write_csv(out_dir / "R12C_NULL_G.csv", G_rows)

    # ---------------- Train-only diagnostic validation ----------------
    fixed_arms = [a for a in arms if a != "A_tuned_ridge"]
    # Compare realized mean energy vs analytic K_exact for iid-target scenarios, fixed arms.
    analytic_cells = []
    for scen in syn.NULL_SCENARIOS:
        if scen["group"] != "iid":
            continue
        name = scen["name"]; d = null[name]
        for ai_alloc, alloc in enumerate(("N3", "N9")):
            for arm in fixed_arms:
                a = ai[arm]
                obs = d["metrics"][:, ai_alloc, a, :, idx_energy].mean(axis=1)  # per-rep participant mean
                pred = d["diag"][:, ai_alloc, a, 1]
                so = _summary(obs); sp = _summary(pred)
                rel = (so["mean"] - sp["mean"]) / max(abs(sp["mean"]), 1e-30)
                tol = max(0.05 * abs(sp["mean"]), 3.0 * so["se"])
                analytic_cells.append({
                    "scenario": name, "allocation": alloc, "arm": arm,
                    "observed_mean": so["mean"], "observed_se": so["se"], "predicted_K_exact_mean": sp["mean"],
                    "predicted_K_train_mean": float(np.mean(d["diag"][:, ai_alloc, a, 0])),
                    "relative_error": rel, "within_tolerance": bool(abs(so["mean"] - sp["mean"]) <= tol),
                })
    # Correlated target ratio
    corr_cells = []
    for scen in syn.NULL_SCENARIOS:
        if scen["group"] != "ar":
            continue
        name = scen["name"]; d = null[name]
        for ai_alloc, alloc in enumerate(("N3", "N9")):
            for arm in fixed_arms:
                a = ai[arm]
                obs = float(np.mean(d["metrics"][:, ai_alloc, a, :, idx_energy]))
                pred = float(np.mean(d["diag"][:, ai_alloc, a, 1]))
                corr_cells.append({"scenario": name, "allocation": alloc, "arm": arm,
                                   "observed_mean": obs, "predicted_K_exact_mean": pred,
                                   "temporal_ratio": obs / max(pred, 1e-30)})
    # Rank/calibration across all fixed-arm null cells.
    cell_obs = []; cell_ktrain = []; cell_kexact = []
    for scen in syn.NULL_SCENARIOS:
        name = scen["name"]; d = null[name]
        for ai_alloc in (0, 1):
            for arm in fixed_arms:
                a = ai[arm]
                cell_obs.append(float(np.mean(d["metrics"][:, ai_alloc, a, :, idx_energy])))
                cell_ktrain.append(float(np.mean(d["diag"][:, ai_alloc, a, 0])))
                cell_kexact.append(float(np.mean(d["diag"][:, ai_alloc, a, 1])))
    cell_obs = np.array(cell_obs); cell_ktrain = np.array(cell_ktrain); cell_kexact = np.array(cell_kexact)
    diag_validation = {
        "spearman_K_train_vs_observed_energy_fixed_arms_all_null": _spearman(cell_ktrain, cell_obs),
        "pearson_K_train_vs_observed_energy_fixed_arms_all_null": _pearson(cell_ktrain, cell_obs),
        "spearman_K_exact_vs_observed_energy_fixed_arms_all_null": _spearman(cell_kexact, cell_obs),
        "pearson_K_exact_vs_observed_energy_fixed_arms_all_null": _pearson(cell_kexact, cell_obs),
        "calibration_ratio_observed_over_K_train_median": float(np.median(cell_obs / np.maximum(cell_ktrain, 1e-30))),
        "calibration_ratio_observed_over_K_exact_median": float(np.median(cell_obs / np.maximum(cell_kexact, 1e-30))),
        "iid_analytic_cells_total": len(analytic_cells),
        "iid_analytic_cells_within_tolerance": int(sum(c["within_tolerance"] for c in analytic_cells)),
        "iid_analytic_pass_fraction": float(np.mean([c["within_tolerance"] for c in analytic_cells])),
        "iid_cells": analytic_cells,
        "correlated_cells": corr_cells,
        "correlated_ratio_median": float(np.median([c["temporal_ratio"] for c in corr_cells])) if corr_cells else float("nan"),
        "correlated_ratio_min": float(np.min([c["temporal_ratio"] for c in corr_cells])) if corr_cells else float("nan"),
        "correlated_ratio_max": float(np.max([c["temporal_ratio"] for c in corr_cells])) if corr_cells else float("nan"),
    }
    # NEC realized energy matching across scenarios/allocs (iid + all)
    nec_energy_by_cell = {}
    for scen in syn.NULL_SCENARIOS:
        name = scen["name"]; d = null[name]
        for ai_alloc, alloc in enumerate(("N3", "N9")):
            nec_energy_by_cell[f"{name}|{alloc}"] = float(np.mean(d["metrics"][:, ai_alloc, ai["NEC_0.05"], :, idx_energy]))
    diag_validation["NEC_005_mean_energy_min"] = float(min(nec_energy_by_cell.values()))
    diag_validation["NEC_005_mean_energy_max"] = float(max(nec_energy_by_cell.values()))
    diag_validation["NEC_005_mean_energy_max_over_min"] = float(max(nec_energy_by_cell.values()) / max(min(nec_energy_by_cell.values()), 1e-30))
    diag_validation["NEC_005_mean_energy_by_cell"] = nec_energy_by_cell

    # ---------------- H_null and mitigation decision inputs ----------------
    H_null = {arm: float(np.mean(H_component_collect[arm])) for arm in arms}
    G_abs_scen = {arm: float(np.mean([abs(r["G_mean"]) for r in G_rows if r["arm"] == arm])) for arm in arms}
    sig_rate = {arm: float(np.mean(sig_rate_collect[arm])) for arm in arms}
    sign_pos = {arm: float(np.mean(sign_pos_collect[arm])) for arm in arms}
    reversal = {arm: float(np.mean(reversal_collect[arm])) for arm in arms}
    primary = "NEC_0.05"
    comparisons = {}
    for comp in ("A_tuned_ridge", "fixed_df_0.01", "fixed_df_0.05", "fixed_norm_100"):
        # Clamp small threshold as predeclared.
        Hc = H_null[comp]; Hn = H_null[primary]
        boot = _bootstrap_abs_diff(pair_data, primary, comp, arms)
        if Hc <= 0.001:
            reduction_ok = bool(Hn <= 0.001)
        else:
            reduction_ok = bool((Hn <= 0.5 * Hc) and (boot["ci95_high"] < 0.0))
        g_reduced = bool(G_abs_scen[primary] < G_abs_scen[comp])
        sig_reduced = bool(sig_rate[primary] <= 0.5 * sig_rate[comp])
        all_req = bool(reduction_ok and g_reduced and sig_reduced)
        comparisons[comp] = {
            "H_NEC": Hn, "H_comp": Hc, "ratio_H_NEC_over_comp": Hn / max(Hc, 1e-30),
            "difference": Hn - Hc, "bootstrap_diff": boot,
            "criterion_point_ratio_le_0.5": bool(Hn <= 0.5 * Hc),
            "criterion_boot_ci_upper_lt_0": bool(boot["ci95_high"] < 0.0),
            "criterion_H_reduction_or_nearzero_absolute": reduction_ok,
            "criterion_met": all_req,
            "G_abs_mean_NEC": G_abs_scen[primary], "G_abs_mean_comp": G_abs_scen[comp],
            "G_abs_reduced": g_reduced,
            "null_sig_rate_NEC": sig_rate[primary], "null_sig_rate_comp": sig_rate[comp],
            "null_sig_rate_reduction_fraction": float(1.0 - sig_rate[primary] / max(sig_rate[comp], 1e-30)),
            "null_sig_rate_reduced_50pct": sig_reduced,
            "sign_reversal_rate_NEC_vs_A": reversal[primary],
            "sign_reversal_rate_comp_vs_A": reversal[comp],
        }
    null_mitigation_pass_all = all(comparisons[c]["criterion_met"] for c in ("A_tuned_ridge", "fixed_df_0.01", "fixed_df_0.05"))
    null_mitigation = {
        "H_null_abs_mean_pair_interaction": H_null,
        "G_abs_mean_scenario": G_abs_scen,
        "null_per_rep_participant_t_sig_rate": sig_rate,
        "sign_positive_fraction": sign_pos,
        "sign_reversal_rate_vs_A": reversal,
        "comparisons": comparisons,
        "null_mitigation_pass_all_three_comparators": bool(null_mitigation_pass_all),
    }

    # ---------------- Known-signal analysis ----------------
    known_rows = []
    known_pm: dict[str, np.ndarray] = {}
    for scen in syn.KNOWN_SCENARIOS:
        name = scen["name"]; d = known[name]
        # shape (R,SNR,2alloc,A,6) participant mean
        pm = d["metrics"].mean(axis=4)
        known_pm[name] = pm
        R, nS, nA, nArms, _ = pm.shape
        imp = pm[..., idx_zero] - pm[..., idx_nmse]  # (R,S,2,A)
        for si, snr in enumerate(rc.SYNTH_KNOWN_SNRS):
            for ai_alloc, alloc in enumerate(("N3", "N9")):
                for arm in arms:
                    a = ai[arm]
                    s = _summary(imp[:, si, ai_alloc, a])
                    row = {
                        "scenario": name, "snr_variance_ratio": snr, "allocation": alloc, "arm": arm,
                        "improvement_mean": s["mean"], "improvement_se": s["se"],
                        "improvement_ci_low": s["ci95_low"], "improvement_ci_high": s["ci95_high"],
                        "positive_rep_fraction": float(np.mean(imp[:, si, ai_alloc, a] > 0)),
                        "nmse_mean": float(np.mean(pm[:, si, ai_alloc, a, idx_nmse])),
                        "energy_mean": float(np.mean(pm[:, si, ai_alloc, a, idx_energy])),
                        "alignment_mean": float(np.mean(pm[:, si, ai_alloc, a, idx_align])),
                        "zero_nmse_mean": float(np.mean(pm[:, si, ai_alloc, a, idx_zero])),
                        "n_reps": int(R),
                    }
                    known_rows.append(row)
    _write_csv(out_dir / "R12C_KNOWN_SIGNAL.csv", known_rows)

    # Pooled known-signal summaries over allocations (combine per-rep average over N3/N9)
    known_decision = {}
    for scen in syn.KNOWN_SCENARIOS:
        name = scen["name"]; pm = known_pm[name]
        imp_alloc_avg = (pm[..., idx_zero] - pm[..., idx_nmse]).mean(axis=2)  # (R,S,A)
        known_decision[name] = {}
        for si, snr in enumerate(rc.SYNTH_KNOWN_SNRS):
            known_decision[name][str(snr)] = {}
            for arm in arms:
                s = _summary(imp_alloc_avg[:, si, ai[arm]])
                known_decision[name][str(snr)][arm] = {"mean": s["mean"], "se": s["se"],
                                                       "ci95_low": s["ci95_low"], "ci95_high": s["ci95_high"]}
    # preservation criteria
    nec = "NEC_0.05"; A = "A_tuned_ridge"
    p1 = {}
    for scen in syn.KNOWN_SCENARIOS:
        name = scen["name"]
        v = known_decision[name]["8.0"][nec]
        p1[name] = {"mean_imp": v["mean"], "ci95_low": v["ci95_low"],
                    "positive_sig": bool(v["ci95_low"] > 0.0)}
    retention = {}
    for snr in (0.5, 2.0, 8.0, 0.1):
        num = sum(known_decision[s["name"]][str(snr)][nec]["mean"] for s in syn.KNOWN_SCENARIOS)
        den = sum(known_decision[s["name"]][str(snr)][A]["mean"] for s in syn.KNOWN_SCENARIOS)
        retention[str(snr)] = {"pooled_Imp_NEC": float(num), "pooled_Imp_A": float(den),
                               "retention_ratio": float(num / den) if abs(den) > 1e-30 else float("nan")}
    energy_nec = {}
    for s in syn.KNOWN_SCENARIOS:
        name = s["name"]; pm = known_pm[name]
        energy_nec[name] = float(np.mean(pm[:, :, :, ai[nec], idx_energy]))
    neg_nec_while_A_pos = {}
    for s in syn.KNOWN_SCENARIOS:
        name = s["name"]; pm = known_pm[name]
        imp = (pm[..., idx_zero] - pm[..., idx_nmse]).mean(axis=2)
        for si, snr in enumerate(rc.SYNTH_KNOWN_SNRS):
            a_s = _summary(imp[:, si, ai[A]]); n_s = _summary(imp[:, si, ai[nec]])
            if a_s["mean"] > 0 and n_s["ci95_high"] < 0:
                neg_nec_while_A_pos[f"{name}|{snr}"] = {"A": a_s, "NEC": n_s}
    p1_ok = all(v["positive_sig"] for v in p1.values())
    p2_ok = bool(retention["0.5"]["retention_ratio"] >= 0.75 and retention["2.0"]["retention_ratio"] >= 0.75)
    p3_ok = all(v > 1e-6 for v in energy_nec.values())
    p4_ok = len(neg_nec_while_A_pos) == 0
    preservation = {
        "criterion_SNR8_positive_every_scenario": {"pass": bool(p1_ok), "detail": p1},
        "criterion_retention_ge_0.75_at_SNR_0.5_and_2.0": {"pass": p2_ok, "retention": retention},
        "criterion_energy_gt_1e-6": {"pass": bool(p3_ok), "mean_energy": energy_nec},
        "criterion_no_negative_NEC_when_A_positive": {"pass": bool(p4_ok), "cells": neg_nec_while_A_pos},
        "known_signal_preservation_pass": bool(p1_ok and p2_ok and p3_ok and p4_ok),
    }

    # Add descriptive (non-gating) separation of iid vs correlated rank validation.
    diag_validation["spearman_K_exact_iid_cells_descriptive"] = _spearman(
        [c["predicted_K_exact_mean"] for c in analytic_cells], [c["observed_mean"] for c in analytic_cells])
    diag_validation["spearman_K_train_iid_cells_descriptive"] = _spearman(
        [c["predicted_K_train_mean"] for c in analytic_cells], [c["observed_mean"] for c in analytic_cells])
    diag_validation["spearman_K_train_correlated_cells_descriptive"] = _spearman(
        [c["predicted_K_exact_mean"] for c in corr_cells], [c["observed_mean"] for c in corr_cells])
    analytic_formula_ok = bool(diag_validation["iid_analytic_pass_fraction"] >= 0.95)
    diag_ok = bool(diag_validation["spearman_K_train_vs_observed_energy_fixed_arms_all_null"] >= 0.8)
    analytic_ok = bool(analytic_formula_ok and diag_ok)
    # Criteria as predeclared: analytic within 5% or 3SE; diagnostic rank >=0.80 pooled fixed-arm cells.
    # Both are required for the 'diagnostic validation succeeds' branch.

    if null_mitigation_pass_all and preservation["known_signal_preservation_pass"]:
        label = "MITIGATION_SUPPORTED"
    elif null_mitigation_pass_all and not preservation["known_signal_preservation_pass"]:
        label = "NULL_CONTROL_TRADEOFF"
    elif (not null_mitigation_pass_all) and analytic_ok and diag_ok:
        label = "DIAGNOSTIC_VALID_BUT_CONTROL_INSUFFICIENT"
    else:
        label = "NOT_SUPPORTED"

    summary = {
        "schema": "icme-r12c-synthetic-summary-v1",
        "stage": "ICME-R12C",
        "created_utc": rc.now_utc(),
        "arms": arms,
        "metric_keys": metric_keys_ref,
        "null_reps_per_scenario": int(next(iter(null.values()))["metrics"].shape[0]),
        "known_reps_per_scenario_per_snr": int(next(iter(known.values()))["metrics"].shape[0]),
        "known_snr_levels": list(rc.SYNTH_KNOWN_SNRS),
        "max_closure_null": float(max(v["max_closure"] for v in null.values())),
        "max_closure_known": float(max(v["max_closure"] for v in known.values())),
        "diagnostic_validation": diag_validation,
        "diagnostic_validation_pass_spearman_ge_0.8": diag_ok,
        "analytic_formula_iid_validation_pass": analytic_formula_ok,
        "analytic_validation_pass": analytic_ok,
        "null_mitigation": null_mitigation,
        "known_signal_decision": known_decision,
        "known_signal_preservation": preservation,
        "synthetic_decision_label": label,
    }
    rc.write_json(out_dir / "R12C_SYNTHETIC_SUMMARY.json", summary)
    print(json.dumps({
        "label": label,
        "analytic_pass_fraction": diag_validation["iid_analytic_pass_fraction"],
        "spearman_K_train": diag_validation["spearman_K_train_vs_observed_energy_fixed_arms_all_null"],
        "corr_ratio_median": diag_validation["correlated_ratio_median"],
        "H_null": H_null,
        "null_mitigation_pass": null_mitigation_pass_all,
        "preservation_pass": preservation["known_signal_preservation_pass"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

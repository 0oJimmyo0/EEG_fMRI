"""ICME-R2B-R4 E6: practical allocation-efficiency analysis.

Uses existing compatible full-budget P6-B1/P6-C matrices (public condition
summaries) and private P6-B1 scoring arrays for paired participant-level
uncertainty of marginal gains. Reports complete grids without selective
omission, observed conditions only, no extrapolation or financial claims.

Writes ALLOCATION_EFFICIENCY.csv, appends E6 rows to METRIC_AGREEMENT.csv,
and writes an E6 verification receipt.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
BOOTSTRAP_SEED = 20261222
BOOTSTRAP_RESAMPLES = 10000

FIELDS = [
    "record_type", "source_stage", "contract_id", "group", "representation", "variant", "arm",
    "pca_rank", "budget", "n_participants", "metric_primary",
    "nmse_mean", "raw_mse_mean", "pearson_r_mean", "r2_eval_mean", "bias_mean",
    "prediction_variance_mean", "target_variance_mean",
    "marginal_N3_to_N6_nmse", "marginal_N6_to_N9_nmse", "marginal_N3_to_N9_nmse",
    "marginal_N3_to_N6_nmse_sd_participant", "marginal_N6_to_N9_nmse_sd_participant",
    "marginal_N3_to_N6_nmse_ci95_low", "marginal_N3_to_N6_nmse_ci95_high",
    "marginal_N6_to_N9_nmse_ci95_low", "marginal_N6_to_N9_nmse_ci95_high",
    "marginal_N3_to_N6_negative_participants", "marginal_N6_to_N9_negative_participants",
    "marginal_return_asymmetry_N3N6_minus_N6N9",
    "marginal_B360_to_B720_nmse", "marginal_B720_to_B1440_nmse",
    "marginal_B360_to_B720_nmse_sd_participant", "marginal_B720_to_B1440_nmse_sd_participant",
    "marginal_budget_asymmetry_B360B720_minus_B720B1440",
    "advantage_vs_C1_nmse", "advantage_vs_C1_pearson_r", "advantage_vs_C1_r2_eval",
    "rank_nmse_within_context", "n_variants_in_context",
    "rank_change_vs_N3", "rank_change_vs_B360",
    "marginal_N3_to_N9_preferred_direction_vs_N3",
    "marginal_N3_to_N6_r_benefit", "marginal_N6_to_N9_r_benefit",
    "marginal_N3_to_N6_r2_benefit", "marginal_N6_to_N9_r2_benefit",
    "cross_metric_N3N6_direction_agreement", "cross_metric_N6N9_direction_agreement",
    "participant_level_uncertainty_available",
    "notes",
]

MA_FIELDS = [
    "row_type", "source_stage", "analysis_task", "contract_group", "representation", "arm", "budget",
    "n_participants", "comparison", "effect_type", "metric_a", "metric_b", "value_a", "value_b",
    "direction_a", "direction_b", "direction_agreement", "rank_correlation", "kendall_tau",
    "n_units", "negative_a", "negative_b", "notes",
]


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sign(x, tol=1e-12):
    if abs(x) <= tol:
        return 0
    return 1 if x > 0 else -1


def bootstrap_mean_ci(vals: np.ndarray, seed: int = BOOTSTRAP_SEED, n_resamples: int = BOOTSTRAP_RESAMPLES):
    v = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, v.size, size=(int(n_resamples), v.size))
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> int:
    t0 = time.time()
    checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": str(name), "passed": bool(cond), "detail": str(detail)})
        if not cond:
            print("FAIL", name, detail)
    master = json.loads((HERE / "MASTER_FROZEN_SPEC.json").read_text())
    for rel, info in master["public_input_manifest"].items():
        ck(f"input_hash_{rel}", sha256_file(WT / rel) == info["sha256"])
    p6b1 = json.loads((WT / "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json").read_text())
    p6c = json.loads((WT / "pilot/transfer/p6/p6c/P6C_SCIENTIFIC_RESULTS.json").read_text())
    p6d = json.loads((WT / "pilot/transfer/p6/p6d/P6DA_INTERVENTION_RESULTS.json").read_text())
    p6root = Path(os.environ["P6B1_PRIVATE_ROOT"]).resolve()
    sr_path = p6root / "full" / "results" / "scoring_results_private.json"
    sa_path = p6root / "full" / "results" / "scoring_arrays_private.npz"
    sr = json.loads(sr_path.read_text())
    sa = np.load(sa_path)
    ck("scoring_arrays_shape_432x12x12", list(sa["common_reference_nmse"].shape) == [432, 12, 12],
       f"shape={sa['common_reference_nmse'].shape}")
    # Map condition key -> group index / arrays.
    cond_key_by_idx = {}
    idx_by_cond_key = {}
    for i, g in enumerate(sr["group_keys"]):
        k = f"{g['group']}|{g['variant']}|{g['arm']}|{g['pca_rank'] if g['pca_rank'] is not None else 'None'}|B{g['budget']}|N{g['n_participants']}"
        cond_key_by_idx[i] = k
        idx_by_cond_key[k] = i
    ck("scoring_group_key_count_432", len(sr["group_keys"]) == 432)
    # Verify scoring arrays means reproduce public condition NMSE means.
    for i, k in cond_key_by_idx.items():
        arr = sa["common_reference_nmse"][i]
        mean_arr = float(arr.mean())
        pub = float(p6b1["condition_summaries"][k]["condition_nmse_mean"])
        ck(f"scoring_mean_match_{k}", abs(mean_arr - pub) <= 1e-10, f"diff={abs(mean_arr-pub):.3e}")
    # Build all condition rows per source.
    rows = []
    per_source = {}
    # P6-B1 complete 432 groups with paired participant-level arrays.
    for key, c in p6b1["condition_summaries"].items():
        group, variant, arm, pca, bstr, nstr = key.split("|")
        budget = int(bstr[1:]); npar = int(nstr[1:])
        mm = c["metric_means"]
        gi = idx_by_cond_key[key]
        r = {f: None for f in FIELDS}
        r.update({
            "record_type": "condition", "source_stage": "P6-B1",
            "contract_id": "P6B1_primary_ordered_19ch" if group == "primary" else (
                "P6B1_bridge26_historical26ch" if group == "bridge26" else (
                    "P6B1_global_pooling_19ch" if group == "global" else "P6B1_pca_control_19ch")),
            "group": group, "representation": variant, "variant": variant, "arm": arm,
            "pca_rank": int(pca) if pca != "None" else None, "budget": budget,
            "n_participants": npar, "metric_primary": "common_reference_nmse",
            "nmse_mean": mm.get("common_reference_nmse"), "raw_mse_mean": mm.get("raw_mse"),
            "pearson_r_mean": mm.get("pearson_r"), "r2_eval_mean": mm.get("r2_eval"),
            "bias_mean": mm.get("bias"), "prediction_variance_mean": mm.get("prediction_variance"),
            "target_variance_mean": mm.get("target_variance"),
            "participant_level_uncertainty_available": True,
            "notes": f"P6-B1 condition {key}; complete P6-B1 grid row",
        })
        rows.append(r)
        per_source[key] = r
    # P6-C complete 96 groups (no paired participant-level uncertainty listed; public aggregates only).
    for key, c in p6c["condition_summaries"].items():
        group, variant, arm, pca, bstr, nstr = key.split("|")
        budget = int(bstr[1:]); npar = int(nstr[1:])
        mm = c["metric_means"]
        r = {f: None for f in FIELDS}
        r.update({
            "record_type": "condition", "source_stage": "P6-C", "contract_id": "P6C_random_control_19ch",
            "group": group, "representation": variant, "variant": variant, "arm": arm,
            "pca_rank": None, "budget": budget, "n_participants": npar,
            "metric_primary": "common_reference_nmse",
            "nmse_mean": mm.get("common_reference_nmse"), "raw_mse_mean": mm.get("raw_mse"),
            "pearson_r_mean": mm.get("pearson_r"), "r2_eval_mean": mm.get("r2_eval"),
            "bias_mean": mm.get("bias"), "prediction_variance_mean": mm.get("prediction_variance"),
            "target_variance_mean": mm.get("target_variance"),
            "participant_level_uncertainty_available": False,
            "notes": f"P6-C condition {key}; complete P6-C grid row; paired participant-level arrays not used here",
        })
        rows.append(r)
        per_source[("P6-C",) + tuple(key.split("|"))] = r
    # P6-D intervention complete 28 groups (supplementary complete grid).
    p6di_cs = p6d["analysis_results"]["condition_summaries"]
    for key, c in p6di_cs.items():
        group, variant, arm, pca, bstr, nstr = key.split("|")
        budget = int(bstr[1:]); npar = int(nstr[1:])
        mm = c["metric_means"]
        r = {f: None for f in FIELDS}
        r.update({
            "record_type": "condition", "source_stage": "P6-D", "contract_id": f"P6D_{group}_intervention",
            "group": group, "representation": variant, "variant": variant, "arm": arm,
            "pca_rank": None, "budget": budget, "n_participants": npar,
            "metric_primary": "common_reference_nmse",
            "nmse_mean": mm.get("common_reference_nmse"), "raw_mse_mean": mm.get("raw_mse"),
            "pearson_r_mean": mm.get("pearson_r"), "r2_eval_mean": mm.get("r2_eval"),
            "bias_mean": mm.get("bias"), "prediction_variance_mean": mm.get("prediction_variance"),
            "target_variance_mean": mm.get("target_variance"),
            "participant_level_uncertainty_available": False,
            "notes": f"P6-D intervention condition {key}; complete intervention grid row",
        })
        rows.append(r)

    # Helper to find P6-B1 row and participant arrays.
    def p6b1_cond(group, variant, arm, pca, budget, npar):
        pca_s = str(pca) if pca is not None else "None"
        return f"{group}|{variant}|{arm}|{pca_s}|B{budget}|N{npar}"

    def p6b1_participant_values(key, metric="common_reference_nmse"):
        gi = idx_by_cond_key[key]
        return sa[metric][gi].mean(axis=0)  # mean over draws -> 12 participant values

    # For P6-B1 rows compute observed marginals, asymmetries, advantage vs C1, ranking changes.
    context_rank = {}
    for r in rows:
        if r["source_stage"] != "P6-B1":
            continue
        key = p6b1_cond(r["group"], r["variant"], r["arm"], r["pca_rank"], r["budget"], r["n_participants"])
        group, variant, arm, pca, budget, npar = r["group"], r["variant"], r["arm"], r["pca_rank"], r["budget"], r["n_participants"]
        # Allocation marginals at same budget/arm/pca/variant
        k3 = p6b1_cond(group, variant, arm, pca, budget, 3)
        k6 = p6b1_cond(group, variant, arm, pca, budget, 6)
        k9 = p6b1_cond(group, variant, arm, pca, budget, 9)
        if all(k in per_source for k in (k3, k6, k9)):
            m3 = per_source[k3]["nmse_mean"]; m6 = per_source[k6]["nmse_mean"]; m9 = per_source[k9]["nmse_mean"]
            r["marginal_N3_to_N6_nmse"] = m3 - m6
            r["marginal_N6_to_N9_nmse"] = m6 - m9
            r["marginal_N3_to_N9_nmse"] = m3 - m9
            r["marginal_return_asymmetry_N3N6_minus_N6N9"] = (m3 - m6) - (m6 - m9)
            # participant-level paired arrays for marginals
            v3 = p6b1_participant_values(k3)
            v6 = p6b1_participant_values(k6)
            v9 = p6b1_participant_values(k9)
            g36 = v3 - v6
            g69 = v6 - v9
            r["marginal_N3_to_N6_nmse_sd_participant"] = float(g36.std(ddof=1))
            r["marginal_N6_to_N9_nmse_sd_participant"] = float(g69.std(ddof=1))
            lo, hi = bootstrap_mean_ci(g36)
            r["marginal_N3_to_N6_nmse_ci95_low"] = lo
            r["marginal_N3_to_N6_nmse_ci95_high"] = hi
            lo2, hi2 = bootstrap_mean_ci(g69)
            r["marginal_N6_to_N9_nmse_ci95_low"] = lo2
            r["marginal_N6_to_N9_nmse_ci95_high"] = hi2
            r["marginal_N3_to_N6_negative_participants"] = int(np.sum(g36 < 0.0))
            r["marginal_N6_to_N9_negative_participants"] = int(np.sum(g69 < 0.0))
            # cross-metric benefit orientation: NMSE benefit=N3-N6; r benefit=r6-r3; r2 benefit=r2_6-r2_3
            p3 = p6b1_participant_values(k3, "pearson_r"); p6 = p6b1_participant_values(k6, "pearson_r"); p9 = p6b1_participant_values(k9, "pearson_r")
            q3 = p6b1_participant_values(k3, "r2_eval"); q6 = p6b1_participant_values(k6, "r2_eval"); q9 = p6b1_participant_values(k9, "r2_eval")
            g36_r = float((p6 - p3).mean()); g69_r = float((p9 - p6).mean())
            g36_q = float((q6 - q3).mean()); g69_q = float((q9 - q6).mean())
            r["marginal_N3_to_N6_r_benefit"] = g36_r
            r["marginal_N6_to_N9_r_benefit"] = g69_r
            r["marginal_N3_to_N6_r2_benefit"] = g36_q
            r["marginal_N6_to_N9_r2_benefit"] = g69_q
            sa_dir = sign(float((v3 - v6).mean()))
            r["cross_metric_N3N6_direction_agreement"] = (sa_dir, sign(g36_r), sign(g36_q))
            sb_dir = sign(float((v6 - v9).mean()))
            r["cross_metric_N6N9_direction_agreement"] = (sb_dir, sign(g69_r), sign(g69_q))
            r["marginal_N3_to_N9_preferred_direction_vs_N3"] = sign(float((v3 - v9).mean()))
        # Budget marginals at same group/variant/arm/pca/N
        kb0 = p6b1_cond(group, variant, arm, pca, 360, npar)
        kb1 = p6b1_cond(group, variant, arm, pca, 720, npar)
        kb2 = p6b1_cond(group, variant, arm, pca, 1440, npar)
        if all(k in per_source for k in (kb0, kb1, kb2)):
            b0 = per_source[kb0]["nmse_mean"]; b1 = per_source[kb1]["nmse_mean"]; b2 = per_source[kb2]["nmse_mean"]
            r["marginal_B360_to_B720_nmse"] = b0 - b1
            r["marginal_B720_to_B1440_nmse"] = b1 - b2
            r["marginal_budget_asymmetry_B360B720_minus_B720B1440"] = (b0 - b1) - (b1 - b2)
            p0 = p6b1_participant_values(kb0); p1 = p6b1_participant_values(kb1); p2 = p6b1_participant_values(kb2)
            r["marginal_B360_to_B720_nmse_sd_participant"] = float((p0 - p1).std(ddof=1))
            r["marginal_B720_to_B1440_nmse_sd_participant"] = float((p1 - p2).std(ddof=1))
        # Advantage relative to C1 at same budget/N/arm/pca (for primary/global with C1 counterpart; for pca C1 with same rank)
        if group in ("primary", "global", "pca"):
            c1_variant = "C1_ordered" if group in ("primary", "pca") else "C1_global"
            kc = p6b1_cond(group, c1_variant, arm, pca, budget, npar)
            if kc in per_source and variant != c1_variant:
                r["advantage_vs_C1_nmse"] = per_source[kc]["nmse_mean"] - r["nmse_mean"]
                r["advantage_vs_C1_pearson_r"] = r["pearson_r_mean"] - per_source[kc]["pearson_r_mean"]
                r["advantage_vs_C1_r2_eval"] = r["r2_eval_mean"] - per_source[kc]["r2_eval_mean"]
            elif variant == c1_variant:
                r["advantage_vs_C1_nmse"] = 0.0
                r["advantage_vs_C1_pearson_r"] = 0.0
                r["advantage_vs_C1_r2_eval"] = 0.0
    # Ranking within comparable context (group,pca,arm,budget,N), only for primary/global/bridge/pca grid variants.
    from collections import defaultdict
    ctx = defaultdict(list)
    for r in rows:
        if r["source_stage"] != "P6-B1":
            continue
        ctx[(r["group"], r["pca_rank"], r["arm"], r["budget"], r["n_participants"])].append(r)
    for ck_key, group_rows in ctx.items():
        if len(group_rows) < 2:
            continue
        ordered = sorted(group_rows, key=lambda x: (x["nmse_mean"], x["variant"]))
        for rank, r in enumerate(ordered, 1):
            r["rank_nmse_within_context"] = rank
            r["n_variants_in_context"] = len(ordered)
    # rank changes vs N3 and B360 in same group/pca/arm/budget (or N)
    rank_lookup = {}
    for r in rows:
        if r["source_stage"] == "P6-B1" and r["rank_nmse_within_context"] is not None:
            rank_lookup[(r["group"], r["pca_rank"], r["arm"], r["variant"], r["budget"], r["n_participants"])] = r["rank_nmse_within_context"]
    for r in rows:
        if r["source_stage"] != "P6-B1" or r["rank_nmse_within_context"] is None:
            continue
        key3 = (r["group"], r["pca_rank"], r["arm"], r["variant"], r["budget"], 3)
        if key3 in rank_lookup:
            r["rank_change_vs_N3"] = r["rank_nmse_within_context"] - rank_lookup[key3]
        keyb = (r["group"], r["pca_rank"], r["arm"], r["variant"], 360, r["n_participants"])
        if keyb in rank_lookup:
            r["rank_change_vs_B360"] = r["rank_nmse_within_context"] - rank_lookup[keyb]
        # convert tuple agreement fields to bool (all equal nonzero) / string for CSV
        for col in ("cross_metric_N3N6_direction_agreement", "cross_metric_N6N9_direction_agreement"):
            if isinstance(r[col], tuple):
                d = r[col]
                r[col] = bool(d[0] != 0 and d[0] == d[1] == d[2])
        if isinstance(r["marginal_N3_to_N9_preferred_direction_vs_N3"], int):
            pass
    # For P6-C and P6-D compute observed marginals from public means (no participant-level pairing).
    for r in rows:
        if r["source_stage"] == "P6-C":
            key = f"{r['group']}|{r['variant']}|{r['arm']}|None|B{r['budget']}|N{r['n_participants']}"
            def find_c(pp):
                return p6c["condition_summaries"].get(f"{r['group']}|{r['variant']}|{r['arm']}|None|B{r['budget']}|N{pp}")
            c3, c6, c9 = find_c(3), find_c(6), find_c(9)
            if c3 and c6 and c9:
                r["marginal_N3_to_N6_nmse"] = c3["condition_nmse_mean"] - c6["condition_nmse_mean"]
                r["marginal_N6_to_N9_nmse"] = c6["condition_nmse_mean"] - c9["condition_nmse_mean"]
                r["marginal_N3_to_N9_nmse"] = c3["condition_nmse_mean"] - c9["condition_nmse_mean"]
            # budget marginals
            def find_cb(bb):
                return p6c["condition_summaries"].get(f"{r['group']}|{r['variant']}|{r['arm']}|None|B{bb}|N{r['n_participants']}")
            b7, b14 = find_cb(720), find_cb(1440)
            if b7 and b14:
                r["marginal_B720_to_B1440_nmse"] = b7["condition_nmse_mean"] - b14["condition_nmse_mean"]
            if r["n_participants"] == 720:
                pass
        elif r["source_stage"] == "P6-D":
            group = r["group"]; variant = r["variant"]; arm = r["arm"]; budget = r["budget"]
            def find_d(pp, bb=None):
                bb = budget if bb is None else bb
                return p6di_cs.get(f"{group}|{variant}|{arm}|None|B{bb}|N{pp}")
            d3, d9 = find_d(3), find_d(9)
            if d3 and d9:
                r["marginal_N3_to_N9_nmse"] = d3["condition_nmse_mean"] - d9["condition_nmse_mean"]
            d720, d1440 = find_d(r["n_participants"], 720), find_d(r["n_participants"], 1440)
            if d720 and d1440:
                r["marginal_B720_to_B1440_nmse"] = d720["condition_nmse_mean"] - d1440["condition_nmse_mean"]
    # Write ALLOCATION_EFFICIENCY.csv
    with (HERE / "ALLOCATION_EFFICIENCY.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in FIELDS})
    # Append E6 rows to METRIC_AGREEMENT.csv.
    ma_path = HERE / "METRIC_AGREEMENT.csv"
    existing = []
    if ma_path.is_file():
        with ma_path.open(encoding="utf-8") as f:
            existing = [x for x in csv.DictReader(f) if x.get("analysis_task") != "E6"]
    e6_ma = []
    # Complete primary ordered grid marginal direction agreement rows (6 reps x 3 arms x 3 budgets x N pairs).
    for arm in ("A", "C", "H"):
        for budget in (360, 720, 1440):
            for variant in ("C1_ordered", "C2_ordered", "F1_ordered", "F2_ordered", "M1_ordered", "M2_native"):
                for pair, n1, n2, col in (("N3_to_N6", 3, 6, "marginal_N3_to_N6_nmse"), ("N6_to_N9", 6, 9, "marginal_N6_to_N9_nmse")):
                    k1 = p6b1_cond("primary", variant, arm, None, budget, n1)
                    k2 = p6b1_cond("primary", variant, arm, None, budget, n2)
                    if k1 not in per_source or k2 not in per_source:
                        continue
                    rr = per_source[k1]
                    val_nmse = rr[col]
                    val_r = rr["marginal_N3_to_N6_r_benefit" if pair == "N3_to_N6" else "marginal_N6_to_N9_r_benefit"]
                    val_r2 = rr["marginal_N3_to_N6_r2_benefit" if pair == "N3_to_N6" else "marginal_N6_to_N9_r2_benefit"]
                    if val_nmse is None:
                        continue
                    for mb, vb in (("pearson_r_benefit", val_r), ("r2_eval_benefit", val_r2)):
                        e6_ma.append({
                            "row_type": "marginal_gain_direction", "source_stage": "P6-B1", "analysis_task": "E6",
                            "contract_group": "primary_ordered_19ch", "representation": variant, "arm": arm,
                            "budget": budget, "n_participants": 12,
                            "comparison": f"{pair}|B{budget}|{arm}", "effect_type": "marginal_gain",
                            "metric_a": "common_reference_nmse_benefit", "metric_b": mb,
                            "value_a": val_nmse, "value_b": vb,
                            "direction_a": sign(val_nmse), "direction_b": sign(vb),
                            "direction_agreement": (sign(val_nmse) == sign(vb)) if sign(val_nmse) != 0 and sign(vb) != 0 else None,
                            "rank_correlation": None, "kendall_tau": None, "n_units": 12,
                            "negative_a": None, "negative_b": None,
                            "notes": "Benefit orientation: NMSE benefit=NMSE(n1)-NMSE(n2); r/R2 benefit=metric(n2)-metric(n1); observed conditions only",
                        })
    if e6_ma:
        with ma_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=MA_FIELDS)
            w.writeheader()
            for x in existing + e6_ma:
                w.writerow({k: x.get(k) for k in MA_FIELDS})
    # Checks: complete grid counts, marginal availability, cross-metric summary.
    p6b1_primary_rows = [r for r in rows if r["source_stage"] == "P6-B1" and r["group"] == "primary"]
    ck("P6B1_primary_grid_complete_162", len(p6b1_primary_rows) == 162, f"n={len(p6b1_primary_rows)}")
    ck("P6B1_all_432_present", sum(1 for r in rows if r["source_stage"] == "P6-B1") == 432)
    ck("P6C_all_96_present", sum(1 for r in rows if r["source_stage"] == "P6-C") == 96)
    ck("P6D_all_28_present", sum(1 for r in rows if r["source_stage"] == "P6-D") == 28)
    primary_N_marg = [r for r in p6b1_primary_rows if r["marginal_N3_to_N6_nmse"] is not None and r["marginal_N6_to_N9_nmse"] is not None]
    ck("P6B1_primary_all_162_have_N_marginals", len(primary_N_marg) == 162, f"n={len(primary_N_marg)}")
    primary_B_marg = [r for r in p6b1_primary_rows if r["marginal_B360_to_B720_nmse"] is not None and r["marginal_B720_to_B1440_nmse"] is not None]
    ck("P6B1_primary_all_162_have_budget_marginals", len(primary_B_marg) == 162, f"n={len(primary_B_marg)}")
    ck("P6B1_primary_participant_uncertainty_all_162",
       sum(1 for r in p6b1_primary_rows if r["marginal_N3_to_N6_nmse_sd_participant"] is not None and r["marginal_N6_to_N9_nmse_sd_participant"] is not None) == 162)
    # Direction agreement summary among primary grid rows.
    agree36 = sum(1 for r in p6b1_primary_rows if r["cross_metric_N3N6_direction_agreement"] is True)
    total36 = sum(1 for r in p6b1_primary_rows if r["cross_metric_N3N6_direction_agreement"] is not None)
    agree69 = sum(1 for r in p6b1_primary_rows if r["cross_metric_N6N9_direction_agreement"] is True)
    total69 = sum(1 for r in p6b1_primary_rows if r["cross_metric_N6N9_direction_agreement"] is not None)
    ck("P6B1_primary_cross_metric_N3N6_rows", total36 == 162)
    ck("P6B1_primary_cross_metric_N6N9_rows", total69 == 162)
    failures = sum(1 for x in checks if not x["passed"])
    receipt = {
        "schema": "icme-r2b-r4-e6-verification-receipt-v1",
        "stage": "ICME-R2B-R4_E6",
        "decision": "E6_ALLOCATION_EFFICIENCY_VERIFIED" if failures == 0 else "E6_ALLOCATION_EFFICIENCY_FAIL",
        "verification_passed": failures == 0,
        "checks_total": len(checks), "failures_total": failures,
        "counts": {
            "rows": len(rows),
            "by_source": {s: sum(1 for r in rows if r["source_stage"] == s) for s in sorted({r["source_stage"] for r in rows})},
            "P6B1_complete_grid_groups": 432,
            "P6B1_primary_complete_grid": 162,
            "P6C_complete_grid": 96,
            "P6D_complete_grid": 28,
            "P6B1_primary_with_participant_uncertainty": 162,
            "cross_metric_N3N6_agree": f"{agree36}/{total36}",
            "cross_metric_N6N9_agree": f"{agree69}/{total69}",
            "metric_agreement_E6_rows": len(e6_ma),
        },
        "bootstrap": {"unit": "participant_cluster_descriptive", "seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES},
        "notes": "Observed conditions only; no extrapolation, no optimal recruitment claims, no financial-cost assumptions. Complete grids reported without selective omission; P6-C/P6-D participant-level uncertainty not computed because paired participant arrays were not persisted in those stages.",
        "runtime": {"wall_seconds": float(time.time() - t0)},
        "checks": checks,
    }
    (HERE / "ICME_R2B_R4_E6_VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": receipt["decision"], "checks_total": len(checks), "failures_total": failures,
                      "rows": len(rows)}))
    for x in checks:
        if not x["passed"]:
            print("FAIL", x["name"], x["detail"])
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

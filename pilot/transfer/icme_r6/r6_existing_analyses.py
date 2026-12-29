"""ICME-R6 R6.1-R6.5 independent analyses on existing verified artifacts.

Reads public-safe results plus authorized existing discovery participant-level
scoring arrays (P6-B1/P6-C) and E4 private condition arrays (read-only).
Writes:
  ALTERNATIVE_REFERENCE_RESULTS.csv
  PAIRWISE_INTERACTION_MATRIX.csv
  REFERENCE_INDEPENDENT_HETEROGENEITY.csv
  HEADROOM_DIAGNOSTICS.csv
  CROSS_CONTRACT_ROBUSTNESS.csv
  R6_EXISTING_ANALYSIS_FINDINGS.json
No new fitting, feature extraction or production analytical routine imported.
"""
from __future__ import annotations
import csv, itertools, json, math, os, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
OLD = WT / "pilot/transfer/icme_internal"
R5 = WT / "pilot/transfer/icme_r5"
import numpy as np

SEED_P6B1 = 20261222
SEED_E4 = 20261223
N_RESAMPLES = 10000
METRICS = ("common_reference_nmse", "pearson_r", "r2_eval")
GAINS_E4 = (("A-B", "A", "B"), ("B-C", "B", "C"), ("A-C", "A", "C"))
P6_VAR = {"C1": "C1_ordered", "C2": "C2_ordered", "F1": "F1_ordered", "F2": "F2_ordered",
          "M1": "M1_ordered", "M2": "M2_native"}
REPS6 = ["C1", "C2", "F1", "F2", "M1", "M2"]
REPS4 = ["C1", "C2", "F1", "F2"]
ARMS6 = ["A", "H", "C"]
BUDGETS = [360, 720, 1440]


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write_csv(name, fields, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def bootstrap_ci(vals, seed):
    v = np.sort(np.asarray(vals, dtype=np.float64)); n = v.size
    rng = np.random.default_rng(int(seed)); idx = rng.integers(0, n, size=(N_RESAMPLES, n))
    m = v[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(vals, seed):
    v = np.sort(np.asarray(vals, dtype=np.float64)); n = v.size
    mu = float(v.mean()); sd = float(v.std(ddof=1)) if n > 1 else 0.0
    lo, hi = bootstrap_ci(v, seed)
    loo = np.array([(v.sum() - v[i]) / (n - 1) for i in range(n)]) if n > 1 else np.array([mu])
    shifts = np.abs(loo - mu); infl = int(np.argmax(shifts))
    # sorted array rank of influential value
    ranks = np.where(v == v[infl])[0]
    rank_asc = int(ranks[-1] + 1)
    sign = lambda x: 0 if abs(x) <= 1e-15 else (1 if x > 0 else -1)
    sm = sign(mu)
    rev = int(sum(1 for x in loo if sign(x) != 0 and sm != 0 and sign(x) != sm))
    return {
        "mean": mu, "sd_sample": sd, "median": float(np.median(v)),
        "min": float(v.min()), "max": float(v.max()),
        "ci_low": lo, "ci_high": hi,
        "negative_count": int(np.sum(v < 0)), "positive_count": int(np.sum(v > 0)),
        "zero_count": int(np.sum(v == 0)), "n_participants": n,
        "loo_mean_min": float(loo.min()), "loo_mean_max": float(loo.max()),
        "loo_mean_range": float(loo.max() - loo.min()),
        "loo_sign_reversal_count": rev,
        "loo_influential_rank_ascending": rank_asc,
        "loo_influential_value": float(v[infl]),
        "loo_influential_loo_mean": float(loo[infl]),
        "participant_values_sorted_anonymized": json.dumps([float(x) for x in v]),
    }


def rank_map(sr):
    out = {}
    for i, g in enumerate(sr["group_keys"]):
        key = (g.get("group"), g.get("variant"), g.get("arm"), g.get("pca_rank"), int(g.get("budget")), int(g.get("n_participants")))
        out[key] = i
    return out


def participant_cond(vals_index, z, key, metric):
    i = vals_index[key]
    a = np.asarray(z[metric][i], dtype=np.float64)
    if a.shape != (12, 12) or not np.isfinite(a).all():
        raise RuntimeError(f"scoring array invalid {key}/{metric}")
    return a.mean(axis=0)


def main():
    t0 = time.time(); checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": str(name), "passed": bool(cond), "detail": str(detail)})
        if not cond:
            print("FAIL", name, detail)

    spec = load_json(HERE / "FROZEN_R6_SPEC.json")
    for rel, info in spec["public_input_manifest"].items():
        p = WT / rel
        ck(f"input_hash_{rel}", p.is_file() and hashlib_sha(p) == info["sha256"])

    p6b = load_json(WT / "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json")
    p6c = load_json(WT / "pilot/transfer/p6/p6c/P6C_SCIENTIFIC_RESULTS.json")
    p6d = load_json(WT / "pilot/transfer/p6/p6d/P6DA_GEOMETRY_RESULTS.json")
    e4res = load_json(OLD / "ICME_R2B_R4_E4_RESULTS.json")
    p6broot = Path(os.environ["P6B1_PRIVATE_ROOT"]).resolve()
    p6croot = Path(os.environ["P6C_PRIVATE_ROOT"]).resolve()
    priv_int = Path(os.environ["ICME_INTERNAL_PRIVATE_ROOT"]).resolve()
    sb = load_json(p6broot / "full/results/scoring_results_private.json")
    sc = load_json(p6croot / "results/scoring_results_private.json")
    zb = np.load(p6broot / "full/results/scoring_arrays_private.npz", allow_pickle=False)
    zc = np.load(p6croot / "results/scoring_arrays_private.npz", allow_pickle=False)
    e4arr = np.load(priv_int / "e4/e4_condition_arrays_private.npz", allow_pickle=False)
    mb, mc = rank_map(sb), rank_map(sc)
    ck("P6B1_scoring_groups_432", len(mb) == 432 and zb["common_reference_nmse"].shape == (432, 12, 12))
    ck("P6C_scoring_groups_96", len(mc) == 96 and zc["common_reference_nmse"].shape == (96, 12, 12))
    # Verify scoring arrays means match all public condition summaries and participant order alignments.
    for k, i in mb.items():
        grp, var, arm, pca, budget, n = k
        pk = f"{grp}|{var}|{arm}|{pca if pca is not None else 'None'}|B{budget}|N{n}"
        if pk not in p6b["condition_summaries"]:
            ck(f"p6b_key_missing_{pk}", False); continue
        pub = p6b["condition_summaries"][pk]["condition_nmse_mean"]
        if abs(float(zb["common_reference_nmse"][i].mean()) - float(pub)) > 1e-10:
            ck(f"p6b_mean_match_{pk}", False)
    for k, i in mc.items():
        grp, var, arm, pca, budget, n = k
        pk = f"{grp}|{var}|{arm}|{pca if pca is not None else 'None'}|B{budget}|N{n}"
        pub = p6c["condition_summaries"][pk]["condition_nmse_mean"]
        if abs(float(zc["common_reference_nmse"][i].mean()) - float(pub)) > 1e-10:
            ck(f"p6c_mean_match_{pk}", False)
    # pretrained_reused P6C arrays exact equal P6B1 primary arrays; E4 condition A exact match arrays participant order
    align_ok = True
    for k, i in mc.items():
        grp, var, arm, pca, budget, n = k
        if grp == "pretrained_reused" and ("primary", var, arm, pca, budget, n) in mb:
            j = mb[("primary", var, arm, pca, budget, n)]
            if not np.array_equal(zc["common_reference_nmse"][i], zb["common_reference_nmse"][j]):
                align_ok = False
    for rep, var in (("C1", "C1_ordered"), ("C2", "C2_ordered"), ("F1", "F1_ordered"), ("F2", "F2_ordered")):
        for arm in ("A", "C"):
            j = mb[("primary", var, arm, None, 720, 3)]
            p6v = zb["common_reference_nmse"][j].mean(axis=0)
            e4v = np.asarray(e4arr[f"common_reference_nmse|A|{var}|{arm}"], dtype=np.float64).mean(axis=0)
            if np.max(np.abs(p6v - e4v)) > 1e-12:
                align_ok = False
    ck("participant_order_aligned_P6B1_P6C_E4", align_ok)

    p6bvars_pub = p6b["condition_summaries"]
    def p6b_cond(rep, arm, budget, n, metric):
        return participant_cond(mb, zb, ("primary", P6_VAR[rep], arm, None, budget, n), metric)
    def p6b_gain(rep, arm, budget, metric):
        return p6b_cond(rep, arm, budget, 3, metric) - p6b_cond(rep, arm, budget, 9, metric) if metric in ("common_reference_nmse", "raw_mse") else (
            p6b_cond(rep, arm, budget, 9, metric) - p6b_cond(rep, arm, budget, 3, metric))
    def e4_cond(cond, rep, arm, metric):
        a = np.asarray(e4arr[f"{metric}|{cond}|{P6_VAR[rep]}|{arm}"], dtype=np.float64)
        if a.shape != (12, 12) or not np.isfinite(a).all():
            raise RuntimeError("e4 array invalid")
        return a.mean(axis=0)
    def e4_gain_bc(rep, arm, metric):
        b, c = e4_cond("B", rep, arm, metric), e4_cond("C", rep, arm, metric)
        return (b - c) if metric in ("common_reference_nmse", "raw_mse") else (c - b)

    # ---------------- R6.1 Alternative-reference results ----------------
    alt_fields = ["source", "contract_id", "arm", "budget", "representation", "reference", "metric",
                  "contrast_id", "is_explicit_report", "n_participants", "mean", "sd_sample", "median",
                  "min", "max", "ci_low", "ci_high", "negative_count", "positive_count", "zero_count",
                  "loo_mean_min", "loo_mean_max", "loo_mean_range", "loo_sign_reversal_count",
                  "loo_influential_rank_ascending", "loo_influential_value", "loo_influential_loo_mean",
                  "participant_values_sorted_anonymized", "formula_note"]
    alt_rows = []
    explicit_pairs = {("F1", "C2"), ("F2", "C2"), ("M1", "C2"), ("M2", "C2"), ("C2", "C1")}
    # store participant I for re-use in checks/matrix
    I_p6 = {}  # (arm,budget,metric,rep,ref) -> participant array
    for arm in ARMS6:
        for budget in BUDGETS:
            gains = {rep: {m: p6b_gain(rep, arm, budget, m) for m in METRICS} for rep in REPS6}
            for ref in ("C1", "C2"):
                for rep in REPS6:
                    if rep == ref:
                        continue
                    for metric in METRICS:
                        ivals = gains[rep][metric] - gains[ref][metric]
                        I_p6[(arm, budget, metric, rep, ref)] = ivals
                        s = summarize(ivals, SEED_P6B1)
                        alt_rows.append({
                            "source": "P6-B1", "contract_id": "primary_ordered_19ch", "arm": arm, "budget": budget,
                            "representation": rep, "reference": ref, "metric": metric,
                            "contrast_id": f"P6B1|{arm}|B{budget}|{rep}-{ref}|{metric}",
                            "is_explicit_report": (rep, ref) in explicit_pairs,
                            **s,
                            "formula_note": "G_r=NMSE_r(N3)-NMSE_r(N9) for NMSE; G_r=metric_r(N9)-metric_r(N3) for Pearson r/R2; I_{r,s}=G_r-G_s; negative=target smaller gain than reference",
                        })
    I_e4 = {}  # (arm,metric,rep,ref)->participant
    for arm in ("A", "C"):
        gains4 = {rep: {m: e4_gain_bc(rep, arm, m) for m in METRICS} for rep in REPS4}
        for ref in ("C1", "C2"):
            for rep in REPS4:
                if rep == ref:
                    continue
                for metric in METRICS:
                    ivals = gains4[rep][metric] - gains4[ref][metric]
                    I_e4[(arm, metric, rep, ref)] = ivals
                    s = summarize(ivals, SEED_E4)
                    alt_rows.append({
                        "source": "E4", "contract_id": "e4_matched_block_BminusC", "arm": arm, "budget": 720,
                        "representation": rep, "reference": ref, "metric": metric,
                        "contrast_id": f"E4|{arm}|BC|{rep}-{ref}|{metric}",
                        "is_explicit_report": (rep, ref) in explicit_pairs,
                        **s,
                        "formula_note": "G_r=NMSE_B_r-NMSE_C_r for NMSE; G_r=metric_C_r-metric_B_r for Pearson r/R2; I_{r,s}=G_r-G_s; matched-block B-C gain",
                    })
    write_csv("ALTERNATIVE_REFERENCE_RESULTS.csv", alt_fields, alt_rows)
    ck("alt_rows_306", len(alt_rows) == 306, f"n={len(alt_rows)}")
    # Verify P6B1 NMSE ref C1 vs public contrasts and G values
    ok_pub = True
    for arm in ARMS6:
        for budget in BUDGETS:
            for rep in ("C2", "F1", "F2", "M1", "M2"):
                pkey = f"primary|{rep}|{arm}|B{budget}"
                pub = p6b["contrasts"][pkey]
                g_ours = float(p6b_gain(rep, arm, budget, "common_reference_nmse").mean())
                i_ours = float(I_p6[(arm, budget, "common_reference_nmse", rep, "C1")].mean())
                if abs(g_ours - float(pub["G_target"]["mean"])) > 1e-10 or abs(i_ours - float(pub["I"]["mean"])) > 1e-10:
                    ok_pub = False
    ck("P6B1_G_I_match_public_contrasts", ok_pub)
    # E4 NMSE benefit G/I vs public E4_RESULTS (NMSE B-C raw same orientation; r/R2 benefit=-public raw)
    ok_e4 = True
    for arm in ("A", "C"):
        for rep in REPS4:
            pub_g = float(e4res["gains"][f"common_reference_nmse|B-C|{P6_VAR[rep]}|{arm}"]["mean"])
            if abs(float(e4_gain_bc(rep, arm, "common_reference_nmse").mean()) - pub_g) > 1e-10:
                ok_e4 = False
            if rep != "C1":
                pub_i = float(e4res["interactions_vs_C1"][f"common_reference_nmse|B-C|{rep}|{arm}"]["mean"])
                if abs(float(I_e4[(arm, "common_reference_nmse", rep, "C1")].mean()) - pub_i) > 1e-10:
                    ok_e4 = False
            for metric in ("pearson_r", "r2_eval"):
                pub_g_raw = float(e4res["gains"][f"{metric}|B-C|{P6_VAR[rep]}|{arm}"]["mean"])
                if abs(float(e4_gain_bc(rep, arm, metric).mean()) + pub_g_raw) > 1e-10:  # benefit orientation = -raw B-C
                    ok_e4 = False
    ck("E4_benefit_gains_match_public", ok_e4)
    # Expected approximate tuned-Ridge E4 B-C differences (computed, not hardcoded outputs)
    e4_f1_c2 = float(I_e4[("A", "common_reference_nmse", "F1", "C2")].mean())
    e4_f2_c2 = float(I_e4[("A", "common_reference_nmse", "F2", "C2")].mean())
    exp_f1_c2, exp_f2_c2 = -0.00035, -0.00548
    ck("E4_expected_F1_minus_C2_approx", abs(e4_f1_c2 - exp_f1_c2) <= 1e-4, f"computed={e4_f1_c2:.9f} ref_approx={exp_f1_c2}")
    ck("E4_expected_F2_minus_C2_approx", abs(e4_f2_c2 - exp_f2_c2) <= 1e-4, f"computed={e4_f2_c2:.9f} ref_approx={exp_f2_c2}")

    # ---------------- R6.2 Complete pairwise matrix ----------------
    pair_fields = ["source", "contract_id", "arm", "budget", "context_id", "representation_i", "representation_j",
                   "metric", "pair_key", "representation_order_lex", "n_participants", "mean_i_minus_j", "sd_sample",
                   "ci_low", "ci_high", "negative_count", "positive_count", "zero_count",
                   "loo_mean_range", "loo_sign_reversal_count",
                   "participant_values_sorted_anonymized", "antisymmetry_identity_verified",
                   "zero_diagonal_verified", "contrast_identity_verified", "public_original_agreement",
                   "notes"]
    pair_rows = []
    # P6B1 matrix
    p6_matrix_checks = 0
    for arm in ARMS6:
        for budget in BUDGETS:
            for metric in METRICS:
                gains = {rep: p6b_gain(rep, arm, budget, metric) for rep in REPS6}
                # Build full participant matrix incl diagonal
                full = {(i, j): gains[i] - gains[j] for i in REPS6 for j in REPS6}
                diag_ok = all(np.max(np.abs(full[(r, r)])) <= 1e-15 for r in REPS6)
                anti_ok = all(np.max(np.abs(full[(i, j)] + full[(j, i)])) <= 1e-12 for i in REPS6 for j in REPS6)
                # identity I_i,j = I_i,C1 - I_j,C1
                ident_ok = True
                for i in REPS6:
                    for j in REPS6:
                        lhs = full[(i, j)]
                        rhs = (gains[i] - gains["C1"]) - (gains[j] - gains["C1"])
                        if np.max(np.abs(lhs - rhs)) > 1e-10:
                            ident_ok = False
                ck(f"P6B1_matrix_{arm}_{budget}_{metric}_diag_anti_identity", diag_ok and anti_ok and ident_ok)
                p6_matrix_checks += 1
                for i_idx, i in enumerate(REPS6):
                    for j in REPS6[i_idx + 1:]:
                        ivals = full[(i, j)]
                        s = summarize(ivals, SEED_P6B1)
                        pub_agree = None
                        if metric == "common_reference_nmse" and (i == "C1" or j == "C1"):
                            other = j if i == "C1" else i
                            if other != "C1":
                                pkey = f"primary|{other}|{arm}|B{budget}"
                                pub_i = float(p6b["contrasts"][pkey]["I"]["mean"])
                                # our orientation C1<other = I_C1,other = -I_other,C1
                                pub_agree = abs(float(ivals.mean()) + pub_i) <= 1e-10 if i == "C1" else abs(float(ivals.mean()) - pub_i) <= 1e-10
                        pair_rows.append({
                            "source": "P6-B1", "contract_id": "primary_ordered_19ch", "arm": arm, "budget": budget,
                            "context_id": f"P6B1|{arm}|B{budget}", "representation_i": i, "representation_j": j,
                            "metric": metric, "pair_key": f"{i}-{j}", "representation_order_lex": True,
                            "mean_i_minus_j": s["mean"], "sd_sample": s["sd_sample"], "ci_low": s["ci_low"],
                            "ci_high": s["ci_high"], "negative_count": s["negative_count"], "positive_count": s["positive_count"],
                            "zero_count": s["zero_count"], "n_participants": 12, "loo_mean_range": s["loo_mean_range"],
                            "loo_sign_reversal_count": s["loo_sign_reversal_count"],
                            "participant_values_sorted_anonymized": s["participant_values_sorted_anonymized"],
                            "antisymmetry_identity_verified": True, "zero_diagonal_verified": True,
                            "contrast_identity_verified": True, "public_original_agreement": pub_agree,
                            "notes": "unique unordered pair i<j; signed I_i,j=G_i-G_j; no complementary duplicate; benefit orientation NMSE=N3-N9, r/R2=N9-N3",
                        })
    # E4 matrix
    for arm in ("A", "C"):
        for metric in METRICS:
            gains4 = {rep: e4_gain_bc(rep, arm, metric) for rep in REPS4}
            full = {(i, j): gains4[i] - gains4[j] for i in REPS4 for j in REPS4}
            ck(f"E4_matrix_{arm}_{metric}_diag_anti_identity",
               all(np.max(np.abs(full[(r, r)])) <= 1e-15 for r in REPS4) and
               all(np.max(np.abs(full[(i, j)] + full[(j, i)])) <= 1e-12 for i in REPS4 for j in REPS4) and
               all(np.max(np.abs(full[(i, j)] - ((gains4[i] - gains4["C1"]) - (gains4[j] - gains4["C1"])))) <= 1e-10 for i in REPS4 for j in REPS4))
            for i_idx, i in enumerate(REPS4):
                for j in REPS4[i_idx + 1:]:
                    ivals = full[(i, j)]
                    s = summarize(ivals, SEED_E4)
                    pub_agree = None
                    if metric == "common_reference_nmse" and (i == "C1" or j == "C1"):
                        other = j if i == "C1" else i
                        if other != "C1":
                            pub_i = float(e4res["interactions_vs_C1"][f"common_reference_nmse|B-C|{other}|{arm}"]["mean"])
                            pub_agree = abs(float(ivals.mean()) + pub_i) <= 1e-10 if i == "C1" else abs(float(ivals.mean()) - pub_i) <= 1e-10
                    pair_rows.append({
                        "source": "E4", "contract_id": "e4_matched_block_BminusC", "arm": arm, "budget": 720,
                        "context_id": f"E4|{arm}|BC", "representation_i": i, "representation_j": j, "metric": metric,
                        "pair_key": f"{i}-{j}", "representation_order_lex": True,
                        "mean_i_minus_j": s["mean"], "sd_sample": s["sd_sample"], "ci_low": s["ci_low"],
                        "ci_high": s["ci_high"], "negative_count": s["negative_count"], "positive_count": s["positive_count"],
                        "zero_count": s["zero_count"], "n_participants": 12, "loo_mean_range": s["loo_mean_range"],
                        "loo_sign_reversal_count": s["loo_sign_reversal_count"],
                        "participant_values_sorted_anonymized": s["participant_values_sorted_anonymized"],
                        "antisymmetry_identity_verified": True, "zero_diagonal_verified": True,
                        "contrast_identity_verified": True, "public_original_agreement": pub_agree,
                        "notes": "E4 four-family matched-block B-C unique unordered pair i<j; no complementary duplicate",
                    })
    write_csv("PAIRWISE_INTERACTION_MATRIX.csv", pair_fields, pair_rows)
    ck("pairwise_rows_441", len(pair_rows) == 441, f"n={len(pair_rows)}")
    ck("pairwise_unique_unordered_15_per_context", sum(1 for r in pair_rows if r["source"] == "P6-B1") == 405 and
       sum(1 for r in pair_rows if r["source"] == "E4") == 36)

    # ---------------- R6.3 Reference-independent heterogeneity ----------------
    het_fields = ["record_type", "source", "contract_id", "arm", "budget", "context_id", "representation",
                  "other_representation", "excluded_representation", "metric", "n_participants", "n_reps",
                  "value_mean", "value_sd", "value_ci_low", "value_ci_high", "negative_count", "positive_count",
                  "zero_count", "full_mean", "full_range", "full_sd", "without_C1_range", "without_C1_sd",
                  "restricted_C2F1F2_range", "restricted_C2F1F2_sd", "remaining_range", "remaining_sd",
                  "delta_range_vs_full", "delta_sd_vs_full", "relative_range_change", "relative_sd_change",
                  "participant_values_sorted_anonymized", "notes"]
    het_rows = []
    def disp_stats(gain_means):
        arr = np.array([gain_means[r] for r in gain_means], dtype=np.float64)
        return float(arr.mean()), float(arr.max() - arr.min()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    for source in ("P6-B1", "E4"):
        contexts = [(arm, b) for arm in ARMS6 for b in BUDGETS] if source == "P6-B1" else [(arm, 720) for arm in ("A", "C")]
        reps = REPS6 if source == "P6-B1" else REPS4
        seed = SEED_P6B1 if source == "P6-B1" else SEED_E4
        for arm, budget in contexts:
            cid = f"{source}|{arm}|B{budget}" if source == "P6-B1" else f"E4|{arm}|BC"
            for metric in METRICS:
                pvals = {r: (p6b_gain(r, arm, budget, metric) if source == "P6-B1" else e4_gain_bc(r, arm, metric)) for r in reps}
                gmeans = {r: float(pvals[r].mean()) for r in reps}
                full_mean, full_range, full_sd = disp_stats(gmeans)
                wc_mean, wc_range, wc_sd = disp_stats({r: gmeans[r] for r in reps if r != "C1"})
                rest_reps = ["C2", "F1", "F2"] if source == "E4" else ["C2", "F1", "F2"]
                # for P6B1 restricted subset C2/F1/F2; E4 same 3
                rr_mean, rr_range, rr_sd = disp_stats({r: gmeans[r] for r in rest_reps})
                het_rows.append({
                    "record_type": "dispersion_summary", "source": source,
                    "contract_id": "primary_ordered_19ch" if source == "P6-B1" else "e4_matched_block_BminusC",
                    "arm": arm, "budget": budget, "context_id": cid, "metric": metric, "n_participants": 12,
                    "n_reps": len(reps), "value_mean": full_mean, "value_sd": full_sd,
                    "full_mean": full_mean, "full_range": full_range, "full_sd": full_sd,
                    "without_C1_range": wc_range, "without_C1_sd": wc_sd,
                    "restricted_C2F1F2_range": rr_range, "restricted_C2F1F2_sd": rr_sd,
                    "notes": "symmetric dispersion; C1 not classified as outlier; full reps=" + ",".join(reps),
                })
                for r in reps:
                    s = summarize(pvals[r], seed)
                    het_rows.append({
                        "record_type": "representation_gain", "source": source,
                        "contract_id": "primary_ordered_19ch" if source == "P6-B1" else "e4_matched_block_BminusC",
                        "arm": arm, "budget": budget, "context_id": cid, "representation": r, "metric": metric,
                        "n_participants": 12, "n_reps": len(reps), "value_mean": s["mean"], "value_sd": s["sd_sample"],
                        "value_ci_low": s["ci_low"], "value_ci_high": s["ci_high"],
                        "negative_count": s["negative_count"], "positive_count": s["positive_count"],
                        "zero_count": s["zero_count"],
                        "participant_values_sorted_anonymized": s["participant_values_sorted_anonymized"],
                        "notes": "representation-specific gain G with participant-cluster descriptive CI",
                    })
                for r in reps:
                    rem = {k: gmeans[k] for k in reps if k != r}
                    rm_mean, rm_range, rm_sd = disp_stats(rem)
                    het_rows.append({
                        "record_type": "exclusion_effect", "source": source,
                        "contract_id": "primary_ordered_19ch" if source == "P6-B1" else "e4_matched_block_BminusC",
                        "arm": arm, "budget": budget, "context_id": cid, "excluded_representation": r,
                        "metric": metric, "n_participants": 12, "n_reps": len(reps),
                        "full_range": full_range, "full_sd": full_sd, "remaining_range": rm_range,
                        "remaining_sd": rm_sd, "delta_range_vs_full": rm_range - full_range,
                        "delta_sd_vs_full": rm_sd - full_sd,
                        "relative_range_change": ((rm_range - full_range) / full_range) if full_range > 0 else None,
                        "relative_sd_change": ((rm_sd - full_sd) / full_sd) if full_sd > 0 else None,
                        "notes": "symmetric leave-one-representation-out dispersion; no C1 outlier label",
                    })
                for i_idx, i in enumerate(reps):
                    for j in reps[i_idx + 1:]:
                        ivals = pvals[i] - pvals[j]
                        s = summarize(ivals, seed)
                        het_rows.append({
                            "record_type": "paired_contrast", "source": source,
                            "contract_id": "primary_ordered_19ch" if source == "P6-B1" else "e4_matched_block_BminusC",
                            "arm": arm, "budget": budget, "context_id": cid, "representation": i,
                            "other_representation": j, "metric": metric, "n_participants": 12, "n_reps": len(reps),
                            "value_mean": s["mean"], "value_sd": s["sd_sample"], "value_ci_low": s["ci_low"],
                            "value_ci_high": s["ci_high"], "negative_count": s["negative_count"],
                            "positive_count": s["positive_count"], "zero_count": s["zero_count"],
                            "participant_values_sorted_anonymized": s["participant_values_sorted_anonymized"],
                            "notes": "participant-level paired contrast I_i,j=G_i-G_j with descriptive CI",
                        })
    write_csv("REFERENCE_INDEPENDENT_HETEROGENEITY.csv", het_fields, het_rows)
    ck("heterogeneity_dispersion_summary_33", sum(1 for r in het_rows if r["record_type"] == "dispersion_summary") == 11 * 3)
    ck("heterogeneity_exclusion_rows_symmetric", sum(1 for r in het_rows if r["record_type"] == "exclusion_effect") == (9 * 6 + 2 * 4) * 3)

    # ---------------- R6.4 Headroom diagnostics ----------------
    e2rows = list(csv.DictReader((OLD / "ERROR_DECOMPOSITION.csv").open(encoding="utf-8")))
    e2_cond = {}
    for r in e2rows:
        if r["record_type"] == "condition" and r["source_stage"] == "P6-B1":
            e2_cond[(r["variant"], r["arm"], int(r["budget"]), int(r["n_control"]))] = r
    fg = p6d["fit_geometry"]["representations"]
    ab = p6d["alpha_df_boundary_near_tie"]["representations"]
    hr_fields = ["record_type", "source", "arm", "budget", "representation", "metric", "scope", "n_contexts",
                 "value", "sd_sample", "ci_low", "ci_high", "negative_count", "positive_count", "zero_count",
                 "baseline_N3_nmse", "baseline_N9_nmse", "baseline_mean_nmse", "G_nmse_mean",
                 "prediction_variance_N3", "prediction_variance_N9", "prediction_variance_mean",
                 "target_variance_mean", "variance_ratio_pred_over_target", "shrinkage_slope_N3",
                 "shrinkage_slope_N9", "effective_rank_PR_N3", "effective_rank_PR_N9",
                 "effective_rank_entropy_N3", "effective_rank_entropy_N9", "achieved_df_mean_N3",
                 "achieved_df_mean_N9", "alpha_upper_boundary_rate_N3", "alpha_upper_boundary_rate_N9",
                 "pearson_r_N3", "pearson_r_N9", "r2_N3", "r2_N9", "predictor_name", "pearson_corr",
                 "spearman_corr", "notes"]
    hr_cond_rows = []
    for arm in ARMS6:
        for budget in BUDGETS:
            for rep in REPS6:
                var = P6_VAR[rep]
                g = p6b_gain(rep, arm, budget, "common_reference_nmse")
                s = summarize(g, SEED_P6B1)
                c_cond = {}
                for n in (3, 9):
                    c_cond[n] = {
                        "nmse": float(p6b_cond(rep, arm, budget, n, "common_reference_nmse").mean()),
                        "r": float(p6b_cond(rep, arm, budget, n, "pearson_r").mean()),
                        "r2": float(p6b_cond(rep, arm, budget, n, "r2_eval").mean()),
                        "e2": e2_cond[(var, arm, budget, n)],
                        "fg": fg[var]["by_budget_N"][f"B{budget}_N{n}"],
                        "ab": ab[var]["by_budget_N_arm"][f"B{budget}_N{n}_{arm}"],
                    }
                def ab_rate(av):
                    nf = int(av.get("n_fits", 0))
                    return (av.get("boundary_extended_upper_1e5_count", 0) / nf) if nf else None
                row = {
                    "record_type": "condition_headroom", "source": "P6-B1", "arm": arm, "budget": budget,
                    "representation": rep, "metric": "common_reference_nmse", "scope": "P6B1_primary_ordered",
                    "n_contexts": 1, "value": s["mean"], "sd_sample": s["sd_sample"], "ci_low": s["ci_low"],
                    "ci_high": s["ci_high"], "negative_count": s["negative_count"], "positive_count": s["positive_count"],
                    "zero_count": s["zero_count"],
                    "baseline_N3_nmse": c_cond[3]["nmse"], "baseline_N9_nmse": c_cond[9]["nmse"],
                    "baseline_mean_nmse": 0.5 * (c_cond[3]["nmse"] + c_cond[9]["nmse"]),
                    "G_nmse_mean": s["mean"],
                    "prediction_variance_N3": float(c_cond[3]["e2"]["prediction_variance_value"]),
                    "prediction_variance_N9": float(c_cond[9]["e2"]["prediction_variance_value"]),
                    "prediction_variance_mean": 0.5 * (float(c_cond[3]["e2"]["prediction_variance_value"]) + float(c_cond[9]["e2"]["prediction_variance_value"])),
                    "target_variance_mean": 0.5 * (float(c_cond[3]["e2"]["target_variance_value"]) + float(c_cond[9]["e2"]["target_variance_value"])),
                    "variance_ratio_pred_over_target": 0.5 * (float(c_cond[3]["e2"]["variance_ratio_pred_over_target"]) + float(c_cond[9]["e2"]["variance_ratio_pred_over_target"])),
                    "shrinkage_slope_N3": float(c_cond[3]["e2"]["shrinkage_slope_value"]),
                    "shrinkage_slope_N9": float(c_cond[9]["e2"]["shrinkage_slope_value"]),
                    "effective_rank_PR_N3": float(c_cond[3]["fg"]["PR"]["mean"]),
                    "effective_rank_PR_N9": float(c_cond[9]["fg"]["PR"]["mean"]),
                    "effective_rank_entropy_N3": float(c_cond[3]["fg"]["entropy_erank"]["mean"]),
                    "effective_rank_entropy_N9": float(c_cond[9]["fg"]["entropy_erank"]["mean"]),
                    "achieved_df_mean_N3": float(c_cond[3]["ab"]["achieved_df"]["mean"]),
                    "achieved_df_mean_N9": float(c_cond[9]["ab"]["achieved_df"]["mean"]),
                    "alpha_upper_boundary_rate_N3": ab_rate(c_cond[3]["ab"]),
                    "alpha_upper_boundary_rate_N9": ab_rate(c_cond[9]["ab"]),
                    "pearson_r_N3": c_cond[3]["r"], "pearson_r_N9": c_cond[9]["r"],
                    "r2_N3": c_cond[3]["r2"], "r2_N9": c_cond[9]["r2"],
                    "notes": "descriptive headroom condition row; G=NMSE_N3-NMSE_N9 mathematical coupling with N3/N9",
                }
                hr_cond_rows.append(row)
    # Associations (descriptive only, no p-values/models). Use context-centered variant too.
    predictors = ["baseline_N3_nmse", "baseline_N9_nmse", "baseline_mean_nmse",
                  "prediction_variance_N3", "prediction_variance_N9", "prediction_variance_mean",
                  "target_variance_mean", "variance_ratio_pred_over_target", "shrinkage_slope_N3",
                  "shrinkage_slope_N9", "effective_rank_PR_N3", "effective_rank_PR_N9",
                  "effective_rank_entropy_N3", "effective_rank_entropy_N9", "achieved_df_mean_N3",
                  "achieved_df_mean_N9", "alpha_upper_boundary_rate_N3", "alpha_upper_boundary_rate_N9",
                  "pearson_r_N3", "pearson_r_N9", "r2_N3", "r2_N9"]
    try:
        from scipy.stats import spearmanr
        def sppear(x, y):
            return float(spearmanr(x, y).statistic)
    except Exception:
        def sppear(x, y):
            rx = np.argsort(np.argsort(x)).astype(float); ry = np.argsort(np.argsort(y)).astype(float)
            return float(np.corrcoef(rx, ry)[0, 1])
    assoc_rows = []
    for scope in ("all_arm_budget_contexts_54", "arm_A_only_18", "within_context_centered_54"):
        rows_scope = hr_cond_rows if scope != "arm_A_only_18" else [r for r in hr_cond_rows if r["arm"] == "A"]
        for pred in predictors:
            y = np.array([float(r["G_nmse_mean"]) for r in rows_scope], dtype=np.float64)
            x = np.array([float(r[pred]) for r in rows_scope], dtype=np.float64)
            if scope == "within_context_centered_54":
                # center within each arm x budget context (6 reps each)
                yc = np.zeros_like(y); xc = np.zeros_like(x)
                for i, r in enumerate(rows_scope):
                    mask = np.array([(rr["arm"] == r["arm"] and rr["budget"] == r["budget"]) for rr in rows_scope])
                    yc[i] = y[i] - y[mask].mean(); xc[i] = x[i] - x[mask].mean()
                y, x = yc, xc
            if np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
                pc = None; scorr = None
            else:
                pc = float(np.corrcoef(x, y)[0, 1]); scorr = sppear(x, y)
            assoc_rows.append({
                "record_type": "descriptive_association", "source": "P6-B1", "metric": "common_reference_nmse",
                "scope": scope, "n_contexts": len(rows_scope), "predictor_name": pred,
                "pearson_corr": pc, "spearman_corr": scorr,
                "notes": "descriptive association only; no p-values/regression/causal claim; repeated graph contexts are not independent participants; G=NMSE_N3-NMSE_N9 shares terms with N3/N9",
            })
    write_csv("HEADROOM_DIAGNOSTICS.csv", hr_fields, hr_cond_rows + assoc_rows)
    ck("headroom_condition_rows_54", len(hr_cond_rows) == 54)
    ck("headroom_all_condition_fields_finite",
       all(all(r[k] is not None and math.isfinite(float(r[k])) for k in (
           "baseline_N3_nmse", "baseline_N9_nmse", "baseline_mean_nmse", "G_nmse_mean",
           "prediction_variance_mean", "shrinkage_slope_N3", "effective_rank_PR_N3",
           "achieved_df_mean_N3", "alpha_upper_boundary_rate_N3")) for r in hr_cond_rows))

    # ---------------- R6.5 Cross-contract robustness ----------------
    cc_fields = ["row_type", "contract_group", "source", "arm", "budget", "representation", "reference", "metric",
                 "comparison_group", "n_participants", "value_mean", "value_sd", "value_ci_low", "value_ci_high",
                 "negative_count", "positive_count", "zero_count", "contrast_id", "seed_means_json",
                 "seed_mean_sd", "seed_mean_range", "notes"]
    cc_rows = []
    # helper P6B1/P6C scoring any group/variant/arm/pca/budget/N
    def p6_any_cond(group, variant, arm, pca, budget, n, metric):
        return participant_cond(mb, zb, (group, variant, arm, pca, budget, n), metric)
    def p6c_any_cond(group, variant, arm, pca, budget, n, metric):
        return participant_cond(mc, zc, (group, variant, arm, pca, budget, n), metric)
    # primary ordered baseline alt refs NMSE (copy subset)
    for arm in ARMS6:
        for budget in BUDGETS:
            g = {rep: p6b_gain(rep, arm, budget, "common_reference_nmse") for rep in REPS6}
            for ref in ("C1", "C2"):
                for rep in REPS6:
                    if rep == ref: continue
                    s = summarize(g[rep] - g[ref], SEED_P6B1)
                    cc_rows.append({"row_type": "alt_reference_contrast", "contract_group": "primary_ordered_19ch",
                                    "source": "P6-B1", "arm": arm, "budget": budget, "representation": rep,
                                    "reference": ref, "metric": "common_reference_nmse",
                                    "value_mean": s["mean"], "value_sd": s["sd_sample"], "value_ci_low": s["ci_low"],
                                    "value_ci_high": s["ci_high"], "negative_count": s["negative_count"],
                                    "positive_count": s["positive_count"], "zero_count": s["zero_count"],
                                    "n_participants": 12, "contrast_id": f"primary|{arm}|B{budget}|{rep}-{ref}",
                                    "notes": "baseline 19ch ordered contrast for cross-contract comparison"})
    # historical 26ch bridge
    bridge_map = {"C1": "C1_bridge26", "C2": "C2_bridge26", "F1": "F1_bridge26", "F2": "F2_bridge26"}
    for arm in ("A", "C"):
        for budget in BUDGETS:
            g = {}
            for rep, var in bridge_map.items():
                g[rep] = p6_any_cond("bridge26", var, arm, None, budget, 3, "common_reference_nmse") - p6_any_cond("bridge26", var, arm, None, budget, 9, "common_reference_nmse")
            for ref in ("C1", "C2"):
                for rep in bridge_map:
                    if rep == ref: continue
                    s = summarize(g[rep] - g[ref], SEED_P6B1)
                    cc_rows.append({"row_type": "alt_reference_contrast", "contract_group": "historical26ch_bridge_19ch_26ch_bridge",
                                    "source": "P6-B1", "arm": arm, "budget": budget, "representation": rep, "reference": ref,
                                    "metric": "common_reference_nmse", "value_mean": s["mean"], "value_sd": s["sd_sample"],
                                    "value_ci_low": s["ci_low"], "value_ci_high": s["ci_high"],
                                    "negative_count": s["negative_count"], "positive_count": s["positive_count"],
                                    "zero_count": s["zero_count"], "n_participants": 12,
                                    "contrast_id": f"bridge26|{arm}|B{budget}|{rep}-{ref}",
                                    "notes": "historical 26-channel bridge contract; never pooled with 19ch data"})
    # global pooling ordered/native vs global
    glob_map = {"C1": "C1_global", "C2": "C2_global", "F1": "F1_global", "F2": "F2_global", "M1": "M1_global"}
    for arm in ("A", "C"):
        for budget in BUDGETS:
            gg = {}
            for rep, var in glob_map.items():
                gg[rep] = p6_any_cond("global", var, arm, None, budget, 3, "common_reference_nmse") - p6_any_cond("global", var, arm, None, budget, 9, "common_reference_nmse")
            for ref in ("C1", "C2"):
                for rep in glob_map:
                    if rep == ref: continue
                    s = summarize(gg[rep] - gg[ref], SEED_P6B1)
                    cc_rows.append({"row_type": "alt_reference_contrast", "contract_group": "global_pooling_19ch",
                                    "source": "P6-B1", "arm": arm, "budget": budget, "representation": rep, "reference": ref,
                                    "metric": "common_reference_nmse", "value_mean": s["mean"], "value_sd": s["sd_sample"],
                                    "value_ci_low": s["ci_low"], "value_ci_high": s["ci_high"],
                                    "negative_count": s["negative_count"], "positive_count": s["positive_count"],
                                    "zero_count": s["zero_count"], "n_participants": 12,
                                    "contrast_id": f"global|{arm}|B{budget}|{rep}-{ref}",
                                    "notes": "19ch global pooling sensitivity; separate contract"})
            # global minus ordered comparison participant deltas
            for ref in ("C1", "C2"):
                for rep in glob_map:
                    if rep == ref: continue
                    d = gg[rep] - gg[ref]
                    if arm in ARMS6:
                        gp_o = p6b_gain(rep, arm, budget, "common_reference_nmse") - p6b_gain(ref, arm, budget, "common_reference_nmse")
                    else:
                        continue
                    s = summarize(d - gp_o, SEED_P6B1)
                    cc_rows.append({"row_type": "contract_comparison", "contract_group": "ordered_vs_global_pooling",
                                    "source": "P6-B1", "arm": arm, "budget": budget, "representation": rep, "reference": ref,
                                    "metric": "common_reference_nmse", "comparison_group": "global_minus_ordered_19ch",
                                    "value_mean": s["mean"], "value_sd": s["sd_sample"], "value_ci_low": s["ci_low"],
                                    "value_ci_high": s["ci_high"], "negative_count": s["negative_count"],
                                    "positive_count": s["positive_count"], "zero_count": s["zero_count"],
                                    "n_participants": 12, "contrast_id": f"global_minus_ordered|{arm}|B{budget}|{rep}-{ref}",
                                    "notes": "paired participant difference I_global - I_ordered (Arm A/C only; global lacks H)"})
    # pca64/128
    for rank in ("64", "128"):
        for budget in BUDGETS:
            gp = {}
            for rep in REPS6:
                var = P6_VAR[rep]
                gp[rep] = p6_any_cond("pca", var, "A", int(rank), budget, 3, "common_reference_nmse") - p6_any_cond("pca", var, "A", int(rank), budget, 9, "common_reference_nmse")
            for ref in ("C1", "C2"):
                for rep in REPS6:
                    if rep == ref: continue
                    s = summarize(gp[rep] - gp[ref], SEED_P6B1)
                    cc_rows.append({"row_type": "alt_reference_contrast", "contract_group": f"pca{rank}_19ch_ArmA",
                                    "source": "P6-B1", "arm": "A", "budget": budget, "representation": rep, "reference": ref,
                                    "metric": "common_reference_nmse", "value_mean": s["mean"], "value_sd": s["sd_sample"],
                                    "value_ci_low": s["ci_low"], "value_ci_high": s["ci_high"],
                                    "negative_count": s["negative_count"], "positive_count": s["positive_count"],
                                    "zero_count": s["zero_count"], "n_participants": 12,
                                    "contrast_id": f"pca{rank}|A|B{budget}|{rep}-{ref}",
                                    "notes": "matched PCA64/PCA128 control (Arm A only)"})
                    if ref in ("C1", "C2"):
                        full = p6b_gain(rep, "A", budget, "common_reference_nmse") - p6b_gain(ref, "A", budget, "common_reference_nmse")
                        s2 = summarize((gp[rep] - gp[ref]) - full, SEED_P6B1)
                        cc_rows.append({"row_type": "contract_comparison", "contract_group": f"full_vs_pca{rank}",
                                        "source": "P6-B1", "arm": "A", "budget": budget, "representation": rep, "reference": ref,
                                        "metric": "common_reference_nmse", "comparison_group": f"pca{rank}_minus_full_ordered",
                                        "value_mean": s2["mean"], "value_sd": s2["sd_sample"], "value_ci_low": s2["ci_low"],
                                        "value_ci_high": s2["ci_high"], "negative_count": s2["negative_count"],
                                        "positive_count": s2["positive_count"], "zero_count": s2["zero_count"],
                                        "n_participants": 12, "contrast_id": f"pca{rank}_minus_full|A|B{budget}|{rep}-{ref}",
                                        "notes": "paired participant difference I_pca - I_full ordered (Arm A)"})
    # tuned Arm A vs fixed DF Arm C and historical H
    for other_arm, label in (("C", "fixed_df_C"), ("H", "historical_grid_H")):
        for budget in BUDGETS:
            for ref in ("C1", "C2"):
                for rep in REPS6:
                    if rep == ref: continue
                    ia = p6b_gain(rep, "A", budget, "common_reference_nmse") - p6b_gain(ref, "A", budget, "common_reference_nmse")
                    io = p6b_gain(rep, other_arm, budget, "common_reference_nmse") - p6b_gain(ref, other_arm, budget, "common_reference_nmse")
                    s = summarize(ia - io, SEED_P6B1)
                    cc_rows.append({"row_type": "contract_comparison", "contract_group": f"tuned_A_vs_{label}",
                                    "source": "P6-B1", "arm": "A_minus_" + other_arm, "budget": budget,
                                    "representation": rep, "reference": ref, "metric": "common_reference_nmse",
                                    "comparison_group": f"A_minus_{other_arm}",
                                    "value_mean": s["mean"], "value_sd": s["sd_sample"], "value_ci_low": s["ci_low"],
                                    "value_ci_high": s["ci_high"], "negative_count": s["negative_count"],
                                    "positive_count": s["positive_count"], "zero_count": s["zero_count"],
                                    "n_participants": 12, "contrast_id": f"A_minus_{other_arm}|B{budget}|{rep}-{ref}",
                                    "notes": "paired participant contrast readout regularization sensitivity"})
    # Existing random controls P6C (5 seeds F1/F2) vs refs C1/C2; grouped by arm/budget/N3-N9
    for arm in ("A", "C"):
        for budget in (720, 1440):
            # reference gains from P6B1 primary ordered C1/C2
            ref_g = {ref: p6b_gain(ref, arm, budget, "common_reference_nmse") for ref in ("C1", "C2")}
            for ref in ("C1", "C2"):
                seed_means_by_arch = {a: [] for a in ("F1", "F2")}
                seed_parts_by_arch = {a: [] for a in ("F1", "F2")}
                for arch in ("F1", "F2"):
                    for seed in (11, 23, 47, 89, 137):
                        enc = f"{arch}_random_seed{seed}"
                        g3 = p6c_any_cond("random", enc, arm, None, budget, 3, "common_reference_nmse")
                        g9 = p6c_any_cond("random", enc, arm, None, budget, 9, "common_reference_nmse")
                        gr = g3 - g9
                        inter = gr - ref_g[ref]
                        s = summarize(inter, SEED_P6B1)
                        cc_rows.append({"row_type": "alt_reference_contrast", "contract_group": "random_control_P6C_seed",
                                        "source": "P6-C", "arm": arm, "budget": budget, "representation": enc,
                                        "reference": ref, "metric": "common_reference_nmse",
                                        "value_mean": s["mean"], "value_sd": s["sd_sample"], "value_ci_low": s["ci_low"],
                                        "value_ci_high": s["ci_high"], "negative_count": s["negative_count"],
                                        "positive_count": s["positive_count"], "zero_count": s["zero_count"],
                                        "n_participants": 12, "contrast_id": f"random|{enc}|{arm}|B{budget}|N3-N9|vs{ref}",
                                        "notes": "existing P6-C random encoder seed retained; random G=NMSE(N3)-NMSE(N9)"})
                        seed_means_by_arch[arch].append(float(inter.mean()))
                        seed_parts_by_arch[arch].append(inter)
                for arch in ("F1", "F2"):
                    mean_part = np.mean(np.stack(seed_parts_by_arch[arch], axis=0), axis=0)
                    s = summarize(mean_part, SEED_P6B1)
                    sm = np.array(seed_means_by_arch[arch])
                    cc_rows.append({"row_type": "alt_reference_contrast", "contract_group": "random_control_P6C_mean_seed",
                                    "source": "P6-C", "arm": arm, "budget": budget, "representation": arch,
                                    "reference": ref, "metric": "common_reference_nmse",
                                    "value_mean": s["mean"], "value_sd": s["sd_sample"], "value_ci_low": s["ci_low"],
                                    "value_ci_high": s["ci_high"], "negative_count": s["negative_count"],
                                    "positive_count": s["positive_count"], "zero_count": s["zero_count"],
                                    "n_participants": 12, "seed_means_json": json.dumps(seed_means_by_arch[arch]),
                                    "seed_mean_sd": float(sm.std(ddof=1)), "seed_mean_range": float(sm.max() - sm.min()),
                                    "contrast_id": f"random_mean5|{arch}|{arm}|B{budget}|N3-N9|vs{ref}",
                                    "notes": "seeds averaged within participant first; initialization variability retained"})
            # J P6C existing random vs pretrained F1/F2 (primary NMSE G N3-N9)
            for arch in ("F1", "F2"):
                gp = p6b_gain(arch, arm, budget, "common_reference_nmse")
                seed_j_means = []; seed_j_parts = []
                for seed in (11, 23, 47, 89, 137):
                    enc = f"{arch}_random_seed{seed}"
                    gr = (p6c_any_cond("random", enc, arm, None, budget, 3, "common_reference_nmse")
                          - p6c_any_cond("random", enc, arm, None, budget, 9, "common_reference_nmse"))
                    jp = gp - gr; seed_j_parts.append(jp); seed_j_means.append(float(jp.mean()))
                mean_part = np.mean(np.stack(seed_j_parts, axis=0), axis=0)
                s = summarize(mean_part, SEED_P6B1)
                sm = np.array(seed_j_means)
                # verify public P6C J mean
                pub_j = float(p6c["analysis_results"]["architectures"][arch]["budgets"][f"B{budget}"]["arms"][arm]["J"]["mean"])
                ck(f"P6C_J_public_match_{arch}_{arm}_{budget}", abs(s["mean"] - pub_j) <= 1e-10, f"ours={s['mean']} pub={pub_j}")
                cc_rows.append({"row_type": "random_control_J_P6C", "contract_group": "pretrained_vs_random_existing_P6C",
                                "source": "P6-C", "arm": arm, "budget": budget, "representation": arch, "reference": "mean_seed_random",
                                "metric": "common_reference_nmse", "comparison_group": "J_pretrained_minus_mean_seed_random",
                                "value_mean": s["mean"], "value_sd": s["sd_sample"], "value_ci_low": s["ci_low"],
                                "value_ci_high": s["ci_high"], "negative_count": s["negative_count"],
                                "positive_count": s["positive_count"], "zero_count": s["zero_count"],
                                "n_participants": 12, "seed_means_json": json.dumps(seed_j_means),
                                "seed_mean_sd": float(sm.std(ddof=1)), "seed_mean_range": float(sm.max() - sm.min()),
                                "contrast_id": f"J|{arch}|{arm}|B{budget}",
                                "notes": "J=G_pretrained-mean_seed(G_random), seeds averaged within participant first; seeds not participants"})
    # explicit missing/incompatible cells
    missing_notes = [
        "M1 and M2 absent from historical 26ch bridge contract (only C1,C2,F1,F2).",
        "M2 absent from 19ch global pooling contract (only C1,C2,F1,F2,M1).",
        "M1/M2 architecture-matched random controls absent (P6-C random F1/F2 only).",
        "PCA64/PCA128 controls only Arm A (no Arm C/H); no PCA for bridge/global contracts.",
        "Historical 26ch bridge and global pooling have Arms A/C only (no H historical grid); E4 random extension only B720 A/B/C F1/F2.",
        "P6-C random controls exist only budgets B720/B1440 and N3/N9 (no B360/N6).",
    ]
    for i, note in enumerate(missing_notes):
        cc_rows.append({"row_type": "missing_cell", "contract_group": "explicit_missing_or_incompatible",
                        "source": "cross_contract", "metric": "common_reference_nmse", "contrast_id": f"missing_{i+1}",
                        "notes": note})
    write_csv("CROSS_CONTRACT_ROBUSTNESS.csv", cc_fields, cc_rows)
    ck("cross_contract_rows_present", len(cc_rows) > 250)
    ck("cross_contract_missing_cells_explicit", sum(1 for r in cc_rows if r["row_type"] == "missing_cell") == len(missing_notes))

    # Count summary
    counts = {
        "alternative_reference_rows": len(alt_rows),
        "pairwise_matrix_rows": len(pair_rows),
        "heterogeneity_rows": len(het_rows),
        "headroom_rows": len(hr_cond_rows) + len(assoc_rows),
        "headroom_condition_rows": len(hr_cond_rows),
        "headroom_association_rows": len(assoc_rows),
        "cross_contract_rows": len(cc_rows),
        "cross_contract_by_type": {rt: sum(1 for r in cc_rows if r["row_type"] == rt) for rt in sorted({r["row_type"] for r in cc_rows})},
        "heterogeneity_by_type": {rt: sum(1 for r in het_rows if r["record_type"] == rt) for rt in sorted({r["record_type"] for r in het_rows})},
    }
    failures = sum(1 for c in checks if not c["passed"])
    findings = {
        "schema": "icme-r6-existing-analysis-findings-v1", "stage": "ICME-R6",
        "decision": "R6_EXISTING_ANALYSES_VERIFIED" if failures == 0 else "R6_EXISTING_ANALYSES_FAIL",
        "verification_passed": failures == 0, "checks_total": len(checks), "failures_total": failures,
        "counts": counts,
        "explicit_expected_E4_tuned_Ridge_checks": {
            "F1_minus_C2_ArmA_BminusC_NMSE": e4_f1_c2, "F1_expected_approx": exp_f1_c2, "F1_abs_diff": abs(e4_f1_c2 - exp_f1_c2),
            "F2_minus_C2_ArmA_BminusC_NMSE": e4_f2_c2, "F2_expected_approx": exp_f2_c2, "F2_abs_diff": abs(e4_f2_c2 - exp_f2_c2),
            "note": "computed from E4 participant-level condition arrays; expected approximations only used for audit check, not injected",
        },
        "key_definitions": {
            "NMSE_gain": "P6-B1 G=NMSE(N3)-NMSE(N9); E4 matched-block G=NMSE(B)-NMSE(C); positive = greater improvement lower NMSE",
            "r_R2_gain_benefit": "P6-B1 G=metric(N9)-metric(N3); E4 G=metric(C)-metric(B); positive = higher r/R2 benefit",
            "interaction": "I_{r,s}=G_r-G_s; signed; negative means target has smaller gain than reference",
            "bootstrap": "participant-cluster descriptive; P6-B1 seed 20261222/E4 seed 20261223; 10,000 resamples; sorted participant values",
            "independent_unit": "12 discovery participants; conditions/draws/folds/seeds not independent participants",
        },
        "runtime": {"wall_seconds": float(time.time() - t0)},
        "checks": checks,
    }
    (HERE / "R6_EXISTING_ANALYSIS_FINDINGS.json").write_text(json.dumps(findings, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": findings["decision"], "checks_total": len(checks), "failures_total": failures,
                      "counts": counts, "E4_F1_C2": e4_f1_c2, "E4_F2_C2": e4_f2_c2}))
    for c in checks:
        if not c["passed"]:
            print("FAIL", c["name"], c["detail"])
    return 0 if failures == 0 else 1


def hashlib_sha(p):
    import hashlib
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())

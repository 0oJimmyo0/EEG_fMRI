#!/usr/bin/env python3
"""Build final public PB-N6A-E results from private receipts + independent metrics."""
from __future__ import annotations
import json, os, time, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PB_DIR = os.path.abspath(os.path.join(HERE, ".."))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn6"
ROTS = [0, 1, 2, 3]; SEEDS = [2027, 2028, 2029]; KS = [5, 10]
GROUPS = {0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"], 1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
          2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"], 3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"]}
ALL_ARMS = ["optimized_periodic", "uniform_random_historical_10", "entropy_heuristic", "signal_change_heuristic",
            "PB_N4_B_ridge", "PB_N4_C_mlp", "C1", "C2", "C3", "C2_E1_only", "C2_no_GRU", "C2_delayed",
            "C2_shuffled", "myopic_ridge", "exact_min_block_CE_oracle"]
LEARNED_ARMS = ["C1", "C2", "C3", "C2_E1_only", "C2_no_GRU", "C2_delayed", "C2_shuffled", "myopic_ridge"]
C2_CONTRASTS = ["optimized_periodic", "entropy_heuristic", "signal_change_heuristic", "PB_N4_B_ridge",
                "PB_N4_C_mlp", "C1", "C2_E1_only", "C2_shuffled", "myopic_ridge"]
METK = ["ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18"]


def mean(vals):
    v = [float(x) for x in vals if x is not None and np.isfinite(float(x))]
    return float(np.mean(v)) if v else None


def pstats(deltas):
    d = np.asarray(deltas, dtype=np.float64); n = d.size
    if n == 0:
        return {"mean": None, "median": None, "positive_count": 0, "n": 0, "ci_low": None, "ci_high": None}
    rng = np.random.Generator(np.random.PCG64(62027))
    idx = rng.integers(0, n, size=(10000, n))
    draws = d[idx].mean(axis=1)
    ci = np.percentile(draws, [2.5, 97.5], method="linear")
    return {"n_participants": int(n), "mean_delta": float(d.mean()), "median_delta": float(np.median(d)),
            "positive_count": int(np.sum(d > 0)), "negative_count": int(np.sum(d < 0)),
            "zero_count": int(np.sum(d == 0)), "ci_low": float(ci[0]), "ci_high": float(ci[1]),
            "bootstrap_draws": 10000, "bootstrap_rng": "PCG64 seed 62027 fresh per comparison",
            "bootstrap_method": "paired participant percentile bootstrap linear interpolation",
            "raw_participant_deltas_anonymous_sorted": sorted([float(x) for x in d])}


def get_closed(n6c, n6d, r, s, K, arm, p):
    if arm in ("C1", "C2", "C3"):
        return n6c[(r, s)]["budgets"][str(K)]["arm_results"][arm]["per_participant"][p]["closed_loop"]
    if arm in ("C2_E1_only", "C2_no_GRU", "C2_delayed", "C2_shuffled", "myopic_ridge"):
        return n6d[(r, s)]["budgets"][str(K)]["learned_arm_results"][arm]["per_participant"][p]["closed_loop"]
    return n6d[(r, s)]["budgets"][str(K)]["historical_arm_results"][arm]["per_participant"][p]["closed_loop"]


def get_fixed(n6c, n6d, r, s, K, arm, p):
    if arm in ("C1", "C2", "C3"):
        return n6c[(r, s)]["budgets"][str(K)]["arm_results"][arm]["per_participant"][p]["fixed_reference"]
    if arm in ("C2_E1_only", "C2_no_GRU", "C2_delayed", "C2_shuffled", "myopic_ridge"):
        return n6d[(r, s)]["budgets"][str(K)]["learned_arm_results"][arm]["per_participant"][p]["fixed_reference"]
    return None


def main():
    n6c = {}; n6d = {}
    for r in ROTS:
        for s in SEEDS:
            n6c[(r, s)] = json.load(open(os.path.join(PRIV, "receipts", f"N6C_rotation{r}_seed{s}.json")))
            n6d[(r, s)] = json.load(open(os.path.join(PRIV, "receipts", f"N6D_rotation{r}_seed{s}.json")))
    indep_raw = json.load(open(os.path.join(PRIV, "verification", "pbn6e_independent_metrics.json")))["metrics"]
    indep = {}
    for key, pm in indep_raw.items():
        r, s, K, arm = key.split("|"); r = int(r); s = int(s); K = int(K)
        for p, m in pm.items():
            indep[(r, s, K, arm, p)] = m
    checks_rec = json.load(open(os.path.join(HERE, "CMJ_PBN6E_INDEPENDENT_VERIFICATION_RECEIPT.json")))
    if checks_rec.get("status") != "VERIFIED":
        raise RuntimeError("PB-N6E checker not VERIFIED")
    out = {
        "schema": "cmj-pbn6a-e-final-results-v1",
        "campaign": "ACM MM 2027 Paper B PB-N6A through PB-N6E",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_protocol_sha256": "3930c968b4d741157ea0c5924ac979e2c8f353f47c38b95b75d516f93fc656ad",
        "seeds": SEEDS, "budgets_K": KS, "primary_K": 10, "secondary_K": 5,
        "primary_metric": "participant-mean 19-class Macro-F1 under own evolving closed-loop history",
        "aggregation": "average seeds (2027-2029) and stochastic repetitions (uniform random 10 replicates) within participant first; participant means; rotations reported separately; overall17 acknowledges shared-training dependence across rotations",
        "privacy": "Public aggregate only; no participant IDs/private rows/labels/logits/weights/checkpoints. Anonymous sorted deltas only.",
        "provenance_and_claims": {
            "development_only_sbj_1_to_17": True, "no_sbj_0_or_test_access": True,
            "no_physical_sensing_or_energy_saving_claim": True, "no_strict_end_to_end_causality_claim": True,
            "i3d_internal_receptive_field_verified": False, "optical_flow_support_verified": False,
            "upstream_normalization_fit_verified": False, "nominal_window_end_availability_used": True,
            "shared_training_dependence_across_rotations_acknowledged": True,
            "descriptive_only_no_confirmatory_significance_claim": True,
        },
        "verification_receipts": {
            "PB_N6A": "acmmm/paper_b/pbn6a/CMJ_PBN6A_VERIFICATION_RECEIPT.json",
            "PB_N6B": "acmmm/paper_b/pbn6b/CMJ_PBN6B_INDEPENDENT_REPLAY_RECEIPT.json",
            "PB_N6C": "acmmm/paper_b/pbn6c/CMJ_PBN6C_VERIFICATION_RECEIPT.json",
            "PB_N6D": "acmmm/paper_b/pbn6d/CMJ_PBN6D_VERIFICATION_RECEIPT.json",
            "PB_N6E": "acmmm/paper_b/pbn6e/CMJ_PBN6E_INDEPENDENT_VERIFICATION_RECEIPT.json",
            "PB_N6E_max_errors": checks_rec["max_observed_errors"],
        },
        "budgets": {},
    }
    # also load N6B public primary E2-E1 screen source
    n6b = json.load(open(os.path.join(PB_DIR, "pbn6b", "CMJ_PBN6B_RESULTS.json")))
    for K in KS:
        # participant-level metric means (seeds averaged first) from independent metrics
        pmean = {}
        for r in ROTS:
            for p in GROUPS[r]:
                for arm in ALL_ARMS:
                    vals = [indep[(r, s, K, arm, p)] for s in SEEDS]
                    pmean[(r, p, arm)] = {mt: mean([v[mt] for v in vals]) for mt in METK}
                    pmean[(r, p, arm)]["n_rows"] = mean([v["n_rows"] for v in vals])
        # arm summary closed and fixed
        arm_sum = []; fixed_sum = []
        for arm in ALL_ARMS:
            for scope in (["rotation" + str(r) for r in ROTS] + ["overall17"]):
                keys = ([(int(scope[-1]), p) for p in sorted(GROUPS[int(scope[-1])], key=lambda x: int(x.split("_")[1]))]
                        if scope != "overall17" else [(r, p) for r in ROTS for p in sorted(GROUPS[r], key=lambda x: int(x.split("_")[1]))])
                # participant diagnostics mean over seeds
                diag = {}
                off_dist = []; off_counts = []; forced = []
                trans_fields = ["transition_ce", "transition_accuracy", "transition_macro_f1_19", "transition_foreground_macro_f1_18",
                                "nontransition_ce", "nontransition_accuracy", "nontransition_macro_f1_19", "nontransition_foreground_macro_f1_18"]
                trans_vals = {f: [] for f in trans_fields}
                runtime_fields = {}
                sparse_vals = []
                for (rr, pp) in keys:
                    recs = [get_closed(n6c, n6d, rr, s, K, arm, pp) for s in SEEDS]
                    off_dist.append([mean([v["offset_distribution"][j] for v in recs]) for j in range(K)])
                    off_counts.append([mean([v["offset_counts"][j] for v in recs]) for j in range(K)])
                    forced.append(mean([v["forced_final_fraction"] for v in recs]))
                    for f in trans_fields:
                        st, fld = f.split("_", 1) if f.startswith("nontransition") else f.split("_", 1)
                        pass
                    for st in ("transition", "nontransition"):
                        for mt in ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18"):
                            vv = [v["transition_diagnostics"].get(st, {}).get(mt) if v["transition_diagnostics"].get(st) else None for v in recs]
                            trans_vals[f"{st}_{mt}"].append(mean(vv))
                    for fld in ("decision_blocks", "decision_queries", "avg_queries_per_block", "rows_scanned", "entropy_probes",
                                "controller_wall_seconds", "controller_query_wall_seconds", "block_execution_wall_seconds",
                                "total_wall_seconds", "mean_wall_seconds_per_replicate"):
                        vv = [v["controller_overhead"].get(fld) for v in recs if v.get("controller_overhead") and v["controller_overhead"].get(fld) is not None]
                        if vv: runtime_fields.setdefault(fld, []).append(mean(vv))
                    sa = [v["sparse_accounting"] for v in recs]
                    sparse_vals.append((mean([x.get("visual_rows_fetched", x.get("visual_rows_fetched_per_replicate")) for x in sa]),
                                        mean([x.get("visual_feature_bytes_fetched", x.get("visual_feature_bytes_fetched_per_replicate")) for x in sa]),
                                        all(bool(x.get("fetch_indices_authorized_exact", x.get("fetch_indices_authorized_exact_all_replicates"))) for x in sa)))
                row = {"scope": "rotation" if scope != "overall17" else "overall17",
                       "rotation": scope.replace("rotation", "") if scope != "overall17" else "overall17",
                       "K": K, "arm": arm, "n_participants": len(keys)}
                for mt in METK:
                    row[mt] = mean([pmean[(rr, pp, arm)][mt] for rr, pp in keys])
                row["visual_count"] = mean([mean([get_closed(n6c, n6d, rr, s, K, arm, pp)["visual_count"] for s in SEEDS]) for rr, pp in keys])
                row["n_rows"] = mean([pmean[(rr, pp, arm)]["n_rows"] for rr, pp in keys])
                row["forced_final_fraction"] = mean(forced)
                row["offset_distribution"] = [mean([x[j] for x in off_dist]) for j in range(K)]
                row["offset_counts_mean"] = [mean([x[j] for x in off_counts]) for j in range(K)]
                for st in ("transition", "nontransition"):
                    for mt in ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18"):
                        row[f"{st}_{mt}"] = mean(trans_vals[f"{st}_{mt}"])
                row["sparse_visual_rows_fetched"] = mean([x[0] for x in sparse_vals])
                row["sparse_visual_feature_bytes_fetched"] = mean([x[1] for x in sparse_vals])
                row["sparse_authorized_exact_all"] = bool(all(x[2] for x in sparse_vals))
                for fld, vv in runtime_fields.items(): row[f"runtime_{fld}"] = mean(vv)
                row["mode"] = "closed_loop_primary"
                arm_sum.append(row)
                if arm in LEARNED_ARMS:
                    fvals = []
                    for rr, pp in keys:
                        frs = [get_fixed(n6c, n6d, rr, s, K, arm, pp) for s in SEEDS]
                        fvals.append({mt: mean([v["metrics"][mt] for v in frs]) for mt in METK})
                    frow = {"scope": row["scope"], "rotation": row["rotation"], "K": K, "arm": arm,
                            "n_participants": len(keys), "mode": "fixed_reference_history_diagnostic"}
                    for mt in METK: frow[mt] = mean([v[mt] for v in fvals])
                    fixed_sum.append(frow)
        # paired contrasts (participant-level seeds averaged first)
        def make_comp(arm_a, arm_b, metric, scope_kind, rot=None):
            if scope_kind == "overall17":
                keys = [(r, p) for r in ROTS for p in sorted(GROUPS[r], key=lambda x: int(x.split("_")[1]))]
            else:
                keys = [(rot, p) for p in sorted(GROUPS[rot], key=lambda x: int(x.split("_")[1]))]
            deltas = []
            for rr, pp in keys:
                va = pmean[(rr, pp, arm_a)][metric]; vb = pmean[(rr, pp, arm_b)][metric]
                deltas.append(float(va - vb))
            st = pstats(deltas)
            return {"K": K, "level": scope_kind, "rotation": rot, "arm_a": arm_a, "arm_b": arm_b,
                    "metric": metric, **st}
        comparisons = []
        for K_metric in ("macro_f1_19", "ce"):
            for b in C2_CONTRASTS:
                for scope_kind, rot in [("overall17", None)] + [("rotation", r) for r in ROTS]:
                    comparisons.append(make_comp("C2", b, K_metric, scope_kind, rot))
        # all arms vs periodic primary metric
        all_vs_per = []
        for arm in ALL_ARMS:
            if arm == "optimized_periodic": continue
            all_vs_per.append(make_comp(arm, "optimized_periodic", "macro_f1_19", "overall17", None))
            for r in ROTS:
                all_vs_per.append(make_comp(arm, "optimized_periodic", "macro_f1_19", "rotation", r))
        # delayed sensitivity summary public
        delayed = {}
        if K in KS:
            try:
                d6 = json.load(open(os.path.join(PB_DIR, "pbn6d", "CMJ_PBN6D_RESULTS.json")))
                delayed = d6["budgets"][str(K)]["delayed_evidence_sensitivity"]
            except Exception:
                delayed = {}
        calibration = {}
        for arm in LEARNED_ARMS:
            ovs = []
            for r in ROTS:
                for s in SEEDS:
                    if arm in ("C1", "C2", "C3"):
                        ovs.append(n6c[(r, s)]["budgets"][str(K)]["arm_results"][arm]["calibration_summary"]["overall"])
                    else:
                        ovs.append(n6d[(r, s)]["budgets"][str(K)]["learned_arm_results"][arm]["calibration_summary"]["overall"])
            keysc = sorted(set().union(*[set(o.keys()) for o in ovs]))
            calibration[arm] = {k: mean([o.get(k) for o in ovs]) for k in keysc}
        out["budgets"][str(K)] = {
            "arm_summary_closed_loop": arm_sum,
            "arm_summary_fixed_reference": fixed_sum,
            "paired_comparisons_C2_primary_contrasts": comparisons,
            "paired_comparisons_all_arms_vs_optimized_periodic": all_vs_per,
            "calibration_summary": calibration,
            "delayed_evidence_sensitivity": delayed,
            "notes": {
                "primary_mask": "closed-loop own histories; fixed-reference history diagnostics reported separately",
                "no_confirmatory_significance_claim": "all intervals descriptive percentile bootstrap; shared training dependence across rotations",
                "oracle_diagnostic_only": "exact_min_block_CE_oracle uses labels and is diagnostic only",
            },
        }
    # descriptive researcher screens
    def pm(r, p, K, arm, metric="macro_f1_19"):
        vals = []
        for s in SEEDS:
            v = indep[(r, s, K, arm, p)][metric]
            vals.append(float(v))
        return float(np.mean(vals))
    def overall_delta(K, arm_a, arm_b, metric="macro_f1_19"):
        ds = []
        for r in ROTS:
            for p in GROUPS[r]:
                ds.append(pm(r, p, K, arm_a, metric) - pm(r, p, K, arm_b, metric))
        return float(np.mean(ds)), int(sum(x > 0 for x in ds)), ds
    d10_per, pos10, _ = overall_delta(10, "C2", "optimized_periodic")
    d10_ent, _, _ = overall_delta(10, "C2", "entropy_heuristic")
    d10_sig, _, _ = overall_delta(10, "C2", "signal_change_heuristic")
    d10_e1, _, _ = overall_delta(10, "C2", "C2_E1_only")
    d10_shuf, _, _ = overall_delta(10, "C2", "C2_shuffled")
    d5_per, _, _ = overall_delta(5, "C2", "optimized_periodic")
    # PB-N6B primary E2-E1 realized gain overall17
    e2e1_10 = None; e2e1_5 = None
    for c in n6b["budgets"]["10"]["paired_comparisons"]:
        if c["comparison"] == "E2_true_minus_E1_true" and c["metric"] == "realized_gain" and c["level"] == "overall17":
            e2e1_10 = float(c["mean"])
    for c in n6b["budgets"]["5"]["paired_comparisons"]:
        if c["comparison"] == "E2_true_minus_E1_true" and c["metric"] == "realized_gain" and c["level"] == "overall17":
            e2e1_5 = float(c["mean"])
    screens = [
        {"screen": "K10 C2-periodic >=0.010 absolute Macro-F1", "value": d10_per, "threshold": 0.010,
         "passed": bool(d10_per >= 0.010), "metric": "macro_f1_19", "K": 10},
        {"screen": "C2 greater than both entropy and signal change (K10)", "value": {"C2_minus_entropy": d10_ent, "C2_minus_signal": d10_sig},
         "threshold": 0.0, "passed": bool(d10_ent > 0 and d10_sig > 0), "metric": "macro_f1_19", "K": 10},
        {"screen": "K10 C2-C2_E1_only >=0.005", "value": d10_e1, "threshold": 0.005,
         "passed": bool(d10_e1 >= 0.005), "metric": "macro_f1_19", "K": 10},
        {"screen": "K10 C2 greater than C2_shuffled", "value": d10_shuf, "threshold": 0.0,
         "passed": bool(d10_shuf > 0), "metric": "macro_f1_19", "K": 10},
        {"screen": "K10 >=12/17 participants positive C2 vs periodic", "value": pos10, "threshold": 12,
         "passed": bool(pos10 >= 12), "metric": "macro_f1_19", "K": 10},
        {"screen": "K5 C2-periodic >= -0.005", "value": d5_per, "threshold": -0.005,
         "passed": bool(d5_per >= -0.005), "metric": "macro_f1_19", "K": 5},
        {"screen": "Positive primary E2-E1 held-out realized CE gain (K10)", "value": e2e1_10, "threshold": 0.0,
         "passed": bool(e2e1_10 is not None and e2e1_10 > 0), "metric": "PB-N6B realization_gain", "K": 10,
         "K5_value": e2e1_5},
    ]
    out["descriptive_researcher_screens"] = {"screens": screens,
        "statement": "Tabulated descriptive screens only; no research decision, recommendation or confirmatory significance claim made."}
    out["status"] = "COMPLETE"
    outp = os.path.join(PB_DIR, "PB_N6A_PB_N6E_RESULTS.json")
    json.dump(out, open(outp, "w"), indent=2); open(outp, "a").write("\n")
    print("FINAL_RESULTS", os.path.getsize(outp), "bytes; screens", [(s["screen"], s["passed"]) for s in screens])


if __name__ == "__main__":
    main()

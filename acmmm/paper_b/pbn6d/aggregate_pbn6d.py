#!/usr/bin/env python3
"""Aggregate PB-N6C+N6D all-arm results and diagnostics publicly (no private IDs)."""
from __future__ import annotations
import json, os, time, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn6"
ROTS = [0, 1, 2, 3]; SEEDS = [2027, 2028, 2029]; KS = [5, 10]
GROUPS = {0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"], 1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
          2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"], 3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"]}
N6C_ARMS = ["C1", "C2", "C3"]
N6D_LEARNED = ["C2_E1_only", "C2_no_GRU", "C2_delayed", "C2_shuffled", "myopic_ridge"]
N6D_HIST = ["optimized_periodic", "uniform_random_historical_10", "entropy_heuristic",
            "signal_change_heuristic", "PB_N4_B_ridge", "PB_N4_C_mlp", "exact_min_block_CE_oracle"]
ALL_ARMS = ["optimized_periodic", "uniform_random_historical_10", "entropy_heuristic", "signal_change_heuristic",
            "PB_N4_B_ridge", "PB_N4_C_mlp", "C1", "C2", "C3", "C2_E1_only", "C2_no_GRU", "C2_delayed",
            "C2_shuffled", "myopic_ridge", "exact_min_block_CE_oracle"]
LEARNED_ARMS = ["C1", "C2", "C3", "C2_E1_only", "C2_no_GRU", "C2_delayed", "C2_shuffled", "myopic_ridge"]
METRICS = ["ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18"]


def mean(vals):
    v = [float(x) for x in vals if x is not None and np.isfinite(float(x))]
    return float(np.mean(v)) if v else None


def main():
    n6c = {}; n6d = {}; hashes = {}
    for r in ROTS:
        for s in SEEDS:
            fp = os.path.join(PRIV, "receipts", f"N6C_rotation{r}_seed{s}.json")
            n6c[(r, s)] = json.load(open(fp)); hashes[os.path.basename(fp)] = hashlib.sha256(open(fp, "rb").read()).hexdigest()
            fp = os.path.join(PRIV, "receipts", f"N6D_rotation{r}_seed{s}.json")
            n6d[(r, s)] = json.load(open(fp)); hashes[os.path.basename(fp)] = hashlib.sha256(open(fp, "rb").read()).hexdigest()
    out = {
        "schema": "cmj-pbn6d-public-results-v1",
        "stage": "PB-N6D — Controls and ablations",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arms": ALL_ARMS, "learned_arms": LEARNED_ARMS, "seeds": SEEDS, "budgets_K": KS,
        "privacy": "Public aggregate only; no participant IDs/private records/weights/logits. Private receipts hashed.",
        "private_receipt_sha256": hashes,
        "historical_parity_note": "Historical controls reran frozen rules and matched stored PB-N3D/PB-N4 metrics exactly; see CMJ_PBN6D_VERIFICATION_RECEIPT.json.",
        "derived_from_stage_results": ["acmmm/paper_b/pbn6c/CMJ_PBN6C_RESULTS.json", "acmmm/paper_b/pbn6d/CMJ_PBN6D_RESULTS.json"],
        "budgets": {},
    }
    for K in KS:
        # gather per-participant per-seed closed_loop records
        raw = {}  # (r,p,arm) -> list per seed records
        fixed_raw = {}  # learned arms fixed ref
        calib = {}  # arm -> list of overall calibration dict across r,s
        for r in ROTS:
            for s in SEEDS:
                bc = n6c[(r, s)]["budgets"][str(K)]["arm_results"]
                bd = n6d[(r, s)]["budgets"][str(K)]
                for arm in N6C_ARMS:
                    calib.setdefault(arm, []).append(bc[arm]["calibration_summary"]["overall"])
                    for p in GROUPS[r]:
                        raw.setdefault((r, p, arm), []).append(bc[arm]["per_participant"][p]["closed_loop"])
                        fixed_raw.setdefault((r, p, arm), []).append(bc[arm]["per_participant"][p]["fixed_reference"])
                for arm in N6D_LEARNED:
                    ar = bd["learned_arm_results"][arm]
                    calib.setdefault(arm, []).append(ar["calibration_summary"]["overall"])
                    for p in GROUPS[r]:
                        raw.setdefault((r, p, arm), []).append(ar["per_participant"][p]["closed_loop"])
                        fixed_raw.setdefault((r, p, arm), []).append(ar["per_participant"][p]["fixed_reference"])
                for arm in N6D_HIST:
                    ar = bd["historical_arm_results"][arm]
                    for p in GROUPS[r]:
                        raw.setdefault((r, p, arm), []).append(ar["per_participant"][p]["closed_loop"])
        def part_closed(r, p, arm):
            recs = raw[(r, p, arm)]
            d = {mt: mean([x["metrics"][mt] for x in recs]) for mt in METRICS}
            d["n_rows"] = mean([x["n_rows"] for x in recs]); d["visual_count"] = mean([x["visual_count"] for x in recs])
            d["forced_final_fraction"] = mean([x.get("forced_final_fraction") for x in recs])
            d["offset_distribution"] = [mean([x["offset_distribution"][j] for x in recs]) for j in range(K)]
            d["offset_counts"] = [mean([x["offset_counts"][j] for x in recs]) for j in range(K)]
            for st in ("transition", "nontransition"):
                vals = [x["transition_diagnostics"].get(st) for x in recs if x["transition_diagnostics"].get(st) is not None]
                for mt in ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18"):
                    d[f"{st}_{mt}"] = mean([v[mt] for v in vals]) if vals else None
                d[f"{st}_n_blocks"] = mean([v["n_blocks"] for v in vals]) if vals else None
            d["transition_fraction"] = mean([x["transition_diagnostics"].get("transition_fraction") for x in recs])
            co = "controller_overhead"
            for fld in ("decision_blocks", "decision_queries", "avg_queries_per_block", "rows_scanned", "entropy_probes",
                        "controller_wall_seconds", "controller_query_wall_seconds", "block_execution_wall_seconds",
                        "total_wall_seconds", "mean_wall_seconds_per_replicate"):
                vals = [x[co].get(fld) for x in recs if x.get(co) and x[co].get(fld) is not None]
                d[f"runtime_{fld}"] = mean(vals) if vals else None
            sa = "sparse_accounting"
            d["sparse_visual_rows_fetched"] = mean([x[sa].get("visual_rows_fetched", x[sa].get("visual_rows_fetched_per_replicate")) for x in recs])
            d["sparse_visual_feature_bytes_fetched"] = mean([x[sa].get("visual_feature_bytes_fetched", x[sa].get("visual_feature_bytes_fetched_per_replicate")) for x in recs])
            d["sparse_fetch_indices_authorized_exact_all"] = all(bool(x[sa].get("fetch_indices_authorized_exact", x[sa].get("fetch_indices_authorized_exact_all_replicates", False))) for x in recs)
            return d
        def part_fixed(r, p, arm):
            if (r, p, arm) not in fixed_raw: return None
            recs = fixed_raw[(r, p, arm)]
            d = {mt: mean([x["metrics"][mt] for x in recs]) for mt in METRICS}
            d["visual_count"] = mean([x["visual_count"] for x in recs]); d["n_rows"] = mean([x["n_rows"] for x in recs])
            d["forced_final_fraction"] = mean([x.get("forced_final_fraction") for x in recs])
            d["offset_distribution"] = [mean([x["offset_distribution"][j] for x in recs]) for j in range(K)]
            return d
        pm = {}; fm = {}
        for r in ROTS:
            for p in sorted(GROUPS[r], key=lambda x: int(x.split("_")[1])):
                for arm in ALL_ARMS:
                    pm[(r, p, arm)] = part_closed(r, p, arm)
                    if arm in LEARNED_ARMS:
                        fm[(r, p, arm)] = part_fixed(r, p, arm)
        def summarize(scope, label, keys, arm, source):
            vals = [source[key] for key in keys]
            row = {"scope": scope, "rotation": label, "K": K, "arm": arm, "n_participants": len(vals)}
            for mt in METRICS + ["visual_count", "n_rows", "forced_final_fraction"]:
                row[mt] = mean([v[mt] for v in vals])
            row["offset_distribution"] = [mean([v["offset_distribution"][j] for v in vals]) for j in range(K)]
            if vals and "offset_counts" in vals[0]:
                row["offset_counts_mean"] = [mean([v["offset_counts"][j] for v in vals]) for j in range(K)]
            for st in ("transition", "nontransition"):
                for mt in ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18"):
                    if all(f"{st}_{mt}" in v for v in vals):
                        row[f"{st}_{mt}"] = mean([v[f"{st}_{mt}"] for v in vals])
                if all(f"{st}_n_blocks" in v for v in vals):
                    row[f"{st}_n_blocks"] = mean([v[f"{st}_n_blocks"] for v in vals])
            if source is pm:
                row["transition_fraction"] = mean([v["transition_fraction"] for v in vals])
                for key in sorted(v for v in vals[0].keys() if v.startswith("runtime_")):
                    row[key] = mean([v[key] for v in vals])
                for key in ("sparse_visual_rows_fetched", "sparse_visual_feature_bytes_fetched"):
                    row[key] = mean([v[key] for v in vals])
                row["sparse_fetch_indices_authorized_exact_all"] = bool(all(v["sparse_fetch_indices_authorized_exact_all"] for v in vals))
            return row
        budget = {"arm_summary_closed_loop": [], "arm_summary_fixed_reference": [], "calibration_summary": {}, "delayed_evidence_sensitivity": {}, "notes": {}}
        for arm in ALL_ARMS:
            for r in ROTS:
                keys = [(r, p, arm) for p in sorted(GROUPS[r], key=lambda x: int(x.split("_")[1]))]
                budget["arm_summary_closed_loop"].append(summarize("rotation", r, keys, arm, pm))
            keys_all = [(rr, p, arm) for rr in ROTS for p in sorted(GROUPS[rr], key=lambda x: int(x.split("_")[1]))]
            budget["arm_summary_closed_loop"].append(summarize("overall17", "overall17", keys_all, arm, pm))
            if arm in LEARNED_ARMS:
                for r in ROTS:
                    keys = [(r, p, arm) for p in sorted(GROUPS[r], key=lambda x: int(x.split("_")[1]))]
                    budget["arm_summary_fixed_reference"].append(summarize("rotation", r, keys, arm, fm))
                keys_all = [(rr, p, arm) for rr in ROTS for p in sorted(GROUPS[rr], key=lambda x: int(x.split("_")[1]))]
                budget["arm_summary_fixed_reference"].append(summarize("overall17", "overall17", keys_all, arm, fm))
        for arm in LEARNED_ARMS:
            ovs = calib[arm]
            keys = sorted(set().union(*[set(o.keys()) for o in ovs]))
            budget["calibration_summary"][arm] = {k: mean([o.get(k) for o in ovs]) for k in keys}
        # delayed evidence sensitivity C2 (N6C) vs C2_delayed (N6D): blockwise action agreement and offset L1
        agreement_rows = []; diff_rows = []
        for r in ROTS:
            for p in sorted(GROUPS[r], key=lambda x: int(x.split("_")[1])):
                per_seed_agree = []; per_seed_l1 = []; per_seed_fdiff = []
                for s in SEEDS:
                    a2 = np.asarray(n6c[(r, s)]["budgets"][str(K)]["arm_results"]["C2"]["per_participant"][p]["closed_loop"]["actions"], dtype=np.int64)
                    ad = np.asarray(n6d[(r, s)]["budgets"][str(K)]["learned_arm_results"]["C2_delayed"]["per_participant"][p]["closed_loop"]["actions"], dtype=np.int64)
                    per_seed_agree.append(float(np.mean(a2 == ad)))
                    d2 = np.bincount(a2, minlength=K).astype(float) / a2.size
                    dd = np.bincount(ad, minlength=K).astype(float) / ad.size
                    per_seed_l1.append(float(0.5 * np.sum(np.abs(d2 - dd))))
                    per_seed_fdiff.append(float(np.mean(ad == K - 1) - np.mean(a2 == K - 1)))
                agreement_rows.append((r, p, mean(per_seed_agree), mean(per_seed_l1), mean(per_seed_fdiff)))
        def summ_delay(scope, label, rows):
            return {"scope": scope, "rotation": label, "K": K, "n_participants": len(rows),
                    "mean_block_action_agreement": mean([x[2] for x in rows]),
                    "mean_offset_distribution_l1": mean([x[3] for x in rows]),
                    "mean_forced_final_fraction_delayed_minus_c2": mean([x[4] for x in rows]),
                    "action_agreement_by_participant_anonymous": sorted([float(x[2]) for x in rows])}
        for r in ROTS:
            rows = [x for x in agreement_rows if x[0] == r]
            budget["delayed_evidence_sensitivity"][f"rotation{r}"] = summ_delay("rotation", r, rows)
        budget["delayed_evidence_sensitivity"]["overall17"] = summ_delay("overall17", "overall17", agreement_rows)
        budget["notes"]["candidate_value_calibration"] = "final-model policy-fit predictions vs realized supervised OOF/direct target; descriptive calibration, not decision-time labels."
        budget["notes"]["transition_diagnostics"] = "transition block has >=1 within-block adjacent label change; labels used posthoc only."
        budget["notes"]["offset_distribution"] = "acquisition offset frequencies averaged seeds then participants; forced_final_fraction = offset K-1 fraction."
        out["budgets"][str(K)] = budget
    out["status"] = "COMPLETE"
    outp = os.path.join(HERE, "CMJ_PBN6D_RESULTS.json")
    json.dump(out, open(outp, "w"), indent=2); open(outp, "a").write("\n")
    print("N6D_AGG", os.path.getsize(outp), "bytes")


if __name__ == "__main__":
    main()

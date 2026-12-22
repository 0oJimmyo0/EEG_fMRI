#!/usr/bin/env python3
"""Aggregate PB-N6C private receipts into public-safe closed-loop + fixed-ref results."""
from __future__ import annotations
import json, os, time, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn6"
ROTS = [0, 1, 2, 3]; SEEDS = [2027, 2028, 2029]; KS = [5, 10]; ARMS = ["C1", "C2", "C3"]
GROUPS = {0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"], 1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
          2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"], 3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"]}
METRICS = ["ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18"]


def mean(vals):
    v = [float(x) for x in vals if x is not None]
    return float(np.mean(v)) if v else None


def main():
    raw = {}
    hashes = {}
    for r in ROTS:
        for s in SEEDS:
            fp = os.path.join(PRIV, "receipts", f"N6C_rotation{r}_seed{s}.json")
            raw[(r, s)] = json.load(open(fp)); hashes[os.path.basename(fp)] = hashlib.sha256(open(fp, "rb").read()).hexdigest()
    out = {"schema": "cmj-pbn6c-public-results-v1", "stage": "PB-N6C — Sequential acquisition policies",
           "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "arms": ARMS, "seeds": SEEDS, "budgets_K": KS,
           "primary_metric": "participant-mean 19-class Macro-F1 under own evolving closed-loop history",
           "fixed_reference_note": "fixed-reference-history optimistic diagnostics reported separately; not primary",
           "privacy": "Public aggregate only; no participant IDs/private records/logits/weights.",
           "private_receipt_sha256": hashes, "budgets": {}}
    for K in KS:
        budget = {"arm_summary_closed_loop": [], "arm_summary_fixed_reference": [], "paired_closed_vs_fixed": []}
        # participant seed mean store
        pseed = {}
        for r in ROTS:
            for p in sorted(GROUPS[r], key=lambda x: int(x.split("_")[1])):
                for arm in ARMS:
                    for mode in ("closed_loop", "fixed_reference"):
                        vals = []
                        for s in SEEDS:
                            pp = raw[(r, s)]["budgets"][str(K)]["arm_results"][arm]["per_participant"][p]
                            vals.append(pp[mode])
                        pseed[(r, p, arm, mode)] = vals
        def part_mean(r, p, arm, mode):
            vals = pseed[(r, p, arm, mode)]
            d = {}
            for mt in METRICS:
                d[mt] = mean([v["metrics"][mt] for v in vals])
            d["visual_count"] = mean([v["visual_count"] for v in vals])
            d["forced_final_fraction"] = mean([v.get("forced_final_fraction") for v in vals])
            if mode == "closed_loop":
                d["total_wall_seconds"] = mean([v["controller_overhead"]["total_wall_seconds"] for v in vals])
                d["controller_wall_seconds"] = mean([v["controller_overhead"]["controller_wall_seconds"] for v in vals])
                d["avg_queries_per_block"] = mean([v["controller_overhead"]["avg_queries_per_block"] for v in vals])
                d["decision_queries"] = mean([v["controller_overhead"]["decision_queries"] for v in vals])
                d["visual_feature_bytes_fetched"] = mean([v["sparse_accounting"]["visual_feature_bytes_fetched"] for v in vals])
                d["fetch_indices_authorized_exact"] = all(bool(v["sparse_accounting"]["fetch_indices_authorized_exact"]) for v in vals)
                d["offset_distribution"] = [mean([v["offset_distribution"][j] for v in vals]) for j in range(K)]
                # transition mean
                for st in ("transition", "nontransition"):
                    vals_st = [v["transition_diagnostics"].get(st) for v in vals if v["transition_diagnostics"].get(st) is not None]
                    if vals_st:
                        d[f"{st}_ce"] = mean([x["ce"] for x in vals_st])
                        d[f"{st}_accuracy"] = mean([x["accuracy"] for x in vals_st])
                        d[f"{st}_macro_f1_19"] = mean([x["macro_f1_19"] for x in vals_st])
                    else:
                        d[f"{st}_ce"] = None; d[f"{st}_accuracy"] = None; d[f"{st}_macro_f1_19"] = None
            return d
        pm = {}
        for r in ROTS:
            for p in sorted(GROUPS[r], key=lambda x: int(x.split("_")[1])):
                for arm in ARMS:
                    for mode in ("closed_loop", "fixed_reference"):
                        pm[(r, p, arm, mode)] = part_mean(r, p, arm, mode)
        def summarize(scope, rot_label, participants_keys, arm, mode):
            vals = [pm[(r, p, arm, mode)] for (r, p) in participants_keys]
            row = {"scope": scope, "rotation": rot_label, "K": K, "arm": arm, "mode": mode, "n_participants": len(vals)}
            for mt in METRICS + ["visual_count", "forced_final_fraction"]:
                row[mt] = mean([v[mt] for v in vals])
            if mode == "closed_loop":
                for mt in ["total_wall_seconds", "controller_wall_seconds", "avg_queries_per_block", "decision_queries", "visual_feature_bytes_fetched"]:
                    row[mt] = mean([v[mt] for v in vals])
                row["fetch_indices_authorized_exact_all"] = bool(all(v["fetch_indices_authorized_exact"] for v in vals))
                row["offset_distribution"] = [mean([v["offset_distribution"][j] for v in vals]) for j in range(K)]
                for st in ("transition", "nontransition"):
                    for mt in ("ce", "accuracy", "macro_f1_19"):
                        row[f"{st}_{mt}"] = mean([v[f"{st}_{mt}"] for v in vals])
            return row
        for K_arm in ARMS:
            for mode, target in (("closed_loop", "arm_summary_closed_loop"), ("fixed_reference", "arm_summary_fixed_reference")):
                for r in ROTS:
                    keys = [(r, p) for p in sorted(GROUPS[r], key=lambda x: int(x.split("_")[1]))]
                    budget[target].append(summarize("rotation", r, keys, K_arm, mode))
                keys_all = [(r, p) for r in ROTS for p in sorted(GROUPS[r], key=lambda x: int(x.split("_")[1]))]
                budget[target].append(summarize("overall17", "overall17", keys_all, K_arm, mode))
            # paired closed vs fixed macro_f1 participant deltas (anonymous sorted)
            for r in [0, 1, 2, 3, "overall17"]:
                keys = [(r, p) for p in sorted(GROUPS[r], key=lambda x: int(x.split("_")[1]))] if r != "overall17" else [(rr, p) for rr in ROTS for p in sorted(GROUPS[rr], key=lambda x: int(x.split("_")[1]))]
                deltas = [pm[(rr, p, K_arm, "closed_loop")]["macro_f1_19"] - pm[(rr, p, K_arm, "fixed_reference")]["macro_f1_19"] for rr, p in keys]
                budget["paired_closed_vs_fixed"].append({
                    "arm": K_arm, "rotation": r, "metric": "macro_f1_19", "n_participants": len(deltas),
                    "mean_delta_closed_minus_fixed": float(np.mean(deltas)),
                    "median_delta": float(np.median(deltas)),
                    "positive_count": int(np.sum(np.array(deltas) > 0)),
                    "raw_participant_deltas_anonymous_sorted": sorted([float(x) for x in deltas]),
                })
        # calibration summary averaged across rotation/seed per arm
        budget["calibration_summary_overall"] = {}
        for arm in ARMS:
            ovs = [raw[(r, s)]["budgets"][str(K)]["arm_results"][arm]["calibration_summary"]["overall"]
                   for r in ROTS for s in SEEDS]
            budget["calibration_summary_overall"][arm] = {
                k: mean([o.get(k) for o in ovs]) for k in sorted(set().union(*[set(o.keys()) for o in ovs]))
            }
        out["budgets"][str(K)] = budget
    out["status"] = "COMPLETE"
    outp = os.path.join(HERE, "CMJ_PBN6C_RESULTS.json")
    json.dump(out, open(outp, "w"), indent=2); open(outp, "a").write("\n")
    print("N6C_AGG", os.path.getsize(outp), "bytes")


if __name__ == "__main__":
    main()

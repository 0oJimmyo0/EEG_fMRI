#!/usr/bin/env python3
"""Aggregate PB-N3D/PB-N4/PB-N5 results, paired bootstrap CIs and public-safe tables."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
P3D = os.path.join(PRIV, "pbn3d")
P4 = os.path.join(PRIV, "pbn4")
P5 = os.path.join(PRIV, "pbn5")
SEEDS = [2027, 2028, 2029]
KS = [2, 3, 5, 10]
EVAL = {
    0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"],
    1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
    2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"],
    3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"],
}
SCALARS = ["macro_f1_19", "foreground_macro_f1_18", "ce", "accuracy", "visual_count", "visual_reads_per_1000_rows", "visual_acquisition_rate", "evaluation_rows_per_second"]
PRIMARY = "macro_f1_19"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def avg_metrics(list_of_metrics):
    out = {}
    for k in SCALARS:
        vals = [m[k] for m in list_of_metrics if k in m]
        if vals:
            out[k] = float(np.mean(vals))
    if all("per_class_recall_19" in m for m in list_of_metrics):
        out["per_class_recall_19"] = np.mean([np.asarray(m["per_class_recall_19"], dtype=np.float64) for m in list_of_metrics], axis=0)
    if all("confusion_matrix_19" in m for m in list_of_metrics):
        out["confusion_matrix_19"] = np.mean([np.asarray(m["confusion_matrix_19"], dtype=np.float64) for m in list_of_metrics], axis=0)
    oh_keys = ["decision_steps", "candidate_forward_evals", "entropy_probes", "rows_scanned", "wall_seconds"]
    out["overhead"] = {}
    for k in oh_keys:
        vals = [m.get("controller_overhead", {}).get(k, 0.0) for m in list_of_metrics if "controller_overhead" in m]
        if vals:
            out["overhead"][k] = float(np.mean(vals))
    for k in ("deliveries", "discarded_end_of_stream"):
        vals = [m[k] for m in list_of_metrics if k in m]
        if vals:
            out[k] = float(np.mean(vals))
    return out

def collect_all():
    # raw[rotation][K][arm][mode][participant][seed] = metric dict
    raw = {k: {K: {} for K in KS} for k in range(4)}
    file_hashes = {"pbn3d": [], "pbn4": [], "pbn5": []}
    for k in range(4):
        for s in SEEDS:
            d3 = json.load(open(os.path.join(P3D, "metrics", f"baselines_rotation{k}_seed{s}.json"), encoding="utf-8"))
            d4 = json.load(open(os.path.join(P4, "metrics", f"policy_rotation{k}_seed{s}.json"), encoding="utf-8"))
            d5 = json.load(open(os.path.join(P5, "metrics", f"ablations_rotation{k}_seed{s}.json"), encoding="utf-8"))
            file_hashes["pbn3d"].append({"path": os.path.join(P3D, "metrics", f"baselines_rotation{k}_seed{s}.json"), "sha256": sha(os.path.join(P3D, "metrics", f"baselines_rotation{k}_seed{s}.json"))})
            file_hashes["pbn4"].append({"path": os.path.join(P4, "metrics", f"policy_rotation{k}_seed{s}.json"), "sha256": sha(os.path.join(P4, "metrics", f"policy_rotation{k}_seed{s}.json"))})
            file_hashes["pbn5"].append({"path": os.path.join(P5, "metrics", f"ablations_rotation{k}_seed{s}.json"), "sha256": sha(os.path.join(P5, "metrics", f"ablations_rotation{k}_seed{s}.json"))})
            for K in KS:
                bucket = raw[k][K]
                def put(arm, mode, p, met):
                    bucket.setdefault(arm, {}).setdefault(mode, {}).setdefault(p, {})[s] = met
                # PB-N3D baselines (closed-loop actual policy)
                arms3 = d3["budgets"][str(K)]["arms"]
                for off in range(K):
                    arm = f"fixed_periodic_offset_{off}"
                    for p in EVAL[k]:
                        put(arm, "actual", p, arms3[arm][p])
                for arm in ("optimized_periodic_offset", "signal_change_heuristic", "entropy_heuristic"):
                    for p in EVAL[k]:
                        put(arm, "actual", p, arms3[arm][p])
                rep_arms = [f"uniform_random_offset_rep{r:02d}" for r in range(10)]
                for p in EVAL[k]:
                    rm = [arms3[arm][p] for arm in rep_arms]
                    avg = avg_metrics(rm)
                    avg["controller_overhead"] = {"decision_steps": float(np.mean([x["controller_overhead"].get("decision_steps", 0) for x in rm])),
                                                  "candidate_forward_evals": 0.0, "entropy_probes": 0.0, "rows_scanned": 0.0,
                                                  "wall_seconds": float(np.mean([x["controller_overhead"].get("wall_seconds", 0.0) for x in rm]))}
                    put("uniform_random_offset", "actual", p, avg)
                # PB-N4 policies
                ev4 = d4["budgets"][str(K)]["evaluation"]
                for pol in ("A_timing", "B_ridge", "C_mlp_utility", "D_oracle_imitation", "E_label_oracle_diagnostic_only"):
                    for mode in ("closed_loop", "optimistic_reference_history"):
                        for p in EVAL[k]:
                            put(pol, mode, p, ev4[pol][mode][p])
                # PB-N5 ablations
                ev5 = d5["budgets"][str(K)]["evaluation"]
                for pol in ("A1_ridge_no_inertial_change", "A2_ridge_no_gru_history", "A3_ridge_permuted_targets", "A6_ridge_history_sensitivity"):
                    for mode in ("closed_loop", "optimistic_reference_history"):
                        for p in EVAL[k]:
                            put(pol, mode, p, ev5[pol][mode][p])
                delayed = d5["budgets"][str(K)]["delayed_visual_availability"]
                for arm, structures in delayed.items():
                    for p in EVAL[k]:
                        put(arm, "closed_loop", p, structures[p])
    return raw, file_hashes


def seed_average_arm(raw, k, K, arm, mode, p):
    d = raw[k][K][arm][mode][p]
    return avg_metrics([d[s] for s in SEEDS])


def bootstrap_stats(learned_vals, base_vals, indices, pids):
    d = np.asarray(learned_vals, dtype=np.float64) - np.asarray(base_vals, dtype=np.float64)
    draws = d[indices].mean(axis=1)
    ci = np.percentile(draws, [2.5, 97.5], method="linear")
    mean_d = float(d.mean())
    sd = float(d.std(ddof=1)) if d.size > 1 else 0.0
    dz = float(mean_d / sd) if sd > 0 else 0.0
    return {
        "n_participants": int(d.size),
        "mean_delta": mean_d,
        "bootstrap_ci_low": float(ci[0]),
        "bootstrap_ci_high": float(ci[1]),
        "positive_count": int(np.sum(d > 0)),
        "negative_count": int(np.sum(d < 0)),
        "zero_count": int(np.sum(d == 0)),
        "cohen_dz": dz,
        "raw_participant_deltas_anonymous_sorted": [float(x) for x in np.sort(d)],
        "private_participant_deltas": {pids[i]: float(d[i]) for i in range(d.size)},
    }


def main():
    raw, file_hashes = collect_all()
    baseline_arms = None
    arm_summary = []
    comparisons = []
    posthoc = {}
    arm_meta = []
    # Build arm summary and establish baseline arms per K from raw rotation0 (same names all rotations).
    for K in KS:
        for arm in raw[0][K].keys():
            for mode in raw[0][K][arm].keys():
                arm_meta.append((arm, mode))
    arm_meta = sorted(set(arm_meta))
    # Categories
    baseline_names = {
        "optimized_periodic_offset", "entropy_heuristic", "signal_change_heuristic", "uniform_random_offset",
    }
    learned_names = {"A_timing", "B_ridge", "C_mlp_utility", "D_oracle_imitation", "A1_ridge_no_inertial_change", "A2_ridge_no_gru_history", "A3_ridge_permuted_targets", "A6_ridge_history_sensitivity"}
    diagnostic_names = {"E_label_oracle_diagnostic_only"}
    delayed_names = {"optimized_periodic_delay1", "optimized_periodic_delay2", "B_ridge_delay1", "B_ridge_delay2"}
    for (arm, mode) in arm_meta:
        if arm.startswith("fixed_periodic_offset_"):
            category = "baseline_fixed_periodic"
        elif arm in baseline_names:
            category = "baseline"
        elif arm in learned_names:
            category = "learned"
        elif arm in diagnostic_names:
            category = "diagnostic"
        elif arm in delayed_names:
            category = "ablation_delayed"
        else:
            category = "other"
        for k in range(4):
            for K in KS:
                if arm not in raw[k][K] or mode not in raw[k][K][arm]:
                    continue
                pids = EVAL[k]
                per_p = {p: seed_average_arm(raw, k, K, arm, mode, p) for p in pids}
                rec = {
                    "rotation": k, "evaluation_group": "G" + str(k), "K": K, "arm": arm, "mode": mode, "category": category,
                    "n_eval_participants": len(pids), "n_seeds": len(SEEDS),
                }
                for key in ("macro_f1_19", "foreground_macro_f1_18", "ce", "accuracy", "visual_count", "visual_reads_per_1000_rows", "visual_acquisition_rate", "evaluation_rows_per_second"):
                    vals = [per_p[p].get(key, np.nan) for p in pids]
                    rec["participant_mean_" + key] = float(np.nanmean(vals))
                rec["mean_per_class_recall_19"] = np.mean([per_p[p]["per_class_recall_19"] for p in pids], axis=0).tolist()
                rec["aggregate_confusion_matrix_mean_counts"] = np.mean([per_p[p]["confusion_matrix_19"] for p in pids], axis=0).tolist()
                oh = {}
                for key in ("decision_steps", "candidate_forward_evals", "entropy_probes", "rows_scanned", "wall_seconds"):
                    vals = [per_p[p].get("overhead", {}).get(key, 0.0) for p in pids]
                    oh[key] = float(np.mean(vals))
                rec["mean_controller_overhead"] = oh
                if any("deliveries" in per_p[p] for p in pids):
                    rec["mean_deliveries"] = float(np.mean([per_p[p].get("deliveries", 0.0) for p in pids]))
                    rec["mean_discarded_end_of_stream"] = float(np.mean([per_p[p].get("discarded_end_of_stream", 0.0) for p in pids]))
                arm_summary.append(rec)
    # Bootstrap indexes per rotation,K using PCG64 seed 2041 reused across comparisons.
    for k in range(4):
        pids = EVAL[k]; n = len(pids)
        for K in KS:
            rng = np.random.Generator(np.random.PCG64(2041))
            indices = rng.integers(0, n, size=(10000, n))
            # gather all baseline arms for this rotation/K mode actual
            base_arm_names = [a for a in raw[k][K].keys() if (a.startswith("fixed_periodic_offset_") or a in baseline_names)]
            # post-hoc best baseline by participant-mean macro_f1_19
            base_scores = {}
            for b in base_arm_names:
                vals = [float(seed_average_arm(raw, k, K, b, "actual", p)["macro_f1_19"]) for p in pids]
                base_scores[b] = float(np.mean(vals))
            best_base = max(sorted(base_scores.keys()), key=lambda b: (base_scores[b], b))
            posthoc[f"rotation{k}_K{K}"] = {"rotation": k, "K": K, "best_baseline": best_base, "baseline_scores": base_scores}
            learned_list = [a for a in learned_names if a in raw[k][K] and "closed_loop" in raw[k][K][a]]
            # Required prespecified comparisons: learned vs optimized periodic, entropy, signal change.
            for pol in sorted(learned_list):
                lv = [float(seed_average_arm(raw, k, K, pol, "closed_loop", p)[PRIMARY]) for p in pids]
                for b in ("optimized_periodic_offset", "entropy_heuristic", "signal_change_heuristic", "uniform_random_offset", best_base):
                    if b not in raw[k][K] or "actual" not in raw[k][K][b]:
                        continue
                    bv = [float(seed_average_arm(raw, k, K, b, "actual", p)[PRIMARY]) for p in pids]
                    st = bootstrap_stats(lv, bv, indices, pids)
                    comparisons.append({
                        "rotation": k, "K": K, "comparison_type": "learned_vs_baseline" if b != best_base else "learned_vs_posthoc_best_comparator_diagnostic",
                        "learned_policy": pol, "baseline": b, "metric": PRIMARY, "mode": "closed_loop",
                        "prespecified_comparator": b in ("optimized_periodic_offset", "entropy_heuristic", "signal_change_heuristic"),
                        **{kk: vv for kk, vv in st.items() if kk != "private_participant_deltas"},
                        "_private": st["private_participant_deltas"],
                    })
                # Optimistic reference-history evaluation separately and difference vs closed-loop.
                ov = [float(seed_average_arm(raw, k, K, pol, "optimistic_reference_history", p)[PRIMARY]) for p in pids]
                st_oc = bootstrap_stats(ov, lv, indices, pids)
                comparisons.append({
                    "rotation": k, "K": K, "comparison_type": "optimistic_reference_history_minus_closed_loop",
                    "learned_policy": pol, "baseline": "same_policy_closed_loop", "metric": PRIMARY, "mode": "optimistic_minus_closed",
                    "prespecified_comparator": False,
                    **{kk: vv for kk, vv in st_oc.items() if kk != "private_participant_deltas"},
                    "_private": st_oc["private_participant_deltas"],
                })
            # A4: MLP utility vs oracle imitation
            if "C_mlp_utility" in raw[k][K] and "D_oracle_imitation" in raw[k][K]:
                for mode in ("closed_loop", "optimistic_reference_history"):
                    cv = [float(seed_average_arm(raw, k, K, "C_mlp_utility", mode, p)[PRIMARY]) for p in pids]
                    dv = [float(seed_average_arm(raw, k, K, "D_oracle_imitation", mode, p)[PRIMARY]) for p in pids]
                    st = bootstrap_stats(cv, dv, indices, pids)
                    comparisons.append({
                        "rotation": k, "K": K, "comparison_type": "A4_mlp_utility_minus_oracle_imitation",
                        "learned_policy": "C_mlp_utility", "baseline": "D_oracle_imitation", "metric": PRIMARY, "mode": mode,
                        "prespecified_comparator": False,
                        **{kk: vv for kk, vv in st.items() if kk != "private_participant_deltas"},
                        "_private": st["private_participant_deltas"],
                    })
            # Delayed visual availability comparisons vs corresponding no-delay closed-loop arm.
            for arm, base_arm in (("optimized_periodic_delay1", "optimized_periodic_offset"), ("optimized_periodic_delay2", "optimized_periodic_offset"), ("B_ridge_delay1", "B_ridge"), ("B_ridge_delay2", "B_ridge")):
                if arm in raw[k][K] and base_arm in raw[k][K]:
                    lv = [float(seed_average_arm(raw, k, K, arm, "closed_loop", p)[PRIMARY]) for p in pids]
                    base_mode = "actual" if base_arm == "optimized_periodic_offset" else "closed_loop"
                    bv = [float(seed_average_arm(raw, k, K, base_arm, base_mode, p)[PRIMARY]) for p in pids]
                    st = bootstrap_stats(lv, bv, indices, pids)
                    comparisons.append({
                        "rotation": k, "K": K, "comparison_type": "delayed_visual_availability_minus_no_delay",
                        "learned_policy": arm, "baseline": base_arm, "metric": PRIMARY, "mode": "closed_loop_delayed",
                        "prespecified_comparator": False,
                        **{kk: vv for kk, vv in st.items() if kk != "private_participant_deltas"},
                        "_private": st["private_participant_deltas"],
                    })
    # Public comparisons strip private deltas and add raw anonymous list already included.
    pub_comparisons = []
    private_comparisons = []
    for c in comparisons:
        priv = c.pop("_private")
        pub_comparisons.append(c)
        cp = dict(c); cp["participant_deltas_with_ids"] = priv
        private_comparisons.append(cp)
    public_results = {
        "schema": "cmj-pbn5-results-v1",
        "stage": "PB-N5 — Ablations and verification",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign_spec_sha256": sha(os.path.abspath(os.path.join(HERE, "..", "pbn3b", "CMJ_PBN3B_CAMPAIGN_SPEC_FROZEN.json"))),
        "primary_metric": "participant-mean 19-class Macro-F1 (fixed labels 0..18, zero_division=0)",
        "public_privacy": "Public results contain aggregate metrics and anonymous sorted participant delta values only; participant IDs/deltas, confusion matrices per participant and full private files remain private.",
        "shared_training_dependence_flag": "Groups rotate across rotations (evaluation/policy-fit/backbone-train roles overlap across rotations); dependence across rotations is present; no confirmatory significance claim is made.",
        "no_empirical_gate": True,
        "bootstrap": {"n_draws": 10000, "rng": "NumPy PCG64 seed 2041, paired participant resample, percentile 2.5/97.5", "primary_metric": PRIMARY},
        "seeds": SEEDS, "budgets_K": KS,
        "per_rotation_K_arm_summary": arm_summary,
        "posthoc_best_baseline": posthoc,
        "paired_comparisons": pub_comparisons,
        "private_files_hashes": file_hashes,
        "status": "COMPLETE",
    }
    with open(os.path.join(HERE, "CMJ_PBN5_RESULTS.json"), "w") as f:
        json.dump(public_results, f, indent=2); f.write("\n")
    # CSV arm summary
    csv_rows = []
    for r in arm_summary:
        row = {k: v for k, v in r.items() if k not in ("mean_per_class_recall_19", "aggregate_confusion_matrix_mean_counts", "mean_controller_overhead")}
        row["mean_controller_decision_steps"] = r["mean_controller_overhead"]["decision_steps"]
        row["mean_controller_candidate_forward_evals"] = r["mean_controller_overhead"]["candidate_forward_evals"]
        row["mean_controller_entropy_probes"] = r["mean_controller_overhead"]["entropy_probes"]
        row["mean_controller_rows_scanned"] = r["mean_controller_overhead"]["rows_scanned"]
        csv_rows.append(row)
    with open(os.path.join(HERE, "CMJ_PBN5_RESULTS_TABLE.csv"), "w", newline="") as f:
        fieldnames = sorted({k for row in csv_rows for k in row.keys()})
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore'); w.writeheader(); w.writerows(csv_rows)
    # CSV paired comparisons
    comp_rows = []
    for c in pub_comparisons:
        comp_rows.append({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in c.items() if k != "raw_participant_deltas_anonymous_sorted"})
    with open(os.path.join(HERE, "CMJ_PBN5_PAIRED_COMPARISONS.csv"), "w", newline="") as f:
        fieldnames = sorted({k for row in comp_rows for k in row.keys()})
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore'); w.writeheader(); w.writerows(comp_rows)
    # Private aggregate
    priv_dir = os.path.join(P5, "results")
    os.makedirs(priv_dir, exist_ok=True)
    with open(os.path.join(priv_dir, "aggregate_private.json"), "w") as f:
        json.dump({"schema": "cmj-pbn5-aggregate-private-v1", "arm_summary": arm_summary, "comparisons": private_comparisons, "posthoc_best_baseline": posthoc}, f, indent=2)
    print("PB-N5 results: arm rows", len(arm_summary), "comparisons", len(pub_comparisons))


if __name__ == "__main__":
    main()

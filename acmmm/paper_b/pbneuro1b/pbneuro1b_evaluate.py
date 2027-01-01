#!/usr/bin/env python3
"""PB-NEURO-1B dev evaluation for Tasks 1,2,3,5 and decomposition tables."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import pbneuro1b_common as B  # noqa: E402
import pbneuro1a_common as A  # noqa: E402


def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def summary_row(row_type, group, arm_a, arm_b, metric, s):
    return {
        "row_type": row_type, "group": group, "arm_a": arm_a, "arm_b": arm_b, "metric": metric,
        "point": s.get("point", s.get("delta")), "ci_low": s.get("ci_low"), "ci_high": s.get("ci_high"),
        "positive_participants": s.get("positive_participants", ""),
        "negative_participants": s.get("negative_participants", ""),
        "tie_participants": s.get("tie_participants", ""),
        "seed_min": s.get("seed_min"), "seed_max": s.get("seed_max"),
        "checkpoint_min": s.get("checkpoint_min"), "checkpoint_max": s.get("checkpoint_max"),
        "p_two_sided_bootstrap": s.get("p_two_sided_bootstrap", ""),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "PB_NEURO1B_PROTOCOL_FROZEN.json"))
    args = ap.parse_args()
    t0 = time.time()
    B.verify_protocol_1b(Path(args.protocol))
    ids = A.split_subject_ids()
    offsets = A.load_offsets_and_counts("dev_test", ids["dev_test"])[2]
    labels = A.load_concat_labels("dev_test", ids["dev_test"]).astype(np.int64)
    onsets = A.load_onsets_concat("dev_test", ids["dev_test"])
    run_keys = [(ck, ps) for ck in B.CHECKPOINT_SEEDS for ps in B.PROBE_SEEDS]
    boot_idx = A.make_bootstrap_indices(n=len(ids["dev_test"]), reps=B.BOOTSTRAP_REPS, seed=B.BOOTSTRAP_SEED)
    disc_dev = A.load_discontinuity_concat("dev_test", ids["dev_test"])
    li_dev, la_dev = B.build_lag_index_availability(disc_dev, offsets, max_lag=B.MAX_LAG)
    support_mask = np.all(la_dev[:, 0, :].astype(bool), axis=1)
    support_subject_counts = [int(np.sum(support_mask[offsets[i]:offsets[i + 1]])) for i in range(len(offsets) - 1)]
    support_meta = {
        "rule": "dev epochs where all four modalities have 32 contiguous available predecessors (K=32 lag32 mask true)",
        "total_epochs": int(support_mask.sum()), "fraction": float(support_mask.mean()),
        "subject_min": int(min(support_subject_counts)), "subject_max": int(max(support_subject_counts)),
        "subjects_with_any": int(sum(c > 0 for c in support_subject_counts)),
        "support_mask_private_saved": True,
    }
    np.savez_compressed(B.PRIVATE_OUT / "receipts" / "dev_support_mask.npz", support_mask=support_mask,
                        subject_counts=np.asarray(support_subject_counts), offsets=offsets)
    uniq_arms = list(B.ONEA_ARMS) + list(B.T1_ARMS) + list(B.T2_ARMS) + list(B.NEW_ALL_ARMS)
    task2_canon = set(["T1_none"] + list(B.T2_ARMS))
    run_metrics = {arm: {} for arm in uniq_arms}
    run_counts = {arm: {} for arm in uniq_arms}
    support_arrays = {arm: {m: {} for m in ("primary_subject_macro_f1", "nll", "fixed5_subject_macro_f1")}
                      for arm in task2_canon}
    decomp_totals = {arm: {} for arm in uniq_arms}
    pair_keys = [f"{a}->{b}" for a in B.STAGE_CODES for b in B.STAGE_CODES]
    for arm in uniq_arms:
        for r in run_keys:
            probs = B.load_probs_for_arm(arm, r[0], r[1], "dev_test")
            m, c = B.per_participant_metrics(probs, labels, offsets, onsets)
            run_metrics[arm][r] = m
            run_counts[arm][r] = c
            pred = probs.argmax(1).astype(np.int64)
            for i in range(len(offsets) - 1):
                a, b = int(offsets[i]), int(offsets[i + 1])
                dec = B.transition_error_decomposition(labels[a:b], pred[a:b], onsets[a:b])
                for pk, dv in dec.items():
                    agg = decomp_totals[arm].setdefault(pk, {"total": 0, "correct": 0,
                                                             "incorrect_persistence": 0, "other_error": 0})
                    for kk in agg:
                        agg[kk] += int(dv[kk])
                if arm in task2_canon:
                    sm = support_mask[a:b]
                    if np.any(sm):
                        ysub = labels[a:b][sm]
                        psub = pred[a:b][sm]
                        prsub = probs[a:b][sm]
                        bun = A.subject_metrics_bundle(ysub, psub, prsub)
                        for key_b in ("primary_subject_macro_f1", "nll", "fixed5_subject_macro_f1"):
                            support_arrays[arm][key_b].setdefault(r, np.zeros(len(offsets) - 1, dtype=np.float64))[i] = bun[key_b]
                    else:
                        for key_b in ("primary_subject_macro_f1", "nll", "fixed5_subject_macro_f1"):
                            support_arrays[arm][key_b].setdefault(r, np.zeros(len(offsets) - 1, dtype=np.float64))[i] = np.nan
        print(f"[eval arms {arm}] elapsed={time.time()-t0:.1f}s", flush=True)

    arm_summaries = {}
    for arm in uniq_arms:
        arm_summaries[arm] = {}
        for metric in B.MAIN_METRICS:
            arm_summaries[arm][metric] = B.summarize_values(
                run_keys, {r: run_metrics[arm][r][metric] for r in run_keys}, boot_idx)
    transition_counts = {}
    for arm in uniq_arms:
        transition_counts[arm] = {}
        for k in B.COUNT_KEYS:
            tot = [float(np.sum(run_counts[arm][r][k])) for r in run_keys]
            transition_counts[arm][k] = {
                "mean_per_run_total": float(np.mean(tot)),
                "min_per_run_total": float(np.min(tot)),
                "max_per_run_total": float(np.max(tot)),
            }

    def make_contrast(a_arm, b_arm):
        out = {}
        for metric in B.MAIN_METRICS:
            out[metric] = B.summarize_contrast(
                run_keys, {r: run_metrics[a_arm][r][metric] for r in run_keys},
                {r: run_metrics[b_arm][r][metric] for r in run_keys}, boot_idx)
        return out

    attribution_names = {
        ("T1_EEG", "T1_none"): "add_one_EEG_minus_none",
        ("T1_EOG", "T1_none"): "add_one_EOG_minus_none",
        ("T1_EMG", "T1_none"): "add_one_EMG_minus_none",
        ("T1_ECG", "T1_none"): "add_one_ECG_minus_none",
        ("T1_noEEG", "T1_all"): "leave_out_noEEG_minus_all",
        ("T1_noEOG", "T1_all"): "leave_out_noEOG_minus_all",
        ("T1_noEMG", "T1_all"): "leave_out_noEMG_minus_all",
        ("T1_noECG", "T1_all"): "leave_out_noECG_minus_all",
    }
    attribution = {}
    p_raw = {}
    for pair, name in attribution_names.items():
        attribution[name] = make_contrast(*pair)
        p_raw[name] = attribution[name]["primary_subject_macro_f1"]["p_two_sided_bootstrap"]
    p_holm = B.holm_adjust(p_raw)
    attribution_multiplicity = {
        "family": "8 task1 add-one/leave-one-out modality attribution contrasts on primary participant-macro F1",
        "method": "Holm-Bonferroni step-down on two-sided paired participant bootstrap p-values (10,000 reps, seed 20270101)",
        "alpha": 0.05, "raw_p": p_raw, "holm_adjusted_p": p_holm,
        "rejected_at_0.05": {k: bool(v < 0.05) for k, v in p_holm.items()},
        "note": "Primary mechanism contrast T1_all vs T1_EEG is reported separately and is not in this attribution family.",
    }
    primary_mechanism = make_contrast(*B.PRIMARY_MECHANISM_CONTRAST)

    # Task 2 temporal range contrasts
    task2_vs_k0 = {}
    task2_incremental = {}
    prev_map = {1: 0, 2: 1, 4: 2, 8: 4, 16: 8, 32: 16}
    for mode in B.TASK2_MODES:
        for k in B.TASK2_K:
            arm = f"K{k}_{mode}"
            task2_vs_k0[f"{arm}_minus_K0"] = make_contrast(arm, "T1_none")
            prev = prev_map[k]
            basearm = "T1_none" if prev == 0 else f"K{prev}_{mode}"
            task2_incremental[f"increment_K{k}_over_K{prev}_{mode}"] = make_contrast(arm, basearm)
    saturation = {f"saturation_K32_minus_K16_{mode}": task2_incremental[f"increment_K32_over_K16_{mode}"]
                  for mode in B.TASK2_MODES}
    # Common-support summaries and contrasts
    support_summary = {}
    for arm in ("T1_none",) + tuple(B.T2_ARMS):
        support_summary[arm] = {}
        for mname in ("primary_subject_macro_f1", "nll", "fixed5_subject_macro_f1"):
            support_summary[arm][mname] = B.summarize_values(run_keys, support_arrays[arm][mname], boot_idx)
    support_contrasts = {}
    for mode in B.TASK2_MODES:
        a32 = f"K32_{mode}"; a16 = f"K16_{mode}"
        for mname in ("primary_subject_macro_f1", "nll"):
            support_contrasts[f"K32_minus_K0_{mode}_{mname}"] = B.summarize_contrast(
                run_keys, support_arrays[a32][mname], support_arrays["T1_none"][mname], boot_idx)
            support_contrasts[f"K32_minus_K16_{mode}_{mname}"] = B.summarize_contrast(
                run_keys, support_arrays[a32][mname], support_arrays[a16][mname], boot_idx)
    task2 = {
        "K_values": list(B.TASK2_K), "modes": list(B.TASK2_MODES),
        "input_layout": "same padded 1552 dims: current512 + band0 cumulative mean padded to 1024 with band1 zero + availability16",
        "K0_alias": "T1_none", "arms_in_results": ["K0"] + list(B.T2_ARMS),
        "contrasts_vs_K0": task2_vs_k0,
        "incremental_conditional_gains": task2_incremental,
        "saturation": saturation,
        "common_support": {"support": support_meta, "arms": support_summary, "contrasts": support_contrasts},
    }

    # Task 3 baseline contrasts
    selection_public = json.loads((B.PUBLIC_OUT / "PB_NEURO1B_SELECTION.json").read_text())
    selected_baseline = selection_public["strongest_new_causal_baseline"]["selected_arm"]
    baseline_contrasts = {}
    for arm in B.NEW_ALL_ARMS:
        baseline_contrasts[f"M_minus_{arm}"] = make_contrast("M", arm)
    for arm in ("legacy", "E", "C", "P", "H", "F", "S"):
        baseline_contrasts[f"M_minus_{arm}"] = make_contrast("M", arm)
    primary_baseline = baseline_contrasts[f"M_minus_{selected_baseline}"]

    # Overall transition error decomposition summary
    decomp_overall = {}
    decomp_rows = []
    for arm in uniq_arms:
        trans_correct = 0; trans_persist = 0; trans_other = 0; trans_total = 0
        for pk in pair_keys:
            dv = decomp_totals[arm].get(pk, {"total": 0, "correct": 0, "incorrect_persistence": 0, "other_error": 0})
            mean_total = dv["total"] / len(run_keys)
            mean_correct = dv["correct"] / len(run_keys)
            mean_persist = dv["incorrect_persistence"] / len(run_keys)
            mean_other = dv["other_error"] / len(run_keys)
            rate = lambda x: (float(x / mean_total) if mean_total > 0 else None)
            decomp_rows.append({
                "arm": arm, "transition_pair": pk,
                "is_stage_change": not pk.split("->")[0] == pk.split("->")[1],
                "mean_count_per_run": mean_total, "mean_correct": mean_correct,
                "mean_incorrect_persistence": mean_persist, "mean_other_error": mean_other,
                "rate_correct": rate(mean_correct), "rate_incorrect_persistence": rate(mean_persist),
                "rate_other_error": rate(mean_other),
            })
            a_lab, b_lab = pk.split("->")
            if a_lab != b_lab:
                trans_total += dv["total"]; trans_correct += dv["correct"]
                trans_persist += dv["incorrect_persistence"]; trans_other += dv["other_error"]
        denom = trans_total if trans_total > 0 else 1
        decomp_overall[arm] = {
            "stage_change_epoch_pairs_total_all_runs": int(trans_total),
            "correct_rate": float(trans_correct / denom),
            "incorrect_persistence_rate": float(trans_persist / denom),
            "other_error_rate": float(trans_other / denom),
            "among_errors_incorrect_persistence_fraction": float(trans_persist / (trans_persist + trans_other))
            if (trans_persist + trans_other) > 0 else None,
            "among_errors_other_fraction": float(trans_other / (trans_persist + trans_other))
            if (trans_persist + trans_other) > 0 else None,
        }

    # Public-safe training receipts summary from run meta
    linear_runs_meta = []
    for arm in B.LINEAR_ARMS:
        for ck, ps in run_keys:
            mp = B.PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / arm / "meta.json"
            if mp.is_file():
                m = json.loads(mp.read_text())
                linear_runs_meta.append((arm, ck, ps, m["selected_epoch"], m["best_val_primary_f1"]))
    neural_runs_meta = []
    for arm in B.NEW_NEURAL_ARMS:
        for ck, ps in run_keys:
            mp = B.PRIVATE_OUT / "runs" / f"ckpt_{ck}" / f"probe_seed_{ps}" / arm / "meta.json"
            if mp.is_file():
                m = json.loads(mp.read_text())
                neural_runs_meta.append((arm, ck, ps, m["selected_epoch"], m["best_val_primary_f1"], m.get("param_count")))
    linear_receipt = {
        "schema": "pbneuro1b-linear-training-public-receipt-v1",
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in B.LINEAR_CFG.items()},
        "n_unique_arms": len(B.T1_ARMS) + len(B.T2_ARMS), "n_runs_expected": 40 * 15,
        "n_runs_found": len(linear_runs_meta), "param_count_per_model": 7765,
        "selected_epoch_mean_by_arm": {arm: float(np.mean([x[3] for x in linear_runs_meta if x[0] == arm]))
                                       for arm in B.LINEAR_ARMS if any(x[0] == arm for x in linear_runs_meta)},
        "best_val_f1_mean_by_arm": {arm: float(np.mean([x[4] for x in linear_runs_meta if x[0] == arm]))
                                    for arm in B.LINEAR_ARMS if any(x[0] == arm for x in linear_runs_meta)},
        "linear_arms": list(B.T1_ARMS) + list(B.T2_ARMS),
        "task1_masks": {k: list(v) for k, v in B.T1_MASKS.items()},
        "task2_K": list(B.TASK2_K), "task2_modes": list(B.TASK2_MODES),
    }
    neural_receipt = {
        "schema": "pbneuro1b-neural-training-public-receipt-v1",
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in B.NEURAL_CFG.items()},
        "n_runs_expected": 4 * 15, "n_runs_found": len(neural_runs_meta),
        "param_counts_declared": {"GRU": 143925, "TCN": 138165, "Attention": 130965, "MLP": 132613},
        "selected_epoch_mean_by_arm": {arm: float(np.mean([x[3] for x in neural_runs_meta if x[0] == arm]))
                                       for arm in B.NEW_NEURAL_ARMS if any(x[0] == arm for x in neural_runs_meta)},
        "best_val_f1_mean_by_arm": {arm: float(np.mean([x[4] for x in neural_runs_meta if x[0] == arm]))
                                    for arm in B.NEW_NEURAL_ARMS if any(x[0] == arm for x in neural_runs_meta)},
        "model_inputs": {"GRU/TCN/Attention": "sequence 33 x 516: lag32..0 masked standardized embeddings + 4 modality availability bits",
                         "MLP": "current standardized 512 only"},
        "max_previous_epochs": 32, "causal": True,
    }
    markov_receipt_path = B.PRIVATE_OUT / "receipts" / "markov_receipt.json"
    markov_private = json.loads(markov_receipt_path.read_text()) if markov_receipt_path.is_file() else {}
    markov_public = {
        "schema": "pbneuro1b-markov-public-receipt-v1",
        "smooth_alpha": B.MARKOV_SMOOTH_ALPHA,
        "param_count": markov_private.get("param_count", {"emission_C": 2565, "transition": 25, "prior": 5, "total": 2595}),
        "emission": "1A C selected current-only linear readout probabilities",
        "transition_prior_estimation": "source_train labels only; ordered stage transition counts with Laplace alpha=1; source stage marginal prior",
        "filter": "reset at subject start and any modality discontinuity -> posterior=emission; else prior_t=T@posterior_{t-1}; posterior_t ∝ prior_t*(q_t/source_prior), normalized (source prior removed once)",
        "n_runs": len(markov_private.get("records", [])),
    }
    (B.PUBLIC_OUT / "PB_NEURO1B_LINEAR_TRAINING_RECEIPT.json").write_text(json.dumps(clean_json(linear_receipt), indent=2))
    (B.PUBLIC_OUT / "PB_NEURO1B_NEURAL_TRAINING_RECEIPT.json").write_text(json.dumps(clean_json(neural_receipt), indent=2))
    (B.PUBLIC_OUT / "PB_NEURO1B_MARKOV_RECEIPT.json").write_text(json.dumps(clean_json(markov_public), indent=2))

    results = {
        "schema": "pbneuro1b-results-v1",
        "generated_utc": B.utcnow(),
        "protocol_sha256": B.sha256_file(Path(args.protocol)),
        "base_head": "7aeb965a443321071ff0165df9eec84398e270e5",
        "dev_participants": 20, "dev_epochs": int(labels.shape[0]),
        "checkpoint_seeds": list(B.CHECKPOINT_SEEDS), "probe_seeds": list(B.PROBE_SEEDS),
        "bootstrap": {"seed": B.BOOTSTRAP_SEED, "replicates": B.BOOTSTRAP_REPS,
                      "unit": "participant", "averaging": "within-participant seed and checkpoint mean",
                      "shared_indices": True},
        "arms": arm_summaries,
        "task1_attribution": {
            "arms": list(B.T1_ARMS), "masks": {k: list(v) for k, v in B.T1_MASKS.items()},
            "contrasts": attribution, "multiplicity": attribution_multiplicity,
            "add_one_definition": "single historical modality vs no history (T1_m vs T1_none)",
            "leave_one_out_definition": "all except modality vs all history (T1_no<m> vs T1_all)",
        },
        "primary_mechanism": {"contrast": "T1_all_minus_T1_EEG", "summary": primary_mechanism},
        "task2_temporal_range": task2,
        "task3_baselines": {
            "new_arms": list(B.NEW_ALL_ARMS), "new_causal_baselines": list(B.NEW_BASELINE_ARMS),
            "reused_1a_arms": list(B.ONEA_ARMS),
            "selected_strongest_new_causal_baseline": selected_baseline,
            "selection_rule": selection_public["strongest_new_causal_baseline"]["selection_metric"],
            "contrasts_M_minus_baselines": baseline_contrasts,
            "primary_baseline": {"contrast": f"M_minus_{selected_baseline}", "summary": primary_baseline},
            "param_counts": {"legacy": 0, "E": 645, "C": 2565, "P": 2565, "H": 3925, "F": 7765,
                             "S": 107677, "M": 107677, "GRU": 143925, "TCN": 138165,
                             "Attention": 130965, "Markov": 2595, "MLP": 132613,
                             "T1_linear": 7765, "T2_linear": 7765},
        },
        "transition_counts": transition_counts,
        "error_decomposition": {"overall": decomp_overall, "pair_rows_private_csv": "PB_NEURO1B_ERROR_DECOMPOSITION.csv"},
    }
    public_results = clean_json(results)
    (B.PUBLIC_OUT / "PB_NEURO1B_RESULTS.json").write_text(json.dumps(public_results, indent=2, sort_keys=True))

    # CSV tables
    fields = ["row_type", "group", "arm_a", "arm_b", "metric", "point", "ci_low", "ci_high",
              "positive_participants", "negative_participants", "tie_participants",
              "seed_min", "seed_max", "checkpoint_min", "checkpoint_max", "p_two_sided_bootstrap"]
    comp_rows = []
    for arm in uniq_arms:
        for metric in B.MAIN_METRICS:
            comp_rows.append(summary_row("arm", "all", arm, "", metric, arm_summaries[arm][metric]))
    for name, c in attribution.items():
        for metric in B.MAIN_METRICS:
            comp_rows.append(summary_row("contrast", "task1_attribution", name, "", metric, c[metric]))
    for metric in B.MAIN_METRICS:
        comp_rows.append(summary_row("contrast", "primary_mechanism", "T1_all", "T1_EEG", metric, primary_mechanism[metric]))
    for name, c in task2_vs_k0.items():
        for metric in B.MAIN_METRICS:
            comp_rows.append(summary_row("contrast", "task2_vs_K0", name, "", metric, c[metric]))
    for name, c in task2_incremental.items():
        for metric in B.MAIN_METRICS:
            comp_rows.append(summary_row("contrast", "task2_incremental", name, "", metric, c[metric]))
    for name, c in baseline_contrasts.items():
        for metric in B.MAIN_METRICS:
            comp_rows.append(summary_row("contrast", "task3_baseline", name, "", metric, c[metric]))
    write_csv(B.PUBLIC_OUT / "PB_NEURO1B_COMPARISON_TABLE.csv", comp_rows, fields)

    # Attribution table
    att_rows = []
    for name, c in attribution.items():
        for metric in B.MAIN_METRICS:
            s = c[metric]
            att_rows.append({"contrast": name, "metric": metric, "delta": s["delta"],
                             "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                             "positive_participants": s["positive_participants"],
                             "negative_participants": s["negative_participants"],
                             "tie_participants": s["tie_participants"],
                             "p_two_sided_bootstrap": s["p_two_sided_bootstrap"],
                             "holm_adjusted_p_primary_f1": p_holm.get(name, "") if metric == "primary_subject_macro_f1" else ""})
    for metric in B.MAIN_METRICS:
        s = primary_mechanism[metric]
        att_rows.append({"contrast": "primary_mechanism_T1_all_minus_T1_EEG", "metric": metric,
                         "delta": s["delta"], "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                         "positive_participants": s["positive_participants"],
                         "negative_participants": s["negative_participants"],
                         "tie_participants": s["tie_participants"],
                         "p_two_sided_bootstrap": s["p_two_sided_bootstrap"], "holm_adjusted_p_primary_f1": ""})
    write_csv(B.PUBLIC_OUT / "PB_NEURO1B_ATTRIBUTION_TABLE.csv", att_rows,
              ["contrast", "metric", "delta", "ci_low", "ci_high", "positive_participants",
               "negative_participants", "tie_participants", "p_two_sided_bootstrap", "holm_adjusted_p_primary_f1"])

    # Temporal range table
    tr_rows = []
    for arm in ["K0"] + list(B.T2_ARMS):
        canon = "T1_none" if arm == "K0" else arm
        for metric in B.MAIN_METRICS:
            tr_rows.append(summary_row("arm", "task2", arm, "", metric, arm_summaries[canon][metric]))
    for name, c in task2_vs_k0.items():
        for metric in B.MAIN_METRICS:
            tr_rows.append(summary_row("contrast_vs_K0", "task2", name, "K0", metric, c[metric]))
    for name, c in task2_incremental.items():
        for metric in B.MAIN_METRICS:
            tr_rows.append(summary_row("incremental_conditional", "task2", name, "", metric, c[metric]))
    write_csv(B.PUBLIC_OUT / "PB_NEURO1B_TEMPORAL_RANGE_TABLE.csv", tr_rows, fields)

    # Support sensitivity CSV
    sup_rows = []
    for arm in ["K0"] + list(B.T2_ARMS):
        canon = "T1_none" if arm == "K0" else arm
        for mname, s in support_summary[canon].items():
            sup_rows.append(summary_row("support_arm", "task2_common_support", arm, "", mname, s))
    for name, s in support_contrasts.items():
        sup_rows.append(summary_row("support_contrast", "task2_common_support", name, "", name.split("_")[-1], s))
    write_csv(B.PUBLIC_OUT / "PB_NEURO1B_COMMON_SUPPORT_TABLE.csv", sup_rows,
              ["row_type", "group", "arm_a", "arm_b", "metric", "point", "ci_low", "ci_high",
               "positive_participants", "negative_participants", "tie_participants",
               "seed_min", "seed_max", "checkpoint_min", "checkpoint_max", "p_two_sided_bootstrap"])

    # Baseline table
    base_rows = []
    for arm in list(B.ONEA_ARMS) + list(B.NEW_ALL_ARMS):
        for metric in B.MAIN_METRICS:
            base_rows.append(summary_row("arm", "task3", arm, "", metric, arm_summaries[arm][metric]))
    for name, c in baseline_contrasts.items():
        for metric in B.MAIN_METRICS:
            base_rows.append(summary_row("contrast", "task3", name, "M", metric, c[metric]))
    write_csv(B.PUBLIC_OUT / "PB_NEURO1B_BASELINE_TABLE.csv", base_rows, fields)

    # Error decomposition CSV
    write_csv(B.PUBLIC_OUT / "PB_NEURO1B_ERROR_DECOMPOSITION.csv", decomp_rows,
              ["arm", "transition_pair", "is_stage_change", "mean_count_per_run", "mean_correct",
               "mean_incorrect_persistence", "mean_other_error", "rate_correct",
               "rate_incorrect_persistence", "rate_other_error"])

    # Private metric npz for audit
    np.savez_compressed(B.PRIVATE_OUT / "receipts" / "evaluation_private_metrics.npz",
                        **{f"{arm}_primary_f1__{ck}_{ps}": run_metrics[arm][(ck, ps)]["primary_subject_macro_f1"]
                           for arm in uniq_arms for ck, ps in run_keys})
    (B.PRIVATE_OUT / "receipts" / "evaluation_receipt.json").write_text(json.dumps(clean_json({
        "schema": "pbneuro1b-evaluation-private-receipt-v1",
        "protocol_sha256": B.sha256_file(Path(args.protocol)),
        "selected_baseline": selected_baseline,
        "attribution_multiplicity": attribution_multiplicity,
        "support_meta": support_meta,
        "elapsed_s": float(time.time() - t0),
    }), indent=2))
    print(json.dumps({"status": "EVALUATION_COMPLETE", "elapsed_s": float(time.time() - t0),
                      "primary_mechanism_delta": primary_mechanism["primary_subject_macro_f1"]["delta"],
                      "primary_baseline_selected": selected_baseline,
                      "primary_baseline_delta": primary_baseline["primary_subject_macro_f1"]["delta"]}, indent=2))


if __name__ == "__main__":
    main()

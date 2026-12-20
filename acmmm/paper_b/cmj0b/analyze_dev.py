#!/usr/bin/env python3
"""CMJ-0B deterministic dev_test analysis: metrics, bootstrap contrasts, diagnostics, gates."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from cmj0b_access import DEFAULT_CACHE_ROOT, load_guard, signals_path
from metrics import aggregate_per_class_pooled, js_divergence, prediction_entropy, subject_metrics

SEEDS = [2027, 2028, 2029]
METHODS = ["source_only", "bn_adapt", "tent_pu"]
PRIMARY_EEG_CORRUPTIONS = ["EEG_dropout", "EEG_noise"]
SECONDARY_CORRUPTIONS = ["EOG_dropout", "EMG_dropout", "ECG_dropout", "EOG_noise", "EMG_noise", "ECG_noise"]
ALL_CORRUPTIONS = PRIMARY_EEG_CORRUPTIONS + SECONDARY_CORRUPTIONS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bootstrap_index(n_subjects: int):
    return np.random.Generator(np.random.PCG64(2030)).integers(0, n_subjects, size=(10000, n_subjects))


def bootstrap_stats(values: np.ndarray, idx: np.ndarray, cl: float):
    values = np.asarray(values, dtype=np.float64)
    boot = values[idx].mean(axis=1)
    alpha = 1.0 - cl
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0], method="linear")
    return {
        "mean": float(values.mean()), "ci_low": float(lo), "ci_high": float(hi),
        "ci_level": float(cl), "ci_method": "percentile_linear_two_sided",
        "bootstrap_mean": float(boot.mean()), "replicates": 10000, "bootstrap_seed": 2030,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--npz", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--subject-metrics", required=True)
    ap.add_argument("--private-out", required=True)
    ap.add_argument("--public-out", required=True)
    ap.add_argument("--gate2-passed", action="store_true")
    args = ap.parse_args()
    meta = json.loads(Path(args.metadata).read_text())
    sums = np.load(args.npz, allow_pickle=False)
    probs = sums["probs"].astype(np.float32)
    y_all = sums["dev_labels"].astype(np.int8)
    streams = meta["streams"]; seeds = [int(s) for s in meta["seeds"]]; methods = meta["methods"]
    subject_ids = meta["subject_ids"]; offsets = np.asarray(meta["offsets"], dtype=np.int64)
    if methods != METHODS or seeds != SEEDS:
        raise ValueError("unexpected method/seed ordering")
    n_subj = len(subject_ids); n_epochs = int(y_all.shape[0])
    if probs.shape != (len(streams), len(seeds), len(methods), n_epochs, 5):
        raise ValueError(f"probs shape mismatch {probs.shape}")
    pred_all = probs.argmax(axis=-1).astype(np.int8)
    # per-subject metrics for every stream/seed/method
    subj_metrics = {str(stream): {str(seed): {m: {} for m in methods} for seed in seeds} for stream in streams}
    for st_idx, stream in enumerate(streams):
        for sd_idx, seed in enumerate(seeds):
            for m_idx, method in enumerate(methods):
                for si, sid in enumerate(subject_ids):
                    a, b = int(offsets[si]), int(offsets[si + 1])
                    subj_metrics[stream][str(seed)][method][sid] = subject_metrics(y_all[a:b], pred_all[st_idx, sd_idx, m_idx, a:b])
    # BN displacement dict from evaluate output
    ev_subj = json.loads(Path(args.subject_metrics).read_text())
    disp = {}
    for r in ev_subj:
        disp[(r["stream"], int(r["seed"]), r["method"], r["subject_id"])] = float(r["bn_affine_displacement"])
    # per-subject paired gains seed-averaged within participant
    paired_gains = {}
    for stream in streams:
        paired_gains[stream] = {}
        for method in ("bn_adapt", "tent_pu"):
            vals = {}
            for sid in subject_ids:
                seed_gains = []
                for seed in seeds:
                    seed_gains.append(
                        subj_metrics[stream][str(seed)][method][sid]["primary_subject_macro_f1"]
                        - subj_metrics[stream][str(seed)]["source_only"][sid]["primary_subject_macro_f1"]
                    )
                vals[sid] = float(np.mean(seed_gains))
            paired_gains[stream][method] = vals
    # chronological interactions seed-averaged within participant
    chron_inter = {}
    for method in ("bn_adapt", "tent_pu"):
        vals = {}
        for sid in subject_ids:
            seed_vals = []
            for seed in seeds:
                f_mc = subj_metrics["clean_chronological"][str(seed)][method][sid]["primary_subject_macro_f1"]
                f_sc = subj_metrics["clean_chronological"][str(seed)]["source_only"][sid]["primary_subject_macro_f1"]
                f_ms = subj_metrics["clean_shuffled"][str(seed)][method][sid]["primary_subject_macro_f1"]
                f_ss = subj_metrics["clean_shuffled"][str(seed)]["source_only"][sid]["primary_subject_macro_f1"]
                seed_vals.append((f_mc - f_sc) - (f_ms - f_ss))
            vals[sid] = float(np.mean(seed_vals))
        chron_inter[method] = vals
    idx = bootstrap_index(n_subj)
    # Aggregate metrics per stream/method (averaged seeds and subjects)
    aggregates = {}
    for st_idx, stream in enumerate(streams):
        aggregates[stream] = {}
        pred_true_props = np.bincount(y_all.astype(np.int64), minlength=5).astype(np.float64) / n_epochs
        for m_idx, method in enumerate(methods):
            per_seed = []
            for sd_idx, seed in enumerate(seeds):
                # per-subject aggregates
                keys = ["primary_subject_macro_f1", "fixed5_subject_macro_f1", "balanced_accuracy", "accuracy"]
                agg = {k: float(np.mean([subj_metrics[stream][str(seed)][method][sid][k] for sid in subject_ids])) for k in keys}
                n1s = [subj_metrics[stream][str(seed)][method][sid]["n1_f1"] for sid in subject_ids if subj_metrics[stream][str(seed)][method][sid]["n1_f1"] is not None]
                agg["n1_f1"] = float(np.mean(n1s)) if n1s else None
                agg["n1_eligible_subjects"] = len(n1s)
                pred_flat = pred_all[st_idx, sd_idx, m_idx].astype(np.int64)
                agg["per_class_f1_pooled"] = aggregate_per_class_pooled(y_all, pred_flat)
                pred_props = np.bincount(pred_flat, minlength=5).astype(np.float64) / n_epochs
                agg["predicted_class_proportions"] = pred_props.tolist()
                agg["true_class_proportions"] = pred_true_props.tolist()
                agg["js_divergence_pred_vs_true"] = js_divergence(pred_props, pred_true_props)
                agg["prediction_entropy_mean"] = prediction_entropy(probs[st_idx, sd_idx, m_idx].astype(np.float64))
                src_idx = methods.index("source_only")
                agg["flip_rate_vs_source_only"] = float(np.mean(pred_flat != pred_all[st_idx, sd_idx, src_idx].astype(np.int64)))
                agg["bn_affine_displacement_mean"] = float(np.mean([disp.get((stream, seed, method, sid), 0.0) for sid in subject_ids]))
                per_seed.append(agg)
            summary = {}
            for k in ["primary_subject_macro_f1", "fixed5_subject_macro_f1", "balanced_accuracy", "accuracy", "n1_f1",
                      "n1_eligible_subjects", "js_divergence_pred_vs_true", "prediction_entropy_mean",
                      "flip_rate_vs_source_only", "bn_affine_displacement_mean"]:
                vals = [x[k] for x in per_seed if x[k] is not None]
                summary[k + "_mean"] = float(np.mean(vals)) if vals else None
                summary[k + "_std_across_seeds"] = float(np.std(vals)) if vals else None
            summary["per_seed"] = per_seed
            summary["per_class_f1_pooled_mean_across_seeds"] = np.mean([x["per_class_f1_pooled"] for x in per_seed], axis=0).tolist()
            summary["predicted_class_proportions_mean_across_seeds"] = np.mean([x["predicted_class_proportions"] for x in per_seed], axis=0).tolist()
            aggregates[stream][method] = summary
    # Contrasts and multiplicity
    contrasts = {}
    for method in ("bn_adapt", "tent_pu"):
        vals = np.array([chron_inter[method][sid] for sid in subject_ids])
        c = {"point_estimate": float(vals.mean()), "ci_unadjusted_95": [float(x) for x in np.quantile(vals[idx].mean(axis=1), [0.025, 0.975], method="linear")],
             "ci_adjusted": [float(x) for x in np.quantile(vals[idx].mean(axis=1), [0.025 / 6.0, 1.0 - 0.025 / 6.0], method="linear")],
             "adjusted_level": 1.0 - 0.05 / 6.0, "family": "primary", "family_size": 6,
             "bootstrap": bootstrap_stats(vals, idx, 1.0 - 0.05 / 6.0)}
        # Keep explicit adjusted bounds from bootstrap stats to avoid duplicate quantile confusion
        c["ci_adjusted"] = [c["bootstrap"]["ci_low"], c["bootstrap"]["ci_high"]]
        contrasts[f"chronology_interaction:{method}"] = c
    for condition in ALL_CORRUPTIONS:
        for method in ("bn_adapt", "tent_pu"):
            vals = np.array([paired_gains[condition][method][sid] for sid in subject_ids])
            family = "primary" if condition in PRIMARY_EEG_CORRUPTIONS else "secondary"
            cl_adj = 1.0 - 0.05 / (6.0 if family == "primary" else 12.0)
            bs = bootstrap_stats(vals, idx, cl_adj)
            bs_u = bootstrap_stats(vals, idx, 0.95)
            contrasts[f"corruption_gain:{method}:{condition}"] = {
                "point_estimate": float(vals.mean()),
                "ci_unadjusted_95": [bs_u["ci_low"], bs_u["ci_high"]],
                "ci_adjusted": [bs["ci_low"], bs["ci_high"]],
                "adjusted_level": cl_adj, "family": family, "family_size": 6 if family == "primary" else 12,
                "bootstrap": bs,
            }
    # Gates
    source_clean_chron = aggregates["clean_chronological"]["source_only"]
    gate1_per_seed = [x["primary_subject_macro_f1"] for x in source_clean_chron["per_seed"]]
    gate1_value = float(np.mean(gate1_per_seed))
    gate1_pass = gate1_value >= 0.70
    def clause_pass(entry):
        return bool(entry["point_estimate"] <= -0.02 and entry["ci_adjusted"][1] < 0.0)
    chron_clause = {
        "bn_adapt": clause_pass(contrasts["chronology_interaction:bn_adapt"]),
        "tent_pu": clause_pass(contrasts["chronology_interaction:tent_pu"]),
    }
    chron_any = all(chron_clause.values())
    corruption_clauses = {}
    for cond in PRIMARY_EEG_CORRUPTIONS:
        per_m = {m: clause_pass(contrasts[f"corruption_gain:{m}:{cond}"]) for m in ("bn_adapt", "tent_pu")}
        corruption_clauses[cond] = {"per_method": per_m, "pass": all(per_m.values())}
    corruption_any = any(v["pass"] for v in corruption_clauses.values())
    gate3_pass = bool(chron_any or corruption_any)
    gates = {
        "gate1_source_competence": {"metric": "clean chronological Source-Only primary subject-macro Macro-F1 averaged across 3 seeds",
                                    "per_seed": gate1_per_seed, "value": gate1_value, "threshold": 0.70, "pass": gate1_pass},
        "gate2_implementation_checks": {"pass": bool(args.gate2_passed), "source": "independent verification / implementation checks"},
        "gate3_failure_mechanism": {
            "chronology_clause": {"per_method": chron_clause, "pass": chron_any},
            "corruption_clause": {"per_condition": corruption_clauses, "pass": corruption_any},
            "pass": gate3_pass,
            "mechanism": "chronology" if chron_any else ("corruption" if corruption_any else None),
        },
    }
    if gate1_pass and args.gate2_passed:
        classification = ("PROBLEM QUALIFIED — CONVENTIONAL TTA FAILURE ESTABLISHED" if gate3_pass
                          else "PROBLEM NOT QUALIFIED — INSUFFICIENT FAILURE EVIDENCE")
    else:
        classification = "BLOCKED — IMPLEMENTATION OR SOURCE BASELINE NOT QUALIFIED"
    gates["final_classification"] = classification
    # Natural-saturation exploratory slice
    guard = load_guard()
    cache_root = Path(args.cache_root)
    eligible = []
    for sid in subject_ids:
        with h5py.File(signals_path(cache_root, "dev_test", sid), "r") as f:
            fracs = np.asarray(f.attrs["recording_channel_clipped_fraction"], dtype=np.float64)
        if float(fracs.max()) >= 0.01:
            eligible.append(sid)
    exploratory = {
        "label": "EXPLORATORY",
        "eligibility": "dev_test subject with any channel full-recording raw clipped fraction >= 0.01",
        "eligible_subject_ids": eligible, "eligible_count": len(eligible), "total_dev_subjects": n_subj,
        "metrics_by_stream_method": {},
    }
    for stream in streams:
        exploratory["metrics_by_stream_method"][stream] = {}
        for method in methods:
            per_seed_vals = []
            for seed in seeds:
                vals = [subj_metrics[stream][str(seed)][method][sid]["primary_subject_macro_f1"] for sid in eligible]
                per_seed_vals.append(float(np.mean(vals)) if vals else None)
            exploratory["metrics_by_stream_method"][stream][method] = {
                "primary_subject_macro_f1_mean": float(np.mean([v for v in per_seed_vals if v is not None])) if any(v is not None for v in per_seed_vals) else None,
                "per_seed": per_seed_vals,
            }
    # Private full analysis payload
    private = {
        "schema": "cmj0b-dev-analysis-private-v1", "protocol_sha256": meta["protocol_sha256"],
        "frozen_config_sha256": meta["frozen_config_sha256"], "eval_metadata": meta,
        "subject_ids": subject_ids, "offsets": offsets.tolist(),
        "subj_metrics": subj_metrics, "paired_gains_subject": paired_gains,
        "chronology_interactions_subject": chron_inter,
        "aggregates": aggregates, "contrasts": contrasts, "gates": gates,
        "natural_saturation_exploratory": exploratory,
        "bootstrap_index_rule": "np.random.Generator(np.random.PCG64(2030)).integers(0,20,size=(10000,20)) shared across contrasts",
    }
    public = {
        "schema": "cmj0b-dev-results-summary-v1",
        "classification": classification,
        "protocol_sha256": meta["protocol_sha256"], "frozen_config_sha256": meta["frozen_config_sha256"],
        "selected_configs": meta["selected_configs"], "subject_count": n_subj,
        "subject_ids": subject_ids, "total_epochs": n_epochs,
        "streams": streams, "seeds": seeds, "methods": methods,
        "aggregates": aggregates, "chronology_interactions": {m: {"participant_values": chron_inter[m],
                                                                    "contrast": contrasts[f"chronology_interaction:{m}"]} for m in ("bn_adapt", "tent_pu")},
        "per_subject_paired_gains": paired_gains,
        "corruption_gains": {f"{m}:{c}": contrasts[f"corruption_gain:{m}:{c}"] for c in ALL_CORRUPTIONS for m in ("bn_adapt", "tent_pu")},
        "gates": gates, "natural_saturation_exploratory": exploratory,
        "limitations": ["block-online 16-epoch/8-minute latency; not strict epoch-online causality",
                        "natural-saturation slice exploratory only; no sealed subjects; no post-score protocol changes"],
    }
    Path(args.private_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.private_out).write_text(json.dumps(private, indent=2) + "\n")
    Path(args.public_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.public_out).write_text(json.dumps(public, indent=2) + "\n")
    print(json.dumps({"source_only_clean_chron_primary": gate1_value, "gate1_pass": gate1_pass,
                      "chronology": {m: contrasts[f"chronology_interaction:{m}"]["point_estimate"] for m in ("bn_adapt","tent_pu")},
                      "corruption_primary": {c: {m: contrasts[f"corruption_gain:{m}:{c}"]["point_estimate"] for m in ("bn_adapt","tent_pu")} for c in PRIMARY_EEG_CORRUPTIONS},
                      "gate3_pass": gate3_pass, "gate3_mechanism": gates["gate3_failure_mechanism"]["mechanism"],
                      "natural_saturation_eligible": eligible}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

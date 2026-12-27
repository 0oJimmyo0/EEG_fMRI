#!/usr/bin/env python3
"""Aggregate PB-P2A per-rotation private results into public aggregate JSON/CSV.

Participant means across seeds/rotations computed first; equal-participant
aggregate and paired participant bootstrap use 17 participants as units.
Participant-level means are stored privately only; public outputs aggregate only.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp2a_common as P
import pbp2a_core as C

PROTOCOL_SHA = "3ca38c29fdf10ba7ad9ea5657b1104e76f8672999517d4cd514e15453bf94de2"
GATE0_SHA = "9a7e5441088d4d330b19c56d06c239b099b74d6f202c2cbe4d664feb0a9229f8"
PROTOCOL_FREEZE_COMMIT = "8af54958786d211897c61ca19d166143b18a5370"
BASE_HEAD = "d9aa024aa96d93a16d4a7d11c5f8fb4c3b5e487a"
RET_METRICS = ["recall_at_1", "recall_at_5", "mrr", "zero_norm_query_rate",
               "zero_norm_candidate_rate", "exact_tie_query_rate", "mean_tied_competitors"]
RECON_METRICS = ["normalized_mse_mapping", "normalized_mse_persistence_1s", "normalized_mse_mean_zero"]
PAIR_ORDER = ["G-B", "G-A", "G-D", "G-E", "G-F", "G-H", "G-I", "G-L", "G-GS"]
DIR_NAMES = {"0": "IMU_to_video", "1": "video_to_IMU"}
PROTO_NAMES = {"0": "same_activity", "1": "mixed_activity"}
BOOT_SEED = 20261228


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def summary_from_participant_values(pvals):
    v = np.asarray([float(pvals[p]) for p in P.PARTICIPANTS], dtype=np.float64)
    n = len(v)
    std = float(np.std(v, ddof=1)) if n > 1 else 0.0
    return {"n_participants": int(n), "mean": float(np.mean(v)), "std": std,
            "sem": float(std / math.sqrt(n)), "median": float(np.median(v)),
            "min": float(np.min(v)), "max": float(np.max(v))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=os.path.join(P.PRIVATE_ROOT, "rotations"))
    args = ap.parse_args()
    t0 = time.time()
    proto_path = os.path.join(P.STAGE_PUBLIC, "CMJ_PBP2A_PROTOCOL_FROZEN.json")
    if P.sha256_file(proto_path) != PROTOCOL_SHA:
        raise RuntimeError("protocol hash mismatch")
    results = {}
    for r in range(P.N_ROTATIONS):
        p = os.path.join(args.results_dir, f"rot{r}.json")
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        d = json.load(open(p, encoding="utf-8"))
        if d.get("protocol_sha256") != PROTOCOL_SHA or d.get("rotation") != r:
            raise RuntimeError("rotation result metadata")
        results[r] = d
    # participant units containers
    units = collections.defaultdict(lambda: collections.defaultdict(list))
    hp_units = collections.defaultdict(lambda: collections.defaultdict(list))
    lam_units = collections.defaultdict(lambda: collections.defaultdict(list))
    gam_units = collections.defaultdict(lambda: collections.defaultdict(list))
    recon_units = collections.defaultdict(lambda: collections.defaultdict(list))
    coverage_rows = []
    preprocessing_rows = collections.defaultdict(list)
    sobi_rows = []
    operator_collect = collections.defaultdict(list)
    align_collect = collections.defaultdict(list)
    runtime_rows = []
    rotation_cpu_sum = 0.0; rotation_wall_sum = 0.0
    for r in range(P.N_ROTATIONS):
        d = results[r]; roles = d["roles"]; eval_ps = roles["eval"]
        assert len(eval_ps) == 4 and len(set(eval_ps)) == 4
        runtime_rows.append(d["runtime"])
        for mod in ("inertial", "visual"):
            s = d["preprocessing"][mod]
            preprocessing_rows[mod].append(s)
            sobi_rows.append({"rotation": r, "modality": mod, **s["sobi_diagnostics"]})
            for fam, stats in s["operator_stats_base"].items():
                for h, st in stats.items():
                    operator_collect[(mod, fam, h)].append(st)
        for seed_s, sd in d["seeds"].items():
            seed = int(seed_s)
            assert seed in P.SEEDS
            for mod in ("inertial", "visual"):
                for fam in ("H", "I", "GS"):
                    for h, st in d["operator_stats_seed"][seed_s][mod][fam].items():
                        operator_collect[(mod, fam, h)].append(st)
            # coverage
            for k, cov in sd["candidate_coverage"].items():
                row = dict(cov)
                row["_manifest_key"] = k
                coverage_rows.append(row)
            # operator/alignment/slot loops
            for dkey in ("0", "1"):
                for m_key, arm_dict in sd["m"][dkey].items():
                    m = int(m_key)
                    # alignment diagnostics per arm
                    for arm, dg in sd["alignment_diagnostics"][dkey][m_key].items():
                        align_collect[(arm, m, dkey)].append(dg)
                    for arm, obj in arm_dict.items():
                        for e in range(4):
                            p = eval_ps[e]
                            for proto in ("0", "1"):
                                rk = f"eval{e}_proto{proto}"
                                for metric in RET_METRICS:
                                    units[(arm, m, dkey, proto, metric)][p].append(obj["retrieval"][rk][metric])
                        # L aux cost summary optional
                # high pair
                hpobj = sd["high_pair"][dkey][dkey]
                for e in range(4):
                    p = eval_ps[e]
                    for proto in ("0", "1"):
                        rk = f"eval{e}_proto{proto}"
                        for metric in RET_METRICS:
                            hp_units[(dkey, proto, metric)][p].append(hpobj["retrieval"][rk][metric])
                # sensitivity m16
                sens = sd["sensitivity"][dkey]["16"]
                for val, obj in sens["lambda_G"].items():
                    for e in range(4):
                        p = eval_ps[e]
                        for proto in ("0", "1"):
                            rk = f"eval{e}_proto{proto}"
                            for metric in RET_METRICS:
                                lam_units[(val, dkey, proto, metric)][p].append(obj["retrieval"][rk][metric])
                for val, obj in sens["gamma_B"].items():
                    for e in range(4):
                        p = eval_ps[e]
                        for proto in ("0", "1"):
                            rk = f"eval{e}_proto{proto}"
                            for metric in RET_METRICS:
                                gam_units[(val, dkey, proto, metric)][p].append(obj["retrieval"][rk][metric])
                # reconstruction m16
                for e in range(4):
                    p = eval_ps[e]
                    rec = sd["reconstruction"][dkey][f"eval{e}"]
                    for arm, vals in rec.items():
                        for metric in RECON_METRICS:
                            recon_units[(arm, dkey, metric)][p].append(vals[metric])
    # participant completeness and participant means
    all_participant_means = {}
    # expected participant appearances: each participant eval in 4 rotations x5 seeds=20
    def participant_means(group):
        means = {}
        for p in P.PARTICIPANTS:
            vals = group.get(p, [])
            if len(vals) != 20:
                raise RuntimeError(f"participant unit count {len(vals)} != 20")
            means[p] = float(np.mean(np.asarray(vals, dtype=np.float64)))
        return means
    for key, group in units.items():
        pm = participant_means(group)
        all_participant_means[f"arm|{key[0]}|{key[1]}|{key[2]}|{key[3]}|{key[4]}"] = pm
    hp_pm = {}; lam_pm = {}; gam_pm = {}; recon_pm = {}
    for key, group in hp_units.items():
        pm = participant_means(group); hp_pm[key] = pm
        all_participant_means[f"hp|{key[0]}|{key[1]}|{key[2]}"] = pm
    for key, group in lam_units.items():
        pm = participant_means(group); lam_pm[key] = pm
        all_participant_means[f"lambda|{key[0]}|{key[1]}|{key[2]}|{key[3]}"] = pm
    for key, group in gam_units.items():
        pm = participant_means(group); gam_pm[key] = pm
        all_participant_means[f"gamma|{key[0]}|{key[1]}|{key[2]}|{key[3]}"] = pm
    for key, group in recon_units.items():
        pm = participant_means(group); recon_pm[key] = pm
        all_participant_means[f"recon|{key[0]}|{key[1]}|{key[2]}"] = pm
    # public aggregate structures
    aggregate = {}
    for arm in C.MAIN_METHODS:
        aggregate[arm] = {}
        for m in P.ANCHOR_M_VALUES:
            aggregate[arm][str(m)] = {}
            for dkey in ("0", "1"):
                aggregate[arm][str(m)][dkey] = {}
                for proto in ("0", "1"):
                    aggregate[arm][str(m)][dkey][proto] = {}
                    for metric in RET_METRICS:
                        pm = all_participant_means[f"arm|{arm}|{m}|{dkey}|{proto}|{metric}"]
                        aggregate[arm][str(m)][dkey][proto][metric] = summary_from_participant_values(pm)
    high_pair = {}
    for dkey in ("0", "1"):
        high_pair[dkey] = {}
        for proto in ("0", "1"):
            high_pair[dkey][proto] = {}
            for metric in RET_METRICS:
                pm = hp_pm[(dkey, proto, metric)]
                high_pair[dkey][proto][metric] = summary_from_participant_values(pm)
    sensitivity = {"lambda_G": {}, "gamma_B": {}}
    for val in sorted(lam_pm.keys(), key=lambda x: (x[0],)):
        pass
    lam_vals = sorted(set(k[0] for k in lam_pm), key=float)
    gam_vals = sorted(set(k[0] for k in gam_pm), key=float)
    for val in lam_vals:
        sensitivity["lambda_G"][val] = {}
        for dkey in ("0", "1"):
            sensitivity["lambda_G"][val][dkey] = {}
            for proto in ("0", "1"):
                sensitivity["lambda_G"][val][dkey][proto] = {}
                for metric in RET_METRICS:
                    pm = lam_pm[(val, dkey, proto, metric)]
                    sensitivity["lambda_G"][val][dkey][proto][metric] = summary_from_participant_values(pm)
    for val in gam_vals:
        sensitivity["gamma_B"][val] = {}
        for dkey in ("0", "1"):
            sensitivity["gamma_B"][val][dkey] = {}
            for proto in ("0", "1"):
                sensitivity["gamma_B"][val][dkey][proto] = {}
                for metric in RET_METRICS:
                    pm = gam_pm[(val, dkey, proto, metric)]
                    sensitivity["gamma_B"][val][dkey][proto][metric] = summary_from_participant_values(pm)
    reconstruction = {}
    recon_arms = list(C.MAIN_METHODS) + ["HP_B"]
    for arm in recon_arms:
        reconstruction[arm] = {}
        for dkey in ("0", "1"):
            reconstruction[arm][dkey] = {}
            for metric in RECON_METRICS:
                pm = recon_pm[(arm, dkey, metric)]
                reconstruction[arm][dkey][metric] = summary_from_participant_values(pm)
    # paired comparisons with deterministic participant bootstrap
    paired = {}
    for ci, pair_label in enumerate(PAIR_ORDER):
        a, b = pair_label.split("-")
        paired[pair_label] = {}
        for mi, m in enumerate(P.ANCHOR_M_VALUES):
            paired[pair_label][str(m)] = {}
            for dkey in ("0", "1"):
                paired[pair_label][str(m)][dkey] = {}
                for proto in ("0", "1"):
                    paired[pair_label][str(m)][dkey][proto] = {}
                    for meti, metric in enumerate(RET_METRICS):
                        pma = all_participant_means[f"arm|{a}|{m}|{dkey}|{proto}|{metric}"]
                        pmb = all_participant_means[f"arm|{b}|{m}|{dkey}|{proto}|{metric}"]
                        d = np.asarray([pma[p] - pmb[p] for p in P.PARTICIPANTS], dtype=np.float64)
                        n = len(d)
                        std = float(np.std(d, ddof=1)) if n > 1 else 0.0
                        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                            [BOOT_SEED, ci, mi, int(dkey), int(proto), meti])))
                        idx = rng.integers(0, n, size=(10000, n))
                        means = d[idx].mean(axis=1)
                        lo, hi = np.percentile(means, [2.5, 97.5], method="linear")
                        paired[pair_label][str(m)][dkey][proto][metric] = {
                            "n_participants": int(n), "mean_diff": float(np.mean(d)),
                            "std_diff": std, "sem_diff": float(std / math.sqrt(n)),
                            "median_diff": float(np.median(d)),
                            "positive_count": int(np.count_nonzero(d > 0)),
                            "negative_count": int(np.count_nonzero(d < 0)),
                            "zero_count": int(np.count_nonzero(d == 0)),
                            "ci_bootstrap_draws": 10000,
                            "ci_bootstrap_seed_sequence": [BOOT_SEED, ci, mi, int(dkey), int(proto), meti],
                            "ci95_low": float(lo), "ci95_high": float(hi),
                        }
    # coverage summary
    cov = {
        "n_manifests": len(coverage_rows),
        "n_queries_min": int(min(x["n_queries"] for x in coverage_rows)),
        "n_queries_max": int(max(x["n_queries"] for x in coverage_rows)),
        "n_queries_total": int(sum(x["n_queries"] for x in coverage_rows)),
        "eligible_rows_total_min": int(min(x["eligible_rows_total"] for x in coverage_rows)),
        "eligible_rows_total_max": int(max(x["eligible_rows_total"] for x in coverage_rows)),
        "candidate_set_infeasible_total": int(sum(x["candidate_set_infeasible_count"] for x in coverage_rows)),
        "rows_considered_total": int(sum(x["rows_considered"] for x in coverage_rows)),
        "target_position_counts_all_nonzero": bool(all(all(v > 0 for v in x["target_position_counts"]) for x in coverage_rows)),
        "same_activity_unique_classes_min": int(min(x["mixed_activity_unique_classes_min"] for x in coverage_rows if x["_manifest_key"].endswith("proto0"))),
        "mixed_activity_unique_classes_min": int(min(x["mixed_activity_unique_classes_min"] for x in coverage_rows if x["_manifest_key"].endswith("proto1"))),
        "mixed_activity_manifests": int(sum(1 for x in coverage_rows if x["_manifest_key"].endswith("proto1"))),
        "same_activity_manifests": int(sum(1 for x in coverage_rows if x["_manifest_key"].endswith("proto0"))),
    }
    # preprocessing summary
    prep_sum = {}
    for mod in ("inertial", "visual"):
        rows = preprocessing_rows[mod]
        prep_sum[mod] = {
            "n_rotation_fits": len(rows),
            "active_dim_min_max": [int(min(x["active_dim"] for x in rows)), int(max(x["active_dim"] for x in rows))],
            "dropped_constant_dims_total": int(sum(len(x["dropped_constant_indices"]) for x in rows)),
            "kept_components_min_max": [int(min(x["kept_components"] for x in rows)), int(max(x["kept_components"] for x in rows))],
            "valid_rank_min_max": [int(min(x["valid_rank"] for x in rows)), int(max(x["valid_rank"] for x in rows))],
            "component_scale_min": float(min(min(x["component_scale"]) for x in rows)),
            "component_scale_max": float(max(max(x["component_scale"]) for x in rows)),
            "train_feature_mean_max_abs_max": float(max(x["train_feature_mean_max_abs"] for x in rows)),
            "static_cov_max_abs_dev_from_identity_max": float(max(x["static_cov_max_abs_dev_from_identity"] for x in rows)),
            "singular_value_mean_by_component": [float(np.mean([x["singular_values"][j] for x in rows])) for j in range(16)],
        }
    # sobi convergence summary
    sobi_sum = {
        "n_fits": len(sobi_rows),
        "sweeps_min_mean_max": [int(min(x["sweeps"] for x in sobi_rows)),
                                float(np.mean([x["sweeps"] for x in sobi_rows])),
                                int(max(x["sweeps"] for x in sobi_rows))],
        "sweeps_eq_100_count": int(sum(1 for x in sobi_rows if x["sweeps"] >= 100)),
        "rel_change_max": float(max(x["rel_change"] for x in sobi_rows)),
        "orthogonality_error_max": float(max(x["orthogonality_error"] for x in sobi_rows)),
        "C0_condition_min_max": [float(min(x["C0_condition"] for x in sobi_rows)),
                                 float(max(x["C0_condition"] for x in sobi_rows))],
    }
    # operator summary
    op_sum = {}
    for (mod, fam, h), rows in sorted(operator_collect.items()):
        op_sum.setdefault(mod, {}).setdefault(fam, {})[h] = {
            "n": len(rows),
            "spectral_radius_mean": float(np.mean([x["spectral_radius"] for x in rows])),
            "spectral_radius_max": float(np.max([x["spectral_radius"] for x in rows])),
            "singular_max_mean": float(np.mean([x["singular_max"] for x in rows])),
            "singular_min_mean": float(np.mean([x["singular_min"] for x in rows])),
            "condition_number_mean": float(np.mean([x["condition_number"] for x in rows if x["condition_number"] is not None])) if any(x["condition_number"] is not None for x in rows) else None,
            "condition_number_max": float(np.max([x["condition_number"] for x in rows if x["condition_number"] is not None])) if any(x["condition_number"] is not None for x in rows) else None,
            "frobenius_mean": float(np.mean([x["frobenius_norm"] for x in rows])),
        }
    # explicit D/F aliases: D uses direct G horizon 1; F uses direct G horizon 2
    for mod in list(op_sum.keys()):
        if "G" in op_sum[mod]:
            op_sum[mod]["D"] = {"1": op_sum[mod]["G"]["1"]}
            op_sum[mod]["F"] = {"2": op_sum[mod]["G"]["2"]}
    # alignment conditioning summary
    align_sum = {}
    for (arm, m, dkey), rows in sorted(align_collect.items()):
        sing = [x for x in rows if x["condition_number"] is not None]
        align_sum.setdefault(arm, {}).setdefault(str(m), {})[dkey] = {
            "n": len(rows),
            "rank_min_max": [int(min(x["identification_rank"] for x in rows)), int(max(x["identification_rank"] for x in rows))],
            "nullity_min_max": [int(min(x["identification_nullity"] for x in rows)), int(max(x["identification_nullity"] for x in rows))],
            "smallest_singular_min_mean_max": [float(min(x["smallest_singular_value"] for x in rows)),
                                               float(np.mean([x["smallest_singular_value"] for x in rows])),
                                               float(max(x["smallest_singular_value"] for x in rows))],
            "condition_number_mean": float(np.mean([x["condition_number"] for x in sing])) if sing else None,
            "condition_number_max": float(np.max([x["condition_number"] for x in sing])) if sing else None,
            "singular_fraction": float(np.mean([1.0 if x["is_singular"] else 0.0 for x in rows])),
        }
    # runtime summary
    rt_sum = {
        "n_rotation_workers": len(runtime_rows),
        "rotation_wall_s_sum": float(sum(x["total_wall_s"] for x in runtime_rows)),
        "rotation_cpu_s_sum": float(sum(x["total_cpu_s"] for x in runtime_rows)),
        "rotation_wall_s_mean_max": [float(np.mean([x["total_wall_s"] for x in runtime_rows])),
                                     float(np.max([x["total_wall_s"] for x in runtime_rows]))],
        "rotation_cpu_s_mean_max": [float(np.mean([x["total_cpu_s"] for x in runtime_rows])),
                                    float(np.max([x["total_cpu_s"] for x in runtime_rows]))],
        "peak_rss_bytes_max": int(max(x["ru_maxrss_bytes"] for x in runtime_rows)),
    }
    out = {
        "schema": "cmj-pbp2a-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": PROTOCOL_SHA,
        "gate0_receipt_sha256": GATE0_SHA,
        "base_head": BASE_HEAD,
        "protocol_freeze_commit": PROTOCOL_FREEZE_COMMIT,
        "authorized_participants": 17,
        "seeds": P.SEEDS, "rotations": list(range(P.N_ROTATIONS)),
        "methods": C.MAIN_METHODS,
        "metric_order": RET_METRICS,
        "comparison_order": PAIR_ORDER,
        "m_order": P.ANCHOR_M_VALUES,
        "direction_names": DIR_NAMES,
        "protocol_names": PROTO_NAMES,
        "primary_definition": "G IMU->video same_activity m=16 direction0 protocol0",
        "aggregate": aggregate,
        "paired_differences": paired,
        "high_pair_B": high_pair,
        "sensitivity": sensitivity,
        "reconstruction_diagnostic": reconstruction,
        "operator_summary": op_sum,
        "alignment_conditioning_summary": align_sum,
        "sobi_convergence_summary": sobi_sum,
        "preprocessing_summary": prep_sum,
        "coverage_summary": cov,
        "rotation_runtime_summary": rt_sum,
        "implementation_erratum": {
            "schema": "cmj-pbp2a-implementation-erratum-v1",
            "record": "acmmm/paper_b/pbp2a/CMJ_PBP2A_ERRATUM_V1.json",
            "affected_frozen_preprocess_sha256": "bad08444092f78624dc1cef95ce4e35ca40773982e7f971b7031fd9d3afcb977",
            "corrected_preprocess_v2_sha256": "e7dd1add0538a1e418125254557848d2ff4016d4f42d5555179ae8c72bfa8f16",
            "defect": "v1 scale sentinel mask accidentally reset feature index 0 to scale 1.0; declared frozen preprocessing mathematics unchanged; v1 preserved, v2 corrected, all rotations rescored.",
            "frozen_protocol_mathematics_changed": False,
            "methodology_changed": False,
            "tolerances_relaxed": False,
            "attempt1_failed_verifier_job": "15544539",
            "corrected_rescoring_job": "15544580",
            "failed_attempt_receipt_preserved": "acmmm/paper_b/pbp2a/CMJ_PBP2A_INDEPENDENT_VERIFICATION_ATTEMPT1_FAILED_RECEIPT.json",
            "private_failure_preserved": True,
        },
        "notes": "Descriptive CPU-only WEAR development feasibility; 17 cyclic rotations; per-participant mean over seeds/rotations first then equal-participant aggregate; 10000-draw paired participant bootstrap; no causal/true-support/publication claim; high-pair ridge diagnostic only; participant-level means private.",
    }
    public_json = os.path.join(P.PUBLIC_ROOT, "PB_P2A_RESULTS.json")
    save_json(public_json, out)
    # private participant-level means and copy aggregate
    os.makedirs(os.path.join(P.PRIVATE_ROOT, "aggregated"), exist_ok=True)
    save_json(os.path.join(P.PRIVATE_ROOT, "aggregated", "PB_P2A_RESULTS_PRIVATE.json"), out)
    save_json(os.path.join(P.PRIVATE_ROOT, "aggregated", "participant_means_private.json"),
              {"schema": "cmj-pbp2a-participant-means-private-v1", "protocol_sha256": PROTOCOL_SHA,
               "participant_means": all_participant_means})
    # CSV
    csv_rows = []
    def add_row(section, comparison, arm, m, parameter, dkey, proto, metric, sm):
        csv_rows.append({
            "section": section, "comparison": comparison, "arm": arm, "m": m,
            "parameter": parameter, "direction": dkey, "protocol": proto, "metric": metric,
            "n_participants": sm.get("n_participants"), "mean": sm.get("mean"),
            "std": sm.get("std"), "sem": sm.get("sem"), "median": sm.get("median"),
            "min": sm.get("min"), "max": sm.get("max"),
            "paired_mean_diff": sm.get("mean_diff"), "paired_std_diff": sm.get("std_diff"),
            "paired_sem_diff": sm.get("sem_diff"), "paired_median_diff": sm.get("median_diff"),
            "positive_count": sm.get("positive_count"), "negative_count": sm.get("negative_count"),
            "zero_count": sm.get("zero_count"), "ci95_low": sm.get("ci95_low"),
            "ci95_high": sm.get("ci95_high"),
        })
    for arm in C.MAIN_METHODS:
        for m in P.ANCHOR_M_VALUES:
            for dkey in ("0", "1"):
                for proto in ("0", "1"):
                    for metric in RET_METRICS:
                        add_row("aggregate", "", arm, m, "", dkey, proto, metric,
                                aggregate[arm][str(m)][dkey][proto][metric])
    for pair_label in PAIR_ORDER:
        for m in P.ANCHOR_M_VALUES:
            for dkey in ("0", "1"):
                for proto in ("0", "1"):
                    for metric in RET_METRICS:
                        add_row("paired_G_minus_X", pair_label, "", m, "", dkey, proto, metric,
                                paired[pair_label][str(m)][dkey][proto][metric])
    for dkey in ("0", "1"):
        for proto in ("0", "1"):
            for metric in RET_METRICS:
                add_row("high_pair_B", "", "HP_B", "high_pair", "", dkey, proto, metric,
                        high_pair[dkey][proto][metric])
    for val in lam_vals:
        for dkey in ("0", "1"):
            for proto in ("0", "1"):
                for metric in RET_METRICS:
                    add_row("sensitivity_lambda_G", "", "G", 16, val, dkey, proto, metric,
                            sensitivity["lambda_G"][val][dkey][proto][metric])
    for val in gam_vals:
        for dkey in ("0", "1"):
            for proto in ("0", "1"):
                for metric in RET_METRICS:
                    add_row("sensitivity_gamma_B", "", "B", 16, val, dkey, proto, metric,
                            sensitivity["gamma_B"][val][dkey][proto][metric])
    for arm in recon_arms:
        for dkey in ("0", "1"):
            for metric in RECON_METRICS:
                add_row("reconstruction_m16", "", arm, 16, "", dkey, "", metric,
                        reconstruction[arm][dkey][metric])
    csv_path = os.path.join(P.PUBLIC_ROOT, "CMJ_PBP2A_COMPARISON_TABLE.csv")
    cols = ["section", "comparison", "arm", "m", "parameter", "direction", "protocol", "metric",
            "n_participants", "mean", "std", "sem", "median", "min", "max",
            "paired_mean_diff", "paired_std_diff", "paired_sem_diff", "paired_median_diff",
            "positive_count", "negative_count", "zero_count", "ci95_low", "ci95_high"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for row in csv_rows:
            w.writerow(row)
    print(json.dumps({"status": "AGGREGATED", "rotation_files": len(results),
                      "csv_rows": len(csv_rows), "results_bytes": os.path.getsize(public_json),
                      "csv_bytes": os.path.getsize(csv_path),
                      "elapsed_seconds": time.time() - t0}, indent=2))


if __name__ == "__main__":
    main()

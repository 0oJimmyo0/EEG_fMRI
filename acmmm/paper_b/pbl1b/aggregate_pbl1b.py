#!/usr/bin/env python3
"""PB-L1 aggregation: L1A matched counterfactual summaries and L1B
participant-level means, paired differences, descriptive 95% participant
bootstrap intervals (10,000 draws, seed 42), comparison CSV and public results.

Reads only completed private production artifacts under the authorized pbl1
private root; writes public-safe aggregate artifacts (no participant IDs,
labels, logits, embeddings, weights, checkpoints or private logs).
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PBL1_DIR = os.path.abspath(os.path.join(HERE, "..", "pbl1"))
if PBL1_DIR not in sys.path:
    sys.path.insert(0, PBL1_DIR)
from pbl1_common import (  # noqa: E402
    KS, PRIVATE_ROOT, PROTOCOL_SHA256, SEEDS, EXPECTED_T, participant_num,
    rotation_splits, verify_protocol,
)
from pbl1_policy import ARM_SPECS, bootstrap_ci_linear, bootstrap_indices  # noqa: E402

PUBLIC_DIR = os.path.abspath(os.path.join(ROOT, "acmmm", "paper_b"))
ARMS_ORDER = [
    "always_plus", "always_minus_after_acquisition", "fixed_expiration",
    "lower_entropy", "A_ridge", "B_ridge", "C_ridge", "A_mlp", "B_mlp", "C_mlp",
    "C_ridge_shuffled", "pointwise_ce_oracle",
]
BENCH_KEYS = [
    "controller_latency_ms_per_row", "peak_cuda_allocated_bytes",
    "peak_cuda_delta_bytes", "cuda_allocated_before_bytes",
    "feature_extraction_flops_per_row", "controller_inference_flops_per_row",
    "controller_total_flops_per_row", "diagnostic_branch_flops_per_row",
    "total_diagnostic_flops_per_row", "controller_parameter_bytes",
    "feature_bytes_per_row", "feature_dim",
]
METRIC_KEYS = [
    "macro_f1_19", "ce", "accuracy", "transition_f1", "nontransition_f1",
    "harmful_auroc_all", "harmful_auroc_subsequent",
    "switch_rate_per_subsequent_row", "episode_switch_fraction",
    "negative_branch_fraction", "realized_ce_gain", "oracle_recovery",
    "controller_latency_ms_per_row", "diagnostic_branch_latency_ms_per_row",
    "controller_total_flops_per_row", "diagnostic_branch_flops_per_row",
    "total_diagnostic_flops_per_row", "controller_parameter_bytes",
    "feature_bytes_per_row", "peak_cuda_delta_bytes", "peak_cuda_allocated_bytes",
]


def finite_or_none(x):
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    return v if math.isfinite(v) else None


def load_configs() -> Dict[Tuple[int, int, int], dict]:
    out = {}
    for r in range(4):
        for s in SEEDS:
            for K in KS:
                p = os.path.join(PRIVATE_ROOT, "configs", f"rotation{r}", f"seed{s}", f"K{K}", "eval_results.json")
                if not os.path.isfile(p):
                    raise FileNotFoundError(f"missing completed private config {p}")
                with open(p, "r", encoding="utf-8") as f:
                    out[(r, s, K)] = json.load(f)
    return out


def stats_for_values(vals: np.ndarray) -> dict:
    v = np.asarray(vals, dtype=np.float64).reshape(-1)
    v = v[np.isfinite(v)]
    n = int(v.size)
    if n == 0:
        return {"n": 0, "sum_delta": 0.0, "sum_neg_magnitude": 0.0, "sum_pos_magnitude": 0.0,
                "harmful_count": 0, "helpful_count": 0, "zero_count": 0,
                "mean_delta": None, "median_delta": None, "harmful_freq": None,
                "harmful_magnitude": None, "helpful_freq": None, "helpful_magnitude": None,
                "min_delta": None, "max_delta": None, "q10_delta": None,
                "q25_delta": None, "q75_delta": None, "q90_delta": None}
    neg = v < 0.0
    pos = v > 0.0
    zero = v == 0.0
    neg_vals = -v[neg]
    pos_vals = v[pos]
    qs = np.percentile(v, [10, 25, 50, 75, 90], method="linear")
    return {
        "n": n,
        "sum_delta": float(np.sum(v, dtype=np.float64)),
        "sum_neg_magnitude": float(np.sum(neg_vals, dtype=np.float64)),
        "sum_pos_magnitude": float(np.sum(pos_vals, dtype=np.float64)),
        "harmful_count": int(np.count_nonzero(neg)),
        "helpful_count": int(np.count_nonzero(pos)),
        "zero_count": int(np.count_nonzero(zero)),
        "mean_delta": float(np.mean(v, dtype=np.float64)),
        "median_delta": float(qs[2]),
        "harmful_freq": float(np.mean(neg)),
        "harmful_magnitude": float(np.mean(neg_vals)) if neg_vals.size else None,
        "helpful_freq": float(np.mean(pos)),
        "helpful_magnitude": float(np.mean(pos_vals)) if pos_vals.size else None,
        "min_delta": float(np.min(v)),
        "max_delta": float(np.max(v)),
        "q10_delta": float(qs[0]), "q25_delta": float(qs[1]),
        "q75_delta": float(qs[3]), "q90_delta": float(qs[4]),
    }


def avg_stats(stats_list: List[dict]) -> dict:
    """Average seed-level stats within participant (counts summed; means averaged)."""
    if not stats_list:
        return stats_for_values(np.array([]))
    keys_sum = ["n", "sum_delta", "sum_neg_magnitude", "sum_pos_magnitude",
                "harmful_count", "helpful_count", "zero_count"]
    out = {k: (int(sum(s[k] for s in stats_list)) if k in ("n", "harmful_count", "helpful_count", "zero_count")
               else float(sum(s[k] for s in stats_list))) for k in keys_sum}
    mean_keys = ["mean_delta", "median_delta", "harmful_freq", "harmful_magnitude",
                 "helpful_freq", "helpful_magnitude", "min_delta", "max_delta",
                 "q10_delta", "q25_delta", "q75_delta", "q90_delta"]
    for k in mean_keys:
        vals = [s[k] for s in stats_list if s[k] is not None]
        out[k] = float(np.mean(vals)) if vals else None
    # pooled formulas from summed quantities
    n = out["n"]
    if n > 0:
        out["mean_delta_recomputed_pooled"] = out["sum_delta"] / n
        out["harmful_freq_recomputed_pooled"] = out["harmful_count"] / n
        out["harmful_magnitude_recomputed_pooled"] = (
            out["sum_neg_magnitude"] / out["harmful_count"] if out["harmful_count"] > 0 else None)
        out["helpful_freq_recomputed_pooled"] = out["helpful_count"] / n
        out["helpful_magnitude_recomputed_pooled"] = (
            out["sum_pos_magnitude"] / out["helpful_count"] if out["helpful_count"] > 0 else None)
    else:
        out.update({"mean_delta_recomputed_pooled": None, "harmful_freq_recomputed_pooled": None,
                    "harmful_magnitude_recomputed_pooled": None,
                    "helpful_freq_recomputed_pooled": None, "helpful_magnitude_recomputed_pooled": None})
    return out


def combine_stats_sum(stats_list: List[dict]) -> dict:
    """Pooled combination across participants/seeds for raw row-level reporting."""
    out = {"n": 0, "sum_delta": 0.0, "sum_neg_magnitude": 0.0, "sum_pos_magnitude": 0.0,
           "harmful_count": 0, "helpful_count": 0, "zero_count": 0}
    for s in stats_list:
        for k in out:
            out[k] += s[k]
    if out["n"] > 0:
        out["mean_delta"] = out["sum_delta"] / out["n"]
        out["harmful_freq"] = out["harmful_count"] / out["n"]
        out["harmful_magnitude"] = out["sum_neg_magnitude"] / out["harmful_count"] if out["harmful_count"] > 0 else None
        out["helpful_freq"] = out["helpful_count"] / out["n"]
        out["helpful_magnitude"] = out["sum_pos_magnitude"] / out["helpful_count"] if out["helpful_count"] > 0 else None
    else:
        out["mean_delta"] = None; out["harmful_freq"] = None; out["harmful_magnitude"] = None
        out["helpful_freq"] = None; out["helpful_magnitude"] = None
    out["participant_count"] = len(stats_list)
    return out


def summary_fields(s: dict) -> dict:
    return {k: s[k] for k in ("n", "sum_delta", "sum_neg_magnitude", "sum_pos_magnitude",
                              "harmful_count", "helpful_count", "zero_count",
                              "mean_delta", "median_delta", "harmful_freq",
                              "harmful_magnitude", "helpful_freq", "helpful_magnitude",
                              "min_delta", "max_delta", "q10_delta", "q25_delta",
                              "q75_delta", "q90_delta")}


def participant_distribution_summary(participant_stats: List[dict], fields: List[str]) -> dict:
    out = {}
    for fld in fields:
        vals = [finite_or_none(s.get(fld)) for s in participant_stats]
        vals = [v for v in vals if v is not None]
        if not vals:
            out[fld] = {"n_participants": 0}
            continue
        a = np.asarray(vals, dtype=np.float64)
        qs = np.percentile(a, [5, 10, 25, 50, 75, 90, 95], method="linear")
        out[fld] = {
            "n_participants": int(a.size), "mean": float(np.mean(a)), "median": float(qs[3]),
            "min": float(np.min(a)), "max": float(np.max(a)),
            "q05": float(qs[0]), "q10": float(qs[1]), "q25": float(qs[2]),
            "q75": float(qs[4]), "q90": float(qs[5]), "q95": float(qs[6]),
        }
    return out


def aggregate_l1a(replays: Dict[Tuple[int, int, int, str], dict]) -> dict:
    """L1A stats from private replay delta arrays.
    replays keys (rotation, seed, K, participant) -> loaded npz dict.
    """
    by_K = {}
    private_by_K = {}
    for K in KS:
        # participant-level stats per seed collected first
        # structure: p -> seed -> group_name -> stats; group names all/acquire/sub/by_age/d0...
        part_seed = {}
        for (r, s, Kk, p), rp in replays.items():
            if Kk != K:
                continue
            delta = np.asarray(rp["delta_ep"], dtype=np.float64)
            valid = np.asarray(rp["valid_mask"], dtype=bool)
            labels_ep = np.asarray(rp["labels_ep"], dtype=np.int64)
            starts = np.asarray(rp["starts"], dtype=np.int64)
            lengths = np.asarray(rp["lengths"], dtype=np.int64)
            age_minus = np.asarray(rp["age_minus_ep"], dtype=np.int64)
            labels_keep = np.asarray(rp["labels_keep"], dtype=np.int64)
            E, K2 = delta.shape
            assert K2 == K and valid.shape == delta.shape
            d_grid = np.broadcast_to(np.arange(K, dtype=np.int64)[None, :], (E, K))
            # Episode transition: adjacent valid labels within episode differ.
            pair_valid = valid[:, 1:]
            ep_trans = np.any(pair_valid & (labels_ep[:, 1:] != labels_ep[:, :-1]), axis=1)
            # Historical source block transition stratification.
            B_blocks = labels_keep.shape[0] // K
            lb = labels_keep.reshape(B_blocks, K)
            block_trans = np.any(lb[:, 1:] != lb[:, :-1], axis=1)
            src_block = starts // K
            ep_src_trans = block_trans[src_block]
            ep_mask = {
                "all": valid,
                "acquisition_rows": valid & (d_grid == 0),
                "subsequent_rows": valid & (d_grid > 0),
                "transition_episodes": valid & ep_trans[:, None],
                "nontransition_episodes": valid & (~ep_trans)[:, None],
                "source_block_transition": valid & ep_src_trans[:, None],
                "source_block_nontransition": valid & (~ep_src_trans)[:, None],
            }
            seed_groups = {name: stats_for_values(delta[m]) for name, m in ep_mask.items()}
            by_age = {}
            for d in range(K):
                m = valid & (d_grid == d)
                by_age[str(d)] = stats_for_values(delta[m])
            seed_groups["by_age"] = by_age
            # Descriptive by P- age channel (0..10)
            pminus_age = {}
            for av in range(0, 11):
                m = valid & (age_minus == av)
                if bool(m.any()):
                    pminus_age[str(av)] = stats_for_values(delta[m])
            seed_groups["by_p_minus_age"] = pminus_age
            # Sign change metrics
            sign = np.where(delta > 0.0, 1, np.where(delta < 0.0, -1, 0))
            pair_ch = pair_valid & (sign[:, 1:] != sign[:, :-1])
            total_pairs = int(np.sum(pair_valid))
            ch_count = int(np.sum(pair_ch))
            ep_has = np.any(pair_ch, axis=1)
            acq_diff = valid[:, 1:] & (sign[:, 1:] != sign[:, 0:1])
            acq_count = int(np.sum(acq_diff))
            sign_metrics = {
                "total_adjacent_pairs": total_pairs,
                "sign_change_count": ch_count,
                "sign_change_rate": float(ch_count / total_pairs) if total_pairs > 0 else None,
                "n_episodes": int(E),
                "episodes_with_sign_change": int(np.sum(ep_has)),
                "episode_sign_change_fraction": float(np.mean(ep_has)) if E > 0 else None,
                "acquisition_vs_subsequent_pairs": total_pairs,
                "acquisition_vs_subsequent_change_count": acq_count,
                "acquisition_vs_subsequent_change_rate": float(acq_count / total_pairs) if total_pairs > 0 else None,
            }
            n_ep_trans = int(np.sum(ep_trans))
            counts = {"n_rows": int(np.sum(valid)), "n_episodes": int(E),
                      "n_transition_episodes": n_ep_trans,
                      "n_nontransition_episodes": int(E - n_ep_trans),
                      "n_source_block_transition_episodes": int(np.sum(ep_src_trans)),
                      "n_source_block_nontransition_episodes": int(E - int(np.sum(ep_src_trans)))}
            part_seed.setdefault(p, {})[str(s)] = {
                "groups": seed_groups, "by_age": by_age, "by_p_minus_age": pminus_age,
                "sign_metrics": sign_metrics, "counts": counts,
            }
        # Average seeds within participant first.
        participants_order = sorted(part_seed.keys(), key=participant_num)
        part_agg = {}
        for p in participants_order:
            seed_docs = part_seed[p]
            group_names = list(next(iter(seed_docs.values()))["groups"].keys())
            agg_groups = {}
            for gname in group_names:
                if gname in ("by_age", "by_p_minus_age"):
                    continue
                agg_groups[gname] = avg_stats([sd["groups"][gname] for sd in seed_docs.values()])
            # by elapsed age
            by_age_agg = {}
            for d in range(K):
                key = str(d)
                by_age_agg[key] = avg_stats([sd["by_age"][key] for sd in seed_docs.values() if key in sd["by_age"]])
            # by P- age
            all_av = sorted({int(k) for sd in seed_docs.values() for k in sd["by_p_minus_age"].keys()})
            by_pm = {str(av): avg_stats([sd["by_p_minus_age"][str(av)] for sd in seed_docs.values()
                                          if str(av) in sd["by_p_minus_age"]]) for av in all_av}
            # sign metrics average within participant -> sums counts for rate recomputation
            sm_list = [sd["sign_metrics"] for sd in seed_docs.values()]
            tot_pairs = sum(x["total_adjacent_pairs"] for x in sm_list)
            tot_ch = sum(x["sign_change_count"] for x in sm_list)
            tot_ep = sum(x["n_episodes"] for x in sm_list)
            tot_ep_ch = sum(x["episodes_with_sign_change"] for x in sm_list)
            tot_acq = sum(x["acquisition_vs_subsequent_pairs"] for x in sm_list)
            tot_acq_ch = sum(x["acquisition_vs_subsequent_change_count"] for x in sm_list)
            sig_agg = {
                "total_adjacent_pairs": int(tot_pairs), "sign_change_count": int(tot_ch),
                "sign_change_rate": float(tot_ch / tot_pairs) if tot_pairs > 0 else None,
                "n_episodes": int(tot_ep),
                "episodes_with_sign_change": int(tot_ep_ch),
                "episode_sign_change_fraction": float(tot_ep_ch / tot_ep) if tot_ep > 0 else None,
                "acquisition_vs_subsequent_pairs": int(tot_acq),
                "acquisition_vs_subsequent_change_count": int(tot_acq_ch),
                "acquisition_vs_subsequent_change_rate": float(tot_acq_ch / tot_acq) if tot_acq > 0 else None,
            }
            counts_agg = {k: int(sum(sd["counts"][k] for sd in seed_docs.values()))
                          for k in next(iter(seed_docs.values()))["counts"].keys()}
            part_agg[p] = {"groups": agg_groups, "by_age": by_age_agg,
                           "by_p_minus_age": by_pm, "sign_metrics": sig_agg, "counts": counts_agg}
        # Aggregate across participants (descriptive distribution + pooled raw).
        group_fields = ["mean_delta", "median_delta", "harmful_freq", "harmful_magnitude",
                        "helpful_freq", "helpful_magnitude", "min_delta", "max_delta",
                        "q10_delta", "q25_delta", "q75_delta", "q90_delta"]
        all_groups = ["all", "acquisition_rows", "subsequent_rows", "transition_episodes",
                      "nontransition_episodes", "source_block_transition", "source_block_nontransition"]
        def agg_group(gname):
            pstats = [part_agg[p]["groups"][gname] for p in participants_order]
            return {
                "participant_distribution": participant_distribution_summary(pstats, group_fields),
                "participant_averaged": {
                    "mean_delta": float(np.mean([s["mean_delta"] for s in pstats if s["mean_delta"] is not None])),
                    "harmful_freq": float(np.mean([s["harmful_freq"] for s in pstats if s["harmful_freq"] is not None])),
                    "harmful_magnitude": (float(np.mean([s["harmful_magnitude"] for s in pstats if s["harmful_magnitude"] is not None]))
                                          if any(s["harmful_magnitude"] is not None for s in pstats) else None),
                    "helpful_freq": float(np.mean([s["helpful_freq"] for s in pstats if s["helpful_freq"] is not None])),
                    "sign_change_rate": float(np.mean([part_agg[p]["sign_metrics"]["sign_change_rate"] for p in participants_order if part_agg[p]["sign_metrics"]["sign_change_rate"] is not None])),
                    "episode_sign_change_fraction": float(np.mean([part_agg[p]["sign_metrics"]["episode_sign_change_fraction"] for p in participants_order if part_agg[p]["sign_metrics"]["episode_sign_change_fraction"] is not None])),
                },
                "pooled_rows_raw": combine_stats_sum([s for s in pstats]),
                "pooled_counts_note": "sum over participants of seed-averaged counts; raw row pooled mean/frequency/magnitude recomputed from accumulated sums",
            }
        groups_out = {g: agg_group(g) for g in all_groups}
        # by age across participants
        by_age_out = {}
        for d in range(K):
            pstats = [part_agg[p]["by_age"][str(d)] for p in participants_order]
            by_age_out[str(d)] = {
                "participant_distribution": participant_distribution_summary(pstats, group_fields),
                "participant_averaged": {
                    "mean_delta": float(np.mean([s["mean_delta"] for s in pstats if s["mean_delta"] is not None])),
                    "harmful_freq": float(np.mean([s["harmful_freq"] for s in pstats if s["harmful_freq"] is not None])),
                    "harmful_magnitude": (float(np.mean([s["harmful_magnitude"] for s in pstats if s["harmful_magnitude"] is not None]))
                                          if any(s["harmful_magnitude"] is not None for s in pstats) else None),
                },
                "pooled_rows_raw": combine_stats_sum(pstats),
            }
        by_pm_out = {}
        all_av_keys = sorted({k for p in participants_order for k in part_agg[p]["by_p_minus_age"].keys()}, key=int)
        for av in all_av_keys:
            pstats = [part_agg[p]["by_p_minus_age"].get(av) for p in participants_order]
            pstats = [s for s in pstats if s is not None]
            by_pm_out[av] = {
                "participant_distribution": participant_distribution_summary(pstats, group_fields),
                "participant_averaged": {
                    "mean_delta": float(np.mean([s["mean_delta"] for s in pstats if s["mean_delta"] is not None])),
                    "harmful_freq": float(np.mean([s["harmful_freq"] for s in pstats if s["harmful_freq"] is not None])),
                },
                "pooled_rows_raw": combine_stats_sum(pstats),
            }
        # sign changes across participants
        sm_all = [part_agg[p]["sign_metrics"] for p in participants_order]
        tot_pairs = sum(x["total_adjacent_pairs"] for x in sm_all)
        tot_ch = sum(x["sign_change_count"] for x in sm_all)
        tot_ep = sum(x["n_episodes"] for x in sm_all)
        tot_ep_ch = sum(x["episodes_with_sign_change"] for x in sm_all)
        tot_acq = sum(x["acquisition_vs_subsequent_pairs"] for x in sm_all)
        tot_acq_ch = sum(x["acquisition_vs_subsequent_change_count"] for x in sm_all)
        sign_out = {
            "total_adjacent_pairs": int(tot_pairs), "sign_change_count": int(tot_ch),
            "sign_change_rate_pooled": float(tot_ch / tot_pairs) if tot_pairs > 0 else None,
            "n_episodes": int(tot_ep), "episodes_with_sign_change": int(tot_ep_ch),
            "episode_sign_change_fraction_pooled": float(tot_ep_ch / tot_ep) if tot_ep > 0 else None,
            "acquisition_vs_subsequent_change_count": int(tot_acq_ch),
            "acquisition_vs_subsequent_pairs": int(tot_acq),
            "acquisition_vs_subsequent_change_rate_pooled": float(tot_acq_ch / tot_acq) if tot_acq > 0 else None,
            "participant_distribution": {
                "sign_change_rate": participant_distribution_summary(sm_all, ["sign_change_rate"])["sign_change_rate"],
                "episode_sign_change_fraction": participant_distribution_summary(sm_all, ["episode_sign_change_fraction"])["episode_sign_change_fraction"],
                "acquisition_vs_subsequent_change_rate": participant_distribution_summary(sm_all, ["acquisition_vs_subsequent_change_rate"])["acquisition_vs_subsequent_change_rate"],
            },
        }
        # counts across participants (sums)
        counts_out = {}
        for k in ["n_rows", "n_episodes", "n_transition_episodes", "n_nontransition_episodes",
                  "n_source_block_transition_episodes", "n_source_block_nontransition_episodes"]:
            counts_out[k] = int(sum(part_agg[p]["counts"][k] for p in participants_order))
        by_K[str(K)] = {
            "schema": "cmj-pbl1a-l1a-summary-v1",
            "K": int(K), "participant_count": len(participants_order),
            "counts": counts_out,
            "all_rows": groups_out["all"],
            "acquisition_rows": groups_out["acquisition_rows"],
            "subsequent_rows": groups_out["subsequent_rows"],
            "transition_episodes": groups_out["transition_episodes"],
            "nontransition_episodes": groups_out["nontransition_episodes"],
            "source_block_transition": groups_out["source_block_transition"],
            "source_block_nontransition": groups_out["source_block_nontransition"],
            "by_elapsed_age": by_age_out,
            "by_p_minus_age_descriptive": by_pm_out,
            "sign_changes": sign_out,
            "notes": [
                "Delta = CE(y,P-) - CE(y,P+) total observation intervention including mask and age; no isolation-of-visual-content claim.",
                "Participant-distribution quantiles computed across 17 participant-level seed-averaged summaries; pooled_rows_raw uses accumulated sums; no participant IDs in public output.",
                "Age primary axis elapsed age d=t-s (0 acquisition, >=1 subsequent); P- age channel descriptive only.",
                "Episode transition = any adjacent within-episode label change; source block transition = historical K-row block transition for descriptive comparison.",
            ],
        }
        private_by_K[str(K)] = part_agg
    return {"schema": "cmj-pbl1a-results-v1", "K_primary": 10, "K_secondary": 5,
            "budgets": by_K, "private_participant_stats": private_by_K}


def aggregate_l1b(configs: Dict[Tuple[int, int, int], dict], idx_boot: np.ndarray) -> dict:
    # Collect participant-level values for each K.
    results_by_K = {}
    private_summary = {}
    for K in KS:
        # arm -> participant -> metric -> list of run values
        raw = {arm: {} for arm in ARMS_ORDER}
        run_counts = {arm: {} for arm in ARMS_ORDER}
        for (r, s, Kk), doc in configs.items():
            if Kk != K:
                continue
            eval_ids = list(doc["evaluation_participants"])
            for rid, rec in doc["runs"].items():
                arm = rec["arm"]
                bench = rec.get("benchmark", {})
                flops = rec.get("flops", {})
                timing = doc.get("eval_timing", {})
                for p in eval_ids:
                    pm = rec["per_participant"][p]
                    raw[arm].setdefault(p, {}).setdefault("_n_runs", 0)
                    raw[arm][p]["_n_runs"] += 1
                    # performance metrics
                    for mk in ["macro_f1_19", "ce", "accuracy", "transition_f1", "nontransition_f1",
                               "transition_accuracy", "nontransition_accuracy", "transition_ce",
                               "nontransition_ce", "harmful_auroc_all", "harmful_auroc_subsequent",
                               "switch_rate_per_subsequent_row", "episode_switch_fraction",
                               "negative_branch_fraction", "pred_mean", "pred_positive_fraction"]:
                        if mk in pm:
                            v = finite_or_none(pm[mk])
                            if v is not None:
                                raw[arm][p].setdefault(mk, []).append(v)
                    # benchmark/flops metrics
                    for bk in BENCH_KEYS:
                        if bk in bench:
                            v = finite_or_none(bench[bk])
                            if v is not None:
                                raw[arm][p].setdefault(bk, []).append(v)
                    for fk in ["diagnostic_branch_flops_per_row", "total_diagnostic_flops_per_row",
                               "feature_extraction_flops_per_row", "controller_inference_flops_per_row",
                               "controller_total_flops_per_row"]:
                        if fk in flops:
                            v = finite_or_none(flops[fk])
                            if v is not None:
                                raw[arm][p].setdefault(fk, []).append(v)
                    if "diagnostic_branch_latency_ms_per_row" in timing:
                        raw[arm][p].setdefault("diagnostic_branch_latency_ms_per_row", []).append(
                            float(timing["diagnostic_branch_latency_ms_per_row"]))
        # participant means across all runs (backbone seeds x stochastic seeds)
        part_vals = {arm: {} for arm in ARMS_ORDER}
        for arm in ARMS_ORDER:
            for p in sorted(raw[arm].keys(), key=participant_num):
                d = raw[arm][p]
                part_vals[arm][p] = {}
                for k, vals in d.items():
                    if k == "_n_runs":
                        part_vals[arm][p][k] = int(vals)
                    elif isinstance(vals, list) and len(vals) > 0:
                        part_vals[arm][p][k] = float(np.mean(np.asarray(vals, dtype=np.float64)))
        # derived realized CE gain and oracle recovery per participant
        participants_all = sorted({p for arm in ARMS_ORDER for p in part_vals[arm].keys()}, key=participant_num)
        # verify all 17 present
        all17 = sorted([f"sbj_{i}" for i in range(1, 18)], key=participant_num)
        missing = [p for p in all17 if p not in part_vals["always_plus"]]
        if missing:
            raise RuntimeError(f"missing evaluation participants for K={K}: {missing}")
        for p in all17:
            base_ce = finite_or_none(part_vals["always_plus"][p].get("ce"))
            oracle_ce = finite_or_none(part_vals["pointwise_ce_oracle"][p].get("ce"))
            oracle_gain = (base_ce - oracle_ce) if (base_ce is not None and oracle_ce is not None) else None
            for arm in ARMS_ORDER:
                if p not in part_vals[arm]:
                    continue
                ace = finite_or_none(part_vals[arm][p].get("ce"))
                rg = (base_ce - ace) if (base_ce is not None and ace is not None) else None
                part_vals[arm][p]["realized_ce_gain"] = rg
                if oracle_gain is not None and oracle_gain > 0.0 and rg is not None:
                    part_vals[arm][p]["oracle_recovery"] = float(rg / oracle_gain)
                else:
                    part_vals[arm][p]["oracle_recovery"] = None
        # Summarize every arm/metric.
        arm_summary = {}
        metric_union = set()
        for arm in ARMS_ORDER:
            for p in part_vals[arm]:
                metric_union.update(part_vals[arm][p].keys())
        metric_union.discard("_n_runs")
        for arm in ARMS_ORDER:
            arm_summary[arm] = {}
            # baseline participant vectors
            base_vec = {m: [finite_or_none(part_vals["always_plus"].get(p, {}).get(m)) for p in all17]
                        for m in metric_union}
            for metric in sorted(metric_union):
                vec = [finite_or_none(part_vals[arm].get(p, {}).get(metric)) for p in all17]
                defined_mask = np.array([v is not None for v in vec], dtype=bool)
                n_def = int(defined_mask.sum())
                if n_def == 0:
                    continue
                vals = np.asarray([v for v in vec if v is not None], dtype=np.float64)
                mean_v = float(np.mean(vals))
                med_v = float(np.median(vals))
                ci_lo = ci_hi = None
                if n_def == len(all17):
                    ci_lo, ci_hi = bootstrap_ci_linear(np.asarray(vec, dtype=np.float64), idx_boot)
                # paired differences vs always_plus
                bvec = base_vec.get(metric, [None] * len(all17))
                diffs = []
                diff_mask = []
                for i in range(len(all17)):
                    if vec[i] is not None and bvec[i] is not None:
                        diffs.append(float(vec[i] - bvec[i])); diff_mask.append(True)
                    else:
                        diffs.append(None); diff_mask.append(False)
                n_pairs = int(sum(diff_mask))
                paired = None
                if n_pairs > 0:
                    dvals = np.asarray([v for v in diffs if v is not None], dtype=np.float64)
                    paired = {
                        "n_pairs": n_pairs,
                        "mean_difference": float(np.mean(dvals)),
                        "median_difference": float(np.median(dvals)),
                        "positive_count": int(np.count_nonzero(dvals > 0.0)),
                        "negative_count": int(np.count_nonzero(dvals < 0.0)),
                        "zero_count": int(np.count_nonzero(dvals == 0.0)),
                        "anonymous_sorted_paired_deltas": [float(x) for x in np.sort(dvals)],
                        "ci95_low": None, "ci95_high": None,
                    }
                    if n_pairs == len(all17):
                        lo, hi = bootstrap_ci_linear(np.asarray(diffs, dtype=np.float64), idx_boot)
                        paired["ci95_low"] = lo; paired["ci95_high"] = hi
                arm_summary[arm][metric] = {
                    "n_participants": n_def,
                    "mean": mean_v, "median": med_v,
                    "ci95_low": ci_lo, "ci95_high": ci_hi,
                    "paired_vs_always_plus": paired,
                }
            # rotation-level aggregate of participant means (no IDs)
            arm_summary[arm]["by_rotation"] = {}
            for r in range(4):
                rot = rotation_splits(r)
                ps = sorted(rot["evaluation"], key=participant_num)
                rot_metrics = {}
                for metric in ("macro_f1_19", "ce", "accuracy", "transition_f1",
                               "harmful_auroc_all", "realized_ce_gain", "switch_rate_per_subsequent_row"):
                    vv = [finite_or_none(part_vals[arm].get(p, {}).get(metric)) for p in ps]
                    vv = [v for v in vv if v is not None]
                    rot_metrics[metric] = float(np.mean(vv)) if vv else None
                arm_summary[arm]["by_rotation"][str(r)] = {
                    "n_participants": len(ps), **rot_metrics,
                }
        # Primary contrast explicitly highlighted.
        primary_arm = "C_ridge" if K == 10 else "C_ridge"
        primary = arm_summary[primary_arm]["macro_f1_19"]["paired_vs_always_plus"]
        results_by_K[str(K)] = {
            "schema": "cmj-pbl1b-results-v1",
            "K": int(K),
            "participants_total": 17,
            "arms_order": ARMS_ORDER,
            "arm_summary": arm_summary,
            "primary_contrast": {
                "K": int(K), "contrast": f"{primary_arm} - always_plus",
                "metric": "participant-mean 19-class Macro-F1",
                "result": primary,
            },
            "aggregation_notes": [
                "Within each participant, metric averaged across all runs (backbone seeds 2027/2028/2029 and stochastic fit/permutation seeds for MLP/C_ridge_shuffled) before paired differences/bootstrap.",
                "Paired differences arm - always_plus; positive_count counts participants with difference >0; zero not positive.",
                "Descriptive 95% participant-bootstrap intervals: 10,000 draws, shared PCG64 SeedSequence([42]) participant indices, linear percentiles.",
                "Shared-training dependence across rotations acknowledged; descriptive only; no confirmatory significance or research decision.",
                "Public aggregate only + anonymous sorted paired deltas; no participant IDs/labels/logits/embeddings/weights/checkpoints/private logs.",
            ],
        }
        private_summary[str(K)] = {arm: {p: part_vals[arm][p] for p in part_vals[arm]} for arm in ARMS_ORDER}
    return {"public": results_by_K, "private": private_summary}


def write_comparison_csv(res_l1b: dict, path: str):
    rows = []
    cols = ["K", "arm", "metric", "mean", "median", "ci95_low", "ci95_high",
            "paired_diff_mean", "paired_ci95_low", "paired_ci95_high",
            "positive_count", "negative_count", "zero_count", "n_participants",
            "n_pairs", "positive_primary_participant_count_note"]
    for K in [10, 5]:
        summary = res_l1b["budgets"][str(K)]["arm_summary"]
        for arm in ARMS_ORDER:
            for metric in METRIC_KEYS:
                if metric not in summary[arm]:
                    continue
                st = summary[arm][metric]
                pr = st.get("paired_vs_always_plus") or {}
                rows.append({
                    "K": K, "arm": arm, "metric": metric,
                    "mean": st.get("mean"), "median": st.get("median"),
                    "ci95_low": st.get("ci95_low"), "ci95_high": st.get("ci95_high"),
                    "paired_diff_mean": pr.get("mean_difference"),
                    "paired_ci95_low": pr.get("ci95_low"),
                    "paired_ci95_high": pr.get("ci95_high"),
                    "positive_count": pr.get("positive_count"),
                    "negative_count": pr.get("negative_count"),
                    "zero_count": pr.get("zero_count"),
                    "n_participants": st.get("n_participants"),
                    "n_pairs": pr.get("n_pairs"),
                    "positive_primary_participant_count_note": "",
                })
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    return len(rows)


def main():
    verify_protocol()
    t0 = time.time()
    configs = load_configs()
    idx_boot = bootstrap_indices(17, 10000, 42)
    # Load L1A replays (delta episodes for eval participants only).
    replays = {}
    for (r, s, K), doc in configs.items():
        for p in doc["evaluation_participants"]:
            npz_path = os.path.join(PRIVATE_ROOT, "configs", f"rotation{r}", f"seed{s}", f"K{K}",
                                    f"replay_{p}.npz")
            with np.load(npz_path, allow_pickle=False) as z:
                replays[(r, s, K, p)] = {k: z[k] for k in
                                         ("delta_ep", "valid_mask", "labels_ep", "starts", "lengths",
                                          "age_minus_ep", "labels_keep", "age_plus_ep")}
    l1a_full = aggregate_l1a(replays)
    private_part_l1a = l1a_full.pop("private_participant_stats", None)
    l1b = aggregate_l1b(configs, idx_boot)
    # Public outputs.
    os.makedirs(os.path.join(PUBLIC_DIR, "pbl1a"), exist_ok=True)
    os.makedirs(os.path.join(PUBLIC_DIR, "pbl1b"), exist_ok=True)
    pub_l1a = {
        "schema": "cmj-pbl1a-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": PROTOCOL_SHA256,
        "budgets": l1a_full["budgets"],
    }
    pub_l1b = {
        "schema": "cmj-pbl1b-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": PROTOCOL_SHA256,
        "budgets": l1b["public"],
        "privacy": "Public aggregate only + anonymous sorted paired deltas; no participant IDs/labels/logits/embeddings/weights/checkpoints/private logs.",
    }
    with open(os.path.join(PUBLIC_DIR, "pbl1a", "CMJ_PBL1A_RESULTS.json"), "w", encoding="utf-8") as f:
        json.dump(pub_l1a, f, indent=2); f.write("\n")
    with open(os.path.join(PUBLIC_DIR, "pbl1b", "CMJ_PBL1B_RESULTS.json"), "w", encoding="utf-8") as f:
        json.dump(pub_l1b, f, indent=2); f.write("\n")
    consolidated = {
        "schema": "cmj-pbl1-consolidated-results-v1",
        "campaign": "ACM MM 2027 Paper B PB-L1 Evidence Lifetime Feasibility",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": PROTOCOL_SHA256,
        "base_head": "d286488207781ac8354f17acdaf7fadfcdccd27e",
        "K_primary": 10, "K_secondary": 5,
        "backbone_seeds": SEEDS, "new_stochastic_fit_seeds": [42, 1027, 3407, 67, 666],
        "L1A": l1a_full["budgets"],
        "L1B": l1b["public"],
        "privacy": pub_l1b["privacy"],
    }
    with open(os.path.join(PUBLIC_DIR, "PB_L1_RESULTS.json"), "w", encoding="utf-8") as f:
        json.dump(consolidated, f, indent=2); f.write("\n")
    csv_path = os.path.join(PUBLIC_DIR, "CMJ_PBL1_COMPARISON_TABLE.csv")
    ncsv = write_comparison_csv({"budgets": l1b["public"]}, csv_path)
    # Private aggregate with participant identifiers.
    priv_out = {
        "schema": "cmj-pbl1-private-aggregate-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": PROTOCOL_SHA256,
        "L1A_participant_stats": private_part_l1a,
        "L1B_participant_metrics": l1b["private"],
    }
    with open(os.path.join(PRIVATE_ROOT, "aggregate_private.json"), "w", encoding="utf-8") as f:
        json.dump(priv_out, f, indent=2); f.write("\n")
    print(json.dumps({
        "status": "AGGREGATED", "elapsed_seconds": time.time() - t0,
        "comparison_rows": ncsv,
        "public_results_bytes": os.path.getsize(os.path.join(PUBLIC_DIR, "PB_L1_RESULTS.json")),
        "l1a_bytes": os.path.getsize(os.path.join(PUBLIC_DIR, "pbl1a", "CMJ_PBL1A_RESULTS.json")),
        "l1b_bytes": os.path.getsize(os.path.join(PUBLIC_DIR, "pbl1b", "CMJ_PBL1B_RESULTS.json")),
    }, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""CMJ-0C1 deterministic validation-only analysis (metrics, contrasts, screening, diagnostics).

Reads predictions produced by evaluate_validation.py and validation labels only after predictions are finalized.
No dev_test/sealed access; no tuning; intervals are exploratory participant-paired percentile bootstrap.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np

_HERE = Path(__file__).resolve().parent
_CMJ0B = _HERE.parent / "cmj0b"
for _p in (str(_CMJ0B), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import normalization as N  # noqa: E402
from cmj0b_access import DEFAULT_CACHE_ROOT, load_guard, read_labels, signals_path  # noqa: E402
from metrics import aggregate_per_class_pooled, js_divergence, prediction_entropy, subject_metrics  # noqa: E402

BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 2030
SCREEN_CLEAN_RECOVERY_MIN = 0.90
SCREEN_CLEAN_DEFICIT_MAX = 0.01
SCREEN_USEFUL_GAIN_MIN = 0.02
RESIDUAL_FAILURE_GAIN_MAX = -0.02
MAJORITY_COLLAPSE_THRESHOLD = 0.50


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def repo_root() -> Path:
    return _HERE.parents[2]


def verify_protocol_code_hashes(proto: dict):
    root = repo_root()
    bad = []
    for rel, expected in proto.get("code_hashes", {}).items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            bad.append(rel)
    if bad:
        raise RuntimeError(f"frozen code hash mismatch: {bad}")


def bootstrap_index(n_subjects: int) -> np.ndarray:
    return np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(
        0, n_subjects, size=(BOOTSTRAP_REPLICATES, n_subjects))


def bootstrap_contrast(vals: np.ndarray, idx: np.ndarray) -> dict:
    vals = np.asarray(vals, dtype=np.float64)
    boot = vals[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975], method="linear")
    return {
        "point_estimate": float(vals.mean()),
        "ci_unadjusted_95": [float(lo), float(hi)],
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "ci_method": "percentile_linear_two_sided",
        "exploratory": True,
        "n_participants": int(vals.shape[0]),
    }


def entropy_from_counts(counts: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(counts, dtype=np.float64)
    p = p / max(p.sum(), eps)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def block_label_stats(y: np.ndarray, blocks, n_classes: int = 5):
    """Mean dominant-class fraction and mean label-distribution entropy over blocks."""
    homs = []
    ents = []
    for blk in blocks:
        c = np.bincount(y[blk].astype(np.int64), minlength=n_classes)
        homs.append(float(c.max() / max(1, len(blk))))
        ents.append(entropy_from_counts(c))
    return float(np.mean(homs)), float(np.mean(ents))


def block_pred_homogeneity(pred: np.ndarray, blocks, n_classes: int = 5) -> float:
    vals = []
    for blk in blocks:
        c = np.bincount(pred[blk].astype(np.int64), minlength=n_classes)
        vals.append(float(c.max() / max(1, len(blk))))
    return float(np.mean(vals))


def check_probabilities(probs: np.ndarray, label: str):
    if not np.isfinite(probs).all():
        raise RuntimeError(f"non-finite probabilities in {label}")
    if float(probs.min()) < -1e-7 or float(probs.max()) > 1.0 + 1e-7:
        raise RuntimeError(f"probabilities out of range in {label}")
    sums = probs.astype(np.float64).sum(axis=-1)
    if float(np.max(np.abs(sums - 1.0))) >= 1e-5:
        raise RuntimeError(f"probability rows do not sum to 1 in {label}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "CMJ_0C1_PROTOCOL_FROZEN.json"))
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--private-out", required=True)
    ap.add_argument("--public-out", required=True)
    ap.add_argument("--public-csv", required=True)
    args = ap.parse_args()
    protocol_path = Path(args.protocol)
    proto = json.loads(protocol_path.read_text())
    if proto.get("status") != "FROZEN_BEFORE_VALIDATION_SCORING":
        raise RuntimeError("protocol not frozen")
    verify_protocol_code_hashes(proto)
    protocol_sha = sha256_file(protocol_path)
    eval_dir = Path(args.eval_dir)
    meta = json.loads((eval_dir / "validation_metadata_v1.json").read_text())
    if meta.get("protocol_sha256") != protocol_sha:
        raise RuntimeError("eval metadata protocol_sha256 mismatch")
    if meta.get("labels_loaded_during_evaluation") is not False or meta.get("validation_split_only") is not True:
        raise RuntimeError("evaluation isolation metadata check failed")
    cand_ids = list(proto["candidate_ids"])
    streams = list(proto["main_streams"])
    seeds = [int(x) for x in proto["seeds"]]
    subject_ids = list(meta["subject_ids"])
    offsets = np.asarray(meta["offsets"], dtype=np.int64)
    n_sub = len(subject_ids)
    if n_sub != int(proto["data"]["validation_subject_count"]):
        raise RuntimeError("subject count mismatch")
    if meta["candidate_ids"] != cand_ids or meta["streams"] != streams or meta["seeds"] != seeds:
        raise RuntimeError("metadata order differs from protocol")
    # Validation label read occurs only here, after predictions are finalized.
    cache_root = Path(args.cache_root)
    guard = load_guard()
    expected_sids = sorted(guard.partitions["validation"]["subject_ids"])
    if subject_ids != expected_sids:
        raise RuntimeError("metadata validation subjects differ from guarded validation partition")
    labels_list = []
    for i, sid in enumerate(subject_ids):
        if guard.partition_of(sid) != "validation":
            raise RuntimeError("non-validation subject encountered during analysis")
        lab = read_labels(cache_root, "validation", sid, allow_dev_test_labels=False)
        a, b = int(offsets[i]), int(offsets[i + 1])
        if len(lab) != b - a:
            raise RuntimeError("validation label length mismatch")
        with h5py.File(signals_path(cache_root, "validation", sid), "r") as f:
            if int(f["signals"].shape[0]) != b - a:
                raise RuntimeError("validation signal length mismatch")
        labels_list.append(lab.astype(np.int64))
    y_all = np.concatenate(labels_list)
    n_epochs = int(y_all.shape[0])
    if n_epochs != int(meta["total_epochs"]):
        raise RuntimeError("total epochs mismatch")
    sums = np.load(eval_dir / "validation_predictions_v1.npz", allow_pickle=False)
    probs_main = sums["probs_main"].astype(np.float32)
    probs_sec = sums["probs_secondary"].astype(np.float32)
    aux = np.load(eval_dir / "validation_aux_v1.npz", allow_pickle=False)
    disp_main = aux["bn_displacement_main"]
    loss_main = aux["mean_update_loss_main"]
    layer_shift = aux["layerwise_std_mu_shift_main"]
    layer_ratio = aux["layerwise_var_ratio_main"]
    n_c, n_s, n_d = len(cand_ids), len(streams), len(seeds)
    if probs_main.shape != (n_c, n_s, n_d, n_epochs, 5):
        raise RuntimeError(f"probs_main shape mismatch {probs_main.shape}")
    sec_bs = [int(x) for x in meta["secondary_block_sizes"]]
    sec_cands = list(meta["secondary_candidate_ids"])
    sec_streams = list(meta["secondary_streams"])
    if probs_sec.shape != (len(sec_bs), len(sec_cands), len(sec_streams), n_d, n_epochs, 5):
        raise RuntimeError(f"probs_secondary shape mismatch {probs_sec.shape}")
    if layer_shift.shape != (n_c, n_s, n_d, n_sub, len(meta["layer_names"])):
        raise RuntimeError("layerwise shift shape mismatch")
    check_probabilities(probs_main, "probs_main")
    check_probabilities(probs_sec, "probs_secondary")
    pred_main = probs_main.argmax(axis=-1).astype(np.int8)
    pred_sec = probs_sec.argmax(axis=-1).astype(np.int8)
    # Global true-label block diagnostics (chronological and shuffled, 16-epoch blocks).
    true_hom_chron, true_ent_chron = [], []
    true_hom_shuf, true_ent_shuf = [], []
    blocks_sh_by_subj, blocks_ch_by_subj = [], []
    for i, sid in enumerate(subject_ids):
        a, b = int(offsets[i]), int(offsets[i + 1])
        n = b - a
        bsh = N.make_blocks(N.shuffle_permutation(sid, n), N.BLOCK_SIZE)
        bch = N.make_blocks(N.chronological_indices(n), N.BLOCK_SIZE)
        blocks_sh_by_subj.append(bsh)
        blocks_ch_by_subj.append(bch)
        h, e = block_label_stats(y_all[a:b], bch)
        true_hom_chron.append(h); true_ent_chron.append(e)
        h, e = block_label_stats(y_all[a:b], bsh)
        true_hom_shuf.append(h); true_ent_shuf.append(e)
    # Per-subject metrics arrays.
    primary = np.zeros((n_c, n_s, n_d, n_sub), dtype=np.float64)
    fixed5 = np.zeros_like(primary)
    balanced = np.zeros_like(primary)
    accuracy = np.zeros_like(primary)
    n1 = np.full_like(primary, np.nan)
    subject_metrics_main = {st: {cid: {str(sd): {} for sd in seeds} for cid in cand_ids} for st in streams}
    pred_block_hom = np.zeros_like(primary)
    for si, sid in enumerate(subject_ids):
        a, b = int(offsets[i := si]), int(offsets[si + 1])
        y = y_all[a:b]
        for sti, stream in enumerate(streams):
            blks = blocks_sh_by_subj[si] if stream == "clean_shuffled" else blocks_ch_by_subj[si]
            for sdi, seed in enumerate(seeds):
                for ci, cid in enumerate(cand_ids):
                    pr = pred_main[ci, sti, sdi, a:b].astype(np.int64)
                    m = subject_metrics(y, pr)
                    subject_metrics_main[stream][cid][str(seed)][sid] = m
                    primary[ci, sti, sdi, si] = m["primary_subject_macro_f1"]
                    fixed5[ci, sti, sdi, si] = m["fixed5_subject_macro_f1"]
                    balanced[ci, sti, sdi, si] = m["balanced_accuracy"]
                    accuracy[ci, sti, sdi, si] = m["accuracy"]
                    if m["n1_f1"] is not None:
                        n1[ci, sti, sdi, si] = m["n1_f1"]
                    pred_block_hom[ci, sti, sdi, si] = block_pred_homogeneity(pr, blks)
    # Aggregate metrics and diagnostics per candidate/stream.
    aggregates = {cid: {} for cid in cand_ids}
    per_seed_private = {cid: {} for cid in cand_ids}
    pred_props_by = {}
    for ci, cid in enumerate(cand_ids):
        for sti, stream in enumerate(streams):
            per_seed = []
            for sdi, seed in enumerate(seeds):
                pred_flat = pred_main[ci, sti, sdi].astype(np.int64)
                pred_props = np.bincount(pred_flat, minlength=5).astype(np.float64) / n_epochs
                true_props = np.bincount(y_all.astype(np.int64), minlength=5).astype(np.float64) / n_epochs
                n1_vals = [n1[ci, sti, sdi, si] for si in range(n_sub) if not np.isnan(n1[ci, sti, sdi, si])]
                src_pred = pred_main[0, sti, sdi].astype(np.int64)
                row = {
                    "primary_subject_macro_f1": float(primary[ci, sti, sdi].mean()),
                    "fixed5_subject_macro_f1": float(fixed5[ci, sti, sdi].mean()),
                    "balanced_accuracy": float(balanced[ci, sti, sdi].mean()),
                    "accuracy": float(accuracy[ci, sti, sdi].mean()),
                    "n1_f1": float(np.mean(n1_vals)) if n1_vals else None,
                    "n1_eligible_subjects": int(len(n1_vals)),
                    "per_class_f1_pooled": aggregate_per_class_pooled(y_all, pred_flat),
                    "predicted_class_proportions": pred_props.tolist(),
                    "true_class_proportions": true_props.tolist(),
                    "js_divergence_pred_vs_true": js_divergence(pred_props, true_props),
                    "prediction_entropy_mean": prediction_entropy(probs_main[ci, sti, sdi].astype(np.float64)),
                    "pooled_class_distribution_entropy_pred": entropy_from_counts(pred_props),
                    "pooled_class_distribution_entropy_true": entropy_from_counts(true_props),
                    "flip_rate_vs_C0": float(np.mean(pred_flat != src_pred)),
                    "block_pred_homogeneity_mean": float(pred_block_hom[ci, sti, sdi].mean()),
                    "n2_predicted_proportion": float(pred_props[2]),
                    "n2_true_proportion": float(true_props[2]),
                    "n2_prediction_bias": float(pred_props[2] - true_props[2]),
                    "bn_affine_displacement_mean": float(disp_main[ci, sti, sdi].mean()),
                    "mean_update_loss": (float(np.nanmean(loss_main[ci, sti, sdi]))
                                         if np.isfinite(loss_main[ci, sti, sdi]).any() else None),
                    "block_label_homogeneity_true": float(np.mean(true_hom_chron if stream != "clean_shuffled" else true_hom_shuf)),
                    "block_label_entropy_true": float(np.mean(true_ent_chron if stream != "clean_shuffled" else true_ent_shuf)),
                }
                per_seed.append(row)
            metric_keys = ["primary_subject_macro_f1", "fixed5_subject_macro_f1", "balanced_accuracy", "accuracy",
                           "n1_f1", "js_divergence_pred_vs_true", "prediction_entropy_mean",
                           "pooled_class_distribution_entropy_pred", "pooled_class_distribution_entropy_true",
                           "flip_rate_vs_C0", "block_pred_homogeneity_mean", "n2_predicted_proportion",
                           "n2_true_proportion", "n2_prediction_bias", "bn_affine_displacement_mean",
                           "mean_update_loss", "block_label_homogeneity_true", "block_label_entropy_true"]
            summary = {}
            for k in metric_keys:
                vals = [r[k] for r in per_seed if r[k] is not None]
                summary[k + "_mean_across_seeds"] = float(np.mean(vals)) if vals else None
                summary[k + "_std_across_seeds"] = float(np.std(vals)) if vals else None
            summary["per_class_f1_pooled_mean_across_seeds"] = np.mean(
                [r["per_class_f1_pooled"] for r in per_seed], axis=0).tolist()
            summary["predicted_class_proportions_mean_across_seeds"] = np.mean(
                [r["predicted_class_proportions"] for r in per_seed], axis=0).tolist()
            summary["true_class_proportions_mean_across_seeds"] = np.mean(
                [r["true_class_proportions"] for r in per_seed], axis=0).tolist()
            summary["n1_eligible_subjects_mean_across_seeds"] = float(np.mean([r["n1_eligible_subjects"] for r in per_seed]))
            aggregates[cid][stream] = summary
            pred_props_by[(cid, stream)] = summary["predicted_class_proportions_mean_across_seeds"]
            per_seed_private[cid][stream] = per_seed
    # Layerwise BN shift aggregates.
    layerwise = {cid: {} for cid in cand_ids}
    for ci, cid in enumerate(cand_ids):
        for sti, stream in enumerate(streams):
            marr = layer_shift[ci, sti].mean(axis=(0, 1))
            varr = layer_ratio[ci, sti].mean(axis=(0, 1))
            layerwise[cid][stream] = {
                "layer_names": list(meta["layer_names"]),
                "mean_std_abs_mu_shift_by_layer": [float(x) for x in marr],
                "mean_var_ratio_by_layer": [float(x) for x in varr],
                "overall_mean_std_abs_mu_shift": float(marr.mean()),
                "overall_mean_var_ratio": float(varr.mean()),
            }
    # Participant-paired contrasts (seed-averaged within participant; shared PCG64(2030) index matrix).
    idx = bootstrap_index(n_sub)
    prim_part = primary.mean(axis=2)  # (C,S,n_sub) after averaging 3 seeds within participant
    contrasts = {}
    for ci, cid in enumerate(cand_ids):
        for sti, stream in enumerate(streams):
            vals = prim_part[ci, sti] - prim_part[0, sti]
            contrasts[f"gain_vs_C0:{cid}:{stream}"] = bootstrap_contrast(vals, idx)
    s_sh = streams.index("clean_shuffled")
    s_ch = streams.index("clean_chronological")
    for ci, cid in enumerate(cand_ids):
        vals = (prim_part[ci, s_ch] - prim_part[0, s_ch]) - (prim_part[ci, s_sh] - prim_part[0, s_sh])
        contrasts[f"chronology_interaction:{cid}"] = bootstrap_contrast(vals, idx)
    cidx = {cid: i for i, cid in enumerate(cand_ids)}
    for stream in streams:
        sti = streams.index(stream)
        contrasts[f"normalization_effect_C1_minus_C0:{stream}"] = bootstrap_contrast(
            prim_part[cidx["C1"], sti] - prim_part[cidx["C0"], sti], idx)
        contrasts[f"entropy_effect_C2_minus_C0:{stream}"] = bootstrap_contrast(
            prim_part[cidx["C2"], sti] - prim_part[cidx["C0"], sti], idx)
        contrasts[f"entropy_effect_C3_minus_C1:{stream}"] = bootstrap_contrast(
            prim_part[cidx["C3"], sti] - prim_part[cidx["C1"], sti], idx)
        contrasts[f"factorial_interaction_(C3-C1)-(C2-C0):{stream}"] = bootstrap_contrast(
            (prim_part[cidx["C3"], sti] - prim_part[cidx["C1"], sti])
            - (prim_part[cidx["C2"], sti] - prim_part[cidx["C0"], sti]), idx)
    # Recovery fractions (aggregate mean primary F1; defined only when C0-C1 denominator > 0).
    recovery = {}
    for cid in cand_ids:
        recovery[cid] = {}
        for stream in streams:
            m_c = float(primary[cidx[cid], streams.index(stream)].mean())
            m_c0 = float(primary[cidx["C0"], streams.index(stream)].mean())
            m_c1 = float(primary[cidx["C1"], streams.index(stream)].mean())
            denom = m_c0 - m_c1
            defined = bool(denom > 0.0)
            recovery[cid][stream] = {
                "candidate_primary_mean": m_c,
                "C0_primary_mean": m_c0,
                "C1_primary_mean": m_c1,
                "denominator_C0_minus_C1": float(denom),
                "defined": defined,
                "recovery_fraction": (float((m_c - m_c1) / denom) if defined else None),
            }
    # Screening flags (point estimates; no significant-success claim).
    screening = {}
    for cid in cand_ids:
        f = {st: float(primary[cidx[cid], streams.index(st)].mean()) for st in streams}
        f0 = {st: float(primary[cidx["C0"], streams.index(st)].mean()) for st in streams}
        f1 = {st: float(primary[cidx["C1"], streams.index(st)].mean()) for st in streams}
        deficit_shuf = f0["clean_shuffled"] - f["clean_shuffled"]
        deficit_chron = f0["clean_chronological"] - f["clean_chronological"]
        deficit_max = max(deficit_shuf, deficit_chron)
        denom_clean = f0["clean_chronological"] - f1["clean_chronological"]
        rec_clean = ((f["clean_chronological"] - f1["clean_chronological"]) / denom_clean
                     if denom_clean > 0 else None)
        gain_drop = f["EEG_dropout"] - f0["EEG_dropout"]
        gain_noise = f["EEG_noise"] - f0["EEG_noise"]
        pred_max_clean = max(max(pred_props_by[(cid, st)]) for st in ("clean_shuffled", "clean_chronological"))
        screening[cid] = {
            "clean_chronological_recovery_fraction": rec_clean,
            "clean_chronological_recovery_denominator_C0_minus_C1": float(denom_clean),
            "screen_clean_recovery_ge_0.90": bool(rec_clean is not None and rec_clean >= SCREEN_CLEAN_RECOVERY_MIN),
            "clean_deficit_shuffled_vs_C0": float(deficit_shuf),
            "clean_deficit_chronological_vs_C0": float(deficit_chron),
            "clean_deficit_max_vs_C0": float(deficit_max),
            "screen_clean_deficit_le_0.01": bool(deficit_max <= SCREEN_CLEAN_DEFICIT_MAX),
            "EEG_dropout_gain_vs_C0": float(gain_drop),
            "EEG_noise_gain_vs_C0": float(gain_noise),
            "useful_adaptation_gain_primary_eeg_max": float(max(gain_drop, gain_noise)),
            "screen_useful_adaptation_gain_ge_0.02": bool(max(gain_drop, gain_noise) >= SCREEN_USEFUL_GAIN_MIN),
            "residual_eeg_corruption_failure": {
                "EEG_dropout": bool(gain_drop <= RESIDUAL_FAILURE_GAIN_MAX),
                "EEG_noise": bool(gain_noise <= RESIDUAL_FAILURE_GAIN_MAX),
                "any": bool(gain_drop <= RESIDUAL_FAILURE_GAIN_MAX or gain_noise <= RESIDUAL_FAILURE_GAIN_MAX),
            },
            "majority_class_collapse_flag_clean": bool(pred_max_clean >= MAJORITY_COLLAPSE_THRESHOLD),
            "max_predicted_class_proportion_clean": float(pred_max_clean),
            "note": "Screens are point-estimate exploratory diagnostics; majority-class collapse is reported as a warning, not recovery.",
        }
    # Secondary block-size diagnostics: C0/C1/C3 at block size 4 and 64 under clean regimes.
    secondary = {"block_sizes": sec_bs, "candidate_ids": sec_cands, "streams": sec_streams,
                 "aggregate_primary_mean_across_seeds": {}, "contrasts_vs_block16": {}}
    for bsi, bs in enumerate(sec_bs):
        secondary["aggregate_primary_mean_across_seeds"][str(bs)] = {}
        for regi, reg in enumerate(sec_streams):
            secondary["aggregate_primary_mean_across_seeds"][str(bs)][reg] = {}
            for csi, cid in enumerate(sec_cands):
                vals = np.zeros((n_d, n_sub), dtype=np.float64)
                for sdi, seed in enumerate(seeds):
                    for si, sid in enumerate(subject_ids):
                        a, b = int(offsets[si]), int(offsets[si + 1])
                        m = subject_metrics(y_all[a:b], pred_sec[bsi, csi, regi, sdi, a:b].astype(np.int64))
                        vals[sdi, si] = m["primary_subject_macro_f1"]
                mean_val = float(vals.mean())
                secondary["aggregate_primary_mean_across_seeds"][str(bs)][reg][cid] = {
                    "primary_subject_macro_f1_mean_across_subjects_seeds": mean_val,
                    "primary_subject_macro_f1_std_across_subjects_seeds": float(vals.std()),
                }
                # Paired comparison against main block-16 result for the same candidate/regime.
                main_vals = primary[cidx[cid], streams.index(reg)].mean(axis=0)
                sec_vals_subj = vals.mean(axis=0)
                secondary["contrasts_vs_block16"][f"{cid}:{reg}:block{bs}_minus_block16"] = bootstrap_contrast(
                    sec_vals_subj - main_vals, idx)
    # Build output payloads.
    protocol_checks = {
        "protocol_sha256": protocol_sha,
        "candidate_ids": cand_ids,
        "streams": streams,
        "seeds": seeds,
        "block_size": int(meta["block_size"]),
        "validation_subject_count": n_sub,
        "validation_total_epochs": n_epochs,
    }
    private = {
        "schema": "cmj0c1-analysis-private-v1",
        "protocol_sha256": protocol_sha,
        "metadata": meta,
        "subject_ids": subject_ids,
        "offsets": offsets.tolist(),
        "subject_metrics_main": subject_metrics_main,
        "per_seed_aggregates_main": per_seed_private,
        "primary_subject_arrays_main": primary.tolist(),
        "aggregates_main": aggregates,
        "layerwise_bn_shift_main": layerwise,
        "contrasts": contrasts,
        "recovery_fraction": recovery,
        "screening": screening,
        "secondary": secondary,
        "diagnostics_global": {
            "true_block_label_homogeneity_chronological_mean": float(np.mean(true_hom_chron)),
            "true_block_label_homogeneity_shuffled_mean": float(np.mean(true_hom_shuf)),
            "true_block_label_entropy_chronological_mean": float(np.mean(true_ent_chron)),
            "true_block_label_entropy_shuffled_mean": float(np.mean(true_ent_shuf)),
            "block_size": N.BLOCK_SIZE,
            "majority_class_collapse_threshold": MAJORITY_COLLAPSE_THRESHOLD,
        },
    }
    public = {
        "schema": "cmj0c1-results-public-v1",
        "status": "ANALYSIS_COMPLETE_VERIFICATION_PENDING",
        "protocol_sha256": protocol_sha,
        "protocol_checks": protocol_checks,
        "candidate_definitions": [N.CANDIDATE_BY_ID[c] for c in cand_ids],
        "selected_lrs": meta["selected_lrs"],
        "aggregates_main": aggregates,
        "layerwise_bn_shift_main": layerwise,
        "contrasts": contrasts,
        "recovery_fraction": recovery,
        "screening": screening,
        "secondary_diagnostics": secondary,
        "diagnostics_global": private["diagnostics_global"],
        "limitations": [
            "Validation-only 20 subjects and 18,242 epochs; no dev_test or sealed access; no tuning.",
            "Intervals are exploratory participant-paired percentile bootstrap (10,000 replicates, PCG64(2030)); no multiplicity-adjusted significance claims.",
            "C2/C4/C5 use frozen source or detached mixture BN statistics and are not official Tent; C3 is current-block Tent-PU K=1.",
            "Screening thresholds are point-estimate rules specified in the frozen protocol; majority-class collapse is not a successful recovery.",
        ],
    }
    Path(args.private_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.private_out).write_text(json.dumps(private, indent=2) + "\n")
    Path(args.public_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.public_out).write_text(json.dumps(public, indent=2) + "\n")
    # Public aggregate table CSV.
    Path(args.public_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.public_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["candidate", "stream", "primary_subject_macro_f1_mean",
                    "fixed5_mean", "balanced_accuracy_mean", "accuracy_mean", "n1_f1_mean",
                    "js_divergence_mean", "prediction_entropy_mean", "flip_rate_vs_C0_mean",
                    "n2_predicted_proportion", "n2_prediction_bias", "bn_affine_displacement_mean",
                    "mean_update_loss", "per_class_f1_W", "per_class_f1_N1", "per_class_f1_N2",
                    "per_class_f1_N3", "per_class_f1_R", "pred_prop_W", "pred_prop_N1",
                    "pred_prop_N2", "pred_prop_N3", "pred_prop_R", "screen_clean_recovery_ge_0.90",
                    "screen_clean_deficit_le_0.01", "screen_useful_adaptation_gain_ge_0.02",
                    "residual_eeg_corruption_failure_any"])
        for cid in cand_ids:
            for stream in streams:
                a = aggregates[cid][stream]
                s = screening[cid]
                w.writerow([
                    cid, stream,
                    f"{a['primary_subject_macro_f1_mean_across_seeds']:.9f}",
                    f"{a['fixed5_subject_macro_f1_mean_across_seeds']:.9f}",
                    f"{a['balanced_accuracy_mean_across_seeds']:.9f}",
                    f"{a['accuracy_mean_across_seeds']:.9f}",
                    ("" if a["n1_f1_mean_across_seeds"] is None else f"{a['n1_f1_mean_across_seeds']:.9f}"),
                    f"{a['js_divergence_pred_vs_true_mean_across_seeds']:.9f}",
                    f"{a['prediction_entropy_mean_mean_across_seeds']:.9f}",
                    f"{a['flip_rate_vs_C0_mean_across_seeds']:.9f}",
                    f"{a['n2_predicted_proportion_mean_across_seeds']:.9f}",
                    f"{a['n2_prediction_bias_mean_across_seeds']:.9f}",
                    f"{a['bn_affine_displacement_mean_mean_across_seeds']:.9f}",
                    ("" if a["mean_update_loss_mean_across_seeds"] is None else f"{a['mean_update_loss_mean_across_seeds']:.9f}"),
                    *[f"{x:.6f}" for x in a["per_class_f1_pooled_mean_across_seeds"]],
                    *[f"{x:.6f}" for x in a["predicted_class_proportions_mean_across_seeds"]],
                    str(bool(s["screen_clean_recovery_ge_0.90"])),
                    str(bool(s["screen_clean_deficit_le_0.01"])),
                    str(bool(s["screen_useful_adaptation_gain_ge_0.02"])),
                    str(bool(s["residual_eeg_corruption_failure"]["any"])),
                ])
    print(json.dumps({"status": "ANALYSIS_COMPLETE_VERIFICATION_PENDING", "subjects": n_sub,
                      "epochs": n_epochs, "candidates": len(cand_ids),
                      "screening": {cid: {"clean_recovery": screening[cid]["clean_chronological_recovery_fraction"],
                                          "clean_deficit_max": screening[cid]["clean_deficit_max_vs_C0"],
                                          "useful_gain_eeg_max": screening[cid]["useful_adaptation_gain_primary_eeg_max"],
                                          "residual_failure": screening[cid]["residual_eeg_corruption_failure"]["any"],
                                          "majority_collapse": screening[cid]["majority_class_collapse_flag_clean"]}
                                     for cid in cand_ids}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

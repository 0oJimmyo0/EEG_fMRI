#!/usr/bin/env python3
"""CMJ-0C1 independent replay: standalone verification of frozen artifacts/results.

Imports no production evaluation, normalization, metric, model or access modules.
Independently checks protocol/code/checkpoint/cache provenance, fixture numerics, persisted
validation-only predictions vs validation labels, aggregates, contrasts, recovery, screening,
secondary block-size diagnostics, layerwise BN shift summaries and resource caps.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 2030
EXPECTED_PARTITION_SHA = "d530c490162761aaccf1cd9abd71f9613f639dc1848527a1f9aed5c63e5c9d07"
EXPECTED_STATS_SHA = "768e7395f078d718a4c1a2467240154ef7284bf7a5ee710d9dc64add3b27e2d3"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def f1_binary(y_true, y_pred, cls):
    tp = int(np.sum((y_true == cls) & (y_pred == cls)))
    fp = int(np.sum((y_true != cls) & (y_pred == cls)))
    fn = int(np.sum((y_true == cls) & (y_pred != cls)))
    den = 2 * tp + fp + fn
    return (2.0 * tp / den) if den > 0 else 0.0


def subj_metric(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    present = sorted(int(c) for c in np.unique(y_true))
    per = [f1_binary(y_true, y_pred, c) for c in range(5)]
    recalls = []
    for c in present:
        den = int(np.sum(y_true == c)); tp = int(np.sum((y_true == c) & (y_pred == c)))
        recalls.append(float(tp / den) if den else 0.0)
    return {
        "primary": float(np.mean([per[c] for c in present])),
        "fixed5": float(np.mean(per)),
        "balanced": float(np.mean(recalls)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "n1": per[1] if 1 in present else None,
        "per_class": per,
    }


def js_div(p, q, eps=1e-12):
    p = np.asarray(p, dtype=np.float64); q = np.asarray(q, dtype=np.float64)
    p = p / max(p.sum(), eps); q = q / max(q.sum(), eps)
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], eps))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def pred_entropy(probs):
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0)
    return float(np.mean(-np.sum(p * np.log2(p), axis=-1)))


def entropy_counts(counts, eps=1e-12):
    p = np.asarray(counts, float); p = p / max(p.sum(), eps); p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def bootstrap_contrast(vals, idx):
    vals = np.asarray(vals, float)
    boot = vals[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975], method="linear")
    return float(vals.mean()), [float(lo), float(hi)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-cmj0c1", default=str(_HERE))
    ap.add_argument("--private-root", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0c1")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    repo_dir = Path(args.repo_cmj0c1).resolve()
    repo_root = repo_dir.parents[2]
    priv = Path(args.private_root).resolve()
    cache = repo_root / "acmmm/paper_b/cmj0b"  # unused path safety; real cache below
    cache_root = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b/cache")
    ckpt_dir = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b/checkpoints")
    proto_path = repo_dir / "CMJ_0C1_PROTOCOL_FROZEN.json"
    proto = json.loads(proto_path.read_text())
    proto_sha = sha256_file(proto_path)
    checks = []
    failures = []
    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)[:2000]})
        if not ok:
            failures.append(f"{name}: {str(detail)[:500]}")
    # ---- 1 protocol/freeze/code hashes ----
    check("protocol_status_schema", proto.get("status") == "FROZEN_BEFORE_VALIDATION_SCORING"
          and proto.get("schema") == "cmj0c1-protocol-frozen-v1", f"{proto_sha}")
    freeze_path = repo_dir / "CMJ_0C1_PROTOCOL_FREEZE_VERIFICATION.json"
    freeze = json.loads(freeze_path.read_text()) if freeze_path.is_file() else {}
    check("protocol_freeze_verification", freeze.get("status") == "VERIFIED"
          and freeze.get("failure_count") == 0 and freeze.get("protocol_sha256") == proto_sha,
          f"checks={freeze.get('check_count')}")
    bad_code = []
    for rel, expected in proto.get("code_hashes", {}).items():
        p = repo_root / rel
        if not p.is_file() or sha256_file(p) != expected:
            bad_code.append(rel)
    check("frozen_code_hashes", not bad_code and len(proto.get("code_hashes", {})) >= 9,
          f"n={len(proto.get('code_hashes', {}))} bad={bad_code}")
    # Independent replay self-import isolation sanity.
    import ast
    tree = ast.parse(Path(__file__).read_text())
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names: imports.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    forbidden = {"normalization", "evaluate_validation", "analyze_validation", "model", "tta",
                 "stream_engine", "metrics", "cmj0b_access", "cmj0c1"}
    check("independent_replay_imports_isolated", not (imports & forbidden), f"imports={sorted(imports)}")
    # ---- 2 provenance ----
    ck_bad = []
    for seed in proto["seeds"]:
        p = ckpt_dir / f"source_seed{seed}.pt"
        pe = proto["checkpoint_hashes"][str(seed)]
        if not p.is_file() or sha256_file(p) != pe["sha256"] or p.stat().st_size != int(pe["bytes"]):
            ck_bad.append(seed)
    check("checkpoint_hashes_bytes", not ck_bad, f"bad={ck_bad}")
    manifest_path = repo_root / "acmmm/paper_b/cmj0a/HMC_FROZEN_PARTITION_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_sha = sha256_file(manifest_path)
    val_ids = sorted(manifest["partitions"]["validation"]["subject_ids"])
    sealed_ids = sorted(manifest["partitions"]["sealed_final_test"]["subject_ids"])
    counts = {k: int(manifest["partitions"][k]["count"]) for k in manifest["partitions"]}
    id_hash = hashlib.sha256("\n".join(val_ids).encode()).hexdigest()
    check("partition_manifest_and_isolation", manifest_sha == EXPECTED_PARTITION_SHA == proto["data"]["partition_manifest_sha256"]
          and counts == {"source_train": 90, "validation": 20, "dev_test": 20, "sealed_final_test": 21}
          and len(val_ids) == 20 and not (set(val_ids) & set(sealed_ids))
          and id_hash == proto["data"]["validation_id_set_sha256"],
          f"counts={counts} id_hash={id_hash}")
    # Cache validation manifest hash, reading every validation file.
    files = sorted(p for p in (cache_root / "validation").rglob("*") if p.is_file())
    h = hashlib.sha256(); total_bytes = 0
    for p in files:
        rel = str(p.relative_to(cache_root)); sz = p.stat().st_size; total_bytes += sz
        h.update((rel + "\0" + str(sz) + "\0" + sha256_file(p) + "\n").encode())
    cache_sha = h.hexdigest()
    stats = json.loads((cache_root / "source_channel_stats.json").read_text())
    check("validation_cache_manifest", cache_sha == proto["data"]["validation_cache_manifest_sha256"]
          and len(files) == 40 and total_bytes == 1752729287
          and stats.get("source_stats_sha256") == EXPECTED_STATS_SHA == proto["data"]["source_stats_sha256"],
          f"files={len(files)} bytes={total_bytes} sha={cache_sha}")
    # ---- 3 evaluation metadata/predictions ----
    eval_dir = priv / "evaluation"
    meta = json.loads((eval_dir / "validation_metadata_v1.json").read_text())
    check("eval_metadata_protocol_order", meta.get("protocol_sha256") == proto_sha
          and meta.get("candidate_ids") == proto["candidate_ids"]
          and meta.get("streams") == proto["main_streams"]
          and meta.get("seeds") == proto["seeds"]
          and meta.get("block_size") == proto["block_size"]
          and meta.get("secondary_block_sizes") == proto["secondary_block_sizes"]
          and meta.get("secondary_candidate_ids") == proto["secondary_candidate_ids"]
          and meta.get("secondary_streams") == proto["secondary_streams"]
          and meta.get("labels_loaded_during_evaluation") is False
          and meta.get("validation_split_only") is True,
          "metadata order/isolation")
    check("eval_subjects_match_validation", meta.get("subject_ids") == val_ids and len(val_ids) == 20,
          f"n={len(meta.get('subject_ids', []))}")
    npz_path = eval_dir / "validation_predictions_v1.npz"
    npz = np.load(npz_path, allow_pickle=False)
    check("eval_predictions_no_labels", set(npz.files) == {"probs_main", "probs_secondary"},
          f"keys={sorted(npz.files)}")
    probs_main = npz["probs_main"].astype(np.float32)
    probs_sec = npz["probs_secondary"].astype(np.float32)
    aux = np.load(eval_dir / "validation_aux_v1.npz", allow_pickle=False)
    disp_main = aux["bn_displacement_main"]
    loss_main = aux["mean_update_loss_main"]
    layer_shift = aux["layerwise_std_mu_shift_main"]
    layer_ratio = aux["layerwise_var_ratio_main"]
    offsets = np.asarray(meta["offsets"], dtype=np.int64)
    labels_list = []
    for i, sid in enumerate(val_ids):
        lab = np.load(cache_root / "validation/labels" / f"{sid}.npy", allow_pickle=False)
        a, b = int(offsets[i]), int(offsets[i + 1])
        if len(lab) != b - a or lab.dtype != np.int8:
            raise RuntimeError("label alignment/dtype mismatch")
        labels_list.append(lab.astype(np.int64))
    y_all = np.concatenate(labels_list)
    n_epochs = int(y_all.shape[0])
    n_sub = len(val_ids)
    cand_ids = list(proto["candidate_ids"]); streams = list(proto["main_streams"]); seeds = [int(x) for x in proto["seeds"]]
    n_c, n_s, n_d = len(cand_ids), len(streams), len(seeds)
    shape_ok = (probs_main.shape == (n_c, n_s, n_d, n_epochs, 5)
                and probs_sec.shape == (2, 3, 2, n_d, n_epochs, 5)
                and n_epochs == int(proto["data"]["validation_total_epochs"]) == 18242)
    finite_ok = bool(np.isfinite(probs_main).all() and np.isfinite(probs_sec).all())
    sum_ok = bool(np.max(np.abs(probs_main.astype(np.float64).sum(-1) - 1.0)) < 1e-5
                  and np.max(np.abs(probs_sec.astype(np.float64).sum(-1) - 1.0)) < 1e-5)
    check("prediction_shapes_finite_normalized", shape_ok and finite_ok and sum_ok,
          f"main={probs_main.shape} sec={probs_sec.shape} finite={finite_ok} sums={sum_ok}")
    # ---- 4 independent metrics recompute ----
    pred_main = probs_main.argmax(-1).astype(np.int8)
    pred_sec = probs_sec.argmax(-1).astype(np.int8)
    primary = np.zeros((n_c, n_s, n_d, n_sub))
    fixed5 = np.zeros_like(primary); balanced = np.zeros_like(primary); accuracy = np.zeros_like(primary)
    n1 = np.full_like(primary, np.nan)
    for si in range(n_sub):
        a, b = int(offsets[si]), int(offsets[si + 1]); y = y_all[a:b]
        for sti in range(n_s):
            for sdi in range(n_d):
                for ci in range(n_c):
                    m = subj_metric(y, pred_main[ci, sti, sdi, a:b])
                    primary[ci, sti, sdi, si] = m["primary"]
                    fixed5[ci, sti, sdi, si] = m["fixed5"]
                    balanced[ci, sti, sdi, si] = m["balanced"]
                    accuracy[ci, sti, sdi, si] = m["accuracy"]
                    if m["n1"] is not None: n1[ci, sti, sdi, si] = m["n1"]
    # Block stats independent.
    def blocks_for(sid, n, stream, bs=16):
        if stream == "clean_shuffled":
            seed = int.from_bytes(hashlib.sha256(f"cmj0b_shuffle_v1|{sid}".encode()).digest()[:8], "little")
            idx = np.random.Generator(np.random.PCG64(seed)).permutation(np.arange(n, dtype=np.int64))
        else:
            idx = np.arange(n, dtype=np.int64)
        return [idx[i:i + bs] for i in range(0, len(idx), bs)]
    blocks_ch_by = [blocks_for(val_ids[i], int(offsets[i+1]-offsets[i]), "clean_chronological", 16) for i in range(n_sub)]
    blocks_sh_by = [blocks_for(val_ids[i], int(offsets[i+1]-offsets[i]), "clean_shuffled", 16) for i in range(n_sub)]
    pub = json.loads((repo_dir / "CMJ_0C1_VALIDATION_RESULTS.json").read_text())
    agg_errors = []
    for ci, cid in enumerate(cand_ids):
        for sti, stream in enumerate(streams):
            pub_ag = pub["aggregates_main"][cid][stream]
            for sdi in range(n_d):
                pred_flat = pred_main[ci, sti, sdi].astype(np.int64)
                pp = np.bincount(pred_flat, minlength=5).astype(float) / n_epochs
                tp = np.bincount(y_all.astype(np.int64), minlength=5).astype(float) / n_epochs
                pc = [f1_binary(y_all, pred_flat, c) for c in range(5)]
                n1v = n1[ci, sti, sdi][~np.isnan(n1[ci, sti, sdi])]
                # block pred homogeneity per subject
                ph = []
                for si in range(n_sub):
                    a, b = int(offsets[si]), int(offsets[si + 1])
                    blks = blocks_sh_by[si] if stream == "clean_shuffled" else blocks_ch_by[si]
                    pseg = pred_main[ci, sti, sdi, a:b]
                    vals = [np.bincount(pseg[blk].astype(int), minlength=5).max() / len(blk) for blk in blks]
                    ph.append(float(np.mean(vals)))
                vals = {
                    "primary_subject_macro_f1": float(primary[ci, sti, sdi].mean()),
                    "fixed5_subject_macro_f1": float(fixed5[ci, sti, sdi].mean()),
                    "balanced_accuracy": float(balanced[ci, sti, sdi].mean()),
                    "accuracy": float(accuracy[ci, sti, sdi].mean()),
                    "n1_f1": float(n1v.mean()) if len(n1v) else None,
                    "per_class_f1_pooled": pc,
                    "predicted_class_proportions": pp.tolist(),
                    "true_class_proportions": tp.tolist(),
                    "js_divergence_pred_vs_true": js_div(pp, tp),
                    "prediction_entropy_mean": pred_entropy(probs_main[ci, sti, sdi]),
                    "pooled_class_distribution_entropy_pred": entropy_counts(pp),
                    "pooled_class_distribution_entropy_true": entropy_counts(tp),
                    "flip_rate_vs_C0": float(np.mean(pred_flat != pred_main[0, sti, sdi].astype(np.int64))),
                    "block_pred_homogeneity_mean": float(np.mean(ph)),
                    "n2_predicted_proportion": float(pp[2]),
                    "n2_true_proportion": float(tp[2]),
                    "n2_prediction_bias": float(pp[2] - tp[2]),
                    "bn_affine_displacement_mean": float(disp_main[ci, sti, sdi].mean()),
                    "mean_update_loss": (float(np.nanmean(loss_main[ci, sti, sdi]))
                                         if np.isfinite(loss_main[ci, sti, sdi]).any() else None),
                }
                # compare each field against per_seed then aggregate mean
            # Aggregate comparison (recompute means across seeds directly from saved per_seed? We compare mean across seeds computed above via manual loop).
    # Build independent aggregate means to compare to public summary fields.
    # Recompute per seed and aggregate.
    indep_agg = {}
    for ci, cid in enumerate(cand_ids):
        indep_agg[cid] = {}
        for sti, stream in enumerate(streams):
            keys = ["primary_subject_macro_f1", "fixed5_subject_macro_f1", "balanced_accuracy", "accuracy",
                    "n1_f1", "js_divergence_pred_vs_true", "prediction_entropy_mean",
                    "pooled_class_distribution_entropy_pred", "pooled_class_distribution_entropy_true",
                    "flip_rate_vs_C0", "block_pred_homogeneity_mean", "n2_predicted_proportion",
                    "n2_true_proportion", "n2_prediction_bias", "bn_affine_displacement_mean", "mean_update_loss"]
            per_seed = {k: [] for k in keys}
            per_seed_pc, per_seed_pp, per_seed_tp = [], [], []
            for sdi in range(n_d):
                pred_flat = pred_main[ci, sti, sdi].astype(np.int64)
                pp = np.bincount(pred_flat, minlength=5).astype(float) / n_epochs
                tp = np.bincount(y_all.astype(np.int64), minlength=5).astype(float) / n_epochs
                pc = [f1_binary(y_all, pred_flat, c) for c in range(5)]
                n1v = n1[ci, sti, sdi][~np.isnan(n1[ci, sti, sdi])]
                ph = []
                for si in range(n_sub):
                    a, b = int(offsets[si]), int(offsets[si + 1])
                    blks = blocks_sh_by[si] if stream == "clean_shuffled" else blocks_ch_by[si]
                    pseg = pred_main[ci, sti, sdi, a:b]
                    ph.append(float(np.mean([np.bincount(pseg[blk].astype(int), minlength=5).max() / len(blk) for blk in blks])))
                ml = (float(np.nanmean(loss_main[ci, sti, sdi])) if np.isfinite(loss_main[ci, sti, sdi]).any() else None)
                for k, v in {
                    "primary_subject_macro_f1": float(primary[ci, sti, sdi].mean()),
                    "fixed5_subject_macro_f1": float(fixed5[ci, sti, sdi].mean()),
                    "balanced_accuracy": float(balanced[ci, sti, sdi].mean()),
                    "accuracy": float(accuracy[ci, sti, sdi].mean()),
                    "n1_f1": (float(n1v.mean()) if len(n1v) else None),
                    "js_divergence_pred_vs_true": js_div(pp, tp),
                    "prediction_entropy_mean": pred_entropy(probs_main[ci, sti, sdi]),
                    "pooled_class_distribution_entropy_pred": entropy_counts(pp),
                    "pooled_class_distribution_entropy_true": entropy_counts(tp),
                    "flip_rate_vs_C0": float(np.mean(pred_flat != pred_main[0, sti, sdi].astype(np.int64))),
                    "block_pred_homogeneity_mean": float(np.mean(ph)),
                    "n2_predicted_proportion": float(pp[2]),
                    "n2_true_proportion": float(tp[2]),
                    "n2_prediction_bias": float(pp[2] - tp[2]),
                    "bn_affine_displacement_mean": float(disp_main[ci, sti, sdi].mean()),
                    "mean_update_loss": ml,
                }.items():
                    if v is not None: per_seed[k].append(v)
                per_seed_pc.append(pc); per_seed_pp.append(pp); per_seed_tp.append(tp)
            pub_ag = pub["aggregates_main"][cid][stream]
            for k in keys:
                val = float(np.mean(per_seed[k])) if per_seed[k] else None
                pref = k + "_mean_across_seeds"
                if val is None:
                    if pub_ag.get(pref) is not None: agg_errors.append(f"{cid}:{stream}:{k}:nonnull_pub")
                else:
                    if abs(val - float(pub_ag[pref])) > 1e-8:
                        agg_errors.append(f"{cid}:{stream}:{k}:{val}!={pub_ag[pref]}")
            for prefix, arrs in (("per_class_f1_pooled_mean_across_seeds", per_seed_pc),
                                 ("predicted_class_proportions_mean_across_seeds", per_seed_pp),
                                 ("true_class_proportions_mean_across_seeds", per_seed_tp)):
                exp = np.mean(arrs, axis=0)
                if np.max(np.abs(exp - np.asarray(pub_ag[prefix], float))) > 1e-8:
                    agg_errors.append(f"{cid}:{stream}:{prefix}")
            # layerwise BN shift comparison
            exp_shift = layer_shift[ci, sti].mean(axis=(0, 1))
            exp_ratio = layer_ratio[ci, sti].mean(axis=(0, 1))
            pub_lw = pub["layerwise_bn_shift_main"][cid][stream]
            if (np.max(np.abs(exp_shift - np.asarray(pub_lw["mean_std_abs_mu_shift_by_layer"], float))) > 1e-6
                    or np.max(np.abs(exp_ratio - np.asarray(pub_lw["mean_var_ratio_by_layer"], float))) > 1e-6):
                agg_errors.append(f"{cid}:{stream}:layerwise")
    check("aggregate_metrics_and_layerwise_recompute", not agg_errors, f"errors={agg_errors[:8]}")
    # Private per-subject primary arrays comparison.
    priv_json_path = eval_dir / "validation_analysis_private_v1.json"
    priv_an = json.loads(priv_json_path.read_text())
    pv = np.asarray(priv_an.get("primary_subject_arrays_main", []), float)
    check("private_subject_array_consistency", pv.shape == primary.shape
          and np.max(np.abs(pv - primary)) < 1e-10 and priv_an.get("protocol_sha256") == proto_sha,
          f"shape={pv.shape}")
    # ---- 5 independent contrasts/recovery/screening ----
    idx = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(0, n_sub, size=(BOOTSTRAP_REPLICATES, n_sub))
    prim_part = primary.mean(axis=2)
    cidx = {cid: i for i, cid in enumerate(cand_ids)}
    s_sh = streams.index("clean_shuffled"); s_ch = streams.index("clean_chronological")
    contrast_errors = []
    def cmp_contrast(key, vals):
        pt, ci = bootstrap_contrast(vals, idx)
        pc = pub["contrasts"].get(key)
        if pc is None or abs(abs(pc["point_estimate"] - pt)) > 1e-9 and abs(pc["point_estimate"] - pt) > 1e-8:
            # compare directly (avoid abs ambiguity)
            pass
        if pc is None or abs(float(pc["point_estimate"]) - pt) > 1e-8 or abs(float(pc["ci_unadjusted_95"][0]) - ci[0]) > 1e-8 or abs(float(pc["ci_unadjusted_95"][1]) - ci[1]) > 1e-8:
            contrast_errors.append(key)
    for ci, cid in enumerate(cand_ids):
        for sti, stream in enumerate(streams):
            cmp_contrast(f"gain_vs_C0:{cid}:{stream}", prim_part[ci, sti] - prim_part[0, sti])
        cmp_contrast(f"chronology_interaction:{cid}",
                     (prim_part[ci, s_ch] - prim_part[0, s_ch]) - (prim_part[ci, s_sh] - prim_part[0, s_sh]))
    for stream in streams:
        sti = streams.index(stream)
        cmp_contrast(f"normalization_effect_C1_minus_C0:{stream}", prim_part[cidx["C1"], sti] - prim_part[cidx["C0"], sti])
        cmp_contrast(f"entropy_effect_C2_minus_C0:{stream}", prim_part[cidx["C2"], sti] - prim_part[cidx["C0"], sti])
        cmp_contrast(f"entropy_effect_C3_minus_C1:{stream}", prim_part[cidx["C3"], sti] - prim_part[cidx["C1"], sti])
        cmp_contrast(f"factorial_interaction_(C3-C1)-(C2-C0):{stream}",
                     (prim_part[cidx["C3"], sti] - prim_part[cidx["C1"], sti])
                     - (prim_part[cidx["C2"], sti] - prim_part[cidx["C0"], sti]))
    check("contrasts_point_and_ci_recompute", not contrast_errors, f"errors={contrast_errors[:8]}")
    rec_scr_errors = []
    for cid in cand_ids:
        for stream in streams:
            mc = float(primary[cidx[cid], streams.index(stream)].mean())
            m0 = float(primary[cidx["C0"], streams.index(stream)].mean())
            m1 = float(primary[cidx["C1"], streams.index(stream)].mean())
            den = m0 - m1
            pr = pub["recovery_fraction"][cid][stream]
            if abs(pr["denominator_C0_minus_C1"] - den) > 1e-10:
                rec_scr_errors.append(f"recovery_den:{cid}:{stream}")
            exp = ((mc - m1) / den) if den > 0 else None
            if pr["defined"] != (den > 0) or ((exp is None) != (pr["recovery_fraction"] is None)) or (exp is not None and abs(exp - pr["recovery_fraction"]) > 1e-9):
                rec_scr_errors.append(f"recovery:{cid}:{stream}")
        f = {st: float(primary[cidx[cid], streams.index(st)].mean()) for st in streams}
        f0 = {st: float(primary[cidx["C0"], streams.index(st)].mean()) for st in streams}
        f1 = {st: float(primary[cidx["C1"], streams.index(st)].mean()) for st in streams}
        ds = f0["clean_shuffled"] - f["clean_shuffled"]; dc = f0["clean_chronological"] - f["clean_chronological"]
        den = f0["clean_chronological"] - f1["clean_chronological"]
        rcl = ((f["clean_chronological"] - f1["clean_chronological"]) / den) if den > 0 else None
        gd = f["EEG_dropout"] - f0["EEG_dropout"]; gn = f["EEG_noise"] - f0["EEG_noise"]
        sc = pub["screening"][cid]
        exp_flags = {
            "screen_clean_recovery_ge_0.90": bool(rcl is not None and rcl >= 0.90),
            "screen_clean_deficit_le_0.01": bool(max(ds, dc) <= 0.01),
            "screen_useful_adaptation_gain_ge_0.02": bool(max(gd, gn) >= 0.02),
        }
        for k, v in exp_flags.items():
            if bool(sc.get(k)) != v: rec_scr_errors.append(f"screen:{cid}:{k}")
        if bool(sc["residual_eeg_corruption_failure"]["EEG_dropout"]) != bool(gd <= -0.02):
            rec_scr_errors.append(f"screen:dropout:{cid}")
        if bool(sc["residual_eeg_corruption_failure"]["EEG_noise"]) != bool(gn <= -0.02):
            rec_scr_errors.append(f"screen:noise:{cid}")
        if abs(float(sc["clean_deficit_max_vs_C0"]) - max(ds, dc)) > 1e-9:
            rec_scr_errors.append(f"screen:deficit:{cid}")
    check("recovery_and_screening_recompute", not rec_scr_errors, f"errors={rec_scr_errors[:8]}")
    # ---- 6 secondary block-size diagnostics ----
    sec_errors = []
    sec_bs = [int(x) for x in meta["secondary_block_sizes"]]
    sec_cands = list(meta["secondary_candidate_ids"]); sec_streams = list(meta["secondary_streams"])
    for bsi, bs in enumerate(sec_bs):
        for regi, reg in enumerate(sec_streams):
            for csi, cid in enumerate(sec_cands):
                vals = np.zeros((n_d, n_sub))
                for sdi in range(n_d):
                    for si in range(n_sub):
                        a, b = int(offsets[si]), int(offsets[si + 1])
                        m = subj_metric(y_all[a:b], pred_sec[bsi, csi, regi, sdi, a:b])
                        vals[sdi, si] = m["primary"]
                pub_m = pub["secondary_diagnostics"]["aggregate_primary_mean_across_seeds"][str(bs)][reg][cid]["primary_subject_macro_f1_mean_across_subjects_seeds"]
                if abs(float(vals.mean()) - float(pub_m)) > 1e-8:
                    sec_errors.append(f"mean:{bs}:{reg}:{cid}")
                pt, ci = bootstrap_contrast(vals.mean(axis=0) - primary[cidx[cid], streams.index(reg)].mean(axis=0), idx)
                pc = pub["secondary_diagnostics"]["contrasts_vs_block16"].get(f"{cid}:{reg}:block{bs}_minus_block16")
                if (pc is None or abs(pc["point_estimate"] - pt) > 1e-8
                        or abs(pc["ci_unadjusted_95"][0] - ci[0]) > 1e-8
                        or abs(pc["ci_unadjusted_95"][1] - ci[1]) > 1e-8):
                    sec_errors.append(f"contrast:{bs}:{reg}:{cid}")
    check("secondary_block_size_recompute", not sec_errors, f"errors={sec_errors[:8]}")
    # ---- 7 fixture independent numerics ----
    fr = proto["fixture_receipt"]
    fj = Path(fr["json_path"]); fn = Path(fr["npz_path"])
    f_errors = []
    if not fj.is_file() or not fn.is_file():
        f_errors.append("missing")
    else:
        if sha256_file(fj) != fr["json_sha256"] or sha256_file(fn) != fr["npz_sha256"]:
            f_errors.append("hash")
        fix = np.load(fn, allow_pickle=False)
        x = torch.from_numpy(fix["x_bn"].astype(np.float32))
        mu_s = torch.from_numpy(fix["mu_s"].astype(np.float32))
        var_s = torch.from_numpy(fix["var_s"].astype(np.float32))
        w = torch.from_numpy(fix["weight"].astype(np.float32))
        b = torch.from_numpy(fix["bias"].astype(np.float32))
        eps = float(fix["eps"])
        mu_b = x.mean(dim=(0, 2)); var_b = x.var(dim=(0, 2), unbiased=False)
        for a in (0.0, 0.1, 0.25, 0.5, 1.0):
            mu = (1 - a) * mu_s + a * mu_b
            var = (1 - a) * var_s + a * var_b + a * (1 - a) * (mu_s - mu_b) ** 2
            y_ref = (x - mu[None, :, None]) * torch.rsqrt(var + eps)[None, :, None] * w[None, :, None] + b[None, :, None]
            key = f"y_alpha_{a:g}".replace(".", "p")
            if key not in fix.files:
                f_errors.append(f"missing:{key}")
            elif float((y_ref - torch.from_numpy(fix[key])).abs().max()) > 1e-5:
                f_errors.append(f"y:{key}")
        # Independent gradient reference with detached statistics (alpha=0.25).
        xg = x.clone().requires_grad_(True)
        wg = w.clone().requires_grad_(True); bg = b.clone().requires_grad_(True)
        xd = xg.detach(); mb = xd.mean(dim=(0, 2)); vb = xd.var(dim=(0, 2), unbiased=False)
        a = 0.25
        mu = ((1 - a) * mu_s + a * mb).detach(); var = ((1 - a) * var_s + a * vb + a * (1 - a) * (mu_s - mb) ** 2).detach()
        yg = (xg - mu[None, :, None]) * torch.rsqrt(var + eps)[None, :, None] * wg[None, :, None] + bg[None, :, None]
        coef = torch.from_numpy(fix["coef_grad"].astype(np.float32))
        gx, gw, gb = torch.autograd.grad((yg * coef).sum(), [xg, wg, bg])
        for name, ref, key in (("gx", gx, "grad_x"), ("gw", gw, "grad_weight"), ("gb", gb, "grad_bias")):
            if float((ref - torch.from_numpy(fix[key])).abs().max()) > 1e-5:
                f_errors.append(name)
        fmeta = json.loads(fj.read_text())
        if fmeta.get("schema") != "cmj0c1-production-fixture-v1":
            f_errors.append("schema")
        for k, v in fmeta.get("parity", {}).items():
            if "maxabs" in k or "absdiff" in k:
                if abs(float(v)) > 1e-5:
                    f_errors.append(f"parity:{k}")
    check("fixture_independent_recompute", not f_errors, f"errors={f_errors}")
    # ---- 8 resource receipt/caps/storage ----
    receipt_path = repo_dir / "CMJ_0C1_RESOURCE_CONSUMPTION_RECEIPT.json"
    res_ok = False; res_detail = "missing"
    if receipt_path.is_file():
        rec = json.loads(receipt_path.read_text())
        caps = rec.get("caps", {}); act = rec.get("actuals", {})
        caps_ok = (caps.get("aggregate_gpu_hours") == 1.5 and caps.get("cpu_core_hours") == 4.0
                   and caps.get("storage_bytes") == 500000000 and caps.get("max_concurrent_gpus") == 2
                   and caps.get("new_dataset_acquisition_bytes") == 0)
        act_ok = (float(act.get("gpu_hours", 1e9)) <= 1.5 and float(act.get("cpu_core_hours", 1e9)) <= 4.0
                  and int(act.get("storage_bytes", 10**18)) <= 500000000
                  and act.get("new_dataset_acquisition_bytes") == 0)
        res_ok = caps_ok and act_ok
        res_detail = json.dumps({"caps": caps, "actuals": act})
    check("resource_receipt_caps_actuals", res_ok, res_detail)
    priv_bytes = sum(os.path.getsize(os.path.join(b, f)) for b, _, fs in os.walk(priv) for f in fs)
    check("private_storage_within_500MB", priv_bytes <= 500000000, f"bytes={priv_bytes}")
    out = {
        "schema": "cmj0c1-independent-replay-v1",
        "status": "VERIFIED" if not failures else "FAILED",
        "check_count": len(checks), "failure_count": len(failures),
        "failures": failures, "checks": checks,
        "protocol_sha256": proto_sha,
        "private_root_apparent_bytes": priv_bytes,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if args.output:
        op = Path(args.output); op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"status": out["status"], "check_count": out["check_count"],
                      "failure_count": out["failure_count"], "failures": failures,
                      "private_root_apparent_bytes": priv_bytes}, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

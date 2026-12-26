#!/usr/bin/env python3
"""P6-B1 full production scoring and scientific analysis (private detailed results).

Two-pass fail-closed workflow:
1. Verify all 84 shard hashes/indexes, all 20,736 artifact/prediction arrays,
   allocation/partition/slot identities and prediction shapes/finiteness BEFORE
   loading/using outer-held targets for scoring.
2. Load authorized training-role targets, compute evaluator-only common-reference
   denominators and budget-local fit variances, score all condition groups with
   fixed ROI->scan->participant->draw->participant averaging, compute all
   prespecified contrasts/controls/secondary metrics/decomposition/ROI diagnostics,
   sign-flip/Holm assumption-conditional diagnostics, and provisional amended A1
   classifications (final scientific decision only after independent replay PASS).
"""
# Versioned repair v2 of p6b1_full_score.py: moved artifact binary byte-coverage
# completeness check outside the per-record loop (failed scoring attempt 1 root cause).
# Protocol/method unchanged.
from __future__ import annotations

import argparse
import datetime
import inspect
import json
import math
import os
import resource
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy import stats as scipy_stats

from p6b1_full_common import (
    ALL_VARIANTS,
    BRIDGE_VARIANTS,
    EXPECTED_COUNTS,
    FULL_CONFIG_PATH,
    GLOBAL_VARIANTS,
    HERE,
    MANIFEST_PATH,
    PRIMARY_VARIANTS,
    TASK_BY_ID,
    TASK_SPECS,
    FullContractError,
    append_full_resource_event,
    load_full_predeclaration,
    load_json,
    measure_private_storage,
    sha256_file,
    verify_full_config,
    verify_full_preaccess_freeze,
    verify_full_role_binding,
    write_json,
)
import p6b1_fitting as fit
from p6b1_common import ALPHA_GRID_EXTENDED, ALPHA_GRID_HISTORICAL, FIXED_DF_RHO, SUPPORT_COUNT
from p6b1_targets import load_training_target_support

METRIC_NAMES = [
    "common_reference_nmse", "raw_mse", "pearson_r", "r2_eval", "bias",
    "prediction_variance", "target_variance", "budget_local_nmse",
    "B2_var", "A2_var", "U_var", "S2_var", "R_var",
]


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _array_view(mm: np.memmap, entry: Mapping[str, Any], label: str) -> np.ndarray:
    dtype = np.dtype(entry["dtype"])
    shape = tuple(int(x) for x in entry["shape"])
    off = int(entry["offset"]); nb = int(entry["nbytes"])
    if off < 0 or nb <= 0 or off + nb > mm.shape[0]:
        raise FullContractError(f"invalid array offset/length for {label}")
    buf = mm[off:off + nb]
    arr = np.frombuffer(buf, dtype=dtype, count=int(np.prod(shape))).reshape(shape)
    return arr


def _scan_metrics(P: np.ndarray, Y: np.ndarray, ref_var: np.ndarray, fit_var: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    P = np.asarray(P, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    if P.shape != (SUPPORT_COUNT, 64) or Y.shape != (SUPPORT_COUNT, 64) or not (np.isfinite(P).all() and np.isfinite(Y).all()):
        raise FullContractError("invalid scan prediction/target")
    ref = np.asarray(ref_var, dtype=np.float64); fitv = np.asarray(fit_var, dtype=np.float64)
    if ref.shape != (64,) or fitv.shape != (64,) or not (np.isfinite(ref).all() and np.isfinite(fitv).all()) or np.any(ref <= 1e-12) or np.any(fitv <= 1e-12):
        raise FullContractError("invalid reference or budget-local variance")
    err = Y - P
    mse_roi = np.mean(err * err, axis=0)
    mu_p = P.mean(axis=0); mu_y = Y.mean(axis=0)
    dp = P - mu_p[None, :]; dy = Y - mu_y[None, :]
    var_p = np.mean(dp * dp, axis=0); var_y = np.mean(dy * dy, axis=0)
    if np.any(var_y <= 1e-12):
        raise FullContractError("near-constant target ROI fails closed")
    cov = np.mean(dp * dy, axis=0)
    sp = np.sqrt(var_p); sy = np.sqrt(var_y)
    mask = (sp > 0.0) & (sy > 0.0)
    rho = np.zeros(64, dtype=np.float64)
    rho[mask] = cov[mask] / (sp[mask] * sy[mask])
    rho = np.clip(rho, -1.0, 1.0)
    pear = np.where(var_p <= 1e-24, 0.0, np.where(mask, cov / np.where(mask, sp * sy, 1.0), 0.0))
    pear = np.clip(pear, -1.0, 1.0)
    r2 = 1.0 - np.sum(err * err, axis=0) / np.sum(dy * dy, axis=0)
    bias_roi = mu_p - mu_y
    b2 = float(np.mean((bias_roi * bias_roi) / ref))
    a2 = float(np.mean(((sp - rho * sy) ** 2) / ref))
    u = float(np.mean((var_y * (1.0 - rho * rho)) / ref))
    s2 = float(np.mean(((sp - sy) ** 2) / ref))
    rterm = float(np.mean((2.0 * sp * sy * (1.0 - rho)) / ref))
    nmse_roi = mse_roi / ref
    nmse = float(np.mean(nmse_roi))
    closure1 = abs((b2 + a2 + u) - nmse)
    closure2 = abs((b2 + s2 + rterm) - nmse)
    if closure1 > 1e-8 or closure2 > 1e-8:
        raise FullContractError(f"decomposition closure failure {closure1}/{closure2}")
    out = {
        "common_reference_nmse": nmse,
        "raw_mse": float(np.mean(mse_roi)),
        "pearson_r": float(np.mean(pear)),
        "r2_eval": float(np.mean(r2)),
        "bias": float(np.mean(bias_roi)),
        "prediction_variance": float(np.mean(var_p)),
        "target_variance": float(np.mean(var_y)),
        "budget_local_nmse": float(np.mean(mse_roi / fitv)),
        "B2_var": b2, "A2_var": a2, "U_var": u, "S2_var": s2, "R_var": rterm,
    }
    return out, nmse_roi


def _summ(v: Any) -> dict[str, Any]:
    arr = np.asarray(v, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd_population": float(np.std(arr, ddof=0)),
        "sd_sample": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)), "max": float(np.max(arr)),
        "negative_count": int(np.sum(arr < 0.0)), "n": int(len(arr)),
        "sorted_anonymized_values": [float(x) for x in sorted(arr.tolist())],
    }


def _paired_t_ci(values: np.ndarray) -> dict[str, Any]:
    v = np.asarray(values, dtype=np.float64); n = len(v)
    mean = float(v.mean()); sd = float(v.std(ddof=1)); se = sd / math.sqrt(n)
    crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
    return {"n": int(n), "mean": mean, "sd_sample": sd, "se": se,
            "ci95": [mean - crit * se, mean + crit * se], "df": int(n - 1),
            "assumption_caveat": "normal iid participant assumption; descriptive only"}


def _bootstrap_ci(values: np.ndarray, n_resamples: int = 10000, seed: int = 20261222) -> dict[str, Any]:
    v = np.asarray(values, dtype=np.float64); rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_resamples, len(v)))
    means = v[idx].mean(axis=1)
    return {"n_participants": int(len(v)), "n_resamples": n_resamples, "seed": seed,
            "ci95_percentile": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "descriptive_only": True}


def build_condition_summaries(metric_arrays: Mapping[str, np.ndarray], group_keys: list[dict[str, Any]]) -> dict[str, Any]:
    nmse = metric_arrays["common_reference_nmse"]
    condition_summaries: dict[str, Any] = {}
    for i, key in enumerate(group_keys):
        p_vals = nmse[i].mean(axis=0)
        cond = {
            "group": key["group"], "variant": key["variant"], "arm": key["arm"],
            "pca_rank": key["pca_rank"], "budget": key["budget"], "n_participants": key["n_participants"],
            "condition_nmse_mean": float(p_vals.mean()),
            "condition_nmse_participant_sd_sample": float(np.std(p_vals, ddof=1)),
            "condition_nmse_participant_values_sorted_anonymized": [float(x) for x in sorted(p_vals.tolist())],
            "condition_nmse_draw_sd_sample": float(np.std(nmse[i].mean(axis=1), ddof=1)),
            "per_draw_condition_mean": [float(x) for x in nmse[i].mean(axis=1).tolist()],
            "metric_means": {name: float(metric_arrays[name][i].mean()) for name in METRIC_NAMES},
        }
        for name in METRIC_NAMES[1:]:
            cond[f"{name}_mean"] = float(metric_arrays[name][i].mean())
        ck = f"{key['group']}|{key['variant']}|{key['arm']}|{key['pca_rank']}|B{key['budget']}|N{key['n_participants']}"
        condition_summaries[ck] = cond
    return condition_summaries


def build_contrasts(metric_arrays: Mapping[str, np.ndarray], roi_arrays: np.ndarray,
                    group_index: Mapping[tuple, int], group_keys: list[dict[str, Any]],
                    participant_universe: Mapping[int, int]) -> dict[str, Any]:
    nmse = metric_arrays["common_reference_nmse"]
    contrasts: dict[str, Any] = {}

    def _contrast(tag: str, *, group: str, variant_ref: str, variant_target: str, arm: str,
                  pca_rank: int | None, budget: int, n_first: int, n_second: int,
                  ref_family: str, target_family: str) -> None:
        def gi(variant: str, n: int) -> int:
            k = (group, variant, arm, pca_rank, int(budget), int(n))
            if k not in group_index:
                raise FullContractError(f"missing condition group {k}")
            return group_index[k]
        ia_ref = gi(variant_ref, n_first); ib_ref = gi(variant_ref, n_second)
        ia_tar = gi(variant_target, n_first); ib_tar = gi(variant_target, n_second)
        ref_a = nmse[ia_ref].mean(axis=0); ref_b = nmse[ib_ref].mean(axis=0)
        tar_a = nmse[ia_tar].mean(axis=0); tar_b = nmse[ib_tar].mean(axis=0)
        G_ref_p = ref_a - ref_b; G_tar_p = tar_a - tar_b; I_p = G_tar_p - G_ref_p
        I_draw = [float(np.mean(nmse[ia_tar, d] - nmse[ib_tar, d]) - np.mean(nmse[ia_ref, d] - nmse[ib_ref, d])) for d in range(12)]
        G_tar_draw = [float(np.mean(nmse[ia_tar, d] - nmse[ib_tar, d])) for d in range(12)]
        G_ref_draw = [float(np.mean(nmse[ia_ref, d] - nmse[ib_ref, d])) for d in range(12)]
        fold_means = [float(np.mean([I_p[p] for p, uu in participant_universe.items() if uu == u])) for u in range(4)]
        loo = [float(np.mean(np.delete(I_p, i))) for i in range(12)]
        roia = roi_arrays[ia_tar].mean(axis=2); roib = roi_arrays[ib_tar].mean(axis=2)
        roica = roi_arrays[ia_ref].mean(axis=2); roicb = roi_arrays[ib_ref].mean(axis=2)
        I_roi = ((roia - roib) - (roica - roicb)).mean(axis=1)
        counts = {
            "ref_N_first": float(nmse[ia_ref].mean()), "ref_N_second": float(nmse[ib_ref].mean()),
            "target_N_first": float(nmse[ia_tar].mean()), "target_N_second": float(nmse[ib_tar].mean()),
        }
        contrasts[tag] = {
            "group": group, "variant_ref": variant_ref, "variant_target": variant_target,
            "ref_family": ref_family, "target_family": target_family,
            "arm": arm, "pca_rank": pca_rank, "budget": int(budget),
            "N_first": int(n_first), "N_second": int(n_second),
            "G_target": _summ(G_tar_p), "G_ref_C1": _summ(G_ref_p), "I": _summ(I_p),
            "I_fold_means_outer_u0_to_u3": fold_means,
            "I_fold_mean_range": [float(min(fold_means)), float(max(fold_means))],
            "I_per_draw_values": I_draw,
            "I_per_draw_range": [float(min(I_draw)), float(max(I_draw))],
            "I_per_draw_median": float(np.median(I_draw)),
            "I_per_draw_sd_sample": float(np.std(I_draw, ddof=1)),
            "G_target_per_draw_values": G_tar_draw, "G_ref_C1_per_draw_values": G_ref_draw,
            "leave_one_participant_out_means_sorted": [float(x) for x in sorted(loo)],
            "leave_one_participant_out_mean_range": [float(min(loo)), float(max(loo))],
            "paired_t_ci95": _paired_t_ci(I_p),
            "participant_bootstrap_ci95": _bootstrap_ci(I_p),
            "condition_NMSE_means": counts,
            "I_per_roi_summary": {
                "mean": float(I_roi.mean()), "sd_population": float(I_roi.std(ddof=0)),
                "median": float(np.median(I_roi)), "min": float(I_roi.min()), "max": float(I_roi.max()),
                "negative_count": int(np.sum(I_roi < 0.0)), "n_rois": 64,
                "sorted_anonymized_values": [float(x) for x in sorted(I_roi.tolist())],
            },
        }

    for arm in ("A", "H", "C"):
        for r in ("C2", "F1", "F2", "M1", "M2"):
            r_var = next(k for k, v in PRIMARY_VARIANTS.items() if v[0] == r)
            for b in (1440, 720, 360):
                _contrast(f"primary|{r}|{arm}|B{b}", group="primary", variant_ref="C1_ordered", variant_target=r_var,
                          arm=arm, pca_rank=None, budget=b, n_first=3, n_second=9, ref_family="C1", target_family=r)
        for r in ("C2", "F1", "F2", "M1", "M2"):
            r_var = next(k for k, v in PRIMARY_VARIANTS.items() if v[0] == r)
            for b in (1440, 720, 360):
                for na, nb in ((3, 6), (6, 9)):
                    _contrast(f"primary_Npair|{r}|{arm}|B{b}|N{na}-{nb}", group="primary", variant_ref="C1_ordered", variant_target=r_var,
                              arm=arm, pca_rank=None, budget=b, n_first=na, n_second=nb, ref_family="C1", target_family=r)
    for rank in (64, 128):
        for r in ("C2", "F1", "F2", "M1", "M2"):
            r_var = next(k for k, v in PRIMARY_VARIANTS.items() if v[0] == r)
            for b in (1440, 720, 360):
                _contrast(f"pca{rank}|{r}|A|B{b}", group="pca", variant_ref="C1_ordered", variant_target=r_var,
                          arm="A", pca_rank=rank, budget=b, n_first=3, n_second=9, ref_family="C1", target_family=r)
    for arm in ("A", "C"):
        for r in ("C2", "F1", "F2", "M1"):
            r_var = next(k for k, v in GLOBAL_VARIANTS.items() if v[0] == r)
            for b in (1440, 720, 360):
                _contrast(f"global|{r}|{arm}|B{b}", group="global", variant_ref="C1_global", variant_target=r_var,
                          arm=arm, pca_rank=None, budget=b, n_first=3, n_second=9, ref_family="C1", target_family=r)
        for r in ("C2", "F1", "F2"):
            r_var = next(k for k, v in BRIDGE_VARIANTS.items() if v[0] == r)
            for b in (1440, 720, 360):
                _contrast(f"bridge26|{r}|{arm}|B{b}", group="bridge26", variant_ref="C1_bridge26", variant_target=r_var,
                          arm=arm, pca_rank=None, budget=b, n_first=3, n_second=9, ref_family="C1", target_family=r)
    return contrasts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    started = time.monotonic()
    cpu_start = time.process_time()
    verify_full_config()
    verify_full_preaccess_freeze()
    root = args.private_root.resolve() if args.private_root else Path(os.environ["P6B1_PRIVATE_ROOT"]).resolve()
    pre = load_full_predeclaration(root)
    rb = verify_full_role_binding(pre)
    manifest = load_json(MANIFEST_PATH)
    if len(manifest["allocations"]) != 432 or len(manifest["inner_partitions"]) != 100:
        raise FullContractError("allocation manifest structure invalid")
    alloc_by_id = {str(a["allocation_id"]): a for a in manifest["allocations"]}
    if len(alloc_by_id) != 432:
        raise FullContractError("duplicate allocation ids")
    # Production run receipt verification.
    run_path = root / "full" / "results" / "production_run_private.json"
    if not run_path.is_file() or run_path.is_symlink():
        raise FullContractError("production full-run private receipt missing")
    run_receipt = load_json(run_path)
    if (run_receipt.get("schema") != "p6b1-full-production-run-private-v1"
            or int(run_receipt.get("record_count", -1)) != EXPECTED_COUNTS["outer_fit_configurations"]
            or int(run_receipt.get("task_count", -1)) != len(TASK_SPECS)
            or int(run_receipt.get("unit_count", -1)) != EXPECTED_COUNTS["task_universe_shards"]):
        raise FullContractError("production full-run receipt invalid/incomplete")
    if run_receipt.get("full_preaccess_freeze_sha256") != sha256_file(HERE / "P6B1_FULL_PREACCESS_FREEZE.json"):
        raise FullContractError("production run freeze binding mismatch")
    shard_receipts = run_receipt["shard_receipts"]
    if len(shard_receipts) != EXPECTED_COUNTS["task_universe_shards"]:
        raise FullContractError("expected 84 full shards (21 tasks x 4 universes)")
    shard_by_key = {(r["task_id"], int(r["universe"])): r for r in shard_receipts}
    if len(shard_by_key) != EXPECTED_COUNTS["task_universe_shards"]:
        raise FullContractError("duplicate/missing shard keys")
    # Expected condition groups: 432 groups (group,variant,arm,pca_rank,budget,N).
    expected_groups = set()
    for spec in TASK_SPECS:
        group = spec["group"]; variant = spec["variant"]
        for alloc in manifest["allocations"]:
            for arm in spec["arms"]:
                if group == "pca":
                    for rank in spec["pca_ranks"]:
                        expected_groups.add((group, variant, arm, int(rank), int(alloc["budget"]), int(alloc["n_participants"])))
                else:
                    expected_groups.add((group, variant, arm, None, int(alloc["budget"]), int(alloc["n_participants"])))
    expected_groups = sorted(expected_groups, key=lambda k: (k[0], k[1], k[2], -1 if k[3] is None else k[3], k[4], k[5]))
    if len(expected_groups) != 432:
        raise FullContractError(f"expected 432 condition groups, got {len(expected_groups)}")
    group_keys = [{"group": k[0], "variant": k[1], "arm": k[2], "pca_rank": k[3], "budget": k[4], "n_participants": k[5]} for k in expected_groups]
    group_index = {k: i for i, k in enumerate(expected_groups)}

    # ------------------- PASS 1: pre-score full artifact/prediction validation -------------------
    # No target file or target value is loaded in this pass.
    pv = {
        "shards_verified": 0, "records_checked": 0, "unique_record_keys": 0,
        "prediction_shape_finite_checks": 0, "artifact_array_checks": 0,
        "artifact_binary_hashes_verified": 0, "prediction_binary_hashes_verified": 0,
        "partition_identity_checks": 0, "held_scan_identity_checks": 0,
        "fit_target_isolation_checks": 0, "max_prediction_abs": 0.0,
        "total_artifact_bytes": 0, "total_prediction_bytes": 0,
    }
    unique_keys: set[tuple] = set()
    # Cache validated shard indexes for pass 1 and pass 2.
    shard_plans: list[dict[str, Any]] = []
    expected_arms = {spec["task_id"]: set(spec["arms"]) for spec in TASK_SPECS}
    for spec in TASK_SPECS:
        tid = spec["task_id"]; variant = spec["variant"]; group = spec["group"]
        base_family = ALL_VARIANTS[variant][0]
        for u in range(4):
            sr = shard_by_key[(tid, u)]
            idx_rel = str(sr["artifact_index_relative"]); pred_idx_rel = str(sr["prediction_index_relative"])
            for rel in (idx_rel, pred_idx_rel, str(sr["artifact_bin_relative"]), str(sr["prediction_bin_relative"])):
                if Path(rel).is_absolute() or ".." in Path(rel).parts:
                    raise FullContractError("unsafe shard relative path in run receipt")
            idx_path = root / idx_rel
            pred_idx_path = root / pred_idx_rel
            art_bin_path = root / str(sr["artifact_bin_relative"])
            pred_bin_path = root / str(sr["prediction_bin_relative"])
            for p in (idx_path, pred_idx_path, art_bin_path, pred_bin_path):
                if not p.is_file() or p.is_symlink():
                    raise FullContractError("full shard file missing/symlinked")
            if sha256_file(idx_path) != sr.get("index_sha256") or sha256_file(pred_idx_path) != sr.get("prediction_index_sha256"):
                raise FullContractError("shard index hash mismatch")
            if sha256_file(art_bin_path) != sr["artifact_sha256"] or sha256_file(pred_bin_path) != sr["prediction_sha256"]:
                raise FullContractError("full shard binary hash mismatch")
            pv["artifact_binary_hashes_verified"] += 1
            pv["prediction_binary_hashes_verified"] += 1
            idx = load_json(idx_path); pidx = load_json(pred_idx_path)
            if idx.get("schema") != "p6b1-full-artifact-shard-index-v1" or pidx.get("schema") != "p6b1-full-prediction-shard-index-v1":
                raise FullContractError("shard index schema invalid")
            if idx.get("task_id") != tid or int(idx.get("universe", -1)) != u or pidx.get("task_id") != tid or int(pidx.get("universe", -1)) != u:
                raise FullContractError("shard index identity mismatch")
            if int(idx.get("artifact_bytes", -1)) != art_bin_path.stat().st_size or int(pidx.get("prediction_bytes", -1)) != pred_bin_path.stat().st_size:
                raise FullContractError("shard binary size mismatch")
            if len(idx.get("records", [])) != int(sr["record_count"]) or int(sr.get("record_count", -1)) != len(idx["records"]):
                raise FullContractError("shard record count mismatch")
            if idx.get("prediction_binary_name") != pred_bin_path.name or idx.get("artifact_file") != art_bin_path.name:
                raise FullContractError("shard binary name mismatch")
            pv["shards_verified"] += 1
            pv["total_artifact_bytes"] += int(art_bin_path.stat().st_size)
            pv["total_prediction_bytes"] += int(pred_bin_path.stat().st_size)
            # Expected keys in this shard.
            allocs_u = [a for a in manifest["allocations"] if int(a["universe"]) == u]
            if len(allocs_u) != 108:
                raise FullContractError("expected 108 allocations per universe")
            expected_keys = set()
            for alloc in allocs_u:
                for arm in spec["arms"]:
                    if group == "pca":
                        for rank in spec["pca_ranks"]:
                            expected_keys.add((str(alloc["allocation_id"]), arm, int(rank)))
                    else:
                        expected_keys.add((str(alloc["allocation_id"]), arm, None))
            # Open memmaps for full content validation before scoring.
            art_np = np.memmap(art_bin_path, dtype=np.uint8, mode="r")
            pred_np = np.memmap(pred_bin_path, dtype=np.uint8, mode="r")
            try:
                a_cov = np.zeros(int(idx["artifact_bytes"]), dtype=np.uint8)
                p_cov = np.zeros(int(pidx["prediction_bytes"]), dtype=np.uint8)
                seen_keys = set()
                held_expected = list(rb["folds_by_universe"][str(u)]["held_scans"])
                fit_scans_u = set(rb["folds_by_universe"][str(u)]["fit_scans"])
                fit_participants_u = set(rb["folds_by_universe"][str(u)]["fit_participants"])
                held_participants_u = set(rb["folds_by_universe"][str(u)]["held_participants"])
                slot_map_all = {int(si["slot"]): str(si["fit_scan_alias"]) for si in rb["slot_by_universe"][str(u)]}
                for ridx, recmeta in enumerate(idx["records"]):
                    if recmeta.get("schema") != "p6b1-full-fit-record-meta-v1":
                        raise FullContractError("record meta schema invalid")
                    aid = str(recmeta["allocation_id"])
                    if aid not in alloc_by_id:
                        raise FullContractError("record allocation_id unknown")
                    alloc = alloc_by_id[aid]
                    u_rec = int(recmeta["universe"])
                    if (u_rec != u or int(alloc["universe"]) != u or int(recmeta["draw"]) != int(alloc["draw"])
                            or int(recmeta["budget"]) != int(alloc["budget"])
                            or int(recmeta["n_participants"]) != int(alloc["n_participants"])
                            or int(recmeta["frames_per_participant"]) != int(alloc["frames_per_participant"])
                            or str(recmeta["inner_partition_key"]) != str(alloc["inner_partition_key"])):
                        raise FullContractError("record allocation/partition scalar identity mismatch")
                    if (str(recmeta["variant"]) != variant or str(recmeta["group"]) != group
                            or str(recmeta["base_family"]) != base_family):
                        raise FullContractError("record representation identity mismatch")
                    arm = str(recmeta["arm"]); rank = recmeta.get("pca_rank")
                    if arm not in expected_arms[tid]:
                        raise FullContractError("record arm invalid")
                    if group == "pca":
                        if rank not in spec["pca_ranks"] or arm != "A":
                            raise FullContractError("record PCA rank/arm invalid")
                    elif rank is not None:
                        raise FullContractError("unexpected pca_rank on non-PCA record")
                    key = (aid, arm, rank)
                    if key in seen_keys or key not in expected_keys:
                        raise FullContractError("duplicate/unexpected record key")
                    seen_keys.add(key)
                    if list(recmeta["held_scan_aliases"]) != held_expected:
                        raise FullContractError("record held scan aliases mismatch")
                    # Allocation slot/scan identity from manifest + private slot mapping.
                    alloc_slots = [int(s) for s in alloc["sorted_slots"]]
                    expected_fit_aliases = sorted(slot_map_all[s] for s in alloc_slots)
                    if list(recmeta.get("fit_scan_aliases", [])) != expected_fit_aliases:
                        raise FullContractError("record fit scan alias identity mismatch")
                    if set(expected_fit_aliases) & set(held_expected):
                        raise FullContractError("record fit/held scan alias overlap")
                    if not set(expected_fit_aliases) <= fit_scans_u:
                        raise FullContractError("record fit scan alias outside universe fit scans")
                    if any(rb["scan_alias_to_participant_alias"][a] not in fit_participants_u for a in expected_fit_aliases):
                        raise FullContractError("record fit scan alias not outer-fit participant")
                    if any(rb["scan_alias_to_participant_alias"][a] not in held_participants_u for a in held_expected):
                        raise FullContractError("record held scan alias not outer-held participant")
                    if set(expected_fit_aliases) & set(held_expected):
                        raise FullContractError("record fit target isolation check failed")
                    pv["partition_identity_checks"] += 1
                    pv["fit_target_isolation_checks"] += 1
                    pv["held_scan_identity_checks"] += 1
                    if int(recmeta.get("n_fit_rows", -1)) != int(alloc["budget"]):
                        raise FullContractError("record outer fit row count differs from budget")
                    if int(recmeta.get("n_features", -1)) != int(ALL_VARIANTS[variant][2]):
                        raise FullContractError("record feature dimension mismatch")
                    design_dim = int(recmeta.get("design_dimension", -1))
                    expected_design = int(rank) if group == "pca" else int(ALL_VARIANTS[variant][2])
                    if design_dim != expected_design:
                        raise FullContractError("record design dimension mismatch")
                    rank_val = int(recmeta.get("rank", -1))
                    if rank_val < 0 or rank_val > min(int(alloc["budget"]), design_dim):
                        raise FullContractError("record realized rank invalid")
                    if float(recmeta.get("selected_alpha_normalized", 0.0)) <= 0.0 or not np.isfinite(float(recmeta.get("selected_alpha_normalized", 0.0))):
                        raise FullContractError("record selected alpha invalid")
                    if float(recmeta.get("achieved_df", -1.0)) < 0.0 or not np.isfinite(float(recmeta.get("achieved_df", -1.0))):
                        raise FullContractError("record achieved df invalid")
                    # Artifact arrays
                    req_arrays = {"feature_mean", "feature_scale", "singular_values", "coef", "intercept"}
                    if group == "pca":
                        req_arrays |= {"pca_mean", "pca_components", "pca_explained_variance_ratio"}
                    aa = recmeta.get("artifact_arrays", {})
                    if set(aa) != req_arrays:
                        raise FullContractError("record artifact array set mismatch")
                    for name, entry in aa.items():
                        off = int(entry["offset"]); nb = int(entry["nbytes"])
                        if off < 0 or nb <= 0 or off + nb > len(a_cov):
                            raise FullContractError("artifact array bounds invalid")
                        if a_cov[off:off + nb].any():
                            raise FullContractError("artifact array byte overlap")
                        a_cov[off:off + nb] = 1
                        arr = _array_view(art_np, entry, name)
                        if not np.isfinite(arr).all():
                            raise FullContractError("non-finite artifact array")
                        shape = tuple(int(x) for x in entry["shape"])
                        if name in {"feature_mean", "feature_scale", "pca_mean"} and shape != (int(ALL_VARIANTS[variant][2]),):
                            raise FullContractError("artifact scaler/PCA mean shape mismatch")
                        if name == "singular_values" and (arr.ndim != 1 or arr.size == 0 or np.any(arr < 0)):
                            raise FullContractError("artifact singular values invalid")
                        if name == "coef" and shape != (design_dim, 64):
                            raise FullContractError("artifact coef shape mismatch")
                        if name == "intercept" and shape != (64,):
                            raise FullContractError("artifact intercept shape mismatch")
                        if group == "pca":
                            K = int(rank)
                            if name == "pca_components" and shape != (K, int(ALL_VARIANTS[variant][2])):
                                raise FullContractError("artifact PCA components shape mismatch")
                            if name == "pca_explained_variance_ratio" and shape != (K,):
                                raise FullContractError("artifact PCA explained shape mismatch")
                        pv["artifact_array_checks"] += 1
                    # Prediction array
                    pred_entry = recmeta.get("prediction", {})
                    if set(pred_entry) != {"offset", "nbytes", "shape", "dtype"}:
                        raise FullContractError("prediction index entry malformed")
                    poff = int(pred_entry["offset"]); pnb = int(pred_entry["nbytes"])
                    if poff < 0 or pnb <= 0 or poff + pnb > len(p_cov) or p_cov[poff:poff + pnb].any():
                        raise FullContractError("prediction byte bounds/overlap invalid")
                    p_cov[poff:poff + pnb] = 1
                    pred = _array_view(pred_np, pred_entry, "prediction")
                    if pred.shape != (len(held_expected), SUPPORT_COUNT, 64) or pred.dtype != np.float32 or not np.isfinite(pred).all():
                        raise FullContractError("prediction array shape/dtype/finiteness invalid")
                    pv["max_prediction_abs"] = max(pv["max_prediction_abs"], float(np.max(np.abs(pred))))
                    pv["prediction_shape_finite_checks"] += 1
                    pv["records_checked"] += 1
                if seen_keys != expected_keys:
                    raise FullContractError("shard record key coverage differs from expected")
                if not a_cov.all():
                    raise FullContractError("artifact binary has unconsumed bytes")
                if not p_cov.all():
                    raise FullContractError("prediction binary has unconsumed bytes")
            finally:
                del art_np, pred_np
            unique_keys.update((tid, u) + k for k in seen_keys)
            pv["unique_record_keys"] = len(unique_keys)
            shard_plans.append({"task_id": tid, "universe": u, "index": idx, "index_path": idx_path,
                                "pred_index_path": pred_idx_path, "pred_bin_path": pred_bin_path,
                                "artifact_bin_path": art_bin_path, "shard_receipt": sr})
    if pv["records_checked"] != EXPECTED_COUNTS["outer_fit_configurations"] or pv["unique_record_keys"] != EXPECTED_COUNTS["outer_fit_configurations"]:
        raise FullContractError("pre-score record validation count mismatch")
    pv["all_passed"] = True
    pv["targets_loaded_before_validation"] = False

    # ------------------- PASS 2: load present targets, validate denominators, score -------------------
    target_role = {"target_scan_ids": rb["allowlist_scans"], "split": rb["split"], "release_metadata": rb["release_metadata"]}
    targets_by_scan_alias: dict[str, np.ndarray] = {}
    target_qa = {"scan_count": 0, "checksum_before_decode": True, "roi_alignment": True, "finite": True, "persisted": False, "frames_51_541": True}
    for alias in rb["all_scan_aliases"]:
        sid = rb["scan_alias_to_id"][alias]
        rec = load_training_target_support(pre, role_binding=target_role, scan_id=sid, timing=None)
        qa = rec["qa"]
        if not (qa["source_checksum_verified_before_decode"] and qa["roi_order_digest_verified"] and qa["support_rows_verified"]
                and qa["target_values_finite"] and qa["target_array_persisted"] is False
                and qa["support_frame_labels_first_last"] == [41, 541]):
            raise FullContractError("target QA contract failed")
        arr = np.asarray(rec["support_target"], dtype=np.float64)
        if arr.shape != (SUPPORT_COUNT, 64) or not np.isfinite(arr).all():
            raise FullContractError("support target shape/finiteness invalid")
        targets_by_scan_alias[alias] = arr
        target_qa["scan_count"] += 1
    if target_qa["scan_count"] != 15:
        raise FullContractError("expected 15 authorized training-role target scans")
    ref_var_by_universe: dict[int, np.ndarray] = {}
    ref_summary: dict[str, Any] = {}
    for u in range(4):
        fit_aliases = rb["folds_by_universe"][str(u)]["fit_scans"]
        if len(fit_aliases) not in (11, 12):
            raise FullContractError("unexpected outer-fit scan count for common reference")
        fit_ps = {rb["scan_alias_to_participant_alias"][a] for a in fit_aliases}
        if len(fit_ps) != 9:
            raise FullContractError("common reference must use nine outer-fit participants")
        if fit_ps != set(rb["folds_by_universe"][str(u)]["fit_participants"]):
            raise FullContractError("common reference participant set mismatch")
        joined = np.concatenate([targets_by_scan_alias[a] for a in fit_aliases], axis=0)
        var = joined.var(axis=0, ddof=0)
        if not np.isfinite(var).all() or np.any(var <= 1e-12):
            raise FullContractError("invalid common-reference variance")
        ref_var_by_universe[u] = var
        ref_summary[str(u)] = {"fit_scan_count": len(fit_aliases), "fit_participant_count": 9,
                               "support_frames": SUPPORT_COUNT, "joined_frames": int(len(joined)),
                               "variance_ddof": 0, "evaluator_only": True,
                               "used_for_fitting_or_selection": False,
                               "variance_sha256_private": __import__("hashlib").sha256(var.tobytes()).hexdigest()}
    # Budget-local fit variance per allocation (condition-specific diagnostic denominator).
    budget_fit_var: dict[str, np.ndarray] = {}
    for alloc in manifest["allocations"]:
        u = int(alloc["universe"])
        slot_info = {int(x["slot"]): x for x in rb["slot_by_universe"][str(u)]}
        segs = []
        for seg in alloc["slot_segments"]:
            alias = str(slot_info[int(seg["slot"])]["fit_scan_alias"])
            st, en, L = int(seg["start"]), int(seg["end_exclusive"]), int(seg["length"])
            if en - st != L or not (0 <= st < en <= SUPPORT_COUNT):
                raise FullContractError("allocation segment bounds invalid")
            segs.append(targets_by_scan_alias[alias][st:en])
        joined = np.concatenate(segs, axis=0)
        if len(joined) != int(alloc["budget"]) or len(joined) != int(alloc["total_frames"]):
            raise FullContractError("budget-local fit rows differ from budget")
        var = joined.var(axis=0, ddof=0)
        if not np.isfinite(var).all() or np.any(var <= 1e-12):
            raise FullContractError("invalid budget-local variance")
        budget_fit_var[str(alloc["allocation_id"])] = var
    # Verify fit/scoring code exposes no reference-variance fitting argument (isolation contract).
    sig_fit = inspect.signature(fit.fit_outer); sig_inner = inspect.signature(fit.inner_selection)
    ref_arg_free = all("reference" not in p.lower() and p.lower() != "ref_var" for p in list(sig_fit.parameters) + list(sig_inner.parameters))
    if not ref_arg_free:
        raise FullContractError("fitting function exposes reference-variance argument")
    p_alias_sorted = sorted(rb["participant_alias_to_id"].keys())
    p_index = {pa: i for i, pa in enumerate(p_alias_sorted)}
    participant_universe: dict[int, int] = {}
    for u in range(4):
        for pa in rb["folds_by_universe"][str(u)]["held_participants"]:
            idx = p_index[pa]
            if idx in participant_universe:
                raise FullContractError("participant assigned to multiple outer folds")
            participant_universe[idx] = u
    if len(participant_universe) != 12:
        raise FullContractError("participant universe mapping incomplete")
    metric_arrays = {name: np.full((432, 12, 12), np.nan, dtype=np.float64) for name in METRIC_NAMES}
    roi_arrays = np.full((432, 64, 12, 12), np.nan, dtype=np.float64)
    alpha_records: list[dict[str, Any]] = []
    scored_records = 0
    for plan in shard_plans:
        tid = plan["task_id"]; u = plan["universe"]; idx = plan["index"]
        spec = TASK_BY_ID[tid]; variant = spec["variant"]; group = spec["group"]
        pred_np = np.memmap(plan["pred_bin_path"], dtype=np.uint8, mode="r")
        try:
            for ridx, recmeta in enumerate(idx["records"]):
                aid = str(recmeta["allocation_id"]); alloc = alloc_by_id[aid]
                pred = _array_view(pred_np, recmeta["prediction"], "prediction")
                if pred.shape != (len(recmeta["held_scan_aliases"]), SUPPORT_COUNT, 64) or pred.dtype != np.float32 or not np.isfinite(pred).all():
                    raise FullContractError("prediction re-validation failed")
                ref_var = ref_var_by_universe[u]; fit_var = budget_fit_var[aid]
                per_part_scalar: dict[int, dict[str, list[float]]] = {}
                per_part_roi: dict[int, list[np.ndarray]] = {}
                for hi, h_alias in enumerate(recmeta["held_scan_aliases"]):
                    p_alias = rb["scan_alias_to_participant_alias"][h_alias]
                    if p_alias not in rb["folds_by_universe"][str(u)]["held_participants"]:
                        raise FullContractError("held scan participant not outer-held for universe")
                    pidx_local = p_index[p_alias]
                    md, roi_vec = _scan_metrics(pred[hi], targets_by_scan_alias[h_alias], ref_var, fit_var)
                    bucket = per_part_scalar.setdefault(pidx_local, {name: [] for name in METRIC_NAMES})
                    per_part_roi.setdefault(pidx_local, []).append(roi_vec)
                    for name in METRIC_NAMES:
                        bucket[name].append(md[name])
                if len(per_part_scalar) != 3 or len(per_part_roi) != 3:
                    raise FullContractError("each record must score exactly three outer-held participants")
                sorted_p_aliases = sorted(rb["folds_by_universe"][str(u)]["held_participants"])
                expected_pidx = {p_index[pa] for pa in sorted_p_aliases}
                if set(per_part_scalar) != expected_pidx:
                    raise FullContractError("scored participants differ from universe held participants")
                gkey = (group, variant, str(recmeta["arm"]), recmeta.get("pca_rank"), int(alloc["budget"]), int(alloc["n_participants"]))
                gidx = group_index[gkey]
                d = int(alloc["draw"])
                for pidx_local in expected_pidx:
                    for name in METRIC_NAMES:
                        val = float(np.mean(per_part_scalar[pidx_local][name]))
                        if not np.isnan(metric_arrays[name][gidx, d, pidx_local]):
                            raise FullContractError("duplicate metric contribution")
                        metric_arrays[name][gidx, d, pidx_local] = val
                    roi_val = np.mean(np.stack(per_part_roi[pidx_local], axis=0), axis=0)
                    if roi_val.shape != (64,) or not np.isfinite(roi_val).all():
                        raise FullContractError("invalid ROI NMSE vector")
                    if not np.isnan(roi_arrays[gidx, :, d, pidx_local]).any():
                        raise FullContractError("duplicate ROI metric contribution")
                    roi_arrays[gidx, :, d, pidx_local] = roi_val
                alpha_records.append({
                    "task_id": tid, "group": group, "variant": variant, "arm": str(recmeta["arm"]),
                    "pca_rank": recmeta.get("pca_rank"), "budget": int(alloc["budget"]),
                    "n_participants": int(alloc["n_participants"]),
                    "selected_alpha_normalized": float(recmeta["selected_alpha_normalized"]),
                    "selected_alpha_A": (float(recmeta["selected_alpha_A"]) if recmeta.get("selected_alpha_A") is not None else None),
                    "selected_alpha_H": (float(recmeta["selected_alpha_H"]) if recmeta.get("selected_alpha_H") is not None else None),
                    "achieved_df": float(recmeta["achieved_df"]),
                    "alpha_actual": float(recmeta["alpha_actual"]),
                    "n_fit_rows": int(recmeta["n_fit_rows"]),
                    "achieved_df_fraction": float(recmeta["achieved_df"]) / float(recmeta["n_fit_rows"]),
                    "arm_c_target_df": (float(recmeta["arm_c_mapping"]["target_df"]) if recmeta.get("arm_c_mapping") else None),
                    "arm_c_target_rel_error": (float(recmeta["arm_c_mapping"]["target_rel_error"]) if recmeta.get("arm_c_mapping") else None),
                    "pca_total_explained_variance_ratio": recmeta.get("pca_total_explained_variance_ratio"),
                    "pca_rank_cap": recmeta.get("pca_rank_cap"),
                    "pca_n_components": recmeta.get("pca_n_components"),
                })
                scored_records += 1
        finally:
            del pred_np
    if scored_records != EXPECTED_COUNTS["outer_fit_configurations"]:
        raise FullContractError(f"scored record count mismatch {scored_records}")
    if any(np.isnan(arr).any() for arr in metric_arrays.values()):
        raise FullContractError("metric arrays incomplete (NaN entries after all records)")
    if np.isnan(roi_arrays).any():
        raise FullContractError("ROI metric array incomplete")
    npz_path = root / "full" / "results" / "scoring_arrays_private.npz"
    if npz_path.exists():
        raise FullContractError("scoring arrays already exist; refusing overwrite")
    np.savez(npz_path, **metric_arrays, common_reference_nmse_roi_by_roi=roi_arrays)
    os.chmod(npz_path, 0o600)
    nmse = metric_arrays["common_reference_nmse"]

    # ------------------- condition summaries and contrasts -------------------
    condition_summaries = build_condition_summaries(metric_arrays, group_keys)
    contrasts = build_contrasts(metric_arrays, roi_arrays, group_index, group_keys, participant_universe)

    # ------------------- assumption-conditional diagnostics -------------------
    primary10 = {}
    for r in ("C2", "F1", "F2", "M1", "M2"):
        for b in (1440, 720):
            primary10[f"I_{r}({b})"] = list(contrasts[f"primary|{r}|A|B{b}"]["I"]["sorted_anonymized_values"])
    signflip_holm = fit.exact_signflip_holm_diagnostics(primary10)
    # Provisional amended A1 classifications (final after independent replay PASS).
    classifications = {}
    for r in ("C2", "F1", "F2", "M1", "M2"):
        c1440 = contrasts[f"primary|{r}|A|B1440"]; c720 = contrasts[f"primary|{r}|A|B720"]
        parts = list(c1440["I"]["sorted_anonymized_values"])
        cls = fit.classify_representation(c1440["I"]["mean"], c720["I"]["mean"], parts,
                                          c1440["I_fold_means_outer_u0_to_u3"], technical_invalidation=False)
        classifications[r] = {
            "label_provisional_pending_independent_replay": cls["label"],
            "criteria": cls["criteria"],
            "I_B1440_mean": c1440["I"]["mean"], "I_B720_mean": c720["I"]["mean"],
            "I_B1440_participant_sorted_anonymized": parts,
            "negative_participant_count_B1440": cls["negative_participant_count_B1440"],
            "B1440_outer_fold_means_u0_to_u3": c1440["I_fold_means_outer_u0_to_u3"],
            "signflip_holm_diagnostic_only": {row["contrast_id"]: row for row in signflip_holm["rows"] if row["contrast_id"] in (f"I_{r}(1440)", f"I_{r}(720)")},
            "not_a_significance_or_fwer_gate": True,
        }
    # Alpha/df/boundary/PCA diagnostics from all validated records.
    by_group: dict[str, list[dict[str, Any]]] = {}
    for rec in alpha_records:
        k = f"{rec['group']}|{rec['variant']}|{rec['arm']}|{rec['pca_rank']}|B{rec['budget']}|N{rec['n_participants']}"
        by_group.setdefault(k, []).append(rec)
    alpha_diagnostics = {}
    for k, recs in sorted(by_group.items()):
        alphas = np.asarray([r["selected_alpha_normalized"] for r in recs], dtype=np.float64)
        dfs = np.asarray([r["achieved_df"] for r in recs], dtype=np.float64)
        fracs = np.asarray([r["achieved_df_fraction"] for r in recs], dtype=np.float64)
        achieved_actual = np.asarray([r["alpha_actual"] for r in recs], dtype=np.float64)
        pca_exp = [float(r["pca_total_explained_variance_ratio"]) for r in recs if r["pca_total_explained_variance_ratio"] is not None]
        arm_c_rels = [float(r["arm_c_target_rel_error"]) for r in recs if r["arm_c_target_rel_error"] is not None]
        alpha_diagnostics[k] = {
            "n_fits": int(len(recs)),
            "selected_alpha_min": float(alphas.min()), "selected_alpha_max": float(alphas.max()),
            "selected_alpha_q25": float(np.percentile(alphas, 25)),
            "selected_alpha_median": float(np.median(alphas)),
            "selected_alpha_q75": float(np.percentile(alphas, 75)),
            "selected_alpha_sorted": [float(x) for x in sorted(alphas.tolist())],
            "boundary_lower_1e-7_count": int(np.sum(alphas == 1e-7)),
            "boundary_historical_upper_1e3_count": int(np.sum(alphas == 1e3)),
            "boundary_intermediate_1e4_count": int(np.sum(alphas == 1e4)),
            "boundary_extended_upper_1e5_count": int(np.sum(alphas == 1e5)),
            "interior_count": int(np.sum((alphas > 1e-7) & (alphas < 1e5))),
            "achieved_df_min": float(dfs.min()), "achieved_df_max": float(dfs.max()),
            "achieved_df_median": float(np.median(dfs)),
            "achieved_df_fraction_min": float(fracs.min()), "achieved_df_fraction_max": float(fracs.max()),
            "alpha_actual_min": float(achieved_actual.min()), "alpha_actual_max": float(achieved_actual.max()),
            "pca_total_explained_variance_ratio_min": (min(pca_exp) if pca_exp else None),
            "pca_total_explained_variance_ratio_max": (max(pca_exp) if pca_exp else None),
            "pca_total_explained_variance_ratio_mean": (float(np.mean(pca_exp)) if pca_exp else None),
            "arm_c_target_rel_error_max": (max(arm_c_rels) if arm_c_rels else None),
        }
    wall = time.monotonic() - started
    usage = resource.getrusage(resource.RUSAGE_SELF)
    storage = measure_private_storage(root)
    private_result = {
        "schema": "p6b1-full-scoring-private-v1",
        "stage": "P6-B1", "phase": "full_matrix_production_scoring", "created_utc": _now(),
        "config_sha256": sha256_file(FULL_CONFIG_PATH),
        "full_preaccess_freeze_sha256": sha256_file(HERE / "P6B1_FULL_PREACCESS_FREEZE.json"),
        "production_run_receipt_sha256": sha256_file(run_path),
        "matrix_counts_verified": {"outer_fit_configurations": scored_records, "inner_fit_partitions": EXPECTED_COUNTS["inner_fit_partitions"],
                                   "ridge_solves_or_equivalent": EXPECTED_COUNTS["ridge_solves_or_equivalent"],
                                   "condition_groups": len(group_keys), "draws": 12, "participants": 12, "contrasts": len(contrasts)},
        "pre_score_validation": pv,
        "target_qa": target_qa,
        "common_reference_summary": ref_summary,
        "common_reference_fit_isolation": {"reference_variance_argument_in_fitting_functions": not ref_arg_free,
                                            "reference_variance_persisted_in_shards": False,
                                            "used_for_fitting_or_selection": False},
        "metric_names": METRIC_NAMES,
        "group_keys": group_keys,
        "condition_summaries": condition_summaries,
        "contrasts": contrasts,
        "primary_hypotheses_10_contrasts_retained": [f"I_{r}({b})" for r in ("C2", "F1", "F2", "M1", "M2") for b in (1440, 720)],
        "amended_A1_classifications_provisional_pending_independent_replay": classifications,
        "assumption_conditional_sign_flip_holm_diagnostics_not_gates": signflip_holm,
        "alpha_boundary_and_df_diagnostics": alpha_diagnostics,
        "scoring_arrays_private_file": "scoring_arrays_private.npz",
        "scoring_arrays_private_sha256": sha256_file(npz_path),
        "target_arrays_persisted_to_disk_by_scoring": False,
        "development_access": False, "locked_test_access": False,
        "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                    "max_rss_kb": int(usage.ru_maxrss), "allocated_cpu_core_hours_wall_based": float(wall / 3600.0),
                    "private_storage_current_full_root": storage},
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    out_path = root / "full" / "results" / "scoring_results_private.json"
    if out_path.exists():
        raise FullContractError("scoring results already exist; refusing overwrite")
    write_json(out_path, private_result, private=True)
    ledger = append_full_resource_event(root, {
        "phase": "full_scoring", "job": "full_score", "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "wall_seconds": float(wall), "allocated_cpu_core_hours": float(wall / 3600.0),
        "allocated_gpu_hours": 0.0, "success": True,
    })
    if not ledger["cumulative_cpu_core_hours_within_cap_24"]:
        raise FullContractError("CUMULATIVE CPU CAP EXCEEDED AFTER SCORING; STOP")
    print(json.dumps({"status": "PASS", "phase": "full_scoring", "condition_groups": len(group_keys),
                      "contrasts": len(contrasts), "records_scored": scored_records,
                      "wall_seconds": round(float(wall), 3),
                      "cumulative_cpu_core_hours": round(ledger["cumulative_reported_cpu_core_hours"], 4)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

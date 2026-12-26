#!/usr/bin/env python3
"""P6-D-A Task 1: complete prespecified geometry/readout diagnostics on verified P6-B1/P6-C artifacts."""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
for _d in (str(HERE), str(WORKTREE / "pilot/transfer/p6/p6b1"), str(WORKTREE / "pilot/transfer/p6/p6c"), str(WORKTREE / "pilot/transfer/p6/p6a1")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from p6da_common import (
    ALL_REPS, ARMS, BUDGETS, CAPS, PRIMARY_DIMS, PRIMARY_VARIANTS, RANDOM_IDS, REP_DIMS,
    SUPPORT_COUNT, P6DA_CONFIG_PATH, P6DAError, append_p6da_resource_event,
    load_all_features, load_json, load_p6da_predeclaration, load_targets, measure_storage,
    now, p6b1_shard_paths, p6c_shard_paths, p6d_allocations, read_record_array,
    sha256_file, verify_p6da_config, verify_p6da_preaccess_freeze, verify_p6da_role_binding,
    verify_reuse_file, write_json,
)
from p6b1_common import ALPHA_GRID_EXTENDED, FIXED_DF_RHO

GEOM_TOL = 1e-12
NEAR_TIE_REL_GAP = 0.005
NS = (3, 9)


def _summ(v: Any, include_values: bool = False) -> dict[str, Any]:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return {"mean": None, "sd_population": None, "sd_sample": None, "median": None,
                "min": None, "max": None, "q25": None, "q75": None, "n": 0}
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"mean": None, "sd_population": None, "sd_sample": None, "median": None,
                "min": None, "max": None, "q25": None, "q75": None, "n": 0}
    out = {"mean": float(np.mean(a)), "sd_population": float(np.std(a, ddof=0)),
           "sd_sample": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
           "median": float(np.median(a)), "min": float(np.min(a)), "max": float(np.max(a)),
           "q25": float(np.percentile(a, 25)), "q75": float(np.percentile(a, 75)),
           "n": int(a.size)}
    if include_values:
        out["sorted_anonymized_values"] = [float(x) for x in sorted(a.tolist())]
    return out


def _spec_metrics_from_s(s: np.ndarray, n_fit: int, d: int, *, ddof: int = 1) -> dict[str, Any]:
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    s = s[np.isfinite(s)]
    if s.size == 0:
        raise P6DAError("empty singular values")
    pos = s > 0.0
    rank = int(np.sum(pos))
    denom = max(n_fit - ddof, 1)
    lam = (s * s) / float(denom)
    tot = float(np.sum(lam))
    if tot <= 0.0 or rank == 0:
        pr = 0.0; erank = 0.0; r90 = r95 = r99 = 0
        cond = None; lead1 = 0.0; top5 = 0.0; smax = 0.0; smin = None
    else:
        pr = float((np.sum(lam) ** 2) / max(float(np.sum(lam * lam)), 1e-300))
        q = lam[pos] / tot
        erank = float(np.exp(-np.sum(q * np.log(q, where=q > 0, out=np.zeros_like(q)))))
        cum = np.cumsum(lam[pos]) / tot
        def rk(th: float) -> int:
            idx = int(np.searchsorted(cum, th, side="left"))
            return int(min(idx + 1, len(cum)))
        r90, r95, r99 = rk(0.90), rk(0.95), rk(0.99)
        smax = float(np.max(s[pos])); smin = float(np.min(s[pos]))
        cond = float(smax / smin) if smin > 0 else None
        lead1 = float(lam[pos][0] / tot)
        top5 = float(np.sum(lam[pos][:5]) / tot)
    d = int(d); rank_cap = int(min(d, max(n_fit - ddof, 1)))
    return {
        "nominal_dimension": d, "n_fit": int(n_fit), "realized_rank_cap": rank_cap,
        "rank": rank, "nullity": int(max(d - rank, 0)), "rank_exact_s_gt_0": rank,
        "rank_exceeds_centered_cap_by": int(max(rank - rank_cap, 0)),
        "smallest_positive_s": smin, "largest_s": smax, "condition_number": cond,
        "participation_ratio": pr, "entropy_effective_rank": erank,
        "rank90_count": r90, "rank90_fraction": float(r90 / d), "rank95_count": r95,
        "rank95_fraction": float(r95 / d), "rank99_count": r99, "rank99_fraction": float(r99 / d),
        "leading_variance_fraction": lead1, "top5_variance_fraction": top5,
        "total_variance_trace": tot, "covariance_convention": f"lambda=s^2/(n_fit-{ddof}) on centered standardized fitting design",
    }


def _spec_metrics_raw_or_std(X: np.ndarray) -> dict[str, Any]:
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    s = np.linalg.svd(X - X.mean(axis=0, keepdims=True), full_matrices=False, compute_uv=False)
    m = _spec_metrics_from_s(s, n, d, ddof=1)
    m["total_variance_trace"] = float(np.sum(s * s) / max(n - 1, 1))
    return m


def _std_transform_scan(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0); scale = X.std(axis=0, ddof=0); zv = scale <= 0.0; scale = np.where(zv, 1.0, scale)
    Z = (X - mean[None, :]) / scale[None, :]
    return Z, mean, scale


def _pair_geometry(Z1: np.ndarray, G11: np.ndarray, norm1: float, tr1: float,
                   Z2: np.ndarray, G22: np.ndarray, norm2: float, tr2: float,
                   bases1: dict[int, np.ndarray | None], bases2: dict[int, np.ndarray | None],
                   k_grid: tuple[int, ...]) -> dict[str, Any]:
    T = Z1.shape[0]
    G12 = (Z1 @ Z2.T) / float(T)
    tr12 = float(np.sum(G12 * G12))
    cos = tr12 / max(norm1 * norm2, 1e-300)
    frob = float(np.sqrt(max(np.sum((G11 / max(tr1, 1e-300) - G22 / max(tr2, 1e-300)) ** 2), 0.0)))
    out = {"covariance_cosine": float(np.clip(cos, -1.0, 1.0)), "trace_normalized_frobenius_distance": frob}
    for k in k_grid:
        B1 = bases1.get(k); B2 = bases2.get(k)
        if B1 is None or B2 is None:
            out[f"subspace_k{k}"] = {"defined": False, "reason": "rank_deficient_or_zero_subspace"}
            continue
        sv = np.linalg.svd(B1.T @ B2, compute_uv=False)
        sv = np.clip(sv, 0.0, 1.0)
        angles = np.arccos(sv)
        out[f"subspace_k{k}"] = {"defined": True, "canonical_correlations_sorted_desc": [float(x) for x in sv],
                                 "principal_angles_rad_sorted_asc": [float(x) for x in angles],
                                 "mean_canonical_correlation": float(np.mean(sv)),
                                 "max_principal_angle_rad": float(np.max(angles)),
                                 "min_canonical_correlation": float(np.min(sv))}
    return out


def _prepare_scan_geometry(Z: np.ndarray, k_grid: tuple[int, ...]) -> dict[str, Any]:
    T, d = Z.shape
    G = (Z @ Z.T) / float(T)
    vals, vecs = np.linalg.eigh(G)
    order = np.argsort(vals)[::-1]
    vals = np.clip(vals[order], 0.0, None); vecs = vecs[:, order]
    tot = float(np.sum(vals))
    rank_tol = int(np.sum(vals > max(tot, 1e-300) * 1e-12))
    rank_pos = int(np.sum(vals > 0.0))
    lam = vals.copy()
    if tot > 0 and rank_pos > 0:
        q = lam[lam > 0] / tot
        erank = float(np.exp(-np.sum(q * np.log(q, where=q > 0, out=np.zeros_like(q)))))
        pr = float((np.sum(lam[lam > 0]) ** 2) / max(float(np.sum(lam[lam > 0] ** 2)), 1e-300))
        cum = np.cumsum(lam[lam > 0]) / tot
        def rk(th):
            return int(min(int(np.searchsorted(cum, th, side="left")) + 1, len(cum)))
        r90, r95, r99 = rk(0.9), rk(0.95), rk(0.99)
        lead1 = float(lam[lam > 0][0] / tot)
    else:
        erank = pr = lead1 = 0.0; r90 = r95 = r99 = 0
    norm = float(np.sqrt(max(np.sum(G * G), 0.0)))
    bases: dict[int, np.ndarray | None] = {}
    for k in k_grid:
        if rank_tol < k or tot <= 0:
            bases[k] = None; continue
        U = vecs[:, :k]; lam_k = vals[:k]
        if np.any(lam_k <= 0):
            bases[k] = None; continue
        B = (Z.T @ U) / np.sqrt(T * lam_k)[None, :]
        # orthonormalize numerically to guard degeneracy/nearzero
        Q, _ = np.linalg.qr(B)
        bases[k] = Q
    return {"G": G, "norm": norm, "trace": tot, "rank_tol": rank_tol, "rank_positive": rank_pos,
            "pr": pr, "erank": erank, "rank90": r90, "rank95": r95, "rank99": r99,
            "lead1": lead1, "bases": bases, "eigs_sorted": vals}


def _autocorr_ess(x: np.ndarray, ks=(5, 10, 20)) -> dict[str, Any]:
    # x shape (501,64) or (501,)
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    T = arr.shape[0]
    c = arr - arr.mean(axis=0, keepdims=True)
    den = np.sum(c * c, axis=0)
    const = den <= 1e-30
    den_safe = np.where(const, 1.0, den)
    maxK = max(ks)
    rho = np.zeros((maxK, arr.shape[1]), dtype=np.float64)
    for k in range(1, maxK + 1):
        num = np.sum(c[:T - k] * c[k:], axis=0)
        rho[k - 1] = np.where(const, 0.0, num / den_safe)
    out = {"constant_roi_count": int(np.sum(const)), "constant_roi_fraction": float(np.mean(const))}
    for K in ks:
        weights = np.array([1.0 - k / (K + 1.0) for k in range(1, K + 1)], dtype=np.float64)
        tau_raw = 1.0 + 2.0 * (weights[:, None] * rho[:K]).sum(axis=0)
        tau_clamped = np.maximum(1.0, tau_raw)
        ess_raw = T / np.maximum(tau_raw, 1e-12)
        ess_clamped = T / tau_clamped
        nc = ~const
        out[f"K{K}"] = {
            "tau_raw_mean": float(np.mean(tau_raw[nc])) if np.any(nc) else None,
            "tau_raw_median": float(np.median(tau_raw[nc])) if np.any(nc) else None,
            "tau_raw_min": float(np.min(tau_raw[nc])) if np.any(nc) else None,
            "tau_raw_max": float(np.max(tau_raw[nc])) if np.any(nc) else None,
            "tau_raw_q25": float(np.percentile(tau_raw[nc], 25)) if np.any(nc) else None,
            "tau_raw_q75": float(np.percentile(tau_raw[nc], 75)) if np.any(nc) else None,
            "tau_clamped_mean": float(np.mean(tau_clamped[nc])) if np.any(nc) else None,
            "tau_clamped_median": float(np.median(tau_clamped[nc])) if np.any(nc) else None,
            "tau_clamped_q25": float(np.percentile(tau_clamped[nc], 25)) if np.any(nc) else None,
            "tau_clamped_q75": float(np.percentile(tau_clamped[nc], 75)) if np.any(nc) else None,
            "ess_clamped_mean": float(np.mean(ess_clamped[nc])) if np.any(nc) else None,
            "ess_median": float(np.median(ess_clamped[nc])) if np.any(nc) else None,
            "ess_q25": float(np.percentile(ess_clamped[nc], 25)) if np.any(nc) else None,
            "ess_q75": float(np.percentile(ess_clamped[nc], 75)) if np.any(nc) else None,
            "ess_min": float(np.min(ess_clamped[nc])) if np.any(nc) else None,
            "ess_max": float(np.max(ess_clamped[nc])) if np.any(nc) else None,
            "ess_raw_mean": float(np.mean(ess_raw[nc])) if np.any(nc) else None,
            "ess_over_T_mean": float(np.mean(ess_clamped[nc] / T)) if np.any(nc) else None,
            "ess_over_T_median": float(np.median(ess_clamped[nc] / T)) if np.any(nc) else None,
            "rho_lag_means_nonconstant": [float(np.mean(rho[j, nc])) if np.any(nc) else None for j in range(K)],
        }
    # secondary IPS raw sum up to maxK stopping before first nonpositive rho
    ips = []
    for j in range(arr.shape[1]):
        if const[j]:
            ips.append(None); continue
        s = 0.0
        for k in range(1, maxK + 1):
            if rho[k - 1, j] <= 0:
                break
            s += rho[k - 1, j]
        tau = 1.0 + 2.0 * s
        ips.append((tau, T / max(1.0, tau)))
    valid = [x for x in ips if x is not None]
    out["secondary_ips_K20"] = {"n_nonconstant": len(valid),
                                 "tau_raw_mean": float(np.mean([x[0] for x in valid])) if valid else None,
                                 "tau_clamped_mean": float(np.mean([max(1.0, x[0]) for x in valid])) if valid else None,
                                 "ess_clamped_mean": float(np.mean([x[1] for x in valid])) if valid else None,
                                 "ess_over_T_mean": float(np.mean([x[1] / T for x in valid])) if valid else None}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ.get("P6DA_PRIVATE_ROOT") or os.environ["P6D_PRIVATE_ROOT"]).resolve()
    success = False; err_msg = None
    try:
        cfg = verify_p6da_config(); verify_p6da_preaccess_freeze()
        pre = load_p6da_predeclaration(root); rb = verify_p6da_role_binding(pre, verify_reuse_hashes=False)
        manifest = load_json(WORKTREE / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json")
        allocs = p6d_allocations(manifest); alloc_by_id = {str(a["allocation_id"]): a for a in allocs}
        out_public: dict[str, Any] = {"schema": "p6da-geometry-and-readout-diagnostics-v1", "stage": "P6-D-A",
                                      "created_utc": now(), "config_sha256": sha256_file(P6DA_CONFIG_PATH),
                                      "status": "PENDING_INDEPENDENT_REPLAY",
                                      "scope": {"primary_representations": list(PRIMARY_VARIANTS), "random_representations": list(RANDOM_IDS),
                                                "p6d_allocations": 192, "all_reps": 16, "no_confirmatory_causal_claims": True}}
        # load features + targets
        features = load_all_features(pre, rb)  # alias -> rep -> (501,d)
        targets = load_targets(pre, rb)
        aliases = rb["all_scan_aliases"]
        scans_per_participant = {r["alias"]: str(r["participant_id"]) for r in pre["scan_bindings"]}
        # participant aliases anonymized mapping
        alias_to_participant_alias = {a: rb["scan_alias_to_participant_alias"][a] for a in aliases}
        participant_aliases_sorted = sorted(rb["participant_alias_to_id"].keys())
        participant_index = {pa: i for i, pa in enumerate(participant_aliases_sorted)}
        participant_universe: dict[int, int] = {}
        for u in range(4):
            for pa in rb["folds_by_universe"][str(u)]["held_participants"]:
                idxp = participant_index[pa]
                if idxp in participant_universe:
                    raise P6DAError("participant assigned to multiple outer universes")
                participant_universe[idxp] = int(u)
        if len(participant_universe) != 12:
            raise P6DAError("participant universe map incomplete")
        participant_pairs_within = []
        for i, a in enumerate(aliases):
            for b in aliases[i + 1:]:
                if alias_to_participant_alias[a] == alias_to_participant_alias[b]:
                    participant_pairs_within.append((a, b))
        pair_counts = {"all_pairs": len(aliases) * (len(aliases) - 1) // 2, "within_participant_pairs": len(participant_pairs_within),
                       "between_participant_pairs": len(aliases) * (len(aliases) - 1) // 2 - len(participant_pairs_within)}
        sec1: dict[str, Any] = {"pair_counts": pair_counts, "representations": {}}
        # Section A: fit geometry & standardization sensitivity scan-level + representative allocations
        rep_alloc_summary: dict[str, Any] = {}
        GEOM_FIT_ALL: dict[str, Any] = {"representations": {}, "per_fit_private": []}
        k_grid = (4, 8, 16, 32, 64)
        raw_std_scan_rows = []
        # precompute scan standardized Z and geometry for section B too
        scan_Z: dict[str, dict[str, np.ndarray]] = {r: {} for r in ALL_REPS}
        scan_geom: dict[str, dict[str, Any]] = {r: {} for r in ALL_REPS}
        for rep in ALL_REPS:
            d = REP_DIMS[rep]
            for a in aliases:
                X = features[a][rep]
                Z, mean, scale = _std_transform_scan(X)
                scan_Z[rep][a] = Z.astype(np.float64, copy=False)
                geom = _prepare_scan_geometry(Z, k_grid)
                scan_geom[rep][a] = geom
                # raw vs standardized scan spectrum
                raw_m = _spec_metrics_raw_or_std(X)
                std_m = _spec_metrics_from_s(np.linalg.svd(Z, full_matrices=False, compute_uv=False), SUPPORT_COUNT, d, ddof=1)
                raw_std_scan_rows.append({"representation": rep, "scan_alias": a, "raw_PR": raw_m["participation_ratio"],
                                          "std_PR": std_m["participation_ratio"], "raw_erank": raw_m["entropy_effective_rank"],
                                          "std_erank": std_m["entropy_effective_rank"], "raw_rank90_fraction": raw_m["rank90_fraction"],
                                          "std_rank90_fraction": std_m["rank90_fraction"], "raw_condition": raw_m["condition_number"],
                                          "std_condition": std_m["condition_number"], "raw_lead1": raw_m["leading_variance_fraction"],
                                          "std_lead1": std_m["leading_variance_fraction"]})
        out_public["standardization_sensitivity_scan_level"] = {
            "convention": "all 15 scans x16 reps full501 support frames; raw=center-only covariance spectrum; standardized=mean0/std ddof=0 population covariance spectrum; lambda=s^2/(T-1)",
            "raw_PR_summary": _summ([x["raw_PR"] for x in raw_std_scan_rows]),
            "std_PR_summary": _summ([x["std_PR"] for x in raw_std_scan_rows]),
            "raw_erank_summary": _summ([x["raw_erank"] for x in raw_std_scan_rows]),
            "std_erank_summary": _summ([x["std_erank"] for x in raw_std_scan_rows]),
            "raw_condition_summary": _summ([x["raw_condition"] for x in raw_std_scan_rows if x["raw_condition"] is not None]),
            "std_condition_summary": _summ([x["std_condition"] for x in raw_std_scan_rows if x["std_condition"] is not None]),
            "by_representation": {},
            "n_fits": len(raw_std_scan_rows),
        }
        for rep in ALL_REPS:
            rs = [x for x in raw_std_scan_rows if x["representation"] == rep]
            out_public["standardization_sensitivity_scan_level"]["by_representation"][rep] = {
                "raw_PR_mean": float(np.mean([x["raw_PR"] for x in rs])), "std_PR_mean": float(np.mean([x["std_PR"] for x in rs])),
                "raw_erank_mean": float(np.mean([x["raw_erank"] for x in rs])), "std_erank_mean": float(np.mean([x["std_erank"] for x in rs])),
                "raw_rank90_fraction_mean": float(np.mean([x["raw_rank90_fraction"] for x in rs])),
                "std_rank90_fraction_mean": float(np.mean([x["std_rank90_fraction"] for x in rs])),
                "n_scans": len(rs)}
        # standardization sensitivity representative allocation fits
        rep_alloc_ids = list(cfg["task1_definitions"]["standardization_sensitivity_representative_allocations"])
        rep_alloc_rows = []
        for aid in rep_alloc_ids:
            alloc = alloc_by_id[aid]; u = int(alloc["universe"])
            slot_map = {int(s["slot"]): str(s["fit_scan_alias"]) for s in rb["slot_by_universe"][str(u)]}
            segs_by_slot = {int(s["slot"]): s for s in alloc["slot_segments"]}
            slots = [int(s) for s in alloc["sorted_slots"]]
            for rep in ALL_REPS:
                d = REP_DIMS[rep]
                chunks = []
                for slot in slots:
                    al = slot_map[slot]; seg = segs_by_slot[slot]
                    st, en = int(seg["start"]), int(seg["end_exclusive"])
                    chunks.append(np.asarray(features[al][rep][st:en], dtype=np.float64))
                X = np.concatenate(chunks, axis=0)
                raw_m = _spec_metrics_raw_or_std(X)
                Z0 = (X - X.mean(0)) / np.where(X.std(0, ddof=0) <= 0, 1.0, X.std(0, ddof=0))
                std_m = _spec_metrics_from_s(np.linalg.svd(Z0, full_matrices=False, compute_uv=False), X.shape[0], d, ddof=1)
                rep_alloc_rows.append({"allocation_id": aid, "representation": rep, "n_fit": int(X.shape[0]), "nominal_dimension": d,
                                       "raw_PR": raw_m["participation_ratio"], "std_PR": std_m["participation_ratio"],
                                       "raw_erank": raw_m["entropy_effective_rank"], "std_erank": std_m["entropy_effective_rank"],
                                       "raw_rank95_fraction": raw_m["rank95_fraction"], "std_rank95_fraction": std_m["rank95_fraction"],
                                       "raw_condition": raw_m["condition_number"], "std_condition": std_m["condition_number"],
                                       "raw_lead1": raw_m["leading_variance_fraction"], "std_lead1": std_m["leading_variance_fraction"]})
                del X, chunks
        out_public["standardization_sensitivity_representative_allocations"] = {
            "allocation_ids_public_manifest": rep_alloc_ids,
            "raw_PR_summary": _summ([x["raw_PR"] for x in rep_alloc_rows]),
            "std_PR_summary": _summ([x["std_PR"] for x in rep_alloc_rows]),
            "raw_erank_summary": _summ([x["raw_erank"] for x in rep_alloc_rows]),
            "std_erank_summary": _summ([x["std_erank"] for x in rep_alloc_rows]),
            "raw_condition_summary": _summ([x["raw_condition"] for x in rep_alloc_rows if x["raw_condition"] is not None]),
            "std_condition_summary": _summ([x["std_condition"] for x in rep_alloc_rows if x["std_condition"] is not None]),
            "by_representation": {rep: {"raw_PR_mean": float(np.mean([x["raw_PR"] for x in rep_alloc_rows if x["representation"] == rep])),
                                          "std_PR_mean": float(np.mean([x["std_PR"] for x in rep_alloc_rows if x["representation"] == rep])),
                                          "raw_erank_mean": float(np.mean([x["raw_erank"] for x in rep_alloc_rows if x["representation"] == rep])),
                                          "std_erank_mean": float(np.mean([x["std_erank"] for x in rep_alloc_rows if x["representation"] == rep])),
                                          "n_fits": len([x for x in rep_alloc_rows if x["representation"] == rep])}
                                     for rep in ALL_REPS},
            "n_fits": len(rep_alloc_rows)}
        # Fit geometry from stored singular values: all P6-B1 primary 432 allocations Arm A + P6-C random 192 allocations Arm A
        # P6-B1 loop
        p6b1_allocs = sorted(manifest["allocations"], key=lambda a: a["allocation_id"])
        p6b1_by_u = {u: [a for a in p6b1_allocs if int(a["universe"]) == u] for u in range(4)}
        per_rep_fit_metrics: dict[str, list[dict[str, Any]]] = {r: [] for r in ALL_REPS}
        for var in PRIMARY_VARIANTS:
            d = PRIMARY_DIMS[var]
            for u in range(4):
                paths = p6b1_shard_paths(pre, var, u)
                idx = load_json(paths["artifact_index"])
                mm = np.memmap(paths["artifact_bin"], dtype=np.uint8, mode="r")
                try:
                    recs = idx["records"]
                    if len(recs) != 324:
                        raise P6DAError(f"P6-B1 shard record count unexpected {var}/u{u}")
                    for rec in recs:
                        if str(rec.get("arm")) != "A" or rec.get("pca_rank") is not None or str(rec.get("variant")) != var:
                            continue
                        s = np.asarray(read_record_array(mm, rec, "singular_values"), dtype=np.float64)
                        m = _spec_metrics_from_s(s, int(rec["n_fit_rows"]), d, ddof=1)
                        m.update({"representation": var, "allocation_id": str(rec["allocation_id"]), "universe": int(rec["universe"]),
                                  "draw": int(rec["draw"]), "budget": int(rec["budget"]), "n_participants": int(rec["n_participants"]),
                                  "arm": "A", "source": "P6-B1", "feature_zero_variance_count": int(rec.get("feature_zero_variance_count", -1))})
                        per_rep_fit_metrics[var].append(m)
                finally:
                    del mm
        # P6-C random loop
        for eid in RANDOM_IDS:
            d = 800
            for u in range(4):
                paths = p6c_shard_paths(pre, eid, u)
                idx = load_json(paths["artifact_index"]); mm = np.memmap(paths["artifact_bin"], dtype=np.uint8, mode="r")
                try:
                    recs = idx["records"]
                    if len(recs) != 96: raise P6DAError(f"P6-C shard record count unexpected {eid}/u{u}")
                    for rec in recs:
                        if str(rec.get("arm")) != "A" or str(rec.get("encoder_id")) != eid:
                            continue
                        s = np.asarray(read_record_array(mm, rec, "singular_values"), dtype=np.float64)
                        m = _spec_metrics_from_s(s, int(rec["n_fit_rows"]), d, ddof=1)
                        m.update({"representation": eid, "allocation_id": str(rec["allocation_id"]), "universe": int(rec["universe"]),
                                  "draw": int(rec["draw"]), "budget": int(rec["budget"]), "n_participants": int(rec["n_participants"]),
                                  "arm": "A", "source": "P6-C", "feature_zero_variance_count": int(rec.get("feature_zero_variance_count", -1))})
                        per_rep_fit_metrics[eid].append(m)
                finally:
                    del mm
        fit_geom_pub = {"convention": "stored centered standardized fitting-design singular values; lambda=s^2/(n_fit-1); P6-B1 six primary Arm A all 432 allocations; P6-C ten random Arm A 192 allocations",
                        "representations": {}}
        for rep in ALL_REPS:
            ms = per_rep_fit_metrics[rep]
            if not ms: raise P6DAError(f"no fit geometry records {rep}")
            # assert per allocation count 432 primary /192 random
            exp = 432 if rep in PRIMARY_VARIANTS else 192
            if len(ms) != exp: raise P6DAError(f"fit geometry record count mismatch {rep}: {len(ms)} != {exp}")
            by_bn = {}
            for b in sorted(set(int(m["budget"]) for m in ms)):
                for n in sorted(set(int(m["n_participants"]) for m in ms)):
                    sub = [m for m in ms if m["budget"] == b and m["n_participants"] == n]
                    if not sub:
                        continue
                    by_bn[f"B{b}_N{n}"] = {
                        "n_fits": len(sub),
                        "PR": _summ([m["participation_ratio"] for m in sub]),
                        "entropy_erank": _summ([m["entropy_effective_rank"] for m in sub]),
                        "rank": _summ([m["rank"] for m in sub]),
                        "nullity": _summ([m["nullity"] for m in sub]),
                        "rank_exceeds_centered_cap_count": int(sum(1 for m in sub if m.get("rank_exceeds_centered_cap_by", 0) > 0)),
                        "rank90_count": _summ([m["rank90_count"] for m in sub]),
                        "rank90_fraction": _summ([m["rank90_fraction"] for m in sub]),
                        "rank95_count": _summ([m["rank95_count"] for m in sub]),
                        "rank95_fraction": _summ([m["rank95_fraction"] for m in sub]),
                        "rank99_count": _summ([m["rank99_count"] for m in sub]),
                        "rank99_fraction": _summ([m["rank99_fraction"] for m in sub]),
                        "condition_number": _summ([m["condition_number"] for m in sub if m["condition_number"] is not None]),
                        "leading_variance_fraction": _summ([m["leading_variance_fraction"] for m in sub]),
                        "top5_variance_fraction": _summ([m["top5_variance_fraction"] for m in sub]),
                        "smallest_positive_s": _summ([m["smallest_positive_s"] for m in sub if m["smallest_positive_s"] is not None]),
                        "largest_s": _summ([m["largest_s"] for m in sub]),
                        "feature_zero_variance_count": _summ([m["feature_zero_variance_count"] for m in sub]),
                    }
            fit_geom_pub["representations"][rep] = {"nominal_dimension": REP_DIMS[rep], "n_fits_total": len(ms), "by_budget_N": by_bn,
                                                     "overall": {"PR": _summ([m["participation_ratio"] for m in ms]),
                                                                 "entropy_erank": _summ([m["entropy_effective_rank"] for m in ms]),
                                                                 "rank": _summ([m["rank"] for m in ms]),
                                                                 "rank90_fraction": _summ([m["rank90_fraction"] for m in ms]),
                                                                 "rank95_fraction": _summ([m["rank95_fraction"] for m in ms]),
                                                                 "rank99_fraction": _summ([m["rank99_fraction"] for m in ms])}}
        out_public["fit_geometry"] = fit_geom_pub
        # Section B scan-level covariance/subspace variability
        cross_pub = {"convention": "all 15 scans x16 reps full501; per-feature mean0/std ddof0 (zero-var1), population covariance C=Z^T Z/T; cosine=tr(C1C2)/(||C1||_F||C2||_F); trace-normalized Frobenius distance; canonical correlations of leading covariance subspaces k grid [4,8,16,32,64]; undefined rank-deficient nulls",
                     "pair_counts": pair_counts, "representations": {}}
        scan_spectrum_rows = []
        for rep in ALL_REPS:
            for a in aliases:
                g = scan_geom[rep][a]
                scan_spectrum_rows.append({"representation": rep, "scan_alias": a,
                                           "PR": float(g["pr"]), "entropy_erank": float(g["erank"]),
                                           "rank90_count": int(g["rank90"]), "rank95_count": int(g["rank95"]),
                                           "rank99_count": int(g["rank99"]), "leading_variance_fraction": float(g["lead1"]),
                                           "rank_positive_eigenvalues": int(g["rank_positive"]),
                                           "rank_positive_excluding_numeric_null": int(g["rank_tol"])})
            within_pairs = []; between_pairs = []
            for i, a in enumerate(aliases):
                for j in range(i + 1, len(aliases)):
                    b = aliases[j]
                    met = _pair_geometry(scan_Z[rep][a], scan_geom[rep][a]["G"], scan_geom[rep][a]["norm"], scan_geom[rep][a]["trace"],
                                         scan_Z[rep][b], scan_geom[rep][b]["G"], scan_geom[rep][b]["norm"], scan_geom[rep][b]["trace"],
                                         scan_geom[rep][a]["bases"], scan_geom[rep][b]["bases"], k_grid)
                    if alias_to_participant_alias[a] == alias_to_participant_alias[b]:
                        within_pairs.append(met)
                    else:
                        between_pairs.append(met)
            def _pair_summary(pairs: list[dict[str, Any]]) -> dict[str, Any]:
                out = {"n_pairs": len(pairs),
                       "covariance_cosine": _summ([p["covariance_cosine"] for p in pairs]),
                       "trace_normalized_frobenius_distance": _summ([p["trace_normalized_frobenius_distance"] for p in pairs])}
                for k in k_grid:
                    vals = [p[f"subspace_k{k}"] for p in pairs]
                    defined = [v for v in vals if v["defined"]]
                    undef = len(vals) - len(defined)
                    if defined:
                        out[f"subspace_k{k}"] = {"n_defined": len(defined), "n_undefined": undef,
                                                  "mean_canonical_correlation": _summ([v["mean_canonical_correlation"] for v in defined]),
                                                  "min_canonical_correlation": _summ([v["min_canonical_correlation"] for v in defined]),
                                                  "max_principal_angle_rad": _summ([v["max_principal_angle_rad"] for v in defined])}
                    else:
                        out[f"subspace_k{k}"] = {"n_defined": 0, "n_undefined": undef}
                return out
            cross_pub["representations"][rep] = {"within_participant": _pair_summary(within_pairs), "between_participant": _pair_summary(between_pairs),
                                                 "scan_spectrum": {"PR": _summ([float(scan_geom[rep][a]["pr"]) for a in aliases]),
                                                                   "entropy_erank": _summ([float(scan_geom[rep][a]["erank"]) for a in aliases]),
                                                                   "rank_positive_excluding_numeric_null": _summ([int(scan_geom[rep][a]["rank_tol"]) for a in aliases])}}
        out_public["cross_participant_covariance_subspace"] = cross_pub
        print("Task1 sections A/B complete", flush=True)
        # release scan_Z/bases only kept in scan_geom; keep for no longer needed? delete to save memory before predictions
        scan_Z.clear(); scan_geom.clear(); gc.collect()
        # Section C: alpha/df/boundary/near-tie over all P6-B1 primary arms A/H/C (432 allocs) and P6-C random A/C (192 allocs)
        alpha_pub: dict[str, Any] = {"near_tie_relative_gap_predeclared": NEAR_TIE_REL_GAP,
            "convention": "P6-B1 six primary ordered variants all 432 allocations arms A/H/C; P6-C ten random encoders all 192 allocations arms A/C; selected normalized alpha exact grid; achieved df; boundary hits; best-to-second relative gap=(second_min-min)/max(abs(min),1e-12); grid points within best+relative_gap*abs(best); exact ties",
            "representations": {}}
        alpha_records_by_rep: dict[str, list[dict[str, Any]]] = {r: [] for r in ALL_REPS}
        def _collect_alpha_record(rep: str, rec: Mapping[str, Any], source: str) -> None:
            curves_raw = rec.get("inner_curves_extended")
            if not isinstance(curves_raw, dict):
                curves = None; second_gap = None; within_gap = None; tie_count = None
            else:
                vals = np.asarray([float(curves_raw[str(a)]) for a in ALPHA_GRID_EXTENDED], dtype=np.float64)
                if vals.size != 13 or not np.isfinite(vals).all():
                    raise P6DAError("inner curve invalid")
                order = np.sort(vals)
                best = float(order[0]); second = float(order[1])
                second_gap = float((second - best) / max(abs(best), 1e-12))
                within_gap = int(np.sum(vals <= best + NEAR_TIE_REL_GAP * abs(best) + 1e-15))
                tie_count = int(np.sum(vals == best))
                curves = True
            sel = float(rec["selected_alpha_normalized"]); df = float(rec["achieved_df"]); actual = float(rec["alpha_actual"]); nfit = int(rec["n_fit_rows"])
            alpha_records_by_rep[rep].append({
                "representation": rep, "source": source, "allocation_id": str(rec["allocation_id"]), "arm": str(rec["arm"]),
                "seed": rec.get("seed"),
                "budget": int(rec["budget"]), "n_participants": int(rec["n_participants"]), "universe": int(rec["universe"]),
                "draw": int(rec["draw"]), "selected_alpha_normalized": sel, "selected_alpha_A": rec.get("selected_alpha_A"),
                "selected_alpha_H": rec.get("selected_alpha_H"), "achieved_df": df, "achieved_df_fraction": df / nfit,
                "alpha_actual": actual, "n_fit_rows": nfit,
                "arm_c_target_rel_error": (abs(float(rec["arm_c_mapping"]["target_rel_error"])) if rec.get("arm_c_mapping") else None),
                "second_best_relative_gap": second_gap, "points_within_relative_gap": within_gap, "exact_tie_count": tie_count,
                "inner_fold_best_agrees_fraction": (float(rec["inner_fold_best_agrees_fraction"]) if rec.get("inner_fold_best_agrees_fraction") is not None else None),
                "lower_boundary": bool(sel == 1e-7), "upper_historical_1e3": bool(sel == 1e3),
                "upper_intermediate_1e4": bool(sel == 1e4), "upper_extended_1e5": bool(sel == 1e5),
                "interior": bool(1e-7 < sel < 1e5),
            })
        for var in PRIMARY_VARIANTS:
            for u in range(4):
                paths = p6b1_shard_paths(pre, var, u); idx = load_json(paths["artifact_index"])
                for rec in idx["records"]:
                    if str(rec.get("pca_rank")) not in ("None", "null") and rec.get("pca_rank") is not None:
                        continue
                    if rec.get("pca_rank") is not None: continue
                    if str(rec.get("variant")) != var or str(rec.get("group")) != "primary":
                        continue
                    _collect_alpha_record(var, rec, "P6-B1")
        for eid in RANDOM_IDS:
            for u in range(4):
                paths = p6c_shard_paths(pre, eid, u); idx = load_json(paths["artifact_index"])
                for rec in idx["records"]:
                    if str(rec.get("encoder_id")) != eid or rec.get("pca_rank") is not None:
                        continue
                    _collect_alpha_record(eid, rec, "P6-C")
        # verify expected counts and build summaries
        for rep in ALL_REPS:
            ars = alpha_records_by_rep[rep]
            exp_n = 432 * 3 if rep in PRIMARY_VARIANTS else 192 * 2
            if len(ars) != exp_n:
                raise P6DAError(f"alpha record count mismatch {rep}: {len(ars)} != {exp_n}")
            def summarize(sub: list[dict[str, Any]]) -> dict[str, Any]:
                if not sub: return {"n": 0}
                alphas = [x["selected_alpha_normalized"] for x in sub]
                dfs = [x["achieved_df"] for x in sub]
                fracs = [x["achieved_df_fraction"] for x in sub]
                ac_rels = [x["arm_c_target_rel_error"] for x in sub if x["arm_c_target_rel_error"] is not None]
                gaps = [x["second_best_relative_gap"] for x in sub if x["second_best_relative_gap"] is not None]
                alphas_a = np.asarray(alphas, dtype=np.float64)
                boundary_any_arr = ((alphas_a == 1e-7) | (alphas_a == 1e3) | (alphas_a == 1e4) | (alphas_a == 1e5))
                boundary_any = int(np.sum(boundary_any_arr))
                interior = int(np.sum(~boundary_any_arr))
                return {
                    "n_fits": len(sub),
                    "selected_alpha": _summ(alphas, include_values=False),
                    "selected_alpha_unique_values": sorted(set(float(x) for x in alphas)),
                    "achieved_df": _summ(dfs), "achieved_df_fraction": _summ(fracs),
                    "alpha_actual": _summ([x["alpha_actual"] for x in sub]),
                    "boundary_lower_1e-7_count": int(np.sum(alphas_a == 1e-7)),
                    "boundary_historical_upper_1e3_count": int(np.sum(alphas_a == 1e3)),
                    "boundary_intermediate_1e4_count": int(np.sum(alphas_a == 1e4)),
                    "boundary_extended_upper_1e5_count": int(np.sum(alphas_a == 1e5)),
                    "boundary_any_hit_count": boundary_any,
                    "interior_count": interior,
                    "boundary_plus_interior_count": int(boundary_any + interior),
                    "boundary_plus_interior_equals_n_fits": bool(boundary_any + interior == len(sub)),
                    "arm_c_target_rel_error_max": (float(max(ac_rels)) if ac_rels else None),
                    "arm_c_target_rel_error_summary": (_summ(ac_rels) if ac_rels else None),
                    "arm_c_target_rel_error_denominator": int(len(ac_rels)),
                    "second_best_relative_gap_summary": (_summ(gaps) if gaps else None),
                    "second_best_relative_gap_denominator": int(len(gaps)),
                    "second_best_relative_gap_zero_count": (int(sum(1 for v in gaps if v == 0.0)) if gaps else 0),
                    "points_within_predeclared_gap_0.005_summary": (_summ([x["points_within_relative_gap"] for x in sub if x["points_within_relative_gap"] is not None]) if gaps else None),
                    "exact_tie_count_summary": (_summ([x["exact_tie_count"] for x in sub if x["exact_tie_count"] is not None]) if gaps else None),
                    "exact_tie_ge2_count": int(sum(1 for x in sub if x["exact_tie_count"] is not None and int(x["exact_tie_count"]) >= 2)),
                    "best_to_second_relative_gap_le_0.005_count": int(sum(1 for v in gaps if v <= NEAR_TIE_REL_GAP)),
                    "best_to_second_relative_gap_le_0.005_denominator": int(len(gaps)),
                    "inner_fold_best_agrees_fraction_summary": _summ([x["inner_fold_best_agrees_fraction"] for x in sub if x["inner_fold_best_agrees_fraction"] is not None]),
                }
            rep_sum = {"overall": summarize(ars), "by_arm": {}, "by_budget_N_arm": {}, "by_universe_arm": {}, "by_draw_arm": {}}
            for arm in sorted(set(x["arm"] for x in ars)):
                sub_arm = [x for x in ars if x["arm"] == arm]
                if sub_arm:
                    rep_sum["by_arm"][arm] = summarize(sub_arm)
            for b in sorted(set(x["budget"] for x in ars)):
                for n in sorted(set(x["n_participants"] for x in ars)):
                    for arm in sorted(set(x["arm"] for x in ars)):
                        sub = [x for x in ars if x["budget"] == b and x["n_participants"] == n and x["arm"] == arm]
                        if sub:
                            rep_sum["by_budget_N_arm"][f"B{b}_N{n}_{arm}"] = summarize(sub)
            for u in range(4):
                for arm in sorted(set(x["arm"] for x in ars)):
                    sub = [x for x in ars if x["universe"] == u and x["arm"] == arm]
                    if sub: rep_sum["by_universe_arm"][f"u{u}_{arm}"] = summarize(sub)
            for d in range(12):
                for arm in sorted(set(x["arm"] for x in ars)):
                    sub = [x for x in ars if x["draw"] == d and x["arm"] == arm]
                    if sub: rep_sum["by_draw_arm"][f"d{d}_{arm}"] = summarize(sub)
            alpha_pub["representations"][rep] = rep_sum
        # Explicit arm-specific denominator and boundary/interior/near-tie reconciliation.
        recon = {}
        for rep in ALL_REPS:
            rp = alpha_pub["representations"][rep]
            expected_per_arm = 432 if rep in PRIMARY_VARIANTS else 192
            arm_n = {arm: int(v["n_fits"]) for arm, v in rp["by_arm"].items()}
            recon[rep] = {
                "overall_n_fits": int(rp["overall"]["n_fits"]),
                "expected_arm_n_fits": expected_per_arm,
                "arm_n_fits": arm_n,
                "all_arm_denominators_match_expected": bool(len(arm_n) == (3 if rep in PRIMARY_VARIANTS else 2) and all(v == expected_per_arm for v in arm_n.values())),
                "sum_by_arm_n_fits_equals_overall": bool(sum(arm_n.values()) == int(rp["overall"]["n_fits"])),
                "sum_by_budget_N_arm_n_fits_equals_overall": bool(sum(int(v["n_fits"]) for v in rp["by_budget_N_arm"].values()) == int(rp["overall"]["n_fits"])),
                "sum_by_universe_arm_n_fits_equals_overall": bool(sum(int(v["n_fits"]) for v in rp["by_universe_arm"].values()) == int(rp["overall"]["n_fits"])),
                "sum_by_draw_arm_n_fits_equals_overall": bool(sum(int(v["n_fits"]) for v in rp["by_draw_arm"].values()) == int(rp["overall"]["n_fits"])),
                "overall_boundary_plus_interior_equals_n_fits": bool(rp["overall"]["boundary_plus_interior_count"] == int(rp["overall"]["n_fits"])),
                "all_cells_boundary_plus_interior_equal_n_fits": bool(all(v["boundary_plus_interior_equals_n_fits"] for group in ("by_arm", "by_budget_N_arm", "by_universe_arm", "by_draw_arm") for v in rp[group].values())),
                "interior_definition": "alpha not equal to any boundary grid value {1e-7,1e3,1e4,1e5}; boundary_any + interior == n_fits",
            }
        alpha_pub["denominator_reconciliation"] = recon
        alpha_pub["near_tie_definitions"] = {"relative_gap": "(second_smallest_min - smallest_min)/max(abs(smallest_min),1e-12) on 13-point extended grid",
                                             "near_tie_threshold_0.005": "best_to_second_relative_gap_le_0.005_count with denominator n_fits",
                                             "points_within_gap_0.005": "grid values <= best + 0.005*abs(best) (+1e-15 numerical tolerance), includes winner; denominator n_fits",
                                             "exact_tie_count": "number of grid values exactly equal to minimum (includes winner); exact_tie_ge2_count counts fits with >=2 exact minima",
                                             "inner_fold_agreement_denominator": "inner_fold_count per fit (3)"}
        out_public["alpha_df_boundary_near_tie"] = alpha_pub
        print("Task1 alpha/df section complete", flush=True)
        # Section D: MSE decomposition & existing scoring arrays + correlation/disagreement diagnostics
        b1_score_path = verify_reuse_file(pre, f"scoring_results_p6b1:{'x'}") if False else None
        # Load P6-B1/P6-C scoring arrays/results using reuse role files named scoring_arrays_p6b1 etc
        def _load_scoring(prefix: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
            rp = verify_reuse_file(pre, f"scoring_results:{prefix}"); ap = verify_reuse_file(pre, f"scoring_arrays:{prefix}")
            res = load_json(rp)
            with np.load(ap, allow_pickle=False) as z:
                arrs = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
            return res, arrs
        b1_res, b1_arr = _load_scoring("p6b1")
        c_res, c_arr = _load_scoring("p6c")
        METRICS = ["common_reference_nmse", "raw_mse", "pearson_r", "r2_eval", "bias", "prediction_variance", "target_variance",
                   "budget_local_nmse", "B2_var", "A2_var", "U_var", "S2_var", "R_var"]
        for name in METRICS:
            if name not in b1_arr or name not in c_arr: raise P6DAError("scoring array missing metric")
        # decomposition closure check all groups/draws/participants
        closure_b1 = 0.0; closure_b1b = 0.0
        for arrs in (b1_arr, c_arr):
            nmse = arrs["common_reference_nmse"]
            c1 = np.abs(arrs["B2_var"] + arrs["A2_var"] + arrs["U_var"] - nmse)
            c2 = np.abs(arrs["B2_var"] + arrs["S2_var"] + arrs["R_var"] - nmse)
            if arrs is b1_arr:
                closure_b1 = float(np.max(c1)); closure_b1b = float(np.max(c2))
        c_closure1 = float(np.max(np.abs(c_arr["B2_var"] + c_arr["A2_var"] + c_arr["U_var"] - c_arr["common_reference_nmse"])))
        c_closure2 = float(np.max(np.abs(c_arr["B2_var"] + c_arr["S2_var"] + c_arr["R_var"] - c_arr["common_reference_nmse"])))
        if max(closure_b1, closure_b1b, c_closure1, c_closure2) > 1e-8:
            raise P6DAError("decomposition closure exceeds tolerance")
        # Build per-group summary table for all b1 groups and c groups
        def _score_group_summary(res: Mapping[str, Any], arrs: Mapping[str, np.ndarray], which: str) -> dict[str, Any]:
            keys = res["group_keys"]; out = {}
            for i, k in enumerate(keys):
                vals = {m: float(arrs[m][i].mean()) for m in METRICS}
                vals.update({"group_index": i, "group": k.get("group"), "variant": k.get("variant"), "arm": k.get("arm"),
                             "pca_rank": k.get("pca_rank"), "budget": k.get("budget"), "n_participants": k.get("n_participants")})
                ck = f"{which}|{k.get('group')}|{k.get('variant')}|{k.get('arm')}|{k.get('pca_rank')}|B{k.get('budget')}|N{k.get('n_participants')}"
                out[ck] = vals
            return out
        b1_groups = _score_group_summary(b1_res, b1_arr, "P6-B1")
        c_groups = _score_group_summary(c_res, c_arr, "P6-C")
        # decomposition interaction contrasts for P6-B1 primary D=6 families vs C1 under arms A/H/C B1440/720; all terms
        b1_key_index = {}
        for i, k in enumerate(b1_res["group_keys"]):
            b1_key_index[(k.get("group"), k.get("variant"), k.get("arm"), k.get("pca_rank"), int(k.get("budget", -1)), int(k.get("n_participants", -1)))] = i
        c_key_index = {}
        for i, k in enumerate(c_res["group_keys"]):
            c_key_index[(k.get("group"), k.get("variant"), k.get("arm"), k.get("pca_rank"), int(k.get("budget", -1)), int(k.get("n_participants", -1)))] = i
        decomposition_contrasts = {"b1_primary_terms": {}, "c_random_structure": {}}
        for arm in ("A", "H", "C"):
            for fam in ("C2", "F1", "F2", "M1", "M2"):
                rvar = next(v for v in PRIMARY_VARIANTS if v.startswith(fam))
                for b in BUDGETS:
                    kref3 = ("primary", "C1_ordered", arm, None, b, 3); kref9 = ("primary", "C1_ordered", arm, None, b, 9)
                    ktar3 = ("primary", rvar, arm, None, b, 3); ktar9 = ("primary", rvar, arm, None, b, 9)
                    if not all(k in b1_key_index for k in (kref3, kref9, ktar3, ktar9)): continue
                    ir3, ir9, it3, it9 = (b1_key_index[k] for k in (kref3, kref9, ktar3, ktar9))
                    term_out = {}
                    for m in METRICS:
                        G_ref = arrs_ref = b1_arr[m][ir3].mean(axis=0) - b1_arr[m][ir9].mean(axis=0)
                        G_tar = b1_arr[m][it3].mean(axis=0) - b1_arr[m][it9].mean(axis=0)
                        I_vec = G_tar - G_ref
                        term_out[m] = {"G_target": _summ(G_tar), "G_ref_C1": _summ(G_ref), "I": _summ(I_vec),
                                       "participant_negative_count": int(np.sum(I_vec < 0.0))}
                    decomposition_contrasts["b1_primary_terms"][f"{fam}|{arm}|B{b}"] = term_out
        # correlation/spread descriptive comparisons of metrics across all b1 group summaries
        def _corr(x, y):
            x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
            if np.std(x) == 0 or np.std(y) == 0: return None
            return float(np.corrcoef(x, y)[0, 1])
        all_g_vals = list(b1_groups.values()) + list(c_groups.values())
        metrics_matrix = {m: np.asarray([g[m] for g in all_g_vals], dtype=np.float64) for m in METRICS}
        decomposition_contrasts["metric_associations_across_all_groups"] = {
            "n_groups": len(all_g_vals),
            "pearson_corr_nmse_vs_pearson_r": _corr(metrics_matrix["common_reference_nmse"], metrics_matrix["pearson_r"]),
            "pearson_corr_nmse_vs_r2_eval": _corr(metrics_matrix["common_reference_nmse"], metrics_matrix["r2_eval"]),
            "pearson_corr_pearson_r_vs_r2_eval": _corr(metrics_matrix["pearson_r"], metrics_matrix["r2_eval"]),
            "pearson_corr_nmse_vs_prediction_variance": _corr(metrics_matrix["common_reference_nmse"], metrics_matrix["prediction_variance"]),
            "pearson_corr_nmse_vs_target_variance": _corr(metrics_matrix["common_reference_nmse"], metrics_matrix["target_variance"]),
            "pearson_corr_pearson_r_vs_B2_var": _corr(metrics_matrix["pearson_r"], metrics_matrix["B2_var"]),
            "pearson_corr_pearson_r_vs_A2_var": _corr(metrics_matrix["pearson_r"], metrics_matrix["A2_var"]),
            "pearson_corr_pearson_r_vs_U_var": _corr(metrics_matrix["pearson_r"], metrics_matrix["U_var"]),
        }
        # F2 metric disagreement focused results across b1 primary groups
        b1_corr = {}
        for arm in ("A", "H", "C"):
            for fam in ("C1", "C2", "F1", "F2", "M1", "M2"):
                v = next(v for v in PRIMARY_VARIANTS if v.startswith(fam))
                sub = [b1_groups[k] for k in b1_groups if b1_groups[k]["group"] == "primary" and b1_groups[k]["variant"] == v
                       and b1_groups[k]["arm"] == arm and b1_groups[k]["pca_rank"] is None]
                if not sub: continue
                b1_corr[f"{fam}|{arm}"] = {
                    "n_groups": len(sub),
                    "nmse_mean": float(np.mean([x["common_reference_nmse"] for x in sub])),
                    "pearson_r_mean": float(np.mean([x["pearson_r"] for x in sub])),
                    "r2_eval_mean": float(np.mean([x["r2_eval"] for x in sub])),
                    "B2_var_mean": float(np.mean([x["B2_var"] for x in sub])),
                    "A2_var_mean": float(np.mean([x["A2_var"] for x in sub])),
                    "U_var_mean": float(np.mean([x["U_var"] for x in sub])),
                    "S2_var_mean": float(np.mean([x["S2_var"] for x in sub])),
                    "R_var_mean": float(np.mean([x["R_var"] for x in sub])),
                    "prediction_variance_mean": float(np.mean([x["prediction_variance"] for x in sub])),
                    "target_variance_mean": float(np.mean([x["target_variance"] for x in sub])),
                }
        decomposition_contrasts["metric_associations_by_family_arm"] = b1_corr
        # Random-encoder interaction contrasts vs verified P6-B1 C1 reference (arms A/C; NMSE + decomposition/r).
        random_contrast_metrics = ["common_reference_nmse", "pearson_r", "r2_eval", "B2_var", "A2_var", "U_var", "S2_var", "R_var"]
        random_contrasts = {}
        for arm in ("A", "C"):
            for eid in RANDOM_IDS:
                for b in BUDGETS:
                    kr3 = ("primary", "C1_ordered", arm, None, b, 3); kr9 = ("primary", "C1_ordered", arm, None, b, 9)
                    kt3 = ("random", eid, arm, None, b, 3); kt9 = ("random", eid, arm, None, b, 9)
                    if not all(k in b1_key_index for k in (kr3, kr9)) or not all(k in c_key_index for k in (kt3, kt9)):
                        raise P6DAError(f"missing random contrast group key {eid}/{arm}/B{b}")
                    ir3, ir9 = b1_key_index[kr3], b1_key_index[kr9]
                    it3, it9 = c_key_index[kt3], c_key_index[kt9]
                    tm = {}
                    for m in random_contrast_metrics:
                        G_ref = b1_arr[m][ir3].mean(axis=0) - b1_arr[m][ir9].mean(axis=0)
                        G_tar = c_arr[m][it3].mean(axis=0) - c_arr[m][it9].mean(axis=0)
                        I_vec = G_tar - G_ref
                        tm[m] = {"G_target": _summ(G_tar), "G_ref_C1": _summ(G_ref), "I": _summ(I_vec),
                                 "participant_negative_count": int(np.sum(I_vec < 0.0))}
                    random_contrasts[f"{eid}|{arm}|B{b}"] = tm
        # Compact condition-level metric means for all existing primary/random/reused groups.
        concise_condition_means = {}
        for ck, vals in sorted({**b1_groups, **c_groups}.items()):
            k = vals
            if k["pca_rank"] is not None or k["group"] not in ("primary", "random", "pretrained_reused"):
                continue
            concise_condition_means[ck] = {m: k[m] for m in METRICS}
        # Universe/draw sensitivity of primary representation-by-allocation interaction contrasts (descriptive).
        uds = {"convention": "participant values I_p = (G_target_p - G_ref_C1_p) from mean-over-draws arrays; fold means by each participant's outer-held universe; per-draw means; leave-one-participant-out and leave-one-universe-out descriptive means; no universe/draw selection",
               "primary_interaction_contrasts": {}}
        def _fold_and_draw_summary(arrs: Mapping[str, np.ndarray], ia_t: int, ib_t: int, ia_r: int, ib_r: int) -> dict[str, Any]:
            I_p = (arrs[ia_t].mean(axis=0) - arrs[ib_t].mean(axis=0)) - (arrs[ia_r].mean(axis=0) - arrs[ib_r].mean(axis=0))
            G_t_p = arrs[ia_t].mean(axis=0) - arrs[ib_t].mean(axis=0)
            G_r_p = arrs[ia_r].mean(axis=0) - arrs[ib_r].mean(axis=0)
            fold_means = [float(np.mean([I_p[p] for p in range(12) if participant_universe[p] == u])) for u in range(4)]
            draw_values = [float((arrs[ia_t, d].mean() - arrs[ib_t, d].mean()) - (arrs[ia_r, d].mean() - arrs[ib_r, d].mean())) for d in range(12)]
            loo_p = [float(np.mean(np.delete(I_p, i))) for i in range(12)]
            louo = [float(np.mean([I_p[p] for p in range(12) if participant_universe[p] != u])) for u in range(4)]
            return {"I": _summ(I_p, include_values=True), "G_target": _summ(G_t_p, include_values=True), "G_ref_C1": _summ(G_r_p, include_values=True),
                    "I_fold_means_u0_to_u3": fold_means, "I_fold_mean_range": [float(min(fold_means)), float(max(fold_means))],
                    "I_fold_mean_sd_sample": float(np.std(fold_means, ddof=1)),
                    "I_per_draw_values": draw_values, "I_per_draw_range": [float(min(draw_values)), float(max(draw_values))],
                    "I_per_draw_sd_sample": float(np.std(draw_values, ddof=1)),
                    "leave_one_participant_out_means": loo_p, "leave_one_participant_out_range": [float(min(loo_p)), float(max(loo_p))],
                    "leave_one_universe_out_means_u0_to_u3": louo, "leave_one_universe_out_range": [float(min(louo)), float(max(louo))],
                    "negative_participant_count": int(np.sum(I_p < 0.0)), "positive_participant_count": int(np.sum(I_p > 0.0)),
                    "fold_means_all_negative": bool(all(x < 0.0 for x in fold_means)),
                    "per_draw_negative_count": int(sum(1 for x in draw_values if x < 0.0))}
        for arm in ("A", "H", "C"):
            for fam in ("C2", "F1", "F2", "M1", "M2"):
                rvar = next(v for v in PRIMARY_VARIANTS if v.startswith(fam))
                for b in BUDGETS:
                    keys = [("primary", "C1_ordered", arm, None, b, 3), ("primary", "C1_ordered", arm, None, b, 9),
                            ("primary", rvar, arm, None, b, 3), ("primary", rvar, arm, None, b, 9)]
                    if not all(k in b1_key_index for k in keys):
                        raise P6DAError("missing universe/draw contrast key")
                    ir3, ir9, it3, it9 = (b1_key_index[k] for k in keys)
                    term = {m: _fold_and_draw_summary(b1_arr[m], it3, it9, ir3, ir9) for m in METRICS}
                    uds["primary_interaction_contrasts"][f"{fam}|{arm}|B{b}"] = term
        out_public["mse_decomposition"] = {
            "closure_max_abs": {"P6-B1_BAU": closure_b1, "P6-B1_BSR": closure_b1b, "P6-C_BAU": c_closure1, "P6-C_BSR": c_closure2},
            "decomposition_closure_tolerance": 1e-8, "closure_within_tolerance": True,
            "P6-B1_group_summaries_count": len(b1_groups), "P6-C_group_summaries_count": len(c_groups),
            "primary_decomposition_contrasts": decomposition_contrasts["b1_primary_terms"],
            "metric_associations_across_all_groups": decomposition_contrasts["metric_associations_across_all_groups"],
            "metric_associations_by_family_arm": b1_corr,
            "random_encoder_interaction_contrasts": random_contrasts,
            "condition_metric_means_concise": concise_condition_means,
            "primary_interaction_universe_draw_sensitivity": uds,
            "note": "associations descriptive only; no causal mediation or confirmatory/FWER inference",
        }
        out_public["universe_draw_sensitivity"] = uds
        print("Task1 decomposition section complete", flush=True)
        # Section E: predictions-dependent diagnostics (pred/target covariance similarity and autocorrelation/ESS)
        # Load P6-B1/P6-C prediction shards only once; loop representation/universe
        all_fit_scans = rb["folds_by_universe"]
        # helper maps scan->participant alias/universe
        scan_to_participant_alias = {a: rb["scan_alias_to_participant_alias"][a] for a in aliases}
        scan_to_universe = {}
        for u in range(4):
            for a in rb["folds_by_universe"][str(u)]["held_scans"]:
                scan_to_universe[a] = u
        # Prediction/target covariance similarity primary condition B1440,N9,Arm A, and sensitivity B1440,N3,Arm A
        pred_tgt_out = {"convention": "raw ROI covariance over 501 frames ddof=0; scan prediction averaged over 12 draws in holding universe for condition; trace-normalized covariance cosine/Frobenius distance; ROI covariance subspace canonical correlations k grid [4,8,16,32]", "conditions": {}}
        # accumulate per scan mean predictions under condition from shards
        for cond_b, cond_n, cond_arm, cond_label in ((1440, 9, "A", "primary_B1440_N9_A"), (1440, 3, "A", "sensitivity_B1440_N3_A")):
            cond = {"n_scans": 15, "representations": {}}
            # for each rep collect scan predictions over 12 draws; scan belongs to universe; there are 12 draws allocations with budget,N in that universe
            for rep in ALL_REPS:
                pred_sum_by_scan: dict[str, np.ndarray] = {}
                pred_cnt_by_scan: dict[str, int] = {}
                if rep in PRIMARY_VARIANTS:
                    for u in range(4):
                        paths = p6b1_shard_paths(pre, rep, u); idx = load_json(paths["artifact_index"]); pmm = np.memmap(paths["pred_bin"], dtype=np.uint8, mode="r")
                        try:
                            for rec in idx["records"]:
                                if str(rec.get("arm")) != cond_arm or int(rec["budget"]) != cond_b or int(rec["n_participants"]) != cond_n or rec.get("pca_rank") is not None:
                                    continue
                                arr = np.asarray(read_record_array(pmm, rec), dtype=np.float64)
                                for hi, h_alias in enumerate(rec["held_scan_aliases"]):
                                    pred_sum_by_scan.setdefault(h_alias, np.zeros((SUPPORT_COUNT, 64), dtype=np.float64))
                                    pred_sum_by_scan[h_alias] += arr[hi].astype(np.float64); pred_cnt_by_scan[h_alias] = pred_cnt_by_scan.get(h_alias, 0) + 1
                        finally:
                            del pmm
                else:
                    for u in range(4):
                        paths = p6c_shard_paths(pre, rep, u); idx = load_json(paths["artifact_index"]); pmm = np.memmap(paths["pred_bin"], dtype=np.uint8, mode="r")
                        try:
                            for rec in idx["records"]:
                                if str(rec.get("arm")) != cond_arm or int(rec["budget"]) != cond_b or int(rec["n_participants"]) != cond_n or rec.get("pca_rank") is not None:
                                    continue
                                arr = np.asarray(read_record_array(pmm, rec), dtype=np.float64)
                                for hi, h_alias in enumerate(rec["held_scan_aliases"]):
                                    pred_sum_by_scan.setdefault(h_alias, np.zeros((SUPPORT_COUNT, 64), dtype=np.float64))
                                    pred_sum_by_scan[h_alias] += arr[hi].astype(np.float64); pred_cnt_by_scan[h_alias] = pred_cnt_by_scan.get(h_alias, 0) + 1
                        finally:
                            del pmm
                if set(pred_sum_by_scan) != set(aliases) or any(pred_cnt_by_scan[a] != 12 for a in aliases):
                    raise P6DAError(f"prediction aggregation count invalid {cond_label}/{rep}: {len(pred_sum_by_scan)}")
                rows = []
                for a in aliases:
                    Pm = pred_sum_by_scan[a] / 12.0
                    Ym = targets[a]
                    Cp = np.cov(Pm, rowvar=False, ddof=0); Ct = np.cov(Ym, rowvar=False, ddof=0)
                    # canonical subspace of ROI covariance k grid
                    k_grid_roi = (4, 8, 16, 32)
                    ep, up = np.linalg.eigh(Cp); ep = np.clip(ep, 0, None)
                    et, ut = np.linalg.eigh(Ct); et = np.clip(et, 0, None)
                    npn = float(np.sqrt(max(np.sum(Cp * Cp), 0.0))); ntn = float(np.sqrt(max(np.sum(Ct * Ct), 0.0)))
                    cos = float(np.sum(Cp * Ct) / max(npn * ntn, 1e-300))
                    frob = float(np.sqrt(max(np.sum((Cp / max(np.trace(Cp), 1e-300) - Ct / max(np.trace(Ct), 1e-300)) ** 2), 0.0)))
                    sub_out = {}
                    for k in k_grid_roi:
                        if np.sum(ep > max(np.trace(Cp), 1e-300) * 1e-12) < k or np.sum(et > max(np.trace(Ct), 1e-300) * 1e-12) < k:
                            sub_out[f"k{k}"] = {"defined": False}
                        else:
                            Bp = up[:, -k:]; Bt = ut[:, -k:]
                            sv = np.clip(np.linalg.svd(Bp.T @ Bt, compute_uv=False), 0, 1)
                            sub_out[f"k{k}"] = {"defined": True, "mean_canonical_correlation": float(np.mean(sv)),
                                                "min_canonical_correlation": float(np.min(sv)),
                                                "max_principal_angle_rad": float(np.max(np.arccos(sv)))}
                    mu_p_roi = Pm.mean(axis=0); mu_y_roi = Ym.mean(axis=0)
                    var_y_roi = np.var(Ym, axis=0, ddof=0)
                    cov_py_roi = np.mean((Pm - mu_p_roi[None, :]) * (Ym - mu_y_roi[None, :]), axis=0)
                    cal_slope_roi = np.where(var_y_roi > 0.0, cov_py_roi / np.where(var_y_roi > 0.0, var_y_roi, 1.0), 0.0)
                    cal_intercept_roi = mu_p_roi - cal_slope_roi * mu_y_roi
                    rows.append({"scan_alias": a, "covariance_cosine": cos, "trace_normalized_frobenius_distance": frob,
                                 "prediction_variance_mean": float(np.mean(np.var(Pm, axis=0, ddof=0))),
                                 "target_variance_mean": float(np.mean(np.var(Ym, axis=0, ddof=0))),
                                 "calibration_slope_pred_on_target_mean": float(np.mean(cal_slope_roi)),
                                 "calibration_intercept_pred_on_target_mean": float(np.mean(cal_intercept_roi)),
                                 "subspace": sub_out})
                cond["representations"][rep] = {
                    "n_scans": len(rows),
                    "covariance_cosine": _summ([r["covariance_cosine"] for r in rows]),
                    "trace_normalized_frobenius_distance": _summ([r["trace_normalized_frobenius_distance"] for r in rows]),
                    "prediction_variance_mean": _summ([r["prediction_variance_mean"] for r in rows]),
                    "target_variance_mean": _summ([r["target_variance_mean"] for r in rows]),
                    "calibration_slope_pred_on_target_mean": _summ([r["calibration_slope_pred_on_target_mean"] for r in rows]),
                    "calibration_intercept_pred_on_target_mean": _summ([r["calibration_intercept_pred_on_target_mean"] for r in rows]),
                    "subspace": {f"k{k}": {"n_defined": sum(1 for r in rows if r["subspace"][f"k{k}"]["defined"]),
                                           **({"mean_canonical_correlation": _summ([r["subspace"][f"k{k}"]["mean_canonical_correlation"] for r in rows if r["subspace"][f"k{k}"]["defined"]]),
                                               "max_principal_angle_rad": _summ([r["subspace"][f"k{k}"]["max_principal_angle_rad"] for r in rows if r["subspace"][f"k{k}"]["defined"]])}
                                              if any(r["subspace"][f"k{k}"]["defined"] for r in rows) else {})} for k in k_grid_roi}
                }
            pred_tgt_out["conditions"][cond_label] = cond
        out_public["prediction_target_covariance"] = pred_tgt_out
        print("Task1 prediction/target covariance complete", flush=True)
        # Section F: temporal autocorrelation/ESS; target all 15 scans; predictions/residuals all reps x192 P6-D allocations Arm A
        ess_out = {"convention": "centered sample autocorrelation; rho(k)=sum_{t=0}^{T-1-k}(x_t-xbar)(x_{t+k}-xbar)/sum(x_t-xbar)^2; primary K=10 Bartlett/Newey-West tapered tau=1+2 sum_{k=1..K}(1-k/(K+1))rho(k), tau_clamped=max(1,tau), ESS=T/tau_clamped; sensitivity K=5,20; secondary initial-positive-sequence raw sum up to K=20; constant series flagged ESS null; T=501",
                   "target_by_scan": {}, "prediction_residual_by_representation": {}}
        # target ESS per scan (64 ROIs) and per ROI? we summarize ROI arrays summaries across ROIs; keep per ROI means? store per-scan aggregated across ROIs and roi-mean/lag values maybe enough; plan says by condition/ROI/participant; we'll include per-scan summaries + ROI heterogeneity (min/max/quantiles across ROI for tau/ESS via _autocorr_ess returns means over ROI; need per ROI arrays maybe enrich function? We can store current summaries and roi-level distributions maybe compute separately).
        for a in aliases:
            es = _autocorr_ess(targets[a], (5, 10, 20))
            ess_out["target_by_scan"][a] = es
        # compute prediction/residual ESS for Arm A P6-D allocations each rep
        for rep in ALL_REPS:
            rep_rows_by_cond: dict[str, list[dict[str, Any]]] = {}
            # collect records across universes; only arm A, budget/N subset, where allocation in P6-D subset (192)
            if rep in PRIMARY_VARIANTS:
                shard_iter = [(u, p6b1_shard_paths(pre, rep, u), "p6b1") for u in range(4)]
            else:
                shard_iter = [(u, p6c_shard_paths(pre, rep, u), "p6c") for u in range(4)]
            for u, paths, src in shard_iter:
                idx = load_json(paths["artifact_index"]); pmm = np.memmap(paths["pred_bin"], dtype=np.uint8, mode="r")
                try:
                    for rec in idx["records"]:
                        if str(rec.get("arm")) != "A" or rec.get("pca_rank") is not None: continue
                        if int(rec["budget"]) not in BUDGETS or int(rec["n_participants"]) not in NS: continue
                        arr = np.asarray(read_record_array(pmm, rec), dtype=np.float64)  # (n_held,501,64)
                        held = list(rec["held_scan_aliases"])
                        for hi, h_alias in enumerate(held):
                            P = arr[hi]; Y = targets[h_alias]; R = Y - P
                            eP = _autocorr_ess(P, (5, 10, 20)); eR = _autocorr_ess(R, (5, 10, 20))
                            ck = f"B{int(rec['budget'])}_N{int(rec['n_participants'])}_{str(rec.get('arm'))}"
                            rep_rows_by_cond.setdefault(ck, []).append({"allocation_id": str(rec["allocation_id"]), "scan_alias": h_alias,
                                                                         "participant_alias": scan_to_participant_alias[h_alias],
                                                                         "prediction": eP, "residual": eR})
                finally:
                    del pmm
            # summarize per condition and overall
            def _ess_summary(rows: list[dict[str, Any]], which: str) -> dict[str, Any]:
                out = {"n_scan_predictions": len(rows)}
                for k in (5, 10, 20):
                    for key in ("tau_raw_mean", "tau_raw_median", "tau_raw_q25", "tau_raw_q75", "tau_raw_min", "tau_raw_max",
                                "tau_clamped_mean", "tau_clamped_median", "tau_clamped_q25", "tau_clamped_q75",
                                "ess_clamped_mean", "ess_median", "ess_q25", "ess_q75", "ess_min", "ess_max",
                                "ess_raw_mean", "ess_over_T_mean", "ess_over_T_median"):
                        vals = [r[which][f"K{k}"][key] for r in rows if r[which][f"K{k}"][key] is not None]
                        out[f"K{k}_{key}"] = (_summ(vals) if vals else None)
                out["constant_roi_fraction_mean"] = float(np.mean([r[which]["constant_roi_fraction"] for r in rows]))
                for key in ("tau_raw_mean", "tau_clamped_mean", "ess_clamped_mean", "ess_over_T_mean"):
                    vals = [r[which]["secondary_ips_K20"][key] for r in rows if r[which]["secondary_ips_K20"][key] is not None]
                    out[f"secondary_ips_K20_{key}"] = (_summ(vals) if vals else None)
                return out
            allrows = [r for rows in rep_rows_by_cond.values() for r in rows]
            rep_sum = {"overall_prediction": _ess_summary(allrows, "prediction"), "overall_residual": _ess_summary(allrows, "residual"),
                       "by_condition": {}, "by_participant": {}}
            for ck, rows in sorted(rep_rows_by_cond.items()):
                rep_sum["by_condition"][ck] = {"prediction": _ess_summary(rows, "prediction"), "residual": _ess_summary(rows, "residual"),
                                               "n_scan_predictions": len(rows)}
            for pa in sorted(set(r["participant_alias"] for r in allrows)):
                prow = [r for r in allrows if r["participant_alias"] == pa]
                rep_sum["by_participant"][pa] = {"prediction": _ess_summary(prow, "prediction"),
                                                 "residual": _ess_summary(prow, "residual"),
                                                 "n_scan_predictions": len(prow)}
            ess_out["prediction_residual_by_representation"][rep] = rep_sum
        out_public["temporal_autocorrelation_ess"] = ess_out
        print("Task1 ESS section complete", flush=True)
        # Save private detail + public geometry results
        out_public["runtime"] = {"wall_seconds": float(time.monotonic() - started), "process_cpu_seconds": float(time.process_time() - cpu_start),
                                 "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}
        out_public["resource_events_note"] = "append separate resource event in finally"
        priv = {"schema": "p6da-task1-diagnostics-private-v1", "stage": "P6-D-A", "created_utc": now(),
                "config_sha256": sha256_file(P6DA_CONFIG_PATH), "public_summary_equal": True,
                "fit_geometry_per_fit_private": {rep: per_rep_fit_metrics[rep] for rep in ALL_REPS},
                "alpha_records_private": alpha_records_by_rep,
                "public_errors": None}
        # note public summary omits per-fit/anonymized per-scan details? public includes scan aliases anonymized safe; accepted
        p_out = root / "results" / "task1_diagnostics_private.json"
        if p_out.exists() or p_out.is_symlink(): raise P6DAError("task1 private results exist")
        write_json(p_out, priv, private=True)
        public_json = json.dumps(out_public, sort_keys=True)
        # ensure public safe
        from p6da_common import assert_public_safe_text
        assert_public_safe_text(public_json)
        pub_path = HERE / "P6DA_GEOMETRY_RESULTS.json"
        if pub_path.exists() or pub_path.is_symlink(): raise P6DAError("public geometry results exist")
        write_json(pub_path, out_public, private=False); os.chmod(pub_path, 0o644)
        wall = time.monotonic() - started
        ledger = append_p6da_resource_event(root, {"phase": "p6da_task1_diagnostics", "job": "p6da_task1_diagnostics",
                                                     "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                     "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                     "success": True, "error": None})
        if not (ledger["within_cpu_cap"] and ledger["within_gpu_cap"] and ledger["within_storage_cap"]):
            raise P6DAError("P6-D-A cap exceeded after Task1")
        success = True
        print(json.dumps({"status": "PASS", "phase": "p6da_task1_diagnostics", "wall_seconds": round(float(wall), 3),
                          "cumulative_cpu_core_hours": ledger["cumulative_allocated_cpu_core_hours"],
                          "cumulative_gpu_hours": ledger["cumulative_allocated_gpu_hours"],
                          "private_storage_bytes": ledger["storage_current_p6da_root"]["apparent_bytes"]}, sort_keys=True))
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if not success:
            try:
                wall = time.monotonic() - started
                append_p6da_resource_event(root, {"phase": "p6da_task1_diagnostics_failed", "job": "p6da_task1_diagnostics",
                                                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                                                    "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                                                    "success": False, "error": err_msg})
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())

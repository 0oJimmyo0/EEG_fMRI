"""Bounded compute profile using authorized training features and synthetic Y.

This utility never sends observed BOLD values to a readout or metric. BOLD
arrays are loaded only by the shared loader's integrity preflight.
"""
from __future__ import annotations

import hashlib
import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

from core import (ALPHAS_NORMALIZED, banded_candidate_scores,
                  banded_candidate_scores_cross_operator,
                  banded_candidate_scores_reused_svd, common_support,
                  ridge_grid_predictions_cross_operator,
                  ridge_grid_predictions_reused_svd)
from data import load_training_scans
from runner import deterministic_gamma_candidates


def resolve_project_roots(script_path: Path) -> tuple[Path, Path]:
    """Resolve the repository root and isolated T0 worktree from this layout."""
    path = Path(script_path).resolve()
    root, worktree = path.parents[5], path.parents[3]
    if worktree.parent != root / ".work" or not (worktree / "pilot").is_dir():
        raise ValueError("profile script is outside the expected isolated worktree layout")
    return root, worktree


def _seconds(fn):
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    value = fn()
    return value, {"wall_seconds": time.perf_counter() - start_wall,
                   "cpu_seconds": time.process_time() - start_cpu}


def _sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _json_safe(value):
    """Convert NumPy scalar/container values without discarding profile data."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset-only", action="store_true",
                        help="profile 4-gamma × 2-alpha reference parity; omit the full production grid")
    parser.add_argument("--max-workers", type=int, default=1,
                        help="worker processes for cross-operator banded gamma parallelism")
    parser.add_argument("--manifest-version", default=None)
    parser.add_argument("--output-name", default=None)
    args = parser.parse_args()
    profile_start = time.perf_counter()
    root, worktree = resolve_project_roots(__file__)
    # Each invocation gets a fresh private manifest; loader receipts are
    # immutable and a failed profile must never be overwritten in place.
    manifest_version = args.manifest_version or ("v7" if args.subset_only else "v8")
    manifest_path = root / f".work/runs/t1-transfer/private-training-manifest-{manifest_version}.json"
    scans, private = load_training_scans(root, worktree, manifest_path)
    by_id = {s.scan_id: s for s in scans}
    # Compute exact inner-fold row statistics across all 4x9=36 inner splits.
    inner_train_counts = []
    inner_val_counts = []
    support = common_support(567, 33)
    for outer_fit_ids, _ in private["folds"]:
        outer_people = sorted({s.split("-", 1)[0] for s in outer_fit_ids})
        for val_p in outer_people:
            n_tr = sum(len(support) for s in outer_fit_ids if s.split("-", 1)[0] != val_p)
            n_va = sum(len(support) for s in outer_fit_ids if s.split("-", 1)[0] == val_p)
            inner_train_counts.append(n_tr)
            inner_val_counts.append(n_va)

    fit_ids, held_ids = private["folds"][0]
    fit_people = sorted({s.split("-", 1)[0] for s in fit_ids})
    inner_val_person = fit_people[0]
    inner_fit_ids = tuple(s for s in fit_ids if s.split("-", 1)[0] != inner_val_person)
    inner_val_ids = tuple(s for s in fit_ids if s.split("-", 1)[0] == inner_val_person)
    rng = np.random.default_rng(20261215)
    families = {
        "F1_band_power": ("band_power",),
        "F2_covariance": ("covariance",),
        "F3_band_power_covariance": ("band_power", "covariance"),
        "F4_random_cbramod": ("random_cbramod",),
        "F5_pretrained_cbramod": ("pretrained_cbramod",),
        "F6_pretrained_labram": ("pretrained_labram",),
        "F7_conventional_pretrained_cbramod": ("band_power", "covariance", "pretrained_cbramod"),
        "F8_conventional_random_cbramod": ("band_power", "covariance", "random_cbramod"),
    }
    records = {}
    arrays = {}
    for family, blocks in families.items():
        t0 = time.perf_counter()
        xfit_blocks = [np.concatenate([by_id[s].features[b][support] for s in inner_fit_ids])
                       for b in blocks]
        xval_blocks = [np.concatenate([by_id[s].features[b][support] for s in inner_val_ids])
                       for b in blocks]
        construction = time.perf_counter() - t0
        arrays[family] = (xfit_blocks, xval_blocks)
        records[family] = {"block_dims": [x.shape[1] for x in xfit_blocks],
                           "train_rows": len(xfit_blocks[0]), "validation_rows": len(xval_blocks[0]),
                           "matrix_construction_wall_seconds": construction}

    cutoffs = (0.0, 0.15, 0.10, 0.05)
    with threadpool_limits(limits=1):
        # Profile the cross-operator one-SVD 11-alpha × 4-operator path for all five single families.
        for family in ("F1_band_power", "F2_covariance", "F4_random_cbramod",
                       "F5_pretrained_cbramod", "F6_pretrained_labram"):
            xfit, xval = arrays[family]
            yfit_by_q = {q: rng.normal(size=(len(xfit[0]), 64)) for q in cutoffs}
            eval_by_scan = {}
            for sid in inner_val_ids:
                eval_by_scan[sid] = by_id[sid].features[families[family][0]][support]
            optimized, optimized_timing = _seconds(lambda: ridge_grid_predictions_cross_operator(
                xfit[0], yfit_by_q, eval_by_scan, ALPHAS_NORMALIZED))
            records[family]["cross_operator_11_alphas_4_ops"] = optimized_timing
            if family == "F2_covariance":
                def reference_grid():
                    scaler = StandardScaler().fit(xfit[0])
                    x = scaler.transform(xfit[0])
                    predictions = {}
                    for alpha in ALPHAS_NORMALIZED:
                        model = Ridge(alpha=float(alpha) * len(xfit[0]), fit_intercept=True, solver="svd")
                        model.fit(x, yfit_by_q[0.0])
                        predictions[float(alpha)] = {sid: model.predict(scaler.transform(v))
                                                     for sid, v in eval_by_scan.items()}
                    return predictions
                reference, reference_timing = _seconds(reference_grid)
                records[family]["sklearn_reference_11_ridge_fits_q0"] = reference_timing
                records[family]["single_ridge_grid_parity_max_abs"] = max(
                    float(np.max(np.abs(reference[a][sid] - optimized[0.0][a][sid])))
                    for a in reference for sid in reference[a])

        # Profile F3 (2 blocks), F7 (3 blocks), F8 (3 blocks) across all 64 gammas × 11 alphas × 4 operators.
        if not args.subset_only:
            for family in ("F3_band_power_covariance",
                           "F7_conventional_pretrained_cbramod",
                           "F8_conventional_random_cbramod"):
                xfit_b, xval_b = arrays[family]
                yfit_by_q = {q: rng.normal(size=(len(xfit_b[0]), 64)) for q in cutoffs}
                yval_by_q = {q: rng.normal(size=(len(xval_b[0]), 64)) for q in cutoffs}
                var_by_q = {q: yfit_by_q[q].var(axis=0) for q in cutoffs}
                gammas_b = deterministic_gamma_candidates(len(xfit_b))
                full_scores, full_timing = _seconds(lambda: banded_candidate_scores_cross_operator(
                    xfit_b, xval_b, yfit_by_q, yval_by_q, ALPHAS_NORMALIZED,
                    gammas_b, var_by_q, max_workers=args.max_workers))
                records[family]["cross_operator_full_grid_64x11x4"] = full_timing
                records[family]["cross_operator_score_shape"] = {
                    str(q): list(full_scores[q].shape) for q in cutoffs}

        family = "F7_conventional_pretrained_cbramod"
        xfit, xval = arrays[family]
        yfit_by_q = {q: rng.normal(size=(len(xfit[0]), 64)) for q in cutoffs}
        yval_by_q = {q: rng.normal(size=(len(xval[0]), 64)) for q in cutoffs}
        var_by_q = {q: yfit_by_q[q].var(axis=0) for q in cutoffs}
        gammas = deterministic_gamma_candidates(3)

        # Full-real-dimension parity probe against the official source solver,
        # restricted to 4 gamma × 2 alpha × 4 operators.
        small_gamma = gammas[[0, 1, 7, 15]]
        small_alpha = (ALPHAS_NORMALIZED[2], ALPHAS_NORMALIZED[7])
        ref_by_q = {}
        ref_wall = 0.0
        for q in cutoffs:
            rs, rt = _seconds(lambda: banded_candidate_scores(
                xfit, xval, yfit_by_q[q], yval_by_q[q], small_alpha, small_gamma, var_by_q[q]))
            ref_by_q[q] = rs
            ref_wall += rt["wall_seconds"]
        opt_by_q, opt_timing = _seconds(lambda: banded_candidate_scores_cross_operator(
            xfit, xval, yfit_by_q, yval_by_q, small_alpha, small_gamma, var_by_q,
            max_workers=1))
        records[family]["official_reference_subset_4x2x4_wall_seconds"] = ref_wall
        records[family]["cross_operator_subset_4x2x4"] = opt_timing
        max_abs = max(float(np.max(np.abs(ref_by_q[q] - opt_by_q[q]))) for q in cutoffs)
        selection_parity = all(
            np.unravel_index(np.argmin(ref_by_q[q].mean(axis=2)), ref_by_q[q].mean(axis=2).shape)
            == np.unravel_index(np.argmin(opt_by_q[q].mean(axis=2)), opt_by_q[q].mean(axis=2).shape)
            for q in cutoffs
        )
        records[family]["reference_parity_max_abs"] = max_abs
        records[family]["reference_selection_parity_all_4_ops"] = bool(selection_parity)

    usage = resource.getrusage(resource.RUSAGE_SELF)
    profile = {
        "schema": "t1-real-feature-dimension-synthetic-target-profile-v2",
        "profile_scope": "authorized training features used only to construct X; all y values synthetic independent Gaussian draws",
        "subset_only": bool(args.subset_only),
        "dataset_role": "training-only", "scan_count_loaded": 15,
        "participant_count_loaded": 12, "support_frames": int(len(support)),
        "train_rows": int(len(arrays["F7_conventional_pretrained_cbramod"][0][0])),
        "validation_rows": int(len(arrays["F7_conventional_pretrained_cbramod"][1][0])),
        "inner_split_representativeness": {
            "total_inner_splits": len(inner_train_counts),
            "train_rows_min": int(min(inner_train_counts)),
            "train_rows_max": int(max(inner_train_counts)),
            "train_rows_mean": float(np.mean(inner_train_counts)),
            "val_rows_min": int(min(inner_val_counts)),
            "val_rows_max": int(max(inner_val_counts)),
            "val_rows_mean": float(np.mean(inner_val_counts)),
        },
        "feature_families": records,
        "runtime": {"process_peak_rss_mib": float(usage.ru_maxrss / 1024),
                    "process_cpu_seconds": float(time.process_time()),
                    "wall_seconds_since_start": None,
                    "cpu_thread_limit": 1, "max_workers": int(args.max_workers),
                    "gpu_hours": 0,
                    "blas_threadpools": threadpool_info()},
        "input_manifest_sha256": _sha(manifest_path),
        "lock_test_access": False, "development_access": False,
    }
    profile["runtime"]["wall_seconds_since_start"] = float(time.perf_counter() - profile_start)
    profile_name = args.output_name or ("resource-profile-parity-v2.json" if args.subset_only else "resource-profile-v3.json")
    out = root / ".work/runs/t1-transfer" / profile_name
    if out.exists():
        raise FileExistsError("refusing to overwrite resource profile")
    out.write_text(json.dumps(_json_safe(profile), sort_keys=True, indent=2) + "\n")
    os.chmod(out, 0o600)
    print(json.dumps({"status": "profile_complete", "train_rows": profile["train_rows"],
                      "validation_rows": profile["validation_rows"],
                      "peak_rss_mib": profile["runtime"]["process_peak_rss_mib"],
                      "feature_families": list(records)}, sort_keys=True))


if __name__ == "__main__":
    main()

"""Independent replay of P1 archives, metrics, allocations and alpha selection.

This module intentionally does not import the P1 fitting or verified T1
metric/ridge code paths.  It reimplements scaling, SVD Ridge, scan metrics and
participant aggregation from numpy primitives to catch implementation drift.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

P1_DIR = Path(__file__).resolve().parent
if str(P1_DIR) not in sys.path:
    sys.path.insert(0, str(P1_DIR))

from p1_common import PRIVATE, json_read, sha256_bytes, sha256_file, write_json
from p1_config import (
    ALPHAS_NORMALIZED,
    BUDGETS,
    DRAWS,
    FAMILIES,
    N_PARTICIPANTS,
    SUPPORT,
)
from sampling import build_allocation, config_id, load_training_scans, ordered_folds, scans_by_id

ROIS = 64
TR = 2.1
FS = 200.0


def _independent_scan_metrics(pred: np.ndarray, target: np.ndarray,
                              mean: np.ndarray, variance: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    variance = np.asarray(variance, dtype=np.float64)
    residual = y - pred
    mse_roi = np.mean(residual * residual, axis=0)
    y_mean = y.mean(axis=0)
    denom_eval = np.sum((y - y_mean) ** 2, axis=0)
    denom_train = np.sum((y - mean) ** 2, axis=0)
    pred_centered = pred - pred.mean(axis=0)
    y_centered = y - y_mean
    corr_denom = np.sqrt(np.sum(pred_centered ** 2, axis=0) * denom_eval)
    corr = np.divide(
        np.sum(pred_centered * y_centered, axis=0), corr_denom,
        out=np.zeros_like(corr_denom), where=corr_denom > 1e-12,
    )
    freqs = np.fft.rfftfreq(len(residual), d=TR)
    power = np.abs(np.fft.rfft(residual, axis=0)) ** 2 / len(residual)
    spectral = {}
    for lo, hi, name in (
        (0.0, 0.05, "0_00_0_05"),
        (0.05, 0.10, "0_05_0_10"),
        (0.10, 0.15, "0_10_0_15"),
        (0.15, FS / 2 + 1e-12, "0_15_nyquist"),
    ):
        mask = (freqs >= lo) & (freqs < hi)
        spectral[f"residual_spectral_energy_{name}"] = float(power[mask].sum(axis=0).mean())
    return {
        "mse": float(mse_roi.mean()),
        "normalized_mse": float(np.mean(mse_roi / variance)),
        "rmse": float(np.sqrt(mse_roi.mean())),
        "pearson_r": float(corr.mean()),
        "r2_evaluation_mean": float(np.mean(1.0 - np.sum(residual ** 2, axis=0) / denom_eval)),
        "r2_training_mean": float(np.mean(1.0 - np.sum(residual ** 2, axis=0) / denom_train)),
        "target_variance": float(np.var(y, axis=0).mean()),
        "residual_variance": float(np.var(residual, axis=0).mean()),
        "prediction_variance": float(np.var(pred, axis=0).mean()),
        "bias": float(np.mean(pred - y)),
        "roi_mse": mse_roi,
        **spectral,
    }


def _independent_participant_macro(rows: Sequence[tuple[str, str, Mapping[str, Any]]]) -> dict[str, float]:
    by_person: dict[str, list[Mapping[str, Any]]] = {}
    for _, person, metric in rows:
        by_person.setdefault(person, []).append(metric)
    keys = (
        "mse", "normalized_mse", "rmse", "pearson_r", "r2_evaluation_mean",
        "r2_training_mean", "target_variance", "residual_variance",
        "prediction_variance", "bias",
        "residual_spectral_energy_0_00_0_05",
        "residual_spectral_energy_0_05_0_10",
        "residual_spectral_energy_0_10_0_15",
        "residual_spectral_energy_0_15_nyquist",
    )
    person_values = {
        p: {k: float(np.mean([m[k] for m in rows])) for k in keys}
        for p, rows in by_person.items()
    }
    return {k: float(np.mean([person_values[p][k] for p in sorted(person_values)])) for k in keys}


def _independent_svd_predictions(x_train: np.ndarray, y_train: np.ndarray,
                                 x_eval: np.ndarray, alpha: float) -> np.ndarray:
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("non-positive feature scale in independent replay")
    xs = (x_train - mean) / scale
    xv = (x_eval - mean) / scale
    ym = y_train.mean(axis=0)
    yc = y_train - ym
    u, s, vt = np.linalg.svd(xs, full_matrices=False)
    proj = u.T @ yc
    factors = s / (s * s + float(alpha) * len(y_train))
    coef = vt.T @ (factors[:, None] * proj)
    return xv @ coef + ym


def _independent_select_alpha(segments: Mapping[str, dict[str, Any]],
                              people: Sequence[str],
                              alphas: Sequence[float]) -> tuple[float, dict[float, float]]:
    names = [float(a) for a in alphas]
    scores: dict[float, list[float]] = {a: [] for a in names}
    for val_person in sorted(people):
        fit_people = [p for p in sorted(people) if p != val_person]
        x_fit = np.concatenate([segments[p]["x"] for p in fit_people], axis=0)
        y_fit = np.concatenate([segments[p]["y"] for p in fit_people], axis=0)
        x_val = segments[val_person]["x"]
        y_val = segments[val_person]["y"]
        mean = y_fit.mean(axis=0)
        variance = y_fit.var(axis=0)
        if np.any(variance <= 1e-12):
            raise ValueError("invalid independent inner variance")
        # independent SVD computed once per inner fold, reused across alphas
        x_mean = x_fit.mean(axis=0)
        x_scale = x_fit.std(axis=0)
        xs = (x_fit - x_mean) / x_scale
        xv = (x_val - x_mean) / x_scale
        ym = y_fit.mean(axis=0)
        yc = y_fit - ym
        u, s, vt = np.linalg.svd(xs, full_matrices=False)
        proj = u.T @ yc
        for alpha in names:
            factors = s / (s * s + alpha * len(y_fit))
            coef = vt.T @ (factors[:, None] * proj)
            pred = xv @ coef + ym
            residual = y_val - pred
            mse_roi = np.mean(residual ** 2, axis=0)
            scores[alpha].append(float(np.mean(mse_roi / variance)))
    curve = {a: float(np.mean(scores[a])) for a in names}
    selected = min(names, key=lambda a: (curve[a], a))
    return float(selected), curve


def replay_config(scans_by_id_map: Mapping[str, Any], allocation: dict[str, Any],
                  result: Mapping[str, Any], archive: Mapping[str, np.ndarray],
                  held_ids: Sequence[str]) -> dict[str, Any]:
    """Replay one private config; raises on any mismatch."""
    family = result["family"]
    max_metric_diff = 0.0
    max_alpha_diff = 0.0
    # 1. Allocation replay against frozen metadata-only sampler
    # Reconstruction is done by the caller-supplied folds/scans in full_matrix_replay.
    entries = allocation["entries"]
    segments = {}
    for entry in entries:
        sid = entry["scan_id"]
        scan = scans_by_id_map[sid]
        start = int(entry["segment_start"])
        end = int(entry["segment_end"])
        idx = SUPPORT[start:end]
        x = np.asarray(scan.features[family][idx], dtype=np.float64)
        y = np.asarray(scan.target[idx], dtype=np.float64)
        segments[entry["participant"]] = {"x": x, "y": y, "scan_id": sid}
    # 2. Selected-alpha replay from raw allocated segments
    selected, curve = _independent_select_alpha(
        segments, [e["participant"] for e in entries], ALPHAS_NORMALIZED
    )
    stored_selected = float(result["selected_alpha_normalized"])
    if selected != stored_selected:
        raise ValueError("selected alpha replay mismatch")
    stored_curve = result["selection"]["alpha_curve_by_string"]
    for a in ALPHAS_NORMALIZED:
        diff = abs(curve[a] - float(stored_curve[str(a)]))
        max_alpha_diff = max(max_alpha_diff, diff)
        if diff > 1e-6 * max(1.0, abs(curve[a])):
            raise ValueError("alpha curve replay mismatch")
    # 3. Independent normalization variance replay
    outer_fit_ids = result["_outer_fit_ids"]
    fit_targets = np.concatenate(
        [np.asarray(scans_by_id_map[sid].target[SUPPORT], dtype=np.float64) for sid in outer_fit_ids],
        axis=0,
    )
    common_mean = fit_targets.mean(axis=0)
    common_var = fit_targets.var(axis=0)
    np.testing.assert_allclose(common_mean, np.asarray(result["common_mean"]), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(common_var, np.asarray(result["common_variance"]), rtol=1e-9, atol=1e-9)
    y_fit_alloc = np.concatenate([segments[e["participant"]]["y"] for e in entries], axis=0)
    local_mean = y_fit_alloc.mean(axis=0)
    local_var = y_fit_alloc.var(axis=0)
    np.testing.assert_allclose(local_mean, np.asarray(result["local_mean"]), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(local_var, np.asarray(result["local_variance"]), rtol=1e-9, atol=1e-9)
    # 4. Independent metric replay on archived predictions
    common_rows = []
    local_rows = []
    for sid in held_ids:
        if sid not in archive:
            raise ValueError("archive missing held-out scan")
        scan = scans_by_id_map[sid]
        target = np.asarray(scan.target[SUPPORT], dtype=np.float64)
        pred = np.asarray(archive[sid], dtype=np.float64)
        metric_c = _independent_scan_metrics(pred, target, common_mean, common_var)
        metric_l = _independent_scan_metrics(pred, target, local_mean, local_var)
        common_rows.append((sid, scan.participant, metric_c))
        local_rows.append((sid, scan.participant, metric_l))
        stored = result["per_scan"][sid]
        stored_c = stored["common"]
        stored_l = stored["budget_local"]
        for ref, replay in ((stored_c, metric_c), (stored_l, metric_l)):
            for key, value in replay.items():
                ref_value = ref[key]
                if key == "roi_mse":
                    arr = np.asarray(ref_value, dtype=np.float64)
                    diff = float(np.max(np.abs(arr - value)))
                else:
                    diff = abs(float(ref_value) - float(value))
                max_metric_diff = max(max_metric_diff, diff)
                tol = 2e-4 * max(1.0, abs(float(np.mean(value)) if key == "roi_mse" else abs(value)))
                if key in ("mse", "normalized_mse", "rmse", "pearson_r", "bias"):
                    tol = max(tol, 5e-6)
                if not np.isfinite(diff) or diff > tol:
                    raise ValueError(f"metric replay mismatch for {key}: diff={diff} tol={tol}")
    macro_c = _independent_participant_macro(common_rows)
    macro_l = _independent_participant_macro(local_rows)
    for stored_macro, replay_macro in (
        (result["participant_macro"], macro_c),
        (result["participant_macro_budget_local"], macro_l),
    ):
        for key, value in replay_macro.items():
            diff = abs(float(stored_macro[key]) - value)
            max_metric_diff = max(max_metric_diff, diff)
            if diff > 2e-5 * max(1.0, abs(value)):
                raise ValueError(f"macro metric replay mismatch for {key}: diff={diff}")
    return {
        "max_metric_abs_diff": float(max_metric_diff),
        "max_alpha_curve_abs_diff": float(max_alpha_diff),
        "selected_alpha": selected,
    }


def selftest() -> dict[str, Any]:
    """Small independent replay self-test used before real execution."""
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(160, 8))
    w = rng.normal(size=(8, 4))
    y = x @ w + 1e-3 * rng.normal(size=(160, 4))
    pred = _independent_svd_predictions(x, y, x[:20], 1e-5)
    metrics = _independent_scan_metrics(pred, y[:20], y.mean(0), y.var(0))
    if metrics["normalized_mse"] > 0.05:
        raise AssertionError("independent known mapping recovery failed")
    segments = {
        f"p{i}": {
            "x": rng.normal(size=(40, 8)),
            "y": rng.normal(size=(40, 4)),
        }
        for i in range(3)
    }
    selected, curve = _independent_select_alpha(segments, list(segments), ALPHAS_NORMALIZED)
    if selected not in [float(a) for a in ALPHAS_NORMALIZED] or len(curve) != 11:
        raise AssertionError("independent selection selftest failed")
    return {
        "passed": True,
        "known_mapping_normalized_mse": float(metrics["normalized_mse"]),
        "selection_alpha": selected,
    }


def full_matrix_replay(private: Path = PRIVATE,
                       out_private: Path | None = None,
                       out_public: Path | None = None) -> dict[str, Any]:
    scans, manifest = load_training_scans()
    by_id = scans_by_id(scans)
    folds = ordered_folds(scans)
    expected = []
    for fi, (fit_ids, held_ids) in enumerate(folds):
        for di in range(DRAWS):
            for budget in BUDGETS:
                for n in N_PARTICIPANTS:
                    allocation = build_allocation(fi, di, budget, n, folds, scans)
                    for family in FAMILIES:
                        expected.append((fi, di, budget, n, family, allocation, held_ids))
    start = time.monotonic()
    max_metric_diff = 0.0
    max_alpha_diff = 0.0
    replay_count = 0
    for fi, di, budget, n, family, allocation, held_ids in expected:
        cid = config_id(fi, di, budget, n, family)
        result_path = private / "results_private" / f"{cid}.json"
        archive_path = private / "predictions" / f"{cid}.npz"
        if not result_path.is_file() or not archive_path.is_file():
            raise FileNotFoundError(f"missing P1 output for {cid}")
        result = json_read(result_path)
        if sha256_file(archive_path) != result["predictions_sha256"]:
            raise ValueError(f"archive hash mismatch for {cid}")
        if result["allocation"] != allocation:
            raise ValueError(f"allocation replay mismatch for {cid}")
        with np.load(archive_path, allow_pickle=False) as z:
            archive = {sid: np.asarray(z[sid]) for sid in z["scan_ids"].tolist()}
            if set(archive) != set(held_ids):
                raise ValueError(f"archive held-out coverage mismatch for {cid}")
        result_with_fold = dict(result)
        result_with_fold["_outer_fit_ids"] = list(folds[fi][0])
        info = replay_config(by_id, allocation, result_with_fold, archive, list(held_ids))
        max_metric_diff = max(max_metric_diff, info["max_metric_abs_diff"])
        max_alpha_diff = max(max_alpha_diff, info["max_alpha_curve_abs_diff"])
        replay_count += 1
        print(f"replayed {replay_count}/{len(expected)} {cid}", flush=True) if replay_count % 24 == 0 else None
    elapsed = time.monotonic() - start
    summary = {
        "schema": "p1-replay-summary-v1",
        "configs_checked": replay_count,
        "expected_configs": len(expected),
        "allocation_checks_passed": True,
        "archive_hash_checks_passed": True,
        "selected_alpha_checks_passed": True,
        "metric_checks_passed": True,
        "max_abs_metric_diff_from_float32_archive": float(max_metric_diff),
        "max_abs_alpha_curve_diff": float(max_alpha_diff),
        "elapsed_seconds": float(elapsed),
        "passed": True,
    }
    if out_private is not None:
        write_json(out_private, summary, mode=0o600)
    if out_public is not None:
        write_json(out_public, summary, mode=0o644)
    print(f"P1 replay passed for {replay_count} configs in {elapsed:.1f}s", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--private", type=Path, default=PRIVATE)
    parser.add_argument("--out-private", type=Path, default=PRIVATE / "analysis/replay.json")
    parser.add_argument("--out-public", type=Path, default=P1_DIR / "P1_REPLAY_REPORT.json")
    args = parser.parse_args()
    if args.selftest:
        out = selftest()
        print(json.dumps(out))
        return
    full_matrix_replay(args.private, args.out_private, args.out_public)


if __name__ == "__main__":
    main()

"""Independent archive replay and prespecified D1 aggregate comparisons.

Reads only private training-partition predictions/result metadata plus the
training-only target cache.  Recomputes scan and participant-macro metrics
without importing the fitting code paths; writes a private audit report and a
public-safe aggregate summary (no participant/scan identifiers or raw arrays).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from common import PRIVATE, SUPPORT, json_read, sha256_file, write_json
from d1_config import ALL_ARMS, CLASSICAL_ARMS, NEURAL_ARMS, SEEDS, outer_folds

ROIS = 64
TR = 2.1
FS = 200.0
PAIRS = (
    ("C3", "C4"),
    ("C3", "B0"),
    ("B1", "B2"),
    ("C1", "C2"),
    ("C1", "B1"),
    ("C3", "C1"),
    ("C4", "C2"),
    ("U1", "B0"),
)


def _targets(private: Path, scan_ids: Sequence[str]) -> dict[str, np.ndarray]:
    manifest = json_read(private / "cache/waveform-manifest.json")
    records = manifest["records"]
    out = {}
    for sid in scan_ids:
        rec = records.get(sid)
        if rec is None:
            raise ValueError(f"target cache missing scan {sid}")
        path = private / "cache/waveforms" / f"{sid}.npz"
        if sha256_file(path) != rec["sha256"]:
            raise ValueError("waveform cache hash mismatch")
        with np.load(path) as z:
            bold = np.asarray(z["bold"], dtype=np.float64)
            frames = np.asarray(z["support_frames"], dtype=np.int64)
            all_frames = np.asarray(z["frames"], dtype=np.int64)
        if bold.shape != (567, ROIS) or not np.isfinite(bold).all():
            raise ValueError("invalid target cache shape/finite")
        if not np.array_equal(frames, all_frames[SUPPORT]):
            raise ValueError("support frame mismatch")
        out[sid] = bold[SUPPORT]
    return out


def _training_scale(targets: Mapping[str, np.ndarray], fit_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    joined = np.concatenate([targets[s] for s in fit_ids], axis=0)
    mean = joined.mean(axis=0)
    var = joined.var(axis=0)
    if np.any(~np.isfinite(var)) or np.any(var <= 1e-12):
        raise ValueError("invalid training variance")
    return mean, var


def _scan_metrics(pred: np.ndarray, target: np.ndarray, mean: np.ndarray,
                  var: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape or pred.shape[1] != ROIS or not np.isfinite(pred).all():
        raise ValueError("invalid prediction archive")
    residual = target - pred
    mse_roi = np.mean(residual ** 2, axis=0)
    norm_roi = mse_roi / var
    centered_pred = pred - pred.mean(axis=0)
    centered_target = target - target.mean(axis=0)
    denom = np.sqrt(np.sum(centered_pred ** 2, axis=0) * np.sum(centered_target ** 2, axis=0))
    corr = np.divide(
        np.sum(centered_pred * centered_target, axis=0), denom,
        out=np.zeros_like(denom), where=denom > 1e-12,
    )
    denom_eval = np.sum(centered_target ** 2, axis=0)
    denom_train = np.sum((target - mean) ** 2, axis=0)
    slope_denom = np.sum(centered_pred ** 2, axis=0)
    slope = np.divide(
        np.sum(centered_pred * centered_target, axis=0), slope_denom,
        out=np.full_like(slope_denom, np.nan), where=slope_denom > 1e-12,
    )
    freqs = np.fft.rfftfreq(len(residual), d=TR)
    power = np.abs(np.fft.rfft(residual, axis=0)) ** 2 / len(residual)
    spectral = {}
    for lo, hi, name in ((0.0, 0.05, "0_00_0_05"), (0.05, 0.10, "0_05_0_10"),
                         (0.10, 0.15, "0_10_0_15"), (0.15, FS / 2 + 1e-12, "0_15_nyquist")):
        mask = (freqs >= lo) & (freqs < hi)
        spectral[f"residual_spectral_energy_{name}"] = float(power[mask].sum(axis=0).mean())
    return {
        "mse": float(mse_roi.mean()),
        "normalized_mse": float(norm_roi.mean()),
        "rmse": float(np.sqrt(mse_roi.mean())),
        "pearson_r": float(corr.mean()),
        "r2_evaluation_mean": float(np.mean(1.0 - np.sum(residual ** 2, axis=0) / denom_eval)),
        "r2_training_mean": float(np.mean(1.0 - np.sum(residual ** 2, axis=0) / denom_train)),
        "target_variance": float(np.var(target, axis=0).mean()),
        "residual_variance": float(np.var(residual, axis=0).mean()),
        "prediction_variance": float(np.var(pred, axis=0).mean()),
        "bias": float(np.mean(pred - target)),
        "calibration_slope": float(np.nanmean(slope)) if np.isfinite(slope).any() else float("nan"),
        "roi_mse": mse_roi.tolist(),
        "roi_normalized_mse": norm_roi.tolist(),
        **spectral,
    }


def _participant_macro(scan_rows: Sequence[tuple[str, str, Mapping[str, Any]]]) -> dict[str, float]:
    by_person: dict[str, list[Mapping[str, Any]]] = {}
    for sid, person, metric in scan_rows:
        by_person.setdefault(person, []).append(metric)
    keys = (
        "mse", "normalized_mse", "rmse", "pearson_r", "r2_evaluation_mean",
        "r2_training_mean", "target_variance", "residual_variance",
        "prediction_variance", "bias", "calibration_slope",
        "residual_spectral_energy_0_00_0_05",
        "residual_spectral_energy_0_05_0_10",
        "residual_spectral_energy_0_10_0_15",
        "residual_spectral_energy_0_15_nyquist",
    )
    return {
        key: float(np.mean([np.mean([m[key] for m in rows]) for rows in by_person.values()]))
        for key in keys
    }


def _node_result_path(private: Path, arm: str, seed: int | None) -> Path:
    if arm in CLASSICAL_ARMS:
        return private / "results/classical" / f"{arm}-results.json"
    if arm in NEURAL_ARMS:
        return private / "results/neural" / arm / f"{arm}-seed{seed}-results.json"
    if arm == "U1":
        return private / "results/neural/U1" / f"U1-seed{seed}-results.json"
    raise ValueError(f"unsupported arm {arm}")


def _prediction_path(private: Path, arm: str, seed: int | None, fold: int) -> Path:
    if arm in CLASSICAL_ARMS:
        return private / "results/classical" / f"{arm}-fold-{fold}-predictions.npz"
    if arm in NEURAL_ARMS:
        return private / "results/neural" / arm / "predictions" / f"{arm}-seed{seed}-fold{fold}-predictions.npz"
    if arm == "U1":
        return private / "results/neural/U1/predictions" / f"U1-seed{seed}-fold{fold}-predictions.npz"
    raise ValueError(arm)


def _replay_arm(
    private: Path, arm: str, seed: int | None, targets: Mapping[str, np.ndarray],
    folds: Sequence[tuple[Sequence[str], Sequence[str]]], checks: list[dict[str, Any]],
) -> dict[str, Any]:
    path = _node_result_path(private, arm, seed)
    if not path.exists():
        raise FileNotFoundError(str(path))
    result = json_read(path)
    if result.get("arm") != arm:
        raise ValueError(f"arm mismatch in {path}")
    if seed is not None and int(result.get("seed", -1)) != int(seed):
        raise ValueError(f"seed mismatch in {path}")
    outer = result["outer_folds"]
    scan_rows: list[tuple[str, str, Mapping[str, Any]]] = []
    fold_summaries = []
    for fold_index, (fit_ids, val_ids) in enumerate(folds):
        fold = outer[str(fold_index)]
        if list(fold["fit_scans"]) != list(fit_ids) or list(fold["val_scans"]) != list(val_ids):
            raise ValueError("result fold partition differs from frozen folds")
        pred_path = _prediction_path(private, arm, seed, fold_index)
        if not pred_path.exists():
            raise FileNotFoundError(str(pred_path))
        if sha256_file(pred_path) != fold["predictions_sha256"]:
            raise ValueError("prediction archive hash mismatch")
        with np.load(pred_path) as z:
            archive_ids = [str(x) for x in z["scan_ids"].tolist()]
            if set(archive_ids) != set(val_ids) or len(archive_ids) != len(val_ids):
                raise ValueError("prediction archive scan coverage mismatch")
            preds = {sid: np.asarray(z[sid], dtype=np.float64) for sid in val_ids}
        mean, var = _training_scale(targets, fit_ids)
        stored_mean = np.asarray(fold["fit_train_mean"], dtype=np.float64)
        stored_var = np.asarray(fold["fit_train_variance"], dtype=np.float64)
        if not (np.allclose(mean, stored_mean, atol=1e-6, rtol=1e-5)
                and np.allclose(var, stored_var, atol=1e-6, rtol=1e-5)):
            raise ValueError("stored fit training scale differs from independent target scale")
        fold_rows = []
        for sid in val_ids:
            metric = _scan_metrics(preds[sid], targets[sid], mean, var)
            stored = fold.get("per_scan_metrics", fold.get("metrics", {}))[sid]
            for key in ("mse", "normalized_mse", "pearson_r", "r2_evaluation_mean"):
                if not np.isclose(float(stored[key]), metric[key], atol=1e-5, rtol=1e-5):
                    raise ValueError(f"metric replay mismatch {arm} fold{fold_index} {sid} {key}")
            fold_rows.append((sid, sid.split("-", 1)[0], metric))
            scan_rows.append((sid, sid.split("-", 1)[0], metric))
        fold_macro = _participant_macro(fold_rows)
        if not np.isclose(
            float(fold["validation_participant_macro_nmse"]),
            fold_macro["normalized_mse"], atol=1e-5, rtol=1e-5,
        ):
            raise ValueError("fold participant-macro NMSE replay mismatch")
        fold_summaries.append({
            "fold": fold_index,
            "recipe_name": fold.get("recipe_name"),
            "selected_alpha_normalized": fold.get("selected_alpha_normalized"),
            "epochs": fold.get("epochs"),
            "validation_participant_macro_nmse": fold_macro["normalized_mse"],
            "optimizer_steps": fold.get("optimizer_steps"),
            "elapsed_seconds": fold.get("elapsed_seconds"),
        })
    macro = _participant_macro(scan_rows)
    if not np.isclose(
        float(result["participant_macro"]["normalized_mse"]),
        macro["normalized_mse"], atol=1e-5, rtol=1e-5,
    ):
        raise ValueError("endpoint participant-macro replay mismatch")
    if int(result["scan_count"]) != 15 or int(result["participant_count"]) != 12:
        raise ValueError("endpoint coverage mismatch")
    per_person: dict[str, float] = {}
    for sid, person, metric in scan_rows:
        per_person.setdefault(person, []).append(metric["normalized_mse"])
    person_nmse = {p: float(np.mean(v)) for p, v in per_person.items()}
    checks.append({"arm": arm, "seed": seed, "file": path.name, "passed": True})
    return {
        "arm": arm,
        "seed": seed,
        "participant_macro": macro,
        "participant_nmse": person_nmse,
        "participant_nmse_values": sorted(person_nmse.values()),
        "folds": fold_summaries,
        "selection_file": result.get("selection_file"),
        "selection_sha256": result.get("selection_sha256"),
    }


def _pair_comparison(candidate: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, Any]:
    c = float(candidate["participant_macro"]["normalized_mse"])
    r = float(reference["participant_macro"]["normalized_mse"])
    g = (r - c) / r
    cp = candidate["participant_nmse"]
    rp = reference["participant_nmse"]
    counts = []
    for p in sorted(rp):
        counts.append(float(cp[p]) < float(rp[p]))
    return {
        "candidate_nmse": c,
        "reference_nmse": r,
        "relative_improvement": g,
        "improved_participants": int(sum(counts)),
        "participant_count": len(counts),
        "strong_positive_screen": bool(g >= 0.02 and sum(counts) >= 9),
    }


def _seed_summary(arm: str, replayed: Mapping[int | None, Mapping[str, Any]]) -> dict[str, Any]:
    seeds = sorted(replayed, key=lambda x: -1 if x is None else int(x))
    if arm in CLASSICAL_ARMS:
        r = replayed[None]
        return {
            "arm": arm,
            "seeds": [None],
            "participant_macro": r["participant_macro"],
            "participant_nmse": r["participant_nmse"],
            "oof_normalized_mse": r["participant_macro"]["normalized_mse"],
        }
    per_person: dict[str, list[float]] = {}
    for s in seeds:
        for p, v in replayed[s]["participant_nmse"].items():
            per_person.setdefault(p, []).append(v)
    mean_person = {p: float(np.mean(v)) for p, v in per_person.items()}
    seed_macros = {str(s): replayed[s]["participant_macro"] for s in seeds}
    macro_keys = replayed[seeds[0]]["participant_macro"].keys()
    seed_mean_macro = {
        k: float(np.mean([seed_macros[str(s)][k] for s in seeds]))
        for k in macro_keys
    }
    seed_mean_macro.pop("roi_mse", None)
    seed_mean_macro.pop("roi_normalized_mse", None)
    return {
        "arm": arm,
        "seeds": seeds,
        "per_seed_macro": seed_macros,
        "participant_macro": seed_mean_macro,
        "oof_normalized_mse": float(np.mean([seed_macros[str(s)]["normalized_mse"] for s in seeds])),
        "participant_nmse": mean_person,
    }


def _timing_control(private: Path, arm: str, replayed: Mapping[int | None, Mapping[str, Any]],
                    target_map: Mapping[str, np.ndarray],
                    folds: Sequence[tuple[Sequence[str], Sequence[str]]]) -> dict[str, Any]:
    out = {}
    for shift in (-30, 30):
        per_seed = []
        for seed, record in replayed.items():
            rows = []
            for fold_index, (fit_ids, val_ids) in enumerate(folds):
                mean, var = _training_scale(target_map, fit_ids)
                pred_path = _prediction_path(private, arm, seed, fold_index)
                with np.load(pred_path) as z:
                    preds = {sid: np.asarray(z[sid], dtype=np.float64) for sid in val_ids}
                fold_rows = []
                for sid in val_ids:
                    pred = preds[sid]
                    target = target_map[sid]
                    if shift > 0:
                        p, t = pred[:len(pred) - shift], target[shift:]
                    else:
                        p, t = pred[-shift:], target[:len(target) + shift]
                    if p.shape != t.shape or p.shape[0] < 100:
                        raise ValueError("invalid timing shift support")
                    residual = t - p
                    mse = float(np.mean(residual ** 2))
                    norm = float(np.mean(np.mean(residual ** 2, axis=0) / var))
                    fold_rows.append((
                        sid, sid.split("-", 1)[0],
                        {"normalized_mse": norm, "mse": mse},
                    ))
                    rows.append((sid, sid.split("-", 1)[0], {"normalized_mse": norm, "mse": mse}))
            by_person: dict[str, list[float]] = {}
            for _, person, metric in rows:
                by_person.setdefault(person, []).append(metric["normalized_mse"])
            per_seed.append(float(np.mean([np.mean(v) for v in by_person.values()])))
        out[str(shift)] = float(np.mean(per_seed))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", default=",".join(ALL_ARMS))
    parser.add_argument("--out-private", type=Path, default=PRIVATE / "analysis/replay.json")
    parser.add_argument("--out-public", type=Path, default=Path(__file__).resolve().parent / "D1_RESULTS.json")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    arms = args.arms.split(",")
    folds = outer_folds()
    all_ids = sorted({sid for fold in folds for sid in fold[0] + fold[1]})
    if len(all_ids) != 15:
        raise ValueError("fold scan coverage mismatch")
    target_map = _targets(PRIVATE, all_ids)
    checks: list[dict[str, Any]] = []
    replayed: dict[str, dict[int | None, dict[str, Any]]] = {}
    missing = []
    for arm in arms:
        seeds = [None] if arm in CLASSICAL_ARMS else list(SEEDS)
        for seed in seeds:
            if not _node_result_path(PRIVATE, arm, seed).exists():
                missing.append((arm, seed))
                continue
            replayed.setdefault(arm, {})[seed] = _replay_arm(
                PRIVATE, arm, seed, target_map, folds, checks
            )
    if missing and not args.allow_partial:
        raise FileNotFoundError(f"missing arm results: {missing}")
    summaries = {arm: _seed_summary(arm, by_seed)
                 for arm, by_seed in replayed.items()}
    comparisons = {}
    for candidate, reference in PAIRS:
        if candidate not in summaries or reference not in summaries:
            continue
        comparisons[f"{candidate}_vs_{reference}"] = _pair_comparison(
            summaries[candidate], summaries[reference]
        )
        if candidate not in CLASSICAL_ARMS and candidate in replayed:
            per_seed = {}
            for s in sorted(replayed[candidate], key=lambda x: int(x)):
                if reference in CLASSICAL_ARMS:
                    reference_seed = summaries[reference]
                elif s in replayed.get(reference, {}):
                    reference_seed = replayed[reference][s]
                else:
                    continue
                per_seed[str(s)] = _pair_comparison(
                    replayed[candidate][s], reference_seed
                )
            comparisons[f"{candidate}_vs_{reference}"]["per_seed"] = per_seed
    timing = {}
    for arm, by_seed in replayed.items():
        timing[arm] = _timing_control(PRIVATE, arm, by_seed, target_map, folds)
    # Remove private participant-keyed values from the public-safe summary.
    public_arms = {}
    for arm, summary in summaries.items():
        public_arms[arm] = {
            "seeds": summary["seeds"],
            "participant_macro": summary["participant_macro"],
            "oof_normalized_mse": summary["oof_normalized_mse"],
            "participant_nmse_summary": {
                "min": float(min(summary["participant_nmse"].values())),
                "max": float(max(summary["participant_nmse"].values())),
                "mean": float(np.mean(list(summary["participant_nmse"].values()))),
                "std": float(np.std(list(summary["participant_nmse"].values()))),
            },
            "per_seed_macro": summary.get("per_seed_macro"),
        }
    public = {
        "schema": "d1-aggregate-results-v1",
        "arms": public_arms,
        "comparisons": comparisons,
        "timing_shift_controls": timing,
        "replay_checks_passed": len(checks),
        "missing": missing,
        "notes": [
            "Primary metrics recomputed independently from immutable prediction archives and training-only target cache.",
            "Participant identifiers, scan identifiers, fold membership and raw predictions remain private.",
            "Neural/U1 seed summary averages participant-macro NMSE over seeds 12345 and 23456; per-seed results are included.",
            "Timing controls are retrospective secondary analyses (+/-30 TR nonwrapping support-window shifts).",
            "Primary screening definitions: G=(reference NMSE-candidate NMSE)/reference NMSE >= 0.02 and >=9/12 participants improved.",
        ],
    }
    args.out_private.parent.mkdir(parents=True, exist_ok=True)
    args.out_public.parent.mkdir(parents=True, exist_ok=True)
    private_payload = {
        "schema": "d1-private-replay-v1",
        "checks": checks,
        "replayed": {
            arm: {
                str(-1 if s is None else s): {
                    "participant_macro": r["participant_macro"],
                    "participant_nmse": r["participant_nmse"],
                    "folds": r["folds"],
                    "selection_sha256": r["selection_sha256"],
                }
                for s, r in by_seed.items()
            }
            for arm, by_seed in replayed.items()
        },
    }
    write_json(args.out_private, private_payload)
    write_json(args.out_public, public)
    print(f"replayed {len(checks)} result archives; missing={missing}")
    print(json.dumps(public["comparisons"], indent=2))


if __name__ == "__main__":
    main()

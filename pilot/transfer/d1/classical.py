"""Matched classical Ridge references B0/B1/B2 for D1."""
from __future__ import annotations

import argparse
from pathlib import Path
import uuid

import numpy as np

from common import (
    PRIVATE,
    ROOT,
    SUPPORT,
    json_read,
    participant_macro_nmse,
    sha256_file,
    t1_modules,
    write_json,
)
from d1_config import ALPHAS_NORMALIZED, CLASSICAL_ARMS, FAMILY, inner_three_folds, outer_folds


def load_t1_training_scans():
    t1_core, t1_data = t1_modules()
    manifest_path = PRIVATE / "private-training-manifest.json"
    temporary = manifest_path.with_name(f".recheck-{uuid.uuid4().hex}.json")
    scans, manifest = t1_data.load_training_scans(
        ROOT, Path(__file__).resolve().parents[3], temporary
    )
    if manifest_path.exists():
        existing = json_read(manifest_path)
        if existing.get("records") != manifest.get("records"):
            temporary.unlink(missing_ok=True)
            raise ValueError("existing D1 private manifest differs from revalidated features")
        temporary.unlink(missing_ok=True)
    else:
        temporary.replace(manifest_path)
    return scans, manifest


def _targets(scans):
    return {s.scan_id: np.asarray(s.target, dtype=np.float64) for s in scans}


def _fit_predict(fit_scans, val_scans, family, alpha, t1_core):
    x_fit = np.concatenate([s.features[family][SUPPORT] for s in fit_scans])
    y_fit = np.concatenate([s.target[SUPPORT] for s in fit_scans])
    preds = {}
    for scan in val_scans:
        preds[scan.scan_id] = t1_core.fit_single_ridge(
            x_fit, y_fit, scan.features[family][SUPPORT], alpha
        )
    return preds


def run_arm(arm: str, scans, t1_core, out_dir: Path):
    family = FAMILY[arm]
    by_id = {s.scan_id: s for s in scans}
    folds = outer_folds()
    records = {}
    scan_rows = []
    for fold_index, (fit_ids, val_ids) in enumerate(folds):
        fit_scans = [by_id[s] for s in fit_ids]
        val_scans = [by_id[s] for s in val_ids]
        # Revised matched neural/classical protocol: deterministic three-fold
        # participant-grouped inner selection (same partitions as neural arms).
        inner_folds = inner_three_folds(fit_ids)
        inner_scores = {float(a): [] for a in ALPHAS_NORMALIZED}
        for inner_fit_ids, inner_val_ids in inner_folds:
            inner_fit = [by_id[s] for s in inner_fit_ids]
            inner_val = [by_id[s] for s in inner_val_ids]
            mean_in, var_in = t1_core.training_scale([s.target for s in inner_fit], SUPPORT)
            xfit = np.concatenate([s.features[family][SUPPORT] for s in inner_fit])
            yfit = np.concatenate([s.target[SUPPORT] for s in inner_fit])
            xeval = {s.scan_id: s.features[family][SUPPORT] for s in inner_val}
            grid = t1_core.ridge_grid_predictions_reused_svd(
                xfit, yfit, xeval, ALPHAS_NORMALIZED
            )
            for alpha in ALPHAS_NORMALIZED:
                preds = grid[float(alpha)]
                inner_scores[float(alpha)].append(
                    participant_macro_nmse(
                        preds, inner_val_ids,
                        {s.scan_id: s.target for s in inner_val},
                        mean_in, var_in,
                    )
                )
        curve = {str(a): float(np.mean(v)) for a, v in inner_scores.items()}
        selected = min((float(a) for a in ALPHAS_NORMALIZED),
                       key=lambda a: (curve[str(a)], a))
        mean_out, var_out = t1_core.training_scale([s.target for s in fit_scans], SUPPORT)
        preds = _fit_predict(fit_scans, val_scans, family, selected, t1_core)
        fold_metrics = {}
        for scan in val_scans:
            metric = t1_core.scan_metrics(
                preds[scan.scan_id], scan.target[SUPPORT], mean_out, var_out
            )
            fold_metrics[scan.scan_id] = metric
            scan_rows.append((scan.scan_id, scan.participant, metric))
        pred_path = out_dir / f"{arm}-fold-{fold_index}-predictions.npz"
        np.savez_compressed(
            pred_path,
            **{scan_id: pred.astype(np.float32) for scan_id, pred in preds.items()},
            scan_ids=np.asarray(list(preds)),
        )
        records[str(fold_index)] = {
            "fit_scans": list(fit_ids),
            "val_scans": list(val_ids),
            "inner_folds": [[list(a), list(b)] for a, b in inner_folds],
            "alpha_curve": curve,
            "selected_alpha_normalized": selected,
            "validation_participant_macro_nmse": participant_macro_nmse(
                preds, val_ids,
                {s.scan_id: s.target for s in val_scans},
                mean_out, var_out,
            ),
            "predictions_file": pred_path.name,
            "predictions_sha256": sha256_file(pred_path),
            "fit_train_mean": mean_out.tolist(),
            "fit_train_variance": var_out.tolist(),
            "metrics": {k: _compact_metric(v) for k, v in fold_metrics.items()},
        }
        print(f"{arm} fold {fold_index} alpha={selected:.3g} "
              f"val_nmse={records[str(fold_index)]['validation_participant_macro_nmse']:.6f}",
              flush=True)
    macro = t1_core.participant_macro(scan_rows)
    result = {
        "schema": "d1-classical-result-v1",
        "arm": arm,
        "feature_family": family,
        "alpha_grid_normalized": list(ALPHAS_NORMALIZED),
        "outer_folds": records,
        "participant_macro": macro,
        "scan_count": len(scan_rows),
        "participant_count": len({row[1] for row in scan_rows}),
    }
    write_json(out_dir / f"{arm}-results.json", result)
    return result


def _compact_metric(metric: dict) -> dict:
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in metric.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", default=",".join(CLASSICAL_ARMS))
    parser.add_argument("--out", type=Path, default=PRIVATE / "results/classical")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t1_core, _ = t1_modules()
    scans, _ = load_t1_training_scans()
    for arm in args.arms.split(","):
        if arm not in CLASSICAL_ARMS:
            raise ValueError(f"unsupported classical arm {arm}")
        run_arm(arm, scans, t1_core, args.out)


if __name__ == "__main__":
    main()

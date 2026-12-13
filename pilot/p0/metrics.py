"""Independent complete-scan metrics for P0, with explicit constant handling."""

import numpy as np


def _corr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    den = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0))
    values = np.divide(np.sum(a * b, axis=0), den, out=np.zeros_like(den), where=den > 1e-12)
    return values


def _fc(x):
    centered = x - x.mean(axis=0, keepdims=True)
    norms = np.sqrt(np.sum(centered * centered, axis=0))
    denom = np.outer(norms, norms)
    matrix = np.divide(centered.T @ centered, denom,
                       out=np.zeros((x.shape[1], x.shape[1]), dtype=np.float64),
                       where=denom > 1e-12)
    return np.clip(matrix, -1., 1.)


def complete_scan(pred, target, train_mean):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    train_mean = np.asarray(train_mean, dtype=np.float64)
    if pred.shape != target.shape or pred.ndim != 2 or pred.shape[1] != 64:
        raise ValueError("Predictions and targets must be aligned full-64 ROI scans")
    if train_mean.shape != (64,) or not all(np.isfinite(x).all() for x in (pred, target, train_mean)):
        raise ValueError("Nonfinite data or invalid training mean")
    err = pred - target
    target_centered = target - target.mean(0, keepdims=True)
    train_centered = target - train_mean[None, :]
    var = target_centered.var(0)
    roi_r = _corr(pred, target)
    eval_ss = np.sum(target_centered ** 2, axis=0)
    train_ss = np.sum(train_centered ** 2, axis=0)
    sse = np.sum(err ** 2, axis=0)
    r2_eval = np.divide(sse, eval_ss, out=np.ones_like(sse), where=eval_ss > 1e-12)
    r2_train = np.divide(sse, train_ss, out=np.ones_like(sse), where=train_ss > 1e-12)
    edge = np.triu_indices(64, 1)
    pred_fc = _fc(pred)
    true_fc = _fc(target)
    pred_edges, target_edges = pred_fc[edge], true_fc[edge]
    pred_edges_c = pred_edges - pred_edges.mean()
    target_edges_c = target_edges - target_edges.mean()
    edge_den = np.linalg.norm(pred_edges_c) * np.linalg.norm(target_edges_c)
    edge_r = float(np.dot(pred_edges_c, target_edges_c) / edge_den) if edge_den > 1e-12 else 0.
    return {
        "roi_r": float(np.mean(roi_r)),
        "r2_eval": float(np.mean(1 - r2_eval)),
        "r2_train": float(np.mean(1 - r2_train)),
        "mse": float(np.mean(err ** 2)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "prediction_variance": float(np.var(pred)),
        "target_variance": float(np.var(target)),
        "bias": float(np.mean(err)),
        "edge_r": float(edge_r),
        "edge_mse": float(np.mean((pred_edges - target_edges) ** 2)),
        "constant_target_rois": int(np.sum(var <= 1e-12)),
        "constant_prediction_rois": int(np.sum(np.var(pred, axis=0) <= 1e-12)),
    }


def aggregate(scans, per_scan):
    if set(scans) != set(per_scan):
        raise ValueError("Incomplete scan metric coverage")
    people = {}
    for scan in scans:
        person = scan.split("-", 1)[0]
        people.setdefault(person, []).append(per_scan[scan])
    keys = tuple(next(iter(per_scan.values())))
    scan_average = {key: float(np.mean([per_scan[s][key] for s in scans])) for key in keys}
    participant_values = {person: {key: float(np.mean([row[key] for row in rows])) for key in keys}
                          for person, rows in people.items()}
    participant_average = {key: float(np.mean([row[key] for row in participant_values.values()]))
                           for key in keys}
    return {"scan_average": scan_average, "participant_average": participant_average,
            "per_participant": participant_values}

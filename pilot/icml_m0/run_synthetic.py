#!/usr/bin/env python3
"""CPU-only synthetic falsification study for ICML M0.

This script uses only synthetic arrays. NumPy/SciPy APIs are used as documented
at https://numpy.org/doc/stable/reference/routines.linalg.html and
https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "config_v4.json"
SCENARIO_SEED = {"stable_shared": 1, "partial_private": 2,
                 "group_rotation": 3, "nuisance_sign_reversal": 4}


def make_group(rng: np.random.Generator, transform_rng: np.random.Generator,
               scenario: str, n: int, shift: bool, noise: float,
               shared_k: int, private_scale: float, nuisance_train_coef: float,
               nuisance_test_coef: float):
    d = 8
    s = rng.normal(size=(n, 4))
    private_x = rng.normal(size=(n, d))
    private_y = rng.normal(size=(n, d))
    eps_x = rng.normal(scale=noise, size=(n, d))
    eps_y = rng.normal(scale=noise, size=(n, d))
    x = np.zeros((n, d))
    y_signal = np.zeros((n, d))
    if scenario == "stable_shared":
        k = shared_k
        x[:, :k] = s[:, :k]
        y_signal[:, :k] = s[:, :k]
        x[:, k:] = private_x[:, k:]
        y = y_signal + private_y * private_scale + eps_y
    elif scenario == "partial_private":
        k = shared_k
        x[:, :k] = s[:, :k]
        y_signal[:, :k] = s[:, :k]
        x[:, k:] = private_x[:, k:]
        y = y_signal + private_y * private_scale + eps_y
    elif scenario == "group_rotation":
        k = shared_k
        qx, _ = np.linalg.qr(transform_rng.normal(size=(k, k)))
        qy, _ = np.linalg.qr(transform_rng.normal(size=(k, k)))
        x[:, :k] = s[:, :k] @ qx
        y_signal[:, :k] = s[:, :k] @ qy
        x[:, k:] = private_x[:, k:]
        y = y_signal + private_y * private_scale + eps_y
    elif scenario == "nuisance_sign_reversal":
        x[:, :4] = s
        nuisance = rng.normal(size=n)
        x[:, 4] = nuisance
        y_signal[:, :shared_k] = 0.45 * s[:, :shared_k]
        y_signal[:, 4] = nuisance_test_coef * nuisance if shift else nuisance_train_coef * nuisance
        x[:, 5:] = private_x[:, 5:]
        y = y_signal + private_y * private_scale + eps_y
    else:
        raise ValueError(f"unknown scenario: {scenario}")
    return x + eps_x, y, y_signal


def generate(seed: int, scenario: str, n: int, n_train: int, n_test: int, noise: float,
             shared_k: int | None = None, private_scale: float | None = None,
             nuisance_train_coef: float = 2.0, nuisance_test_coef: float = -2.0,
             n_test_per_group: int = 128):
    if shared_k is None:
        shared_k = {"stable_shared": 4, "partial_private": 2,
                    "group_rotation": 4, "nuisance_sign_reversal": 4}[scenario]
    if private_scale is None:
        private_scale = {"stable_shared": 0.5, "partial_private": 1.0,
                         "group_rotation": 0.5, "nuisance_sign_reversal": 0.4}[scenario]
    train, test = [], []
    for g in range(n_train):
        # Key streams by seed, scenario, split and group. Samples within each
        # group are nested as n changes; adding groups cannot alter test data.
        key = [seed, SCENARIO_SEED[scenario], 0, g]
        rng = np.random.default_rng(np.random.SeedSequence(key + [0]))
        transform_rng = np.random.default_rng(np.random.SeedSequence(key + [1]))
        train.append(make_group(rng, transform_rng, scenario, n, False, noise, shared_k, private_scale,
                                nuisance_train_coef, nuisance_test_coef))
    for g in range(n_test):
        key = [seed, SCENARIO_SEED[scenario], 1, g]
        rng = np.random.default_rng(np.random.SeedSequence(key + [0]))
        transform_rng = np.random.default_rng(np.random.SeedSequence(key + [1]))
        test.append(make_group(rng, transform_rng, scenario, n_test_per_group,
                               scenario == "nuisance_sign_reversal", noise,
                               shared_k, private_scale, nuisance_train_coef, nuisance_test_coef))
    return train, test


def fit_ridge(groups, alpha: float):
    x = np.concatenate([g[0] for g in groups])
    y = np.concatenate([g[1] for g in groups])
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - xm, y - ym
    b = np.linalg.solve(xc.T @ xc + alpha * np.eye(x.shape[1]), xc.T @ yc)
    return xm, ym, b


def predict(model, x):
    xm, ym, b = model
    return (x - xm) @ b + ym


def group_losses(groups, predictions):
    return np.array([np.mean((g[1] - p) ** 2) for g, p in zip(groups, predictions)])


def robust_ridge(groups, alpha: float, risk_lambda: float):
    """Minimize mean group MSE + lambda * worst group MSE + ridge penalty."""
    xs, ys = zip(*[(g[0], g[1]) for g in groups])
    xm = np.mean(np.concatenate(xs), axis=0)
    ym = np.mean(np.concatenate(ys), axis=0)
    xc = [x - xm for x in xs]
    yc = [y - ym for y in ys]
    total_n = sum(len(x) for x in xs)
    p, q = xc[0].shape[1], yc[0].shape[1]
    def losses(b):
        b = b.reshape(p, q)
        return np.array([np.mean((y - x @ b) ** 2) for x, y in zip(xc, yc)])
    def objective(z):
        b, t = z[:-1].reshape(p, q), z[-1]
        ls = losses(b)
        # fit_ridge minimizes SSE + alpha*||B||_F^2. For balanced groups,
        # mean group MSE averages all N*q scalar residuals, not just N rows.
        # At lambda=0 the matching penalty is alpha/(N*q); unequal groups
        # retain the explicitly group-macro loss, not pooled row weighting.
        return ls.mean() + risk_lambda * t + (alpha / (total_n * q)) * np.sum(b * b)
    def constraints(z):
        return z[-1] - losses(z[:-1])
    init = fit_ridge(groups, alpha)
    b0 = init[2].reshape(-1)
    t0 = max(losses(init[2])) + 1e-8
    result = minimize(objective, np.r_[b0, t0], method="SLSQP",
                      constraints=[{"type": "ineq", "fun": constraints}],
                      options={"ftol": 1e-10, "maxiter": 500})
    if not result.success:
        raise RuntimeError(f"robust ridge optimization failed: {result.message}")
    return xm, ym, result.x[:-1].reshape(p, q)


def spectral_whitener(cov, eps=1e-6):
    values, vectors = np.linalg.eigh(cov)
    values = np.maximum(values, eps)
    root = (vectors * np.sqrt(values)) @ vectors.T
    invroot = (vectors * (1.0 / np.sqrt(values))) @ vectors.T
    return root, invroot


def alignment_map(groups, kind: str):
    x = np.concatenate([g[0] for g in groups])
    y = np.concatenate([g[1] for g in groups])
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x - xm, y - ym
    cxx, cyy, cxy = xc.T @ xc / len(x), yc.T @ yc / len(x), xc.T @ yc / len(x)
    rx, ix = spectral_whitener(cxx)
    ry, _ = spectral_whitener(cyy)
    u, singular, vt = np.linalg.svd(ix @ cxy @ np.linalg.inv(ry), full_matrices=False)
    if kind == "procrustes":
        b = ix @ u @ vt @ ry
    elif kind == "cca":
        b = ix @ u @ np.diag(singular) @ vt @ ry
    else:
        raise ValueError(kind)
    return xm, ym, b


def low_rank_model(groups, alpha: float, rank: int, source_pca: bool = False):
    x = np.concatenate([g[0] for g in groups])
    y = np.concatenate([g[1] for g in groups])
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x - xm, y - ym
    if source_pca:
        _, _, vt = np.linalg.svd(xc, full_matrices=False)
        basis = vt[:rank].T
        reduced = xc @ basis
        bsmall = np.linalg.solve(reduced.T @ reduced + alpha * np.eye(rank), reduced.T @ yc)
        b = basis @ bsmall
    else:
        b0 = np.linalg.solve(xc.T @ xc + alpha * np.eye(x.shape[1]), xc.T @ yc)
        u, s, vt = np.linalg.svd(b0, full_matrices=False)
        b = (u[:, :rank] * s[:rank]) @ vt[:rank]
    return xm, ym, b


def grouped_oof(groups, alpha: float):
    out = [None] * len(groups)
    for held in range(len(groups)):
        fit = [g for i, g in enumerate(groups) if i != held]
        model = fit_ridge(fit, alpha)
        out[held] = predict(model, groups[held][0])
    return out


def fit_gate(groups, oof, robust: bool, risk_lambda: float, *, coordinatewise=False):
    # Targets and parent predictions are centered by each fold's fitting-group mean.
    # The synthetic DGP has zero population means; the fold mean correction below
    # preserves the train-only centering protocol under finite sampling.
    ys, ps = [], []
    for i, (x, y, _) in enumerate(groups):
        fit = [g for j, g in enumerate(groups) if j != i]
        train_mean = np.concatenate([g[1] for g in fit]).mean(axis=0)
        ys.append(y - train_mean)
        ps.append(oof[i] - train_mean)
    if not robust and coordinatewise:
        den = sum(np.sum(p * p, axis=0) for p in ps)
        num = sum(np.sum(p * y, axis=0) for p, y in zip(ps, ys))
        return np.clip(np.divide(num, den, out=np.zeros_like(num), where=den > 0), 0.0, 1.0)
    if not robust:
        den = sum(float(np.sum(p * p)) for p in ps)
        num = sum(float(np.sum(p * y)) for p, y in zip(ps, ys))
        scalar = float(np.clip(num / den, 0.0, 1.0)) if den > 0 else 0.0
        return np.full(8, scalar)
    p, q = 8, 8
    def losses(a):
        return np.array([np.mean((y - pred * a) ** 2) for y, pred in zip(ys, ps)])
    def objective(z):
        return losses(z[:-1]).mean() + risk_lambda * z[-1]
    def constraints(z):
        return z[-1] - losses(z[:-1])
    init = np.r_[np.ones(q), max(losses(np.ones(q))) + 1e-8]
    result = minimize(objective, init, method="SLSQP", bounds=[(0, 1)] * q + [(0, None)],
                      constraints=[{"type": "ineq", "fun": constraints}],
                      options={"ftol": 1e-10, "maxiter": 500})
    if not result.success:
        raise RuntimeError(f"reliability gate optimization failed: {result.message}")
    return result.x[:-1]


def apply_gate(model, x, gate):
    """Gate deviations from the training mean, as in fit_gate and the risk identity."""
    ym = model[1]
    return ym + (predict(model, x) - ym) * gate


def metric_rows(groups, predictions):
    out = []
    for idx, (g, pred) in enumerate(zip(groups, predictions)):
        y = g[1]
        mse = float(np.mean((y - pred) ** 2))
        denom = float(np.mean((y - y.mean(0)) ** 2))
        r2 = 1.0 - float(np.sum((y - pred) ** 2)) / max(float(np.sum((y - y.mean(0)) ** 2)), 1e-12)
        yv, pv = y.reshape(-1), pred.reshape(-1)
        sy, sp = float(np.std(yv)), float(np.std(pv))
        # Pearson r is undefined for a constant prediction/target. Preserve that
        # fact as None instead of coercing it to zero or emitting NumPy warnings.
        corr = float(np.corrcoef(yv, pv)[0, 1]) if sy > 0.0 and sp > 0.0 else None
        out.append({"group": idx, "mse": mse, "rmse": float(np.sqrt(mse)), "r2": r2, "pearson": corr})
    return out


def run_replicate(seed, scenario, n, cfg, train_groups=None):
    if train_groups is None:
        train_groups = cfg.get("train_groups", 8)
    tr, te = generate(seed, scenario, n, train_groups, cfg["independent_test_groups"],
                       cfg["noise_std"], cfg["shared_dimensions"][scenario],
                       cfg["target_private_noise_scale"][scenario],
                       cfg["nuisance_train_coefficient"], cfg["nuisance_test_coefficient"],
                       cfg["test_samples_per_group"])
    alpha, rank = cfg["ridge_alpha"], cfg["reduced_rank"]
    ridge = fit_ridge(tr, alpha)
    ridge_oof = grouped_oof(tr, alpha)
    global_gate = fit_gate(tr, ridge_oof, False, cfg["group_risk_lambda"])
    robust_gate = fit_gate(tr, ridge_oof, True, cfg["group_risk_lambda"])
    robust = robust_ridge(tr, alpha, cfg["group_risk_lambda"])
    models = {
        "ridge": ridge,
        "source_pca_ridge": low_rank_model(tr, alpha, cfg["source_pca_rank"], True),
        "reduced_rank_ridge": low_rank_model(tr, alpha, rank, False),
        "cca_linear": alignment_map(tr, "cca"),
        "orthogonal_procrustes": alignment_map(tr, "procrustes"),
        "group_robust_ridge": robust,
    }
    predictions = {name: [predict(model, g[0]) for g in te] for name, model in models.items()}
    predictions["pooled_oof_shrinkage"] = [apply_gate(ridge, g[0], global_gate[0]) for g in te]
    predictions["gcpra_diagonal_gate"] = [apply_gate(ridge, g[0], robust_gate) for g in te]
    if "pooled_oof_diagonal_shrinkage" in cfg.get("methods", []):
        diagonal = fit_gate(tr, ridge_oof, False, cfg["group_risk_lambda"], coordinatewise=True)
        predictions["pooled_oof_diagonal_shrinkage"] = [apply_gate(ridge, g[0], diagonal) for g in te]
    predictions["oracle_conditional_mean"] = [g[2] for g in te]
    rows = []
    for method, pred in predictions.items():
        mr = metric_rows(te, pred)
        vals = np.array([r["mse"] for r in mr])
        rows.append({"seed": seed, "scenario": scenario, "train_groups": train_groups,
                     "total_training_pairs": train_groups * n, "samples_per_group": n,
                     "method": method, "mean_group_mse": float(vals.mean()),
                     "worst_group_mse": float(vals.max()), "mean_group_rmse": float(np.sqrt(vals).mean()),
                     "worst_group_rmse": float(np.sqrt(vals).max()),
                     "mean_group_r2": float(np.mean([r["r2"] for r in mr])),
                     "mean_group_pearson": (float(np.mean([r["pearson"] for r in mr if r["pearson"] is not None]))
                                             if any(r["pearson"] is not None for r in mr) else None),
                     "defined_pearson_groups": sum(r["pearson"] is not None for r in mr)})
    return rows


def aggregate(raw_rows):
    keys = ("scenario", "train_groups", "total_training_pairs", "samples_per_group", "method")
    by = {}
    for row in raw_rows:
        by.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = []
    for key, rows in sorted(by.items()):
        record = dict(zip(keys, key))
        record["replicates"] = len(rows)
        for metric in ("mean_group_mse", "worst_group_mse", "mean_group_rmse", "worst_group_rmse", "mean_group_r2", "mean_group_pearson"):
            defined = [r[metric] for r in rows if r[metric] is not None]
            values = np.array(defined, dtype=float)
            record[metric + "_defined_replicates"] = len(defined)
            if not len(values):
                record[metric + "_mean"] = None
                record[metric + "_sd_across_seeds"] = None
                continue
            record[metric + "_mean"] = float(values.mean())
            record[metric + "_sd_across_seeds"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        out.append(record)
    return out


def paired_comparisons(raw_rows):
    paired = {}
    for row in raw_rows:
        key = (row["scenario"], row["train_groups"], row["total_training_pairs"], row["seed"])
        paired.setdefault(key, {})[row["method"]] = row
    out = []
    for scenario in sorted({k[0] for k in paired}):
        for groups in sorted({k[1] for k in paired if k[0] == scenario}):
          for total_pairs in sorted({k[2] for k in paired if k[0] == scenario and k[1] == groups}):
            reps = [v for (s, gg, tt, _), v in paired.items() if s == scenario and gg == groups and tt == total_pairs]
            comparators = ["ridge", "reduced_rank_ridge", "pooled_oof_shrinkage", "group_robust_ridge"]
            if all("pooled_oof_diagonal_shrinkage" in rep for rep in reps):
                comparators.append("pooled_oof_diagonal_shrinkage")
            for comparator in comparators:
                delta = np.array([float(rep["gcpra_diagonal_gate"]["mean_group_mse"])
                                  - float(rep[comparator]["mean_group_mse"]) for rep in reps])
                half = (float(student_t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta)))
                        if len(delta) > 1 else 0.0)
                out.append({"scenario": scenario, "train_groups": groups,
                            "total_training_pairs": total_pairs,
                            "samples_per_group": total_pairs // groups,
                            "comparison": "gcpra_diagonal_gate_minus_" + comparator,
                            "paired_seeds": len(delta), "mean_mse_difference": float(delta.mean()),
                            "ci95_low_across_seeds": float(delta.mean() - half),
                            "ci95_high_across_seeds": float(delta.mean() + half),
                            "seeds_gcpra_lower_mse": int(np.sum(delta < 0))})
    return out


def group_count_comparisons(raw_rows):
    paired = {}
    for row in raw_rows:
        key = (row["scenario"], row["total_training_pairs"], row["seed"], row["method"])
        paired.setdefault(key, {})[row["train_groups"]] = row
    out = []
    for scenario in sorted({k[0] for k in paired}):
        for total_pairs in sorted({k[1] for k in paired if k[0] == scenario}):
            for method in sorted({k[3] for k in paired if k[0] == scenario and k[1] == total_pairs}):
                reps = [v for (s, tt, _, m), v in paired.items() if s == scenario and tt == total_pairs and m == method]
                if not all(4 in rep and 8 in rep for rep in reps):
                    raise RuntimeError("group-count comparison requires paired 4- and 8-group fits")
                delta = np.array([float(rep[8]["mean_group_mse"]) - float(rep[4]["mean_group_mse"]) for rep in reps])
                half = (float(student_t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta)))
                        if len(delta) > 1 else 0.0)
                out.append({"scenario": scenario, "total_training_pairs": total_pairs,
                            "comparison": "8_groups_minus_4_groups__" + method,
                            "paired_seeds": len(delta), "mean_mse_difference": float(delta.mean()),
                            "ci95_low_across_seeds": float(delta.mean() - half),
                            "ci95_high_across_seeds": float(delta.mean() + half),
                            "seeds_8_groups_lower_mse": int(np.sum(delta < 0))})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results_v4")
    args = parser.parse_args()
    started = time.perf_counter()
    cfg = json.loads(CONFIG.read_text())
    raw = []
    for scenario in cfg["scenarios"]:
        for total_pairs in cfg["total_training_pairs"]:
            for train_groups in cfg["train_group_counts"]:
                n = total_pairs // train_groups
                for seed in cfg["random_seeds"]:
                    raw.extend(run_replicate(seed, scenario, n, cfg, train_groups))
    summary = aggregate(raw)
    paired = paired_comparisons(raw)
    group_counts = group_count_comparisons(raw)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for filename, rows in (("raw_results.csv", raw), ("aggregate_results.csv", summary)):
        with (args.output / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (args.output / "paired_comparisons.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    with (args.output / "group_count_comparisons.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(group_counts[0]))
        writer.writeheader()
        writer.writerows(group_counts)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output / "run_metadata.json").write_text(json.dumps({
        "numpy": np.__version__, "scipy": __import__("scipy").__version__,
        "python": __import__("sys").version, "cpu_only": True,
        "locked_data_touched": False, "real_data_touched": False,
        "runner_sha256": digest(Path(__file__)), "config_sha256": digest(CONFIG),
        "raw_rows": len(raw), "aggregate_rows": len(summary),
        "paired_comparisons": len(paired), "group_count_comparisons": len(group_counts),
        "total_runtime_seconds": time.perf_counter() - started,
    }, indent=2) + "\n")
    print(f"wrote {len(raw)} raw method rows and {len(summary)} aggregates to {args.output}")


if __name__ == "__main__":
    main()

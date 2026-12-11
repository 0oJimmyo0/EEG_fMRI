"""Evaluate fixed Stage C representations using the historical draws."""
import argparse
import json

import numpy as np
from scipy.linalg import eigh
from scipy.stats import gamma
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from audit import ROUND2, STAGE, audited, cache
from evaluate import CANDIDATE_GAP, NEGATIVES, group, row_normalize, summarize
from protocol import allowed_scans

GRID = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, .1, 1., 10., 100., 1000.)
SEEDS = (42, 43, 44)
WEIGHTS = (.5, 1., 2.)
RETRIEVAL_SEED = 2026


def four_bins(tokens):
    return tokens.reshape(len(tokens), 4, 4, tokens.shape[-1]).mean(2).reshape(len(tokens), -1)


def timeline(length):
    rng = np.random.default_rng(RETRIEVAL_SEED)
    ids = np.arange(length)
    return np.stack([rng.choice(ids[np.abs(ids - i) >= CANDIDATE_GAP], NEGATIVES, replace=False)
                     for i in ids])


def retrieval(pred, target, candidates):
    aligned = row_normalize(pred)
    observed = row_normalize(target)
    pos = np.einsum("nd,nd->n", aligned, observed)
    neg = np.einsum("nd,nkd->nk", aligned, observed[candidates])
    tied = np.isclose(pos[:, None], neg, atol=1e-12, rtol=0)
    wins = (pos[:, None] > neg) & ~tied
    return {"retrieval_auc": float((wins + .5 * tied).mean()),
            "recall_at_1": float(np.mean((wins | tied).all(1) / (1 + tied.sum(1))))}


def divide(num, den):
    return np.divide(num, den, out=np.zeros_like(den), where=den > 1e-12)


def score(pred, target, train_mean, candidates=None):
    y = target - target.mean(0)
    p = pred - pred.mean(0)
    errors = np.square(pred - target).sum(0)
    target_ss = np.square(y).sum(0)
    pred_ss = np.square(p).sum(0)
    result = {
        "roi_r": float(divide((y * p).sum(0), np.sqrt(target_ss * pred_ss)).mean()),
        "r2_eval": float((1 - errors / np.maximum(target_ss, 1e-12)).mean()),
        "r2_train": float((1 - errors / np.maximum(np.square(target - train_mean).sum(0), 1e-12)).mean()),
        "rmse": float(np.sqrt(errors.sum() / target.size)),
        "sd_ratio": float(np.sqrt(divide(pred_ss, target_ss)).mean()),
        "bias": float((pred - target).mean()),
        "abs_roi_bias": float(np.abs((pred - target).mean(0)).mean()),
    }
    if candidates is not None:
        result.update(retrieval(pred, target, candidates))
    return result


class RidgePath:
    def __init__(self, x, weights=1.):
        self.scaler = StandardScaler().fit(x)
        self.weights = weights
        train = self.transform(x)
        values, self.vectors = eigh(train.T @ train / len(train))
        self.values = values.clip(min=0)
        self.back = (self.vectors.T @ train.T) / len(train)

    def transform(self, x):
        return self.scaler.transform(np.asarray(x, dtype=np.float64)) * self.weights

    def project(self, x):
        return self.transform(x) @ self.vectors

    def predict(self, projected, y, alpha):
        mean = y.mean(0)
        return projected @ ((self.back @ (y - mean)) / (self.values[:, None] + alpha)) + mean

    def rank(self):
        positive = self.values[self.values > 1e-12]
        q = positive / positive.sum()
        return float(np.exp(-np.sum(q * np.log(q)))) if len(q) else 0.


def evaluate(fit, dev, features, targets, weights=(1.,), timing=False):
    train_x = np.concatenate([features[s] for s in fit]).astype(np.float64)
    train_y = np.concatenate([targets[s] for s in fit]).astype(np.float64)
    mean = train_y.mean(0)
    candidate_indices = {s: timeline(len(targets[s])) for s in dev}
    searches = {}
    states = {}
    for weight in weights:
        scale = 1. if len(weights) == 1 else np.r_[np.ones(520), np.full(train_x.shape[1] - 520, weight)]
        path = RidgePath(train_x, scale)
        projected = {s: path.project(features[s]) for s in dev}
        states[weight] = path, projected
        for alpha in GRID:
            metrics = summarize({s: score(path.predict(projected[s], train_y, alpha), targets[s], mean)
                                 for s in dev})["average"]
            searches[weight, alpha] = metrics
    result = {"dimension": train_x.shape[1], "grid": [
        {"weight": w, "alpha": a, "roi_r": m["roi_r"], "r2_eval": m["r2_eval"]}
        for (w, a), m in searches.items()]}
    for objective in ("roi_r", "r2_eval"):
        weight, alpha = max(searches, key=lambda key: searches[key][objective])
        path, projected = states[weight]
        predictions = {s: path.predict(projected[s], train_y, alpha) for s in dev}
        detail = summarize({s: score(predictions[s], targets[s], mean, candidate_indices[s]) for s in dev})
        detail.update(weight=weight, alpha=alpha, effective_rank=path.rank())
        result[objective] = detail
    if timing:
        weight, alpha = result["roi_r"]["weight"], result["roi_r"]["alpha"]
        path, projected = states[weight]
        result["controls"] = {}
        for lag in (-120, -60, 60, 120):
            shifted = np.concatenate([np.roll(targets[s], lag, axis=0) for s in fit])
            result["controls"][f"shift_{lag}"] = summarize({
                s: score(path.predict(projected[s], shifted, alpha), targets[s], mean, candidate_indices[s])
                for s in dev})
        for lag in (-30, 30):
            delta = abs(lag)
            left, right = (slice(None, -delta), slice(delta, None)) if lag > 0 else (slice(delta, None), slice(None, -delta))
            result["controls"][f"lag_{lag}"] = summarize({
                s: score(path.predict(projected[s], train_y, alpha)[left], targets[s][right], mean,
                         timeline(len(targets[s]) - delta)) for s in dev})
    return result


def read_fixed(b5=False):
    record = audited()
    split = json.loads((ROUND2 / "split.json").read_text())
    targets, rep = {}, {}
    # Integrate a fixed gamma-shaped positive HRF lobe across each four-second bin,
    # with oldest samples first. This is a prior over history, not an HRF fit.
    w = np.diff(gamma.cdf(np.arange(0, 17, 4), 6))[::-1]
    w /= w.sum()
    for s in allowed_scans(split):
        with cache(s, "context", record) as z:
            targets[s] = z["bold"].astype(np.float64)
            band = z["band4"].astype(np.float64)
            ctx = four_bins(z["ctx16"].astype(np.float64))
            methods = {
                "B0_band4": band,
                "B1_context16": ctx,
                "B2_fusion": np.c_[band, ctx],
                "B4_hrf_band": (band.reshape(-1, 4, 130) * w[None, :, None]).sum(1),
                "B4_hrf_context": (ctx.reshape(-1, 4, 200) * w[None, :, None]).sum(1),
            }
            methods["B4_hrf_fusion"] = np.c_[methods["B4_hrf_band"], methods["B4_hrf_context"]]
        if b5:
            with np.load(STAGE / "topography" / f"{s}.npz", allow_pickle=False) as topo:
                if topo["source_hash"].item() != record["hashes"][s]["context"]:
                    raise ValueError("Topography cache and validated reference disagree")
                methods["B5_topography"] = topo["features"].astype(np.float64)
        rep[s] = methods
    return split, rep, targets


def draws(split):
    participants = sorted({group(s) for s in allowed_scans(split, ("train",))})
    for seed in SEEDS:
        calibration = np.random.default_rng(seed).choice(participants, 4, replace=False)
        yield seed, [s for s in split["train"] if group(s) in calibration]


def save(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topography", action="store_true")
    args = parser.parse_args()
    split, rep, targets = read_fixed(args.topography)
    dev = list(allowed_scans(split, ("dev",)))
    if args.topography:
        method_names = ["B5_topography"]
    else:
        for name in ("B0_band4", "B1_context16", "B2_fusion"):
            train = np.concatenate([rep[s][name] for s in split["train"]])
            scaler = StandardScaler().fit(train)
            pca = PCA(n_components=256, svd_solver="randomized", random_state=17).fit(scaler.transform(train))
            for values in rep.values():
                projected = pca.transform(scaler.transform(values[name]))
                for width in (128, 256):
                    values[f"B3_{name}_pca{width}"] = projected[:, :width]
        method_names = list(next(iter(rep.values())))
    for seed, fit in draws(split):
        results = {}
        for method in method_names:
            features = {s: rep[s][method] for s in fit + dev}
            weights = WEIGHTS if method == "B2_fusion" else (1.,)
            results[method] = evaluate(fit, dev, features, targets, weights, timing=True)
            print(seed, method, results[method]["roi_r"]["average"], flush=True)
        tag = "b5" if args.topography else "fixed"
        save(STAGE / f"c0-{tag}-{seed}.json", {"fit": fit, "dev": dev, "methods": results})


if __name__ == "__main__":
    main()

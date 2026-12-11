"""Audited feature loading and shared Stage D ridge paths."""
import json

import numpy as np
from scipy.linalg import eigh
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from audit import ROUND2, audited, cache
from c0 import GRID, score, timeline
from evaluate import summarize
from extract import digest
from protocol import allowed_scans, require_config
from tokens import RUN, SHARED


class Session:
    def __init__(self):
        audit = audited()
        self.split = json.loads((ROUND2 / "split.json").read_text())
        self.scans = allowed_scans(self.split)
        self.dev = allowed_scans(self.split, ("dev",))
        self.targets, self.sources, self.manifests = {}, {}, {}
        for scan in self.scans:
            with cache(scan, "context", audit) as source:
                self.targets[scan] = source["bold"].astype(np.float64)
                self.sources[scan] = (audit["hashes"][scan]["context"], source["frames"], source["trigger_samples"])

    def entry(self, scan, mode):
        if mode not in self.manifests:
            manifest = json.loads((RUN / f"{mode}-extraction.json").read_text())
            require_config(manifest["config"], SHARED)
            if set(manifest["runs"]) != set(self.scans) or manifest["mode"] != mode:
                raise ValueError("Extraction manifest does not match authorized scans")
            self.manifests[mode] = manifest["runs"]
        if scan not in self.sources:
            raise ValueError("Unauthorized scan")
        entry = self.manifests[mode][scan]
        if entry["source"] != self.sources[scan][0]:
            raise ValueError("Extraction provenance differs from the audit")
        return entry

    def pool(self, scan, mode):
        entry = self.entry(scan, mode)
        path = RUN / mode / f"{scan}-pooled.npz"
        if digest(path) != entry["pooled"]:
            raise ValueError("Pooled cache changed")
        with np.load(path, allow_pickle=False) as z:
            if not (np.array_equal(z["frames"], self.sources[scan][1])
                    and np.array_equal(z["trigger_samples"], self.sources[scan][2])):
                raise ValueError("Pooled frames or triggers differ from the audit")
            values = {k: z[k] for k in z.files if k not in {"frames", "trigger_samples"}}
        values["band"] = values["spectral"].transpose(0, 2, 1, 3).reshape(len(self.targets[scan]), -1)
        return values

    def tokens(self, scan, layer):
        entry = self.entry(scan, "release")
        path = RUN / "release" / f"{scan}-{layer}.npy"
        if digest(path) != entry["tokens"][layer]:
            raise ValueError("Patch-token cache changed")
        tokens = np.load(path, mmap_mode="r", allow_pickle=False)
        if tokens.shape != (entry["n_frames"], 26, 16, 200) or tokens.dtype != np.float16:
            raise ValueError("Patch-token axes differ from the extraction contract")
        return tokens


def reduce_features(features, fit, kind, dim=128):
    train = np.concatenate([features[s] for s in fit])
    scaler = StandardScaler().fit(train)
    if kind == "pca":
        model = PCA(n_components=dim, svd_solver="randomized", random_state=17).fit(scaler.transform(train))
        transform = model.transform
    elif kind == "random":
        rng = np.random.default_rng(17)
        weights = rng.standard_normal((train.shape[1], dim)).astype(train.dtype) / np.sqrt(dim)
        transform = lambda x: x @ weights
    else:
        raise ValueError("Unexpected dimension-matching method")
    return {s: transform(scaler.transform(x)) for s, x in features.items()}


class Ridge:
    """Equivalent primal and dual ridge with alpha normalized by sample count."""
    def __init__(self, x, weights=1.):
        self.scaler = StandardScaler().fit(x)
        self.weights = weights
        tx = self.standardize(x)
        n, d = tx.shape
        self.dual = d > n
        k = tx @ tx.T / n if self.dual else tx.T @ tx / n
        values, self.vectors = eigh(k, overwrite_a=True)
        self.values = np.maximum(values, 0)
        if self.dual:
            self.right = self.vectors.T
            self.left = tx.T @ self.vectors / n
        else:
            self.right = self.vectors.T @ tx.T / n
            self.left = self.vectors

    def standardize(self, x):
        return self.scaler.transform(x) * self.weights

    def project(self, x):
        return self.standardize(x) @ self.left

    def response(self, y):
        mean = y.mean(0)
        return self.right @ (y - mean), mean

    def coefficients(self, response, alpha):
        return response[0] / (self.values[:, None] + alpha)

    def prediction(self, projected, response, alpha):
        return projected @ self.coefficients(response, alpha) + response[1]

    def rank(self):
        pos = self.values[self.values > 1e-12]
        prob = pos / pos.sum()
        return float(np.exp(-np.dot(prob, np.log(prob)))) if len(prob) else 0.


def fit_path(features, targets, fit, dev, weights=1.):
    x = np.concatenate([features[s] for s in fit]).astype(np.float64)
    y = np.concatenate([targets[s] for s in fit]).astype(np.float64)
    path = Ridge(x, weights)
    project = {s: path.project(features[s].astype(np.float64)) for s in dev}
    return path, project, path.response(y)


def metrics(pred, y, mean, use_retrieval=False):
    return summarize({s: score(p, y[s], mean, timeline(len(p)) if use_retrieval else None) for s, p in pred.items()})


def score_path(fit, dev, features, targets, weights=1., shifts=False):
    path, project, response = fit_path(features, targets, fit, dev, weights)
    mean = response[1]

    def pred(alpha, rhs=response):
        coeff = path.coefficients(rhs, alpha)
        return {s: z @ coeff + rhs[1] for s, z in project.items()}

    grid = {alpha: metrics(pred(alpha), targets, mean)["average"] for alpha in GRID}
    result = {"dimension": features[fit[0]].shape[1], "effective_rank": path.rank(), "grid": grid}
    for key in ("roi_r", "r2_eval"):
        alpha = max(grid, key=lambda a: grid[a][key])
        result[key] = metrics(pred(alpha), targets, mean, True)
        result[key]["alpha"] = alpha
    if shifts:
        controls = {}
        for key in ("roi_r", "r2_eval"):
            alpha = result[key]["alpha"]
            rows = {}
            for shift in (-120, -60, 60, 120):
                shifted = np.concatenate([np.roll(targets[s], shift, axis=0) for s in fit])
                rows[f"shift_{shift}"] = metrics(pred(alpha, path.response(shifted)), targets, mean)["average"]
            prediction = pred(alpha)
            for lag in (-30, 30):
                first, second = (slice(None, lag), slice(-lag, None)) if lag < 0 else (slice(lag, None), slice(None, -lag))
                rows[f"lag_{lag}"] = metrics({s: p[first] for s, p in prediction.items()},
                                             {s: targets[s][second] for s in prediction}, mean)["average"]
            controls[key] = rows
        result["controls"] = controls
    return result

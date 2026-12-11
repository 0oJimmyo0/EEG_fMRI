"""Probe local four-second spectral information at each frozen depth."""
import numpy as np

from c0 import divide, draws, save
from evaluate import summarize
from readouts import Ridge, Session, reduce_features, score_path
from tokens import REGION_PICKS, LAYERS, RUN, bins

PROBE_ALPHA = .01


def statistics(pred, target):
    centered = target - target.mean(axis=0)
    fitted = pred - pred.mean(axis=0)
    actual = np.square(centered).sum(axis=0)
    predicted = np.square(fitted).sum(axis=0)
    r = divide((centered * fitted).sum(axis=0), np.sqrt(actual * predicted))
    r2 = 1 - np.square(pred - target).sum(axis=0) / np.maximum(actual, 1e-12)
    return r, r2


def aggregate(r, r2):
    return {f"{key}_{region}_{band}": float(a[picks, band].mean())
            for key, a in (("r", r), ("r2", r2))
            for region, picks in enumerate(REGION_PICKS) for band in range(r.shape[1])}


def probe(session, binned, power):
    train = session.split["train"]
    dev = session.dev
    predicted = {s: np.empty_like(power[s]) for s in dev}
    for ch in range(power[train[0]].shape[1]):
        x = np.concatenate([binned[s][:, ch].reshape(-1, 200) for s in train]).astype(np.float64)
        y = np.concatenate([power[s][:, ch].reshape(-1, 5) for s in train]).astype(np.float64)
        ridge = Ridge(x)
        response = ridge.response(y)
        coef = ridge.coefficients(response, PROBE_ALPHA)
        for scan in dev:
            projected = ridge.project(binned[scan][:, ch].reshape(-1, 200).astype(np.float64))
            predicted[scan][:, ch] = (projected @ coef + response[1]).reshape(-1, 4, 5)
    return summarize({s: aggregate(*statistics(predicted[s].transpose(0, 2, 1, 3).reshape(-1, 26, 5),
                                                power[s].transpose(0, 2, 1, 3).reshape(-1, 26, 5)))
                      for s in dev})


def main():
    session = Session()
    power = {s: session.pool(s, "release")["spectral"] for s in session.scans}
    identity = {s: power[s].transpose(0, 2, 1, 3).reshape(-1, 26, 5) for s in session.dev}
    all_probes = {"direct": summarize({s: aggregate(*statistics(y, y)) for s, y in identity.items()})}
    crossmodal = {seed: {"fit": fit, "dev": session.dev, "methods": {}} for seed, fit in draws(session.split)}
    for layer in LAYERS:
        binned = {s: bins(session.tokens(s, layer)) for s in session.scans}
        all_probes[layer] = probe(session, binned, power)
        print(layer, "mean spectral r", np.mean([v for k, v in all_probes[layer]["average"].items()
                                                if k.startswith("r_")]), flush=True)
        features = {s: z.mean(1).reshape(len(z), -1) for s, z in binned.items()}
        for seed, fit in draws(session.split):
            for label, values in (("temporal", features), ("temporal.pca128", reduce_features(features, fit, "pca"))):
                name = f"{layer}.{label}"
                crossmodal[seed]["methods"][name] = score_path(fit, session.dev, values, session.targets, shifts=True)
                print(seed, name, crossmodal[seed]["methods"][name]["roi_r"]["average"]["roi_r"], flush=True)
        del binned
        save(RUN / "probe.json", {"methods": all_probes, "alpha": PROBE_ALPHA})
        for seed, report in crossmodal.items():
            save(RUN / f"depth-{seed}.json", report)


if __name__ == "__main__":
    main()

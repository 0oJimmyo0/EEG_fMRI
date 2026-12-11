"""Development-only representation and calibration diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.decomposition import PCA

from evaluate import features, group, load_runs, score, summarize


GRID = (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0)


def ridge(train, dev, runs, feat):
    x = np.concatenate([feat[s] for s in train]).astype(np.float64)
    y = np.concatenate([runs[s]["bold"] for s in train]).astype(np.float64)
    center, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    x = (x - center) / scale
    mean = y.mean(0)
    values, vectors = eigh(x.T @ x / len(x))
    values = np.maximum(values, 0)
    response = vectors.T @ (x.T @ (y - mean) / len(x))
    dev_x = {s: (feat[s] - center) / scale @ vectors for s in dev}
    candidates = {}

    def predict(alpha):
        weights = response / (values[:, None] + alpha)
        return {s: dev_x[s] @ weights + mean for s in dev}

    def assess(alpha):
        predicted = predict(alpha)
        candidates[alpha] = summarize({
            s: score(predicted[s], runs[s]["bold"], mean, False) for s in dev
        })["average"]["roi_r"]

    for alpha in GRID:
        assess(alpha)
    alpha = max(candidates, key=candidates.get)
    extensions = (1e-6, 1e-7) if alpha == GRID[0] else (100.0, 1000.0) if alpha == GRID[-1] else ()
    for extra in extensions:
        assess(extra)
    alpha = max(candidates, key=candidates.get)
    pred = predict(alpha)
    metrics = summarize({s: score(pred[s], runs[s]["bold"], mean) for s in dev})
    diagnostics = {}
    for s in dev:
        bold = runs[s]["bold"]
        null = np.square(bold - mean).sum(0)
        diagnostics[s] = {
            "roi_r2": (1 - np.square(bold - pred[s]).sum(0) / np.maximum(null, 1e-12)).tolist(),
            "prediction_variance": pred[s].var(0).tolist(),
            "target_variance": bold.var(0).tolist(),
            "mean_error": (pred[s].mean(0) - bold.mean(0)).tolist(),
        }
    return {
        "alpha": alpha, "boundary": alpha in (min(candidates), max(candidates)),
        "alpha_roi_r": candidates, "metrics": metrics, "roi_diagnostics": diagnostics,
        "dimension": x.shape[1],
    }


def fixed_features(runs, root, contextual):
    result = {s: features(run) for s, run in runs.items()}
    for i, (s, run) in enumerate(runs.items()):
        rng = np.random.default_rng(900 + i)
        bins = result[s]["B2_four_bins"].reshape(-1, 4, 200)
        # A different order per window removes time-position information while
        # preserving every bin and all 800 coordinates.
        permutation = rng.random(bins.shape[:2]).argsort(axis=1)
        result[s]["B2_order_shuffled"] = np.take_along_axis(
            bins, permutation[..., None], axis=1
        ).reshape(-1, 800)
        if contextual:
            with np.load(root / "context" / f"{s}.npz", allow_pickle=False) as c, np.load(
                root / "cache" / f"{s}.npz", allow_pickle=False
            ) as original:
                if not (np.array_equal(c["frames"], original["frames"])
                        and np.array_equal(c["trigger_samples"], original["trigger_samples"])
                        and np.array_equal(c["bold"], run["bold"])
                        and c["qc"].item() == original["qc"].item()):
                    raise ValueError("Contextual cache differs in BOLD, timing, or schema")
                for n in (4, 16):
                    tokens = c[f"ctx{n}"].astype(np.float32)
                    result[s][f"C{n}_mean"] = tokens.mean(1)
                    result[s][f"C{n}_bins"] = tokens.reshape(len(tokens), 4, 4, 200).mean(2).reshape(-1, 800)
                result[s]["B0_band_four_bins"] = c["band4"].astype(np.float32)
    return result


def add_pca(feat, train):
    # The adapters and PCA see the same training EEG, with BOLD withheld.
    model = PCA(n_components=256, svd_solver="randomized", random_state=17)
    model.fit(np.concatenate([feat[s]["B2_four_bins"] for s in train]))
    for fs in feat.values():
        projected = model.transform(fs["B2_four_bins"])
        for width in (128, 256):
            fs[f"B2_PCA{width}"] = projected[:, :width]


def add_views(feat, train, dev, runs, root, seed):
    import torch
    from views import fit_model, inference, mask, teacher, validation_loss

    device = torch.device("cuda")
    x = {s: torch.from_numpy(run["tokens"]).to(device) for s, run in runs.items()}
    train_x = torch.cat([x[s] for s in train])
    mean, std = train_x.mean((0, 1)), train_x.std((0, 1)).clamp(min=1e-4)
    x = {s: (array - mean) / std for s, array in x.items()}
    train_x = torch.cat([x[s] for s in train])
    target = teacher(train_x)
    dev_x = torch.cat([x[s] for s in dev])
    dev_target = teacher(dev_x)
    recorded = {}
    for variant in ("generic", "structured"):
        for width, mixed in ((128, False), (256, False), (128, True)):
            name = f"{variant}_{width}" + ("_mixed" if mixed else "")
            model, stats = fit_model(train_x, target, variant, width, seed, mixed_masks=mixed)
            stats["dev_generic_mask_mse"] = validation_loss(model, dev_x, dev_target, False, seed + 2)
            stats["dev_structured_mask_mse"] = validation_loss(model, dev_x, dev_target, True, seed + 2)
            destination = root / "round2-checkpoints"
            destination.mkdir(exist_ok=True)
            torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()},
                        "mean": mean.cpu(), "std": std.cpu(), "width": width, "mixed": mixed},
                       destination / f"{name}-{seed}.pt")
            for s, fs in feat.items():
                fs[f"{name}_full"] = inference(model, x[s], True)
                if width == 128 and not mixed:
                    fs[f"{name}_decoded"] = inference(model, x[s], False)
                    preview = []
                    rng = torch.Generator(device=device).manual_seed(seed + 111)
                    with torch.inference_mode():
                        for batch in x[s].split(256):
                            total = sum(model.encode(batch, mask(len(batch), variant == "structured",
                                                                rng, device)) for _ in range(8))
                            preview.append((total / 8).cpu().numpy())
                    fs[f"{name}_ensemble"] = np.concatenate(preview)
            stats["dev_embedding_std"] = float(np.concatenate([
                feat[s][f"{name}_full"] for s in dev
            ]).std(axis=0).mean())
            recorded[name] = stats
    return recorded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("stage", choices=("cache", "views", "context"))
    args = parser.parse_args()
    split, runs = load_runs(args.run)
    train, dev = split["train"], split["dev"]
    participants = sorted({group(s) for s in train})
    fixed = fixed_features(runs, args.run, args.stage == "context")
    if args.stage == "cache":
        add_pca(fixed, train)
    for seed in (42, 43, 44):
        calibration = set(np.random.default_rng(seed).choice(participants, 4, replace=False))
        fit = [s for s in train if group(s) in calibration]
        feat = {s: dict(fs) for s, fs in fixed.items()}
        base = set(next(iter(feat.values())))
        diagnostics = add_views(feat, train, dev, runs, args.run, seed) if args.stage == "views" else {}
        methods = list(next(iter(feat.values())))
        if args.stage == "views":
            methods = [m for m in methods if m not in base]
        elif args.stage == "context":
            methods = [m for m in methods if m.startswith("C") or m == "B0_band_four_bins"]
        results = {}
        for method in methods:
            result = ridge(fit, dev, runs, {s: feat[s][method] for s in fit + dev})
            print(seed, method, result["alpha"], result["metrics"]["average"], flush=True)
            results[method] = result
        path = args.run / f"round2-{args.stage}-{seed}.json"
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps({"methods": results, "views": diagnostics}, indent=2) + "\n")
        tmp.replace(path)


if __name__ == "__main__":
    main()

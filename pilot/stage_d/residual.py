"""Test contextual information beyond a grouped cross-fitted spectral model."""
import json
from statistics import mean

import numpy as np

from c0 import GRID, SEEDS, draws, save
from evaluate import group
from readouts import Session, fit_path, metrics, reduce_features, score_path
from tokens import LAYERS, RUN, bins


def splits(fit):
    for person in sorted({group(s) for s in fit}):
        yield [s for s in fit if group(s) != person], [s for s in fit if group(s) == person]


def predictions(path, design, response, alpha):
    weights = path.coefficients(response, alpha)
    return {s: x @ weights + response[1] for s, x in design.items()}


def choose_inner(features, targets, fit, objective):
    scores = {a: [] for a in GRID}
    for train, held in splits(fit):
        path, design, rhs = fit_path(features, targets, train, held)
        for alpha in GRID:
            scores[alpha].append(metrics(predictions(path, design, rhs, alpha), targets, rhs[1])["average"][objective])
    return max(scores, key=lambda a: mean(scores[a]))


def residual_arm(spectral, context, targets, fit, dev):
    result, matched = {}, {}
    for objective in ("roi_r", "r2_eval"):
        residuals, fold_alpha = {}, []
        for train, held in splits(fit):
            alpha = choose_inner(spectral, targets, train, objective)
            path, design, rhs = fit_path(spectral, targets, train, held)
            residuals.update({s: targets[s] - p for s, p in predictions(path, design, rhs, alpha).items()})
            fold_alpha.append({"fit": train, "held": held, "alpha": alpha})
        if set(residuals) != set(fit):
            raise ValueError("Cross-fit residuals do not cover each calibration run once")
        alpha_base = choose_inner(spectral, targets, fit, objective)
        path, design, rhs = fit_path(spectral, targets, fit, dev)
        baseline = predictions(path, design, rhs, alpha_base)
        matched[objective] = metrics(baseline, targets, rhs[1], True)
        matched[objective]["alpha"] = alpha_base
        res_path, res_design, res_rhs = fit_path(context, residuals, fit, dev)

        def add(alpha):
            correction = predictions(res_path, res_design, res_rhs, alpha)
            return {s: baseline[s] + correction[s] for s in baseline}

        grid = {alpha: metrics(add(alpha), targets, rhs[1])["average"] for alpha in GRID}
        alpha = max(grid, key=lambda a: grid[a][objective])
        result[objective] = metrics(add(alpha), targets, rhs[1], True)
        result[objective].update(alpha=alpha, spectral_alpha=alpha_base, inner=fold_alpha, grid=grid)
    return matched, result


def finalists():
    rows = {}
    for prefix in ("pool", "depth"):
        for seed in SEEDS:
            reports = json.loads((RUN / f"{prefix}-{seed}.json").read_text())["methods"]
            for label, result in reports.items():
                rows.setdefault(label, []).append(result["roi_r"]["average"]["roi_r"])
    rank = lambda key: mean(rows[key])
    band = max((k for k in rows if k.endswith(".band")), key=rank)
    ctx = max((k for k in rows if ".band" not in k), key=rank)
    return band, ctx


def feature(session, label, fit):
    scope, pool, *reduction = label.split(".")
    use = fit + list(session.dev)
    if scope in LAYERS:
        if pool != "temporal":
            raise ValueError("Unexpected layer pooling")
        data = {s: bins(session.tokens(s, scope)).mean(1).reshape(len(session.targets[s]), -1) for s in use}
    else:
        data = {s: session.pool(s, scope)[pool] for s in use}
    if reduction:
        return reduce_features(data, fit, reduction[0].removesuffix("128"))
    return data


def main():
    session = Session()
    spectral_name, context_name = finalists()
    print("Finalists", spectral_name, context_name, flush=True)
    for seed, fit in draws(session.split):
        dev = session.dev
        y = session.targets
        spectral = feature(session, spectral_name, fit)
        context = feature(session, context_name, fit)
        fusion = {s: np.column_stack((spectral[s], context[s])) for s in spectral}
        fits = {}
        for weight in (.5, 1., 2.):
            weights = np.r_[np.ones(spectral[fit[0]].shape[1]), np.full(context[fit[0]].shape[1], weight)]
            fits[weight] = score_path(fit, dev, fusion, y, weights, shifts=True)
        fusion_result = {"dimension": fusion[fit[0]].shape[1]}
        for objective in ("roi_r", "r2_eval"):
            weight = max(fits, key=lambda w: fits[w][objective]["average"][objective])
            fusion_result[objective] = fits[weight][objective] | {
                "weight": weight, "controls": fits[weight]["controls"][objective],
                "effective_rank": fits[weight]["effective_rank"]}
        spectral_result = score_path(fit, dev, spectral, y, shifts=True)
        contextual_result = score_path(fit, dev, context, y, shifts=True)
        matched, added = residual_arm(spectral, context, y, fit, dev)
        matched["dimension"] = spectral[fit[0]].shape[1]
        added["dimension"] = fusion_result["dimension"]
        data = {"spectral": spectral_result, "contextual": contextual_result, "fusion": fusion_result,
                "spectral_grouped": matched, "spectral_plus_context_residual": added}
        save(RUN / f"residual-{seed}.json", {"fit": fit, "dev": dev, "methods": data,
                                             "spectral": spectral_name, "contextual": context_name})
        print(seed, {k: v["roi_r"]["average"]["roi_r"] for k, v in data.items()}, flush=True)


if __name__ == "__main__":
    main()

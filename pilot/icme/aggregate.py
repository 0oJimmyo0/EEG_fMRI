"""Summarize the pilot with participant-clustered descriptive uncertainty."""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from c0 import save
from config import MODES, OBJECTIVES, RANDOM_SEEDS, RUN


def read(path):
    return json.loads(path.read_text())


def result_rows():
    draws = {}
    extra = ("labram-factorial",) if (RUN / "grouped-labram-factorial-44.json").is_file() else ()
    for draw in (42, 43, 44):
        rows = {}
        for label in ("fixed", "labram", "cbramod", *extra):
            results = read(RUN / f"grouped-{label}-{draw}.json")
            if rows.keys() & results.keys():
                raise ValueError("Duplicate experimental arm")
            rows.update(results)
        draws[draw] = rows
    names = set(draws[42])
    if any(set(rows) != names for rows in draws.values()):
        raise ValueError("Method sets vary across calibration draws")
    return draws, names


def summarize(draws, names):
    output = {}
    for method in sorted(names):
        rows = [draw[method] for draw in draws.values()]
        averages = {
            objective: {metric: float(np.mean([row[objective]["average"][metric] for row in rows]))
                        for metric in rows[0][objective]["average"]}
            for objective in OBJECTIVES
        }
        dimension = rows[0]["dimension"]
        dimensions = {row["dimension"] for row in rows}
        if dimensions != {dimension}:
            raise ValueError("Feature dimension changed across draws")
        timings = {key: float(np.mean([row["roi_r"]["controls"][key]["average"]["roi_r"] for row in rows]))
                   for key in rows[0]["roi_r"]["controls"]}
        output[method] = {
            "scores": averages,
            "rank": float(np.mean([row["roi_r"]["effective_rank"] for row in rows])),
            "dimension": dimension,
            "readout_parameters": 64 * (dimension + 1),
            "calibration_minutes": [row["fit_minutes"] for row in rows],
            "evaluation_minutes": rows[0]["evaluation_minutes"],
            "controls": timings,
            "cohort_timing_margin": averages["roi_r"]["roi_r"] - max(timings.values()),
        }
    return output


def participant_values(draws, method, objective="roi_r", metric="roi_r"):
    people = sorted(draws[42][method][objective]["per_participant"])
    matrix = np.array([[rows[method][objective]["per_participant"][p][metric] for p in people]
                       for rows in draws.values()])
    if matrix.shape != (3, 5) or not np.isfinite(matrix).all():
        raise ValueError("Invalid draw-by-participant result matrix")
    return matrix


def paired(a, b):
    differences = a - b
    participant = differences.mean(0)
    rng = np.random.default_rng(2027)
    bootstrap = participant[rng.integers(0, len(participant), (10000, len(participant)))].mean(1)
    return {"mean": float(participant.mean()), "positive": int((participant > 0).sum()),
            "negative": int((participant < 0).sum()), "participant_differences": participant.tolist(),
            "participant_sd": float(np.std(participant, ddof=1)),
            "draw_means": differences.mean(1).tolist(),
            "draw_sd": float(np.std(differences.mean(1), ddof=1)),
            "clustered_95": np.quantile(bootstrap, [.025, .975]).tolist()}


def interactions(draws, objective="roi_r"):
    values = {}
    curves = {}
    for backbone in ("labram", "cbramod"):
        pre, random, seeds, band = {}, {}, {}, {}
        for mode in MODES:
            pre[mode] = participant_values(draws, f"{backbone}.pretrained.{mode}", objective)
            seeds[mode] = [participant_values(draws, f"{backbone}.random{seed}.{mode}", objective)
                           for seed in RANDOM_SEEDS]
            random[mode] = np.mean(seeds[mode], axis=0)
            band[mode] = participant_values(draws, f"band.spectral.{mode}", objective)
        pre_gain = pre["common"] - pre["release"]
        random_gain = random["common"] - random["release"]
        interaction = paired(pre_gain, random_gain)
        per_seed = (pre_gain[None, :, :] -
                    (np.asarray(seeds["common"]) - np.asarray(seeds["release"]))).mean((1, 2))
        interaction.update(seed_means=per_seed.tolist(), seed_sd=float(np.std(per_seed, ddof=1)))
        values[backbone] = {"interaction": interaction,
                            "pretrained_preprocessing_gain": paired(pre["common"], pre["release"]),
                            "random_preprocessing_gain": paired(random["common"], random["release"]),
                            **{f"pretrained_minus_random_{m}": paired(pre[m], random[m]) for m in MODES},
                            **{f"pretrained_minus_band_{m}": paired(pre[m], band[m]) for m in MODES}}
        curves[backbone] = [pre[m].mean(0) for m in MODES], [random[m].mean(0) for m in MODES]
    return values, curves


def plot(results, curves):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for ax, (label, (pre, random)) in zip(axes, curves.items()):
        for values, color, init in ((pre, "#16527b", "Pretrained"), (random, "#a24924", "Frozen random")):
            ax.plot((0, 1), np.mean(values, axis=1), color=color, marker="o", linewidth=2.5, label=init)
        ax.set(title=label, xticks=(0, 1), xticklabels=("Release-direct", "Centered 1–45 Hz"))
        ax.legend(frameon=False)
    axes[0].set_ylabel("Participant-macro ROI Pearson r")
    fig.savefig(RUN / "pretraining-interaction.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for index, (label, result) in enumerate(results.items()):
        effects = sorted(result["interaction"]["participant_differences"])
        ax.scatter(np.linspace(index - .24, index + .24, len(effects)), effects, label=label)
    ax.axhline(0., color="0.3", linewidth=1)
    ax.axhline(.02, color="0.6", linestyle="--", linewidth=1)
    ax.set(xticks=(0, 1), xticklabels=list(results), ylabel="Within-participant interaction in ROI Pearson r")
    fig.savefig(RUN / "participant-consistency.png", dpi=160)
    plt.close(fig)


def main():
    draws, names = result_rows()
    rows = summarize(draws, names)
    contrasts, curves = interactions(draws)
    sensitivity, _ = interactions(draws, "r2_eval")
    plot(contrasts, curves)
    save(RUN / "aggregate.json", {"methods": rows, "contrasts": contrasts, "r2_selected_contrasts": sensitivity})
    for method, row in rows.items():
        if not re.search(r"random(17|29|43)", method):
            print(method, row["scores"]["roi_r"]["roi_r"], row["scores"]["roi_r"]["r2_eval"], flush=True)
    for name, rows in contrasts.items():
        interaction = rows["interaction"]
        print(name, "interaction", interaction["mean"], "positive", interaction["positive"], flush=True)


if __name__ == "__main__":
    main()

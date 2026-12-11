"""Validate Stage D results, plot spectral probes and record paired differences."""
import json
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from scipy.stats import spearmanr

from c0 import SEEDS, save
from tokens import LAYERS, RUN

BANDS = ("Delta", "Theta", "Alpha", "Beta", "Low gamma")
REGIONS = ("Frontal", "Central", "Left temporal", "Right temporal", "Posterior")
ROIS = ("roi_r", "r2_eval", "r2_train", "rmse", "retrieval_auc", "recall_at_1")


def load(file):
    return json.loads((RUN / file).read_text(), parse_constant=invalid)


def invalid(value):
    raise ValueError(f"Nonfinite result: {value}")


def paired(left, right, key):
    out = []
    for a, b in zip(left, right):
        a, b = a[key]["per_participant"], b[key]["per_participant"]
        if set(a) != set(b):
            raise ValueError("A comparison has different development participants")
        out.append({p: {metric: a[p][metric] - b[p][metric] for metric in ROIS} for p in a})
    return {"per_draw": out, "participant_mean": {p: {metric: mean(pair[p][metric] for pair in out)
                                                    for metric in ROIS} for p in out[0]}}


def summaries(rows):
    return {key: {metric: mean(r[key]["average"][metric] for r in rows) for metric in ROIS}
            for key in ("roi_r", "r2_eval")}


def plots(probe, layers):
    names = ("Block 3", "Block 6", "Block 9", "Final norm")
    heat = {metric: np.array([[probe[depth]["average"][f"{metric}_{region}_{band}"]
                              for region in range(5) for band in range(5)] for depth in LAYERS])
            for metric in ("r", "r2")}
    fig, ax = plt.subplots(2, 1, figsize=(16, 5.8), layout="constrained")
    for a, (metric, matrix) in zip(ax, heat.items()):
        if metric == "r2":
            norm = TwoSlopeNorm(vmin=min(-.1, matrix.min()), vcenter=0, vmax=max(.1, matrix.max()))
            h = a.imshow(matrix, norm=norm, aspect="auto", cmap="RdBu")
        else:
            h = a.imshow(matrix, vmin=min(0, matrix.min()), vmax=1, aspect="auto", cmap="viridis")
        a.set_yticks(range(4), labels=names)
        a.set_xticks(range(25), labels=BANDS * 5, fontsize=8)
        group_axis = a.secondary_xaxis("top")
        group_axis.set_xticks(range(2, 25, 5), labels=REGIONS)
        group_axis.tick_params(length=0, labelsize=9)
        for index in (4.5, 9.5, 14.5, 19.5):
            a.axvline(index, linewidth=.7, color="white")
        title = "Spectral reconstruction Pearson r" if metric == "r" else "Spectral reconstruction evaluation-mean R²"
        a.set_title(title, loc="left")
        fig.colorbar(h, ax=a, pad=.01)
    fig.savefig(RUN / "spectral-band-region.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.6), layout="constrained")
    overall = heat["r"].mean(1)
    full = [layers[f"{key}.temporal"]["roi_r"]["roi_r"] for key in LAYERS]
    compressed = [layers[f"{key}.temporal.pca128"]["roi_r"]["roi_r"] for key in LAYERS]
    ax[0].plot(names, overall, marker="o", label="Pearson r")
    ax[0].plot(names, heat["r2"].mean(1), marker="o", label="R²")
    ax[0].set(ylabel="Mean spectral score", title="Channel-local spectral probes")
    ax[0].legend(frameon=False)
    ax[1].plot(names, full, marker="o", label="800 features")
    ax[1].plot(names, compressed, marker="o", label="PCA128")
    ax[1].set(ylabel="Mean BOLD ROI Pearson r", title="Four-bin temporal readout")
    ax[1].legend(frameon=False)
    fig.savefig(RUN / "spectral-and-bold-by-depth.png", dpi=170)
    plt.close(fig)
    return {"spectral_r": overall.tolist(), "spectral_r2": heat["r2"].mean(1).tolist(),
            "bold_r": full, "bold_r_pca128": compressed,
            "spearman_full": float(spearmanr(overall, full).statistic),
            "spearman_pca128": float(spearmanr(overall, compressed).statistic)}


def main():
    sections = ("pool", "depth", "residual")
    methods = {}
    for seed in SEEDS:
        rows = {kind: load(f"{kind}-{seed}.json") for kind in sections}
        if any(row["fit"] != rows["pool"]["fit"] or row["dev"] != rows["pool"]["dev"]
               for row in rows.values()):
            raise ValueError("Inconsistent paired participants")
        for kind, row in rows.items():
            for label, values in row["methods"].items():
                methods.setdefault(f"{kind}/{label}", []).append(values)
    if any(len(rows) != len(SEEDS) for rows in methods.values()):
        raise ValueError("Incomplete results")
    summaries_by_method = {name: summaries(rows) for name, rows in methods.items()}
    references = {"band": "pool/release.band", "temporal": "pool/release.temporal",
                  "spectral": "residual/spectral", "matched_spectral": "residual/spectral_grouped"}
    comparisons = {name: {key: {ref: paired(rows, methods[base], key) for ref, base in references.items()}
                           for key in ("roi_r", "r2_eval")} for name, rows in methods.items()}
    save(RUN / "participant-differences.json", comparisons)
    probe = load("probe.json")["methods"]
    if set(probe) != {*LAYERS, "direct"}:
        raise ValueError("Missing spectral probe depths")
    association = plots(probe, {name.split("/")[1]: value for name, value in summaries_by_method.items()
                                if name.startswith("depth/")})
    combined = {}
    for name, summary in summaries_by_method.items():
        rows = methods[name]
        timing = {}
        for objective in ("roi_r", "r2_eval"):
            controls = [r.get("controls", {}).get(objective, r[objective].get("controls")) for r in rows]
            if all(c is not None for c in controls):
                timing[objective] = {"max_mean": max(mean(c[k]["roi_r"] for c in controls) for k in controls[0]),
                                     "min_draw_gap": min(r[objective]["average"]["roi_r"] -
                                                         max(v["roi_r"] for v in c.values())
                                                         for r, c in zip(rows, controls))}
        ref = "matched_spectral" if name == "residual/spectral_plus_context_residual" else "band"
        pair = comparisons[name]["roi_r"][ref]["participant_mean"]
        combined[name] = {"metrics": summary, "dimension": rows[0]["dimension"], "timing": timing,
                          "delta_r": mean(v["roi_r"] for v in pair.values()),
                          "wins": sum(v["roi_r"] > 0 for v in pair.values()),
                          "delta_r2_eval": mean(v["r2_eval"] for v in pair.values())}
    residual = load("residual-42.json")
    aggregate = {"methods": combined, "depth_association": association, "spectral": residual["spectral"],
                 "contextual": residual["contextual"],
                 "probe_means": {k: v["average"] for k, v in probe.items()}}
    save(RUN / "aggregate.json", aggregate)
    for label, row in combined.items():
        print(label, row["dimension"], {k: round(v, 4) for k, v in row["metrics"]["roi_r"].items()},
              row["wins"], flush=True)
    print("Depth association", association, flush=True)


if __name__ == "__main__":
    main()

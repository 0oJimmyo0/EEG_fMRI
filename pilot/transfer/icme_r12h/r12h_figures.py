#!/usr/bin/env python3
"""ICME-R12H public aggregate figures (no participant identifiers or private arrays)."""
from __future__ import annotations

import csv
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12h_common as rc  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _read(name):
    with open(HERE / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


def main() -> int:
    t0 = time.process_time()
    met = _read("R12H_METRICS_SUMMARY.csv")
    useful = _read("R12H_USEFULNESS.csv")
    rev = _read("R12H_REVERSALS_PREFS.csv")
    gains = _read("R12H_ALLOCATION_GAINS.csv")
    contrasts = _read("R12H_READOUT_CONTRASTS.csv")
    colors = {"A": "#1f77b4", "H": "#ff7f0e", "C_rho0.01": "#2ca02c",
              "fixed_norm100": "#d62728", "CV_1SE": "#9467bd"}
    # Figure 1: primary test NMSE vs SNR by teacher/rep/arm (common + planted)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=False)
    metrics_primary = [r for r in met if r["grid"] == "primary" and r["metric"] == "nmse"]
    for ri, rep in enumerate(rc.PRIMARY_REPS):
        for ti, teacher in enumerate(rc.TEACHERS):
            ax = axes[ri, ti]
            for arm in rc.ARMS:
                xs, ys = [], []
                for snr in ("null", "weak", "moderate", "strong"):
                    rr = [r for r in metrics_primary if r["rep"] == rep and r["teacher"] == teacher
                          and r["snr_stratum"] == snr and r["arm"] == arm]
                    if rr:
                        xs.append(0 if snr == "null" else _f(rr[0]["snr"]))
                        ys.append(_f(rr[0]["mean"]))
                if xs:
                    ax.plot(range(len(xs)), ys, marker="o", ms=3, label=arm, color=colors[arm])
            ax.set_xticks(range(4))
            ax.set_xticklabels(["null", "weak", "moderate", "strong"], fontsize=8)
            ax.set_title(f"{rep} | {teacher}", fontsize=9)
            ax.grid(alpha=0.25)
            if ri == 0 and ti == 0:
                ax.legend(fontsize=6, ncol=2)
    fig.suptitle("ICME-R12H Primary Synthetic NMSE by Readout Arm (D=500)")
    fig.tight_layout()
    fig.savefig(HERE / "R12H_FIG_primary_nmse.png", dpi=130)
    plt.close(fig)
    # Figure 2: expected reversal counts and finite reversal rates by pair
    pairs = [f"{a} vs {b}" for a, b in rc.READOUT_PAIRS]
    counts = []
    fin = []
    for a, b in rc.READOUT_PAIRS:
        rr = [r for r in rev if r["grid"] == "reference" and r["arm_a"] == a and r["arm_b"] == b]
        counts.append(int(sum(int(r["expected_reversal"]) for r in rr)))
        fin.append(float(np.mean([_f(r["sign_reversal_rate"]) for r in rr])) if rr else 0.0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].barh(pairs, counts, color="#4c72b0")
    axes[0].set_xlabel("Expected-risk reversal cells (primary reference, D=200)")
    axes[0].set_title("Expected-risk readout-dependent allocation reversals")
    axes[0].grid(axis="x", alpha=0.25)
    axes[1].barh(pairs, fin, color="#dd8452")
    axes[1].set_xlabel("Mean finite-draw sign reversal rate (primary test, D=500)")
    axes[1].set_title("Finite-draw sign disagreement by readout pair")
    axes[1].grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(HERE / "R12H_FIG_reversal_summary.png", dpi=130)
    plt.close(fig)
    # Figure 3: usefulness counts by SNR/arm and readout contrast decomposition
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    prim_u = [r for r in useful if r["grid"] == "primary"]
    for ai, arm in enumerate(rc.ARMS):
        vals = []
        for snr in ("null", "weak", "moderate", "strong"):
            rr = [r for r in prim_u if r["arm"] == arm and r["snr_stratum"] == snr]
            vals.append(int(sum(int(r["useful"]) for r in rr)))
        axes[0].bar(np.arange(4) + (ai - 2) * 0.14, vals, width=0.13, label=arm, color=colors[arm])
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels(["null", "weak", "moderate", "strong"])
    axes[0].set_ylabel("# useful condition×rep cells")
    axes[0].set_title("Demonstrably useful cells by arm and SNR (primary test)")
    axes[0].legend(fontsize=7)
    axes[0].grid(axis="y", alpha=0.25)
    dc = [r for r in contrasts if r["grid"] == "primary" and r["label"] == "pooled"]
    labels = [f"{a[:4]}-{b[:4]}" for a, b in rc.READOUT_PAIRS]
    x = np.arange(len(rc.READOUT_PAIRS))
    en = [np.mean([_f(r["D_energy_mean"]) for r in dc if r["arm_a"] == a and r["arm_b"] == b]) for a, b in rc.READOUT_PAIRS]
    al = [np.mean([_f(r["D_alignment_mean"]) for r in dc if r["arm_a"] == a and r["arm_b"] == b]) for a, b in rc.READOUT_PAIRS]
    axes[1].bar(x, en, label="energy component", color="#4c72b0")
    axes[1].bar(x, al, bottom=en, label="alignment component", color="#c44e52")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
    axes[1].set_ylabel("Mean readout contrast D (NMSE)")
    axes[1].set_title("Primary test readout contrasts (energy+alignment)")
    axes[1].legend(fontsize=7)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(HERE / "R12H_FIG_usefulness_decomposition.png", dpi=130)
    plt.close(fig)
    rc.append_resource_event("figures", {"cpu_s": float(time.process_time() - t0)})
    print("figures written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

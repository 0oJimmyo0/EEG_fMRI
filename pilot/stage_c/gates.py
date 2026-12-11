"""Enforce saved Stage C prerequisites before the next GPU step."""
import json

import numpy as np

from audit import STAGE
from c0 import SEEDS


def c0_gate():
    results = {}
    for seed in SEEDS:
        for tag in ("fixed", "b5"):
            record = json.loads((STAGE / f"c0-{tag}-{seed}.json").read_text())
            for name, row in record["methods"].items():
                results.setdefault(name, []).append(row)
    best = max(results, key=lambda name: np.mean([r["roi_r"]["average"]["roi_r"] for r in results[name]]))
    margins = [r["roi_r"]["average"]["roi_r"] - max(c["average"]["roi_r"] for c in r["controls"].values())
               for r in results[best]]
    if min(margins) <= .02:
        raise ValueError("Aligned fixed reference did not clear timing controls in each draw")
    return best, margins


def views_gate(waveform=False):
    tag = "waveform-qc" if waveform else "view-qc"
    qc = json.loads((STAGE / f"{tag}.json").read_text())
    for split in ("train", "validation"):
        generic, phase = (qc[split][name] for name in ("generic", "phase"))
        if (not all(np.isfinite(list(v.values())).all() for v in (generic, phase))
                or phase["bin_logpower_error"] >= .8 * generic["bin_logpower_error"]
                or abs(phase["strength"] - generic["strength"]) > .01
                or phase["boundary_jump_ratio"] > 1.1
                or phase["covariance_change"] >= generic["covariance_change"]
                or not .8 <= phase["amplitude_q99_ratio"] <= 1.2
                or (not waveform and not 0 < phase["embedding_change"] < 2)):
            raise ValueError(f"Waveform augmentation QC gate failed in {split}")
    return qc

"""Render private, de-identified example and QA-distribution plots."""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from guard import roles
from extract import RELEASE, read_run


def main():
    run = Path(".work/runs/primary-cohort-p0")
    split = json.loads(Path(".work/runs/neurobolt-round2/split.json").read_text())
    roles(split)
    metadata = json.loads(Path(".work/data/neurobolt-release.json").read_text())
    if metadata["sha"] != RELEASE:
        raise ValueError("Wrong release")
    rows = json.loads((run / "dataset-qa-private.json").read_text())
    scan = max((s for s in split["train"]),
              key=lambda s: rows[s]["eeg"]["peak_microvolts_by_channel"]["max"])
    channels = json.loads(Path(".work/runs/cbramod-pilot/manifest.json").read_text())["channels"]
    eeg, triggers, bold, frames, qc = read_run(scan, Path(os.environ["NEUROBOLT_DATA"]),
                                                {x["rfilename"]: x for x in metadata["siblings"]},
                                                channels, split)
    train_rows = [v for v in rows.values() if v["role"] == "train"]

    fig, ax = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    peak_channel, peak_sample = np.unravel_index(np.argmax(np.abs(eeg)), eeg.shape)
    left, right = max(0, peak_sample - 200), min(eeg.shape[1], peak_sample + 200)
    seconds = (np.arange(left, right) - peak_sample) / 200
    trace = eeg[peak_channel, left:right]
    ax[0, 0].plot(seconds, trace, lw=.7)
    ax[0, 0].axvline(0, color="black", lw=.7)
    ax[0, 0].axhline(500, color="tab:red", lw=.6, ls="--")
    ax[0, 0].axhline(-500, color="tab:red", lw=.6, ls="--")
    ax[0, 0].set(title="Largest-amplitude training EEG excursion", xlabel="Seconds from peak", ylabel="Amplitude (µV)")
    intervals = rows[scan]["boundary_annotations"]
    for interval in intervals:
        start = interval["onset"]
        end = start + interval["duration"]
        ax[0, 1].axvspan(start, end, color="tab:red", alpha=.15)
    trigger_seconds = triggers / 200
    ax[0, 1].plot(trigger_seconds[:20], np.ones(min(20, len(trigger_seconds))), "|", color="black")
    ax[0, 1].set(title="Boundary annotation and scanner trigger intervals", xlabel="Seconds", yticks=[])
    ax[1, 0].plot(np.arange(min(180, len(bold))) * 2.1, bold[:180, :6], lw=.8)
    ax[1, 0].set(title="Example release-direct BOLD time courses (six ROIs)", xlabel="Seconds", ylabel="Stored signal")
    rms = [v["eeg"]["rms_microvolts_by_channel"]["median"] for v in train_rows]
    peaks = [v["eeg"]["peak_microvolts_by_channel"]["max"] for v in train_rows]
    q95 = [v["bold"]["roi_q95_absolute_amplitude"]["median"] for v in train_rows]
    over = [v["eeg"]["sample_fraction_above_500_microvolts"] for v in train_rows]
    ax[1, 1].boxplot([rms, peaks, q95], tick_labels=["EEG channel RMS\n(µV)", "EEG max |µV|", "BOLD ROI q95"])
    ax[1, 1].set(title="Per-scan signal QC summaries")
    ax[2, 0].scatter(rms, peaks)
    ax[2, 0].set(title="Training-scan EEG amplitude QC", xlabel="Median channel RMS (µV)", ylabel="Scan max |µV|")
    ax[2, 1].scatter(q95, over)
    ax[2, 1].set(title="Large-amplitude sample fraction", xlabel="Median ROI |signal| q95", ylabel="EEG fraction |x| > 500 µV")
    out = run / "qa-overview-private.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    os.chmod(out, 0o600)
    print("Private QA plots saved without scan or participant labels.")


if __name__ == "__main__":
    main()

"""Compare one permitted released run with upstream preprocessing in memory."""
import json
import os
from pathlib import Path
import subprocess

import mne
import numpy as np
from scipy.signal import butter, filtfilt, welch

from audit import CHANNELS, ROUND2, STAGE, audited
from c0 import save
from extract import FS, read_run
from protocol import allowed_scans, windows


def main():
    audit = audited()
    upstream = Path(".work/upstream/NeuroBOLT")
    revision = subprocess.check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True).strip()
    if revision != "b51b966516a9b0c0a87e6ee6a7b997101a443394":
        raise ValueError("Unexpected NeuroBOLT code revision")
    split = json.loads((ROUND2 / "split.json").read_text())
    scan = allowed_scans(split, ("train",))[0]
    metadata = json.loads(Path(".work/data/neurobolt-release.json").read_text())
    files = {f["rfilename"]: f for f in metadata["siblings"]}
    eeg, ends, _, frame_ids, _ = read_run(scan, Path(os.environ["NEUROBOLT_DATA"]), files, CHANNELS, split)
    raw = mne.io.read_raw_eeglab(Path(os.environ["NEUROBOLT_DATA"]) / "EEG" / f"{scan}_eeg.set",
                                preload=True, verbose="ERROR")
    raw.resample(FS, verbose="ERROR")
    raw.filter(l_freq=.5, h_freq=None, verbose="ERROR")
    picks = [i for i, name in enumerate(raw.ch_names) if name.upper().rstrip("'") in CHANNELS]
    rng = np.random.default_rng(42)
    subset = ends[rng.choice(len(ends), 32, replace=False)]
    x = windows(eeg, subset)
    filtered = windows(raw.get_data(picks=picks, units="uV"), subset)
    filtered -= filtered.mean(-1, keepdims=True)
    f, p = welch(eeg, fs=FS, nperseg=4000)
    _, pp = welch(raw.get_data(picks=picks, units="uV"), fs=FS, nperseg=4000)
    low = (f >= .1) & (f < .5)
    # Use the full ROI series so filter edges and normalization match the loader.
    import pandas as pd
    pkl = Path(os.environ["NEUROBOLT_DATA"]) / "fMRI_difumo" / f"{scan}_difumo64_roi.pkl"
    full = pd.read_pickle(pkl)[audit["roi_order"]].to_numpy()
    b, a = butter(5, .15, btype="lowpass", fs=1 / 2.1)
    alt = filtfilt(b, a, full, axis=0)
    alt -= alt.mean(0)
    alt /= np.quantile(np.abs(alt), .95, axis=0) + 1e-8
    record = {
        "neurobolt_code_revision": revision,
        "eeg_median_subhalf_hz_fraction_reference": float(np.median(p[:, low].sum(1) / p.sum(1))),
        "eeg_median_subhalf_hz_fraction_upstream_filter": float(np.median(pp[:, low].sum(1) / pp.sum(1))),
        "eeg_median_abs_epoch_mean_uv_reference": float(np.median(np.abs(x.mean(-1)))),
        "eeg_relative_delta_after_upstream_filter_and_demean": float(np.linalg.norm(filtered - x) / np.linalg.norm(x)),
        "bold_median_q95_reference": float(np.median(np.quantile(np.abs(full - full.mean(0)), .95, axis=0))),
        "bold_median_q95_upstream": float(np.median(np.quantile(np.abs(alt), .95, axis=0))),
        "bold_rms_difference_upstream": float(np.sqrt(np.square(alt[frame_ids] - full[frame_ids]).mean())),
    }
    save(STAGE / "preprocessing-check.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    main()

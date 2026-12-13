"""Run checksum, alignment, EEG and full-ROI QA on P0 train/dev scans only."""

import json
import os
from pathlib import Path

import mne
import numpy as np
from scipy.signal import welch

from guard import require_scans, roles
from extract import RELEASE, digest, read_run

RUN = Path(".work/runs/primary-cohort-p0")


def quantiles(x):
    x = np.asarray(x, dtype=np.float64)
    return {"min": float(np.min(x)), "median": float(np.median(x)),
            "p95": float(np.quantile(x, .95)), "max": float(np.max(x))}


def eeg_quality(eeg):
    # Values are descriptive QC only; they do not define exclusion or model selection.
    finite = np.isfinite(eeg)
    if not finite.all():
        raise ValueError("Nonfinite EEG")
    channel_rms = np.sqrt(np.mean(np.square(eeg, dtype=np.float64), axis=1))
    channel_peak = np.max(np.abs(eeg), axis=1)
    one_second = eeg[:, :eeg.shape[1] // 200 * 200].reshape(eeg.shape[0], -1, 200)
    flat_fraction = float(np.mean(np.ptp(one_second, axis=-1) < 1e-6))
    repeat_fraction = float(np.mean(np.diff(eeg, axis=1) == 0))
    high = np.mean(np.abs(eeg) > 500)
    freq, density = welch(eeg.astype(np.float64), fs=200, nperseg=2000, axis=1)
    ranges = ((.5, 4), (4, 8), (8, 13), (13, 30), (30, 45))
    band_power = {}
    for lo, hi in ranges:
        use = (freq >= lo) & (freq < hi)
        band_power[f"{lo:g}-{hi:g}Hz"] = quantiles(np.log10(np.maximum(np.sum(density[:, use], axis=1), 1e-18)))
    line = {}
    total = (freq >= .5) & (freq <= 45)
    for hz in (50, 60):
        window = (freq >= hz - 1) & (freq <= hz + 1)
        line[str(hz)] = float(np.sum(density[:, window]) / max(np.sum(density[:, total]), 1e-18))
    return {
        "rms_microvolts_by_channel": quantiles(channel_rms),
        "peak_microvolts_by_channel": quantiles(channel_peak),
        "exact_repeat_sample_fraction": repeat_fraction,
        "flat_one_second_channel_fraction": flat_fraction,
        "sample_fraction_above_500_microvolts": float(high),
        "log10_band_power_by_channel": band_power,
        "50_60_hz_relative_power": line,
    }


def target_quality(target):
    if target.ndim != 2 or target.shape[1] != 64 or not np.isfinite(target).all():
        raise ValueError("Invalid full-ROI target array")
    var = target.var(axis=0)
    q95 = np.quantile(np.abs(target), .95, axis=0)
    return {
        "shape": list(target.shape),
        "constant_or_near_constant_roi_count": int(np.sum(var < 1e-10)),
        "roi_temporal_variance": quantiles(var),
        "roi_q95_absolute_amplitude": quantiles(q95),
        "overall_mean": float(target.mean()),
        "overall_sd": float(target.std()),
    }


def main():
    manifest = json.loads((RUN / "manifest.json").read_text())
    split = json.loads(Path(".work/runs/neurobolt-round2/split.json").read_text())
    allowed = roles(split)
    train = require_scans(manifest["roles"]["train"], "train", allowed)
    dev = require_scans(manifest["roles"]["dev"], "dev", allowed)
    if len(train) != 15 or len(dev) != 6 or set(train) & set(dev):
        raise ValueError("P0 cohort mismatch")
    release = json.loads(Path(".work/data/neurobolt-release.json").read_text())
    if release["sha"] != RELEASE or release["sha"] != manifest["release"]:
        raise ValueError("Release mismatch")
    files = {f["rfilename"]: f for f in release["siblings"]}
    prior = json.loads(Path(".work/runs/neurobolt-scaling-12/scan-verification.json").read_text())
    if set(prior) != set(train) | set(dev):
        raise ValueError("Prior official-preprocessing audit does not cover exactly P0 scans")
    data_root = Path(os.environ["NEUROBOLT_DATA"])
    rows = {}
    for role, scans in (("train", train), ("dev", dev)):
        require_scans(scans, role, allowed)
        for scan in scans:
            eeg, triggers, target, frames, qc = read_run(scan, data_root, files,
                                                           manifest_channels(), split)
            with np.load(Path(".work/runs/neurobolt-round2/context") / f"{scan}.npz",
                         allow_pickle=False) as cache:
                if (not np.array_equal(frames, cache["frames"])
                        or not np.array_equal(triggers, cache["trigger_samples"])
                        or not np.array_equal(target, cache["bold"])):
                    raise ValueError("Source/cache frame, trigger, or target mismatch")
                if target.shape != (567, 64):
                    raise ValueError("Unexpected target dimensions")
            if len(set(qc["channels"])) != 26 or qc["roi_columns"] != manifest_roi_order():
                raise ValueError("Channel or ROI order mismatch")
            if len(triggers) != 567 or len(frames) != 567 or not np.allclose(np.diff(triggers), 420, atol=2, rtol=0):
                raise ValueError("Frame/trigger count or spacing mismatch")
            rows[scan] = {
                "role": role,
                "frames": len(frames),
                "all_scanner_events": int(qc["triggers"]),
                "source_rate_hz": float(qc["source_rate"]),
                "channels": int(len(qc["channels"])),
                "roi_count": int(len(qc["roi_columns"])),
                "trigger_spacing_samples_median": float(np.median(np.diff(triggers))),
                "boundary_annotations": prior[scan]["boundaries"],
                "boundary_overlapping_windows": int(prior[scan]["epoch_boundary_overlaps"]),
                "preprocessing_max_abs_difference_uv_vs_official": float(prior[scan]["eeg_max_difference_uv"]),
                "eeg": eeg_quality(eeg),
                "bold": target_quality(target),
            }
            print(f"QA completed {len(rows)}/21 permitted scans", flush=True)
    out = RUN / "dataset-qa-private.json"
    temp = out.with_suffix(".partial")
    temp.write_text(json.dumps(rows, sort_keys=True, indent=2) + "\n")
    os.chmod(temp, 0o600)
    temp.replace(out)
    print("P0 dataset QA passed for 15 training and 6 development scans; test data untouched.")


def manifest_channels():
    return json.loads(Path(".work/runs/cbramod-pilot/manifest.json").read_text())["channels"]


def manifest_roi_order():
    return json.loads(Path(".work/runs/cbramod-pilot/manifest.json").read_text())["roi_order"]


if __name__ == "__main__":
    mne.set_log_level("ERROR")
    main()

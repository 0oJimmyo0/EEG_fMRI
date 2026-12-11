"""Verify and window independent, preprocessed eyes-closed EEG."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import mne
import numpy as np
from scipy.signal import resample_poly

from audit import CHANNELS, STAGE
from extract import digest

ROOT = Path(".work/data/lemon")
URL = ("https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/"
       "EEG_MPILMBB_LEMON/EEG_Preprocessed_BIDS_ID/EEG_Preprocessed/")
REGISTRY_SHA = "024a1ca357cc7c1294e93a5fbaaac8417e3251586f2a9a9d762046ef5b38370c"
REGISTRY_URL = ("https://raw.githubusercontent.com/vferat/pycrostates/"
                "068e42cc67bc1c808959dd8cac1ecc4d02db57e9/pycrostates/datasets/lemon/"
                "data/PREPROCESSED_LEMON_registry.txt")
COMMON = [ch for ch in CHANNELS if ch not in {"FPZ", "FT9", "FT10", "TP9", "TP10", "T7"}]
LENGTH = 3200


class IneligibleRecording(ValueError):
    """EEG file passed checksum validation but fails the study protocol."""


def fetch(name, registry):
    path = ROOT / name
    if path.exists():
        if digest(path) != registry[name]:
            raise ValueError("Recorded EEG file checksum mismatch")
        return path
    with urlopen(URL + name, timeout=60) as response:
        partial = path.with_suffix(path.suffix + ".partial")
        with partial.open("wb") as stream:
            while block := response.read(1 << 20):
                stream.write(block)
    if digest(partial) != registry[name]:
        raise ValueError("Downloaded EEG file checksum mismatch")
    partial.replace(path)
    return path


def segments(raw):
    """EEGLAB boundaries are half-sample joins. Duration means samples already removed."""
    rate = raw.info["sfreq"]
    cuts = [0]
    for annotation in raw.annotations:
        desc = annotation["description"].lower()
        a = (annotation["onset"] - raw.first_time) * rate
        if desc == "boundary":
            cuts.append(int(np.ceil(a)))
        elif desc not in {"4", "5", "32766"}:
            raise IneligibleRecording("Unknown LEMON event type")
    cuts.append(raw.n_times)
    if len(cuts) < 3 or max(np.diff(cuts)) > 61 * rate or min(np.diff(cuts)) < 0:
        raise IneligibleRecording("Unverified condition or recording boundary")
    yield from zip(cuts, cuts[1:])


def prepare(subject, registry):
    names = [f"sub-{subject}_EC.{kind}" for kind in ("fdt", "set")]
    _, header = [fetch(name, registry) for name in names]
    raw = mne.io.read_raw_eeglab(header, preload=False, verbose="ERROR")
    present = {name.upper(): name for name in raw.ch_names}
    rate = raw.info["sfreq"]
    record = {"source_hz": rate, "n_channels": len(raw.ch_names),
              "annotations": sorted(set(raw.annotations.description)),
              "counts": {str(kind): int((raw.annotations.description == kind).sum())
                         for kind in set(raw.annotations.description)},
              "sha256": {name: registry[name] for name in names},
              "missing": [name for name in COMMON if name not in present]}
    print(record, flush=True)
    if record["missing"] or not len(raw.annotations):
        raise IneligibleRecording("Missing channel(s) or unverified recording discontinuities")
    from fractions import Fraction
    factor = Fraction(200 / rate).limit_denominator()
    pieces = []
    intervals = []
    for start, stop in segments(raw):
        if (stop - start) / rate < 16:
            continue
        eeg = raw.get_data(picks=[present[ch] for ch in COMMON], start=start, stop=stop, units="uV")
        eeg = resample_poly(eeg, factor.numerator, factor.denominator, axis=-1)
        n = eeg.shape[-1] // LENGTH
        intervals.append([int(start), int(stop), n])
        pieces.extend(eeg[:, i * LENGTH:(i + 1) * LENGTH].astype(np.float32) for i in range(n))
    if not pieces or not np.isfinite(pieces).all():
        raise IneligibleRecording("No valid non-overlapping 16-second windows")
    return np.stack(pieces), dict(record, intervals=intervals, windows=len(pieces),
                                  median_channel_sd_uv=float(np.median(np.std(pieces, axis=-1))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "cohort"))
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    registry_path = ROOT / "registry.txt"
    if not registry_path.exists():
        with urlopen(REGISTRY_URL, timeout=30) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != REGISTRY_SHA:
            raise ValueError("Unexpected upstream registry contents")
        registry_path.write_bytes(content)
    if digest(registry_path) != REGISTRY_SHA:
        raise ValueError("LEMON source registry changed")
    registry = dict(line.split() for line in registry_path.read_text().splitlines())
    if args.phase == "cohort" and not (STAGE / "lemon-smoke.json").exists():
        raise ValueError("LEMON smoke test has not passed")
    out = STAGE / "lemon"
    out.mkdir(exist_ok=True)
    candidates = {name.split("_")[0].removeprefix("sub-") for name in registry if name.endswith("_EC.set")}
    subjects = sorted(candidates)[:3] if args.phase == "smoke" else sorted(
        candidates, key=lambda sub: hashlib.sha256(f"stage-c-v1:{sub}".encode()).hexdigest())

    accepted, excluded = {}, {}
    for subject in subjects:
        try:
            x, details = prepare(subject, registry)
        except IneligibleRecording as error:
            excluded[subject] = str(error)
            continue
        target = out / f"{subject}.npz"
        temp = target.with_suffix(".partial")
        with temp.open("wb") as stream:
            np.savez(stream, eeg=x, channels=COMMON)
        temp.replace(target)
        accepted[subject] = details
        if args.phase == "cohort" and len(accepted) == 24:
            break
    if len(accepted) < (2 if args.phase == "smoke" else 20):
        print("Exclusions", excluded, flush=True)
        raise ValueError("Too few compatible LEMON recordings")
    people = list(accepted)
    held_out = min(5, max(1, len(people) // 5))
    record = {"channels": COMMON, "accepted": accepted, "excluded": excluded,
              "train": people[:-held_out], "validation": people[-held_out:],
              "hours": sum(v["windows"] for v in accepted.values()) * 16 / 3600}
    path = STAGE / f"lemon-{args.phase}.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"LEMON {args.phase}: {len(accepted)} participants, {record['hours']:.3g} hours", flush=True)


if __name__ == "__main__":
    main()

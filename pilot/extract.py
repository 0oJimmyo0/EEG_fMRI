"""Cache verified NeuroBOLT EEG-before-BOLD windows and frozen LaBraM features."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import mne
import numpy as np
import pandas as pd
from scipy import signal
import torch


FS = 200
HISTORY = 16
TR = 2.1
SESSION = re.compile(r"sub\d+-scan\d+")
RELEASE = "dcec0d2c7fb2e8902b54f5b0245e847667937ea4"
BANDS = ((0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45))


def split_recordings(metadata):
    scans = sorted({
        SESSION.match(Path(f["rfilename"]).name)[0]
        for f in metadata["siblings"]
        if f["rfilename"].startswith("fMRI_difumo64/") and f["rfilename"].endswith(".pkl")
    })
    subjects = sorted({s.split("-")[0] for s in scans})
    if len(subjects) != 22 or len(scans) != 29:
        raise ValueError("Unexpected release cohort")
    order = np.random.default_rng(42).permutation(subjects).tolist()
    return {
        "train": [s for s in scans if s.split("-")[0] in order[:12]],
        "dev": [s for s in scans if s.split("-")[0] in order[12:17]],
        "test": [s for s in scans if s.split("-")[0] in order[17:]],
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_inputs(scan, root, files):
    expected = {
        f"EEG_set/{scan}_eeg.set": root / "EEG" / f"{scan}_eeg.set",
        f"EEG_set/{scan}_eeg.fdt": root / "EEG" / f"{scan}_eeg.fdt",
        f"fMRI_difumo64/{scan}_difumo64_roi.pkl": root / "fMRI_difumo" / f"{scan}_difumo64_roi.pkl",
    }
    for key, path in expected.items():
        if digest(path) != files[key]["lfs"]["sha256"]:
            raise ValueError(f"Release checksum mismatch for {path.suffix}")
    return list(expected.values())


def read_run(scan, root, files, vocabulary):
    eeg_set, _, bold_path = verify_inputs(scan, root, files)
    raw = mne.io.read_raw_eeglab(eeg_set, preload=True, verbose="ERROR")
    names = [name.upper().rstrip("'") for name in raw.ch_names]
    picks = [i for i, name in enumerate(names) if name in vocabulary]
    channels = [names[i] for i in picks]
    if len(channels) != 26 or len(set(channels)) != 26:
        raise ValueError(f"Expected 26 supported EEG channels, found {channels}")
    # Extract triggers before resampling, and let MNE map the event samples.
    events, labels = mne.events_from_annotations(raw, verbose="ERROR")
    events = events[events[:, 2] == labels["R149"]]
    source_rate = raw.info["sfreq"]
    if source_rate != FS:
        raw, events = raw.resample(FS, events=events, verbose="ERROR")
    trigger_samples = events[:, 0] - raw.first_samp
    # This pickle is read only after its SHA-256 matches the publisher's release.
    frame = pd.read_pickle(bold_path)
    roi = frame.drop(columns=["global signal clean", "global signal raw"])
    if len(roi) != len(trigger_samples) or roi.shape[1] != 64:
        raise ValueError(f"Trigger/ROI mismatch: {len(trigger_samples)} vs {roi.shape}")
    if not np.allclose(np.diff(trigger_samples), TR * FS, atol=2, rtol=0):
        raise ValueError("Irregular scanner triggers")
    eeg = raw.get_data(picks=picks, units="uV").astype(np.float32)
    valid = np.flatnonzero((trigger_samples >= HISTORY * FS) & (trigger_samples <= eeg.shape[1]))
    bold = roi.to_numpy(dtype=np.float32)[valid]
    if not (np.isfinite(eeg).all() and np.isfinite(bold).all()):
        raise ValueError("Nonfinite EEG or BOLD")
    qc = {
        "source_rate": source_rate,
        "channels": channels,
        "roi_columns": roi.columns.to_list(),
        "triggers": len(trigger_samples),
        "first_trigger": int(trigger_samples[0]),
        "last_trigger": int(trigger_samples[-1]),
        "samples": eeg.shape[1],
        "usable_frames": len(valid),
    }
    return eeg, trigger_samples[valid], bold, valid, qc


def load_encoder(root, checkpoint, device):
    sys.path.insert(0, str(root))
    from modeling_finetune import labram_base_patch200_200
    from utils import standard_1020

    model = labram_base_patch200_200(num_classes=0, use_mean_pooling=False, init_values=0.1)
    # The released checkpoint includes trusted NumPy metadata. Load tensor
    # weights with the restricted unpickler and allow only required types.
    with torch.serialization.safe_globals([
        argparse.Namespace,
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        np.dtypes.Float64DType,
        np.dtypes.Float32DType,
    ]):
        loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = loaded.get("model", loaded.get("module", loaded))
    if any(key.startswith("student.") for key in state):
        state = {key.removeprefix("student."): value for key, value in state.items()
                 if key.startswith("student.")}
    report = model.load_state_dict(state, strict=False)
    if report.missing_keys or any(
        not key.startswith(("head.", "lm_head.", "mask_token"))
        for key in report.unexpected_keys
    ):
        raise ValueError(f"Unexpected checkpoint mapping: {report}")
    model.eval().requires_grad_(False)
    return model.to(device), standard_1020


def embed(eeg, ends, model, input_channels, device, batch_size):
    frequencies, _ = signal.welch(np.zeros(HISTORY * FS), fs=FS, nperseg=400)
    indices = [(frequencies >= low) & (frequencies < high) for low, high in BANDS]
    band_features, temporal = [], []
    for start in range(0, len(ends), batch_size):
        windows = np.stack([eeg[:, end - HISTORY * FS:end]
                            for end in ends[start:start + batch_size]])
        _, density = signal.welch(windows, fs=FS, nperseg=400, axis=-1)
        band_features.append(np.stack([
            np.log(np.maximum(density[..., band].sum(-1), 1e-12)) for band in indices
        ], axis=-1).reshape(len(windows), -1))
        # Encode each second independently. A visible token must not have
        # attended to a hidden second before a predictive view is sampled.
        patches = windows.reshape(len(windows), eeg.shape[0], HISTORY, FS)
        patches = patches.transpose(0, 2, 1, 3).reshape(-1, eeg.shape[0], 1, FS)
        x = torch.from_numpy(patches).to(device) / 100
        with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
            tokens = model.forward_features(x, input_chans=input_channels, return_patch_tokens=True)
            tokens = tokens.mean(dim=1).reshape(len(windows), HISTORY, 200)
        temporal.append(tokens.float().cpu().numpy().astype(np.float16))
    return np.concatenate(band_features), np.concatenate(temporal)


def embed_context(eeg, ends, model, channels, device, batch_size):
    """Encode contiguous four-second blocks and complete pre-trigger windows."""
    out = {key: [] for key in ("ctx4", "ctx16", "band4")}
    original_positions = model.time_embed
    sliced_positions = {
        n: torch.nn.Parameter(original_positions[:, :n].detach(), requires_grad=False)
        for n in (4, HISTORY)
    }
    try:
        for start in range(0, len(ends), batch_size):
            batch = ends[start:start + batch_size]
            windows = np.stack([eeg[:, end - HISTORY * FS:end] for end in batch])
            blocks = windows.reshape(len(batch), eeg.shape[0], 4, 4 * FS)
            frequency, density = signal.welch(blocks, fs=FS, nperseg=400, axis=-1)
            bands = [np.log(np.maximum(density[..., (frequency >= lo) & (frequency < hi)].sum(-1), 1e-12))
                     for lo, hi in BANDS]
            out["band4"].append(np.stack(bands, axis=-1).transpose(0, 2, 1, 3).reshape(len(batch), -1))
            patches = windows.reshape(len(batch), eeg.shape[0], HISTORY, FS)
            for n in (4, HISTORY):
                model.time_embed = sliced_positions[n]
                x = patches.reshape(len(batch), eeg.shape[0], HISTORY // n, n, FS)
                x = x.transpose(0, 2, 1, 3, 4).reshape(-1, eeg.shape[0], n, FS)
                x = torch.from_numpy(x).to(device) / 100
                with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
                    t = model.forward_features(x, input_chans=channels, return_patch_tokens=True)
                    t = t.reshape(len(x), eeg.shape[0], n, 200).mean(dim=1)
                out[f"ctx{n}"].append(t.float().cpu().numpy().reshape(len(batch), HISTORY, 200).astype(np.float16))
    finally:
        model.time_embed = original_positions
    return {key: np.concatenate(value) for key, value in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "release", "labram", "checkpoint", "run"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--smoke", type=int)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--contextual", action="store_true")
    p.add_argument("--groups", nargs="+", choices=("train", "dev", "test"), default=["train", "dev"])
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    metadata = json.loads(args.release.read_text())
    if metadata["sha"] != RELEASE:
        raise ValueError("Unexpected data revision")
    split = split_recordings(metadata)
    files = {f["rfilename"]: f for f in metadata["siblings"]}
    cache = args.run / ("context" if args.contextual else "cache")
    cache.mkdir(parents=True, exist_ok=True)
    (args.run / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    mne.set_log_level("ERROR")
    device = torch.device(args.device)
    model, vocabulary = load_encoder(args.labram.resolve(), args.checkpoint, device)
    print(f"encoder_params={sum(p.numel() for p in model.parameters())} device={device}", flush=True)
    scans = sum([split[group] for group in args.groups], [])
    if args.smoke:
        scans = scans[:args.smoke]
    for scan in scans:
        out = cache / f"{scan}.npz"
        if out.exists():
            continue
        tick = time.monotonic()
        eeg, ends, bold, frames, qc = read_run(scan, args.data, files, vocabulary)
        # The same window supports band-power and frozen-token baselines.
        input_channels = [0] + [vocabulary.index(ch) + 1 for ch in qc["channels"]]
        if args.contextual:
            features = embed_context(eeg, ends, model, input_channels, device, args.batch_size)
        else:
            band, tokens = embed(eeg, ends, model, input_channels, device, args.batch_size)
            features = {"band": band, "tokens": tokens}
        if not all(np.isfinite(array).all() for array in features.values()):
            raise ValueError("Nonfinite feature cache")
        temp = out.with_suffix(".partial")
        with temp.open("wb") as stream:
            np.savez(stream, **features, bold=bold, frames=frames,
                     trigger_samples=ends, qc=json.dumps(qc))
        temp.replace(out)
        print(f"Cached {list(features)}, BOLD {bold.shape}, source {qc['source_rate']} Hz, "
              f"{qc['triggers']} triggers in {time.monotonic() - tick:.1f}s", flush=True)
    if device.type == "cuda":
        print(f"peak_cuda_mib={torch.cuda.max_memory_allocated() / 2**20:.1f}", flush=True)


if __name__ == "__main__":
    main()

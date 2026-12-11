"""Replay audited EEG–BOLD pairs with frozen channel-by-time LaBraM tokens."""
import argparse
import json
import os
from pathlib import Path

import mne
import numpy as np
from scipy.signal import welch
import torch

from audit import CHANNELS, ROUND2, audited, cache
from c0 import save
from extract import BANDS, FS, HISTORY, digest, load_encoder, read_run
from features import REGIONS, channel_time_tokens
from protocol import allowed_scans, windows

RUN = Path(".work/runs/stage-d-v1")
LAYERS = ("early", "intermediate", "late", "final")
HOOKS = dict(zip(LAYERS, (3, 6, 9)))
PREPROCESS = ("release", "upstream", "common")
REGION_PICKS = tuple([CHANNELS.index(ch) for ch in group.split()] for group in REGIONS)
SHARED = dict(fs=FS, history=HISTORY, layers=LAYERS, hooks=HOOKS, amp="fp16", stage="d-v1")


def band_power(batch):
    blocks = batch.reshape(len(batch), len(CHANNELS), 4, 4 * FS)
    freq, density = welch(blocks, fs=FS, nperseg=400, axis=-1)
    return np.stack([np.log(np.maximum(density[..., (freq >= lo) & (freq < hi)].sum(-1), 1e-12))
                     for lo, hi in BANDS], axis=-1)


def bins(tokens):
    return tokens.reshape(len(tokens), len(CHANNELS), 4, 4, tokens.shape[-1]).mean(axis=3, dtype=np.float32)


def pooling(tokens):
    # The input has channel-major, then time-bin-major ordering.
    return {
        "global": tokens.mean((1, 2)),
        "temporal": tokens.mean(1).reshape(len(tokens), -1),
        "regions": np.concatenate([tokens[:, sel].mean((1, 2)) for sel in REGION_PICKS], axis=1),
        "regions_time": np.concatenate([tokens[:, sel].mean(1).reshape(len(tokens), -1)
                                        for sel in REGION_PICKS], axis=1),
        "channels": tokens.mean(2).reshape(len(tokens), -1),
    }


def waveforms(eeg, ends, mode):
    if mode == "release":
        return windows(eeg, ends)
    if np.max(ends) >= eeg.shape[1]:
        raise ValueError("Missing inclusive endpoint for upstream epoch baseline")
    extended = windows(eeg, ends + 1, HISTORY * FS + 1)
    # The upstream baseline uses the inclusive scanner-trigger endpoint.
    return extended[..., :-1] - extended.mean(axis=-1, keepdims=True)


def forward(model, x, picks, captures):
    captures.clear()
    source = torch.from_numpy(x.reshape(len(x), len(CHANNELS), HISTORY, FS)).cuda() / 100
    with torch.inference_mode(), torch.autocast("cuda"):
        final = model.forward_features(source, input_chans=picks, return_patch_tokens=True)
        batch = dict(captures, final=final)
        return {layer: channel_time_tokens(t, len(CHANNELS)).float().cpu().numpy() for layer, t in batch.items()}


def hook(captures, layer):
    def record(_module, _inputs, output):
        captures[layer] = output[:, 1:, :]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=PREPROCESS)
    args = parser.parse_args()
    mode = args.mode
    provenance = audited()
    split = json.loads((ROUND2 / "split.json").read_text())
    metadata = json.loads(Path(".work/data/neurobolt-release.json").read_text())
    files = {f["rfilename"]: f for f in metadata["siblings"]}
    model, vocab = load_encoder(Path(os.environ["LABRAM_ROOT"]).resolve(),
                                Path(os.environ["LABRAM_CHECKPOINT"]), torch.device("cuda"))
    if len(model.blocks) != 12 or model.time_embed.shape[1] != HISTORY or torch.cuda.device_count() != 1:
        raise ValueError("Expected the pinned 12-block LaBraM Base and one GPU")
    picks = [0] + [vocab.index(ch) + 1 for ch in CHANNELS]
    captures = {}
    handles = [model.blocks[index - 1].register_forward_hook(hook(captures, layer))
               for layer, index in HOOKS.items()] if mode == "release" else []
    destination = RUN / mode
    destination.mkdir(parents=True, exist_ok=True)
    results = {}
    try:
        for scan in allowed_scans(split):
            eeg, ends, targets, frames, qc = read_run(scan, Path(os.environ["NEUROBOLT_DATA"]), files, vocab, split)
            with cache(scan, "context", provenance) as z:
                if (qc["channels"] != CHANNELS or not np.array_equal(ends, z["trigger_samples"])
                        or not np.array_equal(frames, z["frames"]) or not np.array_equal(targets, z["bold"])):
                    raise ValueError("Stage D pairing does not match the audited cache")
                reference = z["ctx16"].astype(np.float32)
                reference_band = z["band4"]
            if mode != "release":
                # The audited release is resampled first, then MNE applies its default FIR.
                limits = (.5, None) if mode == "upstream" else (1., 45.)
                eeg = mne.filter.filter_data(eeg.astype(np.float64), FS, *limits, verbose="ERROR").astype(np.float32)
            arrays = {"spectral": [], "global": [], "temporal": [], "regions": [], "regions_time": [], "channels": []}
            mapping = {}
            if mode == "release":
                for layer in LAYERS:
                    mapping[layer] = np.lib.format.open_memmap(
                        destination / f"{scan}-{layer}.partial", mode="w+", dtype=np.float16,
                        shape=(len(ends), len(CHANNELS), HISTORY, 200))
            replay = []
            for start in range(0, len(ends), 8):
                bounds = slice(start, start + 8)
                wave = waveforms(eeg, ends[bounds], mode)
                arrays["spectral"].append(band_power(wave))
                batch = forward(model, wave, picks, captures)
                if any(not np.isfinite(t).all() for t in batch.values()):
                    raise ValueError("Nonfinite contextual tokens")
                if mode == "release":
                    replay.append(batch["final"].mean(1))
                    for layer, data in batch.items():
                        mapping[layer][bounds] = data
                for key, value in pooling(bins(batch["final"])).items():
                    arrays[key].append(value)
            arrays = {key: np.concatenate(value) for key, value in arrays.items()}
            entry = {"source": provenance["hashes"][scan]["context"], "n_frames": len(frames), "tokens": {}}
            if mode == "release":
                error = np.linalg.norm(np.concatenate(replay) - reference) / np.linalg.norm(reference)
                spectral = arrays["spectral"].transpose(0, 2, 1, 3).reshape(len(ends), -1)
                if error > .003 or not np.allclose(spectral, reference_band, atol=2e-5, rtol=0):
                    raise ValueError(f"Release replay did not match audited features: {error}")
                entry["replay_relative_error"] = float(error)
                for layer, mapped in mapping.items():
                    mapped.flush()
                    temp = destination / f"{scan}-{layer}.partial"
                    path = temp.with_suffix(".npy")
                    temp.replace(path)
                    entry["tokens"][layer] = digest(path)
            path = destination / f"{scan}-pooled.npz"
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as stream:
                np.savez(stream, **arrays, frames=frames, trigger_samples=ends)
            tmp.replace(path)
            entry["pooled"] = digest(path)
            results[scan] = entry
            print(f"{mode}: verified {len(results)}/{len(allowed_scans(split))} runs", flush=True)
        save(RUN / f"{mode}-extraction.json", {"config": SHARED, "mode": mode, "runs": results})
    finally:
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    main()

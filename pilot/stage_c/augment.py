"""Matched pre-encoder waveform views and independent-EEG QC."""
import argparse
import json

import numpy as np
from scipy.signal import welch

from audit import STAGE, audited
from c0 import four_bins, save
from extract import BANDS, FS, digest
from features import encode, encoder
from gates import c0_gate, views_gate
from lemon import COMMON

BIN = 4 * FS
RAMP = 30
STRENGTH = .30
N_VIEWS = 2
VIEWS = ("generic", "phase")
SEED = 173


def augment(x, name, rng):
    blocks = x.reshape(len(x), x.shape[1], 4, BIN)
    frequencies = np.fft.rfftfreq(BIN, 1 / FS)
    active = (frequencies >= 1.) & (frequencies <= 45.)
    ramp = np.sin(np.linspace(0., np.pi / 2, RAMP)) ** 2
    taper = np.ones(BIN)
    taper[:RAMP] = ramp
    taper[-RAMP:] = ramp[::-1]
    clean = x - x.mean(-1, keepdims=True)
    target = STRENGTH * np.linalg.norm(clean, axis=(1, 2), keepdims=True)
    if name == "phase":
        spectrum = np.fft.rfft(blocks)
        # One phase shift per window, bin and frequency, shared across channels.
        # Tune its amplitude per window without mixing phase-shifted spectra.
        phase = rng.uniform(-np.pi, np.pi, size=(len(x), 1, 4, len(frequencies))) * active
        low = np.zeros((len(x), 1, 1))
        high = np.ones_like(low)
        for _ in range(12):
            level = (low + high) / 2
            rotated = spectrum * np.expm1(1j * phase * level[..., None])
            delta = (np.fft.irfft(rotated, n=BIN) * taper).reshape(x.shape)
            more = np.linalg.norm(delta, axis=(1, 2), keepdims=True) < target
            low = np.where(more, level, low)
            high = np.where(more, high, level)
    elif name == "generic":
        delta = np.fft.irfft(np.fft.rfft(rng.standard_normal(blocks.shape)) * active, n=BIN)
        # Match channel and local block support without copying the spectral shape.
        delta *= blocks.std(-1, keepdims=True) / np.maximum(delta.std(-1, keepdims=True), 1e-7)
        delta = (delta * taper).reshape(x.shape)
        delta *= target / np.maximum(np.linalg.norm(delta, axis=(1, 2), keepdims=True), 1e-7)
    else:
        raise ValueError("Unknown view family")
    return (x + delta).astype(np.float32)


def representation(model, x, picks):
    return np.concatenate([four_bins(encode(model, x[i:i + 8], picks).mean(1))
                           for i in range(0, len(x), 8)])


def band_power(x):
    f, p = welch(x, fs=FS, nperseg=400, axis=-1)
    return np.stack([np.log(np.maximum(p[..., (f >= lo) & (f < hi)].sum(-1), 1e-12))
                     for lo, hi in BANDS], axis=-1)


def qc(x, view, z, zv):
    clean = x - x.mean(-1, keepdims=True)
    shifted = view - view.mean(-1, keepdims=True)
    cov = clean @ clean.transpose(0, 2, 1)
    cov_view = shifted @ shifted.transpose(0, 2, 1)
    edges = np.arange(BIN, x.shape[-1], BIN)
    boundary = lambda a: np.abs(a[..., edges] - a[..., edges - 1]).mean()
    relative = lambda a, b: np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-9)
    return {
        "strength": relative(clean, clean + view - x),
        "bin_logpower_error": float(np.abs(band_power(x.reshape(*x.shape[:2], 4, BIN))
                                           - band_power(view.reshape(*view.shape[:2], 4, BIN))).mean()),
        "global_logpower_error": float(np.abs(band_power(x) - band_power(view)).mean()),
        "covariance_change": relative(cov, cov_view),
        "embedding_change": relative(z, zv),
        "boundary_jump_ratio": boundary(view) / max(boundary(x), 1e-9),
        "amplitude_q99_ratio": np.quantile(np.abs(view), .99) / max(np.quantile(np.abs(x), .99), 1e-9),
    }


def plot(clean, views, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
    t = np.arange(clean.shape[-1]) / FS
    for name, x in {"clean": clean, **views}.items():
        axs[0].plot(t, x[0, 0], label=name, alpha=.7)
        f, p = welch(x[0, 0].reshape(4, BIN), fs=FS, nperseg=400)
        axs[1].plot(f, 10 * np.log10(p[1].clip(1e-12)), label=name, alpha=.7)
    axs[0].set(xlim=(3.5, 4.5), xlabel="Time (s)", ylabel="Amplitude (µV)")
    axs[1].set(xlim=(1, 50), xlabel="Frequency (Hz)", ylabel="Power (dB/Hz)")
    axs[0].axvline(4, color="gray", linewidth=.8)
    axs[0].legend(frameon=False)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waveform-only", action="store_true")
    args = parser.parse_args()
    c0_gate()
    provenance = audited()
    dataset = json.loads((STAGE / "lemon-cohort.json").read_text())
    if dataset["channels"] != COMMON:
        raise ValueError("LEMON channel order mismatch")
    destination = STAGE / "view-cache"
    destination.mkdir(exist_ok=True)
    if not args.waveform_only:
        views_gate(waveform=True)
    model, vocab = (None, None) if args.waveform_only else encoder()
    picks = None if vocab is None else [0] + [vocab.index(ch) + 1 for ch in COMMON]
    rng = np.random.default_rng(SEED)
    qc_groups = {}
    for group in ("train", "validation"):
        results = {name: [] for name in VIEWS}
        for index, person in enumerate(dataset[group]):
            with np.load(STAGE / "lemon" / f"{person}.npz", allow_pickle=False) as z:
                if z["channels"].tolist() != COMMON:
                    raise ValueError("Waveform channels differ")
                x = z["eeg"]
            clean = representation(model, x, picks) if model is not None else np.ones((1, 1))
            output = {"clean": clean}
            examples = {}
            for name in VIEWS:
                encoded = []
                for view_id in range(N_VIEWS):
                    wave = augment(x, name, rng)
                    feature = representation(model, wave, picks) if model is not None else clean
                    results[name].append(qc(x, wave, clean, feature))
                    encoded.append(feature)
                    if view_id == 0:
                        examples[name] = wave
                output[name] = np.stack(encoded)
            if index == 0:
                plot(x, examples, STAGE / f"view-qc-{group}.png")
            if model is not None:
                if not all(np.isfinite(a).all() for a in output.values()):
                    raise ValueError("Invalid contextual view cache")
                np.savez(destination / f"{person}.npz", **output)
        qc_groups[group] = {name: {metric: float(np.mean([r[metric] for r in rows]))
                                    for metric in rows[0]} for name, rows in results.items()}
    qc_groups["config"] = {"seed": SEED, "strength": STRENGTH, "views": N_VIEWS, "ramp": RAMP,
                           "checkpoint": provenance["config"]["checkpoint_sha"], "channels": COMMON,
                           "source": dataset, "cache_sha": {
                               p: digest(destination / f"{p}.npz") for p in dataset["accepted"]
                           } if model is not None else {}}
    save(STAGE / ("waveform-qc.json" if args.waveform_only else "view-qc.json"), qc_groups)
    print({group: qc_groups[group] for group in ("train", "validation")}, flush=True)
    views_gate(waveform=args.waveform_only)


if __name__ == "__main__":
    main()

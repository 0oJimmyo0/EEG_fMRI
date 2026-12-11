"""Build aligned frozen-feature caches on one A6000."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import mne
import numpy as np
import torch

from audit import CHANNELS, audited
from c0 import save
from config import FACTORIAL, MODES, RANDOM_SEEDS, RUN
from extract import FS, HISTORY, digest, load_encoder, read_run
from features import channel_time_tokens
from readouts import Session
from tokens import band_power, bins, waveforms

CBRAMOD_REVISION = "49c390945fba84348fd5688890a97d49970890cd"
CBRAMOD_CHECKPOINT = "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"


def fingerprint(model):
    result = hashlib.sha256()
    for name, value in model.state_dict().items():
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def independent_weights(pretrained, random):
    first, second = pretrained.state_dict(), random.state_dict()
    if first.keys() != second.keys():
        raise ValueError("Pretrained/random parameter layouts differ")
    matrices = [key for key in first if first[key].ndim >= 2 and first[key].numel() >= 1000]
    if not matrices or any(torch.equal(first[key], second[key]) for key in matrices
                           if torch.count_nonzero(first[key]) and torch.count_nonzero(second[key])):
        raise ValueError("Random backbone unexpectedly contains a pretrained matrix")


def make_models(backbone, seeds, device):
    if backbone == "labram":
        root = Path(os.environ["LABRAM_ROOT"]).resolve()
        checkpoint = Path(os.environ["LABRAM_CHECKPOINT"])
        pre, vocab = load_encoder(root, checkpoint, device)
        from modeling_finetune import labram_base_patch200_200

        def new():
            return labram_base_patch200_200(num_classes=0, use_mean_pooling=False, init_values=.1)

    else:
        root = Path(os.environ.get("CBRAMOD_ROOT", "../CBraMod")).resolve()
        checkpoint = Path(os.environ.get("CBRAMOD_CHECKPOINT", root / "pretrained_weights/pretrained_weights.pth"))
        if (subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
                != CBRAMOD_REVISION or digest(checkpoint) != CBRAMOD_CHECKPOINT):
            raise ValueError("CBraMod revision or checkpoint changed")
        if subprocess.call(["git", "-C", root, "diff", "--quiet", "HEAD", "--", "models"]):
            raise ValueError("CBraMod model code is modified")
        sys.path.insert(0, str(root))
        from models.cbramod import CBraMod

        def new():
            model = CBraMod()
            model.proj_out = torch.nn.Identity()
            return model

        pre = CBraMod()
        pre.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True)
        pre.proj_out = torch.nn.Identity()
        pre.to(device)
        vocab = CHANNELS

    pre.eval().requires_grad_(False)
    models = {"pretrained": pre}
    for seed in seeds:
        torch.manual_seed(seed)
        model = new().to(device).eval().requires_grad_(False)
        independent_weights(pre, model)
        models[f"random{seed}"] = model
    return models, vocab, {"checkpoint_sha256": digest(checkpoint),
                           "revision": subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"],
                                                              text=True).strip()}


def preprocess(eeg, mode):
    cutoffs = {"upstream": (.5, None), "common": (1., 45.), "filter": (1., 45.)}
    if mode in cutoffs:
        eeg = mne.filter.filter_data(eeg.astype(np.float64), FS, *cutoffs[mode],
                                     verbose="ERROR").astype(np.float32)
    return eeg


def epochs(eeg, ends, mode):
    return waveforms(eeg, ends, "release" if mode in ("release", "filter") else "center")


def encode(model, signal, backbone, picks):
    x = torch.from_numpy(signal.reshape(len(signal), len(CHANNELS), HISTORY, FS)).cuda() / 100
    with torch.inference_mode(), torch.autocast("cuda"):
        if backbone == "labram":
            raw = model.forward_features(x, input_chans=picks, return_patch_tokens=True)
            tokens = channel_time_tokens(raw, len(CHANNELS))
        else:
            tokens = model(x)
        if tokens.shape != (len(signal), len(CHANNELS), HISTORY, 200):
            raise ValueError("Unexpected channel/time/embedding axes")
        return tokens.float().mean(1).reshape(len(signal), 4, 4, 200).mean(2).flatten(1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=("labram", "cbramod"))
    parser.add_argument("--factorial", action="store_true")
    args = parser.parse_args()
    backbone = args.backbone
    if not (RUN / "replay.json").is_file():
        raise ValueError("Verified historical replay is required")
    if torch.cuda.device_count() != 1 or "A6000" not in torch.cuda.get_device_name():
        raise ValueError("Expected exactly one A6000")
    started = time.monotonic()
    session = Session()
    record = audited()
    metadata = json.loads(Path(".work/data/neurobolt-release.json").read_text())
    files = {f["rfilename"]: f for f in metadata["siblings"]}
    models, vocab, source = make_models(backbone, RANDOM_SEEDS, "cuda")
    weights = {name: fingerprint(model) for name, model in models.items()}
    if len(set(weights.values())) != len(weights):
        raise ValueError("Weight hashes must differ across initializations")
    picks = [0] + [vocab.index(ch) + 1 for ch in CHANNELS]
    if args.factorial and backbone != "labram":
        raise ValueError("Secondary factorial is scoped to LaBraM")
    modes = FACTORIAL if args.factorial else MODES
    label = f"{backbone}-factorial" if args.factorial else backbone
    destination = RUN / label
    destination.mkdir(parents=True, exist_ok=True)
    runs = {}
    for scan in session.scans:
        eeg, ends, bold, frames, qc = read_run(scan, Path(os.environ["NEUROBOLT_DATA"]),
                                              files, CHANNELS, session.split)
        provenance, exp_frames, exp_ends = session.sources[scan]
        if (not np.array_equal(ends, exp_ends) or not np.array_equal(frames, exp_frames)
                or not np.array_equal(bold, session.targets[scan])
                or qc["channels"] != CHANNELS or qc["roi_columns"] != record["roi_order"]):
            raise ValueError("Source pairing disagrees with the audit")
        arrays = {}
        for mode in modes:
            signal = preprocess(eeg, mode)
            models_for_mode = models.items()
            if backbone == "labram" and mode in MODES:
                models_for_mode = [(name, model) for name, model in models.items() if name != "pretrained"]
            portions = {f"{backbone}.{name}.{mode}": [] for name, _ in models_for_mode}
            if mode in FACTORIAL:
                portions[f"spectral.{mode}"] = []
            for start in range(0, len(ends), 16):
                wave = epochs(signal, ends[start:start + 16], mode)
                for name, model in models_for_mode:
                    values = encode(model, wave, backbone, picks)
                    portions[f"{backbone}.{name}.{mode}"].append(values)
                if mode in FACTORIAL:
                    power = band_power(wave).transpose(0, 2, 1, 3).reshape(len(wave), -1)
                    portions[f"spectral.{mode}"].append(power)
            arrays.update({name: np.concatenate(pieces) for name, pieces in portions.items()})
        if any(not np.isfinite(x).all() or np.std(x) < 1e-8 for x in arrays.values()):
            raise ValueError("Invalid representations")
        path = destination / f"{scan}.npz"
        temp = path.with_suffix(".partial")
        with temp.open("wb") as stream:
            np.savez(stream, frames=frames, triggers=ends, **arrays)
        temp.replace(path)
        runs[scan] = {"source": provenance, "sha256": digest(path)}
        print(backbone, len(runs), "/", len(session.scans), flush=True)
    if {name: fingerprint(model) for name, model in models.items()} != weights:
        raise ValueError("Encoder state changed during extraction")
    save(RUN / f"{label}.json", {"backbone": label, "provenance": source, "modes": modes,
                                   "weight_hashes": weights, "runs": runs,
                                   "parameters": sum(p.numel() for p in models["pretrained"].parameters()),
                                   "elapsed_seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()

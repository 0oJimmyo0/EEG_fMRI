"""Extract frozen native-context features with fixed scalp-region pooling."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from audit import CHANNELS, ROUND2, STAGE, audited, cache
from extract import FS, HISTORY, load_encoder, read_run
from protocol import allowed_scans, windows


REGIONS = (
    "FP1 FP2 FPZ F3 F4 F7 F8 FZ",
    "C3 C4 CZ",
    "T7 FT9 TP9",
    "T8 FT10 TP10",
    "P3 P4 P7 P8 PZ POZ O1 O2 OZ",
)


def channel_time_tokens(tokens, channels):
    return tokens.reshape(len(tokens), channels, HISTORY, tokens.shape[-1])


def encoder():
    device = torch.device("cuda")
    model, vocab = load_encoder(Path(os.environ["LABRAM_ROOT"]).resolve(),
                                Path(os.environ["LABRAM_CHECKPOINT"]), device)
    model.time_embed = torch.nn.Parameter(model.time_embed[:, :HISTORY].detach(), requires_grad=False)
    return model, vocab


def encode(model, batch, channels):
    x = torch.from_numpy(batch.reshape(len(batch), len(channels) - 1, HISTORY, FS)).cuda() / 100
    with torch.inference_mode(), torch.autocast("cuda"):
        tokens = model.forward_features(x, input_chans=channels, return_patch_tokens=True)
        return channel_time_tokens(tokens, x.shape[1]).float().cpu().numpy()


def main():
    provenance = audited()
    split = json.loads((ROUND2 / "split.json").read_text())
    destination = STAGE / "topography"
    destination.mkdir(exist_ok=True)
    metadata = json.loads(Path(".work/data/neurobolt-release.json").read_text())
    files = {f["rfilename"]: f for f in metadata["siblings"]}
    model, vocab = encoder()
    picks = [0] + [vocab.index(ch) + 1 for ch in CHANNELS]
    regions = [[CHANNELS.index(ch) for ch in names.split()] for names in REGIONS]
    if sorted(sum(regions, [])) != list(range(len(CHANNELS))):
        raise ValueError("Scalp regions must partition the montage")
    for scan in allowed_scans(split):
        eeg, ends, bold, frames, qc = read_run(scan, Path(os.environ["NEUROBOLT_DATA"]), files, vocab, split)
        with cache(scan, "context", provenance) as z:
            if (qc["channels"] != CHANNELS or not np.array_equal(frames, z["frames"])
                    or not np.array_equal(ends, z["trigger_samples"]) or not np.array_equal(bold, z["bold"])):
                raise ValueError("Topography source differs from the audited cache")
            reference = z["ctx16"].astype(np.float32)
        blocks, replay = [], []
        for start in range(0, len(ends), 8):
            tokens = encode(model, windows(eeg, ends[start:start + 8]), picks)
            replay.append(tokens.mean(1))
            blocks.append(np.concatenate([tokens[:, idx].mean((1, 2)) for idx in regions], axis=1))
        replay = np.concatenate(replay)
        error = np.linalg.norm(replay - reference) / np.linalg.norm(reference)
        if not np.isfinite(error) or error > .003 or not all(np.isfinite(block).all() for block in blocks):
            raise ValueError(f"Native contextual replay failed: {error}")
        path = destination / f"{scan}.npz"
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez(stream, features=np.concatenate(blocks), replay_relative_error=error,
                     source_hash=provenance["hashes"][scan]["context"])
        tmp.replace(path)
    print(f"Validated {len(allowed_scans(split))} topographic runs")


if __name__ == "__main__":
    main()

"""Guarded single-ROI supervised NeuroBOLT and LaBraM feasibility run."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

from audit import CHANNELS, audited
from c0 import draws, save
from config import RUN
from extract import FS, HISTORY, read_run
from extract_frozen import epochs, fingerprint, make_models, preprocess
from grouped import evaluate
from readouts import Session, metrics

NEUROBOLT_REVISION = "b51b966516a9b0c0a87e6ee6a7b997101a443394"
ROI = "Thalamus"
BATCH = 16
EPOCHS = 4


def create_model(kind, backbone, picks):
    if kind == "labram":
        class Regressor(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = backbone.requires_grad_(True)
                self.head = nn.Linear(200, 1)

            def forward(self, x):
                patch = self.backbone.forward_features(x, input_chans=picks, return_patch_tokens=True)
                return self.head(patch.mean(1))

        model = Regressor()
        return model, model.backbone.blocks[0].attn.qkv.weight

    upstream = Path(".work/upstream/NeuroBOLT").resolve()
    revision = subprocess.check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True).strip()
    if revision != NEUROBOLT_REVISION or subprocess.call(
        ["git", "-C", upstream, "diff", "--quiet", "HEAD", "--", "models"]
    ):
        raise ValueError("Upstream NeuroBOLT model provenance changed")
    sys.path.insert(0, str(upstream))
    sys.path.insert(0, str((RUN / "supervised-deps").resolve()))
    from models.model import neurobolt_default

    class Regressor(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = neurobolt_default(EEG_channel=len(CHANNELS), num_roi=1,
                                              drop_rate=.1, drop_path_rate=.1, attn_drop_rate=0.,
                                              use_mean_pooling=True, init_scale=.001, use_rel_pos_bias=False,
                                              use_abs_pos_emb=True, init_values=.1, qkv_bias=False)
            source = backbone.state_dict()
            target = self.backbone.state_dict()
            shared = {key: value for key, value in source.items()
                      if key in target and value.shape == target[key].shape}
            missing, extra = self.backbone.load_state_dict(shared, strict=False)
            if extra or any(not key.startswith(("head.", "fc_norm.", "mss_module.")) for key in missing):
                raise ValueError("Unexpected generic initialization mapping")

        def forward(self, x):
            return self.backbone(x, input_chans=picks)

    model = Regressor()
    return model, model.backbone.blocks[0].attn.qkv.weight


def tensor(windows):
    return torch.from_numpy(windows.reshape(-1, len(CHANNELS), HISTORY, FS)).cuda() / 100


def score_model(model, x, y):
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = torch.cat([model(tensor(block)).float().cpu() for block in np.array_split(x, math.ceil(len(x)/BATCH))])
    if pred.shape != y.shape or not torch.isfinite(pred).all():
        raise ValueError("Invalid supervised prediction")
    return pred.numpy()


def fit_model(kind, x, y, picks, pretrained):
    torch.manual_seed(17)
    model, monitored = create_model(kind, pretrained, picks)
    model.cuda()
    initial = fingerprint(model)
    before = monitored.detach().clone()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=.05)
    probe = np.arange(min(128, len(x)))
    initial_mse = float(np.mean((score_model(model, x, y) - y) ** 2))
    train_rng = np.random.default_rng(17)
    losses = []
    start = time.monotonic()
    for epoch in range(EPOCHS):
        model.train()
        order = train_rng.permutation(len(x))
        steps = math.ceil(len(x) / BATCH)
        for step in range(steps):
            idx = order[step * BATCH:(step + 1) * BATCH]
            progress = (epoch * steps + step + 1) / (EPOCHS * steps)
            lr = 3e-4 * progress / .1 if progress < .1 else 1e-6 + (3e-4 - 1e-6) * (
                1 + math.cos(math.pi * (progress - .1) / .9)) / 2
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(tensor(x[idx])).float()
                target = torch.as_tensor(y[idx], device="cuda", dtype=torch.float32)
                if result.shape != target.shape:
                    raise ValueError("Head output and BOLD target shapes differ")
                loss = nn.functional.mse_loss(result, target)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable, 5, error_if_nonfinite=True)
            if step == 0 and (not torch.isfinite(norm) or norm.item() == 0 or monitored.grad is None):
                raise ValueError("Expected finite nonzero gradients through the supervised backbone")
            optimizer.step()
            losses.append(float(loss.detach()))
        print(kind, "epoch", epoch + 1, "mean train MSE", np.mean(losses[-steps:]), flush=True)
    seconds = time.monotonic() - start
    final_mse = float(np.mean((score_model(model, x, y) - y) ** 2))
    changed = not torch.equal(before, monitored)
    print(kind, "calibration MSE", initial_mse, final_mse, "backbone updated", changed, flush=True)
    if not changed or final_mse >= initial_mse:
        raise ValueError("Supervised run failed the backbone update or calibration-loss reduction check")
    if not np.array_equal(score_model(model, x[probe], y[probe]), score_model(model, x[probe], y[probe])):
        raise ValueError("Evaluation changed with identical input")
    return model, {"initial_hash": initial, "trained_hash": fingerprint(model), "initial_mse": initial_mse,
                   "final_mse": final_mse, "seconds": seconds, "epochs": EPOCHS, "batch": BATCH,
                   "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad), "steps": len(losses),
                   "losses": losses}


def comparison():
    session = Session()
    audit = audited()
    (draw, fit), *_ = draws(session.split)
    roi = audit["roi_order"].index(ROI)
    targets = {scan: target[:, roi:roi + 1] for scan, target in session.targets.items()}
    return session, audit, draw, fit, targets


def matched_references(session, targets, fit):
    pooled = {scan: session.pool(scan, "upstream") for scan in [*fit, *session.dev]}
    results = {}
    for field in ("band", "temporal"):
        features = {scan: row[field] for scan, row in pooled.items()}
        results[field], _ = evaluate(features, targets, fit, session.dev)
    fusion = {scan: np.c_[row["band"], row["temporal"]] for scan, row in pooled.items()}
    weights = tuple(np.r_[np.ones(520), np.full(800, w)] for w in (.5, 1., 2.))
    results["fusion"], _ = evaluate(fusion, targets, fit, session.dev, weights)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references-only", action="store_true")
    args = parser.parse_args()
    if not (RUN / "replay.json").is_file():
        raise ValueError("Verified historical replay is required")
    session, audit, draw, fit, targets = comparison()
    if args.references_only:
        save(RUN / "supervised-references.json", matched_references(session, targets, fit))
        return
    if torch.cuda.device_count() != 1 or "A6000" not in torch.cuda.get_device_name():
        raise ValueError("Expected exactly one A6000")
    files = {f["rfilename"]: f for f in json.loads(Path(".work/data/neurobolt-release.json").read_text())["siblings"]}
    wave = {}
    for scan in [*fit, *session.dev]:
        eeg, ends, target, frames, qc = read_run(scan, Path(os.environ["NEUROBOLT_DATA"]),
                                               files, CHANNELS, session.split)
        _, audited_frames, audited_ends = session.sources[scan]
        if not (np.array_equal(frames, audited_frames) and np.array_equal(ends, audited_ends)
                and np.array_equal(target, session.targets[scan]) and qc["roi_columns"] == audit["roi_order"]
                and qc["channels"] == CHANNELS):
            raise ValueError("Waveform pairing mismatch")
        wave[scan] = epochs(preprocess(eeg, "upstream"), ends, "upstream")
    train, y = np.concatenate([wave.pop(s) for s in fit]), np.concatenate([targets[s] for s in fit])
    models, montage, _ = make_models("labram", (), "cuda")
    picks = [0] + [montage.index(ch) + 1 for ch in CHANNELS]
    results = {}
    for key in ("neurobolt", "labram"):
        model, result = fit_model(key, train, y, picks, models["pretrained"])
        pred = {s: score_model(model, wave[s], targets[s]) for s in session.dev}
        result["metrics"] = metrics(pred, targets, y.mean(0))
        results[key] = result
        torch.save(model.state_dict(), RUN / f"smoke-{key}.pth")
        np.savez_compressed(RUN / f"smoke-{key}-predictions.npz", **pred)
        del model
    results.update(matched_references(session, targets, fit))
    save(RUN / "supervised.json", {"roi": ROI, "draw": draw, "results": results})


if __name__ == "__main__":
    main()

"""Screen equal-budget predictive views using training EEG and paired calibration."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import features, group, load_runs, ridge_benchmark, score, summarize


STEPS = 500
BATCH = 64
SEED = 42
LR = 1e-3
DECAY = 1e-2


class Adapter(nn.Module):
    def __init__(self, width, outputs):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(16 * 201, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.head = nn.Linear(width, outputs)

    def encode(self, tokens, visible):
        visible = visible.unsqueeze(-1)
        return self.encoder(torch.cat((tokens * visible, visible.to(tokens.dtype)), dim=-1).flatten(1))

    def forward(self, tokens, visible):
        return self.head(self.encode(tokens, visible))


def mask(count, structured, generator, device):
    ranks = torch.rand((count, 16), generator=generator, device=device)
    if structured:
        indices = ranks.reshape(count, 4, 4).argsort(dim=-1)[..., :2]
        visible = torch.zeros((count, 4, 4), dtype=torch.bool, device=device)
        return visible.scatter_(2, indices, True).flatten(1)
    indices = ranks.argsort(dim=-1)[:, :8]
    return torch.zeros_like(ranks, dtype=torch.bool).scatter_(1, indices, True)


def variable_mask(count, structured, generator, device):
    # The expected number of visible seconds is eight, including full inputs.
    probabilities = torch.tensor([0.4, 0.3, 0.2, 0.1], device=device)
    sizes = torch.multinomial(probabilities, count, replacement=True, generator=generator) + 1
    noise = torch.rand((count, 16), generator=generator, device=device)
    if structured:
        positions = noise.reshape(count, 4, 4).argsort(-1).argsort(-1)
        return (positions < sizes[:, None, None]).flatten(1)
    return noise.argsort(-1).argsort(-1) < 4 * sizes[:, None]


def teacher(x):
    return x.reshape(len(x), 4, 4, 200).mean(dim=2).flatten(1)


def fit_model(x, y, variant, width, seed, mixed_masks=False):
    torch.manual_seed(seed)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    views = torch.Generator(device=x.device).manual_seed(seed + 1)
    model = Adapter(width, y.shape[-1]).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    first = last = None
    for step in range(STEPS):
        indices = torch.randint(len(x), (BATCH,), device=x.device, generator=rng)
        xb, yb = x[indices], y[indices]
        if variant == "paired":
            visible = torch.ones((BATCH, 16), dtype=torch.bool, device=x.device)
        else:
            draw_mask = variable_mask if mixed_masks else mask
            visible = draw_mask(2 * BATCH, variant == "structured", views, x.device)
            xb, yb = xb.repeat(2, 1, 1), yb.repeat(2, 1)
        loss = F.mse_loss(model(xb, visible), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == 0:
            first = float(loss.detach())
    last = float(loss.detach())
    if not np.isfinite(last):
        raise ValueError("Adapter training diverged")
    return model.eval(), {"first_batch_mse": first, "last_batch_mse": last,
                          "params": sum(p.numel() for p in model.parameters())}


@torch.inference_mode()
def inference(model, x, embedding):
    chunks = []
    for block in x.split(256):
        visible = torch.ones((len(block), 16), dtype=torch.bool, device=x.device)
        value = model.encode(block, visible) if embedding else model(block, visible)
        chunks.append(value.cpu().numpy())
    return np.concatenate(chunks)


@torch.inference_mode()
def validation_loss(model, x, y, structured, seed):
    rng = torch.Generator(device=x.device).manual_seed(seed)
    losses = [
        F.mse_loss(model(xb, mask(len(xb), structured, rng, x.device)), yb, reduction="sum").item()
        for xb, yb in zip(x.split(256), y.split(256))
    ]
    return sum(losses) / y.numel()


def run_screen(root, device, seed):
    split, runs = load_runs(root)
    train, dev = split["train"], split["dev"]
    participants = sorted({group(scan) for scan in train})
    held = set(np.random.default_rng(seed).choice(participants, 4, replace=False))
    calibration = [scan for scan in train if group(scan) in held]
    selected = calibration + dev
    by_scan = {scan: features(runs[scan]) for scan in selected}
    results = {
        method: ridge_benchmark(calibration, dev, runs, {s: x[method] for s, x in by_scan.items()})
        for method in next(iter(by_scan.values()))
    }
    x = {s: torch.from_numpy(run["tokens"]).to(device) for s, run in runs.items()}
    pre_x = torch.cat([x[s] for s in train])
    mean = pre_x.mean(dim=(0, 1))
    std = pre_x.std(dim=(0, 1)).clamp(min=1e-4)
    for s, array in x.items():
        x[s] = (array - mean) / std
    pre_x = torch.cat([x[s] for s in train])
    targets = teacher(pre_x)
    dev_x = torch.cat([x[s] for s in dev])
    dev_targets = teacher(dev_x)
    for name, variant in (("V1_generic", "generic"), ("V2_structured", "structured")):
        model, diagnostics = fit_model(pre_x, targets, variant, 128, seed)
        embeddings = {s: inference(model, x[s], True) for s in selected}
        diagnostics["dev_embedding_std"] = float(np.concatenate([embeddings[s] for s in dev]).std(axis=0).mean())
        diagnostics["dev_generic_mask_mse"] = validation_loss(model, dev_x, dev_targets, False, seed + 2)
        diagnostics["dev_structured_mask_mse"] = validation_loss(model, dev_x, dev_targets, True, seed + 2)
        results[name] = ridge_benchmark(calibration, dev, runs, embeddings)
        results[name]["diagnostics"] = diagnostics
        print(name, results[name]["aligned"]["average"], diagnostics, flush=True)

    # Fit the direct paired control with a width chosen to match parameter count.
    direct_x = torch.cat([x[s] for s in calibration])
    direct_y = torch.from_numpy(np.concatenate([runs[s]["bold"] for s in calibration])).to(device)
    y_mean, y_std = direct_y.mean(0), direct_y.std(0).clamp(min=1e-4)
    model, diagnostics = fit_model(direct_x, (direct_y - y_mean) / y_std, "paired", 155, seed)
    mean, std = y_mean.cpu().numpy(), y_std.cpu().numpy()
    results["B3_direct"] = {
        "aligned": summarize({s: score(inference(model, x[s], False) * std + mean, runs[s]["bold"], mean)
                              for s in dev}),
        "diagnostics": diagnostics,
    }
    print("B3_direct", results["B3_direct"]["aligned"]["average"], diagnostics, flush=True)
    return {
        "seed": seed,
        "steps": STEPS,
        "paired_fit_participants": len(held),
        "paired_fit_minutes": sum(len(runs[s]["bold"]) for s in calibration) * 2.1 / 60,
        "paired_selection_participants": len({group(s) for s in dev}),
        "paired_selection_minutes": sum(len(runs[s]["bold"]) for s in dev) * 2.1 / 60,
        "unimodal_fit_participants": len(participants),
        "unimodal_source": "Training EEG with fMRI withheld during predictive view training",
        "methods": results,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, action="append")
    args = p.parse_args()
    if not (args.run / "gate1.json").is_file():
        raise ValueError("Run and review Gate 1 first")
    device = torch.device(args.device)
    for seed in args.seed or [SEED]:
        tick = time.monotonic()
        print(f"Screening seed {seed}", flush=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        result = run_screen(args.run, device, seed)
        result["elapsed_seconds"] = time.monotonic() - tick
        if device.type == "cuda":
            result["peak_cuda_mib"] = torch.cuda.max_memory_allocated() / 2**20
        path = args.run / f"views-dev-seed-{seed}.json"
        path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

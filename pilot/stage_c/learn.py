"""Train matched LeJEPA adapters using only independent waveforms."""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from audit import STAGE, audited
from augment import VIEWS
from c0 import save
from extract import digest
from gates import c0_gate, views_gate
from objective import LAMBD, N_SLICES, REVISION, SOURCE_SHA, reference, test_reference

WIDTH = 128
SEED = 713
STEPS = 600
BATCH = 64
LR = .001
INTERVAL = 50


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = nn.Sequential(nn.Linear(800, 256), nn.GELU(), nn.Linear(256, WIDTH))
        self.projector = nn.Sequential(nn.Linear(WIDTH, 256), nn.GELU(), nn.Linear(256, WIDTH))

    def forward(self, features):
        z = self.adapter(features)
        return z, self.projector(z)


def init_model():
    torch.manual_seed(SEED)
    return Model()


def read_external(people, provenance):
    source = {}
    for person in people:
        path = STAGE / "view-cache" / f"{person}.npz"
        if digest(path) != provenance[person]:
            raise ValueError("External contextual cache changed")
        with np.load(path, allow_pickle=False) as z:
            source[person] = {key: z[key] for key in ("clean", *VIEWS)}
    return source


def spectrum(z):
    cov = torch.cov(z.T)
    values = torch.linalg.eigvalsh(cov).flip(0).clamp(min=0)
    q = values / values.sum().clamp_min(1e-12)
    return {"variance": float(values.mean()), "rank": float(torch.exp(-torch.special.xlogy(q, q).sum())),
            "spectrum": values.cpu().tolist()}


def validate(model, x, views, loss, sigreg_type, lamb):
    model.eval()
    sigreg = sigreg_type(num_slices=N_SLICES).to(x.device)
    with torch.no_grad():
        projected = model(views)[1]
        stats = loss(projected, len(views), sigreg, lamb)
        clean, proj = model(x)
        return {"loss": stats[0].item(), "invariance": stats[1].item(), "sigreg": stats[2].item(),
                "cross_view_agreement": nn.functional.cosine_similarity(projected[0], projected[1], dim=-1).mean().item(),
                "adapter": spectrum(clean), "projector": spectrum(proj)}


def paired_batches(source, seed, batch):
    rng = np.random.default_rng(seed)
    people = list(source)
    if sum(len(data["clean"]) for data in source.values()) < batch:
        raise ValueError("Too few independent windows for a batch")
    for _ in range(STEPS):
        # Cycle a random participant order and sample without replacement within
        # each participant, so every window in a batch is distinct.
        heads = [iter(rng.permutation(len(source[p]["clean"]))) for p in people]
        indices = []
        while len(indices) < batch:
            for i in rng.permutation(len(people)):
                window = next(heads[i], None)
                if window is not None:
                    indices.append((people[i], window))
                if len(indices) == batch:
                    break
        yield indices


def checkpoint_paths(tag, variant):
    stem = f"lejepa-{variant}" if tag == "initial" else f"lejepa-{tag}-{variant}"
    return STAGE / f"{stem}.pt", STAGE / f"{stem}.json"


def healthy_layer(metrics):
    return metrics["rank"] >= 8 and metrics["variance"] >= 1e-4


def noncollapsed(metrics):
    return all(healthy_layer(metrics[layer]) for layer in ("adapter", "projector"))


def validate_saved(tag, data, qc):
    validation = read_external(data["validation"], qc["config"]["cache_sha"])
    clean = torch.from_numpy(np.concatenate([rows["clean"] for rows in validation.values()]))
    verified = {}
    for variant in VIEWS:
        path, log = checkpoint_paths(tag, variant)
        record = json.loads(log.read_text())
        if digest(path) != record["checkpoint_sha"] or record["config"]["views"] != qc["config"]:
            raise ValueError("Saved LeJEPA checkpoint lacks current provenance")
        weights = torch.load(path, weights_only=True, map_location="cpu")
        model = init_model().eval()
        model.load_state_dict(weights["state"])
        with torch.inference_mode():
            layers = model((clean - weights["mean"]) / weights["sd"])
            metrics = dict(zip(("adapter", "projector"), map(spectrum, layers)))
        for layer, item in metrics.items():
            for stat in ("rank", "variance"):
                np.testing.assert_allclose(item[stat], record["chosen"][layer][stat], rtol=1e-4)
        health = {layer: healthy_layer(item) for layer, item in metrics.items()}
        verified[variant] = {"checkpoint_sha": digest(path), "metrics": metrics, "passes": health}
        print(tag, variant, health, flush=True)
    if not all(variant["passes"]["projector"] for variant in verified.values()):
        raise ValueError("Both projectors must clear unpaired validation")
    save(STAGE / f"lejepa-{tag}-validated.json", verified)


def train(variant, train_data, dev_data, mean, sd, run_config, sigreg_type, loss):
    start = time.monotonic()
    model = init_model().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    normal = lambda x: (torch.from_numpy(np.asarray(x)).cuda() - mean) / sd
    train_arrays = {p: normal(row[variant]) for p, row in train_data.items()}
    clean = normal(np.concatenate([r["clean"] for r in dev_data.values()]))
    views = normal(np.concatenate([r[variant] for r in dev_data.values()], axis=1))
    sigreg = sigreg_type(num_slices=N_SLICES).cuda()
    lamb, tag = run_config["lamb"], run_config["setup"]
    best, chosen = (True, float("inf")), None
    logs = [dict(step=0, validation=validate(model, clean, views, loss, sigreg_type, lamb))]
    for step, indices in enumerate(paired_batches(train_data, SEED + 1, run_config["batch"]), start=1):
        model.train()
        views_batch = torch.stack([train_arrays[p][:, i] for p, i in indices], dim=1)
        embedding = model(views_batch)[1]
        value, inv, reg = loss(embedding, len(embedding), sigreg, lamb)
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()
        if step == 1 or step % INTERVAL == 0:
            metrics = validate(model, clean, views, loss, sigreg_type, lamb)
            logs.append(dict(step=step, train_loss=value.item(), train_invariance=inv.item(),
                             train_sigreg=reg.item(), validation=metrics))
            key = (tag != "initial" and not noncollapsed(metrics), metrics["loss"])
            if key < best:
                best = key
                chosen = {"state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                          "mean": mean.cpu(), "sd": sd.cpu(), "step": step, "validation": metrics,
                          "config": run_config}
    if chosen is None:
        raise ValueError("Missing selected checkpoint")
    healthy = noncollapsed(chosen["validation"])
    path, log = checkpoint_paths(tag, variant)
    tmp = path.with_suffix(".partial")
    torch.save(chosen, tmp)
    tmp.replace(path)
    save(log,
         {"seconds": time.monotonic() - start, "checkpoint_sha": digest(path),
          "parameters": {"adapter": sum(p.numel() for p in model.adapter.parameters()),
                         "complete": sum(p.numel() for p in model.parameters())}, "trajectory": logs,
          "chosen_step": chosen["step"], "chosen": chosen["validation"], "config": run_config,
          "noncollapse_gate": healthy})
    print(tag, variant, chosen["step"], best[1], {k: (chosen["validation"][k]["rank"], chosen["validation"][k]["variance"])
                                         for k in ("adapter", "projector")}, flush=True)
    return healthy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", choices=("initial", "recovery"), default="initial")
    parser.add_argument("--validate-saved", action="store_true")
    args = parser.parse_args()
    c0_gate()
    provenance = audited()
    qc = views_gate()
    data = qc["config"]["source"]
    if set(data["train"]) & set(data["validation"]):
        raise ValueError("Unpaired subject overlap")
    test_reference()
    if args.validate_saved:
        validate_saved(args.setup, data, qc)
        return
    hashes = qc["config"]["cache_sha"]
    train_data = read_external(data["train"], hashes)
    dev_data = read_external(data["validation"], hashes)
    x = torch.from_numpy(np.concatenate([v["clean"] for v in train_data.values()])).cuda()
    mean, sd = x.mean(0), x.std(0, correction=0).clamp_min(1e-4)
    sigreg, loss = reference()
    cfg = {"setup": args.setup, "seed": SEED, "steps": STEPS,
           "batch": BATCH if args.setup == "initial" else 128, "learning_rate": LR, "width": WIDTH,
           "sigreg_revision": REVISION, "sigreg_source_sha": SOURCE_SHA, "slices": N_SLICES, "lamb": LAMBD if args.setup == "initial" else .05,
           "backbone": provenance["config"]["checkpoint_sha"], "views": qc["config"]}
    health = {name: train(name, train_data, dev_data, mean, sd, cfg, sigreg, loss) for name in VIEWS}
    audited()
    if not all(health.values()):
        raise ValueError(f"Noncollapse gate failed: {health}")


if __name__ == "__main__":
    main()

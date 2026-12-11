"""Extract matching-montage representations and score paired calibration."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from sklearn.decomposition import PCA
import torch

from audit import CHANNELS, ROUND2, STAGE, audited, cache
from augment import N_VIEWS, SEED, VIEWS, augment, representation
from c0 import draws, evaluate, read_fixed, save
from extract import digest, read_run
from features import encoder
from gates import c0_gate, views_gate
from learn import WIDTH, checkpoint_paths, init_model, read_external
from lemon import COMMON
from protocol import allowed_scans, windows


def paired_scans(split):
    used = set(allowed_scans(split, ("dev",)))
    for _, fit in draws(split):
        used.update(fit)
    return [scan for scan in allowed_scans(split) if scan in used]


def extract():
    record = audited()
    qc = views_gate()
    c0_gate()
    split = json.loads((ROUND2 / "split.json").read_text())
    meta = json.loads(Path(".work/data/neurobolt-release.json").read_text())
    files = {item["rfilename"]: item for item in meta["siblings"]}
    model, vocab = encoder()
    indices = [CHANNELS.index(ch) for ch in COMMON]
    picks = [0] + [vocab.index(ch) + 1 for ch in COMMON]
    folder = STAGE / "paired-common"
    folder.mkdir(exist_ok=True)
    hashes = {}
    rng = np.random.default_rng(SEED + 1)
    for scan in paired_scans(split):
        eeg, ends, y, frames, setup = read_run(scan, Path(os.environ["NEUROBOLT_DATA"]), files, vocab, split)
        with cache(scan, "context", record) as z:
            if (setup["channels"] != CHANNELS or not np.array_equal(y, z["bold"])
                    or not np.array_equal(frames, z["frames"]) or not np.array_equal(ends, z["trigger_samples"])):
                raise ValueError("Paired extraction disagrees with audited source")
        eeg = eeg[indices]
        arrays = {k: [] for k in ("clean", *VIEWS)}
        for start in range(0, len(ends), 24):
            x = windows(eeg, ends[start:start + 24])
            clean = representation(model, x, picks)
            arrays["clean"].append(clean)
            for name in VIEWS:
                view_features = [representation(model, augment(x, name, rng), picks) for _ in range(N_VIEWS)]
                arrays[name].append(np.mean([clean, *view_features], axis=0))
        output = {k: np.concatenate(v) for k, v in arrays.items()}
        if not all(a.shape == (len(y), 800) and np.isfinite(a).all() for a in output.values()):
            raise ValueError("Invalid paired common-montage features")
        path = folder / f"{scan}.npz"
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez(stream, **output)
        tmp.replace(path)
        hashes[scan] = digest(path)
    save(STAGE / "paired-common.json", {"views": qc["config"], "hashes": hashes, "channels": COMMON})


def embed(model, x):
    with torch.inference_mode():
        return [z.numpy().astype(np.float64) for z in model(torch.from_numpy(x.astype(np.float32)))]


def calibrate(setup):
    start = time.monotonic()
    qc = views_gate()
    _, margins = c0_gate()
    split, _, targets = read_fixed()
    dev = list(allowed_scans(split, ("dev",)))
    record = json.loads((STAGE / "paired-common.json").read_text())
    if record["views"] != qc["config"] or record["channels"] != COMMON:
        raise ValueError("Stage C paired configuration mismatch")
    x = read_external(qc["config"]["source"]["train"], qc["config"]["cache_sha"])
    independent = np.concatenate([row["clean"] for row in x.values()])
    mean = independent.mean(0)
    sd = independent.std(0).clip(min=1e-4)
    normal = lambda x: (x - mean) / sd
    pca = PCA(n_components=WIDTH, svd_solver="randomized", random_state=17).fit(normal(independent))
    control = init_model().eval()
    models = {}
    health = (json.loads((STAGE / f"lejepa-{setup}-validated.json").read_text())
              if setup != "controls" else {})
    for name in VIEWS if setup != "controls" else ():
        path, log_path = checkpoint_paths(setup, name)
        log = json.loads(log_path.read_text())
        if (log["checkpoint_sha"] != digest(path) or log["config"]["views"] != qc["config"]
                or log["checkpoint_sha"] != health[name]["checkpoint_sha"]
                or not health[name]["passes"]["projector"]):
            raise ValueError("LeJEPA checkpoint does not match audited views")
        weights = torch.load(path, weights_only=True, map_location="cpu")
        model = init_model().eval()
        model.load_state_dict(weights["state"])
        models[name] = (model, weights["mean"].numpy(), weights["sd"].numpy())
    learned = {}
    for scan in paired_scans(split):
        path = STAGE / "paired-common" / f"{scan}.npz"
        if digest(path) != record["hashes"][scan]:
            raise ValueError("Paired common cache changed")
        with np.load(path, allow_pickle=False) as row:
            clean = row["clean"]
            values = {
                "common_context": clean,
                "external_PCA128": pca.transform(normal(clean)),
                "untrained128": embed(control, normal(clean))[0],
                **{f"average_{name}": row[name] for name in VIEWS},
                **{f"average_{name}_PCA128": pca.transform(normal(row[name])) for name in VIEWS},
            }
        for name, (model, center, scale) in models.items():
            adapter, projector = embed(model, (clean - center) / scale)
            values[f"lejepa_{name}_adapter"] = adapter
            values[f"lejepa_{name}_projector"] = projector
        learned[scan] = values
    reverse_names = {"external_PCA128", "untrained128"}
    reverse_names |= {key for key in next(iter(learned.values())) if key.startswith("lejepa_")}
    for seed, fit in draws(split):
        forward = {}
        reverse = {}
        for name in next(iter(learned.values())):
            feature = {s: learned[s][name] for s in fit + dev}
            forward[name] = evaluate(fit, dev, feature, targets)
            if name in reverse_names:
                reverse[name] = evaluate(fit, dev, targets, feature)
            print(seed, name, forward[name]["roi_r"]["average"], flush=True)
        budgets = {"calibration_participants": len({s.split("-")[0] for s in fit}),
                   "selection_participants": len({s.split("-")[0] for s in dev}),
                   "calibration_recording_minutes": sum(len(targets[s]) * 2.1 / 60 for s in fit),
                   "selection_recording_minutes": sum(len(targets[s]) * 2.1 / 60 for s in dev)}
        prefix = "paired-controls" if setup == "controls" else "paired"
        save(STAGE / f"{prefix}-{seed}.json", {"fit": fit, "dev": dev, "forward": forward, "reverse": reverse,
                                            "budget": budgets, "c0_margins": margins, "learn_setup": setup,
                                            "output_health": {k: v["passes"] for k, v in health.items()}})
    print(f"Paired evaluation finished in {time.monotonic() - start:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "calibrate"))
    parser.add_argument("--setup", choices=("initial", "recovery", "controls"), default="initial")
    args = parser.parse_args()
    if args.action == "extract":
        extract()
    else:
        calibrate(args.setup)

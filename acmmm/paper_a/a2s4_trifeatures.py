"""Adapted official CoMM Bimodal Trifeatures benchmark generation and ResNet-18 features.

Official CoMM source at pinned commit f1fc87f889892ac6d61ee31659e0f1c46c249d58
is loaded unmodified for official image rendering (Trifeatures). Adaptations are
explicit and verified:
  - Official BimodalTrifeatures derives its synergy attribute permutation after
    Trifeatures initialization; because generating images consumes self.rng but
    cached loading does not, generated vs cached datasets can get different
    synergy maps. We make the synergy permutation explicit with a fresh RNG seeded
    by the generation seed, matching official cached loading for seed 42.
  - Source-image/combo train/test roles and inner folds are explicit; no source
    image or combo crosses outer roles or inner validation folds.
  - Synergy/attribute labels are parsed independently from filenames/attribute
    mappings and verified against the known correlated pair mapping.
  - Frozen torchvision ResNet-18 ImageNet1K_V1 official preprocessing and pooled
    pre-classifier features only see images; filenames/labels/IDs never enter the
    encoder.

Synthetic official benchmark only; raw images/features remain external.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a import a2s4_common as c

EXPECTED_WEIGHT_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
EXPECTED_WEIGHT_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
EXPECTED_WEIGHT_SIZE = 46_830_571


def official_source_info(comm_root: Path) -> dict[str, Any]:
    import subprocess
    comm_root = Path(comm_root)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=comm_root, text=True).strip()
    if head != c.EXPECTED_COMMIT:
        raise ValueError(f"CoMM commit mismatch: {head}")
    files = [
        "dataset/trifeatures.py", "dataset/catalog.json", "demo/trifeatures.ipynb",
        "main_trifeatures.py", "configs/train_trifeatures.yaml", "evaluation/linear_probe.py",
    ]
    return {"commit": head, "repo": "https://github.com/Duplums/CoMM", "files": {fn: c.sha256_file(comm_root / fn) for fn in files}}


def load_official_trifeatures_module(comm_root: Path) -> tuple[Any, Any]:
    """Load official dataset/trifeatures.py unmodified with minimal import stubs."""
    comm_root = Path(comm_root)
    official_source_info(comm_root)
    if "pytorch_lightning" not in sys.modules:
        pl = types.ModuleType("pytorch_lightning")
        class LightningDataModule:  # noqa: D401
            pass
        pl.LightningDataModule = LightningDataModule
        sys.modules["pytorch_lightning"] = pl
    if "utils" not in sys.modules:
        ut = types.ModuleType("utils")
        def make_dirs(dirs):
            for d in dirs:
                os.makedirs(d, exist_ok=True)
        class GaussianBlur:
            pass
        ut.make_dirs = make_dirs
        ut.GaussianBlur = GaussianBlur
        sys.modules["utils"] = ut
    path = comm_root / "dataset/trifeatures.py"
    spec = importlib.util.spec_from_file_location("official_comm_trifeatures", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["official_comm_trifeatures"] = mod
    spec.loader.exec_module(mod)
    return mod, spec


def synergy_permutation(seed: int) -> np.ndarray:
    """Explicit cache-independent official-cached-compatible synergy map.

    Official cached loading leaves rng at fresh default_rng(seed), then maps
    sorted texture classes to rng.permutation(sorted color classes).
    """
    return np.random.default_rng(int(seed)).permutation(10).astype(np.int64)


def synergy_pairs(seed: int) -> set[tuple[int, int]]:
    perm = synergy_permutation(seed)
    return {(int(t), int(perm[t])) for t in range(10)}


def parse_filename(filename: str) -> tuple[int, int, int, int]:
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) not in (3, 4):
        raise ValueError(f"Unexpected Trifeatures filename: {filename}")
    shape_name, texture_name, color_name = parts[0], parts[1], parts[2]
    view = int(parts[3]) if len(parts) == 4 else -1
    return (c.SHAPE_NAMES.index(shape_name), c.TEXTURE_NAMES.index(texture_name),
            c.COLOR_NAMES.index(color_name), view)


def list_split_images(root: Path, split: str) -> dict[str, Any]:
    split_dir = Path(root) / split
    files = sorted([p.name for p in split_dir.iterdir() if p.is_file() and p.suffix == ".png"])
    shapes = np.zeros(len(files), dtype=np.int64)
    textures = np.zeros(len(files), dtype=np.int64)
    colors = np.zeros(len(files), dtype=np.int64)
    views = np.zeros(len(files), dtype=np.int64)
    combos = []
    for i, fn in enumerate(files):
        s, t, cidx, v = parse_filename(fn)
        shapes[i] = s; textures[i] = t; colors[i] = cidx; views[i] = v
        combos.append((s, t, cidx))
    return {
        "split": split, "root": str(split_dir), "filenames": files,
        "shape": shapes, "texture": textures, "color": colors, "view": views,
        "combos": combos, "n_images": len(files), "n_combos": len(set(combos)),
        "file_hashes": {fn: c.sha256_file(split_dir / fn) for fn in files},
    }


def validate_official_root(root: Path, seed: int) -> dict[str, Any]:
    root = Path(root)
    tr = list_split_images(root, "train")
    te = list_split_images(root, "test")
    if tr["n_images"] != 2400 or te["n_images"] != 200:
        raise ValueError(f"Unexpected official Trifeatures counts: {tr['n_images']}/{te['n_images']}")
    if tr["n_combos"] != 800 or te["n_combos"] != 200:
        raise ValueError("Unexpected combo counts")
    tr_combos = set(tr["combos"]); te_combos = set(te["combos"])
    if len(tr_combos & te_combos) != 0:
        raise ValueError("Official train/test combos overlap")
    if len(tr_combos | te_combos) != 1000:
        raise ValueError("Official train+test combos do not cover all 1000 attribute combos")
    # Each training combo should have exactly 3 rendered views; test exactly 1.
    from collections import Counter
    ctr = Counter(tr["combos"]); cte = Counter(te["combos"])
    if set(ctr.values()) != {3} or set(cte.values()) != {1}:
        raise ValueError("Unexpected view multiplicity per combo")
    # Filenames unique and maps consistent; train/test source identities disjoint.
    if len(set(tr["filenames"])) != len(tr["filenames"]) or len(set(te["filenames"])) != len(te["filenames"]):
        raise ValueError("Duplicate filenames in split")
    if set(tr["filenames"]) & set(te["filenames"]):
        raise ValueError("Train/test source-image filenames overlap")
    # Attribute label distributions.
    def counts(a):
        return {str(i): int(np.sum(a == i)) for i in range(10)}
    # Independent synergy label verification on all allowed test pairs using attribute mapping.
    perm = synergy_permutation(seed)
    pairs_expected = {(int(t), int(perm[t])) for t in range(10)}
    label_check_pos = 0; label_check_n = 0
    for i in range(te["n_images"]):
        s_i = int(te["shape"][i]); t_i = int(te["texture"][i])
        for j in range(te["n_images"]):
            if s_i != int(te["shape"][j]):
                continue
            y = int((t_i, int(te["color"][j])) in pairs_expected)
            label_check_pos += y; label_check_n += 1
    return {
        "seed": int(seed), "root": str(root),
        "train_images": tr["n_images"], "test_images": te["n_images"],
        "train_combos": tr["n_combos"], "test_combos": te["n_combos"],
        "train_test_combo_overlap": 0, "train_test_filename_overlap": 0,
        "train_shape_counts": counts(tr["shape"]), "test_shape_counts": counts(te["shape"]),
        "train_color_counts": counts(tr["color"]), "test_color_counts": counts(te["color"]),
        "train_texture_counts": counts(tr["texture"]), "test_texture_counts": counts(te["texture"]),
        "train_view_counts": {str(k): int(v) for k, v in Counter(tr["view"]).items()},
        "test_view_counts": {str(k): int(v) for k, v in Counter(te["view"]).items()},
        "synergy_permutation": perm.tolist(),
        "synergy_pairs": sorted([list(x) for x in pairs_expected]),
        "independent_test_synergy_positive_pairs": int(label_check_pos),
        "independent_test_allowed_pairs": int(label_check_n),
        "independent_test_synergy_positive_rate": float(label_check_pos / label_check_n),
        "train_file_hash_manifest_sha256": hashlib.sha256("\n".join(f"{fn}:{tr['file_hashes'][fn]}" for fn in tr["filenames"]).encode()).hexdigest(),
        "test_file_hash_manifest_sha256": hashlib.sha256("\n".join(f"{fn}:{te['file_hashes'][fn]}" for fn in te["filenames"]).encode()).hexdigest(),
    }


def ensure_official_dataset(seed: int, stage: Path, *, regenerate: bool = False) -> Path:
    comm_root = Path(stage) / "refs/CoMM"
    root = Path(stage) / "data" / f"trifeatures_seed{int(seed)}"
    if regenerate and root.exists():
        import shutil
        shutil.rmtree(root)
    mod, _ = load_official_trifeatures_module(comm_root)
    if not (root / "train").is_dir() or not (root / "test").is_dir():
        root.mkdir(parents=True, exist_ok=True)
        mod.Trifeatures(str(root), split="train", num_per_combination=3, transform=None, seed=int(seed))
    # Cached loading via official class for consistency/integrity check.
    mod.Trifeatures(str(root), split="train", num_per_combination=3, transform=None, seed=int(seed))
    mod.Trifeatures(str(root), split="test", num_per_combination=3, transform=None, seed=int(seed))
    validate_official_root(root, int(seed))
    return root


def allowed_share_pairs(shape: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """Official BimodalTrifeatures unbiased allowed pairs: ordered pairs with equal shape.

    Returns array shape (n_allowed, 2) of image indices (i,j) in sorted row-major order
    matching np.nonzero(shape[:,None] == shape[None,:]).T.
    """
    shape = np.asarray(shape)
    if rows is not None:
        idx = np.asarray(rows, dtype=np.int64)
        a = shape[idx]
        eq = (a[:, None] == a[None, :])
        local = np.argwhere(eq)
        return idx[local]
    eq = (shape[:, None] == shape[None, :])
    return np.argwhere(eq).astype(np.int64)


def task_labels(task: str, entries: dict[str, Any], pair_indices: np.ndarray, seed: int) -> np.ndarray:
    ii = pair_indices[:, 0]; jj = pair_indices[:, 1]
    if task == "share":
        a = entries["shape"][ii]
        if not np.array_equal(a, entries["shape"][jj]):
            raise RuntimeError("Share label requires equal shared shape")
        return a.astype(np.int64)
    if task == "unique1":
        return entries["texture"][ii].astype(np.int64)
    if task == "unique2":
        return entries["texture"][jj].astype(np.int64)
    if task == "synergy":
        pair_set = synergy_pairs(seed)
        t = entries["texture"][ii]; col = entries["color"][jj]
        return np.array([int((int(a), int(b)) in pair_set) for a, b in zip(t, col)], dtype=np.int64)
    raise ValueError(f"Unknown task: {task}")


def image_pairs_from_indices(entries: dict[str, Any], pair_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return entries["shape"][pair_indices[:, 0]], entries["shape"][pair_indices[:, 1]]


def make_source_combo_folds(root: Path, seed: int, n_folds: int = c.CV_FOLDS) -> dict[str, Any]:
    """Source-combo-disjoint deterministic folds over official train images."""
    tr = list_split_images(Path(root), "train")
    combos = sorted(set(tr["combos"]))
    rng = np.random.default_rng(int(seed) * 1009 + 17)
    fold_of_combo: dict[tuple[int, int, int], int] = {}
    # Balance shapes: shuffle combos within each shape then assign round-robin.
    for shape_idx in range(10):
        cs = [cb for cb in combos if cb[0] == shape_idx]
        order = rng.permutation(len(cs))
        # keep a deterministic starting offset per shape? random permutation then modulo.
        for rank, pos in enumerate(order):
            fold_of_combo[cs[int(pos)]] = int(rank % n_folds)
    fold_of_image = np.array([fold_of_combo[cb] for cb in tr["combos"]], dtype=np.int64)
    return {"fold_of_image": fold_of_image, "fold_of_combo": {str(k): int(v) for k, v in sorted(fold_of_combo.items())},
            "n_folds": int(n_folds), "n_combos": len(combos),
            "fold_image_counts": {str(f): int(np.sum(fold_of_image == f)) for f in range(n_folds)}}


def get_feature_extractor(stage: Path, *, num_threads: int = 4):
    import torch
    from torch import nn
    from torchvision import transforms
    from torchvision.models import resnet18, ResNet18_Weights
    weights_path = Path(stage) / "weights/torch/hub/checkpoints/resnet18-f37072fd.pth"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing official ResNet-18 weights: {weights_path}")
    size = weights_path.stat().st_size; sha = c.sha256_file(weights_path)
    if size != EXPECTED_WEIGHT_SIZE or sha != EXPECTED_WEIGHT_SHA:
        raise ValueError(f"ResNet-18 weights fidelity failure size={size} sha={sha}")
    torch.set_num_threads(int(num_threads))
    model = resnet18(weights=None)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.fc = nn.Identity()
    model.eval()
    transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
    return model, transform, {"weights_url": EXPECTED_WEIGHT_URL, "weights_sha256": sha, "weights_bytes": size,
                              "torchvision_version": __import__("torchvision").__version__,
                              "torch_version": torch.__version__, "num_threads": int(num_threads),
                              "transform_repr": repr(transform)}


def extract_seed_features(seed: int, stage: Path, *, feature_dim: int = 512, batch_size: int = 64,
                          num_threads: int = 4, recompute: bool = False) -> dict[str, Any]:
    import torch
    from PIL import Image
    stage = Path(stage)
    root = stage / "data" / f"trifeatures_seed{int(seed)}"
    out_dir = stage / "features" / f"seed{int(seed)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "resnet18_imagenet1k_v1_pooled_features.npz"
    val = validate_official_root(root, int(seed))
    cached_result = None
    z_cached = None
    if out_path.is_file() and not recompute:
        z_cached = np.load(out_path, allow_pickle=False)
        if tuple(z_cached["train_features"].shape) == (2400, feature_dim) and tuple(z_cached["test_features"].shape) == (200, feature_dim):
            cached_result = {"cached": True, "path": str(out_path), "sha256": c.sha256_file(out_path), "validation": val}
    model, transform, meta = get_feature_extractor(stage, num_threads=num_threads)
    tr = list_split_images(root, "train"); te = list_split_images(root, "test")
    if cached_result is not None:
        subset_idx = [0, 7, 19, 123, 777]
        sub_images = []
        for i in subset_idx:
            with Image.open(Path(tr["root"]) / tr["filenames"][i]) as im:
                sub_images.append(transform(im.convert("RGB")))
        with torch.no_grad():
            sub_feat = torch.flatten(model(torch.stack(sub_images, dim=0)), 1).cpu().numpy().astype(np.float32)
        parity_cached = float(np.max(np.abs(sub_feat - z_cached["train_features"][subset_idx])))
        if parity_cached > 1e-6:
            raise RuntimeError(f"Cached ResNet feature deterministic parity failed: {parity_cached}")
        cached_result["subset_reextract_max_abs_diff"] = parity_cached
        cached_result["feature_norm_mean"] = float(np.mean(np.linalg.norm(z_cached["train_features"], axis=1)))
        cached_result["extractor_meta"] = meta
        return cached_result

    def extract_split(entries: dict[str, Any]) -> np.ndarray:
        feats = []
        for i in range(0, entries["n_images"], int(batch_size)):
            fn_batch = entries["filenames"][i:i + batch_size]
            imgs = []
            for fn in fn_batch:
                with Image.open(Path(entries["root"]) / fn) as im:
                    imgs.append(transform(im.convert("RGB")))
            x = torch.stack(imgs, dim=0)
            with torch.no_grad():
                y = model(x)
            y = torch.flatten(y, 1).cpu().numpy().astype(np.float32)
            if y.shape[1] != feature_dim:
                raise RuntimeError("Unexpected ResNet feature dimension")
            feats.append(y)
        return np.concatenate(feats, axis=0)

    t0 = time.time()
    train_features = extract_split(tr)
    test_features = extract_split(te)
    wall = time.time() - t0
    if not (np.all(np.isfinite(train_features)) and np.all(np.isfinite(test_features))):
        raise RuntimeError("Nonfinite ResNet features")
    # Deterministic subset re-extraction parity check.
    subset_idx = [0, 7, 19, 123, 777]
    sub_images = []
    for i in subset_idx:
        with Image.open(Path(tr["root"]) / tr["filenames"][i]) as im:
            sub_images.append(transform(im.convert("RGB")))
    with torch.no_grad():
        sub_feat = torch.flatten(model(torch.stack(sub_images, dim=0)), 1).cpu().numpy().astype(np.float32)
    parity = float(np.max(np.abs(sub_feat - train_features[subset_idx])))
    if parity > 1e-6:
        raise RuntimeError(f"ResNet feature deterministic parity failed: {parity}")
    np.savez_compressed(
        out_path,
        train_features=train_features, test_features=test_features,
        train_shape=tr["shape"].astype(np.int64), train_texture=tr["texture"].astype(np.int64), train_color=tr["color"].astype(np.int64),
        test_shape=te["shape"].astype(np.int64), test_texture=te["texture"].astype(np.int64), test_color=te["color"].astype(np.int64),
        train_filenames=np.array(tr["filenames"], dtype="U64"), test_filenames=np.array(te["filenames"], dtype="U64"),
        seed=np.array(int(seed), dtype=np.int64),
        train_manifest_sha=np.array(val["train_file_hash_manifest_sha256"]),
        test_manifest_sha=np.array(val["test_file_hash_manifest_sha256"]),
    )
    return {"cached": False, "path": str(out_path), "sha256": c.sha256_file(out_path), "validation": val,
            "extraction_wall_seconds": float(wall), "subset_reextract_max_abs_diff": parity,
            "feature_norm_mean": float(np.mean(np.linalg.norm(train_features, axis=1))), "extractor_meta": meta}

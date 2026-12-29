"""Frozen D1 protocol constants and prespecified recipes."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from common import PRIVATE, ROOT, T1_DIR, WORKTREE, t1_modules


SCHEMA = "d1-supervised-diagnosis-v1"
FOLD_SEED = 42
INNER_SEED = 1042
SEEDS = (12345, 23456)
ALPHAS_NORMALIZED = tuple(float(x) for x in np.logspace(-7, 3, 11))
CLASSICAL_ARMS = ("B0", "B1", "B2")
NEURAL_ARMS = ("C1", "C2", "C3", "C4")
ALL_ARMS = ("B0", "B1", "B2", "U1", "C1", "C2", "C3", "C4")
FAMILY = {
    "B0": "band_power",
    "B1": "pretrained_cbramod",
    "B2": "random_cbramod",
}

# Prespecified CBraMod recipes. CB-R1 is the official/historical multi-lr
# cosine recipe; CB-R2 adds conservative regularization, lower head LR for
# the ~60x larger native-token scale of randomly initialized CBraMod, and a
# short warmup. Both recipes are available identically to C3 and C4.
CB_RECIPES = {
    "CB-R1": dict(
        backbone_lr=1e-4, head_lr=5e-4, weight_decay=0.05, epochs=50,
        warmup_epochs=0, clip_grad=1.0, eta_min=1e-6, batch_size=64,
        source_note="CBraMod trainer multi_lr + per-update cosine, no warmup",
    ),
    "CB-R2": dict(
        backbone_lr=3e-5, head_lr=2e-5, weight_decay=0.10, epochs=50,
        warmup_epochs=3, clip_grad=1.0, eta_min=1e-6, batch_size=64,
        source_note="conservative regularized/lower-head-LR variant; linear warmup",
    ),
}

HEAD_RECIPES = {
    "HEAD-R1": dict(
        lr=5e-4, weight_decay=0.05, epochs=50, clip_grad=1.0,
        warmup_epochs=0, eta_min=1e-6, batch_size=64,
        source_note="official CBraMod multi_lr head LR at batch 64",
    ),
    "HEAD-R2": dict(
        lr=2e-5, weight_decay=0.10, epochs=50, clip_grad=1.0,
        warmup_epochs=3, eta_min=1e-6, batch_size=64,
        source_note="lower-LR regularized variant for 60x larger random-token scale",
    ),
}

U1_RECIPES = {
    "U1-R1": dict(
        lr=3e-4, min_lr=1e-6, weight_decay=0.05, warmup_epochs=5,
        warmup_steps=-1, weight_decay_end=None, layer_decay=0.65,
        epochs=20, clip_grad=None, batch_size=64, update_freq=1,
        loss_mse_weight=0.8, loss_temporal_weight=0.1, loss_roi_weight=0.1,
        drop=0.1, attn_drop_rate=0.0, drop_path=0.1,
        layer_scale_init_value=0.1, init_scale=0.001,
        source_note="exact official UnEBOLT main.py defaults",
    ),
    "U1-R2": dict(
        lr=3e-4, min_lr=1e-6, weight_decay=0.05, warmup_epochs=5,
        warmup_steps=-1, weight_decay_end=None, layer_decay=0.65,
        epochs=30, clip_grad=None, batch_size=64, update_freq=1,
        loss_mse_weight=0.8, loss_temporal_weight=0.1, loss_roi_weight=0.1,
        drop=0.1, attn_drop_rate=0.0, drop_path=0.1,
        layer_scale_init_value=0.1, init_scale=0.001,
        source_note="official recipe extended to 30 epochs to test undertraining",
    ),
}


def scan_ids() -> tuple[str, ...]:
    split, _ = __import__("common").split_and_files()
    train = tuple(split["train"])
    if len(train) != 15 or len({s.split("-", 1)[0] for s in train}) != 12:
        raise ValueError("training split coverage mismatch")
    return train


def outer_folds(ids: Sequence[str] | None = None):
    ids = tuple(scan_ids() if ids is None else ids)
    t1_core, _ = t1_modules()
    folds = t1_core.outer_folds(ids, seed=FOLD_SEED)
    if len(folds) != 4:
        raise ValueError("unexpected outer fold count")
    return folds


def inner_three_folds(fit_ids: Sequence[str]):
    """Deterministic 3-fold participant-grouped inner split over 9 participants."""
    fit_ids = tuple(fit_ids)
    people = sorted({s.split("-", 1)[0] for s in fit_ids})
    if len(people) != 9:
        raise ValueError("inner grouped split requires exactly 9 fit participants")
    order = np.random.default_rng(INNER_SEED).permutation(people).tolist()
    folds = []
    seen: set[str] = set()
    for i in range(3):
        held_people = set(order[i * 3:(i + 1) * 3])
        val = tuple(s for s in fit_ids if s.split("-", 1)[0] in held_people)
        fit = tuple(s for s in fit_ids if s.split("-", 1)[0] not in held_people)
        if not val or not fit or {s.split("-", 1)[0] for s in fit} & held_people:
            raise ValueError("inner split leakage or empty split")
        if any(s.split("-", 1)[0] in seen for s in val):
            raise ValueError("duplicate inner validation participant")
        seen.update(s.split("-", 1)[0] for s in val)
        folds.append((fit, val))
    if len(seen) != 9:
        raise ValueError("inner split does not cover 9 participants")
    return tuple(folds)


def private_path(*parts: str) -> Path:
    return Path(PRIVATE).joinpath(*parts)


def source_paths() -> dict[str, str]:
    return {
        "worktree": str(WORKTREE),
        "t1_dir": str(T1_DIR),
        "cbramod": str(ROOT / ".work/working/CBraMod"),
        "unebolt": str(ROOT / ".work/working/UnEBOLT"),
        "cbramod_checkpoint": str(ROOT / ".work/weights/cbramod/pretrained_weights.pth"),
        "labram_checkpoint": "/data/neurogroup/mingyangjiang/EEGxPlore/LaBraM/checkpoints/labram-base.pth",
    }

"""GT-0: Hierarchical synthetic multimodal benchmark & MST-Distill KD adapter."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_MST_DISTILL_PATH = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/gt0-refs/MST-Distill"
)
CORRUPTION_RATES = (0.0, 0.25, 0.50, 0.75, 1.0)
SEEDS = (0, 1, 2, 3, 4)


def load_mst_distillation_loss(mst_root: Path = DEFAULT_MST_DISTILL_PATH) -> Any:
    """Load official MST-Distill KD_methods/KD.py :: distillation_loss directly."""
    kd_path = Path(mst_root) / "KD_methods" / "KD.py"
    if not kd_path.exists():
        raise FileNotFoundError(f"MST-Distill KD.py not found at {kd_path}")
    spec = importlib.util.spec_from_file_location("mst_distill_kd", kd_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec from {kd_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.distillation_loss


def mst_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    temperature: float = 4.0,
    official_fn: Any | None = None,
) -> torch.Tensor:
    """Compute MST-Distill logit KD loss using official KD.py when available."""
    if official_fn is not None:
        args = SimpleNamespace(database="GT0", Tmodel="MLP")
        return official_fn(args, student_logits, teacher_logits, T=temperature)
    tar = teacher_logits.detach()
    student_probs_t = F.log_softmax(student_logits / temperature, dim=1)
    teacher_probs_t = F.softmax(tar / temperature, dim=1)
    return F.kl_div(student_probs_t, teacher_probs_t, reduction="batchmean") * (temperature * temperature)


@dataclass
class SplitData:
    x_s: np.ndarray
    x_t: np.ndarray
    y: np.ndarray
    event_id: np.ndarray
    instance_id: np.ndarray
    z_shared: np.ndarray
    nuisance: np.ndarray


@dataclass
class GT0Dataset:
    seed: int
    n_classes: int
    teacher_train: SplitData
    teacher_val: SplitData
    student_train: SplitData
    student_val: SplitData
    student_test: SplitData


def _orthonormal_proj(rng: np.random.Generator, d_in: int, d_out: int) -> np.ndarray:
    mat = rng.normal(size=(d_in, d_out))
    q, _ = np.linalg.qr(mat)
    if d_out <= d_in:
        return q[:, :d_out].astype(np.float32)
    extra = rng.normal(size=(d_in, d_out - d_in)) / np.sqrt(d_in)
    return np.concatenate([q, extra], axis=1).astype(np.float32)


def _generate_split(
    rng: np.random.Generator,
    *,
    n_events: int,
    instances_per_event: int,
    event_id_offset: int,
    prototypes: np.ndarray,
    u_proto_s: np.ndarray,
    u_proto_t: np.ndarray,
    w_s_shared: np.ndarray,
    w_t_shared: np.ndarray,
    w_s_uniq: np.ndarray,
    w_t_uniq: np.ndarray,
    w_s_nuis: np.ndarray,
    w_t_nuis: np.ndarray,
    sigma_ev: float = 0.55,
    sigma_inst: float = 0.35,
    sigma_s_irr: float = 1.80,
    sigma_t_irr: float = 0.35,
    rho: float = 0.70,
) -> SplitData:
    n_classes, d_s = prototypes.shape
    d_u = u_proto_s.shape[1]
    d_n = w_s_nuis.shape[0]
    d_feat = w_s_shared.shape[1]

    # Balanced class assignment across events
    event_classes = np.tile(np.arange(n_classes), int(np.ceil(n_events / n_classes)))[:n_events]
    rng.shuffle(event_classes)

    n_total = n_events * instances_per_event
    x_s = np.zeros((n_total, d_feat), dtype=np.float32)
    x_t = np.zeros((n_total, d_feat), dtype=np.float32)
    y = np.zeros(n_total, dtype=np.int64)
    event_id = np.zeros(n_total, dtype=np.int64)
    instance_id = np.arange(event_id_offset * instances_per_event, event_id_offset * instances_per_event + n_total, dtype=np.int64)
    z_shared_all = np.zeros((n_total, d_s), dtype=np.float32)
    nuis_all = np.zeros((n_total, d_n), dtype=np.float32)

    innov_scale = np.sqrt(1.0 - rho * rho)
    idx = 0
    for ev_local in range(n_events):
        c = int(event_classes[ev_local])
        ev_global = event_id_offset + ev_local
        z_ev = prototypes[c] + sigma_ev * rng.normal(size=d_s)
        nuis_ev = 0.5 * rng.normal(size=d_n)
        xi = rng.normal(size=d_s)
        nuis_t = rng.normal(size=d_n)
        for t in range(instances_per_event):
            if t > 0:
                xi = rho * xi + innov_scale * rng.normal(size=d_s)
                nuis_t = rho * nuis_t + innov_scale * rng.normal(size=d_n)
            z_inst = z_ev + sigma_inst * xi
            nuis_inst = nuis_ev + nuis_t
            u_s = u_proto_s[c] + 0.5 * rng.normal(size=d_u)
            u_t = u_proto_t[c] + 0.5 * rng.normal(size=d_u)

            feat_s = (
                0.70 * (z_inst @ w_s_shared)
                + 0.45 * (u_s @ w_s_uniq)
                + 0.75 * (nuis_inst @ w_s_nuis)
                + sigma_s_irr * rng.normal(size=d_feat)
            )
            feat_t = (
                1.35 * (z_inst @ w_t_shared)
                + 0.90 * (u_t @ w_t_uniq)
                + 0.75 * (nuis_inst @ w_t_nuis)
                + sigma_t_irr * rng.normal(size=d_feat)
            )
            x_s[idx] = feat_s.astype(np.float32)
            x_t[idx] = feat_t.astype(np.float32)
            y[idx] = c
            event_id[idx] = ev_global
            z_shared_all[idx] = z_inst.astype(np.float32)
            nuis_all[idx] = nuis_inst.astype(np.float32)
            idx += 1

    return SplitData(
        x_s=x_s,
        x_t=x_t,
        y=y,
        event_id=event_id,
        instance_id=instance_id,
        z_shared=z_shared_all,
        nuisance=nuis_all,
    )


def generate_gt0_dataset(seed: int) -> GT0Dataset:
    """Generate disjoint hierarchical multimodal partitions with known latent structure."""
    rng = np.random.default_rng(10000 + seed)
    n_classes = 4
    d_s, d_u, d_n, d_feat = 8, 4, 8, 24

    # Fixed per-seed orthogonal task prototypes & modality projections
    prototypes = (_orthonormal_proj(rng, d_s, n_classes).T * 2.40).astype(np.float32)
    u_proto_s = (_orthonormal_proj(rng, d_u, n_classes).T * 0.90).astype(np.float32)
    u_proto_t = (_orthonormal_proj(rng, d_u, n_classes).T * 1.25).astype(np.float32)

    w_s_shared = _orthonormal_proj(rng, d_s, d_feat)
    w_t_shared = _orthonormal_proj(rng, d_s, d_feat)
    w_s_uniq = _orthonormal_proj(rng, d_u, d_feat)
    w_t_uniq = _orthonormal_proj(rng, d_u, d_feat)
    w_s_nuis = _orthonormal_proj(rng, d_n, d_feat)
    w_t_nuis = _orthonormal_proj(rng, d_n, d_feat)

    # Strictly disjoint RNG streams & event offsets per partition
    splits = {}
    offset = 0
    for name, n_ev in (
        ("teacher_train", 240),
        ("teacher_val", 60),
        ("student_train", 40),
        ("student_val", 60),
        ("student_test", 100),
    ):
        split_rng = np.random.default_rng(rng.integers(0, 2**31 - 1))
        splits[name] = _generate_split(
            split_rng,
            n_events=n_ev,
            instances_per_event=4,
            event_id_offset=offset,
            prototypes=prototypes,
            u_proto_s=u_proto_s,
            u_proto_t=u_proto_t,
            w_s_shared=w_s_shared,
            w_t_shared=w_t_shared,
            w_s_uniq=w_s_uniq,
            w_t_uniq=w_t_uniq,
            w_s_nuis=w_s_nuis,
            w_t_nuis=w_t_nuis,
        )
        offset += n_ev

    return GT0Dataset(
        seed=seed,
        n_classes=n_classes,
        teacher_train=splits["teacher_train"],
        teacher_val=splits["teacher_val"],
        student_train=splits["student_train"],
        student_val=splits["student_val"],
        student_test=splits["student_test"],
    )


def corrupt_instance_pairing(
    x_t: np.ndarray,
    event_id: np.ndarray,
    y: np.ndarray,
    corruption_rate: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Corrupt exact instance-level pairing at exact rate p by cross-event replacement."""
    n = len(x_t)
    n_corrupt = int(round(corruption_rate * n))
    rng = np.random.default_rng(seed)
    x_t_obs = x_t.copy()
    corrupted_mask = np.zeros(n, dtype=bool)
    if n_corrupt == 0:
        return x_t_obs, corrupted_mask

    chosen = rng.choice(n, size=n_corrupt, replace=False)
    corrupted_mask[chosen] = True
    for i in chosen:
        # Prefer cross-event AND cross-class mismatch to reflect true pairing failure
        diff_cls_ev = np.where((event_id != event_id[i]) & (y != y[i]))[0]
        pool = diff_cls_ev if len(diff_cls_ev) > 0 else np.where(event_id != event_id[i])[0]
        j = int(rng.choice(pool))
        x_t_obs[i] = x_t[j]
    return x_t_obs, corrupted_mask

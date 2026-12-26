#!/usr/bin/env python3
"""ICME-R12H synthetic target/teacher generator using ds007216 feature geometry only.

Read-only inputs: frozen R10 ds007216 C1/C2/F1/F2 feature caches and B360
participant role/allocation manifests. No real fMRI target array is loaded.
All synthetic targets are generated from the frozen equations below.
"""
from __future__ import annotations

import math
import os
import pathlib
import sys

import numpy as np

import r12h_common as rc

R10_DIR = rc.WT / "pilot/transfer/icme_r10"
if str(R10_DIR) not in sys.path:
    sys.path.insert(0, str(R10_DIR))
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(rc.R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(rc.R9B_PRIV))
import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402


def load_meta():
    return c10.load_r9b_metadata()


def load_bundle(reps=rc.REPS):
    """Load metadata, allocation plan, feature caches and indexed geometry.

    The returned internal bundle uses integer participant indices only; aliases
    never leave private process memory or private receipts.
    """
    meta = load_meta()
    plan = rl.build_allocation_plan(meta)
    pids_sorted = sorted(meta["alias_by_pid"])
    if len(pids_sorted) != rc.N_PARTICIPANTS:
        raise RuntimeError("expected 23 participants")
    pid_to_idx = {p: i for i, p in enumerate(pids_sorted)}
    eval_pids = sorted(meta["eval_pids"])
    if len(eval_pids) != rc.N_EVAL:
        raise RuntimeError("expected 13 evaluation participants")
    eval_indices = np.asarray([pid_to_idx[p] for p in eval_pids], dtype=np.int64)
    train_core = sorted(meta["train_pids"])
    train_core_indices = np.asarray([pid_to_idx[p] for p in train_core], dtype=np.int64)
    features_raw = {rep: rl.load_features(rc.R10_PRIV, meta, rep) for rep in reps}

    # Universe core participant indices (9 training-core participants per LOO universe)
    universe_core = []
    for u_meta in sorted(meta["b360"]["universes"], key=lambda x: int(x["universe"])):
        core_pids = sorted(u_meta["point_to_participant"].values())
        if len(core_pids) != 9:
            raise RuntimeError("expected 9-participant universe core")
        universe_core.append(np.asarray([pid_to_idx[p] for p in core_pids], dtype=np.int64))
    if len(universe_core) != 10:
        raise RuntimeError("expected 10 LOO universes")

    allocations = []
    for ai, alloc in enumerate(plan["allocations"]):
        pids = sorted(alloc["pids"])
        slot_pid_idx = np.asarray([pid_to_idx[p] for p in pids], dtype=np.int64)
        offsets = np.asarray([int(alloc["segments"][p]["offset_in_support"]) for p in pids], dtype=np.int64)
        lengths = np.asarray([int(alloc["segments"][p]["length"]) for p in pids], dtype=np.int64)
        if int(lengths.sum()) != 360:
            raise RuntimeError("allocation frame budget invalid")
        label = f"N{int(alloc['n_participants'])}"
        if label not in rc.ALLOC_LABELS:
            raise RuntimeError("allocation label invalid")
        # Target index arrays in slot order (slots sorted ascending)
        tr_p = np.concatenate([
            np.full(int(lengths[s]), int(slot_pid_idx[s]), dtype=np.int64)
            for s in range(len(pids))
        ])
        tr_f = np.concatenate([
            int(offsets[s]) + np.arange(int(lengths[s]), dtype=np.int64)
            for s in range(len(pids))
        ])
        if tr_p.shape != (360,) or tr_f.shape != (360,):
            raise RuntimeError("train target index shape invalid")
        # Segment start positions in concatenated train rows
        seg_starts = np.concatenate([[0], np.cumsum(lengths)])[:-1]
        folds_raw = rl.inner_folds_for_universe(int(alloc["universe"]), pids)
        folds = []
        for f in folds_raw:
            fit_slots = sorted(int(s) for s in f["fit_slots"])
            val_slots = sorted(int(s) for s in f["validation_slots"])
            fit_rows = np.concatenate([
                np.arange(int(seg_starts[s]), int(seg_starts[s] + lengths[s]), dtype=np.int64)
                for s in fit_slots
            ])
            val_rows = np.concatenate([
                np.arange(int(seg_starts[s]), int(seg_starts[s] + lengths[s]), dtype=np.int64)
                for s in val_slots
            ])
            folds.append({
                "inner_fold": int(f["inner_fold"]),
                "fit_slots": fit_slots,
                "validation_slots": val_slots,
                "fit_rows": fit_rows,
                "validation_rows": val_rows,
            })
        allocations.append({
            "index": ai,
            "allocation_id_private": str(alloc["allocation_id"]),
            "universe": int(alloc["universe"]),
            "draw": int(alloc["draw"]),
            "label": label,
            "n_participants": int(alloc["n_participants"]),
            "frames_per_participant": int(alloc["frames_per_participant"]),
            "slot_pids_internal": pids,
            "slot_pid_idx": slot_pid_idx,
            "offsets": offsets,
            "lengths": lengths,
            "seg_starts": seg_starts,
            "train_pid_idx": tr_p,
            "train_frame_idx": tr_f,
            "folds": folds,
        })
    if len(allocations) != 360:
        raise RuntimeError("expected 360 B360 allocations")

    # Feature matrices in pids_sorted order as float64 arrays (read-only)
    features = {}
    for rep in reps:
        arr = np.empty((rc.N_PARTICIPANTS, rc.FRAMES, features_raw[rep][pids_sorted[0]].shape[1]), dtype=np.float64)
        for i, p in enumerate(pids_sorted):
            arr[i] = np.asarray(features_raw[rep][p], dtype=np.float64)
        features[rep] = arr
        del features_raw[rep]
    return {
        "meta": meta,
        "pids_sorted_private": pids_sorted,
        "pid_to_idx_private": pid_to_idx,
        "eval_indices": eval_indices,
        "train_core_indices": train_core_indices,
        "universe_core": universe_core,
        "features": features,
        "allocations": allocations,
    }


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def _chol_psd(M: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        ev, Q = np.linalg.eigh(M)
        M2 = Q @ np.diag(np.maximum(ev, 1e-12)) @ Q.T
        return np.linalg.cholesky(M2)


def _feature_latent(features_rep: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Feature-only standardization (all participants/rows ddof=0) then temporal demeaning.

    Returns (P,120,k) float64; no target values enter.
    """
    sub = features_rep[:, :, cols]
    mean = sub.mean(axis=(0, 1), keepdims=True)
    std = sub.std(axis=(0, 1), ddof=0, keepdims=True)
    zero = std <= 1e-12
    std = np.where(zero, 1.0, std)
    z = (sub - mean) / std
    z = z - z.mean(axis=1, keepdims=True)
    return z


def build_teacher_signals(features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Build frozen teacher signals keyed by f'{teacher}|{mapping}'.

    Each signal is float64 (23,120,64), globally unit RMS over all participants,
    frames and ROIs. Columns/mappings use frozen SHA-256-derived seeds.
    """
    P = rc.N_PARTICIPANTS
    T = rc.FRAMES
    q = rc.Q_ROIS
    eta = float(rc.VARYING_ETA)
    cols = {}
    B = {}
    Bvar = {}
    for rep in rc.REPS:
        d = int(features[rep].shape[2])
        for family in ("planted", "common"):
            rng_c = np.random.default_rng(rc.seed63(f"r12h-teacher-cols|{family}|{rep}"))
            cols[(rep, family)] = rng_c.choice(d, size=rc.TEACHER_K, replace=False)
            rng_b = np.random.default_rng(rc.seed63(f"r12h-teacher-B|{family}|{rep}"))
            B[(rep, family)] = rng_b.normal(size=(rc.TEACHER_K, q))
            for pi in range(P):
                rng_v = np.random.default_rng(rc.seed63(f"r12h-teacher-Bvar|{family}|{rep}|{pi}"))
                Bvar[(rep, family, pi)] = rng_v.normal(size=(rc.TEACHER_K, q))
    latent = {}
    for rep in rc.REPS:
        for family in ("planted", "common"):
            latent[(rep, family)] = _feature_latent(features[rep], cols[(rep, family)])

    def component(rep: str, family: str, mapping: str) -> np.ndarray:
        L = latent[(rep, family)]
        comp = np.zeros((P, T, q), dtype=np.float64)
        for pi in range(P):
            if mapping == "shared":
                Bm = B[(rep, family)]
            elif mapping == "participant_varying":
                Bm = (math.sqrt(1.0 - eta * eta) * B[(rep, family)]
                      + eta * Bvar[(rep, family, pi)])
            else:
                raise ValueError(mapping)
            comp[pi] = L[pi] @ Bm
        return comp

    out = {}
    for mapping in rc.MAPPINGS:
        for tch, rep in (("C1_planted", "C1"), ("F1_planted", "F1")):
            raw = component(rep, "planted", mapping)
            out[f"{tch}|{mapping}"] = raw / max(_rms(raw), 1e-30)
        comps = []
        for rep in rc.REPS:
            c = component(rep, "common", mapping)
            comps.append(c / max(_rms(c), 1e-30))
        raw = np.mean(np.stack(comps, axis=0), axis=0)
        out[f"common_balanced|{mapping}"] = raw / max(_rms(raw), 1e-30)
    for k, v in out.items():
        if not np.isfinite(v).all() or abs(_rms(v) - 1.0) > 1e-10:
            raise RuntimeError(f"teacher signal invalid: {k}")
    return out


def residual_covariances():
    T = rc.FRAMES
    q = rc.Q_ROIS
    phi = float(rc.CORR_PHI)
    rho = float(rc.CORR_ROI_RHO)
    idx = np.arange(T)
    Rt = phi ** np.abs(idx[:, None] - idx[None, :])
    Rr = np.full((q, q), rho, dtype=np.float64)
    np.fill_diagonal(Rr, 1.0)
    return Rt, Rr


def generate_residual_draws(residual_type: str, n_draws: int, namespace: str) -> np.ndarray:
    """Return (n_draws,23,120,64) float64; each draw globally unit RMS.

    namespace = 'test' or 'reference' gives disjoint frozen seed streams.
    """
    if namespace not in ("test", "reference"):
        raise ValueError(namespace)
    P = rc.N_PARTICIPANTS
    T = rc.FRAMES
    q = rc.Q_ROIS
    out = np.empty((n_draws, P, T, q), dtype=np.float64)
    if residual_type == "iid":
        for d in range(n_draws):
            rng = np.random.default_rng(rc.seed63(f"r12h-resid|{namespace}|iid|{d}"))
            E = rng.standard_normal((P, T, q))
            out[d] = E / max(_rms(E), 1e-30)
    elif residual_type == "correlated":
        Rt, Rr = residual_covariances()
        Lt = _chol_psd(Rt)
        Lr = _chol_psd(Rr)
        for d in range(n_draws):
            rng = np.random.default_rng(rc.seed63(f"r12h-resid|{namespace}|correlated|{d}"))
            Z = rng.standard_normal((P, T, q))
            # E[p] = Lt @ Z[p] @ Lr.T
            E = np.einsum("ij,pjk,lk->pil", Lt, Z, Lr, optimize=True)
            out[d] = E / max(_rms(E), 1e-30)
    else:
        raise ValueError(residual_type)
    if not np.isfinite(out).all():
        raise RuntimeError("residual draws non-finite")
    return out


def combined_target(signal: np.ndarray | None, residual: np.ndarray, c_s: float, c_e: float) -> np.ndarray:
    """Construct a condition target array (23,120,64) for one draw."""
    if signal is None:
        memset = np.zeros_like(residual)
    else:
        memset = signal
    return float(c_s) * memset + float(c_e) * residual

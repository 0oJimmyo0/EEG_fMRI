#!/usr/bin/env python3
"""PB-ASY1 production training core and checkpoint helpers."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import copy
import json
import sys
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PBL = os.path.abspath(os.path.join(HERE, "..", "pbasy"))
if PBL not in sys.path:
    sys.path.insert(0, PBL)

from pbasy_common import (  # noqa: E402
    EXPECTED_T, HIDDEN, NUM_CLASSES, PRIVATE_ROOT, PROTOCOL_SHA256, SEEDS,
    arrival_schedule, count_parameters, pnum, save_json_atomic, set_determinism,
    training_delay_trace, verify_protocol,
)
from pbasy_models import (  # noqa: E402
    ArrivalGRUASY1, CorrectableASY1, CorrectableRecurrence, InertialOnlyASY1,
    SynchronousASY1, arrival_chunk_forward, correctable_chunk_forward,
    inertial_only_chunk_forward, synchronous_chunk_forward,
)

METHOD_CLASS = {
    1: InertialOnlyASY1,
    2: SynchronousASY1,
    3: lambda: ArrivalGRUASY1(False),
    4: lambda: ArrivalGRUASY1(True),
    5: CorrectableASY1,
}
METHOD_NAMES = {
    1: "inertial_only_gru",
    2: "synchronous_multimodal_gru",
    3: "arrival_time_gru",
    4: "delay_conditioned_gru",
    5: "timestamp_correctable",
    6: "correctable_no_transport",
    7: "exact_chronological_replay",
}


def build_model(method: int) -> torch.nn.Module:
    if method not in (1, 2, 3, 4, 5):
        raise ValueError("invalid trainable method")
    return METHOD_CLASS[method]()


def checkpoint_path(method: int, rotation: int, seed: int) -> str:
    return os.path.join(PRIVATE_ROOT, "checkpoints", f"method{int(method)}_rotation{int(rotation)}_seed{int(seed)}.pt")


def initial_correctable_state(T: int, device):
    return {
        "hidden_c": torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=device),
        "m_prev": torch.zeros((HIDDEN,), dtype=torch.float32, device=device),
        "P_prev": torch.tensor(0.0, dtype=torch.float64, device=device),
        "pending": {}, "pending_arrival": {}, "chunk_start": 0, "T_total": int(T),
    }


def correctable_train_chunk(model: CorrectableASY1, inertial_chunk: torch.Tensor,
                            visual_full: torch.Tensor, delays: np.ndarray,
                            origins_all: np.ndarray, arrivals_all: np.ndarray,
                            a: int, b: int, state: dict, transport: bool = True):
    """One chunk training forward for method 5 (transport) / method 6 semantics.

    Reads raw visual rows only for arrivals in [a,b); caches detached c_s/P_s
    for future arrivals from current chunk across chunk boundary.
    """
    T = int(len(delays)); device = inertial_chunk.device
    L = b - a
    lo = int(np.searchsorted(arrivals_all, a, side="left"))
    hi = int(np.searchsorted(arrivals_all, b, side="left"))
    arr_o = origins_all[lo:hi]
    arr_t_local = (arrivals_all[lo:hi] - a).astype(np.int64)
    pa = dict(state.get("pending_arrival", {}))
    for s in range(a, b):
        ds = int(delays[s])
        if ds >= 0:
            R = s + ds
            if b <= R < T:
                pa[int(s)] = int(R)
    state["chunk_start"] = a
    state["pending_arrival"] = pa
    state["T_total"] = T
    x_emb = model.inertial_proj(inertial_chunk)
    def get_vis(origins_np):
        idx = torch.as_tensor(np.asarray(origins_np, dtype=np.int64), dtype=torch.long, device=device)
        return model.visual_proj(visual_full.index_select(0, idx))
    logits, new_state, aux = correctable_chunk_forward(
        model.core, x_emb, arr_o, arr_t_local, get_vis, state, transport=transport)
    # Build pending caches for future arrivals originating in current chunk.
    pending = dict(new_state["pending"])
    c_seq = aux["c_seq"]; P_seq = aux["P_seq"]
    for s in range(a, b):
        ds = int(delays[s])
        if ds >= 0:
            R = s + ds
            if b <= R < T:
                pending[int(s)] = {"c": c_seq[s - a].detach().clone(),
                                   "P": P_seq[s - a].detach().clone(), "delay": ds}
    new_state["pending"] = pending
    new_state["pending_arrival"] = pa
    new_state["T_total"] = T
    return logits, new_state, aux


def load_training_participants(rotation: int, repo, device) -> Dict[str, dict]:
    from pbasy_common import rotation_splits
    rot = rotation_splits(rotation)
    ids = sorted(rot["backbone_train"], key=pnum)
    out = {}
    for p in ids:
        d = load_features(rotation, p, repo, device)
        out[p] = d
    return out


def load_features(rotation: int, participant: str, repo, device) -> dict:
    from pbasy_common import load_labels_and_features
    raw = load_labels_and_features(rotation, participant, repo)
    return {
        "participant": participant, "pnum": pnum(participant), "T": int(raw["T"]),
        "inertial": torch.as_tensor(raw["inertial"], dtype=torch.float32, device=device),
        "visual": torch.as_tensor(raw["visual"], dtype=torch.float32, device=device),
        "labels": torch.as_tensor(raw["labels"], dtype=torch.long, device=device),
    }


def train_one_model(method: int, rotation: int, seed: int, data: Dict[str, dict],
                    epochs: int = 20, chunk_size: int = 128, device=None,
                    verbose: bool = True) -> dict:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    verify_protocol()
    set_determinism()
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))
    model = build_model(method).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, foreach=False)
    ids = sorted(data.keys(), key=pnum)
    order_rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([int(seed), int(rotation), 0x3C])))
    epoch_losses = []
    updates = 0
    t0 = time.perf_counter()
    for epoch in range(1, int(epochs) + 1):
        order_idx = order_rng.permutation(len(ids))
        order = [ids[int(i)] for i in order_idx]
        ep_loss_sum = 0.0; ep_rows = 0
        for p in order:
            d = data[p]; T = int(d["T"])
            labels = d["labels"]; inertial = d["inertial"]; visual = d["visual"]
            # delay schedule identical across methods 3-5 for this (seed,rotation,epoch,p)
            if method in (3, 4, 5):
                delays = training_delay_trace(seed, rotation, epoch, p, T)
                sched = arrival_schedule(delays)
                origins_all = sched["origins"]; arrivals_all = sched["arrivals"]
            else:
                delays = None; origins_all = None; arrivals_all = None
            hidden = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=device)
            state = initial_correctable_state(T, device) if method == 5 else None
            for a in range(0, T, int(chunk_size)):
                b = min(T, a + int(chunk_size)); L = b - a
                if method == 1:
                    logits, h_new = inertial_only_chunk_forward(model, inertial[a:b], hidden)
                    next_extra = {"hidden": h_new.detach()}
                elif method == 2:
                    logits, h_new = synchronous_chunk_forward(model, inertial[a:b], visual[a:b], hidden)
                    next_extra = {"hidden": h_new.detach()}
                elif method in (3, 4):
                    lo = int(np.searchsorted(arrivals_all, a, side="left"))
                    hi = int(np.searchsorted(arrivals_all, b, side="left"))
                    arr_o = origins_all[lo:hi]
                    arr_local = (arrivals_all[lo:hi] - a).astype(np.int64)
                    arr_delays = (arrivals_all[lo:hi] - origins_all[lo:hi]).astype(np.int64)
                    def gather_raw(origins_np, vis=visual):
                        idx = torch.as_tensor(np.asarray(origins_np, dtype=np.int64), dtype=torch.long, device=device)
                        return vis.index_select(0, idx)
                    logits, h_new = arrival_chunk_forward(
                        model, inertial[a:b], arr_o, arr_local, arr_delays, gather_raw, hidden)
                    next_extra = {"hidden": h_new.detach()}
                else:
                    logits, new_state, aux = correctable_train_chunk(
                        model, inertial[a:b], visual, delays, origins_all, arrivals_all,
                        a, b, state, transport=True)
                    next_extra = {"new_state": new_state}
                loss = F.cross_entropy(logits, labels[a:b], reduction="mean")
                if not torch.isfinite(loss):
                    raise RuntimeError(f"nonfinite loss method={method} ep={epoch} p={p} chunk={a}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(gn):
                    raise RuntimeError("nonfinite grad")
                opt.step()
                updates += 1
                ep_loss_sum += float(loss.detach().cpu().item()) * L
                ep_rows += L
                if method in (1, 2, 3, 4):
                    hidden = next_extra["hidden"]
                else:
                    ns = next_extra["new_state"]
                    state = {
                        "hidden_c": ns["hidden_c"].detach(),
                        "m_prev": ns["m_prev"].detach(),
                        "P_prev": ns["P_prev"].detach(),
                        "pending": {int(k): {"c": v["c"].detach().clone(),
                                             "P": v["P"].detach().clone(), "delay": v.get("delay", 0)}
                                    for k, v in ns["pending"].items()},
                        "pending_arrival": dict(ns["pending_arrival"]),
                        "chunk_start": b, "T_total": T,
                    }
        epoch_losses.append(float(ep_loss_sum / max(1, ep_rows)))
        if verbose:
            print(f"TRAIN method={method} rot={rotation} seed={seed} epoch={epoch}/{epochs} "
                  f"loss={epoch_losses[-1]:.6f} updates={updates} elapsed={time.perf_counter()-t0:.1f}s",
                  flush=True)
    elapsed = time.perf_counter() - t0
    meta = {
        "schema": "cmj-pbasy1-checkpoint-v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "method": int(method), "method_name": METHOD_NAMES[method],
        "rotation": int(rotation), "seed": int(seed),
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "parameter_count": int(count_parameters(model)),
        "epochs": int(epochs), "updates": int(updates),
        "epoch_losses": epoch_losses, "final_epoch_loss": float(epoch_losses[-1]) if epoch_losses else None,
        "backbone_train_participants": ids,
        "delay_schedule_scope": "methods 3-5 identical IID uniform [0,8] key PCG64 SeedSequence([9100,seed,rotation,epoch,participant_num])" if method in (3, 4, 5) else "natural synchronous/inertial inputs; no delay trace",
        "optimizer": {"type": "AdamW", "lr": 1e-3, "weight_decay": 1e-4, "foreach": False},
        "chunk_size": int(chunk_size), "grad_clip_norm": 1.0,
        "device": str(device),
        "torch_version": torch.__version__,
        "elapsed_seconds": float(elapsed),
    }
    return meta


def save_checkpoint(meta: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(meta, tmp)
    os.replace(tmp, path)
    import hashlib
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    m = {k: v for k, v in meta.items() if k != "state_dict"}
    m["checkpoint_path"] = path
    m["checkpoint_sha256"] = h
    m["checkpoint_bytes"] = int(os.path.getsize(path))
    save_json_atomic(path.replace(".pt", "_meta.json"), m)


def load_checkpoint(method: int, rotation: int, seed: int, device=None) -> Tuple[torch.nn.Module, dict]:
    path = checkpoint_path(method, rotation, seed)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("protocol_sha256") != PROTOCOL_SHA256 or int(ck.get("method")) != int(method):
        raise RuntimeError("checkpoint protocol/method mismatch")
    model = build_model(method)
    model.load_state_dict(ck["state_dict"])
    if device is not None:
        model = model.to(device)
    model.eval()
    return model, ck


def load_participant_tensors(rotation: int, participant: str, repo, device):
    return load_features(rotation, participant, repo, device)

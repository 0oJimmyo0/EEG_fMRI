#!/usr/bin/env python3
"""PB-S1A — Sharded GPU training & evaluation for arms A..G (140 configs total).

Reuses exact PB-ASY M4/R6 architecture (ArrivalGRUASY1(delay_conditioned=True)),
AdamW(lr=1e-3, wd=1e-4, foreach=False), chunk_size=128, grad_clip=1.0, determinism.
F trains 40 epochs and saves exact ep-20 snapshot as B; G trains 40 epochs and saves
exact ep-20 snapshot as C -> 0.0 diff parity on epochs 1..20 by construction!
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PB = os.path.abspath(os.path.join(HERE, ".."))
for rel in ("pbasy", "pbasy1"):
    p = os.path.abspath(os.path.join(PB, rel))
    if p not in sys.path:
        sys.path.insert(0, p)

from pbasy_common import (  # noqa: E402
    HIDDEN, NUM_CLASSES, REGIME_NAMES, ROTATIONS, SEEDS,
    arrival_schedule, count_parameters, evaluate_with_transition,
    evaluation_delay_trace, pnum, rotation_splits, set_determinism,
    training_delay_trace,
)
from pbasy_models import ArrivalGRUASY1, arrival_chunk_forward, arrival_stream_forward  # noqa: E402
from pbasy1_core import load_features, load_training_participants  # noqa: E402
from pbn3b_data import WearDevRepository  # noqa: E402

PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbs1a"
CKPT_DIR = os.path.join(PRIV_OUT, "checkpoints")
EVAL_DIR = os.path.join(PRIV_OUT, "eval")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)

ARMS_ALL = ["A", "B", "C", "D", "E", "F", "G"]


def make_delay_trace(arm: str, seed: int, rotation: int, epoch: int, p: str, T: int) -> np.ndarray:
    """Exact sequence-level delay trace with independent RNG streams."""
    pn = pnum(p)
    if arm == "A":
        return np.zeros(T, dtype=np.int64)
    if arm in ("B", "F"):
        return training_delay_trace(seed, rotation, epoch, p, T)
    if arm in ("C", "G"):
        coin_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([9300, int(seed), int(rotation), int(epoch), pn])))
        if float(coin_rng.random()) < 0.5:
            return np.zeros(T, dtype=np.int64)
        return training_delay_trace(seed, rotation, epoch, p, T)
    if arm == "D":
        d_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([9400, int(seed), int(rotation), int(epoch), pn])))
        val = int(d_rng.integers(0, 9))
        return np.full(T, val, dtype=np.int64)
    if arm == "E":
        coin_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([9300, int(seed), int(rotation), int(epoch), pn])))
        if float(coin_rng.random()) < 0.5:
            return np.zeros(T, dtype=np.int64)
        e_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([9500, int(seed), int(rotation), int(epoch), pn])))
        val = int(e_rng.integers(1, 9))
        return np.full(T, val, dtype=np.int64)
    raise ValueError(f"Unknown arm {arm}")


def post_change_0_3_acc(logits: np.ndarray, labels: np.ndarray) -> dict:
    """Accuracy on rows 0..3 (inclusive) after each true label change (i.e. t where y[t] != y[t-1] plus next 3 rows)."""
    y = np.asarray(labels, dtype=np.int64)
    pred = np.argmax(np.asarray(logits, dtype=np.float64), axis=1)
    T = int(y.shape[0])
    mask = np.zeros(T, dtype=bool)
    if T > 1:
        ch = np.flatnonzero(y[1:] != y[:-1]) + 1
        for c in ch:
            mask[c:min(T, c + 4)] = True
    n = int(mask.sum())
    return {"post_change_0_3_n_rows": n, "post_change_0_3_accuracy": float(np.mean(pred[mask] == y[mask])) if n > 0 else None}


def _update_arrival_stats(acc: dict, delays: np.ndarray, sched: dict):
    T = int(len(delays))
    counts = sched["counts"]
    d_hist = np.bincount(delays, minlength=9)[:9]
    acc["delay_hist"] += d_hist
    acc["n_rows"] += T
    acc["n_empty_arrivals"] += int(np.sum(counts == 0))
    acc["n_multi_arrivals"] += int(np.sum(counts > 1))
    # Synchronized singleton arrival: counts[t] == 1 and delays[t] == 0
    acc["n_sync_singleton"] += int(np.sum((counts == 1) & (delays == 0)))
    acc["n_dropped_tail"] += int(sched["n_never"])
    acc["n_sequences"] += 1
    if bool(np.all(delays == 0)):
        acc["n_zero_delay_sequences"] += 1


def _ckpt_path(arm: str, rot: int, seed: int) -> str:
    return os.path.join(CKPT_DIR, f"{arm}_rot{rot}_seed{seed}.pt")


def _eval_path(arm: str, rot: int, seed: int) -> str:
    return os.path.join(EVAL_DIR, f"{arm}_rot{rot}_seed{seed}.json")


def _save_ckpt(arm: str, rot: int, seed: int, model, epochs: int, updates: int, ep_losses: list, arr_stats: dict, elapsed: float, ids: list):
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    obj = {
        "schema": "pbs1a-checkpoint-v1",
        "arm": arm, "rotation": int(rot), "seed": int(seed),
        "parameter_count": int(count_parameters(model)),
        "epochs": int(epochs), "updates": int(updates),
        "epoch_losses": [float(x) for x in ep_losses],
        "backbone_train_participants": ids,
        "arrival_stats": {k: (v.tolist() if isinstance(v, np.ndarray) else int(v)) for k, v in arr_stats.items()},
        "elapsed_seconds": float(elapsed),
        "state_dict": sd,
    }
    p = _ckpt_path(arm, rot, seed)
    tmp = p + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, p)
    return obj


def _train_group(primary_arm: str, snapshot_arm: str | None, epochs: int, rot: int, seed: int, data: dict, device, chunk_size: int = 128):
    set_determinism()
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))
    model = ArrivalGRUASY1(delay_conditioned=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, foreach=False)
    ids = sorted(data.keys(), key=pnum)
    order_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), int(rot), 0x3C])))
    arr_stats = {
        "delay_hist": np.zeros(9, dtype=np.int64),
        "n_rows": 0, "n_empty_arrivals": 0, "n_multi_arrivals": 0,
        "n_sync_singleton": 0, "n_dropped_tail": 0, "n_sequences": 0, "n_zero_delay_sequences": 0,
    }
    ep_losses = []
    updates = 0
    t0 = time.perf_counter()
    snap_obj = None
    for ep in range(1, epochs + 1):
        order_idx = order_rng.permutation(len(ids))
        order = [ids[int(i)] for i in order_idx]
        ep_loss_sum = 0.0
        ep_rows = 0
        for p in order:
            d = data[p]
            T = int(d["T"])
            labels, inertial, visual = d["labels"], d["inertial"], d["visual"]
            delays = make_delay_trace(primary_arm, seed, rot, ep, p, T)
            sched = arrival_schedule(delays)
            _update_arrival_stats(arr_stats, delays, sched)
            origins_all, arrivals_all = sched["origins"], sched["arrivals"]
            hidden = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=device)
            for a in range(0, T, chunk_size):
                b = min(T, a + chunk_size)
                L = b - a
                lo = int(np.searchsorted(arrivals_all, a, side="left"))
                hi = int(np.searchsorted(arrivals_all, b, side="left"))
                arr_o = origins_all[lo:hi]
                arr_local = (arrivals_all[lo:hi] - a).astype(np.int64)
                arr_delays = (arrivals_all[lo:hi] - origins_all[lo:hi]).astype(np.int64)
                def gather_raw(origins_np, vis=visual):
                    idx = torch.as_tensor(np.asarray(origins_np, dtype=np.int64), dtype=torch.long, device=device)
                    return vis.index_select(0, idx)
                logits, h_new = arrival_chunk_forward(model, inertial[a:b], arr_o, arr_local, arr_delays, gather_raw, hidden)
                loss = F.cross_entropy(logits, labels[a:b], reduction="mean")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                updates += 1
                ep_loss_sum += float(loss.detach().cpu().item()) * L
                ep_rows += L
                hidden = h_new.detach()
        ep_losses.append(float(ep_loss_sum / max(1, ep_rows)))
        if snapshot_arm is not None and ep == 20:
            snap_obj = _save_ckpt(snapshot_arm, rot, seed, model, 20, updates, ep_losses, arr_stats, time.perf_counter() - t0, ids)
    full_obj = _save_ckpt(primary_arm, rot, seed, model, epochs, updates, ep_losses, arr_stats, time.perf_counter() - t0, ids)
    return full_obj, snap_obj


def _eval_arm(arm: str, rot: int, seed: int, eval_data: dict, device, chunk_size: int = 128):
    ck = torch.load(_ckpt_path(arm, rot, seed), map_location="cpu", weights_only=False)
    model = ArrivalGRUASY1(delay_conditioned=True).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    res = {}
    with torch.no_grad():
        for reg in REGIME_NAMES:
            res[reg] = {}
            for p, d in sorted(eval_data.items(), key=lambda kv: pnum(kv[0])):
                delays = evaluation_delay_trace(reg, rot, p, d["T"])
                out = arrival_stream_forward(model, d["inertial"], d["visual"], delays, chunk_size=chunk_size)
                logits = out["logits"].detach().cpu().numpy().astype(np.float64)
                labels = d["labels"].detach().cpu().numpy().astype(np.int64)
                mt = evaluate_with_transition(logits, labels)
                pc = post_change_0_3_acc(logits, labels)
                mt.update(pc)
                res[reg][p] = mt
    payload = {
        "arm": arm, "rotation": int(rot), "seed": int(seed),
        "epochs": int(ck["epochs"]), "updates": int(ck["updates"]),
        "epoch_losses": ck["epoch_losses"],
        "arrival_stats": ck["arrival_stats"],
        "elapsed_seconds": ck["elapsed_seconds"],
        "metrics_by_regime_participant": res,
    }
    ep = _eval_path(arm, rot, seed)
    tmp = ep + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, ep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    repo = WearDevRepository()
    pairs = [(r, s) for r in ROTATIONS for s in SEEDS]
    my_pairs = [pair for i, pair in enumerate(pairs) if i % args.num_shards == args.shard]
    print(f"[PB-S1A] shard {args.shard}/{args.num_shards}: {len(my_pairs)} (rot,seed) pairs on {device}", flush=True)

    # Groups: A (20), F->B (40 w/ ep20 snap), G->C (40 w/ ep20 snap), D (20), E (20)
    groups = [("A", None, 20), ("F", "B", 40), ("G", "C", 40), ("D", None, 20), ("E", None, 20)]
    for rot, seed in my_pairs:
        tr_data = None
        ev_data = None
        for p_arm, s_arm, ep in groups:
            need_p = not os.path.isfile(_ckpt_path(p_arm, rot, seed))
            need_s = (s_arm is not None) and (not os.path.isfile(_ckpt_path(s_arm, rot, seed)))
            if need_p or need_s:
                if tr_data is None:
                    tr_data = load_training_participants(rot, repo, device)
                print(f"  TRAIN {p_arm}({ep}ep){'->snap:'+s_arm if s_arm else ''} rot={rot} seed={seed}", flush=True)
                _train_group(p_arm, s_arm, ep, rot, seed, tr_data, device)
            for arm_e in [a for a in (p_arm, s_arm) if a is not None]:
                if not os.path.isfile(_eval_path(arm_e, rot, seed)):
                    if ev_data is None:
                        ev_ids = sorted(rotation_splits(rot)["evaluation"], key=pnum)
                        ev_data = {p: load_features(rot, p, repo, device) for p in ev_ids}
                    _eval_arm(arm_e, rot, seed, ev_data, device)
        print(f"  DONE rot={rot} seed={seed}", flush=True)
    print(f"[PB-S1A SHARD {args.shard} COMPLETE]", flush=True)


if __name__ == "__main__":
    main()

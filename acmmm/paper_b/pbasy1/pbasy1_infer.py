#!/usr/bin/env python3
"""PB-ASY1 vectorized inference wrappers for methods 1-7."""
from __future__ import annotations

import hashlib
import sys
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PBL = os.path.abspath(os.path.join(HERE, "..", "pbasy"))
if PBL not in sys.path:
    sys.path.insert(0, PBL)

from pbasy_common import (  # noqa: E402
    arrival_schedule, evaluation_delay_trace, pnum, trace_sha256,
)
from pbasy_models import (  # noqa: E402
    arrival_stream_forward, correctable_stream_forward, exact_replay_correctable,
    inertial_stream_forward, synchronous_stream_forward,
)


def infer_trajectory(method: int, model5, models: dict, inertial: torch.Tensor,
                     visual: torch.Tensor, delays: np.ndarray,
                     chunk_size: int = 128) -> dict:
    """Infer one participant/arm under one delay trace on device tensors."""
    if method == 1:
        logits = inertial_stream_forward(models[1], inertial, chunk_size=chunk_size)
        return {"logits": logits, "ledger": {"n_arrivals": 0, "n_never_arrived": 0,
                                             "visual_rows_read": 0, "mode": "inertial_only"}}
    if method == 2:
        logits = synchronous_stream_forward(models[2], inertial, visual, chunk_size=chunk_size)
        T = int(inertial.shape[0])
        return {"logits": logits, "ledger": {"n_arrivals": T, "n_never_arrived": 0,
                                             "visual_rows_read": T, "mode": "privileged_synchronous"}}
    if method in (3, 4):
        out = arrival_stream_forward(models[method], inertial, visual, delays, chunk_size=chunk_size)
        sched = arrival_schedule(delays)
        return {"logits": out["logits"], "ledger": {
            "T": int(len(delays)), "n_arrivals": int(sched["n_arrivals"]),
            "n_never_arrived": int(sched["n_never"]),
            "visual_rows_read": int(sched["n_arrivals"]),
            "counts_by_row": sched["counts"].tolist(),
            "origins": sched["origins"].tolist(), "arrivals": sched["arrivals"].tolist(),
            "trace_sha256": trace_sha256(delays)}}
    if method in (5, 6):
        transport = (method == 5)
        out = correctable_stream_forward(
            model5.core,
            lambda a, b: model5.inertial_proj(inertial[a:b]),
            lambda origins: model5.visual_proj(visual[torch.as_tensor(np.asarray(origins, dtype=np.int64),
                                                                      dtype=torch.long, device=visual.device)]),
            delays, chunk_size=chunk_size, transport=transport,
            detach_across_chunks=False, collect_ledger=True)
        sched = arrival_schedule(delays)
        return {"logits": out["logits"], "ledger": {
            "T": int(len(delays)), "n_arrivals": int(sched["n_arrivals"]),
            "n_never_arrived": int(sched["n_never"]),
            "visual_rows_read": int(sched["n_arrivals"]),
            "counts_by_row": sched["counts"].tolist(),
            "origins": sched["origins"].tolist(), "arrivals": sched["arrivals"].tolist(),
            "trace_sha256": trace_sha256(delays), "transport": bool(transport),
            "ledger_chunks": out.get("ledger_chunks", [])}}
    if method == 7:
        out = exact_replay_correctable(model5, inertial, visual, delays,
                                       chunk_size=chunk_size, include_online=False)
        sched = arrival_schedule(delays)
        return {"logits": out["logits_replay"], "ledger": {
            "T": int(len(delays)), "n_arrivals": int(sched["n_arrivals"]),
            "n_never_arrived": int(sched["n_never"]),
            "visual_rows_read": int(sched["n_arrivals"]),
            "mode": "exact_chronological_replay_reference",
            "counts_by_row": sched["counts"].tolist(),
            "origins": sched["origins"].tolist(), "arrivals": sched["arrivals"].tolist(),
            "trace_sha256": trace_sha256(delays)}}
    raise ValueError("invalid method")


def compare_logits(a: torch.Tensor, b: torch.Tensor, atol=1e-5, rtol=1e-4):
    x = a.detach().cpu().numpy().astype(np.float64)
    y = b.detach().cpu().numpy().astype(np.float64)
    d = np.abs(x - y)
    tol = atol + rtol * np.abs(y)
    rel = d / np.maximum(np.abs(y), 1e-300)
    return {"max_abs": float(d.max()) if d.size else 0.0,
            "max_rel": float(rel.max()) if rel.size else 0.0,
            "violations": int(np.count_nonzero(d > tol))}

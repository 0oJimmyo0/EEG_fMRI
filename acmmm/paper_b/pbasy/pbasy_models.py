#!/usr/bin/env python3
"""PB-ASY production models and streaming recurrence implementations.

Source-driven API references verified against installed torch 2.12.1:
- torch.nn.GRU/Linear/LayerNorm/Sequential: https://pytorch.org/docs/stable/nn.html
- torch.autograd / in-place index_add: https://pytorch.org/docs/stable/notes/autograd.html
Official reference inspections are recorded in CMJ_PBASY_SOURCE_CORRESPONDENCE.md;
this is a task-specific GRU + correctable decay-memory recurrence, not a
reproduction of S5/Mamba/MiniROAD.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from pbasy_common import (
    ATOL_F32_ASY0, ATOL_F64_ASY0, ATOL_F32_ASY1, HIDDEN, NUM_CLASSES,
    RTOL_F32_ASY0, RTOL_F64_ASY0, RTOL_F32_ASY1, affine_scan_prefix,
    arrival_schedule,
)


def make_projection(in_dim: int, out_dim: int = HIDDEN) -> nn.Sequential:
    # Same projection module style as frozen PB-N3C: Linear -> ReLU -> LayerNorm.
    return nn.Sequential(
        nn.Linear(int(in_dim), int(out_dim), bias=True),
        nn.ReLU(),
        nn.LayerNorm(int(out_dim), eps=1e-5, elementwise_affine=True),
    )


class CorrectableRecurrence(nn.Module):
    """Correctable multimodal recurrence core (ASY0 model and ASY1 method row)."""
    def __init__(self, hidden_dim: int = HIDDEN, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.gru = nn.GRU(self.hidden_dim, self.hidden_dim, num_layers=1,
                          bias=True, batch_first=False)
        self.wa = nn.Linear(self.hidden_dim, 1, bias=True)
        self.wb = nn.Linear(2 * self.hidden_dim, self.hidden_dim, bias=True)
        self.wo = nn.Linear(2 * self.hidden_dim, self.num_classes, bias=True)


class CorrectableASY1(nn.Module):
    def __init__(self):
        super().__init__()
        self.inertial_proj = make_projection(600, HIDDEN)
        self.visual_proj = make_projection(2048, HIDDEN)
        self.core = CorrectableRecurrence(HIDDEN, NUM_CLASSES)


class InertialOnlyASY1(nn.Module):
    def __init__(self):
        super().__init__()
        self.inertial_proj = make_projection(600, HIDDEN)
        self.gru = nn.GRU(HIDDEN, HIDDEN, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(HIDDEN, NUM_CLASSES, bias=True)


class SynchronousASY1(nn.Module):
    def __init__(self):
        super().__init__()
        self.inertial_proj = make_projection(600, HIDDEN)
        self.visual_proj = make_projection(2048, HIDDEN)
        self.gru = nn.GRU(2 * HIDDEN, HIDDEN, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(HIDDEN, NUM_CLASSES, bias=True)


class ArrivalGRUASY1(nn.Module):
    def __init__(self, delay_conditioned: bool):
        super().__init__()
        self.delay_conditioned = bool(delay_conditioned)
        self.inertial_proj = make_projection(600, HIDDEN)
        self.visual_proj = make_projection(2048, HIDDEN)
        inp = 2 * HIDDEN + 1 + (1 if self.delay_conditioned else 0)
        self.gru = nn.GRU(inp, HIDDEN, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(HIDDEN, NUM_CLASSES, bias=True)


def _as_double_tensor(val, device):
    if isinstance(val, torch.Tensor):
        return val.to(device=device, dtype=torch.float64)
    return torch.tensor(float(val), dtype=torch.float64, device=device)


def _clone_pending(pending: Dict[int, dict], device) -> Dict[int, dict]:
    return {int(k): {"c": v["c"].to(device).clone(), "P": _as_double_tensor(v["P"], device).clone()}
            for k, v in pending.items()}


def correctable_chunk_forward(core: CorrectableRecurrence,
                              x_emb_chunk: torch.Tensor,
                              arr_origins: np.ndarray,
                              arr_times_local: np.ndarray,
                              get_visual_emb: callable,
                              state: dict,
                              transport: bool = True) -> Tuple[torch.Tensor, dict, dict]:
    """One streaming chunk for method 5/6 recurrence.

    x_emb_chunk: [L,H] projected inertial embeddings already differentiable.
    dates/arrivals: arr_origins absolute row ids, arr_times_local local row ids.
    get_visual_emb(origins)->[N,H] projected visual embeddings fetched only for
    observations arriving in this chunk (no pending/future reads).
    state: {'hidden_c':(1,1,H),'m_prev':(H,),'P_prev':scalar double tensor,'pending':dict}
    """
    dev = x_emb_chunk.device
    dtype = x_emb_chunk.dtype
    L = int(x_emb_chunk.shape[0]); H = core.hidden_dim
    hidden_c = state.get("hidden_c")
    if hidden_c is None:
        hidden_c = torch.zeros((1, 1, H), dtype=dtype, device=dev)
    hidden_c = hidden_c.to(device=dev, dtype=dtype)
    m_prev = state.get("m_prev")
    if m_prev is None:
        m_prev = torch.zeros((H,), dtype=dtype, device=dev)
    m_prev = m_prev.to(device=dev, dtype=dtype)
    P_prev = _as_double_tensor(state.get("P_prev", 0.0), dev)
    pending_in = state.get("pending", {})
    pending_in = _clone_pending(pending_in, dev)

    c_out, h_n = core.gru(x_emb_chunk.unsqueeze(1), hidden_c)
    c_seq = c_out.squeeze(1)  # [L,H]
    a_seq = 0.01 + 0.98 * torch.sigmoid(core.wa(c_seq)).squeeze(-1)  # [L]
    loga = torch.log(a_seq)
    P_seq = P_prev + torch.cumsum(loga.to(torch.float64), dim=0)  # [L] double

    N = int(len(arr_origins))
    c_inject = torch.zeros((L, H), dtype=dtype, device=dev)
    consumed = set()
    chunk_start = int(state.get("chunk_start", -1000000000))
    if N > 0:
        arr_origins = np.asarray(arr_origins, dtype=np.int64)
        arr_times_local = np.asarray(arr_times_local, dtype=np.int64)
        c_list = [None] * N
        P_list = [None] * N
        # Identify local origins (in current chunk) vs pending prior-origin values.
        # The caller passes global origin ids; local ids are supplied via state chunk_start.
        local_mask = (arr_origins >= chunk_start) & (arr_origins < chunk_start + L)
        if bool(local_mask.any()):
            local_idx_np = np.flatnonzero(local_mask)
            local_origins = arr_origins[local_idx_np]
            c_local = c_seq.index_select(0, torch.as_tensor(local_origins - chunk_start, dtype=torch.long, device=dev))
            P_local = P_seq.index_select(0, torch.as_tensor(local_origins - chunk_start, dtype=torch.long, device=dev))
        else:
            local_idx_np = np.array([], dtype=np.int64)
            c_local = None; P_local = None
        prev_idx_np = np.flatnonzero(~local_mask)
        if prev_idx_np.size:
            for j in prev_idx_np.tolist():
                s = int(arr_origins[j])
                if s not in pending_in:
                    raise RuntimeError(f"pending observation {s} not cached")
                c_list[j] = pending_in[s]["c"].to(device=dev, dtype=dtype)
                P_list[j] = _as_double_tensor(pending_in[s]["P"], dev)
                consumed.add(s)
        # Assemble c_s and P_s tensors in event order, keeping local gradient slices.
        if local_idx_np.size and prev_idx_np.size:
            # combine by constructing index-safe copy with CopySlices-friendly assignment
            c_arr = torch.zeros((N, H), dtype=dtype, device=dev)
            P_arr = torch.zeros((N,), dtype=torch.float64, device=dev)
            if local_idx_np.size:
                c_arr[torch.as_tensor(local_idx_np, dtype=torch.long, device=dev)] = c_local
                P_arr[torch.as_tensor(local_idx_np, dtype=torch.long, device=dev)] = P_local
            for j in prev_idx_np.tolist():
                c_arr[j] = c_list[j]
                P_arr[j] = P_list[j]
        elif local_idx_np.size:
            # pure local events, direct index_select preserves gradient without copy
            c_arr = torch.stack([c_local[i] for i in range(N)], dim=0) if False else c_local
            P_arr = P_local
        else:
            c_arr = torch.stack([c_list[j] for j in range(N)], dim=0)
            P_arr = torch.stack([P_list[j] for j in range(N)], dim=0)
        vis_emb = get_visual_emb(arr_origins)
        if vis_emb.shape != (N, H):
            raise ValueError("visual arrival embedding shape mismatch")
        b_arr = torch.tanh(core.wb(torch.cat([c_arr, vis_emb.to(device=dev, dtype=dtype)], dim=-1)))
        t_idx = torch.as_tensor(arr_times_local, dtype=torch.long, device=dev)
        if transport:
            factor = torch.exp(P_seq.index_select(0, t_idx) - P_arr).to(dtype)
            contrib = b_arr * factor.unsqueeze(-1)
        else:
            contrib = b_arr
        c_inject = c_inject.index_add(0, t_idx, contrib)
    m_seq = affine_scan_prefix(a_seq, c_inject, m_prev)
    logits = core.wo(torch.cat([c_seq, m_seq], dim=-1))
    # Build next pending cache for observations originated in this chunk whose arrival is future.
    new_pending = {}
    # Retain old pending observations that did not arrive in this chunk.
    # (Caller provides pending_meta arrival times through state['pending_arrival'] mapping.)
    pend_arrival = state.get("pending_arrival", {})
    for s, ent in pending_in.items():
        if s in consumed:
            continue
        arr_t = int(pend_arrival.get(s, s + ent.get("delay", -1)))
        if arr_t >= chunk_start + L and arr_t < int(state.get("T_total", 10**18)):
            new_pending[s] = ent
    new_state = {
        "hidden_c": h_n,
        "m_prev": m_seq[-1],
        "P_prev": P_seq[-1],
        "pending": new_pending,
        "pending_arrival": dict(pend_arrival),
        "chunk_start": chunk_start + L,
        "T_total": int(state.get("T_total", 10**18)),
    }
    return logits, new_state, {"a_seq": a_seq, "P_seq": P_seq, "c_seq": c_seq, "m_seq": m_seq}


def correctable_chunk_prepare_state(state: dict, T: int, chunk_start: int, delays: np.ndarray) -> dict:
    """Fill pending_arrival mapping and register future pending origins after chunk."""
    return state


def correctable_stream_forward(core: CorrectableRecurrence,
                               x_fn,
                               get_visual_emb_fn,
                               delays: np.ndarray,
                               chunk_size: int = 128,
                               transport: bool = True,
                               detach_across_chunks: bool = False,
                               collect_ledger: bool = False) -> dict:
    """Full-sequence streaming correctable recurrence with pending state carry.

    x_fn(a,b)->[L,H] (already projected; chunk-wise projection allowed).
    get_visual_emb_fn(origins)->[N,H] (projected visual embeddings at arrival only).
    P is accumulated float64; hidden/m/P/pending detached at chunk boundaries if requested.
    """
    d = np.asarray(delays, dtype=np.int64)
    T = int(d.shape[0])
    sched = arrival_schedule(d)
    arrivals_all = sched["arrivals"]; origins_all = sched["origins"]
    dev = None
    state = {"hidden_c": None, "m_prev": None, "P_prev": torch.tensor(0.0, dtype=torch.float64),
             "pending": {}, "pending_arrival": {}, "chunk_start": 0, "T_total": T}
    logits_all = []
    ledger_events = []
    chunk_size = int(chunk_size)
    for a in range(0, T, chunk_size):
        b = min(T, a + chunk_size); L = b - a
        # arrivals in [a,b)
        lo = int(np.searchsorted(arrivals_all, a, side="left"))
        hi = int(np.searchsorted(arrivals_all, b, side="left"))
        arr_o = origins_all[lo:hi]; arr_t = arrivals_all[lo:hi] - a
        x_chunk = x_fn(a, b)
        if dev is None:
            dev = x_chunk.device
        # Prepare pending cache for observations originated in this chunk with future arrival >=b
        state["chunk_start"] = a
        # after processing chunk we need to know arrival times of new pending; store current delays
        pre_pending = state["pending"]
        # Pending arrival mapping for old and new candidates
        pa = dict(state.get("pending_arrival", {}))
        for s in range(a, b):
            ds = int(d[s])
            if ds >= 0:
                R = s + ds
                if b <= R < T:
                    pa[int(s)] = int(R)
        state["pending_arrival"] = pa
        logits_chunk, new_state, aux = correctable_chunk_forward(
            core, x_chunk, arr_o, arr_t,
            lambda origins: get_visual_emb_fn(origins),
            state, transport=transport)
        logits_all.append(logits_chunk)
        if collect_ledger:
            ledger_events.append({"chunk_start": a, "chunk_end": b,
                                  "arrival_origins": arr_o.tolist(),
                                  "arrival_local_rows": arr_t.tolist(),
                                  "n_arrivals": int(len(arr_o))})
        # Cache c_s/P_s for origins in current chunk whose arrival >= b
        # Extract c_seq/P_seq from aux; full local indices available.
        c_seq = aux["c_seq"]; P_seq = aux["P_seq"]
        pending = dict(new_state["pending"])
        for s in range(a, b):
            ds = int(d[s])
            if ds < 0:
                continue
            R = s + ds
            if b <= R < T:
                c_s = c_seq[s - a]
                P_s = P_seq[s - a]
                if detach_across_chunks:
                    c_s = c_s.detach(); P_s = P_s.detach()
                pending[int(s)] = {"c": c_s, "P": P_s, "delay": ds}
        new_state["pending"] = pending
        new_state["pending_arrival"] = pa
        # Carry state, optionally detach
        if detach_across_chunks:
            new_state["hidden_c"] = new_state["hidden_c"].detach()
            new_state["m_prev"] = new_state["m_prev"].detach()
            new_state["P_prev"] = new_state["P_prev"].detach()
        state = new_state
    logits = torch.cat(logits_all, dim=0) if logits_all else torch.zeros((0, core.num_classes), dtype=torch.float32, device=dev)
    out = {"logits": logits, "core_state": state}
    if collect_ledger:
        out["ledger_chunks"] = ledger_events
        out["ledger_summary"] = {
            "T": T, "n_arrivals": int(sched["n_arrivals"]),
            "n_never_arrived": int(sched["n_never"]),
            "origins_sha256": __import__("hashlib").sha256(arrivals_all.tobytes() + origins_all.tobytes()).hexdigest(),
            "counts_by_row": sched["counts"].tolist(),
        }
    return out


# ---------------------------------------------------------------------------
# ASY1 train/eval chunk forward methods 1-4 (and sync/inertial)
# ---------------------------------------------------------------------------

def inertial_only_chunk_forward(model: InertialOnlyASY1, inertial_chunk: torch.Tensor,
                                hidden_c: torch.Tensor):
    x = model.inertial_proj(inertial_chunk)
    out, h = model.gru(x.unsqueeze(1), hidden_c)
    logits = model.classifier(out.squeeze(1))
    return logits, h


def synchronous_chunk_forward(model: SynchronousASY1, inertial_chunk: torch.Tensor,
                              visual_chunk: torch.Tensor, hidden_c: torch.Tensor):
    x = torch.cat([model.inertial_proj(inertial_chunk),
                   model.visual_proj(visual_chunk)], dim=-1)
    out, h = model.gru(x.unsqueeze(1), hidden_c)
    logits = model.classifier(out.squeeze(1))
    return logits, h


def arrival_chunk_forward(model: ArrivalGRUASY1, inertial_chunk: torch.Tensor,
                          arr_origins: np.ndarray, arr_arrival_local: np.ndarray,
                          arr_delays: np.ndarray, visual_gather_fn,
                          hidden_c: torch.Tensor):
    L = int(inertial_chunk.shape[0]); H = HIDDEN
    dev = inertial_chunk.device
    in_emb = model.inertial_proj(inertial_chunk)
    vis_sum = torch.zeros((L, H), dtype=in_emb.dtype, device=dev)
    count = torch.zeros((L,), dtype=in_emb.dtype, device=dev)
    delay_sum = torch.zeros((L,), dtype=in_emb.dtype, device=dev)
    N = int(len(arr_origins))
    if N > 0:
        v_raw = visual_gather_fn(arr_origins)  # [N,2048] raw standardized visual rows at arrival
        v_emb = model.visual_proj(v_raw)
        t_idx = torch.as_tensor(arr_arrival_local, dtype=torch.long, device=dev)
        vis_sum = vis_sum.index_add(0, t_idx, v_emb)
        ones = torch.ones((N,), dtype=in_emb.dtype, device=dev)
        count = count.index_add(0, t_idx, ones)
        delays_t = torch.as_tensor(arr_delays, dtype=in_emb.dtype, device=dev)
        delay_sum = delay_sum.index_add(0, t_idx, delays_t)
    if model.delay_conditioned:
        mean_delay = torch.where(count > 0, delay_sum / torch.clamp(count, min=1.0), torch.zeros_like(count)) / 8.0
        x = torch.cat([in_emb, vis_sum, count.unsqueeze(-1), mean_delay.unsqueeze(-1)], dim=-1)
    else:
        x = torch.cat([in_emb, vis_sum, count.unsqueeze(-1)], dim=-1)
    out, h = model.gru(x.unsqueeze(1), hidden_c)
    logits = model.classifier(out.squeeze(1))
    return logits, h


def arrival_stream_forward(model: ArrivalGRUASY1, inertial: torch.Tensor,
                           visual: torch.Tensor, delays: np.ndarray,
                           chunk_size: int = 128, detach_across_chunks: bool = True) -> dict:
    d = np.asarray(delays, dtype=np.int64); T = int(d.shape[0])
    sched = arrival_schedule(d)
    origins_all = sched["origins"]; arrivals_all = sched["arrivals"]
    h = None
    outs = []; ledger = []
    for a in range(0, T, chunk_size):
        b = min(T, a + chunk_size)
        lo = int(np.searchsorted(arrivals_all, a, side="left"))
        hi = int(np.searchsorted(arrivals_all, b, side="left"))
        arr_o = origins_all[lo:hi]; arr_t = arrivals_all[lo:hi] - a
        arr_delays = (arrivals_all[lo:hi] - origins_all[lo:hi]).astype(np.int64)
        if h is None:
            h = torch.zeros((1, 1, HIDDEN), dtype=next(model.parameters()).dtype, device=inertial.device)
        logits, h_new = arrival_chunk_forward(
            model, inertial[a:b], arr_o, arr_t, arr_delays,
            lambda origins: visual[torch.as_tensor(origins, dtype=torch.long, device=visual.device)],
            h)
        outs.append(logits)
        ledger.append({"chunk_start": a, "chunk_end": b, "origins": arr_o.tolist(),
                       "arrivals_local": arr_t.tolist(), "delays": arr_delays.tolist()})
        h = h_new.detach() if detach_across_chunks else h_new
    return {"logits": torch.cat(outs, 0), "ledger_chunks": ledger,
            "ledger_summary": {"T": T, "n_arrivals": int(sched["n_arrivals"]),
                               "n_never_arrived": int(sched["n_never"]),
                               "counts_by_row": sched["counts"].tolist()}}


def inertial_stream_forward(model: InertialOnlyASY1, inertial: torch.Tensor,
                            chunk_size: int = 128) -> torch.Tensor:
    T = int(inertial.shape[0]); h = None; outs = []
    mdtype = next(model.parameters()).dtype
    for a in range(0, T, chunk_size):
        b = min(T, a + chunk_size)
        if h is None:
            h = torch.zeros((1, 1, HIDDEN), dtype=mdtype, device=inertial.device)
        logits, h = inertial_only_chunk_forward(model, inertial[a:b], h)
        h = h.detach(); outs.append(logits)
    return torch.cat(outs, 0)


def synchronous_stream_forward(model: SynchronousASY1, inertial: torch.Tensor,
                               visual: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
    T = int(inertial.shape[0]); h = None; outs = []
    mdtype = next(model.parameters()).dtype
    for a in range(0, T, chunk_size):
        b = min(T, a + chunk_size)
        if h is None:
            h = torch.zeros((1, 1, HIDDEN), dtype=mdtype, device=inertial.device)
        logits, h = synchronous_chunk_forward(model, inertial[a:b], visual[a:b], h)
        h = h.detach(); outs.append(logits)
    return torch.cat(outs, 0)


def exact_replay_correctable(model: CorrectableASY1, inertial: torch.Tensor,
                             visual: torch.Tensor, delays: np.ndarray,
                             chunk_size: int = 128, include_online: bool = False) -> dict:
    """Method 7 exact chronological replay using only delivered observations.

    For delay bound D<=8, at deadline T all observations s<=T-D are delivered
    and form a delayed baseline recurrence; the last D rows are added only if
    their arrival s+d_s<=T.  No pending/future visual row is read for any output.
    """
    core = model.core
    d = np.asarray(delays, dtype=np.int64); T = int(d.shape[0]); dev = inertial.device
    if d.size and int(d.max()) > 8:
        raise ValueError("exact replay fast path requires delay<=8")
    # Causal sequence states and cached projection of delivered visual rows only.
    c_parts = []; P_parts = []
    with torch.no_grad():
        h = None
        P_prev = torch.tensor(0.0, dtype=torch.float64, device=dev)
        for a in range(0, T, chunk_size):
            b = min(T, a + chunk_size)
            if h is None:
                h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=dev)
            x = model.inertial_proj(inertial[a:b])
            cout, h_new = core.gru(x.unsqueeze(1), h)
            c_chunk = cout.squeeze(1)
            a_seq = 0.01 + 0.98 * torch.sigmoid(core.wa(c_chunk)).squeeze(-1)
            P_chunk = P_prev + torch.cumsum(torch.log(a_seq).to(torch.float64), dim=0)
            c_parts.append(c_chunk); P_parts.append(P_chunk)
            h = h_new.detach(); P_prev = P_chunk[-1].detach()
        c_all = torch.cat(c_parts, 0)
        P_all = torch.cat(P_parts, 0)
        a_all = 0.01 + 0.98 * torch.sigmoid(core.wa(c_all)).squeeze(-1)
        sched = arrival_schedule(d)
        origins_del = torch.as_tensor(sched["origins"], dtype=torch.long, device=dev)
        b_deliv = torch.zeros((T, HIDDEN), dtype=torch.float32, device=dev)
        if origins_del.numel() > 0:
            v_del = model.visual_proj(visual.index_select(0, origins_del))
            c_del = c_all.index_select(0, origins_del)
            b_vals = torch.tanh(core.wb(torch.cat([c_del, v_del], dim=-1)))
            b_deliv[origins_del] = b_vals
        # Delayed baseline: c_base[T] = b[T-8]*exp(P_T-P_{T-8}) for T>=8.
        c_base = torch.zeros((T, HIDDEN), dtype=torch.float32, device=dev)
        if T > 8 and origins_del.numel() > 0:
            fac_base = torch.exp(P_all[8:] - P_all[:T - 8]).to(torch.float32)
            c_base[8:] = b_deliv[:T - 8] * fac_base.unsqueeze(-1)
        # Solve the delayed-baseline recurrence m_base_T = a_T*m_base_{T-1}+c_base_T.
        m_parts = []; m_prev = torch.zeros((HIDDEN,), dtype=torch.float32, device=dev)
        for a in range(0, T, chunk_size):
            b = min(T, a + chunk_size)
            m_chunk = affine_scan_prefix(a_all[a:b], c_base[a:b], m_prev)
            m_parts.append(m_chunk); m_prev = m_chunk[-1]
        m_replay = torch.cat(m_parts, 0)
        # Add recent delivered rows s=T-k (k=0..7) with exp(P_T-P_s) transport.
        for k in range(0, 8):
            if T <= k:
                continue
            t_idx = torch.arange(k, T, dtype=torch.long, device=dev)
            s_idx = t_idx - k
            d_s = torch.as_tensor(d[s_idx.detach().cpu().numpy()], dtype=torch.long, device=dev)
            mask = d_s <= k
            if bool(mask.any()):
                sel_t = t_idx[mask]; sel_s = s_idx[mask]
                fac = torch.exp(P_all.index_select(0, sel_t) - P_all.index_select(0, sel_s)).to(torch.float32)
                corr = b_deliv.index_select(0, sel_s) * fac.unsqueeze(-1)
                m_replay = m_replay.index_copy(0, sel_t, m_replay.index_select(0, sel_t) + corr)
        logits7 = core.wo(torch.cat([c_all, m_replay], dim=-1))
    logits5 = None
    if include_online:
        out5 = correctable_stream_forward(
            core, lambda a, b: model.inertial_proj(inertial[a:b]),
            lambda origins: model.visual_proj(visual[torch.as_tensor(origins, dtype=torch.long, device=dev)]),
            d, chunk_size=chunk_size, transport=True, detach_across_chunks=False)
        logits5 = out5["logits"]
    return {"logits_replay": logits7, "logits_online": logits5,
            "m_replay": m_replay, "c_seq": c_all, "P_seq": P_all,
            "b_delivered": b_deliv, "arrival_schedule": sched}


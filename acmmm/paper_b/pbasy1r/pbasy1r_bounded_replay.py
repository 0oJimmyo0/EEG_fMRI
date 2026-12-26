#!/usr/bin/env python3
"""PB-ASY1R exact bounded-suffix chronological replay for M5/R2.

Semantics (frozen protocol task 2):
- D_max = 8, ring length 9.
- Causal inertial GRU states c_t, decay scalars a_t, cumulative P_t are causal.
- At deadline t with arrivals A_t (origins s with s+d_s=t):
  compute b_s=tanh(W_b[c_s; visual_proj(visual_s)]) using cached c_s/P_s and
  the delivered visual row only; read visual payload only for s in A_t.
  s_min=min(A_t); replay suffix rows s_min..t with cached a_u and delivered
  b_u (zero when origin u not yet delivered): m_u=a_u*m_{u-1}+b_u.
  Emit logits from readout(c_t,m_t). No arrivals -> single causal step.
- Cache state immediately before row s_min (S[s_min]) via ring S[u mod 9].
- Pending c_s/P_s cache for origins awaiting delivery (max 8); deleted on
  arrival. No future/unavailable payload read.

Source-driven implementation details verified against installed torch 2.12.1:
- torch.nn.GRU / Linear / LayerNorm / GELU: https://pytorch.org/docs/stable/nn.html
- torch.Tensor.index_select / slice assignment follow torch indexing semantics:
  https://pytorch.org/docs/stable/tensor_view.html
No production model architecture is defined here; this module executes the
frozen recurrence for a supplied model exposing inertial_proj, visual_proj and
core (gru, wa, wb, wo).
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

HIDDEN = 128
NUM_CLASSES = 19
D_MAX = 8
RING = D_MAX + 1

# Analytic cache overhead (bytes): pending c/P max 8 entries for online;
# bounded ring S/c/a/P/b/delivered plus pending c/P max 8.
PENDING_C_P_MAX_BYTES = 8 * (HIDDEN * 4 + 8)
ONLINE_CACHE_OVERHEAD_BYTES = PENDING_C_P_MAX_BYTES
BOUNDED_CACHE_OVERHEAD_BYTES = (
    RING * HIDDEN * 4          # S ring states before rows
    + RING * HIDDEN * 4        # c ring
    + RING * 4                 # a ring
    + RING * 8                 # P ring
    + RING * HIDDEN * 4        # delivered b ring
    + RING                     # delivered flags (uint8)
    + PENDING_C_P_MAX_BYTES    # pending c/P
)


def _trace_sha256(delays: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(delays, dtype=np.int64))
    return hashlib.sha256(arr.tobytes()).hexdigest()


class BoundedSuffixReplay:
    """Exact bounded-suffix chronological replay engine for one model/trace."""

    def __init__(self, model, device):
        self.model = model
        self.core = model.core
        self.device = device
        self.reset()

    def reset(self):
        dev = self.device
        self.h_c = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=dev)
        self.P_prev = torch.tensor(0.0, dtype=torch.float64, device=dev)
        # S[u mod RING] = memory state immediately before row u
        self.S = torch.zeros((RING, HIDDEN), dtype=torch.float32, device=dev)
        self.c_ring = torch.zeros((RING, HIDDEN), dtype=torch.float32, device=dev)
        self.a_ring = torch.zeros((RING,), dtype=torch.float32, device=dev)
        self.P_ring = torch.zeros((RING,), dtype=torch.float64, device=dev)
        self.b_ring = torch.zeros((RING, HIDDEN), dtype=torch.float32, device=dev)
        self.delivered = torch.zeros((RING,), dtype=torch.bool, device=dev)
        # row identity guard: slot u mod RING belongs to row u (or -1)
        self.row_id = torch.full((RING,), -1, dtype=torch.long, device=dev)
        self.pending: Dict[int, dict] = {}
        self.rows_seen = 0
        self.max_pending_observed = 0
        self.replayed_counts: List[int] = []
        self.arrival_counts: List[int] = []
        self.visual_rows_read = 0

    def step(self, t: int, inertial_row: torch.Tensor,
             arr_origins: Sequence[int],
             get_visual_rows: Optional[Callable[[List[int]], torch.Tensor]],
             delay_t: int = 0):
        """Process deadline t (one row, batch one). Returns (logits [19], n_replayed).

        inertial_row: raw standardized [600] or [1,600] tensor on device.
        arr_origins: origins s whose visual row arrives at deadline t (s+d_s==t).
        get_visual_rows(arr_list)->[len(arr_list),2048] raw visual rows; called
        only when arr_origins is non-empty and only for delivered origins.
        """
        if int(t) != int(self.rows_seen):
            raise RuntimeError(f"bounded replay non-sequential deadline {t} vs {self.rows_seen}")
        if t < 0:
            raise ValueError("negative deadline")
        dev = self.device
        model = self.model
        core = self.core
        delay_t = int(delay_t)
        if delay_t > D_MAX or delay_t < -1:
            raise ValueError(f"delay {delay_t} outside frozen bound [-1,{D_MAX}]")

        x = model.inertial_proj(inertial_row.reshape(1, 600)).reshape(1, 1, HIDDEN)
        out, h_new = core.gru(x, self.h_c)
        c_t = out.reshape(HIDDEN)
        a_t = 0.01 + 0.98 * torch.sigmoid(core.wa(c_t.reshape(1, HIDDEN))).reshape(())
        P_t = self.P_prev + torch.log(a_t.to(torch.float64))

        slot_t = int(t % RING)
        # The slot for row t was outside the last-9 window; clear stale state.
        self.c_ring[slot_t] = c_t.detach()
        self.a_ring[slot_t] = a_t.detach()
        self.P_ring[slot_t] = P_t.detach()
        self.b_ring[slot_t].zero_()
        self.delivered[slot_t] = False
        self.row_id[slot_t] = int(t)

        arr_list = sorted(int(s) for s in (arr_origins if arr_origins is not None else []))
        # Validate origins: no future/unbounded access; unique per deadline.
        if len(set(arr_list)) != len(arr_list):
            raise RuntimeError("duplicate arrival origins in deadline")
        for s in arr_list:
            if s < 0 or s > t or (t - s) > D_MAX:
                raise RuntimeError(f"arrival origin {s} outside bounded window at deadline {t}")

        if arr_list:
            if get_visual_rows is None:
                raise RuntimeError("visual access callback required on arrivals")
            vis_raw = get_visual_rows(arr_list)
            if vis_raw.shape != (len(arr_list), 2048):
                raise ValueError(f"delivered visual shape {tuple(vis_raw.shape)}")
            self.visual_rows_read += len(arr_list)
            v_emb = model.visual_proj(vis_raw.to(device=dev, dtype=torch.float32))
            c_list = []
            P_list = []
            for s in arr_list:
                if s == t:
                    cs, Ps = c_t, P_t
                else:
                    if s not in self.pending:
                        raise RuntimeError(f"pending origin {s} missing at arrival deadline {t}")
                    # Cached values at origin; detach is already applied in cache.
                    cs = self.pending[s]["c"]
                    Ps = self.pending[s]["P"]
                    del self.pending[s]
                c_list.append(cs)
                P_list.append(Ps)
            c_arr = torch.stack(c_list, dim=0).to(device=dev, dtype=torch.float32)
            b_arr = torch.tanh(core.wb(torch.cat([c_arr, v_emb], dim=-1)))
            # Delivered b vectors stored at original-row slots.
            for j, s in enumerate(arr_list):
                bslot = int(s % RING)
                self.b_ring[bslot] = b_arr[j].detach()
                self.delivered[bslot] = True
            s_min = int(arr_list[0])
            # Read base state before row s_min before any suffix-slot updates
            # overwrite the outgoing slot (s_min can equal t-8; S slots are
            # separate from b/a/c rings and only (t+1) is overwritten at end).
            m = self.S[int(s_min % RING)].clone()
            for u in range(s_min, int(t) + 1):
                uslot = int(u % RING)
                # Identity guard: slot must correspond to row u.
                if int(self.row_id[uslot]) != int(u):
                    raise RuntimeError(f"ring row mismatch u={u} row_id={int(self.row_id[uslot])}")
                m = self.a_ring[uslot] * m
                if bool(self.delivered[uslot].item()):
                    m = m + self.b_ring[uslot]
                if u < t:
                    self.S[int((u + 1) % RING)] = m.detach()
            self.S[int((t + 1) % RING)] = m.detach()
            m_t = m
            n_replayed = int(t) - s_min + 1
        else:
            # No arrivals: single causal decay step from cached state before t.
            m_prev = self.S[slot_t]
            m_t = self.a_ring[slot_t] * m_prev
            self.S[int((t + 1) % RING)] = m_t.detach()
            n_replayed = 1

        logits = core.wo(torch.cat([c_t, m_t], dim=-1))
        # Cache pending c_t/P_t only for observations with positive delay; the
        # future arrival will consume it once and delete it.
        if delay_t > 0:
            self.pending[int(t)] = {"c": c_t.detach().clone(), "P": P_t.detach().clone()}
        if len(self.pending) > D_MAX:
            raise RuntimeError(f"pending cache exceeded bound 8: {len(self.pending)}")
        self.max_pending_observed = max(self.max_pending_observed, len(self.pending))

        self.h_c = h_new.detach()
        self.P_prev = P_t.detach()
        self.rows_seen += 1
        self.replayed_counts.append(int(n_replayed))
        self.arrival_counts.append(int(len(arr_list)))
        return logits, int(n_replayed)

    def persistent_cache_bytes(self) -> int:
        tensors = [self.S, self.c_ring, self.a_ring, self.P_ring, self.b_ring,
                   self.delivered, self.row_id, self.h_c, self.P_prev]
        total = sum(int(t.numel() * t.element_size()) for t in tensors)
        for ent in self.pending.values():
            total += int(ent["c"].numel() * ent["c"].element_size())
            total += int(ent["P"].numel() * ent["P"].element_size())
        return total


def bounded_suffix_replay_trajectory(model, inertial: torch.Tensor, visual: torch.Tensor,
                                     delays: np.ndarray, device=None,
                                     access_tracker: Optional[callable] = None) -> dict:
    """Run bounded-suffix replay over a full trajectory on device tensors.

    access_tracker(list_of_origins, t) if provided is called before visual
    gather with origins allegedly available at deadline t for validation.
    Only visual rows for real arrivals are ever indexed.
    """
    if device is None:
        device = inertial.device
    d = np.asarray(delays, dtype=np.int64)
    T = int(d.shape[0])
    if T and int(d.max()) > D_MAX:
        raise ValueError("delay exceeds frozen bound 8")
    # arrival events by deadline
    arrivals_by_t: List[List[int]] = [[] for _ in range(T)]
    n_arrivals = 0
    n_never = 0
    for s in range(T):
        ds = int(d[s])
        if ds < 0:
            n_never += 1
            continue
        at = s + ds
        if at < T:
            arrivals_by_t[at].append(s)
            n_arrivals += 1
        else:
            n_never += 1
    engine = BoundedSuffixReplay(model, device)
    logits_rows = []
    with torch.no_grad():
        for t in range(T):
            arr_s = arrivals_by_t[t]
            def get_vis(origins_list, _t=t):
                if access_tracker is not None:
                    access_tracker(list(origins_list), int(_t))
                idx = torch.as_tensor(np.asarray(origins_list, dtype=np.int64), dtype=torch.long, device=device)
                return visual.index_select(0, idx)
            lg, _nrep = engine.step(t, inertial[t], arr_s, get_vis, delay_t=int(d[t]))
            logits_rows.append(lg.reshape(1, NUM_CLASSES))
        logits = torch.cat(logits_rows, 0) if logits_rows else torch.zeros((0, NUM_CLASSES), device=device)
    rc = np.asarray(engine.replayed_counts, dtype=np.int64)
    counts_by_row = np.zeros(T, dtype=np.int64)
    if n_arrivals:
        for at in range(T):
            counts_by_row[at] = len(arrivals_by_t[at])
    ledger = {
        "T": T, "n_arrivals": int(n_arrivals), "n_never_arrived": int(n_never),
        "visual_rows_read": int(engine.visual_rows_read),
        "trace_sha256": _trace_sha256(d),
        "counts_by_row_sha256": hashlib.sha256(counts_by_row.tobytes()).hexdigest(),
        "counts_by_row_sum": int(counts_by_row.sum()),
        "max_pending_observed": int(engine.max_pending_observed),
        "replayed_rows_total": int(rc.sum()), "replayed_rows_mean": float(rc.mean()) if rc.size else 0.0,
        "replayed_rows_max": int(rc.max()) if rc.size else 0,
        "replayed_rows_min": int(rc.min()) if rc.size else 0,
        "replayed_rows_distribution": {str(k): int(np.count_nonzero(rc == k)) for k in range(1, RING + 1)},
        "mode": "bounded_suffix_chronological_replay",
    }
    return {"logits": logits, "ledger": ledger,
            "replayed_counts": rc, "cache_overhead_bytes_analytic": BOUNDED_CACHE_OVERHEAD_BYTES,
            "cache_overhead_bytes_measured": int(engine.persistent_cache_bytes())}


def literal_replay_deadline(model, inertial: torch.Tensor, visual: torch.Tensor,
                            delays: np.ndarray, deadline: int, device=None,
                            chunk_size: int = 128) -> torch.Tensor:
    """Literal full-prefix chronological replay at one deadline.

    Recomputes causal c/a/P on 0..deadline, forms delivered set
    {s<=deadline: 0<=d_s and s+d_s<=deadline}, and replays memory from row 0
    applying m_u=a_u*m_{u-1}+b_u for delivered origins (zero otherwise).
    Uses origin-time injection (algebraically identical to arrival transport).
    """
    if device is None:
        device = inertial.device
    d = np.asarray(delays, dtype=np.int64)
    Tmax = int(deadline) + 1
    if Tmax <= 0:
        raise ValueError("deadline must be >=0")
    if d.shape[0] < Tmax:
        raise ValueError("deadline beyond sequence")
    core = model.core
    with torch.no_grad():
        # causal c/a/P over full prefix using stable chunked execution
        h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=device)
        P_prev = torch.tensor(0.0, dtype=torch.float64, device=device)
        c_parts = []
        P_parts = []
        for a in range(0, Tmax, int(chunk_size)):
            b = min(Tmax, a + int(chunk_size))
            x = model.inertial_proj(inertial[a:b].to(device=device, dtype=torch.float32))
            out, hnew = core.gru(x.unsqueeze(1), h)
            c_chunk = out.squeeze(1)
            a_chunk = 0.01 + 0.98 * torch.sigmoid(core.wa(c_chunk)).squeeze(-1)
            P_chunk = P_prev + torch.cumsum(torch.log(a_chunk).to(torch.float64), dim=0)
            c_parts.append(c_chunk)
            P_parts.append(P_chunk)
            h = hnew.detach()
            P_prev = P_chunk[-1].detach()
        c_seq = torch.cat(c_parts, 0)
        P_seq = torch.cat(P_parts, 0)
        a_seq = 0.01 + 0.98 * torch.sigmoid(core.wa(c_seq)).squeeze(-1)
        avail_s = [s for s in range(Tmax)
                   if int(d[s]) >= 0 and s + int(d[s]) <= int(deadline)]
        b_ins = torch.zeros((Tmax, HIDDEN), dtype=torch.float32, device=device)
        if avail_s:
            idx = torch.as_tensor(np.asarray(avail_s, dtype=np.int64), dtype=torch.long, device=device)
            v_raw = visual.index_select(0, idx.to(visual.device))
            v_emb = model.visual_proj(v_raw.to(device=device, dtype=torch.float32))
            b_vals = torch.tanh(core.wb(torch.cat([c_seq.index_select(0, idx), v_emb], dim=-1)))
            b_ins.index_copy_(0, idx, b_vals)
        # literal chronological recurrence from row 0 to deadline
        m = torch.zeros((HIDDEN,), dtype=torch.float32, device=device)
        for u in range(Tmax):
            m = a_seq[u] * m + b_ins[u]
        logits = core.wo(torch.cat([c_seq[-1], m], dim=-1))
    return logits.detach().reshape(NUM_CLASSES)


def online_correctable_logits_reference(model, inertial: torch.Tensor, visual: torch.Tensor,
                                        delays: np.ndarray, device=None,
                                        chunk_size: int = 128) -> torch.Tensor:
    """Production online correction logits via frozen ASY1 correctable stream."""
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    pb = os.path.abspath(os.path.join(here, "..", "pbasy"))
    if pb not in sys.path:
        sys.path.insert(0, pb)
    from pbasy_models import correctable_stream_forward
    with torch.no_grad():
        out = correctable_stream_forward(
            model.core,
            lambda a, b: model.inertial_proj(inertial[a:b]),
            lambda origins: model.visual_proj(
                visual[torch.as_tensor(np.asarray(origins, dtype=np.int64), dtype=torch.long,
                                       device=visual.device)]),
            delays, chunk_size=chunk_size, transport=True,
            detach_across_chunks=False)
    return out["logits"]

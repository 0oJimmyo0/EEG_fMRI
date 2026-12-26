#!/usr/bin/env python3
"""PB-ASY0 mathematical verification implementation and chronological reference."""
from __future__ import annotations

import math
import time
import tracemalloc
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PBL = os.path.abspath(os.path.join(HERE, "..", "pbasy"))
if PBL not in sys.path:
    sys.path.insert(0, PBL)
from pbasy_common import (  # noqa: E402
    ATOL_F32_ASY0, ATOL_F64_ASY0, HIDDEN, NUM_CLASSES, RTOL_F32_ASY0, RTOL_F64_ASY0,
    arrival_schedule, affine_scan_prefix,
)
from pbasy_models import CorrectableRecurrence, correctable_stream_forward  # noqa: E402


def tolerance_violations(a, b, atol, rtol):
    x = np.asarray(a, dtype=np.float64); y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        return {"shape_match": False, "max_abs": float("inf"), "max_rel": float("inf"),
                "violations": int(x.size + y.size), "max_norm_error": float("inf")}
    d = np.abs(x - y)
    tol = atol + rtol * np.abs(y)
    rel = d / np.maximum(np.abs(y), 1e-300)
    norm = d / np.maximum(tol, 1e-300)
    return {"shape_match": True, "max_abs": float(d.max()) if d.size else 0.0,
            "max_rel": float(rel.max()) if rel.size else 0.0,
            "violations": int(np.count_nonzero(d > tol)),
            "max_norm_error": float(norm.max()) if norm.size else 0.0}


def make_synthetic_model(seed: int, dtype=torch.float64, device=torch.device("cpu")) -> CorrectableRecurrence:
    torch.manual_seed(int(seed))
    m = CorrectableRecurrence(HIDDEN, NUM_CLASSES).to(device=device, dtype=dtype)
    m.eval()
    return m


def reference_logits_segment_tree(core: CorrectableRecurrence, x: torch.Tensor,
                                  vis: torch.Tensor, delays: np.ndarray) -> np.ndarray:
    """Exact chronological replay at every deadline T.

    Recurrence m_t^T = a_t*m_{t-1}^T + 1[t+d_t<=T]*b_t.
    Segment-tree composition of affine maps f_t(m)=a_t*m+c_t in float64.
    """
    d = np.asarray(delays, dtype=np.int64)
    T = int(x.shape[0]); H = core.hidden_dim
    with torch.no_grad():
        c_seq, _ = core.gru(x.unsqueeze(1), None)
        c_seq = c_seq.squeeze(1)  # [T,H]
        a_seq = (0.01 + 0.98 * torch.sigmoid(core.wa(c_seq)).squeeze(-1)).detach().cpu().numpy().astype(np.float64)
        b_seq = torch.tanh(core.wb(torch.cat([c_seq, vis], dim=-1))).detach().cpu().numpy().astype(np.float64)
        logits_wo_w = core.wo.weight.detach().cpu().numpy().astype(np.float64)
        logits_wo_b = core.wo.bias.detach().cpu().numpy().astype(np.float64)
        c_np = c_seq.detach().cpu().numpy().astype(np.float64)
    # segment tree over affine maps: compose left then right
    N = 1
    while N < T:
        N *= 2
    A = np.ones((2 * N,), dtype=np.float64)
    B = np.zeros((2 * N, H), dtype=np.float64)
    for t in range(T):
        A[N + t] = a_seq[t]
        B[N + t] = 0.0
    for p in range(N - 1, 0, -1):
        A[p] = A[2 * p + 1] * A[2 * p]
        B[p] = A[2 * p + 1] * B[2 * p] + B[2 * p + 1]

    def update_leaf(t: int, bvec: np.ndarray):
        p = N + t
        B[p] = bvec
        p //= 2
        while p >= 1:
            A[p] = A[2 * p + 1] * A[2 * p]
            B[p] = A[2 * p + 1] * B[2 * p] + B[2 * p + 1]
            p //= 2

    def combine(XA, XB, YA, YB):
        # apply X then Y
        return YA * XA, YA * XB + YB

    def query_prefix(Tidx: int):
        l = N; r = N + Tidx + 1
        lA, lB = 1.0, np.zeros(H, dtype=np.float64)
        rA, rB = 1.0, np.zeros(H, dtype=np.float64)
        while l < r:
            if l & 1:
                lA, lB = combine(lA, lB, A[l], B[l]); l += 1
            if r & 1:
                r -= 1
                rA, rB = combine(A[r], B[r], rA, rB)
            l //= 2; r //= 2
        fA, fB = combine(lA, lB, rA, rB)
        return fB

    # arrivals grouped by arrival deadline
    arrivals_at = {}
    for s in range(T):
        ds = int(d[s])
        if ds < 0:
            continue
        R = s + ds
        if R < T:
            arrivals_at.setdefault(R, []).append(s)
    out = np.zeros((T, NUM_CLASSES), dtype=np.float64)
    for deadline in range(T):
        # At deadline T, observation originating at T with delay 0 is active too.
        if deadline in arrivals_at:
            for s in arrivals_at[deadline]:
                update_leaf(s, b_seq[s])
        mT = query_prefix(deadline)
        cT = c_np[deadline]
        feat = np.concatenate([cT, mT])
        out[deadline] = logits_wo_w @ feat + logits_wo_b
    return out.astype(np.float64)


def reference_logits_naive(core: CorrectableRecurrence, x: torch.Tensor,
                           vis: torch.Tensor, delays: np.ndarray) -> np.ndarray:
    """Naive chronological replay from sequence start at each deadline (short T)."""
    d = np.asarray(delays, dtype=np.int64)
    T = int(x.shape[0]); H = core.hidden_dim
    with torch.no_grad():
        c_seq, _ = core.gru(x.unsqueeze(1), None); c_seq = c_seq.squeeze(1)
        a_seq = (0.01 + 0.98 * torch.sigmoid(core.wa(c_seq)).squeeze(-1)).detach().cpu().numpy().astype(np.float64)
        b_seq = torch.tanh(core.wb(torch.cat([c_seq, vis], dim=-1))).detach().cpu().numpy().astype(np.float64)
        c_np = c_seq.detach().cpu().numpy().astype(np.float64)
        w = core.wo.weight.detach().cpu().numpy().astype(np.float64)
        bias = core.wo.bias.detach().cpu().numpy().astype(np.float64)
    out = np.zeros((T, NUM_CLASSES), dtype=np.float64)
    arr = arrival_schedule(d)
    origin_arrival = {}
    for o, a in zip(arr["origins"].tolist(), arr["arrivals"].tolist()):
        origin_arrival[int(o)] = int(a)
    for Tidx in range(T):
        m = np.zeros(H, dtype=np.float64)
        for t in range(Tidx + 1):
            m = a_seq[t] * m
            if t in origin_arrival and origin_arrival[t] <= Tidx:
                m = m + b_seq[t]
        feat = np.concatenate([c_np[Tidx], m])
        out[Tidx] = w @ feat + bias
    return out


def online_logits(core: CorrectableRecurrence, x: torch.Tensor, vis: torch.Tensor,
                  delays: np.ndarray, dtype=torch.float64) -> np.ndarray:
    if dtype == torch.float64 and core.wa.weight.dtype != torch.float64:
        core2 = CorrectableRecurrence(core.hidden_dim, core.num_classes).to(dtype=torch.float64, device=x.device)
        core2.load_state_dict({k: v.to(torch.float64) for k, v in core.state_dict().items()})
        core = core2
    if dtype == torch.float32 and core.wa.weight.dtype != torch.float32:
        core2 = CorrectableRecurrence(core.hidden_dim, core.num_classes).to(dtype=torch.float32, device=x.device)
        core2.load_state_dict({k: v.to(torch.float32) for k, v in core.state_dict().items()})
        core = core2
    xx = x.to(dtype=dtype); vv = vis.to(dtype=dtype)
    with torch.no_grad():
        out = correctable_stream_forward(
            core,
            lambda a, b: xx[a:b],
            lambda origins: vv[torch.as_tensor(origins, dtype=torch.long, device=device_of(xx))],
            delays, chunk_size=int(x.shape[0]), transport=True,
            detach_across_chunks=True)
    return out["logits"].detach().cpu().numpy().astype(np.float64)


def device_of(t):
    return t.device


def randomized_case(L: int, r: int, device=torch.device("cpu")):
    seed = 9300 + int(L) + int(r)
    torch.manual_seed(seed)
    # gaussian inputs deterministic via torch generator
    g = torch.Generator(device="cpu").manual_seed(seed + 17)
    x = torch.randn((L, HIDDEN), generator=g, dtype=torch.float64)
    vis = torch.randn((L, HIDDEN), generator=g, dtype=torch.float64)
    core = make_synthetic_model(seed, dtype=torch.float64, device=device)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 71])))
    if r == 0:
        delays = rng.integers(0, 9, size=L).astype(np.int64)
    elif r == 1:
        delays = rng.integers(0, 129, size=L).astype(np.int64)
        miss = rng.random(L) < 0.10
        delays[miss] = -1
    elif r == 2:
        delays = np.empty(L, dtype=np.int64)
        cur = int(rng.integers(0, 17)); delays[0] = cur
        for t in range(1, L):
            if float(rng.random()) >= 0.8:
                cur = int(rng.integers(0, 17))
            delays[t] = cur
    else:
        raise ValueError(r)
    return core, x.to(device), vis.to(device), delays


def corruption_invariance_test(core, x, vis, delays):
    # float64 online baseline and corrupted cases
    base = online_logits(core, x, vis, delays, dtype=torch.float64)
    T = int(x.shape[0])
    d = np.asarray(delays, dtype=np.int64)
    out = {}
    # future inertial after deadline t0 cannot affect logits <=t0
    tcut = T // 2
    xc = x.clone(); xc[tcut + 1:] = xc[tcut + 1:] + 12345.0
    lc = online_logits(core, xc, vis, delays, dtype=torch.float64)
    out["future_inertial_max_abs"] = float(np.max(np.abs(base[:tcut + 1] - lc[:tcut + 1]))) if tcut >= 0 else 0.0
    # future/pending visual rows arrival > tcut cannot affect logits <= tcut
    vc = vis.clone()
    arr = arrival_schedule(d)
    arrival = {int(o): int(a) for o, a in zip(arr["origins"], arr["arrivals"])}
    mask = np.array([arrival.get(s, T + 1) > tcut for s in range(T)])
    vc_np = vc.detach().cpu().numpy(); vc_np[mask] += 7777.0; vc = torch.as_tensor(vc_np, device=vis.device)
    lc2 = online_logits(core, x, vc, delays, dtype=torch.float64)
    out["future_pending_visual_max_abs"] = float(np.max(np.abs(base[:tcut + 1] - lc2[:tcut + 1])))
    # permanently missing/unavailable visual rows corrupted never affect any deadline
    missing = d < 0
    if bool(missing.any()):
        vc2 = vis.clone(); vc2_np = vc2.detach().cpu().numpy(); vc2_np[missing] += 9999.0
        vc2 = torch.as_tensor(vc2_np, device=vis.device)
        lc3 = online_logits(core, x, vc2, delays, dtype=torch.float64)
        out["missing_visual_max_abs"] = float(np.max(np.abs(base - lc3)))
    else:
        out["missing_visual_max_abs"] = 0.0
    return out


def gradient_parity_test(seed=9400, device=torch.device("cpu")):
    L = 16
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1)
    x0 = torch.randn((L, HIDDEN), generator=g, dtype=torch.float64)
    vis0 = torch.randn((L, HIDDEN), generator=g, dtype=torch.float64)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 81])))
    delays = rng.integers(0, 5, size=L).astype(np.int64)
    miss = rng.random(L) < 0.10; delays[miss] = -1
    labels = torch.randint(0, NUM_CLASSES, (L,), generator=g, dtype=torch.long)
    core = make_synthetic_model(seed, dtype=torch.float64, device=device)

    def run_online(x, vis, core_):
        out = correctable_stream_forward(
            core_, lambda a, b: x[a:b],
            lambda origins: vis[torch.as_tensor(origins, dtype=torch.long, device=device)],
            delays, chunk_size=L, transport=True, detach_across_chunks=False)
        loss = torch.nn.functional.cross_entropy(out["logits"], labels.to(device))
        return loss

    def run_reference(x, vis, core_):
        # differentiable naive chronological replay for all deadlines
        c_out, _ = core_.gru(x.unsqueeze(1), None)
        c_seq = c_out.squeeze(1)
        a_seq = 0.01 + 0.98 * torch.sigmoid(core_.wa(c_seq)).squeeze(-1)
        b_seq = torch.tanh(core_.wb(torch.cat([c_seq, vis], dim=-1)))
        arr = arrival_schedule(delays)
        origin_arrival = {int(o): int(a) for o, a in zip(arr["origins"], arr["arrivals"])}
        m = torch.zeros((HIDDEN,), dtype=torch.float64, device=device)
        logits = []
        for T in range(L):
            # replay recurrence from start using observations available by deadline T
            mT = torch.zeros((HIDDEN,), dtype=torch.float64, device=device)
            for t in range(T + 1):
                mT = a_seq[t] * mT
                if t in origin_arrival and origin_arrival[t] <= T:
                    mT = mT + b_seq[t]
            logits.append(core_.wo(torch.cat([c_seq[T], mT], dim=-1)))
        logits = torch.stack(logits, dim=0)
        return torch.nn.functional.cross_entropy(logits, labels.to(device))

    core1 = make_synthetic_model(seed, dtype=torch.float64, device=device)
    core2 = make_synthetic_model(seed, dtype=torch.float64, device=device)
    x1 = x0.clone().to(device).requires_grad_(True); v1 = vis0.clone().to(device).requires_grad_(True)
    x2 = x0.clone().to(device).requires_grad_(True); v2 = vis0.clone().to(device).requires_grad_(True)
    l1 = run_online(x1, v1, core1); l2 = run_reference(x2, v2, core2)
    l1.backward(); l2.backward()
    grads = {"loss_abs": abs(float(l1.detach()) - float(l2.detach()))}
    max_abs = grads["loss_abs"]; max_rel = 0.0
    def cmp(name, ga, gb):
        ga = ga.detach().cpu().numpy(); gb = gb.detach().cpu().numpy()
        res = tolerance_violations(ga, gb, ATOL_F64_ASY0, RTOL_F64_ASY0)
        grads[name] = res
        return max_abs, max_rel
    mabs = grads["loss_abs"]; mrel = 0.0
    for name, pa, pb in list(zip([n for n, _ in core1.named_parameters()],
                                 [p for _, p in core1.named_parameters()],
                                 [p for _, p in core2.named_parameters()])):
        if pa.grad is None or pb.grad is None:
            if (pa.grad is None) != (pb.grad is None):
                grads[name] = {"missing_grad": True, "violations": 1}
                mabs = float("inf")
            continue
        res = tolerance_violations(pa.grad, pb.grad, ATOL_F64_ASY0, RTOL_F64_ASY0)
        grads[name] = res; mabs = max(mabs, res["max_abs"]); mrel = max(mrel, res["max_rel"])
    for name, ga, gb in (("grad_x", x1.grad, x2.grad), ("grad_visual", v1.grad, v2.grad)):
        res = tolerance_violations(ga, gb, ATOL_F64_ASY0, RTOL_F64_ASY0)
        grads[name] = res; mabs = max(mabs, res["max_abs"]); mrel = max(mrel, res["max_rel"])
    return {"max_abs": mabs, "max_rel": mrel, "details": grads}


def correction_runtime_memory_benchmark(delays_list=(1, 2, 4, 8, 16, 32, 64, 128), T=512):
    torch.set_num_threads(1)
    core = make_synthetic_model(9500, dtype=torch.float32)
    g = torch.Generator().manual_seed(9501)
    x = torch.randn((T, HIDDEN), generator=g, dtype=torch.float32)
    vis = torch.randn((T, HIDDEN), generator=g, dtype=torch.float32)
    out = []
    with torch.no_grad():
        c_out, _ = core.gru(x.unsqueeze(1), None); c_seq = c_out.squeeze(1)
        a_seq = 0.01 + 0.98 * torch.sigmoid(core.wa(c_seq)).squeeze(-1)
        P_seq = torch.cumsum(torch.log(a_seq.to(torch.float64)), dim=0)
        b_seq = torch.tanh(core.wb(torch.cat([c_seq, vis], dim=-1)))
        c_np = c_seq.numpy(); a_np = a_seq.numpy(); P_np = P_seq.numpy(); b_np = b_seq.numpy()
        wo_w = core.wo.weight.detach().numpy(); wo_b = core.wo.bias.detach().numpy()
        # c/a/b precomputation is shared causal cost outside correction-vs-replay memory recurrence timing
        for d in list(delays_list):
            delays = np.full(T, int(d), dtype=np.int64)
            sched = arrival_schedule(delays)
            # precompute arrival lists per time
            arrivals_at = [[] for _ in range(T)]
            for o, a in zip(sched["origins"].tolist(), sched["arrivals"].tolist()):
                arrivals_at[a].append((o, int(a - o)))
            # online correction memory recurrence (numpy vector H)
            def run_online():
                m = np.zeros((HIDDEN,), dtype=np.float32)
                logits = np.zeros((T, NUM_CLASSES), dtype=np.float32)
                pending = {}
                for t in range(T):
                    a_t = float(a_np[t]); P_t = float(P_np[t])
                    m = a_t * m
                    # cache c_t/P_t if future arrival
                    R_t = t + int(delays[t])
                    if R_t >= t + 1 and R_t < T:
                        pending[t] = (c_np[t].copy(), P_t)
                    for o, ds in arrivals_at[t]:
                        if o == t:
                            c_s = c_np[o]
                        else:
                            c_s, _ = pending[o]
                        # b_s already computed causal; use b_np[o]
                        fac = np.float32(math.exp(P_t - float(P_np[o])))
                        m = m + fac * b_np[o]
                    logits[t] = c_np[t] @ wo_w[:, :HIDDEN].T + m @ wo_w[:, HIDDEN:].T + wo_b
                return logits
            arr_map = {int(o): int(a) for o, a in zip(sched["origins"].tolist(), sched["arrivals"].tolist())}
            def run_replay():
                # literal chronological replay from sequence start at every deadline
                logits = np.zeros((T, NUM_CLASSES), dtype=np.float32)
                for deadline in range(T):
                    m = np.zeros((HIDDEN,), dtype=np.float32)
                    for t in range(deadline + 1):
                        m = a_np[t] * m
                        if t in arr_map and arr_map[t] <= deadline:
                            m = m + b_np[t]
                    logits[deadline] = c_np[deadline] @ wo_w[:, :HIDDEN].T + m @ wo_w[:, HIDDEN:].T + wo_b
                return logits
            # warm up and time median3; memory traced with tracemalloc
            _ = run_online(); _ = run_replay()
            t_on = []; t_rep = []; mem_on = []; mem_rep = []
            for rep in range(3):
                tracemalloc.start(); t0 = time.perf_counter(); lo = run_online(); dt = time.perf_counter() - t0
                cur, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
                t_on.append(dt); mem_on.append(peak)
                tracemalloc.start(); t0 = time.perf_counter(); lr = run_replay(); dt2 = time.perf_counter() - t0
                cur2, peak2 = tracemalloc.get_traced_memory(); tracemalloc.stop()
                t_rep.append(dt2); mem_rep.append(peak2)
            online_s = float(np.median(t_on)); replay_s = float(np.median(t_rep))
            out.append({"delay": int(d), "T": T,
                        "online_seconds_median": online_s, "replay_seconds_median": replay_s,
                        "runtime_speedup_replay_over_online": float(replay_s / max(online_s, 1e-12)),
                        "online_peak_traced_bytes_median": int(np.median(mem_on)),
                        "replay_peak_traced_bytes_median": int(np.median(mem_rep)),
                        "memory_ratio_replay_over_online": float(np.median(mem_rep) / max(np.median(mem_on), 1)),
                        "max_logit_diff_online_vs_replay": float(np.max(np.abs(lo - lr))),
                        "online_state_cache_bytes_analytic": int((d + 2) * HIDDEN * 4 + d * 8),
                        "replay_history_bytes_analytic": int(T * (HIDDEN * 4 * 2 + 8))})
    return out


class DuplicateObservationError(ValueError):
    pass


class ArrivalLedger:
    """Minimal arrival registration ledger with duplicate rejection."""
    def __init__(self):
        self.origin_to_arrival = {}
        self.delivered = set()
    def register(self, origin: int, arrival: int):
        origin = int(origin); arrival = int(arrival)
        if origin in self.origin_to_arrival:
            raise DuplicateObservationError(f"duplicate observation origin {origin}")
        if arrival < origin:
            raise ValueError("arrival before origin")
        self.origin_to_arrival[origin] = arrival
        return self
    def deliver(self, origin: int):
        origin = int(origin)
        if origin not in self.origin_to_arrival:
            raise KeyError("unregistered observation")
        if origin in self.delivered:
            raise DuplicateObservationError(f"duplicate delivery origin {origin}")
        self.delivered.add(origin)
        return self.origin_to_arrival[origin]


def simulate_arrival_order(core: CorrectableRecurrence, x: torch.Tensor, vis: torch.Tensor,
                           delays: np.ndarray, reverse_simultaneous: bool = False,
                           canonical: bool = False) -> np.ndarray:
    """Explicit recurrence simulation with chosen simultaneous arrival order."""
    d = np.asarray(delays, dtype=np.int64); T = int(x.shape[0])
    with torch.no_grad():
        c_out, _ = core.gru(x.unsqueeze(1), None); c_seq = c_out.squeeze(1)
        a_seq = (0.01 + 0.98 * torch.sigmoid(core.wa(c_seq)).squeeze(-1)).detach().cpu().numpy().astype(np.float64)
        P_seq = np.cumsum(np.log(a_seq), dtype=np.float64)
        b_seq = torch.tanh(core.wb(torch.cat([c_seq, vis], dim=-1))).detach().cpu().numpy().astype(np.float64)
        c_np = c_seq.detach().cpu().numpy().astype(np.float64)
        w = core.wo.weight.detach().cpu().numpy().astype(np.float64)
        bias = core.wo.bias.detach().cpu().numpy().astype(np.float64)
    arrivals_at = [[] for _ in range(T)]
    for s in range(T):
        if d[s] >= 0 and s + int(d[s]) < T:
            arrivals_at[s + int(d[s])].append(s)
    m = np.zeros((HIDDEN,), dtype=np.float64)
    out = np.zeros((T, NUM_CLASSES), dtype=np.float64)
    for t in range(T):
        m = a_seq[t] * m
        order = list(arrivals_at[t])
        if reverse_simultaneous:
            order = order[::-1]
        elif canonical:
            order = sorted(order)
        for s in order:
            fac = math.exp(float(P_seq[t] - P_seq[s]))
            m = m + fac * b_seq[s]
        out[t] = w @ np.concatenate([c_np[t], m]) + bias
    return out

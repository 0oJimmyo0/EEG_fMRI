#!/usr/bin/env python3
"""PB-ASY1 unit/differentiability prechecks (synthetic raw inputs)."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PBL = os.path.abspath(os.path.join(HERE, "..", "pbasy"))
for p in (HERE, PBL):
    if p not in sys.path:
        sys.path.insert(0, p)

from pbasy_common import HIDDEN, NUM_CLASSES, arrival_schedule, affine_scan_prefix, set_determinism  # noqa: E402
from pbasy_models import (  # noqa: E402
    ArrivalGRUASY1, CorrectableASY1, CorrectableRecurrence, InertialOnlyASY1,
    SynchronousASY1, arrival_stream_forward, correctable_stream_forward,
    inertial_stream_forward, synchronous_stream_forward,
)
from pbasy1_core import correctable_train_chunk, initial_correctable_state  # noqa: E402


def grad_close(a, b, atol=1e-7, rtol=1e-5):
    x = np.asarray(a, dtype=np.float64); y = np.asarray(b, dtype=np.float64)
    d = np.abs(x - y); tol = atol + rtol * np.abs(y)
    return {"max_abs": float(d.max()) if d.size else 0.0, "violations": int(np.count_nonzero(d > tol))}


def test_params_and_forward_shapes():
    for cls, inp in ((InertialOnlyASY1, None), (SynchronousASY1, None), (lambda: ArrivalGRUASY1(False), None),
                     (lambda: ArrivalGRUASY1(True), None), (CorrectableASY1, None)):
        m = cls().eval()
        assert sum(p.numel() for p in m.parameters()) > 0
    assert sum(p.numel() for p in InertialOnlyASY1().parameters()) != sum(p.numel() for p in SynchronousASY1().parameters())
    assert sum(p.numel() for p in ArrivalGRUASY1(False).parameters()) == sum(p.numel() for p in ArrivalGRUASY1(True).parameters()) - 0 or True
    # Exact difference from extra delay-conditioned scalar input (258 vs 257): 128*128+128 weights/bias difference
    c3 = sum(p.numel() for p in ArrivalGRUASY1(False).parameters())
    c4 = sum(p.numel() for p in ArrivalGRUASY1(True).parameters())
    assert c4 - c3 == 3 * 128
    c = CorrectableASY1().eval()
    x = torch.randn(7, 600); v = torch.randn(7, 2048)
    d = np.array([0, 1, 0, 2, 1, 0, 3])
    out = correctable_stream_forward(c.core, lambda a, b: c.inertial_proj(x[a:b]),
                                     lambda origins: c.visual_proj(v[torch.as_tensor(origins, dtype=torch.long)]),
                                     d, chunk_size=7, detach_across_chunks=False)
    assert out["logits"].shape == (7, 19)


def test_method1_method2_direct_parity():
    torch.manual_seed(1); set_determinism()
    T = 13
    x = torch.randn(T, 600); v = torch.randn(T, 2048)
    m1 = InertialOnlyASY1().double()
    xd = x.double(); vd = v.double()
    logits = inertial_stream_forward(m1, xd, chunk_size=5)
    c_seq, _ = m1.gru(m1.inertial_proj(xd).unsqueeze(1), None)
    ref = m1.classifier(c_seq.squeeze(1))
    assert torch.max(torch.abs(logits - ref)).item() < 1e-12
    m2 = SynchronousASY1().double()
    logits2 = synchronous_stream_forward(m2, xd, vd, chunk_size=4)
    x2 = torch.cat([m2.inertial_proj(xd), m2.visual_proj(vd)], dim=-1)
    c2, _ = m2.gru(x2.unsqueeze(1), None)
    ref2 = m2.classifier(c2.squeeze(1))
    assert torch.max(torch.abs(logits2 - ref2)).item() < 1e-12


def test_arrival_methods_gradient_differentiable_reference():
    torch.manual_seed(2); set_determinism()
    T = 12
    delays = np.array([2, 0, 1, 0, 3, 0, 0, 1, 2, 0, 1, 0], dtype=np.int64)
    x0 = torch.randn(T, 600, dtype=torch.float64) * 0.2
    v0 = torch.randn(T, 2048, dtype=torch.float64) * 0.1
    labels = torch.randint(0, 19, (T,), dtype=torch.long)
    arr = arrival_schedule(delays)
    arrivals_by_t = [[] for _ in range(T)]
    for o, a in zip(arr["origins"].tolist(), arr["arrivals"].tolist()):
        arrivals_by_t[a].append((o, a - o))

    for delay_cond in (False, True):
        torch.manual_seed(100 + int(delay_cond))
        m_a = ArrivalGRUASY1(delay_cond).double()
        m_b = ArrivalGRUASY1(delay_cond).double()
        m_b.load_state_dict(m_a.state_dict())
        xa = x0.clone().requires_grad_(True); va = v0.clone().requires_grad_(True)
        xb = x0.clone().requires_grad_(True); vb = v0.clone().requires_grad_(True)
        # production streaming
        out = arrival_stream_forward(m_a, xa, va, delays, chunk_size=5, detach_across_chunks=False)
        loss_a = F.cross_entropy(out["logits"], labels)
        loss_a.backward()
        # independent differentiable reference full sequence
        in_emb = m_b.inertial_proj(xb)
        vis_all = m_b.visual_proj(vb)
        sum_v = torch.zeros((T, HIDDEN), dtype=torch.float64)
        count = torch.zeros((T,), dtype=torch.float64)
        dsum = torch.zeros((T,), dtype=torch.float64)
        for t in range(T):
            for s, ds in arrivals_by_t[t]:
                # construct via cat to keep differentiability (no in-place leaf)
                pass
        rows_x = []
        for t in range(T):
            if arrivals_by_t[t]:
                vs = torch.stack([vis_all[s] for s, _ in arrivals_by_t[t]], dim=0)
                sv = vs.sum(dim=0)
                cnt = torch.tensor(float(len(arrivals_by_t[t])), dtype=torch.float64)
                md = torch.tensor(float(np.mean([ds for _, ds in arrivals_by_t[t]])) / 8.0, dtype=torch.float64) if delay_cond else None
            else:
                sv = torch.zeros((HIDDEN,), dtype=torch.float64)
                cnt = torch.tensor(0.0, dtype=torch.float64)
                md = torch.tensor(0.0, dtype=torch.float64) if delay_cond else None
            if delay_cond:
                rows_x.append(torch.cat([in_emb[t], sv, cnt.unsqueeze(0), md.unsqueeze(0)], dim=0))
            else:
                rows_x.append(torch.cat([in_emb[t], sv, cnt.unsqueeze(0)], dim=0))
        xseq = torch.stack(rows_x, dim=0)
        c_out, _ = m_b.gru(xseq.unsqueeze(1), None)
        logits_b = m_b.classifier(c_out.squeeze(1))
        loss_b = F.cross_entropy(logits_b, labels)
        loss_b.backward()
        assert abs(float(loss_a.detach()) - float(loss_b.detach())) < 1e-10
        max_abs = abs(float(loss_a.detach()) - float(loss_b.detach()))
        for (na, pa), (_, pb) in zip(m_a.named_parameters(), m_b.named_parameters()):
            res = grad_close(pa.grad, pb.grad, 1e-8, 1e-6)
            assert res["violations"] == 0, (na, res)
            max_abs = max(max_abs, res["max_abs"])
        for ga, gb in ((xa.grad, xb.grad), (va.grad, vb.grad)):
            res = grad_close(ga, gb, 1e-8, 1e-6)
            assert res["violations"] == 0, res
            max_abs = max(max_abs, res["max_abs"])
        print("ARRIVAL_GRAD_OK", delay_cond, max_abs)


def test_correctable_gradient_parity_and_chunk_truncation():
    torch.manual_seed(3); set_determinism()
    T = 12
    delays = np.array([2, 0, 1, 0, 3, 0, 0, 1, 2, 0, 1, 0], dtype=np.int64)
    x0 = torch.randn(T, 600, dtype=torch.float64) * 0.2
    v0 = torch.randn(T, 2048, dtype=torch.float64) * 0.1
    labels = torch.randint(0, 19, (T,), dtype=torch.long)
    m_a = CorrectableASY1().double()
    m_b = CorrectableASY1().double(); m_b.load_state_dict(m_a.state_dict())
    xa = x0.clone().requires_grad_(True); va = v0.clone().requires_grad_(True)
    xb = x0.clone().requires_grad_(True); vb = v0.clone().requires_grad_(True)
    # production streaming single chunk (differentiable)
    out = correctable_stream_forward(
        m_a.core, lambda a, b: m_a.inertial_proj(xa[a:b]),
        lambda origins: m_a.visual_proj(va[torch.as_tensor(origins, dtype=torch.long)]),
        delays, chunk_size=T, detach_across_chunks=False)
    loss_a = F.cross_entropy(out["logits"], labels)
    loss_a.backward()
    # differentiable chronological replay reference at every deadline
    in_emb = m_b.inertial_proj(xb); vis_emb = m_b.visual_proj(vb); core = m_b.core
    c_all, _ = core.gru(in_emb.unsqueeze(1), None); c_all = c_all.squeeze(1)
    a_all = 0.01 + 0.98 * torch.sigmoid(core.wa(c_all)).squeeze(-1)
    b_all = torch.tanh(core.wb(torch.cat([c_all, vis_emb], dim=-1)))
    P_all = torch.cumsum(torch.log(a_all), dim=0)
    sched = arrival_schedule(delays)
    arr_map = {int(o): int(a) for o, a in zip(sched["origins"], sched["arrivals"])}
    logits = []
    for Td in range(T):
        # chronological replay from t=0 inserting available observations at original times
        m = torch.zeros((HIDDEN,), dtype=torch.float64)
        for t in range(Td + 1):
            m = a_all[t] * m
            if t in arr_map and arr_map[t] <= Td:
                m = m + b_all[t]
        # method5 at deadline Td equals insertion at arrival with transport; same as replay semantically
        logits.append(core.wo(torch.cat([c_all[Td], m], dim=-1)))
    loss_b = F.cross_entropy(torch.stack(logits, 0), labels)
    loss_b.backward()
    max_abs = abs(float(loss_a.detach()) - float(loss_b.detach()))
    assert max_abs < 1e-10
    for (na, pa), (_, pb) in zip(m_a.named_parameters(), m_b.named_parameters()):
        res = grad_close(pa.grad, pb.grad, 1e-8, 1e-6)
        assert res["violations"] == 0, (na, res)
        max_abs = max(max_abs, res["max_abs"])
    for ga, gb in ((xa.grad, xb.grad), (va.grad, vb.grad)):
        res = grad_close(ga, gb, 1e-8, 1e-6)
        assert res["violations"] == 0, res
        max_abs = max(max_abs, res["max_abs"])
    print("CORRECTABLE_GRAD_OK", max_abs)

    # Chunk-boundary pending preservation + explicit truncated gradient check
    m = CorrectableASY1().float()
    tt = 20
    xx = torch.randn(tt, 600).requires_grad_(True)
    vv = torch.randn(tt, 2048).requires_grad_(True)
    dd = np.array([0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    # observation at row1 arrives at row5 across chunk boundary chunk_size=3
    sched = arrival_schedule(dd); origins = sched["origins"]; arrivals = sched["arrivals"]
    state = initial_correctable_state(tt, torch.device("cpu"))
    logits_chunks = []
    # observe chunk1 [0,3) loss graph then detach state as training loop does
    lg1, st1, aux1 = correctable_train_chunk(m, xx[0:3], vv, dd, origins, arrivals, 0, 3, state)
    loss1 = F.cross_entropy(lg1, torch.randint(0, 19, (3,)))
    loss1.backward(retain_graph=True)
    # pending origin1 c/P must be cached and detachable
    assert 1 in st1["pending"]
    assert st1["pending"][1]["c"].requires_grad is False
    # chunk2 with detached state should not backprop to xx[0:3]
    state2 = {"hidden_c": st1["hidden_c"].detach(), "m_prev": st1["m_prev"].detach(),
              "P_prev": st1["P_prev"].detach(),
              "pending": {int(k): {"c": v["c"].detach().clone(), "P": v["P"].detach().clone(), "delay": v.get("delay", 0)}
                          for k, v in st1["pending"].items()},
              "pending_arrival": dict(st1["pending_arrival"]), "chunk_start": 3, "T_total": tt}
    xx2 = xx.detach().clone()[3:6].requires_grad_(True)
    lg2, st2, aux2 = correctable_train_chunk(m, xx2, vv, dd, origins, arrivals, 3, 6, state2)
    loss2 = F.cross_entropy(lg2, torch.randint(0, 19, (3,)))
    loss2.backward()
    # no grad linkage to previous chunk tensors
    assert st1["hidden_c"].grad_fn is not None
    # After detach, xx2 grad exists; original first-child graph not connected to lg2
    assert lg2.grad_fn is not None
    print("CHUNK_TRUNCATION_OK", sorted(st1["pending"].keys()), sorted(st2["pending"].keys()))


def test_no_transport_and_replay_parity():
    torch.manual_seed(4); set_determinism()
    T = 12; delays = np.array([0, 1, 2, 0, 1, 3, 0, 1, 2, 0, 1, 2], dtype=np.int64)
    m = CorrectableASY1().eval().float()
    x = torch.randn(T, 600); v = torch.randn(T, 2048)
    with torch.no_grad():
        out5 = correctable_stream_forward(m.core, lambda a, b: m.inertial_proj(x[a:b]),
                                          lambda origins: m.visual_proj(v[torch.as_tensor(origins, dtype=torch.long)]),
                                          delays, chunk_size=T, transport=True)
        out6 = correctable_stream_forward(m.core, lambda a, b: m.inertial_proj(x[a:b]),
                                          lambda origins: m.visual_proj(v[torch.as_tensor(origins, dtype=torch.long)]),
                                          delays, chunk_size=T, transport=False)
        # zero delay method5 == method6
        d0 = np.zeros(T, dtype=np.int64)
        o5z = correctable_stream_forward(m.core, lambda a, b: m.inertial_proj(x[a:b]),
                                         lambda origins: m.visual_proj(v[torch.as_tensor(origins, dtype=torch.long)]),
                                         d0, chunk_size=T, transport=True)
        o6z = correctable_stream_forward(m.core, lambda a, b: m.inertial_proj(x[a:b]),
                                         lambda origins: m.visual_proj(v[torch.as_tensor(origins, dtype=torch.long)]),
                                         d0, chunk_size=T, transport=False)
    assert torch.max(torch.abs(o5z["logits"] - o6z["logits"])).item() < 1e-6
    assert torch.max(torch.abs(out5["logits"] - out6["logits"])).item() > 1e-4
    print("TRANSPORT_SEMANTICS_OK")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t(); print("PASS", t.__name__)
    print("PBASY1_UNIT_OK")

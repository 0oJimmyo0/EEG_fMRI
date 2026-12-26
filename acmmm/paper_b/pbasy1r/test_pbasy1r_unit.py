#!/usr/bin/env python3
"""PB-ASY1R synthetic unit/differentiability prechecks.

Covers R1/R2/R3 readouts and recurrence gradients, chunk truncation semantics,
readout independence/no expensive-modality feedback, bounded-suffix replay
access/parity vs online correction and literal chronological replay, transport
semantics and corruption invariance. CPU-only, synthetic raw inputs.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import math
import sys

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
    HIDDEN, NUM_CLASSES, arrival_schedule, set_determinism,
)
from pbasy_models import (  # noqa: E402
    ArrivalGRUASY1, CorrectableASY1, arrival_stream_forward,
    correctable_stream_forward,
)
from pbasy1_core import correctable_train_chunk, initial_correctable_state  # noqa: E402
from pbasy1r_bounded_replay import (  # noqa: E402
    BOUNDED_CACHE_OVERHEAD_BYTES, BoundedSuffixReplay,
    bounded_suffix_replay_trajectory, literal_replay_deadline,
    online_correctable_logits_reference,
)
from pbasy1r_models import (  # noqa: E402
    CorrectableRModule, DelayGRUR3, ReadoutR1, ReadoutR2, ReadoutR3,
    build_new_model,
)

EXPECTED_PARAMS = {"R1": 507668, "R2": 524052, "R3": 507923,
                   "R4": 476692, "R5": 524052, "R6": 491155}


def grad_close(a, b, atol=1e-8, rtol=1e-6):
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    d = np.abs(x - y)
    tol = atol + rtol * np.abs(y)
    return {"max_abs": float(d.max()) if d.size else 0.0,
            "violations": int(np.count_nonzero(d > tol))}


def tol_close(a, b, atol=1e-5, rtol=1e-4):
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    d = np.abs(x - y)
    tol = atol + rtol * np.abs(y)
    return {"max_abs": float(d.max()) if d.size else 0.0,
            "violations": int(np.count_nonzero(d > tol))}


def manual_ln(x, weight, bias, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + eps) * weight + bias


def manual_gelu(x):
    # exact (approximate='none') GELU via erf
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


def manual_linear(x, w, b):
    return x @ w.transpose(0, 1) + b


def manual_readout_r1(x, mod):
    c = x[..., :HIDDEN]; m = x[..., HIDDEN:]
    u = manual_ln(c, mod.ln_c.weight, mod.ln_c.bias)
    v = manual_ln(m, mod.ln_m.weight, mod.ln_m.bias)
    h = manual_gelu(manual_linear(torch.cat([u, v], dim=-1), mod.fc1.weight, mod.fc1.bias))
    return manual_linear(h, mod.fc2.weight, mod.fc2.bias)


def manual_readout_r2(x, mod):
    c = x[..., :HIDDEN]; m = x[..., HIDDEN:]
    u = manual_ln(c, mod.ln_c.weight, mod.ln_c.bias)
    v = manual_ln(m, mod.ln_m.weight, mod.ln_m.bias)
    h = manual_gelu(manual_linear(torch.cat([u, v, u * v], dim=-1), mod.fc1.weight, mod.fc1.bias))
    return manual_linear(h, mod.fc2.weight, mod.fc2.bias)


def manual_readout_r3(h, mod):
    z = manual_ln(h, mod.ln.weight, mod.ln.bias)
    z = manual_gelu(manual_linear(z, mod.fc1.weight, mod.fc1.bias))
    return manual_linear(z, mod.fc2.weight, mod.fc2.bias)


def test_param_counts_and_forward_shapes():
    counts = {}
    models = {}
    for arm in ("R1", "R2", "R3", "R4", "R5", "R6"):
        m = build_new_model(arm).eval()
        counts[arm] = int(sum(p.numel() for p in m.parameters()))
        assert counts[arm] == EXPECTED_PARAMS[arm], (arm, counts[arm])
        models[arm] = m
    assert sum(p.numel() for p in CorrectableASY1().parameters()) == counts["R4"]
    assert sum(p.numel() for p in CorrectableRModule(True).parameters()) == counts["R2"] == counts["R5"]
    assert sum(p.numel() for p in ArrivalGRUASY1(True).parameters()) == counts["R6"]
    # No unused output layer remains in R1/R2 state_dict.
    for arm in ("R1", "R2"):
        keys = list(models[arm].state_dict().keys())
        assert not any(k == "core.wo.weight" for k in keys)
        assert any(k.startswith("core.wo.ln_c.") for k in keys)
    torch.manual_seed(11); set_determinism()
    x = torch.randn(9, 600, dtype=torch.float64) * 0.1
    v = torch.randn(9, 2048, dtype=torch.float64) * 0.05
    d = np.array([0, 1, 2, 0, 3, 1, 0, 2, 1], dtype=np.int64)
    for arm in ("R1", "R2", "R4", "R5"):
        m = models[arm].double()
        out = correctable_stream_forward(
            m.core, lambda a, b: m.inertial_proj(x[a:b]),
            lambda origins: m.visual_proj(v[torch.as_tensor(origins, dtype=torch.long)]),
            d, chunk_size=4, detach_across_chunks=False)
        assert out["logits"].shape == (9, NUM_CLASSES)
    for arm in ("R3", "R6"):
        m = models[arm].double()
        out = arrival_stream_forward(m, x, v, d, chunk_size=4)
        assert out["logits"].shape == (9, NUM_CLASSES)
    print("PARAM_COUNTS_OK", counts)


def test_readout_gradient_parity():
    torch.manual_seed(21); set_determinism()
    max_all = 0.0
    for name, cls, man in (("R1", ReadoutR1, manual_readout_r1),
                           ("R2", ReadoutR2, manual_readout_r2)):
        mod_a = cls().double()
        mod_b = cls().double(); mod_b.load_state_dict(mod_a.state_dict())
        xa = (torch.randn(11, 2 * HIDDEN, dtype=torch.float64) * 0.3).requires_grad_(True)
        xb = xa.detach().clone().requires_grad_(True)
        target = torch.randn(11, NUM_CLASSES, dtype=torch.float64)
        loss_a = (mod_a(xa) * target).sum(); loss_a.backward()
        loss_b = (man(xb, mod_b) * target).sum(); loss_b.backward()
        assert abs(float(loss_a) - float(loss_b)) < 1e-10
        m = abs(float(loss_a) - float(loss_b))
        for (na, pa), (_, pb) in zip(mod_a.named_parameters(), mod_b.named_parameters()):
            assert na == _
            r = grad_close(pa.grad, pb.grad, 1e-9, 1e-7)
            assert r["violations"] == 0, (name, na, r)
            m = max(m, r["max_abs"])
        r = grad_close(xa.grad, xb.grad, 1e-9, 1e-7)
        assert r["violations"] == 0, (name, "input", r)
        m = max(m, r["max_abs"])
        print("READOUT_GRAD_OK", name, m)
        max_all = max(max_all, m)
    mod_a = ReadoutR3().double(); mod_b = ReadoutR3().double(); mod_b.load_state_dict(mod_a.state_dict())
    xa = (torch.randn(11, HIDDEN, dtype=torch.float64) * 0.3).requires_grad_(True)
    xb = xa.detach().clone().requires_grad_(True)
    target = torch.randn(11, NUM_CLASSES, dtype=torch.float64)
    loss_a = (mod_a(xa) * target).sum(); loss_a.backward()
    loss_b = (manual_readout_r3(xb, mod_b) * target).sum(); loss_b.backward()
    assert abs(float(loss_a) - float(loss_b)) < 1e-10
    m = abs(float(loss_a) - float(loss_b))
    for (na, pa), (_, pb) in zip(mod_a.named_parameters(), mod_b.named_parameters()):
        r = grad_close(pa.grad, pb.grad, 1e-9, 1e-7); assert r["violations"] == 0, (na, r); m = max(m, r["max_abs"])
    r = grad_close(xa.grad, xb.grad, 1e-9, 1e-7); assert r["violations"] == 0; m = max(m, r["max_abs"])
    print("READOUT_GRAD_OK R3", m)
    print("READOUT_GRADIENT_PARITY_OK", max(max_all, m))


def test_arrival_R3_gradient_and_semantics():
    torch.manual_seed(22); set_determinism()
    T = 12
    delays = np.array([2, 0, 1, 0, 3, 0, 0, 1, 2, 0, 1, 0], dtype=np.int64)
    x0 = torch.randn(T, 600, dtype=torch.float64) * 0.2
    v0 = torch.randn(T, 2048, dtype=torch.float64) * 0.1
    labels = torch.randint(0, 19, (T,), dtype=torch.long)
    sched = arrival_schedule(delays)
    arrivals_by_t = [[] for _ in range(T)]
    for o, a in zip(sched["origins"].tolist(), sched["arrivals"].tolist()):
        arrivals_by_t[a].append((o, a - o))
    m_a = DelayGRUR3().double()
    m_b = DelayGRUR3().double(); m_b.load_state_dict(m_a.state_dict())
    xa = x0.clone().requires_grad_(True); va = v0.clone().requires_grad_(True)
    xb = x0.clone().requires_grad_(True); vb = v0.clone().requires_grad_(True)
    out = arrival_stream_forward(m_a, xa, va, delays, chunk_size=5, detach_across_chunks=False)
    loss_a = F.cross_entropy(out["logits"], labels)
    loss_a.backward()
    in_emb = m_b.inertial_proj(xb)
    vis_all = m_b.visual_proj(vb)
    rows = []
    for t in range(T):
        if arrivals_by_t[t]:
            vs = torch.stack([vis_all[s] for s, _ in arrivals_by_t[t]], dim=0)
            sv = vs.sum(dim=0)
            cnt = torch.tensor(float(len(arrivals_by_t[t])), dtype=torch.float64)
            md = torch.tensor(float(np.mean([ds for _, ds in arrivals_by_t[t]])) / 8.0, dtype=torch.float64)
        else:
            sv = torch.zeros((HIDDEN,), dtype=torch.float64)
            cnt = torch.tensor(0.0, dtype=torch.float64)
            md = torch.tensor(0.0, dtype=torch.float64)
        rows.append(torch.cat([in_emb[t], sv, cnt.unsqueeze(0), md.unsqueeze(0)], dim=0))
    xseq = torch.stack(rows, dim=0)
    c_out, _ = m_b.gru(xseq.unsqueeze(1), None)
    logits_b = manual_readout_r3(c_out.squeeze(1), m_b.classifier)
    loss_b = F.cross_entropy(logits_b, labels)
    loss_b.backward()
    assert abs(float(loss_a.detach()) - float(loss_b.detach())) < 1e-10
    max_abs = abs(float(loss_a.detach()) - float(loss_b.detach()))
    for (na, pa), (_, pb) in zip(m_a.named_parameters(), m_b.named_parameters()):
        r = grad_close(pa.grad, pb.grad, 1e-8, 1e-6); assert r["violations"] == 0, (na, r); max_abs = max(max_abs, r["max_abs"])
    for ga, gb in ((xa.grad, xb.grad), (va.grad, vb.grad)):
        r = grad_close(ga, gb, 1e-8, 1e-6); assert r["violations"] == 0, r; max_abs = max(max_abs, r["max_abs"])
    print("ARRIVAL_GRAD_OK True", max_abs)
    # Semantics: no arrivals at t -> zero visual sum, count, mean delay; explicit check via single-row reference
    m = DelayGRUR3().eval()
    with torch.no_grad():
        # all rows delay 0 -> one arrival each with delay0; capture hidden input by comparing classifier logits to manual
        d0 = np.zeros(T, dtype=np.int64)
        out0 = arrival_stream_forward(m, x0.float(), v0.float(), d0, chunk_size=T)
        in0 = m.inertial_proj(x0.float())
        vemb = m.visual_proj(v0.float())
        xs = torch.cat([in0, vemb, torch.ones((T, 1)), torch.zeros((T, 1))], dim=-1)
        c, _ = m.gru(xs.unsqueeze(1), None)
        ref = m.classifier(c.squeeze(1))
        assert torch.max(torch.abs(out0["logits"] - ref)).item() < 1e-5
    print("R3_TIMESTAMP_SEMANTICS_OK")


def test_correctable_R1_R2_gradient_parity():
    torch.manual_seed(23); set_determinism()
    T = 12
    delays = np.array([2, 0, 1, 0, 3, 0, 0, 1, 2, 0, 1, 0], dtype=np.int64)
    x0 = torch.randn(T, 600, dtype=torch.float64) * 0.2
    v0 = torch.randn(T, 2048, dtype=torch.float64) * 0.1
    labels = torch.randint(0, 19, (T,), dtype=torch.long)
    sched = arrival_schedule(delays)
    arr_map = {int(o): int(a) for o, a in zip(sched["origins"], sched["arrivals"])}
    max_all = 0.0
    for arm, inter, man in (("R1", False, manual_readout_r1), ("R2", True, manual_readout_r2)):
        torch.manual_seed(200 + int(inter))
        m_a = CorrectableRModule(inter).double()
        m_b = CorrectableRModule(inter).double(); m_b.load_state_dict(m_a.state_dict())
        xa = x0.clone().requires_grad_(True); va = v0.clone().requires_grad_(True)
        xb = x0.clone().requires_grad_(True); vb = v0.clone().requires_grad_(True)
        out = correctable_stream_forward(
            m_a.core, lambda a, b: m_a.inertial_proj(xa[a:b]),
            lambda origins: m_a.visual_proj(va[torch.as_tensor(origins, dtype=torch.long)]),
            delays, chunk_size=T, detach_across_chunks=False)
        loss_a = F.cross_entropy(out["logits"], labels)
        loss_a.backward()
        in_emb = m_b.inertial_proj(xb); vis_emb = m_b.visual_proj(vb); core = m_b.core
        c_all, _ = core.gru(in_emb.unsqueeze(1), None); c_all = c_all.squeeze(1)
        a_all = 0.01 + 0.98 * torch.sigmoid(core.wa(c_all)).squeeze(-1)
        b_all = torch.tanh(core.wb(torch.cat([c_all, vis_emb], dim=-1)))
        logits = []
        for Td in range(T):
            m = torch.zeros((HIDDEN,), dtype=torch.float64)
            for t in range(Td + 1):
                m = a_all[t] * m
                if t in arr_map and arr_map[t] <= Td:
                    m = m + b_all[t]
            logits.append(man(torch.cat([c_all[Td], m], dim=-1), core.wo))
        logits_b = torch.stack(logits, 0)
        loss_b = F.cross_entropy(logits_b, labels)
        loss_b.backward()
        assert abs(float(loss_a.detach()) - float(loss_b.detach())) < 1e-10
        max_abs = abs(float(loss_a.detach()) - float(loss_b.detach()))
        for (na, pa), (_, pb) in zip(m_a.named_parameters(), m_b.named_parameters()):
            r = grad_close(pa.grad, pb.grad, 1e-8, 1e-6)
            assert r["violations"] == 0, (arm, na, r)
            max_abs = max(max_abs, r["max_abs"])
        for ga, gb in ((xa.grad, xb.grad), (va.grad, vb.grad)):
            r = grad_close(ga, gb, 1e-8, 1e-6)
            assert r["violations"] == 0, (arm, r)
            max_abs = max(max_abs, r["max_abs"])
        print("CORRECTABLE_GRAD_OK", arm, max_abs)
        max_all = max(max_all, max_abs)
    print("CORRECTABLE_GRADIENT_PARITY_OK", max_all)


def test_chunk_boundary_truncation():
    torch.manual_seed(31); set_determinism()
    m = CorrectableRModule(True).float()
    T = 20
    xx = torch.randn(T, 600).requires_grad_(True)
    vv = torch.randn(T, 2048).requires_grad_(True)
    dd = np.zeros(T, dtype=np.int64); dd[1] = 4; dd[7] = 3
    sched = arrival_schedule(dd); origins = sched["origins"]; arrivals = sched["arrivals"]
    state = initial_correctable_state(T, torch.device("cpu"))
    lg1, st1, aux1 = correctable_train_chunk(m, xx[0:3], vv, dd, origins, arrivals, 0, 3, state)
    loss1 = F.cross_entropy(lg1, torch.randint(0, 19, (3,)))
    loss1.backward(retain_graph=True)
    assert 1 in st1["pending"] and st1["pending"][1]["c"].requires_grad is False
    assert st1["pending"][1]["P"].requires_grad is False
    state2 = {"hidden_c": st1["hidden_c"].detach(), "m_prev": st1["m_prev"].detach(),
              "P_prev": st1["P_prev"].detach(),
              "pending": {int(k): {"c": v["c"].detach().clone(), "P": v["P"].detach().clone(),
                                   "delay": v.get("delay", 0)} for k, v in st1["pending"].items()},
              "pending_arrival": dict(st1["pending_arrival"]), "chunk_start": 3, "T_total": T}
    xx2 = xx.detach().clone()[3:6].requires_grad_(True)
    lg2, st2, _ = correctable_train_chunk(m, xx2, vv, dd, origins, arrivals, 3, 6, state2)
    loss2 = F.cross_entropy(lg2, torch.randint(0, 19, (3,)))
    loss2.backward()
    # arrival of origin 1 happened at row 5 within chunk [3,6): pending deleted
    assert 1 not in st2["pending"] and 7 not in st2["pending"]
    assert st1["hidden_c"].grad_fn is not None and lg2.grad_fn is not None
    # chunk2 gradient to inertial inputs only touches xx2 rows, not prior chunk inputs
    assert xx.grad is not None and xx2.grad is not None
    # continue: origin 7 (delay 3) must be cached across chunk [6,9) and deleted at arrival row 10
    state3 = {"hidden_c": st2["hidden_c"].detach(), "m_prev": st2["m_prev"].detach(),
              "P_prev": st2["P_prev"].detach(),
              "pending": {int(k): {"c": v["c"].detach().clone(), "P": v["P"].detach().clone(),
                                   "delay": v.get("delay", 0)} for k, v in st2["pending"].items()},
              "pending_arrival": dict(st2["pending_arrival"]), "chunk_start": 6, "T_total": T}
    xx3 = xx.detach().clone()[6:9].requires_grad_(True)
    lg3, st3, _ = correctable_train_chunk(m, xx3, vv, dd, origins, arrivals, 6, 9, state3)
    assert 7 in st3["pending"] and st3["pending"][7]["c"].requires_grad is False
    state4 = {"hidden_c": st3["hidden_c"].detach(), "m_prev": st3["m_prev"].detach(),
              "P_prev": st3["P_prev"].detach(),
              "pending": {int(k): {"c": v["c"].detach().clone(), "P": v["P"].detach().clone(),
                                   "delay": v.get("delay", 0)} for k, v in st3["pending"].items()},
              "pending_arrival": dict(st3["pending_arrival"]), "chunk_start": 9, "T_total": T}
    xx4 = xx.detach().clone()[9:12].requires_grad_(True)
    lg4, st4, _ = correctable_train_chunk(m, xx4, vv, dd, origins, arrivals, 9, 12, state4)
    assert 7 not in st4["pending"]
    print("CHUNK_TRUNCATION_OK", sorted(st1["pending"].keys()), sorted(st3["pending"].keys()))


def test_readout_independence_and_no_feedback():
    torch.manual_seed(41); set_determinism()
    T = 24
    x = torch.randn(T, 600) * 0.2
    v = torch.randn(T, 2048) * 0.1
    d = np.array([1, 2, 0, 3, 0, 1, 0, 0, 2, 1, 0, 3, 0, 0, 1, 2, 0, 0, 1, 0, 2, 0, 0, 1], dtype=np.int64)
    m = CorrectableRModule(True).eval()
    sched = arrival_schedule(d)
    with torch.no_grad():
        st = initial_correctable_state(T, torch.device("cpu"))
        lg1, st1, aux1 = correctable_train_chunk(
            m, x, v, d, sched["origins"], sched["arrivals"], 0, T, st)
        c1 = aux1["c_seq"].clone(); P1 = aux1["P_seq"].clone(); m1 = aux1["m_seq"].clone()
        # perturb readout parameters only
        for p in m.core.wo.parameters():
            p.add_(torch.randn_like(p) * 0.5)
        st = initial_correctable_state(T, torch.device("cpu"))
        lg2, st2, aux2 = correctable_train_chunk(
            m, x, v, d, sched["origins"], sched["arrivals"], 0, T, st)
        diff_rec = max(float((aux2["c_seq"] - c1).abs().max()),
                       float((aux2["P_seq"] - P1).abs().max()),
                       float((aux2["m_seq"] - m1).abs().max()))
        assert diff_rec == 0.0, diff_rec
        diff_log = float((lg2 - lg1).abs().max())
        assert diff_log > 1e-4
        # no expensive-modality feedback: perturb visual input -> c/auth/P unchanged; m/logits change
        lg3, _, aux3 = correctable_train_chunk(
            m, x, v + 3.0, d, sched["origins"], sched["arrivals"], 0, T, initial_correctable_state(T, torch.device("cpu")))
        diff_visual_rec = max(float((aux3["c_seq"] - aux2["c_seq"]).abs().max()),
                              float((aux3["P_seq"] - aux2["P_seq"]).abs().max()),
                              float((aux3["a_seq"] - aux2["a_seq"]).abs().max()))
        assert diff_visual_rec == 0.0, diff_visual_rec
        diff_m = float((aux3["m_seq"] - aux2["m_seq"]).abs().max())
        assert diff_m > 1e-4
    print("READOUT_INDEPENDENCE_OK", diff_rec, diff_log, diff_visual_rec, diff_m)


def test_bounded_suffix_replay_parity_access():
    torch.manual_seed(51); set_determinism()
    T = 32
    x = torch.randn(T, 600) * 0.2
    v = torch.randn(T, 2048) * 0.1
    regimes = {
        "fixed0": np.zeros(T, dtype=np.int64),
        "fixed1": np.ones(T, dtype=np.int64),
        "fixed4": np.full(T, 4, dtype=np.int64),
        "fixed8": np.full(T, 8, dtype=np.int64),
        "iid": np.random.Generator(np.random.PCG64(7)).integers(0, 9, size=T).astype(np.int64),
        "corr": np.array([min(t // 3, 8) for t in range(T)], dtype=np.int64),
        "burst": np.array([8 if t % 9 == 0 else (t % 4) for t in range(T)], dtype=np.int64),
        "missing": np.array([(-1 if t % 7 == 0 else (t % 5)) for t in range(T)], dtype=np.int64),
    }
    max_abs = 0.0
    literal_max = 0.0
    for arm in ("R4", "R5"):  # M5 architecture and R2 architecture
        torch.manual_seed(510 + int(arm == "R5"))
        m = CorrectableRModule(arm == "R5").eval()
        for name, d in regimes.items():
            ref = online_correctable_logits_reference(m, x, v, d)
            allowed = [set() for _ in range(T)]
            for s in range(T):
                ds = int(d[s])
                if ds >= 0 and s + ds < T:
                    allowed[s + ds].add(s)
            seen = []
            def tracker(origins, t, allowed=allowed, seen=seen):
                if set(origins) != allowed[t]:
                    raise RuntimeError(f"visual access mismatch t={t}: {origins} vs {allowed[t]}")
                seen.append((t, list(origins)))
            out = bounded_suffix_replay_trajectory(m, x, v, d, access_tracker=tracker)
            r = tol_close(out["logits"], ref, 1e-5, 1e-4)
            assert r["violations"] == 0, (arm, name, r)
            max_abs = max(max_abs, r["max_abs"])
            led = out["ledger"]
            assert led["visual_rows_read"] == led["n_arrivals"]
            assert led["max_pending_observed"] <= 8
            assert out["cache_overhead_bytes_analytic"] == BOUNDED_CACHE_OVERHEAD_BYTES
            # literal chronological replay at every deadline for short T
            lits = torch.stack([literal_replay_deadline(m, x, v, d, Td, chunk_size=11) for Td in range(T)], 0)
            r2 = tol_close(lits, ref, 1e-5, 1e-4)
            assert r2["violations"] == 0, (arm, name, "literal", r2)
            literal_max = max(literal_max, r2["max_abs"])
            # sequence reset new engine
            eng = BoundedSuffixReplay(m, x.device); eng.reset()
            assert eng.rows_seen == 0 and len(eng.pending) == 0
    print("BOUNDED_REPLAY_PARITY_OK", max_abs, "LITERAL_REPLAY_PARITY_OK", literal_max)
    print("BOUNDED_ACCESS_OK", "visual rows read only at delivery deadlines and exact schedule")


def test_transport_semantics():
    torch.manual_seed(52); set_determinism()
    T = 16
    x = torch.randn(T, 600) * 0.2; v = torch.randn(T, 2048) * 0.1
    d = np.array([0, 1, 2, 0, 1, 3, 0, 1, 2, 0, 1, 2, 0, 1, 0, 2], dtype=np.int64)
    m = CorrectableRModule(True).eval()
    with torch.no_grad():
        o5 = correctable_stream_forward(m.core, lambda a, b: m.inertial_proj(x[a:b]),
                                        lambda origins: m.visual_proj(v[torch.as_tensor(origins, dtype=torch.long)]),
                                        d, chunk_size=T, transport=True)
        o6 = correctable_stream_forward(m.core, lambda a, b: m.inertial_proj(x[a:b]),
                                        lambda origins: m.visual_proj(v[torch.as_tensor(origins, dtype=torch.long)]),
                                        d, chunk_size=T, transport=False)
        dz = np.zeros(T, dtype=np.int64)
        z5 = correctable_stream_forward(m.core, lambda a, b: m.inertial_proj(x[a:b]),
                                        lambda origins: m.visual_proj(v[torch.as_tensor(origins, dtype=torch.long)]),
                                        dz, chunk_size=T, transport=True)
        z6 = correctable_stream_forward(m.core, lambda a, b: m.inertial_proj(x[a:b]),
                                        lambda origins: m.visual_proj(v[torch.as_tensor(origins, dtype=torch.long)]),
                                        dz, chunk_size=T, transport=False)
    assert torch.max(torch.abs(z5["logits"] - z6["logits"])).item() < 1e-6
    assert torch.max(torch.abs(o5["logits"] - o6["logits"])).item() > 1e-4
    print("TRANSPORT_SEMANTICS_OK")


def test_corruption_invariance():
    torch.manual_seed(61); set_determinism()
    T = 28; tcut = T // 2
    x = torch.randn(T, 600) * 0.2; v = torch.randn(T, 2048) * 0.1
    d = np.array([1, 2, 0, 3, 0, 1, 0, 4, 2, 1, 0, 3, 0, 0, 1, 2, 0, 0, 1, 0, 2, 0, 0, 1, 0, 2, 0, 1], dtype=np.int64)
    d[3] = -1  # missing visual
    sched = arrival_schedule(d)
    arr_map = {int(o): int(a) for o, a in zip(sched["origins"], sched["arrivals"])}
    corrupt_max = 0.0
    for arm in ("R2", "R3"):
        m = build_new_model(arm).eval()
        def infer(arm, xx, vv):
            with torch.no_grad():
                if arm == "R2":
                    return correctable_stream_forward(
                        m.core, lambda a, b: m.inertial_proj(xx[a:b]),
                        lambda origins: m.visual_proj(vv[torch.as_tensor(origins, dtype=torch.long)]),
                        d, chunk_size=7, detach_across_chunks=False)["logits"]
                return arrival_stream_forward(m, xx, vv, d, chunk_size=7)["logits"]
        base = infer(arm, x, v)
        # future inertial perturbation
        xc = x.clone(); xc[tcut + 1:] += 1e4
        lx = infer(arm, xc, v)
        d1 = float((lx[:tcut + 1] - base[:tcut + 1]).abs().max())
        # pending visual perturbation (arrival > tcut) and missing visual perturbation
        vc = v.clone()
        pending_idx = [s for s in range(T) if arr_map.get(s, T + 1) > tcut]
        vc[pending_idx] += 7777.0
        lv = infer(arm, x, vc)
        d2 = float((lv[:tcut + 1] - base[:tcut + 1]).abs().max())
        vmiss = v.clone(); vmiss[3] += 8888.0
        lm = infer(arm, x, vmiss)
        d3 = float((lm - base).abs().max())
        corrupt_max = max(corrupt_max, d1, d2, d3)
        assert d1 <= 1e-5 and d2 <= 1e-5 and d3 <= 1e-5, (arm, d1, d2, d3)
    # bounded replay same invariance on R2
    m = build_new_model("R2").eval()
    with torch.no_grad():
        b0 = bounded_suffix_replay_trajectory(m, x, v, d)["logits"]
        xc = x.clone(); xc[tcut + 1:] += 1e4
        b1 = bounded_suffix_replay_trajectory(m, xc, v, d)["logits"]
        vc = v.clone(); pending_idx = [s for s in range(T) if arr_map.get(s, T + 1) > tcut]
        vc[pending_idx] += 7777.0
        b2 = bounded_suffix_replay_trajectory(m, x, vc, d)["logits"]
        d1 = float((b1[:tcut + 1] - b0[:tcut + 1]).abs().max())
        d2 = float((b2[:tcut + 1] - b0[:tcut + 1]).abs().max())
        assert d1 <= 1e-5 and d2 <= 1e-5, (d1, d2)
        corrupt_max = max(corrupt_max, d1, d2)
    print("CORRUPTION_INVARIANCE_OK", corrupt_max)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print("PBASY1R_UNIT_OK")

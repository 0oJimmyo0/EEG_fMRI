#!/usr/bin/env python3
"""PB-ASY1R independent verification without production model/recurrence/metric imports.

Checks checkpoint recipes/hashes, historical M2-M5 parity and metric
reconstruction, new eval sha/metrics/ledgers, 1040 representative full
trajectories, bounded-suffix replay parity vs online and literal replay for
M5/R2 every rotation/seed/regime, synthetic gradients (R1/R2/R3, recurrence,
transport, bounded suffix), timestamp semantics/readout independence/corruption
invariance, benchmark quantization/throughput/memory/cache/replayed-rows/
correction-cost recomputation, public aggregates/bootstrap/CIs/counts and CSV
privacy/consistency. Preserves failed evidence; never relaxes tolerances.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import indep_core_pbasy1r as ic  # noqa: E402

ARMS = ic.ARMS
BENCH_ARMS = ["M4", "R3", "M5", "R2", "bounded_M5", "bounded_R2"]
PERF_METRICS = ["macro_f1_19", "ce", "accuracy", "transition_f1",
                "transition_accuracy", "transition_ce", "foreground_macro_f1_18"]
BENCH_MAP = {
    "latency_mean_ms": "mean_ms", "latency_p50_ms": "p50_ms",
    "latency_p95_ms": "p95_ms", "latency_p99_ms": "p99_ms",
    "throughput_updates_per_sec": "throughput_updates_per_sec",
    "peak_cuda_allocated_bytes": "peak_cuda_allocated_bytes",
    "parameter_bytes": "parameter_bytes",
    "cache_overhead_bytes_analytic": "cache_overhead_bytes_analytic",
    "cache_overhead_bytes_measured": "cache_overhead_bytes_measured",
    "host_feature_bytes_per_update": "host_feature_bytes_per_update",
    "correction_cost_mean_ms": "correction_cost_mean_ms",
    "correction_cost_p50_ms": "correction_cost_p50_ms",
    "replayed_rows_mean": "replayed_rows_timed_mean",
    "replayed_rows_max": "replayed_rows_timed_max",
    "bounded_vs_online_latency_ratio": "bounded_vs_online_latency_ratio",
}
METRICS_ORDER = PERF_METRICS + list(BENCH_MAP.keys())
BENCH_RUN_FIELDS = [
    "mean_ms", "p50_ms", "p95_ms", "p99_ms", "throughput_updates_per_sec",
    "peak_cuda_allocated_bytes", "parameter_bytes",
    "cache_overhead_bytes_analytic", "cache_overhead_bytes_measured",
    "host_feature_bytes_per_update", "host_feature_bytes_read",
    "visual_rows_read_timed", "arrival_event_count_timed",
    "correction_cost_mean_ms", "correction_cost_p50_ms",
    "correction_cost_paired_mean_ms", "correction_cost_paired_p50_ms",
    "noarrival_mean_ms", "noarrival_p50_ms", "noarrival_p95_ms", "noarrival_p99_ms",
    "bounded_vs_online_latency_ratio", "bounded_vs_online_throughput_ratio",
    "replayed_rows_timed_total", "replayed_rows_timed_mean",
    "replayed_rows_timed_min", "replayed_rows_timed_max",
    "stream_vs_vectorized_first256_max_abs",
    "stream_vs_vectorized_first256_violations",
    "bounded_vs_online_stream_first256_max_abs",
    "bounded_vs_online_stream_first256_violations",
    "max_pending_cache_entries_observed",
]
REQUESTED_MAP = {
    "R2-M4": ("R2", "M4"), "R2-R3": ("R2", "R3"), "R2-M5": ("R2", "M5"),
    "R2-R1": ("R2", "R1"), "R1-M5": ("R1", "M5"), "R5-R6": ("R5", "R6"),
    "R4-R6": ("R4", "R6"), "M5-R4": ("M5", "R4"), "R2-R5": ("R2", "R5"),
    "M4-R6": ("M4", "R6"),
}
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=ic.pnum)


def tol_close(a, b, atol=1e-5, rtol=1e-4):
    x = np.asarray(a, dtype=np.float64); y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        return {"shape_match": False, "max_abs": float("inf"), "violations": int(x.size + y.size)}
    d = np.abs(x - y); tol = atol + rtol * np.abs(y)
    return {"shape_match": True, "max_abs": float(d.max()) if d.size else 0.0,
            "violations": int(np.count_nonzero(d > tol))}


def plain_close(got, exp, atol=1e-10):
    if exp is None:
        return got is None
    if isinstance(exp, bool):
        return bool(got) == exp
    if isinstance(exp, int):
        try:
            return int(got) == exp
        except Exception:
            return False
    if isinstance(exp, float):
        if got is None:
            return False
        return abs(float(got) - exp) <= atol + 1e-12 * abs(exp)
    if isinstance(exp, str):
        return str(got) == exp
    return got == exp


class Diary:
    def __init__(self):
        self.checks = []; self.failures = []; self.max_errors = {}

    def recmax(self, k, v):
        self.max_errors[k] = max(self.max_errors.get(k, 0.0), float(v))

    def check(self, name, ok, detail=""):
        self.checks.append({"name": name, "passed": bool(ok), "detail": str(detail)})
        if not ok:
            self.failures.append(f"{name}: {detail}")
        return bool(ok)


def compare_numbers(diary, got, exp, path, atol=1e-10, bad=None):
    """Recursively compare numeric/string/bool structures; counts exact."""
    if exp is None:
        if got is not None:
            if bad is not None and len(bad) < 8: bad.append((path, got, exp))
            return False
        return True
    if isinstance(exp, bool):
        ok = bool(got) == exp
    elif isinstance(exp, int):
        try: ok = int(got) == exp
        except Exception: ok = False
    elif isinstance(exp, float):
        ok = got is not None and abs(float(got) - exp) <= atol + 1e-12 * abs(exp)
    elif isinstance(exp, str):
        ok = str(got) == exp
    elif isinstance(exp, list):
        if not isinstance(got, list) or len(got) != len(exp):
            ok = False
        else:
            ok = True
            for i, (g, e) in enumerate(zip(got, exp)):
                if not compare_numbers(diary, g, e, f"{path}[{i}]", atol, bad):
                    ok = False
    elif isinstance(exp, dict):
        if not isinstance(got, dict) or set(got.keys()) != set(exp.keys()):
            if bad is not None and len(bad) < 8: bad.append((path + ".keys", sorted(got.keys()) if isinstance(got, dict) else None, sorted(exp.keys())))
            return False
        ok = True
        for k in exp:
            if not compare_numbers(diary, got[k], exp[k], f"{path}.{k}", atol, bad):
                ok = False
    else:
        ok = got == exp
    if not ok and bad is not None and len(bad) < 8:
        bad.append((path, got, exp))
    if isinstance(exp, (int, float)) and not isinstance(exp, bool) and got is not None:
        try:
            diary.recmax("public_or_artifact_numeric", abs(float(got) - float(exp)))
        except Exception:
            pass
    return ok


# ---------------- Synthetic gradient/independence helpers ----------------
def grad_close(a, b, atol=1e-8, rtol=1e-6):
    x = np.asarray(a, dtype=np.float64); y = np.asarray(b, dtype=np.float64)
    d = np.abs(x - y); tol = atol + rtol * np.abs(y)
    return {"max_abs": float(d.max()) if d.size else 0.0,
            "violations": int(np.count_nonzero(d > tol))}


def manual_ln(x, w, b, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True); var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + eps) * w + b


def manual_gelu(x):
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


def manual_linear(x, w, b):
    return x @ w.transpose(0, 1) + b


def manual_readout_r1(x, mod):
    c = x[..., :128]; m = x[..., 128:]
    u = manual_ln(c, mod.ln_c.weight, mod.ln_c.bias); v = manual_ln(m, mod.ln_m.weight, mod.ln_m.bias)
    return manual_linear(manual_gelu(manual_linear(torch.cat([u, v], -1), mod.fc1.weight, mod.fc1.bias)), mod.fc2.weight, mod.fc2.bias)


def manual_readout_r2(x, mod):
    c = x[..., :128]; m = x[..., 128:]
    u = manual_ln(c, mod.ln_c.weight, mod.ln_c.bias); v = manual_ln(m, mod.ln_m.weight, mod.ln_m.bias)
    return manual_linear(manual_gelu(manual_linear(torch.cat([u, v, u * v], -1), mod.fc1.weight, mod.fc1.bias)), mod.fc2.weight, mod.fc2.bias)


def manual_readout_r3(h, mod):
    z = manual_ln(h, mod.ln.weight, mod.ln.bias)
    z = manual_gelu(manual_linear(z, mod.fc1.weight, mod.fc1.bias))
    return manual_linear(z, mod.fc2.weight, mod.fc2.bias)


def own_diff_causal_and_b(model, inertial, visual):
    x = model.inertial_proj(inertial)
    c, _ = model.core.gru(x.unsqueeze(1), None); c = c.squeeze(1)
    a = 0.01 + 0.98 * torch.sigmoid(model.core.wa(c)).squeeze(-1)
    P = torch.cumsum(torch.log(a), dim=0)
    b = torch.tanh(model.core.wb(torch.cat([c, model.visual_proj(visual)], dim=-1)))
    return c, a, P, b


def own_correctable_graph(model, inertial, visual, delays, transport=True):
    T = int(inertial.shape[0]); sched = ic.own_schedule(delays)
    arr_o = sched["origins"]; arr_t = sched["arrivals"]
    state = {"h": torch.zeros((1, 1, 128), dtype=inertial.dtype, device=inertial.device),
             "m": torch.zeros((128,), dtype=inertial.dtype, device=inertial.device),
             "P_prev": torch.tensor(0.0, dtype=torch.float64, device=inertial.device),
             "pending": {}, "pending_arrival": {}, "start": 0}
    xemb = model.inertial_proj(inertial)
    def vis_get(origins_np):
        idx = torch.as_tensor(np.asarray(origins_np, dtype=np.int64), dtype=torch.long)
        return model.visual_proj(visual.index_select(0, idx))
    lg, ns, aux = ic.own_correctable_chunk(model.core, xemb, vis_get, arr_o, arr_t, state, transport=transport)
    return lg


def own_arrival_graph(model, inertial, visual):
    T = int(inertial.shape[0]); xemb = model.inertial_proj(inertial)
    outs = []
    for t in range(T):
        x = torch.cat([xemb[t:t + 1], torch.zeros((1, 128), dtype=xemb.dtype)], dim=-1)
        outs.append(x)  # placeholder replaced below
    raise RuntimeError("unused")


def diff_bounded_suffix(model, inertial, visual, delays):
    T = int(inertial.shape[0]); core = model.core
    x = model.inertial_proj(inertial)
    cc, _ = core.gru(x.unsqueeze(1), None); cc = cc.squeeze(1)
    aa = 0.01 + 0.98 * torch.sigmoid(core.wa(cc)).squeeze(-1)
    arr_by = [[] for _ in range(T)]
    d = np.asarray(delays, dtype=np.int64)
    for s in range(T):
        at = s + int(d[s])
        if 0 <= at < T:
            arr_by[at].append(s)
    states = [None] * (T + 1)
    states[0] = torch.zeros((128,), dtype=cc.dtype, device=cc.device)
    b_cache = {}
    outs = []
    for t in range(T):
        arr_s = sorted(arr_by[t])
        for s in arr_s:
            b_cache[s] = torch.tanh(core.wb(torch.cat([cc[s], model.visual_proj(visual[s:s + 1])[0]], dim=-1)))
        if arr_s:
            s_min = arr_s[0]
            m = states[s_min]
            for u in range(s_min, t + 1):
                m = aa[u] * m
                if u in b_cache:
                    m = m + b_cache[u]
                if u < t:
                    states[u + 1] = m
            states[t + 1] = m
        else:
            m = aa[t] * states[t]
            states[t + 1] = m
        if model.core.wo.__class__.__name__ == "OwnReadoutR2":
            lg = manual_readout_r2(torch.cat([cc[t], m], -1), core.wo)
        elif model.core.wo.__class__.__name__ == "OwnReadoutR1":
            lg = manual_readout_r1(torch.cat([cc[t], m], -1), core.wo)
        else:
            lg = manual_linear(torch.cat([cc[t], m], -1), core.wo.weight, core.wo.bias)
        outs.append(lg)
    return torch.stack(outs, 0)


def run_gradient_checks(diary):
    torch.set_num_threads(4)
    ok = True; max_all = 0.0
    T = 12
    delays = np.array([2, 0, 1, 0, 3, 0, 0, 1, 2, 0, 1, 0], dtype=np.int64)
    sched = ic.own_schedule(delays)
    arr_map = {int(o): int(a) for o, a in zip(sched["origins"], sched["arrivals"])}
    labels = torch.randint(0, 19, (T,), dtype=torch.long)
    torch.manual_seed(901)
    x0 = torch.randn(T, 600, dtype=torch.float64) * 0.2
    v0 = torch.randn(T, 2048, dtype=torch.float64) * 0.1
    # readout gradient parity R1/R2/R3
    for rname, mod_cls, man in (("R1", ic.OwnReadoutR1, manual_readout_r1),
                                ("R2", ic.OwnReadoutR2, manual_readout_r2)):
        ma = mod_cls().double(); mb = mod_cls().double(); mb.load_state_dict(ma.state_dict())
        xin = (torch.randn(9, 256, dtype=torch.float64) * 0.3).requires_grad_(True)
        xin2 = xin.detach().clone().requires_grad_(True)
        tgt = torch.randn(9, 19, dtype=torch.float64)
        la = (ma(xin) * tgt).sum(); la.backward()
        lb = (man(xin2, mb) * tgt).sum(); lb.backward()
        e = abs(float(la.detach()) - float(lb.detach()))
        for (na, pa), (_, pb) in zip(ma.named_parameters(), mb.named_parameters()):
            r = grad_close(pa.grad, pb.grad); ok = ok and r["violations"] == 0; e = max(e, r["max_abs"])
        r = grad_close(xin.grad, xin2.grad); ok = ok and r["violations"] == 0; e = max(e, r["max_abs"])
        diary.max_errors[f"grad_readout_{rname}"] = e; max_all = max(max_all, e)
    ma = ic.OwnReadoutR3().double(); mb = ic.OwnReadoutR3().double(); mb.load_state_dict(ma.state_dict())
    xin = (torch.randn(9, 128, dtype=torch.float64) * 0.3).requires_grad_(True)
    xin2 = xin.detach().clone().requires_grad_(True); tgt = torch.randn(9, 19, dtype=torch.float64)
    la = (ma(xin) * tgt).sum(); la.backward(); lb = (manual_readout_r3(xin2, mb) * tgt).sum(); lb.backward()
    e = abs(float(la.detach()) - float(lb.detach()))
    for (na, pa), (_, pb) in zip(ma.named_parameters(), mb.named_parameters()):
        r = grad_close(pa.grad, pb.grad); ok = ok and r["violations"] == 0; e = max(e, r["max_abs"])
    r = grad_close(xin.grad, xin2.grad); ok = ok and r["violations"] == 0; e = max(e, r["max_abs"])
    diary.max_errors["grad_readout_R3"] = e; max_all = max(max_all, e)
    # correctable R1/R2 graph vs manual chronological reference
    for arm, man in (("R1", manual_readout_r1), ("R2", manual_readout_r2)):
        torch.manual_seed(902 + int(arm == "R2"))
        m_a = ic.own_build_arch(arm).double(); m_b = ic.own_build_arch(arm).double()
        m_b.load_state_dict(m_a.state_dict())
        xa = x0.clone().requires_grad_(True); va = v0.clone().requires_grad_(True)
        xb = x0.clone().requires_grad_(True); vb = v0.clone().requires_grad_(True)
        lg_a = own_correctable_graph(m_a, xa, va, delays, transport=True)
        la = F.cross_entropy(lg_a, labels); la.backward()
        c_b, a_b, P_b, b_b = own_diff_causal_and_b(m_b, xb, vb)
        logs = []
        for Td in range(T):
            m = torch.zeros((128,), dtype=torch.float64)
            for t in range(Td + 1):
                m = a_b[t] * m
                if arr_map.get(t, 10 ** 9) <= Td:
                    m = m + b_b[t]
            logs.append(man(torch.cat([c_b[Td], m], -1), m_b.core.wo))
        lb = F.cross_entropy(torch.stack(logs, 0), labels); lb.backward()
        e = abs(float(la.detach()) - float(lb.detach()))
        for (na, pa), (_, pb) in zip(m_a.named_parameters(), m_b.named_parameters()):
            r = grad_close(pa.grad, pb.grad); ok = ok and r["violations"] == 0; e = max(e, r["max_abs"])
        for ga, gb in ((xa.grad, xb.grad), (va.grad, vb.grad)):
            r = grad_close(ga, gb); ok = ok and r["violations"] == 0; e = max(e, r["max_abs"])
        diary.max_errors[f"grad_correctable_{arm}"] = e; max_all = max(max_all, e)
    # R3 arrival graph vs manual differentiable reference
    torch.manual_seed(905)
    m_a = ic.own_build_arch("R3").double(); m_b = ic.own_build_arch("R3").double()
    m_b.load_state_dict(m_a.state_dict())
    xa = x0.clone().requires_grad_(True); va = v0.clone().requires_grad_(True)
    xb = x0.clone().requires_grad_(True); vb = v0.clone().requires_grad_(True)
    # chunked arrival graph (T<128 single chunk)
    in_a = m_a.inertial_proj(xa); vis_a = m_a.visual_proj(va)
    vsum = torch.zeros((T, 128), dtype=torch.float64); cnt = torch.zeros((T,), dtype=torch.float64)
    dsum = torch.zeros((T,), dtype=torch.float64)
    for o, a in zip(sched["origins"].tolist(), sched["arrivals"].tolist()):
        vsum = vsum + torch.zeros((T, 128), dtype=torch.float64).index_copy(
            0, torch.tensor([a]), vis_a[o:o + 1])
        cnt = cnt + torch.zeros((T,), dtype=torch.float64).index_copy(
            0, torch.tensor([a]), torch.tensor([1.0], dtype=torch.float64))
        dsum = dsum + torch.zeros((T,), dtype=torch.float64).index_copy(
            0, torch.tensor([a]), torch.tensor([float(a - o)], dtype=torch.float64))
    md = torch.where(cnt > 0, dsum / torch.clamp(cnt, min=1.0), torch.zeros_like(cnt)) / 8.0
    xseq_a = torch.cat([in_a, vsum, cnt.unsqueeze(-1), md.unsqueeze(-1)], dim=-1)
    ca, _ = m_a.gru(xseq_a.unsqueeze(1), None)
    lg_a = m_a.classifier(ca.squeeze(1))
    la = F.cross_entropy(lg_a, labels); la.backward()
    # manual reference
    in_b = m_b.inertial_proj(xb); vis_b = m_b.visual_proj(vb)
    rows = []
    arr_by = [[] for _ in range(T)]
    for o, a in zip(sched["origins"].tolist(), sched["arrivals"].tolist()):
        arr_by[a].append((o, a - o))
    for t in range(T):
        if arr_by[t]:
            vv = torch.stack([vis_b[o] for o, _ in arr_by[t]], 0).sum(0)
            ccnt = torch.tensor(float(len(arr_by[t])), dtype=torch.float64)
            mmd = torch.tensor(float(np.mean([ds for _, ds in arr_by[t]])) / 8.0, dtype=torch.float64)
        else:
            vv = torch.zeros((128,), dtype=torch.float64); ccnt = torch.tensor(0.0, dtype=torch.float64)
            mmd = torch.tensor(0.0, dtype=torch.float64)
        rows.append(torch.cat([in_b[t], vv, ccnt.unsqueeze(0), mmd.unsqueeze(0)], dim=0))
    xseq_b = torch.stack(rows, 0)
    cb, _ = m_b.gru(xseq_b.unsqueeze(1), None)
    lg_b = manual_readout_r3(cb.squeeze(1), m_b.classifier)
    lb = F.cross_entropy(lg_b, labels); lb.backward()
    e = abs(float(la.detach()) - float(lb.detach()))
    for (na, pa), (_, pb) in zip(m_a.named_parameters(), m_b.named_parameters()):
        r = grad_close(pa.grad, pb.grad); ok = ok and r["violations"] == 0; e = max(e, r["max_abs"])
    for ga, gb in ((xa.grad, xb.grad), (va.grad, vb.grad)):
        r = grad_close(ga, gb); ok = ok and r["violations"] == 0; e = max(e, r["max_abs"])
    diary.max_errors["grad_arrival_R3"] = e; max_all = max(max_all, e)
    # bounded suffix differentiable component vs manual chronological reference (R2)
    torch.manual_seed(906)
    m_a = ic.own_build_arch("R2").double(); m_b = ic.own_build_arch("R2").double()
    m_b.load_state_dict(m_a.state_dict())
    xa = x0.clone().requires_grad_(True); va = v0.clone().requires_grad_(True)
    xb = x0.clone().requires_grad_(True); vb = v0.clone().requires_grad_(True)
    lg_a = diff_bounded_suffix(m_a, xa, va, delays)
    la = F.cross_entropy(lg_a, labels); la.backward()
    c_b, a_b, P_b, b_b = own_diff_causal_and_b(m_b, xb, vb)
    logs = []
    for Td in range(T):
        m = torch.zeros((128,), dtype=torch.float64)
        for t in range(Td + 1):
            m = a_b[t] * m
            if arr_map.get(t, 10 ** 9) <= Td:
                m = m + b_b[t]
        logs.append(manual_readout_r2(torch.cat([c_b[Td], m], -1), m_b.core.wo))
    lb = F.cross_entropy(torch.stack(logs, 0), labels); lb.backward()
    e = abs(float(la.detach()) - float(lb.detach()))
    for (na, pa), (_, pb) in zip(m_a.named_parameters(), m_b.named_parameters()):
        r = grad_close(pa.grad, pb.grad); ok = ok and r["violations"] == 0; e = max(e, r["max_abs"])
    for ga, gb in ((xa.grad, xb.grad), (va.grad, vb.grad)):
        r = grad_close(ga, gb); ok = ok and r["violations"] == 0; e = max(e, r["max_abs"])
    diary.max_errors["grad_bounded_suffix_R2"] = e; max_all = max(max_all, e)
    return ok, max_all


def run_independence_checks(diary):
    ok = True; max_err = 0.0
    torch.manual_seed(911)
    T = 24
    x = torch.randn(T, 600) * 0.2; v = torch.randn(T, 2048) * 0.1
    d = np.array([1, 2, 0, 3, 0, 1, 0, 0, 2, 1, 0, 3, 0, 0, 1, 2, 0, 0, 1, 0, 2, 0, 0, 1], dtype=np.int64)
    sched = ic.own_schedule(d)
    # R1/R2 readout independence + no visual feedback into causal c/a/P
    for arm in ("R1", "R2"):
        m = ic.own_build_arch(arm).eval()
        state = {"h": torch.zeros((1, 1, 128)), "m": torch.zeros((128,)),
                 "P_prev": torch.tensor(0.0, dtype=torch.float64), "pending": {},
                 "pending_arrival": {}, "start": 0}
        with torch.no_grad():
            xemb = m.inertial_proj(x)
            def vg(orig):
                idx = torch.as_tensor(np.asarray(orig, dtype=np.int64), dtype=torch.long)
                return m.visual_proj(v.index_select(0, idx))
            lg1, _, aux1 = ic.own_correctable_chunk(m.core, xemb, vg, sched["origins"], sched["arrivals"], state, True)
            for p in m.core.wo.parameters():
                p.add_(torch.randn_like(p) * 0.5)
            st2 = {"h": torch.zeros((1, 1, 128)), "m": torch.zeros((128,)),
                   "P_prev": torch.tensor(0.0, dtype=torch.float64), "pending": {},
                   "pending_arrival": {}, "start": 0}
            lg2, _, aux2 = ic.own_correctable_chunk(m.core, xemb, vg, sched["origins"], sched["arrivals"], st2, True)
            dr = max(float((aux2[k] - aux1[k]).abs().max()) for k in ("cseq", "Pseq", "mseq", "aseq"))
            lgdiff = float((lg2 - lg1).abs().max())
            st3 = {"h": torch.zeros((1, 1, 128)), "m": torch.zeros((128,)),
                   "P_prev": torch.tensor(0.0, dtype=torch.float64), "pending": {},
                   "pending_arrival": {}, "start": 0}
            v_pert = v + 3.0
            def vg2(orig):
                idx = torch.as_tensor(np.asarray(orig, dtype=np.int64), dtype=torch.long)
                return m.visual_proj(v_pert.index_select(0, idx))
            lg3, _, aux3 = ic.own_correctable_chunk(m.core, xemb, vg2, sched["origins"], sched["arrivals"], st3, True)
            dv = max(float((aux3[k] - aux2[k]).abs().max()) for k in ("cseq", "Pseq", "aseq"))
            dm = float((aux3["mseq"] - aux2["mseq"]).abs().max())
        if dr != 0.0 or dv != 0.0 or lgdiff <= 1e-4 or dm <= 1e-4:
            ok = False
        max_err = max(max_err, dr, dv)
    # R3 classifier independence from GRU hidden path
    m = ic.own_build_arch("R3").eval()
    in_b = m.inertial_proj(x); vis_b = m.visual_proj(v)
    arr_by = [[] for _ in range(T)]
    for o, a in zip(sched["origins"].tolist(), sched["arrivals"].tolist()):
        arr_by[a].append((o, a - o))
    rows = []
    for t in range(T):
        if arr_by[t]:
            vv = torch.stack([vis_b[o] for o, _ in arr_by[t]], 0).sum(0)
            cc = torch.tensor(float(len(arr_by[t]))); md = torch.tensor(float(np.mean([ds for _, ds in arr_by[t]])) / 8.0)
        else:
            vv = torch.zeros((128,)); cc = torch.tensor(0.0); md = torch.tensor(0.0)
        rows.append(torch.cat([in_b[t], vv, cc.unsqueeze(0), md.unsqueeze(0)], dim=0))
    with torch.no_grad():
        c1, _ = m.gru(torch.stack(rows, 0).unsqueeze(1), None); c1 = c1.squeeze(1)
        lg1 = m.classifier(c1)
        for p in m.classifier.parameters():
            p.add_(torch.randn_like(p) * 0.5)
        c2, _ = m.gru(torch.stack(rows, 0).unsqueeze(1), None); c2 = c2.squeeze(1)
        lg2 = m.classifier(c2)
    dh = float((c2 - c1).abs().max())
    if dh != 0.0 or float((lg2 - lg1).abs().max()) <= 1e-4:
        ok = False
    # synthetic corruption invariance for R1/R2/R3 + bounded R2
    tcut = T // 2
    for arm in ("R1", "R2", "R3"):
        m = ic.own_build_arch(arm).eval()
        with torch.no_grad():
            base, _ = ic.own_infer(arm, {arm: m}, x, v, d, torch.device("cpu"))
            xc = x.clone(); xc[tcut + 1:] += 1e4
            lx, _ = ic.own_infer(arm, {arm: m}, xc, v, d, torch.device("cpu"))
            arr_map = {int(o): int(a) for o, a in zip(sched["origins"], sched["arrivals"])}
            pend = [s for s in range(T) if arr_map.get(s, T + 1) > tcut]
            vc = v.clone(); vc[pend] += 7777.0
            lv, _ = ic.own_infer(arm, {arm: m}, x, vc, d, torch.device("cpu"))
            d1 = float((lx[:tcut + 1] - base[:tcut + 1]).abs().max())
            d2 = float((lv[:tcut + 1] - base[:tcut + 1]).abs().max())
        if d1 > 1e-5 or d2 > 1e-5:
            ok = False
        max_err = max(max_err, d1, d2)
    m = ic.own_build_arch("R2").eval()
    with torch.no_grad():
        b0 = ic.own_bounded_replay(m, x, v, d, torch.device("cpu"))["logits"]
        xc = x.clone(); xc[tcut + 1:] += 1e4
        b1 = ic.own_bounded_replay(m, xc, v, d, torch.device("cpu"))["logits"]
        arr_map = {int(o): int(a) for o, a in zip(sched["origins"], sched["arrivals"])}
        pend = [s for s in range(T) if arr_map.get(s, T + 1) > tcut]
        vc = v.clone(); vc[pend] += 7777.0
        b2 = ic.own_bounded_replay(m, x, vc, d, torch.device("cpu"))["logits"]
        d1 = float((b1[:tcut + 1] - b0[:tcut + 1]).abs().max())
        d2 = float((b2[:tcut + 1] - b0[:tcut + 1]).abs().max())
    if d1 > 1e-5 or d2 > 1e-5:
        ok = False
    max_err = max(max_err, d1, d2)
    diary.max_errors["readout_and_corruption_invariance"] = max_err
    return ok, max_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    t0 = time.time()
    diary = Diary()
    idx = ic.own_bootstrap_indices(17, 10000, 42)
    # ---- 1. Protocol and frozen dependency hashes
    p_ok = (ic.sha256_file(ic.PROTOCOL_PATH) == ic.PROTOCOL_SHA)
    pd = json.load(open(ic.PROTOCOL_PATH, encoding="utf-8"))
    p_ok = p_ok and pd.get("status") == "FROZEN_BEFORE_SCORING" and pd.get("base_head") == "1fb117fe773365cd1df9ad3007837528ac4c85db"
    old_proto = os.path.join(ic.PUBLIC, "pbasy", "CMJ_PBASY_PROTOCOL_FROZEN.json")
    p_ok = p_ok and os.path.isfile(old_proto) and ic.sha256_file(old_proto) == ic.OLD_PROTOCOL_SHA
    diary.check("protocol_sha256_and_frozen_dependencies", p_ok, ic.PROTOCOL_SHA)

    # ---- 2. Checkpoint recipes old100 + new120
    ck_ok = True; ck_bad = []; n_old = 0; n_new = 0
    for arm in ARMS:
        if ic.own_param_count(arm) != ic.PARAM_COUNTS[arm]:
            ck_ok = False; ck_bad.append(f"arch_param_count {arm}")
    old_method_name = {1: "inertial_only_gru", 2: "synchronous_multimodal_gru",
                       3: "arrival_time_gru", 4: "delay_conditioned_gru",
                       5: "timestamp_correctable"}
    for arm in ("M1", "M2", "M3", "M4", "M5"):
        mnum = 1 if arm == "M1" else ic.OLD_ARM_METHOD[arm]
        exp_pc_old = 178707 if arm == "M1" else ic.PARAM_COUNTS[arm]
        for r in range(4):
            train_ids = sorted([x for g in (f"G{(r + 2) % 4}", f"G{(r + 3) % 4}") for x in ic.GROUPS[g]], key=ic.pnum)
            eval_ids = set(ic.GROUPS[f"G{r}"]); fit_ids = set(ic.GROUPS[f"G{(r + 1) % 4}"])
            exp_updates = 20 * sum(int(math.ceil(ic.EXPECTED_T[ic.pnum(x)] / 128.0)) for x in train_ids)
            for seed in ic.SEEDS:
                p = os.path.join(ic.PRIVATE_OLD, "checkpoints", f"method{mnum}_rotation{r}_seed{seed}.pt")
                mp = p.replace(".pt", "_meta.json")
                n_old += 1
                if not (os.path.isfile(p) and os.path.isfile(mp)):
                    ck_ok = False; ck_bad.append(f"missing old {arm} r{r} s{seed}"); continue
                meta = json.load(open(mp, encoding="utf-8"))
                cond = [
                    meta.get("schema") == "cmj-pbasy1-checkpoint-v1",
                    meta.get("protocol_sha256") == ic.OLD_PROTOCOL_SHA,
                    int(meta.get("method", -1)) == mnum,
                    meta.get("method_name") == old_method_name[mnum],
                    int(meta.get("rotation", -1)) == r, int(meta.get("seed", -1)) == seed,
                    int(meta.get("parameter_count", -1)) == exp_pc_old,
                    int(meta.get("epochs", -1)) == 20, int(meta.get("updates", -1)) == exp_updates,
                    meta.get("checkpoint_sha256") == ic.sha256_file(p),
                    int(meta.get("checkpoint_bytes", -1)) == int(os.path.getsize(p)),
                    sorted(meta.get("backbone_train_participants", []), key=ic.pnum) == train_ids,
                    not (set(meta.get("backbone_train_participants", [])) & (eval_ids | fit_ids)),
                    int(meta.get("chunk_size", -1)) == 128,
                    abs(float(meta.get("grad_clip_norm", -1)) - 1.0) <= 1e-12,
                    meta.get("optimizer") == {"type": "AdamW", "lr": 1e-3, "weight_decay": 1e-4, "foreach": False},
                    len(meta.get("epoch_losses", [])) == 20 and all(math.isfinite(float(x)) for x in meta["epoch_losses"]),
                ]
                if mnum >= 3:
                    cond.append("methods 3-5 identical IID uniform [0,8]" in str(meta.get("delay_schedule_scope", "")))
                else:
                    cond.append("natural synchronous" in str(meta.get("delay_schedule_scope", "")))
                if not all(cond):
                    ck_ok = False
                    if len(ck_bad) < 10: ck_bad.append(f"old meta {arm} r{r} s{seed}")
    for arm in ic.NEW_ARMS:
        for r in range(4):
            train_ids = sorted([x for g in (f"G{(r + 2) % 4}", f"G{(r + 3) % 4}") for x in ic.GROUPS[g]], key=ic.pnum)
            eval_ids = set(ic.GROUPS[f"G{r}"]); fit_ids = set(ic.GROUPS[f"G{(r + 1) % 4}"])
            exp_updates = 20 * sum(int(math.ceil(ic.EXPECTED_T[ic.pnum(x)] / 128.0)) for x in train_ids)
            for seed in ic.SEEDS:
                p = os.path.join(ic.PRIVATE, "checkpoints", f"{arm}_rotation{r}_seed{seed}.pt")
                mp = p.replace(".pt", "_meta.json")
                n_new += 1
                if not (os.path.isfile(p) and os.path.isfile(mp)):
                    ck_ok = False; ck_bad.append(f"missing new {arm} r{r} s{seed}"); continue
                meta = json.load(open(mp, encoding="utf-8"))
                exp_delay = "iid_uniform_0_8" if arm in ("R1", "R2", "R3") else "zero_delay"
                exp_key = ("PCG64 SeedSequence([9100,seed,rotation,epoch,participant_num])"
                           if exp_delay == "iid_uniform_0_8" else "all zeros")
                cond = [
                    meta.get("schema") == "cmj-pbasy1r-checkpoint-v1",
                    meta.get("protocol_sha256") == ic.PROTOCOL_SHA,
                    meta.get("arm") == arm,
                    int(meta.get("rotation", -1)) == r, int(meta.get("seed", -1)) == seed,
                    int(meta.get("parameter_count", -1)) == ic.PARAM_COUNTS[arm],
                    int(meta.get("epochs", -1)) == 20, int(meta.get("updates", -1)) == exp_updates,
                    meta.get("checkpoint_sha256") == ic.sha256_file(p),
                    int(meta.get("checkpoint_bytes", -1)) == int(os.path.getsize(p)),
                    sorted(meta.get("backbone_train_participants", []), key=ic.pnum) == train_ids,
                    not (set(meta.get("backbone_train_participants", [])) & (eval_ids | fit_ids)),
                    int(meta.get("chunk_size", -1)) == 128,
                    abs(float(meta.get("grad_clip_norm", -1)) - 1.0) <= 1e-12,
                    meta.get("optimizer") == {"type": "AdamW", "lr": 1e-3, "weight_decay": 1e-4, "foreach": False},
                    len(meta.get("epoch_losses", [])) == 20 and all(math.isfinite(float(x)) for x in meta["epoch_losses"]),
                    meta.get("training_delay_regime") == exp_delay,
                    meta.get("delay_schedule_key") == exp_key,
                ]
                if not all(cond):
                    ck_ok = False
                    if len(ck_bad) < 10: ck_bad.append(f"new meta {arm} r{r} s{seed}")
    diary.check("checkpoint_recipes_old100_new120", ck_ok and n_old == 100 and n_new == 120,
                ck_bad or f"old={n_old} new={n_new}")

    # ---- 3. Historical M2-M5 parity + recovered metrics from old private artifacts
    hist_ok = True; hist_bad = []; hist_max = 0.0; hist_entries = 0
    rec_doc = json.load(open(os.path.join(ic.PRIVATE, "recovery", "historical_M2_M5_metrics.json"), encoding="utf-8"))
    hist_receipt = json.load(open(os.path.join(ic.PUBLIC, "pbasy1r", "CMJ_PBASY1R_HISTORICAL_PARITY_RECEIPT.json"), encoding="utf-8"))
    if hist_receipt.get("status") != "VERIFIED":
        hist_ok = False; hist_bad.append("historical receipt not VERIFIED")
    old_evals = {}
    for r in range(4):
        for seed in ic.SEEDS:
            for reg in ic.REGIMES:
                cfg = os.path.join(ic.PRIVATE_OLD, "eval", f"rotation{r}", f"seed{seed}")
                jp = os.path.join(cfg, f"regime_{reg}.json"); npp = os.path.join(cfg, f"logits_{reg}.npz")
                if not (os.path.isfile(jp) and os.path.isfile(npp)):
                    hist_ok = False; hist_bad.append(f"missing old eval r{r} s{seed} {reg}"); continue
                doc = json.load(open(jp, encoding="utf-8"))
                old_evals[(r, seed, reg)] = doc
                if doc.get("logits_sha256") != ic.sha256_file(npp):
                    hist_ok = False; hist_bad.append("old npz sha mismatch")
                z = np.load(npp, allow_pickle=False)
                for p in doc["evaluation_participants"]:
                    T = int(ic.EXPECTED_T[ic.pnum(p)])
                    delays = ic.own_trace(reg, r, p, T); sched = ic.own_schedule(delays)
                    tsha = ic.own_trace_sha(delays); csha = ic.own_counts_sha(sched["counts"])
                    labels = ic.own_labels(p, T)
                    led = doc.get("arrival_ledgers", {}).get(p, {})
                    if led.get("trace_sha256") != tsha or int(led.get("T", -1)) != T or not led.get("availability_equal_methods_3_to_7", False) or not led.get("counts_equal_methods_3_to_6", False):
                        hist_ok = False; hist_bad.append("old ledger meta mismatch")
                    for m in (3, 4, 5, 6, 7):
                        la = led.get("arms", {}).get(str(m), {})
                        if int(la.get("n_arrivals", -1)) != int(sched["n_arrivals"]) or int(la.get("visual_rows_read", -1)) != int(sched["n_arrivals"]) or int(la.get("n_never_arrived", -1)) != int(sched["n_never"]) or la.get("trace_sha256") != tsha or la.get("counts_by_row_sha256") != csha:
                            hist_ok = False; hist_bad.append("old ledger arm mismatch")
                    par = doc.get("parity", {}).get(p, {}).get("m7_vs_m5", {})
                    if int(par.get("violations", 1)) != 0:
                        hist_ok = False; hist_bad.append("old m7 parity violation")
                    for arm in ("M2", "M3", "M4", "M5"):
                        key = f"m{ic.OLD_ARM_METHOD[arm]}_{p}"
                        if key not in z.files:
                            hist_ok = False; continue
                        calc = ic.own_metrics(z[key], labels)
                        stored = doc["per_participant"][p][str(ic.OLD_ARM_METHOD[arm])]
                        rec_p = rec_doc["metrics"][str(r)][str(seed)][reg][p][str(ic.OLD_ARM_METHOD[arm])]
                        for mk in PERF_METRICS:
                            gv, sv, rv = calc.get(mk), stored.get(mk), rec_p.get(mk)
                            if gv is None or sv is None or rv is None:
                                if not (gv is None and sv is None and rv is None):
                                    hist_ok = False
                            else:
                                d1 = abs(float(gv) - float(sv)); d2 = abs(float(gv) - float(rv))
                                hist_max = max(hist_max, d1, d2)
                                if d1 > ic.TOL_F64_METRIC or d2 > ic.TOL_F64_METRIC:
                                    hist_ok = False
                                    if len(hist_bad) < 8: hist_bad.append(f"old metric mismatch {arm} r{r} s{seed} {reg} {p} {mk}")
                        for cf in ("n_rows", "transition_n_rows"):
                            if int(calc.get(cf, -1)) != int(stored.get(cf, -2)) or int(calc.get(cf, -1)) != int(rec_p.get(cf, -2)):
                                hist_ok = False
                        hist_entries += 1
                del z
    diary.recmax("historical_metric_reconstruction", hist_max)
    diary.check("historical_m2_m5_parity_and_metric_reconstruction", hist_ok, hist_bad[:5] or f"entries={hist_entries} max={hist_max:.3e}")

    # ---- 4. New eval logits sha/metrics/ledgers
    ev_ok = True; ev_bad = []; ev_max = 0.0; ev_entries = 0
    new_evals = {}
    for r in range(4):
        for seed in ic.SEEDS:
            for reg in ic.REGIMES:
                cfg = os.path.join(ic.PRIVATE, "eval", f"rotation{r}", f"seed{seed}")
                jp = os.path.join(cfg, f"regime_{reg}.json"); npp = os.path.join(cfg, f"logits_{reg}.npz")
                if not (os.path.isfile(jp) and os.path.isfile(npp)):
                    ev_ok = False; ev_bad.append(f"missing new eval r{r} s{seed} {reg}"); continue
                doc = json.load(open(jp, encoding="utf-8")); new_evals[(r, seed, reg)] = doc
                exp_arms = list(ic.NEW_ARMS) if reg == "fixed0" else ["R1", "R2", "R3"]
                if doc.get("eligible_arms") != exp_arms:
                    ev_ok = False; ev_bad.append(f"eligible arms mismatch {reg}")
                if doc.get("logits_sha256") != ic.sha256_file(npp):
                    ev_ok = False; ev_bad.append("new npz sha mismatch")
                for a in exp_arms:
                    cp = os.path.join(ic.PRIVATE, "checkpoints", f"{a}_rotation{r}_seed{seed}.pt")
                    if doc.get("checkpoint_sha256", {}).get(a) != ic.sha256_file(cp):
                        ev_ok = False; ev_bad.append("new ckpt link mismatch")
                z = np.load(npp, allow_pickle=False)
                for p in doc["evaluation_participants"]:
                    T = int(ic.EXPECTED_T[ic.pnum(p)])
                    delays = ic.own_trace(reg, r, p, T); sched = ic.own_schedule(delays)
                    tsha = ic.own_trace_sha(delays); csha = ic.own_counts_sha(sched["counts"])
                    labels = ic.own_labels(p, T)
                    led = doc.get("arrival_ledgers", {}).get(p, {})
                    if led.get("trace_sha256") != tsha or int(led.get("T", -1)) != T or not led.get("availability_equal_across_eligible_arms", False) or not led.get("counts_equal_across_eligible_arms", False):
                        ev_ok = False; ev_bad.append("new ledger meta mismatch")
                    for arm in exp_arms:
                        la = led.get("arms", {}).get(arm, {})
                        if int(la.get("n_arrivals", -1)) != int(sched["n_arrivals"]) or int(la.get("visual_rows_read", -1)) != int(sched["n_arrivals"]) or int(la.get("n_never_arrived", -1)) != int(sched["n_never"]) or la.get("trace_sha256") != tsha or la.get("counts_by_row_sha256") != csha:
                            ev_ok = False; ev_bad.append("new ledger arm mismatch")
                        key = f"{arm}_{p}"
                        if key not in z.files:
                            ev_ok = False; ev_bad.append(f"missing logits key {key}"); continue
                        lg = z[key]
                        if lg.shape != (T, 19) or not np.all(np.isfinite(lg)):
                            ev_ok = False; ev_bad.append(f"bad logits shape/finite {key}")
                        calc = ic.own_metrics(lg, labels)
                        stored = doc["per_participant"][p][arm]
                        for mk in PERF_METRICS:
                            gv, sv = calc.get(mk), stored.get(mk)
                            if gv is None or sv is None:
                                if not (gv is None and sv is None): ev_ok = False
                            else:
                                d = abs(float(gv) - float(sv)); ev_max = max(ev_max, d)
                                if d > ic.TOL_F64_METRIC: ev_ok = False
                        for cf in ("n_rows", "transition_n_rows"):
                            if int(calc.get(cf, -1)) != int(stored.get(cf, -2)): ev_ok = False
                        ev_entries += 1
                del z
    diary.recmax("new_eval_metric_reconstruction", ev_max)
    diary.check("new_eval_npz_sha_metrics_ledgers", ev_ok, ev_bad[:5] or f"entries={ev_entries} max={ev_max:.3e}")

    # ---- 5/6/8. Representative trajectories, bounded replay, literal replay, corruption
    rep_ok = True; rep_bad = []; rep_max = 0.0; rep_count = 0
    bp_ok = True; bp_bad = []; bp_max = 0.0; bp_count = 0
    lit_ok = True; lit_bad = []; lit_max = 0.0; lit_checks = 0
    corr_ok = True; corr_bad = []; corr_max = 0.0
    access_ok = True; access_bad = []; access_mismatches = 0
    sample_deadlines_offsets = [0, 1, 3, 7, 31, 127]
    for r in range(4):
        rep = sorted(ic.GROUPS[f"G{r}"], key=ic.pnum)[0]
        inert_cpu, vis_cpu, labels_np, T = ic.own_load_features(r, rep)
        sample_rel = [T // 8, T // 4, T // 2, (3 * T) // 4, T - 8, T - 7, T - 1]
        for seed in ic.SEEDS:
            models = {}
            for arm in ARMS:
                mod, _ = ic.own_build_load(arm, r, seed, device)
                models[arm] = mod
            causal = {}
            for arm in ("M5", "R2"):
                causal[arm] = ic.own_causal_states(models[arm], inert_cpu, device)
            for reg in ic.REGIMES:
                delays = ic.own_trace(reg, r, rep, T); sched = ic.own_schedule(delays)
                eligible = [a for a in ARMS if reg in ic.ARM_REGIMES[a]]
                old_npz = os.path.join(ic.PRIVATE_OLD, "eval", f"rotation{r}", f"seed{seed}", f"logits_{reg}.npz")
                new_npz = os.path.join(ic.PRIVATE, "eval", f"rotation{r}", f"seed{seed}", f"logits_{reg}.npz")
                old_z = np.load(old_npz, allow_pickle=False); new_z = np.load(new_npz, allow_pickle=False)
                base_logits = {}
                allowed = [set() for _ in range(T)]
                for o, a in zip(sched["origins"].tolist(), sched["arrivals"].tolist()):
                    allowed[int(a)].add(int(o))
                tcut = T // 2
                arr_map_cfg = {int(o): int(a) for o, a in zip(sched["origins"], sched["arrivals"])}
                pend_idx_cfg = [s for s in range(T) if arr_map_cfg.get(s, T + 1) > tcut]
                inert_cpu_c = inert_cpu.clone(); inert_cpu_c[tcut + 1:] += 1e4
                vis_cpu_m2 = vis_cpu.clone(); vis_cpu_m2[tcut + 1:] += 7777.0
                vis_cpu_pend = vis_cpu.clone()
                if pend_idx_cfg:
                    vis_cpu_pend[torch.as_tensor(pend_idx_cfg, dtype=torch.long)] += 7777.0
                for arm in eligible:
                    lg_t, led_own = ic.own_infer(arm, models, inert_cpu, vis_cpu, delays, device)
                    own_np = lg_t.detach().cpu().numpy().astype(np.float32)
                    base_logits[arm] = own_np
                    if arm in ic.OLD_ARM_METHOD:
                        skey = f"m{ic.OLD_ARM_METHOD[arm]}_{rep}"; stored_np = np.asarray(old_z[skey], dtype=np.float32)
                    else:
                        skey = f"{arm}_{rep}"; stored_np = np.asarray(new_z[skey], dtype=np.float32)
                    res = tol_close(own_np, stored_np)
                    rep_max = max(rep_max, res["max_abs"])
                    if not res["shape_match"] or res["violations"] > 0:
                        rep_ok = False
                        if len(rep_bad) < 8: rep_bad.append(f"rep {arm} r{r} s{seed} {reg} max={res['max_abs']:.3e} viol={res['violations']}")
                    if arm == "M2":
                        ledger_ok = (int(led_own["n_arrivals"]) == T and int(led_own["visual_rows_read"]) == T)
                        ledger_exp = {"n_arrivals": T, "visual_rows_read": T}
                    else:
                        ledger_ok = (int(led_own["n_arrivals"]) == int(sched["n_arrivals"])
                                     and int(led_own["visual_rows_read"]) == int(sched["n_arrivals"]))
                        ledger_exp = {"n_arrivals": int(sched["n_arrivals"]), "visual_rows_read": int(sched["n_arrivals"])}
                    if not ledger_ok:
                        rep_ok = False
                        if len(rep_bad) < 8: rep_bad.append(f"own ledger mismatch {arm} r{r} s{seed} {reg} own={led_own} exp={ledger_exp}")
                    rep_count += 1
                    # corruption invariance (reuse perturbed tensors; full-length inference)
                    lg_x, _ = ic.own_infer(arm, models, inert_cpu_c, vis_cpu, delays, device)
                    dx = float(np.max(np.abs(lg_x[:tcut + 1].detach().cpu().numpy().astype(np.float64)
                                            - own_np[:tcut + 1].astype(np.float64))))
                    vis_pert = vis_cpu_m2 if arm == "M2" else vis_cpu_pend
                    lg_v, _ = ic.own_infer(arm, models, inert_cpu, vis_pert, delays, device)
                    dv = float(np.max(np.abs(lg_v[:tcut + 1].detach().cpu().numpy().astype(np.float64)
                                            - own_np[:tcut + 1].astype(np.float64))))
                    corr_max = max(corr_max, dx, dv)
                    if dx > 1e-5 or dv > 1e-5:
                        corr_ok = False
                        if len(corr_bad) < 8: corr_bad.append(f"corruption {arm} r{r} s{seed} {reg} dx={dx:.2e} dv={dv:.2e}")
                # bounded suffix replay for M5/R2 + literal replay samples
                dsamp = sorted(set([x for x in sample_deadlines_offsets + sample_rel if 0 <= x < T]))
                for arm in ("M5", "R2"):
                    mismatch = [0]
                    def track_b(origins, t, _allowed=allowed, _m=mismatch):
                        if set(origins) != _allowed[t]:
                            _m[0] += 1
                    bout = ic.own_bounded_replay(models[arm], inert_cpu, vis_cpu, delays, device, tracker=track_b)
                    access_mismatches += mismatch[0]
                    if mismatch[0]:
                        access_ok = False; access_bad.append(f"bounded access mismatch {arm} r{r} s{seed} {reg}")
                    b_np = bout["logits"].detach().cpu().numpy().astype(np.float32)
                    r_ob = tol_close(b_np, base_logits[arm])
                    # compare bounded to stored logits as well
                    if arm in ic.OLD_ARM_METHOD:
                        st_np = np.asarray(old_z[f"m{ic.OLD_ARM_METHOD[arm]}_{rep}"], dtype=np.float32)
                    else:
                        st_np = np.asarray(new_z[f"{arm}_{rep}"], dtype=np.float32)
                    r_st = tol_close(b_np, st_np)
                    bp_max = max(bp_max, r_ob["max_abs"], r_st["max_abs"])
                    if r_ob["violations"] > 0 or r_st["violations"] > 0:
                        bp_ok = False
                        if len(bp_bad) < 8: bp_bad.append(f"bounded parity {arm} r{r} s{seed} {reg} max={max(r_ob['max_abs'], r_st['max_abs']):.3e}")
                    if (int(bout["n_arrivals"]) != int(sched["n_arrivals"]) or int(bout["visual_rows_read"]) != int(sched["n_arrivals"])
                            or int(bout["max_pending"]) > 8 or bout["replayed_rows"].min() < 1 or bout["replayed_rows"].max() > 9
                            or bout["counts_sha"] != ic.own_counts_sha(sched["counts"]) or bout["trace_sha"] != ic.own_trace_sha(delays)):
                        bp_ok = False; bp_bad.append("bounded ledger/rows mismatch")
                    bp_count += 1
                    # literal replay samples with independent access tracking
                    lit_tracker_mm = [0]
                    def track_lit(avail, Td, _m=lit_tracker_mm, _d=delays):
                        expected = {s for s in range(Td + 1) if int(_d[s]) >= 0 and s + int(_d[s]) <= Td}
                        if set(avail) != expected:
                            _m[0] += 1
                    lit_out = ic.own_literal_replay_deadlines(models[arm], inert_cpu, vis_cpu, delays, dsamp,
                                                              device, causal=causal[arm], tracker=track_lit)
                    access_mismatches += lit_tracker_mm[0]
                    if lit_tracker_mm[0]:
                        access_ok = False; access_bad.append(f"literal access mismatch {arm} r{r} s{seed} {reg}")
                    for Td, lg_lit in lit_out.items():
                        lit_np = lg_lit.detach().cpu().numpy().astype(np.float32)[None, :]
                        r1 = tol_close(lit_np, b_np[Td:Td + 1])
                        r2 = tol_close(lit_np, base_logits[arm][Td:Td + 1])
                        lit_max = max(lit_max, r1["max_abs"], r2["max_abs"])
                        if r1["violations"] > 0 or r2["violations"] > 0:
                            lit_ok = False
                            if len(lit_bad) < 8: lit_bad.append(f"literal parity {arm} r{r} s{seed} {reg} Td={Td} max={max(r1['max_abs'], r2['max_abs']):.3e}")
                        lit_checks += 1
                del old_z, new_z, base_logits
            print(f"ASY1R_CHECK_REP r={r} seed={seed} done (rep={rep_count} bp={bp_count} lit={lit_checks}) "
                  f"rep_max={rep_max:.2e} bp_max={bp_max:.2e} lit_max={lit_max:.2e} corr={corr_max:.2e}", flush=True)
            del models, causal
            torch.cuda.empty_cache()
    diary.recmax("representative_stored_logits", rep_max)
    diary.recmax("bounded_suffix_vs_online_stored", bp_max)
    diary.recmax("literal_vs_bounded_online", lit_max)
    diary.recmax("corruption_invariance_representative", corr_max)
    diary.check("representative_full_trajectories_1040", rep_ok and rep_count == 1040,
                rep_bad[:5] or f"count={rep_count} max={rep_max:.3e}")
    diary.check("bounded_suffix_replay_parity_vs_online_and_literal_every_regime",
                bp_ok and lit_ok and bp_count == 280 and access_ok,
                (bp_bad + lit_bad + access_bad)[:5] or f"bounded={bp_count} literal_checks={lit_checks} bp_max={bp_max:.3e} lit_max={lit_max:.3e} mismatches={access_mismatches}")
    diary.check("corruption_invariance_representative_all_arms_regimes",
                corr_ok, corr_bad[:5] or f"max={corr_max:.3e}")

    # ---- 7/8b. Synthetic gradients and independence
    gok, gmax = run_gradient_checks(diary)
    diary.check("synthetic_gradients_R1_R2_R3_transport_bounded_suffix", gok, f"max={gmax:.3e}")
    iok, imax = run_independence_checks(diary)
    diary.check("timestamp_semantics_readout_independence_corruption_synthetic",
                iok and lit_ok and access_ok, f"max={imax:.3e} literal_access_mismatches={access_mismatches}")

    # ---- 9. Benchmark recomputation
    bench_ok = True; bench_bad = []; bench_max = 0.0; bench_tasks = 0
    bench_docs = {}
    for r in range(4):
        rep = sorted(ic.GROUPS[f"G{r}"], key=ic.pnum)[0]
        T = int(ic.EXPECTED_T[ic.pnum(rep)])
        for seed in ic.SEEDS:
            bp = os.path.join(ic.PRIVATE, "benchmark", f"rotation{r}", f"seed{seed}", "benchmark.json")
            sp = os.path.join(ic.PRIVATE, "benchmark", f"rotation{r}", f"seed{seed}", "latency_samples.npz")
            if not (os.path.isfile(bp) and os.path.isfile(sp)):
                bench_ok = False; bench_bad.append(f"missing benchmark r{r} s{seed}"); continue
            bd = json.load(open(bp, encoding="utf-8")); bench_docs[(r, seed)] = bd
            if bd.get("protocol_sha256") != ic.PROTOCOL_SHA or int(bd.get("rotation", -1)) != r or int(bd.get("seed", -1)) != seed or int(bd.get("warmup_updates", -1)) != 64 or int(bd.get("timed_updates", -1)) != 1024:
                bench_ok = False; bench_bad.append("bench meta")
            z = np.load(sp, allow_pickle=False)
            if bd.get("latency_samples_sha256") != ic.sha256_file(sp):
                bench_ok = False; bench_bad.append("bench npz sha")
            for reg in ic.REGIMES:
                delays = ic.own_trace(reg, r, rep, T); sched = ic.own_schedule(delays)
                counts_full = int(sched["counts"].sum())
                arrivals_all = int(sched["counts"][:1088].sum())
                arrivals_timed = int(sched["counts"][64:1088].sum())
                expected_host_bytes = 1088 * 600 * 4 + arrivals_all * 2048 * 4
                # independent max pending count over t=0..1087
                max_pend = 0
                for t in range(1088):
                    cntp = 0
                    for s in range(max(0, t - 8), t + 1):
                        ds = int(delays[s])
                        if ds > 0 and s + ds > t:
                            cntp += 1
                    if cntp > max_pend:
                        max_pend = cntp
                for arm in BENCH_ARMS:
                    key = f"{reg}__{arm}"
                    if key not in z.files:
                        bench_ok = False; bench_bad.append(f"missing npz {key}"); continue
                    lat = np.asarray(z[key], dtype=np.float64)
                    if lat.shape != (1024,):
                        bench_ok = False; bench_bad.append(f"lat len {key}")
                    bm = bd["arms"][reg][arm]
                    q = ic.own_quantiles_ms(lat)
                    for mk in ("mean_ms", "p50_ms", "p95_ms", "p99_ms"):
                        g, e = q[mk], bm.get(mk)
                        if not plain_close(g, e):
                            bench_ok = False
                            if len(bench_bad) < 8: bench_bad.append(f"{mk} {key} {g} {e}")
                        if e is not None: bench_max = max(bench_max, abs(g - float(e)))
                    thr = float(1024.0 / max(float(np.sum(lat)), 1e-12))
                    if not plain_close(thr, bm.get("throughput_updates_per_sec")):
                        bench_ok = False; bench_bad.append(f"throughput {key}")
                    bench_max = max(bench_max, abs(thr - float(bm.get("throughput_updates_per_sec", 0.0))))
                    base = "M5" if arm == "bounded_M5" else "R2" if arm == "bounded_R2" else arm
                    pbytes = ic.PARAM_COUNTS[base] * 4
                    if int(bm.get("parameter_bytes", -1)) != pbytes:
                        bench_ok = False; bench_bad.append(f"param bytes {key}")
                    if int(bm.get("host_feature_bytes_read", -1)) != expected_host_bytes:
                        bench_ok = False; bench_bad.append(f"host bytes {key}")
                    if not plain_close(expected_host_bytes / 1088.0, bm.get("host_feature_bytes_per_update")):
                        bench_ok = False; bench_bad.append(f"host bytes/upd {key}")
                    if int(bm.get("arrival_event_count_timed", -1)) != arrivals_timed or int(bm.get("visual_rows_read_timed", -1)) != arrivals_timed:
                        bench_ok = False; bench_bad.append(f"arrival count {key}")
                    # cache overhead fields
                    if arm in ("M4", "R3"):
                        exp_an, exp_meas, exp_pend = 0, 0, 0
                    elif arm in ("M5", "R2"):
                        exp_an = ic.ONLINE_CACHE_OVERHEAD_BYTES
                        exp_meas = max_pend * ic.PENDING_ENTRY_BYTES
                        exp_pend = max_pend
                    else:
                        exp_an = ic.BOUNDED_CACHE_OVERHEAD_BYTES
                        exp_meas = ic.BOUNDED_FIXED_MEASURED_BYTES + max_pend * ic.PENDING_ENTRY_BYTES
                        exp_pend = max_pend
                    for field, expv in (("cache_overhead_bytes_analytic", exp_an),
                                        ("cache_overhead_bytes_measured", exp_meas),
                                        ("max_pending_cache_entries_observed", exp_pend)):
                        if int(bm.get(field, -999)) != int(expv):
                            bench_ok = False
                            if len(bench_bad) < 8: bench_bad.append(f"{field} {key} {bm.get(field)} vs {expv}")
                    # parity fields
                    if int(bm.get("stream_vs_vectorized_first256_violations", -1)) != 0:
                        bench_ok = False; bench_bad.append(f"parity viol {key}")
                    ma = float(bm.get("stream_vs_vectorized_first256_max_abs", 1e9))
                    if not math.isfinite(ma) or ma > 1e-4:
                        bench_ok = False; bench_bad.append(f"parity max {key} {ma}")
                    if arm in ("bounded_M5", "bounded_R2"):
                        if int(bm.get("bounded_vs_online_stream_first256_violations", -1)) != 0:
                            bench_ok = False; bench_bad.append(f"bounded parity viol {key}")
                        if not math.isfinite(float(bm.get("bounded_vs_online_stream_first256_max_abs", 1e9))):
                            bench_ok = False
                        rkey = f"{reg}__{arm}__replayed_rows"
                        if rkey not in z.files:
                            bench_ok = False; bench_bad.append(f"missing replay rows {rkey}"); rc = np.zeros(0)
                        else:
                            rc = np.asarray(z[rkey], dtype=np.int64)
                        if rc.shape != (1024,) or int(rc.min()) < 1 or int(rc.max()) > 9:
                            bench_ok = False; bench_bad.append(f"bad replay rows {rkey}")
                        dist = {str(k): int(np.count_nonzero(rc == k)) for k in range(1, 10)}
                        checks = {
                            "replayed_rows_timed_total": int(rc.sum()),
                            "replayed_rows_timed_mean": float(rc.mean()),
                            "replayed_rows_timed_min": int(rc.min()),
                            "replayed_rows_timed_max": int(rc.max()),
                        }
                        for field, expv in checks.items():
                            if not plain_close(expv, bm.get(field)):
                                bench_ok = False; bench_bad.append(f"{field} {key}")
                        if bm.get("replayed_rows_timed_distribution") != dist:
                            bench_ok = False; bench_bad.append(f"replay dist {key}")
                        if int(bm.get("cache_overhead_bytes_fixed_tensors", -1)) != ic.BOUNDED_FIXED_MEASURED_BYTES:
                            bench_ok = False; bench_bad.append(f"bounded fixed bytes {key}")
                        online_m = float(bd["arms"][reg][base]["mean_ms"])
                        online_t = float(bd["arms"][reg][base]["throughput_updates_per_sec"])
                        ratio = q["mean_ms"] / max(online_m, 1e-12)
                        tratio = thr / max(online_t, 1e-12)
                        for field, expv in (("bounded_vs_online_latency_ratio", ratio),
                                            ("bounded_vs_online_throughput_ratio", tratio)):
                            if not plain_close(expv, bm.get(field)):
                                bench_ok = False; bench_bad.append(f"{field} {key}")
                            bench_max = max(bench_max, abs(expv - float(bm.get(field, 0.0))))
                        op = bd.get("optimized_replay", {}).get(reg, {}).get(base)
                        if op is None:
                            bench_ok = False; bench_bad.append(f"missing op {reg} {base}")
                        else:
                            for field, expv in (
                                    ("online_mean_ms", online_m),
                                    ("bounded_mean_ms", q["mean_ms"]),
                                    ("latency_ratio_bounded_over_online", ratio),
                                    ("throughput_ratio_bounded_over_online", tratio),
                                    ("replayed_rows_timed_mean", float(rc.mean())),
                                    ("replayed_rows_timed_max", int(rc.max())),
                                    ("cache_overhead_bytes_analytic", exp_an),
                                    ("cache_overhead_bytes_measured", exp_meas),
                                    ("max_pending_cache_entries_observed", exp_pend)):
                                if not plain_close(expv, op.get(field)):
                                    bench_ok = False; bench_bad.append(f"op.{field} {reg} {base}")
                            if int(op.get("replayed_rows_timed_total", -1)) != int(rc.sum()) or op.get("no_full_prefix_only_speed_claim") is not True:
                                bench_ok = False; bench_bad.append(f"op counts/flag {reg} {base}")
                    # correction cost for M5/R2
                    if arm in ("M5", "R2"):
                        nkey = f"{reg}__{arm}__noarrival"
                        if nkey not in z.files:
                            bench_ok = False; bench_bad.append(f"missing noarrival {nkey}"); continue
                        na = np.asarray(z[nkey], dtype=np.float64)
                        if na.shape != (1024,):
                            bench_ok = False; bench_bad.append(f"noarr len {nkey}")
                        fms = lat * 1000.0; nms = na * 1000.0
                        paired = fms - nms
                        exp_cc = {
                            "correction_cost_mean_ms": float(np.mean(fms) - np.mean(nms)),
                            "correction_cost_p50_ms": float(np.percentile(fms, 50, method="linear") - np.percentile(nms, 50, method="linear")),
                            "correction_cost_paired_mean_ms": float(np.mean(paired)),
                            "correction_cost_paired_p50_ms": float(np.percentile(paired, 50, method="linear")),
                            "noarrival_mean_ms": float(np.mean(nms)),
                            "noarrival_p50_ms": float(np.percentile(nms, 50, method="linear")),
                            "noarrival_p95_ms": float(np.percentile(nms, 95, method="linear")),
                            "noarrival_p99_ms": float(np.percentile(nms, 99, method="linear")),
                        }
                        if bm.get("correction_cost_applicable") is not True:
                            bench_ok = False; bench_bad.append(f"corr applicable {key}")
                        for field, expv in exp_cc.items():
                            if not plain_close(expv, bm.get(field)):
                                bench_ok = False
                                if len(bench_bad) < 8: bench_bad.append(f"{field} {key} {bm.get(field)} vs {expv}")
                            if bm.get(field) is not None:
                                bench_max = max(bench_max, abs(expv - float(bm[field])))
                        if not plain_close(float(1024.0 / max(float(np.sum(na)), 1e-12)), bm.get("noarrival_throughput_updates_per_sec")):
                            bench_ok = False; bench_bad.append(f"noarrival throughput {key}")
                    else:
                        if bm.get("correction_cost_applicable") is not False or bm.get("correction_cost_mean_ms") is not None or bm.get("correction_cost_p50_ms") is not None:
                            bench_ok = False; bench_bad.append(f"corr NA {key}")
                        if f"{reg}__{arm}__noarrival" in z.files:
                            bench_ok = False; bench_bad.append(f"unexpected noarrival {key}")
            bench_tasks += 1
            del z
    diary.recmax("benchmark_reconstruction", bench_max)
    diary.check("benchmark_quantiles_throughput_memory_cache_replayed_correction_recompute",
                bench_ok, bench_bad[:6] or f"tasks={bench_tasks} max={bench_max:.3e}")

    # ---- 10. Public aggregate reconstruction from private artifacts
    pub_path = os.path.join(ic.PUBLIC, "PB_ASY1R_RESULTS.json")
    pub = json.load(open(pub_path, encoding="utf-8"))
    agg_ok = True; agg_bad = []
    # basic top-level fields
    for k, expv in (("schema", "cmj-pbasy1r-results-v1"), ("protocol_sha256", ic.PROTOCOL_SHA),
                    ("base_head", "1fb117fe773365cd1df9ad3007837528ac4c85db"),
                    ("primary_metric", "participant-mean 19-class Macro-F1"),
                    ("primary_regime", "fixed4"), ("arms_all", ic.ARMS)):
        if not compare_numbers(diary, pub.get(k), expv, f"pub.{k}", bad=agg_bad):
            agg_ok = False
    if pub.get("regimes") != ic.REGIMES:
        agg_ok = False; agg_bad.append("regimes")
    if pub.get("applicable_arms_by_regime") != {reg: [a for a in ic.ARMS if reg in ic.ARM_REGIMES[a]] for reg in ic.REGIMES}:
        agg_ok = False; agg_bad.append("applicable arms")
    # arm metadata / training costs
    for arm in ic.ARMS:
        am = pub.get("arm_metadata", {}).get(arm, {})
        if int(am.get("parameter_count", -1)) != ic.PARAM_COUNTS[arm] or int(am.get("parameter_bytes", -1)) != ic.PARAM_COUNTS[arm] * 4 or am.get("eligible_regimes") != list(ic.ARM_REGIMES[arm]):
            agg_ok = False; agg_bad.append(f"arm_metadata {arm}")
        if arm in ic.OLD_ARM_METHOD:
            tcost = rec_doc["training_costs"][str(ic.OLD_ARM_METHOD[arm])]
        else:
            el = []; up = []
            for rr in range(4):
                for ss in ic.SEEDS:
                    meta = json.load(open(os.path.join(ic.PRIVATE, "checkpoints", f"{arm}_rotation{rr}_seed{ss}_meta.json"), encoding="utf-8"))
                    el.append(float(meta["elapsed_seconds"])); up.append(int(meta["updates"]))
            tcost = {"parameter_count": ic.PARAM_COUNTS[arm], "n_runs": len(el),
                     "elapsed_seconds_mean": float(np.mean(el)), "elapsed_seconds_min": float(np.min(el)),
                     "elapsed_seconds_max": float(np.max(el)), "elapsed_seconds_total": float(np.sum(el)),
                     "updates_total": int(np.sum(up)),
                     "updates_per_run_mean": float(np.mean(up)),
                     "updates_per_run_min": int(np.min(up)),
                     "updates_per_run_max": int(np.max(up))}
        tc = pub.get("training_costs", {}).get(arm, {})
        for k, v in tcost.items():
            if not compare_numbers(diary, tc.get(k), v, f"pub.training_costs.{arm}.{k}", bad=agg_bad):
                agg_ok = False
    # historical parity embedded check
    if pub.get("historical_parity", {}).get("status") != "VERIFIED":
        agg_ok = False; agg_bad.append("historical parity status")
    # helper recompute for each regime
    def recompute_pvals(reg):
        arms_reg = [a for a in ic.ARMS if reg in ic.ARM_REGIMES[a]]
        raw = {a: {p: {m: [] for m in METRICS_ORDER} for p in ALL_PARTS} for a in arms_reg}
        for r in range(4):
            eval_ids = sorted(ic.GROUPS[f"G{r}"], key=ic.pnum)
            for seed in ic.SEEDS:
                doc = new_evals[(r, seed, reg)]
                for p in eval_ids:
                    for arm in ("M2", "M3", "M4", "M5"):
                        md = rec_doc["metrics"][str(r)][str(seed)][reg][p][str(ic.OLD_ARM_METHOD[arm])]
                        for mk in PERF_METRICS: raw[arm][p][mk].append(float(md[mk]) if md.get(mk) is not None else None)
                    pd = doc["per_participant"][p]
                    for arm in ("R1", "R2", "R3", "R4", "R5", "R6"):
                        if arm not in pd: continue
                        for mk in PERF_METRICS:
                            v = pd[arm].get(mk); raw[arm][p][mk].append(float(v) if v is not None else None)
                bd = bench_docs[(r, seed)]
                for arm in ("M4", "R3", "M5", "R2"):
                    barm = arm
                    bm = bd["arms"][reg][barm]
                    for mk, bk in BENCH_MAP.items():
                        v = bm.get(bk)
                        v = float(v) if v is not None else None
                        for p in eval_ids: raw[arm][p][mk].append(v)
        pvals = {}
        for arm in arms_reg:
            pvals[arm] = {}
            for p in ALL_PARTS:
                pvals[arm][p] = {}
                for mk in METRICS_ORDER:
                    vs = [x for x in raw[arm][p][mk] if x is not None]
                    pvals[arm][p][mk] = float(np.mean(vs)) if vs else None
        return arms_reg, pvals

    def summarize_vals(vals):
        arr = [x for x in vals if x is not None]
        if not arr: return None
        v = np.asarray(arr, dtype=np.float64)
        out = {"n_participants": int(len(arr)), "mean": float(np.mean(v)), "median": float(np.median(v)),
               "min": float(np.min(v)), "max": float(np.max(v))}
        if len(arr) == len(vals):
            lo, hi = ic.own_bootstrap_ci(v, idx); out["ci95_low"] = lo; out["ci95_high"] = hi
        else:
            out["ci95_low"] = None; out["ci95_high"] = None
        return out

    def paired_vals(va, vb):
        diffs = [float(a) - float(b) for a, b in zip(va, vb) if a is not None and b is not None]
        n = len(diffs)
        if n == 0: return None
        d = np.asarray(diffs, dtype=np.float64)
        pos = int(np.count_nonzero(d > 0)); neg = int(np.count_nonzero(d < 0)); zero = int(np.count_nonzero(d == 0))
        out = {"n_pairs": n, "mean_difference": float(np.mean(d)), "median_difference": float(np.median(d)),
               "positive_count": pos, "negative_count": neg, "zero_count": zero,
               "positive_fraction": float(pos / n), "negative_fraction": float(neg / n), "zero_fraction": float(zero / n),
               "anonymous_sorted_paired_deltas": [float(x) for x in np.sort(d)]}
        if n == len(va):
            lo, hi = ic.own_bootstrap_ci(d, idx); out["ci95_low"] = lo; out["ci95_high"] = hi
        else:
            out["ci95_low"] = None; out["ci95_high"] = None
        return out

    def sign_adj(stats, sign):
        if stats is None: return None
        out = dict(stats)
        for k in ("mean_difference", "median_difference"):
            out[k] = float(sign * stats[k])
        for k in ("ci95_low", "ci95_high"):
            out[k] = float(sign * stats[k]) if stats.get(k) is not None else None
        if sign < 0:
            out["positive_count"], out["negative_count"] = stats["negative_count"], stats["positive_count"]
            out["positive_fraction"], out["negative_fraction"] = stats["negative_fraction"], stats["positive_fraction"]
            out["anonymous_sorted_paired_deltas"] = [float(-x) for x in reversed(stats["anonymous_sorted_paired_deltas"])]
        return out

    def run_sum(vals):
        v = [float(x) for x in vals if x is not None]
        if not v: return None
        a = np.asarray(v, dtype=np.float64)
        return {"n_runs": int(a.size), "mean": float(np.mean(a)), "median": float(np.median(a)),
                "min": float(np.min(a)), "max": float(np.max(a))}

    def run_pair(va, vb):
        pairs = [(float(a), float(b)) for a, b in zip(va, vb) if a is not None and b is not None]
        if not pairs: return None
        d = np.asarray([a - b for a, b in pairs], dtype=np.float64)
        return {"n_pairs": int(d.size), "mean_difference": float(np.mean(d)), "median_difference": float(np.median(d)),
                "positive_count": int(np.count_nonzero(d > 0)), "negative_count": int(np.count_nonzero(d < 0)),
                "zero_count": int(np.count_nonzero(d == 0)),
                "anonymous_sorted_paired_deltas": [float(x) for x in np.sort(d)]}

    recomputed_requested = {k: {} for k in REQUESTED_MAP}
    recomputed_bench = {}
    for reg in ic.REGIMES:
        arms_reg, pvals = recompute_pvals(reg)
        Rpub = pub["regime_results"][reg]
        if Rpub.get("applicable_arms") != arms_reg or int(Rpub.get("participants_total", -1)) != 17:
            agg_ok = False; agg_bad.append(f"regime meta {reg}")
        # arms summaries
        pub_arms = Rpub.get("arms", {})
        if set(pub_arms.keys()) != set(arms_reg):
            agg_ok = False; agg_bad.append(f"arms keys {reg}")
        for arm in arms_reg:
            S_exp = {}
            for mk in METRICS_ORDER:
                vals = [pvals[arm][p][mk] for p in ALL_PARTS]
                sm = summarize_vals(vals)
                if sm is not None: S_exp[mk] = sm
            if not compare_numbers(diary, pub_arms.get(arm, {}).get("metrics"), S_exp, f"pub.{reg}.arms.{arm}.metrics", bad=agg_bad):
                agg_ok = False
            if pub_arms.get(arm, {}).get("method_name") != pub.get("arm_metadata", {}).get(arm, {}).get("method_name"):
                agg_ok = False
            if int(pub_arms.get(arm, {}).get("parameter_count", -1)) != ic.PARAM_COUNTS[arm]:
                agg_ok = False
        # pairwise
        pw_pub = Rpub.get("pairwise_contrasts", {})
        exp_pair_keys = set()
        for i, a in enumerate(arms_reg):
            for b in arms_reg[i + 1:]:
                key = f"{a}_vs_{b}"; exp_pair_keys.add(key)
                pr_exp = {}
                for mk in METRICS_ORDER:
                    pr = paired_vals([pvals[a][p][mk] for p in ALL_PARTS], [pvals[b][p][mk] for p in ALL_PARTS])
                    if pr is not None:
                        pr["paired_key"] = key; pr_exp[mk] = pr
                if pr_exp:
                    if not compare_numbers(diary, pw_pub.get(key), pr_exp, f"pub.{reg}.pw.{key}", bad=agg_bad):
                        agg_ok = False
        if set(pw_pub.keys()) != exp_pair_keys:
            agg_ok = False; agg_bad.append(f"pair keys {reg}")
        # requested contrasts
        req_pub = Rpub.get("requested_contrasts", {})
        req_exp = {}
        for req, (A, B) in REQUESTED_MAP.items():
            if A not in arms_reg or B not in arms_reg: continue
            if f"{A}_vs_{B}" in pw_pub:
                stats = {mk: sign_adj(v, 1.0) for mk, v in pw_pub[f"{A}_vs_{B}"].items()}
            elif f"{B}_vs_{A}" in pw_pub:
                stats = {mk: sign_adj(v, -1.0) for mk, v in pw_pub[f"{B}_vs_{A}"].items()}
            else:
                stats = {}
            if stats:
                for mk, v in stats.items():
                    if isinstance(v, dict): v["paired_key"] = f"{A}_vs_{B}" if f"{A}_vs_{B}" in pw_pub else f"{B}_vs_{A}"
                req_exp[req] = stats; recomputed_requested[req][reg] = stats
        if not compare_numbers(diary, req_pub, req_exp, f"pub.{reg}.requested", bad=agg_bad):
            agg_ok = False
        # benchmark run-level summaries
        bench_runs = {barm: {mk: [] for mk in BENCH_RUN_FIELDS} for barm in BENCH_ARMS}
        replay_dist = {barm: {} for barm in ("bounded_M5", "bounded_R2")}
        for rr in range(4):
            for ss in ic.SEEDS:
                bd = bench_docs[(rr, ss)]
                for barm in BENCH_ARMS:
                    bm = bd["arms"][reg][barm]
                    for mk in BENCH_RUN_FIELDS:
                        v = bm.get(mk); bench_runs[barm][mk].append(float(v) if v is not None else None)
                    if barm in replay_dist:
                        for k, cnt in bm.get("replayed_rows_timed_distribution", {}).items():
                            replay_dist[barm][str(k)] = int(replay_dist[barm].get(str(k), 0) + int(cnt))
        bench_sum_exp = {}
        for barm in BENCH_ARMS:
            ms = {}
            for mk in BENCH_RUN_FIELDS:
                rs = run_sum(bench_runs[barm][mk])
                if rs is not None: ms[mk] = rs
            if barm in replay_dist:
                ms["replayed_rows_timed_distribution_total"] = replay_dist[barm]
            bench_sum_exp[barm] = ms
        recomputed_bench[reg] = bench_sum_exp
        if not compare_numbers(diary, Rpub.get("benchmark_runs_summary"), bench_sum_exp, f"pub.{reg}.bench", bad=agg_bad):
            agg_ok = False
        bench_pair_exp = {}
        for barm, base in (("bounded_M5", "M5"), ("bounded_R2", "R2")):
            pr = {}
            for mk in ("mean_ms", "throughput_updates_per_sec", "peak_cuda_allocated_bytes",
                       "cache_overhead_bytes_analytic", "cache_overhead_bytes_measured",
                       "host_feature_bytes_per_update"):
                rp = run_pair(bench_runs[barm][mk], bench_runs[base][mk])
                if rp is not None: pr[mk] = rp
            bench_pair_exp[f"{barm}_vs_{base}"] = pr
        if not compare_numbers(diary, Rpub.get("benchmark_run_pairwise"), bench_pair_exp, f"pub.{reg}.bench_pair", bad=agg_bad):
            agg_ok = False
        # optimized replay section
        opt_exp = {}
        for base in ("M5", "R2"):
            barm = f"bounded_{base}"
            ms_online = bench_sum_exp[base]; ms_b = bench_sum_exp[barm]
            opt_exp[base] = {
                "online_mean_ms": ms_online.get("mean_ms"),
                "bounded_mean_ms": ms_b.get("mean_ms"),
                "online_p50_ms": ms_online.get("p50_ms"),
                "bounded_p50_ms": ms_b.get("p50_ms"),
                "online_p95_ms": ms_online.get("p95_ms"),
                "bounded_p95_ms": ms_b.get("p95_ms"),
                "online_p99_ms": ms_online.get("p99_ms"),
                "bounded_p99_ms": ms_b.get("p99_ms"),
                "latency_ratio_bounded_over_online": ms_b.get("bounded_vs_online_latency_ratio"),
                "throughput_ratio_bounded_over_online": ms_b.get("bounded_vs_online_throughput_ratio"),
                "replayed_rows_timed_mean": ms_b.get("replayed_rows_timed_mean"),
                "replayed_rows_timed_max": ms_b.get("replayed_rows_timed_max"),
                "replayed_rows_timed_distribution_total": replay_dist[barm],
                "max_pending_cache_entries_observed": ms_b.get("max_pending_cache_entries_observed"),
                "cache_overhead_bytes_analytic": ms_b.get("cache_overhead_bytes_analytic"),
                "cache_overhead_bytes_measured": ms_b.get("cache_overhead_bytes_measured"),
                "online_correction_cost_mean_ms": ms_online.get("correction_cost_mean_ms"),
                "online_correction_cost_p50_ms": ms_online.get("correction_cost_p50_ms"),
                "no_full_prefix_only_speed_claim": True,
            }
        if not compare_numbers(diary, Rpub.get("optimized_replay"), opt_exp, f"pub.{reg}.optimized_replay", bad=agg_bad):
            agg_ok = False
    # primary / secondary contrast top-level
    prim_exp = {"fixed4": {"primary_arms": {
        "R2-M4": recomputed_requested["R2-M4"].get("fixed4"),
        "R2-R3": recomputed_requested["R2-R3"].get("fixed4")}}}
    if not compare_numbers(diary, pub.get("primary_contrasts"), prim_exp, "pub.primary_contrasts", bad=agg_bad):
        agg_ok = False
    sec_exp = {k: recomputed_requested[k] for k in ("R2-M5", "R2-R1", "R1-M5", "R5-R6", "R4-R6",
                                                    "M5-R4", "R2-R5", "M4-R6")}
    sec_exp["R2-R3_all_regimes"] = recomputed_requested["R2-R3"]
    sec_exp["R2-M4_all_regimes"] = recomputed_requested["R2-M4"]
    if not compare_numbers(diary, pub.get("secondary_contrasts"), sec_exp, "pub.secondary_contrasts", bad=agg_bad):
        agg_ok = False
    opt_by_reg = {reg: pub["regime_results"][reg]["optimized_replay"] for reg in ic.REGIMES}
    if not compare_numbers(diary, pub.get("optimized_replay_by_regime"), opt_by_reg, "pub.optimized_replay_by_regime", bad=agg_bad):
        agg_ok = False
    diary.check("public_aggregates_CIs_counts_paired_bootstrap_reconstruction",
                agg_ok, agg_bad[:6] or "all arm/pairwise/requested/benchmark/optimized fields within 1e-10")

    # ---- 11. CSV consistency and privacy
    csv_path = os.path.join(ic.PUBLIC, "CMJ_PBASY1R_COMPARISON_TABLE.csv")
    csv_ok = os.path.isfile(csv_path) and os.path.isfile(pub_path)
    csv_bad = []; csv_rows = 0
    if csv_ok:
        with open(csv_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        seen = set()
        for row in rows:
            csv_rows += 1
            reg = row["regime"]; arm = row["arm"]; mk = row["metric"]
            key = (reg, arm, mk)
            if key in seen:
                csv_ok = False; csv_bad.append(f"duplicate {key}")
            seen.add(key)
            R = pub["regime_results"][reg]
            if arm in ic.ARMS:
                if arm not in R["applicable_arms"]:
                    csv_ok = False; csv_bad.append(f"arm not applicable {key}"); continue
                st = R["arms"][arm]["metrics"].get(mk)
                if st is None:
                    csv_ok = False; csv_bad.append(f"missing summary {key}"); continue
                for cf, sk in (("mean", "mean"), ("median", "median"), ("min", "min"), ("max", "max"),
                               ("ci95_low", "ci95_low"), ("ci95_high", "ci95_high"), ("n_participants", "n_participants")):
                    gv = row[cf]
                    ev = st.get(sk)
                    if ev is None:
                        if gv not in ("", "None"): csv_ok = False
                    elif not plain_close(float(gv), float(ev)):
                        csv_ok = False
                        if len(csv_bad) < 8: csv_bad.append(f"csv {cf} {key}")
                # contrast vs M4
                if arm == "M4":
                    exp_pr = {"mean_difference": 0.0, "median_difference": 0.0, "ci95_low": 0.0, "ci95_high": 0.0,
                              "positive_count": 0, "negative_count": 0, "zero_count": 17, "n_pairs": 17}
                else:
                    if f"{arm}_vs_M4" in R["pairwise_contrasts"]:
                        rawpr = R["pairwise_contrasts"][f"{arm}_vs_M4"].get(mk)
                        exp_pr = sign_adj(rawpr, 1.0) if rawpr is not None else {}
                    elif f"M4_vs_{arm}" in R["pairwise_contrasts"]:
                        rawpr = R["pairwise_contrasts"][f"M4_vs_{arm}"].get(mk)
                        exp_pr = sign_adj(rawpr, -1.0) if rawpr is not None else {}
                    else:
                        exp_pr = {}
                if row["contrast_arm"] != "M4":
                    csv_ok = False
                for cf, pk in (("contrast_mean_difference", "mean_difference"),
                               ("contrast_median_difference", "median_difference"),
                               ("contrast_ci95_low", "ci95_low"), ("contrast_ci95_high", "ci95_high"),
                               ("contrast_positive_count", "positive_count"),
                               ("contrast_negative_count", "negative_count"),
                               ("contrast_zero_count", "zero_count"),
                               ("contrast_n_pairs", "n_pairs")):
                    gv = row[cf]; ev = exp_pr.get(pk)
                    if ev is None:
                        if gv not in ("", "None"): csv_ok = False
                    elif not plain_close(float(gv), float(ev)):
                        csv_ok = False
                        if len(csv_bad) < 8: csv_bad.append(f"csv {cf} {key} {gv} vs {ev}")
            elif arm in ("bounded_M5", "bounded_R2"):
                base = "M5" if arm == "bounded_M5" else "R2"
                bs = R["benchmark_runs_summary"][arm]
                st = bs.get(mk)
                if st is None:
                    csv_ok = False; csv_bad.append(f"missing bounded summary {key}"); continue
                for cf, sk in (("mean", "mean"), ("median", "median"), ("min", "min"), ("max", "max")):
                    if not plain_close(float(row[cf]), float(st[sk])):
                        csv_ok = False
                if row["contrast_arm"] != base:
                    csv_ok = False
                for cf in ("contrast_mean_difference", "contrast_median_difference", "contrast_ci95_low",
                           "contrast_ci95_high", "contrast_positive_count", "contrast_negative_count",
                           "contrast_zero_count", "contrast_n_pairs"):
                    if row[cf] not in ("", "None"):
                        csv_ok = False
            else:
                csv_ok = False; csv_bad.append(f"unknown arm {arm}")
        # expected row count derived from results JSON
        exp_n = 0
        for reg in ic.REGIMES:
            R = pub["regime_results"][reg]
            for arm in R["applicable_arms"]:
                exp_n += len(R["arms"][arm]["metrics"])
            for barm in ("bounded_M5", "bounded_R2"):
                exp_n += sum(1 for mk in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "throughput_updates_per_sec",
                                          "peak_cuda_allocated_bytes", "cache_overhead_bytes_analytic",
                                          "cache_overhead_bytes_measured", "replayed_rows_timed_mean",
                                          "replayed_rows_timed_max", "bounded_vs_online_latency_ratio")
                             if mk in R["benchmark_runs_summary"][barm])
        if csv_rows != exp_n:
            csv_ok = False; csv_bad.append(f"row count {csv_rows} != {exp_n}")
    # privacy checks
    pub_text = open(pub_path, encoding="utf-8").read() if os.path.isfile(pub_path) else ""
    csv_text = open(csv_path, encoding="utf-8").read() if os.path.isfile(csv_path) else ""
    privacy_ok = ("sbj_" not in pub_text and "sbj_" not in csv_text
                  and "/panfs/" not in pub_text and "/panfs/" not in csv_text)
    diary.check("comparison_csv_and_privacy_consistency",
                csv_ok and privacy_ok, csv_bad[:6] or f"rows={csv_rows} privacy_ok={privacy_ok}")

    # ---- 12. Required receipts present and consistent
    rc_ok = True; rc_bad = []
    pre = json.load(open(os.path.join(ic.PUBLIC, "pbasy1r", "CMJ_PBASY1R_PRECHECK_RECEIPT.json"), encoding="utf-8"))
    if pre.get("status") != "PASSED" or pre.get("protocol_sha256") != ic.PROTOCOL_SHA:
        rc_ok = False; rc_bad.append("precheck receipt")
    if hist_receipt.get("status") != "VERIFIED" or hist_receipt.get("protocol_sha256") != ic.PROTOCOL_SHA:
        rc_ok = False; rc_bad.append("historical receipt")
    prof = json.load(open(os.path.join(ic.PUBLIC, "pbasy1r", "CMJ_PBASY1R_PROFILE_RECEIPT.json"), encoding="utf-8"))
    if prof.get("protocol_sha256") != ic.PROTOCOL_SHA or prof.get("projection_within_limits") is not True:
        rc_ok = False; rc_bad.append("profile receipt")
    diary.check("receipts_present_precheck_historical_profile", rc_ok, rc_bad or "all present/consistent")

    elapsed = time.time() - t0
    passed = sum(1 for c in diary.checks if c["passed"])
    receipt = {
        "schema": "cmj-pbasy1r-independent-verification-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": ic.PROTOCOL_SHA,
        "checker_imports_production": False,
        "status": "VERIFIED" if not diary.failures else "FAILED",
        "checks_total": len(diary.checks), "checks_passed": passed,
        "failure_count": len(diary.failures), "failures": diary.failures,
        "checks": diary.checks,
        "max_errors": diary.max_errors,
        "coverage": {
            "arms": len(ARMS), "rotations": 4, "seeds": len(ic.SEEDS), "regimes": len(ic.REGIMES),
            "representative_trajectories": rep_count,
            "bounded_replay_trajectories_M5_R2": bp_count,
            "literal_replay_deadline_checks": lit_checks,
            "new_eval_metric_reconstructions": ev_entries,
            "historical_metric_reconstructions": hist_entries,
            "old_checkpoints_verified": n_old, "new_checkpoints_verified": n_new,
            "benchmark_tasks": bench_tasks,
            "checkpoint_count": n_old + n_new,
        },
        "elapsed_seconds": float(elapsed), "device": str(device),
    }
    out = os.path.join(ic.PUBLIC, "pbasy1r", "CMJ_PBASY1R_INDEPENDENT_VERIFICATION_RECEIPT.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2); f.write("\n")
    priv_dir = os.path.join(ic.PRIVATE, "verification")
    os.makedirs(priv_dir, exist_ok=True)
    with open(os.path.join(priv_dir, "pbasy1r_checker_details.json"), "w", encoding="utf-8") as f:
        json.dump({"checks": diary.checks, "max_errors": diary.max_errors,
                   "failures": diary.failures}, f, indent=2)
    print(json.dumps({"status": receipt["status"], "checks_passed": passed,
                      "checks_total": len(diary.checks), "failure_count": len(diary.failures),
                      "elapsed_seconds": elapsed, "max_errors": diary.max_errors,
                      "failures_preview": diary.failures[:6]}, indent=2), flush=True)
    if diary.failures:
        sys.exit(1)


if __name__ == "__main__":
    main()

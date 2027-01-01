#!/usr/bin/env python3
"""Synthetic correctness tests for PB-NEURO-1A production/verifier logic (no real data)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import pbneuro1a_common as C  # noqa: E402
import pbneuro1a_verify as V  # noqa: E402


def test_param_counts():
    assert C.model_param_count("E") == 645
    assert C.model_param_count("C") == 2565
    assert C.model_param_count("H") == 3925
    assert C.model_param_count("F") == 7765
    assert C.model_param_count("S") == C.model_param_count("M") == 107677
    return {"E": C.model_param_count("E"), "C": C.model_param_count("C"),
            "H": C.model_param_count("H"), "F": C.model_param_count("F"),
            "S": C.model_param_count("S"), "M": C.model_param_count("M")}


def test_history_and_prefix():
    rng = np.random.Generator(np.random.PCG64(7))
    x = rng.standard_normal((20, 4, 128)).astype(np.float32)
    disc = np.zeros((20, 4), dtype=np.uint8)
    disc[8, 0] = 1
    disc[15, 2:] = 1
    off = np.array([0, 20], dtype=np.int64)
    fc = C.build_history_features(x, disc, off)
    fv = V.build_history_independent(x, disc.astype(bool), off)
    assert np.array_equal(fc["counts"], fv["counts"])
    assert np.array_equal(fc["masks"], fv["masks"])
    assert np.max(np.abs(fc["summaries"] - fv["summaries"])) == 0.0
    # known counts
    assert fc["counts"][1, 0].tolist() == [1, 0]
    assert fc["counts"][3, 0].tolist() == [2, 1]
    assert fc["counts"][4, 0].tolist() == [2, 2]
    assert np.all(fc["counts"][8, 0] == 0)
    assert np.any(fc["counts"][8, 1:] > 0)
    assert fc["counts"][9, 0].tolist() == [1, 0]
    # prefix and future perturbation
    for k in (1, 2, 3, 9, 11, 19):
        fp = C.build_history_features(x[:k], disc[:k], np.array([0, k], dtype=np.int64))
        assert np.max(np.abs(fp["summaries"] - fc["summaries"][:k])) < 1e-6
        assert np.array_equal(fp["counts"], fc["counts"][:k])
        xm = x.copy()
        xm[k:] += rng.standard_normal(xm[k:].shape).astype(np.float32)
        fm = C.build_history_features(xm, disc, off)
        assert np.max(np.abs(fm["summaries"][:k] - fc["summaries"][:k])) == 0.0
    return {"max_diff": float(np.max(np.abs(fc["summaries"] - fv["summaries"])))}


def test_model_forward_and_gate():
    rng = np.random.Generator(np.random.PCG64(11))
    B = 12
    cur = torch.from_numpy(rng.standard_normal((B, 512)).astype(np.float32))
    summ = torch.from_numpy(rng.standard_normal((B, 1024)).astype(np.float32))
    avail = torch.from_numpy(rng.random((B, 16)).astype(np.float32))
    eeg = cur[:, :128]
    diffs = {}
    for arm in C.LEARNED_ARMS:
        torch.manual_seed(42)
        m = C.ProbeModel(arm)
        m.eval()
        with torch.no_grad():
            out = m(cur, summ, avail, eeg)
            out_v = V.forward_state(arm, m.state_dict(), cur, summ, avail, eeg)
        diffs[arm] = float(torch.max(torch.abs(out - out_v)).item())
        assert diffs[arm] < 1e-6
    # S tie / M separate gate gradients on random input
    torch.manual_seed(42); ms = C.ProbeModel("S")
    torch.manual_seed(42); mm = C.ProbeModel("M")
    gin = torch.cat([cur, summ, avail], dim=1).requires_grad_(True)
    for m, tied in ((ms, True), (mm, False)):
        h = torch.relu(m.gate[0](gin))
        w = m.gate[2](h).reshape(B, 4, 2)
        w = torch.sigmoid(w)
        w.retain_grad()
        eff = w.mean(dim=1, keepdim=True).expand_as(w) if tied else w
        coeff = torch.arange(8, dtype=torch.float32).reshape(1, 4, 2) + 1.0
        (eff * coeff).sum().backward()
        if tied:
            assert torch.max(torch.abs(w.grad - w.grad[:, :1, :])).item() < 1e-12
        else:
            assert torch.max(torch.abs(w.grad - w.grad.mean(dim=1, keepdim=True))).item() > 1e-6
    return diffs


def test_transitions_and_metrics():
    # synthetic participant sequence with runs length 1/2 and stage changes
    y = np.array([0, 0, 1, 2, 2, 2, 3, 4, 4, 4], dtype=np.int64)
    p = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)
    on = np.arange(len(y), dtype=np.float64) * 30.0
    tc = C.match_transitions(y, p, on)
    tv = V.match_v(y, p, on)
    for k in tv:
        a, b = tc[k], tv[k]
        if isinstance(a, float) and np.isnan(a):
            assert isinstance(b, float) and np.isnan(b)
        else:
            assert a == b, (k, a, b)
    probs = np.full((len(y), 5), 0.05, dtype=np.float32)
    for i, c in enumerate(p):
        probs[i, c] = 0.8
    bun = C.subject_metrics_bundle(y, p, probs)
    bun_v = V.subject_bundle_v(y, p, probs)
    for k in ("primary_subject_macro_f1", "fixed5_subject_macro_f1", "balanced_accuracy", "accuracy", "nll"):
        assert abs(bun[k] - bun_v[k]) < 1e-12
    # P EMA reset/prefix
    rng = np.random.Generator(np.random.PCG64(3))
    pr = rng.dirichlet(np.ones(5), size=10).astype(np.float32)
    disc = np.zeros(10, dtype=bool); disc[5] = True
    off = np.array([0, 10], dtype=np.int64)
    ema = C.apply_ema(pr, off, disc, 0.5)
    ema_v = V.ema_independent(pr, off, disc, 0.5)
    assert np.max(np.abs(ema - ema_v)) < 1e-7
    assert np.allclose(ema[5], pr[5])
    # hysteresis delta=0 equals argmax
    hy = C.apply_hysteresis(pr, off, disc, 0.0)
    assert np.array_equal(hy, pr.argmax(1))
    return {"true_transitions": tc["true_transitions"], "matched": tc["matched_events"],
            "false_changes": tc["false_changes"], "run1_count": tc["run1_count"], "run2_count": tc["run2_count"]}


def test_source_stats_and_bootstrap():
    rng = np.random.Generator(np.random.PCG64(5))
    emb = rng.standard_normal((100, 4, 128)).astype(np.float32)
    m1, s1 = C.compute_source_stats(emb)
    m2, s2 = V.source_stats_independent(emb)
    assert np.max(np.abs(m1 - m2)) < 1e-12 and np.max(np.abs(s1 - s2)) < 1e-12
    z1 = C.standardize(emb, m1, s1)
    z2 = V.standardize_independent(emb, m1, s1)
    assert np.max(np.abs(z1 - z2)) == 0.0
    b1 = C.make_bootstrap_indices(20, 100, C.BOOTSTRAP_SEED)
    b2 = V.bootstrap_indices_v(20, 100, 20270101)
    assert np.array_equal(b1, b2)
    return {"stats_diff": float(np.max(np.abs(m1 - m2)))}


def main():
    out = {
        "param_counts": test_param_counts(),
        "history_prefix": test_history_and_prefix(),
        "model_gate": test_model_forward_and_gate(),
        "transitions_metrics": test_transitions_and_metrics(),
        "stats_bootstrap": test_source_stats_and_bootstrap(),
    }
    print(json.dumps(out, indent=2))
    print("ALL_SYNTHETIC_TESTS_PASSED")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Synthetic correctness tests for PB-NEURO-1B (no real data/outcomes)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import pbneuro1b_common as B  # noqa: E402
import pbneuro1a_common as A  # noqa: E402


def test_param_counts_init():
    counts = {"GRU": 143925, "TCN": 138165, "Attention": 130965, "MLP": 132613}
    got = {n: B.param_count_module(B.model_for_name(n)) for n in counts}
    assert got == counts, got
    torch.manual_seed(7)
    lin = nn.Linear(1552, 5)
    torch.manual_seed(7)
    probe = B.LinearProbe()
    assert torch.equal(lin.weight, probe.weight) and torch.equal(lin.bias, probe.bias)
    assert B.param_count_module(probe) == 7765
    return {"param_counts": got, "linear_init_parity": True}


def test_task1_features():
    rng = np.random.Generator(np.random.PCG64(1))
    N = 12
    cur = rng.standard_normal((N, 4, 128)).astype(np.float32)
    summ = rng.standard_normal((N, 4, 2, 128)).astype(np.float32)
    av = rng.random((N, 16)).astype(np.float32)
    full = B.apply_mask_features_np(cur, summ, av, [1, 1, 1, 1])
    none = B.apply_mask_features_np(cur, summ, av, [0, 0, 0, 0])
    eeg = B.apply_mask_features_np(cur, summ, av, [1, 0, 0, 0])
    noeeg = B.apply_mask_features_np(cur, summ, av, [0, 1, 1, 1])
    assert np.array_equal(none[:, 512:], np.zeros_like(none[:, 512:]))
    assert np.array_equal(eeg[:, :512], full[:, :512])
    # EEG summaries occupy first 2*128 slots of 1024 block
    assert np.array_equal(eeg[:, 512:768], full[:, 512:768])
    assert np.array_equal(eeg[:, 768:1536], np.zeros_like(eeg[:, 768:1536]))
    assert np.array_equal(noeeg[:, 512:768], np.zeros_like(noeeg[:, 512:768]))
    assert np.array_equal(noeeg[:, 768:1536], full[:, 768:1536])
    # availability slots for masked modalities zero: EEG slots 0,1,8,9
    for idx in (2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15):
        assert np.all(eeg[:, 1536 + idx] == 0)
    for idx in (0, 1, 8, 9):
        assert np.array_equal(eeg[:, 1536 + idx], full[:, 1536 + idx])
    for idx in (0, 1, 8, 9):
        assert np.all(noeeg[:, 1536 + idx] == 0)
    return {"feature_dim": int(full.shape[1])}


def test_cumulative_and_sequences():
    rng = np.random.Generator(np.random.PCG64(2))
    x = rng.standard_normal((20, 4, 128)).astype(np.float32)
    disc = np.zeros((20, 4), dtype=np.uint8)
    disc[10, 0] = 1
    off = np.array([0, 20], dtype=np.int64)
    cb = B.build_cumulative_bases(x, disc, off, ks=(1, 2, 4, 8, 16, 32))
    # epoch 0 count 0; epoch 1 K2 count 1; epoch 3 K4 count 3
    assert int(cb[2]["count"][1, 0]) == 1 and int(cb[4]["count"][3, 0]) == 3
    # discontinuity at epoch10 for EEG resets count; others keep
    assert int(cb[1]["count"][10, 0]) == 0 and int(cb[1]["count"][11, 0]) == 1
    assert int(cb[8]["count"][10, 1]) == 8
    # summary equals manual mean of available past
    assert np.allclose(cb[4]["summary"][5, 0], x[1:5, 0].mean(axis=0), atol=1e-6)
    assert np.allclose(cb[4]["summary"][3, 0], x[0:3, 0].mean(axis=0), atol=1e-6)
    # lag index/availability prefix/future on a 40-epoch synthetic recording
    x2 = np.zeros((40, 4, 128), dtype=np.float32)
    disc2 = np.zeros((40, 4), dtype=np.uint8)
    disc2[10, 0] = 1
    off2b = np.array([0, 40], dtype=np.int64)
    li, la = B.build_lag_index_availability(disc2, off2b, max_lag=32)
    assert li.shape == (40, 33) and la.shape == (40, 33, 4)
    assert np.all(la[:, -1, :] == 1)
    assert la[31, 0, :].sum() == 0
    assert la[32, 0, :].sum() == 3 and la[32, 0, 0] == 0
    assert li[32, 0] == 0
    assert li[10, -2] == 9
    assert li[5, 22] == -1  # lag10 before subject start for t=5
    # at t=10 after EEG reset, lag1 available only non-EEG modalities; t=11 can use t=10 in new segment
    assert la[10, -2, 0] == 0 and la[10, -2, 1] == 1
    assert la[11, -2, 0] == 1
    # Markov synthetic
    T = np.array([[0.8, 0.1, 0, 0, 0],
                  [0.2, 0.7, 0.1, 0, 0],
                  [0, 0.2, 0.8, 0.1, 0],
                  [0, 0, 0.1, 0.8, 0.1],
                  [0, 0, 0, 0.1, 0.9]], dtype=float)
    T = T / T.sum(axis=0, keepdims=True)
    prior = np.array([0.2, 0.1, 0.4, 0.2, 0.1])
    q = rng.dirichlet(np.ones(5), size=8).astype(np.float32)
    d = np.zeros(8, bool); d[4] = True
    off2 = np.array([0, 8], dtype=np.int64)
    filt = B.apply_markov_filter(q, T, prior, off2, d)
    assert np.max(np.abs(filt.sum(1) - 1.0)) < 1e-6
    assert np.allclose(filt[0], q[0], atol=1e-7) and np.allclose(filt[4], q[4], atol=1e-7)
    manual = T @ q[0].astype(float)
    manual = manual * (q[1].astype(float) / prior)
    manual = manual / manual.sum()
    assert np.allclose(filt[1], manual, atol=1e-7)
    # hysteresis grid matches sequential implementation for every delta
    p = rng.dirichlet(np.ones(5), size=30).astype(np.float32)
    off3 = np.array([0, 15, 30], dtype=np.int64)
    disc3 = np.zeros(30, bool); disc3[7] = True; disc3[20] = True
    deltas = (0.0, 0.1, 0.5, 0.9)
    grid = B.hysteresis_grid_predictions(p, off3, disc3, deltas)
    for i, delta in enumerate(deltas):
        seq = A.apply_hysteresis(p, off3, disc3, float(delta))
        assert np.array_equal(grid[i], seq)
    # fcr fast matches A.match_transitions
    y = rng.integers(0, 5, size=100)
    yp = rng.integers(0, 5, size=100)
    on = np.arange(100, dtype=float) * 30.0
    tr = A.match_transitions(y, yp, on)
    assert abs(B.fcr_fast_from_pred(y, yp, on) - tr["false_changes_per_hour"]) < 1e-12
    return {"cum_ok": True, "sequence_ok": True, "markov_ok": True, "hysteresis_ok": True}


def test_metrics_decomp_holm():
    y = np.array([0, 0, 1, 1, 2, 2, 2, 3, 4, 4], dtype=np.int64)
    p = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 4], dtype=np.int64)
    on = np.arange(len(y), dtype=float) * 30.0
    dec = B.transition_error_decomposition(y, p, on)
    assert dec["W->W"]["total"] == 1 and dec["W->W"]["correct"] == 1
    assert dec["W->N1"]["total"] == 1 and dec["W->N1"]["incorrect_persistence"] == 1
    assert dec["N1->N2"]["total"] == 1 and dec["N1->N2"]["incorrect_persistence"] == 1
    assert dec["N3->R"]["total"] == 1 and dec["N3->R"]["incorrect_persistence"] == 1
    assert dec["R->R"]["total"] == 1 and dec["R->R"]["correct"] == 1
    adj = B.holm_adjust({"a": 0.01, "b": 0.04, "c": 0.2})
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["b"] - 0.08) < 1e-12 and abs(adj["c"] - 0.2) < 1e-12
    pr = np.full((len(y), 5), 0.05, dtype=np.float32)
    for i, c in enumerate(p):
        pr[i, c] = 0.8
    m, cnt = B.per_participant_metrics(pr, y, np.array([0, len(y)]), on)
    assert abs(m["primary_subject_macro_f1"][0] - A.subject_metrics_bundle(y, p, pr)["primary_subject_macro_f1"]) < 1e-12
    return {"decomp_ok": True, "holm_ok": True, "metrics_ok": True}


def main():
    out = {
        "param_counts_init": test_param_counts_init(),
        "task1_features": test_task1_features(),
        "cumulative_sequences_markov_hysteresis": test_cumulative_and_sequences(),
        "metrics_decomp_holm": test_metrics_decomp_holm(),
    }
    print(json.dumps(out, indent=2))
    print("ALL_SYNTHETIC_1B_TESTS_PASSED")


if __name__ == "__main__":
    main()

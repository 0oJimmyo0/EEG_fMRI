#!/usr/bin/env python3
"""PB-L1C independent-core self-tests (synthetic; no production imports in core)."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "pbl1")))
import indep_core as ic  # noqa: E402
from pbl1_common import compute_features_episode, log_softmax_np64  # noqa: E402
from pbl1_policy import auroc_exact, bootstrap_ci_linear, bootstrap_indices  # noqa: E402
from pbn3c_model import TemporalBackbone  # noqa: E402


def test_schedule():
    for K in (5, 10):
        for off in range(K):
            for T in (K, 2 * K, 3 * K):
                s = ic.indep_schedule(T, K, off)
                B = T // K
                assert s["starts"].tolist() == [b * K + off for b in range(B)]
                assert int(s["lengths"][-1]) == K - off
                assert int(s["pre_age"][0]) == 10
                for j in range(1, B):
                    assert int(s["pre_age"][j]) == min(10, K)


def test_forward_and_features():
    torch.manual_seed(99)
    torch.use_deterministic_algorithms(True)
    m_prod = TemporalBackbone().eval()
    m_ind = ic.IndepBackbone().eval()
    m_ind.load_state_dict(m_prod.state_dict())
    rng = np.random.default_rng(55)
    E, K = 4, 5
    ii = rng.standard_normal((E, K, 600)).astype(np.float32) * 0.2
    vv = rng.standard_normal((E, K, 2048)).astype(np.float32) * 0.2
    hb = rng.standard_normal((E, 128)).astype(np.float32) * 0.1
    p = rng.integers(0, 11, size=(E,)).astype(np.int64)
    lb = rng.integers(0, 19, size=(E, K)).astype(np.int64)
    # Compare branch forward P- and feature formula.
    valid = np.ones((E, K), dtype=bool); valid[-1, -1] = False
    age_minus = np.minimum(10, p[:, None] + np.arange(K)[None, :])
    with torch.no_grad():
        x = torch.as_tensor(ii.transpose(1, 0, 2))
        emb_p = m_prod.inertial_proj(x); emb_i = m_ind.inertial_proj(x)
        assert torch.max(torch.abs(emb_p - emb_i)).item() < 1e-6
        h0 = torch.as_tensor(hb).view(1, E, 128)
        t_age = torch.as_tensor(age_minus.T.astype(np.float32))
        vis0 = torch.zeros((K, E, 128)); mask0 = torch.zeros((K, E), dtype=torch.bool)
        # production-style post-emb
        from pbl1_common import forward_from_embeddings
        lgp, _, hsp = forward_from_embeddings(m_prod, emb_p, vis0, mask0, t_age, h0)
        lgi, _, hsi = ic.indep_forward_post_emb(m_ind, emb_i, vis0, mask0, t_age, h0)
        assert torch.max(torch.abs(lgp - lgi)).item() < 1e-6
        assert torch.max(torch.abs(hsp - hsi)).item() < 1e-6
    # P+ synthetic actual state plus P- arrays for feature parity.
    lp = lgp.permute(1, 0, 2).numpy().astype(np.float32)
    lm = lgi.permute(1, 0, 2).numpy().astype(np.float32)
    hpd = hsp.permute(1, 0, 2).numpy().astype(np.float32)
    hmd = hsi.permute(1, 0, 2).numpy().astype(np.float32)
    emb_ep = emb_p.permute(1, 0, 2).numpy().astype(np.float32)
    starts = np.arange(E) * K
    lengths = valid.sum(axis=1)
    fp = compute_features_episode(ii, lb, valid, lp, lm, hpd, hmd, emb_ep, starts, lengths, p)
    fi = ic.indep_ts_features(ii, lb, valid, lp, lm, hpd, hmd, emb_ep, p)
    for k in ("features_A", "features_B", "features_C", "feature_delta"):
        assert np.max(np.abs(fp[k] - fi[k])) < 1e-10


def test_metrics_auroc_bootstrap():
    rng = np.random.default_rng(77)
    logits = rng.standard_normal((20, 19)).astype(np.float32)
    labels = rng.integers(0, 19, size=(20,), dtype=np.int64)
    from pbn3c_metrics import evaluate_logits
    mp = evaluate_logits(logits, labels)
    mi = ic.indep_evaluate_logits(logits, labels)
    for k in ("ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18"):
        assert abs(mp[k] - mi[k]) < 1e-12
    s = np.array([1.0, 2.0, 2.0, 0.5, 3.0])
    y = np.array([True, False, True, False, True])
    assert abs(ic.indep_auroc(s, y) - auroc_exact(s, y)) < 1e-15
    assert ic.indep_auroc(np.array([1.0]), np.array([True])) is None
    idx = ic.indep_bootstrap_indices(17, 10000, 42)
    idxp = bootstrap_indices(17, 10000, 42)
    assert np.array_equal(idx, idxp)
    vals = rng.standard_normal(17)
    assert np.allclose(ic.indep_bootstrap_ci(vals, idx), bootstrap_ci_linear(vals, idxp), atol=1e-15)
    assert abs(ic.indep_log_softmax64(logits)[0, 0] - log_softmax_np64(logits)[0, 0]) < 1e-15


if __name__ == "__main__":
    for fn in (test_schedule, test_forward_and_features, test_metrics_auroc_bootstrap):
        fn()
        print("PASS", fn.__name__)
    print("PBL1C_UNIT_OK")

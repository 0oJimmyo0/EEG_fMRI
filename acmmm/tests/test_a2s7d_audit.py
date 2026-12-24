"""Unit and regression tests for A2-S7D Cross-Modal Relationship Learnability & Supervision Audit."""

from __future__ import annotations

import numpy as np
import torch

from acmmm.paper_a import a2s7d_common as c
from acmmm.paper_a import a2s7d_data as d7
from acmmm.paper_a import a2s7d_metrics as met
from acmmm.paper_a import a2s7d_models as M7


def test_synergy_permutation_deterministic_and_bijective():
    p1 = d7.synergy_permutation(42)
    p2 = d7.synergy_permutation(42)
    assert np.array_equal(p1, p2)
    assert sorted(p1.tolist()) == list(range(10))


def test_nested_pool_preserves_prefix_and_unique():
    shape = np.repeat(np.arange(10), 6)
    allowed = d7.allowed_share_pairs(shape)
    p100 = d7._sample_nested_pool(allowed, 50, 100, (1,), (1,), 42)
    p200 = d7._sample_nested_pool(allowed, 50, 200, (1,), (1,), 42)
    assert np.array_equal(p100[:50], p200[:50])
    assert np.unique(p200, axis=0).shape[0] == 200


def test_bilinear_logistic_gradient_and_emap_closed_form():
    rng = np.random.default_rng(7)
    z1 = rng.standard_normal((30, 5))
    z2 = rng.standard_normal((30, 5))
    y = rng.integers(0, 2, size=30)
    fit = M7.fit_binary_bilinear_logistic(z1, z2, y, lam=1.0, include_interaction=True)
    assert fit["success"]
    assert fit["max_grad"] < 1e-5
    z1s, z2s = z1[:8], z2[:8]
    grid = np.zeros((8, 8))
    for i in range(8):
        for j in range(8):
            grid[i, j] = M7.predict_binary_bilinear_logits(fit, z1s[i:i+1], z2s[j:j+1])[0, 1]
    brute = np.array([grid[i].mean() + grid[:, j].mean() - grid.mean() for i in range(8) for j in range(8)])
    closed = met.emap_exact_bilinear(fit, np.repeat(z1s, 8, axis=0), np.tile(z2s, (8, 1)), z1s, z2s)[:, 1]
    assert np.max(np.abs(brute - closed)) <= 1e-12


def test_expressive_models_isolation_and_residual_fallback():
    spec = M7.expressive_spec(16, 2, h=16, h_fuse=32, lrtf_rank=4, lrtf_out=8, mif_out=4)
    dev = torch.device("cpu")
    x1 = torch.randn(6, 16)
    x2 = torch.randn(6, 16)
    u1 = M7.build_model("U1", spec, 42, dev)
    u2 = M7.build_model("U2", spec, 42, dev)
    res = M7.build_model("RES", spec, 42, dev)
    assert float(torch.max(torch.abs(u1(x1, x2) - u1(x1, torch.randn_like(x2))))) == 0.0
    assert float(torch.max(torch.abs(u2(x1, x2) - u2(torch.randn_like(x1), x2)))) == 0.0
    assert float(torch.max(torch.abs(res.residual_logits(x1, x2)))) == 0.0


def test_prior_offset_calibration():
    # Verify exact Bayes logit shift formula on a toy class-imbalanced dataset
    import math
    from acmmm.paper_a import a2s7d_task3_train as tr3
    y = np.array([0] * 90 + [1] * 10)
    wp, wn, off = tr3._prior_offset(y, "balanced_prior_corrected")
    assert abs(wp - 9.0) < 1e-12
    assert abs(wn - 1.0) < 1e-12
    assert abs(off - math.log(9.0)) < 1e-12

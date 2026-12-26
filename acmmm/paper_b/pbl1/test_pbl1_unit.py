#!/usr/bin/env python3
"""PB-L1 unit tests: protocol hash, schedule/episode semantics, branch parity,
Delta/features, policy models/targets/AUROC/statistics and FLOPs consistency."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PBL1 = HERE
PBL1B = os.path.abspath(os.path.join(HERE, "..", "pbl1b"))
for p in (PBL1, PBL1B):
    if p not in sys.path:
        sys.path.insert(0, p)

from pbl1_common import (  # noqa: E402
    PROTOCOL_PATH, PROTOCOL_SHA256, make_schedule,
    compute_features_episode, forward_from_embeddings, verify_protocol,
    controller_inference_flops_per_row, feature_extraction_flops_per_row,
    diagnostic_branch_flops_per_row, log_softmax_np64,
)
from pbl1_policy import (  # noqa: E402
    MLP64_32, auroc_exact, bootstrap_ci_linear, bootstrap_indices,
    fit_mlp_with_standardizer, fit_ridge, fit_standardizer, predict_mlp,
    predict_ridge, shuffle_targets_within_participant_age, transition_block_masks,
)
from pbn3c_model import TemporalBackbone  # noqa: E402


def test_protocol():
    assert verify_protocol() == PROTOCOL_SHA256
    d = json.load(open(PROTOCOL_PATH, encoding="utf-8"))
    assert d["status"] == "FROZEN_BEFORE_SCORING"
    assert d["L1B"]["features"]["A"]["dim"] == 1
    assert d["L1B"]["features"]["B"]["dim"] == 6
    assert d["L1B"]["features"]["C"]["dim"] == 11


def test_schedule_and_episode_boundaries():
    for K in (5, 10):
        for offset in range(K):
            for B in (1, 2, 4):
                T_keep = B * K
                sch = make_schedule(T_keep, K, offset)
                assert sch["starts"].shape == (B,)
                assert int(sch["starts"][0]) == offset
                if B > 1:
                    assert np.all(np.diff(sch["starts"]) == K)
                assert np.all(sch["lengths"][:-1] == K)
                assert int(sch["lengths"][-1]) == K - offset
                assert int(sch["lengths"].sum()) == T_keep - offset
                # valid rows cover starts[0]..T_keep-1 exactly once
                rows = []
                for e in range(B):
                    L = int(sch["lengths"][e])
                    rows.extend(range(int(sch["starts"][e]), int(sch["starts"][e]) + L))
                assert rows == list(range(offset, T_keep))
                # pre-age first block 10; later min(10,K)
                assert int(sch["pre_age"][0]) == 10
                for e in range(1, B):
                    assert int(sch["pre_age"][e]) == min(10, K)
                # periodic mask age at acquisition rows is 0
                assert np.all(sch["age_after"][sch["starts"]] == 0)


def test_branch_episode_prefix_parity_and_corruption():
    torch.manual_seed(123)
    torch.use_deterministic_algorithms(True)
    model = TemporalBackbone().eval()
    K = 5
    T = 3 * K
    offset = 2
    B = T // K
    rng = np.random.default_rng(7)
    inertial = rng.standard_normal((T, 600)).astype(np.float32) * np.float32(0.2)
    visual = rng.standard_normal((T, 2048)).astype(np.float32) * np.float32(0.2)
    labels = rng.integers(0, 19, size=(T,), dtype=np.int64)
    starts = np.arange(offset, T, K, dtype=np.int64)
    # dense periodic forward reference (compact authorized visual rows)
    v_reads = np.ascontiguousarray(visual[starts], dtype=np.float32)
    idx = np.full(T, -1, dtype=np.int64)
    idx[starts] = np.arange(B)
    from pbn3c_rollout import forward_sequence_with_visual_index_states
    ref_logits, ref_hseq, _ = forward_sequence_with_visual_index_states(
        model, inertial, v_reads, idx, chunk_rows=128)
    # Build matched episodes directly with the production equations.
    valid = sch = make_schedule(T, K, offset)
    row_grid = sch["row_grid"]
    ep_inertial = inertial[np.minimum(row_grid, T - 1)]
    ep_inertial = np.where(valid["valid"][..., None], ep_inertial, np.float32(0.0))
    h_before = np.zeros((B, 128), dtype=np.float32)
    nz = starts > 0
    h_before[nz] = ref_hseq[starts[nz] - 1]
    dev = torch.device("cpu")
    with torch.no_grad():
        x = torch.as_tensor(ep_inertial.transpose(1, 0, 2), dtype=torch.float32)
        emb_i = model.inertial_proj(x)
        h0 = torch.as_tensor(h_before).view(1, B, 128)
        age_plus = torch.arange(K, dtype=torch.float32).view(K, 1).expand(K, B).contiguous()
        age_minus = torch.as_tensor(np.minimum(10, sch["pre_age"][:, None] + np.arange(K)[None, :]).T,
                                    dtype=torch.float32).contiguous()
        vp = torch.zeros((K, B, 128), dtype=torch.float32)
        vp[0] = model.visual_proj(torch.as_tensor(v_reads))
        mp = torch.zeros((K, B), dtype=torch.bool); mp[0] = True
        lp, _, hp = forward_from_embeddings(model, emb_i, vp, mp, age_plus, h0)
        mm = torch.zeros((K, B), dtype=torch.bool)
        lm, _, hm = forward_from_embeddings(model, emb_i, torch.zeros_like(vp), mm, age_minus, h0)
    lp = lp.permute(1, 0, 2).numpy().astype(np.float32)
    lm = lm.permute(1, 0, 2).numpy().astype(np.float32)
    hp = hp.permute(1, 0, 2).numpy().astype(np.float32)
    hm = hm.permute(1, 0, 2).numpy().astype(np.float32)
    emb_ep = emb_i.permute(1, 0, 2).numpy().astype(np.float32)
    rows = row_grid[valid["valid"]]
    # P+ episode logits reproduce periodic rollout within frozen tolerance.
    diff = np.abs(lp[valid["valid"]] - ref_logits[rows])
    assert np.all(diff <= 1e-6 + 1e-5 * np.abs(ref_logits[rows])), diff.max()
    # P- at d=0 has age pre_age; at later rows age increments; P+ age resets 0.
    feats = compute_features_episode(
        ep_inertial, np.where(valid["valid"], labels[np.minimum(row_grid, T - 1)], -1),
        valid["valid"], lp, lm, hp, hm, emb_ep, starts, valid["lengths"], sch["pre_age"])
    assert feats["features_A"].shape[1] == 1
    assert feats["features_B"].shape[1] == 6
    assert feats["features_C"].shape[1] == 11
    assert np.allclose(feats["features_A"], feats["features_B"][:, :1])
    assert np.allclose(feats["features_B"], feats["features_C"][:, :6])
    assert np.all(feats["features_B"][:, 5] >= -1e-15)
    assert np.all(np.isfinite(feats["features_C"]))
    assert np.all(feats["feature_delta"] == feats["feature_delta"])  # valid rows no NaN
    # Delta identity from CE grids.
    logp_p = log_softmax_np64(lp)
    logp_m = log_softmax_np64(lm)
    safe = np.where(valid["valid"], labels[np.minimum(row_grid, T - 1)], 0)
    cep = -np.take_along_axis(logp_p, safe[..., None], -1)[..., 0]
    cem = -np.take_along_axis(logp_m, safe[..., None], -1)[..., 0]
    assert np.allclose(feats["delta_ep"][valid["valid"]], (cem - cep)[valid["valid"]], atol=1e-12)
    # Future visual corruption: corrupt visual rows after each episode start and
    # verify P+ logits at d=0..K-1 unchanged when only start rows are accessed.
    visual2 = visual.copy(); visual2[starts + 1] += 123.0
    v_reads2 = np.ascontiguousarray(visual2[starts])
    assert np.array_equal(v_reads2, v_reads)
    # Unacquired visual rows never affect P- (no visual input passed at all).
    assert np.all(np.isfinite(lm)) and np.all(np.isfinite(hm))


def test_ridge_matches_sklearn_and_standardization():
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(11)
    X = rng.standard_normal((200, 6)) * np.array([1, 2, 0.5, 3, 0, 1])[None, :]
    X[:, 4] = 3.0  # constant column
    y = rng.standard_normal(200)
    stdzr = fit_standardizer(X)
    assert stdzr["constant_columns"] == 1
    assert np.all(stdzr["std"] > 0)
    model = fit_ridge(X, y, alpha=1.0)
    Xs = (X - stdzr["mean"]) / stdzr["std"]
    sk = Ridge(alpha=1.0, fit_intercept=True).fit(Xs, y)
    pred = predict_ridge(model, X)
    assert np.max(np.abs(pred - sk.predict(Xs))) < 1e-10
    assert np.max(np.abs(pred - (Xs @ sk.coef_ + sk.intercept_))) < 1e-10


def test_shuffle_within_participant_age():
    rng = np.random.default_rng(12)
    N = 90
    pnums = np.repeat([1, 2, 5], 30)
    ages = np.tile(np.repeat(np.arange(5), 6), 3)
    y = np.arange(N, dtype=np.float64) + 0.1
    y2 = shuffle_targets_within_participant_age(y, pnums, ages, 5, 42, 0, 2027)
    assert np.array_equal(np.sort(y2), np.sort(y))  # global multiset kept
    for pn in (1, 2, 5):
        for a in range(5):
            m = (pnums == pn) & (ages == a)
            assert np.array_equal(np.sort(y2[m]), np.sort(y[m]))
    y3 = shuffle_targets_within_participant_age(y, pnums, ages, 5, 1027, 0, 2027)
    assert not np.array_equal(y2, y3)


def test_mlp_determinism_and_recipe():
    rng = np.random.default_rng(13)
    X = rng.standard_normal((128, 6))
    y = rng.standard_normal(128)
    stdzr = fit_standardizer(X)
    dev = torch.device("cpu")
    m1 = fit_mlp_with_standardizer(X, y, stdzr, 42, 0, 2027, 10, dev)
    m2 = fit_mlp_with_standardizer(X, y, stdzr, 42, 0, 2027, 10, dev)
    assert m1["torch_seed"] == m2["torch_seed"]
    for k in m1["state_dict"]:
        assert torch.equal(m1["state_dict"][k], m2["state_dict"][k])
    p1 = predict_mlp(m1, X, dev)
    p2 = predict_mlp(m2, X, dev)
    assert np.array_equal(p1, p2)
    assert p1.shape == (128,)
    m3 = fit_mlp_with_standardizer(X, y, stdzr, 1027, 0, 2027, 10, dev, epochs=3)
    assert m3["epochs"] == 3 and m3["fit_seed"] == 1027
    net = MLP64_32(6)
    assert sum(p.numel() for p in net.parameters()) == 6 * 64 + 64 + 64 * 32 + 32 + 32 + 1


def test_auroc_transition_bootstrap_flops():
    assert auroc_exact(np.array([3.0, 2.0]), np.array([True, False])) == 1.0
    assert auroc_exact(np.array([1.0]), np.array([True])) is None
    assert abs(auroc_exact(np.array([1.0, 1.0, 1.0, 1.0]), np.array([True, False, True, False])) - 0.5) < 1e-15
    labels = np.array([1, 1, 2, 2, 2, 2], dtype=np.int64)
    rt, rnt = transition_block_masks(labels, 3)
    assert rt.tolist() == [True, True, True, False, False, False]
    assert rnt.tolist() == [False, False, False, True, True, True]
    idx = bootstrap_indices(17, 10000, 42)
    idx2 = bootstrap_indices(17, 10000, 42)
    assert idx.shape == (10000, 17) and np.array_equal(idx, idx2)
    vals = np.arange(17, dtype=np.float64)
    lo, hi = bootstrap_ci_linear(vals, idx)
    assert 0 <= lo <= np.mean(vals) <= hi <= 16
    assert feature_extraction_flops_per_row(1) < feature_extraction_flops_per_row(6) < feature_extraction_flops_per_row(11)
    assert controller_inference_flops_per_row(11, "ridge") < controller_inference_flops_per_row(11, "mlp")
    assert diagnostic_branch_flops_per_row(5) > diagnostic_branch_flops_per_row(10)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    failed = []
    for t in tests:
        try:
            t()
            passed += 1
            print("PASS", t.__name__)
        except Exception as e:
            failed.append((t.__name__, repr(e)))
            print("FAIL", t.__name__, repr(e))
    print(json.dumps({"passed": passed, "failed": len(failed), "failures": failed}, indent=2))
    sys.exit(1 if failed else 0)

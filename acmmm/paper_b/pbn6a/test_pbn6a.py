#!/usr/bin/env python3
"""PB-N6A synthetic/unit verification: candidate rollouts, prefixes, boundaries,
tie/zero rules, sparse reads and unauthorized-feature invariance."""
from __future__ import annotations

import json
import os
import sys
import time
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pbn6_core import *  # noqa: E402,F401,F403
from pbn3c_model import TemporalBackbone  # noqa: E402
from pbn3c_rollout import forward_sequence_with_visual_index, forward_sequence_no_delay, new_zero_hidden  # noqa: E402
from pbn3d_baselines import ParticipantSlice  # noqa: E402

METRICS = {
    "candidate_ce_max_abs_diff": 0.0,
    "candidate_sparse_max_abs_diff": 0.0,
    "prefix_bulk_vs_sequential_max_abs_diff": 0.0,
    "feature_deployable_vs_diagnostic_max_abs_diff": 0.0,
    "corruption_invariance_max_abs_diff": 0.0,
    "pbn5b_sparse_parity_max_abs_diff": 0.0,
    "recurrent_episode_max_abs_diff": 0.0,
    "tolerance_violations": 0,
}


def record_max(key: str, value: float, tol: float = 1e-5):
    METRICS[key] = max(float(METRICS[key]), float(value))
    if float(value) > tol:
        METRICS["tolerance_violations"] += 1


def random_block_batch(rng, B, K):
    ib = rng.standard_normal((B, K, 600)).astype(np.float32) * np.float32(0.2)
    vb = rng.standard_normal((B, K, 2048)).astype(np.float32) * np.float32(0.2)
    hb = rng.standard_normal((B, 128)).astype(np.float32) * np.float32(0.1)
    pb = rng.integers(0, 11, size=B).astype(np.int64)
    lb = rng.integers(0, 19, size=(B, K)).astype(np.int64)
    return ib, vb, hb, pb, lb


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(4)
        torch.manual_seed(6201)
        cls.model = TemporalBackbone().eval()
        cls.dev = torch.device("cpu")

    def test_exhaustive_candidate_rollouts_K2_to_6_vs_frozen_and_direct(self):
        rng = np.random.default_rng(62)
        for K in range(2, 7):
            B = 3
            ib, vb, hb, pb, lb = random_block_batch(rng, B, K)
            frozen = candidate_losses_for_blocks(self.model, ib, vb, hb, pb, lb, K)
            direct = direct_candidate_losses(self.model, ib, vb, hb, pb, lb, K)
            md = max_abs_diff(frozen, direct)
            ok, md2, viol = float_tolerance_ok(frozen, direct, atol=1e-6, rtol=1e-5)
            self.assertTrue(ok, f"K={K} candidate CE mismatch {md}")
            record_max("candidate_ce_max_abs_diff", md, 1e-6)
            self.assertEqual(viol, 0)
            for j in range(K):
                ref = int(rng.integers(0, K))
                out = candidate_losses_and_utilities(self.model, ib, vb, hb, pb, lb, K, ref)
                self.assertEqual(out["L"].shape, (B, K))
                self.assertEqual(out["U"].shape, (B, K))
                # utilities U_ref - U_j = D_j = L_ref - L_j convention
                expected = frozen[:, ref][:, None] - frozen
                Umu = max_abs_diff(out["U"], expected)
                self.assertLessEqual(Umu, 1e-10)
                self.assertEqual(out["U"][:, ref].tolist(), [0.0] * B)
                # direct per-block single-action rollouts and CE
                for b in range(B):
                    # replay selected blocks with all blocks action j
                    logits = replay_selected_blocks(self.model, ib[b:b + 1], vb[b:b + 1], hb[b:b + 1], pb[b:b + 1], lb[b:b + 1], np.array([j], dtype=np.int64))
                    ce = block_ce_from_logits(logits, lb[b:b + 1])[0]
                    self.assertLessEqual(abs(ce - frozen[b, j]), 1e-6)
                    # direct forward mask at j
                    age = block_age_matrix(K, np.array([pb[b]]), np.array([j]))
                    mask = np.zeros((K, 1), dtype=np.float32); mask[j, 0] = 1.0
                    with torch.no_grad():
                        lg, _ = self.model(
                            torch.as_tensor(ib[b], dtype=torch.float32).view(K, 1, 600),
                            torch.as_tensor(vb[b], dtype=torch.float32).view(K, 1, 2048),
                            torch.as_tensor(mask, dtype=torch.float32),
                            torch.as_tensor(age, dtype=torch.float32),
                            torch.as_tensor(hb[b], dtype=torch.float32).view(1, 1, 128),
                        )
                    ce2 = cross_entropy_mean(lg[:, 0, :].numpy(), lb[b])
                    md_single = abs(ce2 - ce)
                    record_max("candidate_ce_max_abs_diff", md_single, 1e-6)
                    self.assertLessEqual(md_single, 1e-5)

    def test_ties_zero_utility_forced_final_terminal_retention(self):
        for K in range(2, 7):
            for t in range(K):
                self.assertEqual(forced_final_acquire(t, K), t == K - 1)
            # zero utility / tie semantics
            self.assertFalse(bool(pair_choose_a(np.array([0.0]))[0]))
            self.assertTrue(bool(pair_choose_a(np.array([1e-12]))[0]))
            self.assertFalse(bool(pair_choose_a(np.array([-1e-12]))[0]))
            self.assertFalse(bool(acquire_if_positive(np.array([0.0]))[0]))
            self.assertTrue(bool(acquire_if_positive(np.array([1e-12]))[0]))
            self.assertEqual(earliest_argmin(np.zeros(K)), 0)
            self.assertEqual(earliest_argmin(np.array([2.0] * K)), 0)
            self.assertEqual(earliest_argmin(np.array([1.0, 0.0, 0.0][:K] if K <= 3 else [1.0, 0.0] + [0.0] * (K - 2))), 1)
            # equal losses yield zero utilities and earliest tie behavior
            L = np.full((2, K), 1.25)
            U = L[:, 1:2] - L
            self.assertTrue(np.all(U == 0.0))
            self.assertTrue(np.all(~pair_choose_a(U.reshape(-1))))
            self.assertEqual(earliest_argmin(U[0]), 0)
        # terminal support / drop incomplete final block
        self.assertEqual(retained_len(13, 5), 10)
        self.assertEqual(13 // 5 * 5, retained_len(13, 5))
        self.assertEqual(retained_len(7, 2), 6)
        for K in range(2, 7):
            for T in (K - 1, K, 2 * K - 1, 2 * K, 3 * K + 1):
                r = retained_len(T, K)
                self.assertEqual(r % K, 0)
                self.assertLessEqual(r, T)
                self.assertLess(T - r, K)
                if T >= K:
                    self.assertGreaterEqual(r, K)

    def test_prefix_bulk_vs_sequential_and_diagnostic_feature_parity(self):
        rng = np.random.default_rng(63)
        for K in range(2, 7):
            B = 2
            ib, vb, hb, pb, lb = random_block_batch(rng, B, K)
            bulk = prefix_hidden_all(self.model, ib, hb, pb, chunk_blocks=2)
            self.assertEqual(bulk.shape, (B, K, 128))
            for b in range(B):
                seq = sequential_prefix_hidden(self.model, ib[b], hb[b], int(pb[b]))
                md = max_abs_diff(bulk[b], seq)
                record_max("prefix_bulk_vs_sequential_max_abs_diff", md, 1e-5)
                self.assertLessEqual(md, 1e-5)
                # hidden after n_rows matches prefix hidden at t=n_rows
                for n in range(K):
                    hn = hidden_after_no_read_prefix(self.model, ib[b], hb[b], int(pb[b]), n)
                    self.assertLessEqual(max_abs_diff(hn, seq[n]), 1e-5)
        # legal deployable features vs diagnostic E2/E2-delay without pair columns
        K = 5
        T = 3 * K
        rng = np.random.default_rng(64)
        inertial = rng.standard_normal((T, 600)).astype(np.float32) * 0.2
        diff = np.concatenate([[0.0], np.linalg.norm(inertial[1:].astype(np.float64) - inertial[:-1].astype(np.float64), axis=1)])
        dec = DeployableBlockDecider(self.model, inertial, diff, self.dev)
        h0 = torch.as_tensor(hb[:1], dtype=torch.float32).view(1, 1, 128)
        b = K
        prev_age = 3
        feats_seen = {}

        def decide(f):
            feats_seen[f.t] = f.variant_vector("e2")
            return False, {}

        act, info = dec.run_block_decisions(b, K, h0, prev_age, decide)
        self.assertEqual(act, K - 1)
        self.assertTrue(info["decisions"][-1]["forced_final"])
        self.assertEqual(sorted(feats_seen.keys()), list(range(K - 1)))
        ib = inertial[b:b + K].reshape(1, K, 600)
        diffb = diff[b:b + K].reshape(1, K)
        prefix_bulk = prefix_hidden_all(self.model, ib, hb[:1], np.array([prev_age]))
        # diagnostic E2 for each appended index t, compare to deployable t vector
        for t in range(K - 1):
            diag = build_diagnostic_evidence("E2", prefix_bulk, ib, np.zeros((1, K, 2048), np.float32),
                                             diffb, hb[:1], np.array([prev_age]), K, t, t, include_pair_cols=False)
            # diagnostic dim 1460 = deployable dim 1460
            md = max_abs_diff(diag[0], feats_seen[t])
            record_max("feature_deployable_vs_diagnostic_max_abs_diff", md, 1e-6)
            self.assertLessEqual(md, 1e-6)

    def test_future_inertial_and_unacquired_visual_corruption_invariance(self):
        rng = np.random.default_rng(65)
        K = 5
        T = 4 * K
        inertial = rng.standard_normal((T, 600)).astype(np.float32) * 0.2
        visual = rng.standard_normal((T, 2048)).astype(np.float32) * 0.2
        diff = np.concatenate([[0.0], np.linalg.norm(inertial[1:].astype(np.float64) - inertial[:-1].astype(np.float64), axis=1)])
        h_in = torch.as_tensor(rng.standard_normal((128,)).astype(np.float32) * 0.1, dtype=torch.float32).view(1, 1, 128)
        b = K; prev_age = 4
        dec = DeployableBlockDecider(self.model, inertial, diff, self.dev)
        clean_feats = {}

        def collect_clean(f):
            clean_feats[f.t] = f.variant_vector("e2")
            return False, {}

        dec.run_block_decisions(b, K, h_in, prev_age, collect_clean)
        # Corrupt future inertial rows after decision time t_test; stop at t_test.
        for t_test in range(K - 1):
            inert_bad = inertial.copy(); diff_bad = diff.copy()
            inert_bad[b + t_test + 1:b + K] = np.nan
            diff_bad[b + t_test + 1:b + K] = np.nan
            dec_bad = DeployableBlockDecider(self.model, inert_bad, diff_bad, self.dev)
            seen = {}

            def decide_bad(f, _t=t_test):
                seen[f.t] = f.variant_vector("e2")
                return (f.t == _t), {}

            act, _ = dec_bad.run_block_decisions(b, K, h_in, prev_age, decide_bad)
            self.assertEqual(act, t_test)
            for t in range(t_test + 1):
                md = max_abs_diff(seen[t], clean_feats[t])
                record_max("corruption_invariance_max_abs_diff", md, 1e-6)
                self.assertLessEqual(md, 1e-6)
                self.assertTrue(np.isfinite(seen[t]).all())
        # Unacquired visual corruption: only chosen row finite/correct; others NaN
        for action in range(K):
            store = SparseVisualStore(visual, self.dev)
            logits_clean, h_clean, auth = sparse_block_forward(
                self.model, store, inertial[b:b + K], h_in, prev_age, action, list(range(b, b + K)))
            self.assertEqual(store.fetch_indices, [b + action])
            self.assertEqual(store.bytes_fetched, 2048 * 4)
            visual_bad = visual.copy()
            for r in range(T):
                if r != b + action:
                    visual_bad[r, :] = np.nan
            store2 = SparseVisualStore(visual_bad, self.dev)
            logits_corr, h_corr, auth2 = sparse_block_forward(
                self.model, store2, inertial[b:b + K], h_in, prev_age, action, list(range(b, b + K)))
            md = max_abs_diff(logits_clean, logits_corr)
            mdh = max_abs_diff(h_clean.numpy(), h_corr.numpy())
            record_max("corruption_invariance_max_abs_diff", max(md, mdh), 1e-6)
            self.assertLessEqual(md, 1e-6)
            self.assertLessEqual(mdh, 1e-6)
            self.assertTrue(np.isfinite(logits_corr).all())
            self.assertEqual(auth, auth2)

    def test_sparse_reads_vs_pbn5b_and_recurrent_history(self):
        import run_pbn5b as p5b
        rng = np.random.default_rng(66)
        for K in range(2, 7):
            T = 2 * K
            inertial = rng.standard_normal((T, 600)).astype(np.float32) * 0.2
            visual = rng.standard_normal((T, 2048)).astype(np.float32) * 0.2
            # sparse random one-read-per-block schedule
            idx = np.full(T, -1, dtype=np.int64)
            for blk in range(0, T, K):
                idx[blk + int(rng.integers(0, K))] = blk + int(rng.integers(0, K))
            # map visual index valid (<T) already; authorized chosen row
            for i in range(T):
                if idx[i] >= 0:
                    idx[i] = i  # authorized row itself
            store_ours = SparseVisualStore(visual, self.dev)
            ours = sparse_forward_sequence_index(self.model, inertial, store_ours, idx, self.dev, chunk_rows=64)
            store_p5b = p5b.SparseVisualStore(visual, self.dev)
            theirs, hidden5b, inbytes = p5b.sparse_forward_sequence(self.model, inertial, store_p5b, idx, self.dev, chunk_rows=64)
            md = max_abs_diff(ours["logits"], theirs)
            record_max("pbn5b_sparse_parity_max_abs_diff", md, 1e-6)
            self.assertLessEqual(md, 1e-6)
            dense, hidden_dense, inb2, visb = p5b.dense_forward_sequence(self.model, inertial, visual, idx, self.dev, chunk_rows=64)
            md2 = max_abs_diff(dense, theirs)
            self.assertLessEqual(md2, 1e-5)
            auth = sorted(set(idx[idx >= 0].tolist()))
            self.assertEqual(sorted(set(store_ours.fetch_indices)), auth)
            self.assertEqual(sorted(set(store_p5b.fetch_indices)), auth)
            self.assertEqual(store_ours.bytes_fetched, len(auth) * 2048 * 4)
            # recurrent history vs frozen PB-N3C dense engine, and episode boundary reset
            mask = (idx >= 0).astype(np.int8)
            frozen_logits, _ = forward_sequence_no_delay(self.model, inertial, visual, mask, chunk_rows=64)
            md3 = max_abs_diff(frozen_logits, ours["logits"])
            record_max("recurrent_episode_max_abs_diff", md3, 1e-5)
            self.assertLessEqual(md3, 1e-5)
            # episode reset: rerun from zero hidden gives identical output
            store_reset = SparseVisualStore(visual, self.dev)
            reset = sparse_forward_sequence_index(self.model, inertial, store_reset, idx, self.dev, chunk_rows=64)
            self.assertLessEqual(max_abs_diff(reset["logits"], ours["logits"]), 1e-6)
            # sequential sparse block execution vs frozen replay_selected_blocks
            ib = inertial.reshape(T // K, K, 600)
            vb = visual.reshape(T // K, K, 2048)
            hb = np.zeros((T // K, 128), dtype=np.float32)
            pb = np.zeros(T // K, dtype=np.int64)
            actions = np.zeros(T // K, dtype=np.int64)
            for blk in range(T // K):
                actions[blk] = int(np.flatnonzero(mask[blk * K:(blk + 1) * K])[0])
            frozen_blocks = replay_selected_blocks(self.model, ib, vb, hb, pb, np.zeros((T // K, K), dtype=np.int64), actions)
            for blk in range(T // K):
                store_b = SparseVisualStore(vb[blk], self.dev)
                lg, _, _ = sparse_block_forward(self.model, store_b, ib[blk],
                                                torch.zeros((1, 1, 128), dtype=torch.float32),
                                                int(pb[blk]), int(actions[blk]), list(range(K)))
                md4 = max_abs_diff(lg, frozen_blocks[blk])
                record_max("candidate_sparse_max_abs_diff", md4, 1e-5)
                self.assertLessEqual(md4, 1e-5)
                self.assertEqual(store_b.fetch_indices, [int(actions[blk])])

    def test_episode_block_boundaries_and_diagnostic_unreachable(self):
        rng = np.random.default_rng(67)
        K = 4
        T = 3 * K
        inertial = rng.standard_normal((T, 600)).astype(np.float32) * 0.2
        visual = rng.standard_normal((T, 2048)).astype(np.float32) * 0.2
        diff = np.concatenate([[0.0], np.linalg.norm(inertial[1:].astype(np.float64) - inertial[:-1].astype(np.float64), axis=1)])
        # sequential closed-loop blocks with fixed actions and compare frozen dense one-shot
        actions = np.array([2, 3, 0], dtype=np.int64)
        idx = np.full(T, -1, dtype=np.int64)
        for blk, act in enumerate(actions):
            idx[blk * K + int(act)] = blk * K + int(act)
        dense, _ = forward_sequence_with_visual_index(self.model, inertial, visual, idx, chunk_rows=32)
        store = SparseVisualStore(visual, self.dev)
        h = torch.zeros((1, 1, 128), dtype=torch.float32)
        prev_age = 10
        logits_all = np.zeros((T, 19), dtype=np.float32)
        h_before_list = []
        prev_list = []
        for blk, act in enumerate(actions):
            b = blk * K
            h_before_list.append(h[0, 0, :].detach().cpu().numpy().copy())
            prev_list.append(prev_age)
            lg, hnew, auth = sparse_block_forward(self.model, store, inertial[b:b + K], h, prev_age, int(act), list(range(b, b + K)))
            logits_all[b:b + K] = lg
            h = hnew
            prev_age = int(prev_age_after_block(K, np.array([int(act)]))[0])
        md = max_abs_diff(dense, logits_all)
        record_max("recurrent_episode_max_abs_diff", md, 1e-5)
        self.assertLessEqual(md, 1e-5)
        self.assertEqual(prev_list[0], 10)
        self.assertEqual(prev_age, int(min(K - 1 - actions[-1], 10)))
        self.assertEqual(store.fetch_indices, [blk * K + int(actions[blk]) for blk in range(3)])
        # diagnostic array reachability: legal features/decider hold only legal fields
        dec = DeployableBlockDecider(self.model, inertial, diff, self.dev)
        self.assertEqual(set(dec.__dict__.keys()), {"model", "inertial", "diff", "device"})
        legal_fields = set(LegalDecisionFeatures.__dataclass_fields__.keys())
        self.assertTrue(legal_fields.issubset({
            "t", "pre_age_block", "h_before", "inertial_start", "diff_start", "h_prefix_t",
            "inertial_t", "diff_t", "age_t", "history_h_prefix", "history_inertial",
            "history_diff", "history_age", "K",
        }))
        for forbidden in ("label", "labels", "loss", "losses", "delta", "visual_block", "diagnostic"):
            self.assertNotIn(forbidden, " ".join(legal_fields).lower())
        # forced final when decider never acquires
        f = dec.run_block_decisions(K, K, torch.zeros(1, 1, 128), 10, lambda _: (False, {}))[0]
        self.assertEqual(f, K - 1)


def main():
    t0 = time.time(); c0 = time.process_time()
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(T))
    rec = {
        "schema": "cmj-pbn6a-unit-tests-receipt-v1",
        "status": "PASSED" if res.wasSuccessful() else "FAILED",
        "tests_run": int(res.testsRun),
        "tests_passed": int(res.testsRun - len(res.failures) - len(res.errors)),
        "tests_failed": int(len(res.failures) + len(res.errors)),
        "max_errors": METRICS,
        "tolerances": {"candidate_ce_atol": 1e-6, "float32_compatible_atol": 1e-6, "float32_compatible_rtol": 1e-5,
                       "float64_aggregate_atol": 1e-10},
        "wall_seconds": time.time() - t0,
        "process_cpu_seconds": time.process_time() - c0,
        "note": "Synthetic/unit checks only; real-data parity in CMJ_PBN6A_VERIFICATION_RECEIPT.json",
    }
    out = os.path.join(HERE, "CMJ_PBN6A_UNIT_TESTS_RECEIPT.json")
    with open(out, "w") as f:
        json.dump(rec, f, indent=2); f.write("\n")
    print("N6A_TESTS", rec["status"], rec["tests_passed"], "/", rec["tests_run"], "max_errors", METRICS)
    if not res.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()

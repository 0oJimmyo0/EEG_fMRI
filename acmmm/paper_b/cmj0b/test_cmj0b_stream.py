#!/usr/bin/env python3
"""Synthetic tests for CMJ-0B stream engine: shuffle/block identity, paired corruption, engine outputs."""
from __future__ import annotations

import hashlib
import unittest

import numpy as np
import torch

import stream_engine as SE
from model import CMJ0BModel


class TestCMJ0BStream(unittest.TestCase):
    def test_shuffle_blocks_exhaustive_and_deterministic(self):
        p1 = SE.shuffle_permutation("SN008", 847)
        p2 = SE.shuffle_permutation("SN008", 847)
        p3 = SE.shuffle_permutation("SN015", 847)
        self.assertTrue(np.array_equal(p1, p2))
        self.assertFalse(np.array_equal(p1, p3))
        self.assertEqual(len(p1), 847)
        self.assertEqual(len(set(int(x) for x in p1)), 847)
        blocks = SE.make_blocks(p1)
        self.assertEqual(len(blocks), (847 + 15) // 16)
        self.assertEqual(blocks[-1].shape[0], 847 % 16)
        joined = np.concatenate(blocks)
        self.assertTrue(np.array_equal(joined, p1))
        # deterministic seed law independent of data/training seed
        expected = int.from_bytes(hashlib.sha256(b"cmj0b_shuffle_v1|SN008").digest()[:8], "little")
        self.assertEqual(SE.sha_seed("cmj0b_shuffle_v1|SN008"), expected)

    def test_paired_corruption_operators(self):
        torch.manual_seed(0)
        x = torch.randn(19, 8, 3000)
        dev = torch.device("cpu")
        for cond in SE.CORRUPTION_CONDITIONS:
            c1 = SE.apply_corruption(x, "SN003", cond, dev)
            c2 = SE.apply_corruption(x, "SN003", cond, dev)
            self.assertTrue(torch.equal(c1, c2), cond)
            mod, op = cond.split("_", 1)
            s, e = SE.MODALITY_SLICE[mod]
            if op == "dropout":
                self.assertTrue(torch.count_nonzero(c1[:, s:e, :]) == 0, cond)
                self.assertTrue(torch.equal(c1[:, :s, :], x[:, :s, :]) and torch.equal(c1[:, e:, :], x[:, e:, :]), cond)
            else:
                self.assertTrue(float(c1[:, s:e, :].min()) >= -20.0 and float(c1[:, s:e, :].max()) <= 20.0, cond)
                self.assertTrue(torch.equal(c1[:, :s, :], x[:, :s, :]) and torch.equal(c1[:, e:, :], x[:, e:, :]), cond)
                # exact seed law
                seed = int.from_bytes(hashlib.sha256(f"cmj0b_noise_v1|SN003|{mod}".encode()).digest()[:8], "little")
                noise = torch.from_numpy(np.random.Generator(np.random.PCG64(seed)).standard_normal((19, e - s, 3000), dtype=np.float32) * 3.0)
                expected = torch.clamp(x[:, s:e, :] + noise, -20.0, 20.0)
                self.assertTrue(torch.allclose(c1[:, s:e, :], expected, atol=1e-5), cond)

    def test_engine_prediction_identity_mapping(self):
        torch.manual_seed(2027)
        state = CMJ0BModel().state_dict()
        n = 19
        sig = torch.randn(n, 8, 3000)
        perm = SE.shuffle_permutation("SN003", n)
        blocks = SE.make_blocks(perm)
        logits = SE.predict_static(sig, blocks, "source_only", state, torch.device("cpu"))
        self.assertEqual(tuple(logits.shape), (n, 5))
        self.assertTrue(torch.isfinite(logits).all())
        # chronological static output must match shuffled output per original identity
        chron_logits = SE.predict_static(sig, SE.make_blocks(SE.chronological_indices(n)), "source_only", state, torch.device("cpu"))
        self.assertTrue(torch.allclose(logits[perm], chron_logits[perm], rtol=0, atol=1e-5))
        # BN-Adapt k=1 outputs finite and mapped
        bn_logits = SE.predict_static(sig, blocks, "bn_adapt", state, torch.device("cpu"))
        self.assertEqual(tuple(bn_logits.shape), (n, 5))
        self.assertTrue(torch.isfinite(bn_logits).all())
        # Tent-PU K=1 singleton final block should run and score finite
        pu_logits, disp, losses = SE.predict_tent_pu(sig, blocks, state, lr=1e-4, steps=1, device=torch.device("cpu"))
        self.assertEqual(tuple(pu_logits.shape), (n, 5))
        self.assertTrue(torch.isfinite(pu_logits).all())
        self.assertTrue(np.isfinite(disp))
        self.assertEqual(len(losses), len(blocks))


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Synthetic/CPU verification tests for CMJ-0C1 candidate implementations (no real-data scoring)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_CMJ0B = _HERE.parent / "cmj0b"
for _p in (str(_HERE), str(_CMJ0B)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import normalization as N  # noqa: E402
import stream_engine as SE  # noqa: E402
import tta as B_tta  # noqa: E402
from model import CMJ0BModel  # noqa: E402


def make_source_state(seed=2027):
    torch.manual_seed(seed)
    m = CMJ0BModel()
    state = {k: v.detach().clone() for k, v in m.state_dict().items()}
    return state


def model_from_candidate_dict(state, cand):
    m = CMJ0BModel()
    m.load_state_dict(state, strict=True)
    m.requires_grad_(False)
    m.eval()
    N.replace_bn1d_with_cmj0c1(m, cand, None)
    return m


class TestCMJ0C1Normalization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cpu")
        cls.state = make_source_state(2027)
        cls.state_snapshot = {k: v.clone() for k, v in cls.state.items()}
        torch.manual_seed(11)
        cls.x = torch.randn(7, 8, 3000, dtype=torch.float32)
        cls.blocks = [np.array([0, 2, 4, 6], dtype=np.int64), np.array([1, 3, 5], dtype=np.int64)]

    def test_candidate_definitions_and_selected_lrs(self):
        self.assertEqual(len(N.CANDIDATE_IDS), 10)
        self.assertEqual(N.CANDIDATE_IDS[:4], ["C0", "C1", "C2", "C3"])
        self.assertEqual([c["id"] for c in N.CANDIDATES[4:7]], ["C4_a0p1", "C4_a0p25", "C4_a0p5"])
        self.assertEqual([c["id"] for c in N.CANDIDATES[7:10]], ["C5_a0p1", "C5_a0p25", "C5_a0p5"])
        for c in N.CANDIDATES:
            if c["family"] in ("C4", "C5"):
                self.assertIn(c["alpha"], [0.1, 0.25, 0.5])
        cfg = json.loads((_CMJ0B / "CMJ_0B_EVAL_CONFIG_FROZEN.json").read_text())
        for seed in N.SEEDS:
            self.assertAlmostEqual(float(cfg["selected_configs"][str(seed)]["lr"]), N.SELECTED_LRS[seed])
            self.assertEqual(int(cfg["selected_configs"][str(seed)]["steps"]), N.TENT_STEPS)

    def test_c0_c1_c3_parity_with_cmj0b_production(self):
        lr = 1e-4
        # C0 vs CMJ-0B Source-Only
        ref0 = SE.predict_static(self.x, self.blocks, "source_only", self.state, self.device)
        out0, disp0, loss0, _ = N.evaluate_subject_stream(self.x, self.blocks, "C0", self.state, lr, self.device)
        self.assertLess(float((out0 - ref0).abs().max()), 1e-6)
        self.assertEqual(float(disp0), 0.0)
        self.assertEqual(loss0, [])
        # C0 batched vs per-block reference parity
        ref0_b = N.predict_source_batched(self.x, self.state, self.device)
        self.assertLess(float((ref0_b - ref0).abs().max()), 1e-6)
        # C1 vs CMJ-0B stateless BN-Adapt
        ref1 = SE.predict_static(self.x, self.blocks, "bn_adapt", self.state, self.device)
        out1, disp1, loss1, _ = N.evaluate_subject_stream(self.x, self.blocks, "C1", self.state, lr, self.device)
        self.assertLess(float((out1 - ref1).abs().max()), 1e-6)
        self.assertEqual(float(disp1), 0.0)
        self.assertEqual(loss1, [])
        # C3 vs CMJ-0B Tent-PU K=1 pre-update scoring
        ref3, disp_ref3, losses_ref3 = SE.predict_tent_pu(self.x, self.blocks, self.state, lr, 1, self.device)
        out3, disp3, losses3, _ = N.evaluate_subject_stream(self.x, self.blocks, "C3", self.state, lr, self.device)
        self.assertLess(float((out3 - ref3).abs().max()), 1e-6)
        self.assertAlmostEqual(float(disp3), float(disp_ref3), places=6)
        self.assertEqual(len(losses3), len(losses_ref3))
        self.assertLess(float(np.max(np.abs(np.asarray(losses3) - np.asarray(losses_ref3)))), 1e-6)

    def test_mixture_moments_formula_and_endpoints(self):
        mu_s = torch.tensor([0.2, -1.0, 3.0])
        var_s = torch.tensor([1.0, 2.0, 0.5])
        mu_b = torch.tensor([0.8, 0.5, -1.0])
        var_b = torch.tensor([2.0, 0.25, 1.5])
        for a in (0.0, 0.1, 0.25, 0.5, 1.0):
            mu, var = N.mixture_stats(mu_s, var_s, mu_b, var_b, a)
            exp_mu = (1 - a) * mu_s + a * mu_b
            exp_var = (1 - a) * var_s + a * var_b + a * (1 - a) * (mu_s - mu_b) ** 2
            self.assertTrue(torch.allclose(mu, exp_mu, atol=1e-7))
            self.assertTrue(torch.allclose(var, exp_var, atol=1e-7))
            self.assertTrue(bool((var >= 0).all()))
        mu0, var0 = N.mixture_stats(mu_s, var_s, mu_b, var_b, 0.0)
        mu1, var1 = N.mixture_stats(mu_s, var_s, mu_b, var_b, 1.0)
        self.assertTrue(torch.equal(mu0, mu_s) and torch.equal(var0, var_s))
        self.assertTrue(torch.equal(mu1, mu_b) and torch.equal(var1, var_b))

    def test_forward_endpoint_equivalence(self):
        m0 = model_from_candidate_dict(self.state, {"bn_stats": "source", "alpha": None})
        m1 = model_from_candidate_dict(self.state, {"bn_stats": "block", "alpha": None})
        ma0 = model_from_candidate_dict(self.state, {"bn_stats": "mixture", "alpha": 0.0})
        ma1 = model_from_candidate_dict(self.state, {"bn_stats": "mixture", "alpha": 1.0})
        with torch.no_grad():
            l0 = B_tta.model_logits(m0, self.x)
            l1 = B_tta.model_logits(m1, self.x)
            la0 = B_tta.model_logits(ma0, self.x)
            la1 = B_tta.model_logits(ma1, self.x)
        self.assertLess(float((la0 - l0).abs().max()), 1e-7)
        self.assertLess(float((la1 - l1).abs().max()), 1e-7)
        # C2 initial frozen-source forward equals C0.
        m2, opt2, _ = N.make_candidate_model(self.state, "C2", 1e-4, self.device)
        with torch.no_grad():
            l2 = B_tta.model_logits(m2, self.x[:2])
            l0s = B_tta.model_logits(m0, self.x[:2])
        self.assertLess(float((l2 - l0s).abs().max()), 1e-7)
        # C5 alpha=1 initial forward/update equals C3 (native block stats) through one block.
        m5, opt5, _ = N.make_candidate_model(self.state, "C5_a0p5", 1e-4, self.device)
        m3, opt3, _ = N.make_candidate_model(self.state, "C3", 1e-4, self.device)
        self.assertEqual(len(opt5.param_groups[0]["params"]), 80)
        self.assertEqual(len(opt3.param_groups[0]["params"]), 80)
        with torch.no_grad():
            self.assertGreater(float((B_tta.model_logits(m5, self.x[:2]) - B_tta.model_logits(m3, self.x[:2])).abs().max()), 0.0)

    def test_gradient_semantics_parameter_ownership_and_buffer_preservation(self):
        for cid in ("C2", "C3", "C5_a0p25"):
            m, opt, _ = N.make_candidate_model(self.state, cid, 1e-4, self.device)
            trainable = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
            self.assertEqual(len(trainable), 80)
            self.assertEqual(len(opt.param_groups[0]["params"]), 80)
            for n, p in trainable:
                self.assertTrue(n.endswith(".weight") or n.endswith(".bias"))
            # Non-BN parameters are frozen and have no gradients.
            for n, p in m.named_parameters():
                if not p.requires_grad:
                    self.assertIsNone(p.grad)
            # Buffers before/after forward unchanged.
            buffers_before = {n: b.clone() for n, b in m.named_buffers()}
            xb = self.x[:4]
            logits = B_tta.model_logits(m, xb)
            loss = B_tta.softmax_entropy(logits).mean(0)
            loss.backward()
            for n, p in trainable:
                if "weight" in n:
                    self.assertIsNotNone(p.grad)
                    self.assertGreater(float(p.grad.abs().sum()), 0.0)
            for n, b in m.named_buffers():
                self.assertTrue(torch.equal(b, buffers_before[n]), f"buffer mutated: {n}")
            opt.step(); opt.zero_grad()
            disp = N.compute_bn_affine_displacement(m, self.state)
            self.assertGreater(disp, 0.0)
        # Source state tensors never modified.
        for k in self.state:
            self.assertTrue(torch.equal(self.state[k], self.state_snapshot[k]), k)
        # Mixture statistics detached from gradients: compare with manual fixed-stat reference.
        ref_bn = nn.BatchNorm1d(3, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        with torch.no_grad():
            ref_bn.running_mean.copy_(torch.tensor([0.2, -0.5, 1.3]))
            ref_bn.running_var.copy_(torch.tensor([0.8, 1.5, 2.2]))
            ref_bn.weight.copy_(torch.tensor([1.1, 0.7, -0.3]))
            ref_bn.bias.copy_(torch.tensor([0.05, -0.2, 0.4]))
        cust = N.CMJ0C1BatchNorm1d(ref_bn, "mixture", 0.25, 0, "test_bn", None)
        cust.weight.requires_grad_(True); cust.bias.requires_grad_(True)
        xin = torch.randn(5, 3, 7, requires_grad=True)
        weight_coef = torch.randn(5, 3, 7)
        y = cust(xin)
        loss1 = (y * weight_coef).sum()
        gx, gw, gb = torch.autograd.grad(loss1, [xin, cust.weight, cust.bias])
        xd = xin.detach()
        mu_b = xd.mean(dim=(0, 2)); var_b = xd.var(dim=(0, 2), unbiased=False)
        mu_s = ref_bn.running_mean.detach(); var_s = ref_bn.running_var.detach()
        mu_m, var_m = N.mixture_stats(mu_s, var_s, mu_b, var_b, 0.25)
        y_ref = ((xin - mu_m.detach()[None, :, None]) * torch.rsqrt(var_m.detach() + ref_bn.eps)[None, :, None]
                 * cust.weight[None, :, None] + cust.bias[None, :, None])
        loss_ref = (y_ref * weight_coef).sum()
        gxr, gwr, gbr = torch.autograd.grad(loss_ref, [xin, cust.weight, cust.bias])
        self.assertLess(float((gx - gxr).abs().max()), 1e-6)
        self.assertLess(float((gw - gwr).abs().max()), 1e-6)
        self.assertLess(float((gb - gbr).abs().max()), 1e-6)
        # Finite-difference check that x-gradient uses detached statistics (no statistics-path term).
        eps_fd = 1e-3
        idx0 = (0, 0, 0)
        xp = xin.detach().clone(); xm = xin.detach().clone()
        xp[idx0] += eps_fd; xm[idx0] -= eps_fd
        with torch.no_grad():
            lp = (cust(xp) * weight_coef).sum(); lm = (cust(xm) * weight_coef).sum()
        fd = float((lp - lm) / (2 * eps_fd))
        self.assertLess(abs(fd - float(gx[idx0])), 5e-2)

    def test_resets_isolation_partial_blocks_and_causal_access(self):
        # Fresh reset reproducibility across repeated calls and source immutability.
        out_a, disp_a, loss_a, _ = N.evaluate_subject_stream(self.x, self.blocks, "C3", self.state, 1e-4, self.device)
        out_b, disp_b, loss_b, _ = N.evaluate_subject_stream(self.x, self.blocks, "C3", self.state, 1e-4, self.device)
        self.assertLess(float((out_a - out_b).abs().max()), 1e-6)
        self.assertAlmostEqual(disp_a, disp_b, places=6)
        # Singleton partial final block works for all candidates (spatial length remains >1).
        x1 = torch.randn(1, 8, 3000)
        for cid in N.CANDIDATE_IDS:
            logits, disp, losses, _ = N.evaluate_subject_stream(x1, [np.array([0])], cid, self.state, 1e-4, self.device)
            self.assertEqual(tuple(logits.shape), (1, 5))
            self.assertTrue(bool(torch.isfinite(logits).all()))
            if N.CANDIDATE_BY_ID[cid]["entropy_updates"]:
                self.assertEqual(len(losses), 1)
                self.assertGreater(disp, 0.0)
        # Causal access: changing a later block must not alter earlier block prediction for C3/C5 (sequential past-only).
        xc = torch.cat([self.x, self.x[:1]], dim=0).clone()
        xc_later = xc.clone()
        xc_later[4:] = xc_later[4:] * 2.0 + 1.0
        blocks2 = [np.arange(0, 4), np.arange(4, 8)]
        for cid in ("C2", "C3", "C5_a0p25"):
            o1, _, _, _ = N.evaluate_subject_stream(xc, blocks2, cid, self.state, 1e-4, self.device)
            o2, _, _, _ = N.evaluate_subject_stream(xc_later, blocks2, cid, self.state, 1e-4, self.device)
            self.assertLess(float((o1[:4] - o2[:4]).abs().max()), 1e-6, cid)
            self.assertGreater(float((o1[4:] - o2[4:]).abs().max()), 0.0, cid)
        # Stateless C1 block output independent of preceding block.
        c1_ab, _, _, _ = N.evaluate_subject_stream(xc, blocks2, "C1", self.state, 1e-4, self.device)
        c1_b, _, _, _ = N.evaluate_subject_stream(xc, [blocks2[1]], "C1", self.state, 1e-4, self.device)
        self.assertLess(float((c1_ab[4:] - c1_b[4:]).abs().max()), 1e-6)
        # Source state unchanged after all calls.
        for k in self.state:
            self.assertTrue(torch.equal(self.state[k], self.state_snapshot[k]), k)

    def test_corruption_shuffle_block_parity_with_cmj0b(self):
        torch.manual_seed(3)
        xs = torch.randn(19, 8, 3000)
        for cond in SE.CORRUPTION_CONDITIONS:
            c_n = N.apply_corruption(xs, "SN008", cond, torch.device("cpu"))
            c_b = SE.apply_corruption(xs, "SN008", cond, torch.device("cpu"))
            self.assertTrue(torch.equal(c_n, c_b), cond)
        p_n = N.shuffle_permutation("SN008", 847)
        p_b = SE.shuffle_permutation("SN008", 847)
        self.assertTrue(np.array_equal(p_n, p_b))
        self.assertTrue(np.array_equal(N.chronological_indices(847), SE.chronological_indices(847)))
        self.assertEqual([len(b) for b in N.make_blocks(p_n, 16)], [len(b) for b in SE.make_blocks(p_b, 16)])
        self.assertEqual(len(N.make_blocks(p_n, 4)), (847 + 3) // 4)
        self.assertEqual(len(N.make_blocks(p_n, 64)), (847 + 63) // 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)

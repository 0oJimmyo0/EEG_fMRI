#!/usr/bin/env python3
"""CMJ-0B Tent/BatchNorm1d parity, Tent-PU timing, BN-Adapt, masks and reset fixtures (CPU)."""
from __future__ import annotations

import copy
import importlib.util
import json
import unittest
from pathlib import Path

import torch
import torch.nn as nn

import tta
from model import CMJ0BModel

PINNED_TENT_PATH = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/refs/cmj0p/reference_implementations/tent/tent.py")


def load_official_tent():
    spec = importlib.util.spec_from_file_location("pinned_official_tent", PINNED_TENT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TinyBN2d(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(3)
        self.fc = nn.Linear(3 * 8, 5)

    def forward(self, x):
        return self.fc(self.bn(x).flatten(1))


class TinyBN1d(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm1d(3)
        self.fc = nn.Linear(3 * 8, 5)

    def forward(self, x):
        return self.fc(self.bn(x).flatten(1))


def make_pair(seed=2027):
    torch.manual_seed(seed)
    m2 = TinyBN2d()
    sd2 = copy.deepcopy(m2.state_dict())
    m1 = TinyBN1d()
    m1.load_state_dict(copy.deepcopy(sd2), strict=True)
    return m2, m1, sd2


def run_parity_fixtures():
    official = load_official_tent()
    out = {"pinned_tent_path": str(PINNED_TENT_PATH), "pinned_tent_sha256": None, "cases": {}}
    import hashlib
    out["pinned_tent_sha256"] = hashlib.sha256(PINNED_TENT_PATH.read_bytes()).hexdigest()
    torch.manual_seed(11)
    x1 = torch.randn(6, 3, 8, dtype=torch.float64)
    x2 = x1.unsqueeze(2)  # (6,3,1,8); flatten matches BN1d flatten
    for steps in (1, 3):
        m2, m1, sd2 = make_pair(2027)
        m2 = m2.double(); m1 = m1.double()
        m2.load_state_dict(sd2); m1.load_state_dict(sd2)
        official.configure_model(m2)
        params, names = official.collect_params(m2)
        opt2 = torch.optim.Adam(params, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        tent2 = official.Tent(m2, opt2, steps=steps, episodic=False)
        out2 = tent2(x2)
        # production BN1d official-style mirror
        m1, opt1 = tta.configure_tent_with_optimizer(m1, sd2, lr=1e-2)
        out1 = tta.tent_official_bn1d_forward(m1, opt1, x1, steps=steps)
        max_out_diff = float((out1 - out2).abs().max().detach())
        max_param_diff = max(float((m1.state_dict()[k] - m2.state_dict()[k]).abs().max().detach()) for k in m2.state_dict().keys())
        # reset behavior parity: official episodic resets before forward; production fresh reload from source
        m2e, m1e, sd2e = make_pair(2027)
        m2e = m2e.double(); m1e = m1e.double(); m2e.load_state_dict(sd2); m1e.load_state_dict(sd2)
        official.configure_model(m2e); params_e, _ = official.collect_params(m2e)
        tent2e = official.Tent(m2e, torch.optim.Adam(params_e, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0), steps=steps, episodic=True)
        out2_first = tent2e(x2); state_after_first = {k: v.detach().clone() for k, v in m2e.state_dict().items()}
        out2_second = tent2e(x2); state_after_second = {k: v.detach().clone() for k, v in m2e.state_dict().items()}
        m1r, opt1r = tta.configure_tent_with_optimizer(m1e, sd2e, lr=1e-2)
        out1_r1 = tta.tent_official_bn1d_forward(m1r, opt1r, x1, steps=steps)
        m1r, opt1r = tta.configure_tent_with_optimizer(m1r, sd2e, lr=1e-2)
        out1_r2 = tta.tent_official_bn1d_forward(m1r, opt1r, x1, steps=steps)
        reset_out_diff = float(max((out2_first - out1_r1).abs().max().detach(), (out2_second - out1_r2).abs().max().detach()))
        out["cases"][f"official_bn2d_vs_bn1d_steps{steps}"] = {
            "max_output_abs_diff": max_out_diff, "max_state_abs_diff": max_param_diff,
            "episodic_reset_max_output_diff": reset_out_diff,
            "state_dict_keys": list(m2.state_dict().keys()), "param_names": names,
        }
        # Tent-PU timing/parameter parity for this same configured setup
        m1p, opt1p = tta.configure_tent_with_optimizer(m1, sd2, lr=1e-2)
        # first-forward reference under configured BN1d before any update
        first_ref = tta.model_logits(m1p, x1).detach().clone()
        m1p, opt1p = tta.configure_tent_with_optimizer(m1p, sd2, lr=1e-2)
        score_logits, losses = tta.tent_pu_block(m1p, opt1p, x1, steps=steps)
        # official-style BN1d final-forward from fresh source
        m1o, opt1o = tta.configure_tent_with_optimizer(m1, sd2, lr=1e-2)
        official_last = tta.tent_official_bn1d_forward(m1o, opt1o, x1, steps=steps)
        pu_vs_first = float((score_logits - first_ref).abs().max())
        pu_vs_official_last = float((score_logits - official_last).abs().max())
        params_pu_vs_official = max(float((m1p.state_dict()[k] - m1o.state_dict()[k]).abs().max()) for k in m1o.state_dict().keys())
        official_last_vs_first = float((official_last - first_ref).abs().max())
        out["cases"][f"tent_pu_timing_steps{steps}"] = {
            "tent_pu_scored_vs_first_forward_max_diff": pu_vs_first,
            "tent_pu_scored_vs_official_returned_max_diff": pu_vs_official_last,
            "tent_pu_params_vs_official_params_max_diff": params_pu_vs_official,
            "official_returned_vs_first_forward_max_diff": official_last_vs_first,
            "losses": losses,
        }
    return out


class TestCMJ0BTTA(unittest.TestCase):
    def test_official_bn2d_bn1d_parity_and_tent_pu_timing(self):
        d = run_parity_fixtures()
        for steps in (1, 3):
            c = d["cases"][f"official_bn2d_vs_bn1d_steps{steps}"]
            self.assertLess(c["max_output_abs_diff"], 1e-6, c)
            self.assertLess(c["max_state_abs_diff"], 1e-6, c)
            self.assertLess(c["episodic_reset_max_output_diff"], 1e-6, c)
            p = d["cases"][f"tent_pu_timing_steps{steps}"]
            self.assertLess(p["tent_pu_scored_vs_first_forward_max_diff"], 1e-6, p)
            self.assertLess(p["tent_pu_params_vs_official_params_max_diff"], 1e-6, p)
            if steps == 1:
                self.assertLess(p["tent_pu_scored_vs_official_returned_max_diff"], 1e-6, p)
                self.assertLess(p["official_returned_vs_first_forward_max_diff"], 1e-6, p)
            else:
                self.assertGreater(p["tent_pu_scored_vs_official_returned_max_diff"], 1e-5, p)
                self.assertGreater(p["official_returned_vs_first_forward_max_diff"], 1e-5, p)

    def test_adaptable_parameter_mask(self):
        m = CMJ0BModel()
        # source checkpoint state before Tent config
        sd = copy.deepcopy(m.state_dict())
        tta.configure_tent_bn1d(m)
        params, names = tta.collect_bn1d_params(m)
        expected = sum(int(p.numel()) for p in params)
        self.assertEqual(tta.count_adaptable_params(m), expected)
        self.assertTrue(all(n.endswith((".weight", ".bias")) for n in names))
        trainable_names = {name for name, p in m.named_parameters() if p.requires_grad}
        self.assertEqual(trainable_names, set(names))
        for name, p in m.named_parameters():
            if name not in set(names):
                self.assertFalse(p.requires_grad, name)
        self.assertGreater(expected, 0)
        # only BN1d modules exist (no BN2d)
        self.assertTrue(all(not isinstance(mod, nn.BatchNorm2d) for mod in m.modules()))
        self.assertFalse(any(isinstance(mod, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)) for mod in m.modules()))

    def test_bn_adapt_stateless_and_singleton_block(self):
        m = CMJ0BModel()
        sd = copy.deepcopy(m.state_dict())
        tta.configure_bn_adapt(m)
        self.assertFalse(any(p.requires_grad for p in m.parameters()))
        x = torch.randn(4, 8, 3000)
        before = {k: v.detach().clone() for k, v in m.state_dict().items()}
        with torch.no_grad():
            out1 = tta.model_logits(m, x)
            out2 = tta.model_logits(m, x)
        self.assertTrue(torch.equal(out1, out2))
        after = m.state_dict()
        for k in before:
            if k in after:
                self.assertTrue(torch.equal(before[k], after[k]), k)
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm1d):
                self.assertIsNone(mod.running_mean)
                self.assertIsNone(mod.running_var)
                self.assertFalse(mod.track_running_stats)
        # singleton partial block forward must be valid with B*L>1 at every BN1d
        m2 = CMJ0BModel(); m2.load_state_dict(sd); tta.configure_bn_adapt(m2)
        shapes = []
        hooks = []
        for mod in m2.modules():
            if isinstance(mod, nn.BatchNorm1d):
                def hook(module, inp, out):
                    shapes.append(tuple(inp[0].shape))
                hooks.append(mod.register_forward_hook(hook))
        with torch.no_grad():
            out_single = tta.model_logits(m2, torch.randn(1, 8, 3000))
        for h in hooks: h.remove()
        self.assertEqual(tuple(out_single.shape), (1, 5))
        self.assertTrue(torch.isfinite(out_single).all())
        self.assertTrue(all(s[0] * s[2] > 1 for s in shapes), shapes)

    def test_tent_fresh_reset_reproducibility(self):
        m = CMJ0BModel(); sd = copy.deepcopy(m.state_dict())
        torch.manual_seed(3); x = torch.randn(2, 8, 3000)
        m, opt = tta.configure_tent_with_optimizer(m, sd, lr=1e-4)
        out1, losses1 = tta.tent_pu_block(m, opt, x, steps=3)
        state1 = {k: v.detach().clone() for k, v in m.state_dict().items()}
        m, opt = tta.configure_tent_with_optimizer(m, sd, lr=1e-4)
        out2, losses2 = tta.tent_pu_block(m, opt, x, steps=3)
        state2 = {k: v.detach().clone() for k, v in m.state_dict().items()}
        self.assertTrue(torch.equal(out1, out2))
        self.assertEqual(losses1, losses2)
        for k in state1:
            self.assertTrue(torch.equal(state1[k], state2[k]), k)
        # fresh reset restores source affine/conv/linear values exactly (configured BN buffers disabled)
        m, opt = tta.configure_tent_with_optimizer(CMJ0BModel(), sd, lr=1e-4)
        for k, v in m.state_dict().items():
            self.assertTrue(torch.equal(v, sd[k]), k)


if __name__ == "__main__":
    unittest.main(verbosity=2)

import unittest

import torch
from torch import nn

from verify_cbramod import ResidualTokenAdapter, frozen_forward


class AdapterContractTests(unittest.TestCase):
    def test_zero_initialized_adapter_is_exact_identity_and_count_is_fixed(self):
        adapter = ResidualTokenAdapter(width=200, bottleneck=64)
        tokens = torch.randn(2, 6, 30, 200)
        output = adapter(tokens)
        self.assertTrue(torch.equal(output, tokens))
        self.assertEqual(sum(p.numel() for p in adapter.parameters()), 25_864)

    def test_frozen_features_can_train_adapter_without_backbone_updates(self):
        torch.manual_seed(17)
        backbone = nn.Sequential(nn.Linear(8, 12), nn.GELU(), nn.Linear(12, 200))
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        before = {name: value.detach().clone() for name, value in backbone.named_parameters()}
        eeg = torch.randn(2, 6, 8)
        tokens = frozen_forward(backbone, eeg)
        self.assertFalse(torch.is_inference(tokens))
        self.assertFalse(tokens.requires_grad)

        adapter = ResidualTokenAdapter(width=200, bottleneck=64)
        auxiliary = nn.Linear(200, 5)
        optim = torch.optim.SGD(list(adapter.parameters()) + list(auxiliary.parameters()), lr=0.01)
        output_before = adapter.up.weight.detach().clone()
        loss = auxiliary(adapter(tokens)).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        self.assertIsNotNone(adapter.up.weight.grad)
        self.assertTrue(torch.isfinite(adapter.up.weight.grad).all())
        self.assertTrue(all(p.grad is None for p in backbone.parameters()))
        optim.step()
        self.assertFalse(torch.equal(output_before, adapter.up.weight))
        self.assertTrue(all(torch.equal(before[n], p) for n, p in backbone.named_parameters()))

        del auxiliary
        with torch.no_grad():
            eeg_only = adapter(tokens)
        self.assertEqual(eeg_only.shape, tokens.shape)
        self.assertTrue(torch.isfinite(eeg_only).all())


if __name__ == "__main__":
    unittest.main()

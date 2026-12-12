"""Exercise the patched official engine with an incomplete final batch."""
import unittest
import numpy as np
import torch
from engine import evaluate


class IdentityModel(torch.nn.Module):
    def forward(self, x):
        return x[:, 0, 0, :1]


class EngineTest(unittest.TestCase):
    def test_complete_scan_over_partial_batches(self):
        samples = torch.zeros(205, 1, 200)
        target = torch.arange(205, dtype=torch.float32)
        samples[:, 0, 0] = target * 100
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(samples, target), batch_size=64)
        out = evaluate(loader, IdentityModel(), torch.device('cpu'), ch_names=None,
                       metrics=['mse', 'corr'], is_binary=True)
        self.assertAlmostEqual(out['mse'], 0)
        self.assertAlmostEqual(out['corr'], 1)


if __name__ == '__main__':
    unittest.main()

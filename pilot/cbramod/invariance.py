"""Synthetic held-out-target permutation test through the upstream trainer."""
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, TensorDataset
from finetune_trainer import Trainer
from model import Regressor


def main():
    if torch.cuda.device_count() != 1 or 'A6000' not in torch.cuda.get_device_name():
        raise ValueError('Expected one A6000')
    torch.manual_seed(98)
    train_x, train_y = torch.randn(8, 800), torch.randn(8, 64)
    val_x, val_y = torch.randn(4, 800), torch.randn(4, 64)
    dev_x, dev_y = torch.randn(5, 800), torch.randn(5, 64)
    root = Path('.work/runs/cbramod-pilot')

    def run(dev_truth, label):
        torch.manual_seed(12345); torch.cuda.manual_seed_all(12345)
        m = Regressor(os.environ['CBRAMOD_CHECKPOINT'], frozen=True)
        train = DataLoader(TensorDataset(train_x, train_y), batch_size=4, shuffle=False)
        val = DataLoader(TensorDataset(val_x, val_y), batch_size=4, shuffle=False)
        params = SimpleNamespace(downstream_dataset='EEG-BOLD', optimizer='AdamW', multi_lr=True,
                                 lr=1e-4, batch_size=64, weight_decay=.05, frozen=True, epochs=2, clip_value=1.)
        t = Trainer(params, {'train': train, 'val': val, 'val_scans': [val]}, m)
        rows = t.train_for_bold(2, root/f'invariance-{label}.json')
        with torch.inference_mode():
            prediction = m(dev_x.cuda()).cpu()
        scoring = float(((prediction-dev_truth)**2).mean())
        return [p.detach().cpu().clone() for p in m.head.parameters()], rows, prediction, scoring

    first = run(dev_y, 'original')
    second = run(dev_y.flip(0), 'permuted')
    for a, b in zip(first[0], second[0]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    if first[1] != second[1]:
        raise ValueError('Calibration curve or selection changed')
    torch.testing.assert_close(first[2], second[2], rtol=0, atol=0)
    if first[3] == second[3]:
        raise ValueError('Permutation did not change scoring')
    (root/'invariance-passed.txt').write_text('Passed: weights, validation curves and predictions unchanged.\n')
    print('Synthetic held-out-target permutation passed')


if __name__ == '__main__':
    main()

"""Synthetic one-batch smoke through the official adapted regression trainer."""
import json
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
    out = Path('.work/runs/cbramod-pilot')
    torch.manual_seed(3)
    waves = torch.randn(2, 26, 16, 200)
    features = torch.randn(2, 800)
    target = torch.randn(2, 64)
    result = {}
    for arm in ('frozen', 'pretrained', 'random'):
        torch.manual_seed(12345)
        m = Regressor(None if arm == 'random' else os.environ['CBRAMOD_CHECKPOINT'], frozen=arm == 'frozen')
        x = features if arm == 'frozen' else waves
        loader = DataLoader(TensorDataset(x, target), batch_size=2, shuffle=False)
        params = SimpleNamespace(downstream_dataset='EEG-BOLD', optimizer='AdamW', multi_lr=True,
                                 lr=1e-4, batch_size=64, weight_decay=.05, frozen=arm == 'frozen',
                                 epochs=1, clip_value=1.)
        trainer = Trainer(params, {'train': loader, 'val': loader, 'val_scans': [loader]}, m)
        rows = trainer.train_for_bold(1, out/f'integration-{arm}.json')
        if len(rows) != 1 or rows[0]['optimizer_steps'] != 1 or not all(abs(x-1e-6) < 1e-12 for x in rows[0]['learning_rates']):
            raise ValueError('Training or scheduler step mismatch')
        result[arm] = rows[0]
        del trainer, m
        torch.cuda.empty_cache()
    (out/'integration.json').write_text(json.dumps(result, indent=2)+'\n')
    print('All three original-trainer synthetic batches passed')


if __name__ == '__main__':
    main()

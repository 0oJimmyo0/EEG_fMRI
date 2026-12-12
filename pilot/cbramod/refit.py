"""Refit one selected supervised arm on all four calibration participants."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from cbramod_guard import check_rows, checked_cache, check_samples
from extract import digest, read_run
from extract_frozen import preprocess, epochs
from finetune_trainer import Trainer
from model import Regressor
from unebolt_guard import verify_scan
from supervised_guard import verify


def main():
    verify()
    p = argparse.ArgumentParser()
    p.add_argument('arm', choices=('frozen', 'pretrained', 'random'))
    args = p.parse_args()
    root = Path('.work/runs/cbramod-pilot')
    manifest = json.loads((root/'manifest.json').read_text())
    choice = json.loads((root/f'{args.arm}-supervised-selected.json').read_text())
    count = choice['epoch']
    if not isinstance(count, int) or not 1 <= count <= 50:
        raise ValueError('Invalid selected epoch')
    if torch.cuda.device_count() != 1 or 'A6000' not in torch.cuda.get_device_name():
        raise ValueError('Expected one A6000')
    scans = manifest['roles']['calibration']
    check_rows(manifest, scans, 'train')
    prior = Path('.work/runs/unebolt-pilot')
    split = json.loads((prior/'manifest.json').read_text())['split']
    release = json.loads(Path('.work/data/neurobolt-release.json').read_text())
    files = {f['rfilename']: f for f in release['siblings']}
    checkpoint = Path(os.environ['CBRAMOD_CHECKPOINT'])
    if digest(checkpoint) != manifest['checkpoint_sha256']:
        raise ValueError('Checkpoint mismatch')
    records = []
    for scan in scans:
        verify_scan(scan, prior/'calibration-view', set(scans))
        with checked_cache(Path('.work/runs/neurobolt-round2/context')/f'{scan}.npz', manifest['context_hashes'][scan]) as z:
            y, frames, trigger = z['bold'].copy(), z['frames'].copy(), z['trigger_samples'].copy()
        if args.arm == 'frozen':
            info = manifest['features']['runs'][scan]
            if info['source'] != manifest['context_hashes'][scan]:
                raise ValueError('Stale feature cache')
            with checked_cache(prior/'cbramod-upstream'/f'{scan}.npz', info['sha256']) as z:
                check_samples(frames, trigger, z['frames'], z['triggers'], manifest['roi_order'], manifest['roi_order'])
                x = z['features'].astype(np.float32)
        else:
            eeg, ends, observed, actual_frames, qc = read_run(scan, Path(os.environ['NEUROBOLT_DATA']), files, manifest['channels'], split)
            if qc['channels'] != manifest['channels'] or not np.array_equal(observed, y):
                raise ValueError('Source differs')
            check_samples(actual_frames, ends, frames, trigger, qc['roi_columns'], manifest['roi_order'])
            x = epochs(preprocess(eeg, 'upstream'), ends, 'upstream').reshape(-1, 26, 16, 200)/100
            del eeg
        if y.shape != (567, 64) or not np.isfinite(y).all() or not np.isfinite(x).all():
            raise ValueError('Invalid sample arrays')
        records.append(TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))))
    generator = torch.Generator().manual_seed(manifest['seed'])
    loader = DataLoader(torch.utils.data.ConcatDataset(records), batch_size=64, shuffle=True, generator=generator)
    torch.manual_seed(manifest['seed']); torch.cuda.manual_seed_all(manifest['seed'])
    model = Regressor(None if args.arm == 'random' else checkpoint, frozen=args.arm == 'frozen')
    params = SimpleNamespace(downstream_dataset='EEG-BOLD', optimizer='AdamW', multi_lr=True,
                             lr=1e-4, batch_size=64, weight_decay=.05, frozen=args.arm == 'frozen',
                             epochs=50, clip_value=1.)
    trainer = Trainer(params, {'train': loader, 'val': [], 'val_scans': []}, model)
    out = root/f'{args.arm}-refit'
    out.mkdir(mode=0o700, exist_ok=False)
    trainer.train_for_bold(count, out/'curve.json')
    torch.save({'model': model.state_dict(), 'epoch': count, 'arm': args.arm}, out/'checkpoint.pth')
    print(f'Refit {args.arm} through epoch {count}')


if __name__ == '__main__':
    main()

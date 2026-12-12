"""Train a single calibration fold with the minimally adapted upstream trainer."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from cbramod_guard import check_fold, check_rows, check_samples, checked_cache
from extract import digest, read_run
from extract_frozen import preprocess, epochs
from finetune_trainer import Trainer
from model import Regressor
from unebolt_guard import verify_scan


def main():
    p = argparse.ArgumentParser()
    p.add_argument('arm', choices=('frozen', 'pretrained', 'random'))
    p.add_argument('fold', type=int, choices=range(4))
    args = p.parse_args()
    root = Path('.work/runs/cbramod-pilot')
    manifest = json.loads((root/'manifest.json').read_text())
    if (not (root/'preflight.json').is_file() or not (root/'replay.json').is_file()
            or not (root/'verification-gate.json').is_file()):
        raise ValueError('Verification gates not passed')
    seal = json.loads((root/'code-manifest.json').read_text())
    if digest(root/'manifest.json') != seal['data_manifest_sha256'] or any(digest(Path(path)) != expected for path, expected in seal['code_sha256'].items()):
        raise ValueError('Run code or data manifest changed after sealing')
    if torch.cuda.device_count() != 1 or 'A6000' not in torch.cuda.get_device_name():
        raise ValueError('Expected one A6000')
    scans = manifest['roles']['calibration']
    train, val = scans[:args.fold]+scans[args.fold+1:], [scans[args.fold]]
    check_fold(manifest, train, val)
    prior = Path('.work/runs/unebolt-pilot')
    split = json.loads((prior/'manifest.json').read_text())['split']
    release = json.loads(Path('.work/data/neurobolt-release.json').read_text())
    files = {f['rfilename']: f for f in release['siblings']}
    checkpoint = Path(os.environ['CBRAMOD_CHECKPOINT'])
    if digest(checkpoint) != manifest['checkpoint_sha256']:
        raise ValueError('Checkpoint mismatch')
    records = {}
    for scan in train + val:
        check_rows(manifest, [scan], 'train' if scan in train else 'validation')
        verify_scan(scan, prior/'calibration-view', set(scans))
        with checked_cache(Path('.work/runs/neurobolt-round2/context')/f'{scan}.npz', manifest['context_hashes'][scan]) as z:
            y, frames, trigger = z['bold'].copy(), z['frames'].copy(), z['trigger_samples'].copy()
        if y.shape != (567, 64) or not np.isfinite(y).all():
            raise ValueError('Target shape or finiteness mismatch')
        if args.arm == 'frozen':
            info = manifest['features']['runs'][scan]
            if info['source'] != manifest['context_hashes'][scan]:
                raise ValueError('Stale features')
            with checked_cache(prior/'cbramod-upstream'/f'{scan}.npz', info['sha256']) as z:
                check_samples(frames, trigger, z['frames'], z['triggers'], manifest['roi_order'], manifest['roi_order'])
                x = z['features'].astype(np.float32)
            if x.shape != (567, 800):
                raise ValueError('Feature shape mismatch')
        else:
            eeg, ends, observed, actual_frames, qc = read_run(scan, Path(os.environ['NEUROBOLT_DATA']), files, manifest['channels'], split)
            if qc['channels'] != manifest['channels'] or not np.array_equal(observed, y):
                raise ValueError('EEG/BOLD source differs from cache')
            check_samples(actual_frames, ends, frames, trigger, qc['roi_columns'], manifest['roi_order'])
            x = epochs(preprocess(eeg, 'upstream'), ends, 'upstream').reshape(-1, 26, 16, 200) / 100
            del eeg
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite input')
        records[scan] = (torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)))
    data = lambda scan: TensorDataset(*records[scan])
    g = torch.Generator().manual_seed(manifest['seed'])
    trainset = torch.utils.data.ConcatDataset([data(s) for s in train])
    trainloader = DataLoader(trainset, batch_size=64, shuffle=True, generator=g)
    valloader = DataLoader(data(val[0]), batch_size=64, shuffle=False)
    torch.manual_seed(manifest['seed']); torch.cuda.manual_seed_all(manifest['seed'])
    model = Regressor(None if args.arm == 'random' else checkpoint, frozen=args.arm == 'frozen')
    params = SimpleNamespace(downstream_dataset='EEG-BOLD', optimizer='AdamW', multi_lr=True,
                             lr=1e-4, batch_size=64, weight_decay=.05, frozen=args.arm == 'frozen',
                             epochs=50, clip_value=1.)
    trainer = Trainer(params, {'train': trainloader, 'val': valloader, 'val_scans': [valloader]}, model)
    out = root/f'{args.arm}-fold{args.fold}'
    out.mkdir(mode=0o700, exist_ok=False)
    trainer.train_for_bold(50, out/'curve.json')


if __name__ == '__main__':
    main()

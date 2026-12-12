"""Score one frozen refit and matched ridge references on development scans."""
import argparse
import json
import os
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
import torch
from audit import audited, cache, CHANNELS
from c0 import draws, score
from dataset_maker import get_datasets, preproc
from engine import evaluate
from evaluate import summarize
from extract import digest
from guard import require_calibration_view
from scaling_ridge import evaluate as evaluate_ridge
from openpyxl import load_workbook
from scaling_guard import validate_folds, expected_validation_groups
from protocol import allowed_scans
from readouts import Session
from scan_metrics import ScanAccumulator
import main as upstream
import utils

ROOT = Path('.work/runs/neurobolt-scaling-12')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('native',))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or 'A6000' not in torch.cuda.get_device_name():
        raise ValueError('Expected exactly one A6000')
    feature_check = json.loads((ROOT / 'feature-verification.json').read_text())
    if feature_check != {'calibration_scans': 15, 'mode': 'upstream', 'band_dimensions': 520, 'labram_dimensions': 800}:
        raise ValueError('Calibration feature provenance verification is incomplete')
    epoch = int((ROOT / f'{args.mode}-selected-epoch.txt').read_text())
    refit = ROOT / f'{args.mode}-refit'
    checkpoints = list(refit.glob(f'**/checkpoint-epoch{epoch}.pth'))
    if len(checkpoints) != 1 or len((refit / 'log.txt').read_text().splitlines()) != epoch + 1:
        raise ValueError('Expected a completed selected-epoch calibration refit')
    if args.mode == 'release' and not (ROOT / 'native-complete.json').is_file():
        raise ValueError('Native evaluation must be complete first')
    split = json.loads((ROOT / 'calibration-manifest.json').read_text())['split']
    fit = list(allowed_scans(split, ('train',)))
    folds = []
    for i in range(4):
        sheet = load_workbook(ROOT / f'fold-{i}.xlsx', read_only=True, data_only=True)['fold1']
        rows = list(sheet.values)[1:]
        folds.append(([r[0] for r in rows if r[1] == 1], [r[0] for r in rows if r[2] == 1]))
    validate_folds(split, fit, folds, budget=12)
    if tuple(frozenset(s.split('-', 1)[0] for s in val) for _, val in folds) != expected_validation_groups(split):
        raise ValueError('Fold membership differs from prespecified assignments')
    dev = allowed_scans(split, ('dev',))
    chosen = [*fit, *dev]
    audit = audited()
    session = Session.__new__(Session)
    session.split, session.dev, session.scans = split, dev, allowed_scans(split)
    session.targets, session.sources, session.manifests = {}, {}, {}
    for scan in chosen:
        with cache(scan, 'context', audit) as z:
            session.targets[scan] = z['bold'].astype(np.float64)
            session.sources[scan] = (audit['hashes'][scan]['context'], z['frames'].copy(), z['trigger_samples'].copy())
    metadata = json.loads(Path('.work/data/neurobolt-release.json').read_text())
    files = {x['rfilename']: x for x in metadata['siblings']}
    source = Path(os.environ['NEUROBOLT_DATA'])
    view = ROOT / 'development-view'
    for folder in ('EEG', 'fMRI_difumo'):
        (view / folder).mkdir(parents=True, exist_ok=True, mode=0o700)
    for scan in dev:
        for folder, suffix in (('EEG', '_eeg.set'), ('EEG', '_eeg.fdt'), ('fMRI_difumo', '_difumo64_roi.pkl')):
            path = view / folder / (scan + suffix)
            src = source / folder / (scan + suffix)
            if path.is_symlink():
                if path.resolve() != src.resolve():
                    raise ValueError('Unexpected development link')
            elif path.exists():
                raise ValueError('Unexpected file in development view')
            else:
                path.symlink_to(src)
    require_calibration_view(view, set(dev))
    b, a = butter(5, .15 / (.5 / 2.1), btype='low')
    targets = {}
    for scan in chosen:
        key = f'fMRI_difumo64/{scan}_difumo64_roi.pkl'
        path = source / 'fMRI_difumo' / f'{scan}_difumo64_roi.pkl'
        if digest(path) != files[key]['lfs']['sha256']:
            raise ValueError('BOLD checksum mismatch')
        frame = pd.read_pickle(path)
        if list(frame.columns).count('Thalamus') != 1:
            raise ValueError('Thalamus label is not unique')
        y = frame[['Thalamus']].to_numpy().T
        if args.mode == 'native':
            y = preproc.normalize_data(filtfilt(b, a, y, axis=1))[0]
        targets[scan] = y.T[session.sources[scan][1]].astype(np.float64)
        roi = audit['roi_order'].index('Thalamus')
        if args.mode == 'release' and not np.array_equal(targets[scan].astype(np.float32), session.targets[scan][:, roi:roi+1].astype(np.float32)):
            raise ValueError('Release target samples differ from reference caches')
    mean = np.concatenate([targets[s] for s in fit]).mean(0)
    ckpt = torch.load(checkpoints[0], map_location='cpu', weights_only=False)
    if ckpt['epoch'] != epoch:
        raise ValueError('Wrong checkpoint epoch')
    model = upstream.get_models(ckpt['args'])
    model.load_state_dict(ckpt['model'], strict=True)
    model.cuda().eval()
    get_datasets._PERMITTED_SCANS = frozenset(dev)
    participant_metrics, author_metrics, predictions = {}, ScanAccumulator(), {}
    for scan in dev:
        sub, run = map(int, re.findall(r'\d+', scan))
        raw, frame, labels = get_datasets.download_vu_dataset(sub, run, str(view))
        raw.load_data(); raw.filter(l_freq=.5, h_freq=None, verbose='ERROR')
        y = frame[['Thalamus']].to_numpy().T
        if args.mode == 'native':
            y = preproc.normalize_data(filtfilt(b, a, y, axis=1))[0]
        data, epoching = preproc.epoching_seq2one(raw, y, -16, 0, 'R149', crop=3200)
        if not np.array_equal(epoching.selection, session.sources[scan][1]):
            raise ValueError('Development frames differ from reference')
        eeg = get_datasets.convert_to_tensor(data['eeg'])
        truth = get_datasets.convert_to_tensor(data['fmri']).squeeze(-1)
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(eeg, truth), batch_size=64)
        result = evaluate(loader, model, torch.device('cuda'), ch_names=CHANNELS, metrics=['mse', 'corr'],
                          return_predictions=True)
        pred, observed = result['predictions'], result['targets']
        if not np.allclose(observed, targets[scan], rtol=1e-6, atol=1e-6):
            raise ValueError('Metric targets differ from reference targets')
        predictions[scan] = pred
        participant_metrics[scan] = score(pred, targets[scan], mean)
        participant_metrics[scan].update(mse=float(np.mean((pred-observed)**2)), prediction_variance=float(np.var(pred)), target_variance=float(np.var(targets[scan])))
        author_metrics.add(scan, pred, observed)
    aggregate = {'neurobolt': {'common': summarize(participant_metrics)['average'], 'per_participant': summarize(participant_metrics)['per_participant'],
                               'author': author_metrics.summarize(utils.get_metrics)['scan_macro']},
                 'selected_epoch_zero_based': epoch}
    for name, field in [('band_power', 'band'), ('frozen_labram', 'temporal')]:
        features = {s: session.pool(s, 'upstream')[field] for s in chosen}
        rows, ridge_predictions = evaluate_ridge(features, targets, fit, dev, folds)
        for objective, predicted in ridge_predictions.items():
            author = ScanAccumulator()
            for scan, prediction in predicted.items():
                author.add(scan, prediction, targets[scan])
            rows[objective]['author'] = author.summarize(utils.get_metrics)['scan_macro']
            np.savez_compressed(ROOT / f'{args.mode}-{name}-{objective}-predictions.npz', **predicted)
        aggregate[name] = rows
        fit4 = next(draws(split))[1]
        people4 = sorted({s.split('-', 1)[0] for s in fit4})
        folds4 = [([s for s in fit4 if s.split('-', 1)[0] != held],
                   [s for s in fit4 if s.split('-', 1)[0] == held]) for held in people4]
        rows4, _ = evaluate_ridge(features, targets, fit4, dev, folds4)
        aggregate[name + '_four_participant'] = rows4
    previous = np.load('.work/runs/neurobolt-replication/native-neurobolt-predictions.npz', allow_pickle=False)
    paired = {}
    for scan in dev:
        if scan not in previous or previous[scan].shape != predictions[scan].shape:
            raise ValueError('Previous bridge predictions are not aligned')
        old = score(previous[scan], targets[scan], mean)
        new = score(predictions[scan], targets[scan], mean)
        paired[scan] = {'delta_r': new['roi_r'] - old['roi_r']}
    aggregate['paired_vs_four'] = summarize(paired)
    np.savez_compressed(ROOT / f'{args.mode}-neurobolt-predictions.npz', **predictions)
    (ROOT / f'{args.mode}-complete.json').write_text(json.dumps(aggregate, indent=2) + '\n')
    print(json.dumps({'mode': args.mode, 'neurobolt': aggregate['neurobolt']}, indent=2))


if __name__ == '__main__':
    main()

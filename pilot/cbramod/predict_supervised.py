"""Run frozen supervised refits on dev EEG; never open development targets."""
import argparse
import json
import os
from pathlib import Path

import mne
import numpy as np
import torch
from cbramod_guard import check_rows, checked_cache
from extract import digest
from extract_frozen import epochs, preprocess
from model import Regressor
from supervised_guard import verify


def main():
    verify()
    p = argparse.ArgumentParser()
    p.add_argument('arm', choices=('frozen', 'pretrained', 'random'))
    args = p.parse_args()
    root = Path('.work/runs/cbramod-pilot')
    manifest = json.loads((root/'manifest.json').read_text())
    selection = json.loads((root/f'{args.arm}-supervised-selected.json').read_text())
    if torch.cuda.device_count() != 1 or 'A6000' not in torch.cuda.get_device_name():
        raise ValueError('Expected one A6000')
    ckpt = torch.load(root/f'{args.arm}-refit'/'checkpoint.pth', map_location='cpu', weights_only=True)
    if ckpt['epoch'] != selection['epoch'] or ckpt['arm'] != args.arm:
        raise ValueError('Refit does not match selection')
    model = Regressor(None, frozen=args.arm == 'frozen')
    model.load_state_dict(ckpt['model'], strict=True)
    model.cuda().eval()
    result = {}
    for scan in manifest['roles']['development']:
        check_rows(manifest, [scan], 'development')
        with checked_cache(Path('.work/runs/neurobolt-round2/context')/f'{scan}.npz', manifest['context_hashes'][scan]) as z:
            frames, expected = z['frames'].copy(), z['trigger_samples'].copy()
        if args.arm == 'frozen':
            info = manifest['features']['runs'][scan]
            if info['source'] != manifest['context_hashes'][scan]:
                raise ValueError('Feature source mismatch')
            with checked_cache(Path('.work/runs/unebolt-pilot/cbramod-upstream')/f'{scan}.npz', info['sha256']) as z:
                if not np.array_equal(z['frames'], frames) or not np.array_equal(z['triggers'], expected):
                    raise ValueError('Feature alignment mismatch')
                inputs = z['features'].astype(np.float32)
        else:
            source = Path(os.environ['NEUROBOLT_DATA'])/'EEG'
            for suffix in ('_eeg.set', '_eeg.fdt'):
                if digest(source/f'{scan}{suffix}') != manifest['sources'][scan][f'EEG_set/{scan}{suffix}']:
                    raise ValueError('EEG checksum mismatch')
            raw = mne.io.read_raw_eeglab(source/f'{scan}_eeg.set', preload=True, verbose='ERROR')
            names = [name.upper().rstrip("'") for name in raw.ch_names]
            picks = [i for i, name in enumerate(names) if name in manifest['channels']]
            if [names[i] for i in picks] != manifest['channels']:
                raise ValueError('Channel ordering mismatch')
            events, labels = mne.events_from_annotations(raw, verbose='ERROR')
            events = events[events[:, 2] == labels['R149']]
            if raw.info['sfreq'] != 200:
                raw, events = raw.resample(200, events=events, verbose='ERROR')
            if not np.array_equal((events[:, 0]-raw.first_samp)[frames], expected):
                raise ValueError('Trigger alignment mismatch')
            signal = preprocess(raw.get_data(picks=picks, units='uV').astype(np.float32), 'upstream')
            inputs = epochs(signal, expected, 'upstream').reshape(-1, 26, 16, 200)/100
        if not np.isfinite(inputs).all():
            raise ValueError('Nonfinite inputs')
        pred = []
        with torch.inference_mode():
            for i in range(0, len(inputs), 64):
                pred.append(model(torch.from_numpy(inputs[i:i+64]).cuda()).cpu().numpy())
        result[scan] = np.concatenate(pred)
        if result[scan].shape != (567, 64) or not np.isfinite(result[scan]).all():
            raise ValueError('Invalid predictions')
    out = root/f'{args.arm}-supervised-predictions.npz'
    if out.exists():
        raise ValueError('Predictions already exist')
    np.savez_compressed(out, **result)
    print(f'Saved {len(result)} target-independent predictions')


if __name__ == '__main__':
    main()

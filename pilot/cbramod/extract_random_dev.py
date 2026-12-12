"""Extract frozen random dev inputs after alpha selection, without opening BOLD."""
import json
import os
from pathlib import Path

import mne
import numpy as np
import torch
from cbramod_guard import check_rows, checked_cache
from extract import digest
from extract_frozen import encode, epochs, preprocess
from model import Regressor
from stage_guard import verify


def main():
    verify()
    root = Path('.work/runs/cbramod-pilot')
    if not (root/'random-selected.json').is_file():
        raise ValueError('Calibration selection must be frozen first')
    manifest = json.loads((root/'manifest.json').read_text())
    if torch.cuda.device_count() != 1 or 'A6000' not in torch.cuda.get_device_name():
        raise ValueError('Expected one A6000')
    torch.manual_seed(manifest['seed']); torch.cuda.manual_seed_all(manifest['seed'])
    backbone = Regressor(None, frozen=True).backbone.cuda().eval()
    dest = root/'random-development'
    dest.mkdir(mode=0o700, exist_ok=False)
    records = {}
    for scan in manifest['roles']['development']:
        check_rows(manifest, [scan], 'development')
        source = Path(os.environ['NEUROBOLT_DATA'])/'EEG'
        for suffix in ('_eeg.set', '_eeg.fdt'):
            key = f'EEG_set/{scan}{suffix}'
            if digest(source/f'{scan}{suffix}') != manifest['sources'][scan][key]:
                raise ValueError('EEG source checksum mismatch')
        raw = mne.io.read_raw_eeglab(source/f'{scan}_eeg.set', preload=True, verbose='ERROR')
        names = [name.upper().rstrip("'") for name in raw.ch_names]
        picks = [i for i, name in enumerate(names) if name in manifest['channels']]
        if [names[i] for i in picks] != manifest['channels']:
            raise ValueError('Channel order mismatch')
        events, labels = mne.events_from_annotations(raw, verbose='ERROR')
        events = events[events[:, 2] == labels['R149']]
        if raw.info['sfreq'] != 200:
            raw, events = raw.resample(200, events=events, verbose='ERROR')
        triggers = events[:, 0]-raw.first_samp
        with checked_cache(Path('.work/runs/neurobolt-round2/context')/f'{scan}.npz', manifest['context_hashes'][scan]) as z:
            frames, expected = z['frames'].copy(), z['trigger_samples'].copy()
        if len(frames) != 567 or len(np.unique(frames)) != 567 or not np.array_equal(triggers[frames], expected):
            raise ValueError('Development trigger mismatch')
        signal = preprocess(raw.get_data(picks=picks, units='uV').astype(np.float32), 'upstream')
        values = [encode(backbone, epochs(signal, expected[i:i+16], 'upstream'), 'cbramod', None)
                  for i in range(0, len(expected), 16)]
        features = np.concatenate(values)
        if features.shape != (567, 800) or not np.isfinite(features).all():
            raise ValueError('Invalid features')
        output = dest/f'{scan}.npz'
        np.savez_compressed(output, frames=frames, triggers=expected, features=features)
        records[scan] = {'sha256': digest(output), 'source': manifest['context_hashes'][scan]}
        print(f'Completed {len(records)} development scans', flush=True)
    (root/'random-development.json').write_text(json.dumps({'seed': manifest['seed'], 'runs': records})+'\n')


if __name__ == '__main__':
    main()

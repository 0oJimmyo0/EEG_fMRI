"""Extract random official features for calibration scans only."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from cbramod_guard import check_rows, checked_cache, check_samples
from extract import digest, read_run
from extract_frozen import encode, epochs, preprocess
from model import Regressor
from unebolt_guard import verify_scan


def main():
    root = Path('.work/runs/cbramod-pilot')
    if not (root/'verification-gate.json').is_file():
        raise ValueError('Verification gate not passed')
    manifest = json.loads((root/'manifest.json').read_text())
    seal = json.loads((root/'code-manifest.json').read_text())
    if digest(root/'manifest.json') != seal['data_manifest_sha256'] or any(digest(Path(p)) != h for p, h in seal['code_sha256'].items()):
        raise ValueError('Unsealed code or manifest')
    if torch.cuda.device_count() != 1 or 'A6000' not in torch.cuda.get_device_name():
        raise ValueError('Expected one A6000')
    prior = Path('.work/runs/unebolt-pilot')
    split = json.loads((prior/'manifest.json').read_text())['split']
    metadata = json.loads(Path('.work/data/neurobolt-release.json').read_text())
    files = {f['rfilename']: f for f in metadata['siblings']}
    torch.manual_seed(manifest['seed']); torch.cuda.manual_seed_all(manifest['seed'])
    backbone = Regressor(None, frozen=True).backbone.cuda().eval()
    dest = root/'random-calibration'
    dest.mkdir(mode=0o700, exist_ok=False)
    records = {}
    allowed = manifest['roles']['calibration']
    for scan in allowed:
        check_rows(manifest, [scan], 'train')
        verify_scan(scan, prior/'calibration-view', set(allowed))
        eeg, ends, target, frames, qc = read_run(scan, Path(os.environ['NEUROBOLT_DATA']), files, manifest['channels'], split)
        if qc['channels'] != manifest['channels']:
            raise ValueError('Channel order mismatch')
        with checked_cache(Path('.work/runs/neurobolt-round2/context')/f'{scan}.npz', manifest['context_hashes'][scan]) as z:
            check_samples(frames, ends, z['frames'], z['trigger_samples'], qc['roi_columns'], manifest['roi_order'])
            if not np.array_equal(target, z['bold']):
                raise ValueError('Target alignment mismatch')
        signal = preprocess(eeg, 'upstream')
        values = [encode(backbone, epochs(signal, ends[i:i+16], 'upstream'), 'cbramod', None)
                  for i in range(0, len(ends), 16)]
        features = np.concatenate(values)
        if features.shape != (567, 800) or not np.isfinite(features).all():
            raise ValueError('Invalid features')
        output = dest/f'{scan}.npz'
        np.savez_compressed(output, frames=frames, triggers=ends, features=features)
        records[scan] = {'sha256': digest(output), 'source': manifest['context_hashes'][scan]}
        print(f'Completed {len(records)} of {len(allowed)} calibration scans', flush=True)
    (root/'random-calibration.json').write_text(json.dumps({'seed': manifest['seed'], 'runs': records})+'\n')


if __name__ == '__main__':
    main()

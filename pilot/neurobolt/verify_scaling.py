"""Verify authorized scans against the original NeuroBOLT loader and epoching."""
import json
import os
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt
from audit import CHANNELS
from c0 import draws
from protocol import allowed_scans
from extract import RELEASE, read_run
from extract_frozen import preprocess, epochs
from dataset_maker import get_datasets, preproc


def main():
    private = Path('.work/runs/neurobolt-scaling-12')
    manifest = json.loads((private / 'calibration-manifest.json').read_text())
    split, draw = manifest['split'], manifest['draw']
    if set(draw) != set(allowed_scans(split, ('train',))) or len(draw) != 15:
        raise ValueError('Unexpected approved training partition')
    dev = allowed_scans(split, ('dev',))
    metadata = json.loads(Path('.work/data/neurobolt-release.json').read_text())
    if metadata['sha'] != RELEASE:
        raise ValueError('Unexpected release')
    files = {f['rfilename']: f for f in metadata['siblings']}
    root = Path(os.environ['NEUROBOLT_DATA'])
    get_datasets._PERMITTED_SCANS = frozenset([*draw, *dev])
    results = {}
    for scan in [*draw, *dev]:
        eeg, ends, bold, frames, qc = read_run(scan, root, files, CHANNELS, split)
        import re
        sub, run = map(int, re.findall(r'\d+', scan))
        raw, frame, labels = get_datasets.download_vu_dataset(sub, run, str(root))
        if labels.count('Thalamus') != 1 or qc['channels'] != CHANNELS:
            raise ValueError('Target or channels mismatch')
        boundary = [{'onset': float(a['onset']), 'duration': float(a['duration']), 'description': str(a['description'])}
                    for a in raw.annotations if 'boundary' in str(a['description']).lower()]
        boundary_overlap = sum(int(np.sum((ends / 200 > b['onset'] - raw.first_time) &
                                      (ends / 200 - 16 < b['onset'] - raw.first_time + b['duration'])))
                               for b in boundary)
        raw.load_data()
        raw.filter(l_freq=0.5, h_freq=None, verbose='ERROR')
        original_target = frame[['Thalamus']].to_numpy().T
        b, a = butter(5, 0.15 / (0.5 / 2.1), btype='low')
        native = preproc.normalize_data(filtfilt(b, a, original_target, axis=1))[0]
        data, epochs_original = preproc.epoching_seq2one(raw, native, -16, 0, 'R149', crop=3200)
        if not np.array_equal(epochs_original.selection, frames):
            raise ValueError('Frame indices differ')
        original = np.asarray(data['eeg'])
        compared = epochs(preprocess(eeg, 'upstream'), ends, 'upstream')
        diff = np.max(np.abs(original - compared))
        if not np.isfinite(diff) or diff > .001 or not np.isfinite(np.asarray(data['fmri'])).all():
            raise ValueError('Preprocessing mismatch or invalid target')
        roi_labels = frame.drop(columns=['global signal clean', 'global signal raw']).columns.tolist()
        if not np.array_equal(frame['Thalamus'].to_numpy(dtype=np.float32)[frames], bold[:, roi_labels.index('Thalamus')]):
            raise ValueError('Release target alignment mismatch')
        results[scan] = {'frames': len(frames), 'eeg_max_difference_uv': float(diff), 'boundaries': boundary,
                         'sample_rate_before_resampling': qc['source_rate'], 'epoch_boundary_overlaps': boundary_overlap}
        print(f'Verified {len(results)} of {len(draw) + len(dev)} permitted scans', flush=True)
    (private / 'scan-verification.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()

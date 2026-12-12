"""Create four permitted LOPO splits and a calibration-only UnEBOLT data view."""
import json
import os
from pathlib import Path
import yaml
from unebolt_guard import validate_split, validate_view

root = Path('.work/runs/unebolt-pilot')
prior = Path('.work/runs/neurobolt-replication')
manifest = json.loads((prior / 'calibration-manifest.json').read_text())
draw = manifest['draw']
people = sorted({s.split('-', 1)[0] for s in draw})
if len(people) != 4:
    raise ValueError('Expected original four-person draw')
root.mkdir(parents=True, exist_ok=True, mode=0o700)
(root / 'manifest.json').write_text(json.dumps(manifest)+'\n')
(root / 'manifest.json').chmod(0o600)
view = root / 'calibration-view'
for src, dst, suffixes in [('EEG', 'EEG_set', ('_eeg.set', '_eeg.fdt')),
                            ('fMRI_difumo', 'fMRI_difumo64', ('_difumo64_roi.pkl',))]:
    (view / dst).mkdir(parents=True, exist_ok=True, mode=0o700)
    for scan in draw:
        for suffix in suffixes:
            target = (prior / 'calibration-view' / src / (scan + suffix)).resolve()
            link = view / dst / (scan + suffix)
            if not target.is_file(): raise FileNotFoundError('Missing authorized component')
            if link.is_symlink():
                if link.resolve() != target: raise ValueError('Wrong prior source')
            elif link.exists(): raise ValueError('Unexpected file')
            else: link.symlink_to(target)
validate_view(view, set(draw))
for i, held in enumerate(people + [None]):
    split = {'train': [s for s in draw if not held or s.split('-', 1)[0] != held],
             'val': [s for s in draw if held and s.split('-', 1)[0] == held], 'test': []}
    validate_split(manifest, split, refit=held is None)
    path = root / ('refit.yaml' if held is None else f'fold-{i}.yaml')
    if path.exists(): raise FileExistsError('Refuse to overwrite existing fold')
    path.write_text(yaml.safe_dump(split)); path.chmod(0o600)
print('Prepared four guarded calibration folds and one refit.')

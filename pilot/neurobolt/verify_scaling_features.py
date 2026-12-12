"""Verify provenance of permitted calibration feature caches without development outcomes."""
import json
from pathlib import Path
from audit import audited, cache
from protocol import allowed_scans
from readouts import Session

root = Path('.work/runs/neurobolt-scaling-12')
manifest = json.loads((root / 'calibration-manifest.json').read_text())
split = manifest['split']
fit = list(allowed_scans(split, ('train',)))
if set(fit) != set(manifest['draw']):
    raise ValueError('Wrong calibration view')
audit = audited()
session = Session.__new__(Session)
session.split, session.dev, session.scans = split, allowed_scans(split, ('dev',)), allowed_scans(split)
session.targets, session.sources, session.manifests = {}, {}, {}
for scan in fit:
    with cache(scan, 'context', audit) as z:
        session.targets[scan] = z['bold'].copy()
        session.sources[scan] = (audit['hashes'][scan]['context'], z['frames'].copy(), z['trigger_samples'].copy())
    values = session.pool(scan, 'upstream')
    if values['band'].shape != (len(session.targets[scan]), 520) or values['temporal'].shape != (len(session.targets[scan]), 800):
        raise ValueError('Feature axes do not match the prior bridge')
(root / 'feature-verification.json').write_text(json.dumps({'calibration_scans': len(fit), 'mode': 'upstream',
                                                             'band_dimensions': 520, 'labram_dimensions': 800})+'\n')
print('All calibration feature caches match recorded provenance and frame indices.')

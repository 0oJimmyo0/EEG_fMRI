"""Pin the supervised selection, refit, prediction and scoring code."""
import hashlib
import json
from pathlib import Path
from stage_guard import verify as verify_prior

ROOT = Path('.work/runs/cbramod-pilot')
FILES = [Path('pilot/cbramod')/s for s in ('supervised_guard.py', 'select_epoch.py', 'refit.py', 'predict_supervised.py', 'score_supervised.py')]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    verify_prior()
    m = json.loads((ROOT/'supervised-manifest.json').read_text())
    if m['previous_stage_sha256'] != sha(ROOT/'stage-manifest.json') or any(m['files'][str(p)] != sha(p) for p in FILES):
        raise ValueError('Supervised code changed after sealing')


if __name__ == '__main__':
    verify_prior()
    path = ROOT/'supervised-manifest.json'
    if path.exists():
        raise ValueError('Supervised manifest already exists')
    path.write_text(json.dumps({'previous_stage_sha256': sha(ROOT/'stage-manifest.json'), 'files': {str(p): sha(p) for p in FILES}}, indent=2)+'\n')
    path.chmod(0o600)

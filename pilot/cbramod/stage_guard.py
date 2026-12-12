"""Seal later-stage scripts without altering the original run manifest."""
import hashlib
import json
from pathlib import Path

ROOT = Path('.work/runs/cbramod-pilot')
PATHS = [Path('pilot/cbramod')/p for p in ('stage_guard.py', 'select_random.py', 'extract_random_dev.py', 'predict_random.py', 'score_random.py')]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    state = json.loads((ROOT/'stage-manifest.json').read_text())
    base = json.loads((ROOT/'code-manifest.json').read_text())
    if (state['data_manifest_sha256'] != sha(ROOT/'manifest.json') or base['data_manifest_sha256'] != state['data_manifest_sha256']
            or any(sha(p) != state['code_sha256'][str(p)] for p in PATHS)
            or any(sha(p) != expected for p, expected in base['code_sha256'].items())):
        raise ValueError('Stage code or data manifest changed')


if __name__ == '__main__':
    dest = ROOT/'stage-manifest.json'
    if dest.exists():
        raise ValueError('Stage manifest already exists')
    dest.write_text(json.dumps({'data_manifest_sha256': sha(ROOT/'manifest.json'), 'code_sha256': {str(p): sha(p) for p in PATHS}}, indent=2)+'\n')
    dest.chmod(0o600)

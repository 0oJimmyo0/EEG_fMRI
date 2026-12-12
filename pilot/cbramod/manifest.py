"""Seal the approved experiment from already-audited metadata, without signal reads."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path('.work/runs/cbramod-pilot')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    old = Path('.work/runs/unebolt-pilot')
    previous = json.loads((old / 'manifest.json').read_text())
    audit = json.loads(Path('.work/runs/stage-c-v1/audit.json').read_text())
    features = json.loads((old / 'cbramod-upstream.json').read_text())
    release = json.loads(Path('.work/data/neurobolt-release.json').read_text())
    fit, dev, locked = previous['draw'], previous['split']['dev'], previous['split']['test']
    participant = lambda x: re.fullmatch(r'(sub\d+)-scan\d+', x).group(1)
    if len(fit) != 4 or len(dev) != 6 or len({participant(x) for x in fit}) != 4 or len({participant(x) for x in dev}) != 5:
        raise ValueError('Unexpected approved membership')
    if not set(fit) <= set(previous['split']['train']) or set(fit) & set(dev) or set(fit + dev) & set(locked):
        raise ValueError('Forbidden membership')
    if {participant(x) for x in fit} & {participant(x) for x in dev + locked} or {participant(x) for x in dev} & {participant(x) for x in locked}:
        raise ValueError('Participant split overlap')
    if set(features['runs']) != set(fit + dev) or len(audit['roi_order']) != 64 or len(set(audit['roi_order'])) != 64:
        raise ValueError('Unexpected feature membership or ROI labels')
    sources = {}
    for scan in fit + dev:
        items = [x for x in release['siblings'] if scan in x['rfilename'] and x['rfilename'].endswith(('_eeg.set', '_eeg.fdt', '_difumo64_roi.pkl'))]
        if len(items) != 3 or any('sha256' not in x.get('lfs', {}) for x in items):
            raise ValueError('Missing source checksums')
        sources[scan] = {x['rfilename']: x['lfs']['sha256'] for x in items}
    result = {'roles': {'calibration': fit, 'development': dev}, 'sources': sources,
              'context_hashes': {s: audit['hashes'][s]['context'] for s in fit + dev},
              'features': features, 'roi_order': audit['roi_order'], 'channels': audit['config']['channel_order'],
              'release': release['sha'], 'eeg': '200 Hz, 0.5 Hz high-pass, 16 s, epoch centered microvolts / 100',
              'target': 'release-direct 64 DiFuMo ROIs', 'seed': 12345,
              'recipe': {'epochs': 50, 'batch_size': 64, 'optimizer': 'AdamW', 'weight_decay': .05,
                         'backbone_lr': .0001, 'head_lr': .0005, 'scheduler': 'per-update cosine, eta_min=1e-6',
                         'clip_norm': 1, 'loss': 'MSE', 'selection': 'four LOPO participant macro MSE, earliest tie',
                         'hyperparameter_grid': 'none'},
              'aggregation': 'complete scan then participant macro', 'budget_a6000_gpu_hours': 2,
              'official_commit': 'b9e961003214326972c567eff390e75b0287e32a',
              'checkpoint_sha256': '0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178',
              'prior_manifest_sha256': sha(old / 'manifest.json'), 'audit_sha256': sha('.work/runs/stage-c-v1/audit.json'),
              'repository_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'output': str(ROOT), 'environment': audit['config']['packages']}
    path = ROOT / 'manifest.json'
    if path.exists():
        raise ValueError('Refusing to replace an existing run manifest')
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + '\n')
    path.chmod(0o600)
    print('Sealed manifest:', sha(path))


if __name__ == '__main__':
    main()

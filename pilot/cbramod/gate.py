"""Seal evidence required before calibration-only execution."""
import json
from pathlib import Path


def main():
    root = Path('.work/runs/cbramod-pilot')
    pre = json.loads((root/'preflight.json').read_text())
    integration = json.loads((root/'integration.json').read_text())
    replay = json.loads((root/'replay.json').read_text())
    unit = (root/'unit-final.log').read_text()
    if pre['cache_max_abs_difference'] != 0 or pre['final_min_loss'] >= .7*pre['initial_loss']:
        raise ValueError('Preflight failed')
    if set(integration) != {'frozen', 'pretrained', 'random'} or any(r['optimizer_steps'] != 1 for r in integration.values()):
        raise ValueError('Integration failed')
    if 'Ran 8 tests' not in unit or not unit.rstrip().endswith('OK') or set(replay) != {'band_power', 'frozen_labram', 'frozen_cbramod', 'unebolt'}:
        raise ValueError('Synthetic checks or historical replay missing')
    out = root/'verification-gate.json'
    if out.exists():
        raise ValueError('Existing gate must not be overwritten')
    out.write_text(json.dumps({'preflight': True, 'integration': True, 'unit_tests': 8, 'historical_replay': True,
                               'note': 'Development prediction and final metrics require their own separate verification.'})+'\n')
    out.chmod(0o600)


if __name__ == '__main__':
    main()

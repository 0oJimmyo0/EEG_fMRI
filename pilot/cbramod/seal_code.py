"""Bind the preexisting private data manifest to the exact code used for a run."""
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root = Path('.work/runs/cbramod-pilot')
    paths = sorted(Path('pilot/cbramod').glob('*.py')) + [Path('.work/working/CBraMod/finetune_trainer.py'), Path('.work/working/CBraMod/models/cbramod.py'), Path('.work/working/CBraMod/models/criss_cross_transformer.py')]
    manifest = root/'manifest.json'
    result = {'data_manifest_sha256': sha(manifest), 'code_sha256': {str(p): sha(p) for p in paths}}
    target = root/'code-manifest.json'
    if target.exists():
        raise ValueError('Refusing to overwrite a sealed code manifest')
    target.write_text(json.dumps(result, indent=2)+'\n')
    target.chmod(0o600)
    print(sha(target))


if __name__ == '__main__':
    main()

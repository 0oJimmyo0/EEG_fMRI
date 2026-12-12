"""Extract official frozen CBraMod features for only the authorized ten scans."""
import json, os
from pathlib import Path
import numpy as np
import torch
from audit import CHANNELS, audited, cache
from extract import digest, read_run
from extract_frozen import make_models, fingerprint, preprocess, epochs, encode
from protocol import allowed_scans
from unebolt_guard import verify_scan

root=Path('.work/runs/unebolt-pilot'); manifest=json.loads((root/'manifest.json').read_text()); fit=manifest['draw']; dev=list(allowed_scans(manifest['split'],('dev',)))
if not (root/'native-selected-epoch.txt').is_file(): raise ValueError('Calibration selection must be frozen first')
if torch.cuda.device_count()!=1 or 'A6000' not in torch.cuda.get_device_name(): raise ValueError('Expected A6000')
metadata=json.loads(Path('.work/data/neurobolt-release.json').read_text()); files={f['rfilename']:f for f in metadata['siblings']}; audit=audited()
models,vocab,source=make_models('cbramod',(), 'cuda'); model=models['pretrained']; initial=fingerprint(model)
out=root/'cbramod-upstream'; out.mkdir(exist_ok=True,mode=0o700)
if any(out.iterdir()): raise ValueError('Refusing to overwrite existing features')
records={}
for scan in fit+dev:
    view=root/('calibration-view' if scan in fit else 'development-view'); verify_scan(scan,view,set(fit if scan in fit else dev))
    eeg,ends,bold,frames,qc=read_run(scan,Path(os.environ['NEUROBOLT_DATA']),files,CHANNELS,manifest['split'])
    with cache(scan,'context',audit) as z:
        if not np.array_equal(frames,z['frames']) or not np.array_equal(ends,z['trigger_samples']) or not np.array_equal(bold,z['bold']): raise ValueError('Alignment differs')
    signal=preprocess(eeg,'upstream'); values=[]
    for i in range(0,len(ends),16):
        wave=epochs(signal,ends[i:i+16],'upstream'); values.append(encode(model,wave,'cbramod',None))
    features=np.concatenate(values)
    if features.shape!=(len(frames),800) or not np.isfinite(features).all(): raise ValueError('Invalid features')
    path=out/f'{scan}.npz'; np.savez_compressed(path,frames=frames,triggers=ends,features=features)
    records[scan]={'sha256':digest(path),'source':audit['hashes'][scan]['context']}
    print('Finished',len(records),'of',len(fit)+len(dev),'scans',flush=True)
if fingerprint(model)!=initial: raise ValueError('Frozen model changed')
(root/'cbramod-upstream.json').write_text(json.dumps({'source':source,'weights':initial,'runs':records})+'\n')

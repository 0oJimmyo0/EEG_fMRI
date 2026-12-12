"""Compare official UnEBOLT processing with audited samples, without saving windows."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.signal import butter, filtfilt
from audit import audited, cache, CHANNELS
from protocol import allowed_scans
from unebolt_guard import validate_view, verify_scan
from dataset_maker import get_datasets, hf_data, preproc
import re

root=Path('.work/runs/unebolt-pilot')
manifest=json.loads((root/'manifest.json').read_text()); split=manifest['split']; draw=manifest['draw']
dev=list(allowed_scans(split, ('dev',)))
view=root/'development-view'; prior=Path('.work/runs/neurobolt-replication/development-view')
for src,dst,suffixes in [('EEG','EEG_set',('_eeg.set','_eeg.fdt')),('fMRI_difumo','fMRI_difumo64',('_difumo64_roi.pkl',))]:
    (view/dst).mkdir(parents=True,exist_ok=True,mode=0o700)
    for scan in dev:
        for suffix in suffixes:
            source=(prior/src/(scan+suffix)).resolve(); target=view/dst/(scan+suffix)
            if not source.is_file(): raise ValueError('Missing development source')
            if target.is_symlink():
                if target.resolve()!=source: raise ValueError('View mismatch')
            elif target.exists(): raise ValueError('Unexpected file')
            else: target.symlink_to(source)
validate_view(view,set(dev))
audit=audited(); expected=audit['roi_order']; rows={}
for scan in draw+dev:
    data_root=root/('calibration-view' if scan in draw else 'development-view')
    get_datasets._PERMITTED_SCANS=frozenset(draw if scan in draw else dev)
    verify_scan(scan,data_root,get_datasets._PERMITTED_SCANS)
    sub,run=map(int,re.findall(r'\d+',scan))
    raw,frame,labels=get_datasets.download_vu_dataset(sub,run,str(data_root),output_eegmneraw=True,difumo_dim=64)
    if [name.upper().rstrip("'") for name in raw.ch_names] != CHANNELS or labels[:-2] != expected or len(labels[:-2])!=64:
        raise ValueError(f'Ordering check: channels={[name.upper().rstrip(chr(39)) for name in raw.ch_names] == CHANNELS}, labels={labels[:-2] == expected}, n_channels={len(raw.ch_names)}, n_roi={len(labels[:-2])}, expected_channels={len(CHANNELS)}, expected_roi={len(expected)}, channel_type={type(CHANNELS).__name__}, roi_type={type(expected).__name__}')
    args=SimpleNamespace(labels_roi='full64',TR=2.1,target_mode='native')
    native=hf_data._process_fmri_series(frame,labels,args)
    b,a=butter(5,.15/(.5/2.1),btype='low')
    expected_native=preproc.normalize_data(filtfilt(b,a,frame.iloc[:,:-2].to_numpy().T,axis=1),mode='absmax')[0]
    if not np.array_equal(native,expected_native): raise ValueError('Native target differs')
    raw.load_data();raw.filter(l_freq=.5,h_freq=None,verbose='ERROR')
    data,ep=preproc.epoching_seq2one(raw,native,-16,0,'R149',ifnorm=0,crop=3200)
    with cache(scan,'context',audit) as z:
        if not np.array_equal(ep.selection,z['frames']): raise ValueError('Frame alignment mismatch')
        if not np.allclose(frame.iloc[:,:-2].to_numpy()[ep.selection],z['bold'],atol=1e-6): raise ValueError('Release target mismatch')
    if not np.isfinite(native).all() or np.asarray(data['fmri']).shape[1] != 64: raise ValueError('Invalid target')
    rows[scan]={'frames':len(ep.selection)}
    print('Verified',len(rows),'of',len(draw)+len(dev),'scans',flush=True)
(root/'verification.json').write_text(json.dumps(rows)+'\n')

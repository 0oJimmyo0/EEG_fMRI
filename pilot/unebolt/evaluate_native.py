"""Score only a frozen calibration refit and matching 64-ROI ridge references."""
import json, re, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from audit import audited, cache
from c0 import score
from evaluate import summarize
from inference import predict_scan, scan_metrics
from extract import digest
from protocol import allowed_scans
from readouts import Session
from scaling_ridge import evaluate as evaluate_ridge
from dataset_maker import get_datasets, hf_data
import main

root=Path('.work/runs/unebolt-pilot')
mode=sys.argv[1] if len(sys.argv)>1 else 'native'
if mode not in ('native','release') or (mode=='release' and not (root/'native-complete.json').is_file()): raise ValueError('Invalid experiment sequence')
epoch=int((root/f'{mode}-selected-epoch.txt').read_text())
folds=[]
for i in range(4):
    import yaml
    split=yaml.safe_load((root/f'fold-{i}.yaml').read_text()); folds.append((split['train'],split['val']))
    rows=[json.loads(x) for x in (root/f'{mode}-fold-{i}'/'log.txt').read_text().splitlines()]
    if len(rows)!=20: raise ValueError('Incomplete selection curves')
refit=root/f'{mode}-refit'
checkpoints=list(refit.glob(f'**/checkpoint-epoch{epoch}.pth')) + list(root.glob(f'{mode}-refitVU-interscan-full-full64_smooth_16s-unebolt-0.0003-64/checkpoint-epoch{epoch}.pth'))
if len(checkpoints)!=1 or len((refit/'log.txt').read_text().splitlines())!=epoch+1: raise ValueError('Refit incomplete')
if torch.cuda.device_count()!=1 or 'A6000' not in torch.cuda.get_device_name(): raise ValueError('Expected A6000')
manifest=json.loads((root/'manifest.json').read_text()); fit=manifest['draw']; dev=list(allowed_scans(manifest['split'],('dev',)))
audit=audited(); sess=Session.__new__(Session); sess.split=manifest['split']; sess.dev=dev; sess.scans=allowed_scans(sess.split); sess.sources={}; sess.targets={}; sess.manifests={}
for scan in fit+dev:
    with cache(scan,'context',audit) as z:
        sess.sources[scan]=(audit['hashes'][scan]['context'],z['frames'].copy(),z['trigger_samples'].copy())
        sess.targets[scan]=z['bold'].astype(np.float64)
args=SimpleNamespace(labels_roi='full64',TR=2.1,target_mode=mode,difumo_dim=64)
target={}
for scan in fit+dev:
    args.dataset_root=str(root/('calibration-view' if scan in fit else 'development-view'))
    get_datasets._PERMITTED_SCANS=frozenset(fit if scan in fit else dev)
    sub,run=map(int,re.findall(r'\d+',scan)); df,labels=hf_data._read_fmri(sub,run,args)
    target[scan]=hf_data._process_fmri_series(df,labels,args).T[sess.sources[scan][1]].astype(np.float64)
train_mean=np.concatenate([target[s] for s in fit]).mean(0)
ckpt=torch.load(checkpoints[0],map_location='cpu',weights_only=False)
if ckpt['epoch']!=epoch: raise ValueError('Wrong selected checkpoint')
model=main.get_models(ckpt['args']); model.load_state_dict(ckpt['model'],strict=True); model.cuda().eval()
results={}; predictions={}; get_datasets._PERMITTED_SCANS=frozenset(dev); args.dataset_root=str(root/'development-view'); args.mri_sync_event='R149'
for scan in dev:
    sub,run=map(int,re.findall(r'\d+',scan)); eeg,bold,frames=hf_data._segment_scan(sub,run,args)
    if not np.array_equal(frames,sess.sources[scan][1]) or not np.allclose(np.asarray(bold),target[scan],rtol=1e-6,atol=1e-6): raise ValueError('Development alignment differs')
    pred=predict_scan(model,get_datasets.convert_to_tensor(eeg),main.utils.get_input_chans(main.VU_CH_NAMES),torch.device('cuda'),64)
    predictions[scan]=pred

def aggregate(predictions):
    rows={}; author={}; thalamus={}
    thalamus_index=audit['roi_order'].index('Thalamus')
    for scan,pred in predictions.items():
        y=target[scan]; rows[scan]=score(pred,y,train_mean)
        rows[scan].update(mse=float(np.mean((pred-y)**2)),prediction_variance=float(np.var(pred)),target_variance=float(np.var(y)),temporal_prediction_variance=float(np.var(pred,axis=0).mean()),temporal_target_variance=float(np.var(y,axis=0).mean()))
        author[scan]=scan_metrics(pred,y)[0]
        idx=thalamus_index; thalamus[scan]=score(pred[:,idx:idx+1],y[:,idx:idx+1],train_mean[idx:idx+1])
        if not np.isfinite(list(rows[scan].values())).all() or not np.isfinite(list(author[scan].values())).all(): raise ValueError('Undefined metric')
    return {'common':summarize(rows),'thalamus':summarize(thalamus),'author':summarize(author),'scan_macro_author':{k:float(np.mean([v[k] for v in author.values()])) for k in next(iter(author.values()))}}
results['unebolt']=aggregate(predictions)
np.savez_compressed(root/f'{mode}-unebolt-predictions.npz',**predictions)
for name,field in [('band_power','band'),('frozen_labram','temporal')]:
    features={s:sess.pool(s,'upstream')[field] for s in fit+dev}
    selected,preds=evaluate_ridge(features,target,fit,dev,folds)
    results[name]={}
    for objective,pred in preds.items():
        results[name][objective]={'alpha':selected[objective]['alpha'],**aggregate(pred)}
        np.savez_compressed(root/f'{mode}-{name}-{objective}-predictions.npz',**pred)
cbramod=root/'cbramod-upstream.json'
if cbramod.is_file():
    metadata=json.loads(cbramod.read_text()); features={}
    if set(metadata['runs'])!=set(fit+dev): raise ValueError('CBraMod scan membership differs')
    for scan in fit+dev:
        entry=metadata['runs'][scan]; path=root/'cbramod-upstream'/f'{scan}.npz'
        if entry['source']!=sess.sources[scan][0] or digest(path)!=entry['sha256']: raise ValueError('CBraMod cache provenance differs')
        with np.load(path,allow_pickle=False) as z:
            if not np.array_equal(z['frames'],sess.sources[scan][1]) or not np.array_equal(z['triggers'],sess.sources[scan][2]): raise ValueError('CBraMod alignment differs')
            features[scan]=z['features']
    selected,preds=evaluate_ridge(features,target,fit,dev,folds); results['frozen_cbramod']={}
    for objective,pred in preds.items():
        results['frozen_cbramod'][objective]={'alpha':selected[objective]['alpha'],**aggregate(pred)}
        np.savez_compressed(root/f'{mode}-frozen_cbramod-{objective}-predictions.npz',**pred)
(root/f'{mode}-complete.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps({k:v if k=='unebolt' else {q:x['common']['average'] for q,x in v.items()} for k,v in results.items()},indent=2))

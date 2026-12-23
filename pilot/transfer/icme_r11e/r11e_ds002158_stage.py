#!/usr/bin/env python3
"""ICME-R11E Task2 ds002158 pilot stage: continuous raw EEG + normalized fMRIPrep BOLD ROI/nuisance."""
from __future__ import annotations
import argparse,json,os,pathlib,sys,time
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
import numpy as np
from r11e_common import HERE,PRIV,check_freeze158,sha,utc
from r11e_ds002158_lib import preprocess_eeg
from r11e_ds002158_bold import process_bold
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--alias',required=True); args=ap.parse_args(); alias=args.alias; t0=time.time()
 cfg,man=check_freeze158(); order=json.loads((PRIV/'outputs/r11e_ds002158_order_private.json').read_text())
 if alias not in order['run_by_alias']: raise SystemExit('unknown alias')
 key=order['run_by_alias'][alias]['key']; sub,ses,run=key; nvol_expected=int(order['run_by_alias'][alias]['nvol'])
 pdir=PRIV/'payload/ds002158'/alias
 # source integrity
 rec=json.loads((PRIV/'receipts'/f'R11E_DS002158_ACQ_{alias}_PRIVATE.json').read_text()); src_ok=True
 for r in rec['records']:
  rel=r['key'].split('ds002158/',1)[1]; p=pdir/rel
  if (not p.exists()) or p.stat().st_size!=int(r['size']) or sha(p)!=r['sha256']: src_ok=False
 raw_e=next(pdir.rglob(f'*_task-main_run-{run}_eeg.eeg')); raw_v=next(pdir.rglob(f'*_task-main_run-{run}_eeg.vhdr')); raw_m=next(pdir.rglob(f'*_task-main_run-{run}_eeg.vmrk'))
 preproc=next(pdir.rglob(f'*_task-main_run-{run}_preproc.nii')); headm=next(pdir.rglob(f'*_task-main_run-{run}_headmove.txt'))
 evp=[p for p in pdir.rglob(f'*_task-main_run-{run}_events.tsv')]; evp=sorted(evp)[-1]
 # EEG
 eeg=preprocess_eeg(raw_e,raw_v,raw_m,cfg); eeg['gates']['source_integrity']=bool(src_ok)
 eeg_all=bool(all(eeg['gates'].values()))
 eeg_out={'aas':eeg['aas'],'qrs':eeg['qrs'],'gradient':eeg['gradient'],'bcg':eeg['bcg'],'obs_ica':eeg['obs_ica'],'channel_qc':{k:eeg['channel_qc'][k] for k in ['required19_good','n_bad_channels','median_unfiltered_std_uv','neural_gate_pass','rms_threshold']},'lowpass':eeg['lowpass'],'support':eeg['support'],'support_detail':{k:eeg['support_detail'][k] for k in ['frame_rms_threshold_uv','frame_rms_min_median_max_uv','n_defined_frames','direct_outlier_frames_count','contaminated_frames_count']},'gates':eeg['gates'],'all_eeg_pass':eeg_all}
 # save EEG cache regardless
 outdir=PRIV/'outputs/ds002158'/alias; outdir.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(str(outdir/'eeg_processed_private.npz'),clean19_uv=eeg['clean19'],eeg15_uv=eeg['eeg15'],triggers200=eeg['triggers200'],triggers_rel_s=eeg['triggers_rel_s'],qrs_times=eeg['qrs_times'],valid=eeg['support_detail']['valid_mask'],direct=eeg['support_detail']['direct_mask'],contaminated=eeg['support_detail']['contaminated_mask'],frame_amp=eeg['support_detail']['frame_amp'])
 (outdir/'eeg_metrics_private.json').write_text(json.dumps(eeg_out,indent=2,default=str)+"\n")
 bold_out=None; bold_all=False
 if eeg_all:
  bo=process_bold(preproc,evp,headm,nvol_expected,cfg); bold_out=bo
  bold_all=bool(bo['all_bold_pass'])
  np.save(str(outdir/'roi_raw_private.npy'),bo['roi_raw'].astype(np.float32)); np.save(str(outdir/'roi_hp_private.npy'),bo['roi_hp'].astype(np.float32)); np.save(str(outdir/'roi_resid_private.npy'),bo['roi_resid'].astype(np.float32)); np.save(str(outdir/'nuisance_matrix_private.npy'),bo['nuisance'])
  # cache EEG arrays in analysis_ready
  ad=PRIV/'analysis_ready'/alias; ad.mkdir(parents=True,exist_ok=True); np.save(str(ad/'clean19_uv_private.npy'),eeg['clean19']); np.save(str(ad/'eeg15_uv_private.npy'),eeg['eeg15']); np.save(str(ad/'roi_raw_private.npy'),bo['roi_raw'].astype(np.float32)); np.save(str(ad/'roi_hp_private.npy'),bo['roi_hp'].astype(np.float32)); np.save(str(ad/'roi_resid_private.npy'),bo['roi_resid'].astype(np.float32)); np.save(str(ad/'nuisance_matrix_private.npy'),bo['nuisance'])
 (outdir/'bold_metrics_private.json').write_text(json.dumps(bold_out['metrics'] if bold_out else None,indent=2,default=str)+"\n")
 all_pass=bool(eeg_all and bold_all and src_ok)
 status='PASS_DS002158_PILOT' if all_pass else ('FAIL_EEG_GATES' if not eeg_all else 'FAIL_BOLD_GATES')
 pub={'schema':'icme-r11e-ds002158-pilot-result-v1','alias':alias,'scope':'pilot','dataset':'OpenNeuro ds002158 v1.0.2 main','status':status,'all_pass':all_pass,'source_integrity_ok':bool(src_ok),'nvol_raw_expected':nvol_expected,'eeg':eeg_out,'bold':(bold_out['metrics'] if bold_out else None),'wall_seconds':round(time.time()-t0,1)}
 (HERE/'results'/f'DS002158_STAGE_{alias}.json').write_text(json.dumps(pub,indent=2,sort_keys=True,default=str)+"\n")
 print(json.dumps({'alias':alias,'status':status,'eeg_all':eeg_all,'bold_all':bold_all,'eeg_gates':eeg['gates'],'wall_seconds':round(time.time()-t0,1)},indent=2,default=str))
 if not all_pass: sys.exit(2)
if __name__=='__main__': main()

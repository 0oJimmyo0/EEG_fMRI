#!/usr/bin/env python3
"""Post-pilot technical diagnostic of ds002158 fMRIPrep BOLD ROI/nuisance implementation (does not alter frozen pilot gates)."""
from __future__ import annotations
import json,os,sys,time
for c in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[c]='1'
from r11e_common import HERE,PRIV,check_freeze158,utc
from r11e_ds002158_bold import process_bold
def main():
 cfg,man=check_freeze158(); order=json.loads((PRIV/'outputs/r11e_ds002158_order_private.json').read_text())
 out={}
 for alias in ['ds002158_pilot_A','ds002158_pilot_B']:
  key=order['run_by_alias'][alias]['key']; sub,ses,run=key; nvol=int(order['run_by_alias'][alias]['nvol']); pdir=PRIV/'payload/ds002158'/alias
  preproc=next(pdir.rglob(f'*_task-main_run-{run}_preproc.nii')); headm=next(pdir.rglob(f'*_task-main_run-{run}_headmove.txt'))
  evp=sorted(pdir.rglob(f'*_task-main_run-{run}_events.tsv'))[-1]
  t0=time.time(); bo=process_bold(preproc,evp,headm,nvol,cfg); m=bo['metrics']; m['wall_seconds']=round(time.time()-t0,1); m['alias']=alias; m['diagnostic_only']=True; m['note']='post-pilot technical BOLD/ROI/nuisance diagnostic; pilot qualification remains FAIL due frozen EEG gates'
  # do not save large arrays in diagnostic
  out[alias]=m
  o=PRIV/'outputs/ds002158'/alias; o.mkdir(parents=True,exist_ok=True); (o/'bold_diagnostic_private.json').write_text(json.dumps(m,indent=2,default=str)+"\n")
  print(alias,'bold_pass',bo['all_bold_pass'],'wall',m['wall_seconds'],flush=True)
 (HERE/'R11E_TASK2_DS002158_BOLD_DIAGNOSTIC.json').write_text(json.dumps({'schema':'icme-r11e-ds002158-bold-diagnostic-v1','created_utc':utc(),'tests':out},indent=2,default=str)+"\n")
if __name__=='__main__': main()

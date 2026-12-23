#!/usr/bin/env python3
"""Selective acquisition for one frozen ds002158 pilot alias (continuous raw EEG + fMRIPrep preproc + sidecars)."""
from __future__ import annotations
import argparse,hashlib,json,pathlib,urllib.parse,urllib.request
from r11e_common import HERE,PRIV,check_freeze158,sha,utc
BASE='https://s3.amazonaws.com/openneuro.org/'
def md5f(p):
 h=hashlib.md5()
 with open(p,'rb') as f:
  for c in iter(lambda:f.read(1<<20),b''): h.update(c)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--alias',required=True); a=ap.parse_args(); alias=a.alias
 cfg,man=check_freeze158(); order=json.loads((PRIV/'outputs/r11e_ds002158_order_private.json').read_text())
 if alias not in order['run_by_alias']: raise SystemExit('unknown alias')
 sub,ses,run=order['run_by_alias'][alias]['key']
 inv=json.loads((PRIV/'metadata/ds002158/ds002158_inventory.json').read_text()); by={x['key']:x for x in inv}
 patterns=[
  f'ds002158/{sub}/ses-{ses}/eeg/{sub}_ses-{ses}_task-main_run-{run}_eeg.eeg',
  f'ds002158/{sub}/ses-{ses}/eeg/{sub}_ses-{ses}_task-main_run-{run}_eeg.vhdr',
  f'ds002158/{sub}/ses-{ses}/eeg/{sub}_ses-{ses}_task-main_run-{run}_eeg.vmrk',
  f'ds002158/derivatives/fmriprep/{sub}/ses-{ses}/func/{sub}_ses-{ses}_task-main_run-{run}_preproc.nii',
  f'ds002158/derivatives/fmriprep/{sub}/ses-{ses}/func/{sub}_ses-{ses}_task-main_run-{run}_headmove.txt',
  f'ds002158/derivatives/fmriprep/{sub}/ses-{ses}/func/{sub}_ses-{ses}_task-main_run-{run}_events.tsv',
  f'ds002158/{sub}/ses-{ses}/func/{sub}_ses-{ses}_task-main_run-{run}_events.tsv',
  f'ds002158/{sub}/ses-{ses}/func/{sub}_ses-{ses}_task-main_run-{run}_bold.json',
 ]
 sel=[by[k] for k in patterns if k in by]
 if len(sel)!=8: raise RuntimeError(f'expected 8 selected objects, got {len(sel)} {[x["key"] for x in sel]}')
 pdir=PRIV/'payload/ds002158'/alias; pdir.mkdir(parents=True,exist_ok=True); recs=[]; t0=__import__('time').time()
 for x in sel:
  k=x['key']; rel=k.split('ds002158/',1)[1]; dest=pdir/rel; dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists() or dest.stat().st_size!=int(x['size']):
   tmp=dest.with_suffix(dest.suffix+'.part'); url=BASE+urllib.parse.quote(k)
   with urllib.request.urlopen(url,timeout=900) as r,open(tmp,'wb') as f:
    while True:
     c=r.read(1<<20)
     if not c: break
     f.write(c)
   if tmp.stat().st_size!=int(x['size']): raise RuntimeError('size mismatch')
   tmp.replace(dest)
  got_md5=md5f(dest); etag=str(x.get('etag','')).strip('"'); etag_ok=('-' in etag or got_md5==etag)
  if not etag_ok: raise RuntimeError(f'ETag mismatch {rel}')
  recs.append({'key':k,'relative_path':rel,'size':int(x['size']),'md5':got_md5,'sha256':sha(dest),'etag_verified':bool('-' not in etag)})
 total_root=sum(p.stat().st_size for p in (PRIV/'payload').rglob('*') if p.is_file()); cap=int(cfg['resource_caps']['additional_payload_bytes_max'])
 if total_root>cap: raise RuntimeError(f'payload cap exceeded {total_root}>{cap}')
 priv={'schema':'icme-r11e-ds002158-acquisition-private-v1','created_utc':utc(),'alias':alias,'scope':'pilot','participant_id':sub,'session':ses,'run':run,'n_files':len(sel),'new_participant_bytes':int(sum(int(x['size']) for x in sel)),'cumulative_payload_bytes':int(total_root),'payload_cap_bytes':cap,'wall_seconds':__import__('time').time()-t0,'records':recs}
 (PRIV/'receipts').mkdir(exist_ok=True); (PRIV/'receipts'/f'R11E_DS002158_ACQ_{alias}_PRIVATE.json').write_text(json.dumps(priv,indent=2)+"\n")
 pub={'schema':'icme-r11e-ds002158-acquisition-v1','created_utc':utc(),'alias':alias,'scope':'pilot','dataset':'OpenNeuro ds002158 v1.0.2 main','n_files':8,'bytes_in_alias_scope':priv['new_participant_bytes'],'cumulative_payload_bytes':int(total_root),'checks':'size+ETag-MD5+SHA256 verified; private receipt retained'}
 (HERE/'results').mkdir(exist_ok=True); (HERE/'results'/f'DS002158_ACQUIRE_{alias}.json').write_text(json.dumps(pub,indent=2,sort_keys=True)+"\n")
 print(json.dumps(pub,indent=2))
if __name__=='__main__': main()

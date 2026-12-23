#!/usr/bin/env python3
from __future__ import annotations
import hashlib,json,os,pathlib,time
HERE=pathlib.Path(__file__).resolve().parent; WT=HERE.parents[2]
PRIV=pathlib.Path(os.environ.get("ICME_R11E_PRIVATE_ROOT",WT.parent/"runs/icme-r11e-internal"))
META158=PRIV/"metadata/ds002158"
STD19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
STD_IDX=[0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]
CFG158=HERE/"R11E_DS002158_FROZEN_CONFIG.json"
MAN158=HERE/"R11E_DS002158_FREEZE_MANIFEST.json"
def utc(): return time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
def sha(p):
 h=hashlib.sha256(); p=pathlib.Path(p)
 with open(p,'rb') as f:
  for c in iter(lambda:f.read(1<<20),b''): h.update(c)
 return h.hexdigest()
def load_cfg158(): return json.loads(CFG158.read_text())
def check_freeze158():
 cfg=load_cfg158(); man=json.loads(MAN158.read_text())
 if man.get('status')!='FROZEN_BEFORE_DS002158_PILOT_SIGNAL_PAYLOAD': raise RuntimeError('not frozen')
 for rel,exp in man.get('frozen_files',{}).items():
  got=sha(WT/rel)
  if got!=exp: raise RuntimeError(f'freeze file hash mismatch {rel}')
 for rel,exp in man.get('script_hashes',{}).items():
  got=sha(WT/rel)
  if got!=exp: raise RuntimeError(f'freeze script hash mismatch {rel}')
 return cfg,man

#!/usr/bin/env python3
from __future__ import annotations
import hashlib,json,pathlib,re,time
HERE=pathlib.Path(__file__).resolve().parent; WT=HERE.parents[2]; PRIV=WT.parent/'runs/icme-r11e-internal'; R=PRIV/'metadata/ds002158'
def sha(s): return hashlib.sha256(s.encode()).hexdigest()
def main():
 inv=json.loads((R/'ds002158_inventory.json').read_text())
 # maps raw non-rejected eeg/vmrk/bold/fp/headmove
 raw_eeg={}; raw_vmrk={}; raw_ev={}; raw_bold={}; fp={}; hm={}; fp_ev={}
 for x in inv:
  k=x['key']
  m=re.match(r'^ds002158/(sub-\d+)/ses-(\d+)/eeg/(sub-\d+_ses-\d+_task-main_run-(\d+))_eeg\.(eeg|vmrk|vhdr)$',k)
  if m and '/rejected/' not in k:
   key=(m.group(1),m.group(2),m.group(4)); ext=m.group(5)
   if ext=='eeg': raw_eeg[key]=int(x['size'])
   if ext=='vmrk': raw_vmrk[key]=int(x['size'])
  m=re.match(r'^ds002158/(sub-\d+)/ses-(\d+)/func/(sub-\d+_ses-\d+_task-main_run-(\d+))_events\.tsv$',k)
  if m: raw_ev[(m.group(1),m.group(2),m.group(4))]=int(x['size'])
 # use parsed header dirs
 import gzip,io,struct
 for typ,d in [('raw_bold',R/'raw_bold_head'),('fp',R/'fp_preproc_head'),('hm',R/'headmove'),('fp_ev',R/'fp_events')]:
  for p in sorted(d.rglob('*')):
   if not p.is_file(): continue
   m=re.search(r'(sub-\d+)_ses-(\d+)_task-main_run-(\d+)',p.name)
   if not m: continue
   key=(m.group(1),m.group(2),m.group(3))
   if typ=='raw_bold':
    h=gzip.GzipFile(fileobj=io.BytesIO(p.read_bytes())).read(352); raw_bold[key]=struct.unpack('<8h',h[40:56])[4]
   elif typ=='fp':
    h=p.read_bytes()[:352]; fp[key]=struct.unpack('<8h',h[40:56])[4]
   elif typ=='hm': hm[key]=len(p.read_text().splitlines())
   else: fp_ev[key]=1
 def r128(p):
  r=[]
  for l in p.read_text(errors='ignore').splitlines():
   if l.startswith('Mk') and '=' in l:
    q=l.split('=',1)[1].split(',')
    if len(q)>=3 and q[0].strip()=='Response' and q[1].strip()=='R128':
     try:r.append(int(q[2]))
     except: pass
  return r
 RM=R/'release_metadata'; elig=[]
 for (sub,ses,run),nvol in raw_bold.items():
  key=(sub,ses,run); vp=RM/sub/f'ses-{ses}'/'eeg'/f'{sub}_ses-{ses}_task-main_run-{run}_eeg.vmrk'
  if key not in raw_eeg or not vp.exists(): continue
  r=r128(vp); ns=raw_eeg[key]//128
  if len(r)==nvol and fp.get(key)==nvol and hm.get(key)==nvol and key in raw_ev and key in fp_ev and len(r)>21 and (r[-1]-1)+6400<=ns:
   elig.append(key)
 if len(elig)!=111: raise RuntimeError(f'expected 111 strict eligible got {len(elig)}')
 subs=sorted(set(k[0] for k in elig))
 pprefix='r11e-ds002158-pilot-participant|20261223|'; rprefix='r11e-ds002158-pilot-run|20261223|'
 porder=sorted(subs,key=lambda s:sha(pprefix+s)); pilots=porder[:2]
 out={'schema':'icme-r11e-ds002158-order-private-v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'eligible_runs':len(elig),'eligible_participants':len(subs),'participant_prefix':pprefix,'run_prefix':rprefix,'pilot_aliases':['ds002158_pilot_A','ds002158_pilot_B'],'participant_by_alias':{},'run_by_alias':{},'private':{}}
 for alias,sub in zip(out['pilot_aliases'],pilots):
  runs=sorted([k for k in elig if k[0]==sub],key=lambda k:sha(rprefix+f'{sub}|run-{k[2]}'))
  if not runs: raise RuntimeError('no eligible runs')
  chosen=runs[0]; out['participant_by_alias'][alias]=sub; out['run_by_alias'][alias]={'key':list(chosen),'nvol':raw_bold[chosen],'raw_eeg_bytes':raw_eeg[chosen]}; out['private'][alias]={'participant_hash':sha(pprefix+sub),'run_hash':sha(rprefix+f'{sub}|run-{chosen[2]}')}
 pp=PRIV/'outputs/r11e_ds002158_order_private.json'; pp.parent.mkdir(parents=True,exist_ok=True); pp.write_text(json.dumps(out,indent=2)+"\n")
 pub={'schema':'icme-r11e-ds002158-pilot-order-summary-v1','created_utc':out['created_utc'],'eligible_runs':111,'eligible_participants':20,'pilot_count':2,'aliases':out['pilot_aliases'],'selection_rule':'SHA256 participant prefix then run prefix; metadata-only deterministic; no signal/outcome input','private_map_created':True}
 (HERE/'R11E_DS002158_PILOT_ORDER_SUMMARY.json').write_text(json.dumps(pub,indent=2)+"\n")
 print(json.dumps({'eligible_runs':111,'eligible_participants':20,'aliases':out['pilot_aliases'],'runs_selected':[{k:v for k,v in a.items()} for a in out['run_by_alias'].values()]},indent=2))
if __name__=='__main__': main()

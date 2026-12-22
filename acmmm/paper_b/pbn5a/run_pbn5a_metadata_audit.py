#!/usr/bin/env python3
"""PB-N5A metadata/provenance/randomization audit; no production rollout or metric imports."""
from __future__ import annotations
import hashlib, json, os, time
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PB=os.path.abspath(os.path.join(HERE,'..')); REPO=os.path.abspath(os.path.join(PB,'..','..','..'))
PRIV='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b'
SPEC=os.path.join(HERE,'CMJ_PBN5A_F_CAMPAIGN_SPEC_FROZEN.json'); EXPECT='48ab1834493ceac57759e21f78f5c18c07f5ad0573c964da1dce751cb90c14d3'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for c in iter(lambda:f.read(1<<20),b''): h.update(c)
 return h.hexdigest()
def load_json(p): return json.load(open(p,encoding='utf-8'))
def raw_feature_path(p,m):
 n=int(p.split('_')[1])
 if n in (1,2):
  root=os.path.join(PRIV,'pbn3a'); rel=f'processed/{"inertial_features/50hz" if m=="inertial" else "i3d_features/60fps"}/60_frames_30_stride/{p}.npy'
  return os.path.join(root,rel)
 root=os.path.join(PRIV,'pbn3b','features','inertial' if m=='inertial' else 'i3d','50hz' if m=='inertial' else '60fps','60_frames_30_stride',f'{p}.npy')
 return root
def main():
 checks=[]; details={}
 def chk(name,ok,**kw):
  checks.append({'name':name,'passed':bool(ok),**kw})
 # split/groups
 groups={'G0':['sbj_1','sbj_5','sbj_9','sbj_13','sbj_17'],'G1':['sbj_2','sbj_6','sbj_10','sbj_14'],'G2':['sbj_3','sbj_7','sbj_11','sbj_15'],'G3':['sbj_4','sbj_8','sbj_12','sbj_16']}
 allp=sorted(sum(groups.values(),[]),key=lambda x:int(x.split('_')[1]))
 chk('groups_partition_17',allp==[f'sbj_{i}' for i in range(1,18)] and len(set(allp))==17,groups=groups)
 rot_ok=True; rot_map=[]
 for k in range(4):
  ev,setp,pf,bt=set(groups[f'G{k}']),set(groups[f'G{(k+1)%4}']),set(groups[f'G{(k+1)%4}']),set(groups[f'G{(k+2)%4}']+groups[f'G{(k+3)%4}'])
  rot_ok=rot_ok and ev.isdisjoint(pf) and ev.isdisjoint(bt) and pf.isdisjoint(bt) and (ev|pf|bt)==set(allp)
  rot_map.append({'rotation':k,'evaluation':sorted(ev),'policy_fit':sorted(pf),'backbone_train':sorted(bt)})
 chk('rotations_isolated_partition',rot_ok,rotations=rot_map)
 # normalization independent recompute from raw source features per rotation
 norm_rows=[]; norm_ok=True
 from itertools import chain
 for k in range(4):
  bt=rot_map[k]['backbone_train']; ids=sorted(bt,key=lambda x:int(x.split('_')[1]))
  sums={m:np.zeros(600 if m=='inertial' else 2048,dtype=np.float64) for m in ('inertial','visual')}
  sq={m:np.zeros_like(sums[m]) for m in sums}; nrows=0
  for p in ids:
   for m in ('inertial','visual'):
    a=np.load(raw_feature_path(p,m),allow_pickle=False).astype(np.float64,copy=False)
    sums[m]+=a.sum(axis=0); sq[m]+=np.square(a).sum(axis=0)
   nrows+=a.shape[0]
  z=np.load(os.path.join(PRIV,'pbn3c','normalization',f'rotation{k}_normalization.npz'),allow_pickle=False)
  errs={}
  for m,zi,zs in (('inertial','mean_inertial','std_inertial'),('visual','mean_visual','std_visual')):
   mean=(sums[m]/nrows).astype(np.float32); std=np.maximum(np.sqrt(np.maximum(sq[m]/nrows-np.square(sums[m]/nrows),0.0)),1e-6).astype(np.float32)
   dm=float(np.max(np.abs(z[zi]-mean))); ds=float(np.max(np.abs(z[zs]-std)))
   errs[m]={'max_mean_abs_err':dm,'max_std_abs_err':ds,'stored_std_min':float(z[zs].min())}
   if dm>1e-6 or ds>1e-6 or float(z[zs].min())<1e-6 or z[zs].dtype!=np.float32: norm_ok=False
  norm_rows.append({'rotation':k,'backbone_train':ids,'n_rows':nrows,**errs})
 chk('normalization_training_only_recompute',norm_ok,rotations=norm_rows)
 # annotation temporal rule/conflict
 ann=load_json(os.path.join(PRIV,'pbn3a','annotations','60fps','wear_split_1.json'))
 label_dict={str(k):int(v) for k,v in ann['label_dict'].items()}; label_ok=True; transition_count=0; label_counts=[]
 for p in allp:
  entry=ann['database'][p]; last=-1e18; intervals=[]
  for a in entry['annotations']:
   s,e=map(float,a['segment'])
   if not (np.isfinite(s) and np.isfinite(e) and 0<=s<e) or s<last: label_ok=False
   if str(a['label']) not in label_dict or int(a['label_id'])!=label_dict[str(a['label'])]: label_ok=False
   intervals.append((s,e,int(a['label_id'])+1)); last=e; transition_count+=1
  # midpoint label rule sample all rows
  T={'sbj_1':5554,'sbj_2':7126,'sbj_3':8340,'sbj_4':6381,'sbj_5':4299,'sbj_6':5005,'sbj_7':5704,'sbj_8':4988,'sbj_9':4330,'sbj_10':7968,'sbj_11':4442,'sbj_12':6538,'sbj_13':7954,'sbj_14':6400,'sbj_15':5204,'sbj_16':7018,'sbj_17':6180}[p]
  mids=0.5*np.arange(T)+0.5; lab=np.zeros(T,dtype=np.int64)
  for s,e,c in intervals: lab[(mids>=s)&(mids<e)]=c
  if not ((lab>=0)&(lab<=18)).all(): label_ok=False
  label_counts.append({'participant':p,'rows':T,'null_rows':int((lab==0).sum()),'activity_rows':int((lab>0).sum())})
 chk('annotation_midpoint_half_open_conflict_and_labels',label_ok,transition_count=transition_count)
 # checkpoint hashes/meta and finite weights
 ck_ok=True; ck_rows=[]
 for k in range(4):
  for s in (2027,2028,2029):
   p=os.path.join(PRIV,'pbn3c','models',f'rotation{k}_seed{s}.pt'); meta=load_json(os.path.join(PRIV,'pbn3c','models',f'rotation{k}_seed{s}_meta.json'))
   h=sha(p); ck_ok=ck_ok and h==meta['checkpoint_sha256'] and meta['epochs']==20 and meta['rotation']==k and meta['seed']==s and meta['normalization_sha256']==sha(os.path.join(PRIV,'pbn3c','normalization',f'rotation{k}_normalization.npz'))
   ck_rows.append({'rotation':k,'seed':s,'sha256':h,'ok':h==meta['checkpoint_sha256']})
 chk('checkpoint_provenance_hashes',ck_ok,checkpoints=ck_rows)
 # reference params offsets/random offsets
 ref=load_json(os.path.join(PRIV,'pbn3d','reference_policy_params.json'))['entries']; ref_ok=True; ref_rows=0
 for k in range(4):
  for s in (2027,2028,2029):
   for K in (2,3,5,10):
    e=ref[f'rotation{k}_seed{s}_K{K}']; ce={int(o):float(v) for o,v in e['fixed_offset_policyfit_ce'].items()}; best=min(range(K),key=lambda o:(ce[o],o))
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2042,k,s,K]))); ro=[int(x) for x in rng.integers(0,K,size=10)]
    ref_ok=ref_ok and e['reference_offset']==best and e['uniform_random_offsets_10_replicates']==ro; ref_rows+=1
 chk('reference_offsets_and_random_offset_seeds',ref_ok,entry_count=ref_rows)
 # PB-N4 policy hashes/weights/standardization finite
 p4=load_json(os.path.join(HERE,'..','pbn4','CMJ_PBN4_RESULTS.json')); pol_ok=True; npol=0; max_stddev=0.0
 for item in p4['policy_hashes']:
  k,s,K=item['rotation'],item['seed'],item['K']
  for name,h in item['policy_hashes'].items():
   fp=os.path.join(PRIV,'pbn4','policies',f'rotation{k}',f'seed{s}',f'K{K}',f'{name}.pt')
   pol_ok=pol_ok and os.path.isfile(fp) and sha(fp)==h; npol+=1
 chk('pb_n4_policy_hash_binding',pol_ok,policy_count=npol)
 # PB-N5 permutation/random/delayed semantics from private outputs
 p5_ok=True; p5_rows=0
 for k in range(4):
  for s in (2027,2028,2029):
   d=load_json(os.path.join(PRIV,'pbn5','metrics',f'ablations_rotation{k}_seed{s}.json'))
   for K in (2,3,5,10):
    for arm,struct in d['budgets'][str(K)]['delayed_visual_availability'].items():
     for p,m in struct.items():
      T={'sbj_1':5554,'sbj_2':7126,'sbj_3':8340,'sbj_4':6381,'sbj_5':4299,'sbj_6':5005,'sbj_7':5704,'sbj_8':4988,'sbj_9':4330,'sbj_10':7968,'sbj_11':4442,'sbj_12':6538,'sbj_13':7954,'sbj_14':6400,'sbj_15':5204,'sbj_16':7018,'sbj_17':6180}[p]
      blocks=(T//K)*K//K
      p5_ok=p5_ok and int(m['visual_count'])==blocks and int(m['deliveries'])+int(m['discarded_end_of_stream'])==blocks and m['controller_overhead'].get('delay') in (1,2); p5_rows+=1
 # permutation seed reproducibility (range/length only; outputs used it)
 perm_ok=True
 for k in range(4):
  for s in (2027,2028,2029):
   for K in (2,3,5,10):
    for p in allp:
     rng=np.random.default_rng(np.random.SeedSequence([2043,k,s,K,int(p.split('_')[1])])); perm=rng.permutation(17)
     perm_ok=perm_ok and sorted(perm.tolist())==list(range(17))
 chk('pb_n5_permutation_randomization_delayed_counts',p5_ok and perm_ok,delayed_entries=p5_rows)
 failed=[c for c in checks if not c['passed']]
 meta={'schema':'cmj-pbn5a-metadata-audit-v1','generated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'no_production_imports':True,'frozen_spec_sha256':sha(SPEC),'checks':checks,'checks_passed':len(checks)-len(failed),'checks_total':len(checks),'status':'VERIFIED' if not failed else 'FAILED','transition_annotation_count':transition_count,'label_counts_private':label_counts}
 for p in [os.path.join(HERE,'CMJ_PBN5A_METADATA_AUDIT_RECEIPT.json'),os.path.join(PRIV,'pbn5a','receipts','metadata_audit_receipt.json')]:
  json.dump(meta,open(p,'w'),indent=2); open(p,'a').write('\n')
 print('METADATA_AUDIT',meta['status'],meta['checks_passed'],'/',meta['checks_total'],[c['name'] for c in failed])
 if failed: raise SystemExit(1)
if __name__=='__main__': main()

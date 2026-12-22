#!/usr/bin/env python3
"""Independent PB-N5C replay: recompute diagnostics from frozen private artifacts without production imports."""
import hashlib,json,math,os,time,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PRIV='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b'; P3C=os.path.join(PRIV,'pbn3c'); P3D=os.path.join(PRIV,'pbn3d'); P4=os.path.join(PRIV,'pbn4'); P5A=os.path.join(PRIV,'pbn5a'); P5C=os.path.join(PRIV,'pbn5c'); ANN=os.path.join(PRIV,'pbn3a','annotations','60fps','wear_split_1.json')
T_MAP={'sbj_1':5554,'sbj_2':7126,'sbj_3':8340,'sbj_4':6381,'sbj_5':4299,'sbj_6':5005,'sbj_7':5704,'sbj_8':4988,'sbj_9':4330,'sbj_10':7968,'sbj_11':4442,'sbj_12':6538,'sbj_13':7954,'sbj_14':6400,'sbj_15':5204,'sbj_16':7018,'sbj_17':6180}; P=['sbj_%d'%i for i in range(1,18)]; GROUPS={0:['sbj_1','sbj_5','sbj_9','sbj_13','sbj_17'],1:['sbj_2','sbj_6','sbj_10','sbj_14'],2:['sbj_3','sbj_7','sbj_11','sbj_15'],3:['sbj_4','sbj_8','sbj_12','sbj_16']}; SEEDS=[2027,2028,2029]; KS=[2,3,5,10]; LAGS=[1,2,5,10,20,40]; ATOL=1e-8
def sha(p):
 h=hashlib.sha256(); h.update(open(p,'rb').read()); return h.hexdigest()
def ann_parse():
 raw=json.load(open(ANN)); out={}
 for p in P: out[p]=(float(raw['database'][p]['duration']),[(float(a['segment'][0]),float(a['segment'][1]),int(a['label_id'])+1) for a in raw['database'][p]['annotations']])
 return out
def labels_trans(p,T,ann):
 dur,ints=ann[p]; mids=0.5*np.arange(T)+0.5; lab=np.zeros(T,dtype=np.int64)
 for s,e,c in ints: lab[(mids>=s)&(mids<e)]=c
 b=sorted(set([0.0,dur]+[x for s,e,c in ints for x in (s,e)])); b=np.asarray(b); idx=np.clip(np.searchsorted(b,mids),0,len(b)-1); d=np.abs(mids-b[idx]); d=np.minimum(d,np.abs(mids-b[np.clip(idx-1,0,len(b)-1)])); return lab,d<=2.0
def met(logits,labs):
 if len(labs)==0: return None
 x=logits.astype(np.float64); y=labs.astype(np.int64); sh=x-x.max(axis=1,keepdims=True); lp=sh-np.log(np.exp(sh).sum(axis=1,keepdims=True)); ce=float(-np.mean(lp[np.arange(len(y)),y])); pr=x.argmax(axis=1); acc=float((pr==y).mean()); f=[]
 for c in range(19):
  tp=np.sum((pr==c)&(y==c)); fp=np.sum((pr==c)&(y!=c)); fn=np.sum((pr!=c)&(y==c)); f.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn>0 else 0.0)
 return {'ce':ce,'accuracy':acc,'macro_f1_19':float(np.mean(f)),'foreground_macro_f1_18':float(np.mean(f[1:]))}
def rank(v):
 order=np.argsort(v,kind='mergesort'); r=np.empty(len(v)); i=0
 while i<len(v):
  j=i+1
  while j<len(v) and v[order[j]]==v[order[i]]: j+=1
  r[order[i:j]]=(i+j-1)/2+1; i=j
 return r
def sp_rows(a,b):
 vals=[]; un=0
 for i in range(a.shape[0]):
  x=a[i].astype(float); y=b[i].astype(float)
  if np.all(x==x[0]) or np.all(y==y[0]): un+=1; continue
  rx=rank(x)-rank(x).mean(); ry=rank(y)-rank(y).mean(); den=np.sqrt(np.dot(rx,rx)*np.dot(ry,ry)); vals.append(float(np.dot(rx,ry)/den) if den>0 else None)
 return vals
def corr(x,y):
 sx=np.std(x); sy=np.std(y); return None if sx==0 or sy==0 else float(np.mean((x-x.mean())*(y-y.mean()))/(sx*sy))
def main():
 res=json.load(open(os.path.join(HERE,'CMJ_PBN5C_RESULTS.json'))); cpu=res['cpu_diagnostics']; cand=res['candidate_utility_diagnostics']; ann=ann_parse(); checks=[]; bad=[]
 def chk(name,ok,detail=None):
  checks.append({'name':name,'passed':bool(ok),'detail':detail or {}})
  if not ok: bad.append(name)
 # cosine recompute
 cos_ok=True
 for mod in ('inertial','visual'):
  for lag in LAGS:
   sums=0.0; sums2=0.0; n=0; pmeans=[]
   for k in range(4):
    for p in P:
     x=np.load(os.path.join(P3C,'standardized',f'rotation{k}',f'{p}_{mod}.npy'),allow_pickle=False); nr=np.linalg.norm(x.astype(np.float32),axis=1); a=x[:-lag]; b=x[lag:]; dots=np.sum(a*b,axis=1,dtype=np.float64); den=nr[:-lag].astype(np.float64)*nr[lag:].astype(np.float64); val=(den>0)&np.isfinite(den); cs=dots[val]/den[val]
     if cs.size: sums+=cs.sum(); sums2+=(cs*cs).sum(); n+=cs.size; pmeans.append(float(cs.mean()))
   pub=cpu['cosine_similarity'][f'{mod}_lag{lag}']
   if n!=pub['n_pairs'] or abs(sums/n-pub['mean_cosine_pooled_pairs'])>ATOL or abs(np.sqrt(max(sums2/n-(sums/n)**2,0))-pub['std_cosine_pooled_pairs'])>ATOL or abs(np.mean(pmeans)-pub['participant_rotation_mean'])>ATOL: cos_ok=False
 chk('cosine_similarity',cos_ok)
 # activity overall recompute
 dur=[]; act_rows=[]
 for p in P:
  D,ints=ann[p]; durs=[e-s for s,e,c in ints]; dur+=durs; lab,tr=labels_trans(p,T_MAP[p],ann); b=sorted(set([0.0,D]+[x for s,e,c in ints for x in (s,e)])); ch=0
  for i in range(1,len(b)):
   t=b[i]; left=0; right=0
   for s,e,c in ints:
    if s<=t<e: right=c
    if s<t<=e: left=c
   if left!=right: ch+=1
  act_rows.append((float(np.mean(durs)),float(ch/(D/3600)),float(tr.mean()),float((lab==0).mean())))
 pub=cpu['activity_stats']['overall']
 act_ok=abs(np.mean(dur)-pub['mean_duration_s'])<ATOL and abs(np.median(dur)-pub['median_duration_s'])<ATOL and abs(np.mean([r[1] for r in act_rows])-pub['participant_mean_transition_frequency_per_hour'])<ATOL and abs(np.mean([r[2] for r in act_rows])-pub['participant_mean_transition_row_fraction'])<ATOL
 chk('activity_stats',act_ok)
 # periodic offsets recompute from N3D
 po_ok=True; idx=0
 for k in range(4):
  for s in SEEDS:
   d3=json.load(open(os.path.join(P3D,'metrics',f'baselines_rotation{k}_seed{s}.json')))
   for K in KS:
    for off in range(K):
     vals={key:[] for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy','visual_count')}
     for p in GROUPS[k]:
      for key in vals: vals[key].append(d3['budgets'][str(K)]['arms'][f'fixed_periodic_offset_{off}'][p][key])
     # public periodic rows aggregate rotation seed? Wait public periodic_offsets_performance rows aggregate all rotations/seeds/participants by rotation,K,offset? Our CPU script appended per rotation,k K off with per_p over seeds/participants of that rotation.
 # recompute CPU style separate
 pubrows={ (r['rotation'],r['K'],r['offset']):r for r in cpu['periodic_offsets_performance']}
 for row in cpu['periodic_offsets_performance']:
  k,K,off=row['rotation'],row['K'],row['offset']; per=[]
  for p in GROUPS[k]:
   vv={key:[] for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy','visual_count')}
   for s in SEEDS:
    m=json.load(open(os.path.join(P3D,'metrics',f'baselines_rotation{k}_seed{s}.json')))['budgets'][str(K)]['arms'][f'fixed_periodic_offset_{off}'][p]
    for key in vv: vv[key].append(m[key])
   per.append({key:float(np.mean(vv[key])) for key in vv})
  for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy','visual_count'):
   if abs(float(np.mean([x[key] for x in per]))-row[key])>ATOL: po_ok=False
 chk('periodic_offsets',po_ok,{'rows':len(pubrows)})
 # matched retained comparisons recompute
 m_ok=True
 for row in cpu['matched_retained_comparisons']:
  k,K,arm=row['rotation'],row['K'],row['arm']; ps=[]
  for p in GROUPS[k]:
   vals=[]
   for s in SEEDS:
    T_keep=(T_MAP[p]//K)*K; lab,_=labels_trans(p,T_keep,ann)
    if arm in ('inertial_only','full_visual'):
     lg=np.load(os.path.join(P3C,'metrics','logits',f'rotation{k}_seed{s}_{arm}_{p}.npy'),allow_pickle=False)[:T_keep]; m=met(lg,lab); vals.append({key:m[key] for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy')})
    elif arm=='optimized_periodic_offset':
     m=json.load(open(os.path.join(P3D,'metrics',f'baselines_rotation{k}_seed{s}.json')))['budgets'][str(K)]['arms']['optimized_periodic_offset'][p]; vals.append({key:m[key] for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy')})
    else:
     d3=json.load(open(os.path.join(P3D,'metrics',f'baselines_rotation{k}_seed{s}.json'))); reps=[d3['budgets'][str(K)]['arms'][f'uniform_random_offset_rep{r:02d}'][p] for r in range(10)]; vals.append({key:float(np.mean([x[key] for x in reps])) for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy')})
   ps.append({key:float(np.mean([v[key] for v in vals])) for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy')})
  for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy'):
   if abs(float(np.mean([x[key] for x in ps]))-row[key])>ATOL: m_ok=False
 chk('matched_retained_comparisons',m_ok)
 # age persistence recompute
 age_ok=True; ref=json.load(open(os.path.join(P3D,'reference_policy_params.json')))['entries']
 for sched in ('optimized_periodic_offset','B_ridge'):
  agg={a:n0 for a,n0 in []}; per={a:{'c':0,'p':0,'n':0,'ne':0} for a in range(11)}
  for k in range(4):
   for s in SEEDS:
    K=10; r=int(ref[f'rotation{k}_seed{s}_K{K}']['reference_offset'])
    for p in GROUPS[k]:
     lg=np.load(os.path.join(P5A,'logits',f'rotation{k}',f'seed{s}',f'K{K}',sched,'closed_loop',f'{p}.npy'),allow_pickle=False); T=lg.shape[0]; lab,_=labels_trans(p,T,ann); pred=lg.argmax(axis=1)
     if sched=='optimized_periodic_offset': acts=np.full(T//K,r)
     else: acts=np.load(os.path.join(P5A,'actions',f'rotation{k}',f'seed{s}',f'K{K}',sched,'closed_loop',f'{p}.npy'),allow_pickle=False)
     mask=np.zeros(T,dtype=np.int8); bb=T//K
     for bi in range(bb): mask[bi*K+int(acts[bi])]=1
     t=np.arange(T); last=np.maximum.accumulate(np.where(mask==1,t,-10**9)); age=np.where(last>=0,np.minimum(10,t-last),10); age=np.where(mask==1,0,age)
     for a in range(11):
      ii=np.flatnonzero(age==a); per[a]['n']+=len(ii); per[a]['c']+=int((pred[ii]==lab[ii]).sum()); ip=ii[ii>0]; per[a]['ne']+=len(ip); per[a]['p']+=int((pred[ip]==pred[ip-1]).sum())
  pub={x['age']:x for x in cpu['age_persistence'][sched]}
  for a in range(11):
   x=per[a]; acc=x['c']/x['n'] if x['n'] else None; per_val=x['p']/x['ne'] if x['ne'] else None
   if x['n']!=pub[a]['n_rows'] or (acc is not None and abs(acc-pub[a]['accuracy'])>ATOL) or (per_val is not None and abs(per_val-pub[a]['prediction_persistence'])>ATOL): age_ok=False
 chk('age_persistence',age_ok)
 # stable vs transition performance recompute
 st_ok=True; pubst={(r['rotation'],r['K'],r['arm'],r['stratum']):r for r in cpu['stable_transition_performance']}
 for k in range(4):
  for K in KS:
   for arm in ('inertial_only','full_visual','optimized_periodic_offset','B_ridge','C_mlp_utility','D_oracle_imitation'):
    vals={st:[] for st in ('stable_inside_activity','transition_region')}
    for s in SEEDS:
     for p in GROUPS[k]:
      T_keep=(T_MAP[p]//K)*K; lab,tr=labels_trans(p,T_keep,ann)
      if arm in ('inertial_only','full_visual'): lg=np.load(os.path.join(P3C,'metrics','logits',f'rotation{k}_seed{s}_{arm}_{p}.npy'),allow_pickle=False)[:T_keep]
      else:
       pol='optimized_periodic_offset' if arm=='optimized_periodic_offset' else arm; lg=np.load(os.path.join(P5A,'logits',f'rotation{k}',f'seed{s}',f'K{K}',pol,'closed_loop',f'{p}.npy'),allow_pickle=False)
      for st,mask in (('stable_inside_activity',(lab>0)&(~tr)),('transition_region',tr)):
       if mask.any(): vals[st].append(met(lg[mask],lab[mask]))
    for st in vals:
     row=pubst[(k,K,arm,st)]; v=vals[st]
     for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy'):
      exp=float(np.mean([x[key] for x in v])) if v else None
      if exp is None and row[key] is not None: st_ok=False
      if exp is not None and (row[key] is None or abs(exp-row[key])>ATOL): st_ok=False
 chk('stable_transition_performance',st_ok)
 # candidate diagnostics recompute from npz raw arrays
 cand_ok=True; raw={}
 for k in range(4):
  for s in SEEDS:
   d=json.load(open(os.path.join(P5C,'receipts',f'candidate_rotation{k}_seed{s}.json')))
   for K in KS:
    r=d['budgets'][str(K)]['reference_offset']; z=np.load(os.path.join(P5C,'metrics',f'candidate_rotation{k}_seed{s}_K{K}.npz'))
    for p in GROUPS[k]:
     ce=z[f'{p}__ce'].astype(np.float64); corr=z[f'{p}__corr'].astype(np.float64); delta=ce[:,r][:,None]-ce; predB=z[f'{p}__pred_B'].astype(np.float64); predC=z[f'{p}__pred_C'].astype(np.float64)
     st=d['budgets'][str(K)]['per_participant'][p]; checks_pair=[abs(np.var(delta,axis=1).mean()-st['candidate_utility_variance_mean'])<1e-8,abs(np.mean(delta.max(axis=1)>0)-st['positive_action_frequency'])<1e-8,abs(delta.max(axis=1).mean()-st['oracle_gain_mean'])<1e-8]
     for name,pred in (('B_ridge',predB),('C_mlp_utility',predC)):
      sp=sp_rows(pred,delta); spv=[x for x in sp if x is not None]; pra=[]; und=0
      for i in range(delta.shape[0]):
       good=0.0; n=0
       for j in range(pred.shape[1]):
        for l in range(j+1,pred.shape[1]):
         if delta[i,j]==delta[i,l]: continue
         n+=1; good+=0.5 if pred[i,j]==pred[i,l] else (1.0 if (pred[i,j]-pred[i,l])*(delta[i,j]-delta[i,l])>0 else 0.0)
       if n: pra.append(good/n)
       else: und+=1
      checks_pair += [abs(np.mean((pred-delta)**2)-st[name]['mse'])<1e-8,abs(np.mean(spv)-st[name]['spearman_mean'])<1e-8,abs(np.mean(pra)-st[name]['pairwise_ranking_accuracy'])<1e-8]
      # top action
      def top(mat):
       ri=np.argmax(mat,axis=1); mx=mat.max(axis=1); ri[mat[:,r]==mx]=r; return ri
      checks_pair.append(abs(np.mean(top(pred)==top(delta))-st[name]['top_action_agreement'])<1e-8)
     dce=delta.reshape(-1); dcorr=(corr-corr[:,r][:,None]).reshape(-1); ac=st['ce_correctness_association']; checks_pair += [abs(np.mean((dce>0)&(dcorr>0))-ac['positive_both_fraction'])<1e-8,abs(np.mean(np.sign(dce)==np.sign(dcorr))-ac['sign_agreement_fraction'])<1e-8]
     if not all(checks_pair): cand_ok=False
 chk('candidate_utility_and_ce_correctness',cand_ok)
 # compare public aggregate candidate top-level values for one row/overall
 c_ok=True
 for row in cand['rotation_K']:
  k,K=row['rotation'],row['K']; pids=GROUPS[k]; r=json.load(open(os.path.join(P5C,'receipts',f'candidate_rotation{k}_seed2027.json')))['budgets'][str(K)]['reference_offset']
  # recompute participant seed averages
  vals={key:[] for key in ('candidate_utility_variance_mean','positive_action_frequency','oracle_gain_mean')}; mses=[]
  for p in pids:
   sts=[]
   for s in SEEDS:
    d=json.load(open(os.path.join(P5C,'receipts',f'candidate_rotation{k}_seed{s}.json')))['budgets'][str(K)]['per_participant'][p]; sts.append(d)
   for key in vals: vals[key].append(float(np.mean([x[key] for x in sts])))
   mses.append(float(np.mean([x['B_ridge']['mse'] for x in sts])))
  for key in vals:
   if abs(row[key]['mean']-float(np.mean(vals[key])))>1e-8: c_ok=False
  if abs(row['B_ridge']['mse']['mean']-float(np.mean(mses)))>1e-8: c_ok=False
 chk('candidate_public_aggregate',c_ok)
 failed=[c['name'] for c in checks if not c['passed']]; rec={'schema':'cmj-pbn5c-independent-replay-receipt-v1','stage':'PB-N5C — Temporal redundancy diagnostics','status':'VERIFIED' if not failed else 'FAILED','no_production_imports':True,'checks':checks,'checks_passed':len(checks)-len(failed),'checks_total':len(checks),'failed_checks':failed,'artifact_hashes':{f:sha(os.path.join(HERE,f)) for f in ('CMJ_PBN5C_RESULTS.json','CMJ_PBN5C_CPU_RESULTS.json')},'generated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
 json.dump(rec,open(os.path.join(HERE,'CMJ_PBN5C_INDEPENDENT_REPLAY_RECEIPT.json'),'w'),indent=2); print('VERIFY_PBN5C',rec['status'],rec['checks_passed'],'/',rec['checks_total'],failed)
 if failed: raise SystemExit(1)
if __name__=='__main__': main()

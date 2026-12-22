#!/usr/bin/env python3
"""PB-N5C CPU diagnostics: redundancy, transitions, age persistence, periodic/matched comparisons, stable/transition strata."""
from __future__ import annotations
import json, os, sys, time
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PB=os.path.abspath(os.path.join(HERE,'..'))
if HERE not in sys.path: sys.path.insert(0,HERE)
from pbn5c_common import *
PRIV='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b'; P3C=os.path.join(PRIV,'pbn3c'); P3D=os.path.join(PRIV,'pbn3d'); P4=os.path.join(PRIV,'pbn4'); P5A=os.path.join(PRIV,'pbn5a'); P5C=os.path.join(PRIV,'pbn5c')
SEEDS=[2027,2028,2029]; KS=[2,3,5,10]; LAGS=[1,2,5,10,20,40]; ROTS=[0,1,2,3]
def rotspec(k):
 ev=GROUPS[f'G{k}']; pf=GROUPS[f'G{(k+1)%4}']; return ev,pf

def participant_list(rows,key): return [r for r in rows if r.get('participant')==key]
def mean_or_none(vals):
 v=[x for x in vals if x is not None]; return {'mean':float(np.mean(v)) if v else None,'std':float(np.std(v)) if v else None,'n_defined':len(v),'n_total':len(vals)}
def main():
 t0=time.time(); ann=parse_annotations(os.path.join(PRIV,'pbn3a','annotations','60fps','wear_split_1.json'))
 # 1 cosine similarities
 cosine={f'{mod}_lag{lag}':{'sum_cos':0.0,'sum_cos2':0.0,'n_pairs':0,'per_rot_participant_means':[]} for mod in ('inertial','visual') for lag in LAGS}
 for k in ROTS:
  for p in PARTICIPANTS:
   T=T_MAP[p]
   for mod in ('inertial','visual'):
    x=np.load(os.path.join(P3C,'standardized',f'rotation{k}',f'{p}_{mod}.npy'),allow_pickle=False)
    norms=np.linalg.norm(x.astype(np.float32),axis=1)
    for lag in LAGS:
     a=x[:-lag].astype(np.float32); b=x[lag:].astype(np.float32); dots=np.sum(a*b,axis=1,dtype=np.float64); den=norms[:-lag].astype(np.float64)*norms[lag:].astype(np.float64); valid=(den>0)&np.isfinite(den); cs=dots[valid]/den[valid]
     if cs.size:
      key=f'{mod}_lag{lag}'; st=cosine[key]; st['sum_cos']+=float(cs.sum()); st['sum_cos2']+=float(np.square(cs).sum()); st['n_pairs']+=int(cs.size); st['per_rot_participant_means'].append(float(cs.mean()))
 cos_out={}
 for key,st in cosine.items():
  n=st['n_pairs']; mean=st['sum_cos']/n if n else None; var=st['sum_cos2']/n-mean*mean if n else None
  vals=[x for x in st['per_rot_participant_means']]; cos_out[key]={'mean_cosine_pooled_pairs':mean,'std_cosine_pooled_pairs':float(np.sqrt(max(var,0))) if var is not None else None,'n_pairs':n,'participant_rotation_mean':float(np.mean(vals)) if vals else None,'participant_rotation_std':float(np.std(vals)) if vals else None,'n_participant_rotations':len(vals)}
 # 2 feature change stable inside activity vs transition
 change_vals={'inertial':{'stable':[],'transition':[]},'visual':{'stable':[],'transition':[]}}
 labels_cache={}
 for p in PARTICIPANTS:
  lab,tr=labels_and_transition(p,T_MAP[p],ann)
  for k in ROTS:
   for mod in ('inertial','visual'):
    x=np.load(os.path.join(P3C,'standardized',f'rotation{k}',f'{p}_{mod}.npy'),allow_pickle=False); diff=np.linalg.norm(x[1:].astype(np.float64)-x[:-1].astype(np.float64),axis=1); lab_t=lab[1:]; tr_t=tr[1:]
    stable=(lab_t>0)&(~tr_t); change_vals[mod]['stable'].append(diff[stable]); change_vals[mod]['transition'].append(diff[tr_t])
 change_out={}
 for mod in ('inertial','visual'):
  change_out[mod]={}
  for stratum in ('stable','transition'):
   arr=np.concatenate(change_vals[mod][stratum]) if change_vals[mod][stratum] else np.array([])
   change_out[mod][stratum]={'n_values':int(arr.size),'mean':float(arr.mean()) if arr.size else None,'std':float(arr.std()) if arr.size else None,'median':float(np.median(arr)) if arr.size else None,'q10':float(np.percentile(arr,10)) if arr.size else None,'q25':float(np.percentile(arr,25)) if arr.size else None,'q75':float(np.percentile(arr,75)) if arr.size else None,'q90':float(np.percentile(arr,90)) if arr.size else None}
 # 3 activity durations/transition frequency
 act_rows=[]; dur_all=[]
 for p in PARTICIPANTS:
  durs=[e-s for s,e,c in ann[p]['intervals']]; dur_all.extend(durs); T=T_MAP[p]; lab,tr=labels_and_transition(p,T,ann)
  # unique state change boundaries: interval starts/ends + 0,duration; count transitions where adjacent state differs
  b=set([0.0,ann[p]['duration']]);
  for s,e,c in ann[p]['intervals']: b.add(s); b.add(e)
  b=sorted(b); changes=0
  for i in range(len(b)):
   t=b[i]; # state just right vs just left
   left=0; right=0
   for s,e,c in ann[p]['intervals']:
    if s<=t<e: right=c
    if s< t<=e: left=c
   if i>0 and left!=right: changes+=1
  act_rows.append({'participant':p,'duration_s':ann[p]['duration'],'n_intervals':len(durs),'mean_activity_duration_s':float(np.mean(durs)) if durs else None,'median_activity_duration_s':float(np.median(durs)) if durs else None,'transition_frequency_per_hour':float(changes/(ann[p]['duration']/3600.0)),'transition_row_fraction':float(tr.mean()),'null_row_fraction':float((lab==0).mean())})
 dur_ok=[x['mean_activity_duration_s'] for x in act_rows if x['mean_activity_duration_s'] is not None]
 activity_out={'overall':{'n_participants':17,'n_annotation_intervals':len(dur_all),'mean_duration_s':float(np.mean(dur_all)),'median_duration_s':float(np.median(dur_all)),'min_duration_s':float(np.min(dur_all)),'max_duration_s':float(np.max(dur_all)),'participant_mean_activity_duration_mean':float(np.mean([np.mean([e-s for s,e,c in ann[p]['intervals']]) for p in PARTICIPANTS])),'participant_mean_transition_frequency_per_hour':float(np.mean([r['transition_frequency_per_hour'] for r in act_rows])),'participant_mean_transition_row_fraction':float(np.mean([r['transition_row_fraction'] for r in act_rows])),'participant_mean_null_row_fraction':float(np.mean([r['null_row_fraction'] for r in act_rows]))}}
 # 4 periodic offset performance from frozen PB-N3D metrics
 periodic_rows=[]; d3_cache={}
 for k in ROTS:
  for s in SEEDS:
   d=load_json(os.path.join(P3D,'metrics',f'baselines_rotation{k}_seed{s}.json')); d3_cache[(k,s)]=d
 for k in ROTS:
  ev,_=rotspec(k)
  for K in KS:
   for off in range(K):
    per_p=[]
    for p in ev:
     vals=[]
     for s in SEEDS:
      m=d3_cache[(k,s)]['budgets'][str(K)]['arms'][f'fixed_periodic_offset_{off}'][p]; vals.append(m)
     per_p.append({key:float(np.mean([v[key] for v in vals])) for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy','visual_count')})
    periodic_rows.append({'rotation':k,'K':K,'offset':off,'n_participants':len(per_p),**{key:float(np.mean([x[key] for x in per_p])) for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy','visual_count')}})
 # 5 matched retained comparisons
 matched_rows=[]
 for k in ROTS:
  ev,_=rotspec(k)
  for K in KS:
   # per seed/participant arms
   per_participant={p:{arm:[] for arm in ('inertial_only','full_visual','optimized_periodic_offset','uniform_random_offset')} for p in ev}
   for s in SEEDS:
    for p in ev:
     T_keep=(T_MAP[p]//K)*K; lab=labels_and_transition(p,T_keep,ann)[0]
     for sched in ('inertial_only','full_visual'):
      lp=os.path.join(P3C,'metrics','logits',f'rotation{k}_seed{s}_{sched}_{p}.npy'); logits=np.load(lp,allow_pickle=False)[:T_keep]; m=metrics(logits,lab); per_participant[p][sched].append({key:m[key] for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy')})
     arms=d3_cache[(k,s)]['budgets'][str(K)]['arms']; mopt=arms['optimized_periodic_offset'][p]; per_participant[p]['optimized_periodic_offset'].append({key:mopt[key] for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy')})
     reps=[arms[f'uniform_random_offset_rep{r:02d}'][p] for r in range(10)]; per_participant[p]['uniform_random_offset'].append({key:float(np.mean([x[key] for x in reps])) for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy')})
   for arm in ('inertial_only','full_visual','optimized_periodic_offset','uniform_random_offset'):
    pmeans=[]
    for p in ev:
     pmeans.append({key:float(np.mean([v[key] for v in per_participant[p][arm]])) for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy')})
    matched_rows.append({'rotation':k,'K':K,'arm':arm,'n_participants':len(pmeans),'support':'identical retained first T_keep rows',**{key:float(np.mean([x[key] for x in pmeans])) for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy')}})
 # 6 age persistence from N5A logits K10
 age_rows={'optimized_periodic_offset':[],'B_ridge':[]}
 ref_entries=load_json(os.path.join(P3D,'reference_policy_params.json'))['entries']
 for sched in ('optimized_periodic_offset','B_ridge'):
  per_age={a:{'correct':0,'persist':0,'n':0,'n_persist_eligible':0} for a in range(11)}
  for k in ROTS:
   ev,_=rotspec(k); K=10
   for s in SEEDS:
    r=int(ref_entries[f'rotation{k}_seed{s}_K{K}']['reference_offset'])
    for p in ev:
     lp=os.path.join(P5A,'logits',f'rotation{k}',f'seed{s}',f'K{K}',sched,'closed_loop',f'{p}.npy'); logits=np.load(lp,allow_pickle=False); T=logits.shape[0]; lab=labels_and_transition(p,T,ann)[0]; pred=np.argmax(logits,axis=1)
     if sched=='optimized_periodic_offset': actions=np.full(T//K,r,dtype=np.int64)
     else: actions=np.load(os.path.join(P5A,'actions',f'rotation{k}',f'seed{s}',f'K{K}',sched,'closed_loop',f'{p}.npy'),allow_pickle=False)
     age,mask=age_from_visual_positions(T,K,actions)
     for a in range(11):
      idx=np.flatnonzero(age==a)
      if idx.size:
       st=per_age[a]; st['n']+=int(idx.size); st['correct']+=int((pred[idx]==lab[idx]).sum()); idxp=idx[idx>0]; st['n_persist_eligible']+=int(idxp.size); st['persist']+=int((pred[idxp]==pred[idxp-1]).sum())
  for a in range(11):
   st=per_age[a]; age_rows[sched].append({'age':a,'n_rows':st['n'],'accuracy':float(st['correct']/st['n']) if st['n'] else None,'prediction_persistence':float(st['persist']/st['n_persist_eligible']) if st['n_persist_eligible'] else None,'n_persistence_eligible':st['n_persist_eligible']})
 # 7 stable vs transition performance
 strata_rows=[]
 for arm in ('inertial_only','full_visual','optimized_periodic_offset','B_ridge','C_mlp_utility','D_oracle_imitation'):
  for k in ROTS:
   ev,_=rotspec(k)
   for K in KS:
    acc_by_stratum={st:[] for st in ('stable_inside_activity','transition_region')}; count_by={st:[] for st in ('stable_inside_activity','transition_region')}
    for s in SEEDS:
     for p in ev:
      T_keep=(T_MAP[p]//K)*K; lab,tr=labels_and_transition(p,T_keep,ann)
      if arm in ('inertial_only','full_visual'):
       sched='inertial_only' if arm=='inertial_only' else 'full_visual'; lp=os.path.join(P3C,'metrics','logits',f'rotation{k}_seed{s}_{sched}_{p}.npy'); logits=np.load(lp,allow_pickle=False)[:T_keep]
      else:
       pol='optimized_periodic_offset' if arm=='optimized_periodic_offset' else arm; lp=os.path.join(P5A,'logits',f'rotation{k}',f'seed{s}',f'K{K}',pol,'closed_loop',f'{p}.npy'); logits=np.load(lp,allow_pickle=False)
      for st,mask in (('stable_inside_activity',(lab>0)&(~tr)),('transition_region',tr)):
       if mask.any():
        m=metrics(logits[mask],lab[mask]); acc_by_stratum[st].append({key:m[key] for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy')}); count_by[st].append(int(mask.sum()))
       else: count_by[st].append(0)
    for st in ('stable_inside_activity','transition_region'):
     vals=acc_by_stratum[st]; row={'rotation':k,'K':K,'arm':arm,'stratum':st,'n_participant_rot_seed_cases':len(vals),'mean_rows_per_case':float(np.mean(count_by[st])) if count_by[st] else 0.0}
     for key in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy'):
      row[key]=float(np.mean([v[key] for v in vals])) if vals else None
     strata_rows.append(row)
 out={'schema':'cmj-pbn5c-cpu-diagnostics-v1','generated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'cosine_similarity':cos_out,'feature_change_stable_vs_transition':change_out,'activity_stats':activity_out,'periodic_offsets_performance':periodic_rows,'matched_retained_comparisons':matched_rows,'age_persistence':age_rows,'stable_transition_performance':strata_rows,'elapsed_seconds':time.time()-t0}
 os.makedirs(os.path.join(HERE,'metrics'),exist_ok=True); os.makedirs(P5C,exist_ok=True)
 json.dump(out,open(os.path.join(P5C,'cpu_diagnostics_private.json'),'w'),indent=2); open(os.path.join(P5C,'cpu_diagnostics_private.json'),'a').write('\n')
 # public safe subset exclude per-participant private label_counts/activity rows not present anyway
 pub={k:v for k,v in out.items() if k not in ('schema','generated_utc')}; pub['schema']='cmj-pbn5c-cpu-diagnostics-v1'; pub['generated_utc']=out['generated_utc']; pub['public_privacy']='Aggregate diagnostics only; no participant identifiers/raw labels/features.'
 json.dump(pub,open(os.path.join(HERE,'CMJ_PBN5C_CPU_RESULTS.json'),'w'),indent=2); open(os.path.join(HERE,'CMJ_PBN5C_CPU_RESULTS.json'),'a').write('\n')
 print('N5C_CPU_DONE',round(out['elapsed_seconds'],1))
if __name__=='__main__': main()

#!/usr/bin/env python3
import csv,json,os,sys,time,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.abspath(os.path.join(HERE,'..','pbn5d')))
from pbn5_stats import bootstrap_indices,paired_stats
PRIV='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn5f'; GROUPS={0:['sbj_1','sbj_5','sbj_9','sbj_13','sbj_17'],1:['sbj_2','sbj_6','sbj_10','sbj_14'],2:['sbj_3','sbj_7','sbj_11','sbj_15'],3:['sbj_4','sbj_8','sbj_12','sbj_16']}; SEEDS=[2027,2028,2029]; KS=[5,10]; FAMS=['restricted','flexible']; ARMS=['A_timing_age','B_full_ridge','C_mlp_utility','D_imitation','E_permuted_ridge','F_uniform_random_candidate']; COMPARATORS=['optimized_periodic_offset','PB_N4_B_ridge','PB_N4_C_mlp','PB_N3D_uniform_random_offset','PB_N3D_signal_change_heuristic','PB_N3D_entropy_heuristic','N5E_restricted_reference_history_oracle','N5E_flexible_reference_history_oracle','N5E_restricted_closed_loop_diagnostic_oracle','N5E_flexible_closed_loop_diagnostic_oracle']; METRICS=['macro_f1_19','foreground_macro_f1_18','ce','accuracy','visual_count']
def getm(m,K):
 out={k:float(m[k]) if m.get(k) is not None else np.nan for k in METRICS}
 if np.isnan(out['visual_count']) and 'n_rows' in m: out['visual_count']=float(m['n_rows'])/float(K)
 return out
def main():
 raw={k:{K:{fam:{p:{} for p in GROUPS[k]} for fam in FAMS} for K in KS} for k in range(4)}; files=[]
 for k in range(4):
  for s in SEEDS:
   fp=os.path.join(PRIV,'receipts',f'policy_rotation{k}_seed{s}.json'); d=json.load(open(fp)); files.append(fp)
   for K in KS:
    for fam in FAMS:
     for p in GROUPS[k]:
      pm=d['budgets'][str(K)]['metrics'][fam][p]; raw[k][K][fam][p][s]={arm:getm(pm[arm],K) for arm in pm}
 # participant seed avg
 pseed={}
 for k in range(4):
  for K in KS:
   for fam in FAMS:
    for p in GROUPS[k]:
     arms=set().union(*[set(raw[k][K][fam][p][s].keys()) for s in SEEDS]); pseed.setdefault((k,K,fam,p),{})
     for arm in arms:
      pseed[(k,K,fam,p)][arm]={m:float(np.nanmean([raw[k][K][fam][p][s][arm][m] for s in SEEDS])) for m in METRICS}
 # arm summary
 arms_rows=[]
 for k in range(4):
  for K in KS:
   for fam in FAMS:
    armnames=sorted(set().union(*[set(pseed[(k,K,fam,p)].keys()) for p in GROUPS[k]]))
    for arm in armnames:
     vals=[pseed[(k,K,fam,p)][arm] for p in GROUPS[k]]; row={'rotation':k,'K':K,'family':fam,'arm':arm,'n_participants':len(vals)}
     for m in METRICS: row[m]=float(np.nanmean([v[m] for v in vals]))
     arms_rows.append(row)
 for K in KS:
  for fam in FAMS:
   allarms=sorted(set().union(*[set(pseed[(k,K,fam,p)].keys()) for k in range(4) for p in GROUPS[k]]))
   for arm in allarms:
    vals=[]
    for k in range(4):
     for p in GROUPS[k]: vals.append(pseed[(k,K,fam,p)][arm])
    row={'rotation':'overall17','K':K,'family':fam,'arm':arm,'n_participants':17}
    for m in METRICS: row[m]=float(np.nanmean([v[m] for v in vals]))
    arms_rows.append(row)
 # comparisons
 comps=[]
 def add_comp(scope,label,k,K,idx,pids,fam_a,arm_a,fam_b,arm_b,ctype):
  def getvals(p): return np.asarray([pseed[(k if scope!='overall17' else kk,K,fam, p)][arm]['macro_f1_19'] for kk in ([k] if scope!='overall17' else range(4)) for p in ([p] if scope!='overall17' else [p])][0] if False else 0)
  # explicit helpers
  if scope=='rotation':
   lv=[pseed[(k,K,fam_a,p)][arm_a]['macro_f1_19'] for p in pids]; bv=[pseed[(k,K,fam_b,p)][arm_b]['macro_f1_19'] for p in pids]
  else:
   lv=[pseed[(kk,K,fam_a,p)][arm_a]['macro_f1_19'] for kk in range(4) for p in GROUPS[kk]]; bv=[pseed[(kk,K,fam_b,p)][arm_b]['macro_f1_19'] for kk in range(4) for p in GROUPS[kk]]
  st=paired_stats(lv,bv,idx); comps.append({'scope':scope,'rotation':label,'K':K,'comparison_type':ctype,'learned_family':fam_a,'learned_arm':arm_a,'baseline_family':fam_b,'baseline_arm':arm_b,'metric':'macro_f1_19',**st})
 for K in KS:
  # rotation-specific
  for k in range(4):
   pids=GROUPS[k]; idx=bootstrap_indices(len(pids))
   for fam in FAMS:
    # feature conditional vs timing/permuted
    for arm in ('B_full_ridge','C_mlp_utility','D_imitation','F_uniform_random_candidate'):
     for ctrl in ('A_timing_age','E_permuted_ridge'):
      add_comp('rotation',k,k,K,idx,pids,fam,arm,fam,ctrl,'feature_conditional_vs_control')
    for arm in ARMS:
     for comp_arm in COMPARATORS:
      if comp_arm in pseed[(k,K,fam,pids[0])]: add_comp('rotation',k,k,K,idx,pids,fam,arm,fam,comp_arm,'learned_vs_comparator')
    for arm in ARMS: add_comp('rotation',k,k,K,idx,pids,'flexible',arm,'restricted',arm,'flexible_minus_restricted')
  # overall17
  idxo=bootstrap_indices(17); allp=[p for kk in range(4) for p in GROUPS[kk]]
  for fam in FAMS:
   for arm in ('B_full_ridge','C_mlp_utility','D_imitation','F_uniform_random_candidate'):
    for ctrl in ('A_timing_age','E_permuted_ridge'): add_comp('overall17','overall17',None,K,idxo,allp,fam,arm,fam,ctrl,'feature_conditional_vs_control')
   for arm in ARMS:
    for comp_arm in COMPARATORS:
     if comp_arm in pseed[(0,K,fam,GROUPS[0][0])] or comp_arm in list(pseed.keys()) and False: pass
     # check availability across participant keys
     avail=True
     for kk in range(4):
      for p in GROUPS[kk]:
       if comp_arm not in pseed[(kk,K,fam,p)]: avail=False; break
      if not avail: break
     if avail: add_comp('overall17','overall17',None,K,idxo,allp,fam,arm,fam,comp_arm,'learned_vs_comparator')
  for arm in ARMS: add_comp('overall17','overall17',None,K,idxo,allp,'flexible',arm,'restricted',arm,'flexible_minus_restricted')
 out={'schema':'cmj-pbn5f-results-v1','stage':'PB-N5F — Deployable variable-density policies','generated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'public_privacy':'Aggregate metrics and anonymous sorted participant deltas only; no participant IDs/weights/logits in public results.','seeds':SEEDS,'budgets_K':KS,'families':FAMS,'arms':ARMS,'arm_summary':arms_rows,'paired_comparisons':comps,'private_files_sha256':{os.path.basename(p):__import__('hashlib').sha256(open(p,'rb').read()).hexdigest() for p in files},'status':'COMPLETE'}
 json.dump(out,open(os.path.join(HERE,'CMJ_PBN5F_RESULTS.json'),'w'),indent=2); open(os.path.join(HERE,'CMJ_PBN5F_RESULTS.json'),'a').write('\n')
 with open(os.path.join(HERE,'CMJ_PBN5F_RESULTS_TABLE.csv'),'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(arms_rows[0].keys())); w.writeheader(); w.writerows(arms_rows)
 print('N5F agg',len(arms_rows),len(comps))
if __name__=='__main__': main()

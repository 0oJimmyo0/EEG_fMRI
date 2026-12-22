#!/usr/bin/env python3
import csv,json,os,sys,time,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from pbn5_stats import bootstrap_indices,paired_stats
PRIV='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn5d'; GROUPS={0:['sbj_1','sbj_5','sbj_9','sbj_13','sbj_17'],1:['sbj_2','sbj_6','sbj_10','sbj_14'],2:['sbj_3','sbj_7','sbj_11','sbj_15'],3:['sbj_4','sbj_8','sbj_12','sbj_16']}; SEEDS=[2027,2028,2029]; KS=[5,10]; MODES=['all_retained','common_support']; POLS=['H1_ridge','H1_mlp','H2_ridge','H2_mlp','H4_ridge','H4_mlp','optimized_periodic_offset','PB_N4_B_ridge','PB_N4_C_mlp']; METRICS=['macro_f1_19','foreground_macro_f1_18','ce','accuracy','visual_count']
def load_all():
 raw={k:{K:{p:{} for p in GROUPS[k]} for K in KS} for k in range(4)}; files=[]; diag={k:{K:{s:{} for s in SEEDS} for K in KS} for k in range(4)}
 for k in range(4):
  for s in SEEDS:
   p=os.path.join(PRIV,'receipts',f'pbn5d_rotation{k}_seed{s}.json'); d=json.load(open(p)); files.append(p)
   for K in KS:
    ev=d['budgets'][str(K)]['per_participant_metrics']
    for p in GROUPS[k]:
     armvals={}
     for H in (1,2,4):
      for name in ('ridge','mlp'):
       armvals[f'H{H}_{name}']={m:ev[p][f'H{H}_{name}'][m] for m in MODES}
     for cname in ('optimized_periodic_offset','PB_N4_B_ridge','PB_N4_C_mlp'):
      armvals[cname]={m:ev[p][cname][m] for m in MODES}
     raw[k][K][p][s]=armvals
    diag[k][K][s]={'H1_error':d['diagnostics'][f'K{K}_H1_reference_target_verification']['max_abs_error_vs_pbn4'],'ranking':d['diagnostics'][f'K{K}_horizon_ranking']}
 return raw,files,diag
def main():
 raw,files,diag=load_all()
 # participant seed averages [k][K][p][arm][mode][metric]
 pseed={}
 for k in range(4):
  for K in KS:
   for p in GROUPS[k]:
    pseed.setdefault(k,{}).setdefault(K,{})[p]={}
    for arm in POLS:
     for mode in MODES:
      pseed[k][K][p][(arm,mode)]={m:float(np.mean([raw[k][K][p][s][arm][mode][m] for s in SEEDS])) for m in METRICS}
 arm_rows=[]
 for k in range(4):
  for K in KS:
   for mode in MODES:
    for arm in POLS:
     vals=[pseed[k][K][p][(arm,mode)] for p in GROUPS[k]]; row={'rotation':k,'K':K,'mode':mode,'arm':arm,'n_participants':len(vals),'scope':'rotation'}
     for m in METRICS: row[m]=float(np.mean([v[m] for v in vals]))
     arm_rows.append(row)
 for K in KS:
  for mode in MODES:
   for arm in POLS:
    vals=[]
    for k in range(4):
     for p in GROUPS[k]: vals.append(pseed[k][K][p][(arm,mode)])
    row={'rotation':'overall17','K':K,'mode':mode,'arm':arm,'n_participants':17,'scope':'overall17'}
    for m in METRICS: row[m]=float(np.mean([v[m] for v in vals]))
    arm_rows.append(row)
 # comparisons
 comparisons=[]
 for K in KS:
  # rotation specific indices
  for k in range(4):
   pids=GROUPS[k]; idx=bootstrap_indices(len(pids))
   for mode in MODES:
    for base in ('optimized_periodic_offset','PB_N4_B_ridge','PB_N4_C_mlp'):
     bv=[pseed[k][K][p][(base,mode)]['macro_f1_19'] for p in pids]
     for arm in [a for a in POLS if a.startswith('H')]:
      lv=[pseed[k][K][p][(arm,mode)]['macro_f1_19'] for p in pids]; st=paired_stats(lv,bv,idx); comparisons.append({'scope':'rotation','rotation':k,'K':K,'mode':mode,'learned':arm,'baseline':base,'metric':'macro_f1_19',**st})
    for H,ref in (('H2','H1'),('H4','H1')):
     for name in ('ridge','mlp'):
      lv=[pseed[k][K][p][(f'{H}_{name}',mode)]['macro_f1_19'] for p in pids]; bv=[pseed[k][K][p][(f'{ref}_{name}',mode)]['macro_f1_19'] for p in pids]; st=paired_stats(lv,bv,idx); comparisons.append({'scope':'rotation','rotation':k,'K':K,'mode':mode,'learned':f'{H}_{name}','baseline':f'{ref}_{name}','metric':'macro_f1_19',**st})
  # overall17
  idxo=bootstrap_indices(17); allp=[p for k in range(4) for p in GROUPS[k]]; lookup={p:k for k in range(4) for p in GROUPS[k]}
  for mode in MODES:
   for base in ('optimized_periodic_offset','PB_N4_B_ridge','PB_N4_C_mlp'):
    bv=[pseed[lookup[p]][K][p][(base,mode)]['macro_f1_19'] for p in allp]
    for arm in [a for a in POLS if a.startswith('H')]:
     lv=[pseed[lookup[p]][K][p][(arm,mode)]['macro_f1_19'] for p in allp]; st=paired_stats(lv,bv,idxo); comparisons.append({'scope':'overall17','rotation':'overall17','K':K,'mode':mode,'learned':arm,'baseline':base,'metric':'macro_f1_19',**st})
   for H,ref in (('H2','H1'),('H4','H1')):
    for name in ('ridge','mlp'):
     lv=[pseed[lookup[p]][K][p][(f'{H}_{name}',mode)]['macro_f1_19'] for p in allp]; bv=[pseed[lookup[p]][K][p][(f'{ref}_{name}',mode)]['macro_f1_19'] for p in allp]; st=paired_stats(lv,bv,idxo); comparisons.append({'scope':'overall17','rotation':'overall17','K':K,'mode':mode,'learned':f'{H}_{name}','baseline':f'{ref}_{name}','metric':'macro_f1_19',**st})
 # diagnostics aggregate
 diag_rows=[]
 for k in range(4):
  for K in KS:
   for H in ('H2','H4'):
    key=f'{H}_vs_H1'; vals=[]
    for s in SEEDS:
     r=diag[k][K][s]['ranking'][key]; vals.append(r)
    row={'rotation':k,'K':K,'comparison':key,'n_seeds':len(vals)}
    for keym in ('spearman_mean','top_action_agreement','sign_reversal_fraction','sign_reversal_candidate_entries','sign_reversal_total_entries','immediate_delta1_mean','immediate_delta1_var','downstream_deltaH_minus_delta1_mean','downstream_deltaH_minus_delta1_var'):
     vv=[x[keym] for x in vals if x.get(keym) is not None]; row[keym]=float(np.mean(vv)) if vv else None
    diag_rows.append(row)
 h1_checks=[]
 for k in range(4):
  for s in SEEDS:
   for K in KS: h1_checks.append(diag[k][K][s]['H1_error'])
 diagnostics={'H1_reference_target_verification':{'max_abs_error_all_runs':max(h1_checks),'n_runs_checked':len(h1_checks),'tolerance_torch_float32':1e-5,'passed':max(h1_checks)<=1e-5},'horizon_ranking_diagnostics':diag_rows}
 out={'schema':'cmj-pbn5d-results-v1','stage':'PB-N5D — Extended-horizon supervision','generated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'public_privacy':'Aggregate metrics and anonymous sorted participant deltas only; no participant IDs/weights/logits in public results.','seeds':SEEDS,'budgets_K':KS,'horizons':[1,2,4],'arm_summary':arm_rows,'paired_comparisons':comparisons,'diagnostics':diagnostics,'private_files_sha256':{os.path.basename(p):__import__('hashlib').sha256(open(p,'rb').read()).hexdigest() for p in files},'status':'COMPLETE'}
 json.dump(out,open(os.path.join(HERE,'CMJ_PBN5D_RESULTS.json'),'w'),indent=2); open(os.path.join(HERE,'CMJ_PBN5D_RESULTS.json'),'a').write('\n')
 with open(os.path.join(HERE,'CMJ_PBN5D_RESULTS_TABLE.csv'),'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(arm_rows[0].keys())); w.writeheader(); w.writerows(arm_rows)
 print('N5D agg',len(arm_rows),len(comparisons))
if __name__=='__main__': main()

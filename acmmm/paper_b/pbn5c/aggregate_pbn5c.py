#!/usr/bin/env python3
import json,os,time,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PRIV='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b'; P5C=os.path.join(PRIV,'pbn5c')
GROUPS={0:['sbj_1','sbj_5','sbj_9','sbj_13','sbj_17'],1:['sbj_2','sbj_6','sbj_10','sbj_14'],2:['sbj_3','sbj_7','sbj_11','sbj_15'],3:['sbj_4','sbj_8','sbj_12','sbj_16']}; SEEDS=[2027,2028,2029]; KS=[2,3,5,10]
STAT_KEYS=['candidate_utility_variance_mean','positive_action_frequency','oracle_gain_mean','reference_mean_ce']
POL_KEYS=['mse','spearman_defined_blocks','spearman_undefined_blocks','spearman_mean','pairwise_ranking_accuracy_defined_blocks','pairwise_ranking_accuracy_undefined_blocks','pairwise_ranking_accuracy','top_action_agreement','realized_ce_regret_vs_oracle_diagnostic']
ASSOC_KEYS=['n_pairs','pearson','spearman','sign_agreement_fraction','positive_both_fraction','positive_ce_negative_correct_fraction','negative_ce_positive_correct_fraction']
def avg_stat(vals):
 v=[x for x in vals if x is not None]; return {'mean':float(np.mean(v)) if v else None,'std':float(np.std(v)) if v else None,'n_defined':len(v),'n_total':len(vals)}
def main():
 # load private candidate per rotation/seed/K
 raw={p:{K:{} for K in KS} for p in [f'sbj_{i}' for i in range(1,18)]}
 for k in range(4):
  for s in SEEDS:
   d=json.load(open(os.path.join(P5C,'receipts',f'candidate_rotation{k}_seed{s}.json')))
   for K in KS:
    for p,st in d['budgets'][str(K)]['per_participant'].items():
     raw[p][K].setdefault(s,st)
 # per rotation/K seed-avg participant then mean
 rows=[]
 for k in range(4):
  for K in KS:
   pstats=[]
   for p in GROUPS[k]:
    ss=[raw[p][K][s] for s in SEEDS]
    st={key:float(np.mean([x[key] for x in ss])) for key in STAT_KEYS}
    for pol in ('B_ridge','C_mlp_utility'):
     st[pol]={key:float(np.mean([x[pol][key] for x in ss])) for key in POL_KEYS}
    st['ce_correctness_association']={key:float(np.mean([x['ce_correctness_association'][key] for x in ss])) for key in ASSOC_KEYS}
    pstats.append(st)
   row={'rotation':k,'K':K,'n_eval_participants':len(pstats)}
   for key in STAT_KEYS: row[key]=avg_stat([x[key] for x in pstats])
   for pol in ('B_ridge','C_mlp_utility'):
    row[pol]={key:avg_stat([x[pol][key] for x in pstats]) for key in POL_KEYS}
   row['ce_correctness_association']={key:avg_stat([x['ce_correctness_association'][key] for x in pstats]) for key in ASSOC_KEYS}
   rows.append(row)
 overall=[]
 for K in KS:
  pstats=[]
  for p in [f'sbj_{i}' for i in range(1,18)]:
   # find rotation containing p
   k=[kk for kk in range(4) if p in GROUPS[kk]][0]; ss=[raw[p][K][s] for s in SEEDS]
   st={key:float(np.mean([x[key] for x in ss])) for key in STAT_KEYS}
   for pol in ('B_ridge','C_mlp_utility'): st[pol]={key:float(np.mean([x[pol][key] for x in ss])) for key in POL_KEYS}
   st['ce_correctness_association']={key:float(np.mean([x['ce_correctness_association'][key] for x in ss])) for key in ASSOC_KEYS}; pstats.append(st)
  row={'K':K,'n_participants_total':17}
  for key in STAT_KEYS: row[key]=avg_stat([x[key] for x in pstats])
  for pol in ('B_ridge','C_mlp_utility'): row[pol]={key:avg_stat([x[pol][key] for x in pstats]) for key in POL_KEYS}
  row['ce_correctness_association']={key:avg_stat([x['ce_correctness_association'][key] for x in pstats]) for key in ASSOC_KEYS}; overall.append(row)
 cpu=json.load(open(os.path.join(HERE,'CMJ_PBN5C_CPU_RESULTS.json')))
 out={'schema':'cmj-pbn5c-results-v1','stage':'PB-N5C — Temporal redundancy diagnostics','generated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'public_privacy':'Aggregate participant-level diagnostics only; no participant identifiers/raw labels/features/logits in public results.','cpu_diagnostics':{k:v for k,v in cpu.items() if k not in ('schema','generated_utc','public_privacy')},'candidate_utility_diagnostics':{'rotation_K':rows,'overall_17_participants':overall},'status':'COMPLETE'}
 json.dump(out,open(os.path.join(HERE,'CMJ_PBN5C_RESULTS.json'),'w'),indent=2); open(os.path.join(HERE,'CMJ_PBN5C_RESULTS.json'),'a').write('\n')
 print('wrote N5C results',len(rows),len(overall))
if __name__=='__main__': main()

#!/usr/bin/env python3
import json,os,sys,time,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.abspath(os.path.join(HERE,'..','pbn5d')))
from pbn5_stats import bootstrap_indices,paired_stats
PRIV='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn5e'; GROUPS={0:['sbj_1','sbj_5','sbj_9','sbj_13','sbj_17'],1:['sbj_2','sbj_6','sbj_10','sbj_14'],2:['sbj_3','sbj_7','sbj_11','sbj_15'],3:['sbj_4','sbj_8','sbj_12','sbj_16']}; SEEDS=[2027,2028,2029]; KS=[5,10]
def main():
 raw={k:{K:{p:{} for p in GROUPS[k]} for K in KS} for k in range(4)}; files=[]; sens_docs={}
 for k in range(4):
  for s in SEEDS:
   fp=os.path.join(PRIV,'receipts',f'oracle_rotation{k}_seed{s}.json'); d=json.load(open(fp)); files.append(fp)
   for K in KS:
    for p in GROUPS[k]: raw[k][K][p][s]=d['budgets'][str(K)]['per_participant'][p]
    sens_docs.setdefault((k,K),[]).append(d['budgets'][str(K)]['sensitivity_10pct_all_pairs'])
 # seed averages per participant
 pseed={k:{K:{} for K in KS} for k in range(4)}
 for k in range(4):
  for K in KS:
   for p in GROUPS[k]:
    ss=[raw[k][K][p][s] for s in SEEDS]
    g={key:float(np.mean([x['oracle_ce_gains'][key] for x in ss if x['oracle_ce_gains'][key] is not None])) for key in ('restricted_mean','flexible_mean','incremental_flexible_minus_restricted_mean','flexible_selected_unequal_density_fraction','flexible_both_first_fraction','flexible_both_second_fraction')}
    for key in ('transition_res_restricted_mean','transition_res_flexible_mean','stable_res_restricted_mean','stable_res_flexible_mean','transition_unequal_fraction','stable_unequal_fraction'):
     vv=[x['oracle_ce_gains'][key] for x in ss if x['oracle_ce_gains'][key] is not None]; g[key]=float(np.mean(vv)) if vv else None
    for category in ('reference_history_metrics','closed_loop_diagnostic_metrics'):
     for fam in ('restricted','flexible'):
      g[f'{category}_{fam}']={m:float(np.mean([x[category][fam][m] for x in ss])) for m in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy')}
    pseed[k][K][p]=g
 # arm summaries rotation-specific and overall
 arms=[]
 for k in range(4):
  for K in KS:
   for arm in ('restricted_ce_gain','flexible_ce_gain','incremental_flexible_minus_restricted_ce_gain','closed_loop_restricted','closed_loop_flexible','reference_history_restricted','reference_history_flexible'):
    vals=[]
    for p in GROUPS[k]:
     g=pseed[k][K][p]
     m={'restricted_ce_gain':g['restricted_mean'],'flexible_ce_gain':g['flexible_mean'],'incremental_flexible_minus_restricted_ce_gain':g['incremental_flexible_minus_restricted_mean'],'closed_loop_restricted':g['closed_loop_diagnostic_metrics_restricted']['macro_f1_19'],'closed_loop_flexible':g['closed_loop_diagnostic_metrics_flexible']['macro_f1_19'],'reference_history_restricted':g['reference_history_metrics_restricted']['macro_f1_19'],'reference_history_flexible':g['reference_history_metrics_flexible']['macro_f1_19']}[arm]; vals.append(m)
    arms.append({'rotation':k,'K':K,'arm':arm,'n_participants':len(vals),'value_mean':float(np.mean(vals))})
 for K in KS:
  for arm in ('restricted_ce_gain','flexible_ce_gain','incremental_flexible_minus_restricted_ce_gain','closed_loop_restricted','closed_loop_flexible','reference_history_restricted','reference_history_flexible'):
   vals=[]
   for k in range(4):
    for p in GROUPS[k]:
     g=pseed[k][K][p]; vals.append({'restricted_ce_gain':g['restricted_mean'],'flexible_ce_gain':g['flexible_mean'],'incremental_flexible_minus_restricted_ce_gain':g['incremental_flexible_minus_restricted_mean'],'closed_loop_restricted':g['closed_loop_diagnostic_metrics_restricted']['macro_f1_19'],'closed_loop_flexible':g['closed_loop_diagnostic_metrics_flexible']['macro_f1_19'],'reference_history_restricted':g['reference_history_metrics_restricted']['macro_f1_19'],'reference_history_flexible':g['reference_history_metrics_flexible']['macro_f1_19']}[arm])
   arms.append({'rotation':'overall17','K':K,'arm':arm,'n_participants':17,'value_mean':float(np.mean(vals))})
 # selection/transition aggregates
 selection=[]
 for k in range(4):
  for K in KS:
   dd=[pseed[k][K][p] for p in GROUPS[k]]; row={'rotation':k,'K':K,'n_participants':len(dd),'flexible_selected_unequal_density_fraction':float(np.mean([x['flexible_selected_unequal_density_fraction'] for x in dd])),'flexible_both_first_fraction':float(np.mean([x['flexible_both_first_fraction'] for x in dd])),'flexible_both_second_fraction':float(np.mean([x['flexible_both_second_fraction'] for x in dd]))}
   for key in ('transition_res_restricted_mean','transition_res_flexible_mean','stable_res_restricted_mean','stable_res_flexible_mean','transition_unequal_fraction','stable_unequal_fraction'):
    vv=[x[key] for x in dd if x[key] is not None]; row[key]=float(np.mean(vv)) if vv else None
   selection.append(row)
 # paired comparisons flexible vs restricted
 comps=[]
 for K in KS:
  for k in range(4):
   pids=GROUPS[k]; idx=bootstrap_indices(len(pids))
   for metric,key in (('ce_gain_incremental','flexible_mean_restricted'),('closed_loop_macro_f1_19','cl'),('closed_loop_ce','clce')):
    if key=='flexible_mean_restricted':
     lv=[pseed[k][K][p]['flexible_mean'] for p in pids]; bv=[pseed[k][K][p]['restricted_mean'] for p in pids]
    elif key=='cl': lv=[pseed[k][K][p]['closed_loop_diagnostic_metrics_flexible']['macro_f1_19'] for p in pids]; bv=[pseed[k][K][p]['closed_loop_diagnostic_metrics_restricted']['macro_f1_19'] for p in pids]
    else: lv=[pseed[k][K][p]['closed_loop_diagnostic_metrics_flexible']['ce'] for p in pids]; bv=[pseed[k][K][p]['closed_loop_diagnostic_metrics_restricted']['ce'] for p in pids]
    st=paired_stats(lv,bv,idx); comps.append({'scope':'rotation','rotation':k,'K':K,'comparison':'flexible_minus_restricted','metric':metric,**st})
  idxo=bootstrap_indices(17); allp=[(k,p) for k in range(4) for p in GROUPS[k]]
  for metric,key in (('ce_gain_incremental','flex'),('closed_loop_macro_f1_19','cl'),('closed_loop_ce','clce')):
   if key=='flex': lv=[pseed[k][K][p]['flexible_mean'] for k,p in allp]; bv=[pseed[k][K][p]['restricted_mean'] for k,p in allp]
   elif key=='cl': lv=[pseed[k][K][p]['closed_loop_diagnostic_metrics_flexible']['macro_f1_19'] for k,p in allp]; bv=[pseed[k][K][p]['closed_loop_diagnostic_metrics_restricted']['macro_f1_19'] for k,p in allp]
   else: lv=[pseed[k][K][p]['closed_loop_diagnostic_metrics_flexible']['ce'] for k,p in allp]; bv=[pseed[k][K][p]['closed_loop_diagnostic_metrics_restricted']['ce'] for k,p in allp]
   st=paired_stats(lv,bv,idxo); comps.append({'scope':'overall17','rotation':'overall17','K':K,'comparison':'flexible_minus_restricted','metric':metric,**st})
 # sensitivity aggregates
 sens_rows=[]
 for K in KS:
  per_rot=[]; tot={'n_superblocks_total':0,'n_sampled':0,'n_universe_pairs':None,'full_gain_sum':0.0,'restricted_gain_sum':0.0,'flexible_gain_sum':0.0,'n_full_res':0,'n_full_flex':0,'n_full_uneq':0}
  for k in range(4):
   ds=sens_docs[(k,K)]; row={'rotation':k,'K':K,'n_seeds':len(ds),'n_superblocks_total':sum(x['n_superblocks_total'] for x in ds),'n_sampled':sum(x['n_sampled'] for x in ds),'n_universe_pairs':ds[0]['n_universe_pairs'],'full_oracle_gain_sum':sum(x['full_oracle_gain_sum'] for x in ds),'restricted_oracle_gain_sum_sampled':sum(x['restricted_oracle_gain_sum_sampled'] for x in ds),'flexible_oracle_gain_sum_sampled':sum(x['flexible_oracle_gain_sum_sampled'] for x in ds),'full_res_count':sum(x['full_oracle_pair_in_restricted_fraction']*x['n_sampled'] for x in ds),'full_flex_count':sum(x['full_oracle_pair_in_flexible_fraction']*x['n_sampled'] for x in ds),'full_uneq_count':sum(x['full_oracle_unequal_density_fraction']*x['n_sampled'] for x in ds)}
   row['restricted_gain_coverage_ratio_sampled']=row['restricted_oracle_gain_sum_sampled']/row['full_oracle_gain_sum'] if row['full_oracle_gain_sum']>0 else None; row['flexible_gain_coverage_ratio_sampled']=row['flexible_oracle_gain_sum_sampled']/row['full_oracle_gain_sum'] if row['full_oracle_gain_sum']>0 else None; row['full_oracle_pair_in_restricted_fraction']=row['full_res_count']/row['n_sampled']; row['full_oracle_pair_in_flexible_fraction']=row['full_flex_count']/row['n_sampled']; row['full_oracle_unequal_density_fraction']=row['full_uneq_count']/row['n_sampled']; per_rot.append(row)
   tot['n_superblocks_total']+=row['n_superblocks_total']; tot['n_sampled']+=row['n_sampled']; tot['n_universe_pairs']=row['n_universe_pairs']; tot['full_gain_sum']+=row['full_oracle_gain_sum']; tot['restricted_gain_sum']+=row['restricted_oracle_gain_sum_sampled']; tot['flexible_gain_sum']+=row['flexible_oracle_gain_sum_sampled']; tot['n_full_res']+=row['full_res_count']; tot['n_full_flex']+=row['full_flex_count']; tot['n_full_uneq']+=row['full_uneq_count']
  ov={'rotation':'overall','K':K,'n_superblocks_total':tot['n_superblocks_total'],'n_sampled':tot['n_sampled'],'sample_fraction_actual':tot['n_sampled']/tot['n_superblocks_total'],'n_universe_pairs':tot['n_universe_pairs'],'full_oracle_gain_sum':tot['full_gain_sum'],'restricted_oracle_gain_sum_sampled':tot['restricted_gain_sum'],'flexible_oracle_gain_sum_sampled':tot['flexible_gain_sum'],'restricted_gain_coverage_ratio_sampled':tot['restricted_gain_sum']/tot['full_gain_sum'] if tot['full_gain_sum']>0 else None,'flexible_gain_coverage_ratio_sampled':tot['flexible_gain_sum']/tot['full_gain_sum'] if tot['full_gain_sum']>0 else None,'full_oracle_pair_in_restricted_fraction':tot['n_full_res']/tot['n_sampled'],'full_oracle_pair_in_flexible_fraction':tot['n_full_flex']/tot['n_sampled'],'full_oracle_unequal_density_fraction':tot['n_full_uneq']/tot['n_sampled']}
  sens_rows+=per_rot+[ov]
 out={'schema':'cmj-pbn5e-results-v1','stage':'PB-N5E — Variable-density allocation opportunity','generated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'public_privacy':'Aggregate diagnostics and anonymous sorted paired deltas only; no participant IDs/private arrays in public results.','seeds':SEEDS,'budgets_K':KS,'arm_summary':arms,'selection_and_transition':selection,'paired_comparisons':comps,'sensitivity_10pct_all_pairs':sens_rows,'private_files_sha256':{os.path.basename(p):__import__('hashlib').sha256(open(p,'rb').read()).hexdigest() for p in files},'diagnostic_only':True,'status':'COMPLETE'}
 json.dump(out,open(os.path.join(HERE,'CMJ_PBN5E_RESULTS.json'),'w'),indent=2); open(os.path.join(HERE,'CMJ_PBN5E_RESULTS.json'),'a').write('\n'); print('N5E agg',len(arms),len(comps))
if __name__=='__main__': main()

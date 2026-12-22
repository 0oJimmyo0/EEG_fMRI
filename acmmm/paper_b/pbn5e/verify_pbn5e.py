#!/usr/bin/env python3
import hashlib,json,os,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PRIV='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn5e'; GROUPS={0:['sbj_1','sbj_5','sbj_9','sbj_13','sbj_17'],1:['sbj_2','sbj_6','sbj_10','sbj_14'],2:['sbj_3','sbj_7','sbj_11','sbj_15'],3:['sbj_4','sbj_8','sbj_12','sbj_16']}; SEEDS=[2027,2028,2029]; KS=[5,10]; ATOL=1e-8
def sha(p): h=hashlib.sha256(); h.update(open(p,'rb').read()); return h.hexdigest()
def idx(n): return np.random.Generator(np.random.PCG64(2041)).integers(0,n,size=(10000,n))
def pstat(lv,bv,ind):
 d=np.asarray(lv)-np.asarray(bv); draws=d[ind].mean(axis=1); ci=np.percentile(draws,[2.5,97.5],method='linear'); mean=float(d.mean()); sd=float(d.std(ddof=1)); return mean,float(ci[0]),float(ci[1]),int((d>0).sum()),int((d<0).sum()),int((d==0).sum()),mean/sd if sd>0 else 0.0,[float(x) for x in np.sort(d)]
def main():
 pub=json.load(open(os.path.join(HERE,'CMJ_PBN5E_RESULTS.json'))); raw={}
 for k in range(4):
  for s in SEEDS:
   d=json.load(open(os.path.join(PRIV,'receipts',f'oracle_rotation{k}_seed{s}.json')))
   for K in KS:
    for p in GROUPS[k]: raw[(k,K,p,s)]=d['budgets'][str(K)]['per_participant'][p]
 pseed={}
 for k in range(4):
  for K in KS:
   for p in GROUPS[k]:
    ss=[raw[(k,K,p,s)] for s in SEEDS]; g={key:float(np.mean([x['oracle_ce_gains'][key] for x in ss if x['oracle_ce_gains'][key] is not None])) for key in ('restricted_mean','flexible_mean','incremental_flexible_minus_restricted_mean','flexible_selected_unequal_density_fraction','flexible_both_first_fraction','flexible_both_second_fraction')}
    for cat in ('reference_history_metrics','closed_loop_diagnostic_metrics'):
     for fam in ('restricted','flexible'): g[f'{cat}_{fam}']={m:float(np.mean([x[cat][fam][m] for x in ss])) for m in ('macro_f1_19','foreground_macro_f1_18','ce','accuracy')}
    pseed[(k,K,p)]=g
 checks=[]; ok=True
 for row in pub['arm_summary']:
  K,arm=row['K'],row['arm']
  if row['rotation']=='overall17': vals=[]
  elif True:
   k=row['rotation']; vals=[]
   for p in GROUPS[k]:
    g=pseed[(k,K,p)]; vals.append({'restricted_ce_gain':g['restricted_mean'],'flexible_ce_gain':g['flexible_mean'],'incremental_flexible_minus_restricted_ce_gain':g['incremental_flexible_minus_restricted_mean'],'closed_loop_restricted':g['closed_loop_diagnostic_metrics_restricted']['macro_f1_19'],'closed_loop_flexible':g['closed_loop_diagnostic_metrics_flexible']['macro_f1_19'],'reference_history_restricted':g['reference_history_metrics_restricted']['macro_f1_19'],'reference_history_flexible':g['reference_history_metrics_flexible']['macro_f1_19']}[arm])
  if row['rotation']=='overall17':
   for kk in range(4):
    for p in GROUPS[kk]:
     g=pseed[(kk,K,p)]; vals.append({'restricted_ce_gain':g['restricted_mean'],'flexible_ce_gain':g['flexible_mean'],'incremental_flexible_minus_restricted_ce_gain':g['incremental_flexible_minus_restricted_mean'],'closed_loop_restricted':g['closed_loop_diagnostic_metrics_restricted']['macro_f1_19'],'closed_loop_flexible':g['closed_loop_diagnostic_metrics_flexible']['macro_f1_19'],'reference_history_restricted':g['reference_history_metrics_restricted']['macro_f1_19'],'reference_history_flexible':g['reference_history_metrics_flexible']['macro_f1_19']}[arm])
  if abs(float(np.mean(vals))-row['value_mean'])>ATOL: ok=False
 checks.append(('arm_summary',ok))
 comp_ok=True
 for c in pub['paired_comparisons']:
  K=c['K']
  if c['scope']=='rotation':
   k=c['rotation']; pids=GROUPS[k]; ind=idx(len(pids)); get=lambda p:pseed[(k,K,p)]
  else:
   ind=idx(17); pairs=[(kk,p) for kk in range(4) for p in GROUPS[kk]]; get=lambda p: [x for x in [pseed[(kk,pp)] for kk,pp in pairs if pp==p]][0]
  if c['metric']=='ce_gain_incremental':
   if c['scope']=='rotation': lv=[pseed[(k,K,p)]['flexible_mean'] for p in pids]; bv=[pseed[(k,K,p)]['restricted_mean'] for p in pids]
   else: lv=[pseed[(kk,K,p)]['flexible_mean'] for kk,p in pairs]; bv=[pseed[(kk,K,p)]['restricted_mean'] for kk,p in pairs]
  elif c['metric']=='closed_loop_macro_f1_19':
   if c['scope']=='rotation': lv=[pseed[(k,K,p)]['closed_loop_diagnostic_metrics_flexible']['macro_f1_19'] for p in pids]; bv=[pseed[(k,K,p)]['closed_loop_diagnostic_metrics_restricted']['macro_f1_19'] for p in pids]
   else: lv=[pseed[(kk,K,p)]['closed_loop_diagnostic_metrics_flexible']['macro_f1_19'] for kk,p in pairs]; bv=[pseed[(kk,K,p)]['closed_loop_diagnostic_metrics_restricted']['macro_f1_19'] for kk,p in pairs]
  else:
   if c['scope']=='rotation': lv=[pseed[(k,K,p)]['closed_loop_diagnostic_metrics_flexible']['ce'] for p in pids]; bv=[pseed[(k,K,p)]['closed_loop_diagnostic_metrics_restricted']['ce'] for p in pids]
   else: lv=[pseed[(kk,K,p)]['closed_loop_diagnostic_metrics_flexible']['ce'] for kk,p in pairs]; bv=[pseed[(kk,K,p)]['closed_loop_diagnostic_metrics_restricted']['ce'] for kk,p in pairs]
  mean,lo,hi,pos,neg,zero,dz,raws=pstat(lv,bv,ind)
  if abs(mean-c['mean_delta'])>ATOL or abs(lo-c['bootstrap_ci_low'])>ATOL or abs(hi-c['bootstrap_ci_high'])>ATOL or (pos,neg,zero)!=(c['positive_count'],c['negative_count'],c['zero_count']) or abs(dz-c['cohen_dz'])>ATOL or not np.allclose(raws,c['raw_participant_deltas_anonymous_sorted'],atol=ATOL,rtol=0): comp_ok=False
 checks.append(('paired_comparisons',comp_ok))
 # pair structures and sensitivity counts
 pairs_ok=True
 for k in range(4):
  for s in SEEDS:
   d=json.load(open(os.path.join(PRIV,'receipts',f'oracle_rotation{k}_seed{s}.json')))
   for K in KS:
    b=d['budgets'][str(K)]; pr=b['pairs']; pairs_ok=pairs_ok and len(pr['restricted'])==4 and len(pr['flexible'])==6 and pr['reference_pair']==[b['reference_offset'],b['reference_offset']+K] and pr['reference_pair_restricted_index']<4 and pr['reference_pair_all_index']<6
    for sens in [b['sensitivity_10pct_all_pairs']]:
     pairs_ok=pairs_ok and sens['n_universe_pairs']==(45 if K==5 else 190) and sens['n_sampled']==int(np.ceil(0.1*sens['n_superblocks_total']))
 checks.append(('pair_enumeration_and_sensitivity_spans',pairs_ok))
 allowed={'scope','rotation','K','comparison','metric','n_participants','mean_delta','bootstrap_ci_low','bootstrap_ci_high','positive_count','negative_count','zero_count','cohen_dz','raw_participant_deltas_anonymous_sorted'}
 priv_ok=('sbj_' not in json.dumps(pub,sort_keys=True)) and all(set(c.keys())<=allowed for c in pub['paired_comparisons']) and all(c['raw_participant_deltas_anonymous_sorted']==sorted(c['raw_participant_deltas_anonymous_sorted']) and len(c['raw_participant_deltas_anonymous_sorted'])==c['n_participants'] and all(isinstance(x,(int,float)) for x in c['raw_participant_deltas_anonymous_sorted']) for c in pub['paired_comparisons'])
 checks.append(('public_privacy',priv_ok))
 unit=json.load(open(os.path.join(HERE,'..','pbn5d','CMJ_PBN5DF_UNIT_TESTS_RECEIPT.json'))); checks.append(('unit_tests',unit['status']=='PASSED' and unit['tests_passed']==unit['tests_run']==3))
 failed=[n for n,v in checks if not v]; rec={'schema':'cmj-pbn5e-independent-replay-receipt-v1','stage':'PB-N5E — Variable-density allocation opportunity','status':'VERIFIED' if not failed else 'FAILED','no_production_imports':True,'checks':[{'name':n,'passed':bool(v)} for n,v in checks],'checks_passed':len(checks)-len(failed),'checks_total':len(checks),'failed_checks':failed,'artifact_hashes':{f:sha(os.path.join(HERE,f)) for f in ('CMJ_PBN5E_RESULTS.json',)}}
 json.dump(rec,open(os.path.join(HERE,'CMJ_PBN5E_INDEPENDENT_REPLAY_RECEIPT.json'),'w'),indent=2); print('VERIFY_N5E',rec['status'],rec['checks_passed'],'/',rec['checks_total'],failed)
 if failed: raise SystemExit(1)
if __name__=='__main__': main()

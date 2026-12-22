#!/usr/bin/env python3
import hashlib,json,os,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PRIV='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn5d'; GROUPS={0:['sbj_1','sbj_5','sbj_9','sbj_13','sbj_17'],1:['sbj_2','sbj_6','sbj_10','sbj_14'],2:['sbj_3','sbj_7','sbj_11','sbj_15'],3:['sbj_4','sbj_8','sbj_12','sbj_16']}; SEEDS=[2027,2028,2029]; KS=[5,10]; MODES=['all_retained','common_support']; ARMS=['H1_ridge','H1_mlp','H2_ridge','H2_mlp','H4_ridge','H4_mlp','optimized_periodic_offset','PB_N4_B_ridge','PB_N4_C_mlp']; METRICS=['macro_f1_19','foreground_macro_f1_18','ce','accuracy','visual_count']; ATOL=1e-8
def sha(p): h=hashlib.sha256(); h.update(open(p,'rb').read()); return h.hexdigest()
def idx(n): return np.random.Generator(np.random.PCG64(2041)).integers(0,n,size=(10000,n))
def pstat(lv,bv,ind):
 d=np.asarray(lv)-np.asarray(bv); draws=d[ind].mean(axis=1); ci=np.percentile(draws,[2.5,97.5],method='linear'); mean=float(d.mean()); sd=float(d.std(ddof=1)); return mean,float(ci[0]),float(ci[1]),int((d>0).sum()),int((d<0).sum()),int((d==0).sum()),mean/sd if sd>0 else 0.0,[float(x) for x in np.sort(d)]
def main():
 pub=json.load(open(os.path.join(HERE,'CMJ_PBN5D_RESULTS.json'))); raw={}
 for k in range(4):
  for s in SEEDS:
   d=json.load(open(os.path.join(PRIV,'receipts',f'pbn5d_rotation{k}_seed{s}.json')))
   for K in KS:
    for p in GROUPS[k]: raw.setdefault((k,K,p),{})[s]=d['budgets'][str(K)]['per_participant_metrics'][p]
 pseed={}
 for (k,K,p),sd in raw.items():
  pseed[(k,K,p)]={}
  for arm in ARMS:
   for mode in MODES:
    if arm.startswith('H'):
     pseed[(k,K,p)][(arm,mode)]={m:float(np.mean([sd[s][arm][mode][m] for s in SEEDS])) for m in METRICS}
    else:
     # controls same in all H; read H1
     pseed[(k,K,p)][(arm,mode)]={m:float(np.mean([sd[s][f'H1_ridge'][mode][m] for s in SEEDS])) if False else float(np.mean([sd[s][arm][mode][m] for s in SEEDS])) for m in METRICS}
 checks=[]; ok=True
 for row in pub['arm_summary']:
  K,mode,arm=row['K'],row['mode'],row['arm']
  if row['scope']=='rotation':
   vals=[pseed[(row['rotation'],K,p)][(arm,mode)] for p in GROUPS[row['rotation']]]
  else:
   vals=[pseed[(k,K,p)][(arm,mode)] for k in range(4) for p in GROUPS[k]]
  for m in METRICS:
   exp=float(np.mean([v[m] for v in vals]));
   if abs(exp-row[m])>ATOL: ok=False
 checks.append(('arm_summary',ok))
 comp_ok=True
 for c in pub['paired_comparisons']:
  K,mode=c['K'],c['mode']; lp,ld=c['learned'],c['baseline']
  if c['scope']=='rotation':
   k=c['rotation']; pids=GROUPS[k]; ind=idx(len(pids)); lv=[pseed[(k,K,p)][(lp,mode)]['macro_f1_19'] for p in pids]; bv=[pseed[(k,K,p)][(ld,mode)]['macro_f1_19'] for p in pids]
  else:
   ind=idx(17); lv=[pseed[(k,K,p)][(lp,mode)]['macro_f1_19'] for k in range(4) for p in GROUPS[k]]; bv=[pseed[(k,K,p)][(ld,mode)]['macro_f1_19'] for k in range(4) for p in GROUPS[k]]
  mean,lo,hi,pos,neg,zero,dz,raws=pstat(lv,bv,ind)
  if abs(mean-c['mean_delta'])>ATOL or abs(lo-c['bootstrap_ci_low'])>ATOL or abs(hi-c['bootstrap_ci_high'])>ATOL or (pos,neg,zero)!=(c['positive_count'],c['negative_count'],c['zero_count']) or abs(dz-c['cohen_dz'])>ATOL or not np.allclose(raws,c['raw_participant_deltas_anonymous_sorted'],atol=ATOL,rtol=0): comp_ok=False
 checks.append(('bootstrap_comparisons',comp_ok))
 checks.append(('h1_target_verification',pub['diagnostics']['H1_reference_target_verification']['passed'] and pub['diagnostics']['H1_reference_target_verification']['max_abs_error_all_runs']<=1e-5))
 checks.append(('public_privacy',not any('participant' in k or 'participant_id' in k for k in pub.keys())))
 unit=json.load(open(os.path.join(HERE,'CMJ_PBN5DF_UNIT_TESTS_RECEIPT.json'))); checks.append(('unit_tests',unit['status']=='PASSED' and unit['tests_passed']==unit['tests_run']==3))
 failed=[n for n,v in checks if not v]; rec={'schema':'cmj-pbn5d-independent-replay-receipt-v1','stage':'PB-N5D — Extended-horizon supervision','status':'VERIFIED' if not failed else 'FAILED','no_production_imports':True,'checks':[{'name':n,'passed':bool(v)} for n,v in checks],'checks_passed':len(checks)-len(failed),'checks_total':len(checks),'failed_checks':failed,'artifact_hashes':{f:sha(os.path.join(HERE,f)) for f in ('CMJ_PBN5D_RESULTS.json','CMJ_PBN5DF_UNIT_TESTS_RECEIPT.json')}}
 json.dump(rec,open(os.path.join(HERE,'CMJ_PBN5D_INDEPENDENT_REPLAY_RECEIPT.json'),'w'),indent=2); print('VERIFY_N5D',rec['status'],rec['checks_passed'],'/',rec['checks_total'],failed); 
 if failed: raise SystemExit(1)
if __name__=='__main__': main()

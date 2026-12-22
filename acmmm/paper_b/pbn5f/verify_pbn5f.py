#!/usr/bin/env python3
import hashlib,json,os,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); PRIV='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn5f'; GROUPS={0:['sbj_1','sbj_5','sbj_9','sbj_13','sbj_17'],1:['sbj_2','sbj_6','sbj_10','sbj_14'],2:['sbj_3','sbj_7','sbj_11','sbj_15'],3:['sbj_4','sbj_8','sbj_12','sbj_16']}; SEEDS=[2027,2028,2029]; KS=[5,10]; FAMS=['restricted','flexible']; METRICS=['macro_f1_19','foreground_macro_f1_18','ce','accuracy','visual_count']; ATOL=1e-8
def sha(p): h=hashlib.sha256(); h.update(open(p,'rb').read()); return h.hexdigest()
def idx(n): return np.random.Generator(np.random.PCG64(2041)).integers(0,n,size=(10000,n))
def pstat(lv,bv,ind):
 d=np.asarray(lv)-np.asarray(bv); draws=d[ind].mean(axis=1); ci=np.percentile(draws,[2.5,97.5],method='linear'); mean=float(d.mean()); sd=float(d.std(ddof=1)); return mean,float(ci[0]),float(ci[1]),int((d>0).sum()),int((d<0).sum()),int((d==0).sum()),mean/sd if sd>0 else 0.0,[float(x) for x in np.sort(d)]
def main():
 pub=json.load(open(os.path.join(HERE,'CMJ_PBN5F_RESULTS.json'))); raw={}; files=[]
 for k in range(4):
  for s in SEEDS:
   fp=os.path.join(PRIV,'receipts',f'policy_rotation{k}_seed{s}.json'); d=json.load(open(fp)); files.append((fp,d))
   for K in KS:
    for fam in FAMS:
     for p in GROUPS[k]: raw[(k,K,fam,p,s)]=d['budgets'][str(K)]['metrics'][fam][p]
 pseed={}
 for k in range(4):
  for K in KS:
   for fam in FAMS:
    for p in GROUPS[k]:
     arms=set().union(*[set(raw[(k,K,fam,p,s)].keys()) for s in SEEDS]); pseed[(k,K,fam,p)]={}
     for arm in arms:
      pseed[(k,K,fam,p)][arm]={}
      for mt in METRICS:
       vals=[]
       for s in SEEDS:
        mraw=raw[(k,K,fam,p,s)][arm]; v=mraw.get(mt,np.nan)
        if v is None or (isinstance(v,float) and np.isnan(v)):
         if mt=='visual_count' and 'n_rows' in mraw: v=float(mraw['n_rows'])/float(K)
         else: v=np.nan
        vals.append(float(v))
       pseed[(k,K,fam,p)][arm][mt]=float(np.nanmean(vals))
 checks=[]; ok=True
 for row in pub['arm_summary']:
  K,fam,arm=row['K'],row['family'],row['arm']
  if row['rotation']=='overall17': vals=[pseed[(k,K,fam,p)][arm] for k in range(4) for p in GROUPS[k]]
  else: vals=[pseed[(row['rotation'],K,fam,p)][arm] for p in GROUPS[row['rotation']]]
  for m in METRICS:
   if abs(float(np.nanmean([v[m] for v in vals]))-row[m])>ATOL: ok=False
 checks.append(('arm_summary',ok))
 comp_ok=True
 for c in pub['paired_comparisons']:
  K=c['K']; fa,aa,fb,ab=c['learned_family'],c['learned_arm'],c['baseline_family'],c['baseline_arm']
  if c['scope']=='rotation':
   k=c['rotation']; pids=GROUPS[k]; ind=idx(len(pids)); lv=[pseed[(k,K,fa,p)][aa]['macro_f1_19'] for p in pids]; bv=[pseed[(k,K,fb,p)][ab]['macro_f1_19'] for p in pids]
  else:
   ind=idx(17); lv=[pseed[(k,K,fa,p)][aa]['macro_f1_19'] for k in range(4) for p in GROUPS[k]]; bv=[pseed[(k,K,fb,p)][ab]['macro_f1_19'] for k in range(4) for p in GROUPS[k]]
  mean,lo,hi,pos,neg,zero,dz,raws=pstat(lv,bv,ind)
  if abs(mean-c['mean_delta'])>ATOL or abs(lo-c['bootstrap_ci_low'])>ATOL or abs(hi-c['bootstrap_ci_high'])>ATOL or (pos,neg,zero)!=(c['positive_count'],c['negative_count'],c['zero_count']) or abs(dz-c['cohen_dz'])>ATOL or not np.allclose(raws,c['raw_participant_deltas_anonymous_sorted'],atol=ATOL,rtol=0): comp_ok=False
 checks.append(('paired_comparisons',comp_ok))
 # policy files/hashes and family structures
 pol_ok=True
 for fp,d in files:
  for K in KS:
   b=d['budgets'][str(K)]
   pol_ok=pol_ok and len(b['families']['restricted']['pairs'])==4 and len(b['families']['flexible']['pairs'])==6 and b['families']['restricted']['ref_idx']<4 and b['families']['flexible']['ref_idx']<6
   for fam in FAMS:
    for name,h in b['policy_hashes'][fam].items():
     path=os.path.join(PRIV,'policies',f"rotation{d['rotation']}",f"seed{d['seed']}",f'K{K}',fam,f'{name}.pt'); pol_ok=pol_ok and os.path.isfile(path) and sha(path)==h
 checks.append(('policy_hashes_and_family_pairs',pol_ok))
 allowed={'scope','rotation','K','comparison_type','learned_family','learned_arm','baseline_family','baseline_arm','metric','n_participants','mean_delta','bootstrap_ci_low','bootstrap_ci_high','positive_count','negative_count','zero_count','cohen_dz','raw_participant_deltas_anonymous_sorted'}
 priv_ok=('sbj_' not in json.dumps(pub,sort_keys=True)) and all(set(c.keys())<=allowed for c in pub['paired_comparisons']) and all(c['raw_participant_deltas_anonymous_sorted']==sorted(c['raw_participant_deltas_anonymous_sorted']) and len(c['raw_participant_deltas_anonymous_sorted'])==c['n_participants'] and all(isinstance(x,(int,float)) for x in c['raw_participant_deltas_anonymous_sorted']) for c in pub['paired_comparisons'])
 checks.append(('public_privacy',priv_ok))
 unit=json.load(open(os.path.join(HERE,'..','pbn5d','CMJ_PBN5DF_UNIT_TESTS_RECEIPT.json'))); checks.append(('unit_tests',unit['status']=='PASSED' and unit['tests_passed']==unit['tests_run']==3))
 failed=[n for n,v in checks if not v]; rec={'schema':'cmj-pbn5f-independent-replay-receipt-v1','stage':'PB-N5F — Deployable variable-density policies','status':'VERIFIED' if not failed else 'FAILED','no_production_imports':True,'checks':[{'name':n,'passed':bool(v)} for n,v in checks],'checks_passed':len(checks)-len(failed),'checks_total':len(checks),'failed_checks':failed,'artifact_hashes':{f:sha(os.path.join(HERE,f)) for f in ('CMJ_PBN5F_RESULTS.json','CMJ_PBN5F_RESULTS_TABLE.csv','CMJ_PBN5DF_UNIT_TESTS_RECEIPT.json') if os.path.exists(os.path.join(HERE,f))}}
 json.dump(rec,open(os.path.join(HERE,'CMJ_PBN5F_INDEPENDENT_REPLAY_RECEIPT.json'),'w'),indent=2); print('VERIFY_N5F',rec['status'],rec['checks_passed'],'/',rec['checks_total'],failed); 
 if failed: raise SystemExit(1)
if __name__=='__main__': main()

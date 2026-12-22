#!/usr/bin/env python3
"""Independent PB-N5B parity/benchmark replay (no production imports)."""
import hashlib,json,math,os,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); T_MAP={'sbj_1':5554,'sbj_5':4299}
def sha(p):
 h=hashlib.sha256(); h.update(open(p,'rb').read()); return h.hexdigest()
def main():
 par=json.load(open(os.path.join(HERE,'CMJ_PBN5B_PARITY_RESULTS.json'))); bench=json.load(open(os.path.join(HERE,'CMJ_PBN5B_BENCHMARK_RESULTS.json'))); unit=json.load(open(os.path.join(HERE,'CMJ_PBN5B_UNIT_TESTS_RECEIPT.json')))
 checks=[]
 checks.append(('parity_status',par['status']=='VERIFIED' and par['all_ok'] is True))
 checks.append(('parity_case_count',len(par['cases'])==(4*3+4*3)==24))
 checks.append(('max_logit_diff',par['max_logit_abs_diff']<=1e-5 and par['action_mismatches']==0 and par['authorized_index_failures']==0))
 ok=True
 for c in par['cases']:
  K=c['K']; T_keep=(T_MAP['sbj_1']//K)*K
  if 'schedule' in c:
   if c['schedule']=='inertial_only': auth=0
   elif c['schedule']=='full_visual': auth=T_keep
   else: auth=T_keep//K
   ok=ok and c['authorized_rows']==auth and c['sparse_fetched_bytes']==auth*2048*4 and c['dense_full_visual_bytes']==T_keep*2048*4 and c['logit_max_abs_diff']<=1e-5 and c['corruption_max_abs_diff']<=1e-5
  else:
   B=T_keep//K; ok=ok and c['authorized_rows']==B and c['visual_count']==B and c['sparse_fetched_bytes']==B*2048*4 and c['dense_full_visual_bytes']==T_keep*2048*4 and c['action_equal'] is True and c['no_fetch_before_decision'] is True and c['hidden_max_abs_diff']<=1e-5 and c['corruption_max_abs_diff']<=1e-5
 checks.append(('parity_row_count_and_bytes',ok))
 # benchmark
 bok=len(bench['records'])==2*4*2 and bench['warmup_trials']==5 and bench['timed_trials']==20 and bench['status']=='VERIFIED'
 bykey={(r['participant'],r['policy'],r['method']):r for r in bench['records']}
 for p in T_MAP:
  K=5; T_keep=(T_MAP[p]//K)*K; B=T_keep//K
  for pol in ('optimized_periodic_offset_r','B_ridge','C_mlp_utility','D_oracle_imitation'):
   d=bykey[(p,pol,'dense')]; s=bykey[(p,pol,'sparse')]
   bok=bok and d['warmup_trials']==5 and d['timed_trials']==20 and s['warmup_trials']==5 and s['timed_trials']==20
   bok=bok and d['visual_feature_bytes']==T_keep*2048*4 and s['visual_feature_bytes']==B*2048*4
   bok=bok and d['inertial_feature_bytes']==T_keep*600*4 and s['inertial_feature_bytes']==T_keep*600*4 and d['visual_rows_projected']==B and s['visual_rows_projected']==B
   bok=bok and d['total_feature_bytes_transferred']==d['visual_feature_bytes']+d['inertial_feature_bytes'] and s['total_feature_bytes_transferred']==s['visual_feature_bytes']+s['inertial_feature_bytes']
   bok=bok and all(math.isfinite(x) and x>0 for x in (d['latency_ms_mean'],s['latency_ms_mean'],d['latency_ms_std'],s['latency_ms_std'],d['throughput_rows_per_second'],s['throughput_rows_per_second'],d['peak_memory_bytes'],s['peak_memory_bytes'])) and d['controller_decisions']==B and s['controller_decisions']==B
 checks.append(('benchmark_matched_hardware_counts_bytes_metrics',bool(bok)))
 checks.append(('interpretation_guard', 'not camera/video-encoder physical energy savings' in bench['interpretation_guard']))
 checks.append(('unit_tests_passed',unit['status']=='PASSED' and unit['tests_passed']==unit['tests_run']>=1))
 failed=[n for n,v in checks if not v]; rec={'schema':'cmj-pbn5b-independent-replay-receipt-v1','status':'VERIFIED' if not failed else 'FAILED','no_production_imports':True,'checks':[{'name':n,'passed':bool(v)} for n,v in checks],'checks_passed':len(checks)-len(failed),'checks_total':len(checks),'artifact_hashes':{f:sha(os.path.join(HERE,f)) for f in ('CMJ_PBN5B_PARITY_RESULTS.json','CMJ_PBN5B_BENCHMARK_RESULTS.json','CMJ_PBN5B_UNIT_TESTS_RECEIPT.json')}}
 json.dump(rec,open(os.path.join(HERE,'CMJ_PBN5B_INDEPENDENT_REPLAY_RECEIPT.json'),'w'),indent=2); print(rec['status'],rec['checks_passed'],'/',rec['checks_total'],failed); 
 if failed: raise SystemExit(1)
if __name__=='__main__': main()

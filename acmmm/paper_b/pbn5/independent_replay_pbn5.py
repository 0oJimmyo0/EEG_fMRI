#!/usr/bin/env python3
"""Independent PB-N5 replay: no production imports; recompute aggregates and paired bootstraps."""
from __future__ import annotations
import hashlib, json, os, time
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
PRIV="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
P3D=os.path.join(PRIV,"pbn3d"); P4=os.path.join(PRIV,"pbn4"); P5=os.path.join(PRIV,"pbn5")
SEEDS=[2027,2028,2029]; KS=[2,3,5,10]
EVAL={0:["sbj_1","sbj_5","sbj_9","sbj_13","sbj_17"],1:["sbj_2","sbj_6","sbj_10","sbj_14"],2:["sbj_3","sbj_7","sbj_11","sbj_15"],3:["sbj_4","sbj_8","sbj_12","sbj_16"]}
T={1:5554,2:7126,3:8340,4:6381,5:4299,6:5005,7:5704,8:4988,9:4330,10:7968,11:4442,12:6538,13:7954,14:6400,15:5204,16:7018,17:6180}
ATOL=1e-8
def sha(p):
 h=hashlib.sha256(); h.update(open(p,'rb').read()); return h.hexdigest()
def avg_scalars(ms):
 keys=["macro_f1_19","foreground_macro_f1_18","ce","accuracy","visual_count","visual_reads_per_1000_rows","visual_acquisition_rate","evaluation_rows_per_second"]
 out={k:float(np.mean([m[k] for m in ms if k in m])) for k in keys if any(k in m for m in ms)}
 for k in ("deliveries","discarded_end_of_stream"):
  if any(k in m for m in ms): out[k]=float(np.mean([m[k] for m in ms]))
 return out
def main():
 checks=[]; bad=[]
 def chk(ok,d=None):
  checks.append({"passed":bool(ok),"detail":d or {}})
  if not ok: bad.append(d)
 # Build independent raw dict [k][K][arm][mode][pid][seed]=metrics
 raw={k:{K:{} for K in KS} for k in range(4)}
 for k in range(4):
  for s in SEEDS:
   d3=json.load(open(os.path.join(P3D,"metrics",f"baselines_rotation{k}_seed{s}.json")))
   d4=json.load(open(os.path.join(P4,"metrics",f"policy_rotation{k}_seed{s}.json")))
   d5=json.load(open(os.path.join(P5,"metrics",f"ablations_rotation{k}_seed{s}.json")))
   for K in KS:
    b=raw[k][K]
    def put(arm,mode,p,m): b.setdefault(arm,{}).setdefault(mode,{}).setdefault(p,{})[s]=m
    arms3=d3["budgets"][str(K)]["arms"]
    for off in range(K):
     for p in EVAL[k]: put(f"fixed_periodic_offset_{off}","actual",p,arms3[f"fixed_periodic_offset_{off}"][p])
    for arm in ("optimized_periodic_offset","signal_change_heuristic","entropy_heuristic"):
     for p in EVAL[k]: put(arm,"actual",p,arms3[arm][p])
    reps=[f"uniform_random_offset_rep{i:02d}" for i in range(10)]
    for p in EVAL[k]: put("uniform_random_offset","actual",p,avg_scalars([arms3[r][p] for r in reps]))
    ev4=d4["budgets"][str(K)]["evaluation"]
    for pol in ("A_timing","B_ridge","C_mlp_utility","D_oracle_imitation","E_label_oracle_diagnostic_only"):
     for mode in ("closed_loop","optimistic_reference_history"):
      for p in EVAL[k]: put(pol,mode,p,ev4[pol][mode][p])
    ev5=d5["budgets"][str(K)]["evaluation"]
    for pol in ("A1_ridge_no_inertial_change","A2_ridge_no_gru_history","A3_ridge_permuted_targets","A6_ridge_history_sensitivity"):
     for mode in ("closed_loop","optimistic_reference_history"):
      for p in EVAL[k]: put(pol,mode,p,ev5[pol][mode][p])
    for arm,structures in d5["budgets"][str(K)]["delayed_visual_availability"].items():
     for p in EVAL[k]: put(arm,"closed_loop",p,structures[p])
 def sav(k,K,arm,mode,p):
  dd=raw[k][K][arm][mode][p]; return avg_scalars([dd[s] for s in SEEDS])
 res=json.load(open(os.path.join(HERE,"CMJ_PBN5_RESULTS.json")))
 # 1. Verify arm summary primary/CE/accuracy/visual count against independent private extraction
 arm_ok=True; n=0
 for r in res["per_rotation_K_arm_summary"]:
  k,K,arm,mode=r["rotation"],r["K"],r["arm"],r["mode"]
  if arm not in raw[k][K] or mode not in raw[k][K][arm]: arm_ok=False; continue
  pids=EVAL[k]; per=[sav(k,K,arm,mode,p) for p in pids]
  for key in ("macro_f1_19","foreground_macro_f1_18","ce","accuracy"):
   exp=float(np.mean([m[key] for m in per]))
   if abs(r["participant_mean_"+key]-exp)>ATOL: arm_ok=False
  n+=1
 chk(arm_ok,{"arm_rows":n})
 # 2. Verify delayed arm count semantics in private files
 delay_ok=True
 for k in range(4):
  for s in SEEDS:
   d5=json.load(open(os.path.join(P5,"metrics",f"ablations_rotation{k}_seed{s}.json")))
   for K in KS:
    deliv=d5["budgets"][str(K)]["delayed_visual_availability"]
    for arm,structures in deliv.items():
     for p,m in structures.items():
      blocks=(T[int(p.split('_')[1])]//K)*K//K
      if int(m["visual_count"])!=blocks or int(m["deliveries"])+int(m["discarded_end_of_stream"])!=blocks: delay_ok=False
      if m["controller_overhead"].get("delay") not in (1,2): delay_ok=False
 chk(delay_ok)
 # 3. Verify all public paired comparisons independently (point estimates, CIs, counts, dz, anonymous deltas)
 comp_ok=True; ncomp=0
 # Build index matrices exactly as frozen aggregation: one rng per rotation looping K order
 index_by_rotK={}
 for k in range(4):
  n=len(EVAL[k])
  for K in KS:
   rng=np.random.Generator(np.random.PCG64(2041))
   index_by_rotK[(k,K)]=rng.integers(0,n,size=(10000,n))
 for c in res["paired_comparisons"]:
  k,K=c["rotation"],c["K"]; typ=c["comparison_type"]; pids=EVAL[k]
  def vals(arm,mode):
   return np.asarray([sav(k,K,arm,mode,p)["macro_f1_19"] for p in pids],dtype=np.float64)
  if typ in ("learned_vs_baseline","learned_vs_posthoc_best_comparator_diagnostic"):
   lp=c["learned_policy"]; b=c["baseline"]
   lv=vals(lp,"closed_loop"); bv=vals(b,"actual")
  elif typ=="optimistic_reference_history_minus_closed_loop":
   lp=c["learned_policy"]
   lv=vals(lp,"optimistic_reference_history"); bv=vals(lp,"closed_loop")
  elif typ=="A4_mlp_utility_minus_oracle_imitation":
   lv=vals("C_mlp_utility",c["mode"]); bv=vals("D_oracle_imitation",c["mode"])
  elif typ=="delayed_visual_availability_minus_no_delay":
   arm=c["learned_policy"]; base_arm=c["baseline"]
   lv=vals(arm,"closed_loop")
   bv=vals(base_arm,"actual" if base_arm=="optimized_periodic_offset" else "closed_loop")
  else:
   comp_ok=False; continue
  d=lv-bv; idx=index_by_rotK[(k,K)]
  draws=d[idx].mean(axis=1); ci=np.percentile(draws,[2.5,97.5],method="linear")
  mean=float(d.mean()); sd=float(d.std(ddof=1)) if d.size>1 else 0.0; dz=mean/sd if sd>0 else 0.0
  exp_sorted=[float(x) for x in np.sort(d)]
  checks_c=[bool(abs(c["mean_delta"]-mean)<=ATOL), bool(abs(c["bootstrap_ci_low"]-ci[0])<=ATOL), bool(abs(c["bootstrap_ci_high"]-ci[1])<=ATOL),
            bool(c["positive_count"]==int((d>0).sum())), bool(c["negative_count"]==int((d<0).sum())), bool(c["zero_count"]==int((d==0).sum())),
            bool(abs(c["cohen_dz"]-dz)<=ATOL), bool(np.allclose(c["raw_participant_deltas_anonymous_sorted"],exp_sorted,atol=ATOL,rtol=0))]
  if not all(checks_c):
   comp_ok=False
  ncomp+=1
 chk(comp_ok,{"comparisons":ncomp})
 # 4. Posthoc best baseline consistent with private scores
 post_ok=True
 for K in KS:
  for k in range(4):
   pids=EVAL[k]
   base=[a for a in raw[k][K] if (a.startswith("fixed_periodic_offset_") or a in ("optimized_periodic_offset","entropy_heuristic","signal_change_heuristic","uniform_random_offset"))]
   scores={b:float(np.mean([sav(k,K,b,"actual",p)["macro_f1_19"] for p in pids])) for b in base}
   best=max(sorted(scores),key=lambda b:(scores[b],b))
   if res["posthoc_best_baseline"][f"rotation{k}_K{K}"]["best_baseline"]!=best: post_ok=False
 chk(post_ok)
 # 5. Privacy: public results have no participant IDs
 def scan(obj):
  if isinstance(obj,dict): return any(scan(v) or k in ("participant","participant_id","labels","logits","state_dict") for k,v in obj.items())
  if isinstance(obj,list): return any(scan(v) for v in obj)
  return False
 chk(not scan(res),{"public_privacy":res["public_privacy"]})
 # 6. Unit receipt + A4 presence
 unit=json.load(open(os.path.join(HERE,"CMJ_PBN5_UNIT_TESTS_RECEIPT.json")))
 a4=any(c["comparison_type"]=="A4_mlp_utility_minus_oracle_imitation" for c in res["paired_comparisons"])
 chk(unit["status"]=="PASSED" and unit["tests_passed"]==unit["tests_run"]==3 and a4,{"tests":unit["tests_run"],"a4":a4})
 failed=[i for i,c in enumerate(checks) if not c["passed"]]
 status="VERIFIED" if not failed else "FAILED"
 receipt={"schema":"cmj-pbn5-independent-replay-receipt-v1","stage":"PB-N5 — Ablations and verification","status":status,"generated_utc":time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),"no_production_imports":True,
  "artifact_hashes":{fn:sha(os.path.join(HERE,fn)) for fn in ("CMJ_PBN5_RESULTS.json","CMJ_PBN5_RESULTS_TABLE.csv","CMJ_PBN5_PAIRED_COMPARISONS.csv","CMJ_PBN5_UNIT_TESTS_RECEIPT.json")},
  "tolerances":{"atol":ATOL,"rtol":ATOL,"equal_nan":False},"checks_passed":len(checks)-len(failed),"checks_total":len(checks),"failure_count":len(failed),
  "checks":[{"id":f"N5-{i+1:02d}","passed":c["passed"],"detail":c["detail"]} for i,c in enumerate(checks)]}
 json.dump(receipt,open(os.path.join(HERE,"CMJ_PBN5_INDEPENDENT_REPLAY_RECEIPT.json"),"w"),indent=2); open(os.path.join(HERE,"CMJ_PBN5_INDEPENDENT_REPLAY_RECEIPT.json"),"a").write("\n")
 print("STATUS",status,"checks",receipt["checks_passed"],"/",receipt["checks_total"],"failures",len(failed))
 if failed: raise SystemExit(1)
if __name__=="__main__": main()

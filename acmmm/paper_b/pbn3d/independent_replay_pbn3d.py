#!/usr/bin/env python3
"""Independent PB-N3D replay: no production imports; recompute schedules/offsets/confusion metrics."""
from __future__ import annotations
import hashlib, json, os, time
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
PRIV="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
P3C=os.path.join(PRIV,"pbn3c"); P3D=os.path.join(PRIV,"pbn3d")
SEEDS=[2027,2028,2029]; KS=[2,3,5,10]
EVAL={0:["sbj_1","sbj_5","sbj_9","sbj_13","sbj_17"],1:["sbj_2","sbj_6","sbj_10","sbj_14"],2:["sbj_3","sbj_7","sbj_11","sbj_15"],3:["sbj_4","sbj_8","sbj_12","sbj_16"]}
T={1:5554,2:7126,3:8340,4:6381,5:4299,6:5005,7:5704,8:4988,9:4330,10:7968,11:4442,12:6538,13:7954,14:6400,15:5204,16:7018,17:6180}
ATOL=1e-10
def sha(p):
 h=hashlib.sha256(); h.update(open(p,'rb').read()); return h.hexdigest()
def metrics_from_cm(cm):
 cm=np.asarray(cm,dtype=np.int64); acc=float(np.trace(cm))/float(cm.sum())
 rec=[]
 for c in range(19):
  den=cm[c].sum(); rec.append(float(cm[c,c])/den if den>0 else 0.0)
 def mf(ids):
  f=[]
  for c in ids:
   tp=cm[c,c]; fp=cm[:,c].sum()-tp; fn=cm[c,:].sum()-tp; den=2*tp+fp+fn
   f.append(2.0*tp/den if den>0 else 0.0)
  return float(np.mean(f))
 return acc,mf(range(19)),mf(range(1,19)),rec
def main():
 checks=[]; bad=[]
 def chk(ok,detail=None):
  checks.append({"passed":bool(ok),"detail":detail or {}})
  if not ok: bad.append(detail)
 # 1. reference params consistency: offset argmin, random offsets PCG64, thresholds finite; public/private hash
 ref_priv=json.load(open(os.path.join(P3D,"reference_policy_params.json")))
 pub_ref=json.load(open(os.path.join(HERE,"CMJ_PBN3D_REFERENCE_POLICY_PARAMS.json")))
 ref_ok = pub_ref["reference_policy_params_private_sha256"]==sha(os.path.join(P3D,"reference_policy_params.json"))
 for k in range(4):
  for s in SEEDS:
   for K in KS:
    key=f"rotation{k}_seed{s}_K{K}"; e=ref_priv["entries"][key]
    ce={int(o):float(v) for o,v in e["fixed_offset_policyfit_ce"].items()}
    best=min(range(K),key=lambda o:(ce[o],o))
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2042,k,s,K])))
    ro=[int(x) for x in rng.integers(0,K,size=10)]
    if e["reference_offset"]!=best or e["uniform_random_offsets_10_replicates"]!=ro: ref_ok=False
    if not (np.isfinite(e["signal_threshold_policyfit_q75"]) and np.isfinite(e["entropy_threshold_policyfit_q75"])): ref_ok=False
    # signal threshold recompute from standardized cache policy-fit inertial
    ids=e["policy_fit_group"]; diffs=[]
    for p in ids:
     x=np.load(os.path.join(P3C,"standardized",f"rotation{k}",f"{p}_inertial.npy"),allow_pickle=False).astype(np.float64)
     dn=np.zeros(x.shape[0]); dn[1:]=np.linalg.norm(x[1:]-x[:-1],axis=1); diffs.append(dn)
    thr=float(np.percentile(np.concatenate(diffs),75,method="linear"))
    if abs(thr-e["signal_threshold_policyfit_q75"])>1e-8*max(1,abs(thr)): ref_ok=False
 chk(ref_ok,{"entries":len(ref_priv["entries"])})
 # 2. per-participant metrics recomputed from confusion matrices; counts/overhead sanity
 met_ok=True; count_ok=True; ncm=0
 for k in range(4):
  for s in SEEDS:
   d=json.load(open(os.path.join(P3D,"metrics",f"baselines_rotation{k}_seed{s}.json")))
   for K in KS:
    arms=d["budgets"][str(K)]["arms"]
    for arm,pdict in arms.items():
     for p,m in pdict.items():
      acc,m19,mfg,rec=metrics_from_cm(m["confusion_matrix_19"]); Tp=T[int(p.split("_")[1])]; keep=(Tp//K)*K; blocks=keep//K
      if abs(acc-m["accuracy"])>ATOL or abs(m19-m["macro_f1_19"])>ATOL or abs(mfg-m["foreground_macro_f1_18"])>ATOL or not np.allclose(rec,m["per_class_recall_19"],atol=ATOL,rtol=ATOL): met_ok=False
      if int(m["visual_count"])!=blocks or abs(m["visual_reads_per_1000_rows"]-1000.0*blocks/keep)>1e-8: count_ok=False
      oh=m["controller_overhead"]
      if oh.get("decision_steps")!=blocks and arm.startswith(("fixed_periodic","optimized_periodic","uniform_random","signal_change","entropy")): count_ok=False
      if "rows_scanned" in oh and not (blocks <= oh["rows_scanned"] <= blocks*K): count_ok=False
      if "entropy_probes" in oh and not (0 <= oh["entropy_probes"] <= blocks*(K-1)): count_ok=False
      ncm+=1
 chk(met_ok,{"confusion_matrices_recomputed":ncm}); chk(count_ok,{"infos":ncm})
 # 3. public results match private aggregate per seed/arm and uniform random average; no IDs public
 res=json.load(open(os.path.join(HERE,"CMJ_PBN3D_RESULTS.json")))
 pub_ok=True; nrows=0
 for r in res["per_seed_arm_rows"]:
  k,s,K,arm=r["rotation"],r["seed"],r["K"],r["arm"]
  d=json.load(open(os.path.join(P3D,"metrics",f"baselines_rotation{k}_seed{s}.json")))["budgets"][str(K)]["arms"]
  if arm=="uniform_random_offset":
   reps=[f"uniform_random_offset_rep{i:02d}" for i in range(10)]
   for key,mkey in (("participant_mean_macro_f1_19","macro_f1_19"),("participant_mean_ce","ce"),("participant_mean_accuracy","accuracy")):
    exp=float(np.mean([np.mean([d[rep][p][mkey] for p in EVAL[k]]) for rep in reps]))
    if abs(r[key]-exp)>1e-8: pub_ok=False
  else:
   if arm not in d: pub_ok=False; continue
   for key,mkey in (("participant_mean_macro_f1_19","macro_f1_19"),("participant_mean_ce","ce"),("participant_mean_accuracy","accuracy")):
    exp=float(np.mean([d[arm][p][mkey] for p in EVAL[k]]))
    if abs(r[key]-exp)>1e-8: pub_ok=False
  nrows+=1
 for r in res["per_seed_arm_rows"]:
  if any(x in r for x in ("participant","participant_id","labels","logits","state_dict")): pub_ok=False
 chk(pub_ok,{"rows":nrows})
 # 4. reference offsets/thresholds public matches private
 chk(pub_ref["entries"]==ref_priv["entries"],{"n":len(pub_ref["entries"])})
 # 5. unit receipt and status
 unit=json.load(open(os.path.join(HERE,"CMJ_PBN3D_UNIT_TESTS_RECEIPT.json")))
 chk(unit["status"]=="PASSED" and unit["tests_passed"]==unit["tests_run"]==5,{"tests":unit["tests_run"]})
 # 6. PB-N4 dependency frozen params present
 chk(os.path.isfile(os.path.join(P3D,"reference_policy_params.json")),{"file":"reference_policy_params.json"})
 failed=[i for i,c in enumerate(checks) if not c["passed"]]
 status="VERIFIED" if not failed else "FAILED"
 receipt={"schema":"cmj-pbn3d-independent-replay-receipt-v1","stage":"PB-N3D — Matched-budget baselines","status":status,"generated_utc":time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),"no_production_imports":True,
  "artifact_hashes":{fn:sha(os.path.join(HERE,fn)) for fn in ("CMJ_PBN3D_RESULTS.json","CMJ_PBN3D_RESULTS_TABLE.csv","CMJ_PBN3D_REFERENCE_POLICY_PARAMS.json","CMJ_PBN3D_UNIT_TESTS_RECEIPT.json")},
  "tolerances":{"atol":ATOL,"rtol":ATOL,"equal_nan":False},"checks_passed":len(checks)-len(failed),"checks_total":len(checks),"failure_count":len(failed),
  "checks":[{"id":f"N3D-{i+1:02d}","passed":c["passed"],"detail":c["detail"]} for i,c in enumerate(checks)]}
 json.dump(receipt,open(os.path.join(HERE,"CMJ_PBN3D_INDEPENDENT_REPLAY_RECEIPT.json"),"w"),indent=2); open(os.path.join(HERE,"CMJ_PBN3D_INDEPENDENT_REPLAY_RECEIPT.json"),"a").write("\n")
 print("STATUS",status,"checks",receipt["checks_passed"],"/",receipt["checks_total"],"failures",len(failed))
 if failed: raise SystemExit(1)
if __name__=="__main__": main()

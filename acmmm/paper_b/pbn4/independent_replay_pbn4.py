#!/usr/bin/env python3
"""Independent PB-N4 replay: no production imports; metrics/hash/aggregation/isolation checks."""
from __future__ import annotations
import hashlib, json, os, time
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
PRIV="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
P4=os.path.join(PRIV,"pbn4")
SEEDS=[2027,2028,2029]; KS=[2,3,5,10]
POLS=["A_timing","B_ridge","C_mlp_utility","D_oracle_imitation","E_label_oracle_diagnostic_only"]
MODES=["closed_loop","optimistic_reference_history"]
EVAL={0:["sbj_1","sbj_5","sbj_9","sbj_13","sbj_17"],1:["sbj_2","sbj_6","sbj_10","sbj_14"],2:["sbj_3","sbj_7","sbj_11","sbj_15"],3:["sbj_4","sbj_8","sbj_12","sbj_16"]}
PFIT={0:["sbj_2","sbj_6","sbj_10","sbj_14"],1:["sbj_3","sbj_7","sbj_11","sbj_15"],2:["sbj_4","sbj_8","sbj_12","sbj_16"],3:["sbj_1","sbj_5","sbj_9","sbj_13","sbj_17"]}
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
 def chk(ok,d=None):
  checks.append({"passed":bool(ok),"detail":d or {}})
  if not ok: bad.append(d)
 res=json.load(open(os.path.join(HERE,"CMJ_PBN4_RESULTS.json")))
 # 1. Public aggregate matches private results; metrics from confusion matrices; counts/overhead; group isolation.
 agg_ok=True; met_ok=True; count_ok=True; priv_ok=True; n=0
 for k in range(4):
  for s in SEEDS:
   p=os.path.join(P4,"metrics",f"policy_rotation{k}_seed{s}.json"); d=json.load(open(p))
   if d["evaluation_group"]!=EVAL[k] or d["policy_fit_group"]!=PFIT[k] or set(EVAL[k])&set(PFIT[k]): priv_ok=False
   for K in KS:
    b=d["budgets"][str(K)]
    for pol in POLS:
     pol_hashes=b["policy_hashes"]
     if pol!="E_label_oracle_diagnostic_only":
      hp=os.path.join(P4,"policies",f"rotation{k}",f"seed{s}",f"K{K}",f"{pol}.pt")
      if not os.path.isfile(hp) or sha(hp)!=pol_hashes[pol]: priv_ok=False
     for mode in MODES:
      mets=[b["evaluation"][pol][mode][p2] for p2 in EVAL[k]]
      for p2,m in zip(EVAL[k],mets):
       acc,m19,mfg,rec=metrics_from_cm(m["confusion_matrix_19"])
       if abs(acc-m["accuracy"])>ATOL or abs(m19-m["macro_f1_19"])>ATOL or abs(mfg-m["foreground_macro_f1_18"])>ATOL or not np.allclose(rec,m["per_class_recall_19"],atol=ATOL,rtol=ATOL): met_ok=False
       blocks=(T[int(p2.split('_')[1])]//K)*K//K
       if int(m["visual_count"])!=blocks: count_ok=False
       n+=1
      # public per seed row match
      pub=[r for r in res["per_seed_rows"] if r["rotation"]==k and r["seed"]==s and r["K"]==K and r["policy"]==pol and r["mode"]==mode]
      if len(pub)!=1: agg_ok=False; continue
      if abs(pub[0]["participant_mean_macro_f1_19"]-float(np.mean([m["macro_f1_19"] for m in mets])))>1e-8: agg_ok=False
      if abs(pub[0]["participant_mean_ce"]-float(np.mean([m["ce"] for m in mets])))>1e-8: agg_ok=False
 chk(priv_ok,{"private_files_checked":12}); chk(met_ok,{"participant_policy_entries":n}); chk(count_ok,{"entries":n}); chk(agg_ok,{"per_seed_rows":len(res["per_seed_rows"])})
 # 2. Seed-averaged public table matches appended per-seed rows
 tbl_ok=True
 for item in res["per_rotation_K_policy_mode_seed_average"]:
  rr=[r for r in res["per_seed_rows"] if r["rotation"]==item["rotation"] and r["K"]==item["K"] and r["policy"]==item["policy"] and r["mode"]==item["mode"]]
  exp=float(np.mean([r["participant_mean_macro_f1_19"] for r in rr]))
  if abs(item["participant_mean_macro_f1_19_mean_seed"]-exp)>1e-8: tbl_ok=False
 chk(tbl_ok,{"aggregate_rows":len(res["per_rotation_K_policy_mode_seed_average"])})
 # 3. Privacy: no participant IDs / labels / logits / weights in public results rows
 privacy_ok=all(not any(x in r for x in ("participant","participant_id","labels","logits","state_dict")) for r in res["per_seed_rows"])
 chk(privacy_ok,{"public_privacy":res["public_privacy"]})
 # 4. Unit receipt includes direct-rollout candidate loss test and PASSED
 unit=json.load(open(os.path.join(HERE,"CMJ_PBN4_UNIT_TESTS_RECEIPT.json")))
 chk(unit["status"]=="PASSED" and unit["tests_passed"]==unit["tests_run"]==5 and "test_candidate_losses_match_direct_rollout" in unit["passed_test_names"],{"tests_run":unit["tests_run"],"tests":unit["passed_test_names"]})
 # 5. Frozen reference params hash and campaign spec hash
 ref_priv=os.path.join(PRIV,"pbn3d","reference_policy_params.json")
 refs_ok=True
 for k in range(4):
  for s in SEEDS:
   d=json.load(open(os.path.join(P4,"metrics",f"policy_rotation{k}_seed{s}.json")))
   if d["reference_params_sha256"]!=sha(ref_priv): refs_ok=False
 chk(refs_ok,{"reference_params_sha256":sha(ref_priv)})
 spec=json.load(open(os.path.abspath(os.path.join(HERE,"..","pbn3b","CMJ_PBN3B_CAMPAIGN_SPEC_FROZEN.json"))))
 chk(res["campaign_spec_sha256"]==sha(os.path.abspath(os.path.join(HERE,"..","pbn3b","CMJ_PBN3B_CAMPAIGN_SPEC_FROZEN.json"))),{"spec_sha256":res["campaign_spec_sha256"]})
 # 6. Private policy weights files exist and finite? hash check done; check no weights committed under public dir
 pub_bad=[f for f in os.listdir(HERE) if f.endswith((".pt",".pth",".npy",".npz",".pkl"))]
 chk(not pub_bad,{"public_payload_files":pub_bad})
 failed=[i for i,c in enumerate(checks) if not c["passed"]]
 status="VERIFIED" if not failed else "FAILED"
 receipt={"schema":"cmj-pbn4-independent-replay-receipt-v1","stage":"PB-N4 — Exchange-value learning","status":status,"generated_utc":time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),"no_production_imports":True,
  "artifact_hashes":{fn:sha(os.path.join(HERE,fn)) for fn in ("CMJ_PBN4_RESULTS.json","CMJ_PBN4_RESULTS_TABLE.csv","CMJ_PBN4_UNIT_TESTS_RECEIPT.json")},
  "tolerances":{"atol":ATOL,"rtol":ATOL,"equal_nan":False},"checks_passed":len(checks)-len(failed),"checks_total":len(checks),"failure_count":len(failed),
  "checks":[{"id":f"N4-{i+1:02d}","passed":c["passed"],"detail":c["detail"]} for i,c in enumerate(checks)]}
 json.dump(receipt,open(os.path.join(HERE,"CMJ_PBN4_INDEPENDENT_REPLAY_RECEIPT.json"),"w"),indent=2); open(os.path.join(HERE,"CMJ_PBN4_INDEPENDENT_REPLAY_RECEIPT.json"),"a").write("\n")
 print("STATUS",status,"checks",receipt["checks_passed"],"/",receipt["checks_total"])
 if failed: raise SystemExit(1)
if __name__=="__main__": main()

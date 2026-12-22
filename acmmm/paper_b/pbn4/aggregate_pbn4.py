#!/usr/bin/env python3
"""Aggregate PB-N4 policy results into public-safe aggregate tables/receipts."""
from __future__ import annotations
import csv, hashlib, json, os, time
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
PRIV="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn4"
SEEDS=[2027,2028,2029]; KS=[2,3,5,10]; POLS=["A_timing","B_ridge","C_mlp_utility","D_oracle_imitation","E_label_oracle_diagnostic_only"]
MODES=["closed_loop","optimistic_reference_history"]
SCALARS=["macro_f1_19","foreground_macro_f1_18","ce","accuracy","visual_count","visual_reads_per_1000_rows","visual_acquisition_rate","evaluation_rows_per_second"]
def sha(p):
 h=hashlib.sha256(); h.update(open(p,'rb').read()); return h.hexdigest()

def validate_result_payload(payload, expected_spec_sha):
    if not isinstance(payload, dict):
        raise ValueError("PB-N4 result payload must be a dict")
    required = {"schema", "stage", "seeds", "budgets_K", "policies", "modes", "per_rotation_K_policy_mode_seed_average", "per_seed_rows", "policy_hashes", "private_eval_files", "campaign_spec_sha256", "status"}
    missing = sorted(required - set(payload.keys()))
    if missing:
        raise ValueError(f"PB-N4 result payload missing required fields: {missing}")
    if payload["campaign_spec_sha256"] != expected_spec_sha:
        raise ValueError("PB-N4 campaign_spec_sha256 mismatch against verified frozen specification")
    return True

def main():
 rows=[]; priv_files=[]
 for k in range(4):
  for s in SEEDS:
   p=os.path.join(PRIV,"metrics",f"policy_rotation{k}_seed{s}.json"); d=json.load(open(p))
   priv_files.append({"path":p,"sha256":sha(p),"checkpoint_sha256":d["checkpoint_sha256"]})
   for K in KS:
    b=d["budgets"][str(K)]; ev=b["evaluation"]
    for pol in POLS:
     for mode in MODES:
      mets=[ev[pol][mode][p] for p in d["evaluation_group"]]
      row={"rotation":k,"seed":s,"K":K,"policy":pol,"mode":mode,"n_eval_participants":len(mets)}
      for key in SCALARS:
       row["participant_mean_"+key]=float(np.mean([m[key] for m in mets]))
      row["mean_controller_decision_steps"]=float(np.mean([m["controller_overhead"].get("decision_steps",0) for m in mets]))
      row["mean_controller_candidate_forward_evals"]=float(np.mean([m["controller_overhead"].get("candidate_forward_evals",0) for m in mets]))
      row["mean_controller_wall_seconds"]=float(np.mean([m["controller_overhead"].get("wall_seconds",0.0) for m in mets]))
      rows.append(row)
 agg=[]
 for k in range(4):
  for K in KS:
   for pol in POLS:
    for mode in MODES:
     rr=[r for r in rows if r["rotation"]==k and r["K"]==K and r["policy"]==pol and r["mode"]==mode]
     item={"rotation":k,"K":K,"policy":pol,"mode":mode,"n_seeds":len(rr)}
     for key in ("participant_mean_macro_f1_19","participant_mean_foreground_macro_f1_18","participant_mean_ce","participant_mean_accuracy","participant_mean_visual_count","participant_mean_visual_reads_per_1000_rows","participant_mean_visual_acquisition_rate"):
      vals=[r[key] for r in rr]; item[key+"_mean_seed"]=float(np.mean(vals)); item[key+"_std_seed"]=float(np.std(vals))
     item["mean_controller_decision_steps"]=float(np.mean([r["mean_controller_decision_steps"] for r in rr]))
     item["mean_controller_candidate_forward_evals"]=float(np.mean([r["mean_controller_candidate_forward_evals"] for r in rr]))
     agg.append(item)
 # policy hashes aggregate from private files
 hashes=[]
 for k in range(4):
  for s in SEEDS:
   d=json.load(open(os.path.join(PRIV,"metrics",f"policy_rotation{k}_seed{s}.json")))
   for K in KS:
    hashes.append({"rotation":k,"seed":s,"K":K,"policy_hashes":d["budgets"][str(K)]["policy_hashes"]})
 spec_path=os.path.abspath(os.path.join(HERE,'..','pbn3b','CMJ_PBN3B_CAMPAIGN_SPEC_FROZEN.json'))
 expected_spec_sha='b93368a0999071c9d165a5fad6366ef7696983266340dd12d2416d86c8904eba'
 actual_spec_sha=sha(spec_path)
 if actual_spec_sha!=expected_spec_sha: raise ValueError('verified frozen campaign spec hash mismatch')
 res={"schema":"cmj-pbn4-results-v1","stage":"PB-N4 — Exchange-value learning","generated_utc":time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),"campaign_spec_sha256":actual_spec_sha,
  "public_privacy":"Aggregate metrics only; per-participant records, policy weights and private data not committed.",
  "seeds":SEEDS,"budgets_K":KS,"policies":POLS,"modes":MODES,
  "per_rotation_K_policy_mode_seed_average":agg,"per_seed_rows":rows,"policy_hashes":hashes,
  "private_eval_files":priv_files,
  "evaluation_modes_note":"closed_loop is primary true deployed rollout; optimistic_reference_history is separate diagnostic evaluation.",
  "status":"COMPLETE"}
 validate_result_payload(res, expected_spec_sha)
 json.dump(res,open(os.path.join(HERE,"CMJ_PBN4_RESULTS.json"),"w"),indent=2); open(os.path.join(HERE,"CMJ_PBN4_RESULTS.json"),"a").write("\n")
 with open(os.path.join(HERE,"CMJ_PBN4_RESULTS_TABLE.csv"),"w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(agg[0].keys())); w.writeheader(); w.writerows(agg)
 print("wrote PB-N4 results",len(agg),"rows")
if __name__=="__main__": main()

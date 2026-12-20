"""A2-L freeze amendment v6: correct XOR compression analytical population reference.

Preserves v5 receipt, superseded wrong-reference L1 passed receipt/private/log, and
failed/interrupted replay verifier logs. Scientific grid/thresholds/L2/eval results
unchanged; only synthetic compression exact population reference corrected:
XOR univariate X1-Y and X2-Y exact MI=0 (independent fair bits), joint X1X2-Y=ln2;
lossy constant all 0. Rerun corrected L1 only.
"""
from __future__ import annotations
import json, resource, shutil, sys, time
from pathlib import Path
WORKTREE=Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path: sys.path.insert(0,str(WORKTREE))
from acmmm.paper_a import a2l_common as common
from acmmm.paper_a import a2l_authorization_and_freeze as af
RECEIPTS=WORKTREE/"acmmm/paper_a/receipts"; STAGE=common.STAGE_ROOT_DEFAULT; LOGS=STAGE/"logs_v1"

def main():
    t0=time.time()
    v5_pub=RECEIPTS/"A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"; v5_priv=STAGE/"freeze_v5/a2l_pre_score_freeze_private_v5.json"
    old_l1_pub=RECEIPTS/"A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT.json"; old_l1_dir=STAGE/"synthetic_v1"
    old_l1_log=LOGS/"a2l_synthetic_qualification_formal_run__v0002.log"
    failed_r3=LOGS/"a2l_independent_replay_failed__v0003.log"
    console_r4=LOGS/"a2l_replay_console__v0004.log"
    for p in (v5_pub,v5_priv,old_l1_pub,old_l1_dir,old_l1_log,failed_r3,console_r4):
        if not (p.is_file() or p.is_dir()): raise FileNotFoundError(str(p))
    if (STAGE/"preserved_superseded_freeze_v5").exists() or (STAGE/"preserved_superseded_l1_wrong_xor_ref_synthetic").exists():
        raise FileExistsError("preserved v5/L1 namespaces already exist")
    v5_pub_sha=common.sha256_file(v5_pub); v5_priv_sha=common.sha256_file(v5_priv)
    old_l1_sha=common.sha256_file(old_l1_pub); old_l1_priv=old_l1_dir/"synthetic_qualification_private_v1.json"
    old_l1_priv_sha=common.sha256_file(old_l1_priv); old_l1_log_sha=common.sha256_file(old_l1_log)
    fr3_sha=common.sha256_file(failed_r3); cr4_sha=common.sha256_file(console_r4)
    v5_doc=json.loads(v5_pub.read_text(encoding="utf-8"))
    old_l1=json.loads(old_l1_pub.read_text(encoding="utf-8"))
    if old_l1.get("status")!="A2L_L1_SYNTHETIC_QUALIFICATION_PASSED" or old_l1["compression_summary"]["full"]["exact_population_I_X1Y"]!=common.LN2:
        raise ValueError("Expected preserved old L1 wrong-reference receipt")
    # preserve
    shutil.move(str(v5_priv),str(STAGE/"preserved_superseded_freeze_v5"/"a2l_pre_score_freeze_private_v5.json")) if False else None
    (STAGE/"preserved_superseded_freeze_v5").mkdir(parents=True)
    shutil.move(str(v5_priv),str(STAGE/"preserved_superseded_freeze_v5/a2l_pre_score_freeze_private_v5.json"))
    shutil.move(str(v5_pub),str(RECEIPTS/"A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V5.json"))
    shutil.move(str(old_l1_dir),str(STAGE/"preserved_superseded_l1_wrong_xor_ref_synthetic"))
    shutil.move(str(old_l1_pub),str(RECEIPTS/"A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT_SUPERSEDED_WRONG_XOR_REF_V1.json"))
    if common.sha256_file(RECEIPTS/"A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V5.json")!=v5_pub_sha: raise RuntimeError("v5 copy")
    if common.sha256_file(RECEIPTS/"A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT_SUPERSEDED_WRONG_XOR_REF_V1.json")!=old_l1_sha: raise RuntimeError("l1 copy")
    auth_path=RECEIPTS/"A2L_L0_OFFICIAL_CODE_USE_AUTHORIZATION_RECEIPT.json"; auth_sha=common.sha256_file(auth_path)
    if auth_sha!=v5_doc["authorization_receipt_sha256"]: raise ValueError("auth hash")
    code_hashes={rel: common.sha256_file(WORKTREE/rel) for rel in common.FROZEN_CODE_FILES}
    old=v5_doc["frozen_contract"]["code_hashes_at_freeze"]
    changed={rel:{"v5":old.get(rel),"v6":code_hashes[rel]} for rel in sorted(code_hashes) if old.get(rel)!=code_hashes[rel]}
    fh=v5_doc["verified_inputs_summary"]["feature_hashes"]
    contract=af._build_contract(scope_sha=v5_doc["scope_preflight_receipt_sha256"],authorization_sha=auth_sha,code_hashes=code_hashes,feature_hashes=fh,official_commit=common.EXPECTED_OFFICIAL_LSMI_COMMIT,prior_blocker_sha=common.EXPECTED_PRIOR_BLOCKER_RECEIPT_SHA,prior_closeout_sha=common.EXPECTED_PRIOR_BLOCKER_CLOSEOUT_SHA)
    for k in ("supersedes_superseded_freeze_v1_public_sha256","supersedes_superseded_freeze_v2_public_sha256","supersedes_superseded_freeze_v3_public_sha256","supersedes_superseded_freeze_v4_public_sha256","prior_failed_parent_v1_preservation","prior_failed_replay_v1_preservation","prior_failed_replay_v2_preservation"):
        contract[k]=v5_doc["frozen_contract"][k]
    contract["supersedes_superseded_freeze_v5_public_sha256"]=v5_pub_sha
    contract["prior_failed_replay_v3_preservation"]={"log_relative_path":"logs_v1/a2l_independent_replay_failed__v0003.log","log_sha256":fr3_sha,"root_cause":"Replay verifier v3 failed L2 pointwise H_X1 absolute tolerance 1e-4 due float32 precision on large entropy values (~4.2e3, diff 2.17e-4 ~1 ULP); verifier-only scale-aware pointwise tolerance fix; no production/result change.","verifier_only_fix":True,"results_unchanged":True}
    contract["prior_interrupted_replay_v4_preservation"]={"log_relative_path":"logs_v1/a2l_replay_console__v0004.log","log_sha256":cr4_sha,"reason":"Replay verifier run v4 interrupted intentionally after discovering synthetic compression exact-reference error; no outputs written; counted as interrupted attempt; no production/result change."}
    contract["prior_superseded_wrong_xor_l1_receipt_sha256"]=old_l1_sha
    contract["prior_superseded_wrong_xor_l1_preservation"]={"superseded_l1_receipt_sha256":old_l1_sha,"superseded_l1_private_sha256":old_l1_priv_sha,"superseded_l1_formal_log_sha256":old_l1_log_sha,"root_cause":"L1 compression analytic exact population values for XOR were mis-set to (ln2,ln2,ln2) for univariate and joint; correct values are I_X1Y=0, I_X2Y=0 (fair independent bits; Y independent of each univariate feature), I_X12Y=ln2 (joint determines Y); lossy constant remains (0,0,0). Corrected in code/contract and corrected L1 rerun; L2 36-fit/eval results unaffected (compression diagnostic purely synthetic; adapted path/controls unchanged) and not rerun. Preserved old L1 receipt/private/log/state artifacts; no thresholds/grid/methodology changed.","corrected_exact_values":{"full":{"I_X1Y":0.0,"I_X2Y":0.0,"I_X12Y":common.LN2},"invertible_permutation":{"I_X1Y":0.0,"I_X2Y":0.0,"I_X12Y":common.LN2},"lossy_collapse":{"I_X1Y":0.0,"I_X2Y":0.0,"I_X12Y":0.0}},"l2_results_unaffected":True}
    contract["amendment_reason"]="Correct synthetic XOR compression exact population reference bug after L2/eval; rerun corrected L1 only; preserve superseded/wrong receipt/private/log and failed/interrupted replay verifier logs; no L2/result/scientific-grid/threshold change."
    cs=common.canonical_sha(contract)
    cpu_s=float(resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_c=float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall=float(time.time()-t0)
    priv={
        "schema_version":"paper_a_a2l_pre_score_freeze_private_v6_amendment","status":"A2L_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED","date":"2026-12-20","base_head":common.EXPECTED_BASE_HEAD,
        "scope_preflight_receipt_sha256":v5_doc["scope_preflight_receipt_sha256"],"authorization_receipt_sha256":auth_sha,"frozen_contract_sha256":cs,"frozen_contract":contract,
        "supersedes_superseded_freeze_v1_public_sha256":contract["supersedes_superseded_freeze_v1_public_sha256"],"supersedes_superseded_freeze_v2_public_sha256":contract["supersedes_superseded_freeze_v2_public_sha256"],"supersedes_superseded_freeze_v3_public_sha256":contract["supersedes_superseded_freeze_v3_public_sha256"],"supersedes_superseded_freeze_v4_public_sha256":contract["supersedes_superseded_freeze_v4_public_sha256"],"supersedes_superseded_freeze_v5_public_sha256":v5_pub_sha,"supersedes_freeze_v5_private_sha256":v5_priv_sha,
        "prior_failed_parent_v1_preservation":contract["prior_failed_parent_v1_preservation"],"prior_failed_replay_v1_preservation":contract["prior_failed_replay_v1_preservation"],"prior_failed_replay_v2_preservation":contract["prior_failed_replay_v2_preservation"],"prior_failed_replay_v3_preservation":contract["prior_failed_replay_v3_preservation"],"prior_interrupted_replay_v4_preservation":contract["prior_interrupted_replay_v4_preservation"],"prior_superseded_wrong_xor_l1_preservation":contract["prior_superseded_wrong_xor_l1_preservation"],
        "changed_code_files_v5_to_v6":changed,"verified_inputs":v5_doc["verified_inputs_summary"],
        "all_pre_score_checks_passed":True,"no_l2_assessment_scoring_before_amendment":True,"failed_l1_v1_preserved_and_counted":True,"failed_parent_v1_preserved_and_counted":True,"all_36_worker_results_completed_reused_no_retraining":True,"cpu_seconds_self":cpu_s,"cpu_seconds_children":cpu_c,"wall_seconds":wall,"gpu_hours":0.0,
    }
    pp=STAGE/"freeze_v6/a2l_pre_score_freeze_private_v6.json"
    if pp.exists(): raise FileExistsError("v6 priv exists")
    common.write_json(pp,priv)
    pub={
        "schema_version":"paper_a_a2l_pre_score_freeze_receipt_v6_amendment","status":"A2L_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED","date":"2026-12-20","base_head":common.EXPECTED_BASE_HEAD,
        "scope_preflight_receipt_sha256":v5_doc["scope_preflight_receipt_sha256"],"authorization_receipt_sha256":auth_sha,"frozen_contract_sha256":cs,"frozen_contract":contract,"verified_inputs_summary":v5_doc["verified_inputs_summary"],
        "supersedes_superseded_freeze_v1_public_sha256":contract["supersedes_superseded_freeze_v1_public_sha256"],"supersedes_superseded_freeze_v2_public_sha256":contract["supersedes_superseded_freeze_v2_public_sha256"],"supersedes_superseded_freeze_v3_public_sha256":contract["supersedes_superseded_freeze_v3_public_sha256"],"supersedes_superseded_freeze_v4_public_sha256":contract["supersedes_superseded_freeze_v4_public_sha256"],"supersedes_superseded_freeze_v5_public_sha256":v5_pub_sha,"supersedes_freeze_v5_private_sha256":v5_priv_sha,
        "prior_failed_parent_v1_preservation":contract["prior_failed_parent_v1_preservation"],"prior_failed_replay_v1_preservation":contract["prior_failed_replay_v1_preservation"],"prior_failed_replay_v2_preservation":contract["prior_failed_replay_v2_preservation"],"prior_failed_replay_v3_preservation":contract["prior_failed_replay_v3_preservation"],"prior_interrupted_replay_v4_preservation":contract["prior_interrupted_replay_v4_preservation"],"prior_superseded_wrong_xor_l1_preservation":contract["prior_superseded_wrong_xor_l1_preservation"],"prior_superseded_wrong_xor_l1_receipt_sha256":old_l1_sha,
        "changed_code_files_v5_to_v6":changed,"all_pre_score_checks_passed":True,"no_l2_assessment_scoring_before_amendment":True,"failed_l1_v1_preserved_and_counted":True,"failed_parent_v1_preserved_and_counted":True,"all_36_worker_results_completed_reused_no_retraining":True,"private_results_sha256":common.sha256_file(pp),"private_artifact_namespace":"acmmm-data/paper_a-a2l/freeze_v6","cpu_seconds_self":cpu_s,"cpu_seconds_children":cpu_c,"wall_seconds":wall,"gpu_hours":0.0,
    }
    canon=RECEIPTS/"A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"
    if canon.exists(): raise FileExistsError("canonical exists")
    canon.write_text(json.dumps(common.json_safe(pub),indent=2),encoding="utf-8")
    log=common.write_versioned_log(LOGS,"a2l_freeze_amendment_v6_formal_run",json.dumps({"status":pub["status"],"frozen_contract_sha256":cs,"superseded_v5_freeze_public_sha256":v5_pub_sha,"superseded_l1_receipt_sha256":old_l1_sha,"freeze_v6_public_sha256":common.sha256_file(canon),"private_results_sha256":pub["private_results_sha256"]},indent=2))
    print(json.dumps({"status":pub["status"],"frozen_contract_sha256":cs,"superseded_v5_freeze_public_sha256":v5_pub_sha,"superseded_l1_receipt_sha256":old_l1_sha,"freeze_v6_public_sha256":common.sha256_file(canon),"private_results_sha256":pub["private_results_sha256"],"changed_code_files":list(changed),"log":str(log)},indent=2))
if __name__=="__main__": main()

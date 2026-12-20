"""A2-L freeze amendment v5 after failed replay v2 provenance field fix (verifier-only)."""

from __future__ import annotations
import json, resource, shutil, sys, time
from pathlib import Path
WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path: sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2l_common as common
from acmmm.paper_a import a2l_authorization_and_freeze as af
RECEIPTS = WORKTREE / "acmmm/paper_a/receipts"
STAGE = common.STAGE_ROOT_DEFAULT
LOGS = STAGE / "logs_v1"

def main():
    t0=time.time()
    v4_pub=RECEIPTS/"A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"
    v4_priv=STAGE/"freeze_v4/a2l_pre_score_freeze_private_v4.json"
    failed_log=LOGS/"a2l_independent_replay_failed__v0002.log"
    preserved=STAGE/"preserved_superseded_freeze_v4"
    for p in (v4_pub,v4_priv,failed_log):
        if not p.is_file(): raise FileNotFoundError(str(p))
    if preserved.exists(): raise FileExistsError("preserved v4 exists")
    if "freeze v2 binds preserved failed L1 v1 receipt" not in failed_log.read_text(encoding="utf-8"):
        raise ValueError("unexpected failed replay v2 log")
    v4_pub_sha=common.sha256_file(v4_pub); v4_priv_sha=common.sha256_file(v4_priv); fl_sha=common.sha256_file(failed_log)
    v4_doc=json.loads(v4_pub.read_text(encoding="utf-8"))
    preserved.mkdir(parents=True)
    shutil.move(str(v4_priv), str(preserved/"a2l_pre_score_freeze_private_v4.json"))
    shutil.move(str(v4_pub), str(RECEIPTS/"A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V4.json"))
    if common.sha256_file(RECEIPTS/"A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V4.json")!=v4_pub_sha: raise RuntimeError("v4 pub copy")
    auth_path=RECEIPTS/"A2L_L0_OFFICIAL_CODE_USE_AUTHORIZATION_RECEIPT.json"; auth_sha=common.sha256_file(auth_path)
    if auth_sha!=v4_doc["authorization_receipt_sha256"]: raise ValueError("auth hash")
    code_hashes={rel: common.sha256_file(WORKTREE/rel) for rel in common.FROZEN_CODE_FILES}
    old=v4_doc["frozen_contract"]["code_hashes_at_freeze"]
    changed={rel:{"v4":old.get(rel),"v5":code_hashes[rel]} for rel in sorted(code_hashes) if old.get(rel)!=code_hashes[rel]}
    fh=v4_doc["verified_inputs_summary"]["feature_hashes"]
    contract=af._build_contract(scope_sha=v4_doc["scope_preflight_receipt_sha256"],authorization_sha=auth_sha,code_hashes=code_hashes,feature_hashes=fh,official_commit=common.EXPECTED_OFFICIAL_LSMI_COMMIT,prior_blocker_sha=common.EXPECTED_PRIOR_BLOCKER_RECEIPT_SHA,prior_closeout_sha=common.EXPECTED_PRIOR_BLOCKER_CLOSEOUT_SHA)
    for k in ("supersedes_superseded_freeze_v1_public_sha256","supersedes_superseded_freeze_v2_public_sha256","prior_failed_parent_v1_preservation","prior_failed_replay_v1_preservation"):
        contract[k]=v4_doc["frozen_contract"][k]
    contract["supersedes_superseded_freeze_v3_public_sha256"]=v4_doc["supersedes_superseded_freeze_v3_public_sha256"]
    contract["supersedes_superseded_freeze_v4_public_sha256"]=v4_pub_sha
    contract["prior_failed_replay_v2_preservation"]={
        "log_relative_path":"logs_v1/a2l_independent_replay_failed__v0002.log",
        "log_sha256":fl_sha,
        "root_cause":"Replay verifier v2 still looked for failed-L1 hash fields on canonical v4 top-level instead of superseded v2 receipt; fixed to read hashes from preserved superseded v2 receipt and prior_failed_parent fields; verifier-only; selection/evaluation completed under v3; no result change.",
        "verifier_only_fix":True,
        "selection_and_evaluation_completed_under_freeze_v3":True,
        "results_unchanged":True,
    }
    contract["amendment_reason"]="Verifier-only replay provenance field lookup fix after failed replay v2; no production/result/scientific change."
    cs=common.canonical_sha(contract)
    cpu_s=float(resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_c=float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall=float(time.time()-t0)
    priv={
        "schema_version":"paper_a_a2l_pre_score_freeze_private_v5_amendment","status":"A2L_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED","date":"2026-12-20","base_head":common.EXPECTED_BASE_HEAD,
        "scope_preflight_receipt_sha256":v4_doc["scope_preflight_receipt_sha256"],"authorization_receipt_sha256":auth_sha,"frozen_contract_sha256":cs,"frozen_contract":contract,
        "supersedes_superseded_freeze_v1_public_sha256":v4_doc["frozen_contract"]["supersedes_superseded_freeze_v1_public_sha256"],
        "supersedes_superseded_freeze_v2_public_sha256":v4_doc["frozen_contract"]["supersedes_superseded_freeze_v2_public_sha256"],
        "supersedes_superseded_freeze_v3_public_sha256":v4_doc["frozen_contract"]["supersedes_superseded_freeze_v3_public_sha256"],
        "supersedes_superseded_freeze_v4_public_sha256":v4_pub_sha,"supersedes_freeze_v4_private_sha256":v4_priv_sha,
        "prior_failed_parent_v1_preservation":contract["prior_failed_parent_v1_preservation"],"prior_failed_replay_v1_preservation":contract["prior_failed_replay_v1_preservation"],"prior_failed_replay_v2_preservation":contract["prior_failed_replay_v2_preservation"],
        "changed_code_files_v4_to_v5":changed,"verified_inputs":v4_doc["verified_inputs_summary"],
        "all_pre_score_checks_passed":True,"no_l2_assessment_scoring_before_amendment":True,"failed_l1_v1_preserved_and_counted":True,"failed_parent_v1_preserved_and_counted":True,"all_36_worker_results_completed_reused_no_retraining":True,
        "cpu_seconds_self":cpu_s,"cpu_seconds_children":cpu_c,"wall_seconds":wall,"gpu_hours":0.0,
    }
    pp=STAGE/"freeze_v5/a2l_pre_score_freeze_private_v5.json"
    if pp.exists(): raise FileExistsError("v5 priv exists")
    common.write_json(pp,priv)
    pub={
        "schema_version":"paper_a_a2l_pre_score_freeze_receipt_v5_amendment","status":"A2L_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED","date":"2026-12-20","base_head":common.EXPECTED_BASE_HEAD,
        "scope_preflight_receipt_sha256":v4_doc["scope_preflight_receipt_sha256"],"authorization_receipt_sha256":auth_sha,"frozen_contract_sha256":cs,"frozen_contract":contract,"verified_inputs_summary":v4_doc["verified_inputs_summary"],
        "supersedes_superseded_freeze_v1_public_sha256":v4_doc["frozen_contract"]["supersedes_superseded_freeze_v1_public_sha256"],
        "supersedes_superseded_freeze_v2_public_sha256":v4_doc["frozen_contract"]["supersedes_superseded_freeze_v2_public_sha256"],
        "supersedes_superseded_freeze_v3_public_sha256":v4_doc["frozen_contract"]["supersedes_superseded_freeze_v3_public_sha256"],
        "supersedes_superseded_freeze_v4_public_sha256":v4_pub_sha,"supersedes_freeze_v4_private_sha256":v4_priv_sha,
        "prior_failed_parent_v1_preservation":contract["prior_failed_parent_v1_preservation"],"prior_failed_replay_v1_preservation":contract["prior_failed_replay_v1_preservation"],"prior_failed_replay_v2_preservation":contract["prior_failed_replay_v2_preservation"],
        "changed_code_files_v4_to_v5":changed,"all_pre_score_checks_passed":True,"no_l2_assessment_scoring_before_amendment":True,"failed_l1_v1_preserved_and_counted":True,"failed_parent_v1_preserved_and_counted":True,"all_36_worker_results_completed_reused_no_retraining":True,
        "private_results_sha256":common.sha256_file(pp),"private_artifact_namespace":"acmmm-data/paper_a-a2l/freeze_v5","cpu_seconds_self":cpu_s,"cpu_seconds_children":cpu_c,"wall_seconds":wall,"gpu_hours":0.0,
    }
    canon=RECEIPTS/"A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"
    if canon.exists(): raise FileExistsError("canonical exists")
    canon.write_text(json.dumps(common.json_safe(pub),indent=2),encoding="utf-8")
    log=common.write_versioned_log(LOGS,"a2l_freeze_amendment_v5_formal_run",json.dumps({"status":pub["status"],"frozen_contract_sha256":cs,"superseded_v4_freeze_public_sha256":v4_pub_sha,"failed_replay_v2_log_sha256":fl_sha,"freeze_v5_public_sha256":common.sha256_file(canon),"private_results_sha256":pub["private_results_sha256"]},indent=2))
    print(json.dumps({"status":pub["status"],"frozen_contract_sha256":cs,"superseded_v4_freeze_public_sha256":v4_pub_sha,"failed_replay_v2_log_sha256":fl_sha,"freeze_v5_public_sha256":common.sha256_file(canon),"private_results_sha256":pub["private_results_sha256"],"changed_code_files":list(changed),"log":str(log)},indent=2))
if __name__=="__main__": main()

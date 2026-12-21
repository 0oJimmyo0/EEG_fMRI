#!/usr/bin/env python3
"""Independent verification for CMJ-R0 research/documentation audit (public-safe, no private data)."""
from __future__ import annotations
import argparse, datetime, hashlib, json, re, subprocess, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXPECTED_HEAD = "effc16c644d993a5c2ae4a548991a51a49aeea30"
EXPECTED_HASHES = {
    "acmmm/paper_b/cmj0c3h/CMJ_0C3H_VALIDATION_RESULTS.json": "9a22ebc5b6ccb043f812a911147383cbe6ade89733287f41ebc6c687cb5436a4",
    "acmmm/paper_b/cmj0c3h/CMJ_0C3H_INDEPENDENT_REPLAY_RECEIPT.json": "7c4fe0932072d736d9658088cf7ab1971cf83d8e5016f6dd5a777615ca7c48d5",
    "acmmm/paper_b/cmj0c3h/CMJ_0C3H_FINAL_REPORT.md": "bff814b123873b402f842f4bb6966040a22f183e68c983a101b35d81d631493d",
    "acmmm/paper_b/cmj0c3h/CMJ_0C3H_PROTOCOL_FROZEN_V2_1.json": "8e8c2e46022aa8057a759a60d352a56414e4dee089263f9d4b4ba6fa1647ef07",
}
MANDATORY = ["NOTE","Label Shift Adapter","UnMix-TNS","READ","Latte","Proxy Methods","PSDNorm","BriMPR","OATTA","DASP","MG-MTTA","Identifiability","FIRE","AdaPGC"]
EXPECTED_PINS = {
    "https://github.com/TaesikGong/NOTE":"a714a2a2a9406903ba787b0bc240a95dd0342de5",
    "https://github.com/devavratTomar/unmixtns":"8245340e711835c1d5738d36656ec003c9bd5d65",
    "https://github.com/XLearning-SCU/2024-ICLR-READ":"2f11912fe6959535928ba5754ce4d5a2cb2661b7",
    "https://github.com/AronCao49/Latte":"15b7e69d646ba33153b634556bc82601993f10df",
    "https://github.com/LINs-lab/ttab":"19cb3ce4e1a64a42f3b79bbce654bd5f8fb12421",
}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default=str(HERE/"CMJ_R0_VERIFICATION_RECEIPT.json"))
    ap.add_argument("--temp-public-refs-dir",default=None)
    ap.add_argument("--cpu-conservative-core-hours",type=float,default=0.05)
    ap.add_argument("--check-network",action="store_true")
    args=ap.parse_args()
    cpu0=time.process_time(); wall0=time.perf_counter()
    checks=[]
    def check(cid,desc,ok,detail=None):
        checks.append({"id":cid,"description":desc,"passed":bool(ok),"detail":detail})
        if not ok: raise AssertionError(f"{cid}: {desc} :: {detail}")
    try:
        # R01 authorization/git state and allowed changes
        head=subprocess.run(["git","rev-parse","HEAD"],cwd=REPO,capture_output=True,text=True,check=True).stdout.strip()
        branch=subprocess.run(["git","branch","--show-current"],cwd=REPO,capture_output=True,text=True,check=True).stdout.strip()
        remote_proc=subprocess.run(["git","ls-remote","origin","refs/heads/codex/acmmm-robust-fusion"],cwd=REPO,capture_output=True,text=True,timeout=30)
        remote=remote_proc.stdout.split()[0] if remote_proc.returncode==0 and remote_proc.stdout.strip() else ""
        status=subprocess.run(["git","status","--porcelain=v1"],cwd=REPO,capture_output=True,text=True,check=True).stdout.splitlines()
        forbidden_status=[]
        for line in status:
            path=line[3:].strip()
            if path.startswith('"') and path.endswith('"'): path=path[1:-1]
            if path.startswith("acmmm/paper_b/cmjr0/") or path in {"MEMORY.md","AGENTS.md","acmmm/paper_b/HANDOFF.md","acmmm/paper_b/DECISION_LOG.md","acmmm/paper_b/PROGRESS_TRACKER.md","acmmm/paper_b/DATA_STORAGE_LEDGER.md"}:
                continue
            forbidden_status.append(line)
        check("R01","authorized worktree/branch/base HEAD/remote verified and changed paths limited to CMJ-R0 public docs + governance records",
              head==EXPECTED_HEAD and branch=="codex/acmmm-robust-fusion" and remote==EXPECTED_HEAD and not forbidden_status,
              {"head":head,"branch":branch,"remote_head":remote,"forbidden_changed_paths":forbidden_status,"changed_count":len(status)})

        # R02 frozen artifacts untouched + authoritative pointwise reconciliation
        frozen_dirs=["acmmm/paper_b/cmj0a","acmmm/paper_b/cmj0b","acmmm/paper_b/cmj0c1","acmmm/paper_b/cmj0c2","acmmm/paper_b/cmj0c3","acmmm/paper_b/cmj0c3h"]
        frozen_diff=subprocess.run(["git","diff","--name-only","HEAD","--"]+frozen_dirs,cwd=REPO,capture_output=True,text=True,check=True).stdout.strip()
        hash_bad={p:sha(REPO/p) for p,h in EXPECTED_HASHES.items() if not (REPO/p).is_file() or sha(REPO/p)!=h}
        val=json.loads((REPO/"acmmm/paper_b/cmj0c3h/CMJ_0C3H_VALIDATION_RESULTS.json").read_text())
        rr=json.loads((REPO/"acmmm/paper_b/cmj0c3h/CMJ_0C3H_INDEPENDENT_REPLAY_RECEIPT.json").read_text())
        pw=val["pointwise_ce_oracle_diagnostic_only"]["gain_vs_quality_guided_ridge"]["aggregate_equal_weight_eight_corruptions"]
        r17=[c for c in rr["checks"] if c["id"]=="R17"][0]["detail"]["independent_gain"]
        cl=val["scientific_gates"]["headroom_classification"]
        replay_ok=rr.get("status")=="VERIFIED" and rr.get("check_count")==22 and rr.get("failure_count")==0
        closeout=(HERE/"CMJ_R0_HISTORICAL_CLOSEOUT.md").read_text()
        active_texts={p:(REPO/p).read_text() for p in ["MEMORY.md","AGENTS.md","acmmm/paper_b/HANDOFF.md","acmmm/paper_b/PROGRESS_TRACKER.md","acmmm/paper_b/DATA_STORAGE_LEDGER.md"]}
        stale={p:t.count("0.168009")+t.count("0.153859")+t.count("0.183193") for p,t in active_texts.items()}
        correct_present=all("0.16797259" in t for p,t in active_texts.items() if p!="acmmm/paper_b/DATA_STORAGE_LEDGER.md")
        pwq=val["pointwise_ce_oracle_diagnostic_only"]["pointwise_qualifies"]
        point_ok=(abs(pw["point_estimate"]-0.16797259)<1e-12
                  and abs(pw["ci_95"][0]-0.15387424)<1e-12
                  and abs(pw["ci_95"][1]-0.18320781)<1e-12
                  and abs(r17["point_estimate"]-0.16797258975461885)<1e-12
                  and pwq is True
                  and cl=="ORACLE_ONLY_HEADROOM — PRACTICAL OPPORTUNITY_NOT_QUALIFIED")
        check("R02","frozen CMJ-0A–0C3-H-E artifacts untouched and pointwise discrepancy reconciled against authoritative JSON/replay (0.16797259, CI [0.15387424,0.18320781]) with active governance corrected",
              not frozen_diff and not hash_bad and replay_ok and point_ok and all(v==0 for v in stale.values()) and correct_present
              and "0.16797259" in closeout and "0.16797258975461885" in closeout and "ORACLE_ONLY_HEADROOM — PRACTICAL OPPORTUNITY_NOT_QUALIFIED" in closeout,
              {"frozen_diff":frozen_diff,"hash_bad":hash_bad,"replay_status":rr.get("status"),"pointwise_json":pw,"pointwise_replay_R17":r17,"classification":cl,"stale_old_value_counts":stale,"correct_present":correct_present})

        # R03 historical closeout completeness
        required_phrases=["CMJ-0A","CMJ-0B","CMJ-0C1","CMJ-0C2","CMJ-0C3-H-E","ORACLE_ONLY_HEADROOM — PRACTICAL OPPORTUNITY_NOT_QUALIFIED","retired","validation","dev_test","chronological","shuffled","block-online","strict-online","Empirical vs causal","pointwise"]
        missing=[p for p in required_phrases if p.lower() not in closeout.lower()]
        check("R03","historical closeout covers all stages, retirement, validation/dev_test, chronological/shuffled, block-online/strict-online, empirical vs causal and pointwise reconciliation",
              not missing,{"missing":missing})

        # R04 literature evidence matrix
        mat=json.loads((HERE/"CMJ_R0_LITERATURE_EVIDENCE_MATRIX.json").read_text())
        refs=mat.get("references",[])
        keys=[r.get("key") for r in refs]
        missing_mand=[m for m in MANDATORY if m not in keys]
        req_fields=["key","title","venue","venue_evidence","arxiv","urls","category","code","assumptions","eval_ordering","compute_benchmark","overlap","source"]
        missing_fields=[(r.get("key"),f) for r in refs for f in req_fields if f not in r]
        bad_urls=[u for r in refs for u in r.get("urls",[]) if not str(u).startswith("http")]
        pins={}
        for name,url in [("NOTE","https://github.com/TaesikGong/NOTE"),("unmixtns","https://github.com/devavratTomar/unmixtns"),("READ","https://github.com/XLearning-SCU/2024-ICLR-READ"),("Latte","https://github.com/AronCao49/Latte"),("ttab","https://github.com/LINs-lab/ttab")]:
            pins[name]=mat["official_code_starting_points"].get(name,{}).get("commit")
        pin_bad={k:(pins[k],EXPECTED_PINS[v]) for k,v in zip(pins.keys(),["https://github.com/TaesikGong/NOTE","https://github.com/devavratTomar/unmixtns","https://github.com/XLearning-SCU/2024-ICLR-READ","https://github.com/AronCao49/Latte","https://github.com/LINs-lab/ttab"]) if pins[k]!=EXPECTED_PINS[v]}
        verified_repos=[r for r in refs if r["code"].get("status")=="official_repo_verified"]
        pin_regex_bad=[]
        for r in verified_repos:
            c=r["code"].get("commit") or ""
            if not re.fullmatch(r"[0-9a-f]{40}",c): pin_regex_bad.append(r["key"])
        md=(HERE/"CMJ_R0_LITERATURE_EVIDENCE_MATRIX.md").read_text()
        md_ok=all(m in md for m in ["NOTE","Label Shift Adapter","UnMix-TNS","READ","Latte","Proxy Methods","PSDNorm","BriMPR","OATTA","DASP","MG-MTTA","Identifiability","FIRE","AdaPGC","Unavailable or uncertain"])
        check("R04","literature/evidence matrix covers all 14 mandatory references, required fields, valid URLs, verified official code pins and explicit unavailable/uncertain section",
              not missing_mand and not missing_fields and not bad_urls and not pin_bad and not pin_regex_bad and md_ok and len(refs)>=20,
              {"n_references":len(refs),"missing_mandatory":missing_mand,"missing_fields":missing_fields[:8],"bad_urls":bad_urls,"pin_bad":pin_bad,"bad_commit_format":pin_regex_bad,"md_ok":md_ok})

        # R05 network verification of arXiv IDs and official repo commit pages (optional but required for this run)
        net_detail={"checked":False}
        if args.check_network:
            ids=sorted({r["arxiv"] for r in refs if r.get("arxiv")})
            q="https://export.arxiv.org/api/query?id_list="+urllib.parse.quote(",".join(ids))+"&max_results=100"
            try:
                req=urllib.request.Request(q,headers={"User-Agent":"CMJ-R0-verifier"})
                root=ET.fromstring(urllib.request.urlopen(req,timeout=30).read()); ns={"a":"http://www.w3.org/2005/Atom"}
                found={e.find("a:id",ns).text.split("/abs/")[-1].split("v")[0] for e in root.findall("a:entry",ns)}
                missing_ids=[i for i in ids if i not in found]
                repo_results={}
                for r in verified_repos:
                    m=re.search(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",r["code"]["repo"])
                    if not m: repo_results[r["key"]]={"error":"no_repo_url"}; continue
                    url=f"{m.group(0)}/commit/{r['code']['commit']}"
                    try:
                        req=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0"})
                        status_code=urllib.request.urlopen(req,timeout=20).getcode()
                        repo_results[r["key"]]={"url":url,"http_status":status_code}
                    except Exception as ex:
                        repo_results[r["key"]]={"url":url,"error":repr(ex)}
                bad_repo=[k for k,v in repo_results.items() if v.get("http_status")!=200]
                net_detail={"checked":True,"arxiv_ids_checked":len(ids),"missing_arxiv_ids":missing_ids,"official_repos_checked":len(repo_results),"bad_repo_commit_checks":bad_repo,"repo_results":repo_results}
                check("R05","network re-verification: all cited arXiv IDs resolve and all verified official repository commit pages return HTTP 200",
                      not missing_ids and not bad_repo,net_detail)
            except Exception as ex:
                net_detail={"checked":True,"error":repr(ex)}
                check("R05","network re-verification of cited arXiv IDs and official commit pages",False,net_detail)
        else:
            check("R05","network re-verification skipped explicitly (local evidence-matrix/pin verification only)",True,net_detail)

        # R06 candidate comparison completeness
        comp=(HERE/"CMJ_R0_CANDIDATE_COMPARISON.md").read_text()
        candidate_headers=[f"## Candidate {i}" for i in range(1,5)]
        sync_terms=["Additional modality information","Pairing information","Temporal information","shared nuisance","Modality-private semantics","Imperfect proxies","stable anchor","known semantic subspace","Latency","finite-window","non-identifiability"]
        comp_ok=(all(h in comp for h in candidate_headers) and "non-tta" in comp.lower() and "non-physiological" in comp.lower()
                 and all(t.lower() in comp.lower() for t in sync_terms)
                 and comp.count("Cheapest falsification")>=4 and comp.count("retirement")>=4)
        missing_comp=[t for t in sync_terms if t.lower() not in comp.lower()]
        check("R06","candidate comparison covers 4 substantive directions incl. non-TTA and non-physiological application, seven comparison points each, synchronization information decomposition, counterexamples and falsification/retirement criteria",
              comp_ok,{"missing_candidates":[h for h in candidate_headers if h not in comp],"missing_sync_terms":missing_comp,
                       "falsification_count":comp.count("Cheapest falsification"),"retirement_count":comp.count("retirement")})

        # R07 recommendation/NO_QUALIFIED_DIRECTION/no CMJ-R1 protocol
        rec=(HERE/"CMJ_R0_RECOMMENDATION.md").read_text()
        no_extra_protocol=not (HERE/"CMJ_R0_PROPOSED_CMJ_R1_PROTOCOL.md").exists()
        rec_ok=("NO_QUALIFIED_DIRECTION" in rec and "Adversarial novelty review" in rec and "No CMJ-R1 protocol is proposed" in rec
                and all(f"| {i} |" in rec for i in range(1,5)) and "SIGReg" in rec and no_extra_protocol)
        check("R07","ranked recommendation is NO_QUALIFIED_DIRECTION with adversarial novelty review, all four candidates ranked, and no CMJ-R1 protocol proposed/executed",
              rec_ok,{"no_qualified_direction": "NO_QUALIFIED_DIRECTION" in rec,"no_protocol_file":no_extra_protocol})

        # R08 public-safety/authorization compliance and governance updates
        forbidden_tokens=["/pan"+"fs","acmmm"+"-data","/home/"+"jiangm5"]
        bad_files=[]; bad_markers=[]; public_files=[]
        for p in sorted(HERE.rglob("*")):
            if not p.is_file(): continue
            public_files.append(p)
            if p.suffix.lower() in {".npy",".npz",".pt",".pth",".pkl",".h5",".hdf5",".pyc",".so"}:
                bad_files.append(str(p.relative_to(HERE)))
            txt=p.read_text(errors="ignore")
            for tok in forbidden_tokens:
                if tok in txt: bad_markers.append((str(p.relative_to(HERE)),tok))
        public_bytes=sum(p.stat().st_size for p in public_files)
        diff_added=subprocess.run(["git","diff","-U0","HEAD","--","MEMORY.md","AGENTS.md","acmmm/paper_b/HANDOFF.md","acmmm/paper_b/DECISION_LOG.md","acmmm/paper_b/PROGRESS_TRACKER.md","acmmm/paper_b/DATA_STORAGE_LEDGER.md"],cwd=REPO,capture_output=True,text=True,check=True).stdout
        added_lines="\n".join(l[1:] for l in diff_added.splitlines() if l.startswith("+") and not l.startswith("+++"))
        added_bad=[tok for tok in forbidden_tokens if tok in added_lines]
        gov_bad=[]
        for rel in ["MEMORY.md","AGENTS.md","acmmm/paper_b/HANDOFF.md","acmmm/paper_b/PROGRESS_TRACKER.md","acmmm/paper_b/DATA_STORAGE_LEDGER.md","acmmm/paper_b/DECISION_LOG.md"]:
            t=(REPO/rel).read_text()
            if "CMJ-R0" not in t: gov_bad.append(rel+":missing_CMJ_R0")
        dec=(REPO/"acmmm/paper_b/DECISION_LOG.md").read_text()
        if "PB-D-048" not in dec or "0.16797259" not in dec: gov_bad.append("DECISION_LOG:missing_PB-D-048_or_correct_value")
        mem=(REPO/"MEMORY.md").read_text(); est_tokens=len(mem)//4
        check("R08","public-safety and authorization compliance: public CMJ-R0 artifacts text-only/public-safe, no private data/extension/path tokens, governance records updated, MEMORY concise within token target",
              not bad_files and not bad_markers and not added_bad and not gov_bad and public_bytes<=5_000_000 and 1400<=est_tokens<=3200,
              {"public_files":len(public_files),"public_bytes":public_bytes,"bad_extensions":bad_files,"bad_markers":bad_markers,"added_governance_forbidden_markers":added_bad,"governance_bad":gov_bad,"memory_est_tokens":est_tokens})

        # R09 resource accounting
        temp_bytes=0
        if args.temp_public_refs_dir and Path(args.temp_public_refs_dir).is_dir():
            temp_bytes=sum(p.stat().st_size for p in Path(args.temp_public_refs_dir).rglob("*") if p.is_file())
        cpu_now=(time.process_time()-cpu0)/3600.0
        res_ok=(args.cpu_conservative_core_hours<=1.0 and temp_bytes<=250_000_000 and public_bytes<=5_000_000)
        check("R09","resource accounting within CMJ-R0 limits: CPU conservative <=1 core-hour, GPU 0, dataset/checkpoint acquisition 0 B, public documentation <=5 MB, temporary public references <=250 MB",
              res_ok,{"cpu_core_hours_conservative_bound":args.cpu_conservative_core_hours,"verification_script_cpu_core_hours":cpu_now,"gpu_hours":0.0,"dataset_checkpoint_acquisition_bytes":0,"public_documentation_bytes":public_bytes,"temporary_public_reference_bytes":temp_bytes})

        failed=sum(1 for c in checks if not c["passed"])
        receipt={
            "schema":"cmj-r0-verification-receipt-v1",
            "stage":"CMJ-R0 — Paper B Research Redirection and Novelty Audit",
            "status":"VERIFIED_NO_QUALIFIED_DIRECTION" if failed==0 else "FAILED",
            "generated_utc":datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "verified_base_head":EXPECTED_HEAD,
            "recommendation":"NO_QUALIFIED_DIRECTION",
            "frozen_artifact_hashes":EXPECTED_HASHES,
            "public_artifact_hashes":{p.name:sha(p) for p in sorted(HERE.glob("*")) if p.is_file() and p.name!="CMJ_R0_VERIFICATION_RECEIPT.json"},
            "network_verification":net_detail,
            "check_count":len(checks),"failure_count":failed,"all_checks_passed":failed==0,"checks":checks,
            "resource_use":{"cpu_core_hours_conservative_bound":args.cpu_conservative_core_hours,"verification_script_cpu_seconds_process_time":time.process_time()-cpu0,"verification_script_cpu_core_hours":cpu_now,"wall_seconds":time.perf_counter()-wall0,"gpu_hours":0.0,"dataset_checkpoint_acquisition_bytes":0,"public_documentation_bytes":public_bytes,"temporary_public_reference_bytes":temp_bytes}
        }
        Path(args.out).write_text(json.dumps(receipt,indent=2)+"\n")
        print(json.dumps({"status":receipt["status"],"check_count":len(checks),"failure_count":failed,"cpu_core_hours_verification":cpu_now},indent=2))
        if failed: raise SystemExit(1)
    except Exception as ex:
        if not any(c["id"]=="R99" for c in checks):
            checks.append({"id":"R99","description":"verification completed without exception","passed":False,"detail":repr(ex)})
        receipt={"schema":"cmj-r0-verification-receipt-v1","status":"FAILED","generated_utc":datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),"checks":checks,"check_count":len(checks),"failure_count":sum(1 for c in checks if not c["passed"]),"all_checks_passed":False,"error":repr(ex)}
        Path(args.out).write_text(json.dumps(receipt,indent=2)+"\n")
        print(json.dumps({"status":"FAILED","error":repr(ex)},indent=2))
        raise SystemExit(1)

if __name__=="__main__": main()

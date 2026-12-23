#!/usr/bin/env python3
"""Independent verification of ICME-R11E Task 1 source audit (no signal payload)."""
from __future__ import annotations
import hashlib,json,pathlib,re,time
HERE=pathlib.Path(__file__).resolve().parent
WT=HERE.parents[2]
PRIV=pathlib.Path(WT.parent/"runs/icme-r11e-internal")
def sha(p):
 h=hashlib.sha256(); h.update(pathlib.Path(p).read_bytes()); return h.hexdigest()
def main():
 checks=[]
 def add(n,ok,d=None): checks.append({"name":n,"pass":bool(ok),"detail":d})
 d=json.loads((HERE/"R11E_TASK1_SOURCE_AUDIT.json").read_text()); md=(HERE/"R11E_TASK1_SOURCE_AUDIT.md").read_text()
 src=PRIV/"papers/arxiv_src/main.tex"; pdf=PRIV/"papers/NeuroSync-Bench_2612.10634.pdf"; txt=PRIV/"papers/NeuroSync-Bench_2612.10634.txt"; abs_=PRIV/"sources/arxiv_abs.html"
 add("arxiv_artifacts_exist",all(p.exists() for p in [src,pdf,txt,abs_]))
 add("paper_hashes_match_manifest",sha(pdf)==d["primary_source"]["artifacts"][1]["sha256"] and sha(src)==d["primary_source"]["artifacts"][3]["sha256"])
 tex=src.read_text(errors="ignore")
 add("paper_says_code_will_be_released","Code, timing tables, and candidate definitions will be released" in tex)
 add("no_code_url_in_paper_source",("github.com" not in tex.lower() and "gitlab" not in tex.lower() and "zenodo" not in tex.lower()))
 add("paper_21_neighbor_obs_3_ica_20ch","21 neighbouring epochs" in tex and "optimal-basis-set" in tex.lower() and "ICA" in tex and "20 channels" in tex)
 add("harmonize_only_ds002725_ds002739","\\datasetid{ds002725} and \\datasetid{ds002739} are distributed after the authors' artifact correction and are only harmonized" in tex)
 add("residual_gradient_note","Residue remains in \\datasetid{ds002158}, \\datasetid{ds003768}, and \\datasetid{ds006033}" in tex)
 add("paper_table_ds002158_tr128_and_runs","\\datasetid{ds002158} & 1.0.2 & simultaneous & perceptual decision & raw & full & fMRIPrep & 117 & 136" in tex)
 add("paper_table_ds003768","\\datasetid{ds003768} & 1.0.0 & simultaneous & rest, sleep & raw & full & fMRIPrep & 254 & 255" in tex)
 add("paper_table_ds002725","\\datasetid{ds002725} & 1.0.0 & simultaneous & music & artifact-corrected & harmonize & fMRIPrep & 105 & 104" in tex)
 add("paper_excludes_ds002338_zero_variance","\\datasetid{ds002338} & sim. & ROI series have zero variance in all fMRI runs" in tex)
 add("json_official_code_unavailable",d["official_implementation_status"]["released"] is False and len(d["official_implementation_status"]["unavailable_components"])>=5)
 add("json_has_three_lead_datasets",[x["dataset"] for x in d["paper_pipeline"]["datasets_in_scope_for_R11E_leads"]]==["ds002158","ds003768","ds002725"])
 add("json_historical_comparison_covers_dimensions",len(d["historical_implementation_comparison"])>=7 and {"gradient artifact correction","BCG correction","ICA","channel selection / reference","trigger mapping / timing","fMRI derivatives / confounds","atlas / ROI extraction"}<=set(x["dimension"] for x in d["historical_implementation_comparison"]))
 add("md_has_discrepancies_and_no_signal_guard", "TR 1.28" in md and "double correction" in md.lower() and "no neural signal" in md.lower())
 add("public_no_ids_or_private_paths", re.search(r"sub-\d+|/panfs/|jiangm5|icme-r11[abcd]-internal",json.dumps(d)+md) is None)
 npass=sum(1 for c in checks if c["pass"])
 rec={"schema":"icme-r11e-task1-independent-verification-receipt-v1","stage":"ICME-R11E Task 1","created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"status":"PASS" if npass==len(checks) else "FAIL","n_checks":len(checks),"n_pass":npass,"n_fail":len(checks)-npass,"checks":checks,"public_artifact_sha256":{"r11e_verify_task1.py":sha(HERE/"r11e_verify_task1.py"),"R11E_TASK1_SOURCE_AUDIT.json":sha(HERE/"R11E_TASK1_SOURCE_AUDIT.json"),"R11E_TASK1_SOURCE_AUDIT.md":sha(HERE/"R11E_TASK1_SOURCE_AUDIT.md")},"guard":"no neural signal payload used"}
 (HERE/"R11E_TASK1_INDEPENDENT_VERIFICATION_RECEIPT.json").write_text(json.dumps(rec,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"status":rec["status"],"n_pass":npass,"n_checks":len(checks),"failures":[c for c in checks if not c["pass"]]},indent=2))
 if rec["status"]!="PASS": raise SystemExit(2)
if __name__=="__main__": main()

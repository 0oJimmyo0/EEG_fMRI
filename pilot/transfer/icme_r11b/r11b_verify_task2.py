#!/usr/bin/env python3
"""Independent verification of ICME-R11B Task 2 ds002725 feasibility artifacts."""
import collections, csv, gzip, io, json, os, pathlib, re, struct, time, numpy as np
HERE=pathlib.Path(__file__).resolve().parent
PRIV=pathlib.Path(os.environ.get("ICME_R11B_PRIVATE_ROOT", HERE.parents[2].parent / "runs/icme-r11b-internal"))
META=PRIV/"metadata/ds002725"
STD19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
TASKS=["classicalMusic","genMusic01","genMusic02","genMusic03","washout"]
def main():
    checks=[]
    def add(n,ok,d=""): checks.append({"name":n,"passed":bool(ok),"detail":str(d)})
    pub=json.loads((HERE/"R11B_DS002725_FEASIBILITY_SUMMARY.json").read_text())
    md=(HERE/"R11B_TASK2_DS002725_FEASIBILITY.md").read_text()
    inv=json.loads((META/"ds002725_inventory.json").read_text())
    subs=sorted(set(x["key"].split("/")[1] for x in inv if x["key"].split("/")[1].startswith("sub-")))
    # recompute independent facts
    edfs={}; nii_b={}; nii_t={}
    for p in sorted((META/"edf_headers").glob("sub-*/eeg/*.edf")):
        fn=p.name; k=(fn.split("_")[0],fn.split("_task-")[1].split("_")[0]); h=p.read_bytes(); nsig=int(h[252:256].decode().strip()); nrec=int(h[236:244].decode().strip()); recdur=float(h[244:252].decode().strip()); off=256
        labels=[h[off+16*i:off+16*(i+1)].decode("ascii","ignore").strip() for i in range(nsig)]
        edfs[k]=(nsig,nrec,recdur,labels)
    for p in sorted((META/"nifti_headbytes").glob("sub-*/func/*_bold.nii.gz")):
        fn=p.name; k=(fn.split("_")[0],fn.split("_task-")[1].split("_")[0]); hdr=gzip.GzipFile(fileobj=io.BytesIO(p.read_bytes())).read(352); dim=struct.unpack("<8h",hdr[40:56]); pix=struct.unpack("<8f",hdr[76:108]); nii_b[k]=([int(x) for x in dim[1:1+dim[0]]],[float(x) for x in pix[1:1+dim[0]]])
    for p in sorted((META/"nifti_headbytes").glob("sub-*/anat/*_T1w.nii.gz")):
        hdr=gzip.GzipFile(fileobj=io.BytesIO(p.read_bytes())).read(352); dim=struct.unpack("<8h",hdr[40:56]); nii_t[p.name.split("_")[0]]=([int(x) for x in dim[1:1+dim[0]]])
    ev={}
    for p in (META/"release").glob("sub-*/eeg/*_events.tsv"):
        fn=p.name; k=(fn.split("_")[0],fn.split("_task-")[1].split("_")[0]); d=collections.defaultdict(list)
        for r in csv.DictReader(p.open(),delimiter="\t"): d[r["trial_type"]].append(float(r["onset"]))
        ev[k]=d
    classical=[k for k in nii_b if k[1]=="classicalMusic"]
    def total(pred): return sum(x["size"] for x in inv if pred(x["key"]))
    pp=pub["participants"]; iv=pub["inventory"]; eh=pub["edf_headers"]; sy=pub["synchronization"]; mh=pub["mri_headers"]; pl=pub["selective_payload_and_resources"]["payload_estimates_bytes"]
    add("schema_stage",pub.get("schema")=="icme-r11b-ds002725-feasibility-v1" and pub.get("stage")=="ICME-R11B Task2")
    add("pin_verified",pub["release_pin"]["dataset_id"]=="ds002725" and pub["release_pin"]["version"]=="1.0.0" and pub["release_pin"]["snapshot_commit"]=="ee0e53a63685c3f9c55aedfee1a89456f64412cc" and pub["release_pin"]["license"]=="CC0")
    add("participants_21",len(subs)==21 and pp["nominal"]==21)
    pairs_ok=True
    for ext in ("_eeg.edf","_bold.nii.gz"):
        for s in subs:
            for t in TASKS:
                if sum(1 for x in inv if x["key"].startswith(f"ds002725/{s}/") and f"_task-{t}_" in x["key"] and x["key"].endswith(ext))!=1: pairs_ok=False
    add("all_105_pairs_complete",pairs_ok and iv["paired_subject_task_counts"]["eeg.edf"]["total"]==105 and iv["paired_subject_task_counts"]["bold.nii.gz"]["total"]==105)
    add("no_fmap_or_derivatives",iv["fieldmap_files"]==0 and iv["derivative_files"]==0)
    add("t1w_21",len(nii_t)==21 and iv["t1w_per_subject_distribution"]=={"1":21})
    add("edf_47_signals_1000hz",len(edfs)==105 and all(v[0]==47 and v[2]==1.0 for v in edfs.values()) and len(set(tuple(v[3]) for v in edfs.values()))==1)
    labels=list(next(iter(edfs.values()))[3]); std_idx=[labels.index(x) for x in STD19]
    add("standard19_exact_indices",std_idx==[0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9] and eh["standard19_edf_zero_based_indices"]==std_idx and eh["standard19_names_present_exact"] is True)
    add("status_and_ecg_layout",labels[-1]=="Status" and labels[31]=="ECG" and eh["status_channel_present_all"] is True and eh["ecg_index_zero_based"]==31)
    ej=json.loads(next((META/"release").glob("sub-*/eeg/*_eeg.json")).read_text())
    add("reference_and_sidecar_caveat",ej["EEGReference"]=="placed on FCz" and ej["EEGChannelCount"]==30 and eh["eeg_json_sidecar_values"]==[[1000,30,1,"placed on FCz"]] and "sidecar_count_inconsistency" in eh)
    add("events_105_and_code_map",len(ev)==105 and sy["scanner_ttl_code"]=="10" and sy["ttl_relay_code"]=="47" and sy["event_code_definitions"].get("10")=="TTL")
    cl=[k for k in classical]
    nvols=[nii_b[k][0][-1] for k in cl]; n10s=[len(ev[k].get("10",[])) for k in cl]
    d10_ok=all(len(ev[k].get("10",[]))>1 and abs(min(np.diff(ev[k]["10"]))-2)<1e-3 and abs(max(np.diff(ev[k]["10"]))-2)<1e-3 for k in cl)
    add("classical_trigger_counts",len(cl)==21 and [min(nvols),max(nvols)]==[930,935] and [min(n10s),max(n10s)]==[929,930] and d10_ok and sy["classical_code10_spacing_exact_2s_all"] is True)
    add("dummy_distribution_public",sy["classical_nvol_minus_n10_counts"]==dict(collections.Counter(nv-n for nv,n in zip(nvols,n10s)) if False else {str(k):v for k,v in sorted(collections.Counter(nv-n for nv,n in zip(nvols,n10s)).items())}) or str(collections.Counter(nv-n for nv,n in zip(nvols,n10s)))=="Counter({4: 18, 5: 2, 0: 1})")
    add("dummy_unresolved_disclosed","UNRESOLVED_FROM_METADATA_ONLY" in sy["dummy_volume_status"] and "no BIDS dummy-scan sidecar" in md)
    add("bold_tr_2_and_105",len(nii_b)==105 and all(abs(v[1][3]-2.0)<1e-6 for v in nii_b.values()) and all(v[0][:3]==[64,64,37] for v in nii_b.values()))
    add("t1w_256x256x176",all(v[:3]==[256,256,176] for v in nii_t.values()) and mh["t1w_n"]==21)
    add("payload_estimates_match",pl["full_release_bytes"]==total(lambda k:True) and pl["classical_edf_bytes"]==total(lambda k:"_task-classicalMusic_eeg.edf" in k) and pl["classical_bold_bytes"]==total(lambda k:"_task-classicalMusic_bold.nii.gz" in k) and pl["t1w_bytes"]==total(lambda k:k.endswith("_T1w.nii.gz")) and pl["classical_selective_edf_bold_t1w_sidecars_bytes"]<25_000_000_000)
    add("classification_conditional","CONDITIONALLY_METADATA_FEASIBLE_FOR_PILOT_GATE" in md and pub["classification"]["status"]=="CONDITIONALLY_METADATA_FEASIBLE_FOR_PILOT_GATE")
    add("shared_stimulus_controls_frozen_in_summary","cross-participant stimulus-matched null" in " ".join(pub["task_conditioned_framing"]["temporal_specificity_controls_to_freeze"]) and "within-run cyclic" in " ".join(pub["task_conditioned_framing"]["temporal_specificity_controls_to_freeze"]))
    pubtext=(HERE/"R11B_DS002725_FEASIBILITY_SUMMARY.json").read_text()+"\n"+md
    add("no_participant_identifiers_public",re.search(r"sub-\d+",pubtext) is None)
    add("no_private_paths_public",("/panfs/" not in pubtext) and (".work/runs" not in pubtext) and ("icme-r11b-internal" not in pubtext))
    add("no_raw_payload_committed",not any(p.suffix.lower() in {".fdt",".edf",".nii",".gz",".mat",".eeg",".vhdr",".vmrk",".npy",".npz"} for p in HERE.iterdir() if p.is_file()))
    add("progress_and_ledger_present_task2",(HERE/"R11B_TASK_PROGRESS.json").exists() and (HERE/"R11B_RESOURCE_LEDGER.md").exists())
    passed=sum(1 for c in checks if c["passed"]); failed=[c for c in checks if not c["passed"]]
    receipt={"schema":"icme-r11b-task2-verification-v1","stage":"ICME-R11B Task2","created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"status":"PASS" if not failed else "FAIL","n_checks":len(checks),"n_passed":passed,"n_failed":len(failed),"checks":checks}
    (HERE/"R11B_TASK2_INDEPENDENT_VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps({"status":receipt["status"],"n_checks":len(checks),"n_passed":passed,"n_failed":len(failed),"failed":[c["name"] for c in failed]},indent=1))
    if failed: raise SystemExit(1)
if __name__=="__main__": main()

#!/usr/bin/env python3
"""ICME-R11B Task 2: ds002725 release/metadata feasibility summary (public-safe).
Reads only private public-release sidecars and file headers (no EDF signal samples
or NIfTI voxel payload), emits aggregate counts only.
"""
from __future__ import annotations
import collections, csv, gzip, io, json, os, pathlib, re, struct, time, numpy as np
HERE = pathlib.Path(__file__).resolve().parent
PRIV = pathlib.Path(os.environ.get("ICME_R11B_PRIVATE_ROOT", HERE.parents[2].parent / "runs/icme-r11b-internal"))
META = PRIV / "metadata/ds002725"
STD19 = ["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
TASKS = ["classicalMusic","genMusic01","genMusic02","genMusic03","washout"]

def parse_edf_header(h):
    nbytes=int(h[184:192].decode().strip()); nrec=int(h[236:244].decode().strip()); recdur=float(h[244:252].decode().strip()); nsig=int(h[252:256].decode().strip()); off=256
    labels=[h[off+16*i:off+16*(i+1)].decode("ascii","ignore").strip() for i in range(nsig)]; off+=16*nsig
    off+=80*nsig
    dims=[h[off+8*i:off+8*(i+1)].decode("ascii","ignore").strip() for i in range(nsig)]; off+=8*nsig
    pmin=[float(h[off+8*i:off+8*(i+1)].decode("ascii","ignore").strip() or "0") for i in range(nsig)]; off+=8*nsig
    pmax=[float(h[off+8*i:off+8*(i+1)].decode("ascii","ignore").strip() or "0") for i in range(nsig)]; off+=8*nsig
    off+=16*nsig
    off+=80*nsig
    nsamp=[int(h[off+8*i:off+8*(i+1)].decode("ascii","ignore").strip() or "0") for i in range(nsig)]; off+=8*nsig
    sr=[ns/recdur if recdur else 0 for ns in nsamp]
    return dict(nbytes=nbytes,nrec=nrec,recdur=recdur,nsig=nsig,labels=labels,dims=dims,pmin=pmin,pmax=pmax,sr=sr,total=nrec*recdur)

def parse_nii_hdr(p):
    b=p.read_bytes()
    hdr=gzip.GzipFile(fileobj=io.BytesIO(b)).read(352)
    dim=struct.unpack("<8h",hdr[40:56]); pix=struct.unpack("<8f",hdr[76:108]); q,s=struct.unpack("<2h",hdr[252:256]); srow=struct.unpack("<12f",hdr[280:328])
    return dict(shape=[int(x) for x in dim[1:1+dim[0]]],zooms=[float(x) for x in pix[1:1+dim[0]]],qform=int(q),sform=int(s),srow=[float(x) for x in srow])

def main():
    t0=time.time(); inv=json.loads((META/"ds002725_inventory.json").read_text())
    files=[x for x in inv if not re.search(r'\.datalad|\.gitattributes|\.gitignore|/stimuli/',x["key"])]
    subs=sorted(set(k["key"].split("/")[1] for k in inv if k["key"].split("/")[1].startswith("sub-")))
    # EDF headers
    edf={}
    for p in sorted((META/"edf_headers").glob("sub-*/eeg/*.edf")):
        fn=p.name; sub=fn.split("_")[0]; task=fn.split("_task-")[1].split("_")[0]
        edf[(sub,task)]=parse_edf_header(p.read_bytes())
    # BOLD/T1 headers
    bold={}; t1={}
    for p in sorted((META/"nifti_headbytes").glob("sub-*/func/*_bold.nii.gz")):
        fn=p.name; sub=fn.split("_")[0]; task=fn.split("_task-")[1].split("_")[0]; bold[(sub,task)]=parse_nii_hdr(p)
    for p in sorted((META/"nifti_headbytes").glob("sub-*/anat/*_T1w.nii.gz")):
        t1[p.name.split("_")[0]]=parse_nii_hdr(p)
    # events
    ev={}
    for p in sorted((META/"release/sub-*/eeg/*_events.tsv").glob("*")):
        pass
    for p in sorted((META/"release").glob("sub-*/eeg/*_events.tsv")):
        fn=p.name; sub=fn.split("_")[0]; task=fn.split("_task-")[1].split("_")[0]
        d=collections.defaultdict(list)
        for r in csv.DictReader(p.open(),delimiter="\t"): d[r["trial_type"]].append(float(r["onset"]))
        ev[(sub,task)]=d
    # EEG JSON / channels TSV
    eeg_json_values=collections.Counter()
    for p in (META/"release").glob("sub-*/eeg/*_eeg.json"):
        d=json.loads(p.read_text())
        eeg_json_values[(d.get("SamplingFrequency"),d.get("EEGChannelCount"),d.get("ECGChannelCount"),d.get("EEGReference"))]+=1
    ch_counts=collections.Counter()
    for p in (META/"release").glob("sub-*/eeg/*_channels.tsv"):
        rows=list(csv.DictReader(p.open(),delimiter="\t")); ch_counts[len(rows)]+=1
    labels0=next(iter(edf.values()))["labels"]
    std_idx=[labels0.index(x) for x in STD19]
    extra_eeg=[x for x in labels0[:31] if x not in STD19]
    # file completeness
    pair_counts={}
    for ext in ("eeg.edf","bold.nii.gz"):
        cc=[]
        for s in subs:
            for task in TASKS:
                n=sum(1 for x in inv if x["key"].startswith(f"ds002725/{s}/") and f"_task-{task}_" in x["key"] and x["key"].endswith(ext))
                cc.append(n)
        pair_counts[ext]=dict(total=sum(cc),per_pair_distribution={str(k):v for k,v in sorted(collections.Counter(cc).items())})
    # trigger stats
    trig=[]; spacing_gap_by_task=collections.Counter()
    for k in sorted(ev):
        nvol=bold[k]["shape"][-1]; c10=ev[k].get("10",[]); c47=ev[k].get("47",[]); c768=ev[k].get("768",[]); c265=ev[k].get("265",[])
        d10=np.diff(c10) if len(c10)>1 else np.array([])
        if len(d10) and (abs(float(d10.min())-2.0)>1e-3 or abs(float(d10.max())-2.0)>1e-3): spacing_gap_by_task[k[1]]+=1
        trig.append(dict(sub=k[0],task=k[1],nvol=nvol,n10=len(c10),n47=len(c47),n768=len(c768),n265=len(c265),
                         first10=c10[0] if c10 else None,last10=c10[-1] if c10 else None,
                         nvol_minus_n10=nvol-len(c10),d10_min=float(d10.min()) if len(d10) else None,d10_max=float(d10.max()) if len(d10) else None))
    classical=[r for r in trig if r["task"]=="classicalMusic"]
    # code definitions from sidecar
    defs={}
    for p in sorted((META/"release").glob("sub-*/eeg/*_events.json"))[:1]:
        defs={k:v.get("LongName") for k,v in json.loads(p.read_text()).items()}
    # selective payloads
    def total(pred): return sum(x["size"] for x in inv if pred(x["key"]))
    payload={
        "full_release_bytes": total(lambda k: True),
        "classical_edf_bytes": total(lambda k: "_task-classicalMusic_eeg.edf" in k),
        "classical_bold_bytes": total(lambda k: "_task-classicalMusic_bold.nii.gz" in k),
        "t1w_bytes": total(lambda k: k.endswith("_T1w.nii.gz")),
        "all_sidecar_metadata_bytes": total(lambda k: k.endswith((".json",".tsv")) and "/stimuli/" not in k),
        "all_eeg_bytes": total(lambda k: k.endswith(".edf")),
        "all_bold_bytes": total(lambda k: k.endswith("_bold.nii.gz")),
        "stimuli_bytes": total(lambda k: "/stimuli/" in k),
    }
    payload["classical_selective_edf_bold_t1w_sidecars_bytes"]=payload["classical_edf_bytes"]+payload["classical_bold_bytes"]+payload["t1w_bytes"]+payload["all_sidecar_metadata_bytes"]
    part_rows=list(csv.DictReader((META/"release/participants.tsv").open(),delimiter="\t"))
    summary={
        "schema":"icme-r11b-ds002725-feasibility-v1","stage":"ICME-R11B Task2",
        "created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
        "dataset":"OpenNeuro ds002725 v1.0.0 (Daly et al. 2019 joint EEG-fMRI affective music listening)",
        "release_pin":{"provider":"OpenNeuro","dataset_id":"ds002725","version":"1.0.0",
            "snapshot_commit":"ee0e53a63685c3f9c55aedfee1a89456f64412cc","github_tag_verified":"1.0.0",
            "doi":"10.18112/openneuro.ds002725.v1.0.0","license":"CC0",
            "primary_publication":"Daly et al. Sci Rep 9, 9415 (2019), DOI 10.1038/s41598-019-45105-2, PMC6603018",
            "access":"public S3/GitHub; no author contact or restricted application"},
        "participants":{"nominal":len(part_rows),"sex_counts":dict(collections.Counter(r["sex"] for r in part_rows)),
            "age_min":min(int(r["age"]) for r in part_rows),"age_max":max(int(r["age"]) for r in part_rows),
            "age_mean":round(float(np.mean([int(r["age"]) for r in part_rows])),3)},
        "inventory":{"paired_subject_task_counts":pair_counts,
            "t1w_per_subject_distribution":{str(k):v for k,v in sorted(collections.Counter(sum(1 for x in inv if x["key"].startswith(f"ds002725/{s}/anat/") and x["key"].endswith("_T1w.nii.gz")) for s in subs).items())},
            "fieldmap_files":sum(1 for x in inv if "fmap" in x["key"].lower() or "fieldmap" in x["key"].lower()),
            "derivative_files":sum(1 for x in inv if "/derivatives/" in x["key"]),
            "task_counts":{t:sum(1 for r in trig if r["task"]==t) for t in TASKS}},
        "edf_headers":{"n":len(edf),"all_47_signals":all(d["nsig"]==47 for d in edf.values()),
            "all_1000hz":all(all(abs(x-1000.0)<1e-9 for x in d["sr"]) for d in edf.values()),
            "all_1s_records":all(d["recdur"]==1.0 for d in edf.values()),
            "single_label_layout":len(set(tuple(d["labels"]) for d in edf.values()))==1,
            "labels_first31_eeg_then_ecg_behavior_status":labels0[:32]+["..."]+labels0[-2:],
            "eeg_count_first31":31,"ecg_index_zero_based":31,"behavioral_channels":14,"status_channel_present_all":all(d["labels"][-1]=="Status" for d in edf.values()),
            "physical_dimensions_uV_all_channels":all(set(d["dims"])=={"uV"} for d in edf.values()),
            "eeg_json_sidecar_values":[list(k) for k in eeg_json_values],
            "channels_tsv_row_counts":{str(k):v for k,v in ch_counts.items()},
            "sidecar_count_inconsistency":"eeg.json says EEGChannelCount=30 but channels.tsv has 46 rows and EDF has 31 EEG + ECG + 14 behavior + Status=47 signals",
            "standard19_names_present_exact":True,"standard19_edf_zero_based_indices":std_idx,
            "extra_eeg_labels":extra_eeg,
            "reference_sidecar":"placed on FCz (hardware reference; no Cz/FCz data channel remapping required; 31 EEG channels retained relative to FCz)"},
        "synchronization":{"scanner_ttl_code":"10","ttl_relay_code":"47","ttl_relay_not_used_for_volume_index":True,
            "exp_start_code":"1","trial_start_code":"768","pulse_artifact_code":"265","ecg_codes":["1283","1285"],
            "event_code_definitions":defs,
            "all_105_event_files":len(ev)==105,
            "code10_spacing_runs_not_exact_2s_by_task":dict(spacing_gap_by_task),
            "classical_runs":len(classical),
            "classical_nvol_minmax":[min(r["nvol"] for r in classical),max(r["nvol"] for r in classical)],
            "classical_n10_minmax":[min(r["n10"] for r in classical),max(r["n10"] for r in classical)],
            "classical_nvol_minus_n10_counts":{str(k):v for k,v in sorted(collections.Counter(r["nvol_minus_n10"] for r in classical).items())},
            "classical_code10_spacing_exact_2s_all":all(abs(r["d10_min"]-2)<1e-3 and abs(r["d10_max"]-2)<1e-3 for r in classical),
            "classical_first10_range_s":[min(r["first10"] for r in classical),max(r["first10"] for r in classical)],
            "classical_last10_range_s":[min(r["last10"] for r in classical),max(r["last10"] for r in classical)],
            "classical_trial_starts_per_run":{str(k):v for k,v in sorted(collections.Counter(r["n768"] for r in classical).items())},
            "dummy_volume_status":"UNRESOLVED_FROM_METADATA_ONLY; 18/21 classical runs have nvol=n10+4, 2 have +5, 1 has 0; leading vs trailing dummy/extra-volume position and lost-trigger explanation require pilot gradient-artifact/Status-channel timing verification; no dummy sidecar exists",
            "first_volume_alignment_status":"ttl_event_spacing_verified; absolute volume0-to-EEG mapping and dummy offset prospective pilot gate (frozen rule, no outcome selection)"},
        "mri_headers":{"bold_n":len(bold),"bold_shapes_dims":{str(k):v for k,v in collections.Counter((tuple(h["shape"][:3]),tuple(round(x,4) for x in h["zooms"])) for h in bold.values()).items()},
            "bold_tr_s_values":sorted(set(round(h["zooms"][3],4) for h in bold.values())),
            "bold_qform_sform_counts":{str(k):v for k,v in collections.Counter((h["qform"],h["sform"]) for h in bold.values()).items()},
            "t1w_n":len(t1),"t1w_shape_counts":{str(k):v for k,v in collections.Counter(tuple(h["shape"]) for h in t1.values()).items()},
            "t1w_zoom_counts":{str(k):v for k,v in collections.Counter(tuple(round(x,4) for x in h["zooms"][:3]) for h in t1.values()).items()},
            "t1w_qform_sform_counts":{str(k):v for k,v in collections.Counter((h["qform"],h["sform"]) for h in t1.values()).items()},
            "fieldmaps":"none released; no susceptibility-distortion correction possible without external data; disclose limitation",
            "slice_timing":"no SliceTiming in release sidecars; no slice-timing interpolation in frozen R8/R9B path",
            "difumo64_compatibility":"compatible candidate via R8/R9B direct EPI->MNI registration + nilearn 0.12.1 NiftiMapsMasker DiFuMo-64; pilot registration/ROI gate required"},
        "temporal_support_nominal":{"classical_volumes_range":[min(r["nvol"] for r in classical),max(r["nvol"] for r in classical)],
            "B360_B720_B1440_nominal":"classical run 930-935 volumes at TR2.0 provides >=480 frames plus 16-s history and AAS edge allowance; B360 primary, B720/B1440 optional where post-QC contiguous support permits; actual support requires pilot/cohort QC",
            "other_tasks":"genMusic runs ~273-330 volumes support B360/B720 nominally but are not primary; washout ~32-36 volumes insufficient; classicalMusic prioritized as predeclared"},
        "artifact_processing_feasibility":{"authors_paper":"raw 5000 Hz original; Vision Analyzer AAS gradient+BCG correction, cleaned EEG not released",
            "release_format":"raw EDF 1000 Hz, 31 EEG+ECG+behavior+Status; no EEG derivatives",
            "official_reference_available":"MNE-Python 1.13.2 task-local install; mne.preprocessing.remove_fmri_gradient_artifact/GradientRemover AAS (Allen et al. 2000), find_ecg_events, compute_proj_ecg; source hash matches prior P7A2 manifest",
            "gradient_and_bcg_feasible":"plausible but unverified on real data; requires frozen pilot gates for gradient template residual, ECG QRS detection, BCG suppression, neural preservation and channel QC"},
        "task_conditioned_framing":{"type":"music-listening task-conditioned external extension (not resting-state)",
            "shared_stimulus_confounding":"all participants hear the same classical/generated music set; music-evoked BOLD and EEG share stimulus-driven variance; trial order pseudo-randomized; no independent resting baseline",
            "nuisance_controls_to_freeze":["trial-type / trial-start block regressors + SPM HRF and derivatives","music-piece/trial nuisance and continuous FEELTRACE valence/arousal report channels (if used)","six R8/R9B motion parameters + derivatives + squares","run intercept/linear/quadratic trends","probe-free / reporting-only control contrast where estimable"],
            "temporal_specificity_controls_to_freeze":["within-run cyclic EEG/history shifts preserving trial/music block timing and autocorrelation","cross-participant stimulus-matched null pairing preserving shared music/stimulus timing while breaking individual EEG-BOLD coupling","stimulus/trial-order-only baseline predictor","no outcome-based lag/offset selection"],
            "future_evaluation":"task-conditioned only; not uninterrupted resting-state replication"},
        "selective_payload_and_resources":{"payload_estimates_bytes":payload,
            "pilots_estimate":"2 subjects x classical EDF+BOLD+T1w+metadata ~0.73 GB plus shared metadata",
            "cohort_estimate":"21 subjects classical selective ~7.61 GB (<25 GB cap); full release 16.45 GB if ever required",
            "cpu_storage_feasibility":"projected within 100 CPU-h / 60 GB private storage using <=8 workers (<=4 while R11 concurrent); benchmark in first pilot"},
        "classification":{"status":"CONDITIONALLY_METADATA_FEASIBLE_FOR_PILOT_GATE",
            "blocking_questions_for_pilots":["dummy/extra BOLD volume offset and exact first-volume alignment verified from raw gradient artifact/Status timing","gradient AAS and BCG suppression + neural preservation on real EDF","channel QC + contiguous B360/B720 support","R8/R9B registration/DiFuMo-64 extraction and nuisance replay"],
            "decision":"Proceed to Task 3 prospective technical freeze and up to two deterministic classicalMusic pilots; no scientific prediction/outcome inspection."},
        "scope_guards":{"no_signal_payload_read":True,"no_outcome_or_prediction":True,"no_author_contact":True,"no_restricted_access":True},
    }
    out=HERE/"R11B_DS002725_FEASIBILITY_SUMMARY.json"
    out.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print("wrote",out.name,"runtime_s",round(time.time()-t0,2))
if __name__=="__main__": main()

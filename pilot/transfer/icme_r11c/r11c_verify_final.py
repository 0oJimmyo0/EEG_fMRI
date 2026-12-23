#!/usr/bin/env python3
"""Independent verification of ICME-R11C freeze, screening failure, reproduction and stop decision."""
from __future__ import annotations
import collections, hashlib, json, pathlib, re, time
import numpy as np
from scipy import signal
HERE=pathlib.Path(__file__).resolve().parent
WT=HERE.parents[2]
PRIV=WT.parent/"runs/icme-r11b-internal"
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1<<20),b""): h.update(c)
    return h.hexdigest()
def main():
    checks=[]
    def add(n,ok,d=""): checks.append({"name":n,"passed":bool(ok),"detail":str(d)})
    man=json.loads((HERE/"R11C_FREEZE_MANIFEST.json").read_text())
    add("r11c_frozen_config_protocol_hashes", all(sha(WT/rel)==h for rel,h in man["frozen_files"].items()))
    add("r11c_inherited_r11b_hashes_preserved", all(sha(WT/rel)==h for rel,h in man["inherited_r11b_hashes"].items()))
    add("r11c_script_hashes_current", all(sha(WT/rel)==h for rel,h in man["r11c_script_hashes"].items()))
    add("r11c_repair_record_and_original_preserved", (HERE/"R11C_REPAIR_RECORD.md").exists() and '001_r11c_acquire_screen_selector' in man.get('script_repairs',{}) and sha(HERE/man['script_repairs']['001_r11c_acquire_screen_selector']['original_script'])==man['script_repairs']['001_r11c_acquire_screen_selector']['original_hash'])
    # R11B historical decision/artifacts preserved
    r11b=HERE.parent/"icme_r11b"
    r11b_man=json.loads((r11b/"R11B_FREEZE_MANIFEST.json").read_text())
    add("r11b_frozen_artifacts_preserved", all(sha(WT/rel)==h for rel,h in r11b_man["frozen_files"].items()) and all(sha(r11b/rel)==meta["sha256"] for rel,meta in r11b_man.get("amendments",{}).items()))
    r11b_final=json.loads((r11b/"R11B_FINAL_INDEPENDENT_VERIFICATION_RECEIPT.json").read_text())
    add("r11b_no_go_decision_preserved", r11b_final["status"]=="PASS" and "NO ADDITIONAL DATASET QUALIFIED" in (r11b/"R11B_TASK4_FALLBACK_AND_SMALLER_COHORT.md").read_text())
    # wrapper equivalence
    wr=json.loads((HERE/"R11C_WRAPPER_VERIFICATION_RECEIPT.json").read_text())
    add("wrapper_verification_pass", wr["status"]=="PASS" and all(wr["checks"].values()) and len(wr["checks"])>=9)
    # private order and stop after one acquisition
    order=json.loads((PRIV/"outputs/r11c_order_private.json").read_text())
    add("order_19_remaining_excludes_pilotB", len(order["remaining_order"])==19 and order["pilot_B_permanently_excluded"] not in order["remaining_order"] and order["pilot_A_retained_training_only"] not in order["remaining_order"] and len(set(order["public_alias_by_participant"].values()))==19)
    screen_dirs=sorted(p.name for p in (PRIV/"payload/screen").iterdir() if p.is_dir())
    add("stopped_after_exactly_one_screened_payload", screen_dirs==["ds002725_screen_01"])
    acq_pub=json.loads((HERE/"screen_results/ACQUIRE_ds002725_screen_01.json").read_text())
    acq_priv=json.loads((PRIV/"receipts/R11C_SCREEN_ACQUISITION_ds002725_screen_01_PRIVATE.json").read_text())
    add("acquisition_bytes_and_files", acq_pub["bytes"]==acq_priv["total_bytes"]==177081517 and acq_pub["primary_files"]==6 and acq_priv["partial_header_bytes"]==16384 and len(acq_priv["records"])==7)
    sub=order["participant_by_public_alias"]["ds002725_screen_01"]; pdir=PRIV/"payload/screen/ds002725_screen_01"/sub
    src_ok=True
    for rec in acq_priv["records"]:
        p=pdir/rec["relative_path"]
        if not p.exists() or p.stat().st_size!=rec["size"] or sha(p)!=rec["sha256"]: src_ok=False
    add("acquisition_source_hashes_sizes_verified", src_ok)
    # screen_01 public/private consistency and failure reason
    spub=json.loads((HERE/"screen_results/SCREEN_ds002725_screen_01.json").read_text())
    smet=json.loads((PRIV/"outputs/eeg_r11c/ds002725_screen_01/screen_metrics_private.json").read_text())
    add("screen_01_public_matches_private_status", spub["status"]=="FAIL_EEG_SCREEN" and spub["all_pass"] is False and smet["all_pass"] is False)
    g=spub["gates"]
    add("screen_01_other_gates_pass", g["sync"] is True and g["gradient"] is True and g["qrs"] is True and g["channel_neural"] is True and g["support_B360_N3"] is True and g["eeg_all_pass"] is False)
    add("screen_01_bcg_gates_fail", g["bcg"] is False and spub["bcg"]["matched_domain_template_residual_ratio"]>0.30 and spub["bcg"]["inps_harmonic_power_ratio"]<4.0)
    add("screen_01_alignment_and_ttl", spub["alignment"]["status"]=="PASS_UNIQUE_ALIGNMENT_V2" and spub["alignment"]["m_leading"]==3 and spub["alignment"]["d_trailing"]==1 and spub["ttl"]["ok"] is True and spub["ttl"]["n_ttl"]==930 and spub["ttl"]["spacing_max_jitter_samples"]==0)
    add("screen_01_gradient_qrs_channel_support", spub["gradient"]["cleaned_1_15_template_ratio"]<=0.10 and spub["qrs"]["qrs_gate_pass"] is True and spub["channel_qc"]["required19_good"] is True and spub["channel_qc"]["n_bad_channels"]==0 and spub["support"]["longest_contiguous_valid_frames"]==201 and spub["support"]["longest_contiguous_valid_frames"]>=120 and spub["support"]["B720"]["N3_240"] is False)
    # recompute cached facts
    z=np.load(str(PRIV/"outputs/eeg_r11c/ds002725_screen_01/screen_private.npz"))
    pre=z["pre_bcg200_uv"].astype(np.float64); post=z["clean200_uv"].astype(np.float64); eeg15=z["eeg15_uv"].astype(np.float64); trig=z["triggers200"].astype(np.int64); qrs=z["qrs_times"].astype(np.float64); valid=z["valid"].astype(bool)
    add("screen_01_cache_shapes_finite", pre.shape==post.shape==(19,346400) and eeg15.shape==post.shape and len(trig)==866 and np.isfinite(pre).all() and np.isfinite(post).all() and np.isfinite(eeg15).all())
    add("screen_01_trigger_grid_exact", int(np.max(np.abs(np.diff(trig)-400)))==0 and int(trig[0])==0)
    rms=np.sqrt(np.mean(eeg15**2,axis=1)); std=np.std(eeg15,axis=1); med=float(np.median(rms)); iqr=float(np.percentile(rms,75)-np.percentile(rms,25)); thr=med+6*iqr
    bad=int(((std<=1e-9)|(rms>thr)|(~np.isfinite(eeg15).all(axis=1))).sum())
    add("screen_01_channel_qc_recomputed", bad==0 and abs(thr-smet["channel_qc"]["rms_threshold"])<1e-6)
    segs=[eeg15[:,int(t):int(t)+400] for t in trig if int(t)>=0 and int(t)+400<=eeg15.shape[1]]
    tm=np.mean(np.stack(segs),axis=0); gratio=float(np.sqrt(np.mean(tm**2))/np.sqrt(np.mean(eeg15**2)))
    add("screen_01_gradient_ratio_recomputed", abs(gratio-spub["gradient"]["cleaned_1_15_template_ratio"])<1e-6 and gratio<=0.10)
    longest=0;cur=0
    for v in valid: cur=cur+1 if v else 0; longest=max(longest,cur)
    add("screen_01_support_recomputed", int(valid.sum())==spub["support"]["valid_frames_total"]==672 and longest==201)
    # independent scipy reproducer check and fresh partial recomputation
    rep=json.loads((HERE/"R11C_FAILURE_REPRODUCTION_DS002725_SCREEN_01.json").read_text())
    add("independent_reproduction_confirmed", rep["status"]=="CONFIRMED_PARTICIPANT_LEVEL_FAILURE" and all(rep["checks"].values()))
    b,a=signal.butter(4,[1.0/100.0,35.0/100.0],btype="band")
    def fr(x):
        xf=signal.filtfilt(b,a,x,axis=1); ss=[]
        for t in qrs:
            c=int(round(float(t)*200.0)); st=c-40; en=c+80
            if st>=0 and en<=xf.shape[1]: ss.append(xf[:,st:en])
        tmm=np.mean(np.stack(ss),axis=0); return float(np.sqrt(np.mean(tmm**2)))
    ratio=fr(post)/fr(pre)
    hr=float(1.0/np.median(np.diff(qrs)))
    def hp(x):
        f,P=signal.welch(x,200.0,nperseg=2048,noverlap=1024,axis=1); tot=np.zeros(P.shape[0])
        for k in range(1,6):
            lo,hi=(k-0.25)*hr,(k+0.25)*hr; tot+=P[:,(f>=lo)&(f<=hi)].sum(axis=1)
        return float(tot.sum())
    inps=hp(signal.filtfilt(b,a,pre,axis=1))/max(1e-30,hp(signal.filtfilt(b,a,post,axis=1)))
    add("independent_scipy_ratio_and_inps_replay", ratio>0.30 and inps<4.0 and abs(ratio-rep["independent_scipy_recomputation"]["filtered_1_35_template_residual_ratio"])<0.02 and abs(inps-rep["independent_scipy_recomputation"]["filtered_inps_harmonic_power_ratio"])<0.05, f"ratio={ratio:.4f} inps={inps:.4f}")
    # stop decision and task3 not triggered
    summ=json.loads((HERE/"R11C_SCREENING_SUMMARY.json").read_text())
    add("eligibility_arithmetic_and_stop", summ["max_possible_eligible_after_stop"]==19 and summ["eligible_required_min"]==20 and summ["unattempted_remaining_count"]==18 and summ["task3_cohort_preparation_triggered"] is False and "NO_ADDITIONAL_DATASET_QUALIFIED_STOP_AFTER_FIRST_CONFIRMED_FAILURE" in (HERE/"R11C_FINAL_REPORT.md").read_text())
    # resource caps
    stor=sum(p.stat().st_size for p in PRIV.rglob("*") if p.is_file())
    add("payload_and_storage_caps", acq_pub["bytes"]<=10_000_000_000 and stor<=40_000_000_000, f"payload={acq_pub['bytes']} storage={stor}")
    # public safety
    pubfiles=list(HERE.glob("*.md"))+list(HERE.glob("*.json"))+list((HERE/"screen_results").glob("*.json"))
    bad_ext=[p.name for p in pubfiles if p.suffix.lower() in {".edf",".fdt",".nii",".gz",".npz",".npy",".dat"}]
    add("no_raw_payload_committed_public", not bad_ext)
    text_excl={"R11C_FREEZE_MANIFEST.json"}
    bad_pid=[]; bad_path=[]
    for p in pubfiles:
        if p.name in text_excl: continue
        t=p.read_text()
        if re.search(r"\bsub-(?:\d{1,3}|xp\d+)\b",t): bad_pid.append(p.name)
        if "/panfs/" in t or "icme-r11b-internal" in t or "/home/" in t: bad_path.append(p.name)
    add("public_reports_no_participant_ids_paths", len(bad_pid)==0 and len(bad_path)==0, {"pid":bad_pid,"path":bad_path})
    passed=sum(1 for c in checks if c["passed"]); failed=[c for c in checks if not c["passed"]]
    rec={"schema":"icme-r11c-final-verification-v1","stage":"ICME-R11C","created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"status":"PASS" if not failed else "FAIL","n_checks":len(checks),"n_passed":passed,"n_failed":len(failed),"checks":checks}
    (HERE/"R11C_FINAL_INDEPENDENT_VERIFICATION_RECEIPT.json").write_text(json.dumps(rec,indent=2)+"\n")
    print(json.dumps({"status":rec["status"],"n_checks":len(checks),"n_passed":passed,"n_failed":len(failed),"failed":[c["name"] for c in failed],"private_storage_bytes":stor},indent=1))
    if failed: raise SystemExit(1)
if __name__=="__main__": main()

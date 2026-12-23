#!/usr/bin/env python3
"""Independent verification of ICME-R11B final qualification/fallback artifacts.
Recomputes facts from private payload/metadata/caches and checks public-safe files.
"""
from __future__ import annotations
import collections, gzip, hashlib, io, json, os, pathlib, re, struct, time
import numpy as np, nibabel as nib
HERE=pathlib.Path(__file__).resolve().parent
WT=HERE.parents[2]
PRIV=pathlib.Path(os.environ.get("ICME_R11B_PRIVATE_ROOT", WT.parent/"runs/icme-r11b-internal"))
STD19=["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1<<20),b""): h.update(c)
    return h.hexdigest()
def main():
    checks=[]
    def add(name,ok,detail=""):
        checks.append({"name":name,"passed":bool(ok),"detail":str(detail)})
    # freeze manifest integrity
    man=json.loads((HERE/"R11B_FREEZE_MANIFEST.json").read_text())
    add("frozen_protocol_config_hashes_intact", all(sha(WT/rel)==h for rel,h in man["frozen_files"].items()))
    add("amendment_v1_v2_hashes_intact", all(sha(HERE/rel)==meta["sha256"] for rel,meta in man.get("amendments",{}).items()))
    add("amendments_present", (HERE/"R11B_PROTOCOL_AMENDMENT_V1.md").exists() and (HERE/"R11B_PROTOCOL_AMENDMENT_V2.md").exists())
    # synthetic qualification
    syn=json.loads((HERE/"R11B_SYNTHETIC_QUALIFICATION_RESULTS.json").read_text())
    add("synthetic_qualification_pass_2_fixtures", syn["status"]=="PASS" and len(syn["fixtures"])==2 and all(f.get("ok") for f in syn["fixtures"]))
    av2=json.loads((HERE/"R11B_AMENDMENT_V2_ALIGNMENT_SYNTHETIC_CHECK.json").read_text())
    add("amendment_v2_alignment_synthetic_pass", av2.get("pass") is True and av2["result"]["m_leading"]==3 and av2["result"]["d_trailing"]==1)
    # acquisition receipt and private pilot payload integrity
    acq=json.loads((PRIV/"receipts/R11B_PILOTS_ACQUISITION_PRIVATE.json").read_text())
    add("pilot_acquisition_two_aliases_8_files_each", len(acq["by_alias"])==2 and all(v["n_files"]==8 for v in acq["by_alias"].values()) and acq["total_bytes"]==714095428)
    add("pilot_public_acquisition_summary_matches", json.loads((HERE/"R11B_PILOTS_ACQUISITION_SUMMARY.json").read_text())["total_bytes"]==acq["total_bytes"] and "8/alias" in json.loads((HERE/"R11B_PILOTS_ACQUISITION_SUMMARY.json").read_text())["checks"])
    # verify payload sha/size for private pilot records
    payload_ok=True; n_payload_checked=0
    for block in acq["files"]:
        alias=block["alias"]
        for rec in block["records"]:
            sub=next(p.name for p in (PRIV/"payload/pilots"/alias).iterdir() if p.is_dir())
            p=PRIV/"payload/pilots"/alias/sub/rec["relative_path"]
            if not p.exists() or p.stat().st_size!=rec["size"] or sha(p)!=rec["sha256"]:
                payload_ok=False
            n_payload_checked+=1
    add("private_pilot_payload_hashes_sizes_verified", payload_ok and n_payload_checked==16, n_payload_checked)
    # EEG pilot results
    metA=json.loads((PRIV/"outputs/eeg/ds002725_pilot_A/eeg_stage_metrics_private.json").read_text())
    metB=json.loads((PRIV/"outputs/eeg/ds002725_pilot_B/eeg_stage_metrics_private.json").read_text())
    pubA=json.loads((HERE/"pilot_results/EEG_STAGE_ds002725_pilot_A.json").read_text())
    pubB=json.loads((HERE/"pilot_results/EEG_STAGE_ds002725_pilot_B.json").read_text())
    v1fail=json.loads((HERE/"pilot_results/EEG_STAGE_ds002725_pilot_A_V1_ALIGNMENT_FAILED.json").read_text())
    add("failed_v1_alignment_evidence_preserved", v1fail["status"]=="FAIL_METADATA_OR_ALIGNMENT" and v1fail["alignment"]["status"]=="FAIL_ALIGNMENT_AMBIGUOUS_OR_INCONSISTENT")
    add("pilot_A_alignment_v2_m3_d4", metA["alignment"]["ok"] and metA["alignment"]["m_leading"]==3 and metA["alignment"]["d_trailing"]==1 and metA["alignment_v1_failed_diagnostic"]["status"]=="FAIL_ALIGNMENT_AMBIGUOUS_OR_INCONSISTENT")
    add("pilot_B_alignment_v2_m3_d4", metB["alignment"]["ok"] and metB["alignment"]["m_leading"]==3 and metB["alignment"]["d_trailing"]==1)
    add("pilot_A_public_pass", pubA["status"]=="PASS_EEG_STAGE" and all(pubA["gates"].values()))
    add("pilot_B_public_fail", pubB["status"]=="FAIL_EEG_GATES" and pubB["gates"]["bcg"] is False and pubB["gates"]["channel_neural"] is False and pubB["gates"]["eeg_all_pass"] is False)
    add("pilot_A_private_gates_pass", metA["gates"]["eeg_all_pass"] is True and all(metA["gates"].values()))
    add("pilot_B_private_gates_fail", metB["gates"]["eeg_all_pass"] is False and metB["gates"]["bcg"] is False and metB["gates"]["channel_neural"] is False and metB["bcg"]["inps_harmonic_power_ratio"]<4.0 and metB["channel_qc"]["n_bad_channels"]==1)
    # recompute from saved cleaned arrays for pilots
    for alias,met,pub in [("ds002725_pilot_A",metA,pubA),("ds002725_pilot_B",metB,pubB)]:
        z=np.load(str(PRIV/"outputs/eeg"/alias/"eeg_processed_private.npz"))
        eeg15=z["eeg15_uv"].astype(np.float64); eeg=z["eeg200_uv"].astype(np.float64); trig=z["triggers200"].astype(np.int64)
        add(f"{alias}_cached_shapes_finite", eeg.shape[0]==19 and eeg15.shape==eeg.shape and np.isfinite(eeg).all() and np.isfinite(eeg15).all() and len(trig)==866)
        add(f"{alias}_trigger_grid_exact", int(np.max(np.abs(np.diff(trig)-400)))==0 and int(trig[0])==0)
        # recompute gradient template ratio from cache
        segs=[eeg15[:,int(t):int(t)+400] for t in trig if int(t)>=0 and int(t)+400<=eeg15.shape[1]]
        tm=np.mean(np.stack(segs),axis=0); ratio=float(np.sqrt(np.mean(tm**2))/np.sqrt(np.mean(eeg15**2)))
        add(f"{alias}_gradient_template_ratio_match", abs(ratio-met["gradient"]["cleaned_1_15_template"]["ratio"])<1e-6 and ratio<=0.10, round(ratio,6))
        # recompute channel QC stats
        rms=np.sqrt(np.mean(eeg15**2,axis=1)); std=np.std(eeg15,axis=1)
        med=float(np.median(rms)); iqr=float(np.percentile(rms,75)-np.percentile(rms,25)); thr=med+6*iqr
        bad=int(((std<=1e-9)|(rms>thr)|(~np.isfinite(eeg15).all(axis=1))).sum())
        add(f"{alias}_channel_qc_recomputed", bad==met["channel_qc"]["n_bad_channels"] and abs(thr-met["channel_qc"]["rms_threshold"])<1e-6, f"bad={bad}")
        if alias.endswith("pilot_B"):
            add("pilot_B_bad_channel_Pz_confirmed", bad==1 and int(np.argmax(rms))==14 and float(rms.max())>thr and met["channel_qc"]["required19_good"] is False)
    add("pilot_A_bcg_qrs_pass", metA["gates"]["qrs"] and metA["gates"]["bcg"] and metA["qrs"]["n_retained"]==1897 and metA["bcg"]["matched_domain_template_residual_ratio"]<=0.30 and metA["bcg"]["inps_harmonic_power_ratio"]>=4.0)
    add("pilot_B_qrs_run_present", metB["qrs"]["n_retained"]==1606 and metB["qrs"]["n_dropped_refractory"]==57 and metB["qrs"]["qrs_gate_pass"] is True)
    # spatial pilot A outputs/cache
    sp_met=json.loads((PRIV/"outputs/spatial/ds002725_pilot_A/spatial_metrics_private.json").read_text())
    sp_pub=json.loads((HERE/"pilot_results/SPATIAL_STAGE_ds002725_pilot_A.json").read_text())
    add("spatial_A_all_pass", sp_met["all_pass"] is True and sp_pub["all_pass"] is True)
    add("spatial_A_motion_reg_roi_pass", all(sp_met["motion_qc"]["checks"].values()) and all(sp_met["registration_qc"]["checks"].values()) and sp_met["independent_ls_recompute"]["status"]=="verified")
    add("spatial_A_reporting_repaired", sp_met["n_volumes_analyzed"]==930 and sp_met["n_interior_frames"]==866 and sp_met["analyzed_bold_start"]==3 and sp_pub["n_volumes_analyzed"]==930 and sp_pub["n_interior_frames"]==866 and sp_pub["analyzed_bold_volume_range"]==[3,932] and "reporting_repair" in sp_pub)
    cache=PRIV/"analysis_ready/ds002725_pilot_A"
    add("spatial_A_cache_files_present", all((cache/f).exists() for f in ["eeg200_19ch_uv_private.npy","eeg15_19ch_filtered_private.npy","behavior200_private.npy","behavior_names_private.json","motion_params_private.npy","motion_transforms_private.npz","support_masks_private.npz","bold_maskvoxels_private.npy","difumo64_targets_raw_private.npy","nuisance_matrix_private.npy","difumo64_targets_resid_private.npy"]))
    mp=np.load(str(cache/"motion_params_private.npy")); Y=np.load(str(cache/"difumo64_targets_raw_private.npy")); Yr=np.load(str(cache/"difumo64_targets_resid_private.npy")); N=np.load(str(cache/"nuisance_matrix_private.npy")); sm=np.load(str(cache/"support_masks_private.npz")); Ym=np.load(str(cache/"bold_maskvoxels_private.npy")); eeg200c=np.load(str(cache/"eeg200_19ch_uv_private.npy"))
    add("spatial_A_cache_shapes", mp.shape==(930,6) and Y.shape==(866,64) and Yr.shape==(866,64) and N.shape==(866,55) and sm["valid"].shape==(866,) and Ym.shape==(131238,866) and eeg200c.shape==(19,346400))
    add("spatial_A_cache_finite_zero_variance", np.isfinite(mp).all() and np.isfinite(Y).all() and np.isfinite(Yr).all() and np.isfinite(N).all() and np.isfinite(Ym).all() and np.isfinite(eeg200c).all() and int((np.std(Y,axis=0)==0).sum())==0)
    valid=sm["valid"].astype(bool)
    # longest contiguous valid
    longest=0; cur=0
    for v in valid:
        cur=cur+1 if v else 0; longest=max(longest,cur)
    add("spatial_A_support_recomputed", int(valid.sum())==sp_met["support_qc"]["primary"]["valid_frames_total"] and longest==sp_met["support_qc"]["primary"]["longest_contiguous_valid_frames"] and longest>=120 and longest>=240 and longest<480, f"longest={longest}")
    add("spatial_A_support_gate_budgets", sp_met["support_qc"]["primary"]["B360"]["N3_120"] is True and sp_met["support_qc"]["primary"]["B720"]["N3_240"] is True and sp_met["support_qc"]["primary"]["B1440"]["N3_480"] is False)
    # independent nuisance OLS replay
    beta,_,rank,sv=np.linalg.lstsq(N,Y.astype(np.float64),rcond=None)
    Yrr=Y.astype(np.float64)-N@beta
    closure=float(np.max(np.abs(Yrr-Yr.astype(np.float64))))
    add("spatial_A_nuisance_ols_replay", np.isfinite(Yrr).all() and rank==sp_met["nuisance_info"]["rank"] and closure<1e-2, f"rank={rank} closure={closure:.3e}")
    # independent direct LS replay from saved mask-voxel matrix and atlas union mask
    atlas_p=WT.parent/"runs/p4-external-validation/assets/difumo/difumo_atlases/64/2mm/maps.nii.gz"
    atlas=nib.load(str(atlas_p)).get_fdata(dtype=np.float32)
    mask=atlas.max(axis=3)>1e-6
    idx=np.where(mask); bbox=[[int(idx[d].min()),int(idx[d].max())] for d in range(3)]
    sub_atlas=atlas[bbox[0][0]:bbox[0][1]+1,bbox[1][0]:bbox[1][1]+1,bbox[2][0]:bbox[2][1]+1,:]
    sub_mask=mask[bbox[0][0]:bbox[0][1]+1,bbox[1][0]:bbox[1][1]+1,bbox[2][0]:bbox[2][1]+1]
    Md=sub_atlas[sub_mask].reshape(-1,64).astype(np.float64)
    # normal-equation direct least squares equivalent to pinv(Md)@Ym
    X=np.linalg.solve(Md.T@Md, Md.T@Ym.astype(np.float64)).T
    rel=float(np.linalg.norm(X-Y.astype(np.float64))/max(1e-12,np.linalg.norm(X)))
    maxabs=float(np.max(np.abs(X-Y.astype(np.float64))))
    add("spatial_A_independent_ls_replay", Md.shape[0]==Ym.shape[0] and np.isfinite(X).all() and rel<=1e-4 and maxabs<=1e-3*max(1.0,float(np.max(np.abs(Y)))), f"rel={rel:.3e} maxabs={maxabs:.3f}")
    # ds002338 fallback metadata facts
    d338=json.loads((HERE/"R11B_DS002338_SMALLER_COHORT_FEASIBILITY.json").read_text())
    inv338=json.loads((PRIV/"metadata/ds002338/ds002338_inventory.json").read_text())
    subs338=sorted(set(x["key"].split("/")[1] for x in inv338 if x["key"].split("/")[1].startswith("sub-")))
    add("ds002338_public_counts_match", len(subs338)==17 and d338["participants"]["with_data_in_release"]==17 and d338["inventory"]["raw_eeg_runs"]==sum(1 for x in inv338 if x["key"].endswith("_eeg.eeg"))==85 and d338["inventory"]["bold_runs"]==sum(1 for x in inv338 if x["key"].endswith("_bold.nii.gz"))==85 and d338["inventory"]["eeg_pp_derivative_vhdr"]==sum(1 for x in inv338 if x["key"].endswith("_eeg_pp.vhdr"))==84)
    add("ds002338_smaller_cohort_classification", d338["qualification_assessment"]["classification"]=="SMALLER_COHORT_FEASIBILITY_ONLY_NOT_PRIMARY_QUALIFIED" and d338["qualification_assessment"]["primary_20_eligible_target"]=="FAIL_NOMINAL_17_LT_20" and "17<20" in (HERE/"R11B_TASK4_FALLBACK_AND_SMALLER_COHORT.md").read_text())
    add("final_no_dataset_qualified_decision", "NO ADDITIONAL DATASET QUALIFIED" in (HERE/"R11B_TASK4_FALLBACK_AND_SMALLER_COHORT.md").read_text() and "STOP after ICME-R11B" in (HERE/"R11B_TASK4_FALLBACK_AND_SMALLER_COHORT.md").read_text())
    # public safety
    pubfiles=[p for p in HERE.iterdir() if p.is_file()]
    add("no_raw_payload_extensions_public", not any(p.suffix.lower() in {".edf",".fdt",".nii",".gz",".npz",".npy",".mat",".eeg",".vhdr",".vmrk",".dat"} for p in pubfiles))
    text_files=[p for p in HERE.iterdir() if p.is_file() and p.suffix in (".md",".json") and p.name!="R11B_FREEZE_MANIFEST.json"]
    bad_pid=[]; bad_path=[]
    for p in text_files:
        t=p.read_text()
        if re.search(r"\bsub-(?:\d{1,3}|xp\d+)\b", t): bad_pid.append(p.name)
        if "/panfs/" in t or "icme-r11b-internal" in t or "/home/" in t: bad_path.append(p.name)
    add("public_reports_no_participant_ids", len(bad_pid)==0, bad_pid)
    add("public_reports_no_private_paths", len(bad_path)==0, bad_path)
    add("public_reports_no_credentials", all(not re.search(r"password|secret|token|api_key", p.read_text(), flags=re.I) for p in text_files))
    # resources private storage
    stor=sum(p.stat().st_size for p in PRIV.rglob("*") if p.is_file())
    add("private_storage_under_60gb", stor<60_000_000_000, stor)
    add("pilot_payload_under_25gb", acq["total_bytes"]<25_000_000_000, acq["total_bytes"])
    passed=sum(1 for c in checks if c["passed"]); failed=[c for c in checks if not c["passed"]]
    receipt={"schema":"icme-r11b-final-verification-v1","stage":"ICME-R11B","created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
             "status":"PASS" if not failed else "FAIL","n_checks":len(checks),"n_passed":passed,"n_failed":len(failed),"checks":checks}
    (HERE/"R11B_FINAL_INDEPENDENT_VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps({"status":receipt["status"],"n_checks":len(checks),"n_passed":passed,"n_failed":len(failed),"failed":[c["name"] for c in failed],"private_storage_bytes":stor},indent=1))
    if failed: raise SystemExit(1)
if __name__=="__main__": main()

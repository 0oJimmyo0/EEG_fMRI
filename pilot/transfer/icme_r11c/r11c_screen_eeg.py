#!/usr/bin/env python3
"""ICME-R11C Task2 sequential low-cost EEG screening using R11B frozen primitives.
Identical processing/thresholds to R11B EEG stage + support/contamination gate.
"""
from __future__ import annotations
import argparse, collections, csv, gzip, io, json, os, pathlib, struct, sys, time
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1"); os.environ.setdefault("NUMEXPR_NUM_THREADS","1")
import numpy as np, mne
from nilearn.glm.first_level import spm_hrf
HERE=pathlib.Path(__file__).resolve().parent
WT=HERE.parents[2]
PRIV=pathlib.Path(os.environ.get("ICME_R11C_PRIVATE_ROOT", WT.parent/"runs/icme-r11b-internal"))
sys.path.insert(0,str(HERE.parent/"icme_r11b"))
from r11b_common import STD19, STD_IDX, check_freeze
from r11b_eeg_lib import (parse_events_ttl, edge_dummy_alignment_v2, aas_crop_resample,
                          qrs_detect_bcg_correct, frac_template_ratio, bcg_metrics, channel_qc)
mne.set_log_level("ERROR")

def parse_edf_dims(p):
    h=open(p,"rb").read(12288); nsig=int(h[252:256].decode().strip()); off=256+16*nsig+80*nsig
    return [h[off+8*i:off+8*(i+1)].decode("ascii","ignore").strip() for i in range(nsig)]

def bold_dims_from_paths(pdir):
    full=next(pdir.rglob("*_task-classicalMusic_bold.nii.gz"),None)
    head=next(pdir.rglob("*_task-classicalMusic_bold.nii.gz.head*"),None)
    if full is not None:
        with gzip.open(full,"rb") as f: hdr=f.read(352)
    elif head is not None:
        hdr=gzip.GzipFile(fileobj=io.BytesIO(head.read_bytes())).read(352)
    else:
        # metadata/headers fallback from inventory header cache by participant path not used for screening results
        raise RuntimeError("no BOLD header or full BOLD for nvol")
    dim=struct.unpack("<8h",hdr[40:56])
    return [int(x) for x in dim[1:1+dim[0]]]

def support_record(valid):
    longest=0; cur=0; best=None; start=None; total=int(valid.sum())
    for k,v in enumerate(valid):
        if v:
            if cur==0: start=k
            cur+=1
            if cur>longest: longest=cur; best=[start,k]
        else: cur=0
    return {"n_frames_total":int(len(valid)),"valid_frames_total":total,
            "longest_contiguous_valid_frames":int(longest),
            "longest_contiguous_valid_span_inclusive":best,
            "B360":{"N3_120":bool(longest>=120),"N6_60":bool(longest>=60),"N9_40":bool(longest>=40)},
            "B720":{"N3_240":bool(longest>=240),"N6_120":bool(longest>=120),"N9_80":bool(longest>=80)},
            "B1440":{"N3_480":bool(longest>=480),"N6_240":bool(longest>=240),"N9_160":bool(longest>=160)}}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--alias",required=True); ap.add_argument("--pilot-a-wrapper-check",action="store_true")
    args=ap.parse_args(); alias=args.alias; t0=time.time()
    cfg,man=check_freeze()  # verifies R11B frozen config/protocol/amendments intact
    r11c=json.loads((HERE/"R11C_FROZEN_CONFIG.json").read_text())
    order=json.loads((PRIV/"outputs/r11c_order_private.json").read_text())
    if args.pilot_a_wrapper_check:
        sub=order["pilot_A_retained_training_only"]; pdir=PRIV/"payload/pilots/ds002725_pilot_A"/sub
        pos="pilot_A_wrapper_check"
    else:
        if alias not in order["participant_by_public_alias"]: raise SystemExit("unknown alias")
        sub=order["participant_by_public_alias"][alias]; pos=order["public_alias_by_participant"][sub]
        pdir=PRIV/"payload/screen"/alias/sub
    if not pdir.exists(): raise RuntimeError("payload dir missing")
    edfp=next(pdir.rglob("*_task-classicalMusic_eeg.edf")); evp=next(pdir.rglob("*_task-classicalMusic_events.tsv"))
    evjp=next(pdir.rglob("*_task-classicalMusic_events.json")); ejp=next(pdir.rglob("*_task-classicalMusic_eeg.json"))
    chp=next(pdir.rglob("*_task-classicalMusic_channels.tsv"))
    raw=mne.io.read_raw_edf(str(edfp),preload=True,verbose="ERROR")
    edf_dims=parse_edf_dims(edfp); ch_rows=list(csv.DictReader(chp.open(encoding="utf-8-sig"),delimiter="\t")); tsv_names=[r["name"] for r in ch_rows]
    expected_eeg31=["Fp1","Fp2","F3","F4","C3","C4","P3","P4","O1","O2","F7","F8","T7","T8","P7","P8","Fz","Cz","Pz","Oz","FC1","FC2","CP1","CP2","FC5","FC6","CP5","CP6","TP9","TP10","POz"]
    dims4=bold_dims_from_paths(pdir); bold_nvol=int(dims4[3])
    checks={"edf_47_channels":bool(len(raw.ch_names)==47),"sfreq_1000":bool(abs(float(raw.info["sfreq"])-1000.0)<1e-9),
            "edf_first31_labels_match":bool(raw.ch_names[:31]==expected_eeg31),"edf_ecg_at_31":bool(raw.ch_names[31]=="ECG"),
            "edf_status_last":bool(raw.ch_names[-1]=="Status"),"physical_units_all_uV":bool(len(edf_dims)==47 and all(d=="uV" for d in edf_dims)),
            "channels_tsv_46":bool(len(tsv_names)==46),"standard19_indices_exact":bool([raw.ch_names.index(x) for x in STD19]==STD_IDX),
            "bold_header_shape_64_64_37":bool(dims4[:3]==[64,64,37]),
            "n_times_consistent":bool(raw.n_times==int(round(float(open(edfp,"rb").read(12288)[236:244].decode().strip())*1000.0)))}
    data_uv=raw.get_data()*1e6
    if not np.isfinite(data_uv).all(): raise RuntimeError("nonfinite EDF")
    ttl=parse_events_ttl(evp,raw.n_times/float(raw.info["sfreq"]),cfg)
    raw_std19=data_uv[STD_IDX,:]
    align=edge_dummy_alignment_v2(raw_std19,float(raw.info["sfreq"]),ttl["trigger_samples"],bold_nvol,cfg)
    outdir=PRIV/"outputs/eeg_r11c"/alias; outdir.mkdir(parents=True,exist_ok=True)
    met={"schema":"r11c-screen-eeg-private-v1","alias":alias,"public_position":pos,"created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
         "bold_nvol":bold_nvol,"edf_checks":checks,"ttl":{k:v for k,v in ttl.items() if k!="trigger_samples"},"alignment":align,"wall_start":t0}
    if not (all(checks.values()) and ttl["ok"] and align.get("ok")):
        met["all_pass"]=False; met["failure_stage"]="source_or_alignment"; met["wall_seconds"]=time.time()-t0
        (outdir/"screen_metrics_private.json").write_text(json.dumps(met,indent=2,default=str)+"\n")
        pub={"alias":alias,"public_position":pos,"status":"FAIL_SOURCE_OR_ALIGNMENT","checks":checks,"ttl":met["ttl"],
             "alignment":{k:align.get(k) for k in ["ok","status","d","n_ttl","bold_nvol","m_leading","d_trailing","passing_hypotheses","leading_slots"]},"all_pass":False}
        if not args.pilot_a_wrapper_check:
            (HERE/"screen_results"/f"SCREEN_{alias}.json").write_text(json.dumps(pub,indent=2,sort_keys=True)+"\n")
        print(json.dumps(pub,indent=1,default=str)); return 2 if not args.pilot_a_wrapper_check else 1
    m=int(align["m_leading"]); n10=int(align["n_ttl"])
    out46,trig200,trig_rel_s,aas_meta=aas_crop_resample(data_uv[:46,:],1000.0,ttl["trigger_samples"],cfg,
                                                        ch_names=list(raw.ch_names[:46]),ch_types=["eeg"]*31+["ecg"]+["misc"]*14)
    bcg_out,qrs_meta=qrs_detect_bcg_correct(out46[:32],200.0,cfg,ch_names=list(raw.ch_names[:32]),
                                            ch_types=["eeg"]*31+["ecg"],ecg_name="ECG")
    if bcg_out is None:
        met["all_pass"]=False; met["failure_stage"]="qrs_bcg_runtime"; met["qrs_error"]=qrs_meta.get("error"); met["wall_seconds"]=time.time()-t0
        (outdir/"screen_metrics_private.json").write_text(json.dumps(met,indent=2,default=str)+"\n")
        pub={"alias":alias,"public_position":pos,"status":"FAIL_IMPLEMENTATION_RUNTIME","error":qrs_meta.get("error"),"all_pass":False}
        if not args.pilot_a_wrapper_check: (HERE/"screen_results"/f"SCREEN_{alias}.json").write_text(json.dumps(pub,indent=2,sort_keys=True)+"\n")
        print(json.dumps(pub,indent=1)); return 2 if not args.pilot_a_wrapper_check else 1
    corrected_eeg31=bcg_out["corrected_eeg_uv"]; clean200=corrected_eeg31[STD_IDX,:].astype(np.float64)
    raw_bcg_std19=bcg_out["raw_eeg_uv"][STD_IDX,:].astype(np.float64)
    qc=channel_qc(clean200,200.0,cfg); eeg15=qc.pop("eeg15_uv")
    grad_res=frac_template_ratio(eeg15,trig200/200.0,0.0,2.0,200.0)
    bmet=bcg_metrics(raw_bcg_std19,clean200,bcg_out["qrs_times"],200.0,cfg)
    gradient_gate=bool(grad_res["ratio"] is not None and grad_res["ratio"]<=cfg["gradient_aas"]["gate_gradient_template_residual_ratio_max"])
    qrs_gate=bool(qrs_meta.get("qrs_gate_pass")); bcg_gate=bool(bmet["matched_domain_pass"] and bmet["inps_pass"])
    channel_gate=bool(qc["required19_good"] and qc["neural_gate_pass"]); sync_gate=bool(ttl["ok"] and aas_meta["trigger_mapping_ok"] and align.get("ok"))
    eeg_all=bool(sync_gate and gradient_gate and qrs_gate and bcg_gate and channel_gate)
    # support/contamination identical to R11B spatial protocol using cleaned eeg15 / triggers200
    nf=int(trig200.shape[0]); sample_rms=np.sqrt(np.mean(eeg15**2,axis=0))
    frame_amp=np.full(nf,np.nan); defined=np.zeros(nf,dtype=bool)
    for k in range(nf):
        st=int(trig200[k]); en=st+400
        if st>=0 and en<=sample_rms.shape[0]: frame_amp[k]=float(np.mean(sample_rms[st:en])); defined[k]=True
    vals=frame_amp[defined]; thr=float(np.median(vals)+6.0*(np.percentile(vals,75)-np.percentile(vals,25))) if len(vals) else None
    direct=np.zeros(nf,dtype=bool)
    if thr is not None: direct[defined]=vals>thr
    hrf=np.asarray(spm_hrf(t_r=2.0,oversampling=50,time_length=32.0,onset=0.0),dtype=float)
    nb=len(hrf)//50; hrf_tr=hrf[:nb*50].reshape(nb,50).sum(axis=1); hrf_tr=hrf_tr/hrf_tr.sum()
    conv=np.convolve(direct.astype(float),hrf_tr)[:nf]; contaminated=direct|(conv>0)
    contam_intervals=[]
    for j in np.where(contaminated)[0]:
        st=int(trig200[j]); en=st+400
        if st>=0 and en<=eeg15.shape[1]: contam_intervals.append((st,en))
    reasons=[collections.Counter() for _ in range(nf)]; valid=np.zeros(nf,dtype=bool)
    n_samples=eeg15.shape[1]; sync_ok=bool(sync_gate); ch_good=bool(channel_gate)
    for k in range(nf):
        idx_k=int(trig200[k]); start=idx_k-3200; ok=True
        if not sync_ok: ok=False; reasons[k]["sync_gate_fail"]+=1
        if start<0 or idx_k<0 or idx_k+400>n_samples: ok=False; reasons[k]["outside_run_or_insufficient_16s_history"]+=1
        if contam_intervals:
            if any(not (idx_k<=a or start>=b) for a,b in contam_intervals): ok=False; reasons[k]["contaminated_history_overlap"]+=1
            if any(not (idx_k+400<=a or idx_k>=b) for a,b in contam_intervals): ok=False; reasons[k]["contaminated_target_overlap"]+=1
        if bool(contaminated[k]): ok=False; reasons[k]["target_frame_contaminated"]+=1
        if not ch_good: ok=False; reasons[k]["channel_qc_fail"]+=1
        valid[k]=bool(ok)
    supp=support_record(valid); supp["invalid_frames_by_reason"]={k:int(sum(c[k] for c in reasons)) for k in sorted({kk for c in reasons for kk in c})}
    support_gate=bool(supp["B360"]["N3_120"])
    all_pass=bool(eeg_all and support_gate)
    metrics={"source_checks":checks,"ttl":met["ttl"],"alignment":align,"aas":aas_meta,
             "qrs":{k:v for k,v in qrs_meta.items() if k!="qrs_times_s"},
             "gradient":{"cleaned_1_15_template":grad_res,"gate_pass":gradient_gate},
             "bcg":bmet,"channel_qc":qc,
             "support":{"frame_rms_threshold_uv":thr,"n_defined_frames":int(defined.sum()),
                        "frame_rms_min_median_max_uv":[float(np.min(vals)),float(np.median(vals)),float(np.max(vals))] if len(vals) else None,
                        "direct_outlier_frames_count":int(direct.sum()),"contaminated_frames_count":int(contaminated.sum()),
                        "primary":supp},
             "gates":{"sync":sync_gate,"gradient":gradient_gate,"qrs":qrs_gate,"bcg":bcg_gate,"channel_neural":channel_gate,"support_B360_N3":support_gate,"eeg_all_pass":eeg_all,"all_pass":all_pass},
             "all_pass":all_pass,"wall_seconds":time.time()-t0}
    met.update(metrics); (outdir/"screen_metrics_private.json").write_text(json.dumps(met,indent=2,default=str)+"\n")
    if not args.pilot_a_wrapper_check:
        np.savez_compressed(str(outdir/"screen_private.npz"), clean200_uv=clean200.astype(np.float32),
                            eeg15_uv=eeg15.astype(np.float32), pre_bcg200_uv=raw_bcg_std19.astype(np.float32),
                            triggers200=trig200.astype(np.int64), qrs_times=np.asarray(bcg_out["qrs_times"],dtype=np.float64),
                            valid=valid, contaminated=contaminated, direct=direct, frame_amp=frame_amp)
    pub={"alias":alias,"public_position":pos,"status":"PASS_EEG_SCREEN" if all_pass else "FAIL_EEG_SCREEN",
         "dataset":"ds002725 v1.0.0 classicalMusic","bold_nvol":bold_nvol,"n_ttl":n10,
         "analyzed_bold_volume_range":[m,m+n10-1],"alignment":{"status":align.get("status"),"m_leading":m,"d_trailing":int(align["d_trailing"]),"d":int(align["d"])},
         "ttl":{k:met["ttl"][k] for k in ["ok","n_ttl","spacing_max_jitter_samples","first_ttl_s","last_ttl_s"]},
         "aas":aas_meta,"gradient":{"cleaned_1_15_template_ratio":grad_res["ratio"],"gate_pass":gradient_gate},
         "qrs":{k:qrs_meta[k] for k in ["qrs_gate_pass","n_detected","n_retained","n_dropped_refractory","average_pulse_bpm","min_rr_s","projector_count"]},
         "bcg":{k:bmet[k] for k in ["matched_domain_template_residual_ratio","inps_harmonic_power_ratio","alpha_power_ratio_post_over_pre_report_only","matched_domain_pass","inps_pass","overlap_alpha_adverse_report_only"]},
         "channel_qc":qc,"support":{"longest_contiguous_valid_frames":supp["longest_contiguous_valid_frames"],
             "valid_frames_total":supp["valid_frames_total"],"n_frames_total":supp["n_frames_total"],
             "longest_contiguous_valid_span_inclusive":supp["longest_contiguous_valid_span_inclusive"],
             "B360":supp["B360"],"B720":supp["B720"],"B1440":supp["B1440"],
             "direct_outlier_frames_count":int(direct.sum()),"contaminated_frames_count":int(contaminated.sum()),
             "invalid_frames_by_reason":supp["invalid_frames_by_reason"]},
         "gates":metrics["gates"],"all_pass":all_pass,"wall_seconds":metrics["wall_seconds"]}
    if not args.pilot_a_wrapper_check:
        (HERE/"screen_results"/f"SCREEN_{alias}.json").write_text(json.dumps(pub,indent=2,sort_keys=True)+"\n")
    print(json.dumps(pub,indent=2,default=str))
    return 0 if all_pass else 2
if __name__=="__main__":
    rc=main(); sys.exit(0 if rc is True else (rc if isinstance(rc,int) else 0))

#!/usr/bin/env python3
"""Independent reproduction of first R11C participant-level screening failure.
Uses independent scipy filtering/Welch computations on private raw/cached evidence;
writes public-safe reproduction receipt. No participant identifiers/private paths.
"""
from __future__ import annotations
import argparse, hashlib, json, pathlib, time
import numpy as np
from scipy import signal
HERE=pathlib.Path(__file__).resolve().parent
WT=HERE.parents[2]
PRIV=pathlib.Path("../runs/icme-r11b-internal")
PRIV=(WT.parent/"runs/icme-r11b-internal")
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1<<20),b""): h.update(c)
    return h.hexdigest()
def filt_butter(x,fs,lo,hi,order=4):
    b,a=signal.butter(order,[lo/(fs/2),hi/(fs/2)],btype="band")
    return signal.filtfilt(b,a,x,axis=1)
def template_rms(x,qrs,fs,tmin,tmax):
    pre=int(round(-tmin*fs)); post=int(round(tmax*fs)); segs=[]
    for t in qrs:
        c=int(round(float(t)*fs)); st=c-pre; en=c+post
        if st>=0 and en<=x.shape[1]: segs.append(x[:,st:en])
    tm=np.mean(np.stack(segs),axis=0)
    return float(np.sqrt(np.mean(tm**2))), len(segs)
def harm_power(x,fs,hr):
    f,P=signal.welch(x,fs=fs,nperseg=min(2048,x.shape[1]),noverlap=min(1024,x.shape[1]//2),axis=1)
    tot=np.zeros(P.shape[0])
    for k in range(1,6):
        lo,hi=(k-0.25)*hr,(k+0.25)*hr
        tot+=P[:,(f>=lo)&(f<=hi)].sum(axis=1)
    return float(tot.sum()), f, P
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--alias",default="ds002725_screen_01"); args=ap.parse_args(); alias=args.alias
    t0=time.time()
    met=json.loads((PRIV/"outputs/eeg_r11c"/alias/"screen_metrics_private.json").read_text())
    z=np.load(str(PRIV/"outputs/eeg_r11c"/alias/"screen_private.npz"))
    pre=z["pre_bcg200_uv"].astype(np.float64); post=z["clean200_uv"].astype(np.float64)
    eeg15=z["eeg15_uv"].astype(np.float64); trig=z["triggers200"].astype(np.int64); qrs=z["qrs_times"].astype(np.float64)
    fs=200.0
    # acquisition receipt integrity check
    acq=json.loads((PRIV/"receipts"/f"R11C_SCREEN_ACQUISITION_{alias}_PRIVATE.json").read_text())
    order=json.loads((PRIV/"outputs/r11c_order_private.json").read_text()); sub=order["participant_by_public_alias"][alias]
    pdir=PRIV/"payload/screen"/alias/sub
    src_ok=True
    for rec in acq["records"]:
        p=pdir/rec["relative_path"]
        if not p.exists() or p.stat().st_size!=rec["size"] or sha(p)!=rec["sha256"]: src_ok=False
    # independent filter/template/INPS recomputation
    pre_f=filt_butter(pre,fs,1.0,35.0); post_f=filt_butter(post,fs,1.0,35.0)
    pre_rms,ne1=template_rms(pre_f,qrs,fs,-0.2,0.4); post_rms,ne2=template_rms(post_f,qrs,fs,-0.2,0.4)
    ratio=post_rms/max(1e-12,pre_rms)
    # unfiltered independent template ratio
    pre_u,n1=template_rms(pre,qrs,fs,-0.2,0.4); post_u,n2=template_rms(post,qrs,fs,-0.2,0.4); ratio_u=post_u/max(1e-12,pre_u)
    hr=float(1.0/np.median(np.diff(qrs)))
    hp_pre,_,_=harm_power(pre_f,fs,hr); hp_post,_,_=harm_power(post_f,fs,hr); inps=hp_pre/max(1e-30,hp_post)
    inps_u_pre,_,_=harm_power(pre,fs,hr); inps_u_post,_,_=harm_power(post,fs,hr); inps_u=inps_u_pre/max(1e-30,inps_u_post)
    # independent raw amplitude stats / noise character
    std_post=np.std(post,axis=1); rms15=np.sqrt(np.mean(eeg15**2,axis=1));
    # status checks
    gates=met["gates"]
    checks={
      "acquisition_source_hashes_verified": bool(src_ok),
      "not_implementation_runtime_error": bool(met.get("all_pass") is False and "failure_stage" not in met),
      "alignment_pass": bool(met["alignment"]["ok"] and met["alignment"]["status"]=="PASS_UNIQUE_ALIGNMENT_V2"),
      "gradient_pass": bool(gates["gradient"]),
      "qrs_pass": bool(gates["qrs"]),
      "channel_neural_pass": bool(gates["channel_neural"]),
      "support_B360_pass": bool(gates["support_B360_N3"]),
      "bcg_gate_failed": bool(gates["bcg"] is False),
      "independent_filtered_bcg_ratio_fails_gt030": bool(ratio>0.30),
      "independent_unfiltered_bcg_ratio_fails_gt030": bool(ratio_u>0.30),
      "independent_inps_fails_lt4": bool(inps<4.0),
      "independent_unfiltered_inps_fails_lt4": bool(inps_u<4.0),
    }
    out={"schema":"icme-r11c-failure-reproduction-v1","stage":"ICME-R11C Task2","created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
         "alias":alias,"public_position":met["public_position"],"status":"CONFIRMED_PARTICIPANT_LEVEL_FAILURE" if all(checks.values()) else "REPRODUCTION_NOT_CONFIRMED",
         "checks":checks,
         "frozen_gate_values":{"matched_domain_template_residual_ratio":met["bcg"]["matched_domain_template_residual_ratio"],
             "inps_harmonic_power_ratio":met["bcg"]["inps_harmonic_power_ratio"],
             "thresholds":{"matched_domain_max":0.30,"inps_min":4.0}},
         "independent_scipy_recomputation":{"filtered_1_35_template_residual_ratio":float(ratio),
             "unfiltered_template_residual_ratio":float(ratio_u),"filtered_inps_harmonic_power_ratio":float(inps),
             "unfiltered_inps_harmonic_power_ratio":float(inps_u),"hr_hz_used":hr,"n_qrs_used":[ne1,ne2]},
         "context":{"n_qrs_retained":int(len(qrs)),"average_pulse_bpm":float(60*hr),
             "median_cleaned_std_uv":float(np.median(std_post)),"median_1_15hz_rms_uv":float(np.median(rms15)),
             "failed_gate_classification":"genuine_participant_level_BCG_suppression_failure_not_download_or_implementation_defect"},
         "decision":"STOP all further R11C acquisition; 20 eligible participants now impossible under frozen contract",
         "wall_seconds":time.time()-t0}
    (HERE/"R11C_FAILURE_REPRODUCTION_DS002725_SCREEN_01.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))
    if out["status"]!="CONFIRMED_PARTICIPANT_LEVEL_FAILURE": raise SystemExit(1)
if __name__=="__main__": main()

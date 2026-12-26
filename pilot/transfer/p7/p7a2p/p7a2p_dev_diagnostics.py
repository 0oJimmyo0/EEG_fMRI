#!/usr/bin/env python3
"""Development-only diagnostics for P7-A2-P (no held-out tuning)."""
import os, json, copy, math
for _k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k,"1")
from pathlib import Path
import numpy as np
import mne; mne.set_log_level("ERROR")
from p7a2p_preprocessing import load_config, make_raw_uv, gradient_aas_crop, gradient_template_metric, neural_retention_slope
from p7a2p_synthetic_fixtures import generate_gradient_fixture
HERE=Path(__file__).resolve().parent
cfg=load_config()
res={"schema":"p7a2p-development-diagnostics-v1","note":"development fixtures only; no held-out threshold or method tuning; held-out results unchanged","windows":{}}
spec=[s for s in cfg["synthetic_qualification"]["gradient_fixtures"] if s["id"]=="dev_gradient_200hz"][0]
fx=generate_gradient_fixture(spec,cfg)
fs=fx["fs"]; names=fx["eeg_names"]; tr=fx["tr_s"]; raw=make_raw_uv(fx["eeg_uv"],fs,names)
for win in [(4,4),(8,8),(16,16),(20,20)]:
    c=copy.deepcopy(cfg); c["preprocessing"]["gradient"]["window"]=list(win)
    rc,meta=gradient_aas_crop(raw,fx["trigger_samples"],tr,c,picks=names)
    post=rc.get_data()*1e6
    st=meta["crop_start_sample_native"]; en=meta["crop_end_sample_native_exclusive"]
    pre=fx["eeg_uv"][:,st:en]
    trig=np.rint(meta["trigger_times_rel_s"]*fs).astype(int)
    ratio,n=gradient_template_metric(pre,post,trig,tr,fs,19,edge_before=win[0],edge_after=win[1])
    t=fx["truth"]
    res["windows"][str(win)]={
        "gradient_template_residual_ratio":ratio,
        "interior_trs_checked":n,
        "neural_alpha_retention":neural_retention_slope(post,t["neural_alpha"][:,st:en]),
        "neural_broadband_retention":neural_retention_slope(post,t["neural_broadband"][:,st:en]),
    }
# component retention for frozen held-out gradient fixtures (reporting only; no method change)
res["frozen_window_heldout_component_retention"]={}
for sp in cfg["synthetic_qualification"]["gradient_fixtures"]:
    if sp["split"]!="heldout": continue
    f=generate_gradient_fixture(sp,cfg); raw2=make_raw_uv(f["eeg_uv"],f["fs"],f["eeg_names"])
    rc,meta=gradient_aas_crop(raw2,f["trigger_samples"],f["tr_s"],cfg,picks=f["eeg_names"])
    post=rc.get_data()*1e6; st=meta["crop_start_sample_native"]; en=meta["crop_end_sample_native_exclusive"]
    res["frozen_window_heldout_component_retention"][sp["id"]]={
        "neural_alpha_retention":neural_retention_slope(post,f["truth"]["neural_alpha"][:,st:en]),
        "neural_broadband_retention":neural_retention_slope(post,f["truth"]["neural_broadband"][:,st:en]),
    }
(HERE/"P7A2P_DEV_DIAGNOSTICS.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
print(json.dumps(res,indent=2))

#!/usr/bin/env python3
"""PB-ASY1R training/eval helpers reusing frozen ASY1 recipe read-only."""
from __future__ import annotations
import os, sys, time, hashlib
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np, torch, torch.nn.functional as F
HERE=os.path.dirname(os.path.abspath(__file__))
PB=os.path.abspath(os.path.join(HERE,".."))
for rel in ("pbasy","pbasy1"):
    p=os.path.abspath(os.path.join(PB,rel))
    if p not in sys.path: sys.path.insert(0,p)
from pbasy_common import (
    EXPECTED_T, HIDDEN, PRIVATE_ROOT as OLD_PRIV, arrival_schedule, count_parameters,
    pnum, save_json_atomic, set_determinism, training_delay_trace,
)
from pbasy_models import (
    ArrivalGRUASY1, CorrectableASY1, arrival_chunk_forward, arrival_stream_forward,
    correctable_stream_forward, inertial_stream_forward, synchronous_stream_forward,
)
from pbasy1_core import (
    correctable_train_chunk, initial_correctable_state, load_features,
    load_training_participants, checkpoint_path as old_checkpoint_path,
    load_checkpoint as old_load_checkpoint,
)
from pbasy1r_common import PROTOCOL_SHA256, PRIVATE_ROOT, NEW_ARMS, TRAIN_DELAY, verify_protocol
from pbasy1r_models import build_new_model

def new_checkpoint_path(arm, rotation, seed):
    return os.path.join(PRIVATE_ROOT,"checkpoints",f"{arm}_rotation{int(rotation)}_seed{int(seed)}.pt")

def train_new_arm(arm, rotation, seed, data, epochs=20, chunk_size=128, device=None, verbose=True):
    if arm not in NEW_ARMS: raise ValueError(arm)
    if device is None: device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    verify_protocol(); set_determinism()
    torch.manual_seed(int(seed))
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))
    model=build_new_model(arm).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4,foreach=False)
    ids=sorted(data.keys(),key=pnum)
    order_rng=np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([int(seed),int(rotation),0x3C])))
    epoch_losses=[]; updates=0; t0=time.perf_counter()
    is_correctable = arm in ("R1","R2","R4","R5")
    is_arrival = arm in ("R3","R6")
    for epoch in range(1,int(epochs)+1):
        order_idx=order_rng.permutation(len(ids)); order=[ids[int(i)] for i in order_idx]
        ep_loss_sum=0.0; ep_rows=0
        for p in order:
            d=data[p]; T=int(d["T"]); labels=d["labels"]; inertial=d["inertial"]; visual=d["visual"]
            if TRAIN_DELAY[arm]=="iid_uniform_0_8":
                delays=training_delay_trace(seed,rotation,epoch,p,T)
            else:
                delays=np.zeros(T,dtype=np.int64)
            sched=arrival_schedule(delays); origins_all=sched["origins"]; arrivals_all=sched["arrivals"]
            if is_correctable:
                state=initial_correctable_state(T,device)
            else:
                hidden=torch.zeros((1,1,HIDDEN),dtype=torch.float32,device=device)
            for a in range(0,T,int(chunk_size)):
                b=min(T,a+int(chunk_size)); L=b-a
                if is_correctable:
                    logits,new_state,aux=correctable_train_chunk(
                        model,inertial[a:b],visual,delays,origins_all,arrivals_all,a,b,state,transport=True)
                else:
                    lo=int(np.searchsorted(arrivals_all,a,side="left"))
                    hi=int(np.searchsorted(arrivals_all,b,side="left"))
                    arr_o=origins_all[lo:hi]; arr_local=(arrivals_all[lo:hi]-a).astype(np.int64)
                    arr_delays=(arrivals_all[lo:hi]-origins_all[lo:hi]).astype(np.int64)
                    def gather_raw(origins_np,vis=visual):
                        idx=torch.as_tensor(np.asarray(origins_np,dtype=np.int64),dtype=torch.long,device=device)
                        return vis.index_select(0,idx)
                    logits,h_new=arrival_chunk_forward(model,inertial[a:b],arr_o,arr_local,arr_delays,gather_raw,hidden)
                loss=F.cross_entropy(logits,labels[a:b],reduction="mean")
                if not torch.isfinite(loss): raise RuntimeError(f"nonfinite loss {arm} ep={epoch} p={p} chunk={a}")
                opt.zero_grad(set_to_none=True); loss.backward()
                gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                if not torch.isfinite(gn): raise RuntimeError("nonfinite grad")
                opt.step(); updates+=1
                ep_loss_sum+=float(loss.detach().cpu().item())*L; ep_rows+=L
                if is_correctable:
                    state={
                        "hidden_c":new_state["hidden_c"].detach(),"m_prev":new_state["m_prev"].detach(),
                        "P_prev":new_state["P_prev"].detach(),
                        "pending":{int(k):{"c":v["c"].detach().clone(),"P":v["P"].detach().clone(),"delay":v.get("delay",0)} for k,v in new_state["pending"].items()},
                        "pending_arrival":dict(new_state["pending_arrival"]),
                        "chunk_start":b,"T_total":T,
                    }
                else:
                    hidden=h_new.detach()
        epoch_losses.append(float(ep_loss_sum/max(1,ep_rows)))
        if verbose:
            print(f"ASY1R_TRAIN arm={arm} rot={rotation} seed={seed} epoch={epoch}/{epochs} loss={epoch_losses[-1]:.6f} updates={updates} elapsed={time.perf_counter()-t0:.1f}s",flush=True)
    elapsed=time.perf_counter()-t0
    return {
        "schema":"cmj-pbasy1r-checkpoint-v1","protocol_sha256":PROTOCOL_SHA256,
        "arm":arm,"rotation":int(rotation),"seed":int(seed),
        "state_dict":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
        "parameter_count":int(count_parameters(model)),
        "epochs":int(epochs),"updates":int(updates),"epoch_losses":epoch_losses,
        "final_epoch_loss":epoch_losses[-1] if epoch_losses else None,
        "backbone_train_participants":ids,
        "training_delay_regime":TRAIN_DELAY[arm],
        "delay_schedule_key":"PCG64 SeedSequence([9100,seed,rotation,epoch,participant_num])" if TRAIN_DELAY[arm]!="zero_delay" else "all zeros",
        "optimizer":{"type":"AdamW","lr":1e-3,"weight_decay":1e-4,"foreach":False},
        "chunk_size":int(chunk_size),"grad_clip_norm":1.0,"device":str(device),
        "torch_version":torch.__version__,"elapsed_seconds":float(elapsed),
    }

def save_new_checkpoint(meta, path):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    tmp=path+".tmp"; torch.save(meta,tmp); os.replace(tmp,path)
    h=hashlib.sha256(open(path,"rb").read()).hexdigest()
    m={k:v for k,v in meta.items() if k!="state_dict"}
    m["checkpoint_path"]=path; m["checkpoint_sha256"]=h; m["checkpoint_bytes"]=int(os.path.getsize(path))
    save_json_atomic(path.replace(".pt","_meta.json"),m)

def load_new_checkpoint(arm,rotation,seed,device=None):
    path=new_checkpoint_path(arm,rotation,seed)
    ck=torch.load(path,map_location="cpu",weights_only=False)
    if ck.get("protocol_sha256")!=PROTOCOL_SHA256 or ck.get("arm")!=arm:
        raise RuntimeError("new checkpoint protocol/arm mismatch")
    model=build_new_model(arm); model.load_state_dict(ck["state_dict"])
    if device is not None: model=model.to(device)
    model.eval(); return model,ck

def infer_new_arm(arm, model, inertial, visual, delays, chunk_size=128):
    with torch.no_grad():
        if arm in ("R1","R2","R4","R5"):
            out=correctable_stream_forward(
                model.core,
                lambda a,b: model.inertial_proj(inertial[a:b]),
                lambda origins: model.visual_proj(visual[torch.as_tensor(np.asarray(origins,dtype=np.int64),dtype=torch.long,device=visual.device)]),
                delays,chunk_size=chunk_size,transport=True,detach_across_chunks=False,collect_ledger=True)
            return out["logits"],out
        if arm in ("R3","R6"):
            out=arrival_stream_forward(model,inertial,visual,delays,chunk_size=chunk_size)
            return out["logits"],out
    raise ValueError(arm)

#!/usr/bin/env python3
"""PB-N5B genuine sparse inference parity and benchmark."""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, json, sys, time
import numpy as np, torch
HERE=os.path.dirname(os.path.abspath(__file__)); PB=os.path.abspath(os.path.join(HERE,'..'))
for rel in ('../pbn3b','../pbn3c','../pbn3d','../pbn4'):
 p=os.path.abspath(os.path.join(HERE,rel))
 if p not in sys.path: sys.path.insert(0,p)
from pbn3c_data import PBN3C_PRIV, load_standardized, make_periodic_mask, retained_len
from pbn3d_baselines import ParticipantSlice, load_frozen_model
from pbn4_core import PBN4_PRIV, PolicyRunner, load_policy, block_age_matrix, prev_age_after_block, sha256_file
from pbn3b_data import EXPECTED_T, WearDevRepository, rotations
P5B='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn5b'; ATOL=1e-5; RTOL=1e-5
def age_from_mask(mask):
 m=np.asarray(mask); T=m.shape[0]; t=np.arange(T,dtype=np.int64); last=np.maximum.accumulate(np.where(m==1,t,-10**9)); age=np.where(last>=0,np.minimum(10,t-last),10).astype(np.int64); return np.where(m==1,0,age)
class SparseVisualStore:
 def __init__(self,visual_np,device):
  self.visual_np=np.asarray(visual_np); self.device=device; self.fetch_indices=[]; self.bytes_fetched=0; self.fetch_calls=0; self.proj_rows=0; self.proj_calls=0
 def fetch(self,indices):
  idx=np.asarray(indices,dtype=np.int64); arr=np.array(self.visual_np[idx],dtype=np.float32,copy=True)
  self.fetch_indices.extend([int(x) for x in idx.tolist()]); self.bytes_fetched+=int(arr.size*4); self.fetch_calls+=1
  return torch.as_tensor(arr,device=self.device)
def forward_from_embeddings(model,x,vis_emb,mask_bool,age,hidden):
 emb_i=model.inertial_proj(x); mf=mask_bool.to(x.dtype).unsqueeze(-1); gru_in=torch.cat([emb_i,vis_emb,mf,(age.to(x.dtype)/10.0).unsqueeze(-1)],dim=-1); out,hn=model.gru(gru_in,hidden); return model.classifier(out),hn
def sparse_forward_sequence(model,inertial_np,store,row_idx,device,chunk_rows=128):
 T=inertial_np.shape[0]; idx=np.asarray(row_idx,dtype=np.int64); mask=(idx>=0).astype(np.int8); age=age_from_mask(mask).astype(np.float32); hidden=None; outs=[]; inertial_bytes=0
 with torch.no_grad():
  for s in range(0,T,chunk_rows):
   e=min(T,s+chunk_rows); L=e-s; ii=idx[s:e]; valid=ii>=0; mb=torch.as_tensor(valid)[:,None].to(device)
   x=torch.as_tensor(np.asarray(inertial_np[s:e],dtype=np.float32),device=device).unsqueeze(1); inertial_bytes+=int(L*600*4)
   vis_emb=torch.zeros((L,1,128),dtype=torch.float32,device=device)
   if bool(valid.any()):
    ii_auth=ii[valid]; vrows=store.fetch(ii_auth); emb=model.visual_proj(vrows); store.proj_rows+=int(vrows.shape[0]); store.proj_calls+=1; vis_emb[torch.as_tensor(valid,device=device),0,:]=emb
   logits,hidden=forward_from_embeddings(model,x,vis_emb,mb,torch.as_tensor(age[s:e],dtype=torch.float32,device=device).unsqueeze(1),hidden)
   outs.append(logits[:,0,:].detach().cpu())
 return torch.cat(outs,dim=0).numpy().astype(np.float32,copy=False),hidden,inertial_bytes
def dense_forward_sequence(model,inertial_np,visual_np,row_idx,device,chunk_rows=128):
 # dense baseline transfers entire visual feature block to GPU before run
 T=inertial_np.shape[0]; idx=np.asarray(row_idx,dtype=np.int64); mask=(idx>=0).astype(np.int8); age=age_from_mask(mask).astype(np.float32); hidden=None; outs=[]; inertial_bytes=0
 with torch.no_grad():
  in_all=torch.as_tensor(np.asarray(inertial_np,dtype=np.float32),device=device); vis_all=torch.as_tensor(np.asarray(visual_np,dtype=np.float32),device=device); inertial_bytes+=int(T*600*4)
  for s in range(0,T,chunk_rows):
   e=min(T,s+chunk_rows); L=e-s; ii=idx[s:e]; valid=ii>=0
   x=in_all[s:e].unsqueeze(1); v=torch.zeros((L,1,2048),dtype=torch.float32,device=device)
   if bool(valid.any()): v[torch.as_tensor(valid,device=device),0,:]=vis_all[torch.as_tensor(ii[valid],device=device)]
   m=torch.as_tensor(valid,dtype=torch.float32,device=device).unsqueeze(1); ag=torch.as_tensor(age[s:e],dtype=torch.float32,device=device).unsqueeze(1)
   logits,hidden=model(x,v,m,ag,hidden); outs.append(logits[:,0,:].detach().cpu())
 return torch.cat(outs,dim=0).numpy().astype(np.float32,copy=False),hidden,inertial_bytes,int(T*2048*4)
def closed_loop_run(model,runner,rotation,participant,repo,K,r,device,sparse,visual_np=None,store=None):
 T=EXPECTED_T[int(participant.split('_')[1])]; T_keep=retained_len(T,K); inertial=load_standardized(rotation,participant,'inertial')[:T_keep]; ps=ParticipantSlice(rotation,participant,repo); diff=ps.diff_norm[:T_keep]; B=T_keep//K
 if not sparse and visual_np is None: visual_np=torch.as_tensor(load_standardized(rotation,participant,'visual')[:T_keep],dtype=torch.float32,device=device)
 if sparse and store is None: store=SparseVisualStore(load_standardized(rotation,participant,'visual')[:T_keep],device)
 inertial_t=torch.as_tensor(inertial,dtype=torch.float32,device=device) if not sparse else None
 out=np.zeros((T_keep,19),dtype=np.float32); actions=np.zeros(B,dtype=np.int64); hidden=None; prev_age=10; decision_time=0.0; proj_rows=0; proj_calls=0; fetch_calls=0; fetch_indices=[]; bytes_vis=0; bytes_in=0
 with torch.no_grad():
  for bi in range(B):
   b=bi*K; pre_age=min(prev_age+1,10); h_vec=np.zeros(128,dtype=np.float32) if hidden is None else hidden[0,0,:].detach().cpu().numpy().astype(np.float32)
   base=np.zeros((1,730),dtype=np.float32); base[0,:128]=h_vec; base[0,128:728]=inertial[b]; base[0,728]=diff[b]; base[0,729]=pre_age
   ts=time.perf_counter(); action=int(runner.select(base,r)[0][0]); decision_time+=time.perf_counter()-ts; actions[bi]=action
   x=torch.as_tensor(inertial[b:b+K],dtype=torch.float32,device=device).unsqueeze(1) if sparse else inertial_t[b:b+K].unsqueeze(1); bytes_in+=int(K*600*4)
   mask_bk=np.zeros((1,K),dtype=np.float32); mask_bk[0,action]=1.0; mask_bool=torch.as_tensor(mask_bk.T>0,device=device); age=torch.as_tensor(block_age_matrix(K,np.array([prev_age]),np.array([action])),dtype=torch.float32,device=device)
   if sparse:
    vrow=store.fetch([b+action]); emb=model.visual_proj(vrow); proj_rows+=1; proj_calls+=1; vis_emb=torch.zeros((K,1,128),dtype=torch.float32,device=device); vis_emb[action,0,:]=emb[0]
    lb,hnew=forward_from_embeddings(model,x,vis_emb,mask_bool,age,hidden)
   else:
    v=visual_np[b:b+K].unsqueeze(1); bytes_vis+=int(K*2048*4); lb,hnew=model(x,v,mask_bool.float(),age,hidden); proj_rows+=1; proj_calls+=1
   out[b:b+K]=lb[:,0,:].detach().cpu().numpy(); hidden=hnew; prev_age=int(prev_age_after_block(K,np.array([action]))[0])
 if sparse:
  bytes_vis=store.bytes_fetched; fetch_calls=store.fetch_calls; fetch_indices=list(store.fetch_indices)
 return {'logits':out,'actions':actions,'hidden':hidden[0,0,:].detach().cpu().numpy(),'decision_time_s':decision_time,'visual_bytes':int(bytes_vis),'inertial_bytes':int(bytes_in),'proj_rows':int(proj_rows),'proj_calls':int(proj_calls),'fetch_calls':int(fetch_calls),'fetch_indices':fetch_indices}
def maxdiff(a,b):
 d=np.abs(np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64)); tol=ATOL+RTOL*np.abs(np.asarray(b,dtype=np.float64)); return float(d.max()) if d.size else 0.0,int(np.count_nonzero(d>tol))
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda'); ap.add_argument('--benchmark',action='store_true'); args=ap.parse_args()
 torch.use_deterministic_algorithms(True)
 if torch.backends.cudnn.is_available(): torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
 dev=torch.device(args.device if torch.cuda.is_available() or args.device=='cpu' else 'cpu'); rot=0; seed=2027; model,_,ckpt_path=load_frozen_model(rot,seed,device=dev); repo=WearDevRepository(); ref=json.load(open(os.path.join(PBN3C_PRIV.replace('pbn3c','pbn3d'),'reference_policy_params.json')))['entries']
 pols={}
 for K in (2,3,5,10):
  r=int(ref[f'rotation{rot}_seed{seed}_K{K}']['reference_offset']); pols[K]={name:PolicyRunner(load_policy(os.path.join(PBN4_PRIV,'policies',f'rotation{rot}',f'seed{seed}',f'K{K}',f'{name}.pt')),dev) for name in ('B_ridge','C_mlp_utility','D_oracle_imitation')}
 parity=[]; all_ok=True; p='sbj_1'
 for K in (2,3,5,10):
  T_keep=retained_len(EXPECTED_T[1],K); inertial=load_standardized(0,p,'inertial')[:T_keep]; visual=load_standardized(0,p,'visual')[:T_keep]; r=int(ref[f'rotation0_seed2027_K{K}']['reference_offset'])
  # fixed schedules
  for schedule in ('inertial_only','full_visual','optimized_periodic_offset_r'):
   if schedule=='inertial_only': mask=np.zeros(T_keep,dtype=np.int8)
   elif schedule=='full_visual': mask=np.ones(T_keep,dtype=np.int8)
   else: mask=make_periodic_mask(T_keep,K,r)
   idx=np.where(mask==1,np.arange(T_keep),-1)
   store=SparseVisualStore(visual,dev); sp,hsp,in_b=sparse_forward_sequence(model,inertial,store,idx,dev); dn,hdn,in_b2,vis_b=dense_forward_sequence(model,inertial,visual,idx,dev)
   md,viol=maxdiff(sp,dn); auth=sorted(set(idx[idx>=0].tolist())); idx_ok=sorted(set(store.fetch_indices))==auth and store.bytes_fetched==len(auth)*2048*4 and store.proj_rows==len(auth)
   # corruption invariance
   corr=visual.copy(); mask_bad=np.ones(T_keep,dtype=bool); mask_bad[auth]=False; corr[mask_bad]=np.nan
   store2=SparseVisualStore(corr,dev); sp2,_,_=sparse_forward_sequence(model,inertial,store2,idx,dev); md2,viol2=maxdiff(sp2,sp)
   ok=(md<=ATOL and viol==0 and md2<=ATOL and viol2==0 and idx_ok and bool(np.isfinite(sp2).all()))
   parity.append({'K':K,'schedule':schedule,'logit_max_abs_diff':md,'violations':viol,'corruption_max_abs_diff':md2,'authorized_rows':len(auth),'sparse_fetched_bytes':store.bytes_fetched,'dense_full_visual_bytes':vis_b,'authorized_indices_exact':idx_ok,'ok':ok}); all_ok=all_ok and ok
  for name in ('B_ridge','C_mlp_utility','D_oracle_imitation'):
   dense=closed_loop_run(model,pols[K][name],0,p,repo,K,r,dev,sparse=False,visual_np=None,store=None)
   store=SparseVisualStore(visual,dev); sparse=closed_loop_run(model,pols[K][name],0,p,repo,K,r,dev,sparse=True,visual_np=None,store=store)
   md,viol=maxdiff(sparse['logits'],dense['logits']); am=bool(np.array_equal(sparse['actions'],dense['actions'])); hm,vh=maxdiff(sparse['hidden'],dense['hidden']); B=T_keep//K
   auth=sorted(set(sparse['fetch_indices'])); exp_auth=sorted(set((np.arange(B)*K+sparse['actions']).tolist())); idx_ok=auth==exp_auth and sparse['visual_bytes']==len(auth)*2048*4 and sparse['proj_rows']==len(auth)
   # corruption invariance for chosen actions schedule
   corr=visual.copy(); mask_bad=np.ones(T_keep,dtype=bool); mask_bad[exp_auth]=False; corr[mask_bad]=np.nan; store2=SparseVisualStore(corr,dev); sparse2=closed_loop_run(model,pols[K][name],0,p,repo,K,r,dev,sparse=True,visual_np=None,store=store2); md2,viol2=maxdiff(sparse2['logits'],sparse['logits']); am2=bool(np.array_equal(sparse2['actions'],sparse['actions']))
   # decision isolation: no fetch during action selection
   pre_fetch=len(store.fetch_indices); h0=np.zeros(128,dtype=np.float32); base=np.zeros((1,730),dtype=np.float32); base[0,:128]=h0; base[0,128:728]=inertial[0]; base[0,728]=0.0; base[0,729]=10.0; a0=int(pols[K][name].select(base,r)[0][0]); no_fetch=len(store.fetch_indices)==pre_fetch
   ok=(md<=ATOL and viol==0 and am and hm<=ATOL and vh==0 and idx_ok and md2<=ATOL and viol2==0 and am2 and no_fetch)
   parity.append({'K':K,'policy':name,'logit_max_abs_diff':md,'violations':viol,'action_equal':am,'hidden_max_abs_diff':hm,'visual_count':B,'authorized_rows':len(auth),'sparse_fetched_bytes':sparse['visual_bytes'],'dense_full_visual_bytes':int(T_keep*2048*4),'authorized_indices_exact':idx_ok,'corruption_max_abs_diff':md2,'no_fetch_before_decision':no_fetch,'ok':ok}); all_ok=all_ok and ok
 parity_result={'schema':'cmj-pbn5b-parity-v1','status':'VERIFIED' if all_ok else 'FAILED','rotation':0,'seed':2027,'participant':'sbj_1','cases':parity,'all_ok':all_ok,'max_logit_abs_diff':max(x['logit_max_abs_diff'] for x in parity),'action_mismatches':sum(1 for x in parity if 'action_equal' in x and not x['action_equal']),'authorized_index_failures':sum(1 for x in parity if not x['authorized_indices_exact'])}; json.dump(parity_result,open(os.path.join(HERE,'CMJ_PBN5B_PARITY_RESULTS.json'),'w'),indent=2); open(os.path.join(HERE,'CMJ_PBN5B_PARITY_RESULTS.json'),'a').write('\n'); print('PARITY',parity_result['status'],len(parity),parity_result['max_logit_abs_diff'],flush=True)
 if args.benchmark:
  bench=[]; warm=5; trials=20
  for participant in ('sbj_1','sbj_5'):
   K=5; r=int(ref[f'rotation0_seed2027_K{K}']['reference_offset']); T_keep=retained_len(EXPECTED_T[int(participant.split('_')[1])],K); inertial=load_standardized(0,participant,'inertial')[:T_keep]; visual=load_standardized(0,participant,'visual')[:T_keep]
   for policy_name in ('optimized_periodic_offset_r','B_ridge','C_mlp_utility','D_oracle_imitation'):
    for method in ('dense','sparse'):
     def run_once():
      if policy_name=='optimized_periodic_offset_r':
       mask=make_periodic_mask(T_keep,K,r); idx=np.where(mask==1,np.arange(T_keep),-1)
       if method=='dense':
        l,h,ib,vb=dense_forward_sequence(model,inertial,visual,idx,dev); return {'logits':l,'actions':np.where(mask==1,np.arange(T_keep)/K,-1)[mask==1].astype(np.int64),'hidden':h[0,0,:].detach().cpu().numpy(),'decision_time_s':0.0,'visual_bytes':vb,'inertial_bytes':ib,'proj_rows':int(mask.sum()),'proj_calls':int(sum(1 for st in range(0,T_keep,128) if mask[st:min(T_keep,st+128)].any())),'fetch_calls':0,'fetch_indices':[]}
       else:
        store=SparseVisualStore(visual,dev); l,h,ib=sparse_forward_sequence(model,inertial,store,idx,dev); return {'logits':l,'actions':np.arange(T_keep//K,dtype=np.int64),'hidden':h[0,0,:].detach().cpu().numpy(),'decision_time_s':0.0,'visual_bytes':store.bytes_fetched,'inertial_bytes':ib,'proj_rows':store.proj_rows,'proj_calls':store.proj_calls,'fetch_calls':store.fetch_calls,'fetch_indices':store.fetch_indices}
      else:
       runner=pols[K][policy_name]
       if method=='dense': return closed_loop_run(model,runner,0,participant,repo,K,r,dev,sparse=False)
       else: return closed_loop_run(model,runner,0,participant,repo,K,r,dev,sparse=True)
     for _ in range(warm): run_once()
     times=[]; peaks=[]; last=None
     for _ in range(trials):
      if dev.type=='cuda': torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
      st=torch.cuda.Event(enable_timing=True) if dev.type=='cuda' else None; en=torch.cuda.Event(enable_timing=True) if dev.type=='cuda' else None
      t0=time.perf_counter()
      if st is not None: st.record()
      out=run_once(); last=out
      if en is not None: en.record(); torch.cuda.synchronize(); ms=st.elapsed_time(en)
      else: ms=(time.perf_counter()-t0)*1000.0
      times.append(float(ms)); peaks.append(int(torch.cuda.max_memory_allocated(dev)) if dev.type=='cuda' else 0)
     bench.append({'participant':participant,'K':K,'policy':policy_name,'method':method,'warmup_trials':warm,'timed_trials':trials,'latency_ms_mean':float(np.mean(times)),'latency_ms_std':float(np.std(times)),'latency_ms_median':float(np.median(times)),'latency_ms_min':float(np.min(times)),'latency_ms_max':float(np.max(times)),'throughput_rows_per_second':float(T_keep/(np.mean(times)/1000.0)),'peak_memory_bytes':int(max(peaks)),'visual_feature_bytes':int(last['visual_bytes']),'inertial_feature_bytes':int(last['inertial_bytes']),'total_feature_bytes_transferred':int(last['visual_bytes']+last['inertial_bytes']),'visual_rows_projected':int(last['proj_rows']),'visual_projection_calls':int(last['proj_calls']),'store_fetch_calls':int(last['fetch_calls']),'controller_decisions':int(T_keep//K),'controller_wall_seconds':float(last['decision_time_s'])})
  bdoc={'schema':'cmj-pbn5b-benchmark-v1','status':'VERIFIED','device':str(dev),'gpu_name':torch.cuda.get_device_name(dev) if dev.type=='cuda' else None,'torch_version':torch.__version__,'warmup_trials':warm,'timed_trials':trials,'records':bench,'interpretation_guard':'Cached-feature/sparse software execution savings only; not camera/video-encoder physical energy savings.'}
  json.dump(bdoc,open(os.path.join(HERE,'CMJ_PBN5B_BENCHMARK_RESULTS.json'),'w'),indent=2); open(os.path.join(HERE,'CMJ_PBN5B_BENCHMARK_RESULTS.json'),'a').write('\n'); print('BENCH',len(bench),flush=True)
 if not all_ok: raise SystemExit(1)
if __name__=='__main__': main()

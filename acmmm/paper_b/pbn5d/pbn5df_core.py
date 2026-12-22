#!/usr/bin/env python3
"""Shared PB-N5D/E/F general-sequence replay and variable-density policy utilities."""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import gc, hashlib, json, sys, time
import numpy as np, torch
HERE=os.path.dirname(os.path.abspath(__file__)); PB=os.path.abspath(os.path.join(HERE,'..'))
for rel in ('../pbn3b','../pbn3c','../pbn3d','../pbn4'):
 p=os.path.abspath(os.path.join(HERE,rel))
 if p not in sys.path: sys.path.insert(0,p)
from pbn3c_model import TemporalBackbone
from pbn3c_rollout import new_zero_hidden, forward_sequence_no_delay
from pbn3c_data import load_standardized, retained_len, make_periodic_mask
from pbn3c_metrics import evaluate_logits
from pbn3d_baselines import ParticipantSlice, load_frozen_model, run_fixed_periodic, run_signal_heuristic, run_entropy_heuristic
from pbn4_core import PBN4_PRIV, UtilityMLP, ImitationMLP, replay_selected_blocks, candidate_losses_for_blocks
from pbn3b_data import EXPECTED_T, WearDevRepository, rotations, sha256_file
P5A='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn5a'

def age_matrix_general(masks, prev_age_before):
 m=np.asarray(masks,dtype=bool); B,L=m.shape; prev=np.asarray(prev_age_before,dtype=np.int64).copy(); age=np.zeros((B,L),dtype=np.float32)
 for t in range(L):
  pre=np.minimum(prev+1,10); mt=m[:,t]; age[:,t]=np.where(mt,0,pre); prev=np.where(mt,0,pre)
 return age

def replay_general(model, inertial_seq, visual_seq, h_before, prev_age_before, masks, chunk_blocks=256, return_hidden=False):
 dev=next(model.parameters()).device; B,L,_=inertial_seq.shape; masks=np.asarray(masks,dtype=bool); age=age_matrix_general(masks,prev_age_before); outs=[]; houts=[]
 with torch.no_grad():
  for s in range(0,B,int(chunk_blocks)):
   e=min(B,s+int(chunk_blocks)); b=e-s
   x=torch.as_tensor(np.asarray(inertial_seq[s:e],dtype=np.float32),device=dev).permute(1,0,2).contiguous()
   v=torch.as_tensor(np.asarray(visual_seq[s:e],dtype=np.float32),device=dev).permute(1,0,2).contiguous()
   m=torch.as_tensor(masks[s:e].T,dtype=torch.float32,device=dev)
   ag=torch.as_tensor(age[s:e].T,dtype=torch.float32,device=dev)
   h0=None if not np.any(np.asarray(h_before[s:e])) else torch.as_tensor(np.asarray(h_before[s:e],dtype=np.float32),device=dev).view(1,b,128).contiguous()
   # h_before zeros must still be explicit zero tensor
   if h0 is None: h0=torch.zeros((1,b,128),dtype=torch.float32,device=dev)
   logits,h_n=model(x,v,m,ag,h0); outs.append(logits.permute(1,0,2).detach().cpu().numpy().astype(np.float32,copy=False)); houts.append(h_n[0].detach().cpu().numpy().astype(np.float32,copy=False))
 logits=np.concatenate(outs,axis=0)
 if return_hidden: return logits,np.concatenate(houts,axis=0)
 return logits

def ce_per_sample(logits,labels):
 x=np.asarray(logits,dtype=np.float64); y=np.asarray(labels,dtype=np.int64); B,L,_=x.shape; m=x.max(axis=2,keepdims=True); sh=x-m; logp=sh-np.log(np.exp(sh).sum(axis=2,keepdims=True)); vals=-np.take_along_axis(logp,y[:,:,None],axis=2)[:,:,0]; return vals.mean(axis=1)

def masks_for_positions(B,L,positions_list):
 m=np.zeros((B,L),dtype=bool)
 for i,pos in enumerate(positions_list):
  for p in pos: m[i,int(p)]=True
 return m

def interval_metrics(logits,labels,start,end,stride,T_total):
 # slice rows across superblocks
 pass

def choose_utility_tie(pred,ref):
 p=np.asarray(pred,dtype=np.float64); maxv=p.max(axis=1); act=np.argmax(p,axis=1); act[p[:,ref]==maxv]=ref; return act.astype(np.int64)

def standardize(base_pre):
 x=np.asarray(base_pre,dtype=np.float64); mean=x.mean(axis=0,dtype=np.float64); var=np.maximum(np.mean(np.square(x),axis=0,dtype=np.float64)-np.square(mean),0.0); std=np.maximum(np.sqrt(var),1e-6); return mean,std

def build_ridge_full_design(base_pre,mean,std,C):
 x=(np.asarray(base_pre,dtype=np.float64)-mean[None,:])/std[None,:]; N,dx=x.shape; onehot=np.zeros((N,C,C))
 for j in range(C): onehot[:,j,j]=1.0
 p=dx+C+dx*C; d=np.zeros((N*C,p)); xf=x.repeat(C,axis=0); oh=onehot.reshape(N*C,C); d[:,:dx]=xf; d[:,dx:dx+C]=oh
 for j in range(C):
  rows=np.arange(N)*C+j; d[rows,dx+C+j*dx:dx+C+(j+1)*dx]=xf[rows]
 return d

def fit_timing_age_ridge(base_pre,delta,ref_idx):
 from sklearn.linear_model import Ridge
 x=np.asarray(base_pre,dtype=np.float64); N,C=delta.shape; age=np.repeat(x[:,729]/10.0,C)[:,None]; oh=np.tile(np.eye(C),(N,1)); X=np.column_stack([age,oh]); y=np.asarray(delta,dtype=np.float64).reshape(-1); r=Ridge(alpha=1.0,fit_intercept=True); r.fit(X,y); return {'type':'timing_age_ridge','C':int(C),'ref_idx':int(ref_idx),'coef':r.coef_.astype(np.float64),'intercept':float(r.intercept_)}

def fit_ridge_full(base_pre,delta,ref_idx,permuted_delta=None):
 from sklearn.linear_model import Ridge
 x=np.asarray(base_pre,dtype=np.float64); y_delta=np.asarray(delta if permuted_delta is None else permuted_delta,dtype=np.float64); N,C=y_delta.shape; mean,std=standardize(x); d=build_ridge_full_design(x,mean,std,C); r=Ridge(alpha=1.0,fit_intercept=True); r.fit(d,y_delta.reshape(-1)); pol={'type':'full_ridge','C':int(C),'ref_idx':int(ref_idx),'mean':mean.astype(np.float64),'std':std.astype(np.float64),'coef':r.coef_.astype(np.float64),'intercept':float(r.intercept_),'feature_dim':int(d.shape[1])}; del d; gc.collect(); return pol

def _seed_torch(seq): return int(np.random.SeedSequence(seq).generate_state(1)[0])

def fit_mlp_utility(base_pre,delta,ref_idx,seed,rotation,K,family_id,device):
 x=np.asarray(base_pre,dtype=np.float64); y=np.asarray(delta,dtype=np.float64); N,C=y.shape; mean,std=standardize(x); xstd=((x-mean[None,:])/std[None,:]).astype(np.float32); onehot=np.tile(np.eye(C,dtype=np.float32),(N,1)); X=np.concatenate([np.repeat(xstd,C,axis=0),onehot],axis=1); yy=y.reshape(-1).astype(np.float32)
 torch.use_deterministic_algorithms(True); ts=_seed_torch([304,int(seed),int(rotation),int(K),int(family_id),2]); torch.manual_seed(ts); 
 if torch.cuda.is_available(): torch.cuda.manual_seed_all(ts)
 model=UtilityMLP(X.shape[1]).to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4,foreach=False); Xt=torch.as_tensor(X,device=device); yt=torch.as_tensor(yy,device=device); M=X.shape[0]
 for epoch in range(1,21):
  rng=np.random.default_rng(np.random.SeedSequence([303,int(seed),int(rotation),int(K),int(family_id),2,epoch])); perm=torch.as_tensor(rng.permutation(M),dtype=torch.long,device=device)
  for s in range(0,M,256):
   idx=perm[s:s+256]; opt.zero_grad(set_to_none=True); pred=model(Xt[idx]); loss=torch.mean((pred-yt[idx])**2)
   if not torch.isfinite(loss): raise RuntimeError('non-finite MLP loss')
   loss.backward(); opt.step()
 state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; return {'type':'mlp_utility','C':int(C),'ref_idx':int(ref_idx),'mean':mean.astype(np.float64),'std':std.astype(np.float64),'input_dim':int(X.shape[1]),'state_dict':state}

def fit_mlp_imitation(base_pre,targets,ref_idx,seed,rotation,K,family_id,C,device):
 x=np.asarray(base_pre,dtype=np.float64); mean,std=standardize(x); xstd=((x-mean[None,:])/std[None,:]).astype(np.float32); yt=torch.as_tensor(np.asarray(targets,dtype=np.int64),device=device); Xt=torch.as_tensor(xstd,device=device); N=xstd.shape[0]
 torch.use_deterministic_algorithms(True); ts=_seed_torch([304,int(seed),int(rotation),int(K),int(family_id),68]); torch.manual_seed(ts)
 if torch.cuda.is_available(): torch.cuda.manual_seed_all(ts)
 model=ImitationMLP(x.shape[1],C).to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4,foreach=False)
 for epoch in range(1,21):
  rng=np.random.default_rng(np.random.SeedSequence([303,int(seed),int(rotation),int(K),int(family_id),68,epoch])); perm=torch.as_tensor(rng.permutation(N),dtype=torch.long,device=device)
  for s in range(0,N,256):
   idx=perm[s:s+256]; opt.zero_grad(set_to_none=True); logits=model(Xt[idx]); loss=torch.nn.functional.cross_entropy(logits,yt[idx])
   if not torch.isfinite(loss): raise RuntimeError('non-finite imitation loss')
   loss.backward(); opt.step()
 state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; return {'type':'imitation_mlp','C':int(C),'ref_idx':int(ref_idx),'mean':mean.astype(np.float64),'std':std.astype(np.float64),'input_dim':int(x.shape[1]),'state_dict':state}

def fit_permuted_targets(delta_by_participant,seed,rotation,K,family_id):
 out=[]
 for p,d in delta_by_participant:
  pid=int(p.split('_')[1]); rng=np.random.default_rng(np.random.SeedSequence([2043,int(seed),int(rotation),int(K),int(family_id),pid])); perm=rng.permutation(d.shape[0]); out.append(d[perm])
 return np.concatenate(out,axis=0)

class N5FRunner:
 def __init__(self,policy,device):
  self.p=policy; self.type=policy['type']; self.C=int(policy['C']); self.ref_idx=int(policy['ref_idx']); self.device=device; self.model=None
  if self.type=='mlp_utility':
   self.model=UtilityMLP(policy['input_dim']).to(device); self.model.load_state_dict(policy['state_dict']); self.model.eval()
  elif self.type=='imitation_mlp':
   self.model=ImitationMLP(policy['input_dim'],self.C).to(device); self.model.load_state_dict(policy['state_dict']); self.model.eval()
 def predict(self,base_pre):
  x=np.asarray(base_pre,dtype=np.float64); N=x.shape[0]; C=self.C
  if self.type=='timing_age_ridge':
   age=np.repeat(x[:,729]/10.0,C)[:,None]; oh=np.tile(np.eye(C),(N,1)); X=np.column_stack([age,oh]); return (X@self.p['coef']+self.p['intercept']).reshape(N,C)
  if self.type=='full_ridge':
   d=build_ridge_full_design(x,self.p['mean'],self.p['std'],C); return (d@self.p['coef']+self.p['intercept']).reshape(N,C)
  if self.type=='mlp_utility':
   mean,std=self.p['mean'],self.p['std']; xstd=((x-mean[None,:])/std[None,:]).astype(np.float32); onehot=np.tile(np.eye(C,dtype=np.float32),(N,1)); X=torch.as_tensor(np.concatenate([np.repeat(xstd,C,axis=0),onehot],axis=1),dtype=torch.float32,device=self.device); outs=[]
   with torch.no_grad():
    for s in range(0,X.shape[0],4096): outs.append(self.model(X[s:s+4096]).detach().cpu().numpy())
   return np.concatenate(outs,axis=0).reshape(N,C)
  if self.type=='imitation_mlp':
   xstd=((x-self.p['mean'][None,:])/self.p['std'][None,:]).astype(np.float32); X=torch.as_tensor(xstd,device=self.device); outs=[]
   with torch.no_grad():
    for s in range(0,N,4096): outs.append(self.model(X[s:s+4096]).detach().cpu().numpy())
   return np.concatenate(outs,axis=0)
 def select(self,base_pre):
  pred=self.predict(base_pre)
  if self.type=='imitation_mlp': return np.argmax(pred,axis=1).astype(np.int64),pred
  return choose_utility_tie(pred,self.ref_idx),pred

def save_policy(path,policy):
 os.makedirs(os.path.dirname(path),exist_ok=True); torch.save(policy,path); return sha256_file(path)

def load_policy_p(path): return torch.load(path,map_location='cpu',weights_only=False)

def superblock_arrays(rotation,participant,repo,K,r):
 from pbn4_core import build_reference_history
 hist=build_reference_history(None,rotation,participant,repo,K,r,compute_targets=False) if False else None
 return None

def oracle_actions_family(delta,ref_idx):
 p=np.asarray(delta,dtype=np.float64); maxv=p.max(axis=1); act=np.argmax(p,axis=1); act[p[:,ref_idx]==maxv]=ref_idx; return act.astype(np.int64)

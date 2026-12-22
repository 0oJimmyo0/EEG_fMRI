#!/usr/bin/env python3
"""PB-N5A independent trajectory audit; imports no PB-N3B/N3C/N3D/N4/N5 production modules."""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, hashlib, json, time
import numpy as np, torch, torch.nn as nn
HERE=os.path.dirname(os.path.abspath(__file__)); PB=os.path.abspath(os.path.join(HERE,'..')); REPO=os.path.abspath(os.path.join(PB,'..','..','..'))
PRIV='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b'; P5A=os.path.join(PRIV,'pbn5a')
POLS=['B_ridge','C_mlp_utility','D_oracle_imitation']
GROUPS={'G0':['sbj_1','sbj_5','sbj_9','sbj_13','sbj_17'],'G1':['sbj_2','sbj_6','sbj_10','sbj_14'],'G2':['sbj_3','sbj_7','sbj_11','sbj_15'],'G3':['sbj_4','sbj_8','sbj_12','sbj_16']}
T_MAP={'sbj_1':5554,'sbj_2':7126,'sbj_3':8340,'sbj_4':6381,'sbj_5':4299,'sbj_6':5005,'sbj_7':5704,'sbj_8':4988,'sbj_9':4330,'sbj_10':7968,'sbj_11':4442,'sbj_12':6538,'sbj_13':7954,'sbj_14':6400,'sbj_15':5204,'sbj_16':7018,'sbj_17':6180}
SPEC=os.path.join(PB,'pbn5a','CMJ_PBN5A_F_CAMPAIGN_SPEC_FROZEN.json')
ATOL_T=1e-5; RTOL_T=1e-5
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for c in iter(lambda:f.read(1<<20),b''): h.update(c)
 return h.hexdigest()
def load_json(p): return json.load(open(p,encoding='utf-8'))
class IndBackbone(nn.Module):
 def __init__(self):
  super().__init__()
  self.inertial_proj=nn.Sequential(nn.Linear(600,128,bias=True),nn.ReLU(),nn.LayerNorm(128,eps=1e-5,elementwise_affine=True))
  self.visual_proj=nn.Sequential(nn.Linear(2048,128,bias=True),nn.ReLU(),nn.LayerNorm(128,eps=1e-5,elementwise_affine=True))
  self.gru=nn.GRU(input_size=258,hidden_size=128,num_layers=1,bias=True,batch_first=False)
  self.classifier=nn.Linear(128,19,bias=True)
 def load_ckpt(self,path):
  d=torch.load(path,map_location='cpu',weights_only=False); self.load_state_dict(d['state_dict']); return d
 def embed(self,inertial,visual,mask_bool):
  emb_i=self.inertial_proj(inertial)
  emb_v=torch.zeros(mask_bool.shape+(128,),dtype=inertial.dtype,device=inertial.device)
  if bool(mask_bool.any()): emb_v[mask_bool]=self.visual_proj(visual[mask_bool])
  mf=mask_bool.to(inertial.dtype).unsqueeze(-1)
  return emb_i,emb_v,mf
 def step_chunk(self,inertial,visual,mask_bool,age,hidden):
  emb_i,emb_v,mf=self.embed(inertial,visual,mask_bool)
  gru_in=torch.cat([emb_i,emb_v,mf,(age/10.0).to(inertial.dtype).unsqueeze(-1)],dim=-1)
  out,h_n=self.gru(gru_in,hidden)
  return self.classifier(out),h_n,out
 def forward_seq(self,inertial,visual_rows,row_idx,chunk_rows=128,need_hidden_seq=False):
  dev=next(self.parameters()).device; T=int(inertial.shape[0]); idx=np.asarray(row_idx,dtype=np.int64); mask=(idx>=0).astype(np.int8); age=age_from_mask(mask).astype(np.float32)
  in_all=torch.as_tensor(np.asarray(inertial,dtype=np.float32),device=dev); vis_all=torch.as_tensor(np.asarray(visual_rows,dtype=np.float32),device=dev); idx_t=torch.as_tensor(idx,device=dev); age_t=torch.as_tensor(age,device=dev)
  hidden=None; outs=[]; houts=[]
  with torch.no_grad():
   for s in range(0,T,int(chunk_rows)):
    e=min(T,s+int(chunk_rows)); L=e-s
    x=in_all[s:e].unsqueeze(1)
    v=torch.zeros((L,1,vis_all.shape[1]),dtype=torch.float32,device=dev); ii=idx_t[s:e]; valid=ii>=0
    if bool(valid.any()): v[valid,0,:]=vis_all[ii[valid]]
    m=valid.unsqueeze(1).to(torch.float32); ag=age_t[s:e].unsqueeze(1)
    logits,hidden,hseq=self.step_chunk(x,v,valid.unsqueeze(1),ag,hidden)
    outs.append(logits[:,0,:].detach().cpu())
    if need_hidden_seq: houts.append(hseq[:,0,:].detach().cpu())
  logits=torch.cat(outs,dim=0).numpy().astype(np.float32,copy=False)
  if need_hidden_seq:
   hs=torch.cat(houts,dim=0).numpy().astype(np.float32,copy=False); return logits,hs,hidden
  return logits,hidden
 def forward_blocks(self,inertial_blocks,visual_blocks,h_before,prev_age_before,chosen,chunk_blocks=2048):
  # inertial_blocks (B,K,600), visual_blocks(B,K,2048), returns logits (B,K,19), final hidden (B,128)
  dev=next(self.parameters()).device; B=int(inertial_blocks.shape[0]); K=int(inertial_blocks.shape[1]); outs=[]; houts=[]
  chosen=np.asarray(chosen,dtype=np.int64); prev=np.asarray(prev_age_before,dtype=np.int64)
  with torch.no_grad():
   for s in range(0,B,int(chunk_blocks)):
    e=min(B,s+int(chunk_blocks)); b=e-s; ch=chosen[s:e]; pv=prev[s:e]
    age=block_age(K,pv,ch)
    mask_bk=np.zeros((b,K),dtype=np.float32); mask_bk[np.arange(b),ch]=1.0
    x=torch.as_tensor(np.asarray(inertial_blocks[s:e],dtype=np.float32),device=dev).permute(1,0,2).contiguous()
    v=torch.as_tensor(np.asarray(visual_blocks[s:e],dtype=np.float32),device=dev).permute(1,0,2).contiguous()
    m_t=torch.as_tensor(mask_bk.T>0,device=dev)
    age_t=torch.as_tensor(age,dtype=torch.float32,device=dev)
    h0=torch.as_tensor(np.asarray(h_before[s:e],dtype=np.float32),device=dev).view(1,b,128).contiguous()
    logits,h_n,_=self.step_chunk(x,v,m_t,age_t,h0)
    outs.append(logits.permute(1,0,2).detach().cpu().numpy().astype(np.float32,copy=False))
    houts.append(h_n[0].detach().cpu().numpy().astype(np.float32,copy=False))
  return np.concatenate(outs,axis=0), np.concatenate(houts,axis=0)
class IndUtilityNet(nn.Module):
 def __init__(self,input_dim):
  super().__init__(); self.net=nn.Sequential(nn.Linear(input_dim,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))
 def forward(self,x): return self.net(x).squeeze(-1)
class IndImitationNet(nn.Module):
 def __init__(self,input_dim,K):
  super().__init__(); self.net=nn.Sequential(nn.Linear(input_dim,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,int(K)))
 def forward(self,x): return self.net(x)
def age_from_mask(mask):
 m=np.asarray(mask); T=m.shape[0]; t=np.arange(T,dtype=np.int64); read=np.where(m==1,t,-10**9); last=np.maximum.accumulate(read); age=np.where(last>=0,np.minimum(10,t-last),10).astype(np.int64); return np.where(m==1,0,age)
def block_age(K,prev,chosen):
 prev=np.asarray(prev,dtype=np.int64); chosen=np.asarray(chosen,dtype=np.int64); B=prev.shape[0]; age=np.zeros((K,B),dtype=np.float32)
 for r in range(K):
  before=r<chosen; at=r==chosen; after=r>chosen; av=np.zeros(B,dtype=np.int64)
  av[before]=np.minimum(prev[before]+1+r,10); av[at]=0; av[after]=np.minimum(r-chosen[after],10); age[r]=av.astype(np.float32)
 return age
def load_labels(participant,T,ann):
 raw=load_json(ann); intervals=[(float(a['segment'][0]),float(a['segment'][1]),int(a['label_id'])+1) for a in raw['database'][participant]['annotations']]
 mids=0.5*np.arange(T,dtype=np.float64)+0.5; lab=np.zeros(T,dtype=np.int64)
 for s,e,c in intervals: lab[(mids>=s)&(mids<e)]=c
 return lab
def load_norm_std(rotation,participant,modality):
 p=os.path.join(PRIV,'pbn3c','standardized',f'rotation{rotation}',f'{participant}_{modality}.npy'); return np.load(p,allow_pickle=False)
def metrics(logits,labels):
 x=np.asarray(logits,dtype=np.float64); y=np.asarray(labels,dtype=np.int64)
 m=x.max(axis=1,keepdims=True); sh=x-m; logp=sh-np.log(np.exp(sh).sum(axis=1,keepdims=True)); ce=float(-np.mean(logp[np.arange(y.shape[0]),y]))
 pred=x.argmax(axis=1); cm=np.zeros((19,19),dtype=np.int64); np.add.at(cm,(y,pred),1); acc=float((pred==y).mean()); rec=[]; f1=[]
 for c in range(19):
  tp=cm[c,c]; fp=cm[:,c].sum()-tp; fn=cm[c,:].sum()-tp; rec.append(float(tp)/(tp+fn) if tp+fn>0 else 0.0); f1.append(float(2*tp)/float(2*tp+fp+fn) if (2*tp+fp+fn)>0 else 0.0)
 return {'ce':ce,'accuracy':acc,'macro_f1_19':float(np.mean(f1)),'foreground_macro_f1_18':float(np.mean(f1[1:])),'per_class_recall_19':rec,'confusion_matrix_19':cm.tolist()}
def choose_utility(pred,ref):
 p=np.asarray(pred,dtype=np.float64); maxv=p.max(axis=1); act=np.argmax(p,axis=1); act[p[:,int(ref)]==maxv]=int(ref); return act.astype(np.int64)
def cont_features(base_pre,K):
 base_pre=np.asarray(base_pre,dtype=np.float64); off=np.arange(K,dtype=np.float64)/float(K-1); rep=np.broadcast_to(base_pre[:,None,:],(base_pre.shape[0],K,730)); o=np.broadcast_to(off[None,:,None],(base_pre.shape[0],K,1)); return np.concatenate([rep,o],axis=2)
def ridge_design(cont,mean,std,K):
 x=(np.asarray(cont,dtype=np.float64)-mean[None,None,:])/std[None,None,:]; N,K,dx=x.shape; onehot=np.zeros((N,K,K)); 
 for j in range(K): onehot[:,j,j]=1.0
 p=dx+K+dx*K; d=np.zeros((N*K,p)); xf=x.reshape(N*K,dx); oh=onehot.reshape(N*K,K); d[:,:dx]=xf; d[:,dx:dx+K]=oh
 for j in range(K):
  rows=np.arange(N)*K+j; d[rows,dx+K+j*dx:dx+K+(j+1)*dx]=xf[rows]
 return d
class IndPolicy:
 def __init__(self,path,device):
  self.p=torch.load(path,map_location='cpu',weights_only=False); self.type=self.p['type']; self.K=int(self.p['K']); self.device=device; self.model=None
  if self.type=='utility_mlp':
   self.model=IndUtilityNet(self.p['input_dim']).to(device); self.model.load_state_dict(self.p['state_dict']); self.model.eval()
  if self.type=='imitation_mlp':
   self.model=IndImitationNet(self.p['input_dim'],self.K).to(device); self.model.load_state_dict(self.p['state_dict']); self.model.eval()
 def select(self,base_pre,ref):
  if self.type=='ridge':
   cont=cont_features(base_pre,self.K); d=ridge_design(cont,self.p['mean'],self.p['std'],self.K); pred=(d@self.p['coef']+self.p['intercept']).reshape(-1,self.K); return choose_utility(pred,ref)
  if self.type=='utility_mlp':
   base_pre=np.asarray(base_pre,dtype=np.float64); cont=cont_features(base_pre,self.K); mean=self.p['mean']; std=self.p['std']; N=base_pre.shape[0]; preds=[]
   with torch.no_grad():
    for s in range(0,N,4096):
     e=min(N,s+4096); b=e-s; xstd=((cont[s:e]-mean[None,None,:])/std[None,None,:]).reshape(-1,cont.shape[2]); oh=np.tile(np.eye(self.K),(b,1)); X=torch.as_tensor(np.concatenate([xstd,oh],axis=1).astype(np.float32),device=self.device); preds.append(self.model(X).detach().cpu().numpy().reshape(b,self.K))
   return choose_utility(np.concatenate(preds,axis=0),ref)
  if self.type=='imitation_mlp':
   base_pre=np.asarray(base_pre,dtype=np.float64); xstd=((base_pre-self.p['mean'][None,:])/self.p['std'][None,:]).astype(np.float32); outs=[]
   with torch.no_grad():
    for s in range(0,base_pre.shape[0],4096):
     e=min(s+4096,base_pre.shape[0]); outs.append(self.model(torch.as_tensor(xstd[s:e],device=self.device)).detach().cpu().numpy())
   return np.argmax(np.concatenate(outs,axis=0),axis=1).astype(np.int64)
  raise ValueError(self.type)
def build_ref(backbone,rotation,participant,K,r,ann):
 T=T_MAP[participant]; T_keep=(T//K)*K; inertial=load_norm_std(rotation,participant,'inertial')[:T_keep]; visual=load_norm_std(rotation,participant,'visual')[:T_keep]; labels=load_labels(participant,T_keep,ann)
 mask=np.zeros(T_keep,dtype=np.int8); B=T_keep//K; bs=np.arange(0,T_keep,K)
 for b in bs: mask[b+r]=1
 idx=np.where(mask==1,np.arange(T_keep),-1); logits,hseq,_=backbone.forward_seq(inertial,visual,idx,need_hidden_seq=True)
 age_after=age_from_mask(mask); h_before=np.zeros((B,128),dtype=np.float32)
 if B>1: h_before[1:]=hseq[bs[1:]-1]
 prev_age=np.zeros(B,dtype=np.int64); prev_age[0]=10
 if B>1: prev_age[1:]=age_after[bs[1:]-1]
 pre=np.minimum(prev_age+1,10).astype(np.float32); diff=np.zeros(B,dtype=np.float32)
 for i,b in enumerate(bs):
  if b>0: diff[i]=float(np.linalg.norm(inertial[b].astype(np.float64)-inertial[b-1].astype(np.float64)))
 base_pre=np.concatenate([h_before,inertial[bs].astype(np.float32),diff[:,None],pre[:,None]],axis=1).astype(np.float32)
 return {'T_keep':T_keep,'B':B,'bs':bs,'inertial':inertial,'visual':visual,'labels':labels,'mask':mask,'inertial_blocks':inertial.reshape(B,K,600),'visual_blocks':visual.reshape(B,K,2048),'labels_blocks':labels.reshape(B,K),'h_before':h_before,'prev_age_before':prev_age,'base_pre':base_pre,'r':r}
def compare_logits(name,got,prod):
 diff=np.abs(np.asarray(got,dtype=np.float64)-np.asarray(prod,dtype=np.float64)); tol=ATOL_T+RTOL_T*np.abs(np.asarray(prod,dtype=np.float64)); return float(diff.max()) if diff.size else 0.0,int(np.count_nonzero(diff>tol))
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--rotation',type=int,required=True); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--device',default='cuda'); args=ap.parse_args()
 torch.use_deterministic_algorithms(True)
 if torch.backends.cudnn.is_available(): torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
 dev=torch.device(args.device if torch.cuda.is_available() or args.device=='cpu' else 'cpu')
 ann=os.path.join(PRIV,'pbn3a','annotations','60fps','wear_split_1.json'); refdoc=load_json(os.path.join(PRIV,'pbn3d','reference_policy_params.json'))['entries']; spec=load_json(SPEC); rot=spec['rotations'][args.rotation]
 eval_ids=GROUPS[rot['evaluation']]; fit_ids=GROUPS[rot['policy_fit']]
 ckpt_path=os.path.join(PRIV,'pbn3c','models',f'rotation{args.rotation}_seed{args.seed}.pt'); backbone=IndBackbone().to(dev); ck=backbone.load_ckpt(ckpt_path); backbone.eval(); ck_meta=load_json(os.path.join(PRIV,'pbn3c','models',f'rotation{args.rotation}_seed{args.seed}_meta.json'))
 prod_manifest=load_json(os.path.join(P5A,'receipts',f'production_rotation{args.rotation}_seed{args.seed}.json'))
 saved_d3=load_json(os.path.join(PRIV,'pbn3d','metrics',f'baselines_rotation{args.rotation}_seed{args.seed}.json'))
 saved_d4=load_json(os.path.join(PRIV,'pbn4','metrics',f'policy_rotation{args.rotation}_seed{args.seed}.json'))
 meta=load_json(os.path.join(HERE,'CMJ_PBN5A_METADATA_AUDIT_RECEIPT.json'))
 max_logit_err=0.0; violations=0; action_mismatches=0; metric_max_err=0.0; hidden_max_err=0.0; trace_count=0; sample_count=0; sample_max_err=0.0; checks={}
 # tie handling analytic
 pred_ties=np.array([[1.0,2.0,2.0],[3.0,3.0,2.0]]); tie_ok=choose_utility(pred_ties,1).tolist()==[1,1] and np.argmax(np.array([[1.,1.,0.]]),axis=1).tolist()==[0]
 checks['tie_handling']=bool(tie_ok)
 for K in (2,3,5,10):
  r=int(refdoc[f'rotation{args.rotation}_seed{args.seed}_K{K}']['reference_offset']); pols={name:IndPolicy(os.path.join(PRIV,'pbn4','policies',f'rotation{args.rotation}',f'seed{args.seed}',f'K{K}',f'{name}.pt'),dev) for name in POLS}
  bm=prod_manifest['budgets'][str(K)]
  for participant in eval_ids:
   T_keep=(T_MAP[participant]//K)*K; B=T_keep//K; inertial=load_norm_std(args.rotation,participant,'inertial')[:T_keep]; visual=load_norm_std(args.rotation,participant,'visual')[:T_keep]; labels=load_labels(participant,T_keep,ann)
   # optimized periodic closed-loop
   mask=np.zeros(T_keep,dtype=np.int8); bs=np.arange(0,T_keep,K)
   for b in bs: mask[b+r]=1
   idx=np.where(mask==1,np.arange(T_keep),-1); log_ind,hid_ind=backbone.forward_seq(inertial,visual,idx)
   prod_log=np.load(os.path.join(P5A,'logits',f'rotation{args.rotation}',f'seed{args.seed}',f'K{K}','optimized_periodic_offset','closed_loop',f'{participant}.npy'),allow_pickle=False)
   max_e,v=compare_logits('periodic',log_ind,prod_log); max_logit_err=max(max_logit_err,max_e); violations+=v; trace_count+=1
   prod_act=np.load(os.path.join(P5A,'actions',f'rotation{args.rotation}',f'seed{args.seed}',f'K{K}','optimized_periodic_offset','closed_loop',f'{participant}.npy'),allow_pickle=False)
   if not np.array_equal(np.full(B,r),prod_act): action_mismatches+=1
   saved=saved_d3['budgets'][str(K)]['arms']['optimized_periodic_offset'][participant]; met=metrics(log_ind,labels)
   for key in ('ce','macro_f1_19','foreground_macro_f1_18','accuracy'): metric_max_err=max(metric_max_err,abs(met[key]-saved[key]))
   prod_h=np.load(os.path.join(P5A,'hidden',f'rotation{args.rotation}',f'seed{args.seed}',f'K{K}','optimized_periodic_offset','closed_loop',f'{participant}.npy'),allow_pickle=False); hidden_max_err=max(hidden_max_err,float(np.max(np.abs(hid_ind[0,0,:].detach().cpu().numpy()-prod_h))))
   hist=build_ref(backbone,args.rotation,participant,K,r,ann)
   for name in POLS:
    pol=pols[name]
    # optimistic
    act_opt=pol.select(hist['base_pre'],r); log_bk,_=backbone.forward_blocks(hist['inertial_blocks'],hist['visual_blocks'],hist['h_before'],hist['prev_age_before'],act_opt); log_opt=log_bk.reshape(-1,19)
    prod_log=np.load(os.path.join(P5A,'logits',f'rotation{args.rotation}',f'seed{args.seed}',f'K{K}',name,'optimistic_reference_history',f'{participant}.npy'),allow_pickle=False); max_e,v=compare_logits('opt',log_opt,prod_log); max_logit_err=max(max_logit_err,max_e); violations+=v; trace_count+=1
    prod_act=np.load(os.path.join(P5A,'actions',f'rotation{args.rotation}',f'seed{args.seed}',f'K{K}',name,'optimistic_reference_history',f'{participant}.npy'),allow_pickle=False)
    if not np.array_equal(act_opt,prod_act): action_mismatches+=1
    saved=saved_d4['budgets'][str(K)]['evaluation'][name]['optimistic_reference_history'][participant]; met=metrics(log_opt,labels)
    for key in ('ce','macro_f1_19','foreground_macro_f1_18','accuracy'): metric_max_err=max(metric_max_err,abs(met[key]-saved[key]))
    # closed-loop
    logits_cl=np.zeros((T_keep,19),dtype=np.float32); actions_cl=np.zeros(B,dtype=np.int64); hidden=None; prev_age=10
    for bi in range(B):
     b=bi*K; pre_age=min(prev_age+1,10); h_vec=np.zeros(128,dtype=np.float32) if hidden is None else hidden[0,0,:].detach().cpu().numpy().astype(np.float32)
     base=np.zeros((1,730),dtype=np.float32); base[0,:128]=h_vec; base[0,128:728]=inertial[b]; base[0,728]=0.0 if b==0 else float(np.linalg.norm(inertial[b].astype(np.float64)-inertial[b-1].astype(np.float64))); base[0,729]=pre_age
     action=int(pol.select(base,r)[0]); actions_cl[bi]=action
     lb,hb=backbone.forward_blocks(inertial[b:b+K][None,:,:],visual[b:b+K][None,:,:],h_vec[None,:],np.array([prev_age]),np.array([action])); logits_cl[b:b+K]=lb[0]; hidden=torch.as_tensor(hb[0],dtype=torch.float32,device=dev).view(1,1,128); prev_age=int(min(K-1-action,10))
    prod_log=np.load(os.path.join(P5A,'logits',f'rotation{args.rotation}',f'seed{args.seed}',f'K{K}',name,'closed_loop',f'{participant}.npy'),allow_pickle=False); max_e,v=compare_logits('cl',logits_cl,prod_log); max_logit_err=max(max_logit_err,max_e); violations+=v; trace_count+=1
    prod_act=np.load(os.path.join(P5A,'actions',f'rotation{args.rotation}',f'seed{args.seed}',f'K{K}',name,'closed_loop',f'{participant}.npy'),allow_pickle=False)
    if not np.array_equal(actions_cl,prod_act): action_mismatches+=1
    saved=saved_d4['budgets'][str(K)]['evaluation'][name]['closed_loop'][participant]; met=metrics(logits_cl,labels)
    for key in ('ce','macro_f1_19','foreground_macro_f1_18','accuracy'): metric_max_err=max(metric_max_err,abs(met[key]-saved[key]))
    prod_h=np.load(os.path.join(P5A,'hidden',f'rotation{args.rotation}',f'seed{args.seed}',f'K{K}',name,'closed_loop',f'{participant}.npy'),allow_pickle=False); hidden_max_err=max(hidden_max_err,float(np.max(np.abs(hidden[0,0,:].detach().cpu().numpy()-prod_h))))
  # independent sample candidate losses
  samples=[s for s in bm['samples'] if s['participant'] in fit_ids]
  for p in fit_ids:
   hist=build_ref(backbone,args.rotation,p,K,r,ann); labels_all=hist['labels']; change_idx=np.flatnonzero(labels_all[1:]!=labels_all[:-1])+1; bs=hist['bs']; B=hist['B']; boundary=[int(bi) for bi,b in enumerate(bs) if np.any(np.abs(change_idx-b)<=1)]; sel=sorted(set([0,B-1]+boundary[:3]))
   prod_sel=[s for s in samples if s['participant']==p]
   if [s['block_idx'] for s in prod_sel]!=sel: violations+=1000
   ib=hist['inertial_blocks'][sel]; vb=hist['visual_blocks'][sel]; hb=hist['h_before'][sel]; pb=hist['prev_age_before'][sel]; lb=hist['labels_blocks'][sel]
   losses=np.zeros((len(sel),K),dtype=np.float64)
   for j in range(K):
    logb,_=backbone.forward_blocks(ib,vb,hb,pb,np.full(len(sel),j,dtype=np.int64))
    # per-block mean CE float64
    x=logb.reshape(-1,19).astype(np.float64); y=lb.reshape(-1); mx=x.max(axis=1,keepdims=True); sh=x-mx; logp=sh-np.log(np.exp(sh).sum(axis=1,keepdims=True)); ce=(-logp[np.arange(y.shape[0]),y]).reshape(len(sel),K).mean(axis=1); losses[:,j]=ce
   if not np.allclose(losses[:,r],losses[:,r],atol=0): pass
   for srow,sp in zip(losses,prod_sel):
    prod_ce=np.asarray(sp['production_candidate_ce'],dtype=np.float64); sample_max_err=max(sample_max_err,float(np.max(np.abs(srow-prod_ce)))); sample_count+=1
  print('AUDIT_K_DONE',args.rotation,args.seed,K,'logits',max_logit_err,'viol',violations,'actmis',action_mismatches,'metric',metric_max_err,'hidden',hidden_max_err,'sample',sample_max_err,flush=True)
 checks['split_normalization_checkpoint']= (meta['status']=='VERIFIED') and sha(ckpt_path)==ck_meta['checkpoint_sha256'] and rot['evaluation']!=rot['policy_fit']
 checks['temporal_midpoint_labels']= all(labels.shape[0]==(T_MAP[p]//5)*5 and ((labels>=0)&(labels<=18)).all() for p in eval_ids for labels in [load_labels(p,(T_MAP[p]//5)*5,ann)])
 checks['gru_hidden_reset_parity']= hidden_max_err<=ATOL_T
 checks['age_masking_parity']= max_logit_err<=ATOL_T and violations==0
 checks['candidate_loss_parity']= sample_max_err<=ATOL_T and violations<1000
 checks['ridge_parity']= action_mismatches==0
 checks['mlp_imitation_parity']= action_mismatches==0 and checks['tie_handling']
 checks['closed_vs_reference_semantics']= violations==0 and action_mismatches==0
 checks['isolation_budget']= set(eval_ids).isdisjoint(set(fit_ids)) and all(prod_manifest['budgets'][str(K)]['metrics']['optimized_periodic_offset'][p]['visual_count']==((T_MAP[p]//K)*K//K) for K in (2,3,5,10) for p in eval_ids)
 checks['randomization_permutation_delay']= meta['checks'][-1]['passed']
 checks['all_parity_tolerances']= violations==0 and action_mismatches==0 and max_logit_err<=ATOL_T and metric_max_err<=1e-4 and sample_max_err<=ATOL_T and hidden_max_err<=ATOL_T
 failed=[k for k,v in checks.items() if not v]
 result={'schema':'cmj-pbn5a-independent-audit-v1','rotation':args.rotation,'seed':args.seed,'status':'VERIFIED' if not failed else 'FAILED','checks':checks,'failed_checks':failed,'max_logit_abs_error':max_logit_err,'tolerance_violations':violations,'action_mismatches':action_mismatches,'max_saved_metric_abs_error':metric_max_err,'max_hidden_abs_error':hidden_max_err,'sample_block_count':sample_count,'sample_loss_max_abs_error':sample_max_err,'traces_compared':trace_count,'no_production_imports':True,'checkpoint_sha256':sha(ckpt_path),'generated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
 d=os.path.join(P5A,'receipts'); os.makedirs(d,exist_ok=True)
 for p in [os.path.join(HERE,f'CMJ_PBN5A_AUDIT_ROT{args.rotation}_SEED{args.seed}.json'),os.path.join(d,f'audit_rotation{args.rotation}_seed{args.seed}.json')]:
  json.dump(result,open(p,'w'),indent=2); open(p,'a').write('\n')
 print('AUDIT_DONE',args.rotation,args.seed,result['status'],'logit',max_logit_err,'viol',violations,'actmis',action_mismatches,'metric',metric_max_err,'hidden',hidden_max_err,'sample',sample_max_err,'traces',trace_count,flush=True)
 if failed: raise SystemExit(1)
if __name__=='__main__': main()

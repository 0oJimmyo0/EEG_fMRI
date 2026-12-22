#!/usr/bin/env python3
"""PB-N5D extended-horizon supervision H={1,2,4} blocks, K={5,10}."""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, json, sys, time
import numpy as np, torch
HERE=os.path.dirname(os.path.abspath(__file__)); PB=os.path.abspath(os.path.join(HERE,'..'))
for rel in ('../pbn3b','../pbn3c','../pbn3d','../pbn4'):
 p=os.path.abspath(os.path.join(HERE,rel))
 if p not in sys.path: sys.path.insert(0,p)
if HERE not in sys.path: sys.path.insert(0,HERE)
from pbn5df_core import *
from pbn4_core import (PBN4_PRIV, PolicyRunner, build_reference_history, candidate_losses_for_blocks, load_policy, block_age_matrix, prev_age_after_block, choose_utility_actions, fit_policy_B)
P5D='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn5d'
def _seed_torch(seq): return int(np.random.SeedSequence(seq).generate_state(1)[0])
def build_horizon_data(model,rotation,participant,repo,K,r,H,need_verify=False):
 hist=build_reference_history(model,rotation,participant,repo,K,r,compute_targets=False); B=hist['n_blocks']; common=np.arange(0,max(0,B-3)); base=hist['base_pre'][common].astype(np.float32) if common.size else np.zeros((0,730),dtype=np.float32); prev=hist['prev_age_before'][common]; hb=hist['h_before'][common]; Bc=common.size
 if Bc==0: return base,np.zeros((0,K),dtype=np.float64)
 if H==1:
  # reproduce historical PB-N4 candidate targets exactly using unchanged PB-N4 block replay on full reference-history blocks, then slice common starts
  hist_full=hist; labels_full=hist_full['labels_blocks']; losses_prod=candidate_losses_for_blocks(model,hist_full['inertial_blocks'],hist_full['visual_blocks'],hist_full['h_before'],hist_full['prev_age_before'],labels_full,K); delta_full=losses_prod[:,r][:,None]-losses_prod; delta=delta_full[common].astype(np.float64); err=0.0
  if need_verify:
   # independent generic replay with matching PB-N4 block chunking; compare full-block candidate losses
   Bfull=hist_full['n_blocks']; ce_gen=np.zeros((Bfull,K),dtype=np.float64); L=K; base_masks=np.zeros((Bfull,L),dtype=bool)
   for j in range(K):
    base_masks[:,:]=False; base_masks[:,j]=True; lg=replay_general(model,hist_full['inertial_blocks'],hist_full['visual_blocks'],hist_full['h_before'],hist_full['prev_age_before'],base_masks,chunk_blocks=2048); ce_gen[:,j]=ce_per_sample(lg,labels_full)
   delta_gen=ce_gen[:,r][:,None]-ce_gen; err=float(np.max(np.abs(delta_gen[common]-delta)))
  return base,delta,err
 T_keep=hist['T_keep']; L=H*K; starts=common*K; rows=starts[:,None]+np.arange(L)[None,:]; inertial=hist['inertial_blocks'].reshape(T_keep,600); visual=hist['visual_blocks'].reshape(T_keep,2048); labels=hist['labels_blocks'].reshape(T_keep)
 ins=inertial[rows]; vis=visual[rows]; labs=labels[rows]; positions=[0]+[m*K+r for m in range(1,H)]; masks=masks_for_positions(Bc,L,[positions]*Bc); ce=np.zeros((Bc,K),dtype=np.float64)
 for j in range(K):
  pos_j=[j]+[m*K+r for m in range(1,H)]; masks[:,:]=False
  for p in pos_j: masks[:,p]=True
  logits=replay_general(model,ins,vis,hb,prev,masks,chunk_blocks=256); ce[:,j]=ce_per_sample(logits,labs)
 delta=ce[:,r][:,None]-ce
 return base,delta,None
def fit_mlp_h(df,delta_base,delta,seed,rotation,K,H,r,device):
 from pbn4_core import continuous_candidate_features,compute_policy_standardization
 cont=continuous_candidate_features(delta_base,K,'full'); mean,std=compute_policy_standardization(cont); xstd=((cont-mean[None,None,:])/std[None,None,:]).reshape(-1,cont.shape[2]); onehot=np.tile(np.eye(K),(delta_base.shape[0],1)); X=np.concatenate([xstd,onehot],axis=1).astype(np.float32); y=delta.reshape(-1).astype(np.float32); M=X.shape[0]
 ts=_seed_torch([304,int(seed),int(rotation),int(K),50+int(H),2]); torch.manual_seed(ts)
 if torch.cuda.is_available(): torch.cuda.manual_seed_all(ts)
 model=UtilityMLP(X.shape[1]).to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4,foreach=False); Xt=torch.as_tensor(X,device=device); yt=torch.as_tensor(y,device=device)
 for ep in range(1,21):
  rng=np.random.default_rng(np.random.SeedSequence([303,int(seed),int(rotation),int(K),50+int(H),2,ep])); perm=torch.as_tensor(rng.permutation(M),dtype=torch.long,device=device)
  for s in range(0,M,256):
   idx=perm[s:s+256]; opt.zero_grad(set_to_none=True); pred=model(Xt[idx]); loss=torch.mean((pred-yt[idx])**2); loss.backward(); opt.step()
 state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; return {'type':'utility_mlp','K':int(K),'ref_offset':int(r),'mean':mean.astype(np.float64),'std':std.astype(np.float64),'input_dim':int(X.shape[1]),'state_dict':state}
def capture_closed_loop(model,runner,rotation,participant,repo,K,r,device):
 T=EXPECTED_T[int(participant.split('_')[1])]; T_keep=(T//K)*K; inertial=load_standardized(rotation,participant,'inertial')[:T_keep]; visual=load_standardized(rotation,participant,'visual')[:T_keep]; ps=ParticipantSlice(rotation,participant,repo); diff=ps.diff_norm[:T_keep]; B=T_keep//K; logits=np.zeros((T_keep,19),dtype=np.float32); actions=np.zeros(B,dtype=np.int64); hidden=new_zero_hidden(model); prev_age=10
 for bi in range(B):
  b=bi*K; pre_age=min(prev_age+1,10); h_vec=hidden[0,0,:].detach().cpu().numpy().astype(np.float32); base=np.zeros((1,730),dtype=np.float32); base[0,:128]=h_vec; base[0,128:728]=inertial[b]; base[0,728]=diff[b]; base[0,729]=pre_age; action=int(runner.select(base,r)[0][0]); actions[bi]=action
  x=torch.as_tensor(inertial[b:b+K][None,:,:],dtype=torch.float32,device=device).permute(1,0,2).contiguous(); v=torch.as_tensor(visual[b:b+K][None,:,:],dtype=torch.float32,device=device).permute(1,0,2).contiguous(); mb=np.zeros((1,K),dtype=np.float32); mb[0,action]=1.0; mask=torch.as_tensor(mb.T,dtype=torch.float32,device=device); age=torch.as_tensor(block_age_matrix(K,np.array([prev_age]),np.array([action])),dtype=torch.float32,device=device)
  with torch.no_grad(): lb,hnew=model(x,v,mask,age,hidden)
  logits[b:b+K]=lb[:,0,:].detach().cpu().numpy(); hidden=hnew; prev_age=int(prev_age_after_block(K,np.array([action]))[0])
 return logits,actions
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--rotation',type=int,required=True); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--device',default='cuda'); args=ap.parse_args(); torch.use_deterministic_algorithms(True)
 if torch.backends.cudnn.is_available(): torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
 dev=torch.device(args.device if torch.cuda.is_available() or args.device=='cpu' else 'cpu'); model,_,ckpath=load_frozen_model(args.rotation,args.seed,device=dev); repo=WearDevRepository(); rot=rotations()[args.rotation]; ref=json.load(open(os.path.join(PBN4_PRIV.replace('pbn4','pbn3d'),'reference_policy_params.json')))['entries']; fit_ids=rot['policy_fit']; ev_ids=rot['evaluation']; saved4=json.load(open(os.path.join(PBN4_PRIV,'metrics',f'policy_rotation{args.rotation}_seed{args.seed}.json')))
 out={'schema':'cmj-pbn5d-private-results-v1','rotation':args.rotation,'seed':args.seed,'checkpoint_sha256':sha256_file(ckpath),'budgets':{},'diagnostics':{},'policy_hashes':{}}
 for K in (5,10):
  r=int(ref[f'rotation{args.rotation}_seed{args.seed}_K{K}']['reference_offset']); pol_root=os.path.join(P5D,'policies',f'rotation{args.rotation}',f'seed{args.seed}',f'K{K}'); metrics={}; diag={}
  # training data per H policyfit
  deltas_by_H={}; base_by_participant={}; deltas_by_participant_by_H={H:{} for H in (1,2,4)}
  for H in (1,2,4):
   bps=[]; ds=[]; errs=[]
   for p in fit_ids:
    base,delta,err=build_horizon_data(model,args.rotation,p,repo,K,r,H,need_verify=(H==1)); bps.append(base); ds.append(delta); deltas_by_participant_by_H[H][p]=delta; errs.append(err)
   base_all=np.concatenate(bps,axis=0); delta_all=np.concatenate(ds,axis=0); deltas_by_H[H]=(base_all,delta_all)
   ridge=fit_policy_B(base_all,delta_all,K,r,mode='full'); mlp=fit_mlp_h(None,base_all,delta_all,args.seed,args.rotation,K,H,r,dev)
   for name,pol in (('ridge',ridge),('mlp',mlp)):
    fp=os.path.join(pol_root,f'H{H}_{name}.pt'); out['policy_hashes'][f'K{K}_H{H}_{name}']=save_policy(fp,pol)
   if H==1:
    out['diagnostics'][f'K{K}_H1_reference_target_verification']={'n_policyfit_participants':len(fit_ids),'max_abs_error_vs_pbn4':max([x for x in errs if x is not None] or [0.0])}
  # diagnostics on policyfit common starts across horizons
  diagK={}; base_all1,d1=deltas_by_H[1]
  # every participant may have different N; compute per participant
  for H in (2,4):
   sp_vals=[]; top_agree=[]; sign_rev=0; entries=0; imm_vals=[]; down_vals=[]
   # align per participant blocks: deltas_by_participant_by_H[H][p] and H1 same shape
   for p in fit_ids:
    d1p=deltas_by_participant_by_H[1][p]; dHp=deltas_by_participant_by_H[H][p]; n=min(d1p.shape[0],dHp.shape[0]); d1p=d1p[:n]; dHp=dHp[:n]
    # spearman per block
    # own row Spearman
    def rank(v):
     o=np.argsort(v,kind='mergesort'); r=np.empty(len(v)); i=0
     while i<len(v):
      j=i+1
      while j<len(v) and v[o[j]]==v[o[i]]: j+=1
      r[o[i:j]]=(i+j-1)/2+1; i=j
     return r
    for i in range(n):
     x=d1p[i]; y=dHp[i]
     if not (np.all(x==x[0]) or np.all(y==y[0])):
      rx=rank(x)-rank(x).mean(); ry=rank(y)-rank(y).mean(); den=np.sqrt(np.dot(rx,rx)*np.dot(ry,ry)); sp_vals.append(float(np.dot(rx,ry)/den) if den>0 else None)
     a1=choose_utility_actions(d1p[i][None,:],r)[0]; aH=choose_utility_actions(dHp[i][None,:],r)[0]; top_agree.append(int(a1==aH))
     imm_vals.append(d1p[i]); down_vals.append(dHp[i]-d1p[i]); rev=((d1p[i]>0)&(dHp[i]<0))|((d1p[i]<0)&(dHp[i]>0)); sign_rev+=int(rev.sum()); entries+=rev.size
   vals=[x for x in sp_vals if x is not None]; imm=np.concatenate(imm_vals,axis=0); down=np.concatenate(down_vals,axis=0)
   diagK[f'H{H}_vs_H1']={'spearman_defined_blocks':len(vals),'spearman_mean':float(np.mean(vals)) if vals else None,'top_action_agreement':float(np.mean(top_agree)) if top_agree else None,'sign_reversal_candidate_entries':int(sign_rev),'sign_reversal_total_entries':int(entries),'sign_reversal_fraction':float(sign_rev/entries) if entries else None,'immediate_delta1_mean':float(imm.mean()),'immediate_delta1_var':float(imm.var()),'downstream_deltaH_minus_delta1_mean':float(down.mean()),'downstream_deltaH_minus_delta1_var':float(down.var())}
  out['diagnostics'][f'K{K}_horizon_ranking']=diagK
  # evaluation all retained and common support
  for p in ev_ids:
   T=EXPECTED_T[int(p.split('_')[1])]; T_keep=(T//K)*K; common_len=max(0,T_keep-3*K); labels=repo.get_labels(p)[:T_keep]
   p_metrics={}
   for H in (1,2,4):
    for name in ('ridge','mlp'):
     pol=load_policy_p(os.path.join(pol_root,f'H{H}_{name}.pt')); runner=PolicyRunner(pol,dev); logits,acts=capture_closed_loop(model,runner,args.rotation,p,repo,K,r,dev)
     m_all=evaluate_logits(logits,labels); m_com=evaluate_logits(logits,labels,keep_len=common_len) if common_len>0 else {'ce':None,'accuracy':None,'macro_f1_19':None,'foreground_macro_f1_18':None,'n_rows':0}
     p_metrics[f'H{H}_{name}']={'all_retained':{'ce':m_all['ce'],'accuracy':m_all['accuracy'],'macro_f1_19':m_all['macro_f1_19'],'foreground_macro_f1_18':m_all['foreground_macro_f1_18'],'visual_count':int(T_keep//K),'n_rows':int(T_keep)},'common_support':{'ce':m_com['ce'],'accuracy':m_com['accuracy'],'macro_f1_19':m_com['macro_f1_19'],'foreground_macro_f1_18':m_com['foreground_macro_f1_18'],'visual_count':int(common_len//K),'n_rows':int(common_len)}}
   # historical controls optimized periodic + PB-N4 B/C sliced from N5A logs
   for cname,polname in (('optimized_periodic_offset','optimized_periodic_offset'),('PB_N4_B_ridge','B_ridge'),('PB_N4_C_mlp','C_mlp_utility')):
    lp=os.path.join(P5A,'logits',f'rotation{args.rotation}',f'seed{args.seed}',f'K{K}',polname,'closed_loop',f'{p}.npy'); logits=np.load(lp,allow_pickle=False)[:T_keep]; m_all=evaluate_logits(logits,labels); m_com=evaluate_logits(logits,labels,keep_len=common_len)
    p_metrics[cname]={'all_retained':{'ce':m_all['ce'],'accuracy':m_all['accuracy'],'macro_f1_19':m_all['macro_f1_19'],'foreground_macro_f1_18':m_all['foreground_macro_f1_18'],'visual_count':int(T_keep//K),'n_rows':int(T_keep)},'common_support':{'ce':m_com['ce'],'accuracy':m_com['accuracy'],'macro_f1_19':m_com['macro_f1_19'],'foreground_macro_f1_18':m_com['foreground_macro_f1_18'],'visual_count':int(common_len//K),'n_rows':int(common_len)}}
   metrics[p]=p_metrics
  out['budgets'][str(K)]={'reference_offset':r,'n_policyfit_participants':len(fit_ids),'n_eval_participants':len(ev_ids),'per_participant_metrics':metrics,'policy_hashes':{k:v for k,v in out['policy_hashes'].items() if k.startswith(f'K{K}_')}}
 out['generated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()); d=os.path.join(P5D,'receipts'); os.makedirs(d,exist_ok=True); p=os.path.join(d,f'pbn5d_rotation{args.rotation}_seed{args.seed}.json'); json.dump(out,open(p,'w'),indent=2); open(p,'a').write('\n'); print('N5D_DONE',args.rotation,args.seed,flush=True)
if __name__=='__main__': main()

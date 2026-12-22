#!/usr/bin/env python3
"""PB-N5A production instrumentation: unchanged PB-N3C/N3D/N4 semantics, captures logits/actions/hidden and sampled candidate losses."""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, json, sys, time
import numpy as np, torch
HERE=os.path.dirname(os.path.abspath(__file__)); PB=os.path.abspath(os.path.join(HERE,'..'))
for rel in ('../pbn3b','../pbn3c','../pbn3d','../pbn4'):
 p=os.path.abspath(os.path.join(HERE,rel))
 if p not in sys.path: sys.path.insert(0,p)
from pbn3c_model import TemporalBackbone
from pbn3c_rollout import forward_sequence_no_delay, new_zero_hidden
from pbn3c_data import PBN3C_PRIV, load_standardized, make_periodic_mask, retained_len
from pbn3c_metrics import evaluate_logits
from pbn3d_baselines import ParticipantSlice, load_frozen_model
from pbn4_core import (PBN4_PRIV, PolicyRunner, build_reference_history, candidate_losses_for_blocks,
    load_policy, block_age_matrix, prev_age_after_block, replay_selected_blocks, sha256_file)
from pbn3b_data import EXPECTED_T, WearDevRepository, rotations, CAMPAIGN_SPEC
P5A='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn5a'
POLS=['B_ridge','C_mlp_utility','D_oracle_imitation']
def capture_closed_loop(model,runner,rotation,participant,repo,K,r,device):
 T=EXPECTED_T[int(participant.split('_')[1])]; T_keep=retained_len(T,K)
 inertial=load_standardized(rotation,participant,'inertial')[:T_keep]; visual=load_standardized(rotation,participant,'visual')[:T_keep]
 ps=ParticipantSlice(rotation,participant,repo); diff=ps.diff_norm[:T_keep]
 B=T_keep//K; logits_out=np.zeros((T_keep,19),dtype=np.float32); actions=np.zeros(B,dtype=np.int64)
 hidden=new_zero_hidden(model); prev_age=10; t0=time.time()
 for bi in range(B):
  b=bi*K; pre_age=min(prev_age+1,10); h_vec=hidden[0,0,:].detach().cpu().numpy().astype(np.float32)
  base=np.zeros((1,730),dtype=np.float32); base[0,0:128]=h_vec; base[0,128:728]=inertial[b]; base[0,728]=diff[b]; base[0,729]=pre_age
  arr,_=runner.select(base,r); action=int(arr[0]); actions[bi]=action
  x=torch.as_tensor(inertial[b:b+K][None,:,:],dtype=torch.float32,device=device).permute(1,0,2).contiguous()
  v=torch.as_tensor(visual[b:b+K][None,:,:],dtype=torch.float32,device=device).permute(1,0,2).contiguous()
  mask_bk=np.zeros((1,K),dtype=np.float32); mask_bk[0,action]=1.0
  mask=torch.as_tensor(mask_bk.T,dtype=torch.float32,device=device)
  age=torch.as_tensor(block_age_matrix(K,np.array([prev_age]),np.array([action])),dtype=torch.float32,device=device)
  with torch.no_grad(): lb,hnew=model(x,v,mask,age,hidden)
  logits_out[b:b+K]=lb[:,0,:].detach().cpu().numpy().astype(np.float32,copy=False)
  hidden=hnew; prev_age=int(prev_age_after_block(K,np.array([action]))[0])
 return logits_out,actions,hidden[0,0,:].detach().cpu().numpy().astype(np.float32),time.time()-t0
def save_trace(base_dir,k,s,K,pol,mode,participant,logits,actions,final_hidden=None):
 d=os.path.join(base_dir,'logits',f'rotation{k}',f'seed{s}',f'K{K}',pol,mode); os.makedirs(d,exist_ok=True)
 np.save(os.path.join(d,f'{participant}.npy'),logits.astype(np.float32,copy=False))
 ad=os.path.join(base_dir,'actions',f'rotation{k}',f'seed{s}',f'K{K}',pol,mode); os.makedirs(ad,exist_ok=True)
 np.save(os.path.join(ad,f'{participant}.npy'),actions.astype(np.int64,copy=False))
 if final_hidden is not None:
  hd=os.path.join(base_dir,'hidden',f'rotation{k}',f'seed{s}',f'K{K}',pol,mode); os.makedirs(hd,exist_ok=True)
  np.save(os.path.join(hd,f'{participant}.npy'),final_hidden.astype(np.float32,copy=False))
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--rotation',type=int,required=True); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--device',default='cuda'); args=ap.parse_args()
 torch.use_deterministic_algorithms(True)
 if torch.backends.cudnn.is_available(): torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
 dev=torch.device(args.device if torch.cuda.is_available() or args.device=='cpu' else 'cpu')
 model,ckpt,ckpt_path=load_frozen_model(args.rotation,args.seed,device=dev); repo=WearDevRepository(); rot=rotations()[args.rotation]
 ref=json.load(open(os.path.join(PBN3C_PRIV.replace('pbn3c','pbn3d'),'reference_policy_params.json')))['entries']
 out={'schema':'cmj-pbn5a-production-instrumentation-v1','rotation':args.rotation,'seed':args.seed,'checkpoint_sha256':sha256_file(ckpt_path),'policies':['optimized_periodic_offset']+POLS,'budgets':{},'device':str(dev)}
 saved_d3=json.load(open(os.path.join(PBN3C_PRIV.replace('pbn3c','pbn3d'),'metrics',f'baselines_rotation{args.rotation}_seed{args.seed}.json')))
 saved_d4=json.load(open(os.path.join(PBN4_PRIV,'metrics',f'policy_rotation{args.rotation}_seed{args.seed}.json')))
 t0=time.time()
 for K in (2,3,5,10):
  r=int(ref[f'rotation{args.rotation}_seed{args.seed}_K{K}']['reference_offset'])
  pol_runners={name:PolicyRunner(load_policy(os.path.join(PBN4_PRIV,'policies',f'rotation{args.rotation}',f'seed{args.seed}',f'K{K}',f'{name}.pt')),dev) for name in POLS}
  bres={'reference_offset':r,'metrics':{},'samples':[],'max_saved_metric_diff':0.0,'max_saved_metric_diff_ce':0.0}
  bres['metrics']['optimized_periodic_offset']={}
  for name in POLS: bres['metrics'][name]={'closed_loop':{},'optimistic_reference_history':{}}
  # eval trajectories
  for participant in rot['evaluation']:
   T_keep=retained_len(EXPECTED_T[int(participant.split('_')[1])],K); B=T_keep//K
   inertial=load_standardized(args.rotation,participant,'inertial')[:T_keep]; visual=load_standardized(args.rotation,participant,'visual')[:T_keep]; labels=repo.get_labels(participant)[:T_keep]
   mask=make_periodic_mask(T_keep,K,r); t1=time.time(); logits,hidden=forward_sequence_no_delay(model,inertial,visual,mask,chunk_rows=128); elapsed=time.time()-t1
   actions=np.full(B,r,dtype=np.int64); save_trace(P5A,args.rotation,args.seed,K,'optimized_periodic_offset','closed_loop',participant,logits,actions,hidden[0,0,:].detach().cpu().numpy())
   met=evaluate_logits(logits,labels); met['visual_count']=int(mask.sum()); bres['metrics']['optimized_periodic_offset'][participant]=met
   saved=saved_d3['budgets'][str(K)]['arms']['optimized_periodic_offset'][participant]
   for key in ('ce','macro_f1_19','accuracy','foreground_macro_f1_18'):
    diff=abs(met[key]-saved[key]); bres['max_saved_metric_diff']=max(bres['max_saved_metric_diff'],diff)
    if key=='ce': bres['max_saved_metric_diff_ce']=max(bres['max_saved_metric_diff_ce'],diff)
   hist=build_reference_history(model,args.rotation,participant,repo,K,r,compute_targets=False)
   for name in POLS:
    runner=pol_runners[name]
    # optimistic reference-history
    act_opt,_=runner.select(hist['base_pre'],r); t1=time.time(); lbk=replay_selected_blocks(model,hist['inertial_blocks'],hist['visual_blocks'],hist['h_before'],hist['prev_age_before'],hist['labels_blocks'],act_opt); t_opt=time.time()-t1
    log_opt=lbk.reshape(-1,19); save_trace(P5A,args.rotation,args.seed,K,name,'optimistic_reference_history',participant,log_opt,act_opt,None)
    met_opt=evaluate_logits(log_opt,labels); met_opt['visual_count']=int(B); bres['metrics'][name]['optimistic_reference_history'][participant]=met_opt
    saved=saved_d4['budgets'][str(K)]['evaluation'][name]['optimistic_reference_history'][participant]
    for key in ('ce','macro_f1_19','accuracy','foreground_macro_f1_18'):
     diff=abs(met_opt[key]-saved[key]); bres['max_saved_metric_diff']=max(bres['max_saved_metric_diff'],diff)
     if key=='ce': bres['max_saved_metric_diff_ce']=max(bres['max_saved_metric_diff_ce'],diff)
    # closed-loop
    log_cl,act_cl,hcl,t_cl=capture_closed_loop(model,runner,args.rotation,participant,repo,K,r,dev)
    save_trace(P5A,args.rotation,args.seed,K,name,'closed_loop',participant,log_cl,act_cl,hcl)
    met_cl=evaluate_logits(log_cl,labels); met_cl['visual_count']=int(B); met_cl['elapsed_s']=t_cl; bres['metrics'][name]['closed_loop'][participant]=met_cl
    saved=saved_d4['budgets'][str(K)]['evaluation'][name]['closed_loop'][participant]
    for key in ('ce','macro_f1_19','accuracy','foreground_macro_f1_18'):
     diff=abs(met_cl[key]-saved[key]); bres['max_saved_metric_diff']=max(bres['max_saved_metric_diff'],diff)
     if key=='ce': bres['max_saved_metric_diff_ce']=max(bres['max_saved_metric_diff_ce'],diff)
  # sampled candidate losses on policy-fit participants
  for p in rot['policy_fit']:
   hist=build_reference_history(model,args.rotation,p,repo,K,r,compute_targets=False); labels=repo.get_labels(p)[:hist['T_keep']]
   change_idx=np.flatnonzero(labels[1:]!=labels[:-1])+1; B=hist['n_blocks']; bs=np.arange(0,hist['T_keep'],K)
   boundary=[]
   for bi,b in enumerate(bs):
    if np.any(np.abs(change_idx-b)<=1): boundary.append(int(bi))
   sel=sorted(set([0,B-1]+boundary[:3]))
   ib=hist['inertial_blocks'][sel]; vb=hist['visual_blocks'][sel]; hb=hist['h_before'][sel]; pb=hist['prev_age_before'][sel]; lb=hist['labels_blocks'][sel]
   losses=candidate_losses_for_blocks(model,ib,vb,hb,pb,lb,K)
   for j,bi in enumerate(sel):
    bres['samples'].append({'participant':p,'block_idx':int(bi),'start_row':int(bi*K),'is_first':bi==0,'is_last':bi==B-1,'is_boundary':bi in boundary,'production_candidate_ce':[float(x) for x in losses[j]]})
  out['budgets'][str(K)]=bres
 out['elapsed_seconds']=time.time()-t0
 d=os.path.join(P5A,'receipts'); os.makedirs(d,exist_ok=True)
 with open(os.path.join(d,f'production_rotation{args.rotation}_seed{args.seed}.json'),'w') as f: json.dump(out,f,indent=2); f.write('\n')
 print('PROD_DONE',args.rotation,args.seed,'max_saved_metric_diff',out and max(b['max_saved_metric_diff'] for b in out['budgets'].values()),'elapsed',out['elapsed_seconds'],flush=True)
if __name__=='__main__': main()

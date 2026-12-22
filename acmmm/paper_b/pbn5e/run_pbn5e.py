#!/usr/bin/env python3
"""PB-N5E variable-density allocation opportunity diagnostics K={5,10}."""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, json, math, sys, time
from itertools import combinations
import numpy as np, torch
HERE=os.path.dirname(os.path.abspath(__file__)); PB=os.path.abspath(os.path.join(HERE,'..'))
for rel in ('../pbn3b','../pbn3c','../pbn3d','../pbn4','../pbn5d','../pbn5c'):
 p=os.path.abspath(os.path.join(HERE,rel))
 if p not in sys.path: sys.path.insert(0,p)
from pbn5df_core import replay_general, ce_per_sample, masks_for_positions
from pbn4_core import build_reference_history, PBN4_PRIV, load_frozen_model
from pbn3c_metrics import evaluate_logits
from pbn3b_data import EXPECTED_T, WearDevRepository, rotations, sha256_file
from pbn5c_common import labels_and_transition, parse_annotations
P5E='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn5e'
def build_pairs(K,r):
 q=(r+K//2)%K; positions=[r,q,K+r,K+q]; positions=sorted(positions)
 all_pairs=[tuple(p) for p in combinations(positions,2)]
 restricted=[p for p in all_pairs if (p[0]<K)!=(p[1]<K)]
 ref_pair=tuple(sorted((r,K+r)))
 return positions,all_pairs,restricted,ref_pair
def masks_for_pairs(B,L,pairs_list):
 m=np.zeros((B,L),dtype=bool)
 for i,pair in enumerate(pairs_list):
  for p in pair: m[i,int(p)]=True
 return m
def pick_oracle(delta,ref_idx):
 p=np.asarray(delta,dtype=np.float64); maxv=p.max(axis=1); act=np.argmax(p,axis=1); act[p[:,ref_idx]==maxv]=ref_idx; return act
def superblock_hist(model,rotation,participant,repo,K,r,ann):
 hist=build_reference_history(model,rotation,participant,repo,K,r,compute_targets=False); T=EXPECTED_T[int(participant.split('_')[1])]; T_super=(T//(2*K))*(2*K); Bs=T_super//(2*K); ids=2*np.arange(Bs,dtype=np.int64); inertial=hist['inertial_blocks'].reshape(hist['T_keep'],600); visual=hist['visual_blocks'].reshape(hist['T_keep'],2048); labels=hist['labels_blocks'].reshape(hist['T_keep'])
 ins=inertial[:T_super].reshape(Bs,2*K,600); vis=visual[:T_super].reshape(Bs,2*K,2048); labs=labels[:T_super].reshape(Bs,2*K)
 h_before=hist['h_before'][ids]; prev=hist['prev_age_before'][ids]
 # transition row mask based on midpoint within2s boundaries
 _,tr_full=labels_and_transition(participant,T_super,ann); tr_super=tr_full.reshape(Bs,2*K); sb_transition=tr_super.any(axis=1)
 return {'Bs':Bs,'T_super':T_super,'inertial':ins,'visual':vis,'labels':labs,'h_before':h_before,'prev_age_before':prev,'transition_row_mask':tr_full,'superblock_transition':sb_transition}
def eval_oracle_logits(model,data,pairs,chosen,chunk=256):
 Bs=data['Bs']; L=pairs[0] and max(max(p) for p in pairs)+1 or 0
 Lrepo=data['labels'].shape[1]; masks=masks_for_positions(Bs,Lrepo,[pairs[int(a)] for a in chosen]); logits=replay_general(model,data['inertial'],data['visual'],data['h_before'],data['prev_age_before'],masks,chunk_blocks=chunk); return logits
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--rotation',type=int,required=True); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--device',default='cuda'); args=ap.parse_args(); torch.use_deterministic_algorithms(True)
 if torch.backends.cudnn.is_available(): torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
 dev=torch.device(args.device if torch.cuda.is_available() or args.device=='cpu' else 'cpu'); model,_,ckpath=load_frozen_model(args.rotation,args.seed,device=dev); repo=WearDevRepository(); rot=rotations()[args.rotation]; eval_ids=rot['evaluation']; ref=json.load(open(os.path.join(PBN4_PRIV.replace('pbn4','pbn3d'),'reference_policy_params.json')))['entries']; ann=parse_annotations('/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn3a/annotations/60fps/wear_split_1.json')
 out={'schema':'cmj-pbn5e-private-diagnostics-v1','rotation':args.rotation,'seed':args.seed,'checkpoint_sha256':sha256_file(ckpath),'budgets':{}}
 for K in (5,10):
  r=int(ref[f'rotation{args.rotation}_seed{args.seed}_K{K}']['reference_offset']); positions,all_pairs,restricted,ref_pair=build_pairs(K,r); ref_all=all_pairs.index(ref_pair); ref_res=restricted.index(ref_pair); restricted_idx=[all_pairs.index(p) for p in restricted]; flexible_idx=list(range(len(all_pairs))); unequal_idx=[i for i,p in enumerate(all_pairs) if (p[0]<K)==(p[1]<K)]
  # prebuild per eval participant super data and pair CE
  data_by_p={}; pair_ce_by_p={}; gains={}
  for p in eval_ids:
   data=superblock_hist(model,args.rotation,p,repo,K,r,ann); data_by_p[p]=data; Bs=data['Bs']; L=2*K; ceilings=np.zeros((Bs,len(all_pairs)),dtype=np.float64)
   for pi,pair in enumerate(all_pairs):
    masks=masks_for_positions(Bs,L,[pair]*Bs); logits=replay_general(model,data['inertial'],data['visual'],data['h_before'],data['prev_age_before'],masks,chunk_blocks=256); ceilings[:,pi]=ce_per_sample(logits,data['labels'])
   pair_ce_by_p[p]=ceilings
  per_p={}
  for p in eval_ids:
   data=data_by_p[p]; ce=pair_ce_by_p[p]; delta=ce[:,ref_all][:,None]-ce; Bs=data['Bs']; labels=data['labels']
   res_actions=pick_oracle(delta[:,restricted_idx],0 if ref_res==0 else restricted_idx.index(ref_res)); flex_actions=pick_oracle(delta[:,flexible_idx],ref_all); res_global=np.array([restricted_idx[a] for a in res_actions]); flex_global=flex_actions
   res_logits=eval_oracle_logits(model,data,all_pairs,res_global); flex_logits=eval_oracle_logits(model,data,all_pairs,flex_global); res_m=evaluate_logits(res_logits.reshape(-1,19),labels.reshape(-1)); flex_m=evaluate_logits(flex_logits.reshape(-1,19),labels.reshape(-1))
   res_gain=delta[:,restricted_idx].max(axis=1); flex_gain=delta.max(axis=1); un_equal=delta[:,unequal_idx].max(axis=1)>delta[:,restricted_idx].max(axis=1); chosen_unequal=flex_gain>res_gain
   sel_unequal=chosen_unequal; both_first=np.array([(all_pairs[a][0]<K and all_pairs[a][1]<K) for a in flex_global]); both_second=np.array([(all_pairs[a][0]>=K and all_pairs[a][1]>=K) for a in flex_global]); trans=data['superblock_transition']
   # closed-loop diagnostic rollouts restricted/flexible
   cl={}
   for family,pairs,refi in (('restricted',restricted,ref_res),('flexible',all_pairs,ref_all)):
    C=len(pairs); h=torch.zeros((1,1,128),dtype=torch.float32,device=dev); prev=np.array([10],dtype=np.int64); logits_all=np.zeros((Bs*2*K,19),dtype=np.float32); acts=np.zeros(Bs,dtype=np.int64)
    for bi in range(Bs):
     ib=np.broadcast_to(data['inertial'][bi:bi+1],(C,2*K,600)); vb=np.broadcast_to(data['visual'][bi:bi+1],(C,2*K,2048)); hb=np.broadcast_to(h[0,0,:].detach().cpu().numpy()[None,:],(C,128)); pb=np.full(C,prev[0],dtype=np.int64); masks=masks_for_pairs(C,2*K,pairs); cand_logits=replay_general(model,ib,vb,hb,pb,masks,chunk_blocks=256); ce_c=ce_per_sample(cand_logits,data['labels'][bi:bi+1].repeat(C,axis=0)); d=ce_c[refi]-ce_c; act=int(pick_oracle(d[None,:],refi)[0]); acts[bi]=act
     ex_logits,newh=replay_general(model,data['inertial'][bi:bi+1],data['visual'][bi:bi+1],h[0,0,:].detach().cpu().numpy()[None,:],prev,np.array([[p in pairs[act] for p in range(2*K)]]),chunk_blocks=1,return_hidden=True); logits_all[bi*2*K:(bi+1)*2*K]=ex_logits[0]; h=torch.as_tensor(newh[0],dtype=torch.float32,device=dev).view(1,1,128); p2=max(pairs[act]); prev[0]=int(min(2*K-1-p2,10))
    m=evaluate_logits(logits_all,labels.reshape(-1)); m['visual_count']=int(2*Bs); m['unequal_density_fraction']=float(np.mean([((all_pairs[a][0]<K)==(all_pairs[a][1]<K)) for a in acts])) if family=='flexible' else 0.0; m['both_first_fraction']=float(np.mean([(all_pairs[a][0]<K and all_pairs[a][1]<K) for a in acts])) if family=='flexible' else 0.0; m['both_second_fraction']=float(np.mean([(all_pairs[a][0]>=K and all_pairs[a][1]>=K) for a in acts])) if family=='flexible' else 0.0; cl[family]=m
   per_p[p]={'reference_offset':r,'positions_sorted':positions,'restricted_pairs':[list(x) for x in restricted],'flexible_pairs':[list(x) for x in all_pairs],'reference_pair_index_all':ref_all,'reference_pair_index_restricted':ref_res,'reference_history_metrics':{'restricted':{k:res_m[k] for k in ('ce','accuracy','macro_f1_19','foreground_macro_f1_18')},'flexible':{k:flex_m[k] for k in ('ce','accuracy','macro_f1_19','foreground_macro_f1_18')}},'closed_loop_diagnostic_metrics':cl,'oracle_ce_gains':{'restricted_mean':float(res_gain.mean()),'flexible_mean':float(flex_gain.mean()),'incremental_flexible_minus_restricted_mean':float((flex_gain-res_gain).mean()),'flexible_selected_unequal_density_fraction':float(sel_unequal.mean()),'flexible_both_first_fraction':float(both_first.mean()),'flexible_both_second_fraction':float(both_second.mean()),'transition_superblocks':int(trans.sum()),'stable_superblocks':int((~trans).sum()),'transition_res_restricted_mean':float(res_gain[trans].mean()) if trans.any() else None,'transition_res_flexible_mean':float(flex_gain[trans].mean()) if trans.any() else None,'stable_res_restricted_mean':float(res_gain[~trans].mean()) if (~trans).any() else None,'stable_res_flexible_mean':float(flex_gain[~trans].mean()) if (~trans).any() else None,'transition_unequal_fraction':float(sel_unequal[trans].mean()) if trans.any() else None,'stable_unequal_fraction':float(sel_unequal[~trans].mean()) if (~trans).any() else None}}
  # sensitivity 10% sample full C(2K,2) pair enumeration
  L=2*K; universe=sorted(combinations(range(L),2)); universe=[tuple(x) for x in universe]; N_all=len(eval_ids); sb_list=[(p,i) for p in sorted(eval_ids,key=lambda x:int(x.split('_')[1])) for i in range(data_by_p[p]['Bs'])]; Ntot=len(sb_list); rng=np.random.Generator(np.random.PCG64(2041)); ns=max(1,math.ceil(0.1*Ntot)); sel=sorted(rng.choice(Ntot,size=ns,replace=False).tolist()); full_gain=[]; res_gain_s=[]; flex_gain_s=[]; full_res=0; full_flex=0; full_uneq=0; ref_idx_u=all_pairs.index(ref_pair)
  for idx in sel:
   p,bi=sb_list[idx]; data=data_by_p[p]; C=len(universe); ib=np.broadcast_to(data['inertial'][bi:bi+1],(C,L,600)); vb=np.broadcast_to(data['visual'][bi:bi+1],(C,L,2048)); hb=np.broadcast_to(data['h_before'][bi][None,:],(C,128)); pb=np.full(C,data['prev_age_before'][bi],dtype=np.int64); masks=masks_for_pairs(C,L,universe); lg=replay_general(model,ib,vb,hb,pb,masks,chunk_blocks=512); ceu=ce_per_sample(lg,data['labels'][bi:bi+1].repeat(C,axis=0)); ref_ce=ceu[universe.index(ref_pair)]; gain=ref_ce-ceu; best=int(np.argmax(gain)); best_gain=float(gain[best]); full_gain.append(best_gain); best_pair=universe[best]; full_res+=int(best_pair in restricted); full_flex+=int(best_pair in all_pairs); full_uneq+=int((best_pair[0]<K)==(best_pair[1]<K)); res_gain_s.append(float(np.max(gain[[universe.index(p) for p in restricted]]))); flex_gain_s.append(float(np.max(gain[[universe.index(p) for p in all_pairs]])))
  sens={'n_superblocks_total':Ntot,'n_sampled':ns,'sample_fraction_actual':float(ns/Ntot),'rng':'PCG64(2041) per rotation,seed,K','n_universe_pairs':len(universe),'full_oracle_gain_sum':float(np.sum(full_gain)),'restricted_oracle_gain_sum_sampled':float(np.sum(res_gain_s)),'flexible_oracle_gain_sum_sampled':float(np.sum(flex_gain_s)),'restricted_gain_coverage_ratio_sampled':float(np.sum(res_gain_s)/np.sum(full_gain)) if np.sum(full_gain)>0 else None,'flexible_gain_coverage_ratio_sampled':float(np.sum(flex_gain_s)/np.sum(full_gain)) if np.sum(full_gain)>0 else None,'full_oracle_pair_in_restricted_fraction':float(full_res/ns),'full_oracle_pair_in_flexible_fraction':float(full_flex/ns),'full_oracle_unequal_density_fraction':float(full_uneq/ns)}
  out['budgets'][str(K)]={'reference_offset':r,'n_eval_participants':len(eval_ids),'pairs':{'positions_sorted':positions,'restricted':[list(x) for x in restricted],'flexible':[list(x) for x in all_pairs],'reference_pair':list(ref_pair),'reference_pair_all_index':ref_all,'reference_pair_restricted_index':ref_res},'per_participant':per_p,'sensitivity_10pct_all_pairs':sens}
 out['generated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()); d=os.path.join(P5E,'receipts'); os.makedirs(d,exist_ok=True); fp=os.path.join(d,f'oracle_rotation{args.rotation}_seed{args.seed}.json'); json.dump(out,open(fp,'w'),indent=2); open(fp,'a').write('\n'); print('N5E_DONE',args.rotation,args.seed,flush=True)
if __name__=='__main__': main()

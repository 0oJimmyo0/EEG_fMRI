#!/usr/bin/env python3
"""PB-N5F deployable variable-density policies K={5,10} restricted/flexible families."""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, json, math, sys, time, types
from itertools import combinations
import numpy as np, torch
HERE=os.path.dirname(os.path.abspath(__file__)); PB=os.path.abspath(os.path.join(HERE,'..'))
for rel in ('../pbn3b','../pbn3c','../pbn3d','../pbn4','../pbn5d','../pbn5c'):
 p=os.path.abspath(os.path.join(HERE,rel))
 if p not in sys.path: sys.path.insert(0,p)
if HERE not in sys.path: sys.path.insert(0,HERE)
from pbn5df_core import *
from pbn4_core import PBN4_PRIV, build_reference_history, load_policy
from pbn3c_rollout import forward_sequence_no_delay, forward_sequence_with_visual_index, new_zero_hidden
from pbn3c_metrics import evaluate_logits
from pbn3d_baselines import ParticipantSlice, run_signal_heuristic, run_entropy_heuristic
from pbn3b_data import rotations, WearDevRepository, EXPECTED_T, sha256_file
P5F='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxGlore' if False else '/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn5f'
ATOL=1e-5; RTOL=1e-5
def build_pairs(K,r):
 q=(r+K//2)%K; positions=sorted([r,q,K+r,K+q]); all_pairs=[tuple(p) for p in combinations(positions,2)]; restricted=[p for p in all_pairs if (p[0]<K)!=(p[1]<K)]; ref=tuple(sorted((r,K+r))); return positions,all_pairs,restricted,ref
def masks_pairs_single(pair,L):
 m=np.zeros(L,dtype=bool)
 for p in pair: m[int(p)]=True
 return m
def build_super_training(model,rotation,participant,repo,K,r,ann):
 hist=build_reference_history(model,rotation,participant,repo,K,r,compute_targets=False); T=EXPECTED_T[int(participant.split('_')[1])]; T_super=(T//(2*K))*(2*K); Bs=T_super//(2*K); ids=2*np.arange(Bs,dtype=np.int64); bidx=ids[:,None]+np.array([0,1])[None,:]
 base=hist['base_pre'][ids]; ib=hist['inertial_blocks'][bidx].reshape(Bs,2*K,600); vb=hist['visual_blocks'][bidx].reshape(Bs,2*K,2048); lb=hist['labels_blocks'][bidx].reshape(Bs,2*K); hb=hist['h_before'][ids]; pb=hist['prev_age_before'][ids]
 return {'Bs':Bs,'T_super':T_super,'base_pre':base,'inertial':ib,'visual':vb,'labels':lb,'h_before':hb,'prev_age_before':pb}
def ce_for_pairs(model,data,pairs_list,chunk=256):
 Bs=data['Bs']; L=data['inertial'].shape[1]; C=len(pairs_list); ce=np.zeros((Bs,C),dtype=np.float64)
 # all pairs same across superblocks in family
 for j,pair in enumerate(pairs_list):
  masks=masks_for_positions(Bs,L,[pair]*Bs); logits=replay_general(model,data['inertial'],data['visual'],data['h_before'],data['prev_age_before'],masks,chunk_blocks=chunk); ce[:,j]=ce_per_sample(logits,data['labels'])
 return ce
def closed_loop_super(model,runner,rotation,participant,repo,K,pairs,ref_idx,device):
 T=EXPECTED_T[int(participant.split('_')[1])]; T_super=(T//(2*K))*(2*K); inertial=load_standardized(rotation,participant,'inertial')[:T_super]; visual=load_standardized(rotation,participant,'visual')[:T_super]; labels=repo.get_labels(participant)[:T_super]; ps=ParticipantSlice(rotation,participant,repo); diff=ps.diff_norm[:T_super]; Bs=T_super//(2*K); L=2*K
 logits_out=np.zeros((T_super,19),dtype=np.float32); actions=np.zeros(Bs,dtype=np.int64); hidden=None; prev_age=10; dec_time=0.0; t0=time.time()
 for bi in range(Bs):
  b=bi*L; pre_age=min(prev_age+1,10); h_vec=np.zeros(128,dtype=np.float32) if hidden is None else hidden[0,0,:].detach().cpu().numpy().astype(np.float32); base=np.zeros((1,730),dtype=np.float32); base[0,:128]=h_vec; base[0,128:728]=inertial[b]; base[0,728]=diff[b]; base[0,729]=pre_age
  ts=time.perf_counter(); action=int(runner.select(base)[0][0]); dec_time+=time.perf_counter()-ts; actions[bi]=action; pair=pairs[action]
  mask=masks_pairs_single(pair,L)[None,:]; lg,newh=replay_general(model,inertial[b:b+L][None,:,:],visual[b:b+L][None,:,:],h_vec[None,:],np.array([prev_age]),mask,chunk_blocks=1,return_hidden=True); logits_out[b:b+L]=lg[0]; hidden=torch.as_tensor(newh[0],dtype=torch.float32,device=device).view(1,1,128); prev_age=int(min(L-1-max(pair),10))
 m=evaluate_logits(logits_out,labels); m.update({'visual_count':int(2*Bs),'n_rows':int(T_super),'controller_overhead':{'decision_steps':int(Bs),'controller_wall_seconds':float(dec_time),'total_wall_seconds':float(time.time()-t0)}}); return m,actions
def random_candidate_metrics(model,rotation,participant,repo,K,pairs,seed_actions_list,device):
 T=EXPECTED_T[int(participant.split('_')[1])]; T_super=(T//(2*K))*(2*K); inertial=load_standardized(rotation,participant,'inertial')[:T_super]; visual=load_standardized(rotation,participant,'visual')[:T_super]; labels=repo.get_labels(participant)[:T_super]; Bs=T_super//(2*K); L=2*K; per_rep=[]
 for actions in seed_actions_list:
  idx=np.full(T_super,-1,dtype=np.int64)
  for bi,a in enumerate(actions):
   for pos in pairs[int(a)]: idx[bi*L+int(pos)]=bi*L+int(pos)
  logits,_=forward_sequence_with_visual_index(model,inertial,visual,idx,chunk_rows=128); m=evaluate_logits(logits,labels); m.update({'visual_count':int(2*Bs),'n_rows':int(T_super)}); per_rep.append(m)
 keys=('ce','accuracy','macro_f1_19','foreground_macro_f1_18','visual_count')
 mean_m={k:float(np.mean([m[k] for m in per_rep])) for k in keys}; mean_m['controller_overhead']={'decision_steps':int(Bs),'replicates':len(seed_actions_list)}; return mean_m

def forward_sequence_with_visual_index_generic(model,inertial,visual,idx):
 return forward_sequence_no_delay(model,inertial,visual,np.where(idx>=0,1,0).astype(np.int8),chunk_rows=128) if np.all(idx[np.where(idx>=0)]==np.arange(len(idx))[np.where(idx>=0)]).all() else _forward_idx_arbitrary(model,inertial,visual,idx)
def _forward_idx_arbitrary(model,inertial,visual,idx):
 # use pbn3c_rollout function via import inside
 from pbn3c_rollout import forward_sequence_with_visual_index
 return forward_sequence_with_visual_index(model,inertial,visual,idx,chunk_rows=128)
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--rotation',type=int,required=True); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--device',default='cuda'); args=ap.parse_args(); torch.use_deterministic_algorithms(True)
 if torch.backends.cudnn.is_available(): torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
 dev=torch.device(args.device if torch.cuda.is_available() or args.device=='cpu' else 'cpu'); model,_,ckpath=load_frozen_model(args.rotation,args.seed,device=dev); repo=WearDevRepository(); rot=rotations()[args.rotation]; fit_ids=rot['policy_fit']; ev_ids=rot['evaluation']; ref=json.load(open(os.path.join(PBN4_PRIV.replace('pbn4','pbn3d'),'reference_policy_params.json')))['entries']; n5e=json.load(open(os.path.join(HERE,'..','pbn5e',f'../pbn5e/receipts/oracle_rotation{args.rotation}_seed{args.seed}.json')).read() if False else open(os.path.join('/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn5e','receipts',f'oracle_rotation{args.rotation}_seed{args.seed}.json'))) if os.path.exists(os.path.join('/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn5e','receipts',f'oracle_rotation{args.rotation}_seed{args.seed}.json')) else None
 out={'schema':'cmj-pbn5f-private-results-v1','rotation':args.rotation,'seed':args.seed,'checkpoint_sha256':sha256_file(ckpath),'budgets':{}}
 for K in (5,10):
  r=int(ref[f'rotation{args.rotation}_seed{args.seed}_K{K}']['reference_offset']); positions,all_pairs,restricted_all,ref_pair=build_pairs(K,r); family_info={'restricted':{'pairs':restricted_all,'ref_idx':restricted_all.index(ref_pair),'family_id':0},'flexible':{'pairs':all_pairs,'ref_idx':all_pairs.index(ref_pair),'family_id':1}}
  # training data superblocks for policyfit once all6 pairs CE then subset
  base_list=[]; delta_by_family={'restricted':[],'flexible':[]}; records={'restricted':[],'flexible':[]}; all_delta_cols=[]
  for p in fit_ids:
   data=build_super_training(model,args.rotation,p,repo,K,r,None); base_list.append(data['base_pre']); ce=ce_for_pairs(model,data,all_pairs); ref_idx_all=all_pairs.index(ref_pair); delta_all=ce[:,ref_idx_all][:,None]-ce
   records['flexible'].append((p,delta_all))
   ridx=[all_pairs.index(x) for x in restricted_all]; records['restricted'].append((p,delta_all[:,ridx]))
  base_all=np.concatenate(base_list,axis=0).astype(np.float64); metrics={}; policy_hashes={}; pol_root=os.path.join(P5F,'policies',f'rotation{args.rotation}',f'seed{args.seed}',f'K{K}')
  policies_by_family={}
  for fam,info in family_info.items():
   C=len(info['pairs']); ref_idx=info['ref_idx']; fid=info['family_id']; delta_all=np.concatenate([d for _,d in records[fam]],axis=0).astype(np.float64)
   # permutations by participant
   perm_ds=[]
   for p,d in records[fam]:
    pid=int(p.split('_')[1]); rng=np.random.default_rng(np.random.SeedSequence([2043,int(args.seed),int(args.rotation),int(K),int(fid),int(pid)])); perm=rng.permutation(d.shape[0]); perm_ds.append(d[perm])
   perm_delta=np.concatenate(perm_ds,axis=0)
   pols={'A_timing_age':fit_timing_age_ridge(base_all,delta_all,ref_idx),'B_full_ridge':fit_ridge_full(base_all,delta_all,ref_idx),'C_mlp_utility':fit_mlp_utility(base_all,delta_all,ref_idx,args.seed,args.rotation,K,fid,dev),'D_imitation':fit_mlp_imitation(base_all,oracle_actions_family(delta_all,ref_idx),ref_idx,args.seed,args.rotation,K,fid,C,dev),'E_permuted_ridge':fit_ridge_full(base_all,perm_delta,ref_idx)}
   policy_hashes[fam]={}
   for name,pol in pols.items():
    fp=os.path.join(pol_root,fam,f'{name}.pt'); policy_hashes[fam][name]=save_policy(fp,pol); pol['_mask_pairs']=info['pairs']
   policies_by_family[fam]=pols
  # eval metrics
  for fam,info in family_info.items():
   pairs=info['pairs']; ref_idx=info['ref_idx']; fid=info['family_id']; C=len(pairs)
   rand_actions={p:[] for p in ev_ids}
   for rep in range(10):
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2042,int(args.seed),int(args.rotation),int(K),int(fid),int(rep)])))
    for p in sorted(ev_ids,key=lambda x:int(x.split('_')[1])):
     T=EXPECTED_T[int(p.split('_')[1])]; Bs=(T//(2*K))*(2*K)//(2*K)
     acts=rng.integers(0,C,size=Bs); rand_actions[p].append(acts)
   for p in ev_ids:
    pm={}
    for name,pol in policies_by_family[fam].items():
     runner=N5FRunner(pol,dev); m,acts=closed_loop_super(model,runner,args.rotation,p,repo,K,pairs,ref_idx,dev); pm[name]=m
     if name=='B_full_ridge': b_actions=acts
    pm['F_uniform_random_candidate']=random_candidate_metrics(model,args.rotation,p,repo,K,pairs,rand_actions[p],dev)
    # comparators identical support T_super
    T=EXPECTED_T[int(p.split('_')[1])]; T_super=(T//(2*K))*(2*K); labels=repo.get_labels(p)[:T_super]
    for cname,polname in (('optimized_periodic_offset','optimized_periodic_offset'),('PB_N4_B_ridge','B_ridge'),('PB_N4_C_mlp','C_mlp_utility')):
     lp=os.path.join(P5A,'logits',f'rotation{args.rotation}',f'seed{args.seed}',f'K{K}',polname,'closed_loop',f'{p}.npy'); lg=np.load(lp,allow_pickle=False)[:T_super]; m=evaluate_logits(lg,labels); m['visual_count']=int(2*(T_super//(2*K))); m['n_rows']=int(T_super); pm[cname]=m
    # N3D random offset 10 replicates on T_super
    rp=ref[f'rotation{args.rotation}_seed{args.seed}_K{K}']; ro=rp['uniform_random_offsets_10_replicates']; inertial=load_standardized(args.rotation,p,'inertial')[:T_super]; visual=load_standardized(args.rotation,p,'visual')[:T_super]; repms=[]
    for off in ro:
     mask=make_periodic_mask(T_super,K,int(off)); lg,_=forward_sequence_no_delay(model,inertial,visual,mask,chunk_rows=128); m=evaluate_logits(lg,labels); m['visual_count']=int(mask.sum()); repms.append(m)
    pm['PB_N3D_uniform_random_offset']={k:float(np.mean([m[k] for m in repms])) for k in ('ce','accuracy','macro_f1_19','foreground_macro_f1_18','visual_count')}
    psn=ParticipantSlice(args.rotation,p,repo); ps_super=types.SimpleNamespace(participant=p,T=T_super,inertial=inertial,visual=visual,labels=labels,diff_norm=psn.diff_norm[:T_super])
    m_sig=run_signal_heuristic(model,ps_super,K,float(rp['signal_threshold_policyfit_q75'])); m_ent=run_entropy_heuristic(model,ps_super,K,float(rp['entropy_threshold_policyfit_q75']),dev); pm['PB_N3D_signal_change_heuristic']=m_sig; pm['PB_N3D_entropy_heuristic']=m_ent
    if n5e is not None:
     e=n5e['budgets'][str(K)]['per_participant'][p]
     for key,val in (('N5E_restricted_reference_history_oracle',e['reference_history_metrics']['restricted']),('N5E_flexible_reference_history_oracle',e['reference_history_metrics']['flexible']),('N5E_restricted_closed_loop_diagnostic_oracle',e['closed_loop_diagnostic_metrics']['restricted']),('N5E_flexible_closed_loop_diagnostic_oracle',e['closed_loop_diagnostic_metrics']['flexible'])):
      mm={k:val[k] for k in ('ce','accuracy','macro_f1_19','foreground_macro_f1_18') if k in val}; mm['n_rows']=int(T_super); pm[key]=mm
    metrics.setdefault(fam,{})[p]=pm
  out['budgets'][str(K)]={'reference_offset':r,'families':{fam:{'pairs':[list(x) for x in info['pairs']],'ref_idx':info['ref_idx'],'training_superblocks':int(base_all.shape[0])} for fam,info in family_info.items()},'policy_hashes':policy_hashes,'metrics':metrics}
 out['generated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()); d=os.path.join(P5F,'receipts'); os.makedirs(d,exist_ok=True); fp=os.path.join(d,f'policy_rotation{args.rotation}_seed{args.seed}.json'); json.dump(out,open(fp,'w'),indent=2); open(fp,'a').write('\n'); print('N5F_DONE',args.rotation,args.seed,flush=True)
def oracle_actions_family(delta,ref_idx):
 p=np.asarray(delta,dtype=np.float64); maxv=p.max(axis=1); act=np.argmax(p,axis=1); act[p[:,ref_idx]==maxv]=ref_idx; return act
if __name__=='__main__': main()

#!/usr/bin/env python3
"""PB-N5C GPU utility diagnostics/candidate CE-correctness association per rotation,seed."""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, json, sys, time
import numpy as np, torch
HERE=os.path.dirname(os.path.abspath(__file__)); PB=os.path.abspath(os.path.join(HERE,'..'))
for rel in ('../pbn3b','../pbn3c','../pbn3d','../pbn4'):
 p=os.path.abspath(os.path.join(HERE,rel))
 if p not in sys.path: sys.path.insert(0,p)
from pbn4_core import PBN4_PRIV, PolicyRunner, build_reference_history, replay_selected_blocks, block_ce_from_logits, choose_utility_actions, load_policy
from pbn3d_baselines import load_frozen_model
from pbn3b_data import rotations, WearDevRepository, sha256_file
P5C='/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbn5c'
def rankdata(v):
 v=np.asarray(v,dtype=np.float64); order=np.argsort(v,kind='mergesort'); ranks=np.empty(v.size,dtype=np.float64); i=0
 while i<v.size:
  j=i+1
  while j<v.size and v[order[j]]==v[order[i]]: j+=1
  ranks[order[i:j]]=(i+j-1)/2.0+1.0; i=j
 return ranks
def spearman_rows(a,b):
 # a,b shape (B,K); returns mean over blocks with both nonconstant
 B,K=a.shape; vals=[]; undefined=0
 for i in range(B):
  x=a[i].astype(np.float64); y=b[i].astype(np.float64)
  if np.all(x==x[0]) or np.all(y==y[0]): undefined+=1; continue
  rx=rankdata(x); ry=rankdata(y); rx=rx-rx.mean(); ry=ry-ry.mean(); den=np.sqrt(np.dot(rx,rx)*np.dot(ry,ry))
  if den<=0: undefined+=1; continue
  vals.append(float(np.dot(rx,ry)/den))
 return (float(np.mean(vals)) if vals else None),len(vals),undefined
def pairwise_rank_accuracy(pred,true):
 B,K=pred.shape; vals=[]; undef=0
 for i in range(B):
  good=0.0; n=0
  for j in range(K):
   for l in range(j+1,K):
    if true[i,j]==true[i,l]: continue
    n+=1
    if pred[i,j]==pred[i,l]: good+=0.5
    elif (pred[i,j]-pred[i,l])*(true[i,j]-true[i,l])>0: good+=1.0
  if n==0: undef+=1
  else: vals.append(good/n)
 return (float(np.mean(vals)) if vals else None),len(vals),undef
def corr_coeff(x,y):
 if x.size<2: return None
 sx=np.std(x); sy=np.std(y)
 if sx==0 or sy==0: return None
 return float(np.mean((x-x.mean())*(y-y.mean()))/(sx*sy))
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--rotation',type=int,required=True); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--device',default='cuda'); args=ap.parse_args()
 torch.use_deterministic_algorithms(True)
 if torch.backends.cudnn.is_available(): torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
 dev=torch.device(args.device if torch.cuda.is_available() or args.device=='cpu' else 'cpu'); model,ckpt,ckpath=load_frozen_model(args.rotation,args.seed,device=dev); repo=WearDevRepository(); rot=rotations()[args.rotation]; ref=json.load(open(os.path.join(PBN4_PRIV.replace('pbn4','pbn3d'),'reference_policy_params.json')))['entries']; saved4=json.load(open(os.path.join(PBN4_PRIV,'metrics',f'policy_rotation{args.rotation}_seed{args.seed}.json')))
 out={'schema':'cmj-pbn5c-candidate-diagnostics-v1','rotation':args.rotation,'seed':args.seed,'checkpoint_sha256':sha256_file(ckpath),'budgets':{}}
 for K in (2,3,5,10):
  r=int(ref[f'rotation{args.rotation}_seed{args.seed}_K{K}']['reference_offset']); runners={name:PolicyRunner(load_policy(os.path.join(PBN4_PRIV,'policies',f'rotation{args.rotation}',f'seed{args.seed}',f'K{K}',f'{name}.pt')),dev) for name in ('B_ridge','C_mlp_utility')}; raw={}; per_p={}
  for p in rot['evaluation']:
   hist=build_reference_history(model,args.rotation,p,repo,K,r,compute_targets=False); B=hist['n_blocks']; labels_b=hist['labels_blocks']; ce=np.zeros((B,K),dtype=np.float64); corr=np.zeros((B,K),dtype=np.float64)
   for j in range(K):
    logits=replay_selected_blocks(model,hist['inertial_blocks'],hist['visual_blocks'],hist['h_before'],hist['prev_age_before'],labels_b,np.full(B,j,dtype=np.int64)); ce[:,j]=block_ce_from_logits(logits,labels_b); pred=np.argmax(logits,axis=2); corr[:,j]=np.mean(pred==labels_b,axis=1)
   ref_ce=ce[:,r]; ref_corr=corr[:,r]; delta=ref_ce[:,None]-ce
   preds={name:runners[name].predict(hist['base_pre']) for name in runners}; raw[p]={'ce':ce.astype(np.float64),'corr':corr.astype(np.float64),'pred_B':preds['B_ridge'].astype(np.float64),'pred_C':preds['C_mlp_utility'].astype(np.float64)}
   stats={'n_blocks':int(B),'candidate_utility_variance_mean':float(np.mean(np.var(delta,axis=1))),'positive_action_frequency':float(np.mean(np.max(delta,axis=1)>0)),'oracle_gain_mean':float(np.mean(np.max(delta,axis=1))),'reference_mean_ce':float(np.mean(ref_ce))}
   for name,key in (('B_ridge','B'),('C_mlp_utility','C')):
    pred=preds[name]; mse=float(np.mean((pred-delta)**2)); sp,nd,un=spearman_rows(pred,delta); pra,nd2,un2=pairwise_rank_accuracy(pred,delta); act_pol=choose_utility_actions(pred,r); act_or=choose_utility_actions(delta,r); top=float(np.mean(act_pol==act_or)); regret=float(saved4['budgets'][str(K)]['evaluation'][name]['closed_loop'][p]['ce']-saved4['budgets'][str(K)]['evaluation']['E_label_oracle_diagnostic_only']['closed_loop'][p]['ce'])
    stats[name]={'mse':mse,'spearman_defined_blocks':nd,'spearman_undefined_blocks':un,'spearman_mean':sp,'pairwise_ranking_accuracy_defined_blocks':nd2,'pairwise_ranking_accuracy_undefined_blocks':un2,'pairwise_ranking_accuracy':pra,'top_action_agreement':top,'realized_ce_regret_vs_oracle_diagnostic':regret}
   dce=delta.reshape(-1); dcorr=(corr-ref_corr[:,None]).reshape(-1); stats['ce_correctness_association']={'n_pairs':int(dce.size),'pearson':corr_coeff(dce,dcorr),'spearman':corr_coeff(rankdata(dce),rankdata(dcorr)) if not (np.all(dce==dce[0]) or np.all(dcorr==dcorr[0])) else None,'sign_agreement_fraction':float(np.mean((np.sign(dce)==np.sign(dcorr)))),'positive_both_fraction':float(np.mean((dce>0)&(dcorr>0))),'positive_ce_negative_correct_fraction':float(np.mean((dce>0)&(dcorr<0))),'negative_ce_positive_correct_fraction':float(np.mean((dce<0)&(dcorr>0)))}
   per_p[p]=stats
  npz_path=os.path.join(P5C,'metrics',f'candidate_rotation{args.rotation}_seed{args.seed}_K{K}.npz'); os.makedirs(os.path.dirname(npz_path),exist_ok=True); np.savez_compressed(npz_path,**{f'{p}__{k}':v for p,d in raw.items() for k,v in d.items()})
  out['budgets'][str(K)]={'reference_offset':r,'per_participant':per_p,'raw_npz':npz_path,'raw_npz_sha256':sha256_file(npz_path)}
 out['generated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()); d=os.path.join(P5C,'receipts'); os.makedirs(d,exist_ok=True)
 pout=os.path.join(d,f'candidate_rotation{args.rotation}_seed{args.seed}.json'); json.dump(out,open(pout,'w'),indent=2); open(pout,'a').write('\n')
 print('N5C_GPU_DONE',args.rotation,args.seed,flush=True)
if __name__=='__main__': main()

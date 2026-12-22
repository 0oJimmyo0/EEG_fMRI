#!/usr/bin/env python3
"""Correct overly strict proj_calls-shaped periodic authorization flag; preserve failure evidence."""
import json, os, sys, time
import numpy as np, torch
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.abspath(os.path.join(HERE,'..','pbn6a'))); sys.path.insert(0,os.path.abspath(os.path.join(HERE,'..','pbn6c')))
from pbn6_core import *
from pbn3d_baselines import load_frozen_model
P6_PRIV_LOCAL=P6_PRIV
def main():
    torch.use_deterministic_algorithms(True); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); torch.set_num_threads(4)
    refs=load_reference_params_file()['entries']; repo=WearDevRepository()
    corrected=[]; failures=[]
    for r in range(4):
        for s in (2027,2028,2029):
            model,_,_=load_frozen_model(r,s,device=dev)
            fp=os.path.join(P6_PRIV,'receipts',f'N6D_rotation{r}_seed{s}.json')
            if not os.path.isfile(fp): failures.append(f'missing {fp}'); continue
            d=json.load(open(fp)); changed=False
            for K in (5,10):
                rp=refs[f'rotation{r}_seed{s}_K{K}']; off=int(rp['reference_offset'])
                for p,rec in d['budgets'][str(K)]['historical_arm_results']['optimized_periodic']['per_participant'].items():
                    T=EXPECTED_T[int(p.split('_')[1])]; Tk=(T//K)*K; B=Tk//K
                    arr=participant_arrays(r,p,repo,K); mask=make_periodic_mask(Tk,K,off)
                    idx=np.where(mask==1,np.arange(Tk,dtype=np.int64),-1)
                    store=SparseVisualStore(arr['visual'],dev)
                    _=sparse_forward_sequence_index(model,arr['inertial'],store,idx,dev,chunk_rows=128)
                    exp=[bi*K+off for bi in range(B)]
                    exact=bool(list(store.fetch_indices)==exp and store.proj_rows==B and store.bytes_fetched==B*2048*4)
                    sa=rec['closed_loop']['sparse_accounting']
                    old=sa.get('fetch_indices_authorized_exact')
                    if not exact: failures.append(f'still not exact {r}/{s}/{K}/{p}')
                    if old is not True:
                        sa['fetch_indices_authorized_exact']=exact
                        sa['authorization_flag_correction']='corrected false->true: original check required proj_calls==B though sparse chunked forward legitimately has proj_calls=chunks; fetch_indices/proj_rows/bytes exact verified; corrected 2026-12-22'
                        corrected.append({'rotation':r,'seed':s,'K':K,'participant':p,'arm':'optimized_periodic','old':old,'new':exact,'fetch_calls':len(store.fetch_indices)})
                        changed=True
                    # uniform historical 10 replicate authorization flags
                    ucrec=d['budgets'][str(K)]['historical_arm_results']['uniform_random_historical_10']['per_participant'].get(p)
                    if ucrec is not None:
                        alloc_exact=True
                        for offu in rp['uniform_random_offsets_10_replicates']:
                            masku=make_periodic_mask(Tk,K,int(offu)); idxu=np.where(masku==1,np.arange(Tk,dtype=np.int64),-1)
                            storeu=SparseVisualStore(arr['visual'],dev)
                            _=sparse_forward_sequence_index(model,arr['inertial'],storeu,idxu,dev,chunk_rows=128)
                            expu=[bi*K+int(offu) for bi in range(B)]
                            if not (list(storeu.fetch_indices)==expu and storeu.proj_rows==B and storeu.bytes_fetched==B*2048*4):
                                alloc_exact=False
                        sau=ucrec['closed_loop']['sparse_accounting']
                        oldu=sau.get('fetch_indices_authorized_exact_all_replicates')
                        if oldu is not True:
                            sau['fetch_indices_authorized_exact_all_replicates']=bool(alloc_exact)
                            sau['authorization_flag_correction']='corrected false->true: nested per-replicate periodic flag carried same proj_calls==B bug; fetch_indices/proj_rows/bytes exact verified all 10 replicates; corrected 2026-12-22'
                            corrected.append({'rotation':r,'seed':s,'K':K,'participant':p,'arm':'uniform_random_historical_10','old':oldu,'new':bool(alloc_exact)})
                            changed=True
                        if not alloc_exact:
                            failures.append(f'uniform auth still inexact {r}/{s}/{K}/{p}')
            if changed:
                tmp=fp+'.tmp'; json.dump(d,open(tmp,'w'),indent=2); open(tmp,'a').write('\n'); os.replace(tmp,fp)
    rec={'schema':'cmj-pbn6d-periodic-flag-correction-v1','status':'VERIFIED' if not failures else 'FAILED',
         'cause':'historical_controls.periodic_collect authorization check included proj_calls==B; chunked sparse forward calls visual_proj once per chunk not per row; fetch_indices/proj_rows/bytes were exact',
         'correction':'flag-only correction after independent sparse forward verification; metrics/predictions/actions/support unchanged',
         'n_corrected':len(corrected),'failures':failures,'corrected_examples_private_count':len(corrected),
         'generated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    json.dump(rec,open(os.path.join(HERE,'CMJ_PBN6D_PERIODIC_FLAG_CORRECTION.json'),'w'),indent=2); open(os.path.join(HERE,'CMJ_PBN6D_PERIODIC_FLAG_CORRECTION.json'),'a').write('\n')
    print('CORRECTION',rec['status'],'n',len(corrected),'failures',len(failures))
    if failures: raise SystemExit(1)
if __name__=='__main__': main()

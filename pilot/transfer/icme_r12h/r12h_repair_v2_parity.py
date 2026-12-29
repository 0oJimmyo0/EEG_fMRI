#!/usr/bin/env python3
"""Record parity of fast algebraic evaluator v2 against repaired_v1 full task."""
from __future__ import annotations
import json,pathlib,sys,numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import r12h_common as rc
pnew=rc.PRIV/'smoke_repair_v2'/'tasks'/'task_C1_245.npz'
pold=rc.PRIV/'repaired_v1'/'tasks'/'task_C1_245.npz'
with np.load(pnew,allow_pickle=True) as zn, np.load(pold,allow_pickle=True) as zo:
    keys_same=set(zn.files)==set(zo.files)
    diffs={}
    for k in zo.files:
        a=np.asarray(zn[k]); b=np.asarray(zo[k])
        if a.dtype.kind in 'fiu' and a.shape==b.shape and a.size:
            diffs[k]=float(np.max(np.abs(a.astype(float)-b.astype(float))))
    m_metric=max(v for k,v in diffs.items() if 'per_draw' in k)
    m_alpha=max(v for k,v in diffs.items() if 'alpha_norm' in k)
    m_sums=max(v for k,v in diffs.items() if k.endswith('__sums'))
    m_sumsq=max(v for k,v in diffs.items() if k.endswith('__sumsq'))
    counts=all(np.array_equal(zn[k],zo[k]) for k in zo.files if k.endswith('__counts'))
    cl2=float(zn['max_closure']); cl1=float(zo['max_closure'])
out={'schema':'icme-r12h-r-v2-parity-v1','stage':'ICME-R12H-R',
     'task':'C1 allocation 245 full heavy task (primary 500, sensitivity 28x100, reference 10x200)',
     'keys_same':bool(keys_same),'max_metric_abs_diff':m_metric,'max_alpha_abs_diff':m_alpha,
     'max_sums_abs_diff':m_sums,'max_sumsq_abs_diff':m_sumsq,'counts_equal':bool(counts),
     'max_closure_v2':cl2,'max_closure_v1':cl1,
     'tolerance_metric':1e-5,'tolerance_alpha':1e-12,
     'pass':bool(keys_same and counts and m_metric<=1e-5 and m_alpha<=1e-12 and m_sums<=1e-5 and m_sumsq<=1e-5)}
rc.write_json(HERE/'R12H_R_V2_PARITY_TEST.json',out)
print(out)
raise SystemExit(0 if out['pass'] else 2)

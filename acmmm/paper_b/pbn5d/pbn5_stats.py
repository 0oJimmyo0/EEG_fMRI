#!/usr/bin/env python3
import numpy as np
def bootstrap_indices(n): return np.random.Generator(np.random.PCG64(2041)).integers(0,n,size=(10000,n))
def paired_stats(learned,base,indices,pids=None,sort_anon=True):
 d=np.asarray(learned,dtype=np.float64)-np.asarray(base,dtype=np.float64); draws=d[indices].mean(axis=1); ci=np.percentile(draws,[2.5,97.5],method='linear'); mean=float(d.mean()); sd=float(d.std(ddof=1)) if d.size>1 else 0.0; dz=mean/sd if sd>0 else 0.0; out={'n_participants':int(d.size),'mean_delta':mean,'bootstrap_ci_low':float(ci[0]),'bootstrap_ci_high':float(ci[1]),'positive_count':int((d>0).sum()),'negative_count':int((d<0).sum()),'zero_count':int((d==0).sum()),'cohen_dz':float(dz),'raw_participant_deltas_anonymous_sorted':[float(x) for x in np.sort(d)]}
 if pids is not None: out['participant_deltas_with_ids']={pids[i]:float(d[i]) for i in range(d.size)}
 return out

#!/usr/bin/env python3
"""Shared PB-N5C metric/annotation helpers."""
from __future__ import annotations
import json, os
import numpy as np
T_MAP={'sbj_1':5554,'sbj_2':7126,'sbj_3':8340,'sbj_4':6381,'sbj_5':4299,'sbj_6':5005,'sbj_7':5704,'sbj_8':4988,'sbj_9':4330,'sbj_10':7968,'sbj_11':4442,'sbj_12':6538,'sbj_13':7954,'sbj_14':6400,'sbj_15':5204,'sbj_16':7018,'sbj_17':6180}
PARTICIPANTS=[f'sbj_{i}' for i in range(1,18)]
GROUPS={'G0':['sbj_1','sbj_5','sbj_9','sbj_13','sbj_17'],'G1':['sbj_2','sbj_6','sbj_10','sbj_14'],'G2':['sbj_3','sbj_7','sbj_11','sbj_15'],'G3':['sbj_4','sbj_8','sbj_12','sbj_16']}
def load_json(p): return json.load(open(p,encoding='utf-8'))
def parse_annotations(path):
 raw=load_json(path); out={}
 for p in PARTICIPANTS:
  ints=[]
  for a in raw['database'][p]['annotations']:
   s,e=map(float,a['segment']); ints.append((s,e,int(a['label_id'])+1))
  dur=float(raw['database'][p]['duration']); out[p]={'intervals':ints,'duration':dur}
 return out
def labels_and_transition(participant,T,ann):
 intervals=ann[participant]['intervals']; mids=0.5*np.arange(T,dtype=np.float64)+0.5; labels=np.zeros(T,dtype=np.int64)
 for s,e,c in intervals: labels[(mids>=s)&(mids<e)]=c
 bounds=set([0.0,float(ann[participant]['duration'])])
 for s,e,c in intervals: bounds.add(s); bounds.add(e)
 # add adjacent label changes if any (start/end already captured)
 b=np.array(sorted(bounds),dtype=np.float64); tr=np.zeros(T,dtype=bool)
 if b.size:
  # distance to nearest boundary <= 2.0
  idx=np.searchsorted(b,mids); idx=np.clip(idx,0,b.size-1); d=np.abs(mids-b[idx]); left=np.clip(idx-1,0,b.size-1); d=np.minimum(d,np.abs(mids-b[left])); tr=d<=2.0
 return labels,tr
def age_from_visual_positions(T,K,actions):
 # actions length floor(T/K) for closed-loop / periodic complete blocks; row positions b+action
 mask=np.zeros(T,dtype=np.int8); B=T//K
 for bi in range(B):
  a=int(actions[bi]) if np.ndim(actions)>0 else int(actions)
  if 0<=a<K: mask[bi*K+a]=1
 t=np.arange(T,dtype=np.int64); last=np.maximum.accumulate(np.where(mask==1,t,-10**9)); age=np.where(last>=0,np.minimum(10,t-last),10).astype(np.int64); return np.where(mask==1,0,age),mask
def metrics(logits,labels):
 x=np.asarray(logits,dtype=np.float64); y=np.asarray(labels,dtype=np.int64)
 if y.size==0: return {'n_rows':0,'ce':None,'accuracy':None,'macro_f1_19':None,'foreground_macro_f1_18':None,'present_classes':0}
 m=x.max(axis=1,keepdims=True); sh=x-m; logp=sh-np.log(np.exp(sh).sum(axis=1,keepdims=True)); ce=float(-np.mean(logp[np.arange(y.shape[0]),y])); pred=x.argmax(axis=1); cm=np.zeros((19,19),dtype=np.int64); np.add.at(cm,(y,pred),1); acc=float((pred==y).mean()); f1=[]
 for c in range(19):
  tp=cm[c,c]; fp=cm[:,c].sum()-tp; fn=cm[c,:].sum()-tp; f1.append(float(2*tp)/float(2*tp+fp+fn) if (2*tp+fp+fn)>0 else 0.0)
 return {'n_rows':int(y.size),'ce':ce,'accuracy':acc,'macro_f1_19':float(np.mean(f1)),'foreground_macro_f1_18':float(np.mean(f1[1:])),'present_classes':int((cm.sum(axis=1)>0).sum()),'confusion_matrix_19':cm.tolist()}

#!/usr/bin/env python3
"""ICME-R11E Task3 ds003768 exposed-pilot comparison: source-derived NeuroSync-style OBS3+ICA vs SSP2+ICA using existing P7A1A raw payload; no new signal acquisition."""
from __future__ import annotations
import json,os,pathlib,sys,time
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
import numpy as np, mne
from scipy import signal
from mne.preprocessing._fmri_gradient import GradientRemover
from mne.preprocessing import apply_pca_obs, find_ecg_events, compute_proj_ecg, ICA
HERE=pathlib.Path(__file__).resolve().parent; sys.path.insert(0,str(HERE)); from r11e_common import PRIV,utc
from r11e_ds002158_lib import bandpass_sos,template_ratio,parse_vmrk
mne.set_log_level('ERROR')
P7=PRIV.parent/'p7a1a-ds003768-pilot'
STD19=['Fp1','Fp2','F7','F3','Fz','F4','F8','T7','C3','Cz','C4','T8','P7','P3','Pz','P4','P8','O1','O2']
# raw ds003768 label order standard19 indices same STD_IDX; add Oz index19; common20 = STD19+Oz
IDX19=[0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]
COMMON=['Fp1','Fp2','F3','F4','C3','C4','P3','P4','O1','O2','F7','F8','T7','T8','P7','P8','Fz','Cz','Pz','Oz']
COMMON_IDX=IDX19+[19]
def qc(clean,fs):
 x15=bandpass_sos(clean,1,15,fs,4); rms=np.sqrt(np.mean(x15**2,axis=1)); std=np.std(x15,axis=1); med=float(np.median(rms)); iqr=float(np.percentile(rms,75)-np.percentile(rms,25)); thr=med+6*iqr
 bad=[COMMON[i] for i in range(len(COMMON)) if rms[i]>thr or std[i]<=1e-9 or not np.isfinite(x15[i]).all()]
 bands={}
 for name,(lo,hi) in {'delta':(1,4),'theta':(4,8),'alpha':(8,12),'beta':(12,30),'gamma':(30,45)}.items():
  f,P=signal.welch(clean,fs=fs,nperseg=400,axis=1); m=(f>=lo)&(f<hi); bands[name]=float(np.mean(np.sum(P[:,m],axis=1)))
 return {'required20_good':len(bad)==0,'required19_good':all(n not in bad for n in STD19),'bad_channels':bad,'n_bad':len(bad),'rms_threshold':thr,'median_std':float(np.median(np.std(clean,axis=1))),'bands_1_45':bands,'neural_bands_ok':all(np.isfinite(v) and v>0 for v in bands.values())}
def bcg_ratio(pre,post,qtimes,fs):
 def met(x):
  f=bandpass_sos(x,1,35,fs,4); tm=template_ratio(f,qtimes,0.2,0.4,fs); return f,tm
 fpre,tpre=met(pre); fpost,tpost=met(post); ratio=float(tpost['template_rms']/tpre['template_rms']) if tpre['template_rms'] else None
 rr=np.diff(qtimes); hr=float(1/np.median(rr)) if len(rr) else None
 def hp(f):
  fq,P=signal.welch(f,fs=fs,nperseg=min(1024,f.shape[1]),axis=1); tot=0
  for m in range(1,6):
   fc=m*hr; mask=(fq>=fc*.75)&(fq<=fc*1.25); tot+=float(np.sum(P[:,mask]))
  return tot
 hpre=hp(fpre); hpost=hp(fpost); inps=float(hpre/max(1e-30,hpost)) if hpost>0 else None
 return {'pre_template_rms':tpre['template_rms'],'post_template_rms':tpost['template_rms'],'ratio':ratio,'inps':inps,'ratio_pass':bool(ratio is not None and ratio<=0.30),'inps_pass':bool(inps is not None and inps>=4.0),'n_epochs':tpre['n_epochs']}
def support(eeg15,starts,tr,fs=200.0):
 from nilearn.glm.first_level import spm_hrf
 fl=int(round(tr*fs)); hist=int(round(16*fs)); nf=len(starts); srms=np.sqrt(np.mean(eeg15**2,axis=0)); amps=np.full(nf,np.nan); defined=np.zeros(nf,bool)
 for j,st in enumerate(starts):
  st=int(st); en=st+fl
  if st>=0 and en<=srms.shape[0]: amps[j]=float(np.mean(srms[st:en])); defined[j]=True
 vals=amps[defined]; thr=float(np.median(vals)+6*(np.percentile(vals,75)-np.percentile(vals,25))) if len(vals) else None; direct=np.zeros(nf,bool)
 if thr is not None: direct[defined]=vals>thr
 h=np.asarray(spm_hrf(t_r=tr,oversampling=50,time_length=32.0,onset=0.0)); nb=len(h)//50; hk=h[:nb*50].reshape(nb,50).sum(axis=1); hk/=max(1e-12,hk.sum()); conv=np.convolve(direct.astype(float),hk)[:nf]; cont=direct|(conv>0)
 ci=[(int(starts[j]),int(starts[j])+fl) for j in np.where(cont)[0]]; valid=np.zeros(nf,bool)
 for j,st in enumerate(starts):
  st=int(st); en=st+fl; hs=st-hist; ok=True
  if hs<0 or en>eeg15.shape[1]: ok=False
  for a,b in ci:
   if not(en<=a or hs>=b): ok=False
   if not(en<=a or st>=b): ok=False
  if cont[j]: ok=False
  valid[j]=bool(ok)
 longest=0; cur=0; span=None; start=None
 for j,v in enumerate(valid):
  if v:
   cur+=1
   if cur==1: start=j
   if cur>longest: longest=cur; span=[start,j]
  else: cur=0
 return {'n_frames_total':nf,'valid_total':int(valid.sum()),'longest_contiguous_valid_frames':int(longest),'longest_seconds':float(longest*tr),'direct_outliers':int(direct.sum()),'contaminated':int(cont.sum()),'B360_N3':bool(longest>=120),'B720_N3':bool(longest>=240),'valid_mask':valid,'direct_mask':direct,'contaminated_mask':cont,'frame_amps':amps}

def process_run(pilot,sub,rawdir,arm):
 # raw files
 base=rawdir/sub; vh=next((base/'eeg').glob('*.vhdr')); vm=next((base/'eeg').glob('*.vmrk')); ee=next((base/'eeg').glob('*.eeg'))
 # labels from vhdr
 t=vh.read_text(errors='ignore'); sec=None; labels=[]
 for l in t.splitlines():
  st=l.strip()
  if st.startswith('[') and st.endswith(']'): sec=st; continue
  if sec=='[Channel Infos]' and l.startswith('Ch') and '=' in l: labels.append(l.split('=',1)[1].split(',')[0].strip())
 mk=parse_vmrk(vm); trig=np.asarray([p-1 for t0,d,p in mk if t0=='Response' and d=='R128'],dtype=np.int64); ns=ee.stat().st_size//(32*2)
 # select common20 + EOG(30) + ECG(31) =22 channels; map original to selected
 sel_orig=COMMON_IDX+[30,31]; mm=np.memmap(ee,dtype='<i2',mode='r',shape=(ns,32)); data=np.asarray(mm[:,sel_orig].T,dtype=np.float64)*0.5
 raw_finite=bool(np.isfinite(data).all())
 raw_std=np.std(data[:20],axis=1)
 raw_flat=[COMMON[i] for i in range(20) if raw_std[i]<=1e-9]
 raw_integrity={'finite':raw_finite,'min_std_uv':float(np.min(raw_std)),'n_flat_channels':int(len(raw_flat)),'flat_channel_names':raw_flat,'pass':bool(raw_finite and not raw_flat)}
 Kb,Ka=10,11; gr=GradientRemover(data,trig,window=(Kb,Ka),tr_tol=10); corrected=gr.corrected; start=int(trig[Kb]); end=int(trig[len(trig)-Ka]); crop=np.ascontiguousarray(corrected[:,start:end]); del corrected,data
 trig_rel=trig[Kb:len(trig)-Ka]-start; names=COMMON+['EOG','ECG']; types=['eeg']*20+['eog','ecg']; info=mne.create_info(names,5000.,types,verbose='ERROR'); raw=mne.io.RawArray(crop*1e-6,info,verbose='ERROR'); rr=raw.resample(500.0,npad='auto',window='auto',pad='auto',method='fft',n_jobs=1,verbose='ERROR'); out500=(rr.get_data()*1e6).astype(np.float64)
 # Note: source harmonization resamples to 500 before ICA; we evaluate at 500? Use target200 for comparison with P7 legacy and Task2 gates: further resample 500->200 using MNE? Simpler initial resample directly200; use 200 for metrics/runtime. Source approximation documented.
 # Instead re-resample directly from 500? We already did 500; downsample 500->200 via MNE Raw
 rr2=rr.resample(200.0,npad='auto',window='auto',pad='auto',method='fft',n_jobs=1,verbose='ERROR'); out=(rr2.get_data()*1e6).astype(np.float64); fs=200.0
 ideal=trig_rel.astype(float)*200.0/5000.0; t200=np.rint(ideal).astype(np.int64); sp=np.diff(t200); map_res=float(np.max(np.abs(t200-ideal))/200*1000)
 # QRS
 ecg_i=21; ecg=out[ecg_i].copy(); med=float(np.median(ecg)); mad=float(np.median(np.abs(ecg-med))); lim=8*1.4826*max(mad,1e-12); win=np.clip(ecg,med-lim,med+lim)
 rawq=rr2.copy(); rawq._data[ecg_i]=(win*1e-6).astype(float)
 ev,_,_=find_ecg_events(rawq,event_id=999,ch_name='ECG',tstart=0.0,l_freq=5.0,h_freq=35.0,qrs_threshold='auto',filter_length='10s',reject_by_annotation=False,verbose='ERROR')
 ds=np.sort(ev[:,0].astype(np.int64)); ef=bandpass_sos(win[None,:],5,35,200.,3)[0]; refr=50; kept=[]; i=0
 while i<len(ds):
  j=i+1
  while j<len(ds) and ds[j]-ds[j-1]<refr: j+=1
  cl=ds[i:j]; kept.append(int(cl[np.argmax(np.abs(ef[cl]))] if len(cl)>1 else cl[0])); i=j
 keep=np.asarray(kept,dtype=np.int64); q=keep/200.; rri=np.diff(q); qrs={'n_detected':int(len(ds)),'n_retained':int(len(keep)),'bpm':float(60/np.median(rri)) if len(rri) else None,'min_rr':float(rri.min()) if len(rri) else None,'pass':bool(len(keep)>=2 and len(rri) and 40<=60/np.median(rri)<=160 and rri.min()>=0.25)}
 pre=out[:20].copy()
 if arm=='ssp2':
  po=compute_proj_ecg(rawq.copy(),ch_name='ECG',n_eeg=2,tmin=-0.2,tmax=0.4,l_freq=1.,h_freq=35.,ecg_l_freq=5.,ecg_h_freq=35.,average=True,avg_ref=False,no_proj=True,reject=None,filter_length='10s',n_jobs=1,copy=True,verbose='ERROR')
  projs=list(po[0]) if isinstance(po,tuple) else list(po); ssp_n_projs=int(len(projs)); ra=rawq.copy(); ra.add_proj(projs); ra.apply_proj(); post=(ra.get_data()*1e6).astype(np.float64)[:20]
 elif arm=='obs3':
  raw20=mne.io.RawArray(out*1e-6,mne.create_info(names,200.,types,verbose='ERROR'),verbose='ERROR')
  obs=apply_pca_obs(raw20,picks=COMMON,qrs_times=q,n_components=3,n_jobs=1,copy=True,verbose='ERROR'); post=(obs.get_data()*1e6).astype(np.float64)[:20]; ssp_n_projs=None
 else: raise RuntimeError(arm)
 post=post-post.mean(axis=0,keepdims=True); postf=bandpass_sos(post,0.5,45,200.,4); eogf=bandpass_sos(out[20:21],0.5,45,200.,4)[0]; ecgf=bandpass_sos(out[21:22],0.5,45,200.,4)[0]
 # ICA with real EOG/ECG references
 raw19=mne.io.RawArray(postf*1e-6,mne.create_info(COMMON,200.,'eeg',verbose='ERROR'),verbose='ERROR'); ica=ICA(n_components=0.99,method='fastica',random_state=20261223,max_iter='auto',verbose='ERROR'); ica.fit(raw19); src=ica.get_sources(raw19).get_data()
 def cv(s,r):
  r=np.asarray(r,float); r=r-r.mean(); den=np.sqrt(np.sum((s-s.mean(axis=1,keepdims=True))**2,axis=1)*np.sum(r**2)); return (s-s.mean(axis=1,keepdims=True))@r/np.maximum(den,1e-30)
 c1=cv(src,ecgf); c2=cv(src,eogf); excl=[]; det={}
 if len(c1) and np.max(np.abs(c1))>=0.80:
  ii=int(np.argmax(np.abs(c1))); excl.append(ii); det['cardiac']=[ii,float(abs(c1[ii]))]
 if len(c2):
  c2n=c2.copy();
  for ii in excl: c2n[ii]=0
  if np.max(np.abs(c2n))>=0.85:
   ii=int(np.argmax(np.abs(c2n))); excl.append(ii); det['ocular']=[ii,float(abs(c2n[ii]))]
 ica.exclude=excl; clean=(ica.apply(raw19).get_data()*1e6).astype(np.float64)
 qc_out=qc(clean,200.); e15=bandpass_sos(clean,1,15,200.,4); grad=template_ratio(e15,t200/200.,0.0,2.1,200.); grad['pass']=bool(grad['ratio'] is not None and grad['ratio']<=0.10); bc=bcg_ratio(pre,clean,q,200.); sup=support(e15,np.asarray(t200),2.1,200.)
 gates={'aas_timing':bool(map_res<=2.5 and np.max(np.abs(sp-420))<=1),'qrs':qrs['pass'],'gradient':grad['pass'],'bcg':bool(bc['ratio_pass'] and bc['inps_pass']),'channel':bool(raw_integrity['pass'] and qc_out['required20_good'] and qc_out['neural_bands_ok']),'support_B360':sup['B360_N3']}
 outd={'pilot':pilot,'arm':arm,'aas':{'n_trimmed':int(len(trig)),'n_kept':int(len(trig_rel)),'spacing_unique':sorted(set(int(x) for x in sp))[:10],'map_res_ms':map_res},'raw_integrity':raw_integrity,'qrs':qrs,'gradient':grad,'bcg':bc,'ssp_n_projs':ssp_n_projs,'ica':{'n_components':int(src.shape[0]),'removed':excl,'detail':det,'max_ecg_corr':float(np.max(np.abs(c1))) if len(c1) else None,'max_eog_corr':float(np.max(np.abs(c2))) if len(c2) else None},'qc':qc_out,'support':{k:sup[k] for k in ['n_frames_total','valid_total','longest_contiguous_valid_frames','longest_seconds','direct_outliers','contaminated','B360_N3','B720_N3']},'gates':gates,'all_pass':bool(all(gates.values()))}
 return outd
def main():
 cfg=json.loads((HERE/'R11E_DS003768_FROZEN_CONFIG.json').read_text()); inv=json.loads((PRIV/'metadata/ds003768_metadata_reuse.json').read_text())
 mapping=inv['pilot_subject_private']; rawdir=P7/'raw'
 allout={}
 for pilot,sub in mapping.items():
  for arm in ['obs3','ssp2']:
   t0=time.time(); print('RUN',pilot,arm,flush=True); r=process_run(pilot,sub,rawdir,arm); r['wall_seconds']=round(time.time()-t0,1); allout.setdefault(pilot,{})[arm]=r; print(pilot,arm,'pass',r['all_pass'],'grad',r['gradient']['ratio'],'bcg',r['bcg']['ratio'],r['bcg']['inps'],'qc',r['qc']['n_bad'],'support',r['support']['longest_contiguous_valid_frames'],flush=True)
 (PRIV/'receipts/R11E_DS003768_EVALUATION_PRIVATE.json').write_text(json.dumps(allout,indent=2,default=str)+"\n")
 pub={'schema':'icme-r11e-ds003768-exposed-pilot-evaluation-v2','created_utc':utc(),'data_source':'existing P7A1A exposed pilots (no new signal payload)','exposure_status':'pilot_A/B/C are technical-pilot exposed permanently ineligible for untouched evaluation','repair_note':'v2 repairs two evaluation defects in v1 (preserved attempts): SSP2 comparator omitted reject=None causing MNE default 50uV epoch rejection to drop all ECG epochs (zero projectors), now reject=None matching Task2 frozen SSP2; raw pre-correction flatline/nonfinite channel integrity added as mandatory channel gate component so average reference cannot hide a flat raw channel. No frozen threshold relaxed; raw integrity strengthens the gate.','p7_historical':inv['p7_public_summary_excerpt'],'evaluation':{p:{arm:{k:allout[p][arm][k] for k in ['arm','raw_integrity','gradient','bcg','qrs','ssp_n_projs','ica','qc','support','gates','all_pass']} for arm in allout[p]} for p in allout},'fixed_projector_note':'P7A2R combined neural-retention numbers re-estimated SSP projectors separately per condition and are not used as verified neural preservation; this evaluation reports artifact/QRS/channel/support gates separately and does not claim real-data neural ground-truth preservation. Preprocessing quality vs diagnostic defects separated: flatline/channel integrity is a diagnostic participant/channel defect; BCG/gradient/support are preprocessing/eligibility gates.'}
 (HERE/'R11E_DS003768_EXPOSED_PILOT_EVALUATION.json').write_text(json.dumps(pub,indent=2,default=str)+"\n")
if __name__=='__main__': main()

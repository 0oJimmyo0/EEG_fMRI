#!/usr/bin/env python3
"""Source-derived ds002158 continuous EEG/BOLD technical processing primitives.
Implements frozen R11E Task2 protocol; no scientific fitting/scoring."""
from __future__ import annotations
import collections,gzip,io,json,math,pathlib,re,time
import numpy as np
import mne
from scipy import signal,ndimage
from nilearn.glm.first_level import spm_hrf
from nilearn.maskers import NiftiMapsMasker
import nibabel as nib
from mne.preprocessing._fmri_gradient import GradientRemover
from mne.preprocessing import apply_pca_obs,find_ecg_events,ICA
mne.set_log_level('ERROR')

def parse_vhdr(p):
 t=pathlib.Path(p).read_text(errors='ignore'); sec=None; labels=[]; refs=[]
 for l in t.splitlines():
  st=l.strip()
  if st.startswith('[') and st.endswith(']'): sec=st; continue
  if sec=='[Channel Infos]' and l.startswith('Ch') and '=' in l:
   q=l.split('=',1)[1].split(','); labels.append(q[0].strip()); refs.append(q[1].strip() if len(q)>1 else '')
 def g(k):
  m=re.search(k+r'=([^\r\n]+)',t); return m.group(1).strip() if m else None
 return {'labels':labels,'refs':refs,'nch':g('NumberOfChannels'),'samp_us':g('SamplingInterval'),'binary':g('BinaryFormat'),'dataformat':g('DataFormat'),'datafile':g('DataFile'),'markerfile':g('MarkerFile')}

def parse_vmrk(p):
 out=[]
 for l in pathlib.Path(p).read_text(errors='ignore').splitlines():
  if l.startswith('Mk') and '=' in l:
   q=l.split('=',1)[1].split(',')
   if len(q)>=3:
    try: out.append((q[0].strip(),q[1].strip(),int(q[2])))
    except: pass
 return out

def bandpass_sos(x,lo,hi,fs,order=4):
 sos=signal.butter(order,[lo/(fs/2),hi/(fs/2)],btype='bandpass',output='sos')
 return signal.sosfiltfilt(sos,x,axis=1)

def template_ratio(x,centers_s,pre_s,post_s,fs):
 segs=[]; n=x.shape[1]
 for t in centers_s:
  c=int(round(float(t)*fs)); st=c-int(round(pre_s*fs)); en=c+int(round(post_s*fs))
  if st>=0 and en<=n: segs.append(x[:,st:en])
 if not segs: return {'n_epochs':0,'template_rms':None,'signal_rms':float(np.sqrt(np.mean(x**2))),'ratio':None}
 tm=np.mean(np.stack(segs),axis=0); trms=float(np.sqrt(np.mean(tm**2))); srms=float(np.sqrt(np.mean(x**2)))
 return {'n_epochs':len(segs),'template_rms':trms,'signal_rms':srms,'ratio':float(trms/max(1e-12,srms))}

def bcg_metrics(pre19,post19,qrs_times,fs,cfg):
 b=cfg['eeg_preprocessing']
 fpre=bandpass_sos(pre19,1,35,fs,4); fpost=bandpass_sos(post19,1,35,fs,4)
 pre_t=template_ratio(fpre,qrs_times,0.2,0.4,fs); post_t=template_ratio(fpost,qrs_times,0.2,0.4,fs)
 ratio=float(post_t['template_rms']/pre_t['template_rms']) if pre_t['template_rms'] and post_t['template_rms'] is not None else None
 rr=np.diff(qrs_times); hr=float(1.0/np.median(rr)) if len(rr) else None
 def harm(arr):
  if hr is None: return None
  f,P=signal.welch(arr,fs=fs,nperseg=min(1024,arr.shape[1]),axis=1); tot=0.0
  for m in range(1,6):
   fc=m*hr; mask=(f>=fc*0.75)&(f<=fc*1.25); tot+=float(np.sum(P[:,mask]))
  return tot
 hp_pre=harm(fpre); hp_post=harm(fpost)
 inps=float(hp_pre/max(1e-30,hp_post)) if (hp_pre is not None and hp_post is not None and hp_post>0) else None
 def bp(arr,lo,hi):
  f,P=signal.welch(arr,fs=fs,nperseg=min(1024,arr.shape[1]),axis=1); m=(f>=lo)&(f<hi); return float(np.mean(np.sum(P[:,m],axis=1))) if m.any() else None
 ar=float(bp(fpost,8,12)/bp(fpre,8,12)) if bp(fpre,8,12) else None
 g=b['gates']; return {'pre_template':pre_t,'post_template':post_t,'matched_domain_template_residual_ratio':ratio,'inps_harmonic_power_ratio':inps,'heart_rate_hz_estimate':hr,'alpha_power_ratio_post_over_pre_report_only':ar,'matched_domain_pass':bool(ratio is not None and ratio<=g['bcg_matched_domain_post_over_pre_ratio_max']),'inps_pass':bool(inps is not None and inps>=g['bcg_inps_harmonic_power_ratio_min']),'overlap_alpha_adverse_report_only':bool(ar is not None and ar<0.75)}

def channel_qc(x,fs,cfg):
 x15=bandpass_sos(x,1,15,fs,4); std=np.std(x15,axis=1); rms=np.sqrt(np.mean(x15**2,axis=1)); med=float(np.median(rms)); iqr=float(np.percentile(rms,75)-np.percentile(rms,25)); thr=med+6*iqr
 bad=(std<=1e-9)|(rms>thr)|(~np.isfinite(x15).all(axis=1))
 def bands(arr,lo,hi):
  f,P=signal.welch(arr,fs=fs,nperseg=400,axis=1); m=(f>=lo)&(f<hi); return float(np.mean(np.sum(P[:,m],axis=1)))
 bands_d={k:bands(x,lo,hi) for k,(lo,hi) in {'delta':(1,4),'theta':(4,8),'alpha':(8,12),'beta':(12,30),'gamma':(30,45)}.items()}
 med_std=float(np.median(np.std(x,axis=1))); g=cfg['eeg_preprocessing']['gates']
 neural_ok=bool(all(np.isfinite(v) and v>0 for v in bands_d.values()) and 1.0<=med_std<=500.0)
 return {'required19_good':bool((not bad.any()) and np.isfinite(x15).all()),'n_bad_channels':int(bad.sum()),'channel_std_min_median_max':[float(std.min()),float(np.median(std)),float(std.max())],'channel_rms_min_median_max':[float(rms.min()),med,float(rms.max())],'rms_threshold':thr,'bands_unfiltered_1_45':bands_d,'median_unfiltered_std_uv':med_std,'neural_gate_pass':neural_ok,'eeg15_uv':x15}

def lowpass_ratio(x,fs=200.0):
 f,P=signal.welch(x,fs=fs,nperseg=min(1024,x.shape[1]),axis=1); sig=(f>=1)&(f<=45); stop=(f>=55)&(f<=95)
 ps=float(np.mean(np.sum(P[:,sig],axis=1))) if sig.any() else 0.0; pst=float(np.mean(np.sum(P[:,stop],axis=1))) if stop.any() else 0.0
 r=float(pst/ps) if ps>0 else None; return {'ratio':r,'gate_pass':bool(r is not None and r<=0.01)}

def support_qc(eeg15,frame_starts,tr,cfg):
 fs=200.0; frame_len=int(round(tr*fs)); hist=int(round(16*fs)); nf=len(frame_starts)
 sample_rms=np.sqrt(np.mean(eeg15**2,axis=0)); amps=np.full(nf,np.nan); defined=np.zeros(nf,bool)
 for j,st in enumerate(frame_starts):
  st=int(st); en=st+frame_len
  if st>=0 and en<=sample_rms.shape[0]: amps[j]=float(np.mean(sample_rms[st:en])); defined[j]=True
 vals=amps[defined]; thr=float(np.median(vals)+6.0*(np.percentile(vals,75)-np.percentile(vals,25))) if len(vals) else None
 direct=np.zeros(nf,bool)
 if thr is not None: direct[defined]=vals>thr
 h=np.asarray(spm_hrf(t_r=tr,oversampling=50,time_length=32.0,onset=0.0),dtype=float); nb=len(h)//50; hk=h[:nb*50].reshape(nb,50).sum(axis=1); hk=hk/max(1e-12,hk.sum()); conv=np.convolve(direct.astype(float),hk)[:nf]; contaminated=direct|(conv>0)
 contam_intervals=[(int(frame_starts[j]),int(frame_starts[j])+frame_len) for j in np.where(contaminated)[0]]
 reasons=[collections.Counter() for _ in range(nf)]; valid=np.zeros(nf,bool); n=eeg15.shape[1]
 for j,st in enumerate(frame_starts):
  st=int(st); en=st+frame_len; hs=st-hist; ok=True
  if hs<0 or st<0 or en>n: ok=False; reasons[j]['outside_run_or_insufficient_16s_history']+=1
  for a,b in contam_intervals:
   if not (en<=a or hs>=b): ok=False; reasons[j]['contaminated_history_overlap']+=1
   if not (en<=a or st>=b): ok=False; reasons[j]['contaminated_target_overlap']+=1
  if contaminated[j]: ok=False; reasons[j]['target_frame_contaminated']+=1
  valid[j]=bool(ok)
 longest=0; cur=0; span=None; start=None
 for j,v in enumerate(valid):
  if v:
   if cur==0: start=j
   cur+=1
   if cur>longest: longest=cur; span=[start,j]
  else: cur=0
 sup={'n_frames_total':int(nf),'valid_frames_total':int(valid.sum()),'longest_contiguous_valid_frames':int(longest),'longest_contiguous_valid_seconds':float(longest*tr),'longest_contiguous_valid_span_inclusive':span,
  'B360':{'N3_120':bool(longest>=120),'N6_60':bool(longest>=60),'N9_40':bool(longest>=40)},'B720':{'N3_240':bool(longest>=240),'N6_120':bool(longest>=120),'N9_80':bool(longest>=80)},'B1440':{'N3_480':bool(longest>=480),'N6_240':bool(longest>=240),'N9_160':bool(longest>=160)},'primary_B360_N3_gate_pass':bool(longest>=120),'invalid_frames_by_reason':{k:int(sum(c[k] for c in reasons)) for k in sorted({kk for c in reasons for kk in c})}}
 det={'frame_rms_threshold_uv':thr,'frame_rms_min_median_max_uv':[float(np.min(vals)),float(np.median(vals)),float(np.max(vals))] if len(vals) else None,'n_defined_frames':int(defined.sum()),'direct_outlier_frames_count':int(direct.sum()),'contaminated_frames_count':int(contaminated.sum()),'contaminated_frame_indices':[int(x) for x in np.where(contaminated)[0]],'direct_outlier_frame_indices':[int(x) for x in np.where(direct)[0]],'valid_mask':valid,'direct_mask':direct,'contaminated_mask':contaminated,'frame_amp':amps}
 return sup,det

def preprocess_eeg(raw_eeg_path,raw_vhdr_path,raw_vmrk_path,cfg):
 fs=5000.0; hv=parse_vhdr(raw_vhdr_path); labels=hv['labels']; assert hv['nch']=='64' and hv['samp_us']=='200' and hv['binary']=='INT_16' and all(x in labels for x in cfg['source_and_input']['standard19_names'])
 stdnames=cfg['source_and_input']['standard19_names']; idx=cfg['source_and_input']['standard19_zero_based_indices']; ecg_idx=31
 mk=parse_vmrk(raw_vmrk_path); trig_all=np.asarray([p-1 for t,d,p in mk if t=='Response' and d=='R128'],dtype=np.int64)
 ns=pathlib.Path(raw_eeg_path).stat().st_size//(64*2)
 spacing=np.diff(trig_all)
 if len(trig_all)<25: raise RuntimeError('too few triggers')
 # metadata eligibility already checked by acquisition but verify here
 assert np.all(spacing>0) and np.max(np.abs(spacing-6400))<=10 and trig_all[-1]+6400<=ns
 mm=np.memmap(raw_eeg_path,dtype='<i2',mode='r',shape=(ns,64)); sel=list(idx)+[ecg_idx]; data=np.asarray(mm[:,sel].T,dtype=np.float64)*0.5
 Kb,Ka=cfg['eeg_preprocessing']['gradient_aas']['window']; tol=int(cfg['eeg_preprocessing']['gradient_aas']['tr_tol_samples_raw'])
 gr=GradientRemover(data,trig_all,window=(Kb,Ka),tr_tol=tol); corrected=gr.corrected
 start=int(trig_all[Kb]); end=int(trig_all[len(trig_all)-Ka]); crop=np.ascontiguousarray(corrected[:,start:end]); del corrected,data
 trig_rel=trig_all[Kb:len(trig_all)-Ka]-start
 # resample to200Hz
 names=stdnames+['ECG']; types=['eeg']*19+['ecg']; info=mne.create_info(names,fs,types,verbose='ERROR'); raw=mne.io.RawArray(crop*1e-6,info,verbose='ERROR'); rr=raw.resample(200.0,npad='auto',window='auto',pad='auto',method='fft',n_jobs=1,verbose='ERROR'); out=(rr.get_data()*1e6).astype(np.float64)
 if2=False
 ideal=trig_rel.astype(float)*200.0/fs; trig200=np.rint(ideal).astype(np.int64); resid_ms=float(np.max(np.abs(trig200.astype(float)-ideal))/200.0*1000.0); sp200=np.diff(trig200)
 aas_meta={'n_raw_triggers':int(len(trig_all)),'n_kept_triggers':int(len(trig_rel)),'crop_start_raw':start,'crop_end_raw':end,'n_times_200':int(out.shape[1]),'trigger_mapping_max_residual_ms':resid_ms,'trigger_spacing_unique':sorted(set(int(x) for x in sp200))[:20],'trigger_spacing_max_jitter':int(np.max(np.abs(sp200-256))),'ok':bool(resid_ms<=2.5 and np.max(np.abs(sp200-256))<=1)}
 # QRS detection
 raw_q=rr.copy(); ecg_i=19; ecg=out[ecg_i].copy(); med=float(np.median(ecg)); mad=float(np.median(np.abs(ecg-med))); lim=8*1.4826*max(mad,1e-12); win=np.clip(ecg,med-lim,med+lim); raw_q._data[ecg_i]=(win*1e-6).astype(float)
 ev,_,_=find_ecg_events(raw_q,event_id=999,ch_name='ECG',tstart=0.0,l_freq=5.0,h_freq=35.0,qrs_threshold='auto',filter_length='10s',reject_by_annotation=False,verbose='ERROR')
 ds=ev[:,0].astype(np.int64); ecg_f=bandpass_sos(win[None,:],5,35,200.0,3)[0]; refr=int(round(0.25*200)); kept=[]; i=0; ds=np.sort(ds)
 while i<len(ds):
  j=i+1
  while j<len(ds) and ds[j]-ds[j-1]<refr: j+=1
  cl=ds[i:j]; kept.append(int(cl[np.argmax(np.abs(ecg_f[cl]))] if len(cl)>1 else cl[0])); i=j
 keep=np.asarray(kept,dtype=np.int64); qrs_t=keep/200.0; rr_i=np.diff(qrs_t)
 qrs={'n_detected':int(len(ds)),'n_retained':int(len(keep)),'n_dropped_refractory':int(len(ds)-len(keep)),'average_pulse_bpm':float(60/np.median(rr_i)) if len(rr_i) else None,'min_rr_s':float(rr_i.min()) if len(rr_i) else None,'qrs_gate_pass':bool(len(keep)>=2 and len(rr_i)>0 and 40<=60/np.median(rr_i)<=160 and rr_i.min()>=0.25)}
 # BCG correction: frozen protocol selects SSP rank2 (OBS3 was rejected by synthetic neural-retention check)
 bcg_method=cfg['eeg_preprocessing'].get('bcg_method','ssp_rank2')
 raw20=mne.io.RawArray(out*1e-6,mne.create_info(names,200.0,types,verbose='ERROR'),verbose='ERROR')
 pre19=out[:19].copy()
 if bcg_method=='obs3':
  obs=apply_pca_obs(raw20,picks=stdnames,qrs_times=qrs_t,n_components=3,n_jobs=1,copy=True,verbose='ERROR'); bcg_arr=(obs.get_data()*1e6).astype(np.float64)
 elif bcg_method=='ssp_rank2':
  from mne.preprocessing import compute_proj_ecg
  raw_q2=raw20.copy(); raw_q2._data[ecg_i]=(win*1e-6).astype(float)
  p=cfg['eeg_preprocessing']['ssp_rank2_params']
  po=compute_proj_ecg(raw_q2,ch_name='ECG',n_eeg=int(p['n_eeg']),tmin=float(p['tmin']),tmax=float(p['tmax']),l_freq=float(p['l_freq']),h_freq=float(p['h_freq']),ecg_l_freq=float(p['ecg_l_freq']),ecg_h_freq=float(p['ecg_h_freq']),average=bool(p['average']),avg_ref=bool(p['avg_ref']),no_proj=bool(p['no_proj']),reject=p['reject'],filter_length=p['filter_length'],n_jobs=int(p['n_jobs']),copy=True,verbose='ERROR')
  projs=list(po[0]) if isinstance(po,tuple) else list(po)
  raw_after=raw_q2.copy(); raw_after.add_proj(projs); raw_after.apply_proj(); bcg_arr=(raw_after.get_data()*1e6).astype(np.float64)
  ica_meta_placeholder={'ssp_projectors':len(projs)}
 else: raise RuntimeError(f'unknown bcg_method {bcg_method}')
 post_obs=bcg_arr[:19].copy(); post_obs=post_obs-post_obs.mean(axis=0,keepdims=True)
 # filter 0.5-45
 post_f=bandpass_sos(post_obs,0.5,45,200.0,4); ecg_f2=bandpass_sos(bcg_arr[19:20,:],0.5,45,200.0,4)[0]
 # ICA
 raw19=mne.io.RawArray(post_f*1e-6,mne.create_info(stdnames,200.0,'eeg',verbose='ERROR'),verbose='ERROR')
 ica=ICA(n_components=0.99,method='fastica',random_state=20261223,max_iter='auto',verbose='ERROR'); ica.fit(raw19)
 src=ica.get_sources(raw19).get_data(); ecg35=bandpass_sos(ecg_f2[None,:],5,35,200.0,4)[0]; proxy=(post_f[0]-post_f[1])
 def corr_vec(src,ref):
  ref=np.asarray(ref,float); ref=ref-ref.mean(); den=np.sqrt(np.sum((src-src.mean(axis=1,keepdims=True))**2,axis=1)*np.sum(ref**2));
  return (src-src.mean(axis=1,keepdims=True))@ref/np.maximum(den,1e-30)
 rc=corr_vec(src,ecg35); oc=corr_vec(src,proxy); excl=[]; detail={}
 if len(rc) and np.max(np.abs(rc))>=0.80:
  ii=int(np.argmax(np.abs(rc))); excl.append(ii); detail['cardiac_component']=ii; detail['cardiac_abs_corr']=float(abs(rc[ii]))
 if len(oc):
  oc2=oc.copy();
  for ii in excl: oc2[ii]=0
  if np.max(np.abs(oc2))>=0.85:
   ii=int(np.argmax(np.abs(oc2))); excl.append(ii); detail['ocular_component']=ii; detail['ocular_abs_corr']=float(abs(oc2[ii]))
 ica.exclude=excl; clean19=(ica.apply(raw19).get_data()*1e6).astype(np.float64)
 ica_meta={'n_components':int(src.shape[0]),'removed_indices':excl,'detail':detail,'max_abs_ecg_corr':float(np.max(np.abs(rc))) if len(rc) else None,'max_abs_ocular_corr':float(np.max(np.abs(oc))) if len(oc) else None}
 # metrics
 qc=channel_qc(clean19,200.0,cfg); eeg15=qc.pop('eeg15_uv')
 grad=template_ratio(eeg15,trig200/200.0,0.0,1.28,200.0); grad['gate_pass']=bool(grad['ratio'] is not None and grad['ratio']<=0.10)
 bmet=bcg_metrics(pre19,clean19,qrs_t,200.0,cfg)
 lp=lowpass_ratio(clean19)
 sup,det=support_qc(eeg15,trig200,1.28,cfg)
 gates={'source_header':True,'timing_resample':aas_meta['ok'],'qrs':qrs['qrs_gate_pass'],'gradient':grad['gate_pass'],'bcg':bool(bmet['matched_domain_pass'] and bmet['inps_pass']),'channel_neural':bool(qc['required19_good'] and qc['neural_gate_pass']),'lowpass':lp['gate_pass'],'support_B360_N3':bool(sup['primary_B360_N3_gate_pass'])}
 return {'clean19':clean19.astype(np.float32),'eeg15':eeg15.astype(np.float32),'triggers200':trig200,'triggers_rel_s':trig_rel.astype(float)/5000.0,'qrs_times':qrs_t,'pre19':pre19.astype(np.float32),'aas':aas_meta,'qrs':qrs,'obs_ica':ica_meta,'gradient':grad,'bcg':bmet,'channel_qc':qc,'lowpass':lp,'support':sup,'support_detail':det,'gates':gates,'all_eeg_pass':bool(all(gates.values()))}

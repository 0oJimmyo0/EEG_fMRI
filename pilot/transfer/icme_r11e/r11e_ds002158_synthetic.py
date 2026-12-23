#!/usr/bin/env python3
"""Pre-pilot synthetic qualification for ds002158 continuous MNE pipeline (seeds 5101,5102)."""
from __future__ import annotations
import json,os,pathlib,sys,time
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
import numpy as np, mne
from scipy import signal
HERE=pathlib.Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
from r11e_common import PRIV,STD19,STD_IDX,utc
from r11e_ds002158_lib import preprocess_eeg,bandpass_sos
mne.set_log_level('ERROR')

def make_fixture(seed,cfg):
 rng=np.random.default_rng(seed); fs=5000.0; TR=1.28; tr_samp=6400; n_tr=170; pre=6400; tail=10000; total=pre+n_tr*tr_samp+tail
 trig=pre+np.arange(n_tr)*tr_samp
 V=np.linalg.qr(rng.normal(size=(19,3)))[0]
 white=rng.normal(size=(19,total)); freqs=np.fft.rfftfreq(total,d=1/fs); shape=np.zeros_like(freqs); mask=(freqs>=1.0)&(freqs<=45.0); shape[mask]=1/np.sqrt(np.maximum(freqs[mask],1.0))
 bb=np.fft.irfft(np.fft.rfft(white,axis=1)*shape[None,:],n=total,axis=1); bb=bb/np.std(bb,axis=1,keepdims=True)*2.2
 t=np.arange(total)/fs; alpha=np.sin(2*np.pi*10.37*t+rng.uniform(0,2*np.pi,size=(19,1)))*2.2
 neural=bb+alpha; neural=neural-V@(V.T@neural)
 # gradient template 16 bursts per TR
 g=np.zeros(tr_samp)
 for sl in range(16):
  idx=int(round(sl*tr_samp/16)); g[idx:idx+45]+=rng.normal(size=45)*650.0
 gw=rng.uniform(0.8,1.2,size=19); grad=np.zeros((19,total))
 for k in range(-1,n_tr+1):
  st=pre+k*tr_samp
  if st>=0 and st+tr_samp<=total:
   grad[:,st:st+tr_samp]=gw[:,None]*g[None,:]*(1.0+0.0*np.sin(2*np.pi*k/17.0))
 # ECG QRS
 ecg=np.zeros(total); qrs=[]
 tq=0.8+rng.uniform(0,0.2)
 while tq<(total-1000)/fs:
  qrs.append(tq); qs=int(round(tq*fs)); tt=np.arange(-300,600)
  wave=(0.25*np.exp(-((tt+140)/50.0)**2)-1.0*np.exp(-(tt/16.0)**2)+0.35*np.exp(-((tt-60)/24.0)**2)+0.25*np.exp(-((tt-360)/90.0)**2))
  st=qs-300; en=qs+600
  if st>=0 and en<=total: ecg[st:en]+=wave*1200.0
  tq+=rng.uniform(0.72,0.98)
 ecg+=rng.normal(scale=5.0,size=total)
 # BCG rank3 waveforms around QRS; use distinct temporal wave shapes and V columns
 bcg=np.zeros((19,total)); qrs=np.asarray(qrs)
 for qi,tq in enumerate(qrs):
  lat=int(round(rng.normal(0,0.006)*fs)); st=int(round(tq*fs))-1000+lat; en=st+3000
  if st<0 or en>total: continue
  tt=np.arange(-1000,2000)/fs; amp=1+0.15*np.sin(2*np.pi*qi/17.0)
  w1=(0.9*np.exp(-tt/0.45)*np.sin(2*np.pi*2.1*tt)*(tt>=0)+0.45*np.exp(-((tt+0.04)/0.12)**2))*90.0
  w2=(0.6*np.exp(-tt/0.35)*np.sin(2*np.pi*3.0*tt+0.5)*(tt>=0)+0.25*np.exp(-((tt-0.15)/0.16)**2))*90.0
  bcg[:,st:en]+=V[:,0:1]*(amp*0.7*w1[None,:])+V[:,1:2]*(amp*0.45*w2[None,:])
 # ocular blinks on Fp1/Fp2 (indices 0,1)
 blink=np.zeros((19,total)); nblink=0
 for b in range(nblink):
  t0=rng.uniform(10,(total-10000)/fs); c=int(round(t0*fs)); tt=np.arange(-1000,1000)/fs; w=28.0*np.exp(-(tt/0.12)**2)
  st=c-1000; en=c+1000
  if st>=0 and en<=total:
   blink[0,st:en]+=w; blink[1,st:en]-=w; blink[2:6,st:en]+=0.3*w
 noise=rng.normal(scale=0.6,size=(19,total))
 eeg=neural+grad+bcg+blink+noise
 # write BrainVision-like raw int16 64ch
 datdir=PRIV/'attempts'/f'synth_{seed}'; datdir.mkdir(parents=True,exist_ok=True)
 lab=['X']*64
 for i,name in zip(STD_IDX,STD19): lab[i]=name
 lab[31]='ECG'
 # ensure names not conflict; set non-standard labels unique
 for i in range(64):
  if lab[i]=='X': lab[i]=f'CH{i+1}'
 labels=lab
 rawp=datdir/'synth.eeg'; mm=np.memmap(rawp,dtype='<i2',mode='w+',shape=(total,64)); mm[:]=0
 mm[:,STD_IDX]=np.clip(np.rint(eeg.T/0.5),-32768,32767).astype('<i2'); mm[:,31]=np.clip(np.rint(ecg/0.5),-32768,32767).astype('<i2'); mm.flush(); del mm
 vh=datdir/'synth.vhdr'; lines=['Brain Vision Data Exchange Header File Version 1.0','[Common Infos]','DataFile=synth.eeg','MarkerFile=synth.vmrk','DataFormat=BINARY','DataOrientation=MULTIPLEXED','NumberOfChannels=64','SamplingInterval=200','[Binary Infos]','BinaryFormat=INT_16','[Channel Infos]']+[f'Ch{i+1}={labels[i]},,0.5,µV' for i in range(64)]; vh.write_text('\n'.join(lines)+'\n')
 vm=datdir/'synth.vmrk'; vl=['Brain Vision Data Exchange Marker File, Version 1.0','[Common Infos]','DataFile=synth.eeg','[Marker Infos]']
 for i,p in enumerate(trig,1): vl.append(f'Mk{i}=Response,R128,{int(p)+1},1,0')
 vm.write_text('\n'.join(vl)+'\n')
 return {'datdir':datdir,'total':total,'trig':trig,'neural':neural,'labels':labels}

def eval_seed(seed,cfg):
 t0=time.time(); fx=make_fixture(seed,cfg); datdir=fx['datdir']
 out=preprocess_eeg(datdir/'synth.eeg',datdir/'synth.vhdr',datdir/'synth.vmrk',cfg)
 # truth at 200Hz cropped interior and avg reference/bandpass
 start=int(fx['trig'][10]); end=int(fx['trig'][170-11]); truth_crop=fx['neural'][:,start:end]
 truth_crop=truth_crop-truth_crop.mean(axis=0,keepdims=True)
 info=mne.create_info(STD19,5000.0,'eeg',verbose='ERROR'); rr=mne.io.RawArray(truth_crop*1e-6,info,verbose='ERROR').resample(200.0,npad='auto',window='auto',pad='auto',method='fft',n_jobs=1,verbose='ERROR'); truth=(rr.get_data()*1e6).astype(np.float64)
 clean=out['clean19'].astype(np.float64)
 def slope(a,b):
  a=a.ravel(); b=b.ravel(); return float(np.dot(a,b)/max(1e-12,np.dot(b,b)))
 # filter both 0.5-45
 tf=bandpass_sos(truth,0.5,45,200.0,4); cf=bandpass_sos(clean,0.5,45,200.0,4)
 broad=slope(cf,tf); alpha_s=slope(bandpass_sos(cf,9,12,200,4),bandpass_sos(tf,9,12,200,4))
 checks={'gradient_gate':bool(out['gradient']['gate_pass'] and out['gradient']['ratio']<=0.10),'qrs_gate':bool(out['qrs']['qrs_gate_pass']),'bcg_ratio_gate':bool(out['bcg']['matched_domain_pass'] and out['bcg']['inps_pass']),'channel_qc':bool(out['channel_qc']['required19_good'] and out['channel_qc']['neural_gate_pass']),'support_B360_N3':bool(out['support']['primary_B360_N3_gate_pass']),'neural_broadband_0.85_1.15':bool(0.85<=broad<=1.15),'neural_alpha_0.85_1.15':bool(0.85<=alpha_s<=1.15),'all_eeg_gates':bool(out['all_eeg_pass'])}
 return {'seed':seed,'ok':bool(all(checks.values())),'checks':checks,'aas':out['aas'],'gradient':out['gradient'],'qrs':out['qrs'],'bcg':out['bcg'],'ica':out['obs_ica'],'channel_qc':out['channel_qc'],'support':out['support'],'neural_retention':{'broadband_slope':broad,'alpha_slope':alpha_s},'wall_seconds':time.time()-t0}

def main():
 cfg=json.loads((HERE/'R11E_DS002158_FROZEN_CONFIG.json').read_text())
 res=[eval_seed(s,cfg) for s in [5101,5102]]
 rep={'schema':'icme-r11e-ds002158-synthetic-qualification-v1','stage':'ICME-R11E Task2 pre-pilot synthetic','created_utc':utc(),'status':'PASS' if all(r['ok'] for r in res) else 'FAIL','fixtures':res}
 (HERE/'R11E_DS002158_SYNTHETIC_QUALIFICATION_RESULTS.json').write_text(json.dumps(rep,indent=2,default=str)+'\n')
 print(json.dumps({'status':rep['status'],'fixtures':[{'seed':r['seed'],'ok':r['ok'],'checks':r['checks'],'wall':round(r['wall_seconds'],1)} for r in res]},indent=2))
 if rep['status']!='PASS': raise SystemExit(2)
if __name__=='__main__': main()

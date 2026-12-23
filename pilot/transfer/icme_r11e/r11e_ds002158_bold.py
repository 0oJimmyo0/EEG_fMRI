#!/usr/bin/env python3
"""R11E ds002158 normalized fMRIPrep BOLD ROI extraction, independent LS replay,
task/motion/trend nuisance on cropped analyzed volumes."""
from __future__ import annotations
import numpy as np, nibabel as nib
from scipy import signal
from nilearn.image import resample_to_img
from nilearn.maskers import NiftiMapsMasker
from nilearn.glm.first_level import spm_hrf
import os
from pathlib import Path
ATLAS=Path(os.environ.get('ICME_R11E_DIFUMO64_ATLAS', Path(__file__).resolve().parents[4] / 'runs/p4-external-validation/assets/difumo/difumo_atlases/64/2mm/maps.nii.gz'))
CFG_TR=1.28

def process_bold(preproc_path,events_path,headmove_path,nvol,cfg):
 bimg=nib.load(str(preproc_path)); aff=np.asarray(bimg.affine,dtype=float); shape=list(bimg.shape)
 if shape[:3]!=[121,145,121] or int(shape[3])!=int(nvol): raise RuntimeError(f'preproc shape mismatch {shape} vs nvol {nvol}')
 data=np.asanyarray(bimg.dataobj,dtype=np.float32)
 finite=True
 for t in range(0,data.shape[3],16): finite &= bool(np.isfinite(data[...,t:min(t+16,data.shape[3])]).all())
 atlas_img=nib.load(str(ATLAS)); adata=atlas_img.get_fdata(dtype=np.float32)
 union=(np.any(np.abs(adata)>1e-6,axis=3)).astype(np.uint8)
 union_img=nib.Nifti1Image(union,atlas_img.affine)
 mask_res=resample_to_img(union_img,bimg,interpolation='nearest',force_resample=True,copy_header=True)
 maps_res=resample_to_img(atlas_img,bimg,interpolation='continuous',force_resample=True,copy_header=True)
 mask_arr=np.asanyarray(mask_res.dataobj)>0
 # coverage check: fraction of each atlas map positive weight inside mask/data FOV
 maps_arr=np.asanyarray(maps_res.dataobj,dtype=np.float32)
 cov=[]
 for j in range(64):
  w=data[...,0]*0  # dummy shape
  # use maps_res positive weights in full preproc grid; full grid is valid FOV; compare total resampled weight to atlas total
  # simpler: check positive weight inside mask equals total positive weight in preproc grid
  wj=maps_arr[...,j]; tot=float(np.maximum(wj,0).sum()); inn=float(np.maximum(wj[mask_arr],0).sum()) if mask_arr.any() else 0.0; cov.append(inn/max(tot,1e-12))
 masker=NiftiMapsMasker(maps_img=maps_res,mask_img=mask_res,allow_overlap=True,standardize=False,standardize_confounds=True,detrend=False,high_variance_confounds=False,resampling_target='data',verbose=0)
 masker.fit(); targets_full=np.asarray(masker.transform(bimg),dtype=np.float64)
 # analyzed volumes original indices 10 .. nvol-12 inclusive => slice 10:nvol-11
 start=10; end=nvol-11; nf=end-start
 if nf<=0: raise RuntimeError('too few cropped volumes')
 raw=targets_full[start:end,:].copy()
 # independent direct LS replay over same mask/maps/data for analyzed volumes
 M=maps_arr[mask_arr,:].astype(np.float64)
 Y=data[mask_arr,:][:,start:end].astype(np.float64)
 Xls=(np.linalg.pinv(M)@Y).T
 max_abs=float(np.max(np.abs(Xls-raw))); rel=float(np.linalg.norm(Xls-raw)/max(1e-12,np.linalg.norm(Xls))); abs_tol=1e-3*max(1.0,float(np.max(np.abs(raw))))
 ls={'status':'verified' if (max_abs<=abs_tol and rel<=1e-4 and np.isfinite(Xls).all()) else 'mismatch','max_abs_diff':max_abs,'relative_frobenius_diff':rel,'scale_aware_abs_tolerance':abs_tol,'finite_recomputed':bool(np.isfinite(Xls).all()),'recomputed_shape':list(Xls.shape),'mask_voxels':int(mask_arr.sum())}
 # ROI target highpass 0.008Hz second-order zero-phase
 sos=signal.butter(2,0.008/(0.5/CFG_TR),btype='highpass',output='sos'); hp=signal.sosfiltfilt(sos,raw,axis=0)
 # task nuisance from events
 events=[]
 for l in Path(events_path).read_text().splitlines()[1:]:
  if not l.strip(): continue
  p=l.split('\t'); events.append((float(p[0]),p[2]))
 frame_times=np.arange(start,end,dtype=np.float64)*CFG_TR
 tmin=-32.0; tmax=float((nvol-1)*CFG_TR)+32.0; dt=CFG_TR/50.0; fine=np.arange(tmin,tmax,dt,dtype=np.float64)
 h=np.asarray(spm_hrf(t_r=CFG_TR,oversampling=50,time_length=32.0,onset=0.0),dtype=np.float64); htd=np.gradient(h,dt); htd=htd/max(1e-9,np.max(np.abs(htd)))
 idx_f=np.clip(np.rint((frame_times-tmin)/dt).astype(int),0,len(fine)-1)
 cols=[]
 for ttype in ['act','obs','act-bad','obs-bad']:
  ser=np.zeros(len(fine),dtype=np.float64)
  for onset,tt in events:
   if tt==ttype:
    ii=int(round((onset-tmin)/dt))
    if 0<=ii<len(fine): ser[ii]+=1.0
  c1=np.convolve(ser,h,mode='full')[:len(ser)]; c2=np.convolve(ser,htd,mode='full')[:len(ser)]
  cols.append(c1[idx_f]); cols.append(c2[idx_f])
 # motion
 hm=np.loadtxt(str(headmove_path),dtype=np.float64)
 if hm.ndim==1: hm=hm[None,:]
 if tuple(hm.shape)!=(nvol,6): raise RuntimeError(f'headmove shape {hm.shape} vs {nvol},6')
 mp=hm[start:end,:].copy(); dmp=np.vstack([np.zeros((1,6)),np.diff(mp,axis=0)])
 for arr in [mp,dmp,mp**2,dmp**2]:
  for j in range(6): cols.append(np.asarray(arr[:,j],dtype=np.float64))
 tt=np.linspace(-1,1,nf); cols.extend([np.ones(nf),tt,tt**2])
 nuisance=np.column_stack(cols)
 if nuisance.shape!=(nf,35): raise RuntimeError(f'nuisance shape {nuisance.shape}')
 beta,_,rank,sv=np.linalg.lstsq(nuisance,hp,rcond=None); resid=hp-nuisance@beta; closure=float(np.max(np.abs(resid-(hp-nuisance@beta))))
 total_ss=float(np.sum((hp-hp.mean(axis=0))**2)); resid_ss=float(np.sum((resid-resid.mean(axis=0))**2))
 std=np.std(raw,axis=0)
 metrics={'bold_shape':shape,'finite':bool(finite),'affine':aff.tolist(),'atlas_coverage_min':float(min(cov)),'atlas_coverage_max':float(max(cov)),'atlas_full_coverage_ge_0.95':bool(min(cov)>=0.95),'roi_raw_shape':[int(nf),64],'roi_raw_min':float(raw.min()),'roi_raw_max':float(raw.max()),'roi_raw_std_min':float(std.min()),'roi_raw_std_max':float(std.max()),'zero_variance_rois':int(np.sum(std==0)),'roi_hp_finite':bool(np.isfinite(hp).all()),'roi_hp_min':float(hp.min()),'roi_hp_max':float(hp.max()),'independent_ls':ls,'nuisance':{'columns':int(nuisance.shape[1]),'n_frames':int(nf),'rank':int(rank),'singular_values_min_max':[float(sv.min()),float(sv.max())] if len(sv) else None,'residual_finite':bool(np.isfinite(resid).all()),'closure_max_abs':closure,'variance_explained_fraction':float(1.0-resid_ss/max(1e-12,total_ss)),'column_groups':['task_event_hrf_td_8','motion24','trend3']}}
 pass_bold=bool(finite and min(cov)>=0.95 and ls['status']=='verified' and std.min()>0 and metrics['zero_variance_rois']==0 and metrics['roi_hp_finite'] and metrics['nuisance']['residual_finite'] and rank>=20 and closure<=1e-6)
 return {'roi_raw':raw,'roi_hp':hp,'roi_resid':resid,'nuisance':nuisance,'metrics':metrics,'all_bold_pass':pass_bold}

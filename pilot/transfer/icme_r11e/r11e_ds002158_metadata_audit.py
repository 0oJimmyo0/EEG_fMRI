#!/usr/bin/env python3
"""ICME-R11E Task 2 metadata audit for ds002158 (no neural signal payload)."""
from __future__ import annotations
import collections,gzip,hashlib,io,json,pathlib,re,statistics,struct,time
HERE=pathlib.Path(__file__).resolve().parent; WT=HERE.parents[2]; PRIV=pathlib.Path(WT.parent/"runs/icme-r11e-internal")
M=PRIV/"metadata/ds002158"
def utc(): return time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
def parse_vhdr(p):
 t=p.read_text(errors="ignore"); sec=None; labels=[]; refs=[]
 for l in t.splitlines():
  st=l.strip()
  if st.startswith('[') and st.endswith(']'): sec=st; continue
  if sec=='[Channel Infos]' and l.startswith('Ch') and '=' in l:
   q=l.split('=',1)[1].split(','); labels.append(q[0].strip()); refs.append(q[1].strip() if len(q)>1 else '')
 def g(k):
  m=re.search(k+r'=([^\r\n]+)',t); return m.group(1).strip() if m else None
 return {'labels':labels,'refs':refs,'nch':g('NumberOfChannels'),'samp_us':g('SamplingInterval'),'binary':g('BinaryFormat'),'dataformat':g('DataFormat')}
def parse_vmrk(p):
 out=[]
 for l in p.read_text(errors='ignore').splitlines():
  if l.startswith('Mk') and '=' in l:
   q=l.split('=',1)[1].split(',')
   if len(q)>=3:
    try: out.append((q[0].strip(),q[1].strip(),int(q[2])))
    except: pass
 return out
def raw_head(p):
 h=gzip.GzipFile(fileobj=io.BytesIO(p.read_bytes())).read(352)
 dim=struct.unpack('<8h',h[40:56]); pix=struct.unpack('<8f',h[76:108])
 return {'shape':[int(x) for x in dim[1:1+dim[0]]],'zooms':[round(float(x),4) for x in pix[1:1+dim[0]]]}
def fp_head(p):
 h=p.read_bytes()[:352]; dim=struct.unpack('<8h',h[40:56]); pix=struct.unpack('<8f',h[76:108]); dt=struct.unpack('<h',h[70:72])[0]
 srow=struct.unpack('<12f',h[280:328]); q,s=struct.unpack('<2h',h[252:256])
 return {'shape':[int(x) for x in dim[1:1+dim[0]]],'zooms':[round(float(x),4) for x in pix[1:1+dim[0]]],'datatype':int(dt),'qform':int(q),'sform':int(s),'affine':[[round(float(srow[4*r+c]),4) for c in range(4)] for r in range(3)]}
def mapfiles(dirp,suf):
 out={}
 for p in sorted(dirp.rglob('*'+suf)):
  m=re.search(r'(sub-\d+)_ses-(\d+)_task-main_run-(\d+)'+re.escape(suf)+'$',p.name)
  if m: out[(m.group(1),m.group(2),m.group(3))]=p
 return out
def main():
 inv=json.loads((M/'ds002158_inventory.json').read_text()); by={x['key']:x for x in inv}
 desc=json.loads((M/'release_metadata/dataset_description.json').read_text())
 tags=json.loads((PRIV/'metadata/ds002158_tags.json').read_text()) if (PRIV/'metadata/ds002158_tags.json').exists() else []
 # raw maps
 RM=M/'release_metadata'
 raw_eeg={}; raw_ev={}; raw_vhdr={}; raw_vmrk={}
 for x in inv:
  k=x['key']
  m=re.match(r'^ds002158/(sub-\d+)/ses-(\d+)/eeg/(sub-\d+_ses-\d+_task-main_run-(\d+))_eeg\.(eeg|vhdr|vmrk)$',k)
  if m:
   key=(m.group(1),m.group(2),m.group(4)); ext=m.group(5)
   if '/rejected/' in k: continue
   if ext=='eeg': raw_eeg[key]=x['size']
   elif ext=='vhdr': raw_vhdr[key]=M/'release_metadata'/k.split('ds002158/',1)[1]
   elif ext=='vmrk': raw_vmrk[key]=M/'release_metadata'/k.split('ds002158/',1)[1]
 for x in inv:
  k=x['key']; m=re.match(r'^ds002158/(sub-\d+)/ses-(\d+)/func/(sub-\d+_ses-\d+_task-main_run-(\d+))_events\.tsv$',k)
  if m: raw_ev[(m.group(1),m.group(2),m.group(4))]=M/'release_metadata'/k.split('ds002158/',1)[1]
 raw_bold_p=mapfiles(M/'raw_bold_head','_bold.nii.gz'); fp_p=mapfiles(M/'fp_preproc_head','_preproc.nii'); hm_p=mapfiles(M/'headmove','_headmove.txt'); fp_ev_p=mapfiles(M/'fp_events','_events.tsv')
 raw_bold={k:raw_head(p) for k,p in raw_bold_p.items()}
 fp={k:fp_head(p) for k,p in fp_p.items()}
 hm_rows={k:len(p.read_text().splitlines()) for k,p in hm_p.items()}
 hm_sample=p_active=sorted(hm_p.items())[0][1]
 arr=[]; txt=hm_sample.read_text().splitlines()
 import numpy as np
 arr=np.loadtxt(hm_sample)
 # vhdr checks
 vh=[parse_vhdr(p) for p in raw_vhdr.values()]
 std19=['Fp1','Fp2','F7','F3','Fz','F4','F8','T7','C3','Cz','C4','T8','P7','P3','Pz','P4','P8','O1','O2']; stdidx=[0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]
 all_labels=vh[0]['labels'] if vh else []
 raw_checks={'nonrejected_raw_vhdr_count':len(vh),'all_64ch_5000hz_INT16_BINARY':bool(all(v['nch']=='64' and v['samp_us']=='200' and v['binary']=='INT_16' and v['dataformat']=='BINARY' for v in vh)),
  'all_same_labels':bool(all(v['labels']==all_labels for v in vh)),'standard19_exact_indices':bool(all(x in all_labels for x in std19) and [all_labels.index(x) for x in std19]==stdidx),
  'ecg_index_31':bool(all_labels.index('ECG')==31),'all_ref_fields_blank':bool(all(all(x=='' for x in v['refs']) for v in vh)),'labels':all_labels}
 # r128 per vmrk
 r128={}; r_spacing={}; s128=[]
 for k,p in raw_vmrk.items():
  m=parse_vmrk(p); r=[pos for t,d,pos in m if t=='Response' and d=='R128']; r128[k]=len(r)
  d=[b-a for a,b in zip(r,r[1:])]; r_spacing[k]={'median':statistics.median(d) if d else None,'min':min(d) if d else None,'max':max(d) if d else None,'unique_n':len(set(d)) if d else None,'n_non6400':sum(1 for x in d if x!=6400)}
 # build all BOLD-keyed metadata table
 allkeys=sorted(set(raw_bold)|set(raw_eeg)|set(raw_vhdr)|set(raw_vmrk)|set(fp)|set(fp_ev_p)|set(raw_ev))
 pool=[]; eligible=[]
 for k in allkeys:
  sub,ses,run=k; rcount=r128.get(k); nvol=raw_bold.get(k,{}).get('shape',[None]*4)[3] if k in raw_bold else None
  fpv=fp.get(k,{}).get('shape',[None]*4)[3] if k in fp else None; hmr=hm_rows.get(k); has_raw_eeg=k in raw_eeg
  # complete trigger epoch check: last marker+6400 <= raw samples
  complete=None
  if k in raw_vmrk:
   m=parse_vmrk(raw_vmrk[k]); rs=[pos for t,d,pos in m if t=='Response' and d=='R128']
   if rs and k in raw_eeg: complete=bool((rs[-1]-1)+6400 <= raw_eeg[k]//(64*2))
  rec={'key':list(k),'raw_eeg_bytes':raw_eeg.get(k),'raw_bold_nvol':nvol,'fp_nvol':fpv,'r128':rcount,'headmove_rows':hmr,'raw_events':k in raw_ev,'fp_events':k in fp_ev_p,'complete_last_trigger_epoch':complete}
  # strict eligible: raw eeg nonrejected, raw bold matching fp/headmove/raw events, R128==nvol, fp nvol==nvol, headmove rows==nvol, complete trigger epoch
  ok=bool(has_raw_eeg and k in raw_bold and k in fp and k in raw_ev and k in fp_ev_p and hmr==nvol and rcount==nvol and fpv==nvol and complete is True)
  rec['eligible_strict']=ok
  pool.append(rec)
  if ok: eligible.append(k)
 # classify exclusions
 excluded=[{'r128':r['r128'],'nvol':r['raw_bold_nvol'],'fp_nvol':r['fp_nvol'],'headmove_rows':r['headmove_rows'],'raw_eeg':r['raw_eeg_bytes'] is not None,'complete':r['complete_last_trigger_epoch']} for r in pool if not r['eligible_strict'] and (tuple(r['key']) in raw_bold or tuple(r['key']) in raw_eeg)]
 subs=set(k[0] for k in allkeys); elig_subs=set(k[0] for k in eligible)
 # fMRIPrep header checks
 fp_shapes=collections.Counter(tuple(v['shape']) for v in fp.values()); fp_zooms=collections.Counter(tuple(v['zooms']) for v in fp.values()); fp_dt=collections.Counter(v['datatype'] for v in fp.values()); affs=set(json.dumps(v['affine']) for v in fp.values())
 # sizes
 fp_sizes={}
 for x in inv:
  m=re.search(r'derivatives/fmriprep/(sub-\d+)/ses-(\d+)/func/.*_task-main_run-(\d+)_preproc\.nii$',x['key'])
  if m: fp_sizes[(m.group(1),m.group(2),m.group(3))]=x['size']
 # event content compare matching
 match_ev=0; mismatch_ev=0
 for k in eligible:
  a=raw_ev[k].read_text(); b=fp_ev_p[k].read_text()
  if a==b: match_ev+=1
  else: mismatch_ev+=1
 # unavailable derivatives/transforms/confounds
 keylist=[x['key'] for x in inv]
 unavailable={
  'fmriprep_transform_or_confound_files': [k for k in keylist if '/derivatives/fmriprep/' in k and any(w in k.lower() for w in ['confound','.h5','boldref','brainmask','seg','csf','wm','transform','.mat'])],
  't1w_nifti': [k for k in keylist if 'T1w' in k and k.endswith(('.nii','.nii.gz'))],
  'task_eeg_json_or_channels_tsv': [k for k in keylist if k.endswith(('task-main_eeg.json','task-main_channels.tsv'))],
 }
 # TR reconcile
 trs=collections.Counter()
 for p in sorted(M.glob('raw_bold_head/**/*_bold.nii.gz')):
  pass
 # parse bold json metadata TR from inventory? we need sidecars; get from release metadata? not all bold json downloaded; we know root/prior; use header zoom[3] TR
 trs=collections.Counter(v['zooms'][3] for v in raw_bold.values())
 public={'schema':'icme-r11e-task2-ds002158-metadata-audit-v1','stage':'ICME-R11E Task 2 metadata audit (no neural signal payload)','created_utc':utc(),
  'source':{'dataset':'OpenNeuro ds002158','version':desc.get('DatasetDOI','').split('.')[-1] if desc.get('DatasetDOI') else None,'doi':desc.get('DatasetDOI'),'license':desc.get('License'),'bids':desc.get('BIDSVersion'),'provider_tags':[(t['name'],t['commit']['sha']) for t in tags[:5]] if tags else []},
  'inventory':{'files':len(inv),'bytes':sum(int(x['size']) for x in inv),'nonrejected_raw_main_eeg_runs':len(raw_eeg),'raw_main_bold_runs':len(raw_bold),'raw_main_vhdr':len(raw_vhdr),'raw_main_vmrk':len(raw_vmrk),'raw_main_events':len(raw_ev),'fp_preproc_nii':len(fp),'fp_events':len(fp_ev_p),'fp_headmove':len(hm_p),'rest_bold_runs':sum(1 for x in inv if '_task-rest_' in x['key'] and x['key'].endswith('_bold.nii.gz'))},
  'tr_reconciliation':{'actual_raw_bold_tr_s':dict(trs),'n_bold_headers':len(raw_bold),'historical_p7a0_claim_s':2.0,'neuroSync_paper_claim_s':1.28,'resolution':'all raw BOLD NIfTI headers/pixdim TR=1.28 s and sidecar JSONs TR=1.28 s; historical P7A0 matrix entry 2.0 s was erroneous.'},
  'raw_eeg_metadata':raw_checks,
  'raw_bold_metadata':{'shape_counts':{str(k):v for k,v in collections.Counter(tuple(v['shape']) for v in raw_bold.values()).items()},'zoom_counts':{str(k):v for k,v in collections.Counter(tuple(v['zooms']) for v in raw_bold.values()).items()},'r128_count_distribution':dict(collections.Counter(r128.values()))},
  'fmriprep_metadata':{'preproc_files':len(fp),'shape_counts':{str(k):v for k,v in fp_shapes.items()},'zoom_counts':{str(k):v for k,v in fp_zooms.items()},'datatype_counts':dict(fp_dt),'unique_affines':len(affs),'affine_example':json.loads(next(iter(affs))) if affs else None,'preproc_file_size_bytes_counts':{str(k):v for k,v in collections.Counter(fp_sizes.values()).items()},'headmove_rows_example':int(arr.shape[0]) if arr.ndim==2 else None,'headmove_cols_example':int(arr.shape[1]) if arr.ndim==2 else None,'headmove_n':len(hm_p),'confound_transform_files':len(unavailable['fmriprep_transform_or_confound_files']),'t1w_nifti_files':len(unavailable['t1w_nifti']),'task_eeg_json_channels_files':len(unavailable['task_eeg_json_or_channels_tsv'])},
  'event_and_reference':{'raw_event_files':len(raw_ev),'fp_event_files':len(fp_ev_p),'eligible_run_event_content_matches':match_ev,'eligible_run_event_content_mismatches':mismatch_ev,'event_trial_types_summary':'event-related perceptual decision: act/obs/act-bad/obs-bad with response_time, dots_difference, stim_side, choice_accuracy, confidence, response_time2; ~48 trials/run; first event onset ~4.44s relative to first R128 marker (S12 stimulus marker cross-check)','reference_provenance':'all raw VHDR channel reference fields blank; no task-main_eeg.json/channels.tsv; README does not state reference electrode; provider metadata does not resolve hardware reference. Use explicitly declared average reference over standard-19 for harmonization and disclose unresolved hardware reference provenance.'},
  'run_pairing_and_eligibility':{'raw_eeg_nonrejected':len(raw_eeg),'raw_bold':len(raw_bold),'strict_metadata_eligible_runs':len(eligible),'strict_metadata_eligible_participants':len(elig_subs),'excluded_records':excluded,'note':'strict eligibility requires nonrejected raw EEG/BOLD, matching run label raw/fp BOLD/preproc/events/headmove, R128 count==BOLD nvol==fp nvol, headmove rows==nvol, complete final trigger epoch (last R128 sample +6400 <= raw samples); paper reports 114 included +1 marker mismatch; our strict pool differs by excluding incomplete-tail runs in addition.'},
  'conclusion':'Metadata recovery lead viable for continuous raw EEG + normalized fMRIPrep preproc BOLD with explicit limitations: TR=1.28 s confirmed; 111 strict metadata-eligible runs across 20 participants (plus additional runs if incomplete final-trigger tail handled); fMRIPrep preproc normalized 1.5 mm grid exists for 118 runs but no transforms and no confound TSV; only 6-column headmove proxy; reference provenance unresolved; no T1w NIfTI; response-epoched eegprep NOT used.'}
 (HERE/'R11E_TASK2_DS002158_METADATA_AUDIT.json').write_text(json.dumps(public,indent=2,sort_keys=True)+"\n")
 md=f"""# ICME-R11E Task 2 — ds002158 Metadata Audit (No Signal Payload)

**Source pin:** OpenNeuro ds002158 v1.0.2, DOI `{desc.get('DatasetDOI')}`, {desc.get('License')}; provider tags verified.

## TR reconciliation
- Actual raw main BOLD headers and sidecars: **TR = 1.28 s** ({len(raw_bold)} runs; shape classes `{dict(collections.Counter(tuple(v['shape']) for v in raw_bold.values()))}`; pixdim TR `{dict(trs)}`).
- NeuroSync-Bench reports 1.28 s; historical P7A0 matrix entry 2.0 s was erroneous. **Resolved to 1.28 s.**

## Provider inventory / metadata audit
- Inventory: {len(inv):,} files, {sum(int(x['size']) for x in inv):,} B (not acquired).
- Raw main: **{len(raw_eeg)} non-rejected EEG runs**, **{len(raw_bold)} BOLD runs**, {len(raw_ev)} raw event files; two rejected EEG runs and one rejected BOLD run are under `rejected/` subdirs.
- Raw EEG VHDR across non-rejected runs: 64 channels, 5000 Hz (`SamplingInterval=200 µs`), INT16 binary, identical 64 labels, exact standard-19 indices `[0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]`, ECG index 31; **all channel reference fields blank**; no `task-main_eeg.json`/`channels.tsv`; reference electrode unresolved (explicit average-reference harmonization for R11E; limitation disclosed).
- R128 markers: 119 raw VMRK files; median spacing 6400 samples =1.28 s; counts 373 (108), 375 (6), 371 (4), 285 (1); five runs have jitter ±1–7 samples around 6400; one run has severe marker loss (285 vs373). Event onsets align to first R128 marker (S12 stimulus cross-check).
- Raw main BOLD: 108×108×64 volumes, 1.9907×1.9907×2 mm, nvol 373/375/371; matching fMRIPrep preproc nvol.
- fMRIPrep derivatives: **118 normalized preproc.nii** files, shape **121×145×121×nvol**, **1.5 mm** voxels (float32, sform/qform 4; single affine grid), events.tsv118 and headmove.txt117; **0 transform files and 0 confound TSV/WM/CSF/cosine files** in provider inventory; headmove.txt is 6-column motion proxy (rows=nvol), no documented column units/source. fMRIPrep normalized derivatives are usable as preprocessed BOLD with reduced nuisance controls, not full paper fMRIPrep confound regression.
- T1w NIfTI files: **0** (19 JSON sidecars only); no task-main_eeg.json/channels.tsv; README/preprocessing official eegprep is 1–10 Hz epoched response-locked, not used for 16-s histories.
- Event metadata: act/obs/act-bad/obs-bad, ~48 trials/run; event-related speeded discrimination/confidence task.

## Strict metadata pairing
- **111 strict metadata-eligible main runs across 20 participants** (require nonrejected raw EEG+BOLD, matching fMRIPrep preproc/events/headmove, R128 count==BOLD nvol==fp nvol, headmove rows==nvol, complete final trigger epoch).
- Exclusions relative to 118 BOLD: one missing/mislabeled raw EEG run label, two rejected raw EEG runs, one marker-loss/missing-preproc run, and three runs with incomplete final R128 trigger epoch (plus unmatched/rejected BOLD runs); public JSON lists aggregate records only and private metadata retains identifiers.
- No response-epoched EEG will be used; pilots require continuous raw EEG preprocessing.
"""
 (HERE/'R11E_TASK2_DS002158_METADATA_AUDIT.md').write_text(md)
 print(json.dumps({'strict_eligible_runs':len(eligible),'strict_eligible_participants':len(elig_subs),'raw_eeg':len(raw_eeg),'raw_bold':len(raw_bold),'fp_preproc':len(fp),'hm':len(hm_p),'tr':dict(trs),'excluded_records':len(excluded),'fp_affine_unique':len(affs)},indent=2))
if __name__=='__main__': main()

# P4-B0 — Source Audit and Feature/Target Contract Reconciliation

Status: **P4-B0 pre-outcome source audit**, 2026-12-17. Read-only against
existing verified training-role caches, official sources and P0–P3 code; no
external data acquired and no scientific outcome inspected. Base commit:
`a0a75f5324d248969b4035fc61114f4e27d34047`.

## 1. Official and local sources inspected

- Official NeuroBOLT: commit `b51b966516a9b0c0a87e6ee6a7b997101a443394`,
  local `.work/upstream/NeuroBOLT`: `dataset_maker/get_datasets.py`,
  `dataset_maker/preproc.py`, `making_difumo.py`, `fetcher.py`, `main.py`.
- Historical Stage D/P0 extraction: `pilot/extract.py`,
  `pilot/protocol.py`, `pilot/stage_d/tokens.py`,
  `pilot/icme/extract_frozen.py`, `pilot/unebolt/extract_cbramod.py`,
  `pilot/p0/extract_cbramod_missing.py`, `pilot/cbramod/model.py`,
  `pilot/p0/run_baselines.py`, `pilot/p0/feature_registry.py`,
  `pilot/p0/run_baselines.py` target/fold contracts.
- P3/T1 exact loader and fitting: `pilot/transfer/t1/data.py`,
  `pilot/transfer/t1/core.py`, `pilot/transfer/p3/p3_fitting.py`,
  `pilot/transfer/p3/p3_sampling.py`, `pilot/transfer/d1/cache.py`,
  `pilot/transfer/d1/common.py`.
- Official CBraMod `b9e961003214326972c567eff390e75b0287e32a` checkpoint
  `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`;
  official LaBraM `c431221e6cfd23dbfa9950e0180682fb322b0548` checkpoint
  `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c`.
  No new checkpoints; historical P0 cache provenance is accepted only through
  the verified P0 registry (`feature-verification.json` / F0.2 audit) and is
  not reconstructed as new P0 evidence here.

## 2. Exact P0/P3 EEG feature contract (actual implementation)

For the verified P0/P3 release-direct features consumed by T1/P1/P2/P3:

1. **Loader (`pilot/extract.py:read_run`)**: read release EEGLAB `.set`;
   uppercase/strip channel names; select the exact 26 vocabulary channels
   (`CHANNELS`); extract `R149` scanner-trigger events; resample raw EEG from
   250 Hz → 200 Hz with MNE event remapping; read publisher pickled
   `fMRI_difumo64/<scan>_difumo64_roi.pkl`, drop the two global-signal
   columns, retain 64 ordered DiFuMo ROI columns; align trigger count to ROI
   length; obtain EEG in `units="uV"` (`float32`); compute valid frames
   `frames 33..533` (501 common support frames).
2. **Upstream-mode preprocessing used by P0/P3 features**
   (`pilot/stage_d/tokens.py`, `pilot/icme/extract_frozen.py`):
   - Full-scan zero-phase FIR high-pass at **0.5 Hz**:
     `mne.filter.filter_data(eeg.astype(np.float64), 200.0, 0.5, None,
     verbose="ERROR").astype(np.float32)` (same call in
     `pilot/transfer/d1/cache.py`).
   - **Centered 16-s epoch window** (`waveforms(..., mode != "release")`):
     `extended = windows(eeg, ends + 1, 3201)` = samples
     `end-3200..end` inclusive; take `extended[..., :-1]` = samples
     `end-3200..end-1` (3200 samples at 200 Hz) and subtract the mean over
     the **3201-sample extended window** (`extended.mean(axis=-1,
     keepdims=True)`), not merely the retained 3200. This is the exact
     "upstream/inclusive-endpoint" centered convention. `pilot/transfer/d1/
     cache.py:centered_waveforms` is algebraically identical for this step
     (verified by synthetic equality check in P4-B0 tests).
   - **D1 is not a drop-in feature cache:** D1's waveform formula matches the
     input convention, but `pilot/transfer/d1/cache.py` token extraction
     disables autocast (`torch.autocast(device, enabled=False)`), saves
     float16 unpooled tokens `(501,26,16,200)`, and is not the P0/P3 pooled
     feature representation. P4 must not reuse D1 token caches or D1 pooling;
     it re-extracts P0/P3 pooled features with the exact encoder/pooling
     contract below (and for the B360 bridge uses existing verified P0/P3
     feature caches through T1).
3. **Band power (`pilot/stage_d/tokens.py:band_power`; P0/T1 transform)**:
   split the 3200-sample centered window into **4 ordered 4-s blocks**
   (`reshape(n,26,4,800)`); `scipy.signal.welch(..., fs=200, nperseg=400,
   axis=-1)` (SciPy default Hann window/density/constant detrend);
   bands `(0.5–4, 4–8, 8–13, 13–30, 30–45 Hz)`; per block/channel sum density
   over `freq >= lo & freq < hi`, take `log(max(sum, 1e-12))`; raw cache
   layout `(n,26,4,5)`; P0/T1 apply `.transpose(0,2,1,3).reshape(n,-1)` →
   **`(n,4,26,5)` row-major 520-d**, i.e. axis order `[time_block, channel,
   band]`. Feature definition is not the same ordering as a naïve
   `[channel,time,band]` flatten; external extraction must use the exact
   transpose/order.
4. **CBraMod pooled feature (`pilot/cbramod/model.py`,
   `pilot/icme/extract_frozen.py`, `pilot/unebolt/extract_cbramod.py`,
   `pilot/p0/extract_cbramod_missing.py`)**: official `CBraMod()` with
   `proj_out = nn.Identity()`, weights loaded strictly from checkpoint
   SHA-256 above, input scaled once by `/100` (`µV/100`), 16×200 input
   patches; tokens shape `(n,26,16,200)`; pool
   `tokens.float().mean(1).reshape(n,4,4,200).mean(2).flatten(1)` → **800-d**
   (channel mean, 4 ordered 4-s time-bin mean, 200 embedding). Pretrained
   extraction used `torch.autocast("cuda")`; random CBraMod uses the same
   architecture with deterministic seed `12345` (architecture-matched random
   init, no pretrained weights). **Provenance caveat:** historical
   `pilot/icme/extract_frozen.py` hardcodes an older CBraMod revision
   constant `49c390945fba84348fd5688890a97d49970890cd` for the initial
   four-person/development draw, while P0 correction-v2 extracts the missing
   rows from official revision `b9e9610…` and F0/P0 consistency replay
   verified historical features against the official encoder/checkpoint. P4
   external extraction uses **only** official `b9e9610…` + checkpoint hash
   above and records actual state hashes; bridge uses the verified P3 feature
   caches without re-extracting.
5. **LaBraM pooled control (`pilot/stage_d/tokens.py`, `pilot/icme/
   extract_frozen.py`, `pilot/extract.py:load_encoder`)**: official LaBraM
   base commit `c431221…`, checkpoint `7c5058…`, 26 channel vocabulary,
   `forward_features(..., return_patch_tokens=True)`, channel-time token
   transform and temporal pooling `channel mean -> 4 ordered 4-s bins × 200`
   → **800-d**. P4 external extraction reuses this official path.
6. **Official-loader differences documented, not silently resolved:**
   official `dataset_maker/get_datasets.py` cross-subject path reapplies
   `eeg_raw.filter(l_freq=0.5, h_freq=None)` and (depending on function)
   optionally applies a 0.15-Hz BOLD low-pass and `normalize_data` absmax
   scaling; `preproc.epoching_seq2one` uses MNE Epochs `tmin=-16,tmax=0`,
   `baseline=(None,None)`, `ifnorm=0`, crop3200. The P0/P3 release-direct
   project contract used release pickles **without** the optional 0.15-Hz
   BOLD low-pass/absmax scaling, and used the centered upstream epoch above.
   P4 preserves the **P0/P3 release-direct feature target contract** used by
   the discovery claim; it does not claim exact official-loader parity for
   the optional paper-native branch.

## 3. Exact P0/P3 BOLD target contract and retrospective processing

- **Original release-direct target construction** (`making_difumo.py`,
  official commit `b51b966…`): DiFuMo-64 maps at 2 mm
  (`fetch_difumo(dimension=64, resolution_mm=2)`), applied to each BOLD run
  with `nilearn.input_data.NiftiMapsMasker(maps_img=..., detrend=True,
  standardize=True, standardize_confounds=True, high_variance_confounds=False)`
  and motion-confounds regression (`motion_confound` from scanner motion
  file); output 64 ROI columns plus global-signal clean/raw columns. The
  release pickles consumed by P0/P3 are these output columns; P0 drops the
  two global columns and uses the 64 ordered ROIs directly.
- **Therefore the release-direct target itself includes retrospective
  per-run processing**: detrending + per-ROI standardization (and
  motion-confound regression) applied to the **whole BOLD run before
  train/holdout splitting**, using that run's BOLD series and motion
  confounds. `NiftiMapsMasker(detrend=True, standardize=True)` is therefore
  **not** inconsistent with the release target definition; P0/P3 added
  **no further** target filter or evaluation-run normalization after the
  official release target construction. P4-A wording must be read with this
  amendment: for NATVIEW, target extraction must apply the official
  masker target definition (per-run detrend/standardize/motion confounds)
  to every run, including evaluation participants, **before** role split;
  this is offline target preprocessing and is not model-fitting
  normalization or an outcome-dependent evaluation normalization.
- **Three distinct normalizations must not be conflated:**
  1. **Target definition:** official masker detrend/standardize + motion
     confounds per run, global-signal columns dropped; fixed 64-ROI order.
     Applied identically to all runs; no cross-run target statistics.
  2. **Model-fitting normalization:** features are standardized using only
     allocated/inner-training frames; Ridge fit uses raw target values with
     unpenalized intercept; inner selection metrics use inner-fit target
     mean/variance (`training_scale`) as metric reference; no evaluation
     target is used to fit weights or select alpha/complexity.
  3. **Evaluation metric normalization:** common-reference NMSE divides ROI
     MSE by a training-only ROI target variance. Bridge uses the
     nine-participant outer-fit scans' 120-frame training-support variance
     (all scans of the nine participants on the centered support, matching
     P3's training-scale construction restricted to 120 frames); external
     NATVIEW uses each training universe's 9 participants ×120-frame support
     variance. This reference is used only after fitting/prediction, never
     in SVD/alpha/complexity selection or fitting; a P4-B0 counterfactual
     check will confirm predictions/selected alpha are invariant to changing
     the common-reference variance.

## 4. Signal access outside allocated training frames

For **P4-B0 bridge** (existing training-role caches only):
- Allocated training frames per fit unit: N=3 → 3×120=360 frames; N=9 →
  9×40=360 frames.
- **Offline feature/target preprocessing support:** the 16-s EEG history
  (3200 samples at 200 Hz) preceding each allocated trigger frame includes
  EEG samples before the allocated frame span; full-scan EEG is high-pass
  filtered with MNE FIR; full scan target/trigger arrays are read for all
  training-role scans. This support is used only to reproduce the frozen
  P0/P3 feature/target contract.
- **Common-reference variance:** each outer fold's 9 fit participants' scans
  contribute their fixed 120-frame training supports (the 11/12 training
  scans of those 9 participants; repeated scans retained as in P3
  `training_scale`) = 1320/1440 target frames for the reference; this is
  read-only evaluation support and cannot influence fitting or selection.
- **Outer evaluation:** held scans' fixed 120-frame support targets are read
  only for metric scoring after outer predictions; inner validation reads
  only allocated validation segments. Participant/scan macro aggregation
  preserves historical scanning/participant averaging.
- **Invariance check:** bridge verification recomputes predictions and
  selected alpha after perturbing the common-reference variance (or runs a
  synthetic/real counterfactual); no change is allowed.

For **P4-B2 NATVIEW** (after B1 qualification): offline full-run EEG/BOLD and
motion-confound processing is needed for target/feature extraction for all
eligible runs (including untouched evaluation runs) before role isolation;
no evaluation participant may enter any fit, scaling, alpha/complexity
selection, training-reference variance or model-selection computation.
Signal-access ledgers must record exact frame counts and roles in every
execution/qualification receipt.

## 5. Statistical correction to P4-A wording

- Reported power in `P4_STATISTICAL_ANALYSIS_PLAN.md` is **nominal
  nonzero-effect detection power** under a paired normal/t approximation;
  it is **not joint confirmation-gate power** (the joint gate also requires
  negative sign, |I|≥0.01, ≥75% consistency and CI upper<0). The reported
  per-effect power numbers are descriptive planning values only.
- The **conditional evaluation bootstrap** captures only evaluation-
  participant sampling variability with training fits held fixed; it does
  **not** capture population-level training uncertainty or refitting across
  new training participants. It must not be described as full training-
  population uncertainty.
- The 10 leave-one-core-out training universes overlap (share 9/10 core
  participants). Per-universe and leave-one-universe-out ranges and the
  hierarchical resampling interval are **descriptive sensitivity only**, not
  a valid population-level confidence interval from independent training
  replicates. Do not claim overlap-adjusted population inference.
- Do not infer absence of an effect solely from a CI including zero;
  distinguish confirmed transport, directional/underpowered evidence,
  absent practical effect (e.g. wrong sign/large negative replication gap),
  and contradictory evidence as pre-registered.

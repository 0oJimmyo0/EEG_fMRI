# ICME-R9B External Technical Protocol — Version 1.0 (FROZEN)

**Status:** `FROZEN_BEFORE_PARTICIPANT_SIGNAL_PAYLOAD_ACCESS` (2026-12-22).
**Dataset pin:** OpenNeuro `ds007216` v1.2.0, commit `b39a218f49dc980913abcb28a841987014b07832`, DOI `10.18112/openneuro.ds007216.v1.2.0`, CC0. No newer authoritative release exists at freeze time (GitHub tags 1.0.0, 1.1.0, 1.2.0; `main` = 1.2.0).
**Machine-readable freeze:** `R9B_EXTERNAL_PROTOCOL_FROZEN.json`; hashes in `R9B_PROTOCOL_FREEZE_MANIFEST.json`. This freezes rules before any participant raw EEG, derivative `.fdt`, BOLD/T1w/fmap NIfTI image payload is acquired. Task 1 metadata/header/event-structure inspection is recorded separately in `DS007216_SOURCE_AUDIT.md`.

## 1. Objective and scientific framing

Obtain **one** scientifically defensible, independent, publicly downloadable external EEG-fMRI dataset for a two-dataset ICME 2027 paper. `ds007216` is authorized as a **prospectively defined cross-condition external extension using experience-sampling (ES) recordings**. It is a fragmented/quasi-rest condition with intermittent thought probes, not uninterrupted resting-state acquisition; no probe-free resting block exists, GradCPT is excluded, and this protocol does not relabel ES as resting-state replication. Original NeuroBOLT protocols and all prior frozen decisions are preserved. No author contact, no institutional/licence application, no prediction/fitting/feature extraction/checkpoint/GPU work in R9B.

## 2. Data acquisition, roles and source integrity

- ExperienceSampling runs only; GradCPT excluded. One deterministic ES run per participant selected from release metadata **before outcomes** (`DS007216_SOURCE_AUDIT.json`): require raw+BOLD+CWreg derivative+T1w/fmap for same session; raw Tr markers ≥ BOLD volumes with difference in `{0,1,2}`; raw item-marker vs `func/*_events(.corrected).tsv` 78/78 agreement (max deviation ≤0.15 s); exclude special zero-raw-Tr derivative-event sessions and unexplained terminal discrepancies. Rank by report-present, session-001 (same-session T1w), lowest ES run. Fallback runs from the predeclared private `fallback_order` only if the selected run fails technical QC; no outcome-based choice.
- Technical pilots: `ds007216_pilot_A` and `ds007216_pilot_B` are the first two deterministic selected participants meeting report-present complete-session criteria; pilots are permanently outside untouched evaluation. Public aliases only; actual labels/private manifests remain outside Git.
- Cohort: selective acquisition of minimum required files (raw EEG for verification, CWreg derivative, BOLD, T1w, fieldmaps, metadata) for selected participants; selective payload estimate 17.43 GB (<20 GB cap). Preflight sizes/storage before expansion; stop when sufficient evidence shows qualification impossible or caps threatened.
- Source integrity: verify HTTP/S3 object size, ETag/MD5, SHA-256, decoded EEGLAB `.set/.fdt` and BrainVision size/content pairing; check cross-participant duplicates via checksums and decoded-signal signatures.

## 3. EEG, channels, units, reference, sampling and timing

- Preserve exact standard 19 channels in order `Fp1,Fp2,F7,F3,Fz,F4,F8,T7,C3,Cz,C4,T8,P7,P3,Pz,P4,P8,O1,O2`, mapped from the identical 36-channel raw layout via zero-based indices `[0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]`; no renaming/interpolation.
- Primary EEG: released `Bergen_CWreg` EEGLAB derivative (`read_raw_eeglab` in MNE-Python 1.13.2, official reader; https://mne.tools/1.13/generated/mne.io.read_raw_eeglab.html), 250 Hz, 36 channels, 31 EEG+ECG+4 CWL, `.set` header `ref='common'`, `get_data(..., units='uV')`, converted once to µV. Raw EEG at 5000 Hz is acquired for timing/derivative/integrity verification (not for rebuilding artifact removal). Derivative units/reference are verified empirically against raw; header and empirical checks must pass (protocol JSON §channel_and_eeg_contract).
- Deterministic 250→200 Hz resampling via MNE-Python 1.13.2 `Raw.resample(200.0, events=events, npad='auto', window='auto', pad='auto', method='fft', n_jobs=1)` (same official method as frozen P6-B1 250→200 resampling); trigger times preserved and verified ≤2.5 ms mapping residual.
- Trigger contract: use first `n_volumes` raw `.vmrk` `Tr` markers (trailing extra markers discarded; runs with fewer triggers than volumes excluded). First nvol markers unique, strictly increasing, within recording, spacing 10000±1 samples at 5000 Hz, TR 2.0 s; trigger k ↔ BOLD volume k; first trigger ↔ first volume. Verify derivative `.set` event latencies match raw markers via `latency=1+raw_zero_based/20` within 0.5 sample (2 ms) for triggers, item and fixation markers. No timing offset is selected using prediction outcomes.
- 16-s pre-trigger histories `[t_k−3200, t_k)` at 200 Hz (3200 samples); target frame `[t_k, t_k+400)` (TR 400 samples); 16-s valid history and target interval must remain within the same run; no concatenation across runs/gaps.

## 4. Experience-sampling periods and nuisance control

Authoritative task events: `func/*_events.tsv` (use `events_corrected.tsv` where present; `events_og.tsv` is provenance only). All ES runs have 78 rows = 6 trials × 13 items with `onset,duration,offset,trial,item,RT,response`.

- **Probe** = union of item intervals `[onset_i, offset_i)`.
- **Response** = for numeric response with `0≤RT≤duration`, interval `[onset_i+RT_i, offset_i)`; response timestamp `onset_i+RT_i`.
- **Transition** = `[probe_block_end, min(probe_block_end+1.5 s, next_probe_start, run_end))`; 1.5 s is the release-median fixation-return marker gap (1.5026 s across 630 metadata intervals).
- **Fixation** = remaining valid run intervals outside probe/response/transition.

Every frame and its 16-s history is labeled with probe/response/transition overlap flags and `fixation_only`.

**Primary ES condition:** full ES run valid support; histories may span task/fixation periods; task effects are controlled on target side by a frozen run-wise nuisance model fitted without EEG features or outcomes:
1. probe-block boxcars convolved with SPM double-gamma HRF (TR 2.0 s, 32 s kernel) + temporal derivative + dispersion derivative;
2. response-event series at `onset+RT` convolved with canonical HRF + temporal derivative;
3. transition-period boxcars convolved with canonical HRF;
4. R8 motion 6 rigid parameters + first derivatives + squared terms + squared derivatives (24 columns);
5. intercept + linear + quadratic run trend.

Temporal persistence is represented by the 32-s HRF and derivative/lag basis; no data-dependent AR coefficient tuning. OLS residualize all 64 DiFuMo ROI targets on this frozen per-run matrix; store raw and residualized targets privately; rank/conditioning audited. Probe-related sensitivity **S1** restricts valid frames/histories to `fixation_only` (zero probe/response/transition overlap) under the same artifact/support rules; report separately and never relabel as primary.

## 5. Artifact QC, support, budgets and allocation

- Channel QC on 1–15 Hz 200 Hz required19 derivative EEG: finite, non-flatline (`std>1e-9`), RMS ≤ median+6×IQR; any required-19 bad/flatline/nonfinite channel fails the run; no interpolation.
- Contamination: frame RMS = mean across `[t_k,t_k+400)` of channel-wise sample RMS; threshold median+6×IQR; direct outlier frames plus SPM-HRF (32 s) propagated positive frames are contaminated. Frame k is valid only if sync passes, channel QC passes, full 16-s history and frame interval are inside the resampled run, target frame is not contaminated, and neither 16-s history nor target frame overlaps any contaminated frame interval. Contiguous valid support = longest consecutive valid frames.
- Preserve **B360 primary**: N3/N6/N9 = 120/60/40 frames/participant (total 360 each); **B720 secondary**: 240/120/80 (total 720 each). B1440 not required and not used.
- Within each budget, N3/N6/N9 share a **common eligible participant pool**: longest contiguous valid run ≥120 (B360) or ≥240 (B720). Analysis support = centered 120-frame (B360) or 240-frame (B720) sub-block of longest valid run (ties earliest start); centered start `floor((longest−S)/2)`. N6/N9 segments nested inside support via deterministic hash quantile `q=uint64(sha256('r9b-start|20261222|universe|draw|participant')[:8])/2^64`, start `floor(q*(S−L+1))`; 12 prespecified pair-balanced draws using the AG(2,3) BIBD (N3=3-subset blocks; N6=complement 6-subset; N9=all 9) on each 9-participant training universe.
- Participant-disjoint roles: after eligibility/QC freeze, sort eligible private participant IDs by SHA-256 hash key `r9b-role|20261222`; first 10 = training core, remaining = untouched evaluation (≥10 required). Roles disjoint; evaluation sealed and never used for normalization, alpha selection, mapping or fitting. Require **≥20 eligible participants including ≥10 untouched evaluation** for the primary budget; if fewer, stop/request review. 10 leave-one-core-out training universes. No arm-specific task/run/session selection; same selected run per participant for all arms; task-period composition and S1 sensitivity reported for every allocation.

## 6. BOLD preprocessing, DiFuMo-64 targets and independent verification

- R8-style motion correction: SimpleITK 2.5.7 rigid volume→volume0 (seed 20261222, 20% random sampling, shrink (2,1), smoothing (1,0), lr 1.0, min_step 1e-4, iters 100, correlation metric); QC max rotation <10°, max translation <10 mm, ≥95% volumes not degraded by >0.02 in reference correlation; record 6 motion parameters.
- Direct mean motion-corrected EPI → R8 private fixed MNI152 2mm template using SimpleITK 2.5.7 rigid+affine+early-stopped B-spline (seed 20261221, 20% sampling, rigid/affine shrink(4,2,1) smooth(2,1,0), lr2/1 iters200 MI momentsTrue rigid, B-spline domain60mm shrink(2,1) smooth(1,0) max_iters5, threads1). QC: NMI final > pre-identity and ≥ affine−1e-4; brain-mask Dice ≥0.35; affine det ∈[0.25,4], rotation<45°, translation<100 mm; B-spline max displacement ≤20 mm; Jacobian min >0.1; atlas coverage median ≥0.50 and every map ≥1 valid voxel. No SDC or slice-timing interpolation applied in R9B (fieldmaps available; disclosed limitation).
- DiFuMo-64 extraction: pinned existing 2mm maps, exact union-mask bbox crop, fast displacement-field coordinate resample + scipy trilinear; official nilearn 0.12.0 `NiftiMapsMasker(allow_overlap=True, standardize=False, standardize_confounds=True, detrend=False, high_variance_confounds=False, resampling_target='data')`; targets `n_vol×64` finite, 0 zero-variance ROIs; independent direct `pinv(Mmask) @ Y_mask` LS recompute relative Frobenius ≤1e-4 and max abs ≤1e-3 max|saved|; coordinate equivalence <1e-3; composite transform input-order verified. Save targets, mask-voxel matrices and metadata privately; no full aligned 4D crops retained unnecessarily.
- Official references: MNE-Python 1.13.2 (https://mne.tools/1.13/), SimpleITK 2.5.7 (existing task-local R8 install), nilearn 0.12.0 `NiftiMapsMasker` (https://nilearn.github.io/stable/modules/generated/nilearn.maskers.NiftiMapsMasker.html), frozen R8/R9 registration/ROI code (read-only).

## 7. Gate sequence, attritions and limits

1. **Task 1 source feasibility** (complete): pin/access/licence/inventory/exposure/overlap, ES semantics, timing/marker anomalies resolved at run level, structural compatibility, selective payload estimate.
2. **Task 2 freeze** (this file + JSON + manifest): before any participant signal/imaging payload.
3. **Task 3 technical pilots** (`ds007216_pilot_A/B`): acquire two selected ES runs + anatomy/events/derivative/raw; independently verify checksums/pairing, channel mapping/units/reference/sampling, trigger-to-volume and raw-to-derivative correspondence, residual gradient/cardiac/motion contamination, neural preservation/limitations, R8/R9 motion/registration/ROI including independent LS, probe annotations and valid B360/B720 support. Both pilots must pass all mandatory checks including B360 N3 ≥120 contiguous valid frames; B720 support reported. Pilots permanently outside evaluation.
4. **Task 4 conditional cohort:** proceed automatically only if pilot pipeline independently verified, scientific validity remains defensible as explicit fragmented/quasi-rest ES extension, ≥20 participants plausible, and resources fit. Acquire minimum selected files for remaining participants, run same frozen QC/registration/ROI/nuisance/support, apply predeclared fallback only on technical failure, check duplicates/attrition, stop early if qualification impossible or caps threatened. Produce private analysis-ready caches (200 Hz 19-ch EEG, raw/residualized DiFuMo-64 targets, motion/nuisance matrices, support masks, frozen eligibility manifests) and sealed participant-disjoint evaluation partition. Public report only aggregates with no participant IDs/private hashes/paths.
5. **Task 5 bounded fallback:** only if ds007216 fails; in order Gallego-Rudolf Mendeley DOI 10.17632/crhybxpdy6.2 then OpenNeuro ds002725 ClassicalMusic; reuse P7-A0; minimal metadata/header inspection and at most one pilot per candidate after freezing inspection protocol; no author contact, no full fallback cohort, resource caps shared.

**Resource caps:** additional payload ≤20 GB; incremental private storage ≤60 GB; CPU ≤150 core-hours; RAM ≤48 GB; max 8 concurrent CPU workers; GPU 0; task-local dependencies only/no shared env changes. **Failed attempts** preserved and counted. **STOP after ICME-R9B**; no R10 execution, model fitting, feature extraction, prediction, outcome inspection or manuscript drafting.

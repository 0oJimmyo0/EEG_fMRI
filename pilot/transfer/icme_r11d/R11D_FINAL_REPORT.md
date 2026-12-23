# ICME-R11D Final Report — XP2 (ds002338) MIpre Restricted-Brain Feasibility

**Final decision:** `XP2_NOT_QUALIFIED_UNDER_FROZEN_R11D_PROTOCOL; STOP_AT_PILOTS; DS002158_METADATA_ONLY_REASSESSMENT_NOT_QUALIFIED`.  
**Stage boundary:** explicit **STOP after ICME-R11D**; no R12 experiments, no further dataset searches, no ds002158 or other fallback signal payload without separate explicit authorization. R11B/R11C records and decisions preserved unchanged.

## 1. Task 1 — authoritative public-metadata audit (complete, verified 36/36)
- OpenNeuro `ds002338` (XP2) latest tag **2.0.2**, snapshot commit `35382db9635961c3d448d0e9feb8cc52bace3eb0`, embedded DOI `10.18112/openneuro.ds002338.v2.0.1`, **CC0**; 17 participant directories with data; official paper (Lioi et al., *Scientific Data* 2020, DOI `10.1038/s41597-020-0498-3`) reports 17 XP2 subjects (~26 GB); README retains stale 16-subject wording; CHANGES v2.0.0 added one participant (+derivatives).
- MIpre availability: raw MIpre + BOLD + T1w present for all 17; author `eeg_pp` derivative present 16/17 (1 missing); complete 320-s/8-block derivatives **14**; truncated 280-s/7-block **2** (missing first S99 in raw). Full pool has exact standard-19 labels/indices, ECG index 31, 64 channels, 200 Hz float32, 64,000 samples, 320 R128 markers spacing 200 samples, exact raw→derivative key-marker mapping within ≤5 ms grid, and exact 8+8 block schedule. BOLD all `[106,106,16,332]`, voxel `(1.9811,1.9811,4.0) mm`, TR 1.0 s, SliceTiming present; root events exact 16 alternating 20-s blocks starting at 2 s. Four subjects have task/run-count mismatches (none in the full MIpre pool).

## 2. Task 2 — frozen protocol/config and pre-pilot synthetic qualification
- Froze `R11D_FROZEN_CONFIG.json`, `R11D_TECHNICAL_PROTOCOL_V1.md`, script hashes and manifest **before any XP2 signal payload**. Private deterministic roles: 14 full-derivative candidates → 2 pilots + 12 evaluation candidates; pilots training-only/never evaluation; future per-fold 10-person training cores excluding held-out participant.
- Pre-pilot synthetic qualification **PASS 2/2** deterministic seeds (marker mapping, derivative gradient/low-pass metric discrimination, support/HRF logic, raw-rail AAS/QRS/BCG/neural retention). Source-driven official APIs rechecked (MNE 1.13.2, nilearn, SimpleITK 2.5.7).

## 3. Task 3 — deterministic MIpre technical pilots
Selective payload for the two pilots only: **691,869,000 B** (10 files/participant + root task metadata; size/MD5-ETag/SHA256 verified). No non-pilot payload acquired.

- **Pilot A (`ds002338_pilot_A`) — EEG PASS; spatial FAIL.**
  - EEG stage **`PASS_EEG_STAGE`**: all gates pass; derivative gradient residual **0.08253 ≤0.10**; raw verification rail all pass (raw-rail gradient 0.01201, QRS pass, raw-rail BCG ratio 0.25057 ≤0.30, INPS 14.029 ≥4.0, channels/neural pass); author-vs-raw-pre BCG ratio **0.05668 ≤0.30**, INPS **6.808 ≥4.0**; author QC 0 bad channels; support longest **146 frames / 146 s**, B360 N3 pass.
  - Spatial stage **`FAIL_SPATIAL_GATES`**: motion pass (max rotation 0.77°, translation 0.61 mm), T1→MNI registration pass (NMI 0.2878, Dice 0.793, coverage median 0.773), coordinate equivalence 0.0, restricted motor coverage **7/8 candidates ≥0.95**, independent LS replay verified (relative Frobenius 2.12e-6), nuisance rank 59/residual finite/closure 0. **EPI→T1 identity-initialized rigid QC failed:** NMI 0.1142→0.0777 (not improved), rotation 10.44° (≥10°), translation 24.12 mm (≥20 mm). Frozen partial-FOV spatial pipeline therefore also not qualified.

- **Pilot B (`ds002338_pilot_B`) — EEG FAIL; spatial not run.**
  - EEG stage **`FAIL_EEG_GATES`**: source/header, timing, low-pass, pulse markers, derivative gradient **0.04546 ≤0.10**, author channel/neural QC (0 bad), and support **304 frames** passed. Mandatory BCG/raw-rail gates failed:
    - author-vs-raw-pre BCG ratio **0.42244 >0.30**; INPS **2.065 <4.0**;
    - raw-rail own BCG ratio **0.36510 >0.30**; INPS **3.235 <4.0**;
    - raw-rail post-BCG channel QC failed with **2 bad channels (Fp1, Fp2)**. Raw-rail gradient and QRS gates passed.
  - **Independent failure reproduction** from source-verified raw/derivative files using a fresh implementation (`r11d_reproduce_pilot_failure.py`): Pilot A `PASS_CONTROL`; Pilot B **`CONFIRMED_PARTICIPANT_LEVEL_FAILURE`** with raw own ratio 0.3638, INPS 3.244, cross ratio 0.4247, cross INPS 2.070, bad raw channels Fp1/Fp2; ECG cross-correlation alignment residual 0 samples for both. No implementation defect explains the failure.

- **Both-pilot rule violated:** Pilot B's confirmed participant-level failure alone stops progression; Pilot A's spatial registration QC failure is an additional pipeline-feasibility blocker. Task 4 cohort acquisition was **not triggered**; no non-pilot payload acquired. Task 3 independent verification receipt **PASS 27/27**.

## 4. Task 4 fallback — ds002158 main-task metadata-only reassessment
No signal payload acquired; only public metadata/inventory/header sidecars (28,147,796 B metadata; 0 signal-extension files private).
- OpenNeuro `ds002158` latest tag **1.0.2**, commit `56cd59a3022ed6a402e851867d9150da26e8c028`, DOI `10.18112/openneuro.ds002158.v1.0.2`, CC0; **20** participants; total release **1,340 files / 459,937,925,722 B** (inventory only).
- Raw main EEG **119** runs (64 ch, 5000 Hz, INT16, standard-19 exact indices, ECG index 31, all VHDR references blank; no `task-main_eeg.json`/`channels.tsv`); raw main BOLD **118** runs (TR **1.28 s**, SliceTiming 64 entries/16 phases+multiband4, 2 mm slices); raw main events **119** runs (event-related active/observed speeded discrimination/confidence, ~48 variable trials/run: `act` 2459, `obs` 2444, `obs-bad` 401, `act-bad` 398 raw-event rows; no block MIpre design); rest BOLD 20 runs with **zero rest EEG**.
- Run pairing: **117** exact run-label pairs; **2** mismatches (one raw EEG `run-00` with no BOLD counterpart; one raw EEG `run-006` with no BOLD `run-006`). **T1w NIfTI images absent** (19 T1w JSON sidecars, 0 images; README-inventory conflict). Official `eegprep` derivatives are only 20 per-subject `.fdt`+`.set` pairs from 1–10 Hz filtered, response-locked `[-0.2,0.6] s` epoched, common-average/ICA-processed data — not continuous trigger-resolved corrected EEG for 16-s histories. Raw main EEG+BOLD would require new preprocessing/artifact/BCG/trigger QC and signal payload.
- **Fallback decision:** `DS002158_METADATA_ONLY_REASSESSMENT_NOT_QUALIFIED_NO_SIGNAL_PAYLOAD_AUTHORIZED`; no promotion without separate explicit authorization and resolution of these blockers.

## 5. Repairs, resources and verification
- Repairs preserved: 001 VHDR `[Channel Infos]` section parser (descendant `[Coordinates]` lines had inflated derivative labels; fixed; Task 1 re-audited/re-verified 36/36; Pilot A EEG re-run); 002 B-spline Jacobian key typo in spatial QC (`bspline_jacobian_det_min`; threshold/method unchanged; Pilot A spatial re-run). Originals under `attempts/`; `R11D_REPAIR_RECORD.md`; freeze manifest updated with hashes. No thresholds or methodology relaxed.
- Resources: XP2 signal payload **691,869,000 B** (<20 GB); R11D incremental private storage **767,695,438 B** (<45 GB; R11B prior root untouched); metadata-only downloads ~28.6 MB; CPU ~0.1 core-hours (<100); ≤8 network workers during metadata fetch / 1 CPU worker for signal stages; RAM <6 GB (<48); GPU 0.
- Public-safe artifacts only; no participant identifiers, raw signals, private paths or credentials committed; private payload/caches remain under private R11D root.
- **Explicit STOP after ICME-R11D.**

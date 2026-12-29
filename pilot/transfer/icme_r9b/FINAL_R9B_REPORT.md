# ICME-R9B Final Report — Public External Dataset Qualification and Conditional Cohort Preparation

**Stage:** ICME-R9B (follows verified ICME-R9 HEAD `48a102613f086f98454b09527da31feb70041171`)
**Classification:** **`READY_FOR_EXTERNAL_EXPERIMENTS`**
**Independent verification:** `PASS` (51/51 checks, 0 failures) — `ICME_R9B_INDEPENDENT_VERIFICATION_RECEIPT.json`
**Scientific framing:** ds007216 v1.2.0 is a prospectively defined **cross-condition external extension using fragmented/quasi-rest ExperienceSampling recordings**; it is **not** uninterrupted resting-state replication. GradCPT is excluded, no author contact was made, and no scientific model fitting/feature extraction/prediction/outcome/checkpoint/R10/manuscript work was performed.

## 1. Dataset qualification and evidence

- **Pin/access/licence:** OpenNeuro ds007216 **v1.2.0**, commit `b39a218f49dc980913abcb28a841987014b07832`, DOI `10.18112/openneuro.ds007216.v1.2.0`, **CC0**, immediate public S3/GitHub access. No newer release exists (tags 1.0.0/1.1.0/1.2.0; main=1.2.0).
- **Identity/exposure/overlap:** 24 participants/47 sessions; `NO_DOCUMENTED_ACM_MM_EXPOSURE` (absence not proof); foundation-model overlap: F1 CBraMod/F2 LaBraM/M2 Brain-OF no documented overlap, M1 UBM unknown insufficient disclosure; preserved from P7-A0.
- **Source resolution:** release 3,300 clean objects / 123,449,536,092 B (199 AppleDouble excluded); raw EEG 186 runs (140 ES +46 GradCPT), BOLD 187; every session has BOLD 96×96×81 2 mm TR2.0 s with 81 slice timings and dual-echo fieldmaps; T1w 0.8 mm available for all 24 participants at ses-001; all 186 raw channels.tsv identical 36-channel layout with exact standard-19 names/µV units.
- **P7-A0 anomalies resolved at run level:** undocumented −2 ES marker run excluded; BOLD-only GradCPT absent raw excluded; zero-raw-Tr special session excluded (participant retains normal session); missing-report sessions allowed only for selected run with independent raw/derivative verification; 3 task-marker/func-timing mismatch runs excluded; documented +1/+2/−1/aligned terminal marker patterns verified; deterministic selection unique one ses-001 ES run for 24/24 participants (23 report present, 1 report omission).

## 2. Synchronization and derivative verification

- **Trigger-to-volume:** first n_vol raw `.vmrk` Tr markers; selected runs have exact 10000-sample (2.0 s) spacing at 5000 Hz, resampled 400 samples (2.0 s) at 200 Hz; trigger mapping residual ≤2.4 ms; raw-to-derivative T1 mapping ≤0.3 sample at 250 Hz; raw/derivative marker counts and timing (item/fixation/S255/Sync On/T1/boundary) match within 0.5 sample; trailing extra markers discarded; no outcome-based offset.
- **Derivative provenance:** released `Bergen_CWreg` EEGLAB `.set/.fdt` (MNE 1.13.2 official reader), 250 Hz → deterministic MNE FFT resample 200 Hz; standard-19 ordered channels; `ref='common'` header with empirical mean-over-31-EEG ratio 0.257–0.272 ≤0.5 in pilots; µV scale verified empirically; exact unpublished Bergen/CWreg filter/algorithm limitation disclosed; pilot raw/derivative pairing/pnts/fdt size exact.
- **Artifact/neural QC:** pilot gradient TR-locked residual ratios 0.0274/0.0219 (≤0.10); QRS-locked cardiac template ratios 0.1265/0.1038 (≤0.30; 842/839 beats detected, median HR 81.5/79.4 bpm); 1–15 Hz frame RMS contamination median+6×IQR + SPM-HRF propagation; required-19 channel QC finite/nonflat; Amendments V1–V3 document raw-comparison neural-gate repair, direct trigger-grid mapping and ECG winsorization, preserving original negative/pre-repair values.
- **Motion/registration/ROI:** motion correction R8-style rigid (pilots max rot 0.900°/0.814°, max trans 1.218/0.464 mm, non-degraded 1.000/1.000); direct motion-corrected EPI→MNI registration (pilots NMI final 0.2703/0.2745, Dice 0.906/0.932, atlas coverage median 0.9994/0.9998); DiFuMo-64 ROI finite 0 zero-variance; independent direct pinv LS recomputation matches NiftiMapsMasker targets (pilots relative Frobenius 1.420e-05/1.287e-05; coord equivalence 0.0e+00/0.0e+00); full cohort recomputed in independent verifier.

## 3. Actual B360/B720 eligibility

- **Primary B360:** 23 eligible participants (target ≥20) — 10 training-core, 13 untouched evaluation; qualified = **True**. N3/N6/N9 = 120/60/40 frames/participant; common eligible pool within B360; support intervals centered 120 frames from longest contiguous valid run.
- **Secondary B720:** 17 eligible participants — 8 training-core, 9 untouched evaluation; qualified = **False**. N3/N6/N9 = 240/120/80 frames/participant; support centered 240 frames.
- **Support:** primary longest contiguous valid frames [134, 306.5, 403] (min/median/max); total valid [250, 310.0, 403]; S1 fixation-only longest [20, 26.5, 30] (does not reach 120; genuine probe-free support limitation).
- **Attrition/fallback:** processed 24/24 selected; fallback runs used for **2** participant(s) after selected-run technical failure; eligibility counts above; final unresolved reason counts `{"cardiac_residual_fail": 1}`. Duplicate processed signal fingerprints: 0.
- **Predicted precision (historical aggregate stats only, no R9B outcomes):** `{"P6B1_primary_C2_A_B360": {"historical_aggregate_sd_sample": 0.01665516701776288, "historical_n_participants": 12.0, "note": "historical aggregate statistics only; no R9B outcomes used; projection is planning precision not a new effect claim", "projected_95ci_half_width_normal_t": 0.010064616699652649, "projected_mde_80pct_power_approx": 0.01409547145175485, "projected_n_eval": 13, "projected_se_of_paired_contrast": 0.004619312206458517}, "P6B1_primary_C2_A_B720": {"historical_aggregate_sd_sample": 0.04278096272861552, "historical_n_participants": 12.0, "note": "historical aggregate statistics only; no R9B outcomes used; projection is planning precision not a new effect claim", "projected_95ci_half_width_normal_t": 0.032884358986734225, "projected_mde_80pct_power_approx": 0.04556020876321621, "projected_n_eval": 9, "projected_se_of_paired_contrast": 0.014260320909538507}}`.

## 4. Untouched evaluation participant count

- **B360 untouched evaluation participants: 13** (target ≥10); **B720 untouched evaluation: 9**. Training-core 10/8 (target 10 for N9 universes). Roles frozen by deterministic hash seed `20261222` before outcome access. Sealed evaluation partition, private eligibility manifest and 10-universe/12-draw pair-balanced nested allocation manifest are private outside Git; participant-disjoint roles; pilots (`ds007216_pilot_A/B`) permanently excluded from evaluation and all roles.

## 5. Technical failures and remaining scientific limitations

- ExperienceSampling recordings are fragmented/quasi-rest with intermittent probes; not uninterrupted resting-state replication.
- Bergen/CWreg derivative preprocessing algorithm/units/reference undocumented in release; empirically verified only by frozen checks with disclosed limitations.
- No susceptibility distortion correction or slice-timing interpolation in R9B pipeline; raw BOLD only, no fMRI derivatives.
- 24 nominal participants leaves limited attrition margin; T1w only session-001; one selected run with missing preproc report (independently verified).
- Public reports contain aggregate/pilot-alias metrics only; per-participant manifests/sealed evaluation partition remain private.
- B720 secondary is NOT qualified: 17 eligible (8 training-core, 9 untouched evaluation), below target >=20 and >=10 eval; only B360 primary has sufficient eligible/untouched evaluation participants (23 eligible, 13 untouched eval).
- Probe-free fixation-only S1 longest contiguous support is only ~20-30 frames across processed runs and never reaches B360 N3=120; primary ES condition necessarily includes intermittent probe periods with frozen target-side task nuisance residualization.
- Raw-vs-derivative neural-preservation metric failed as originally frozen because raw signals are artifact-dominated; versioned Amendment V1 replaced it with derivative integrity and artifact-reduction gates; Amendments V2 direct trigger mapping and V3 ECG winsorization repairs are transparently documented; original negative/pre-repair values preserved.
- One participant remained unresolved after predeclared fallback due cardiac residual ratio >0.30; two participants were recovered via predeclared fallback first runs; final B360 attrition 1/24.
- No scientific model fitting, representation extraction, EEG-BOLD prediction, outcome access, checkpoint access or manuscript drafting was performed in R9B.
- Task5 bounded fallback (Gallego-Rudolf Mendeley DOI 10.17632/crhybxpdy6.2; OpenNeuro ds002725 ClassicalMusic) **not triggered** because ds007216 proceeded with qualified/usable outcome; no fallback metadata/payload access, no author contact, no full fallback acquisition.

## 6. Exact payload, storage and compute consumption

- Additional payload: **19,302,040,170 B** (19.302 GB) = pilots 1,351,179,953 B + remaining selected 16,076,876,885 B + predeclared fallback runs 1,873,983,332 B (39 objects; <20 GB; full release 123.45 GB not acquired).
- Incremental private storage: **25,208,008,370 B** (25.208 GB) (<60 GB); includes private payload, EEG/spatial caches, mask-voxel matrices, sealed/private manifests/receipts; no raw/private data committed.
- CPU: measured stage+acquisition walls ≈6.68 h; conservative 4× estimate **26.71 CPU-h** (<150); max **8 concurrent CPU workers**; observed RSS ~1.5–1.7 GB/process (~13 GB concurrent, <48 GB); GPU **0**; 0 new software installs; failed attempts **12** preserved/counted.

## 7. Independent verification receipt

- `ICME_R9B_INDEPENDENT_VERIFICATION_RECEIPT.json` — status **PASS**, checks 51/51, failures 0. Verifier independently recomputed pilot/cohort raw-derivative pairings, trigger mapping, cached EEG/support masks, nuisance OLS, ROI direct LS, public/private consistency, frozen/amendment hashes, public-safety scan and resource caps.
- Public artifacts contain aggregate/pilot-alias results only; no participant identifiers, raw signals, private manifests/hashes, credentials, licences, caches or checkpoints committed.

## 8. Recommended minimal R10 scientific experiment

- **Primary:** B360: N3=120 vs N9=40 frames/participant, total 360 per condition; N6=60 separate sensitivity.
- **Secondary:** B720: N3=240 vs N9=80 frames/participant, total 720; NOT qualified (17 eligible, 9 eval) — do not run B720 secondary.
- **Design:** 10 participant-disjoint training-core leave-one-out universes; 12 prespecified pair-balanced AG(2,3) draws; untouched evaluation group sealed and excluded from normalization/alpha selection/mapping/fitting; common-reference NMSE primary with absolute and G/I orientation diagnostics if later authorized; probe-related S1 only descriptive unless separate protocol qualifies.
- **Representations:** Smallest contrast from existing frozen contracts: conventional C2 band-power/covariance vs frozen CBraMod with matched-random CBraMod control (optionally C1/LaBraM secondary); no new representation training/checkpoint access in R9B.
- **Resource/boundary:** Use private analysis-ready caches already prepared; R10 must freeze its own protocol/resource plan and obtain any required checkpoint/extraction authorization; no outcome access before role/target freeze.
- No R10 execution, scientific model fitting, extraction, prediction or outcome inspection was performed in R9B; any R10 requires its own authorization/protocol freeze.

**STOP after ICME-R9B.**

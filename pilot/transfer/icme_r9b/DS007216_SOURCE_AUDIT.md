# ds007216 Source and Feasibility Audit (ICME-R9B Task 1)

**Dataset:** OpenNeuro `ds007216`, pinned **v1.2.0**, commit `b39a218f49dc980913abcb28a841987014b07832`, DOI `10.18112/openneuro.ds007216.v1.2.0`, license **CC0**.
**Access:** immediate public S3/GitHub access; no application/credentials/author contact required.
**Newer release check:** GitHub tags only `1.0.0`, `1.1.0`, `1.2.0`; `main` = `1.2.0` commit = pinned commit. No newer authoritative release exists. Version differences: v1.1.0 added mind-blank corrected/original event TSV pairs; v1.2.0 rewrote erroneous rating value `10` to `9` in `events_corrected.tsv` and kept originals in `events_og.tsv`.
**Scope of audit:** metadata files (`json/tsv/vhdr/vmrk/csv/README/CHANGES`), release inventory, and NIfTI headers read by bounded S3 Range requests; sample derivative `.set` metadata/events inspected for provenance. **No participant raw signal, derivative `.fdt` signal, BOLD/T1w/fmap image payload was downloaded before the Task 2 protocol freeze.** Public-safe aggregate JSON: `DS007216_SOURCE_AUDIT.json`.

## 1. Participant identity, exposure and overlap

- **24 participants**, 47 sessions, 100% right-handed healthy adults 18–35 (release description). One participant has one session; one early-stopped session has 2 ES runs + 1 BOLD-only GradCPT run; 199 AppleDouble `._*` resource-fork files are present in the release and are excluded.
- **Cross-project exposure:** `NO_DOCUMENTED_ACM_MM_EXPOSURE` (absence is not proof; external eligibility unverified). No project payload from this dataset was previously accessed; P7-A0 was metadata-only.
- **Foundation-model overlap (P7-A0 carried forward):** CBraMod `NO_DOCUMENTED_OVERLAP`, LaBraM `NO_DOCUMENTED_OVERLAP`, Brain-OF `NO_DOCUMENTED_OVERLAP`; UBM `UNKNOWN_INSUFFICIENT_DISCLOSURE`. Exact pretraining sample-manifest overlap is not publicly provable; disclosure preserved.

## 2. Inventory, tasks and experience-sampling semantics

- Clean inventory (excluding AppleDouble): **3,300 objects / 123,449,536,092 B** full release. Raw EEG 186 runs (140 ExperienceSampling + 46 GradCPT), BOLD 187 runs (140 ES + 47 GradCPT; one GradCPT BOLD has no raw EEG object). Derivatives: 186 run bases with Bergen and Bergen_CWreg `.set/.fdt` pairs; the special zero-raw-Tr session has separate `_events` derivative sets; 45/47 sessions have `eeg_preproc_report.csv`.
- **GradCPT excluded** from the external extension. Primary candidate runs are ExperienceSampling only.
- **Task events:** every ES run has authoritative `func/*_events.tsv` (111 runs) or `events_corrected.tsv` (29 runs; originals in `events_og.tsv`), always **78 rows = 6 probe trials × 13 rating items** with columns `onset,duration,offset,trial,item,RT,response`. Raw EEG stimulus markers (one of `S1`, `S167`, or `S39`, paired with `S255` ~20 ms later) match 78/78 item onsets in 134/137 normal-marker ES runs; the remaining 3 runs are excluded prospectively from selection.
- **Prospective period definitions** (frozen in the Task 2 protocol): probe = item display `[onset,offset)`; response = `[onset+RT, offset)` for valid numeric responses; transition = 1.5 s after each probe block end (release median fixation-return marker gap 1.5026 s across 630 metadata intervals); fixation = remaining valid periods. Primary ES condition retains full valid support with frozen task-related nuisance control; fixation-only restriction is the declared probe-related sensitivity analysis.

## 3. Acquisition, synchronization and preprocessing provenance

- **Official acquisition source (README):** Siemens Prisma 3T 64-ch head coil; MPRAGE 0.8 mm; multiband EPI TR 2.0 s, 81 slices, 2 mm, PE anterior–posterior; B0 dual-echo fieldmap (TR 0.789 s, TE1 4.92 ms, TE2 7.38 ms). EEG: BrainProducts BrainAmp MRPlus/ExG, BrainCap MR with 4 carbon wire loops (CWLs) + ECG, Triggerbox/SyncBox, BrainVision Recorder 1.25 at 5000 Hz, 31 cortical + ECG + 4 CWL channels.
- **Synchronization source (README + independent audit):** MR TR markers (`Tr`/`T 1`) recorded in EEG; forced scan termination may append extra terminal markers (two runs +2 markers; majority +1; eight ES runs aligned); four runs in one session have zero raw Tr markers; several runs have one fewer marker (list in README). README states all present markers align to the first fMRI volume. Our independent audit verified: 137/140 ES runs have uniform 2.000 s spacing at 5000 Hz; all selected runs have zero spacing jitter; first-to-nvol trigger mapping residual ≤2.4 ms at 200 Hz; for normal ES runs, raw item/fixation markers minus first trigger match `func` event onsets with residual spread ≤0.15 s (3 runs fail and are excluded).
- **Preprocessing / derivative provenance:** released derivatives are EEGLAB 2024.2.1 `Bergen` and `Bergen_CWreg` `.set/.fdt` pairs plus `eeg_preproc_report.csv`; sampled headers show 250 Hz, 36 channels in raw order, `ref='common'`, float32 `.fdt` backing, CW regression config struct, and correct pnts = raw pnts/20. No public code/version/filter/units sidecar is included in the release; exact Bergen/CWreg algorithm and units/reference require **empirical pilot verification** against raw EEG. The Task 2 protocol freezes this verification and fails closed if it fails.

## 4. P7-A0 anomalies resolved at run level

| P7-A0 anomaly | Resolution / prospective action |
|---|---|
| One −2 ES run (markers 394 vs BOLD 396; report also −2) | Undocumented terminal discrepancy (not in README); **exclude run**; participant retains other qualifying runs |
| One −32 GradCPT report row referencing absent raw EEG | GradCPT excluded; BOLD-only GradCPT run excluded |
| One session with zero raw Tr markers (4 runs; derivative `_events` sets) | Raw marker provenance absent; special derivative-event session **excluded**; participant retains normal other session |
| Two sessions without `eeg_preproc_report.csv` (8 runs) | Report omission only; raw vmrk/events and BOLD headers independently verify counts for selected run; selected ES run allowed with independent raw+derivative verification and disclosed limitation |
| README terminal marker exceptions (+2, −1, aligned) | Verified against actual raw markers, derivative reports and BOLD NIfTI headers; only first `n_volumes` triggers used; trailing extras discarded; runs with fewer markers than volumes excluded |
| Newly observed: 3 ES runs task-marker/func-event timing mismatch | **Exclude runs** prospectively (unresolved event timing) |
| Fixation-extra markers absent in 9 ES runs (one/two participants’ sessions) | Not ambiguous: periods defined from authoritative `func/*_events` records; disclosed |

After exclusions, deterministic selection yields **24/24 participants** with one qualifying session-001 ES run each (23 with preprocessing report, 1 report-omission handled with independent verification); selected volumes 288–406 (median 342), metadata support after 16-s history **280–398 frames**; all 24 meet metadata arithmetic for B360 N3=120 and B720 N3=240 before artifact QC.

## 5. Channels, units, sampling, structural MRI and compatibility

- All 186 raw `channels.tsv` files share one identical 36-channel layout: 31 EEG + ECG + 4 CWL, units µV; exact standard-19 names are present; frozen raw indices `[0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]` map to standard 19 order. Raw reference sidecar is `n/a`; sampled derivative header says `common`.
- Raw EEG `eeg.json`: 5000 Hz, 36 channels (31 EEG +5 misc), `RecordingDuration` 519.9–967.3 s; `.vhdr`/`.eeg` sizes internally consistent.
- **BOLD headers:** all 187 volumes of shape `96×96×81×N` (N=239–406), 2 mm isotropic, TR 2.0 s, 81 slice-timing entries, PE `j-`, multiband 3, qform/sform code 1/1.
- **Structural MRI:** 24 T1w files, all 0.8 mm isotropic `208×300×320`, one per participant at session-001 (none at session-002); every session has phasediff + magnitude1 + magnitude2 fieldmaps on the same `96×96×81` 2 mm grid (affine max diff 4.6e-5 vs BOLD). Selected runs are session-001, so same-session T1w is available. R8/R9 motion correction, direct EPI→MNI registration and DiFuMo-64 extraction are structurally compatible; actual R8-style execution is verified in the pilots. No SDC is applied in the primary protocol (fieldmaps available; disclosed limitation).

## 6. Selective payload and complete cohort estimate

- **Full release:** 123.45 GB (exceeds 20 GB cap) → selective acquisition is required.
- **Selected 24 participants × one session-001 ES run:** exact required file set (raw EEG `.eeg/.vhdr/.vmrk/.json/channels/events/events.json`; `Bergen_CWreg .set/.fdt`; BOLD `.nii.gz/.json/events(.corrected)/events.json`; T1w `.nii.gz/.json`; phasediff/mag1/mag2 `.nii.gz/.json`) totals **17,428,056,838 B = 17.428 GB decimal** (<20 GB; headroom 2.572 GB for predeclared fallbacks). Without raw EEG it would be 11.320 GB; raw EEG is retained for timing/derivative/integrity verification.
- Private processing caches (aligned ROI targets, mask-voxel matrices, 200 Hz EEG, nuisance/support matrices, private manifest) planned within the 60 GB incremental cap; no duplicate BOLD/raw downloads.

## 7. Feasibility verdict

**Datasource/access/licence/metadata/structural feasibility: PASS for conditional technical-pilot gate.** `ds007216` is an immediate-access CC0 public dataset with 24 participants, ES runs across all participants, standard-19 exact channels, usable T1w/fieldmap/BOLD geometry, documented synchronization with run-level anomalies resolved by prospective exclusion, and a selected cohort whose complete payload fits the 20 GB cap. Limitations requiring disclosure: intermittent experience-sampling probes (not uninterrupted resting-state), no probe-free block, derived CWreg provenance undocumented (empirical pilot verification required), 24 nominal participants leaves limited attrition margin, T1w only session-001, no SDC, and no fMRI derivatives. The frozen protocol `EXTERNAL_EXPERIMENT_PROTOCOL_V1.md` governs Task 3 pilots and conditional Task 4 cohort preparation.

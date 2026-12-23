# ICME-R11D Task 1 — XP2 (OpenNeuro ds002338) Public-Metadata Audit

**Created (UTC):** 2026-12-23T04:58:23Z  
**Scope:** public metadata/header inspection only; no XP2 signal payload acquired; no author contact; no restricted access; no feature extraction, fitting, prediction or outcome inspection.

## Source release and participant count

- OpenNeuro `ds002338` latest tag **2.0.2**, snapshot commit `35382db9635961c3d448d0e9feb8cc52bace3eb0`, embedded DOI `10.18112/openneuro.ds002338.v2.0.1`, license **CC0**, BIDS `1.2.0`.
- Release has **17 participant directories with data**; `participants.tsv` has 23 nominal rows (23−17=6 absent directories).
- Official paper: Lioi et al., Scientific Data (2020), DOI 10.1038/s41597-020-0498-3, PMCID PMC7287136; reports **17 XP2 subjects (~26 GB)**. README retains historical “16 subjects” wording; CHANGES shows v2.0.0 added one participant (and derivatives). Resolution: released XP2 directory count is 17; the README count is stale.
- Official paper DOI metadata and Europe PMC full-text XML were fetched and hashed privately; paper reports 64-channel extended 10–20, FCz reference / AFz ground.

## Modality and sequence audit

- Inventory: **1006** files, **27,802,574,001 B** total (metadata/header cache only, ~6.8 MB).
- Raw MIpre EEG present for all 17: 64 channels (63 EEG + ECG at 0-based index 31), 5000 Hz (`SamplingInterval=200 µs`), `INT_16`, 0.5 µV resolution, exact standard-19 channel names at frozen indices `[0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]`. Raw VHDR per-channel reference fields are blank; README, paper and `task-MIpre_eeg.json` agree on FCz reference (AFz ground); no re-reference.
- Author `eeg_pp` derivatives: 64 channels, 200 Hz (`SamplingInterval=5000 µs`), IEEE float32 multiplexed, same channel order/labels, exact standard-19 indices; history path `MR Correction/BCG Correction/Cut start end`. README official steps: 21-interval sliding-average MR correction, downsample ×25, 50 Hz low-pass FIR, semiautomatic BCG correction with pulse `R` markers, segmentation from first S99 to last S2+20 s.
- BOLD MIpre present for all 17: shape `[106,106,16,332]`, voxel `(1.9811,1.9811,4.0) mm`, TR=1.0 s, SliceTiming present (16 entries); task root events schedule is exact 16 alternating 20-s blocks starting at 2 s (`Rest` onset 2+40b s, `Task-MI` 22+40b s, last block ends 322 s). No fieldmap files in release.
- T1w present for all 17: shape `[176,512,512]`, voxel `(1.0,0.5,0.5) mm`.

## MIpre availability and preprocessing completeness

- Raw MIpre + BOLD + T1w present: **17/17**.
- Author derivative MIpre present: **16/17**; missing: **1**; full 320 s / 8-block derivative: **14**; truncated 280 s / 7-block derivative: **2** (both correspond to missing first raw S99 where derivative segmentation begins at the next recorded S99).
- Thus **14 participants** form the complete author-preprocessed MIpre pool (320 s = 64,000 samples at 200 Hz; 8 rest + 8 task 20-s blocks; 320 R128 markers at exactly 200-sample spacing; all key raw→derivative marker mappings exact within the 5-ms derivative sample grid).

## Marker, alignment and run-level anomalies (public aggregate)

- Raw block-marker quirks: **2** participants lack the first nominal raw S99; **1** participant has spurious extra S99 markers clustered outside nominal block starts (up to 5 extra markers); one-to-one raw→derivative marker mapping still verifies under the frozen offline crop origin for every available derivative.
- All available derivatives have R128 spacing exactly 200 samples; derivative block markers S99/S2 match nominal 20-s alternation within the 200-Hz grid (≤5 samples raw jitter, i.e. ≤25 ms; raw protocol start = first S2 − 20 s; BIDS events offset 2 s = first two discarded TRs per README).
- Run-count mismatches across all tasks: **4/17** subjects: 1 missing MIpre derivative; 1 missing 1dNF run-02 derivative; 1 missing 1dNF run-03 BOLD; 1 extra 1dNF run-04 BOLD + nonstandard derivative filename. The 14 full-derivative MIpre candidates have exact matching MIpre raw/derivative/BOLD runs and no MIpre run mismatch.

## Task-1 audit checks

- `all_17_have_raw_bold_t1`: **True**
- `14_full_author_derivative_candidates`: **True**
- `full_pool_mapping_exact_all`: **True**
- `full_pool_std19_exact_all`: **True**
- `derivative_labels_match_raw_16`: **True**
- `full_pool_BOLD_header_consistent`: **True**
- `task_schedule_exact`: **True**
- `paper_reports_17_XP2_subjects`: **True**

**Task 1 status:** authoritative metadata audit complete; no XP2 signal payload acquired; next step is Task 2 protocol/config freeze before any signal acquisition.

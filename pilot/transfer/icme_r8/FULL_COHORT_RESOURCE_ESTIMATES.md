# ICME-R8 Full-Cohort Resource Estimates

All estimates are planning projections from measured exposed technical pilots only; no unrestricted cohort download/processing is authorized. Eligibility is recomputed separately per dataset and not pooled across datasets.

## Measured resources

- ds002739 R8 acquisition: **4,775,772,471 B** (6 full EEG_data + 3 T1maps; all hashes verified) for 3 exposed pilots ×2 sessions = **1,591,924,157 B/participant** mesh mean; private registration outputs currently 7,254,284,833 B for 6 runs = 1,209,047,472 B/run; measured total registration wall seconds for pilots 416.7 s.

- MULTI-CLARID R2A payload: 387,783,761 B for 3 pilots = **129,257,685 B/participant** mean (EEG, BOLD, T1w, PDw, physio, metadata); private R8 registration outputs currently 2,267,000,521 B for 3 pilots = 755,666,840 B/pilot; measured registration wall seconds 3183.3 s for 3 pilots.

- R8 total payload cap used: 4,775,772,471 B of 6,000,000,000 B; task-local software/source/templates: SimpleITK wheel/extract manifest total ~326.7 MB + metadata ~0.14 MB (<5 GB); GPU 0. Full resource ledger in `RESOURCE_LEDGER.md`.

## Separate per-dataset projections for untouched nominal participants

### ds002739 (21 nominal untouched; NOT qualified)

- Raw release payload for 21 untouched participants (all release objects excluding the 3 exposed pilots, from authoritative object metadata): **39,651,862,117 B** total release; EEG_data 33,045,661,105 B; T1maps 222,641,455 B; BOLD 6,373,387,839 B; BOLD event TSV 10,064,316 B.

- Linear projection from measured pilots (7× the 3-pilot workload): registration outputs ~50,779,993,831 B; registration wall ~0.810 CPU-h at single-thread registration/conservative ~1.621 CPU-h with resampling I/O; GPU 0. Requires additional payload above R8 6 GB cap and explicit cohort authorization; unresolved channel/identity gates forbid projection execution.

### MULTI-CLARID ds005795 (31 nominal untouched; NOT qualified)

- Raw rest release payload for 31 untouched participants (all task-rest objects excluding 3 exposed pilots, from pinned S3 object metadata): **3,010,039,593 B**.

- Linear projection from measured pilots (31/3×): registration outputs ~23,425,672,050 B; registration wall ~9.137 CPU-h (motion correction dominates; ~18.274 CPU-h conservative with resampling); GPU 0. Requires cohort authorization and resolution of dummy timing/reference/distortion gates.

## Outcome-blind cohort specification

- No external dataset is currently qualified for an outcome-blind full-cohort acquisition/processing route: ds002739 is PARTIALLY_QUALIFIED with unresolved exact channel labels/units/identity dedup; MULTI-CLARID is PARTIALLY_QUALIFIED with unresolved dummy-volume synchronization and fieldmap/distortion limitations. NeuroBOLT existing primary frozen cohort remains the only technically qualified reference collection; no new NeuroBOLT access.
- Future qualification gates: ds002739 official/full-cohort decoded dedup + channel/units/reference contract + all-run registration QC; MULTI-CLARID independent dummy-volume provenance resolution (or formally timing-free restricted route) + documented reference track + residual distortion/nuisance specification + all-pilot spatial QC. No full-cohort acquisition is authorized in R8.


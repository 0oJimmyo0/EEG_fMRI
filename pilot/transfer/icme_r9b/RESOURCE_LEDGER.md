# ICME-R9B Resource Ledger

**Updated UTC:** 2026-12-22T22:13:11Z. Caps are R9B; prior roots unchanged.

| Resource | Cap | Measured usage | Status |
|---|---|---|---|
| Additional payload | ≤20 GB | **19,302,040,170 B** (19.302 GB decimal): pilots 1,351,179,953 + remaining selected 16,076,876,885 + predeclared fallback runs 1,873,983,332 | PASS |
| Incremental private storage | ≤60 GB | **25,208,008,370 B** (25.208 GB decimal) R9B private root (payload, EEG/spatial private caches, receipts) | PASS |
| CPU core-hours | ≤150 | measured stage+acquisition walls ≈6.68 h; conservative 4× safety **26.71 CPU-h** | PASS |
| RAM | ≤48 GB | observed ~1.5–1.7 GB RSS per concurrent spatial process × max 8 workers ≈13 GB; below cap | PASS |
| Concurrent CPU workers | ≤8 | max **8** concurrent spatial processes (each SimpleITK threads=1; OMP/OpenBLAS/MKL=1) | PASS |
| GPU | 0 | **0** GPU used | PASS |
| Dependencies | task-local only | **0 new installs/downloads of software**; reused existing task-local MNE 1.13.2 env, neurobolt env and R8 SimpleITK 2.5.7 read-only; shared env unchanged | PASS |
| Failed attempts | counted/preserved | **12** private attempts preserved (001_r9b_eeg_stage_event_file_glob, 002_r9b_eeg_stage_mixed_channel_units, 003_r9b_qrs_threshold_detection, 004_r9b_verifier_nuisance_float_tolerance_and_pycache, 005_r9b_cohort_spatial_oom_8workers, 006_r9b_spatial_memory_bounded_impl, 007_r9b_spatial_roi_outside_fov, 008_r9b_trigger_double_rounding, 009_r9b_stage_a_oom_5workers, 010_r9b_qrs_clipped_detector, 011_r9b_verifier_gate_expectations, 012_r9b_finalize_reports_elig_list) | PASS |

- No full release payload (123.45 GB) acquired; selective selected files only; no raw signal/ID/private hashes committed.
- Cohort spatial processing ran with max 8 workers; no prediction/fitting/outcome access; private caches within cap; no R10 execution.
- Independent verifier receipt: `ICME_R9B_INDEPENDENT_VERIFICATION_RECEIPT.json`; prior R8/R9 roots read-only.

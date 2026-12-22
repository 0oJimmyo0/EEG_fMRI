# ICME-R7 Event Alignment Audit — ds002739 Technical Pilots

**Scope:** Three deterministic metadata-selected technical pilots (`pilot_A`, `pilot_B`, `pilot_C`), both sessions (`run-01`, `run-02`), OpenNeuro ds002739 v1.0.0 (GitHub snapshot commit `f71dbc400bbbfb803e5330ec8673ef77e5909fb7`, CC0). Technical pilots are permanently excluded from untouched evaluation. This audit uses event timestamps only; no EEG–BOLD association, prediction model, or predictive-performance-based timing inference was performed.

## Release timing facts and release history

- README: two experimental sessions per participant; EEG preprocessed at 1000 Hz in MATLAB; BOLD preprocessed with FSL FEAT (slice-timing correction, >100 s high-pass, 8 mm FWHM smoothing, MCFLIRT motion correction), first 10 pre-task and 13 post-task-block volumes discarded, **771 retained volumes** per run; `task-main_bold.json` TR=2 s, EchoTime=0.03 s, FlipAngle=80.
- CHANGES: version 2.0.0 (2019-01-08) recorded a major correction replacing BOLD files with preprocessed versions because earlier BOLD files were temporally misaligned with fMRI events due to extra initial volumes otherwise discarded; version 1.0.1 fixed a missing first event row and added motion parameters. The pinned snapshot is OpenNeuro tag/version 1.0.0 (2020-05-05), DOI `10.18112/openneuro.ds002739.v1.0.0`, GitHub commit == tag 1.0.0 == master. Historical naming (CHANGES includes a later 2.0.0 entry under snapshot version 1.0.0) is preserved as a release-history ambiguity, not reinterpreted.
- All six acquired BOLD NIfTI headers have shape **70×70×32×771**, TR **2.0 s**, motion-parameter events rows **771** per parameter (6 parameters = 4626 rows per run) with finite numeric values, matching the documented retained-volume count.

## Event schemas and observed counts

EEG `.mat` events contain `dotdirection`, `choice`, `accuracy`, `RT` (ms), `confidence`, `tstim`, `tresp`, `tconf`, `totaltrials=160`, `excludedtrials`. Stimulus/response sample indices are at 1000 Hz (samples / 1000 = seconds); `RT` equals `(tresp - tstim)` in ms to <1e-9 ms. Valid trials + excluded trials equal 160 in every session. BOLD TSV events contain valid-trial stimulus, response, rating stimulus, rating responses, rest breaks, all-trial stimulus/rating events, and six motion-parameter series. BOLD event onsets are reported in seconds and are rounded to 0.1 s; this quantization bounds timestamp residuals to about ±50 ms.

| Pilot | Run | EEG valid trials | BOLD dot_stim_valid | BOLD dot_resp_valid | BOLD rating_stim_valid | Motion rows | EEG tconf dtype | BOLD stim duration vs EEG RT max diff (ms) |
|---|---|---|---|---|---|---|---|---|
| pilot_A | 01 | 158 | 158 | 158 | 158 | 771 | uint8 (10–10) | 1.14e-13 |
| pilot_A | 02 | 159 | 159 | 159 | 159 | 771 | uint8 (10–10) | 1.14e-13 |
| pilot_B | 01 | 150 | 150 | 150 | 150 | 771 | uint8 (10–10) | 1.14e-13 |
| pilot_B | 02 | 151 | 151 | 151 | 151 | 771 | uint8 (10–10) | 1.14e-13 |
| pilot_C | 01 | 157 | 157 | 157 | 157 | 771 | int32 (37285–1566274) | 1.14e-13 |
| pilot_C | 02 | 155 | 155 | 155 | 155 | 771 | int32 (39674–1567996) | 1.14e-13 |

All valid-trial counts match across EEG and BOLD events in all six sessions; excluded-trial counts sum with valid trials to 160.

## Clock mapping estimated from stimulus events and held-out validation

For each session separately, the linear clock map `BOLD_onset_s = offset + slope × (EEG_sample/1000)` was estimated by ordinary least squares using **only** EEG `tstim` and BOLD `dot_stim_validtrials` onsets. Validation used (i) 4-fold held-out trial subsets, (ii) independent BOLD `dot_resp_validtrials` mapped from EEG `tresp`, and (iii) BOLD `rating_stim_validtrials` mapped from EEG `tconf` where `tconf` is usable. BOLD `dot_stim_validtrials` duration equals EEG RT (max difference <1e-12 ms), so it is interpreted as response-time duration rather than stimulus duration; the BOLD event naming is preserved.

| Pilot | Run | Offset (s, BOLD − EEG) | Slope | Apparent drift (ppm) | Stim max residual (ms) | 4-fold held-out max (ms) | Response max (ms) | Confidence max (ms) |
|---|---|---|---|---|---|---|---|---|
| pilot_A | 01 | -32.607560 | 1.000002146 | 2.146 | 51.30 | 53.86 | 48.92 | unusable (tconf constant uint8=10) |
| pilot_A | 02 | -31.163672 | 1.000002154 | 2.154 | 50.61 | 52.38 | 50.61 | unusable (tconf constant uint8=10) |
| pilot_B | 01 | -32.329245 | 0.999996949 | -3.051 | 47.88 | 48.71 | 51.57 | unusable (tconf constant uint8=10) |
| pilot_B | 02 | -50.502752 | 1.000000984 | 0.984 | 49.40 | 52.69 | 50.78 | unusable (tconf constant uint8=10) |
| pilot_C | 01 | -30.077595 | 1.000005134 | 5.134 | 53.34 | 53.42 | 55.39 | 54.37 |
| pilot_C | 02 | -31.455181 | 1.000004231 | 4.231 | 53.16 | 52.33 | 52.45 | 54.09 |

- **Offsets vary per session** from −50.503 s to −30.078 s. A single global EEG-to-BOLD offset is invalid; each run requires its own mapping.
- **Drift/offset apparent values:** fitted slopes are within about ±5.2 ppm of unity, but because BOLD event times are rounded to 0.1 s, these slopes cannot resolve ppm-level drift. Residual maxima (≤55.4 ms) and held-out residuals (≤53.9 ms) are consistent with half of the 0.1 s BOLD rounding interval; no residual exceeds that scale.
- **Independent event-type validation:** response events validate the clock map for all six sessions (max residual 55.4 ms); confidence-prompt events validate for `pilot_C` only (max 54.4 ms). In `pilot_A` and `pilot_B` all runs, EEG `tconf` is stored as uint8 with constant value 10, so confidence timing is unusable there; this is a payload/data-type anomaly, not an alignment failure inferred from signal.
- **Volume-index convention:** motion-parameter onsets span exactly 0, 2, …, 1540 s in steps of 2.0 s (771 volumes), consistent with event time 0 at the first retained BOLD volume and 2 s per TR. EEG recording sample counts (from the MAT `Y` header) exceed the last events; e.g. pilot A run-01 1,601,780 samples = 1601.78 s and pilot B/C run-01 1,600,000 samples = 1600.0 s. Per-session offsets absorb differences in pre-recording/retained-volume origin; without scanner trigger events in the release, offsets cannot be uniquely decomposed into dummy-volume duration versus pre-scan start.

## Gate decision

`eeg_clock_event_alignment = PASS` for stimulus and response counts/residuals, with the confidence-timing anomaly restricted to `pilot_C` validation and recorded as `confidence_event_timing_all_runs = BLOCKED`. No unresolved timing ambiguity is hidden; no timing conclusion uses EEG–BOLD prediction performance. Methodological support remains limited by bounded full-record EEG acquisition (see `ROI_EXTRACTION_AUDIT.md` and `RESOURCE_ESTIMATES.md`).


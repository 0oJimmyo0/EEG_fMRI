# P4-R — Independent P4-B1 Qualification Implementation Audit

Status: **complete; original P4-B1 verdict and implementation preserved**.
Independent code: `pilot/transfer/p4/recovery/p4r_qualify.py`; synthetic
regression suite: `pilot/transfer/p4/recovery/test_p4r_qualify.py` (11 tests,
all pass). Public aggregate results: `P4R_JOINT_ELIGIBILITY.json`; private
per-run diagnostics: `.work/runs/p4-external-validation/recovery/p4r_diagnostics_private.json`.
No feature/target extraction, model fitting, role assignment, outcome scoring,
new transfer or GPU job was performed.

## 1. What was verified independently

- **Channel labels/order:** for all 40 acquired rest sessions, the actual
  `.set` `chanlocs` labels are in exact order-equality with the sidecar
  `channels.tsv` (40/40), all sidecar units are `uV` and sampling 250 Hz
  (40/40). Original `p4b_qualify.py` read only `channels.tsv`; it did not
  cross-check `.set` `chanlocs`, though actual data have no mismatch.
- **Event/urevent coordinates:** EEGLAB `.set` `event.latency` is in the
  final compacted 250-Hz coordinates; linked `urevent.latency` is in original
  coordinates. Across 40 sessions, 39 have 288 `R128` urevent markers with
  regular 525-sample (2.1 s) spacing; one session has 550 nonstandard
  markers with only 288 unique latencies and non-monotonic retained event
  latencies. Retained `R128` count ranges 177–537 (median 268); missing
  retained markers are left as invalid ordinal frames, never imputed.
- **Boundary semantics:** all 40 sessions have strictly increasing,
  in-range removal-boundary latencies. 18 sessions contain an initial
  `New Segment` boundary with NaN duration at latency 1 (allowed recording
  start marker); **no zero, negative, infinite or non-finite duration occurs
  on any actual removal boundary** (1,377 removal boundaries total across the
  40 sessions; 18 start markers in 18 sessions; 22 sessions have no start
  marker). Original code silently
  ignored any non-finite/non-positive duration via
  `if math.isfinite(dur) and dur > 0`; this is fail-open if a malformed
  removal boundary ever appears. Independent code fails closed except for
  the documented start-marker convention.
- **Boundary restoration residual:** using official EEGLAB semantics
  (`event.latency > boundary.latency + 0.5` for shift; boundary duration =
  removed samples), reconstructed original latencies for retained `R128`
  markers have a constant session-level initial-crop offset in only
  **3/40 sessions** (residual range 0 samples). In the other 37 sessions the
  residual range (max−min) is non-zero, median **1,345.5 samples** and max
  **20,055 samples** across sessions (median constant offset itself ranges
  0–11,243 samples). This demonstrates that recorded boundary durations do
  not account for all observed compacted event shifts; the original audit
  computed `timing_reconstruction_residual_max_samples` and
  `initial_crop_diagnostic_median_samples` but **did not enforce** any
  residual consistency criterion in `timing_ok`.
- **Trigger sidecar and BOLD/motion metadata:** 40/40 runs have BOLD shape
  `(61,73,61,288)`, zooms `(3,3,3,2.1)`, expected MNI affine, motion 288×6
  finite rows. 39/40 sessions have two paired trigger sidecars
  (`eeg/` + `func/` copies; JSON metadata 62.5 Hz, StartTime 0, columns
  time/trigger; TSV copies hash-identical; all values 5; 288 clusters).
  One session has no sidecar files; one has an outlier pulse/clock residual
  0.488 s (> 0.05 s tolerance); one is the 550-marker anomaly above.
  Original `p4b_qualify.py` did not inspect sidecar JSON metadata, values,
  row ordering, or event/urevent monotonicity; actual data show no additional
  anomalies beyond the three already counted by its cluster/clock checks.
- **C0/C5 dummy-volume provenance:** 40/40 BOLD runs have 288 volumes and
  288 motion rows; 39/39 available trigger sidecars have 288 clusters; 39/40
  urevent runs have 288 `R128` markers (one 550-marker/288-unique-latency
  anomaly). Only **38/40 sessions** have all four count fields equal 288.
  Neither the raw BOLD JSON nor the official NATVIEW preprocessing repository
  documents dummy-volume/`ndvols` handling. C0 is therefore
  **count-consistent only, not genuinely established**; C5 remains
  unresolved rather than disproved. Original B1 wording that C0 was the only
  count-consistent mapping without unlogged marker removal is preserved as
  context, but P4-R classifies C0 provenance as an open blocker.
- **File integrity:** independent streaming SHA-256 recomputation for every
  one of the **436 raw objects** matches the private local acquisition
  manifest **436/436** exactly (sizes 436/436; total 4,808,204,848 bytes;
  0 extra/missing files; local manifest SHA-256 matches acquisition receipt).
  Original qualification checked manifest hash + file sizes/counts only; no
  raw corruption exists in the acquired tree, but content hashes were not
  independently reverified there.
- **Participant vs session aggregation:** original `participant_eligibility_min20`
  correctly used lexically first eligible session per participant; however
  its `contiguous_120_frame_eligibility` receipt check compared session count
  (`run_ge120 >= 20`) against the participant threshold. The blocked verdict
  was unaffected (0 participants), but this is a reporting check defect
  corrected in P4-R participant-level aggregation.

## 2. Defect classification and consequences

| ID | Defect in original `p4b_qualify.py` | Severity / classification | Consequence on acquired NATVIEW | Corrected P4-R result |
|---|---|---|---|---|
| D1 | Boundary reconstruction residual recorded but **not enforced**; boundary shift ordering used `b < t` instead of official `lat > b + 0.5`; no monotonic/duplicate retained-event order check | **Material timing-eligibility defect** | 37/40 sessions labelled timing-valid despite residual inconsistency (37 sessions have residual range > 0 samples; median 1,345.5, max 20,055 samples). | Independent strict timing validity = **3/40 sessions (3/22 participants)**; 37 fail boundary residual consistency; component failures also include 1 retained-event-order/duplicate structure, 3 trigger/cluster, 1 urevent structure. |
| D2 | C0 described as established mapping from count consistency; no explicit C0/C5 evidence gate | **Material provenance overstatement** | C0 not independently established; 38/40 have all four counts 288; one missing sidecar, one 550-marker anomaly, one clock outlier. | `c0_established=false`, `c0_status=count_consistent_only_not_independently_established`; open blocker. |
| D3 | `boundary_analysis` silently skips non-finite/non-positive durations for all boundary events | Fail-open robustness defect; no actual invalid non-New-Segment boundary found | Actual 18 NaN boundaries are only `New Segment` at latency 1; 0 invalid removal durations. | Independent parser allows only start-marker NaN at latency~1; rejects NaN/0/negative/Inf elsewhere (synthetic fixture). |
| D4 | Endpoint/support check used `t-4000<0` and `b>t-4000 and b<=t` in raw compacted coordinates without exact MNE `(latency-1)` annotation/resample mapping, 3201-sample inclusive endpoint, or required filter/resampling preprocessing edge margins | **Material temporal-support methodology gap** | Independent base exact-16s window geometry reproduces original longest-block max values for all 40/40 sessions; adding required preprocessing edges (3.358 s margin: 3.3 s filter half-length + 0.05 s timing + 0.008 s rounding) reduces sessions with ≥120 valid total frames from 30 to 20 and sessions with a ≥120 longest block from 3 to 2. | Base/strict results: 3/3 strict-timing sessions have ≥120 total valid frames, 1/3 has a contiguous ≥120 block; with required preprocessing edges 3/3 still have ≥120 total fragmented frames but **0/3** has contiguous ≥120 (longest blocks 34,55,118). Original support counts were therefore optimistic for contiguous design. |
| D5 | Raw content hash not recomputed; only manifest SHA + file count/size checked | Implementation hardening gap | Independent 436/436 SHA-256 recomputation passed; no corruption consequence. | Verified aggregate recorded publicly; private manifest unchanged. |
| D6 | Eligibility channel source only `channels.tsv`, not `.set` `chanlocs` | Implementation hardening gap | Actual 40/40 exact order/labels match; units/250 Hz correct. | Fixed in independent audit; no eligibility count change. |
| D7 | Receipt `contiguous_120_frame_eligibility.passed` compared session count to participant threshold 20 | Reporting/check defect; verdict unaffected | Original 0 eligible participants; participant/subject logic in `eligible_full` was otherwise correct. | Corrected to participant-level joint table; all counts remain far below 20. |
| D8 | Did not validate sidecar JSON metadata/values/order; `trigger_hashes_identical` vacuously true with 0 files | Robustness gap | Actual 39 present pairs valid metadata/copies; one missing pair; one clock outlier; one duplicate-marker session. | Independent parser validates metadata/copies/values/clusters/clock residual; synthetic fixtures cover missing/duplicate/offset cases. |

**Verdict impact:** the channel gate alone already gave 0/40 complete frozen
26-channel sessions (FT9/FT10 absent in all 40; additional bad-channel
omissions). Independent strict timing (3/40) and temporal support audit further
reduce joint eligibility to at most **1 participant** under standard 19-channel
work (`montage19_and_strict_timing=1`; fragmented 120-frame joint=1; contiguous
joint=0). Thus the original `BLOCKED_ELIGIBILITY_GATE` remains valid; P4-R
does not reinterpret the NATVIEW technical incompatibility as scientific
falsification of the discovery effect.

## 3. Independent synthetic regression fixtures

`test_p4r_qualify.py` passes **11/11** tests in 0.106 s (fresh run; see
`P4R_VERIFICATION_REPORT.md`), covering:
1. boundary restoration with constant initial crop offset;
2. boundary duration inconsistency rejection;
3. official half-sample boundary cut geometry;
4. missing trigger ordinal breaking contiguous blocks;
5. duplicate trigger ordinal/latency rejection;
6. invalid boundary durations (zero/negative/Inf/NaN mid-run and misplaced New
   Segment);
7. trigger clock offset, 0.05 s tolerance rejection, and cluster-count
   rejection;
8. exact 16-s inclusive endpoint bounds, one-native-sample shortfall, cut at
   inclusive endpoint, and near-scan-edge preprocessing margin;
9. fragmented valid block detection and Hamilton/centered 120-frame allocation
   with nested 40-frame N=9 subset and illustrative AR(1) effective-n;
10. channel `.set` order/units/montage fixture;
11. independent manifest SHA-256 tamper detection.

## 4. Independent diagnostic outputs (preserved separately)

The original `P4B_B1_QUALIFICATION_RECEIPT.json` and its
`qualification_private.json` remain untouched. P4-R writes only under
`.work/runs/p4-external-validation/recovery/` and public aggregate
`P4R_JOINT_ELIGIBILITY.json`. Original vs corrected timing logic reproduces
37/40 under the old conditions and yields 3/40 under the enforced residual
criterion; both are reported separately.

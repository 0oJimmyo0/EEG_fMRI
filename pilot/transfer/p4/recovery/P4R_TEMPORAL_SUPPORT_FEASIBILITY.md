# P4-R — Fragmented Temporal-Support Feasibility

Status: independent metadata/event-geometry audit only; no BOLD target values,
EEG waveforms/features, outcomes or roles were read/created. Exact public
aggregate counts are in `P4R_JOINT_ELIGIBILITY.json`. Original P4-B1 report
overstated timing/temporal support in several respects (see
`P4R_IMPLEMENTATION_AUDIT.md`); original verdict remains preserved.

## 1. Timing mapping audit and corrected strict timing eligibility

Original `p4b_qualify.py` reported 37/40 timing-valid sessions. Independent
recreation of its conditions reproduces exactly 37/40, confirming the original
receipt was executed as written. Independent enforcement of the reconstructed
boundary-residual consistency gives a sharply different result:

| Timing check | Result |
|---|---|
| Original P4-B1 reported / independently recreated old logic | 37/40 sessions |
| Constant residual across retained `R128` (range ≤0.5 sample; allows a single session-level initial-crop offset) | **3/40 sessions** |
| Residual median / range across sessions | median offset 1,621.5 samples (range of medians 0–11,243); residual range median 1,345.5, max **20,055 samples** |
| Retained `R128` count per session | 177–537 (median 268); missing retained ordinals left invalid, no imputation |
| Urevent `R128` structure | 39/40 regular 288×525-sample markers; one session 550 markers/288 unique latencies and non-monotonic retained order |
| Boundary duration validity | 0 invalid non-start-marker durations; 18 start-marker `New Segment` NaN durations at latency~1; 1,377 removal boundaries total; all boundary latencies strictly increasing |
| Trigger sidecars | 39/40 sessions have paired identical sidecar copies and valid JSON metadata (62.5 Hz, StartTime 0, time/trigger); 39/39 present have 288 clusters; 37/40 pass ≤0.05 s clock residual; failures: 1 no sidecar files, 1 duplicate/550-marker session, 1 clock residual 0.488 s |
| C0/C5 provenance | 40/40 BOLD 288 vols + motion 288 rows; 38/40 have all four counts =288 (BOLD, motion, trigger clusters, urevent R128); **C0 count-consistent only, not independently established** |
| **Independent strict timing valid** | **3/40 sessions (3/22 participants)** |

Failure-reason counts among strict-invalid sessions: 37 boundary residual
inconsistency, 3 trigger sidecar clock/cluster, 1 retained-event order, 1
urevent structure (conditions overlap). C0/C5 provenance remains an explicit
blocker even for the 3 structurally timing-valid sessions.

## 2. Exact window support and required preprocessing edges

Support geometry follows the frozen P0/P3 upstream contract and MNE 1.12.1:

- `.set` retained `R128` latency `L` at 250 Hz -> MNE annotation sample
  `round(L-1)` -> `Raw.resample(200)` event sample
  `round(sample250 * 0.8)` capped at `n200-1`, where
  `n200 = max(int(round(0.8 * pnts)),1)`.
- Upstream centered epoch uses `windows(eeg, ends+1, 3201)`: **200-Hz samples
  `[end-3200, end]` inclusive (3201 samples)**, feature epoch
  `[end-3200, end-1]`; valid bounds `end>=3200` and `end<=n200-1`.
- Native-time covered interval is `t0 = 1.25*(end-3200)`, `t1 = 1.25*end` in
  250-Hz sample-grid coordinates. A boundary cut at compacted latency `b`
  lies at `b-1.0`; any cut inside `[t0-margin, t1+margin]` invalidates the
  frame, as does crossing recording edges.
- Margins evaluated:
  - `base_exact_16s`: 0 s beyond exact inclusive endpoint;
  - `timing_0p05s`: 0.05 s timing tolerance;
  - `preproc_edges`: MNE zero-phase FIR 0.5-Hz high-pass half-length
    **660/200 = 3.3 s** + 0.05 s timing + 0.008 s (2 native samples)
    resampling rounding guard = **3.358 s** at both window ends/block edges.
    This ensures no temporal filter/resampler edge transient or boundary cut
    contaminates any selected window; filters must be applied per continuous
    block, never across gaps.

### All 40 runs conditioned on recorded boundary cuts (not all protocol-eligible)

| Margin | Valid total frames/session median (min–max) | Longest block median (min–max) | Blocks/session median | Sessions total ≥40 / ≥120 | Sessions longest block ≥40 / ≥120 | Participants fragmented ≥120 / contiguous ≥120 |
|---|---:|---:|---:|---:|---:|---:|
| base exact 16 s | 152 (16–254) | 36 (6–216) | 9 | 38 / 30 | 15 / 3 | 20 / 3 |
| timing 0.05 s | 151.5 (16–254) | 36 (6–216) | 9 | 38 / 30 | 15 / 3 | 20 / 3 |
| preproc edges 3.358 s | 118 (4–243) | 33.5 (3–212) | 8 | 37 / **20** | 15 / **2** | 15 / 2 |

Independent base exact-16-s longest-block values match original P4-B1
longest-run values for **40/40 sessions**; the original support estimate was
not wrong at base geometry but ignored required timing/filter/resampling edges.
Adding preprocessing edges removes a third of sessions with ≥120 valid total
frames and reduces contiguous-≥120 sessions from 3 to 2.

### Strict-timing-valid sessions only (3 sessions, anonymized aggregate)

| Margin | Valid total frames (sorted) | Longest block (sorted) | Blocks (sorted) | Sessions total ≥120 | Sessions longest block ≥120 |
|---|---:|---:|---:|---:|---:|
| base exact 16 s | 186, 205, 254 | 37, 59, 122 | 3, 10, 10 | 3/3 | 1/3 |
| timing 0.05 s | 186, 205, 254 | 37, 59, 122 | 3, 10, 10 | 3/3 | 1/3 |
| preproc edges 3.358 s | 159, 174, 243 | 34, 55, 118 | 3, 8, 8 | 3/3 | **0/3** |

Thus under the corrected strict timing gate **no** session that also passes the
standard 19-channel montage reaches contiguous 120 frames after required
preprocessing edges; joint montage+timing exists for only **1 participant**,
and that participant has fragmented ≥120 frames (not contiguous 120).

## 3. Design A — original contiguous support

Design A requires one uninterrupted valid block of ≥120 target frames per
participant (centered 120 support). On strict-timing sessions, only 1/3 has
longest block ≥120 at base/timing margin (max 122) and **0/3** at required
preprocessing edges (max 118). Joint with standard 19-channel montage:
**0/22 participants** meet contiguous 120 at base/timing or preprocessing
margins; even ignoring timing, only 2/40 sessions reach longest ≥120 at
preprocessing edges. Design A is **INFEASIBLE** on acquired NATVIEW under the
frozen minimum 20/10 participant rule.

## 4. Design B — fragmented supervision allocation across valid blocks

### Proposed deterministic outcome-blind rule (not executed)

For a participant with timing-valid, montage-complete run and ≥120 valid
target frames (each frame individually has a complete 16-s continuous EEG
window inside a single continuous block; no raw concatenation, no filter or
resampler across boundaries):

1. Partition valid target frames into maximal consecutive-ordinal blocks
   `B1..Bk`; each block has length `l_j` and total valid frames `M=Σl_j`.
2. **120-frame participant support:** allocate 120 slots across blocks
   proportionally to `l_j` using Hamilton largest-remainder rounding (ties
   earliest block; `0 ≤ a_j ≤ l_j`, `Σa_j=120`). Inside each block take the
   centered contiguous length-`a_j` sub-block
   `start_j + floor((l_j-a_j)/2)`. This uses all valid blocks in proportion to
   duration, preserves local contiguous structure inside each block, is
   deterministic and outcome-blind, and makes support comparable across
   participants in temporal coverage.
3. **N=3 draw:** allocate the full 120-frame participant support (3×120=360).
4. **N=9 draw:** order the 120 support frames by target ordinal and select 40
   consecutive support entries at deterministic quantile start
   `floor(q*(120-40+1))`, `q = uint64(sha256('p4-start|20261220|u|d|p')[:8])/2^64`
   (same nested/full-support placement formula; 9×40=360). N=9 frames are a
   strict subset of the participant's 120 support.
5. **Participant balance:** keep the frozen 10-core/12-evaluation role split
   seed and 12-block AG(2,3) BIBD unchanged; all N=3/N=9 participant-level
   balance and 3:1 budget properties are preserved. No role assignment or
   outcome use occurs in P4-R.
6. If any future protocol adopts this rule, explicitly redefine the estimand
   as **fixed usable paired-supervision allocation** (120/40 valid frames,
   360 total per condition) rather than uninterrupted recording duration;
   report block counts/lengths and run a matched discovery-cohort bridge on the
   same revised contract before external outcome scoring.

### Fragmentation structural/effective-information audit

Using diagnostic runs with ≥120 valid frames under boundary geometry only
(30 runs base; 20 runs preproc-edge; timing-invalid runs are included only for
structural description, not eligibility; no target/BOLD signals read):

| Margin | Runs | Selected blocks/support mean (range) | Adjacent lag-1 frame pairs mean (of 119) | Adjacent fraction mean | Max frame gap mean (range) | Illustrative AR(1) n_eff mean at ρ=0.3 | at ρ=0.6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base exact 16 s | 30 | 9.43 (3–15) | 110.57 | 0.929 | 32.5 (20–76) | 68.1 | 34.7 |
| preproc edges | 20 | 7.45 (3–11) | 112.55 | 0.946 | 38.3 (22–76) | 67.3 | 33.7 |

- Fragmentation spreads support across multiple blocks, creates boundary
  jumps/missing ordinals, changes the number and position of adjacent frame
  pairs, and therefore changes temporal autocorrelation structure. Equal frame
  counts do **not** imply equal independent information: long BOLD temporal
  correlations can persist across gaps, nonstationarity/state changes can
  increase variance, and block-count/length distributions differ across
  participants. The AR(1) n_eff columns are illustrative design calculations
  using selected frame ordinals only (not empirical autocorrelation estimates;
  no target extraction was performed). Effective sample size must not be
  assumed equal to 120; inference must remain participant-level and
  block-aware, and a revised protocol would need prespecified sensitivity
  analyses/uncertainty reporting rather than treating frames as independent.
- Fragmented allocation still preserves central representation×allocation
  contrast and equal budgets in principle, but on NATVIEW it leaves only
  **1 participant** jointly eligible with montage+strict timing+≥120 frames
  (fragmented), far below 20/10. It is therefore **not executable** on
  acquired NATVIEW.

## 5. Joint participant eligibility (exact evidence)

Public aggregate joint table from `P4R_JOINT_ELIGIBILITY.json`:

| Requirement combination | Participants | Sessions | Meets ≥20 eligible / ≥10 eval? |
|---|---:|---:|---|
| Standard 10–20 19-channel complete run only | 12/22 | 15/40 | No |
| Independent strict timing only | 3/22 | 3/40 | No |
| Standard 19 + strict timing | **1/22** | **1/40** | No |
| Standard 19 + strict timing + fragmented ≥120 (base / timing / preproc) | **1/22** | **1/40** | No |
| Standard 19 + strict timing + contiguous ≥120 (any margin) | **0/22** | **0/40** | No |

Gate: **minimum 20 eligible participants and 10 untouched evaluation
participants required → INFEASIBLE_UNDER_FROZEN_ELIGIBILITY**. No roles were
assigned; no targets/features/fits/outcomes were executed.

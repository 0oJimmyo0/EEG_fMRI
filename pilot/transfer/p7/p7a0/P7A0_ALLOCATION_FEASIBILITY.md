# P7-A0 — Fixed-Budget Allocation Feasibility

Status: **arithmetic/metadata feasibility only, 2026-12-19. No participant-level data, target extraction, feature extraction, model execution, fitting or scoring occurred; all future payload access remains unauthorized.** All metrics below are aggregates; canonical target frames and potential quality attrition remain subject to a separately authorized payload gate.

## 1. Frozen allocation arithmetic (historical contract)

Historical P1–P5 contract: 19-channel bridge uses exact channel order `Fp1, Fp2, F7, F3, Fz, F4, F8, T7, C3, Cz, C4, T8, P7, P3, Pz, P4, P8, O1, O2`; each target frame uses the 16-s pre-trigger observation interval `[t−16 s, t)` at 200 Hz (3200 samples; historical epoch mean-centering subtracts the mean of the 3201-sample extended interval and retains 3200 samples). A 16-s history must precede the first target frame.

| Budget (total paired observations per condition) | N=3 frames/participant | N=6 frames/participant | N=9 frames/participant | Exact sums | Duration at TR=2.1 s (N3/N6/N9) |
|---|---:|---:|---:|---|---|
| **B1440** (historical primary) | **480** | **240** | **160** | 3×480 = 6×240 = 9×160 = **1440** | 1008.0 / 504.0 / 336.0 s |
| **B720** (historical budget) | **240** | **120** | **80** | 3×240 = 6×120 = 9×80 = **720** | 504.0 / 252.0 / 168.0 s |
| **B360** (supporting bridge only) | **120** | **60** | **40** | 3×120 = 6×60 = 9×40 = **360** | 252.0 / 126.0 / 84.0 s |

- Ratio N3:N9 per-participant frame counts is exactly **3:1** (N3:N6:N9 = **6:3:2**) at every budget. All allocations are integral; no fractional-frame rounding is required.
- **N6 sensitivity:** at B360 `N6=60`, at B720 `N6=120`, at B1440 `N6=240`. N6 therefore spans 60–240 frames; **N6 at B1440 requires the same 240-frame per-participant support as N3 at B720**.
- **Pre-trigger/history skip:** for a run with volume triggers starting at recording start, conservative excluded history frames = `ceil(16/TR)`: **8 frames at TR 2.1 s**, **8 at TR 2.0 s**, **16 at TR 1.05 s**, **4.55→5 at TR 3.52 s**. A run with `V` retained contiguous aligned volumes has at most `V − skip` target frames under this conservative rule (or actual count of triggers with ≥16 s preceding recording if trigger offset is known). Dummy-volume discards, boundary gaps and QC attrition can only reduce this count; none may be assumed away.
- **Required participant roles:** ≥20 eligible participants = 10 training-core participants + ≥10 untouched evaluation participants, with 10 leave-one-core-out 9-participant training universes for the N3-vs-N9 contrast; roles frozen metadata-only/deterministically before outcomes. N9 requires 9 training participants plus disjoint untouched evaluation; N3 draws pair-balanced blocks from the 9-participant universe.
- **Replication classes (kept distinct):**
  - **Exact observation-count replication:** same budget B and per-participant frame counts at the historical TR (or clearly stated TR); requires the full N3/N6/N9 frame arithmetic and support.
  - **Duration-matched replication:** same wall-clock duration per condition as historical TR 2.1 s when a candidate TR differs (e.g., TR 2.0 s: B1440/N3 historical 1008 s corresponds to 504 frames, not 480; B720/N3 504 s ↔ 252 frames; B360/N3 252 s ↔ 126 frames). Observation count then differs; do not conflate it with exact frame-count replication.
  - **Reduced-budget replication:** explicitly predeclared smaller B (e.g., B720 or B360) at a candidate's native TR; changes total supervision and estimand, not a silent substitute for B1440.
  - **Fragmented/task-conditioned extension:** episodes interrupted by probes/tasks or non-rest task blocks; cannot be called resting-state replication.

## 2. Candidate metadata capacities and feasibility

Per-candidate capacity comes from pinned provider manifests/sidecars/headers only. `Max valid target frames` includes conservative 16-s history handling; margin is metadata only and subject to payload QC/attrition.

| Candidate | Nominal participants | Rest-state class | TR (s) | Volumes/run or trigger evidence | Max valid frames/subject after 16-s history (metadata) | B360 N3/N6/N9 | B720 N3/N6/N9 | B1440 N3/N6/N9 | Status |
|---|---:|---|---:|---|---|---|---|---|---|
| **ds003768** | 33 | continuous rest, 2×10-min runs | 2.1 | 286 R128 markers every rest run; 283–286 realized valid frames; conservative floor 278 | **283–286** | fit / fit / fit | fit / fit / fit | **fail (480)** / fit (240) / fit (160) | `METADATA_QUALIFIED_FOR_PAYLOAD_GATE` (reduced-budget payload gate only) |
| **ds007216** | 24 | fragmented/quasi-rest ES (probes) + GradCPT task | 2.0 | max Tr 407; report-derived per-subject max valid 280–398 (median 324) | **280–398** | fit / fit / fit | fit / fit / fit | **fail (480)** / fit (240) / fit (160) | `CONDITIONAL_METADATA_QUALIFICATION` (ES extension only) |
| **Gallego-Rudolf** | 20 all male | continuous 10-min EC rest | 2.0 | 300 volumes every rest BOLD JSON; conservative 292 valid | **292** | fit / fit / fit | fit / fit / fit | **fail (480)** / fit (240) / fit (160) | `INSUFFICIENT_METADATA` (generic channel labels, no trigger sidecar, raw `.fdt` 15/20, zero attrition) |
| **NIMH ME-REST** | 11 (list 10) | continuous EC rest | 2.1 | 700 volumes; conservative 692 valid | **692** | arithmetic fits but participant design fails | arithmetic fits but participant design fails | arithmetic fits but participant design fails | `INFEASIBLE_UNDER_PROPOSED_PROTOCOL` (unique participants <20 / 9+10) |
| **7T Zenodo** | 8 | continuous EO rest, 8-min runs | 1.05 / 3.52 | 458 / 136 volumes; conservative 442 / 131 valid | **442 (1.05 s); 131 (3.52 s)** | 1.05 s fit; 3.52 s fit | 1.05 s N3 obs fit, **duration-matched N3 fails**; 3.52 s N3 fail | 1.05 s all obs arms fit but N3 duration-matched fails; 3.52 s N3/N6 fail, N9 obs fit (96 duration-matched fit) | `INFEASIBLE_UNDER_PROPOSED_PROTOCOL` (n=8, exact B1440/N3 fails, preprocessed-only, noncommercial CC BY-NC-SA) |
| **NATVIEW** | 22 | continuous EO rest | 2.1 | nominal 286; prior longest continuous span 358.168 s → ~163 continuous valid frames | **~163 continuous** | arithmetic 120 fits on inspected span, but frozen eligibility fails | N3 240 false | N3/N6 false; N9 160 only arith on inspected span | `INFEASIBLE_UNDER_PROPOSED_PROTOCOL`; prior `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY` preserved |
| **ds006040** | 28 | rest EO/EC | 2.0 | prior 190 volumes; conservative 182 valid | **182** | arithmetic fits but restricted | N3 240 false | N3/N6 false; N9 160 arith only | `RESTRICTED_BY_EXPOSURE_OR_AUTHORIZATION` |
| **ds002739** | 24 | task-only confidence (2 sessions/subject) | 2.0 | README retained 771 volumes/run; conservative ~763 valid; preprocessed EEG only | **~763 task-conditioned** | task-only arith fit | task-only arith fit | task-only arith fit; not resting-state, raw EEG absent | `INFEASIBLE_UNDER_PROPOSED_PROTOCOL` |
| **ds002725** | 21 | task-only music/washout | 2.0 | classicalMusic TTL10 929–930 pulses/run (~922 conservative); other tasks 32–327 pulses | **~922 task-conditioned classicalMusic only** | task-only arith fit (classicalMusic) | task-only arith fit (classicalMusic) | task-only arith fit (classicalMusic, ~922≥480/504); not rest | `INFEASIBLE_UNDER_PROPOSED_PROTOCOL` |
| **ds002158** | 20 | rest BOLD-only; main task EEG epoched | 1.28 rest / 2.0 maintask | zero rest EEG files | **not applicable** | fail / fail / fail | fail / fail / fail | fail / fail / fail | `INFEASIBLE_UNDER_PROPOSED_PROTOCOL` |

“fit” in the table means metadata arithmetic only for a single eligible run per participant; it does not certify payload signal quality, trigger alignment, dummy policy, continuous boundary absence or participant attrition.

## 3. Duration-matched versus exact observation-count checks for differing TR

| Candidate / TR | B1440 N3 exact 480 frames | B1440 N3 duration-matched 1008 s | B720 N3 exact 240 frames | B720 N3 duration-matched 504 s | B360 N3 exact 120 frames | B360 N3 duration-matched 252 s |
|---|---|---|---|---|---|---|
| ds003768 (2.1 s) | **FAIL** (286<480) | **FAIL** (same TR; 1008 s needs 480) | fit (283≥240; 504 s) | fit (same TR) | fit | fit |
| ds007216 (2.0 s) | **FAIL** (≈398<480) | **FAIL** (1008 s needs 504 frames) | fit obs (≈398≥240); per-subject min max 280≥240 | duration-matched 252 frames: min max 280≥252 fits | fit | fit |
| Gallego (2.0 s) | **FAIL** (300<480) | **FAIL** (504 frames) | fit obs (300≥240) | duration-matched 252 frames: 300≥252 fits | fit | fit |
| 7T (1.05 s) | **FAIL exact** (458<480) | **FAIL** (1008 s needs 960 frames) | fit obs (442≥240) | **FAIL** (504 s needs 480 frames >442) | fit obs (442≥120) | fit duration-matched (240 frames≤442) |
| 7T (3.52 s) | **FAIL exact** (136<480) | **FAIL** (1008 s needs 287 frames) | **FAIL obs** (136<240) | **FAIL** (504 s needs 144>136) | fit obs (131≥120) | fit duration-matched (72≤131) |
| NIMH (2.1 s) | frame-fit (692≥480) but participant gate fail | same TR | frame-fit but participant gate fail | same TR | frame-fit but participant gate fail | same TR |
| NATVIEW (2.1 s) | **FAIL** | **FAIL** | **FAIL** (continuous span ~163<240) | **FAIL** | 120 arith fits inspected span but frozen eligibility fails | same TR |
| ds006040 (2.0 s) | **FAIL** (190<480) | **FAIL** (504 frames) | **FAIL obs** (190<240) | **FAIL** (252 frames) | arith 182≥120 but restricted | restricted |
| ds002739 task (2.0 s) | task-only arith fit (~763≥480) | task-only arith fit (~763≥504) | task-only arith fit | task-only arith fit | task-only arith fit | task-only arith fit |
| ds002725 task (2.0 s) | task-only classicalMusic arith fit (~922≥480) | task-only classicalMusic fit (~922≥504) | task-only classicalMusic fit | task-only classicalMusic fit | task-only classicalMusic fit | task-only classicalMusic fit |

## 4. N6 sensitivity arithmetic and interpretation

- B360: N6=60 frames = 180/126/84 s at TR 2.0/2.1/3.52 s; all candidate arithmetic that supports 120-frame N3 also supports N6=60.
- B720: N6=120 frames = 240/252/422.4 s at TR 2.0/2.1/3.52 s; arithmetic feasible wherever 240-frame N3 fits (ds003768, ds007216, Gallego, NIMH, 7T TR1.05/3.52 observation, task-only datasets).
- B1440: **N6=240 frames** requires the same per-participant support as N3 at B720. For ds003768 (283–286 valid frames) and ds007216 (per-participant maxima 280–398) and Gallego (300 volumes) N6 B1440 fits metadata arithmetic (7T TR1.05 observation fits 442≥240; TR3.52 fails). Because N3 B1440=480 fails in ds003768/ds007216/Gallego/NATVIEW/7T/restricted ds006040, **an N6-vs-N9 B1440 contrast could be complete in some cohorts, but it is a different participant-allocation estimand and must not be silently substituted for the historical N3-vs-N9 primary contrast.** If the researcher chooses N6 it must be a predeclared protocol amendment/secondary contrast with its own expected effect/power analysis.
- Role requirement remains ≥20 eligible participants for 10 training-core + ≥10 untouched evaluation regardless of N6; ds007216 has only 4 nominal attrition slots, Gallego zero, ds003768 13.

## 5. Attrition, edge and no-concatenation cautions

1. **ds003768** has the cleanest arithmetic for reduced-budget B720/N3=240: every rest run has 283–286 realized valid frames (median 286), leaving 43–46 frames margin (38 under conservative floor). However dummy-volume policy is undocumented, raw-only EEG needs full gradient/BCG preprocessing/QC, and any participant whose chosen run loses >43 valid frames or fails QC must be excluded pre-outcome. If fewer than 20 participants retain ≥240 valid frames, the protocol must stop/review—do not shrink to 10 evaluation participants or concatenate rest runs.
2. **ds007216** has only 4 nominal attrition slots; marker anomalies include one -2 run, one -32 run with absent raw EEG object, four runs with zero raw Tr markers resolved only by special derivative event files, two sessions without reports, and no probe-free continuous rest block. It must remain conditional fragmented-extension only.
3. **Gallego** has zero attrition tolerance (20 nominal), generic channel labels, raw `.fdt` incomplete for 5 participants, and no trigger sidecar; reduced-budget arithmetic cannot be promoted to qualification.
4. **7T** illustrates why observation-count and duration-matched feasibility must be reported separately: at TR 1.05 s, B720/N3=240 frames fits (442 valid) but duration-matched historical 504 s would require 480 frames and fails. With only 8 participants it is infeasible anyway.
5. **No concatenation across runs, gaps, sessions or participants** is permitted for any budget or arm. No outcome-based run/participant selection is allowed.
6. **BOLD target decode remains unauthorized and unexecuted in P7-A0.** Frame feasibility is not a claim that BOLD targets/DiFuMo-64 are extractable or scientifically useful.

## 6. Bottom line

- Exact historical **B1440/N3** external resting-state replication is **metadata-infeasible across all audited independent cohorts with ≥20 participants** (hard arithmetic or sample-size/exposure/frozen-eligibility failures).
- **ds003768** is the only candidate metadata-qualified for a future payload gate, and only for a **reduced-budget B720 (N3=240 vs N9=80; N6=120) or B360 supporting bridge** design; N6/N9 B1440 arms fit arithmetically but cannot restore the missing N3=480 arm.
- **ds007216** is a conditional fragmented/quasi-rest extension; **Gallego** is metadata-insufficient; the remaining candidates fail protocol/sample/exposure gates.
- Any reduced-budget or N6 protocol change must be explicitly authorized as a changed estimand; it must not be presented as exact B1440/N3 replication.

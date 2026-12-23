# ICME-R11D Task 3 — MIpre Technical Pilots Outcome

**Decision:** `STOP_AT_PILOTS_XP2_NOT_QUALIFIED` — both pilots were required to pass every mandatory EEG and spatial/nuisance gate; they did not. Task 4 cohort acquisition was **not triggered**; no non-pilot payload was acquired.

## Pilot A (`ds002338_pilot_A`)
- **EEG stage: `PASS_EEG_STAGE`** — all gates pass: derivative gradient residual **0.08253 ≤0.10**, raw-rail all pass, cross BCG residual **0.05668 ≤0.30**, INPS **6.808 ≥4.0**, author channel QC 0 bad, support longest **146 frames** (146 s; B360 N3 pass).
- **Spatial stage: `FAIL_SPATIAL_GATES`** — motion pass (max rotation 0.770°, max translation 0.652 mm), T1→MNI registration pass (NMI 0.2878, Dice 0.793), coordinate equivalence 0.0, restricted coverage **7/8** ≥0.95, independent LS `verified`, nuisance rank 59 pass. **EPI→T1 rigid identity-init registration QC failed:** NMI 0.1142→0.0777 (did not improve), rotation 10.44° (≥10°), translation 24.12 mm (≥20 mm).

## Pilot B (`ds002338_pilot_B`)
- **EEG stage: `FAIL_EEG_GATES`** — source/header, timing, low-pass, pulse markers, derivative gradient (0.04546 ≤0.10), author channel/neural QC (0 bad), and support (304 frames) passed. Mandatory BCG/raw-rail gates failed:
  - author-vs-raw-pre BCG template residual ratio **0.42244 >0.30**;
  - author-vs-raw-pre INPS harmonic ratio **2.065 <4.0**;
  - raw-rail own BCG ratio **0.36510 >0.30**, INPS **3.235 <4.0**;
  - raw-rail post-BCG required-19 channel QC failed with **2 bad channels (Fp1, Fp2)**; raw-rail gradient and QRS gates passed.
- **Spatial stage: NOT RUN (`NOT_RUN_EEG_FAIL`)**.

## Independent reproduction
Fresh implementation from private source-verified files confirmed **`CONFIRMED_PARTICIPANT_LEVEL_FAILURE`**:
- Pilot A control `PASS_CONTROL` (source hashes verified; ECG cross-correlation alignment residual 0 samples; raw BCG ratio 0.2418, INPS 15.32; no bad raw channels).
- Pilot B `CONFIRMED_PARTICIPANT_LEVEL_FAILURE` (source hashes verified; raw own ratio 0.3638, INPS 3.24; cross ratio 0.4247, INPS 2.07; bad raw channels Fp1/Fp2; ECG alignment residual 0 samples). No implementation defect explains the failure.

## Stop and fallback
Both pilots were mandatory; Pilot B's confirmed participant-level EEG failure alone stops Task 4, with Pilot A's frozen spatial EPI→T1 QC failure as an additional pipeline-feasibility blocker. No non-pilot payload acquired; XP2 is **not qualified**; proceed to metadata-only reassessment of ds002158 main-task runs with no fallback signal acquisition. Explicit STOP after ICME-R11D.

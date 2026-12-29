# P7-A1a — Realized Contiguous Observation Support Report

Status: **hard support gate FAIL in all three pilot runs; final decision `TECHNICAL_NO_GO`.** No threshold, budget, exclusion rule or concatenation was changed. Valid frames are evaluated in original 286-volume index space after concatenating none.

## 1. Frozen valid-frame definition applied

A target frame k is valid iff: (i) synchronization gate passes; (ii) its `[t_k − 16 s, t_k)` pre-trigger EEG window and target frame interval lie fully inside gradient-corrected interior recording samples (MNE AAS leaves first/last 4 TR epochs uncorrected; cropped interior is TR 4 through end of TR `n_tr−5`, 583.8 s, 278 defined interior frame intervals); (iii) all required 19 channels are present/non-bad and corrected data finite; (iv) target frame k is not contaminated by the bad-interval rule and no contaminated frame interval overlaps `[t_k−16 s, t_k)`; (v) no gap/missing marker/boundary lies in window. No concatenation across disconnected intervals or runs is allowed.

## 2. Per-run realized support

| Run | Total frames | Total valid frames (duration) | Longest contiguous valid (duration) | Longest span index (time) | Overall first/last valid frame (time) | Support gate (≥240 contiguous and total) |
|---|---:|---:|---:|---|---|---|
| pilot_A | 286 | 228 (478.8 s) | 115 (241.5 s) | [166, 280] (368.505–607.905 s) | 12 (45.105 s) / 280 (607.905 s) | **FAIL** |
| pilot_B | 286 | 0 (0.0 s) | 0 (0.0 s) | none | none | **FAIL** |
| pilot_C | 286 | 256 (537.6 s) | 238 (499.8 s) | [12, 249] (75.347–573.043 s) | 12 (75.347 s) / 281 (640.243 s) | **FAIL** |

- **Pilot_A:** total valid 228 (<240) and longest contiguous 115 (<240) → FAIL. Valid segments are `[12–79]`, `[107–151]`, `[166–280]`; multiple contaminated intervals split the run.
- **Pilot_B:** total valid 0 and longest 0 → FAIL; all frames fail because one required-19 channel is flatline (`required19_all_good=False`) in addition to contamination.
- **Pilot_C:** total valid 256 (≥240) but longest contiguous 238 (<240) → FAIL by 2 frames; valid segments `[12–249]` and `[264–281]`. Support gate requires both total ≥240 and longest contiguous ≥240.
- Exact frame indices/intervals remain private; aggregate/per-run counts and margins are reported here without participant identifiers.

## 3. Exclusions by reason (counts per run; reasons can overlap)

| Run | Trigger before corrected crop | Outside corrected segment / insufficient 16-s history / frame interval | 16-s window overlaps contaminated frame | Target frame contaminated | Channel QC fail | Sync gate fail |
|---|---:|---:|---:|---:|---:|---:|
| pilot_A | 4 | 16 | 43 | 23 | 0 | 0 |
| pilot_B | 4 | 16 | 43 | 23 | 286 | 0 |
| pilot_C | 4 | 16 | 13 | 6 | 0 | 0 |

Gradient uncorrected edges and their 16-s history requirement invalidate the run starts; bad-interval HRF contamination and its 16-s window overlap create middle exclusions. The 1–15 Hz bad-interval QC direct outlier/contaminated counts are 5/23 (A), 4/23 (B), 1/6 (C); QC was computed on the corrected interior frames only to avoid uncorrected gradient edge poisoning, with frozen thresholds unchanged.

## 4. Budget feasibility evaluation (from realized longest contiguous support)

| Run | B720 N3=240 | B720 N6=120 | B720 N9=80 | B360 N3=120 | B360 N6=60 | B360 N9=40 | B1440 N3=480 | B1440 N6=240 | B1440 N9=160 |
|---|---|---|---|---|---|---|---|---|---|
| pilot_A | False | False | True | False | True | True | False | False | False |
| pilot_B | False | False | False | False | False | False | False | False | False |
| pilot_C | False | True | True | True | True | True | False | False | True |

- **B720 (preferred):** only pilot_A N9=80 and pilot_C N6=120/N9=80 are supported; N3=240 fails in all three runs, so the required every-run B720 support gate **fails**.
- **B360 (supporting):** pilot_A supports N6/N9 (not N3=120); pilot_B none; pilot_C supports N3/N6/N9. Not all runs support all tiers; no relaxation.
- **B1440/N3=480:** metadata-infeasible for all runs (max 286 triggers <480); recorded false for all runs. B1440/N6=240 is also not achieved contiguously.
- **Decision:** support hard failure alone mandates `TECHNICAL_NO_GO`. No concatenation, budget change or exclusion-rule tuning was applied.

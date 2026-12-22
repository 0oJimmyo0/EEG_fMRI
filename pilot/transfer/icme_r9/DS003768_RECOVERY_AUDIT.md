# ds003768 Recovery Audit — Existing Three Technical Pilots Only
**Stage:** ICME-R9 Task 4; **Classification under R9:** `NO_GO` (prior P7-A1a `TECHNICAL_NO_GO` preserved; no expansion; no predictive fitting/scoring/outcome access)

## 1. Scope and preserved blockers
- Existing three P7-A1a technical-pilot participants only; all are technical-pilot exposed and remain permanently ineligible for untouched external evaluation. No new ds003768 participants were acquired; no other dataset was substituted.
- Prior frozen artifacts/decisions preserved unchanged: P7-A1a `TECHNICAL_NO_GO`, P7-A2-P/P7-A2-R protocols/results/repairs, prior channel/support/BCG failures, prior exposure and ACM MM/NeuroBOLT boundaries.

| Hard immutable criterion | Observed across pilots A / B / C | Status |
|---|---|---|
| Real cardiac/BCG correction (ratio post/pre ≤0.30) | 0.5086 / 0.5801 / 0.6478 | **FAIL all three** |
| Required-19 channel QC | good counts [1,0,1]; bad-channel counts [0,1,0]; pilot_B has 1 constant/flatline required-19 channel | **FAIL** |
| Contiguous valid support (frozen gate requires each run longest ≥240 and total ≥240 frames) | longest 115 / 0 / 238; total 228 / 0 / 256 | **FAIL all three** |
| Synchronization (existing P7-A1a check, not re-run on new data) | gate PASS per P7-A1a: 286 triggers = 286 BOLD volumes, TR 2.1 s, max jitter 0/0/1 sample, max residual 0/0/2.4 ms; undocumented dummy provenance limitation | PASS with limitation |
| Spatial motion/registration/ROI | R8-style motion/registration/ROI pass 3/3; fieldmap SDC still not established; full fMRIPrep not executed | spatial part resolved / SDC limitation |

## 2. B360 feasibility prioritized (existing P7-A1a support accounting)
Budget support-only feasibility uses frozen per-budget N thresholds (B360 N3=120/N6=60/N9=40; B720 N3=240/N6=120/N9=80; B1440 N3=480/N6=240/N9=160) requiring both longest contiguous and total valid frames ≥N.

| Pilot | Longest / total valid | B360 N3/N6/N9 | B720 N3/N6/N9 | B1440 N3/N6/N9 | Hard-failure status |
|---|---:|---|---|---|---|
| pilot_A | 115 / 228 | F/T/T | F/F/T | F/F/F | BCG fail; support gate fail |
| pilot_B | 0 / 0 | F/F/F | F/F/F | F/F/F | BCG fail; channel fail; support gate fail |
| pilot_C | 238 / 256 | T/T/T | F/T/T | F/F/T | BCG fail; support gate fail |

- **B360 priority conclusion:** support-only B360 N3 would be possible for pilot_C (longest 238≥120, total 256≥120) and B360 N6/N9 for pilot_A/C, but **no pilot is eligible**: BCG ratio fails hard in all three, pilot_B has a flatline required-19 channel, frozen support gate fails all, and all pilots are technical-pilot exposed. B1440 N3 is impossible from 286 max triggers; B360/B720 are not authorized for predictive experiments. Actual eligible untouched external-evaluation count = **0**.

## 3. R8 spatial recovery and SDC
- R8-style motion/registration/ROI passes **3/3** pilots; fieldmap audit confirms single EchoNumber-2 magnitude/intensity-like image, no Units, no phase/B0; SDC not usable/not executed. Spatial recovery resolves motion/registration/ROI technical execution but does not resolve BCG/channel/support failures or SDC. See `DS003768_SPATIAL_RECOVERY_AUDIT.md`.

## 4. Fixed-projector BCG defect audit (synthetic only)
- Historical P7-A2-R combined-condition evaluator fitted separate SSP projectors on artifact-only and mixture conditions, making the paired counterfactual confounded by `(P_M−P_A)A`. Fresh synthetic verification (seeds 9101–9104, frozen before run) confirms the defect and verifies a fixed-projector estimator: stored P_M/P_A applied identically to both conditions; paired difference equals isolated neural transfer within max residual 3.11e-14 µV; old-pipeline decomposition residual ≤7.11e-15 µV; old adaptation/neural RMS ratio 0.0033–0.0375 across 8 fixture×window cases; 8/8 structural checks pass. Overlap adverse limitation remains (rho=0.5 primary alpha narrowband ratio ≈0.57<0.75). **No real pilot was re-run or modified; no real-pilot application is authorized.** See `P7A2R_FIXED_PROJECTOR_AUDIT.md`.

## 5. Task 4 / Task 5 decision and exact next-stage resources
- **ds003768 classification: `NO_GO`** for R9 external experiments. Supported budgets/representations: none (no eligible participant; existing pilots exposed; B360/B720/representations cannot be frozen for a cohort). Predictive experiments cannot proceed.
- **Next-stage resources if separately authorized:** existing three-pilot raw data are already local (~1.0 GB raw) and were reused without new payload; no new ds003768 acquisition/expansion is authorized in R9. Any future stage would require a fresh authorization/protocol/resource caps, acquisition of missing phase/B0 fieldmap data for SDC (not present in release), a separately frozen real-pilot fixed-projector verification (synthetic verification alone does not qualify), and a new channel/support exclusion assessment over any separately authorized cohort. No GPU/checkpoints/prediction allowed.
- **MULTI-CLARID:** Task 1 synchronization gate FAILED (identical copied events/vmrk across pilots/modalities; BOLD duration contradiction +13.893 s; zeroed timestamps; no dummy/offset documentation; physio provenance anomalies). Task 2/3 skipped; expansion stopped; author clarification request prepared not sent. Classification `NO_GO` as released; exact next-stage resource is authoritative timing/trigger/dummy documentation (no compute/payload in R9), then a new separately authorized protocol if resolved.
- **Overall R9 classification: `NO_GO`** (no external replication cohort ready). Independent verification receipt: `ICME_R9_INDEPENDENT_VERIFICATION_RECEIPT.json`.
